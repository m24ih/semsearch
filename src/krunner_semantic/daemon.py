"""KRunner D-Bus daemon for semantic file search.

Implements the org.kde.krunner1 D-Bus service interface to provide semantic
document search directly in KDE Plasma KRunner.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Optional

from functools import wraps
from dbus_next import Variant
from dbus_next.aio import MessageBus
from dbus_next.constants import NameFlag, RequestNameReply
from dbus_next.service import ServiceInterface, method as _dbus_method

def method(*args, **kwargs):
    """Wrapper around dbus_next.service.method ensuring direct calls return function values."""
    dec = _dbus_method(*args, **kwargs)
    def decorator(fn):
        wrapped_dbus = dec(fn)
        @wraps(fn)
        def caller(*a, **kw):
            return fn(*a, **kw)
        caller.__DBUS_METHOD = wrapped_dbus.__DBUS_METHOD
        return caller
    return decorator

from krunner_semantic.config import Config, load_config
from krunner_semantic.storage import StorageManager

logger = logging.getLogger("krunner_semantic.daemon")

DBUS_SERVICE_NAME = "org.kde.krunner_semantic"
DBUS_OBJECT_PATH = "/org/kde/krunner_semantic"
DBUS_INTERFACE_NAME = "org.kde.krunner1"

# Mapping common file extensions to KDE / freedesktop icon names
EXTENSION_ICONS: dict[str, str] = {
    ".pdf": "application-pdf",
    ".docx": "x-office-document",
    ".doc": "x-office-document",
    ".odt": "x-office-document",
    ".pptx": "x-office-presentation",
    ".ppt": "x-office-presentation",
    ".odp": "x-office-presentation",
    ".xlsx": "x-office-spreadsheet",
    ".xls": "x-office-spreadsheet",
    ".ods": "x-office-spreadsheet",
    ".epub": "accessories-dictionary",
    ".md": "text-markdown",
    ".markdown": "text-markdown",
    ".txt": "text-plain",
    ".text": "text-plain",
    ".py": "text-x-python",
    ".rs": "text-x-rust",
    ".c": "text-x-csrc",
    ".h": "text-x-chdr",
    ".cpp": "text-x-c++src",
    ".hpp": "text-x-c++hdr",
    ".js": "application-javascript",
    ".ts": "text-x-typescript",
    ".html": "text-html",
    ".htm": "text-html",
    ".css": "text-css",
    ".json": "application-json",
    ".yaml": "application-x-yaml",
    ".yml": "application-x-yaml",
    ".toml": "text-x-generic",
    ".csv": "text-csv",
    ".tsv": "text-plain",
    ".png": "image-x-generic",
    ".jpg": "image-x-generic",
    ".jpeg": "image-x-generic",
    ".webp": "image-x-generic",
    ".svg": "image-x-generic",
    ".gif": "image-x-generic",
    ".mp3": "audio-x-generic",
    ".wav": "audio-x-generic",
    ".flac": "audio-x-generic",
    ".ogg": "audio-x-generic",
    ".mp4": "video-x-generic",
    ".mkv": "video-x-generic",
    ".avi": "video-x-generic",
    ".webm": "video-x-generic",
    ".zip": "application-x-archive",
    ".tar": "application-x-archive",
    ".gz": "application-x-archive",
    ".xz": "application-x-archive",
    ".7z": "application-x-archive",
}


def get_file_icon(file_path: str | Path) -> str:
    """Determine the most appropriate Freedesktop icon name for a file path.

    Args:
        file_path: Path to the target file.

    Returns:
        Icon name string suitable for KDE Plasma / KRunner.
    """
    ext = Path(file_path).suffix.lower()
    if ext in EXTENSION_ICONS:
        return EXTENSION_ICONS[ext]

    guessed_mime, _ = mimetypes.guess_type(str(file_path))
    if guessed_mime:
        mime_icon = guessed_mime.replace("/", "-")
        return mime_icon

    return "text-x-generic"


class IndexingManager:
    """Manages background indexing tasks inside the daemon process.

    Decoupled from GUI: tasks continue running seamlessly even if the settings GUI is closed.
    Includes CPU/GPU throttling (capped at 50% CPU cores) and low process priority (nice=10).
    """

    def __init__(
        self,
        config: Config,
        storage: StorageManager,
        embedder_getter: Callable[[], Any],
    ) -> None:
        self.config = config
        self.storage = storage
        self.embedder_getter = embedder_getter
        self.tasks: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._cancel_flags: dict[str, bool] = {}
        self._task_counter = 0

    def start_indexing(self, target_dir: Optional[str] = None, force: bool = False) -> str:
        """Launch an indexing task in a background daemon thread."""
        with self._lock:
            # Prevent duplicate identical task
            for tid, tinfo in self.tasks.items():
                if (
                    tinfo.get("status") == "running"
                    and tinfo.get("target_path") == (target_dir or "")
                    and tinfo.get("force") == force
                ):
                    return tid

            self._task_counter += 1
            task_id = f"task_{self._task_counter}_{int(time.time())}"
            target_path_obj = Path(target_dir).expanduser().resolve() if target_dir else None
            display_title = f"Folder: {target_path_obj.name}" if target_path_obj else f"All Folders{' (Force)' if force else ''}"

            self.tasks[task_id] = {
                "task_id": task_id,
                "title": display_title,
                "target_path": str(target_path_obj) if target_path_obj else "",
                "force": force,
                "percent": 0,
                "detail": f"Initializing indexing for {display_title}...",
                "status": "running",
                "indexed": 0,
                "scanned": 0,
                "deleted": 0,
                "start_time": time.time(),
                "end_time": None,
                "error": None,
            }
            self._cancel_flags[task_id] = False

        thread = threading.Thread(
            target=self._run_indexing_worker,
            args=(task_id, target_path_obj, force),
            daemon=True,
            name=f"DaemonIndexer-{task_id}",
        )
        thread.start()
        return task_id

    def _run_indexing_worker(self, task_id: str, target_dir: Optional[Path], force: bool) -> None:
        """Worker thread entrypoint with nice priority and resource throttling."""
        if hasattr(os, "nice"):
            try:
                os.nice(10)  # Lower scheduling priority so foreground apps/KWin remain perfectly smooth
            except Exception:
                pass

        try:
            embedder = self.embedder_getter()
            from krunner_semantic.indexer import SemanticIndexer

            indexer = SemanticIndexer(self.config, self.storage, embedder)

            def _cancel_check() -> bool:
                return self._cancel_flags.get(task_id, False)

            def _callback(curr: int, total: int, fname: str):
                if _cancel_check():
                    return
                pct = min(100, int((curr / total) * 100)) if total > 0 else 0
                detail = f"{pct}% — Indexing: {fname} ({curr}/{total})"
                with self._lock:
                    if task_id in self.tasks:
                        self.tasks[task_id]["percent"] = pct
                        self.tasks[task_id]["detail"] = detail

            if target_dir:
                stats = indexer.index_directory(
                    target_dir,
                    force=force,
                    progress_callback=_callback,
                    cancel_check=_cancel_check,
                )
            else:
                stats = indexer.scan_all(
                    force=force,
                    progress_callback=_callback,
                    cancel_check=_cancel_check,
                )

            with self._lock:
                if task_id in self.tasks:
                    if _cancel_check():
                        self.tasks[task_id]["status"] = "cancelled"
                        self.tasks[task_id]["detail"] = "Cancelled by user"
                    else:
                        self.tasks[task_id]["status"] = "completed"
                        self.tasks[task_id]["percent"] = 100
                        self.tasks[task_id]["indexed"] = stats.get("indexed", 0)
                        self.tasks[task_id]["scanned"] = stats.get("scanned", 0)
                        self.tasks[task_id]["deleted"] = stats.get("deleted", 0)
                        self.tasks[task_id]["end_time"] = time.time()
                        self.tasks[task_id]["detail"] = (
                            f"Completed: {stats.get('indexed', 0)} indexed, "
                            f"{stats.get('scanned', 0)} scanned, {stats.get('deleted', 0)} cleaned"
                        )
        except Exception as exc:
            logger.error("Error during background indexing for %s: %s", task_id, exc, exc_info=True)
            with self._lock:
                if task_id in self.tasks:
                    self.tasks[task_id]["status"] = "failed"
                    self.tasks[task_id]["error"] = str(exc)
                    self.tasks[task_id]["detail"] = f"Failed: {exc}"
                    self.tasks[task_id]["end_time"] = time.time()

    def get_tasks_json(self) -> str:
        """Return JSON serialization of all tasks."""
        with self._lock:
            return json.dumps(list(self.tasks.values()))

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a running task."""
        with self._lock:
            if task_id in self.tasks:
                self._cancel_flags[task_id] = True
                if self.tasks[task_id]["status"] == "running":
                    self.tasks[task_id]["status"] = "cancelling"
                    self.tasks[task_id]["detail"] = "Cancelling..."
                return True
        return False

    def remove_task(self, task_id: str) -> bool:
        """Remove a task completely (and cancel if active)."""
        with self._lock:
            if task_id in self.tasks:
                self._cancel_flags[task_id] = True
                del self.tasks[task_id]
                self._cancel_flags.pop(task_id, None)
                return True
        return False

    def clear_finished(self) -> None:
        """Remove finished/cancelled tasks."""
        with self._lock:
            to_del = [
                tid for tid, t in self.tasks.items()
                if t.get("status") in ("completed", "failed", "cancelled")
            ]
            for tid in to_del:
                del self.tasks[tid]
                self._cancel_flags.pop(tid, None)


class SemanticRunner(ServiceInterface):
    """Implementation of the KDE KRunner D-Bus interface (`org.kde.krunner1`).

    Allows KDE KRunner to discover actions, execute queries against the vector
    index, and open matched documents.
    """

    def __init__(
        self,
        config: Config,
        storage: StorageManager,
        embedder: Optional[Any] = None,
    ) -> None:
        """Initialize the semantic runner service.

        Args:
            config: Configuration settings.
            storage: StorageManager instance for vector searches.
            embedder: Optional embedder engine instance (e.g. EmbeddingGemma 2).
        """
        super().__init__(DBUS_INTERFACE_NAME)
        self.config = config
        self.storage = storage
        self.embedder = embedder
        self._activation_token: Optional[str] = None
        self.indexing_mgr = IndexingManager(self.config, self.storage, self._ensure_embedder)
        self.watcher: Optional[Any] = None

        if getattr(self.config, "enable_live_watching", True):
            self._start_watcher()

    def _start_watcher(self) -> None:
        """Start real-time filesystem watcher for configured watch directories."""
        try:
            from krunner_semantic.indexer import SemanticIndexer
            from krunner_semantic.watcher import FileSystemWatcher

            indexer = SemanticIndexer(
                config=self.config,
                storage=self.storage,
                embedder=self._ensure_embedder(),
            )
            self.watcher = FileSystemWatcher(
                indexer=indexer,
                config=self.config,
                debounce_seconds=getattr(self.config, "debounce_seconds", 3.0),
            )
            self.watcher.start()
        except Exception as exc:
            logger.warning("Could not start live filesystem watcher: %s", exc)

    def stop(self) -> None:
        """Stop background worker threads and filesystem watcher cleanly."""
        if self.watcher:
            try:
                self.watcher.stop()
            except Exception as exc:
                logger.debug("Error stopping watcher: %s", exc)
            self.watcher = None

    def _ensure_embedder(self) -> Optional[Any]:
        """Lazy-load the embedder if not already loaded."""
        if self.embedder is not None:
            return self.embedder

        try:
            try:
                from krunner_semantic.embedder import create_embedder

                logger.info(
                    "Initializing Embedder via create_embedder with model: %s on %s",
                    self.config.model_path,
                    self.config.effective_device,
                )
                self.embedder = create_embedder(
                    model_path=self.config.model_path,
                    device=self.config.effective_device,
                    fallback_to_mock=True,
                )
            except (ImportError, AttributeError):
                from krunner_semantic.embedder import Embedder  # type: ignore[attr-defined]

                logger.info(
                    "Initializing Embedder with model: %s on %s",
                    self.config.model_path,
                    self.config.effective_device,
                )
                self.embedder = Embedder(
                    model_path=self.config.model_path,
                    device=self.config.effective_device,
                )
            return self.embedder
        except Exception as exc:
            logger.debug("Could not initialize Embedder: %s", exc)
            return None

    def _embed_query(self, text: str) -> Optional[list[float]]:
        """Generate a 768-dimensional embedding vector for the search query."""
        engine = self._ensure_embedder()
        if engine is None:
            return None

        try:
            if hasattr(engine, "embed_query"):
                return engine.embed_query(text)
            if hasattr(engine, "embed_text"):
                return engine.embed_text(text)
            if hasattr(engine, "embed"):
                return engine.embed(text)
            if callable(engine):
                return engine(text)
        except Exception as exc:
            logger.error("Failed to compute query embedding: %s", exc)

        return None

    def actions(self) -> list[list[str]]:
        """Return secondary actions available for matched search results."""
        return [
            ["open", "Open File", "document-open"],
            ["open_folder", "Open Containing Folder", "folder-open"],
            ["copy_path", "Copy File Path", "edit-copy"],
        ]

    @method()
    def Actions(self) -> "a(sss)":
        """D-Bus method: Return secondary actions."""
        return self.actions()

    def config_dict(self) -> dict[str, Variant]:
        """Return runtime configuration dictionary for KRunner."""
        prefix = self.config.trigger_prefix.strip()
        trigger_word = prefix.rstrip(":") if prefix else "sem"
        match_regex = rf"^({re.escape(prefix)}\s*.*|.+)$" if prefix else r"^.+$"
        return {
            "MinLetterCount": Variant("i", 2),
            "TriggerWords": Variant("as", [trigger_word]),
            "MatchRegex": Variant("s", match_regex),
        }

    @method()
    def Config(self) -> "a{sv}":
        """D-Bus method: Return runtime configuration for KRunner (DBus2 API support)."""
        return self.config_dict()

    def set_activation_token(self, token: str) -> None:
        """Store the XDG Activation Token for focus stealing prevention."""
        self._activation_token = token

    @method()
    def SetActivationToken(self, token: "s"):
        """D-Bus method: Store XDG Activation Token."""
        self.set_activation_token(token)

    def teardown(self) -> None:
        """Clean up state when the KRunner search session concludes."""
        self._activation_token = None

    @method()
    def Teardown(self):
        """D-Bus method: Teardown match session."""
        self.teardown()

    def match(self, query: str) -> list[list[Any]]:
        """Search semantic index and return formatted KRunner match list."""
        raw_query = query.strip()
        if not raw_query:
            return []

        has_prefix = False
        prefix = self.config.trigger_prefix.strip()
        clean_query = raw_query

        if prefix:
            if raw_query.lower().startswith(prefix.lower()):
                clean_query = raw_query[len(prefix):].strip()
                has_prefix = True
            elif prefix.endswith(":") and raw_query.lower().startswith(prefix[:-1].lower() + " "):
                clean_query = raw_query[len(prefix[:-1]):].strip()
                has_prefix = True

        if self.config.require_prefix and not has_prefix:
            return []

        if len(clean_query) < 2:
            return []

        logger.debug("Received match query: '%s' (cleaned: '%s')", raw_query, clean_query)

        # Quick access to graphical settings dialog
        if clean_query.lower() in ("config", "configure", "settings", "ayar", "ayarlar", "setup"):
            return [
                [
                    "action_open_settings",
                    "Semantic Search Settings (Semantik Arama Ayarları)",
                    "preferences-system-search",
                    100,  # ExactMatch
                    1.0,
                    {
                        "subtext": Variant(
                            "s",
                            "İndekslenen klasörleri, GPU/CPU donanımını ve AI modelini yapılandırın.",
                        ),
                        "category": Variant("s", "Semantic Search Settings"),
                    },
                ]
            ]

        query_vec = self._embed_query(clean_query)
        if query_vec is None:
            if has_prefix:
                return [
                    [
                        "status_notice",
                        "Semantic Search: Model not ready",
                        "dialog-information",
                        20,  # InformationalMatch
                        0.5,
                        {
                            "subtext": Variant(
                                "s",
                                f"Model '{self.config.model_path.name}' is initializing or not indexed yet.",
                            ),
                            "category": Variant("s", "Semantic Search"),
                        },
                    ]
                ]
            return []

        try:
            # When running with MockEmbedder (before GGUF is downloaded), lower threshold
            # to 0.15 since token-averaged hashes produce scores between ~0.15 and 0.45
            effective_threshold = self.config.similarity_threshold
            embedder_instance = self._ensure_embedder()
            if embedder_instance and (
                getattr(embedder_instance, "is_mock", False)
                or embedder_instance.__class__.__name__ == "MockEmbedder"
            ):
                effective_threshold = min(effective_threshold, 0.10)

            results = self.storage.search(
                query_vector=query_vec,
                limit=self.config.max_results,
                threshold=effective_threshold,
                deduplicate_files=True,
                query_text=clean_query,
            )
            logger.debug(
                "Vector search for '%s' returned %d matches (threshold=%.2f)",
                clean_query,
                len(results),
                effective_threshold,
            )
        except Exception as exc:
            logger.error("Error executing vector search in storage: %s", exc)
            return []

        matches: list[list[Any]] = []
        for item in results:
            file_path = item["file_path"]
            path_obj = Path(file_path)

            score = float(item.get("score", 0.0))
            chunk_text = item.get("text", "")
            snippet = " ".join(chunk_text.split())[:120]
            if len(chunk_text) > 120:
                snippet += "..."

            match_id = f"{file_path}#{item.get('chunk_id', 0)}"
            file_name = path_obj.name
            icon_name = get_file_icon(file_path)

            match_type = 100 if score >= 0.75 else 50
            percentage = int(round(score * 100))
            subtext = f"{snippet} ({percentage}% match) — {path_obj.parent}"

            properties: dict[str, Variant] = {
                "subtext": Variant("s", subtext),
                "category": Variant("s", "Semantic Search"),
                "urls": Variant("as", [path_obj.as_uri()]),
                "actions": Variant("as", ["open", "open_folder", "copy_path"]),
            }

            matches.append([
                match_id,
                file_name,
                icon_name,
                match_type,
                score,
                properties,
            ])

        return matches

    @method()
    def Match(self, query: "s") -> "a(sssida{sv})":
        """D-Bus method: Search the semantic index."""
        return self.match(query)

    def run(self, match_id: str, action_id: str) -> None:
        """Execute user-selected action for a search match."""
        logger.info("Executing run for match_id='%s', action_id='%s'", match_id, action_id)

        if match_id == "status_notice":
            return

        if match_id == "action_open_settings":
            gui_bin = Path(sys.executable).parent / "krunner-semantic-config"
            if gui_bin.exists():
                subprocess.Popen([str(gui_bin)])
            else:
                subprocess.Popen([sys.executable, "-m", "krunner_semantic.gui"])
            return

        file_path_str = match_id.split("#", 1)[0]
        path_obj = Path(file_path_str).expanduser().resolve()

        env = os.environ.copy()
        if self._activation_token:
            env["XDG_ACTIVATION_TOKEN"] = self._activation_token

        try:
            if action_id == "open_folder":
                folder = path_obj.parent if path_obj.is_file() else path_obj
                subprocess.Popen(["xdg-open", str(folder)], env=env)
            elif action_id == "copy_path":
                self._copy_to_clipboard(str(path_obj))
            else:
                subprocess.Popen(["xdg-open", str(path_obj)], env=env)
        except Exception as exc:
            logger.error("Failed to run action '%s' for '%s': %s", action_id, path_obj, exc)

    @method()
    def Run(self, match_id: "s", action_id: "s"):
        """D-Bus method: Execute selected action."""
        self.run(match_id, action_id)

    def _copy_to_clipboard(self, text: str) -> None:
        """Copy text to system clipboard via wl-copy or xclip."""
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-b", "-i"]):
            if shutil.which(cmd[0]):
                try:
                    subprocess.run(
                        cmd,
                        input=text.encode("utf-8"),
                        check=True,
                        timeout=2.0,
                    )
                    logger.debug("Copied to clipboard using %s", cmd[0])
                    return
                except Exception as exc:
                    logger.debug("Clipboard command %s failed: %s", cmd[0], exc)

    @method()
    def StartIndexing(self, directory: "s", force: "b") -> "s":
        """D-Bus method: Start indexing in the background service."""
        target = directory.strip() if directory.strip() else None
        return self.indexing_mgr.start_indexing(target, force)

    @method()
    def GetIndexingTasks(self) -> "s":
        """D-Bus method: Return JSON string of all indexing tasks."""
        return self.indexing_mgr.get_tasks_json()

    @method()
    def CancelIndexing(self, task_id: "s") -> "b":
        """D-Bus method: Cancel a running indexing task."""
        return self.indexing_mgr.cancel_task(task_id)

    @method()
    def RemoveTask(self, task_id: "s") -> "b":
        """D-Bus method: Remove a task."""
        return self.indexing_mgr.remove_task(task_id)

    @method()
    def ClearFinishedTasks(self) -> "b":
        """D-Bus method: Clear finished indexing tasks."""
        self.indexing_mgr.clear_finished()
        return True

    @method()
    def GetIndexingStats(self) -> "s":
        """D-Bus method: Get database stats and running status."""
        is_indexing = any(t.get("status") == "running" for t in self.indexing_mgr.tasks.values())
        return json.dumps({
            "files": self.storage.count_files(),
            "chunks": self.storage.count_chunks(),
            "is_indexing": is_indexing,
        })

    def reload_config(self) -> bool:
        """Reload configuration settings from disk."""
        try:
            old_device = self.config.effective_device
            self.config = load_config()
            from krunner_semantic.embedder import configure_device_environment

            configure_device_environment(self.config.effective_device)
            if old_device != self.config.effective_device:
                logger.info(
                    "Device changed from %s to %s during config reload. Restarting daemon to cleanly reset hardware context.",
                    old_device,
                    self.config.effective_device,
                )
                self.embedder = None
                try:
                    loop = asyncio.get_running_loop()
                    loop.call_later(0.5, self._restart_service)
                except Exception:
                    pass
            logger.info(
                "Configuration reloaded in daemon. Trigger prefix: '%s', require_prefix: %s",
                self.config.trigger_prefix,
                self.config.require_prefix,
            )

            # Update live filesystem watcher
            if self.watcher:
                self.watcher.stop()
                self.watcher = None
            if getattr(self.config, "enable_live_watching", True):
                self._start_watcher()

            return True
        except Exception as exc:
            logger.error("Failed to reload configuration: %s", exc)
            return False

    def _restart_service(self) -> None:
        """Restart daemon process or systemd service to cleanly reset driver hardware state."""
        try:
            subprocess.run(
                ["systemctl", "--user", "restart", "krunner-semantic.service"],
                check=False,
                timeout=5.0,
            )
        except Exception as exc:
            logger.debug("Failed to restart via systemctl: %s", exc)
            os._exit(0)

    def search_json(self, query: str, limit: int = 10) -> str:
        """Search the semantic index and return results as a JSON string.

        Args:
            query: The search query string.
            limit: Maximum number of results to return (default 10).

        Returns:
            JSON-encoded string containing matching documents and scores.
        """
        raw_query = query.strip()
        if not raw_query:
            return "[]"

        # Strip trigger prefix if present
        prefix = self.config.trigger_prefix.strip()
        clean_query = raw_query
        if prefix:
            if raw_query.lower().startswith(prefix.lower()):
                clean_query = raw_query[len(prefix):].strip()
            elif prefix.endswith(":") and raw_query.lower().startswith(prefix[:-1].lower() + " "):
                clean_query = raw_query[len(prefix[:-1]):].strip()

        if not clean_query:
            return "[]"

        query_vec = self._embed_query(clean_query)
        if query_vec is None:
            return "[]"

        try:
            effective_threshold = self.config.similarity_threshold
            embedder_instance = self._ensure_embedder()
            if embedder_instance and (
                getattr(embedder_instance, "is_mock", False)
                or embedder_instance.__class__.__name__ == "MockEmbedder"
            ):
                effective_threshold = min(effective_threshold, 0.10)

            results = self.storage.search(
                query_vector=query_vec,
                limit=limit if limit > 0 else self.config.max_results,
                threshold=effective_threshold,
                deduplicate_files=True,
                query_text=clean_query,
            )
        except Exception as exc:
            logger.error("Error executing vector search in storage: %s", exc)
            return "[]"

        output_items = []
        for item in results:
            file_path = str(item.get("file_path", ""))
            score = float(item.get("score", 0.0))
            percentage = int(round(score * 100))
            chunk_text = item.get("text", "")
            snippet = " ".join(chunk_text.split())[:120]
            if len(chunk_text) > 120:
                snippet += "..."
            chunk_id = int(item.get("chunk_id", 0))
            mtime = float(item.get("mtime", 0.0))

            output_items.append({
                "file_path": file_path,
                "score": score,
                "percentage": percentage,
                "snippet": snippet,
                "chunk_id": chunk_id,
                "mtime": mtime,
            })

        return json.dumps(output_items)

    @method()
    def SearchJson(self, query: "s", limit: "i") -> "s":
        """D-Bus method: Search semantic index and return results as a JSON string."""
        return self.search_json(query, limit)

    @method()
    def ReloadConfig(self) -> "b":
        """D-Bus method: Reload configuration settings from disk."""
        return self.reload_config()


KRunnerInterface = SemanticRunner


async def run_daemon(config: Config) -> None:
    """Run the KRunner Semantic Search D-Bus service loop.

    Args:
        config: Configuration settings.
    """
    from krunner_semantic.embedder import configure_device_environment

    configure_device_environment(config.effective_device)

    logger.info("Connecting to session D-Bus...")
    bus = await MessageBus().connect()

    logger.info("Opening database at %s...", config.db_path)
    storage = StorageManager(config.db_path)

    runner = SemanticRunner(config=config, storage=storage)
    bus.export(DBUS_OBJECT_PATH, runner)

    reply = await bus.request_name(
        DBUS_SERVICE_NAME,
        flags=NameFlag.REPLACE_EXISTING | NameFlag.ALLOW_REPLACEMENT,
    )

    if reply not in (RequestNameReply.PRIMARY_OWNER, RequestNameReply.ALREADY_OWNER):
        logger.error(
            "Could not become primary owner of '%s' (reply=%s). Another instance may be running.",
            DBUS_SERVICE_NAME,
            reply,
        )
        bus.disconnect()
        return

    logger.info(
        "Successfully registered '%s' on %s. Ready to serve KRunner requests.",
        DBUS_SERVICE_NAME,
        DBUS_OBJECT_PATH,
    )

    # Initial gentle background scan after startup
    async def _initial_background_scan():
        await asyncio.sleep(5.0)
        logger.info("Triggering initial gentle background check of watched directories...")
        runner.indexing_mgr.start_indexing(target_dir=None, force=False)

    asyncio.create_task(_initial_background_scan())

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        await stop_event.wait()
    finally:
        logger.info("Shutting down KRunner Semantic Search daemon...")
        runner.stop()
        storage.close()
        bus.disconnect()


def main() -> None:
    """CLI entrypoint for krunner-semantic-daemon."""
    parser = argparse.ArgumentParser(
        description="KRunner Semantic Search D-Bus Daemon (EmbeddingGemma 2 + SQLite-Vec)"
    )
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help="Path to custom config.toml file",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default=None,
        help="Override compute device",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging output",
    )

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    if args.device:
        config.device = args.device

    from krunner_semantic.embedder import configure_device_environment

    configure_device_environment(config.effective_device)

    try:
        asyncio.run(run_daemon(config))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
