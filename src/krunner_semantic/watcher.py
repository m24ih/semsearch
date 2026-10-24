"""Real-time filesystem monitoring and debounced auto-indexing for KRunner Semantic Search."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
import time
from typing import Callable, Optional

from watchdog.events import (
    FileSystemEvent,
    FileSystemEventHandler,
)
from watchdog.observers import Observer

from krunner_semantic.config import Config
from krunner_semantic.indexer import IGNORED_DIRS, SemanticIndexer

logger = logging.getLogger(__name__)


class DebouncedChangeHandler(FileSystemEventHandler):
    """Handles raw watchdog filesystem events and forwards non-directory changes."""

    def __init__(self, queue_change_callback: Callable[[Path, str], None]) -> None:
        super().__init__()
        self._callback = queue_change_callback

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._callback(Path(event.src_path), "upsert")

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._callback(Path(event.src_path), "upsert")

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._callback(Path(event.src_path), "delete")

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._callback(Path(event.src_path), "delete")
            dest_path = getattr(event, "dest_path", None)
            if dest_path:
                self._callback(Path(dest_path), "upsert")


class FileSystemWatcher:
    """Monitors configured directories for file changes and triggers debounced re-indexing."""

    def __init__(
        self,
        indexer: SemanticIndexer,
        config: Optional[Config] = None,
        debounce_seconds: float = 3.0,
    ) -> None:
        """Initialize the real-time filesystem watcher.

        Args:
            indexer: Active SemanticIndexer instance.
            config: Optional Config instance; defaults to indexer.config.
            debounce_seconds: Seconds to wait after the last change before processing.
        """
        self.indexer = indexer
        self.config = config or indexer.config
        self.debounce_seconds = max(0.1, debounce_seconds)

        self._observer: Optional[Observer] = None
        # Map path -> (due_timestamp, action: "upsert" | "delete")
        self._pending_events: dict[Path, tuple[float, str]] = {}
        self._lock = threading.Lock()
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def is_running(self) -> bool:
        """Return True if the background observer and worker thread are active."""
        return self._running and self._observer is not None

    def pending_count(self) -> int:
        """Return the number of files currently waiting in the debounced queue."""
        with self._lock:
            return len(self._pending_events)

    def should_ignore(self, path: Path, action: str = "upsert") -> bool:
        """Check if a path should be ignored from monitoring and indexing."""
        try:
            parts = path.parts
        except Exception:
            return True

        # Check ignored directory names
        for part in parts:
            if part in IGNORED_DIRS:
                return True

        # Check hidden files and folders
        if not self.config.index_hidden_files:
            for part in parts:
                if part.startswith(".") and part != "." and part != "..":
                    return True

        # Check custom and preset regex exclusion patterns
        if self.indexer.is_excluded(path) or self.indexer.is_excluded(path.name):
            return True

        # For upserts, ensure we have an extractor for this file type
        if action == "upsert":
            if not self.indexer.registry.can_extract(path):
                return True

        return False

    def queue_change(self, path: Path, action: str = "upsert") -> None:
        """Queue a file path for debounced indexing or removal."""
        resolved = path.expanduser().resolve()

        if self.should_ignore(resolved, action=action):
            return

        due_time = time.time() + self.debounce_seconds
        with self._lock:
            self._pending_events[resolved] = (due_time, action)
            logger.debug(
                "Queued '%s' for %s (due in %.2fs, total pending: %d)",
                resolved.name,
                action,
                self.debounce_seconds,
                len(self._pending_events),
            )

    def process_pending(self) -> int:
        """Scan the debounced queue and execute indexing for all due files.

        Returns:
            The number of files processed in this cycle.
        """
        now = time.time()
        due_items: list[tuple[Path, str]] = []

        with self._lock:
            for path, (due_time, action) in list(self._pending_events.items()):
                if now >= due_time:
                    due_items.append((path, action))
                    del self._pending_events[path]

        if not due_items:
            return 0

        processed_count = 0
        for path, action in due_items:
            try:
                if action == "delete":
                    logger.info("Live Watcher: Removing deleted file '%s'", path)
                    self.indexer.storage.delete_file(path)
                    processed_count += 1
                elif action == "upsert":
                    if not path.exists():
                        logger.info("Live Watcher: File no longer exists, deleting '%s'", path)
                        self.indexer.storage.delete_file(path)
                    else:
                        logger.info("Live Watcher: Re-indexing updated file '%s'", path)
                        self.indexer.index_file(path)
                    processed_count += 1
            except Exception as exc:
                logger.warning("Live Watcher: Error processing '%s' (%s): %s", path, action, exc)

        return processed_count

    def _worker_loop(self) -> None:
        """Background worker thread that periodically flushes due debounced files."""
        # Lower CPU priority for background indexing
        try:
            os.nice(10)
        except (AttributeError, OSError):
            pass

        logger.info("Live Watcher background worker thread started.")
        while not self._stop_event.is_set():
            try:
                self.process_pending()
            except Exception as loop_err:
                logger.error("Live Watcher worker loop exception: %s", loop_err)

            # Sleep in small increments to be responsive to stop_event
            self._stop_event.wait(timeout=0.2)

        logger.info("Live Watcher background worker thread stopped.")

    def start(self) -> bool:
        """Start the watchdog directory observer and background worker thread.

        Returns:
            True if started successfully, False if already running or failed.
        """
        if self._running:
            return False

        self._stop_event.clear()
        handler = DebouncedChangeHandler(self.queue_change)
        observer = Observer()

        scheduled_any = False
        for watch_dir in self.config.watch_directories:
            resolved_dir = watch_dir.expanduser().resolve()
            if resolved_dir.is_dir():
                try:
                    observer.schedule(handler, str(resolved_dir), recursive=True)
                    scheduled_any = True
                    logger.info("Live Watcher: Monitoring directory '%s'", resolved_dir)
                except Exception as sched_err:
                    logger.warning("Live Watcher: Failed to schedule '%s': %s", resolved_dir, sched_err)

        if not scheduled_any:
            logger.warning("Live Watcher: No valid watch directories found.")

        try:
            observer.start()
            self._observer = observer
            self._running = True

            worker = threading.Thread(
                target=self._worker_loop,
                name="krunner-watcher-worker",
                daemon=True,
            )
            worker.start()
            self._worker_thread = worker
            logger.info("Live Watcher active.")
            return True
        except Exception as start_err:
            logger.error("Live Watcher: Failed to start observer: %s", start_err)
            self._running = False
            return False

    def stop(self) -> None:
        """Stop the watchdog observer and worker thread."""
        if not self._running:
            return

        logger.info("Live Watcher: Stopping...")
        self._running = False
        self._stop_event.set()

        if self._observer:
            try:
                self._observer.stop()
                self._observer.join(timeout=2.0)
            except Exception as obs_err:
                logger.debug("Error stopping observer: %s", obs_err)
            self._observer = None

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

        logger.info("Live Watcher stopped.")
