"""Command Line Interface (CLI) for KRunner Semantic Search.

Allows performing semantic queries via D-Bus fast IPC if the daemon is running,
or gracefully falling back to in-process querying via StorageManager and embedder.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

from krunner_semantic.config import Config, load_config
from krunner_semantic.embedder import GemmaEmbedder, MockEmbedder, create_embedder
from krunner_semantic.storage import StorageManager

logger = logging.getLogger("krunner_semantic.cli")

DBUS_SERVICE_NAME = "org.kde.krunner_semantic"
DBUS_OBJECT_PATH = "/org/kde/krunner_semantic"
DBUS_INTERFACE_NAME = "org.kde.krunner1"


async def query_via_dbus(
    query: str,
    limit: int = 10,
    timeout: float = 3.0,
) -> Optional[list[dict[str, Any]]]:
    """Query the semantic search daemon using D-Bus IPC.

    Args:
        query: Search query text.
        limit: Maximum number of results.
        timeout: Maximum seconds to wait for D-Bus response.

    Returns:
        List of result dictionaries if successful, None if D-Bus is unreachable or failed.
    """
    try:
        from dbus_next.aio import MessageBus
        from dbus_next.constants import MessageType
        from dbus_next.message import Message

        bus = await MessageBus().connect()
        try:
            msg = Message(
                destination=DBUS_SERVICE_NAME,
                path=DBUS_OBJECT_PATH,
                interface=DBUS_INTERFACE_NAME,
                member="SearchJson",
                signature="si",
                body=[query, limit],
            )
            reply = await asyncio.wait_for(bus.call(msg), timeout=timeout)
            if reply.message_type == MessageType.METHOD_RETURN and reply.body:
                raw_json = reply.body[0]
                if isinstance(raw_json, str):
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, list):
                        return parsed
            return None
        finally:
            bus.disconnect()
    except Exception as exc:
        logger.debug("D-Bus IPC query failed: %s", exc)
        return None


def query_in_process(
    query: str,
    limit: int = 10,
    threshold: Optional[float] = None,
    config: Optional[Config] = None,
    storage: Optional[StorageManager] = None,
    embedder: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Execute query in-process against storage directly (fallback mode).

    Args:
        query: Search query text.
        limit: Maximum number of results.
        threshold: Optional similarity threshold. If None, uses config or embedder defaults.
        config: Configuration instance.
        storage: StorageManager instance.
        embedder: Embedder instance (e.g. GemmaEmbedder or MockEmbedder).

    Returns:
        List of result dictionaries.
    """
    cfg = config or load_config()

    raw_query = query.strip()
    if not raw_query:
        return []

    prefix = cfg.trigger_prefix.strip()
    clean_query = raw_query
    if prefix:
        if raw_query.lower().startswith(prefix.lower()):
            clean_query = raw_query[len(prefix):].strip()
        elif prefix.endswith(":") and raw_query.lower().startswith(prefix[:-1].lower() + " "):
            clean_query = raw_query[len(prefix[:-1]):].strip()

    if not clean_query:
        return []

    # Initialize embedder if not provided
    if embedder is None:
        try:
            embedder = create_embedder(
                model_path=cfg.model_path,
                device=cfg.effective_device,
                fallback_to_mock=True,
            )
        except Exception as exc:
            logger.debug("Failed creating embedder with create_embedder: %s", exc)
            try:
                embedder = GemmaEmbedder(
                    model_path=cfg.model_path,
                    device=cfg.effective_device,
                    fallback_to_mock=True,
                )
            except Exception:
                embedder = MockEmbedder()

    # Generate query embedding
    query_vec: Optional[list[float]] = None
    if hasattr(embedder, "embed_query"):
        query_vec = embedder.embed_query(clean_query)
    elif hasattr(embedder, "embed_text"):
        query_vec = embedder.embed_text(clean_query)
    elif hasattr(embedder, "embed"):
        query_vec = embedder.embed(clean_query)
    elif callable(embedder):
        query_vec = embedder(clean_query)

    if query_vec is None:
        return []

    # Initialize storage if not provided
    close_storage = False
    if storage is None:
        storage = StorageManager(cfg.db_path)
        close_storage = True

    try:
        effective_threshold = threshold if threshold is not None else cfg.similarity_threshold
        if threshold is None and embedder and (
            getattr(embedder, "is_mock", False)
            or embedder.__class__.__name__ == "MockEmbedder"
        ):
            effective_threshold = min(effective_threshold, 0.10)

        results = storage.search(
            query_vector=query_vec,
            limit=limit if limit > 0 else cfg.max_results,
            threshold=effective_threshold,
            deduplicate_files=True,
            query_text=clean_query,
        )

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
        return output_items
    finally:
        if close_storage:
            storage.close()


def format_plain_results(results: list[dict[str, Any]]) -> str:
    """Format search results into a clean, human-readable representation.

    Args:
        results: List of search result dictionaries.

    Returns:
        Formatted human-readable string.
    """
    if not results:
        return "No matching documents found."

    lines = []
    for idx, item in enumerate(results, start=1):
        score = item.get("score", 0.0)
        percentage = item.get("percentage", int(round(score * 100)))
        file_path = item.get("file_path", "")
        snippet = item.get("snippet", "")
        lines.append(f"[{idx}] {percentage}% ({score:.2f}) - {file_path}")
        if snippet:
            lines.append(f"    Snippet: {snippet}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="krunner-semantic-search",
        description="Fast semantic search query CLI for KRunner Semantic Search.",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        required=True,
        help="Search query text",
    )
    parser.add_argument(
        "--limit",
        "-l",
        type=int,
        default=10,
        help="Maximum number of results to return (default: 10)",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=None,
        help="Similarity score threshold (0.0 - 1.0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON array to stdout",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Output human-readable formatted list (default)",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help="Optional custom configuration file path",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    query = args.query.strip()
    if not query:
        if args.json:
            print("[]")
        else:
            print("No query provided.")
        return 0

    # 1. First attempt fast IPC via D-Bus
    results: Optional[list[dict[str, Any]]] = None
    try:
        results = asyncio.run(query_via_dbus(query=query, limit=args.limit))
    except Exception as exc:
        logger.debug("D-Bus query execution error: %s", exc)

    # 2. If D-Bus call returned results and threshold was specified, filter by threshold
    if results is not None and args.threshold is not None:
        results = [r for r in results if r.get("score", 0.0) >= args.threshold]

    # 3. Graceful fallback to in-process query if D-Bus is unreachable or failed
    if results is None:
        cfg = load_config(args.config)
        results = query_in_process(
            query=query,
            limit=args.limit,
            threshold=args.threshold,
            config=cfg,
        )

    # 4. Output results
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_plain_results(results))

    return 0


if __name__ == "__main__":
    sys.exit(main())
