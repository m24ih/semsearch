"""Unit tests for the real-time filesystem watcher and debounced auto-indexer."""

from pathlib import Path
import tempfile
import time

import pytest

from krunner_semantic.config import Config
from krunner_semantic.embedder import MockEmbedder
from krunner_semantic.indexer import SemanticIndexer
from krunner_semantic.storage import StorageManager
from krunner_semantic.watcher import DebouncedChangeHandler, FileSystemWatcher


def test_debounced_change_handler_callbacks():
    received: list[tuple[Path, str]] = []

    def callback(path: Path, action: str) -> None:
        received.append((path, action))

    handler = DebouncedChangeHandler(callback)

    from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent, FileMovedEvent

    handler.on_created(FileCreatedEvent("/tmp/test1.txt"))
    handler.on_modified(FileModifiedEvent("/tmp/test1.txt"))
    handler.on_deleted(FileDeletedEvent("/tmp/test2.txt"))
    handler.on_moved(FileMovedEvent("/tmp/test3.txt", "/tmp/test4.txt"))

    assert len(received) == 5
    assert received[0] == (Path("/tmp/test1.txt"), "upsert")
    assert received[1] == (Path("/tmp/test1.txt"), "upsert")
    assert received[2] == (Path("/tmp/test2.txt"), "delete")
    assert received[3] == (Path("/tmp/test3.txt"), "delete")
    assert received[4] == (Path("/tmp/test4.txt"), "upsert")


def test_watcher_queue_debounce_and_processing():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "test_watcher.db"
        storage = StorageManager(db_path)
        embedder = MockEmbedder()
        cfg = Config(db_path=db_path, watch_directories=[tmp_path])
        indexer = SemanticIndexer(config=cfg, storage=storage, embedder=embedder)

        # Set a fast 0.2s debounce for test
        watcher = FileSystemWatcher(indexer=indexer, config=cfg, debounce_seconds=0.2)

        test_file = tmp_path / "note.txt"
        test_file.write_text("Semantic search is great.")

        # Queue file
        watcher.queue_change(test_file, "upsert")
        assert watcher.pending_count() == 1

        # Immediately check: should not be processed yet because debounce is 0.2s
        processed = watcher.process_pending()
        assert processed == 0
        assert storage.count_files() == 0

        # Wait until debounce interval elapses
        time.sleep(0.25)
        processed = watcher.process_pending()
        assert processed == 1
        assert storage.count_files() == 1

        # Verify indexed content in storage
        indexed = storage.get_file(test_file)
        assert indexed is not None

        # Queue delete
        test_file.unlink()
        watcher.queue_change(test_file, "delete")
        time.sleep(0.25)
        processed_del = watcher.process_pending()
        assert processed_del == 1
        assert storage.count_files() == 0


def test_watcher_ignores_excluded_and_unsupported_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "test_ignore.db"
        storage = StorageManager(db_path)
        embedder = MockEmbedder()
        cfg = Config(db_path=db_path, watch_directories=[tmp_path])
        indexer = SemanticIndexer(config=cfg, storage=storage, embedder=embedder)

        watcher = FileSystemWatcher(indexer=indexer, config=cfg, debounce_seconds=0.1)

        # 1. Ignored directory (.git)
        git_file = tmp_path / ".git" / "config"
        watcher.queue_change(git_file, "upsert")
        assert watcher.pending_count() == 0

        # 2. Unsupported extension (.bin)
        bin_file = tmp_path / "binary.bin"
        watcher.queue_change(bin_file, "upsert")
        assert watcher.pending_count() == 0

        # 3. Hidden file with index_hidden_files=False
        hidden_file = tmp_path / ".hidden.txt"
        watcher.queue_change(hidden_file, "upsert")
        assert watcher.pending_count() == 0


def test_watcher_live_observer_integration():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_path = tmp_path / "test_live.db"
        storage = StorageManager(db_path)
        embedder = MockEmbedder()
        cfg = Config(db_path=db_path, watch_directories=[tmp_path])
        indexer = SemanticIndexer(config=cfg, storage=storage, embedder=embedder)

        # Fast debounce: 0.15s
        watcher = FileSystemWatcher(indexer=indexer, config=cfg, debounce_seconds=0.15)
        started = watcher.start()
        assert started is True
        assert watcher.is_running() is True

        try:
            # Create a file in the watched directory
            live_doc = tmp_path / "live_doc.md"
            live_doc.write_text("# Live Document\nContent detected automatically.")

            # Wait for filesystem event + debounce + worker processing
            deadline = time.time() + 4.0
            found = False
            while time.time() < deadline:
                if storage.count_files() > 0:
                    found = True
                    break
                time.sleep(0.1)

            assert found is True
            file_meta = storage.get_file(live_doc)
            assert file_meta is not None
        finally:
            watcher.stop()
            assert watcher.is_running() is False
