"""Tests for the KRunner Semantic Search CLI and D-Bus SearchJson interface."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from krunner_semantic.cli import (
    build_parser,
    format_plain_results,
    main,
    query_in_process,
    query_via_dbus,
)
from krunner_semantic.config import Config
from krunner_semantic.daemon import KRunnerInterface, SemanticRunner
from krunner_semantic.embedder import MockEmbedder
from krunner_semantic.storage import StorageManager, VECTOR_DIMENSION


class DummyQueryEmbedder:
    """Deterministic embedder for testing search matches."""

    def __init__(self, target_word: str = "quantum"):
        self.target_word = target_word.lower()

    def embed_query(self, query: str) -> list[float]:
        v = [0.0] * VECTOR_DIMENSION
        if self.target_word in query.lower():
            v[5] = 1.0
        return v

    def embed_text(self, text: str) -> list[float]:
        v = [0.0] * VECTOR_DIMENSION
        if self.target_word in text.lower():
            v[5] = 1.0
        return v


def test_cli_argument_parsing():
    """Verify CLI parser handles required and optional flags accurately."""
    parser = build_parser()

    # Minimal required query
    args = parser.parse_args(["-q", "hello world"])
    assert args.query == "hello world"
    assert args.limit == 10
    assert args.threshold is None
    assert args.json is False
    assert args.plain is False

    # Full options
    args = parser.parse_args([
        "--query", "deep learning",
        "--limit", "25",
        "--threshold", "0.75",
        "--json",
        "--plain",
        "--config", "/tmp/custom_config.toml",
    ])
    assert args.query == "deep learning"
    assert args.limit == 25
    assert args.threshold == 0.75
    assert args.json is True
    assert args.plain is True
    assert args.config == Path("/tmp/custom_config.toml")

    # Missing query raises SystemExit
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_format_plain_results():
    """Verify plain output formatting helper."""
    empty_str = format_plain_results([])
    assert "No matching documents found" in empty_str

    results = [
        {
            "file_path": "/home/user/doc.txt",
            "score": 0.852,
            "percentage": 85,
            "snippet": "Artificial intelligence concepts and applications.",
            "chunk_id": 1,
            "mtime": 1700000000.0,
        }
    ]
    formatted = format_plain_results(results)
    assert "[1] 85% (0.85) - /home/user/doc.txt" in formatted
    assert "Snippet: Artificial intelligence concepts" in formatted


def test_daemon_search_json_method():
    """Test SearchJson and search_json on KRunnerInterface / SemanticRunner."""
    assert KRunnerInterface is SemanticRunner

    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_runner.db"
        storage = StorageManager(db_file)
        cfg = Config(db_path=db_file, max_results=5, similarity_threshold=0.5)

        # Insert a test document and vector chunk
        doc = Path(tmpdir) / "quantum_computing.pdf"
        doc.write_text("Quantum supremacy experiment notes.")
        fid = storage.upsert_file(doc, mtime=123456.0, file_size=35)

        target_vec = [0.0] * VECTOR_DIMENSION
        target_vec[5] = 1.0
        storage.insert_chunks(fid, [(0, "Quantum supremacy experiment notes.", target_vec)])

        embedder = DummyQueryEmbedder(target_word="quantum")
        runner = KRunnerInterface(cfg, storage, embedder)

        # 1. Search for matching query
        json_res = runner.SearchJson("quantum", limit=5)
        data = json.loads(json_res)
        assert len(data) == 1
        item = data[0]
        assert item["file_path"] == str(doc)
        assert item["score"] >= 0.90
        assert item["percentage"] >= 90
        assert "Quantum supremacy" in item["snippet"]
        assert item["chunk_id"] > 0
        assert item["mtime"] == 123456.0

        # 2. Search for non-matching query
        non_match_res = runner.SearchJson("biology", limit=5)
        data_non_match = json.loads(non_match_res)
        assert len(data_non_match) == 0

        # 3. Empty query returns "[]"
        empty_res = runner.SearchJson("   ", limit=5)
        assert empty_res == "[]"

        # 4. Trigger prefix stripping works properly
        runner.config.trigger_prefix = "sem:"
        prefixed_res = runner.SearchJson("sem: quantum", limit=5)
        data_prefixed = json.loads(prefixed_res)
        assert len(data_prefixed) == 1

        storage.close()


def test_cli_fallback_direct_search(tmp_path: Path):
    """Test fallback in-process search functionality using temporary storage and MockEmbedder."""
    db_file = tmp_path / "cli_fallback.db"
    storage = StorageManager(db_file)
    cfg = Config(db_path=db_file, max_results=10, similarity_threshold=0.2)

    doc1 = tmp_path / "machine_learning.txt"
    doc1.write_text("Neural networks and machine learning algorithms.")
    fid1 = storage.upsert_file(doc1, mtime=100.0, file_size=48)

    embedder = MockEmbedder()
    vec1 = embedder.embed_text("Neural networks and machine learning algorithms.")
    storage.insert_chunks(fid1, [(0, "Neural networks and machine learning algorithms.", vec1)])

    # Search directly in-process
    results = query_in_process(
        query="Neural networks",
        limit=5,
        threshold=0.1,
        config=cfg,
        storage=storage,
        embedder=embedder,
    )

    assert len(results) >= 1
    assert results[0]["file_path"] == str(doc1)
    assert "Neural networks" in results[0]["snippet"]
    assert 0.0 <= results[0]["score"] <= 1.0

    # Test empty query returns empty list
    assert query_in_process("", config=cfg, storage=storage, embedder=embedder) == []

    storage.close()


def test_cli_main_dbus_success(capsys: pytest.CaptureFixture):
    """Test CLI main() when D-Bus call succeeds."""
    mock_dbus_results = [
        {
            "file_path": "/path/to/research.md",
            "score": 0.92,
            "percentage": 92,
            "snippet": "Transformers in natural language processing",
            "chunk_id": 1,
            "mtime": 1710000000.0,
        }
    ]

    with patch("krunner_semantic.cli.query_via_dbus", new_callable=AsyncMock) as mock_dbus:
        mock_dbus.return_value = mock_dbus_results

        # Human-readable plain output
        exit_code = main(["--query", "transformers", "--limit", "5"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "92% (0.92) - /path/to/research.md" in captured.out
        assert "Transformers in natural language" in captured.out

        # JSON output
        exit_code_json = main(["--query", "transformers", "--json"])
        assert exit_code_json == 0
        captured_json = capsys.readouterr()
        data = json.loads(captured_json.out)
        assert len(data) == 1
        assert data[0]["file_path"] == "/path/to/research.md"


def test_cli_main_dbus_failure_fallback(capsys: pytest.CaptureFixture, tmp_path: Path):
    """Test CLI main() gracefully falls back to in-process query when D-Bus fails."""
    db_file = tmp_path / "fallback_main.db"
    cfg = Config(db_path=db_file, max_results=5, similarity_threshold=0.1)

    storage = StorageManager(db_file)
    sample_file = tmp_path / "article.txt"
    sample_file.write_text("Robotics and computer vision systems")
    fid = storage.upsert_file(sample_file, mtime=200.0, file_size=36)

    embedder = DummyQueryEmbedder(target_word="robotics")
    vec = embedder.embed_text("Robotics and computer vision systems")
    storage.insert_chunks(fid, [(0, "Robotics and computer vision systems", vec)])
    storage.close()

    # Simulate D-Bus returning None (unreachable daemon)
    with patch("krunner_semantic.cli.query_via_dbus", new_callable=AsyncMock) as mock_dbus:
        mock_dbus.return_value = None
        with patch("krunner_semantic.cli.load_config", return_value=cfg):
            with patch("krunner_semantic.cli.create_embedder", return_value=embedder):
                exit_code = main(["--query", "robotics", "--json"])
                assert exit_code == 0
                captured = capsys.readouterr()
                data = json.loads(captured.out)
                assert len(data) == 1
                assert data[0]["file_path"] == str(sample_file)
                assert data[0]["percentage"] == 100
