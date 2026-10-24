"""Unit tests for SQLite FTS5 (BM25) and SQLite-Vec hybrid search with RRF."""

from pathlib import Path
import tempfile

import pytest

from krunner_semantic.storage import (
    StorageManager,
    VECTOR_DIMENSION,
    sanitize_fts_query,
)


def test_sanitize_fts_query():
    # Empty and whitespace
    assert sanitize_fts_query("") == ""
    assert sanitize_fts_query("   ") == ""

    # Standard query
    assert sanitize_fts_query("hello world") == '"hello"* AND "world"*'

    # Special characters and punctuation stripped/sanitized
    assert sanitize_fts_query("def calculate_tax(amount):") == '"def"* AND "calculate_tax"* AND "amount"*'
    assert sanitize_fts_query("foo:bar AND NOT (baz)") == '"foo"* AND "bar"* AND "AND"* AND "NOT"* AND "baz"*'

    # Unicode / Turkish characters
    assert sanitize_fts_query("ayarlar ve özellikler") == '"ayarlar"* AND "ve"* AND "özellikler"*'


def test_storage_fts5_schema_and_migration():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_migration.db"

        # 1. Initialize storage and verify chunks_fts exists
        with StorageManager(db_file) as storage:
            cursor = storage.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='chunks_fts';"
            )
            assert cursor.fetchone() is not None


def test_storage_fts5_crud_and_sync():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_fts_crud.db"
        with StorageManager(db_file) as storage:
            # 1. Upsert a file
            file1 = Path(tmpdir) / "code.py"
            file1.write_text("def find_optimal_trajectory(): pass")
            fid = storage.upsert_file(file1, mtime=100.0, file_size=35)

            vec = [0.0] * VECTOR_DIMENSION
            vec[0] = 1.0

            # 2. Insert chunk
            storage.insert_chunks(fid, [(0, "def find_optimal_trajectory(): pass", vec)])

            # Verify chunk is in FTS5
            fts_rows = storage.conn.execute(
                "SELECT rowid, text_content FROM chunks_fts WHERE chunks_fts MATCH 'trajectory';"
            ).fetchall()
            assert len(fts_rows) == 1
            assert "find_optimal_trajectory" in fts_rows[0]["text_content"]

            # 3. Update chunks (re-insert)
            storage.insert_chunks(fid, [(0, "updated rocket science trajectory", vec)])
            fts_rows_after = storage.conn.execute(
                "SELECT rowid, text_content FROM chunks_fts WHERE chunks_fts MATCH 'rocket';"
            ).fetchall()
            assert len(fts_rows_after) == 1
            assert "rocket science" in fts_rows_after[0]["text_content"]

            # Old content should not match
            fts_old = storage.conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'optimal';"
            ).fetchall()
            assert len(fts_old) == 0

            # 4. Delete file
            storage.delete_file(file1)
            fts_deleted = storage.conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'rocket';"
            ).fetchall()
            assert len(fts_deleted) == 0


def test_storage_hybrid_search_bm25_and_vector():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "test_hybrid.db"
        with StorageManager(db_file) as storage:
            # File 1: Has specific error code 'ERR_9901_OVERFLOW', orthogonal vector
            f1 = Path(tmpdir) / "log.txt"
            f1.write_text("Fatal crash: ERR_9901_OVERFLOW in subsystem")
            fid1 = storage.upsert_file(f1, mtime=10.0, file_size=40)
            vec1 = [0.0] * VECTOR_DIMENSION
            vec1[0] = 1.0
            storage.insert_chunks(fid1, [(0, "Fatal crash: ERR_9901_OVERFLOW in subsystem", vec1)])

            # File 2: Has vector similarity to query_vec, but no matching keyword
            f2 = Path(tmpdir) / "notes.txt"
            f2.write_text("General guidance for debugging application issues")
            fid2 = storage.upsert_file(f2, mtime=20.0, file_size=50)
            vec2 = [0.0] * VECTOR_DIMENSION
            vec2[1] = 1.0
            storage.insert_chunks(fid2, [(0, "General guidance for debugging application issues", vec2)])

            # Query A: Searching for exact code "ERR_9901_OVERFLOW"
            # query_vector is orthogonal to both vec1 and vec2, but BM25 matches File 1 exactly
            vec_unrelated = [0.0] * VECTOR_DIMENSION
            vec_unrelated[2] = 1.0
            results_bm25 = storage.search(
                query_vector=vec_unrelated,
                limit=5,
                threshold=0.40,
                query_text="ERR_9901_OVERFLOW",
            )
            assert len(results_bm25) > 0
            assert results_bm25[0]["file_path"] == str(f1.resolve())
            assert "ERR_9901_OVERFLOW" in results_bm25[0]["text"]

            # Query B: Pure semantic query with query_vector matching vec1
            # query_text does not match any words in File 1 or 2
            results_sem = storage.search(
                query_vector=vec1,
                limit=5,
                threshold=0.40,
                query_text="unrelated keywordxyz",
            )
            assert len(results_sem) > 0
            assert results_sem[0]["file_path"] == str(f1.resolve())

            # Query C: Pure vector query (query_text is None)
            results_pure_vec = storage.search(
                query_vector=vec1,
                limit=5,
                threshold=0.40,
                query_text=None,
            )
            assert len(results_pure_vec) > 0
            assert results_pure_vec[0]["file_path"] == str(f1.resolve())
            assert results_pure_vec[0]["score"] >= 0.99
