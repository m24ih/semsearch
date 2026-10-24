"""Storage manager for document metadata and vector embeddings using SQLite and sqlite-vec."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Optional

import sqlite_vec

logger = logging.getLogger(__name__)

VECTOR_DIMENSION = 768

# Process-wide write lock to ensure thread safety across concurrent indexing workers
_DB_WRITE_LOCK = threading.RLock()


def sanitize_fts_query(query: str) -> str:
    """Sanitize and format raw user query for SQLite FTS5 MATCH clause.

    Extracts word tokens (supporting unicode characters) and builds an AND-joined
    prefix match expression (e.g. '"foo"* AND "bar"*') that cannot trigger FTS5
    syntax errors regardless of symbols, quotes, or punctuation.

    Args:
        query: Raw query text from user or KRunner.

    Returns:
        Safe FTS5 match query string, or empty string if no valid tokens found.
    """
    if not query or not query.strip():
        return ""

    tokens = re.findall(r"[\w]+", query, flags=re.UNICODE)
    if not tokens:
        return ""

    fts_tokens = [f'"{token}"*' for token in tokens if token]
    return " AND ".join(fts_tokens)


class StorageManager:
    """Manages SQLite storage for files, text chunks, and vector embeddings.

    Uses `sqlite-vec` virtual table (`vec0`) for fast nearest-neighbor (KNN)
    cosine similarity searches.
    """

    def __init__(self, db_path: Path | str) -> None:
        """Initialize and open the vector SQLite database.

        Args:
            db_path: Path to the SQLite database file. Parent directories
                will be created if they do not exist.
        """
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10.0,
        )
        self.conn.row_factory = sqlite3.Row

        # Load sqlite-vec extension
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)

        # Performance and integrity pragmas
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        self.conn.execute("PRAGMA busy_timeout = 5000;")

        self.init_db()

    def init_db(self) -> None:
        """Create the necessary tables and indexes if they do not exist."""
        with _DB_WRITE_LOCK, self.conn:
            # Files table: tracks indexed files and their metadata
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT UNIQUE NOT NULL,
                    mtime REAL NOT NULL,
                    file_size INTEGER NOT NULL,
                    last_indexed REAL NOT NULL
                );
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_files_path ON files(file_path);
            """)

            # Chunks table: stores document chunks linked to files
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text_content TEXT NOT NULL,
                    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
                );
            """)
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id);
            """)

            # Vector virtual table using sqlite-vec
            # Uses cosine distance metric (distance = 1.0 - cosine_similarity)
            self.conn.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                    chunk_id INTEGER PRIMARY KEY,
                    embedding float[{VECTOR_DIMENSION}] distance_metric=cosine
                );
            """)

            # Full-Text Search (FTS5) virtual table for BM25 keyword matching
            # Uses external content referencing the chunks table to avoid text duplication
            self.conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    text_content,
                    content='chunks',
                    content_rowid='id',
                    tokenize='unicode61 remove_diacritics 2'
                );
            """)

            # Auto-migration: populate FTS5 index if chunks table already has records
            try:
                fts_count_row = self.conn.execute("SELECT COUNT(*) AS cnt FROM chunks_fts").fetchone()
                chunks_count_row = self.conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
                if chunks_count_row and chunks_count_row["cnt"] > 0:
                    if not fts_count_row or fts_count_row["cnt"] == 0:
                        logger.info("Rebuilding FTS5 full-text index from existing chunks...")
                        self.conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild');")
            except Exception as fts_err:
                logger.warning("FTS5 table check or rebuild warning: %s", fts_err)

    def upsert_file(self, file_path: str | Path, mtime: float, file_size: int) -> int:
        """Insert or update a file record.

        Args:
            file_path: Absolute or relative path to the file.
            mtime: Last modification timestamp of the file.
            file_size: Size of the file in bytes.

        Returns:
            The integer file_id in the `files` table.
        """
        norm_path = str(Path(file_path).expanduser().resolve())
        now = time.time()

        with _DB_WRITE_LOCK, self.conn:
            cursor = self.conn.execute(
                """
                INSERT INTO files (file_path, mtime, file_size, last_indexed)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    mtime = excluded.mtime,
                    file_size = excluded.file_size,
                    last_indexed = excluded.last_indexed
                RETURNING id;
                """,
                (norm_path, float(mtime), int(file_size), now),
            )
            row = cursor.fetchone()
            if row is None:
                raise RuntimeError(f"Failed to upsert file: {norm_path}")
            return int(row["id"])

    def insert_chunks(
        self,
        file_id: int,
        chunks: list[tuple[int, str, list[float]]],
    ) -> None:
        """Insert text chunks and their 768-dimensional embeddings for a file.

        Existing chunks and embeddings for the given `file_id` are replaced
        to maintain index consistency.

        Args:
            file_id: The ID of the file from `files` table.
            chunks: A list of tuples `(chunk_index, text_content, embedding)`
                where `embedding` is a 768-element list of floats.
        """
        if not chunks:
            return

        with _DB_WRITE_LOCK, self.conn:
            # First remove existing vector entries and chunks for this file
            self.conn.execute(
                "DELETE FROM vec_chunks WHERE chunk_id IN (SELECT id FROM chunks WHERE file_id = ?)",
                (file_id,),
            )
            # Remove from FTS5 index before deleting from chunks table
            self.conn.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, text_content) "
                "SELECT 'delete', id, text_content FROM chunks WHERE file_id = ?",
                (file_id,),
            )
            self.conn.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))

            for chunk_index, text_content, embedding in chunks:
                if len(embedding) != VECTOR_DIMENSION:
                    raise ValueError(
                        f"Expected embedding dimension {VECTOR_DIMENSION}, got {len(embedding)}"
                    )

                cursor = self.conn.execute(
                    """
                    INSERT INTO chunks (file_id, chunk_index, text_content)
                    VALUES (?, ?, ?)
                    RETURNING id;
                    """,
                    (file_id, int(chunk_index), text_content),
                )
                chunk_id = int(cursor.fetchone()["id"])

                # Insert into FTS5 virtual table
                self.conn.execute(
                    "INSERT INTO chunks_fts (rowid, text_content) VALUES (?, ?)",
                    (chunk_id, text_content),
                )

                serialized_vector = sqlite_vec.serialize_float32(embedding)
                self.conn.execute(
                    "INSERT INTO vec_chunks (chunk_id, embedding) VALUES (?, ?)",
                    (chunk_id, serialized_vector),
                )

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        threshold: float = 0.55,
        deduplicate_files: bool = True,
        query_text: str | None = None,
    ) -> list[dict[str, Any]]:
        """Perform a hybrid semantic (vector KNN), full-text (FTS5 BM25), and filename search.

        Combines vector cosine similarity with SQLite FTS5 full-text keyword retrieval
        using Reciprocal Rank Fusion (RRF), along with instant lexical filename matching.

        Args:
            query_vector: 768-dimensional float embedding vector of the search query.
            limit: Maximum number of results to return.
            threshold: Minimum relevance score threshold (range 0.0 to 1.0).
            deduplicate_files: If True, returns only the best matching chunk per file.
            query_text: Optional raw text query for FTS5 BM25 and lexical filename matching.

        Returns:
            A list of dictionary records matching the search query, sorted by
            relevance score descending.
        """
        if len(query_vector) != VECTOR_DIMENSION:
            raise ValueError(
                f"Expected query vector dimension {VECTOR_DIMENSION}, got {len(query_vector)}"
            )

        if limit <= 0:
            return []

        fetch_k = max(limit * 4, 30)

        # 1. Lexical Filename Matching
        filename_scores: dict[str, float] = {}
        filename_chunk_info: dict[str, dict[str, Any]] = {}

        if query_text and len(query_text.strip()) >= 2:
            clean_token = query_text.strip().lower()
            tokens = [t for t in clean_token.split() if len(t) >= 2]
            try:
                # 1a. Exact substring in file path
                lex_cursor = self.conn.execute(
                    """
                    SELECT
                        f.id AS file_id,
                        f.file_path,
                        f.mtime,
                        f.file_size,
                        COALESCE(c.id, 0) AS chunk_id,
                        COALESCE(c.chunk_index, 0) AS chunk_index,
                        COALESCE(c.text_content, f.file_path) AS text_content
                    FROM files f
                    LEFT JOIN chunks c ON c.file_id = f.id AND c.chunk_index = 0
                    WHERE LOWER(f.file_path) LIKE ?
                    LIMIT ?
                    """,
                    (f"%{clean_token}%", limit),
                )
                for row in lex_cursor.fetchall():
                    f_path = row["file_path"]
                    if f_path not in filename_scores:
                        filename_scores[f_path] = 0.95
                        filename_chunk_info[f_path] = dict(row)

                # 1b. Multi-token match
                if len(tokens) > 1:
                    conditions = " AND ".join(["LOWER(f.file_path) LIKE ?" for _ in tokens])
                    params = [f"%{t}%" for t in tokens] + [limit]
                    multi_cursor = self.conn.execute(
                        f"""
                        SELECT
                            f.id AS file_id,
                            f.file_path,
                            f.mtime,
                            f.file_size,
                            COALESCE(c.id, 0) AS chunk_id,
                            COALESCE(c.chunk_index, 0) AS chunk_index,
                            COALESCE(c.text_content, f.file_path) AS text_content
                        FROM files f
                        LEFT JOIN chunks c ON c.file_id = f.id AND c.chunk_index = 0
                        WHERE {conditions}
                        LIMIT ?
                        """,
                        params,
                    )
                    for row in multi_cursor.fetchall():
                        f_path = row["file_path"]
                        if f_path not in filename_scores:
                            filename_scores[f_path] = 0.90
                            filename_chunk_info[f_path] = dict(row)

                # 1c. Individual token in basename
                if len(tokens) > 1:
                    for t in tokens:
                        if len(t) < 3 or t in ("movie", "film", "doc", "file", "text", "test", "note", "notes"):
                            continue
                        token_cursor = self.conn.execute(
                            """
                            SELECT
                                f.id AS file_id,
                                f.file_path,
                                f.mtime,
                                f.file_size,
                                COALESCE(c.id, 0) AS chunk_id,
                                COALESCE(c.chunk_index, 0) AS chunk_index,
                                COALESCE(c.text_content, f.file_path) AS text_content
                            FROM files f
                            LEFT JOIN chunks c ON c.file_id = f.id AND c.chunk_index = 0
                            WHERE LOWER(f.file_path) LIKE ?
                            LIMIT ?
                            """,
                            (f"%{t}%", limit),
                        )
                        for row in token_cursor.fetchall():
                            f_path = row["file_path"]
                            if f_path not in filename_scores:
                                is_in_filename = t in Path(f_path).name.lower()
                                filename_scores[f_path] = 0.90 if is_in_filename else 0.60
                                filename_chunk_info[f_path] = dict(row)
            except Exception as lex_exc:
                logger.warning("Lexical filename matching error: %s", lex_exc)

        # 2. Vector KNN Semantic Search
        serialized_q = sqlite_vec.serialize_float32(query_vector)
        vec_cursor = self.conn.execute(
            """
            SELECT
                v.chunk_id,
                v.distance,
                c.file_id,
                c.chunk_index,
                c.text_content,
                f.file_path,
                f.mtime,
                f.file_size
            FROM vec_chunks v
            JOIN chunks c ON c.id = v.chunk_id
            JOIN files f ON f.id = c.file_id
            WHERE v.embedding MATCH ? AND k = ?
            ORDER BY v.distance ASC
            """,
            (serialized_q, fetch_k),
        )
        vec_rows = vec_cursor.fetchall()

        # If query_text is not provided, perform pure vector search (backward compatibility)
        if not query_text or not query_text.strip():
            pure_vec_results: list[dict[str, Any]] = []
            seen_files: set[str] = set()
            for row in vec_rows:
                distance = float(row["distance"])
                similarity = max(0.0, min(1.0, 1.0 - distance))
                if similarity < threshold:
                    continue
                file_path = row["file_path"]
                if deduplicate_files:
                    if file_path in seen_files:
                        continue
                    seen_files.add(file_path)
                pure_vec_results.append({
                    "chunk_id": int(row["chunk_id"]),
                    "file_id": int(row["file_id"]),
                    "file_path": file_path,
                    "chunk_index": int(row["chunk_index"]),
                    "text": row["text_content"],
                    "score": round(similarity, 4),
                    "distance": round(distance, 4),
                    "mtime": float(row["mtime"]),
                    "file_size": int(row["file_size"]),
                })
                if len(pure_vec_results) >= limit:
                    break
            pure_vec_results.sort(key=lambda r: r["score"], reverse=True)
            return pure_vec_results

        # 3. FTS5 BM25 Full-Text Keyword Search
        bm25_matches: dict[int, dict[str, Any]] = {}
        bm25_ranks: dict[int, int] = {}
        sanitized_fts = sanitize_fts_query(query_text)

        if sanitized_fts:
            try:
                fts_cursor = self.conn.execute(
                    """
                    SELECT
                        c.id AS chunk_id,
                        c.file_id,
                        c.chunk_index,
                        c.text_content,
                        f.file_path,
                        f.mtime,
                        f.file_size,
                        bm25(chunks_fts) AS bm25_score
                    FROM chunks_fts fts
                    JOIN chunks c ON c.id = fts.rowid
                    JOIN files f ON f.id = c.file_id
                    WHERE chunks_fts MATCH ?
                    ORDER BY bm25_score ASC
                    LIMIT ?
                    """,
                    (sanitized_fts, fetch_k),
                )
                for rank_idx, row in enumerate(fts_cursor.fetchall(), start=1):
                    cid = int(row["chunk_id"])
                    bm25_ranks[cid] = rank_idx
                    bm25_matches[cid] = dict(row)
            except Exception as fts_err:
                logger.warning("FTS5 BM25 search warning: %s", fts_err)

        # 4. Map Vector Ranks and Similarities
        vec_matches: dict[int, dict[str, Any]] = {}
        vec_ranks: dict[int, int] = {}
        vec_sims: dict[int, float] = {}

        for rank_idx, row in enumerate(vec_rows, start=1):
            cid = int(row["chunk_id"])
            dist = float(row["distance"])
            sim = max(0.0, min(1.0, 1.0 - dist))
            vec_ranks[cid] = rank_idx
            vec_sims[cid] = sim
            vec_matches[cid] = dict(row)

        # 5. Hybrid RRF Fusion
        all_candidate_cids = set(vec_matches.keys()) | set(bm25_matches.keys())
        scored_candidates: list[dict[str, Any]] = []
        has_fts_hits = len(bm25_matches) > 0

        for cid in all_candidate_cids:
            row_data = vec_matches.get(cid) or bm25_matches.get(cid)
            if not row_data:
                continue

            f_path = row_data["file_path"]
            in_vec = cid in vec_ranks
            in_bm25 = cid in bm25_ranks
            v_rank = vec_ranks.get(cid, 0)
            b_rank = bm25_ranks.get(cid, 0)
            v_sim = vec_sims.get(cid, 0.0)

            if has_fts_hits:
                vec_term = (61.0 / (60.0 + v_rank)) if in_vec else 0.0
                bm25_term = (61.0 / (60.0 + b_rank)) if in_bm25 else 0.0
                rrf_score = 0.5 * vec_term + 0.5 * bm25_term
                # Combined score blends RRF with vector similarity
                combined_score = max(rrf_score, v_sim if (in_vec and in_bm25) else (v_sim * 0.7 if in_vec else 0.0))
            else:
                # If no FTS matches occurred in entire corpus, rely fully on vector similarity
                combined_score = v_sim

            # Apply filename boost if filename matches query words
            if f_path in filename_scores:
                combined_score = min(1.0, combined_score + 0.15)

            dist_val = float(row_data.get("distance", round(1.0 - combined_score, 4)))

            scored_candidates.append({
                "chunk_id": cid,
                "file_id": int(row_data["file_id"]),
                "file_path": f_path,
                "chunk_index": int(row_data["chunk_index"]),
                "text": row_data["text_content"],
                "score": round(combined_score, 4),
                "distance": round(dist_val, 4),
                "mtime": float(row_data["mtime"]),
                "file_size": int(row_data["file_size"]),
            })

        # Also add files that were matched only by filename and not present in chunk candidates
        seen_candidate_files = {c["file_path"] for c in scored_candidates}
        for f_path, fn_score in filename_scores.items():
            if f_path not in seen_candidate_files:
                fn_info = filename_chunk_info.get(f_path, {})
                scored_candidates.append({
                    "chunk_id": int(fn_info.get("chunk_id", 0)),
                    "file_id": int(fn_info.get("file_id", 0)),
                    "file_path": f_path,
                    "chunk_index": int(fn_info.get("chunk_index", 0)),
                    "text": fn_info.get("text_content", f_path),
                    "score": fn_score,
                    "distance": round(1.0 - fn_score, 4),
                    "mtime": float(fn_info.get("mtime", 0.0)),
                    "file_size": int(fn_info.get("file_size", 0)),
                })

        # Filter by threshold
        filtered = [c for c in scored_candidates if c["score"] >= threshold]

        # Deduplicate files (keep chunk with highest score per file)
        if deduplicate_files:
            best_per_file: dict[str, dict[str, Any]] = {}
            for item in filtered:
                fp = item["file_path"]
                if fp not in best_per_file or item["score"] > best_per_file[fp]["score"]:
                    best_per_file[fp] = item
            filtered = list(best_per_file.values())

        # Sort descending by score
        filtered.sort(key=lambda r: r["score"], reverse=True)
        return filtered[:limit]

    def delete_file(self, file_path: str | Path) -> bool:
        """Delete a file and all its associated chunks and vector embeddings.

        Args:
            file_path: Path of the file to remove.

        Returns:
            True if the file was deleted, False if it was not found.
        """
        norm_path = str(Path(file_path).expanduser().resolve())

        with _DB_WRITE_LOCK, self.conn:
            row = self.conn.execute(
                "SELECT id FROM files WHERE file_path = ?",
                (norm_path,),
            ).fetchone()

            if not row:
                return False

            file_id = int(row["id"])

            # Delete embeddings from vec0 table
            self.conn.execute(
                "DELETE FROM vec_chunks WHERE chunk_id IN (SELECT id FROM chunks WHERE file_id = ?)",
                (file_id,),
            )

            # Remove from FTS5 index before deleting from chunks
            self.conn.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, text_content) "
                "SELECT 'delete', id, text_content FROM chunks WHERE file_id = ?",
                (file_id,),
            )

            # Deleting from files cascades to chunks
            self.conn.execute("DELETE FROM files WHERE id = ?", (file_id,))
            return True

    def get_file(self, file_path: str | Path) -> Optional[dict[str, Any]]:
        """Retrieve indexed metadata for a specific file.

        Args:
            file_path: Path of the file.

        Returns:
            Dictionary with file info or None if not indexed.
        """
        norm_path = str(Path(file_path).expanduser().resolve())
        row = self.conn.execute(
            "SELECT id, file_path, mtime, file_size, last_indexed FROM files WHERE file_path = ?",
            (norm_path,),
        ).fetchone()

        if not row:
            return None

        return {
            "id": int(row["id"]),
            "file_path": row["file_path"],
            "mtime": float(row["mtime"]),
            "file_size": int(row["file_size"]),
            "last_indexed": float(row["last_indexed"]),
        }

    def get_all_files(self) -> list[dict[str, Any]]:
        """Retrieve all currently indexed files.

        Returns:
            List of file dictionaries.
        """
        rows = self.conn.execute(
            "SELECT id, file_path, mtime, file_size, last_indexed FROM files ORDER BY id ASC"
        ).fetchall()

        return [
            {
                "id": int(row["id"]),
                "file_path": row["file_path"],
                "mtime": float(row["mtime"]),
                "file_size": int(row["file_size"]),
                "last_indexed": float(row["last_indexed"]),
            }
            for row in rows
        ]

    def count_files(self) -> int:
        """Return the total number of indexed files."""
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM files").fetchone()
        return int(row["cnt"]) if row else 0

    def count_chunks(self) -> int:
        """Return the total number of indexed chunks."""
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        return int(row["cnt"]) if row else 0

    def close(self) -> None:
        """Close the database connection."""
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self) -> StorageManager:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
