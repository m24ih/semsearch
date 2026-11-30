use crate::config::VECTOR_DIM;
use anyhow::Result;
use half::f16;
use rayon::prelude::*;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileKind {
    Obsidian,
    Image,
    Video,
    Audio,
    Pdf,
    Document,
    Code,
}

impl FileKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            FileKind::Obsidian => "obsidian",
            FileKind::Image => "image",
            FileKind::Video => "video",
            FileKind::Audio => "audio",
            FileKind::Pdf => "pdf",
            FileKind::Document => "document",
            FileKind::Code => "code",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "obsidian" => FileKind::Obsidian,
            "image" => FileKind::Image,
            "video" => FileKind::Video,
            "audio" => FileKind::Audio,
            "pdf" => FileKind::Pdf,
            "code" => FileKind::Code,
            _ => FileKind::Document,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SegmentKind {
    Heading,
    Chunk,
    Image,
    Ocr,
    Frame,
    Audio,
    Page,
}

impl SegmentKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SegmentKind::Heading => "heading",
            SegmentKind::Chunk => "chunk",
            SegmentKind::Image => "image",
            SegmentKind::Ocr => "ocr",
            SegmentKind::Frame => "frame",
            SegmentKind::Audio => "audio",
            SegmentKind::Page => "page",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SegmentInput {
    pub kind: SegmentKind,
    pub modality: String,
    pub loc: Option<f64>,
    pub loc_end: Option<f64>,
    pub excerpt: String,
    pub meta_text: String,
    pub thumb_path: Option<String>,
    pub vec: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub file_id: i64,
    pub segment_id: i64,
    pub path: String,
    pub file_name: String,
    pub kind: FileKind,
    pub segment_kind: String,
    pub modality: String,
    pub score: f64,
    pub cosine: Option<f64>,
    pub z_score: Option<f64>,
    pub strong: bool,
    pub loc: Option<f64>,
    pub loc_end: Option<f64>,
    pub excerpt: String,
    pub thumb_path: Option<String>,
    pub vault_name: Option<String>,
    pub open_uri: Option<String>,
    pub mtime: i64,
    pub size: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    pub query: String,
    pub results: Vec<SearchHit>,
    pub strong_count: usize,
    pub weak_count: usize,
    pub took_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoreStats {
    pub total_files: usize,
    pub total_segments: usize,
    pub error_files: usize,
    pub db_size_bytes: u64,
    pub by_kind: HashMap<String, usize>,
}

pub struct Storage {
    db_path: PathBuf,
    write_lock: Mutex<()>,
}

impl Storage {
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let store = Self {
            db_path: db_path.to_path_buf(),
            write_lock: Mutex::new(()),
        };
        store.init_schema()?;
        Ok(store)
    }

    fn connect(&self) -> Result<Connection> {
        let conn = Connection::open(&self.db_path)?;
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA mmap_size = 268435456;
             PRAGMA busy_timeout = 5000;",
        )?;
        Ok(conn)
    }

    fn init_schema(&self) -> Result<()> {
        let _g = self.write_lock.lock().unwrap();
        let conn = self.connect()?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT UNIQUE NOT NULL,
                kind TEXT NOT NULL,
                mtime INTEGER NOT NULL,
                size INTEGER NOT NULL,
                sha256 TEXT,
                status TEXT NOT NULL DEFAULT 'ok',
                error_msg TEXT,
                vault_name TEXT,
                info_json TEXT,
                updated_at INTEGER NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_files_path ON files(path);
             CREATE INDEX IF NOT EXISTS idx_files_kind ON files(kind);
             CREATE TABLE IF NOT EXISTS segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,
                modality TEXT NOT NULL,
                loc REAL,
                loc_end REAL,
                excerpt TEXT NOT NULL,
                thumb_path TEXT,
                vec BLOB
             );
             CREATE INDEX IF NOT EXISTS idx_segments_file ON segments(file_id);
             CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
                excerpt,
                file_name,
                meta_text,
                tokenize='unicode61 remove_diacritics 2'
             );",
        )?;
        Ok(())
    }

    pub fn is_unchanged(&self, path: &Path, mtime: i64, size: i64) -> Result<bool> {
        let conn = self.connect()?;
        let row: Option<(i64, i64, String)> = conn
            .query_row(
                "SELECT mtime, size, status FROM files WHERE path = ?1",
                params![path.to_string_lossy()],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        Ok(matches!(row, Some((m, s, st)) if m == mtime && s == size && st == "ok"))
    }

    pub fn upsert_file_segments(
        &self,
        path: &Path,
        kind: FileKind,
        mtime: i64,
        size: i64,
        sha256: Option<&str>,
        vault_name: Option<&str>,
        info_json: Option<&str>,
        segments: &[SegmentInput],
    ) -> Result<i64> {
        let _g = self.write_lock.lock().unwrap();
        let mut conn = self.connect()?;
        let tx = conn.transaction()?;
        let now = now_unix();
        let path_str = path.to_string_lossy().to_string();
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();

        tx.execute(
            "INSERT INTO files (path, kind, mtime, size, sha256, status, error_msg, vault_name, info_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 'ok', NULL, ?6, ?7, ?8)
             ON CONFLICT(path) DO UPDATE SET
                kind = excluded.kind,
                mtime = excluded.mtime,
                size = excluded.size,
                sha256 = excluded.sha256,
                status = 'ok',
                error_msg = NULL,
                vault_name = excluded.vault_name,
                info_json = excluded.info_json,
                updated_at = excluded.updated_at",
            params![path_str, kind.as_str(), mtime, size, sha256, vault_name, info_json, now],
        )?;

        let file_id: i64 = tx.query_row(
            "SELECT id FROM files WHERE path = ?1",
            params![path_str],
            |r| r.get(0),
        )?;

        tx.execute(
            "DELETE FROM segments_fts WHERE rowid IN (SELECT id FROM segments WHERE file_id = ?1)",
            params![file_id],
        )?;
        tx.execute("DELETE FROM segments WHERE file_id = ?1", params![file_id])?;

        for seg in segments {
            let blob = seg.vec.as_ref().map(|v| encode_f16(v));
            tx.execute(
                "INSERT INTO segments (file_id, kind, modality, loc, loc_end, excerpt, thumb_path, vec)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    file_id,
                    seg.kind.as_str(),
                    seg.modality,
                    seg.loc,
                    seg.loc_end,
                    seg.excerpt,
                    seg.thumb_path,
                    blob
                ],
            )?;
            let seg_id = tx.last_insert_rowid();
            tx.execute(
                "INSERT INTO segments_fts (rowid, excerpt, file_name, meta_text) VALUES (?1, ?2, ?3, ?4)",
                params![seg_id, seg.excerpt, file_name, seg.meta_text],
            )?;
        }

        tx.commit()?;
        Ok(file_id)
    }

    pub fn mark_file_error(&self, path: &Path, kind: FileKind, mtime: i64, size: i64, err: &str) -> Result<()> {
        let _g = self.write_lock.lock().unwrap();
        let conn = self.connect()?;
        let now = now_unix();
        conn.execute(
            "INSERT INTO files (path, kind, mtime, size, status, error_msg, updated_at)
             VALUES (?1, ?2, ?3, ?4, 'error', ?5, ?6)
             ON CONFLICT(path) DO UPDATE SET
                kind = excluded.kind,
                mtime = excluded.mtime,
                size = excluded.size,
                status = 'error',
                error_msg = excluded.error_msg,
                updated_at = excluded.updated_at",
            params![path.to_string_lossy(), kind.as_str(), mtime, size, err, now],
        )?;
        Ok(())
    }

    pub fn delete_missing_under(&self, root: &Path, active_paths: &std::collections::HashSet<String>) -> Result<usize> {
        let _g = self.write_lock.lock().unwrap();
        let mut conn = self.connect()?;
        let prefix = format!("{}/", root.to_string_lossy().trim_end_matches('/'));
        let mut to_delete = Vec::new();
        {
            let mut stmt = conn.prepare("SELECT id, path FROM files WHERE path LIKE ?1")?;
            let mut rows = stmt.query(params![format!("{}%", prefix)])?;
            while let Some(r) = rows.next()? {
                let id: i64 = r.get(0)?;
                let p: String = r.get(1)?;
                if !active_paths.contains(&p) {
                    to_delete.push(id);
                }
            }
        }
        let count = to_delete.len();
        if count > 0 {
            let tx = conn.transaction()?;
            for id in to_delete {
                tx.execute(
                    "DELETE FROM segments_fts WHERE rowid IN (SELECT id FROM segments WHERE file_id = ?1)",
                    params![id],
                )?;
                tx.execute("DELETE FROM files WHERE id = ?1", params![id])?;
            }
            tx.commit()?;
        }
        Ok(count)
    }

    pub fn stats(&self) -> Result<StoreStats> {
        let conn = self.connect()?;
        let total_files: usize = conn.query_row("SELECT COUNT(*) FROM files WHERE status = 'ok'", [], |r| r.get(0))?;
        let error_files: usize = conn.query_row("SELECT COUNT(*) FROM files WHERE status = 'error'", [], |r| r.get(0))?;
        let total_segments: usize = conn.query_row("SELECT COUNT(*) FROM segments", [], |r| r.get(0))?;
        let mut by_kind = HashMap::new();
        let mut stmt = conn.prepare("SELECT kind, COUNT(*) FROM files WHERE status = 'ok' GROUP BY kind")?;
        let mut rows = stmt.query([])?;
        while let Some(r) = rows.next()? {
            let k: String = r.get(0)?;
            let c: usize = r.get(1)?;
            by_kind.insert(k, c);
        }
        let db_size_bytes = std::fs::metadata(&self.db_path).map(|m| m.len()).unwrap_or(0);
        Ok(StoreStats {
            total_files,
            total_segments,
            error_files,
            db_size_bytes,
            by_kind,
        })
    }
}

#[derive(Clone)]
struct CachedRow {
    segment_id: i64,
    file_id: i64,
    kind: FileKind,
}

struct VectorCache {
    rows: Vec<CachedRow>,
    vectors_f16: Vec<u16>,
}

pub struct Searcher {
    storage: Arc<Storage>,
    cache: Mutex<Option<VectorCache>>,
}

impl Searcher {
    pub fn new(storage: Arc<Storage>) -> Self {
        Self {
            storage,
            cache: Mutex::new(None),
        }
    }

    pub fn invalidate(&self) {
        *self.cache.lock().unwrap() = None;
    }

    pub fn release_vectors(&self) {
        *self.cache.lock().unwrap() = None;
    }

    fn ensure_loaded(&self) -> Result<()> {
        let mut guard = self.cache.lock().unwrap();
        if guard.is_some() {
            return Ok(());
        }
        let conn = self.storage.connect()?;
        let mut stmt = conn.prepare(
            "SELECT s.id, s.file_id, f.kind, s.vec
             FROM segments s
             JOIN files f ON f.id = s.file_id
             WHERE s.vec IS NOT NULL AND f.status = 'ok'",
        )?;
        let mut rows = Vec::new();
        let mut vectors_f16 = Vec::new();
        let mut qrows = stmt.query([])?;
        while let Some(r) = qrows.next()? {
            let blob: Vec<u8> = r.get(3)?;
            if blob.len() != VECTOR_DIM * 2 {
                continue;
            }
            rows.push(CachedRow {
                segment_id: r.get(0)?,
                file_id: r.get(1)?,
                kind: FileKind::from_str(&r.get::<_, String>(2)?),
            });
            for chunk in blob.chunks_exact(2) {
                vectors_f16.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        *guard = Some(VectorCache { rows, vectors_f16 });
        Ok(())
    }

    pub fn search(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        kind_filter: Option<FileKind>,
        limit: usize,
    ) -> Result<SearchResponse> {
        let start = std::time::Instant::now();
        let mut fts_ranks: HashMap<i64, usize> = HashMap::new();
        let conn = self.storage.connect()?;

        // 1. FTS5 BM25 exact keyword search
        if let Some(fts_q) = sanitize_fts_query(query) {
            if let Ok(mut stmt) = conn.prepare(
                "SELECT rowid FROM segments_fts WHERE segments_fts MATCH ?1 ORDER BY bm25(segments_fts) ASC LIMIT 100",
            ) {
                if let Ok(mut rows) = stmt.query(params![fts_q]) {
                    let mut rank = 1usize;
                    while let Ok(Some(r)) = rows.next() {
                        if let Ok(seg_id) = r.get::<_, i64>(0) {
                            fts_ranks.insert(seg_id, rank);
                            rank += 1;
                        }
                    }
                }
            }
        }

        // 2. Vector cosine similarity + Z-score scaling
        let mut seg_scores: HashMap<i64, (f64, Option<f64>, Option<f64>, bool)> = HashMap::new();
        if let Some(qvec) = query_vec {
            if qvec.len() == VECTOR_DIM {
                self.ensure_loaded()?;
                let guard = self.cache.lock().unwrap();
                if let Some(cache) = guard.as_ref() {
                    let cosines: Vec<f64> = (0..cache.rows.len())
                        .into_par_iter()
                        .map(|i| {
                            let start_idx = i * VECTOR_DIM;
                            let slice = &cache.vectors_f16[start_idx..start_idx + VECTOR_DIM];
                            let mut dot = 0.0f64;
                            for (a, &b_bits) in qvec.iter().zip(slice.iter()) {
                                dot += (*a as f64) * (f16::from_bits(b_bits).to_f32() as f64);
                            }
                            dot
                        })
                        .collect();

                    if !cosines.is_empty() {
                        let n = cosines.len() as f64;
                        let mean = cosines.iter().sum::<f64>() / n;
                        let var = cosines.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / n;
                        let std = var.sqrt().max(1e-6);

                        for (idx, &cos) in cosines.iter().enumerate() {
                            let row = &cache.rows[idx];
                            if let Some(kf) = kind_filter {
                                if row.kind != kf {
                                    continue;
                                }
                            }
                            let z = (cos - mean) / std;
                            let fts_r = fts_ranks.get(&row.segment_id).copied();
                            let strong = z >= 2.2 || fts_r.is_some();
                            if z >= 1.2 || fts_r.is_some() {
                                let rrf_fts = fts_r.map(|r| 1.0 / (20.0 + r as f64)).unwrap_or(0.0);
                                let score = (z.max(0.0) * 0.25) + cos.max(0.0) * 0.5 + rrf_fts * 6.0;
                                seg_scores.insert(row.segment_id, (score, Some(cos), Some(z), strong));
                            }
                        }
                    }
                }
            }
        }

        // Include FTS-only matches (e.g. segments without vec or when query_vec is None)
        for (&seg_id, &rank) in &fts_ranks {
            seg_scores.entry(seg_id).or_insert_with(|| {
                let score = 0.6 + (1.0 / (20.0 + rank as f64)) * 6.0;
                (score, None, None, true)
            });
        }

        // Sort candidate segment IDs by score descending
        let mut candidates: Vec<(i64, f64, Option<f64>, Option<f64>, bool)> = seg_scores
            .into_iter()
            .map(|(id, (s, c, z, st))| (id, s, c, z, st))
            .collect();
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut hits = Vec::new();
        let mut seen_files = std::collections::HashSet::new();
        let mut stmt = conn.prepare(
            "SELECT s.id, s.file_id, f.path, f.kind, s.kind, s.modality, s.loc, s.loc_end,
                    s.excerpt, s.thumb_path, f.vault_name, f.mtime, f.size
             FROM segments s
             JOIN files f ON f.id = s.file_id
             WHERE s.id = ?1 AND f.status = 'ok'",
        )?;

        for (seg_id, score, cosine, z_score, strong) in candidates {
            let row_opt = stmt
                .query_row(params![seg_id], |r| {
                    let path: String = r.get(2)?;
                    let kind = FileKind::from_str(&r.get::<_, String>(3)?);
                    let vault_name: Option<String> = r.get(10)?;
                    let loc: Option<f64> = r.get(6)?;
                    let file_name = Path::new(&path)
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default();
                    let open_uri = build_open_uri(&path, kind, loc, vault_name.as_deref());
                    Ok(SearchHit {
                        file_id: r.get(1)?,
                        segment_id: r.get(0)?,
                        path,
                        file_name,
                        kind,
                        segment_kind: r.get(4)?,
                        modality: r.get(5)?,
                        score,
                        cosine,
                        z_score,
                        strong,
                        loc,
                        loc_end: r.get(7)?,
                        excerpt: r.get(8)?,
                        thumb_path: r.get(9)?,
                        vault_name,
                        open_uri,
                        mtime: r.get(11)?,
                        size: r.get(12)?,
                    })
                })
                .optional()?;

            if let Some(hit) = row_opt {
                if let Some(kf) = kind_filter {
                    if hit.kind != kf {
                        continue;
                    }
                }
                if seen_files.insert(hit.file_id) {
                    hits.push(hit);
                    if hits.len() >= limit {
                        break;
                    }
                }
            }
        }

        let strong_count = hits.iter().filter(|h| h.strong).count();
        let weak_count = hits.len().saturating_sub(strong_count);

        Ok(SearchResponse {
            query: query.to_string(),
            results: hits,
            strong_count,
            weak_count,
            took_ms: start.elapsed().as_millis() as u64,
        })
    }
}

pub fn build_open_uri(path: &str, kind: FileKind, loc: Option<f64>, vault_name: Option<&str>) -> Option<String> {
    if kind == FileKind::Obsidian {
        if let Some(vault) = vault_name {
            let file_stem = Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            return Some(format!(
                "obsidian://open?vault={}&file={}",
                url_encode(vault),
                url_encode(&file_stem)
            ));
        }
    }
    if kind == FileKind::Pdf {
        if let Some(page) = loc {
            return Some(format!("file://{}#page={}", path, page as i64));
        }
    }
    None
}

fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_' || *b == b'.' {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

pub fn encode_f16(v: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(v.len() * 2);
    for &x in v {
        bytes.extend_from_slice(&f16::from_f32(x).to_le_bytes());
    }
    bytes
}

pub fn sanitize_fts_query(query: &str) -> Option<String> {
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .map(|t| format!("\"{}\"*", t))
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" AND "))
    }
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_f16_roundtrip_and_zscore_search() {
        let dir = tempdir().unwrap();
        let db = dir.path().join("test.sqlite");
        let store = Arc::new(Storage::open(&db).unwrap());

        let mut v1 = vec![0.0f32; VECTOR_DIM];
        v1[0] = 1.0;
        let mut v2 = vec![0.0f32; VECTOR_DIM];
        v2[1] = 1.0;

        store
            .upsert_file_segments(
                Path::new("/tmp/a.md"),
                FileKind::Obsidian,
                100,
                50,
                None,
                Some("Agent"),
                None,
                &[SegmentInput {
                    kind: SegmentKind::Heading,
                    modality: "text".into(),
                    loc: Some(1.0),
                    loc_end: None,
                    excerpt: "Vulkan GPU setup".into(),
                    meta_text: "vulkan gpu".into(),
                    thumb_path: None,
                    vec: Some(v1.clone()),
                }],
            )
            .unwrap();

        store
            .upsert_file_segments(
                Path::new("/tmp/b.png"),
                FileKind::Image,
                100,
                50,
                None,
                None,
                None,
                &[SegmentInput {
                    kind: SegmentKind::Image,
                    modality: "image".into(),
                    loc: None,
                    loc_end: None,
                    excerpt: "red sunset".into(),
                    meta_text: "".into(),
                    thumb_path: None,
                    vec: Some(v2),
                }],
            )
            .unwrap();

        let searcher = Searcher::new(store);
        let resp = searcher.search("vulkan", Some(&v1), None, 10).unwrap();
        assert_eq!(resp.results.len(), 1);
        assert_eq!(resp.results[0].file_name, "a.md");
        assert!(resp.results[0].strong);
    }
}
