use crate::config::Config;
use crate::extractors::{
    classify_extension, image, media, obsidian, pdf, text, ExtractedFile, ExtractedPayload,
};
use crate::sidecar::SidecarClient;
use crate::store::{FileKind, SegmentInput, Storage};
use anyhow::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;
use walkdir::WalkDir;

#[derive(Debug, Clone, Default, Serialize)]
pub struct CrawlStats {
    pub scanned: usize,
    pub indexed: usize,
    pub skipped: usize,
    pub errors: usize,
    pub deleted: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CrawlProgress {
    pub active: bool,
    pub scanned: usize,
    pub total: usize,
    pub remaining: usize,
    pub percent: f64,
    pub indexed: usize,
    pub skipped: usize,
    pub errors: usize,
    pub current_file: String,
}

fn make_progress(active: bool, total_count: usize, stats: &CrawlStats, current_file: String) -> CrawlProgress {
    let remaining = total_count.saturating_sub(stats.scanned);
    let percent = if total_count == 0 {
        100.0
    } else {
        ((stats.scanned as f64 / total_count as f64) * 100.0).min(100.0)
    };
    CrawlProgress {
        active,
        scanned: stats.scanned,
        total: total_count,
        remaining,
        percent,
        indexed: stats.indexed,
        skipped: stats.skipped,
        errors: stats.errors,
        current_file,
    }
}

pub struct Indexer {
    config: Config,
    storage: Arc<Storage>,
    sidecar: SidecarClient,
    excludes: Vec<Regex>,
}

impl Indexer {
    pub fn new(config: Config, storage: Arc<Storage>, sidecar: SidecarClient) -> Self {
        let excludes = config
            .exclude_patterns
            .iter()
            .filter_map(|p| Regex::new(p).ok())
            .collect();
        Self {
            config,
            storage,
            sidecar,
            excludes,
        }
    }

    pub fn is_excluded(&self, path: &Path) -> bool {
        let s = path.to_string_lossy();
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if matches!(
                name,
                ".env" | "credentials.json" | "id_rsa" | "id_ed25519"
            ) || name.ends_with(".key")
                || name.ends_with(".pem")
            {
                return true;
            }
        }
        self.excludes.iter().any(|re| re.is_match(&s))
    }

    pub async fn index_roots(&self, roots: &[PathBuf], force: bool) -> Result<CrawlStats> {
        self.index_roots_with_progress(roots, force, |_| {}).await
    }

    pub async fn index_roots_with_progress<F>(
        &self,
        roots: &[PathBuf],
        force: bool,
        mut on_progress: F,
    ) -> Result<CrawlStats>
    where
        F: FnMut(&CrawlProgress),
    {
        self.config.ensure_dirs()?;
        let mut total = CrawlStats::default();

        // Pre-count candidates across all roots so exact % and remaining count are known up front
        let mut per_root_candidates: Vec<(PathBuf, Vec<(PathBuf, FileKind)>, HashSet<String>)> = Vec::new();
        let mut grand_total: usize = 0;

        for root in roots {
            if !root.is_dir() {
                continue;
            }
            let mut active = HashSet::new();
            let mut files = Vec::new();
            let walker = WalkDir::new(root)
                .follow_links(false)
                .into_iter()
                .filter_entry(|e| {
                    let p = e.path();
                    if self.is_excluded(p) {
                        return false;
                    }
                    if e.file_type().is_dir() {
                        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                            if name.starts_with('.') && p != root.as_path() {
                                return false;
                            }
                        }
                        if p.join("CACHEDIR.TAG").is_file() {
                            return false;
                        }
                    }
                    true
                });

            for entry in walker.flatten() {
                if !entry.file_type().is_file() {
                    continue;
                }
                let path = entry.path().to_path_buf();
                let Some(kind) = classify_extension(&path) else {
                    continue;
                };
                active.insert(path.to_string_lossy().to_string());
                files.push((path, kind));
            }
            grand_total += files.len();
            per_root_candidates.push((root.clone(), files, active));
        }

        on_progress(&make_progress(true, grand_total, &total, String::new()));

        for (root, files, active) in per_root_candidates {
            for (path, kind) in files {
                total.scanned += 1;
                let fname = path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| path.to_string_lossy().to_string());

                let meta = match std::fs::metadata(&path) {
                    Ok(m) => m,
                    Err(_) => {
                        total.errors += 1;
                        on_progress(&make_progress(true, grand_total, &total, fname));
                        continue;
                    }
                };
                let size = meta.len() as i64;
                if size == 0 || (meta.len() > self.config.max_file_size_mb * 1024 * 1024) {
                    total.skipped += 1;
                    on_progress(&make_progress(true, grand_total, &total, fname));
                    continue;
                }
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);

                if !force && self.storage.is_unchanged(&path, mtime, size).unwrap_or(false) {
                    total.skipped += 1;
                    on_progress(&make_progress(true, grand_total, &total, fname));
                    continue;
                }

                on_progress(&make_progress(true, grand_total, &total, fname.clone()));

                match self.index_one(&path, kind, mtime, size).await {
                    Ok(true) => total.indexed += 1,
                    Ok(false) => total.skipped += 1,
                    Err(e) => {
                        tracing::warn!("Failed indexing {}: {}", path.display(), e);
                        let _ = self
                            .storage
                            .mark_file_error(&path, kind, mtime, size, &e.to_string());
                        total.errors += 1;
                    }
                }

                on_progress(&make_progress(true, grand_total, &total, fname));
            }

            if let Ok(del) = self.storage.delete_missing_under(&root, &active) {
                total.deleted += del;
            }
        }

        on_progress(&make_progress(false, grand_total, &total, String::new()));

        // Shutdown multimodal worker after indexing pass to free VRAM/RAM
        self.sidecar.shutdown().await;
        Ok(total)
    }

    async fn index_one(&self, path: &Path, kind: FileKind, mtime: i64, size: i64) -> Result<bool> {
        let cfg = self.config.clone();
        let p = path.to_path_buf();

        let extracted: ExtractedFile = tokio::task::spawn_blocking(move || match kind {
            FileKind::Obsidian => obsidian::extract_obsidian(&p),
            FileKind::Image => image::extract_image(&p, &cfg),
            FileKind::Pdf => pdf::extract_pdf(&p, &cfg),
            FileKind::Video => media::extract_video(&p, &cfg),
            FileKind::Audio => media::extract_audio(&p, &cfg),
            FileKind::Document | FileKind::Code => text::extract_text_file(&p, kind),
        })
        .await??;

        if extracted.payloads.is_empty() {
            return Ok(false);
        }

        let title = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();

        let mut segments = Vec::with_capacity(extracted.payloads.len());
        for payload in extracted.payloads {
            match payload {
                ExtractedPayload::Text {
                    kind: skind,
                    loc,
                    loc_end,
                    excerpt,
                    meta_text,
                    thumb_path,
                } => {
                    let vec = self.sidecar.embed_document(&title, &excerpt).await?;
                    segments.push(SegmentInput {
                        kind: skind,
                        modality: "text".to_string(),
                        loc,
                        loc_end,
                        excerpt,
                        meta_text,
                        thumb_path,
                        vec: Some(vec),
                    });
                }
                ExtractedPayload::Image {
                    kind: skind,
                    loc,
                    embed_path,
                    thumb_path,
                    excerpt,
                    meta_text,
                    is_temp_embed,
                } => {
                    let vec = self.sidecar.embed_image(&embed_path).await?;
                    if is_temp_embed {
                        let _ = std::fs::remove_file(&embed_path);
                    }
                    segments.push(SegmentInput {
                        kind: skind,
                        modality: "image".to_string(),
                        loc,
                        loc_end: None,
                        excerpt,
                        meta_text,
                        thumb_path,
                        vec: Some(vec),
                    });
                }
                ExtractedPayload::Audio {
                    loc,
                    loc_end,
                    embed_path,
                    excerpt,
                    meta_text,
                    is_temp_embed,
                } => {
                    let vec = self.sidecar.embed_audio(&embed_path).await?;
                    if is_temp_embed {
                        let _ = std::fs::remove_file(&embed_path);
                    }
                    segments.push(SegmentInput {
                        kind: crate::store::SegmentKind::Audio,
                        modality: "audio".to_string(),
                        loc,
                        loc_end,
                        excerpt,
                        meta_text,
                        thumb_path: None,
                        vec: Some(vec),
                    });
                }
            }
        }

        let mut hasher = Sha256::new();
        hasher.update(path.to_string_lossy().as_bytes());
        hasher.update(mtime.to_le_bytes());
        let sha = format!("{:x}", hasher.finalize());

        self.storage.upsert_file_segments(
            path,
            extracted.kind,
            mtime,
            size,
            Some(&sha),
            extracted.vault_name.as_deref(),
            extracted.info_json.as_deref(),
            &segments,
        )?;

        Ok(true)
    }
}
