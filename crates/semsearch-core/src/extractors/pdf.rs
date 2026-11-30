use crate::config::Config;
use crate::extractors::{ExtractedFile, ExtractedPayload};
use crate::store::{FileKind, SegmentKind};
use anyhow::Result;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::Command;

pub fn extract_pdf(path: &Path, cfg: &Config) -> Result<ExtractedFile> {
    std::fs::create_dir_all(cfg.thumbs_dir())?;
    let mut hasher = Sha256::new();
    hasher.update(path.to_string_lossy().as_bytes());
    let hash = format!("{:x}", hasher.finalize());

    let mut payloads = Vec::new();
    let max_pages = cfg.pdf_max_pages.max(1);

    // Extract text per page via pdftotext (form-feed '\x0c' separates pages)
    let txt_out = Command::new("pdftotext")
        .arg("-f")
        .arg("1")
        .arg("-l")
        .arg(max_pages.to_string())
        .arg(path)
        .arg("-")
        .output();

    let page_texts: Vec<String> = if let Ok(out) = txt_out {
        if out.status.success() {
            String::from_utf8_lossy(&out.stdout)
                .split('\x0c')
                .map(|s| s.trim().to_string())
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    // Render page thumbnails/images for visual embedding when page text is sparse (scanned PDFs)
    // or for first page preview thumbnail
    let page_prefix = cfg.thumbs_dir().join(format!("{}_p", &hash[..20]));
    let _ = Command::new("pdftoppm")
        .arg("-jpeg")
        .arg("-r")
        .arg("100")
        .arg("-f")
        .arg("1")
        .arg("-l")
        .arg(max_pages.to_string())
        .arg(path)
        .arg(&page_prefix)
        .output();

    let total_pages = page_texts.len().max(1).min(max_pages);
    for page_idx in 1..=total_pages {
        let text = page_texts
            .get(page_idx - 1)
            .map(|s| s.as_str())
            .unwrap_or("");
        let thumb_candidate = find_rendered_page(&page_prefix, page_idx);
        let thumb_str = thumb_candidate
            .as_ref()
            .map(|p| p.to_string_lossy().to_string());

        if text.chars().count() >= 40 {
            let excerpt: String = text.chars().take(1500).collect();
            payloads.push(ExtractedPayload::Text {
                kind: SegmentKind::Page,
                loc: Some(page_idx as f64),
                loc_end: None,
                excerpt,
                meta_text: format!("page {}", page_idx),
                thumb_path: thumb_str,
            });
        } else if let Some(img_p) = thumb_candidate {
            // Scanned or image-heavy page: embed visually
            payloads.push(ExtractedPayload::Image {
                kind: SegmentKind::Page,
                loc: Some(page_idx as f64),
                embed_path: img_p.clone(),
                thumb_path: thumb_str,
                excerpt: format!("PDF page {}", page_idx),
                meta_text: format!("page {}", page_idx),
                is_temp_embed: false,
            });
        }
    }

    Ok(ExtractedFile {
        kind: FileKind::Pdf,
        vault_name: None,
        info_json: Some(serde_json::json!({ "pages_indexed": total_pages }).to_string()),
        payloads,
    })
}

fn find_rendered_page(prefix: &Path, page: usize) -> Option<std::path::PathBuf> {
    let parent = prefix.parent()?;
    let stem = prefix.file_name()?.to_string_lossy();
    for width in [1, 2, 3, 4] {
        let name = format!("{}-{:0width$}.jpg", stem, page, width = width);
        let p = parent.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}
