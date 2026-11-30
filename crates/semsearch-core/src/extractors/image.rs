use crate::config::Config;
use crate::extractors::{ExtractedFile, ExtractedPayload};
use crate::store::{FileKind, SegmentKind};
use anyhow::Result;
use image::imageops::FilterType;
use image::GenericImageView;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::Command;

pub fn is_screenshot_path(path: &Path) -> bool {
    let lower = path.to_string_lossy().to_lowercase();
    lower.contains("screenshot")
        || lower.contains("ekran")
        || lower.contains("spectacle")
        || lower.contains("flameshot")
}

pub fn extract_image(path: &Path, cfg: &Config) -> Result<ExtractedFile> {
    let img = image::open(path)?;
    let (w, h) = img.dimensions();

    std::fs::create_dir_all(cfg.thumbs_dir())?;
    let mut hasher = Sha256::new();
    hasher.update(path.to_string_lossy().as_bytes());
    let hash = format!("{:x}", hasher.finalize());
    let thumb_path = cfg.thumbs_dir().join(format!("{}.jpg", &hash[..24]));

    // Generate thumbnail (max 480px)
    let thumb = if w > 480 || h > 480 {
        img.resize(480, 480, FilterType::Triangle)
    } else {
        img.clone()
    };
    let _ = thumb.to_rgb8().save(&thumb_path);

    // Prepare resized JPEG (max 1024px) for embedding if needed
    let (embed_path, is_temp_embed) = if w > 1024 || h > 1024 || !matches!(
        path.extension().and_then(|e| e.to_str()).map(|s| s.to_lowercase()).as_deref(),
        Some("jpg" | "jpeg" | "png")
    ) {
        let resized = img.resize(1024, 1024, FilterType::Triangle);
        let tmp_p = cfg.thumbs_dir().join(format!("{}_embed.jpg", &hash[..24]));
        resized.to_rgb8().save(&tmp_p)?;
        (tmp_p, true)
    } else {
        (path.to_path_buf(), false)
    };

    let mut payloads = vec![ExtractedPayload::Image {
        kind: SegmentKind::Image,
        loc: None,
        embed_path,
        thumb_path: Some(thumb_path.to_string_lossy().to_string()),
        excerpt: format!("Image ({}x{})", w, h),
        meta_text: path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default(),
        is_temp_embed,
    }];

    // Linux-native OCR for screenshots (or all images if configured)
    if cfg.ocr_enabled && (cfg.ocr_all_images || is_screenshot_path(path)) {
        if let Some(ocr_text) = run_tesseract(path, &cfg.ocr_langs) {
            let trimmed = ocr_text.trim();
            if trimmed.len() >= 8 {
                payloads.push(ExtractedPayload::Text {
                    kind: SegmentKind::Ocr,
                    loc: None,
                    loc_end: None,
                    excerpt: trimmed.chars().take(1500).collect(),
                    meta_text: "ocr screenshot".to_string(),
                    thumb_path: Some(thumb_path.to_string_lossy().to_string()),
                });
            }
        }
    }

    Ok(ExtractedFile {
        kind: FileKind::Image,
        vault_name: None,
        info_json: Some(serde_json::json!({ "width": w, "height": h }).to_string()),
        payloads,
    })
}

pub fn run_tesseract(path: &Path, langs: &str) -> Option<String> {
    let out = Command::new("tesseract")
        .arg(path)
        .arg("stdout")
        .arg("-l")
        .arg(langs)
        .arg("--psm")
        .arg("6")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}
