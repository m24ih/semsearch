use crate::extractors::{ExtractedFile, ExtractedPayload};
use crate::store::{FileKind, SegmentKind};
use anyhow::Result;
use std::path::Path;

/// Walks ancestors to find a directory containing `.obsidian`.
/// Returns `(vault_name, vault_root)` if found.
pub fn find_obsidian_vault(path: &Path) -> Option<(String, std::path::PathBuf)> {
    let mut cur = path.parent();
    while let Some(dir) = cur {
        if dir.join(".obsidian").is_dir() {
            let name = dir
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "Obsidian".to_string());
            return Some((name, dir.to_path_buf()));
        }
        cur = dir.parent();
    }
    None
}

pub fn parse_frontmatter(content: &str) -> (String, String) {
    let trimmed = content.trim_start_matches('\u{feff}');
    if !trimmed.starts_with("---\n") && !trimmed.starts_with("---\r\n") {
        return (String::new(), content.to_string());
    }
    let rest = &trimmed[3..];
    if let Some(end_idx) = rest.find("\n---") {
        let yaml = &rest[..end_idx];
        let body = &rest[end_idx + 4..];
        let mut meta_parts = Vec::new();
        for line in yaml.lines() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = l.split_once(':') {
                let key = k.trim();
                if matches!(key, "title" | "tags" | "aliases" | "project" | "baslik" | "konu") {
                    meta_parts.push(format!("{}: {}", key, v.trim()));
                }
            } else if l.starts_with("- ") {
                meta_parts.push(l.trim_start_matches("- ").trim().to_string());
            }
        }
        return (meta_parts.join(" "), body.to_string());
    }
    (String::new(), content.to_string())
}

pub fn extract_obsidian(path: &Path) -> Result<ExtractedFile> {
    let raw = std::fs::read_to_string(path)?;
    let (vault_name, _vault_root) = find_obsidian_vault(path)
        .unwrap_or_else(|| ("Obsidian".to_string(), path.parent().unwrap_or(path).to_path_buf()));
    let (meta_text, body) = parse_frontmatter(&raw);

    let mut payloads = Vec::new();
    let mut current_heading = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let mut current_buf = String::new();
    let mut start_line: usize = 1;

    for (idx, line) in body.lines().enumerate() {
        let line_no = idx + 1;
        if line.starts_with("# ") || line.starts_with("## ") || line.starts_with("### ") {
            if !current_buf.trim().is_empty() {
                push_chunks(
                    &mut payloads,
                    &current_heading,
                    &current_buf,
                    start_line,
                    &meta_text,
                );
                current_buf.clear();
            }
            current_heading = line.trim_start_matches('#').trim().to_string();
            start_line = line_no;
        }
        current_buf.push_str(line);
        current_buf.push('\n');
    }

    if !current_buf.trim().is_empty() {
        push_chunks(
            &mut payloads,
            &current_heading,
            &current_buf,
            start_line,
            &meta_text,
        );
    }

    Ok(ExtractedFile {
        kind: FileKind::Obsidian,
        vault_name: Some(vault_name.clone()),
        info_json: Some(serde_json::json!({ "vault": vault_name }).to_string()),
        payloads,
    })
}

fn push_chunks(
    payloads: &mut Vec<ExtractedPayload>,
    heading: &str,
    text: &str,
    start_line: usize,
    meta_text: &str,
) {
    let chunks = crate::extractors::text::chunk_text(text, 1200, 150);
    for chunk in chunks {
        let excerpt = if heading.is_empty() {
            chunk
        } else {
            format!("[{}] {}", heading, chunk)
        };
        payloads.push(ExtractedPayload::Text {
            kind: SegmentKind::Heading,
            loc: Some(start_line as f64),
            loc_end: None,
            excerpt,
            meta_text: meta_text.to_string(),
            thumb_path: None,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frontmatter_and_heading_split() {
        let md = "---\ntitle: Vulkan Setup\ntags:\n  - gpu\n  - linux\n---\n\n# Intro\nFirst paragraph.\n\n## Details\nSecond paragraph.\n";
        let (meta, body) = parse_frontmatter(md);
        assert!(meta.contains("Vulkan Setup"));
        assert!(meta.contains("gpu"));
        assert!(body.contains("# Intro"));
    }
}
