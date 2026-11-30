use crate::extractors::{ExtractedFile, ExtractedPayload};
use crate::store::{FileKind, SegmentKind};
use anyhow::Result;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

pub fn chunk_text(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    let cleaned = text.trim();
    if cleaned.is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = cleaned.chars().collect();
    if chars.len() <= chunk_size {
        return vec![cleaned.to_string()];
    }

    let mut out = Vec::new();
    let mut start = 0usize;
    let step = chunk_size.saturating_sub(overlap).max(1);
    while start < chars.len() {
        let end = (start + chunk_size).min(chars.len());
        let chunk: String = chars[start..end].iter().collect();
        let trimmed = chunk.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
        if end >= chars.len() {
            break;
        }
        start += step;
    }
    out
}

pub fn extract_text_file(path: &Path, kind: FileKind) -> Result<ExtractedFile> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();

    let raw = match ext.as_str() {
        "docx" => extract_zip_xml(path, &["word/document.xml"])?,
        "odt" => extract_zip_xml(path, &["content.xml"])?,
        "pptx" => extract_pptx(path)?,
        "xlsx" => extract_zip_xml(path, &["xl/sharedStrings.xml"])?,
        _ => std::fs::read_to_string(path)?,
    };

    let chunks = chunk_text(&raw, 1200, 150);
    let payloads = chunks
        .into_iter()
        .enumerate()
        .map(|(i, c)| ExtractedPayload::Text {
            kind: SegmentKind::Chunk,
            loc: Some((i + 1) as f64),
            loc_end: None,
            excerpt: c,
            meta_text: String::new(),
            thumb_path: None,
        })
        .collect();

    Ok(ExtractedFile {
        kind,
        vault_name: None,
        info_json: None,
        payloads,
    })
}

fn extract_zip_xml(path: &Path, targets: &[&str]) -> Result<String> {
    let f = std::fs::File::open(path)?;
    let mut archive = ZipArchive::new(f)?;
    let mut out = String::new();
    for name in targets {
        if let Ok(mut entry) = archive.by_name(name) {
            let mut xml = String::new();
            entry.read_to_string(&mut xml)?;
            out.push_str(&strip_xml_tags(&xml));
            out.push('\n');
        }
    }
    Ok(out)
}

fn extract_pptx(path: &Path) -> Result<String> {
    let f = std::fs::File::open(path)?;
    let mut archive = ZipArchive::new(f)?;
    let mut out = String::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let name = entry.name().to_string();
        if (name.starts_with("ppt/slides/slide") || name.starts_with("ppt/notesSlides/notesSlide"))
            && name.ends_with(".xml")
        {
            let mut xml = String::new();
            entry.read_to_string(&mut xml)?;
            out.push_str(&strip_xml_tags(&xml));
            out.push('\n');
        }
    }
    Ok(out)
}

fn strip_xml_tags(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len() / 2);
    let mut in_tag = false;
    for ch in xml.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}
