pub mod image;
pub mod media;
pub mod obsidian;
pub mod pdf;
pub mod text;

use crate::store::{FileKind, SegmentKind};
use std::path::Path;

#[derive(Debug, Clone)]
pub enum ExtractedPayload {
    Text {
        kind: SegmentKind,
        loc: Option<f64>,
        loc_end: Option<f64>,
        excerpt: String,
        meta_text: String,
        thumb_path: Option<String>,
    },
    Image {
        kind: SegmentKind,
        loc: Option<f64>,
        embed_path: std::path::PathBuf,
        thumb_path: Option<String>,
        excerpt: String,
        meta_text: String,
        is_temp_embed: bool,
    },
    Audio {
        loc: Option<f64>,
        loc_end: Option<f64>,
        embed_path: std::path::PathBuf,
        excerpt: String,
        meta_text: String,
        is_temp_embed: bool,
    },
}

#[derive(Debug, Clone)]
pub struct ExtractedFile {
    pub kind: FileKind,
    pub vault_name: Option<String>,
    pub info_json: Option<String>,
    pub payloads: Vec<ExtractedPayload>,
}

pub fn classify_extension(path: &Path) -> Option<FileKind> {
    let ext = path.extension()?.to_string_lossy().to_lowercase();
    match ext.as_str() {
        "md" | "markdown" => {
            if obsidian::find_obsidian_vault(path).is_some() {
                Some(FileKind::Obsidian)
            } else {
                Some(FileKind::Document)
            }
        }
        "pdf" => Some(FileKind::Pdf),
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tiff" | "tif" => Some(FileKind::Image),
        "mp4" | "mkv" | "mov" | "webm" | "avi" | "m4v" => Some(FileKind::Video),
        "mp3" | "wav" | "m4a" | "ogg" | "flac" | "opus" => Some(FileKind::Audio),
        "txt" | "typ" | "rst" | "org" | "rtf" | "docx" | "odt" | "pptx" | "xlsx" | "csv"
        | "html" | "htm" => Some(FileKind::Document),
        "rs" | "py" | "ts" | "tsx" | "js" | "jsx" | "c" | "cpp" | "h" | "hpp" | "go"
        | "java" | "kt" | "swift" | "sh" | "bash" | "zsh" | "fish" | "toml" | "yaml"
        | "yml" | "json" => Some(FileKind::Code),
        _ => None,
    }
}
