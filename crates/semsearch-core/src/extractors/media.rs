use crate::config::Config;
use crate::extractors::{ExtractedFile, ExtractedPayload};
use crate::store::{FileKind, SegmentKind};
use anyhow::Result;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::Command;

pub fn extract_video(path: &Path, cfg: &Config) -> Result<ExtractedFile> {
    std::fs::create_dir_all(cfg.thumbs_dir())?;
    let mut hasher = Sha256::new();
    hasher.update(path.to_string_lossy().as_bytes());
    let hash = format!("{:x}", hasher.finalize());

    let interval = cfg.video_frame_interval_secs.max(1);
    let max_frames = cfg.video_max_frames.max(1);
    let frame_pattern = cfg
        .thumbs_dir()
        .join(format!("{}_f%04d.jpg", &hash[..20]));

    let status = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            &format!("fps=1/{},scale='min(640,iw)':-2", interval),
            "-frames:v",
            &max_frames.to_string(),
            "-q:v",
            "4",
        ])
        .arg(&frame_pattern)
        .status()?;

    if !status.success() {
        anyhow::bail!("ffmpeg failed extracting frames from {}", path.display());
    }

    let mut payloads = Vec::new();
    for idx in 1..=max_frames {
        let frame_path = cfg
            .thumbs_dir()
            .join(format!("{}_f{:04}.jpg", &hash[..20], idx));
        if !frame_path.is_file() {
            break;
        }
        let sec = ((idx - 1) as u64) * interval;
        payloads.push(ExtractedPayload::Image {
            kind: SegmentKind::Frame,
            loc: Some(sec as f64),
            embed_path: frame_path.clone(),
            thumb_path: Some(frame_path.to_string_lossy().to_string()),
            excerpt: format!("Video frame at {}:{:02}", sec / 60, sec % 60),
            meta_text: String::new(),
            is_temp_embed: false,
        });
    }

    Ok(ExtractedFile {
        kind: FileKind::Video,
        vault_name: None,
        info_json: None,
        payloads,
    })
}

pub fn extract_audio(path: &Path, cfg: &Config) -> Result<ExtractedFile> {
    std::fs::create_dir_all(cfg.thumbs_dir())?;
    let mut hasher = Sha256::new();
    hasher.update(path.to_string_lossy().as_bytes());
    let hash = format!("{:x}", hasher.finalize());

    let duration = probe_duration_secs(path).unwrap_or(30.0);
    let win = cfg.audio_window_secs.max(5) as f64;
    let step = (cfg.audio_window_secs.saturating_sub(cfg.audio_overlap_secs)).max(5) as f64;

    let mut payloads = Vec::new();
    let mut start = 0.0f64;
    let mut idx = 0usize;
    while start < duration && idx < 40 {
        let out_wav = cfg
            .thumbs_dir()
            .join(format!("{}_a{:03}.wav", &hash[..20], idx));
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-ss",
                &format!("{:.2}", start),
                "-t",
                &format!("{:.2}", win),
                "-i",
            ])
            .arg(path)
            .args(["-ac", "1", "-ar", "16000", "-f", "wav"])
            .arg(&out_wav)
            .status()?;

        if status.success() && out_wav.is_file() {
            let end = (start + win).min(duration);
            payloads.push(ExtractedPayload::Audio {
                loc: Some(start),
                loc_end: Some(end),
                embed_path: out_wav,
                excerpt: format!(
                    "Audio {}:{:02}–{}:{:02}",
                    (start as u64) / 60,
                    (start as u64) % 60,
                    (end as u64) / 60,
                    (end as u64) % 60
                ),
                meta_text: String::new(),
                is_temp_embed: true,
            });
        }
        if start + win >= duration {
            break;
        }
        start += step;
        idx += 1;
    }

    Ok(ExtractedFile {
        kind: FileKind::Audio,
        vault_name: None,
        info_json: Some(serde_json::json!({ "duration": duration }).to_string()),
        payloads,
    })
}

fn probe_duration_secs(path: &Path) -> Option<f64> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse::<f64>().ok()
}
