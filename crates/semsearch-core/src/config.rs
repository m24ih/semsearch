use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const TEXT_MODEL_FILENAME: &str = "embeddinggemma-2-Q8_0.gguf";
pub const MMPROJ_FILENAME: &str = "mmproj-embeddinggemma-2-Q8_0.gguf";
pub const DEFAULT_PORT: u16 = 47821;
pub const VECTOR_DIM: usize = 768;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub watch_dirs: Vec<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub db_path: PathBuf,
    pub cache_dir: PathBuf,
    pub device: String,
    pub port: u16,
    pub ocr_enabled: bool,
    pub ocr_langs: String,
    pub ocr_all_images: bool,
    pub max_file_size_mb: u64,
    pub idle_unload_secs: u64,
    pub pdf_max_pages: usize,
    pub video_frame_interval_secs: u64,
    pub video_max_frames: usize,
    pub audio_window_secs: u64,
    pub audio_overlap_secs: u64,
    pub exclude_patterns: Vec<String>,
    pub worker_bin: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/tmp"));
        let data_dir = dirs::data_local_dir()
            .unwrap_or_else(|| home.join(".local/share"))
            .join("semsearch");
        let cache_dir = dirs::cache_dir()
            .unwrap_or_else(|| home.join(".cache"))
            .join("semsearch");

        let mut watch_dirs = Vec::new();
        for candidate in ["Documents", "Pictures", "Videos", "Music", "Sync"] {
            let p = home.join(candidate);
            if p.is_dir() {
                watch_dirs.push(p);
            }
        }

        Self {
            watch_dirs,
            models_dir: None,
            db_path: data_dir.join("index.sqlite"),
            cache_dir,
            device: "Vulkan1".to_string(),
            port: DEFAULT_PORT,
            ocr_enabled: true,
            ocr_langs: "tur+eng".to_string(),
            ocr_all_images: false,
            max_file_size_mb: 250,
            idle_unload_secs: 120,
            pdf_max_pages: 30,
            video_frame_interval_secs: 4,
            video_max_frames: 45,
            audio_window_secs: 30,
            audio_overlap_secs: 5,
            exclude_patterns: vec![
                r"(^|/)\.git(/|$)".to_string(),
                r"(^|/)node_modules(/|$)".to_string(),
                r"(^|/)target(/|$)".to_string(),
                r"(^|/)\.venv(/|$)".to_string(),
                r"(^|/)__pycache__(/|$)".to_string(),
                r"(^|/)\.ssh(/|$)".to_string(),
                r"(^|/)\.gnupg(/|$)".to_string(),
            ],
            worker_bin: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub text: PathBuf,
    pub mmproj: Option<PathBuf>,
}

impl Config {
    pub fn config_path() -> PathBuf {
        let cfg = dirs::config_dir().unwrap_or_else(|| PathBuf::from("~/.config"));
        cfg.join("semsearch").join("config.toml")
    }

    pub fn load() -> Result<Self> {
        let path = Self::config_path();
        if !path.exists() {
            let cfg = Self::default();
            cfg.save()?;
            return Ok(cfg);
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read config: {}", path.display()))?;
        let cfg: Config = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse config: {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let content = toml::to_string_pretty(self)?;
        std::fs::write(&path, content)?;
        Ok(())
    }

    pub fn thumbs_dir(&self) -> PathBuf {
        self.cache_dir.join("thumbs")
    }

    /// Auto-discovers EmbeddingGemma 2 GGUF files in:
    /// 1) configured `models_dir`
    /// 2) `~/.local/share/semsearch/models`
    /// 3) `~/.local/share/digup/Models` (read-only reuse)
    pub fn resolve_models(&self) -> Result<ModelPaths> {
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/tmp"));
        let local_share = dirs::data_local_dir().unwrap_or_else(|| home.join(".local/share"));

        let mut candidates = Vec::new();
        if let Some(dir) = &self.models_dir {
            candidates.push(dir.clone());
        }
        candidates.push(local_share.join("semsearch").join("models"));
        candidates.push(local_share.join("digup").join("Models"));

        for dir in &candidates {
            let text = dir.join(TEXT_MODEL_FILENAME);
            if text.is_file() {
                let mmproj = dir.join(MMPROJ_FILENAME);
                return Ok(ModelPaths {
                    text,
                    mmproj: mmproj.is_file().then_some(mmproj),
                });
            }
        }

        anyhow::bail!(
            "Could not find {} in any of: {}",
            TEXT_MODEL_FILENAME,
            candidates
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        if let Some(parent) = self.db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::create_dir_all(self.thumbs_dir())?;
        Ok(())
    }

    pub fn resolve_worker_bin(&self) -> Result<PathBuf> {
        if let Some(p) = &self.worker_bin {
            if p.is_file() {
                return Ok(p.clone());
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let sibling = dir.join("semsearch-worker");
                if sibling.is_file() {
                    return Ok(sibling);
                }
            }
        }
        if let Some(home) = dirs::home_dir() {
            let local_bin = home.join(".local/bin/semsearch-worker");
            if local_bin.is_file() {
                return Ok(local_bin);
            }
        }
        let repo_worker = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../worker/semsearch-worker");
        if repo_worker.is_file() {
            return Ok(repo_worker);
        }
        anyhow::bail!("Could not locate semsearch-worker binary. Build it with `make -C worker`.")
    }
}

pub fn is_valid_dir(p: &Path) -> bool {
    p.exists() && p.is_dir()
}
