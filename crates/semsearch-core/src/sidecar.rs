use crate::config::{Config, VECTOR_DIM};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarMode {
    TextOnly,
    Multimodal,
}

#[derive(Debug, Deserialize)]
struct ReadyMsg {
    ready: bool,
    dim: Option<usize>,
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WorkerResp {
    ok: bool,
    dim: Option<usize>,
    vec: Option<Vec<f32>>,
    error: Option<String>,
}

struct RunningWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    mode: SidecarMode,
    last_used: Instant,
}

impl RunningWorker {
    async fn spawn(cfg: &Config, mode: SidecarMode) -> Result<Self> {
        let worker_bin = cfg.resolve_worker_bin()?;
        let models = cfg.resolve_models()?;

        let mut cmd = Command::new(&worker_bin);
        cmd.arg("--model").arg(&models.text);
        if mode == SidecarMode::TextOnly {
            cmd.arg("--text-only");
        } else if let Some(mmproj) = &models.mmproj {
            cmd.arg("--mmproj").arg(mmproj);
        } else {
            anyhow::bail!("Multimodal mode requested but mmproj file not found");
        }
        if cfg.device.eq_ignore_ascii_case("cpu") {
            cmd.arg("--cpu");
        }

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn worker: {}", worker_bin.display()))?;
        let stdin = child.stdin.take().context("Missing worker stdin")?;
        let stdout_raw = child.stdout.take().context("Missing worker stdout")?;
        let mut stdout = BufReader::new(stdout_raw);

        let mut ready_line = String::new();
        tokio::time::timeout(Duration::from_secs(45), stdout.read_line(&mut ready_line))
            .await
            .context("Timed out waiting for worker ready")??;

        let ready: ReadyMsg = serde_json::from_str(ready_line.trim())
            .with_context(|| format!("Invalid ready line from worker: {}", ready_line.trim()))?;
        if !ready.ready {
            anyhow::bail!("Worker failed to initialize: {:?}", ready.error);
        }
        if let Some(d) = ready.dim {
            if d != VECTOR_DIM {
                anyhow::bail!("Unexpected embedding dimension {d}, expected {VECTOR_DIM}");
            }
        }

        Ok(Self {
            child,
            stdin,
            stdout,
            mode,
            last_used: Instant::now(),
        })
    }

    async fn call(&mut self, payload: serde_json::Value) -> Result<Vec<f32>> {
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;

        let mut resp_line = String::new();
        tokio::time::timeout(Duration::from_secs(60), self.stdout.read_line(&mut resp_line))
            .await
            .context("Worker request timed out")??;
        if resp_line.is_empty() {
            anyhow::bail!("Worker exited unexpectedly (EOF)");
        }
        self.last_used = Instant::now();

        let resp: WorkerResp = serde_json::from_str(resp_line.trim())
            .with_context(|| format!("Invalid worker JSON: {}", resp_line.trim()))?;
        if !resp.ok {
            anyhow::bail!("Worker error: {}", resp.error.unwrap_or_default());
        }
        let vec = resp.vec.context("Worker response missing vector")?;
        if vec.len() != VECTOR_DIM {
            anyhow::bail!("Expected {VECTOR_DIM} dims, got {}", vec.len());
        }
        Ok(l2_normalize(&vec))
    }

    async fn shutdown(mut self) {
        let _ = self.stdin.write_all(b"{\"op\":\"quit\"}\n").await;
        let _ = self.stdin.flush().await;
        let _ = tokio::time::timeout(Duration::from_secs(2), self.child.wait()).await;
        let _ = self.child.kill().await;
    }
}

pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if norm < 1e-12 {
        return vec![0.0; v.len()];
    }
    let scale = (1.0 / norm) as f32;
    v.iter().map(|&x| x * scale).collect()
}

#[derive(Clone)]
pub struct SidecarClient {
    config: Config,
    inner: Arc<Mutex<Option<RunningWorker>>>,
}

impl SidecarClient {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            inner: Arc::new(Mutex::new(None)),
        }
    }

    async fn request_with_retry(&self, mode: SidecarMode, payload: serde_json::Value) -> Result<Vec<f32>> {
        let mut guard = self.inner.lock().await;
        let needs_spawn = match guard.as_ref() {
            None => true,
            Some(w) => w.mode != mode && mode == SidecarMode::Multimodal,
        };
        if needs_spawn {
            if let Some(old) = guard.take() {
                old.shutdown().await;
            }
            *guard = Some(RunningWorker::spawn(&self.config, mode).await?);
        }

        let res = guard.as_mut().unwrap().call(payload.clone()).await;
        match res {
            Ok(v) => Ok(v),
            Err(_) => {
                // Restart once on crash/EOF
                if let Some(old) = guard.take() {
                    old.shutdown().await;
                }
                let mut fresh = RunningWorker::spawn(&self.config, mode).await?;
                let v = fresh.call(payload).await?;
                *guard = Some(fresh);
                Ok(v)
            }
        }
    }

    pub async fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        let formatted = format!("task: search result | query: {}", query.trim());
        self.request_with_retry(
            SidecarMode::TextOnly,
            serde_json::json!({"op": "text", "input": formatted}),
        )
        .await
    }

    pub async fn embed_document(&self, title: &str, text: &str) -> Result<Vec<f32>> {
        let t = if title.trim().is_empty() { "none" } else { title.trim() };
        let formatted = format!("title: {} | text: {}", t, text.trim());
        self.request_with_retry(
            SidecarMode::TextOnly,
            serde_json::json!({"op": "text", "input": formatted}),
        )
        .await
    }

    pub async fn embed_image(&self, path: &Path) -> Result<Vec<f32>> {
        self.request_with_retry(
            SidecarMode::Multimodal,
            serde_json::json!({"op": "image", "path": path.to_string_lossy()}),
        )
        .await
    }

    pub async fn embed_audio(&self, path: &Path) -> Result<Vec<f32>> {
        self.request_with_retry(
            SidecarMode::Multimodal,
            serde_json::json!({"op": "audio", "path": path.to_string_lossy()}),
        )
        .await
    }

    pub async fn shutdown(&self) {
        let mut guard = self.inner.lock().await;
        if let Some(w) = guard.take() {
            w.shutdown().await;
        }
    }

    pub async fn unload_if_idle(&self, max_idle: Duration) -> bool {
        let mut guard = self.inner.lock().await;
        if let Some(w) = guard.as_ref() {
            if w.last_used.elapsed() >= max_idle {
                if let Some(old) = guard.take() {
                    old.shutdown().await;
                }
                return true;
            }
        }
        false
    }
}
