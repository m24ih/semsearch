use anyhow::Result;
use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::{Html, IntoResponse},
    routing::{get, post},
    Json, Router,
};
use clap::Parser;
use semsearch_core::{
    store::{build_open_uri, StoreStats},
    Config, FileKind, Indexer, SearchResponse, SidecarClient, Storage,
};
use semsearch_core::store::Searcher;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, RwLock};
use zbus::{interface, zvariant::OwnedValue, Connection};

#[derive(Parser)]
#[command(name = "semsearch-daemon", about = "Local multimodal semantic search daemon (HTTP + KRunner D-Bus)")]
struct Args {
    #[arg(long, help = "Disable KDE KRunner D-Bus interface")]
    no_dbus: bool,
    #[arg(long, help = "Override HTTP listen port")]
    port: Option<u16>,
}

#[derive(Clone)]
struct AppState {
    config: Arc<RwLock<Config>>,
    storage: Arc<Storage>,
    searcher: Arc<Searcher>,
    sidecar: SidecarClient,
    index_lock: Arc<Mutex<()>>,
}

#[derive(Deserialize)]
struct SearchQuery {
    q: String,
    limit: Option<usize>,
    kind: Option<String>,
}

#[derive(Deserialize)]
struct IndexReq {
    paths: Option<Vec<PathBuf>>,
    force: Option<bool>,
}

#[derive(Deserialize)]
struct OpenReq {
    path: String,
    kind: Option<String>,
    loc: Option<f64>,
    vault_name: Option<String>,
    open_uri: Option<String>,
}

#[derive(Serialize)]
struct HealthResp {
    status: &'static str,
    version: &'static str,
}

#[derive(Serialize)]
struct StatusResp {
    stats: StoreStats,
    port: u16,
    device: String,
}

async fn root_handler() -> Html<&'static str> {
    Html(include_str!("../web/index.html"))
}

async fn get_config_handler(State(state): State<AppState>) -> Json<Config> {
    let cfg = state.config.read().await.clone();
    Json(cfg)
}

async fn put_config_handler(
    State(state): State<AppState>,
    Json(new_cfg): Json<Config>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    if new_cfg.port == 0 || new_cfg.pdf_max_pages == 0 || new_cfg.video_frame_interval_secs == 0 {
        return Err((
            StatusCode::BAD_REQUEST,
            "port, pdf_max_pages, and video_frame_interval_secs must be >= 1".to_string(),
        ));
    }
    new_cfg
        .save()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    *state.config.write().await = new_cfg;
    Ok(Json(serde_json::json!({ "ok": true })))
}

const DASHBOARD_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>semsearch v2 — Local Multimodal Search</title>
<style>
  :root { color-scheme: dark; --bg: #0f1115; --card: #171a21; --border: #262b36; --text: #e6e8ee; --muted: #9aa2b1; --accent: #5b9cf6; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }
  .wrap { max-width: 960px; margin: 0 auto; }
  h1 { margin: 0 0 16px; font-size: 20px; display: flex; justify-content: space-between; align-items: center; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .label { font-size: 12px; color: var(--muted); }
  .val { font-size: 20px; font-weight: 600; margin-top: 4px; }
  .bar { display: flex; gap: 8px; margin-bottom: 14px; }
  input, select, button { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 14px; }
  input { flex: 1; }
  button { cursor: pointer; background: var(--accent); color: #0b0d12; font-weight: 600; border: none; }
  button.secondary { background: var(--card); color: var(--text); border: 1px solid var(--border); }
  .hit { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 10px; }
  .hit-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
  .hit-title { font-weight: 600; }
  .badge { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #232834; color: var(--muted); }
  .path { font-size: 12px; color: var(--muted); margin: 4px 0 8px; word-break: break-all; }
  .excerpt { font-size: 13px; line-height: 1.45; white-space: pre-wrap; }
</style>
</head>
<body>
<div class="wrap">
  <h1>
    <span>semsearch v2 · Local Multimodal Index</span>
    <button class="secondary" onclick="startIndex()">Start Index</button>
  </h1>
  <div class="grid" id="stats"></div>
  <div class="card" id="kinds" style="margin-bottom:16px;font-size:13px;color:var(--muted)">Loading stats...</div>
  <div class="bar">
    <input id="q" placeholder="Search photos, videos, audio, PDFs, screenshots (OCR), Obsidian..." oninput="debouncedSearch()" />
    <select id="kind" onchange="doSearch()">
      <option value="all">All</option>
      <option value="obsidian">Obsidian</option>
      <option value="image">Images</option>
      <option value="video">Videos</option>
      <option value="audio">Audio</option>
      <option value="pdf">PDFs</option>
      <option value="document">Documents</option>
      <option value="code">Code</option>
    </select>
    <button onclick="doSearch()">Search</button>
  </div>
  <div id="results"></div>
</div>
<script>
let timer = null;
async function loadStatus() {
  try {
    const r = await fetch('/status');
    const d = await r.json();
    const s = d.stats;
    document.getElementById('stats').innerHTML = [
      ['Files', s.total_files],
      ['Segments', s.total_segments],
      ['Errors', s.error_files],
      ['DB Size', (s.db_size_bytes / 1048576).toFixed(2) + ' MB'],
      ['Device', d.device]
    ].map(([k,v]) => `<div class="card"><div class="label">${k}</div><div class="val">${v}</div></div>`).join('');
    const kinds = Object.entries(s.by_kind || {}).map(([k,v]) => `${k}: ${v}`).join(' · ') || 'No files indexed yet';
    document.getElementById('kinds').textContent = kinds;
  } catch (e) {}
}
function debouncedSearch() {
  clearTimeout(timer);
  timer = setTimeout(doSearch, 180);
}
async function doSearch() {
  const q = document.getElementById('q').value.trim();
  const kind = document.getElementById('kind').value;
  const el = document.getElementById('results');
  if (!q) { el.innerHTML = ''; return; }
  const r = await fetch(`/search?q=${encodeURIComponent(q)}&kind=${encodeURIComponent(kind)}&limit=25`);
  const d = await r.json();
  if (!d.results.length) { el.innerHTML = '<div class="card">No matches.</div>'; return; }
  el.innerHTML = d.results.map((h, i) => `
    <div class="hit">
      <div class="hit-head">
        <div><span class="hit-title">${esc(h.file_name)}</span> <span class="badge">${h.kind} · ${h.segment_kind}</span></div>
        <div><span class="badge">${Math.round(Math.min(1, Math.max(0, h.score))*100)}%</span> <button class="secondary" onclick='openHit(${i})'>Open</button></div>
      </div>
      <div class="path">${esc(h.path)}</div>
      <div class="excerpt">${esc(h.excerpt || '')}</div>
    </div>`).join('');
  window._hits = d.results;
}
async function openHit(i) {
  const h = window._hits[i];
  await fetch('/open', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(h) });
}
async function startIndex() {
  await fetch('/index', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
  alert('Background indexing started.');
}
function esc(s) { return s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
loadStatus();
setInterval(loadStatus, 3000);
</script>
</body>
</html>"#;

async fn health_handler() -> Json<HealthResp> {
    Json(HealthResp {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
    })
}

async fn status_handler(State(state): State<AppState>) -> Result<Json<StatusResp>, (StatusCode, String)> {
    let stats = state
        .storage
        .stats()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let cfg = state.config.read().await;
    Ok(Json(StatusResp {
        stats,
        port: cfg.port,
        device: cfg.device.clone(),
    }))
}

async fn search_handler(
    State(state): State<AppState>,
    Query(params): Query<SearchQuery>,
) -> Result<Json<SearchResponse>, (StatusCode, String)> {
    let q = params.q.trim().to_string();
    if q.is_empty() {
        return Ok(Json(SearchResponse {
            query: q,
            results: Vec::new(),
            strong_count: 0,
            weak_count: 0,
            took_ms: 0,
        }));
    }

    let limit = params.limit.unwrap_or(25).clamp(1, 100);
    let kind_filter = params.kind.as_deref().and_then(parse_kind);

    let qvec = match state.sidecar.embed_query(&q).await {
        Ok(v) => Some(v),
        Err(e) => {
            tracing::warn!("Query embedding failed (falling back to FTS5): {}", e);
            None
        }
    };

    let searcher = state.searcher.clone();
    let resp = tokio::task::spawn_blocking(move || {
        searcher.search(&q, qvec.as_deref(), kind_filter, limit)
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(resp))
}

async fn index_handler(
    State(state): State<AppState>,
    Json(req): Json<IndexReq>,
) -> impl IntoResponse {
    let cfg = state.config.read().await.clone();
    let roots = req.paths.unwrap_or_else(|| cfg.watch_dirs.clone());
    let force = req.force.unwrap_or(false);

    tokio::spawn(async move {
        let _guard = state.index_lock.lock().await;
        let indexer = Indexer::new(cfg, state.storage.clone(), state.sidecar.clone());
        match indexer.index_roots(&roots, force).await {
            Ok(stats) => {
                state.searcher.invalidate();
                tracing::info!("Background index finished: {:?}", stats);
            }
            Err(e) => tracing::error!("Background index failed: {}", e),
        }
    });

    (StatusCode::ACCEPTED, Json(serde_json::json!({ "started": true })))
}

async fn open_handler(Json(req): Json<OpenReq>) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    open_target(
        &req.path,
        req.kind.as_deref().map(FileKind::from_str),
        req.loc,
        req.vault_name.as_deref(),
        req.open_uri.as_deref(),
    )
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::json!({ "ok": true })))
}

pub fn open_target(
    path: &str,
    kind: Option<FileKind>,
    loc: Option<f64>,
    vault_name: Option<&str>,
    open_uri: Option<&str>,
) -> Result<()> {
    if let Some(uri) = open_uri {
        if uri.starts_with("obsidian://") {
            let _ = Command::new("xdg-open").arg(uri).spawn()?;
            return Ok(());
        }
    }
    if kind == Some(FileKind::Obsidian) {
        if let Some(uri) = build_open_uri(path, FileKind::Obsidian, loc, vault_name) {
            let _ = Command::new("xdg-open").arg(uri).spawn()?;
            return Ok(());
        }
    }
    if kind == Some(FileKind::Pdf) {
        if let Some(page) = loc {
            if Command::new("okular")
                .args(["-p", &(page as i64).to_string(), path])
                .spawn()
                .is_ok()
            {
                return Ok(());
            }
        }
    }
    if matches!(kind, Some(FileKind::Video) | Some(FileKind::Audio)) {
        if let Some(sec) = loc {
            if Command::new("mpv")
                .args([&format!("--start={:.1}", sec), path])
                .spawn()
                .is_ok()
            {
                return Ok(());
            }
        }
    }
    Command::new("xdg-open").arg(path).spawn()?;
    Ok(())
}

fn parse_kind(s: &str) -> Option<FileKind> {
    match s.to_lowercase().as_str() {
        "all" | "" => None,
        "obsidian" => Some(FileKind::Obsidian),
        "image" => Some(FileKind::Image),
        "video" => Some(FileKind::Video),
        "audio" => Some(FileKind::Audio),
        "pdf" => Some(FileKind::Pdf),
        "document" | "doc" => Some(FileKind::Document),
        "code" => Some(FileKind::Code),
        _ => None,
    }
}

// Secondary async KDE KRunner D-Bus interface (org.kde.krunner1)
struct KRunnerService {
    state: AppState,
}

#[interface(name = "org.kde.krunner1")]
impl KRunnerService {
    async fn actions(&self) -> Vec<(String, String, String)> {
        vec![
            ("open".into(), "Open File".into(), "document-open".into()),
            ("open_folder".into(), "Open Folder".into(), "folder-open".into()),
        ]
    }

    async fn config(&self) -> HashMap<String, OwnedValue> {
        let mut map = HashMap::new();
        let _ = map.insert("MinLetterCount".into(), OwnedValue::from(2i32));
        let _ = map.insert(
            "TriggerWords".into(),
            OwnedValue::try_from(zbus::zvariant::Value::from(vec!["sem"])).unwrap(),
        );
        map
    }

    async fn teardown(&self) {}

    async fn match_query(
        &self,
        query: &str,
    ) -> Vec<(String, String, String, i32, f64, HashMap<String, OwnedValue>)> {
        let trimmed = query.trim();
        let clean = if let Some(rest) = trimmed.strip_prefix("sem:") {
            rest.trim()
        } else if let Some(rest) = trimmed.strip_prefix("sem ") {
            rest.trim()
        } else {
            return Vec::new();
        };
        if clean.len() < 2 {
            return Vec::new();
        }

        let qvec = self.state.sidecar.embed_query(clean).await.ok();
        let searcher = self.state.searcher.clone();
        let clean_owned = clean.to_string();
        let Ok(Ok(resp)) = tokio::task::spawn_blocking(move || {
            searcher.search(&clean_owned, qvec.as_deref(), None, 8)
        })
        .await
        else {
            return Vec::new();
        };

        resp.results
            .into_iter()
            .map(|h| {
                let mut props = HashMap::new();
                let pct = (h.score.clamp(0.0, 1.0) * 100.0).round() as i32;
                let sub = format!("{} ({}%) — {}", h.excerpt.chars().take(80).collect::<String>(), pct, h.path);
                let _ = props.insert("subtext".into(), OwnedValue::try_from(zbus::zvariant::Value::from(sub)).unwrap());
                let _ = props.insert("category".into(), OwnedValue::try_from(zbus::zvariant::Value::from("Semantic Search")).unwrap());
                let match_id = format!("{}|{}|{}", h.path, h.kind.as_str(), h.loc.unwrap_or(-1.0));
                let icon = match h.kind {
                    FileKind::Image => "image-x-generic",
                    FileKind::Video => "video-x-generic",
                    FileKind::Audio => "audio-x-generic",
                    FileKind::Pdf => "application-pdf",
                    FileKind::Obsidian => "text-markdown",
                    _ => "text-plain",
                };
                (match_id, h.file_name, icon.into(), if h.strong { 100 } else { 50 }, h.score, props)
            })
            .collect()
    }

    async fn run(&self, match_id: &str, action_id: &str) {
        let parts: Vec<&str> = match_id.splitn(3, '|').collect();
        let path = parts.first().copied().unwrap_or(match_id);
        if action_id == "open_folder" {
            if let Some(parent) = std::path::Path::new(path).parent() {
                let _ = Command::new("xdg-open").arg(parent).spawn();
            }
            return;
        }
        let kind = parts.get(1).map(|s| FileKind::from_str(s));
        let loc = parts
            .get(2)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|&v| v >= 0.0);
        let _ = open_target(path, kind, loc, None, None);
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "semsearch_daemon=info,semsearch_core=info".into()),
        )
        .init();

    let args = Args::parse();
    let mut cfg = Config::load()?;
    if let Some(p) = args.port {
        cfg.port = p;
    }
    cfg.ensure_dirs()?;

    let storage = Arc::new(Storage::open(&cfg.db_path)?);
    let searcher = Arc::new(Searcher::new(storage.clone()));
    let sidecar = SidecarClient::new(cfg.clone());

    let state = AppState {
        config: Arc::new(RwLock::new(cfg.clone())),
        storage,
        searcher: searcher.clone(),
        sidecar: sidecar.clone(),
        index_lock: Arc::new(Mutex::new(())),
    };

    // Idle unload background task
    let idle_secs = cfg.idle_unload_secs;
    if idle_secs > 0 {
        let idle_sidecar = sidecar.clone();
        let idle_searcher = searcher.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(30));
            loop {
                interval.tick().await;
                if idle_sidecar.unload_if_idle(Duration::from_secs(idle_secs)).await {
                    idle_searcher.release_vectors();
                    tracing::info!("Unloaded idle worker & vector cache");
                }
            }
        });
    }

    // Optional async KRunner D-Bus registration
    let _dbus_conn = if !args.no_dbus {
        let svc = KRunnerService { state: state.clone() };
        match Connection::session().await {
            Ok(conn) => {
                if let Err(e) = conn.object_server().at("/org/kde/krunner_semantic", svc).await {
                    tracing::warn!("Failed to register D-Bus object: {}", e);
                } else if let Err(e) = conn.request_name("org.kde.krunner_semantic").await {
                    tracing::warn!("Failed to acquire D-Bus name: {}", e);
                } else {
                    tracing::info!("KRunner D-Bus service active at org.kde.krunner_semantic");
                }
                Some(conn)
            }
            Err(e) => {
                tracing::warn!("Session D-Bus unavailable ({}), continuing HTTP-only", e);
                None
            }
        }
    } else {
        None
    };

    let app = Router::new()
        .route("/", get(root_handler))
        .route("/health", get(health_handler))
        .route("/status", get(status_handler))
        .route("/search", get(search_handler))
        .route("/index", post(index_handler))
        .route("/open", post(open_handler))
        .route("/api/config", get(get_config_handler).put(put_config_handler))
        .with_state(state);

    let addr = SocketAddr::from(([127, 0, 0, 1], cfg.port));
    tracing::info!("semsearch-daemon listening on http://{}", addr);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
