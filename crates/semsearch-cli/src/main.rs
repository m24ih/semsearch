use anyhow::Result;
use clap::{Parser, Subcommand};
use semsearch_core::{
    store::Searcher, Config, FileKind, Indexer, SidecarClient, Storage,
};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "semsearch", about = "100% local multimodal semantic search CLI")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Index configured watch directories or explicit paths
    Index {
        #[arg(help = "Directories to index (defaults to config watch_dirs)")]
        paths: Vec<PathBuf>,
        #[arg(long, help = "Force re-indexing unchanged files")]
        force: bool,
    },
    /// Search the local multimodal index
    Search {
        query: String,
        #[arg(long, default_value = "all")]
        kind: String,
        #[arg(short, long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Show index statistics
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Open a search hit at its exact page / timestamp / Obsidian note
    Open {
        path: String,
        #[arg(long)]
        loc: Option<f64>,
        #[arg(long)]
        vault: Option<String>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "semsearch=info,semsearch_core=warn".into()),
        )
        .init();

    let cli = Cli::parse();
    let cfg = Config::load()?;
    cfg.ensure_dirs()?;

    match cli.cmd {
        Cmd::Index { paths, force } => {
            let roots = if paths.is_empty() {
                cfg.watch_dirs.clone()
            } else {
                paths
            };
            let storage = Arc::new(Storage::open(&cfg.db_path)?);
            let sidecar = SidecarClient::new(cfg.clone());
            let indexer = Indexer::new(cfg, storage, sidecar);
            let stats = indexer
                .index_roots_with_progress(&roots, force, |p| {
                    use std::io::Write;
                    let name: String = p.current_file.chars().take(35).collect();
                    eprint!(
                        "\r[{:5.1}% | {}/{} | rem: {}] idx: {} | skip: {} | err: {} — {:<35}",
                        p.percent, p.scanned, p.total, p.remaining, p.indexed, p.skipped, p.errors, name
                    );
                    let _ = std::io::stderr().flush();
                })
                .await?;
            eprintln!();
            println!(
                "Done: scanned={}, indexed={}, skipped={}, deleted={}, errors={}",
                stats.scanned, stats.indexed, stats.skipped, stats.deleted, stats.errors
            );
        }
        Cmd::Search {
            query,
            kind,
            limit,
            json,
        } => {
            // Try running daemon first for instant query
            let url = format!(
                "http://127.0.0.1:{}/search?q={}&limit={}&kind={}",
                cfg.port,
                urlencoding(&query),
                limit,
                kind
            );
            if let Ok(resp) = reqwest::Client::new()
                .get(&url)
                .timeout(std::time::Duration::from_secs(10))
                .send()
                .await
            {
                if resp.status().is_success() {
                    let body = resp.text().await?;
                    if json {
                        println!("{}", body);
                    } else {
                        let parsed: semsearch_core::SearchResponse = serde_json::from_str(&body)?;
                        print_human(&parsed);
                    }
                    return Ok(());
                }
            }

            // Fallback: direct local search
            let storage = Arc::new(Storage::open(&cfg.db_path)?);
            let searcher = Searcher::new(storage);
            let sidecar = SidecarClient::new(cfg);
            let qvec = sidecar.embed_query(&query).await.ok();
            sidecar.shutdown().await;

            let kf = match kind.to_lowercase().as_str() {
                "obsidian" => Some(FileKind::Obsidian),
                "image" => Some(FileKind::Image),
                "video" => Some(FileKind::Video),
                "audio" => Some(FileKind::Audio),
                "pdf" => Some(FileKind::Pdf),
                "document" => Some(FileKind::Document),
                "code" => Some(FileKind::Code),
                _ => None,
            };
            let resp = searcher.search(&query, qvec.as_deref(), kf, limit)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&resp)?);
            } else {
                print_human(&resp);
            }
        }
        Cmd::Status { json } => {
            let storage = Storage::open(&cfg.db_path)?;
            let stats = storage.stats()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                println!(
                    "Files: {} (errors: {}), Segments: {}, DB: {:.2} MB",
                    stats.total_files,
                    stats.error_files,
                    stats.total_segments,
                    stats.db_size_bytes as f64 / (1024.0 * 1024.0)
                );
                for (k, v) in stats.by_kind {
                    println!("  - {}: {}", k, v);
                }
            }
        }
        Cmd::Open { path, loc, vault } => {
            if let Some(v) = vault {
                let stem = std::path::Path::new(&path)
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                let uri = format!("obsidian://open?vault={}&file={}", urlencoding(&v), urlencoding(&stem));
                Command::new("xdg-open").arg(uri).spawn()?;
            } else if path.to_lowercase().ends_with(".pdf") && loc.is_some() {
                let p = loc.unwrap() as i64;
                if Command::new("okular").args(["-p", &p.to_string(), &path]).spawn().is_err() {
                    Command::new("xdg-open").arg(&path).spawn()?;
                }
            } else if matches!(
                std::path::Path::new(&path).extension().and_then(|e| e.to_str()).map(|s| s.to_lowercase()).as_deref(),
                Some("mp4" | "mkv" | "mov" | "webm" | "mp3" | "wav" | "m4a" | "flac" | "ogg")
            ) && loc.is_some() {
                let sec = loc.unwrap();
                if Command::new("mpv").args([&format!("--start={:.1}", sec), &path]).spawn().is_err() {
                    Command::new("xdg-open").arg(&path).spawn()?;
                }
            } else {
                Command::new("xdg-open").arg(&path).spawn()?;
            }
        }
    }

    Ok(())
}

fn print_human(resp: &semsearch_core::SearchResponse) {
    println!(
        "Query: '{}' — {} strong, {} weaker ({} ms)",
        resp.query, resp.strong_count, resp.weak_count, resp.took_ms
    );
    for h in &resp.results {
        let loc_str = match (h.kind, h.loc) {
            (FileKind::Pdf, Some(p)) => format!(" [p. {}]", p as i64),
            (FileKind::Video | FileKind::Audio, Some(s)) => {
                let sec = s as u64;
                format!(" [{}:{:02}]", sec / 60, sec % 60)
            }
            (FileKind::Obsidian, _) => h
                .vault_name
                .as_deref()
                .map(|v| format!(" [Obsidian: {}]", v))
                .unwrap_or_default(),
            _ => String::new(),
        };
        println!(
            "  [{:.3}] {}{} — {}",
            h.score, h.file_name, loc_str, h.path
        );
    }
}

fn urlencoding(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_' || *b == b'.' {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}
