# Vicinae & Raycast Semantic Search Integration Plan

## Executive Summary
This implementation plan outlines the architectural decoupling and extension development required to make **KRunner Semantic Search** first-class compatible with **Vicinae** (Linux) and **Raycast** (macOS/Windows). 

As the **Antigravity Orchestrator (Patron)**, I will coordinate the tasks, delegate atomic implementations to headless worker agents (local Ollama / Level 0-3 CLI workers / subagents), enforce English code and comment standards, and rigorously verify each deliverable before merging.

---

## Architectural Design

### 1. In-Memory Daemon IPC vs. Raw Cold-Start CLI
- **Problem:** Reloading the 333 MB EmbeddingGemma 2 GGUF model (`llama-cpp-python`) on every keystroke incurs 300–600ms latency, which breaks Vicinae's real-time typing experience.
- **Solution:** The background `systemd` daemon (`krunner-semantic-daemon`) already keeps the embedder in VRAM/RAM. We expose a fast D-Bus method:
  `org.kde.krunner_semantic -> SearchJson(query: string, limit: int) -> string (JSON)`
- **CLI Client (`semantic-search-cli` / `krunner-semantic-search`):**
  - A lightweight binary/entrypoint that queries the running daemon via D-Bus in **<5ms**.
  - If the daemon is temporarily offline, it cleanly falls back to standalone execution using `StorageManager` and `GemmaEmbedder`.

### 2. Vicinae & Raycast Native Extension
- A dedicated Raycast extension built with `@raycast/api` (React & TypeScript) located in `extensions/vicinae/`.
- Features:
  - `<List>` with debounced `onSearchTextChange` (~150ms).
  - Search items displaying filename, MIME icon, relevance percentage (`88% match`).
  - `<List.Item.Detail>` previewing the matched textual chunk with highlighted context and path.
  - `<ActionPanel>` with `Action.Open`, `Action.ShowInFinder`, `Action.CopyToClipboard` (path & snippet), and `Action.OpenWith`.
- Symlinked into `~/.local/share/vicinae/extensions/` for native Vicinae discovery.

### 3. Standalone Script Command Fallback
- A zero-build Python Script Command (`@raycast.schemaVersion 1`) taking an argument for quick launcher execution without requiring Node.js.

---

## Proposed File Structure

```
krunner-semantic-search/
├── src/
│   └── krunner_semantic/
│       ├── daemon.py              # Add SearchJson D-Bus method
│       ├── cli.py                 # New standalone query CLI (semantic-search-cli)
│       └── ...
├── extensions/
│   └── vicinae/                   # Raycast/Vicinae Extension
│       ├── package.json           # Manifest with @raycast/api
│       ├── tsconfig.json
│       ├── assets/
│       │   └── icon.png
│       └── src/
│           ├── index.tsx          # Main Search View (<List> + <Detail>)
│           ├── types.ts           # SearchResult interfaces
│           └── client.ts          # IPC/CLI execution helper
├── scripts/
│   └── vicinae/
│       └── semantic-search.py     # Standalone Raycast/Vicinae Script Command
├── install.sh                     # Updated to auto-detect and install Vicinae extension
└── tests/
    └── test_cli.py                # Unit tests for CLI and SearchJson
```

---

## Task Decomposition & Headless Worker Allocation

### Task 1: Core Engine Daemon IPC & CLI Client
- **Assigned Worker:** Subagent / Local Worker (Level 0 / `self`)
- **Directives:**
  1. In `src/krunner_semantic/daemon.py`, add `@method()` `SearchJson(query: "s", limit: "i") -> "s"` returning structured JSON containing `file_path`, `score`, `percentage`, `snippet`, `chunk_id`, and `mtime`.
  2. Implement `src/krunner_semantic/cli.py` with entrypoint `krunner-semantic-search` / `semantic-search-cli` supporting `--query`, `--limit`, `--json`, and `--threshold`.
  3. Register entrypoint in `pyproject.toml`.
  4. Write unit tests in `tests/test_cli.py`.
- **Patron Verification Gate:** Run `pytest tests/test_cli.py -v` and test D-Bus latency (`time semantic-search-cli --query "test" --json`).

### Task 2: Raycast / Vicinae Extension (`extensions/vicinae`)
- **Assigned Worker:** Headless Worker (Level 1 / `self` subagent)
- **Directives:**
  1. Scaffold `extensions/vicinae/package.json` with commands: `search` (mode: `view`, title: `Semantic File Search`).
  2. Implement `src/client.ts` to execute `krunner-semantic-search --query ... --json` with proper error handling when daemon is indexing or model is downloading.
  3. Implement `src/index.tsx` using `@raycast/api`: `<List>`, `<List.Item>`, `<List.Item.Detail>`, and `<ActionPanel>`.
  4. Build bundle (`npm run build`).
- **Patron Verification Gate:** Verify bundle syntax, types, and inspect generated output.

### Task 3: Standalone Script Command
- **Assigned Worker:** Local Worker (Level 0)
- **Directives:**
  1. Create `scripts/vicinae/semantic-search.py` with `@raycast.schemaVersion 1` headers.
  2. Execute query via CLI and render terminal/fullOutput markdown results with clickable links.
  3. Validate with `vicinae script check scripts/vicinae/semantic-search.py`.
- **Patron Verification Gate:** Confirm `vicinae script check` exits code 0.

### Task 4: Installer Integration & Live Testing in Vicinae
- **Assigned Worker:** Antigravity Orchestrator (Patron)
- **Directives:**
  1. Update `install.sh` and `uninstall.sh` to detect `/usr/bin/vicinae` or `~/.local/share/vicinae`.
  2. Symlink/install extension into `~/.local/share/vicinae/extensions/krunner-semantic-search`.
  3. Restart/ping vicinae server (`vicinae cmd ls`).
  4. Perform live search query test through Vicinae launcher.
  5. Update `README.md` with instructions for Vicinae & Raycast users.

---

## Evidence & Verification Strategy
- **Unit Tests:** `pytest tests/` passing 100%.
- **Latency Benchmarks:** IPC query roundtrip < 20ms.
- **Vicinae CLI Check:** `vicinae cmd ls` correctly discovers `@krunner/semantic-search:search`.
- **Secret Scanning:** Run `gitleaks git --staged` before any commit.
