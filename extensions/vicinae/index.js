"use strict";
var __create = Object.create;
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __getProtoOf = Object.getPrototypeOf;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __export = (target, all) => {
  for (var name in all)
    __defProp(target, name, { get: all[name], enumerable: true });
};
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toESM = (mod, isNodeMode, target) => (target = mod != null ? __create(__getProtoOf(mod)) : {}, __copyProps(
  // If the importer is in node compatibility mode or this is not an ESM
  // file that has been converted to a CommonJS file using a Babel-
  // compatible transform (i.e. "__esModule" has not been set), then set
  // "default" to the CommonJS "module.exports" for node compatibility.
  isNodeMode || !mod || !mod.__esModule ? __defProp(target, "default", { value: mod, enumerable: true }) : target,
  mod
));
var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

// src/index.tsx
var index_exports = {};
__export(index_exports, {
  default: () => Command
});
module.exports = __toCommonJS(index_exports);
var import_api = require("@raycast/api");
var fs2 = __toESM(require("fs"));
var path2 = __toESM(require("path"));
var import_react = require("react");

// src/client.ts
var import_child_process = require("child_process");
var fs = __toESM(require("fs"));
var os = __toESM(require("os"));
var path = __toESM(require("path"));
var import_util = require("util");
var execFileAsync = (0, import_util.promisify)(import_child_process.execFile);
var DAEMON_URL = process.env.SEMSEARCH_URL || "http://127.0.0.1:47821";
function resolveCliBinary() {
  const homeDir = os.homedir();
  const candidates = [
    path.join(homeDir, ".local", "bin", "semsearch"),
    path.resolve(__dirname, "..", "..", "target", "release", "semsearch"),
    path.resolve(__dirname, "..", "..", "target", "debug", "semsearch")
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      return p;
    }
  }
  return "semsearch";
}
async function searchSemantic(query, kind = "all", limit = 30) {
  const trimmed = query.trim();
  if (!trimmed) {
    return { query: "", results: [], strong_count: 0, weak_count: 0, took_ms: 0 };
  }
  try {
    const url = `${DAEMON_URL}/search?q=${encodeURIComponent(trimmed)}&kind=${encodeURIComponent(kind)}&limit=${limit}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 6e3);
    const resp = await fetch(url, { signal: controller.signal });
    clearTimeout(timer);
    if (resp.ok) {
      return await resp.json();
    }
  } catch {
  }
  const bin = resolveCliBinary();
  const { stdout } = await execFileAsync(
    bin,
    ["search", trimmed, "--kind", kind, "--limit", String(limit), "--json"],
    { timeout: 15e3, maxBuffer: 10 * 1024 * 1024 }
  );
  return JSON.parse(stdout.trim());
}
async function openSearchHit(hit) {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3e3);
    const resp = await fetch(`${DAEMON_URL}/open`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        path: hit.path,
        kind: hit.kind,
        loc: hit.loc,
        vault_name: hit.vault_name,
        open_uri: hit.open_uri
      }),
      signal: controller.signal
    });
    clearTimeout(timer);
    if (resp.ok) {
      return;
    }
  } catch {
  }
  const bin = resolveCliBinary();
  const args = ["open", hit.path];
  if (hit.loc != null) {
    args.push("--loc", String(hit.loc));
  }
  if (hit.vault_name) {
    args.push("--vault", hit.vault_name);
  }
  await execFileAsync(bin, args, { timeout: 5e3 });
}

// src/index.tsx
var import_jsx_runtime = require("react/jsx-runtime");
function getKindIcon(kind) {
  switch (kind) {
    case "obsidian":
      return import_api.Icon.Document;
    case "image":
      return import_api.Icon.Image;
    case "video":
      return import_api.Icon.Video;
    case "audio":
      return import_api.Icon.Music;
    case "pdf":
      return import_api.Icon.Book;
    case "code":
      return import_api.Icon.Code;
    default:
      return import_api.Icon.TextDocument;
  }
}
function formatLocationBadge(hit) {
  if (hit.kind === "pdf" && hit.loc != null) {
    return `p. ${Math.round(hit.loc)}`;
  }
  if ((hit.kind === "video" || hit.kind === "audio") && hit.loc != null) {
    const sec = Math.max(0, Math.floor(hit.loc));
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${m}:${String(s).padStart(2, "0")}`;
  }
  if (hit.kind === "obsidian" && hit.vault_name) {
    return `Obsidian \xB7 ${hit.vault_name}`;
  }
  if (hit.segment_kind === "ocr") {
    return "OCR";
  }
  return void 0;
}
function buildDetailMarkdown(hit) {
  const loc = formatLocationBadge(hit);
  const parts = [`# ${hit.file_name}`];
  if (hit.thumb_path && fs2.existsSync(hit.thumb_path)) {
    parts.push(`![preview](file://${hit.thumb_path})`);
  }
  parts.push(`**Path:** \`${hit.path}\``);
  if (loc) {
    parts.push(`**Location:** ${loc}`);
  }
  if (hit.z_score != null) {
    parts.push(`**Match:** z=${hit.z_score.toFixed(2)} (score ${hit.score.toFixed(3)})`);
  }
  parts.push("---");
  parts.push(hit.excerpt ? hit.excerpt : "_No text excerpt._");
  return parts.join("\n\n");
}
function Command() {
  const [searchText, setSearchText] = (0, import_react.useState)("");
  const [kindFilter, setKindFilter] = (0, import_react.useState)("all");
  const [results, setResults] = (0, import_react.useState)([]);
  const [tookMs, setTookMs] = (0, import_react.useState)(0);
  const [isLoading, setIsLoading] = (0, import_react.useState)(false);
  const timerRef = (0, import_react.useRef)(null);
  (0, import_react.useEffect)(() => {
    const trimmed = searchText.trim();
    if (timerRef.current) {
      clearTimeout(timerRef.current);
    }
    if (!trimmed) {
      setResults([]);
      setIsLoading(false);
      return;
    }
    setIsLoading(true);
    timerRef.current = setTimeout(async () => {
      try {
        const resp = await searchSemantic(trimmed, kindFilter, 30);
        setResults(resp.results);
        setTookMs(resp.took_ms);
      } catch (err) {
        (0, import_api.showToast)({
          style: import_api.Toast.Style.Failure,
          title: "Semantic search failed",
          message: err?.message || String(err)
        });
      } finally {
        setIsLoading(false);
      }
    }, 120);
    return () => {
      if (timerRef.current) {
        clearTimeout(timerRef.current);
      }
    };
  }, [searchText, kindFilter]);
  const strongHits = results.filter((r) => r.strong);
  const weakHits = results.filter((r) => !r.strong);
  const renderItem = (hit, idx) => {
    const badge = formatLocationBadge(hit);
    const accessories = [];
    if (badge) {
      accessories.push({ text: badge });
    }
    accessories.push({
      text: `${Math.round(Math.min(1, Math.max(0, hit.score)) * 100)}%`,
      tooltip: hit.z_score != null ? `z-score: ${hit.z_score.toFixed(2)}` : void 0
    });
    return /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
      import_api.List.Item,
      {
        title: hit.file_name,
        subtitle: path2.dirname(hit.path),
        icon: getKindIcon(hit.kind),
        accessories,
        detail: /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
          import_api.List.Item.Detail,
          {
            markdown: buildDetailMarkdown(hit),
            metadata: /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(import_api.List.Item.Detail.Metadata, { children: [
              /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Item.Detail.Metadata.Label, { title: "Type", text: hit.kind.toUpperCase() }),
              /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Item.Detail.Metadata.Label, { title: "Modality", text: hit.modality }),
              badge && /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Item.Detail.Metadata.Label, { title: "Location", text: badge }),
              hit.mtime > 0 && /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
                import_api.List.Item.Detail.Metadata.Label,
                {
                  title: "Modified",
                  text: new Date(hit.mtime * 1e3).toLocaleString()
                }
              )
            ] })
          }
        ),
        actions: /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(import_api.ActionPanel, { children: [
          /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(import_api.ActionPanel.Section, { title: "Open", children: [
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
              import_api.Action,
              {
                title: badge ? `Open at ${badge}` : "Open",
                icon: import_api.Icon.ArrowRight,
                onAction: async () => {
                  try {
                    await openSearchHit(hit);
                  } catch (e) {
                    (0, import_api.showToast)({ style: import_api.Toast.Style.Failure, title: "Open failed", message: String(e) });
                  }
                }
              }
            ),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.Action.Open, { title: "Open File Normally", target: hit.path }),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.Action.ShowInFinder, { title: "Show in File Manager", path: hit.path })
          ] }),
          /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(import_api.ActionPanel.Section, { title: "Clipboard", children: [
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.Action.CopyToClipboard, { title: "Copy File Path", content: hit.path }),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.Action.CopyToClipboard, { title: "Copy Excerpt", content: hit.excerpt })
          ] })
        ] })
      },
      `${hit.file_id}-${hit.segment_id}-${idx}`
    );
  };
  return /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
    import_api.List,
    {
      isShowingDetail: true,
      isLoading,
      searchBarPlaceholder: "Search photos, videos, audio, PDFs, Obsidian notes...",
      onSearchTextChange: setSearchText,
      searchBarAccessory: /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(
        import_api.List.Dropdown,
        {
          tooltip: "Filter by file type",
          value: kindFilter,
          onChange: (val) => setKindFilter(val),
          children: [
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Dropdown.Item, { title: "All Types", value: "all" }),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Dropdown.Item, { title: "Obsidian Notes", value: "obsidian" }),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Dropdown.Item, { title: "Photos & Screenshots", value: "image" }),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Dropdown.Item, { title: "Videos", value: "video" }),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Dropdown.Item, { title: "Audio", value: "audio" }),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Dropdown.Item, { title: "PDFs", value: "pdf" }),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Dropdown.Item, { title: "Documents", value: "document" }),
            /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Dropdown.Item, { title: "Code", value: "code" })
          ]
        }
      ),
      throttle: true,
      children: results.length === 0 ? /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
        import_api.List.EmptyView,
        {
          icon: import_api.Icon.MagnifyingGlass,
          title: searchText.trim() ? "No multimodal matches found" : "Local Semantic Search (v2)",
          description: searchText.trim() ? "Try different words or switch the category filter." : "100% local EmbeddingGemma 2 search across images, videos, audio, PDFs, screenshots (OCR) & Obsidian."
        }
      ) : /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(import_jsx_runtime.Fragment, { children: [
        strongHits.length > 0 && /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Section, { title: `Matches (${strongHits.length}) \xB7 ${tookMs} ms`, children: strongHits.map(renderItem) }),
        weakHits.length > 0 && /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Section, { title: `Weaker (${weakHits.length})`, children: weakHits.map(renderItem) })
      ] })
    }
  );
}
