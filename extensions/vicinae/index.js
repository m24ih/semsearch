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
var path2 = __toESM(require("path"));
var import_react = require("react");

// src/client.ts
var import_child_process = require("child_process");
var fs = __toESM(require("fs"));
var os = __toESM(require("os"));
var path = __toESM(require("path"));
var import_util = require("util");
var execFileAsync = (0, import_util.promisify)(import_child_process.execFile);
function resolveCliCommand() {
  const homeDir = os.homedir();
  const localBin = path.join(homeDir, ".local", "bin", "krunner-semantic-search");
  if (fs.existsSync(localBin)) {
    return { command: localBin, baseArgs: [] };
  }
  const installedVenv = path.join(homeDir, ".local", "share", "krunner-semantic", "venv", "bin", "krunner-semantic-search");
  if (fs.existsSync(installedVenv)) {
    return { command: installedVenv, baseArgs: [] };
  }
  const projectRoot = path.resolve(__dirname, "..");
  const repoVenvBin = path.join(projectRoot, "..", "..", ".venv", "bin", "krunner-semantic-search");
  if (fs.existsSync(repoVenvBin)) {
    return { command: repoVenvBin, baseArgs: [] };
  }
  const repoVenvPython = path.join(projectRoot, "..", "..", ".venv", "bin", "python3");
  if (fs.existsSync(repoVenvPython)) {
    return {
      command: repoVenvPython,
      baseArgs: ["-m", "krunner_semantic.cli"]
    };
  }
  return {
    command: "krunner-semantic-search",
    baseArgs: []
  };
}
async function searchSemantic(query, limit = 20) {
  const trimmed = query.trim();
  if (!trimmed) {
    return [];
  }
  const { command, baseArgs } = resolveCliCommand();
  const args = [...baseArgs, "-q", trimmed, "-l", String(limit), "--json"];
  try {
    const { stdout, stderr } = await execFileAsync(command, args, {
      timeout: 1e4,
      maxBuffer: 10 * 1024 * 1024,
      env: {
        ...process.env,
        PYTHONUNBUFFERED: "1"
      }
    });
    if (stderr && stderr.trim().length > 0) {
      console.warn("CLI stderr:", stderr);
    }
    const trimmedOut = stdout.trim();
    if (!trimmedOut) {
      return [];
    }
    const parsed = JSON.parse(trimmedOut);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed.map((item) => ({
      file_path: String(item.file_path || ""),
      score: Number(item.score || 0),
      percentage: Number(item.percentage ?? Math.round(Number(item.score || 0) * 100)),
      snippet: String(item.snippet || ""),
      chunk_id: Number(item.chunk_id || 0),
      mtime: Number(item.mtime || 0)
    }));
  } catch (error) {
    if (command !== "python3") {
      try {
        const fallbackCmd = "python3";
        const fallbackArgs = ["-m", "krunner_semantic.cli", "-q", trimmed, "-l", String(limit), "--json"];
        const { stdout } = await execFileAsync(fallbackCmd, fallbackArgs, {
          timeout: 1e4,
          maxBuffer: 10 * 1024 * 1024
        });
        const parsed = JSON.parse(stdout.trim());
        if (Array.isArray(parsed)) {
          return parsed.map((item) => ({
            file_path: String(item.file_path || ""),
            score: Number(item.score || 0),
            percentage: Number(item.percentage ?? Math.round(Number(item.score || 0) * 100)),
            snippet: String(item.snippet || ""),
            chunk_id: Number(item.chunk_id || 0),
            mtime: Number(item.mtime || 0)
          }));
        }
      } catch (innerError) {
        console.error("Fallback search failed:", innerError);
      }
    }
    console.error("Semantic search failed:", error);
    throw error;
  }
}

// src/index.tsx
var import_jsx_runtime = require("react/jsx-runtime");
function getFileIcon(filePath) {
  const ext = path2.extname(filePath).toLowerCase();
  switch (ext) {
    case ".pdf":
      return import_api.Icon.Book;
    case ".md":
    case ".markdown":
    case ".txt":
    case ".org":
    case ".rst":
      return import_api.Icon.Document;
    case ".py":
    case ".js":
    case ".jsx":
    case ".ts":
    case ".tsx":
    case ".rs":
    case ".cpp":
    case ".c":
    case ".h":
    case ".hpp":
    case ".java":
    case ".kt":
    case ".go":
    case ".sh":
    case ".bash":
    case ".html":
    case ".css":
    case ".json":
    case ".yaml":
    case ".yml":
    case ".toml":
      return import_api.Icon.Code;
    case ".png":
    case ".jpg":
    case ".jpeg":
    case ".webp":
    case ".gif":
    case ".svg":
    case ".bmp":
      return import_api.Icon.Image;
    case ".mp4":
    case ".mkv":
    case ".mov":
    case ".avi":
    case ".webm":
      return import_api.Icon.Video;
    default:
      return import_api.Icon.Document;
  }
}
function buildDetailMarkdown(item) {
  const fileName = path2.basename(item.file_path);
  const formattedScore = `${item.percentage}% match (score: ${item.score.toFixed(3)})`;
  const mtimeDate = item.mtime > 0 ? new Date(item.mtime * 1e3).toLocaleString() : "Unknown";
  return `
# ${fileName}

**Path**: \`${item.file_path}\`  
**Match Confidence**: ${formattedScore}  
**Last Modified**: ${mtimeDate}

---

### Snippet / Excerpt
${item.snippet || "_No snippet preview available._"}
`;
}
function Command() {
  const [searchText, setSearchText] = (0, import_react.useState)("");
  const [results, setResults] = (0, import_react.useState)([]);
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
        const items = await searchSemantic(trimmed, 25);
        setResults(items);
      } catch (err) {
        (0, import_api.showToast)({
          style: import_api.Toast.Style.Failure,
          title: "Semantic search failed",
          message: err?.message || String(err)
        });
      } finally {
        setIsLoading(false);
      }
    }, 150);
    return () => {
      if (timerRef.current) {
        clearTimeout(timerRef.current);
      }
    };
  }, [searchText]);
  return /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
    import_api.List,
    {
      isShowingDetail: true,
      isLoading,
      searchBarPlaceholder: "Search documents and files by meaning...",
      onSearchTextChange: setSearchText,
      throttle: true,
      children: results.length === 0 ? /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
        import_api.List.EmptyView,
        {
          icon: import_api.Icon.MagnifyingGlass,
          title: searchText.trim() ? "No semantic matches found" : "Semantic File Search",
          description: searchText.trim() ? "Try rephrasing your search query or concepts." : "Type keywords, phrases, or conceptual queries to search local indexed files."
        }
      ) : /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Section, { title: `Results (${results.length})`, children: results.map((item, index) => {
        const fileName = path2.basename(item.file_path);
        const dirName = path2.dirname(item.file_path);
        return /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
          import_api.List.Item,
          {
            title: fileName,
            subtitle: dirName,
            icon: getFileIcon(item.file_path),
            accessories: [
              {
                text: `${item.percentage}%`,
                tooltip: `Score: ${item.score.toFixed(3)}`
              }
            ],
            detail: /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
              import_api.List.Item.Detail,
              {
                markdown: buildDetailMarkdown(item),
                metadata: /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(import_api.List.Item.Detail.Metadata, { children: [
                  /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Item.Detail.Metadata.Label, { title: "File Name", text: fileName }),
                  /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Item.Detail.Metadata.Label, { title: "Path", text: item.file_path }),
                  /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Item.Detail.Metadata.Separator, {}),
                  /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Item.Detail.Metadata.Label, { title: "Score", text: `${item.percentage}%` }),
                  /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.List.Item.Detail.Metadata.Label, { title: "Raw Score", text: item.score.toFixed(4) }),
                  item.mtime > 0 && /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
                    import_api.List.Item.Detail.Metadata.Label,
                    {
                      title: "Modified",
                      text: new Date(item.mtime * 1e3).toLocaleString()
                    }
                  )
                ] })
              }
            ),
            actions: /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(import_api.ActionPanel, { children: [
              /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(import_api.ActionPanel.Section, { title: "File Actions", children: [
                /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.Action.Open, { title: "Open File", target: item.file_path }),
                /* @__PURE__ */ (0, import_jsx_runtime.jsx)(import_api.Action.ShowInFinder, { title: "Show in File Manager", path: item.file_path })
              ] }),
              /* @__PURE__ */ (0, import_jsx_runtime.jsxs)(import_api.ActionPanel.Section, { title: "Clipboard", children: [
                /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
                  import_api.Action.CopyToClipboard,
                  {
                    title: "Copy File Path",
                    content: item.file_path,
                    shortcut: { modifiers: ["cmd"], key: "c" }
                  }
                ),
                /* @__PURE__ */ (0, import_jsx_runtime.jsx)(
                  import_api.Action.CopyToClipboard,
                  {
                    title: "Copy Snippet",
                    content: item.snippet,
                    shortcut: { modifiers: ["cmd", "shift"], key: "c" }
                  }
                )
              ] })
            ] })
          },
          `${item.file_path}-${item.chunk_id || index}`
        );
      }) })
    }
  );
}
