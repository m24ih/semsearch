import { Action, ActionPanel, Icon, List, showToast, Toast } from "@raycast/api";
import * as path from "path";
import { useEffect, useRef, useState } from "react";
import { searchSemantic } from "./client";
import { SearchResult } from "./types";

/**
 * Returns an appropriate icon based on file extension.
 */
function getFileIcon(filePath: string): Icon {
  const ext = path.extname(filePath).toLowerCase();

  switch (ext) {
    case ".pdf":
      return Icon.Book;
    case ".md":
    case ".markdown":
    case ".txt":
    case ".org":
    case ".rst":
      return Icon.Document;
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
      return Icon.Code;
    case ".png":
    case ".jpg":
    case ".jpeg":
    case ".webp":
    case ".gif":
    case ".svg":
    case ".bmp":
      return Icon.Image;
    case ".mp4":
    case ".mkv":
    case ".mov":
    case ".avi":
    case ".webm":
      return Icon.Video;
    default:
      return Icon.Document;
  }
}

/**
 * Build rich markdown content for the Detail view pane.
 */
function buildDetailMarkdown(item: SearchResult): string {
  const fileName = path.basename(item.file_path);
  const formattedScore = `${item.percentage}% match (score: ${item.score.toFixed(3)})`;
  const mtimeDate = item.mtime > 0 ? new Date(item.mtime * 1000).toLocaleString() : "Unknown";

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

export default function Command() {
  const [searchText, setSearchText] = useState("");
  const [results, setResults] = useState<SearchResult[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const timerRef = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => {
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
      } catch (err: any) {
        showToast({
          style: Toast.Style.Failure,
          title: "Semantic search failed",
          message: err?.message || String(err),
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

  return (
    <List
      isShowingDetail
      isLoading={isLoading}
      searchBarPlaceholder="Search documents and files by meaning..."
      onSearchTextChange={setSearchText}
      throttle
    >
      {results.length === 0 ? (
        <List.EmptyView
          icon={Icon.MagnifyingGlass}
          title={searchText.trim() ? "No semantic matches found" : "Semantic File Search"}
          description={
            searchText.trim()
              ? "Try rephrasing your search query or concepts."
              : "Type keywords, phrases, or conceptual queries to search local indexed files."
          }
        />
      ) : (
        <List.Section title={`Results (${results.length})`}>
          {results.map((item, index) => {
            const fileName = path.basename(item.file_path);
            const dirName = path.dirname(item.file_path);

            return (
              <List.Item
                key={`${item.file_path}-${item.chunk_id || index}`}
                title={fileName}
                subtitle={dirName}
                icon={getFileIcon(item.file_path)}
                accessories={[
                  {
                    text: `${item.percentage}%`,
                    tooltip: `Score: ${item.score.toFixed(3)}`,
                  },
                ]}
                detail={
                  <List.Item.Detail
                    markdown={buildDetailMarkdown(item)}
                    metadata={
                      <List.Item.Detail.Metadata>
                        <List.Item.Detail.Metadata.Label title="File Name" text={fileName} />
                        <List.Item.Detail.Metadata.Label title="Path" text={item.file_path} />
                        <List.Item.Detail.Metadata.Separator />
                        <List.Item.Detail.Metadata.Label title="Score" text={`${item.percentage}%`} />
                        <List.Item.Detail.Metadata.Label title="Raw Score" text={item.score.toFixed(4)} />
                        {item.mtime > 0 && (
                          <List.Item.Detail.Metadata.Label
                            title="Modified"
                            text={new Date(item.mtime * 1000).toLocaleString()}
                          />
                        )}
                      </List.Item.Detail.Metadata>
                    }
                  />
                }
                actions={
                  <ActionPanel>
                    <ActionPanel.Section title="File Actions">
                      <Action.Open title="Open File" target={item.file_path} />
                      <Action.ShowInFinder title="Show in File Manager" path={item.file_path} />
                    </ActionPanel.Section>
                    <ActionPanel.Section title="Clipboard">
                      <Action.CopyToClipboard
                        title="Copy File Path"
                        content={item.file_path}
                        shortcut={{ modifiers: ["cmd"], key: "c" }}
                      />
                      <Action.CopyToClipboard
                        title="Copy Snippet"
                        content={item.snippet}
                        shortcut={{ modifiers: ["cmd", "shift"], key: "c" }}
                      />
                    </ActionPanel.Section>
                  </ActionPanel>
                }
              />
            );
          })}
        </List.Section>
      )}
    </List>
  );
}
