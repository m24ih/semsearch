import { execFile } from "child_process";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { promisify } from "util";
import { SearchResult } from "./types";

const execFileAsync = promisify(execFile);

/**
 * Locate executable command and arguments for krunner semantic search CLI.
 */
function resolveCliCommand(): { command: string; baseArgs: string[] } {
  const homeDir = os.homedir();

  // 1. Check ~/.local/bin/krunner-semantic-search
  const localBin = path.join(homeDir, ".local", "bin", "krunner-semantic-search");
  if (fs.existsSync(localBin)) {
    return { command: localBin, baseArgs: [] };
  }

  // 2. Check installed package venv in ~/.local/share/krunner-semantic/venv/bin
  const installedVenv = path.join(homeDir, ".local", "share", "krunner-semantic", "venv", "bin", "krunner-semantic-search");
  if (fs.existsSync(installedVenv)) {
    return { command: installedVenv, baseArgs: [] };
  }

  // 3. Check development repo virtualenv python or binary
  const projectRoot = path.resolve(__dirname, "..");
  const repoVenvBin = path.join(projectRoot, "..", "..", ".venv", "bin", "krunner-semantic-search");
  if (fs.existsSync(repoVenvBin)) {
    return { command: repoVenvBin, baseArgs: [] };
  }

  const repoVenvPython = path.join(projectRoot, "..", "..", ".venv", "bin", "python3");
  if (fs.existsSync(repoVenvPython)) {
    return {
      command: repoVenvPython,
      baseArgs: ["-m", "krunner_semantic.cli"],
    };
  }

  // 4. Default to binary name in PATH
  return {
    command: "krunner-semantic-search",
    baseArgs: [],
  };
}

/**
 * Execute semantic search query via CLI with JSON output.
 *
 * @param query Search query string
 * @param limit Maximum number of results to fetch (default: 20)
 * @returns Array of SearchResult items
 */
export async function searchSemantic(query: string, limit = 20): Promise<SearchResult[]> {
  const trimmed = query.trim();
  if (!trimmed) {
    return [];
  }

  const { command, baseArgs } = resolveCliCommand();
  const args = [...baseArgs, "-q", trimmed, "-l", String(limit), "--json"];

  try {
    const { stdout, stderr } = await execFileAsync(command, args, {
      timeout: 10000,
      maxBuffer: 10 * 1024 * 1024,
      env: {
        ...process.env,
        PYTHONUNBUFFERED: "1",
      },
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

    return parsed.map((item: any) => ({
      file_path: String(item.file_path || ""),
      score: Number(item.score || 0),
      percentage: Number(item.percentage ?? Math.round(Number(item.score || 0) * 100)),
      snippet: String(item.snippet || ""),
      chunk_id: Number(item.chunk_id || 0),
      mtime: Number(item.mtime || 0),
    }));
  } catch (error: any) {
    // If invocation failed and wasn't handled, attempt python3 -m krunner_semantic.cli as a fallback
    if (command !== "python3") {
      try {
        const fallbackCmd = "python3";
        const fallbackArgs = ["-m", "krunner_semantic.cli", "-q", trimmed, "-l", String(limit), "--json"];
        const { stdout } = await execFileAsync(fallbackCmd, fallbackArgs, {
          timeout: 10000,
          maxBuffer: 10 * 1024 * 1024,
        });
        const parsed = JSON.parse(stdout.trim());
        if (Array.isArray(parsed)) {
          return parsed.map((item: any) => ({
            file_path: String(item.file_path || ""),
            score: Number(item.score || 0),
            percentage: Number(item.percentage ?? Math.round(Number(item.score || 0) * 100)),
            snippet: String(item.snippet || ""),
            chunk_id: Number(item.chunk_id || 0),
            mtime: Number(item.mtime || 0),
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
