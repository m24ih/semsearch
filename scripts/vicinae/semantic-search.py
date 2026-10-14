#!/usr/bin/env python3
# @raycast.schemaVersion 1
# @raycast.title Semantic File Search
# @raycast.mode fullOutput
# @raycast.packageName Desktop Search
# @raycast.icon 🔍
# @raycast.argument1 { "type": "text", "placeholder": "Search query..." }

"""Standalone Raycast & Vicinae Script Command for Semantic File Search.

Executes semantic queries using KRunner Semantic Search via CLI or in-process engine,
and formats results in beautiful Markdown with clickable links.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote


def resolve_cli() -> list[str]:
    """Find the best available command to execute semantic search."""
    # 1. ~/.local/bin/krunner-semantic-search
    local_bin = Path.home() / ".local" / "bin" / "krunner-semantic-search"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return [str(local_bin)]

    # 2. In PATH
    which_cli = shutil.which("krunner-semantic-search")
    if which_cli:
        return [which_cli]

    # 3. Installed venv
    installed_venv = Path.home() / ".local" / "share" / "krunner-semantic" / "venv" / "bin" / "krunner-semantic-search"
    if installed_venv.is_file() and os.access(installed_venv, os.X_OK):
        return [str(installed_venv)]

    # 4. Project virtual environment python
    repo_root = Path(__file__).resolve().parent.parent.parent
    repo_venv_python = repo_root / ".venv" / "bin" / "python3"
    if repo_venv_python.is_file():
        return [str(repo_venv_python), "-m", "krunner_semantic.cli"]

    # 5. System python fallback
    return ["python3", "-m", "krunner_semantic.cli"]


def query_semantic(query: str, limit: int = 15) -> list[dict]:
    """Execute search query and return parsed JSON results."""
    cmd = resolve_cli() + ["-q", query, "-l", str(limit), "--json"]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=15,
        )
        output = proc.stdout.strip()
        if not output:
            return []
        return json.loads(output)
    except Exception as exc:
        # Fallback to direct in-process search if CLI invocation fails
        try:
            from krunner_semantic.cli import query_in_process
            return query_in_process(query=query, limit=limit)
        except Exception:
            print(f"**Error executing semantic search:** {exc}", file=sys.stderr)
            return []


def format_markdown_results(query: str, items: list[dict]) -> str:
    """Format the results into clean, readable Markdown with clickable file URLs."""
    if not items:
        return f"# Semantic File Search\n\nNo matching documents found for: **{query}**"

    lines = [
        f"# Semantic Search Results for \"{query}\"",
        f"*Found {len(items)} matching document{'s' if len(items) != 1 else ''}*",
        "",
        "---",
        "",
    ]

    for idx, item in enumerate(items, 1):
        file_path = str(item.get("file_path", ""))
        percentage = int(item.get("percentage", 0))
        score = float(item.get("score", 0.0))
        snippet = str(item.get("snippet", "")).strip()
        path_obj = Path(file_path)
        file_name = path_obj.name or file_path

        # URL encode path for safe file:// uri
        encoded_path = quote(file_path, safe="/:")
        file_url = f"file://{encoded_path}"

        lines.append(f"### {idx}. [{file_name}]({file_url})")
        lines.append(f"**Confidence:** `{percentage}%` (score: {score:.3f})  ")
        lines.append(f"**Path:** `{file_path}`")
        if snippet:
            lines.append("")
            lines.append(f"> {snippet}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        print("# Semantic File Search\n\nPlease provide a search query.")
        sys.exit(0)

    query = sys.argv[1].strip()
    results = query_semantic(query)
    output = format_markdown_results(query, results)
    print(output)


if __name__ == "__main__":
    main()
