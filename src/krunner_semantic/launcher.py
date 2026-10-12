"""Launcher utility for KRunner Semantic Search.

Opens KDE Plasma KRunner pre-filled with the configured semantic search prefix
or launches KRunner in single-runner mode.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

from krunner_semantic.config import load_config

logger = logging.getLogger("krunner_semantic.launcher")


def open_krunner(
    query: Optional[str] = None,
    exclusive: bool = False,
    config_path: Optional[Path] = None,
) -> bool:
    """Launch KRunner pre-filled with the semantic search keyword.

    Args:
        query: Specific query string. If None, uses configured trigger_prefix.
        exclusive: If True, opens KRunner exclusively focusing on krunner_semantic.
        config_path: Optional path to config.toml.

    Returns:
        True if KRunner command was dispatched successfully, False otherwise.
    """
    config = load_config(config_path)

    if query is None:
        prefix = config.trigger_prefix.strip()
        query = f"{prefix} " if prefix else ""

    qdbus_bin = shutil.which("qdbus6") or shutil.which("qdbus")

    if exclusive:
        # Single runner mode: activates only krunner_semantic
        if qdbus_bin:
            try:
                res = subprocess.run(
                    [qdbus_bin, "org.kde.krunner", "/App", "displaySingleRunner", "krunner_semantic"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                    check=False,
                )
                if res.returncode == 0:
                    return True
            except Exception as exc:
                logger.debug("D-Bus displaySingleRunner call failed: %s", exc)

        # Fallback to krunner CLI
        krunner_bin = shutil.which("krunner")
        if krunner_bin:
            try:
                cmd = [krunner_bin, "--runner", "krunner_semantic"]
                if query.strip():
                    cmd.append(query)
                subprocess.Popen(cmd)
                return True
            except Exception as exc:
                logger.error("Failed to launch krunner CLI: %s", exc)
                return False

    # Default mode: Open KRunner with query pre-filled
    if qdbus_bin:
        try:
            res = subprocess.run(
                [qdbus_bin, "org.kde.krunner", "/App", "query", query],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if res.returncode == 0:
                return True
        except Exception as exc:
            logger.debug("D-Bus query call failed: %s", exc)

    # Fallback to krunner executable
    krunner_bin = shutil.which("krunner")
    if krunner_bin:
        try:
            subprocess.Popen([krunner_bin, query])
            return True
        except Exception as exc:
            logger.error("Failed to launch krunner: %s", exc)
            return False

    logger.error("Neither qdbus nor krunner command found in PATH.")
    return False


def main() -> None:
    """CLI entrypoint for krunner-semantic-launcher."""
    parser = argparse.ArgumentParser(
        description="Open KDE Plasma KRunner pre-filled with Semantic Search prefix."
    )
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default=None,
        help="Optional search query to pass to KRunner.",
    )
    parser.add_argument(
        "-e",
        "--exclusive",
        action="store_true",
        help="Open KRunner exclusively in single-runner mode (focusing on Semantic Search only).",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="Custom path to config.toml.",
    )
    args = parser.parse_args()

    success = open_krunner(
        query=args.query,
        exclusive=args.exclusive,
        config_path=args.config,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
