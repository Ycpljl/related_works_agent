#!/usr/bin/env python3
"""Unified command-line entry point for Related Works Agent."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import sys
from collections.abc import Sequence


COMMANDS = {
    "init": ("related_works_agent.init_project", False, "Create a topic-specific project directory"),
    "search": ("related_works_agent.search", False, "Search academic providers for candidate papers"),
    "manual-search": ("related_works_agent.manual_search", False, "Import bookmark links as manual raw search supplements"),
    "merge": ("related_works_agent.merge", False, "Merge CSV files and deduplicate papers"),
    "enrich": ("related_works_agent.enrich_papers", True, "Enrich papers from structured sources with optional LLM fallback"),
    "re-enrich": ("related_works_agent.re_enrich", True, "Retry incomplete enriched metadata"),
    "export": ("related_works_agent.export", False, "Export enriched data for related-work writing"),
    "rank": ("related_works_agent.ranking", False, "Rank enriched papers by relevance"),
    "qa": ("related_works_agent.qa", False, "Generate a project QA report"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rw",
        description="Related Works Agent command-line interface",
    )
    parser.add_argument(
        "command",
        choices=COMMANDS.keys(),
        help="Workflow step to run",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected command",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    parsed = parser.parse_args(argv)

    module_name, is_async, _description = COMMANDS[parsed.command]
    module = importlib.import_module(module_name)

    previous_argv = sys.argv
    sys.argv = [f"rw {parsed.command}", *parsed.args]
    try:
        if is_async:
            asyncio.run(module.main())
        else:
            module.main()
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    main()
