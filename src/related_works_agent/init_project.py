#!/usr/bin/env python3
"""Create a topic-specific project workspace."""

from __future__ import annotations

import argparse

from .project import initialize_project


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a related-work project directory")
    parser.add_argument("project", help="Project topic, slug, or explicit path")

    args = parser.parse_args()
    root = initialize_project(args.project)

    print(f"Project initialized at: {root}")
    print(f"Project metadata: {root / 'project.yaml'}")
    print(f"Search queries: {root / 'queries.yaml'}")
    print(f"Raw search results: {root / 'raw'}")
    print(f"Merged candidates: {root / 'merged'}")
    print(f"Enriched data: {root / 'enriched'}")
    print(f"Exports: {root / 'exports'}")
    print(f"Metadata cache: {root / 'metadata_cache.sqlite'}")
