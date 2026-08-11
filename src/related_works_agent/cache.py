"""SQLite cache for paper enrichment metadata."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .identifiers import dedup_keys, paper_identifier_fields
from .records import is_missing


USEFUL_METADATA_FIELDS = [
    "abstract",
    "pdf_url",
    "doi",
    "arxiv_id",
    "semantic_scholar_id",
    "openalex_id",
    "authors",
    "year",
]


class PaperCache:
    """Paper-level SQLite cache keyed by all known paper identifiers."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def lookup(self, paper: dict[str, Any]) -> dict[str, Any] | None:
        keys = cache_keys(paper)
        if not keys:
            return None

        placeholders = ",".join("?" for _key in keys)
        row = self.connection.execute(
            f"""
            SELECT c.*
            FROM paper_cache c
            JOIN paper_cache_aliases a ON a.cache_id = c.id
            WHERE a.alias_key IN ({placeholders})
            ORDER BY
                CASE c.status WHEN 'enriched' THEN 0 WHEN 'partial' THEN 1 ELSE 2 END,
                c.updated_at DESC
            LIMIT 1
            """,
            keys,
        ).fetchone()

        if row is None:
            return None

        metadata = json.loads(row["metadata_json"] or "{}")
        metadata["_cache_status"] = row["status"]
        metadata["_cache_retry_count"] = row["retry_count"]
        metadata["_cache_updated_at"] = row["updated_at"]
        return metadata

    def record_result(self, paper: dict[str, Any], *, last_error: str = "") -> None:
        keys = cache_keys(paper)
        if not keys:
            return

        now = utc_now()
        status = enrichment_status(paper)
        metadata = cached_metadata(paper)
        canonical_key = keys[0]
        cache_id = self._find_cache_id(keys)

        if cache_id is None:
            cursor = self.connection.execute(
                """
                INSERT INTO paper_cache (
                    canonical_key, title, link, status, retry_count, metadata_json,
                    last_error, metadata_source, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canonical_key,
                    str(paper.get("title", "") or ""),
                    str(paper.get("link", "") or ""),
                    status,
                    1 if status == "failed" else 0,
                    json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                    last_error,
                    str(paper.get("metadata_source", "") or ""),
                    now,
                    now,
                ),
            )
            cache_id = int(cursor.lastrowid)
        else:
            existing = self.connection.execute(
                "SELECT retry_count, metadata_json FROM paper_cache WHERE id = ?",
                (cache_id,),
            ).fetchone()
            retry_count = int(existing["retry_count"] or 0) + (1 if status == "failed" else 0)
            merged_metadata = merge_cached_metadata(
                json.loads(existing["metadata_json"] or "{}"),
                metadata,
            )
            self.connection.execute(
                """
                UPDATE paper_cache
                SET canonical_key = ?, title = ?, link = ?, status = ?, retry_count = ?,
                    metadata_json = ?, last_error = ?, metadata_source = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    canonical_key,
                    str(paper.get("title", "") or ""),
                    str(paper.get("link", "") or ""),
                    status,
                    retry_count,
                    json.dumps(merged_metadata, ensure_ascii=False, sort_keys=True),
                    last_error,
                    str(paper.get("metadata_source", "") or ""),
                    now,
                    cache_id,
                ),
            )

        for key in keys:
            self.connection.execute(
                """
                INSERT INTO paper_cache_aliases (alias_key, cache_id)
                VALUES (?, ?)
                ON CONFLICT(alias_key) DO UPDATE SET cache_id = excluded.cache_id
                """,
                (key, cache_id),
            )

        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def _initialize(self) -> None:
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_cache (
                id INTEGER PRIMARY KEY,
                canonical_key TEXT NOT NULL UNIQUE,
                title TEXT,
                link TEXT,
                status TEXT NOT NULL,
                retry_count INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                last_error TEXT,
                metadata_source TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_cache_aliases (
                alias_key TEXT PRIMARY KEY,
                cache_id INTEGER NOT NULL REFERENCES paper_cache(id) ON DELETE CASCADE
            )
            """
        )
        self.connection.commit()

    def _find_cache_id(self, keys: list[str]) -> int | None:
        placeholders = ",".join("?" for _key in keys)
        row = self.connection.execute(
            f"SELECT cache_id FROM paper_cache_aliases WHERE alias_key IN ({placeholders}) LIMIT 1",
            keys,
        ).fetchone()
        if row is None:
            return None
        return int(row["cache_id"])


def cache_keys(paper: dict[str, Any]) -> list[str]:
    keys = [f"{basis}:{value}" for basis, value in dedup_keys(paper)]
    return list(dict.fromkeys(keys))


def cached_metadata(paper: dict[str, Any]) -> dict[str, Any]:
    metadata = {}
    metadata.update(paper_identifier_fields(paper))

    for key, value in paper.items():
        if key.startswith("_cache_"):
            continue
        if not is_missing(value):
            metadata[key] = value

    return metadata


def merge_cached_metadata(existing: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)
    for key, value in updates.items():
        if key.startswith("_cache_"):
            continue
        if not is_missing(value):
            merged[key] = value
    return merged


def enrichment_status(paper: dict[str, Any]) -> str:
    if not is_missing(paper.get("abstract")) and not is_missing(paper.get("pdf_url")):
        return "enriched"

    if any(not is_missing(paper.get(field)) for field in USEFUL_METADATA_FIELDS):
        return "partial"

    return "failed"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
