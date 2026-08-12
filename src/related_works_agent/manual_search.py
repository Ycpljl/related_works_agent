#!/usr/bin/env python3
"""Import manually collected bookmark results as raw search supplements."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from .identifiers import paper_identifier_fields
from .project import raw_dir
from .queries import validate_query_id
from .search import RAW_FIELDNAMES, timestamp_for_filename, utc_now


DEFAULT_PROVIDER = "manual_google_scholar"
DEFAULT_RESULT_SOURCE = "manual_bookmark"


@dataclass(frozen=True)
class BookmarkLink:
    title: str
    url: str
    folder_path: tuple[str, ...]
    position: int


@dataclass(frozen=True)
class SkippedBookmark:
    title: str
    url: str
    reason: str
    position: int


@dataclass(frozen=True)
class ManualSearchResult:
    output_csv: Path | None
    manifest_path: Path
    total_bookmarks: int
    imported_count: int
    skipped_count: int


class ChromeBookmarksParser(HTMLParser):
    """Parse Chrome/Netscape bookmark exports and keep folder context."""

    def __init__(self, folder_path: tuple[str, ...]):
        super().__init__(convert_charrefs=True)
        self.folder_path = folder_path
        self.links: list[BookmarkLink] = []
        self.folder_stack: list[str] = []
        self.dl_stack: list[str | None] = []
        self.pending_folder: str | None = None
        self.capture_h3 = False
        self.h3_parts: list[str] = []
        self.capture_a = False
        self.a_parts: list[str] = []
        self.current_href = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized = tag.lower()
        if normalized == "h3":
            self.capture_h3 = True
            self.h3_parts = []
        elif normalized == "dl":
            folder = self.pending_folder
            self.pending_folder = None
            self.dl_stack.append(folder)
            if folder is not None:
                self.folder_stack.append(folder)
        elif normalized == "a":
            attr_map = {name.lower(): value or "" for name, value in attrs}
            self.current_href = attr_map.get("href", "").strip()
            self.capture_a = True
            self.a_parts = []

    def handle_data(self, data: str) -> None:
        if self.capture_h3:
            self.h3_parts.append(data)
        if self.capture_a:
            self.a_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        normalized = tag.lower()
        if normalized == "h3":
            self.capture_h3 = False
            folder = normalize_spaces("".join(self.h3_parts))
            if folder:
                self.pending_folder = folder
        elif normalized == "a":
            self.capture_a = False
            title = normalize_spaces("".join(self.a_parts))
            if self.current_href and folder_matches(tuple(self.folder_stack), self.folder_path):
                self.links.append(
                    BookmarkLink(
                        title=title or self.current_href,
                        url=unescape(self.current_href),
                        folder_path=tuple(self.folder_stack),
                        position=len(self.links) + 1,
                    )
                )
            self.current_href = ""
        elif normalized == "dl" and self.dl_stack:
            folder = self.dl_stack.pop()
            if folder is not None and self.folder_stack:
                self.folder_stack.pop()


def normalize_spaces(value: str) -> str:
    return " ".join(value.split())


def parse_folder_path(value: str) -> tuple[str, ...]:
    parts = tuple(part.strip() for part in value.split("/") if part.strip())
    if not parts:
        raise ValueError("Folder name cannot be empty.")
    return parts


def folder_matches(current_path: tuple[str, ...], requested_path: tuple[str, ...]) -> bool:
    if not requested_path:
        return False
    if len(requested_path) == 1:
        return requested_path[0] in current_path
    if len(current_path) < len(requested_path):
        return False
    return current_path[-len(requested_path) :] == requested_path


def extract_bookmark_links(bookmarks_html: str, folder: str) -> list[BookmarkLink]:
    parser = ChromeBookmarksParser(parse_folder_path(folder))
    parser.feed(bookmarks_html)
    parser.close()
    return parser.links


def should_skip_bookmark(link: BookmarkLink) -> str | None:
    parsed = urlparse(link.url)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    query = parse_qs(parsed.query)

    if parsed.scheme not in {"http", "https"}:
        return "unsupported URL scheme"
    if is_google_search_hostname(hostname) and path.startswith("/search"):
        return "google search page"
    if hostname == "scholar.google.com" and path.startswith("/scholar"):
        return "google scholar search page"
    if "captcha" in path or "sorry" in path or "continue" in query:
        return "verification page"
    return None


def is_google_search_hostname(hostname: str) -> bool:
    return hostname == "google.com" or hostname.startswith("www.google.")


def normalize_url_for_dedupe(url: str) -> str:
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or parsed.path
    query_items = []
    for key, values in parse_qs(parsed.query, keep_blank_values=True).items():
        if key.lower().startswith("utm_"):
            continue
        for value in values:
            query_items.append((key, value))
    query = urlencode(sorted(query_items), doseq=True)
    return urlunparse((scheme, netloc, path, "", query, ""))


def filter_and_dedupe_links(links: list[BookmarkLink]) -> tuple[list[BookmarkLink], list[SkippedBookmark]]:
    imported: list[BookmarkLink] = []
    skipped: list[SkippedBookmark] = []
    seen_urls: set[str] = set()

    for link in links:
        skip_reason = should_skip_bookmark(link)
        if skip_reason is not None:
            skipped.append(SkippedBookmark(link.title, link.url, skip_reason, link.position))
            continue

        dedupe_key = normalize_url_for_dedupe(link.url)
        if dedupe_key in seen_urls:
            skipped.append(SkippedBookmark(link.title, link.url, "duplicate URL", link.position))
            continue

        seen_urls.add(dedupe_key)
        imported.append(link)

    return imported, skipped


def links_to_raw_rows(
    links: list[BookmarkLink],
    *,
    query_id: str,
    query: str,
    provider: str,
    result_source: str,
    searched_at: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, link in enumerate(links, 1):
        row = {field: "" for field in RAW_FIELDNAMES}
        row.update(
            {
                "query_id": query_id,
                "query": query,
                "provider": provider,
                "provider_rank": index,
                "position": index,
                "title": link.title,
                "link": link.url,
                "result_source": result_source,
                "searched_at": searched_at,
            }
        )
        row.update({field: value for field, value in paper_identifier_fields(row).items() if field in RAW_FIELDNAMES})
        rows.append(row)
    return rows


def run_manual_search_import(
    *,
    bookmarks_path: str | Path,
    folder: str,
    output_dir: str | Path,
    project: str | None = None,
    query_id: str | None = None,
    query: str | None = None,
    provider: str = DEFAULT_PROVIDER,
    result_source: str = DEFAULT_RESULT_SOURCE,
    run_timestamp: str | None = None,
) -> ManualSearchResult:
    resolved_query_id = query_id or f"manual-{slugify_query_id(folder)}"
    validate_query_id(resolved_query_id, "--query-id")

    bookmarks_file = Path(bookmarks_path)
    html = bookmarks_file.read_text(encoding="utf-8")
    all_links = extract_bookmark_links(html, folder)
    imported_links, skipped_links = filter_and_dedupe_links(all_links)

    run_timestamp = run_timestamp or timestamp_for_filename()
    searched_at = utc_now()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_csv: Path | None = None

    if imported_links:
        output_csv = output_path / f"{resolved_query_id}-{run_timestamp}.csv"
        rows = links_to_raw_rows(
            imported_links,
            query_id=resolved_query_id,
            query=query or f"manual bookmark folder: {folder}",
            provider=provider,
            result_source=result_source,
            searched_at=searched_at,
        )
        with output_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=RAW_FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    manifest = {
        "project": project,
        "bookmarks_file": str(bookmarks_file),
        "folder": folder,
        "query_id": resolved_query_id,
        "query": query or f"manual bookmark folder: {folder}",
        "provider": provider,
        "result_source": result_source,
        "started_at": searched_at,
        "finished_at": utc_now(),
        "total_bookmarks": len(all_links),
        "imported_count": len(imported_links),
        "skipped_count": len(skipped_links),
        "output_csv": str(output_csv) if output_csv else None,
        "skipped": [skipped.__dict__ for skipped in skipped_links],
    }
    manifest_path = output_path / f"manual_search_run_{run_timestamp}.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Found {len(all_links)} bookmark(s) in folder: {folder}")
    print(f"Imported {len(imported_links)} bookmark(s); skipped {len(skipped_links)}")
    if output_csv:
        print(f"Manual search results exported to: {output_csv}")
    else:
        print("No importable bookmarks found; raw CSV was not written.")
    print(f"Manual search manifest exported to: {manifest_path}")

    return ManualSearchResult(output_csv, manifest_path, len(all_links), len(imported_links), len(skipped_links))


def slugify_query_id(value: str) -> str:
    slug = "".join(char.lower() if char.isalnum() else "-" for char in value.strip())
    slug = "-".join(part for part in slug.split("-") if part)
    return slug or "bookmarks"


def main() -> None:
    parser = argparse.ArgumentParser(description="Import bookmark links as manual raw search supplements")
    parser.add_argument("--bookmarks", required=True, help="Chrome/Netscape bookmarks HTML export")
    parser.add_argument("--folder", required=True, help="Bookmark folder name, or slash path such as 'Bookmarks Bar/gnn+stock'")
    parser.add_argument("--project", default=None, help="Project name or path; writes CSVs to the project raw directory")
    parser.add_argument("--output-dir", default=".", help="Directory where raw CSV and manifest should be written without --project")
    parser.add_argument("--query-id", default=None, help="Raw search query id; defaults to manual-<folder-slug>")
    parser.add_argument("--query", default=None, help="Query label stored in the raw CSV")
    parser.add_argument("--provider", default=DEFAULT_PROVIDER, help=f"Provider label stored in raw CSV (default: {DEFAULT_PROVIDER})")
    parser.add_argument("--result-source", default=DEFAULT_RESULT_SOURCE, help=f"Result source label (default: {DEFAULT_RESULT_SOURCE})")
    args = parser.parse_args()

    output_dir = raw_dir(args.project) if args.project else args.output_dir
    run_manual_search_import(
        bookmarks_path=args.bookmarks,
        folder=args.folder,
        output_dir=output_dir,
        project=args.project,
        query_id=args.query_id,
        query=args.query,
        provider=args.provider,
        result_source=args.result_source,
    )


if __name__ == "__main__":
    main()