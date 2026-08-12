from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from related_works_agent import cli
from related_works_agent.manual_search import (
    BookmarkLink,
    extract_bookmark_links,
    filter_and_dedupe_links,
    links_to_raw_rows,
    run_manual_search_import,
)
from related_works_agent.merge import read_raw_search_csv_files
from related_works_agent.project import initialize_project
from related_works_agent.search import RAW_FIELDNAMES


BOOKMARKS_HTML = """
<!DOCTYPE NETSCAPE-Bookmark-file-1>
<META HTTP-EQUIV="Content-Type" CONTENT="text/html; charset=UTF-8">
<TITLE>Bookmarks</TITLE>
<H1>Bookmarks</H1>
<DL><p>
    <DT><H3>Bookmarks Bar</H3>
    <DL><p>
        <DT><H3>gnn+stock</H3>
        <DL><p>
            <DT><A HREF="https://example.com/paper-a?utm_source=chrome">Paper A</A>
            <DT><A HREF="https://www.google.com/search?q=gnn+stock">Google Search</A>
            <DT><A HREF="https://example.com/paper-b">Paper B</A>
            <DT><A HREF="https://example.com/paper-a">Paper A Duplicate</A>
        </DL><p>
        <DT><H3>other</H3>
        <DL><p>
            <DT><A HREF="https://example.com/other">Other Paper</A>
        </DL><p>
    </DL><p>
</DL><p>
"""


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class BookmarkExtractionTests(unittest.TestCase):
    def test_extracts_named_bookmark_folder_from_chrome_export(self) -> None:
        links = extract_bookmark_links(BOOKMARKS_HTML, "gnn+stock")

        self.assertEqual([link.title for link in links], ["Paper A", "Google Search", "Paper B", "Paper A Duplicate"])
        self.assertEqual(links[0].folder_path, ("Bookmarks Bar", "gnn+stock"))

    def test_extracts_slash_folder_path_suffix(self) -> None:
        links = extract_bookmark_links(BOOKMARKS_HTML, "Bookmarks Bar/gnn+stock")

        self.assertEqual(len(links), 4)
        self.assertEqual(links[1].url, "https://www.google.com/search?q=gnn+stock")

    def test_filters_search_pages_and_deduplicates_normalized_urls(self) -> None:
        links = [
            BookmarkLink("Paper A", "https://example.com/paper-a?utm_source=chrome", ("gnn+stock",), 1),
            BookmarkLink("Search", "https://scholar.google.com/scholar?q=gnn+stock", ("gnn+stock",), 2),
            BookmarkLink("Paper A Again", "https://example.com/paper-a", ("gnn+stock",), 3),
            BookmarkLink("Paper B", "https://example.com/paper-b", ("gnn+stock",), 4),
            BookmarkLink("Regional Google Search", "https://www.google.com.hk/search?q=scholar+google", ("gnn+stock",), 5),
        ]

        imported, skipped = filter_and_dedupe_links(links)

        self.assertEqual([link.title for link in imported], ["Paper A", "Paper B"])
        self.assertEqual([item.reason for item in skipped], ["google scholar search page", "duplicate URL", "google search page"])

    def test_raw_rows_prefill_identifiers_from_bookmark_url(self) -> None:
        rows = links_to_raw_rows(
            [
                BookmarkLink("Arxiv Paper", "https://arxiv.org/abs/2502.15813", ("gnn+stock",), 1),
                BookmarkLink("DOI Paper", "https://dl.acm.org/doi/full/10.1145/3611311", ("gnn+stock",), 2),
            ],
            query_id="manual-gnn-stock",
            query="manual bookmark folder: gnn+stock",
            provider="manual_google_scholar",
            result_source="manual_bookmark",
            searched_at="2026-08-12T05:00:00+00:00",
        )

        self.assertEqual(rows[0]["arxiv_id"], "2502.15813")
        self.assertEqual(rows[0]["doi"], "")
        self.assertEqual(rows[1]["doi"], "10.1145/3611311")
        self.assertEqual(rows[1]["arxiv_id"], "")


class ManualSearchRunTests(unittest.TestCase):
    def test_run_manual_search_writes_merge_compatible_raw_csv_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bookmarks = root / "bookmarks.html"
            bookmarks.write_text(BOOKMARKS_HTML, encoding="utf-8")
            output_dir = root / "raw"

            with redirect_stdout(io.StringIO()):
                result = run_manual_search_import(
                    bookmarks_path=bookmarks,
                    folder="gnn+stock",
                    output_dir=output_dir,
                    project="demo",
                    run_timestamp="20260812-134500",
                )

            self.assertIsNotNone(result.output_csv)
            assert result.output_csv is not None
            self.assertEqual(result.output_csv.name, "manual-gnn-stock-20260812-134500.csv")

            rows = read_csv(result.output_csv)
            self.assertEqual(list(rows[0].keys()), RAW_FIELDNAMES)
            self.assertEqual([row["title"] for row in rows], ["Paper A", "Paper B"])
            self.assertEqual(rows[0]["query_id"], "manual-gnn-stock")
            self.assertEqual(rows[0]["provider"], "manual_google_scholar")

            raw_read = read_raw_search_csv_files(output_dir)
            self.assertEqual(len(raw_read.papers), 2)
            self.assertEqual(raw_read.input_files[0]["rows"], 2)

            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["project"], "demo")
            self.assertEqual(manifest["total_bookmarks"], 4)
            self.assertEqual(manifest["imported_count"], 2)
            self.assertEqual(manifest["skipped_count"], 2)

    def test_cli_manual_search_project_uses_project_raw_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with working_directory(Path(tmp)):
                root = initialize_project("Manual Search Topic")
                bookmarks = Path("bookmarks.html")
                bookmarks.write_text(BOOKMARKS_HTML, encoding="utf-8")

                with redirect_stdout(io.StringIO()):
                    cli.main(
                        [
                            "manual-search",
                            "--project",
                            "Manual Search Topic",
                            "--bookmarks",
                            str(bookmarks),
                            "--folder",
                            "gnn+stock",
                            "--query-id",
                            "manual-extra",
                        ]
                    )

                raw_csvs = list((root / "raw").glob("manual-extra-*.csv"))
                manifests = list((root / "raw").glob("manual_search_run_*.json"))
                self.assertEqual(len(raw_csvs), 1)
                self.assertEqual(len(manifests), 1)
                self.assertEqual(len(read_csv(raw_csvs[0])), 2)


if __name__ == "__main__":
    unittest.main()