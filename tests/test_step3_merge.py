from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from related_works_agent import cli
from related_works_agent.merge import (
    RAW_SEARCH_REQUIRED_FIELDS,
    build_fieldnames,
    read_raw_search_csv_files,
    remove_duplicates,
    run_merge,
)
from related_works_agent.project import CANDIDATES_FILENAME, initialize_project
from related_works_agent.search import RAW_FIELDNAMES


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def raw_row(
    *,
    query_id: str,
    provider: str = "semantic_scholar",
    position: int,
    title: str,
    link: str,
    publisher: str = "",
    snippet: str = "",
    cited_by_count: int | str = "",
    cited_by_link: str = "",
    result_source: str = "semantic_scholar",
    searched_at: str = "2026-07-22T00:00:00+00:00",
) -> dict[str, object]:
    return {
        "query_id": query_id,
        "query": f'"{query_id}"',
        "provider": provider,
        "position": position,
        "title": title,
        "link": link,
        "publisher": publisher,
        "snippet": snippet,
        "cited_by_count": cited_by_count,
        "cited_by_link": cited_by_link,
        "result_source": result_source,
        "searched_at": searched_at,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class RawSearchCsvReadTests(unittest.TestCase):
    def test_reads_only_step2_raw_search_csv_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            write_csv(
                raw_dir / "valid-query-20260722-000000.csv",
                RAW_FIELDNAMES,
                [raw_row(query_id="valid-query", position=1, title="Paper A", link="https://example.com/a")],
            )
            write_csv(
                raw_dir / "legacy.csv",
                ["title", "link", "publisher"],
                [{"title": "Legacy", "link": "https://example.com/legacy", "publisher": "Old"}],
            )
            write_csv(
                raw_dir / "partial-query-20260722-000000.partial.csv",
                RAW_FIELDNAMES,
                [raw_row(query_id="partial-query", position=1, title="Partial", link="https://example.com/partial")],
            )
            missing_fieldnames = [field for field in RAW_FIELDNAMES if field != "query"]
            write_csv(
                raw_dir / "bad-query-20260722-000001.csv",
                missing_fieldnames,
                [raw_row(query_id="bad-query", position=1, title="Paper B", link="https://example.com/b")],
            )

            with redirect_stdout(io.StringIO()):
                result = read_raw_search_csv_files(raw_dir)

            self.assertEqual(result.scanned_csv_count, 4)
            self.assertEqual(len(result.input_files), 1)
            self.assertEqual(result.input_files[0]["rows"], 1)
            self.assertEqual(len(result.skipped_files), 3)
            self.assertEqual(len(result.papers), 1)
            self.assertEqual(result.papers[0]["title"], "Paper A")
            self.assertEqual(result.papers[0]["_source_raw_file"], "valid-query-20260722-000000.csv")
            self.assertTrue(RAW_SEARCH_REQUIRED_FIELDS.issubset(result.papers[0].keys()))


class DeduplicationTests(unittest.TestCase):
    def test_remove_duplicates_uses_doi_arxiv_title_and_url_keys(self) -> None:
        rows = [
            raw_row(query_id="doi-a", position=1, title="Paper DOI A", link="https://example.com/doi-a", snippet="doi:10.1234/ABC"),
            raw_row(query_id="doi-b", position=2, title="Different DOI Title", link="https://example.com/doi-b", publisher="DOI: 10.1234/abc"),
            raw_row(query_id="arxiv-a", position=1, title="Paper arXiv A", link="https://arxiv.org/abs/2401.12345"),
            raw_row(query_id="arxiv-b", position=2, title="Different arXiv Title", link="https://example.com/arxiv-b", snippet="arXiv:2401.12345v2"),
            raw_row(query_id="title-a", position=1, title="Regime-Switching Models!", link="https://example.com/title-a"),
            raw_row(query_id="title-b", position=2, title="regime switching models", link="https://example.com/title-b"),
            raw_row(query_id="url-a", position=1, title="URL Paper A", link="https://example.com/paper?b=2&a=1"),
            raw_row(query_id="url-b", position=2, title="URL Paper B", link="https://example.com/paper?a=1&b=2"),
        ]

        unique, duplicate_counts = remove_duplicates(rows)

        self.assertEqual(len(unique), 4)
        self.assertEqual(duplicate_counts, Counter({"doi": 1, "arxiv_id": 1, "title_normalized": 1, "url_hash": 1}))

    def test_duplicate_rows_aggregate_sources_and_keep_best_citation_count(self) -> None:
        rows = [
            {
                **raw_row(
                    query_id="q1",
                    position=1,
                    title="Regime-Switching Models",
                    link="https://example.com/a",
                    cited_by_count=10,
                    cited_by_link="https://www.semanticscholar.org/paper/a",
                ),
                "_source_raw_file": "q1-20260722-000000.csv",
            },
            {
                **raw_row(
                    query_id="q2",
                    position=4,
                    title="regime switching models",
                    link="https://example.com/b",
                    cited_by_count=25,
                    cited_by_link="https://www.semanticscholar.org/paper/b",
                ),
                "_source_raw_file": "q2-20260722-000000.csv",
            },
        ]

        unique, duplicate_counts = remove_duplicates(rows)

        self.assertEqual(len(unique), 1)
        self.assertEqual(duplicate_counts, Counter({"title_normalized": 1}))
        paper = unique[0]
        self.assertEqual(paper["duplicate_count"], 2)
        self.assertEqual(paper["source_query_ids"], "q1 | q2")
        self.assertEqual(paper["source_providers"], "semantic_scholar")
        self.assertEqual(paper["source_positions"], "q1:1 | q2:4")
        self.assertEqual(paper["source_raw_files"], "q1-20260722-000000.csv | q2-20260722-000000.csv")
        self.assertEqual(paper["cited_by_count"], 25)
        self.assertEqual(paper["cited_by_link"], "https://www.semanticscholar.org/paper/b")


class MergeRunTests(unittest.TestCase):
    def test_run_merge_writes_sorted_candidates_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            output = root / "merged" / CANDIDATES_FILENAME

            write_csv(
                raw_dir / "q1-20260722-000000.csv",
                RAW_FIELDNAMES,
                [
                    raw_row(query_id="q1", position=1, title="Regime Switching Models", link="https://example.com/a", cited_by_count=10),
                    raw_row(query_id="q1", position=2, title="Highly Cited Single", link="https://example.com/single", cited_by_count=100),
                ],
            )
            write_csv(
                raw_dir / "q2-20260722-000000.csv",
                RAW_FIELDNAMES,
                [
                    raw_row(query_id="q2", position=3, title="regime-switching models", link="https://example.com/b", cited_by_count=25),
                ],
            )
            write_csv(
                raw_dir / "manual-notes.csv",
                ["title", "link", "publisher"],
                [{"title": "Ignore Me", "link": "https://example.com/ignore", "publisher": "Manual"}],
            )

            with redirect_stdout(io.StringIO()):
                result = run_merge(raw_dir, output, project="demo project", run_timestamp="20260722-000001")

            self.assertEqual(result, output)
            rows = read_csv(output)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["title"], "Regime Switching Models")
            self.assertEqual(rows[0]["duplicate_count"], "2")
            self.assertEqual(rows[0]["source_query_ids"], "q1 | q2")
            self.assertEqual(rows[0]["source_providers"], "semantic_scholar")
            self.assertEqual(rows[0]["cited_by_count"], "25")
            self.assertEqual(rows[1]["title"], "Highly Cited Single")

            manifest_path = output.parent / "merge_run_20260722-000001.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["project"], "demo project")
            self.assertEqual(manifest["output_csv"], str(output))
            self.assertEqual(manifest["scanned_csv_count"], 3)
            self.assertEqual(len(manifest["input_files"]), 2)
            self.assertEqual(len(manifest["skipped_files"]), 1)
            self.assertEqual(manifest["total_raw_rows"], 3)
            self.assertEqual(manifest["unique_rows"], 2)
            self.assertEqual(manifest["duplicates_removed"], 1)
            self.assertEqual(manifest["duplicate_counts_by_basis"], {"title_normalized": 1})

    def test_cli_merge_project_uses_project_raw_and_merged_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with working_directory(Path(tmp)):
                root = initialize_project("Merge Topic")
                write_csv(
                    root / "raw" / "market-regime-switch-20260722-000000.csv",
                    RAW_FIELDNAMES,
                    [
                        raw_row(
                            query_id="market-regime-switch",
                            position=1,
                            title="Market Regime Switch Paper",
                            link="https://example.com/market",
                        )
                    ],
                )

                with redirect_stdout(io.StringIO()):
                    cli.main(["merge", "--project", "Merge Topic"])

                self.assertTrue((root / "merged" / CANDIDATES_FILENAME).is_file())
                self.assertEqual(len(list((root / "merged").glob("merge_run_*.json"))), 1)

    def test_empty_raw_directory_writes_manifest_without_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            output = root / "merged" / CANDIDATES_FILENAME
            raw_dir.mkdir()

            with redirect_stdout(io.StringIO()):
                result = run_merge(raw_dir, output, project="empty project", run_timestamp="20260722-000002")

            self.assertIsNone(result)
            self.assertFalse(output.exists())
            manifest = json.loads((output.parent / "merge_run_20260722-000002.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["project"], "empty project")
            self.assertEqual(manifest["total_raw_rows"], 0)
            self.assertEqual(manifest["unique_rows"], 0)
            self.assertEqual(manifest["duplicates_removed"], 0)

    def test_build_fieldnames_excludes_internal_raw_file_marker(self) -> None:
        fieldnames = build_fieldnames(
            [
                {
                    "title": "Paper",
                    "link": "https://example.com",
                    "_source_raw_file": "q1.csv",
                    "extra": "value",
                }
            ]
        )

        self.assertNotIn("_source_raw_file", fieldnames)
        self.assertIn("extra", fieldnames)


if __name__ == "__main__":
    unittest.main()
