from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from related_works_agent import cli
from related_works_agent.project import CANDIDATES_FILENAME, ENRICHED_FILENAME, RANKING_FILENAME, initialize_project
from related_works_agent.qa import run_qa


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")


class Step8QATests(unittest.TestCase):
    def create_complete_project(self, root: Path) -> None:
        initialize_project(str(root))
        rows = [
            {
                "title": "Top Paper",
                "abstract": "A complete abstract.",
                "pdf_url": "https://example.com/top.pdf",
                "doi": "10.1/top",
                "arxiv_id": "2401.00001",
                "semantic_scholar_id": "S2TOP",
                "openalex_id": "WTOP",
                "authors": "Author A",
                "year": "2025",
                "relevance_rank": "1",
                "relevance_score": "92",
                "relevance_label": "high",
                "decision": "include",
                "confidence": "88",
                "missing_information": "",
                "relevance_reason": "Direct fit.",
            },
            {
                "title": "Second Paper",
                "abstract": "Another complete abstract.",
                "pdf_url": "https://example.com/second.pdf",
                "doi": "10.1/second",
                "arxiv_id": "2401.00002",
                "semantic_scholar_id": "S2SECOND",
                "openalex_id": "WSECOND",
                "authors": "Author B",
                "year": "2024",
                "relevance_rank": "2",
                "relevance_score": "61",
                "relevance_label": "medium",
                "decision": "maybe",
                "confidence": "60",
                "missing_information": "empirical setting",
                "relevance_reason": "Partial fit.",
            },
        ]
        fieldnames = list(rows[0].keys())
        write_csv(root / "raw" / "query-20260724-010101.csv", fieldnames, rows)
        write_csv(root / "merged" / CANDIDATES_FILENAME, fieldnames, rows)
        write_csv(root / "enriched" / ENRICHED_FILENAME, fieldnames, rows)
        write_csv(root / "exports" / RANKING_FILENAME, fieldnames, rows)
        write_csv(root / "exports" / "literature_matrix.csv", fieldnames, rows)
        (root / "exports" / "related_works.md").write_text("# Related Works\n\nTop Paper\n", encoding="utf-8")
        (root / "exports" / "references.bib").write_text("@article{top2025,\n  title = {Top Paper}\n}\n", encoding="utf-8")
        write_json(
            root / "raw" / "search_run_20260724-010101.json",
            {"queries": [{"returned": 2, "error": None}], "started_at": "s2-start", "finished_at": "s2-end"},
        )
        write_json(
            root / "merged" / "merge_run_20260724-010102.json",
            {"unique_rows": 2, "duplicates_removed": 0, "started_at": "s3-start", "finished_at": "s3-end"},
        )
        write_json(
            root / "enriched" / "enrich_run_20260724-010103.json",
            {"processed_rows": 2, "status_counts": {"enriched": 2}, "started_at": "s4-start", "finished_at": "s4-end"},
        )
        write_json(
            root / "enriched" / "re_enrich_run_20260724-010104.json",
            {"selected_rows": 0, "processed_rows": 0, "changed_rows": 0, "started_at": "s5-start", "finished_at": "s5-end"},
        )
        write_json(
            root / "exports" / "rank_run_20260724-010105.json",
            {"processed_rows": 2, "failed_rows": 0, "average_confidence": 74, "started_at": "s6-start", "finished_at": "s6-end"},
        )
        write_jsonl(
            root / "exports" / "llm_rank_run_20260724-010105.jsonl",
            [{"error": None}, {"error": None}],
        )

    def test_run_qa_writes_pass_report_for_complete_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "qa-project"
            self.create_complete_project(root)

            result = run_qa(str(root), target_count=2)

            self.assertEqual(result.status, "PASS")
            self.assertEqual(result.warnings, [])
            self.assertEqual(result.errors, [])
            report = result.report_path.read_text(encoding="utf-8")
            self.assertIn("Status: PASS", report)
            self.assertIn("Target papers: 2", report)
            self.assertIn("Enriched rows: 2", report)
            self.assertIn("Ranked rows: 2", report)
            self.assertIn("| `abstract` | 2 | 2 | 100.0% |", report)
            self.assertIn("| decision | include | 1 |", report)
            self.assertIn("| Step 6 Rank | exports/rank_run_20260724-010105.json", report)

    def test_run_qa_reports_warnings_for_incomplete_outputs_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "warning-project"
            initialize_project(str(root))
            rows = [
                {
                    "title": "Only Paper",
                    "abstract": "",
                    "authors": "",
                    "year": "2025",
                    "relevance_score": "0",
                    "relevance_label": "irrelevant",
                    "decision": "exclude",
                    "confidence": "0",
                    "relevance_reason": "LLM ranking failed: timeout",
                }
            ]
            write_csv(root / "raw" / "query-20260724-010101.csv", list(rows[0].keys()), rows)
            write_csv(root / "merged" / CANDIDATES_FILENAME, list(rows[0].keys()), rows)
            write_csv(root / "enriched" / ENRICHED_FILENAME, list(rows[0].keys()), rows)

            result = run_qa(str(root), target_count=2)

            self.assertEqual(result.status, "PASS WITH WARNINGS")
            self.assertEqual(result.errors, [])
            self.assertTrue(any("below target" in warning for warning in result.warnings))
            self.assertTrue(any("Missing Step 6 Ranking CSV" in warning for warning in result.warnings))
            report = result.report_path.read_text(encoding="utf-8")
            self.assertIn("Status: PASS WITH WARNINGS", report)
            self.assertIn("Metadata field abstract incomplete: 0/1", report)

    def test_cli_qa_dispatches_to_report_generator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cli-qa"
            self.create_complete_project(root)
            output = io.StringIO()

            with redirect_stdout(output):
                cli.main(["qa", "--project", str(root), "--target-count", "2"])

            printed = output.getvalue()
            self.assertIn("QA status: PASS", printed)
            self.assertTrue((root / "exports" / "project_report.md").is_file())


if __name__ == "__main__":
    unittest.main()
