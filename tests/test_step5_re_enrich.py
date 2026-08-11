from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from related_works_agent.enrich_papers import PaperEnricher
from related_works_agent.re_enrich import (
    merge_re_enriched_record,
    re_enrichment_reasons,
    run_re_enrichment,
    select_re_enrichment_candidates,
)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class Step5CandidateSelectionTests(unittest.TestCase):
    def test_re_enrichment_reasons_include_status_and_missing_core_fields(self) -> None:
        self.assertEqual(
            re_enrichment_reasons({"enrichment_status": "partial", "abstract": "A", "pdf_url": ""}),
            ["status_partial", "missing_pdf_url"],
        )
        self.assertEqual(
            re_enrichment_reasons({"enrichment_status": "failed", "abstract": "", "pdf_url": ""}),
            ["status_failed", "missing_abstract", "missing_pdf_url"],
        )
        self.assertEqual(
            re_enrichment_reasons({"enrichment_status": "enriched", "abstract": "A", "pdf_url": "https://example.com/a.pdf"}),
            [],
        )

    def test_select_re_enrichment_candidates_skips_complete_rows(self) -> None:
        candidates = select_re_enrichment_candidates(
            [
                {"title": "Complete", "enrichment_status": "enriched", "abstract": "A", "pdf_url": "https://example.com/a.pdf"},
                {"title": "Partial", "enrichment_status": "partial", "abstract": "A", "pdf_url": "N/A"},
                {"title": "Failed", "enrichment_status": "failed", "abstract": "N/A", "pdf_url": "N/A"},
            ]
        )

        self.assertEqual([candidate.index for candidate in candidates], [1, 2])
        self.assertEqual(candidates[0].reasons, ("status_partial", "missing_pdf_url"))
        self.assertEqual(candidates[1].reasons, ("status_failed", "missing_abstract", "missing_pdf_url"))

    def test_merge_re_enriched_record_fills_missing_without_overwriting_existing_values(self) -> None:
        result = merge_re_enriched_record(
            {
                "title": "Partial Paper",
                "abstract": "Existing abstract",
                "pdf_url": "N/A",
                "metadata_source": "crossref",
                "enrichment_status": "partial",
            },
            {
                "abstract": "New abstract",
                "pdf_url": "https://example.com/new.pdf",
                "metadata_source": "openalex",
            },
        )

        self.assertEqual(result["abstract"], "Existing abstract")
        self.assertEqual(result["pdf_url"], "https://example.com/new.pdf")
        self.assertEqual(result["metadata_source"], "crossref;openalex")
        self.assertEqual(result["enrichment_status"], "enriched")

    def test_merge_re_enriched_record_overwrites_refreshable_values_when_requested(self) -> None:
        result = merge_re_enriched_record(
            {
                "title": "Refresh Paper",
                "abstract": "Old abstract",
                "pdf_url": "N/A",
                "metadata_source": "crossref",
                "enrichment_status": "partial",
            },
            {
                "abstract": "Fresh abstract",
                "pdf_url": "https://example.com/fresh.pdf",
                "metadata_source": "semantic_scholar",
            },
            overwrite=True,
        )

        self.assertEqual(result["abstract"], "Fresh abstract")
        self.assertEqual(result["pdf_url"], "https://example.com/fresh.pdf")
        self.assertEqual(result["metadata_source"], "semantic_scholar")
        self.assertEqual(result["enrichment_status"], "enriched")


class Step5RunTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_re_enrichment_updates_only_incomplete_rows_and_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_file = Path(tmp) / "enriched" / "related_works_enriched.csv"
            write_csv(
                input_file,
                ["title", "link", "abstract", "pdf_url", "doi", "metadata_source", "enrichment_status"],
                [
                    {
                        "title": "Complete Paper",
                        "link": "https://example.com/complete",
                        "abstract": "Complete abstract",
                        "pdf_url": "https://example.com/complete.pdf",
                        "doi": "10.1234/complete",
                        "metadata_source": "crossref",
                        "enrichment_status": "enriched",
                    },
                    {
                        "title": "Partial Paper",
                        "link": "https://example.com/partial",
                        "abstract": "Existing abstract",
                        "pdf_url": "N/A",
                        "doi": "10.1234/partial",
                        "metadata_source": "crossref",
                        "enrichment_status": "partial",
                    },
                    {
                        "title": "Failed Paper",
                        "link": "https://example.com/failed",
                        "abstract": "N/A",
                        "pdf_url": "N/A",
                        "doi": "N/A",
                        "metadata_source": "N/A",
                        "enrichment_status": "failed",
                    },
                ],
            )
            calls: list[str] = []

            def fake_fetcher(paper: dict[str, object], **_kwargs: object) -> dict[str, str]:
                calls.append(str(paper["title"]))
                if paper["title"] == "Partial Paper":
                    return {
                        "abstract": "Replacement should not overwrite",
                        "pdf_url": "https://example.com/partial.pdf",
                        "metadata_source": "openalex",
                    }
                return {
                    "abstract": "Recovered abstract",
                    "pdf_url": "https://example.com/failed.pdf",
                    "doi": "10.1234/failed",
                    "metadata_source": "semantic_scholar",
                }

            enricher = PaperEnricher(use_llm=False, structured_metadata_fetcher=fake_fetcher)
            with patch("related_works_agent.enrich_papers.time.sleep", lambda _delay: None), redirect_stdout(io.StringIO()):
                manifest_path = await run_re_enrichment(
                    input_file,
                    enricher,
                    project="step 5 demo",
                    run_timestamp="20260724-010101",
                )

            rows = read_csv(input_file)
            self.assertEqual(calls, ["Partial Paper", "Failed Paper"])
            self.assertEqual(rows[0]["abstract"], "Complete abstract")
            self.assertEqual(rows[1]["abstract"], "Existing abstract")
            self.assertEqual(rows[1]["pdf_url"], "https://example.com/partial.pdf")
            self.assertEqual(rows[1]["metadata_source"], "crossref;openalex")
            self.assertEqual(rows[1]["enrichment_status"], "enriched")
            self.assertEqual(rows[2]["abstract"], "Recovered abstract")
            self.assertEqual(rows[2]["doi"], "10.1234/failed")
            self.assertEqual(rows[2]["enrichment_status"], "enriched")

            self.assertEqual(manifest_path, input_file.parent / "re_enrich_run_20260724-010101.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["project"], "step 5 demo")
            self.assertEqual(manifest["total_rows"], 3)
            self.assertEqual(manifest["selected_rows"], 2)
            self.assertEqual(manifest["processed_rows"], 2)
            self.assertEqual(manifest["changed_rows"], 2)
            self.assertEqual(manifest["before"]["status_counts"], {"enriched": 1, "failed": 1, "partial": 1})
            self.assertEqual(manifest["after"]["status_counts"], {"enriched": 3})
            self.assertEqual(manifest["selection_reason_counts"], {"missing_abstract": 1, "missing_pdf_url": 2, "status_failed": 1, "status_partial": 1})
            self.assertFalse(manifest["llm_enabled"])

    async def test_run_re_enrichment_dry_run_does_not_call_fetcher_or_write_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_file = Path(tmp) / "related_works_enriched.csv"
            write_csv(
                input_file,
                ["title", "link", "abstract", "pdf_url", "enrichment_status"],
                [
                    {
                        "title": "Partial Paper",
                        "link": "https://example.com/partial",
                        "abstract": "N/A",
                        "pdf_url": "N/A",
                        "enrichment_status": "partial",
                    }
                ],
            )
            before = input_file.read_text(encoding="utf-8")

            def fake_fetcher(_paper: dict[str, object], **_kwargs: object) -> dict[str, str]:
                raise AssertionError("dry-run should not call structured fetcher")

            enricher = PaperEnricher(use_llm=False, structured_metadata_fetcher=fake_fetcher)
            with redirect_stdout(io.StringIO()):
                result = await run_re_enrichment(
                    input_file,
                    enricher,
                    dry_run=True,
                    run_timestamp="20260724-020202",
                )

            self.assertIsNone(result)
            self.assertEqual(input_file.read_text(encoding="utf-8"), before)
            self.assertEqual(list(input_file.parent.glob("re_enrich_run_*.json")), [])

    async def test_run_re_enrichment_limit_processes_only_first_selected_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_file = Path(tmp) / "related_works_enriched.csv"
            write_csv(
                input_file,
                ["title", "link", "abstract", "pdf_url", "enrichment_status"],
                [
                    {"title": "Partial A", "link": "https://example.com/a", "abstract": "N/A", "pdf_url": "N/A", "enrichment_status": "partial"},
                    {"title": "Partial B", "link": "https://example.com/b", "abstract": "N/A", "pdf_url": "N/A", "enrichment_status": "partial"},
                ],
            )

            def fake_fetcher(paper: dict[str, object], **_kwargs: object) -> dict[str, str]:
                return {
                    "abstract": f"Abstract for {paper['title']}",
                    "pdf_url": f"{paper['link']}.pdf",
                    "metadata_source": "openalex",
                }

            enricher = PaperEnricher(use_llm=False, structured_metadata_fetcher=fake_fetcher)
            with patch("related_works_agent.enrich_papers.time.sleep", lambda _delay: None), redirect_stdout(io.StringIO()):
                manifest_path = await run_re_enrichment(
                    input_file,
                    enricher,
                    limit=1,
                    run_timestamp="20260724-030303",
                )

            rows = read_csv(input_file)
            self.assertEqual(rows[0]["enrichment_status"], "enriched")
            self.assertEqual(rows[1]["enrichment_status"], "failed")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["selected_rows"], 2)
            self.assertEqual(manifest["processed_rows"], 1)
            self.assertEqual(manifest["skipped_by_limit"], 1)

    async def test_run_re_enrichment_refresh_existing_overwrites_existing_core_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_file = Path(tmp) / "related_works_enriched.csv"
            write_csv(
                input_file,
                ["title", "link", "abstract", "pdf_url", "metadata_source", "enrichment_status"],
                [
                    {
                        "title": "Refresh Paper",
                        "link": "https://example.com/refresh",
                        "abstract": "Old abstract",
                        "pdf_url": "N/A",
                        "metadata_source": "crossref",
                        "enrichment_status": "partial",
                    }
                ],
            )

            def fake_fetcher(_paper: dict[str, object], **_kwargs: object) -> dict[str, str]:
                return {
                    "abstract": "Fresh abstract",
                    "pdf_url": "https://example.com/fresh.pdf",
                    "metadata_source": "semantic_scholar",
                }

            enricher = PaperEnricher(use_llm=False, structured_metadata_fetcher=fake_fetcher)
            with patch("related_works_agent.enrich_papers.time.sleep", lambda _delay: None), redirect_stdout(io.StringIO()):
                manifest_path = await run_re_enrichment(
                    input_file,
                    enricher,
                    refresh_existing=True,
                    run_timestamp="20260724-040404",
                )

            rows = read_csv(input_file)
            self.assertEqual(rows[0]["abstract"], "Fresh abstract")
            self.assertEqual(rows[0]["pdf_url"], "https://example.com/fresh.pdf")
            self.assertEqual(rows[0]["metadata_source"], "semantic_scholar")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertTrue(manifest["refresh_existing"])


if __name__ == "__main__":
    unittest.main()
