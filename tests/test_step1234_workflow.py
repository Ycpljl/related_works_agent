from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from related_works_agent.enrich_papers import PaperEnricher, run_enrichment
from related_works_agent.export import export_papers
from related_works_agent.merge import run_merge
from related_works_agent.project import (
    CANDIDATES_FILENAME,
    ENRICHED_FILENAME,
    initialize_project,
)
from related_works_agent.qa import run_qa
from related_works_agent.queries import DEFAULT_MAX_RESULTS, load_queries
from related_works_agent.ranking import LLMRankingConfig, run_ranking
from related_works_agent.search import SearchPlan, run_search_plan
from related_works_agent.search_providers import SearchExecution
from related_works_agent.re_enrich import run_re_enrichment


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class Step12345678WorkflowIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_step1_to_step8_offline_workflow_preserves_200_paper_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = Path(tmp) / "market-regime-switch"

            # Step 1: initialize isolated project workspace.
            initialize_project(str(project_root))
            queries_file = project_root / "queries.yaml"
            queries_file.write_text(
                "queries:\n"
                "  - id: market-regime-switch\n"
                "    query: \"market regime switch\"\n",
                encoding="utf-8",
            )
            self.assertTrue((project_root / "project.yaml").is_file())
            self.assertTrue((project_root / "raw").is_dir())
            self.assertTrue((project_root / "merged").is_dir())
            self.assertTrue((project_root / "enriched").is_dir())

            queries = load_queries(queries_file)
            self.assertEqual(len(queries), 1)
            self.assertEqual(queries[0].max_results, DEFAULT_MAX_RESULTS)

            # Step 2: search writes 200 raw candidate rows and a search manifest.
            def fake_search(keyword: str, max_results: int) -> SearchExecution:
                self.assertEqual(keyword, "market regime switch")
                self.assertEqual(max_results, DEFAULT_MAX_RESULTS)
                papers = [
                    {
                        "provider": "openalex",
                        "provider_rank": 1,
                        "provider_id": f"W{i}",
                        "openalex_id": f"W{i}",
                        "doi": f"10.1234/market{i}",
                        "year": "2024",
                        "authors": f"Author {i}",
                        "pdf_url": "",
                        "position": i,
                        "title": f"Market Regime Switch Paper {i:03d}",
                        "link": f"https://example.com/paper/{i}",
                        "publisher": "Example Journal",
                        "snippet": f"Snippet {i}",
                        "cited_by_count": str(200 - i),
                        "cited_by_link": "",
                        "result_source": "openalex",
                    }
                    for i in range(1, max_results + 1)
                ]
                return SearchExecution(
                    papers=papers,
                    provider_runs=[
                        {
                            "provider": "openalex",
                            "requested": max_results,
                            "returned": max_results,
                            "accepted": max_results,
                            "pages": [{"page": 1, "count": max_results}],
                            "error": None,
                        }
                    ],
                )

            with redirect_stdout(io.StringIO()):
                search_manifest = run_search_plan(
                    SearchPlan(queries=queries, queries_file=queries_file, skipped_queries=[]),
                    project_root / "raw",
                    project=str(project_root),
                    search_func=fake_search,
                    run_timestamp="20260722-200000",
                )

            raw_files = list((project_root / "raw").glob("market-regime-switch-*.csv"))
            self.assertEqual(len(raw_files), 1)
            self.assertEqual(len(read_csv(raw_files[0])), DEFAULT_MAX_RESULTS)
            search_manifest_data = json.loads(search_manifest.read_text(encoding="utf-8"))
            self.assertEqual(search_manifest_data["queries"][0]["max_results"], DEFAULT_MAX_RESULTS)
            self.assertEqual(search_manifest_data["queries"][0]["returned"], DEFAULT_MAX_RESULTS)
            self.assertIsNone(search_manifest_data["queries"][0]["error"])

            # Step 3: merge reads Step 2 raw files and keeps 200 unique candidates.
            merged_csv = project_root / "merged" / CANDIDATES_FILENAME
            with redirect_stdout(io.StringIO()):
                merge_manifest = run_merge(
                    project_root / "raw",
                    merged_csv,
                    project=str(project_root),
                    run_timestamp="20260722-200001",
                )

            merged_rows = read_csv(merged_csv)
            self.assertEqual(len(merged_rows), DEFAULT_MAX_RESULTS)
            merge_manifest_data = json.loads(merge_manifest.with_name("merge_run_20260722-200001.json").read_text(encoding="utf-8"))
            self.assertEqual(merge_manifest_data["unique_rows"], DEFAULT_MAX_RESULTS)
            self.assertEqual(merge_manifest_data["duplicates_removed"], 0)

            # Step 4: enrich merged candidates and intentionally leave half partial.
            def fake_structured_fetcher(paper: dict[str, object], **_kwargs: object) -> dict[str, str]:
                title = str(paper["title"])
                doi = str(paper["doi"])
                paper_number = int(title.rsplit(" ", 1)[-1])
                if paper_number % 2 == 0:
                    return {
                        "doi": doi,
                        "authors": str(paper.get("authors", "")),
                        "year": str(paper.get("year", "")),
                        "metadata_source": "openalex",
                    }
                return {
                    "abstract": f"Abstract for {title}",
                    "pdf_url": f"https://example.com/{doi.split('/')[-1]}.pdf",
                    "doi": doi,
                    "authors": str(paper.get("authors", "")),
                    "year": str(paper.get("year", "")),
                    "metadata_source": "openalex",
                }

            enriched_csv = project_root / "enriched" / ENRICHED_FILENAME
            enricher = PaperEnricher(use_llm=False, structured_metadata_fetcher=fake_structured_fetcher)
            with patch("related_works_agent.enrich_papers.time.sleep", lambda _delay: None), redirect_stdout(io.StringIO()):
                enrich_manifest = await run_enrichment(
                    merged_csv,
                    enriched_csv,
                    enricher,
                    project=str(project_root),
                    run_timestamp="20260722-200002",
                )

            enriched_rows = read_csv(enriched_csv)
            self.assertEqual(len(enriched_rows), DEFAULT_MAX_RESULTS)
            self.assertEqual(enriched_rows[0]["enrichment_status"], "enriched")
            self.assertEqual(enriched_rows[1]["enrichment_status"], "partial")
            self.assertEqual(enriched_rows[-1]["metadata_source"], "openalex")
            enrich_manifest_data = json.loads(enrich_manifest.read_text(encoding="utf-8"))
            self.assertEqual(enrich_manifest_data["processed_rows"], DEFAULT_MAX_RESULTS)
            self.assertEqual(enrich_manifest_data["status_counts"], {"enriched": 100, "partial": 100})
            self.assertEqual(enrich_manifest_data["metadata_source_counts"], {"openalex": DEFAULT_MAX_RESULTS})
            self.assertFalse(enrich_manifest_data["llm_enabled"])

            # Step 5: re-enrich incomplete rows and keep the 200-row dataset intact.
            def fake_re_enrich_fetcher(paper: dict[str, object], **_kwargs: object) -> dict[str, str]:
                title = str(paper["title"])
                doi = str(paper["doi"])
                return {
                    "abstract": f"Recovered abstract for {title}",
                    "pdf_url": f"https://example.com/recovered/{doi.split('/')[-1]}.pdf",
                    "metadata_source": "semantic_scholar",
                }

            re_enricher = PaperEnricher(use_llm=False, structured_metadata_fetcher=fake_re_enrich_fetcher)
            with patch("related_works_agent.enrich_papers.time.sleep", lambda _delay: None), redirect_stdout(io.StringIO()):
                re_enrich_manifest = await run_re_enrichment(
                    enriched_csv,
                    re_enricher,
                    project=str(project_root),
                    run_timestamp="20260722-200003",
                )

            final_rows = read_csv(enriched_csv)
            self.assertEqual(len(final_rows), DEFAULT_MAX_RESULTS)
            self.assertEqual({row["enrichment_status"] for row in final_rows}, {"enriched"})
            self.assertEqual(final_rows[1]["metadata_source"], "openalex;semantic_scholar")
            self.assertEqual(final_rows[1]["abstract"], "Recovered abstract for Market Regime Switch Paper 002")
            re_enrich_manifest_data = json.loads(re_enrich_manifest.read_text(encoding="utf-8"))
            self.assertEqual(re_enrich_manifest_data["total_rows"], DEFAULT_MAX_RESULTS)
            self.assertEqual(re_enrich_manifest_data["selected_rows"], 100)
            self.assertEqual(re_enrich_manifest_data["processed_rows"], 100)
            self.assertEqual(re_enrich_manifest_data["changed_rows"], 100)
            self.assertEqual(re_enrich_manifest_data["before"]["status_counts"], {"enriched": 100, "partial": 100})
            self.assertEqual(re_enrich_manifest_data["after"]["status_counts"], {"enriched": DEFAULT_MAX_RESULTS})
            self.assertFalse(re_enrich_manifest_data["llm_enabled"])

            # Step 6: rank all 200 enriched papers through an LLM-compatible client.
            class FakeRankingClient:
                def __init__(self) -> None:
                    self.calls = 0

                def create_chat_completion(self, *, messages: list[dict[str, str]], **_kwargs: object) -> str:
                    self.calls += 1
                    payload_text = messages[1]["content"].split("Paper metadata JSON:\n", 1)[1].split("\n\nReturn JSON", 1)[0]
                    payload = json.loads(payload_text)
                    paper_index = int(payload["paper_index"])
                    score = max(1, 100 - min(paper_index, 99))
                    label = "high" if score >= 75 else "medium" if score >= 50 else "low" if score >= 25 else "irrelevant"
                    decision = "include" if score >= 75 else "maybe" if score >= 50 else "exclude"
                    return json.dumps(
                        {
                            "relevance_score": score,
                            "relevance_label": label,
                            "decision": decision,
                            "confidence": 80,
                            "relevance_reason": "Offline fake ranking based on deterministic row order.",
                            "matched_aspects": ["market regime switch"],
                            "missing_information": [],
                        }
                    )

            ranking_client = FakeRankingClient()
            ranking_output = project_root / "exports" / "relevance_ranking.csv"
            with redirect_stdout(io.StringIO()):
                ranking_result = run_ranking(
                    input_file=enriched_csv,
                    output_file=ranking_output,
                    query_text="market regime switch",
                    llm_config=LLMRankingConfig(model="offline-fake-ranker"),
                    update_enriched=True,
                    project=str(project_root),
                    run_timestamp="20260722-200004",
                    client=ranking_client,
                )

            self.assertEqual(ranking_client.calls, DEFAULT_MAX_RESULTS)
            self.assertEqual(ranking_result.processed_rows, DEFAULT_MAX_RESULTS)
            self.assertEqual(ranking_result.failed_rows, 0)

            ranking_rows = read_csv(ranking_output)
            self.assertEqual(len(ranking_rows), DEFAULT_MAX_RESULTS)
            self.assertEqual(ranking_rows[0]["title"], "Market Regime Switch Paper 001")
            self.assertEqual(ranking_rows[0]["relevance_rank"], "1")
            self.assertEqual(ranking_rows[0]["relevance_score"], "100")
            self.assertEqual(ranking_rows[0]["ranking_model"], "offline-fake-ranker")

            ranked_enriched_rows = read_csv(enriched_csv)
            self.assertEqual(len(ranked_enriched_rows), DEFAULT_MAX_RESULTS)
            self.assertEqual(ranked_enriched_rows[0]["relevance_rank"], "1")
            self.assertEqual(ranked_enriched_rows[0]["relevance_label"], "high")
            self.assertEqual(ranked_enriched_rows[-1]["ranking_model"], "offline-fake-ranker")

            rank_manifest_data = json.loads((project_root / "exports" / "rank_run_20260722-200004.json").read_text(encoding="utf-8"))
            self.assertEqual(rank_manifest_data["step"], "Step 6")
            self.assertEqual(rank_manifest_data["mode"], "llm")
            self.assertEqual(rank_manifest_data["total_input_rows"], DEFAULT_MAX_RESULTS)
            self.assertEqual(rank_manifest_data["processed_rows"], DEFAULT_MAX_RESULTS)
            self.assertFalse(rank_manifest_data["llm"]["api_key_present"])

            # Step 7: export ranked papers into writing-oriented artifacts.
            export_outputs = export_papers(
                read_csv(enriched_csv),
                fmt="all",
                output=None,
                project=str(project_root),
                abstract_chars=120,
            )

            self.assertEqual(
                sorted(path.name for path in export_outputs),
                ["literature_matrix.csv", "references.bib", "related_works.md"],
            )
            markdown = (project_root / "exports" / "related_works.md").read_text(encoding="utf-8")
            self.assertIn("| # | Rank | Decision | Score | Confidence | Title |", markdown)
            self.assertIn("Market Regime Switch Paper 001", markdown)
            self.assertIn("Offline fake ranking based on deterministic row order.", markdown)

            bibtex = (project_root / "exports" / "references.bib").read_text(encoding="utf-8")
            self.assertIn("Market Regime Switch Paper 001", bibtex)
            self.assertNotIn("relevance_score", bibtex)

            matrix_rows = read_csv(project_root / "exports" / "literature_matrix.csv")
            self.assertEqual(len(matrix_rows), DEFAULT_MAX_RESULTS)
            self.assertEqual(matrix_rows[0]["title"], "Market Regime Switch Paper 001")
            self.assertEqual(matrix_rows[0]["relevance_rank"], "1")
            self.assertEqual(matrix_rows[0]["decision"], "include")

            # Step 8: generate a project QA report for the completed workflow.
            qa_result = run_qa(str(project_root), target_count=DEFAULT_MAX_RESULTS)
            self.assertEqual(qa_result.status, "PASS")
            self.assertEqual(qa_result.warnings, [])
            self.assertEqual(qa_result.errors, [])
            report = qa_result.report_path.read_text(encoding="utf-8")
            self.assertIn("Status: PASS", report)
            self.assertIn("Target papers: 200", report)
            self.assertIn("Enriched rows: 200", report)
            self.assertIn("Ranked rows: 200", report)
            self.assertIn("Exports: complete", report)
            self.assertIn("| `abstract` | 200 | 200 | 100.0% |", report)


if __name__ == "__main__":
    unittest.main()
