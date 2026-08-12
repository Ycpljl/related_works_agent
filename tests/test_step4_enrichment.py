from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from related_works_agent.cache import PaperCache
from related_works_agent.enrich_papers import PaperEnricher, run_enrichment
from related_works_agent.web_extract import WebExtractionResult
from related_works_agent.structured_sources import (
    ENRICHED_METADATA_FIELDS,
    parse_openalex_work,
    parse_semantic_scholar_work,
    semantic_scholar_headers,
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


class Step4EnrichmentRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_enrichment_writes_csv_and_manifest_from_structured_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = root / "merged" / "related_works_candidates.csv"
            output_file = root / "enriched" / "related_works_enriched.csv"
            write_csv(
                input_file,
                ["title", "link", "publisher", "abstract", "pdf_url"],
                [
                    {
                        "title": "Structured Paper",
                        "link": "https://example.com/structured",
                        "publisher": "Example Venue",
                        "abstract": "",
                        "pdf_url": "",
                    },
                    {
                        "title": "Partial Paper",
                        "link": "https://example.com/partial",
                        "publisher": "",
                        "abstract": "",
                        "pdf_url": "",
                    },
                ],
            )
            calls: list[tuple[str, dict[str, object]]] = []

            def fake_fetcher(paper: dict[str, object], **kwargs: object) -> dict[str, str]:
                calls.append((str(paper["title"]), kwargs))
                if paper["title"] == "Structured Paper":
                    return {
                        "abstract": "Structured abstract",
                        "pdf_url": "https://example.com/structured.pdf",
                        "doi": "10.1234/structured",
                        "openalex_id": "W123",
                        "authors": "Ada Lovelace; Grace Hopper",
                        "year": "2024",
                        "metadata_source": "openalex",
                    }
                return {
                    "doi": "10.1234/partial",
                    "metadata_source": "crossref",
                }

            enricher = PaperEnricher(
                use_llm=False,
                structured_metadata_fetcher=fake_fetcher,
                semantic_scholar_api_key="S2KEY",
            )

            with patch("related_works_agent.enrich_papers.time.sleep", lambda _delay: None), redirect_stdout(io.StringIO()):
                manifest_path = await run_enrichment(
                    input_file,
                    output_file,
                    enricher,
                    project="step 4 demo",
                    run_timestamp="20260722-010101",
                )

            rows = read_csv(output_file)
            self.assertEqual(len(rows), 2)
            self.assertTrue(set(ENRICHED_METADATA_FIELDS).issubset(rows[0].keys()))
            self.assertEqual(rows[0]["abstract"], "Structured abstract")
            self.assertEqual(rows[0]["pdf_url"], "https://example.com/structured.pdf")
            self.assertEqual(rows[0]["metadata_source"], "openalex")
            self.assertEqual(rows[0]["enrichment_status"], "enriched")
            self.assertEqual(rows[1]["doi"], "10.1234/partial")
            self.assertEqual(rows[1]["metadata_source"], "crossref")
            self.assertEqual(rows[1]["enrichment_status"], "partial")

            self.assertEqual(manifest_path, output_file.parent / "enrich_run_20260722-010101.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["project"], "step 4 demo")
            self.assertEqual(manifest["input_csv"], str(input_file))
            self.assertEqual(manifest["output_csv"], str(output_file))
            self.assertEqual(manifest["total_input_rows"], 2)
            self.assertEqual(manifest["processed_rows"], 2)
            self.assertFalse(manifest["llm_enabled"])
            self.assertTrue(manifest["structured_sources_enabled"])
            self.assertEqual(manifest["status_counts"], {"enriched": 1, "partial": 1})
            self.assertEqual(manifest["metadata_source_counts"], {"crossref": 1, "openalex": 1})
            self.assertEqual(calls[0][1]["semantic_scholar_api_key"], "S2KEY")

    async def test_default_enricher_does_not_call_llm_fallback(self) -> None:
        called_papers: list[dict[str, object]] = []

        async def fake_web_extractor(paper: dict[str, object], **_kwargs: object) -> WebExtractionResult:
            called_papers.append(paper)
            return WebExtractionResult(
                abstract="LLM abstract",
                pdf_url="https://example.com/llm.pdf",
                source_url=str(paper.get("link", "")),
                status="success",
            )

        enricher = PaperEnricher(use_structured_sources=False, llm_web_extractor=fake_web_extractor)
        with redirect_stdout(io.StringIO()):
            result = await enricher.process_paper({"title": "Needs Metadata", "link": "https://example.com/paper"})

        self.assertEqual(called_papers, [])
        self.assertEqual(result["abstract"], "N/A")
        self.assertEqual(result["pdf_url"], "N/A")
        self.assertEqual(result["enrichment_status"], "failed")

    async def test_explicit_llm_fallback_fills_missing_core_fields(self) -> None:
        async def fake_web_extractor(_paper: dict[str, object], **_kwargs: object) -> WebExtractionResult:
            return WebExtractionResult(
                abstract="LLM abstract",
                pdf_url="https://example.com/llm.pdf",
                source_url="https://example.com/paper",
                status="success",
            )

        enricher = PaperEnricher(
            use_structured_sources=False,
            use_llm=True,
            llm_api_key="test-key",
            llm_web_extractor=fake_web_extractor,
        )
        with redirect_stdout(io.StringIO()):
            result = await enricher.process_paper({"title": "Needs Metadata", "link": "https://example.com/paper"})

        self.assertEqual(result["abstract"], "LLM abstract")
        self.assertEqual(result["pdf_url"], "https://example.com/llm.pdf")
        self.assertEqual(result["metadata_source"], "llm")
        self.assertEqual(result["enrichment_status"], "enriched")

    async def test_enriched_cache_hit_skips_external_fetchers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = PaperCache(Path(tmp) / "metadata_cache.sqlite")
            cache.record_result(
                {
                    "title": "Cached Paper",
                    "link": "https://example.com/cached",
                    "abstract": "Cached abstract",
                    "pdf_url": "https://example.com/cached.pdf",
                    "metadata_source": "openalex",
                    "doi": "10.1234/cache",
                }
            )

            def fake_fetcher(_paper: dict[str, object], **_kwargs: object) -> dict[str, str]:
                raise AssertionError("structured fetcher should not be called for fully cached records")

            enricher = PaperEnricher(cache=cache, structured_metadata_fetcher=fake_fetcher)
            try:
                with redirect_stdout(io.StringIO()):
                    result = await enricher.process_paper({"title": "Cached Paper", "link": "https://example.com/cached"})
            finally:
                await enricher.close()

            self.assertEqual(enricher.cache_hits, 1)
            self.assertEqual(enricher.cache_writes, 0)
            self.assertEqual(result["abstract"], "Cached abstract")
            self.assertEqual(result["pdf_url"], "https://example.com/cached.pdf")
            self.assertEqual(result["metadata_source"], "openalex")
            self.assertEqual(result["enrichment_status"], "enriched")


class StructuredSourceParserTests(unittest.TestCase):
    def test_parse_semantic_scholar_work_maps_identifiers_and_open_access_pdf(self) -> None:
        row = parse_semantic_scholar_work(
            {
                "paperId": "S2ID",
                "title": "Semantic Scholar Paper",
                "abstract": "Semantic Scholar abstract",
                "url": "https://www.semanticscholar.org/paper/S2ID",
                "year": 2025,
                "authors": [{"name": "First Author"}, {"name": "Second Author"}],
                "citationCount": 88,
                "externalIds": {"DOI": "10.5555/S2", "ArXiv": "2501.12345v2"},
                "venue": "Conference",
                "openAccessPdf": {"url": "https://example.com/s2.pdf"},
            }
        )

        self.assertEqual(row["semantic_scholar_id"], "S2ID")
        self.assertEqual(row["doi"], "10.5555/s2")
        self.assertEqual(row["arxiv_id"], "2501.12345")
        self.assertEqual(row["abstract"], "Semantic Scholar abstract")
        self.assertEqual(row["pdf_url"], "https://example.com/s2.pdf")
        self.assertEqual(row["authors"], "First Author; Second Author")
        self.assertEqual(row["year"], "2025")
        self.assertEqual(row["publisher"], "Conference")
        self.assertEqual(row["cited_by_count"], "88")

    def test_parse_openalex_work_maps_id_and_abstract_inverted_index(self) -> None:
        row = parse_openalex_work(
            {
                "id": "https://openalex.org/W123",
                "doi": "https://doi.org/10.7777/openalex",
                "display_name": "OpenAlex Paper",
                "publication_year": 2024,
                "abstract_inverted_index": {"OpenAlex": [0], "abstract": [1]},
                "authorships": [{"author": {"display_name": "Author A"}}],
                "primary_location": {"pdf_url": "https://example.com/openalex.pdf"},
            }
        )

        self.assertEqual(row["openalex_id"], "W123")
        self.assertEqual(row["doi"], "10.7777/openalex")
        self.assertEqual(row["abstract"], "OpenAlex abstract")
        self.assertEqual(row["pdf_url"], "https://example.com/openalex.pdf")
        self.assertEqual(row["authors"], "Author A")
        self.assertEqual(row["year"], "2024")

    def test_semantic_scholar_headers_are_optional(self) -> None:
        self.assertEqual(semantic_scholar_headers(None), {})
        self.assertEqual(semantic_scholar_headers("S2KEY"), {"x-api-key": "S2KEY"})


if __name__ == "__main__":
    unittest.main()
