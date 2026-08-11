from __future__ import annotations

import unittest

from related_works_agent.queries import SearchQuery
from related_works_agent.search_providers import (
    ProviderContext,
    ProviderResult,
    parse_crossref_search_work,
    parse_openalex_search_work,
    parse_semantic_scholar_paper,
    search_multi_provider_papers,
)


class MultiProviderSearchTests(unittest.TestCase):
    def test_search_multi_provider_deduplicates_and_tracks_provider_runs(self) -> None:
        query = SearchQuery(
            id="market-regime-switch",
            query="market regime switch",
            max_results=2,
            providers=("semantic_scholar", "openalex"),
        )
        calls: list[tuple[str, int]] = []

        def semantic_scholar(_keyword: str, requested: int, _context: ProviderContext) -> ProviderResult:
            calls.append(("semantic_scholar", requested))
            return ProviderResult(
                papers=[
                    {
                        "title": "Regime Switching Models",
                        "link": "https://example.com/a",
                        "doi": "10.1234/ABC",
                        "result_source": "semantic_scholar",
                    }
                ],
                pages=[{"offset": 0, "count": 1}],
            )

        def openalex(_keyword: str, requested: int, _context: ProviderContext) -> ProviderResult:
            calls.append(("openalex", requested))
            return ProviderResult(
                papers=[
                    {
                        "title": "Different title, same DOI",
                        "link": "https://example.com/duplicate",
                        "doi": "10.1234/abc",
                        "result_source": "openalex",
                    },
                    {
                        "title": "A New Regime Paper",
                        "link": "https://example.com/new",
                        "doi": "10.9999/new",
                        "result_source": "openalex",
                    },
                ],
                pages=[{"cursor": "*", "count": 2}],
            )

        result = search_multi_provider_papers(
            query,
            provider_searchers={
                "semantic_scholar": semantic_scholar,
                "openalex": openalex,
            },
        )

        self.assertEqual(calls, [("semantic_scholar", 2), ("openalex", 1)])
        self.assertEqual(len(result.papers), 2)
        self.assertEqual([paper["position"] for paper in result.papers], [1, 2])
        self.assertEqual([paper["provider"] for paper in result.papers], ["semantic_scholar", "openalex"])
        self.assertEqual([run["accepted"] for run in result.provider_runs], [1, 1])
        self.assertEqual([run["returned"] for run in result.provider_runs], [1, 2])


class ProviderParserTests(unittest.TestCase):
    def test_parse_semantic_scholar_paper_maps_identifiers_and_citations(self) -> None:
        row = parse_semantic_scholar_paper(
            {
                "paperId": "S2ID",
                "title": "Paper Title",
                "url": "https://semanticscholar.example/paper",
                "year": 2024,
                "authors": [{"name": "Ada Lovelace"}, {"name": "Grace Hopper"}],
                "citationCount": 42,
                "externalIds": {"DOI": "10.1234/ABC", "ArXiv": "2401.12345v2"},
                "venue": "Journal",
                "openAccessPdf": {"url": "https://example.com/paper.pdf"},
            }
        )

        self.assertEqual(row["semantic_scholar_id"], "S2ID")
        self.assertEqual(row["doi"], "10.1234/abc")
        self.assertEqual(row["arxiv_id"], "2401.12345")
        self.assertEqual(row["authors"], "Ada Lovelace; Grace Hopper")
        self.assertEqual(row["cited_by_count"], "42")

    def test_parse_openalex_search_work_maps_core_fields(self) -> None:
        row = parse_openalex_search_work(
            {
                "id": "https://openalex.org/W123",
                "doi": "https://doi.org/10.5555/example",
                "display_name": "OpenAlex Paper",
                "publication_year": 2023,
                "cited_by_count": 7,
                "authorships": [{"author": {"display_name": "Author A"}}],
                "primary_location": {
                    "pdf_url": "https://example.com/openalex.pdf",
                    "source": {"display_name": "Venue"},
                },
            }
        )

        self.assertEqual(row["openalex_id"], "W123")
        self.assertEqual(row["doi"], "10.5555/example")
        self.assertEqual(row["title"], "OpenAlex Paper")
        self.assertEqual(row["publisher"], "Venue")

    def test_parse_crossref_search_work_maps_core_fields(self) -> None:
        row = parse_crossref_search_work(
            {
                "DOI": "10.7777/CrossRef",
                "title": ["Crossref Paper"],
                "container-title": ["Journal"],
                "issued": {"date-parts": [[2022, 1, 1]]},
                "author": [{"given": "First", "family": "Last"}],
                "is-referenced-by-count": 11,
                "URL": "https://doi.org/10.7777/CrossRef",
            }
        )

        self.assertEqual(row["doi"], "10.7777/crossref")
        self.assertEqual(row["title"], "Crossref Paper")
        self.assertEqual(row["publisher"], "Journal")
        self.assertEqual(row["authors"], "First Last")
        self.assertEqual(row["year"], "2022")


if __name__ == "__main__":
    unittest.main()
