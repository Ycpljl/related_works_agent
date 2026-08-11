from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from related_works_agent.export import (
    export_papers,
    render_bibtex,
    render_markdown_table,
    render_matrix_csv,
    sort_for_export,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class Step7ExportTests(unittest.TestCase):
    def ranked_papers(self) -> list[dict[str, str]]:
        return [
            {
                "title": "Lower Ranked Paper",
                "year": "2023",
                "authors": "Author B; Author C; Author D; Author E",
                "publisher": "Journal B",
                "doi": "10.1234/lower",
                "link": "https://example.com/lower",
                "pdf_url": "https://example.com/lower.pdf",
                "abstract": "This paper is only partially relevant to market regimes.",
                "relevance_rank": "2",
                "relevance_score": "61",
                "relevance_label": "medium",
                "decision": "maybe",
                "confidence": "57",
                "matched_aspects": "regime classification",
                "missing_information": "empirical setting",
                "relevance_reason": "Partially matches the target scenario.",
            },
            {
                "title": "Top Ranked Paper",
                "year": "2025",
                "authors": "Author A",
                "publisher": "NeurIPS",
                "doi": "10.1234/top",
                "link": "https://example.com/top",
                "pdf_url": "",
                "abstract": "This paper directly models market regime switches.",
                "relevance_rank": "1",
                "relevance_score": "92",
                "relevance_label": "high",
                "decision": "include",
                "confidence": "88",
                "matched_aspects": "market regimes; switching",
                "missing_information": "",
                "relevance_reason": "Directly matches the target setting.",
            },
        ]

    def test_sort_for_export_uses_relevance_rank_when_present(self) -> None:
        sorted_rows = sort_for_export(self.ranked_papers())
        self.assertEqual([row["title"] for row in sorted_rows], ["Top Ranked Paper", "Lower Ranked Paper"])

    def test_ranked_markdown_includes_llm_judgment_fields(self) -> None:
        markdown = render_markdown_table(sort_for_export(self.ranked_papers()), abstract_chars=40)

        self.assertIn("| # | Rank | Decision | Score | Confidence | Title |", markdown)
        self.assertLess(markdown.index("Top Ranked Paper"), markdown.index("Lower Ranked Paper"))
        self.assertIn("| 1 | 1 | include | 92 | 88 | [Top Ranked Paper](https://example.com/top)", markdown)
        self.assertIn("Directly matches the target setting.", markdown)
        self.assertIn("This paper directly models market", markdown)
        self.assertIn("...", markdown)

    def test_unranked_markdown_keeps_basic_metadata_table(self) -> None:
        markdown = render_markdown_table(
            [
                {
                    "title": "Unranked Paper",
                    "year": "2024",
                    "authors": "Author A",
                    "publisher": "Journal",
                    "abstract": "Abstract",
                }
            ]
        )

        self.assertIn("| # | Title | Year | Authors | Source | DOI/arXiv | Links | Abstract |", markdown)
        self.assertNotIn("| # | Rank | Decision |", markdown)

    def test_bibtex_export_is_reference_only_and_uses_sorted_order(self) -> None:
        bibtex = render_bibtex(sort_for_export(self.ranked_papers()))

        self.assertTrue(bibtex.startswith("@inproceedings{A2025Top,"))
        self.assertIn("doi = {10.1234/top}", bibtex)
        self.assertIn("url = {https://example.com/top}", bibtex)
        self.assertNotIn("relevance_score", bibtex)
        self.assertNotIn("decision", bibtex)

    def test_matrix_export_contains_llm_fields_and_writing_columns(self) -> None:
        matrix = render_matrix_csv(sort_for_export(self.ranked_papers()))
        header = matrix.splitlines()[0].split(",")

        for field in (
            "relevance_rank",
            "relevance_score",
            "relevance_label",
            "decision",
            "confidence",
            "matched_aspects",
            "missing_information",
            "relevance_reason",
            "research_problem",
            "method",
            "dataset_or_benchmark",
            "key_result",
            "notes",
        ):
            self.assertIn(field, header)

        rows = list(csv.DictReader(matrix.splitlines()))
        self.assertEqual(rows[0]["title"], "Top Ranked Paper")
        self.assertEqual(rows[0]["decision"], "include")
        self.assertEqual(rows[0]["research_problem"], "")

    def test_export_papers_writes_all_default_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "exports"

            outputs = export_papers(
                self.ranked_papers(),
                fmt="all",
                output=str(output_dir),
                project=None,
                abstract_chars=40,
            )

            self.assertEqual(
                sorted(path.name for path in outputs),
                ["literature_matrix.csv", "references.bib", "related_works.md"],
            )
            self.assertTrue((output_dir / "related_works.md").is_file())
            self.assertTrue((output_dir / "references.bib").is_file())
            matrix_rows = read_csv(output_dir / "literature_matrix.csv")
            self.assertEqual(matrix_rows[0]["title"], "Top Ranked Paper")


if __name__ == "__main__":
    unittest.main()
