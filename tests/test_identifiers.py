from __future__ import annotations

import unittest

from related_works_agent.identifiers import (
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_semantic_scholar_id,
    paper_identifier_fields,
)


class IdentifierNormalizationTests(unittest.TestCase):
    def test_missing_identifier_markers_normalize_to_empty_strings(self) -> None:
        for value in ("", "N/A", "n/a", "nan", " NaN "):
            self.assertEqual(normalize_doi(value), "")
            self.assertEqual(normalize_arxiv_id(value), "")
            self.assertEqual(normalize_semantic_scholar_id(value), "")
            self.assertEqual(normalize_openalex_id(value), "")

    def test_paper_identifier_fields_do_not_turn_missing_markers_into_ids(self) -> None:
        fields = paper_identifier_fields(
            {
                "title": "Missing Identifier Paper",
                "link": "",
                "doi": "N/A",
                "arxiv_id": "N/A",
                "semantic_scholar_id": "N/A",
                "openalex_id": "N/A",
            }
        )

        self.assertEqual(fields["doi"], "")
        self.assertEqual(fields["arxiv_id"], "")
        self.assertEqual(fields["semantic_scholar_id"], "")
        self.assertEqual(fields["openalex_id"], "")
        self.assertEqual(fields["dedup_basis"], "title_normalized")


if __name__ == "__main__":
    unittest.main()
