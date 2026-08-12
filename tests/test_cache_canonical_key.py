"""Regression tests for PaperCache canonical_key UNIQUE-constraint handling.

Reproduces the crash `UNIQUE constraint failed: paper_cache.canonical_key`
that happened when many papers share overlapping identifiers, causing alias
rows to migrate between cache rows. The fix keeps canonical_key immutable
after INSERT so an UPDATE can never collide with an existing row's key.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from related_works_agent.cache import PaperCache


class CanonicalKeyStabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db_path = tempfile.mktemp(suffix=".sqlite")
        self.cache = PaperCache(self.db_path)

    def tearDown(self) -> None:
        self.cache.close()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_interleaved_identifiers_do_not_raise_unique_constraint(self) -> None:
        """Overlapping identifiers must not trigger a canonical_key collision."""
        # Two independent rows keyed on different DOIs.
        self.cache.record_result({"title": "P1", "doi": "10.1/A", "abstract": "a1"})
        self.cache.record_result({"title": "P2", "doi": "10.1/B", "abstract": "a2"})

        # A paper sharing DOI A adds a new arxiv alias, migrating aliases around.
        self.cache.record_result(
            {"title": "P3", "doi": "10.1/A", "arxiv_id": "2201.1", "abstract": "a3"}
        )

        # These writes previously raised UNIQUE constraint failures because the
        # UPDATE reset canonical_key to a value another row already owned.
        self.cache.record_result({"title": "P4", "doi": "10.1/B", "abstract": "a4"})
        self.cache.record_result(
            {"title": "P2again", "doi": "10.1/B", "arxiv_id": "2201.1", "pdf_url": "x"}
        )

    def test_canonical_key_is_immutable_after_insert(self) -> None:
        """Re-recording an existing paper must not change its canonical_key."""
        self.cache.record_result({"title": "P", "doi": "10.1/X", "abstract": "first"})
        before = self.cache.connection.execute(
            "SELECT canonical_key FROM paper_cache LIMIT 1"
        ).fetchone()["canonical_key"]

        # Re-record with an extra identifier that would previously reorder keys.
        self.cache.record_result(
            {"title": "P", "doi": "10.1/X", "arxiv_id": "2202.2", "abstract": "second"}
        )
        after = self.cache.connection.execute(
            "SELECT canonical_key FROM paper_cache LIMIT 1"
        ).fetchone()["canonical_key"]

        self.assertEqual(before, after)

    def test_lookup_still_returns_latest_metadata(self) -> None:
        """The fix must not regress cache hits: lookup returns merged metadata."""
        self.cache.record_result({"title": "P", "doi": "10.1/Y", "abstract": "a"})
        self.cache.record_result({"title": "P", "doi": "10.1/Y", "pdf_url": "p"})

        hit = self.cache.lookup({"doi": "10.1/Y"})
        self.assertIsNotNone(hit)
        self.assertEqual(hit["abstract"], "a")
        self.assertEqual(hit["pdf_url"], "p")


if __name__ == "__main__":
    unittest.main()
