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
from related_works_agent.project import initialize_project
from related_works_agent.queries import DEFAULT_MAX_RESULTS, SearchQuery, load_queries
from related_works_agent.search import (
    RAW_FIELDNAMES,
    SearchPlan,
    export_to_csv,
    parse_provider_override,
    resolve_search_plan,
    run_search_plan,
)


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class QuerySchemaTests(unittest.TestCase):
    def write_queries(self, text: str) -> Path:
        tmp = tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".yaml", delete=False)
        self.addCleanup(lambda: Path(tmp.name).unlink(missing_ok=True))
        with tmp:
            tmp.write(text)
        return Path(tmp.name)

    def test_load_queries_supports_defaults_max_results_and_enabled(self) -> None:
        query_file = self.write_queries(
            "defaults:\n"
            "  max_results: 150\n"
            "  providers:\n"
            "    - semantic_scholar\n"
            "    - openalex\n"
            "\n"
            "queries:\n"
            "  - id: literature-agents\n"
            "    query: '\"literature review agent\"'\n"
            "  - id: disabled-query\n"
            "    query: '\"old broad query\"'\n"
            "    max_results: 25\n"
            "    providers: crossref, arxiv\n"
            "    enabled: false\n"
        )

        queries = load_queries(query_file)

        self.assertEqual(len(queries), 2)
        self.assertEqual(
            queries[0],
            SearchQuery(
                id="literature-agents",
                query='"literature review agent"',
                max_results=150,
                providers=("semantic_scholar", "openalex"),
            ),
        )
        self.assertEqual(
            queries[1],
            SearchQuery(
                id="disabled-query",
                query='"old broad query"',
                max_results=25,
                providers=("crossref", "arxiv"),
                enabled=False,
            ),
        )

    def test_load_queries_defaults_max_results_to_200(self) -> None:
        query_file = self.write_queries(
            "queries:\n"
            "  - id: q1\n"
            "    query: '\"paper search\"'\n"
        )

        queries = load_queries(query_file)

        self.assertEqual(queries[0].max_results, DEFAULT_MAX_RESULTS)
        self.assertEqual(queries[0].max_results, 200)

    def test_load_queries_rejects_old_num_and_invalid_schema(self) -> None:
        invalid_cases = [
            (
                "old num",
                "queries:\n"
                "  - id: q1\n"
                "    query: '\"paper search\"'\n"
                "    num: 50\n",
                "'num' is no longer supported",
            ),
            (
                "missing id",
                "queries:\n"
                "  - query: '\"paper search\"'\n",
                "must include 'id'",
            ),
            (
                "missing query",
                "queries:\n"
                "  - id: q1\n",
                "must include 'query'",
            ),
            (
                "duplicate id",
                "queries:\n"
                "  - id: q1\n"
                "    query: '\"paper search\"'\n"
                "  - id: q1\n"
                "    query: '\"paper ranking\"'\n",
                "Duplicate query id",
            ),
            (
                "unsafe id",
                "queries:\n"
                "  - id: 'bad id'\n"
                "    query: '\"paper search\"'\n",
                "must contain only",
            ),
            (
                "unsupported provider",
                "queries:\n"
                "  - id: q1\n"
                "    query: '\"paper search\"'\n"
                "    providers: [unknown]\n",
                "Unsupported provider",
            ),
        ]

        for name, text, expected in invalid_cases:
            with self.subTest(name=name):
                query_file = self.write_queries(text)
                with self.assertRaisesRegex(ValueError, expected):
                    load_queries(query_file)


class SearchPlanTests(unittest.TestCase):
    def test_keyword_overrides_queries_file(self) -> None:
        plan = resolve_search_plan(
            keyword="override query",
            query_id="manual-query",
            queries_file="/path/that/does/not/exist.yaml",
            project=None,
            default_max_results=33,
            providers_override=("openalex",),
        )

        self.assertEqual(plan.queries_file, None)
        self.assertEqual(
            plan.queries,
            [SearchQuery(id="manual-query", query="override query", max_results=33, providers=("openalex",))],
        )

    def test_keyword_query_id_must_be_file_safe(self) -> None:
        with self.assertRaises(SystemExit):
            resolve_search_plan(
                keyword="override query",
                query_id="bad id",
                queries_file=None,
                project=None,
                default_max_results=33,
            )

    def test_keyword_max_results_must_be_positive(self) -> None:
        with self.assertRaises(SystemExit):
            resolve_search_plan(
                keyword="override query",
                query_id="manual-query",
                queries_file=None,
                project=None,
                default_max_results=0,
            )

    def test_resolve_search_plan_skips_disabled_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            query_file = Path(tmp) / "queries.yaml"
            query_file.write_text(
                "queries:\n"
                "  - id: active-query\n"
                "    query: '\"active\"'\n"
                "  - id: disabled-query\n"
                "    query: '\"disabled\"'\n"
                "    enabled: false\n",
                encoding="utf-8",
            )

            plan = resolve_search_plan(None, None, str(query_file), None, DEFAULT_MAX_RESULTS)

            self.assertEqual([query.id for query in plan.queries], ["active-query"])
            self.assertEqual([query.id for query in plan.skipped_queries or []], ["disabled-query"])

    def test_provider_override_normalizes_supported_providers(self) -> None:
        self.assertEqual(parse_provider_override("semantic-scholar, openalex"), ("semantic_scholar", "openalex"))
        with self.assertRaises(SystemExit):
            parse_provider_override("unsupported-provider")


class SearchExecutionTests(unittest.TestCase):
    def test_export_to_csv_writes_raw_evidence_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            query = SearchQuery(id="q1", query='"paper search"', max_results=10)
            output = export_to_csv(
                [
                    {
                        "position": 1,
                        "title": "Paper A",
                        "link": "https://example.com/a",
                        "publisher": "Venue A",
                        "snippet": "Snippet A",
                        "cited_by_count": 12,
                        "cited_by_link": "https://www.semanticscholar.org/paper/a",
                        "result_source": "semantic_scholar",
                    }
                ],
                query,
                output_dir=tmp,
                searched_at="2026-07-22T00:00:00+00:00",
                run_timestamp="20260722-000000",
            )

            self.assertEqual(Path(output).name, "q1-20260722-000000.csv")
            with open(output, "r", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows = list(reader)

            self.assertEqual(reader.fieldnames, RAW_FIELDNAMES)
            self.assertEqual(rows[0]["query_id"], "q1")
            self.assertEqual(rows[0]["query"], '"paper search"')
            self.assertEqual(rows[0]["title"], "Paper A")
            self.assertEqual(rows[0]["searched_at"], "2026-07-22T00:00:00+00:00")

    def test_run_search_plan_writes_manifest_and_skips_disabled_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "raw"
            active = SearchQuery(id="active-query", query='"active"', max_results=2)
            disabled = SearchQuery(id="disabled-query", query='"disabled"', max_results=2, enabled=False)
            plan = SearchPlan(queries=[active], queries_file=Path("queries.yaml"), skipped_queries=[disabled])
            calls: list[tuple[str, int]] = []

            def fake_search(query: str, max_results: int) -> list[dict]:
                calls.append((query, max_results))
                return [
                    {
                        "position": 1,
                        "title": "Paper A",
                        "link": "https://example.com/a",
                        "publisher": "Venue A",
                        "snippet": "Snippet A",
                        "cited_by_count": 0,
                        "cited_by_link": "",
                        "result_source": "semantic_scholar",
                    },
                    {
                        "position": 2,
                        "title": "Paper B",
                        "link": "https://example.com/b",
                        "publisher": "Venue B",
                        "snippet": "Snippet B",
                        "cited_by_count": 0,
                        "cited_by_link": "",
                        "result_source": "semantic_scholar",
                    }
                ]

            with redirect_stdout(io.StringIO()):
                manifest_path = run_search_plan(
                    plan,
                    output_dir,
                    project="demo project",
                    search_func=fake_search,
                    run_timestamp="20260722-000001",
                )

            self.assertEqual(calls, [('"active"', 2)])
            self.assertTrue((output_dir / "active-query-20260722-000001.csv").is_file())
            self.assertEqual(manifest_path, output_dir / "search_run_20260722-000001.json")

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["project"], "demo project")
            self.assertEqual(manifest["queries_file"], "queries.yaml")
            self.assertEqual(manifest["dry_run"], False)
            self.assertEqual(manifest["queries"][0]["id"], "active-query")
            self.assertEqual(manifest["queries"][0]["returned"], 2)
            self.assertEqual(
                manifest["queries"][0]["output_csv"],
                str(output_dir / "active-query-20260722-000001.csv"),
            )
            self.assertIsNone(manifest["queries"][0]["error"])
            self.assertEqual(manifest["skipped_queries"][0]["id"], "disabled-query")
            self.assertEqual(manifest["skipped_queries"][0]["skipped_reason"], "disabled")

    def test_run_search_plan_marks_insufficient_results_without_standard_raw_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "raw"
            query = SearchQuery(id="strict-query", query='"strict"', max_results=3)
            plan = SearchPlan(queries=[query], queries_file=Path("queries.yaml"), skipped_queries=[])

            def fake_search(_query: str, _max_results: int) -> list[dict]:
                return [
                    {
                        "position": 1,
                        "title": "Paper A",
                        "link": "https://example.com/a",
                        "publisher": "Venue A",
                        "snippet": "Snippet A",
                        "cited_by_count": 0,
                        "cited_by_link": "",
                        "result_source": "semantic_scholar",
                    }
                ]

            with redirect_stdout(io.StringIO()):
                manifest_path = run_search_plan(
                    plan,
                    output_dir,
                    project="demo project",
                    search_func=fake_search,
                    run_timestamp="20260722-000002",
                )

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entry = manifest["queries"][0]
            self.assertEqual(entry["returned"], 1)
            self.assertIn("requested 3, returned 1", entry["error"])
            self.assertIsNone(entry["output_csv"])
            self.assertEqual(entry["partial_output_csv"], str(output_dir / "strict-query-20260722-000002.partial.csv"))
            self.assertFalse((output_dir / "strict-query-20260722-000002.csv").exists())
            self.assertTrue((output_dir / "strict-query-20260722-000002.partial.csv").is_file())

    def test_run_search_plan_allow_partial_writes_standard_raw_csv_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "raw"
            query = SearchQuery(id="partial-query", query='"partial"', max_results=3)
            plan = SearchPlan(queries=[query], queries_file=Path("queries.yaml"), skipped_queries=[])

            def fake_search(_query: str, _max_results: int) -> list[dict]:
                return [
                    {
                        "position": 1,
                        "title": "Paper A",
                        "link": "https://example.com/a",
                        "publisher": "Venue A",
                        "snippet": "Snippet A",
                        "cited_by_count": 0,
                        "cited_by_link": "",
                        "result_source": "semantic_scholar",
                    }
                ]

            with redirect_stdout(io.StringIO()):
                manifest_path = run_search_plan(
                    plan,
                    output_dir,
                    project="demo project",
                    search_func=fake_search,
                    run_timestamp="20260722-000003",
                    allow_partial=True,
                )

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entry = manifest["queries"][0]
            self.assertEqual(entry["returned"], 1)
            self.assertIn("requested 3, returned 1", entry["warning"])
            self.assertIsNone(entry["error"])
            self.assertEqual(entry["output_csv"], str(output_dir / "partial-query-20260722-000003.csv"))
            self.assertTrue((output_dir / "partial-query-20260722-000003.csv").is_file())

    def test_dry_run_does_not_write_raw_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with working_directory(Path(tmp)):
                root = initialize_project("Dry Run Topic")
                (root / "queries.yaml").write_text(
                    "queries:\n"
                    "  - id: active-query\n"
                    "    query: '\"active\"'\n"
                    "    max_results: 5\n",
                    encoding="utf-8",
                )

                output = io.StringIO()
                with redirect_stdout(output):
                    cli.main(["search", "--project", "Dry Run Topic", "--dry-run"])

                self.assertIn("Dry run: no external provider requests", output.getvalue())
                self.assertIn("active-query", output.getvalue())
                self.assertEqual(list((root / "raw").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
