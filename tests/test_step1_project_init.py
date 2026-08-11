from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
from pathlib import Path

from related_works_agent import cli
from related_works_agent.project import (
    CACHE_FILENAME,
    CANDIDATES_FILENAME,
    ENRICHED_FILENAME,
    RANKING_FILENAME,
    cache_path,
    candidates_path,
    enriched_path,
    exports_dir,
    initialize_project,
    project_path,
    queries_path,
    ranking_path,
    raw_dir,
    slugify_topic,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def read_project_yaml(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = json.loads(value.strip())
    return values


class ProjectInitializationTests(unittest.TestCase):
    def test_slugify_topic_normalizes_topic_names(self) -> None:
        self.assertEqual(slugify_topic(" Machine Learning!! "), "machine-learning")
        self.assertEqual(slugify_topic("LLM/model merging"), "llm-model-merging")
        self.assertEqual(slugify_topic(""), "untitled")

    def test_project_path_uses_projects_directory_for_plain_topics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with working_directory(tmp_path):
                self.assertEqual(project_path("Machine Learning"), Path("projects/machine-learning"))
                self.assertEqual(project_path("projects/custom-topic"), Path("projects/custom-topic"))
                self.assertEqual(project_path(str(tmp_path / "custom-topic")), tmp_path / "custom-topic")

    def test_initialize_project_creates_step1_layout_and_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with working_directory(Path(tmp)):
                root = initialize_project("Machine Learning")

                self.assertEqual(root, Path("projects/machine-learning"))
                self.assertTrue(root.is_dir())
                self.assertTrue((root / "raw").is_dir())
                self.assertTrue((root / "merged").is_dir())
                self.assertTrue((root / "enriched").is_dir())
                self.assertTrue((root / "exports").is_dir())

                self.assertEqual(
                    (root / "queries.yaml").read_text(encoding="utf-8"),
                    "# Search queries for this related-work project.\n"
                    "defaults:\n"
                    "  max_results: 200\n"
                    "  providers:\n"
                    "    - semantic_scholar\n"
                    "    - openalex\n"
                    "    - crossref\n"
                    "    - arxiv\n"
                    "\n"
                    "queries:\n"
                    "  - id: seed-query\n"
                    "    query: \"\"\n",
                )

                metadata = read_project_yaml(root / "project.yaml")
                self.assertEqual(metadata["topic"], "Machine Learning")
                self.assertEqual(metadata["slug"], "machine-learning")
                self.assertEqual(metadata["description"], "")
                self.assertEqual(metadata["owner"], "")
                self.assertIsNotNone(datetime.fromisoformat(metadata["created_at"]).tzinfo)

                self.assertFalse((root / CACHE_FILENAME).exists())

    def test_initialize_project_accepts_explicit_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_path = Path(tmp) / "explicit-topic"
            root = initialize_project(str(root_path))

            self.assertEqual(root, root_path)
            self.assertTrue((root / "project.yaml").is_file())
            metadata = read_project_yaml(root / "project.yaml")
            self.assertEqual(metadata["topic"], "explicit-topic")
            self.assertEqual(metadata["slug"], "explicit-topic")

    def test_initialize_project_preserves_existing_config_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with working_directory(Path(tmp)):
                root = initialize_project("Existing Config")
                project_yaml = root / "project.yaml"
                queries_yaml = root / "queries.yaml"
                custom_project = (
                    "# Custom project metadata.\n"
                    "topic: \"Existing Config\"\n"
                    "slug: \"existing-config\"\n"
                    "description: \"keep this\"\n"
                    "owner: \"researcher\"\n"
                    "created_at: \"2026-07-22T00:00:00+00:00\"\n"
                )
                custom_queries = (
                    "defaults:\n"
                    "  max_results: 200\n"
                    "queries:\n"
                    "  - id: custom-search\n"
                    "    query: \"custom search\"\n"
                    "    max_results: 25\n"
                )
                project_yaml.write_text(custom_project, encoding="utf-8")
                queries_yaml.write_text(custom_queries, encoding="utf-8")

                initialize_project("Existing Config")

                self.assertEqual(project_yaml.read_text(encoding="utf-8"), custom_project)
                self.assertEqual(queries_yaml.read_text(encoding="utf-8"), custom_queries)

    def test_project_path_helpers_return_step1_locations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with working_directory(Path(tmp)):
                project = "Topic X"
                root = Path("projects/topic-x")

                self.assertEqual(raw_dir(project), root / "raw")
                self.assertEqual(queries_path(project), root / "queries.yaml")
                self.assertEqual(candidates_path(project), root / "merged" / CANDIDATES_FILENAME)
                self.assertEqual(enriched_path(project), root / "enriched" / ENRICHED_FILENAME)
                self.assertEqual(exports_dir(project), root / "exports")
                self.assertEqual(ranking_path(project), root / "exports" / RANKING_FILENAME)
                self.assertEqual(cache_path(project), root / CACHE_FILENAME)
                self.assertFalse((root / CACHE_FILENAME).exists())


class CliInitializationTests(unittest.TestCase):
    def test_cli_init_dispatches_to_project_initializer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with working_directory(Path(tmp)):
                previous_argv = sys.argv[:]
                output = io.StringIO()

                with redirect_stdout(output):
                    cli.main(["init", "CLI Topic"])

                self.assertEqual(sys.argv, previous_argv)
                root = Path("projects/cli-topic")
                self.assertTrue((root / "project.yaml").is_file())
                self.assertTrue((root / "queries.yaml").is_file())

                printed = output.getvalue()
                self.assertIn("Project initialized at: projects/cli-topic", printed)
                self.assertIn("Project metadata: projects/cli-topic/project.yaml", printed)
                self.assertIn("Search queries: projects/cli-topic/queries.yaml", printed)
                self.assertIn("Raw search results: projects/cli-topic/raw", printed)
                self.assertIn("Merged candidates: projects/cli-topic/merged", printed)
                self.assertIn("Enriched data: projects/cli-topic/enriched", printed)
                self.assertIn("Exports: projects/cli-topic/exports", printed)
                self.assertIn("Metadata cache: projects/cli-topic/metadata_cache.sqlite", printed)


class WorkflowDocumentationTests(unittest.TestCase):
    def test_readme_workflow_uses_step1_as_the_first_numbered_step(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        workflow = readme[readme.index("## Complete Workflow Example") :]

        self.assertNotIn("Step 0", workflow)
        self.assertLess(workflow.index("Step 1"), workflow.index("Step 2"))
        for step in range(1, 9):
            self.assertIn(f"Step {step}", workflow)

    def test_project_yaml_is_documented(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        projects_readme = (REPO_ROOT / "projects" / "README.md").read_text(encoding="utf-8")

        self.assertIn("project.yaml", readme)
        self.assertIn("topic:", readme)
        self.assertIn("created_at:", readme)
        self.assertIn("project.yaml", projects_readme)


if __name__ == "__main__":
    unittest.main()
