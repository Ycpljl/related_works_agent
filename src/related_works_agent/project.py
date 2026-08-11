"""Project directory helpers for topic-specific research runs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECTS_DIR = Path("projects")
PROJECT_SUBDIRS = ("raw", "merged", "enriched", "exports")
CANDIDATES_FILENAME = "related_works_candidates.csv"
ENRICHED_FILENAME = "related_works_enriched.csv"
CACHE_FILENAME = "metadata_cache.sqlite"
RANKING_FILENAME = "relevance_ranking.csv"


def slugify_topic(topic: str) -> str:
    """Convert a topic name into a stable directory name."""
    slug = "".join(char.lower() if char.isalnum() else "-" for char in topic.strip())
    slug = "-".join(part for part in slug.split("-") if part)
    return slug or "untitled"


def project_path(project: str) -> Path:
    """Resolve a project name or explicit path to a project directory."""
    path = Path(project)
    if path.is_absolute() or len(path.parts) > 1:
        return path
    return PROJECTS_DIR / slugify_topic(project)


def initialize_project(project: str) -> Path:
    """Create the standard directory structure for a project."""
    root = project_path(project)
    root.mkdir(parents=True, exist_ok=True)

    for subdir in PROJECT_SUBDIRS:
        (root / subdir).mkdir(parents=True, exist_ok=True)

    queries_file = root / "queries.yaml"
    if not queries_file.exists():
        queries_file.write_text(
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
            encoding="utf-8",
        )

    project_file = root / "project.yaml"
    if not project_file.exists():
        project_file.write_text(
            "# Metadata for this related-work project.\n"
            f"topic: \"{yaml_quote(project_topic(project, root))}\"\n"
            f"slug: \"{yaml_quote(root.name)}\"\n"
            "description: \"\"\n"
            "owner: \"\"\n"
            f"created_at: \"{datetime.now(timezone.utc).isoformat(timespec='seconds')}\"\n",
            encoding="utf-8",
        )

    return root


def yaml_quote(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\"", "\\\"")


def project_topic(project: str, root: Path) -> str:
    path = Path(project)
    if path.is_absolute() or len(path.parts) > 1:
        return root.name
    return project


def raw_dir(project: str) -> Path:
    return initialize_project(project) / "raw"


def queries_path(project: str) -> Path:
    return initialize_project(project) / "queries.yaml"


def candidates_path(project: str) -> Path:
    return initialize_project(project) / "merged" / CANDIDATES_FILENAME


def enriched_path(project: str) -> Path:
    return initialize_project(project) / "enriched" / ENRICHED_FILENAME


def cache_path(project: str) -> Path:
    return initialize_project(project) / CACHE_FILENAME


def exports_dir(project: str) -> Path:
    return initialize_project(project) / "exports"


def ranking_path(project: str) -> Path:
    return exports_dir(project) / RANKING_FILENAME


def project_config_path(project: str) -> Path:
    return initialize_project(project) / "project.yaml"


def load_project_config(project: str | None) -> dict[str, Any]:
    """Load optional project.yaml settings for workflow defaults."""
    if not project:
        return {}

    config_file = project_config_path(project)
    if not config_file.exists():
        return {}

    text = config_file.read_text(encoding="utf-8")
    try:
        import yaml
    except ImportError:
        return load_simple_project_config(text)

    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected project.yaml to contain a mapping: {config_file}")
    return data


def load_simple_project_config(text: str) -> dict[str, Any]:
    """Parse the small project.yaml subset used by the workflow without PyYAML."""
    data: dict[str, Any] = {}
    current_section: dict[str, Any] | None = None

    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue

        if not line.startswith(" ") and ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if value:
                data[key] = parse_simple_project_scalar(value)
                current_section = None
            else:
                current_section = {}
                data[key] = current_section
            continue

        if current_section is not None and ":" in line:
            key, value = line.strip().split(":", 1)
            current_section[key.strip()] = parse_simple_project_scalar(value.strip())

    return data


def parse_simple_project_scalar(value: str) -> Any:
    if not value:
        return ""
    if value[0] in {"'", '"'} and value[-1:] == value[0]:
        return value[1:-1]
    normalized = value.lower()
    if normalized in {"true", "false"}:
        return normalized == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value
