"""Load search queries from project configuration files."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_MAX_RESULTS = 200
DEFAULT_SEARCH_PROVIDERS = ("semantic_scholar", "openalex", "crossref", "arxiv")
SUPPORTED_SEARCH_PROVIDERS = DEFAULT_SEARCH_PROVIDERS
QUERY_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


@dataclass(frozen=True)
class SearchQuery:
    id: str
    query: str
    max_results: int = DEFAULT_MAX_RESULTS
    providers: tuple[str, ...] = DEFAULT_SEARCH_PROVIDERS
    enabled: bool = True

    @property
    def keyword(self) -> str:
        """Backward-friendly alias for internal callers that still say keyword."""
        return self.query


def load_queries(path: str | Path) -> list[SearchQuery]:
    """Load search queries from a YAML file."""
    query_path = Path(path)
    if not query_path.exists():
        raise FileNotFoundError(f"Query file does not exist: {query_path}")

    text = query_path.read_text(encoding="utf-8")
    data = _load_yaml(text)

    if data is None:
        data = {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping with 'queries' in {query_path}")

    defaults = _coerce_defaults(data.get("defaults", {}), query_path)
    raw_queries = data.get("queries", [])

    if raw_queries is None:
        raw_queries = []

    if not isinstance(raw_queries, list):
        raise ValueError(f"Expected a list under 'queries' in {query_path}")

    queries = [_coerce_query(item, query_path, defaults) for item in raw_queries]
    queries = [query for query in queries if query.query.strip()]
    validate_unique_query_ids(queries, query_path)
    return queries


def _load_yaml(text: str) -> Any:
    try:
        import yaml
    except ImportError:
        return _load_simple_queries_yaml(text)

    return yaml.safe_load(text)


def _coerce_defaults(item: Any, path: Path) -> dict[str, Any]:
    if item is None:
        return {"max_results": DEFAULT_MAX_RESULTS, "enabled": True}

    if not isinstance(item, dict):
        raise ValueError(f"Expected 'defaults' to be a mapping in {path}")

    if "num" in item:
        raise ValueError(f"'num' is no longer supported in {path}; use 'max_results' instead.")

    return {
        "max_results": _coerce_positive_int(
            item.get("max_results", DEFAULT_MAX_RESULTS),
            "defaults.max_results",
            path,
        ),
        "providers": _coerce_providers(item.get("providers", DEFAULT_SEARCH_PROVIDERS), "defaults.providers", path),
        "enabled": _coerce_bool(item.get("enabled", True), "defaults.enabled", path),
    }


def _coerce_query(item: Any, path: Path, defaults: dict[str, Any]) -> SearchQuery:
    if not isinstance(item, dict):
        raise ValueError(
            f"Query entries in {path} must be mappings with 'id' and 'query'. "
            "Example: {id: literature-agents, query: '\"literature review\"'}"
        )

    if "num" in item:
        raise ValueError(f"'num' is no longer supported in {path}; use 'max_results' instead.")

    if "id" not in item:
        raise ValueError(f"Query entries in {path} must include 'id'.")

    if "query" not in item:
        raise ValueError(f"Query entries in {path} must include 'query'.")

    query_id = str(item["id"]).strip()
    validate_query_id(query_id, path)

    query_text = str(item["query"]).strip()
    max_results = _coerce_positive_int(
        item.get("max_results", defaults["max_results"]),
        f"query '{query_id}' max_results",
        path,
    )
    providers = _coerce_providers(item.get("providers", defaults["providers"]), f"query '{query_id}' providers", path)
    enabled = _coerce_bool(item.get("enabled", defaults["enabled"]), f"query '{query_id}' enabled", path)

    return SearchQuery(
        id=query_id,
        query=query_text,
        max_results=max_results,
        providers=providers,
        enabled=enabled,
    )


def _coerce_positive_int(value: Any, field: str, path: Path) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer in {path}: {value!r}") from exc

    if number <= 0:
        raise ValueError(f"{field} must be greater than 0 in {path}: {value!r}")

    return number


def _coerce_bool(value: Any, field: str, path: Path) -> bool:
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "y", "1", "on"}:
            return True
        if normalized in {"false", "no", "n", "0", "off"}:
            return False

    raise ValueError(f"{field} must be true or false in {path}: {value!r}")


def _coerce_providers(value: Any, field: str, path: Path) -> tuple[str, ...]:
    if isinstance(value, str):
        raw_providers = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple)):
        raw_providers = [str(part).strip() for part in value]
    else:
        raise ValueError(f"{field} must be a list or comma-separated string in {path}: {value!r}")

    providers = tuple(normalize_provider_name(provider) for provider in raw_providers if provider)
    if not providers:
        raise ValueError(f"{field} must include at least one provider in {path}.")

    unsupported = [provider for provider in providers if provider not in SUPPORTED_SEARCH_PROVIDERS]
    if unsupported:
        supported = ", ".join(SUPPORTED_SEARCH_PROVIDERS)
        raise ValueError(f"Unsupported provider(s) in {path}: {', '.join(unsupported)}. Supported providers: {supported}")

    return providers


def normalize_provider_name(provider: str) -> str:
    return provider.strip().lower().replace("-", "_")


def validate_unique_query_ids(queries: list[SearchQuery], path: Path) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()

    for query in queries:
        if query.id in seen:
            duplicates.add(query.id)
        seen.add(query.id)

    if duplicates:
        duplicate_text = ", ".join(sorted(duplicates))
        raise ValueError(f"Duplicate query id(s) in {path}: {duplicate_text}")


def validate_query_id(query_id: str, path: Path | str) -> None:
    if not query_id:
        raise ValueError(f"Query 'id' cannot be empty in {path}.")
    if not QUERY_ID_PATTERN.fullmatch(query_id):
        raise ValueError(
            f"Query id must contain only letters, numbers, underscores, or hyphens in {path}: {query_id!r}"
        )


def _load_simple_queries_yaml(text: str) -> dict[str, Any]:
    """Parse the project query subset without PyYAML installed."""
    data: dict[str, Any] = {"queries": []}
    section: str | None = None
    current_query: dict[str, Any] | None = None

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if stripped == "defaults:":
            section = "defaults"
            data.setdefault("defaults", {})
            continue

        if stripped == "queries:":
            section = "queries"
            continue

        if section == "defaults" and ":" in stripped:
            key, value = stripped.split(":", 1)
            data.setdefault("defaults", {})[key.strip()] = _parse_simple_scalar(value.strip())
            continue

        if section == "queries" and stripped.startswith("- "):
            current_query = {}
            data["queries"].append(current_query)
            remainder = stripped[2:].strip()
            if remainder:
                key, value = remainder.split(":", 1)
                current_query[key.strip()] = _parse_simple_scalar(value.strip())
            continue

        if section == "queries" and current_query is not None and ":" in stripped:
            key, value = stripped.split(":", 1)
            current_query[key.strip()] = _parse_simple_scalar(value.strip())

    return data


def _parse_simple_scalar(value: str) -> Any:
    if not value:
        return ""

    normalized = value.lower()
    if normalized in {"true", "false"}:
        return normalized == "true"

    if value[0] in {"'", '"'}:
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value.strip("'\"")

    try:
        return int(value)
    except ValueError:
        pass

    return value
