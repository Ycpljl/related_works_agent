#!/usr/bin/env python3
"""
Academic paper search workflow.
This script searches configured literature providers and exports raw results to CSV.
"""

import argparse
import csv
import datetime
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict

from .project import queries_path, raw_dir
from .queries import (
    DEFAULT_MAX_RESULTS,
    DEFAULT_SEARCH_PROVIDERS,
    SUPPORTED_SEARCH_PROVIDERS,
    SearchQuery,
    load_queries,
    normalize_provider_name,
    validate_query_id,
)
from .search_providers import ProviderContext, SearchExecution, search_multi_provider_papers


RAW_FIELDNAMES = [
    "query_id",
    "query",
    "provider",
    "provider_rank",
    "provider_id",
    "semantic_scholar_id",
    "openalex_id",
    "doi",
    "arxiv_id",
    "year",
    "authors",
    "pdf_url",
    "position",
    "title",
    "link",
    "publisher",
    "snippet",
    "cited_by_count",
    "cited_by_link",
    "result_source",
    "searched_at",
]


@dataclass(frozen=True)
class SearchPlan:
    queries: list[SearchQuery]
    queries_file: Path | None = None
    skipped_queries: list[SearchQuery] | None = None


def export_to_csv(
    papers: list[Dict],
    query: SearchQuery,
    output_dir: str | Path = ".",
    searched_at: str | None = None,
    run_timestamp: str | None = None,
    partial: bool = False,
) -> str:
    """
    Export papers to CSV file with specified naming convention.
    
    Args:
        papers: List of paper dictionaries
        query: Search query configuration
        output_dir: Directory where the CSV file should be written
        searched_at: ISO timestamp for this query search
        run_timestamp: Filename timestamp shared by one search run
        
    Returns:
        Path to the created CSV file
    """
    if not papers:
        return ""

    searched_at = searched_at or utc_now()
    run_timestamp = run_timestamp or timestamp_for_filename()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    partial_suffix = ".partial" if partial else ""
    filename = output_path / f"{query.id}-{run_timestamp}{partial_suffix}.csv"
    
    with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=RAW_FIELDNAMES, extrasaction="ignore")
        
        writer.writeheader()
        for paper in papers:
            writer.writerow(
                {
                    "query_id": query.id,
                    "query": query.query,
                    "searched_at": searched_at,
                    **paper,
                }
            )
    
    return str(filename)


def run_search_plan(
    plan: SearchPlan,
    output_dir: str | Path = ".",
    project: str | None = None,
    search_func: Callable[[str, int], list[Dict] | SearchExecution] | None = None,
    run_timestamp: str | None = None,
    allow_partial: bool = False,
    semantic_scholar_api_key: str = "",
    contact_email: str | None = None,
    timeout: float = 20,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    run_timestamp = run_timestamp or timestamp_for_filename()
    started_at = utc_now()
    manifest = {
        "project": project,
        "queries_file": str(plan.queries_file) if plan.queries_file else None,
        "started_at": started_at,
        "finished_at": None,
        "dry_run": False,
        "skipped_queries": [
            serialize_query(query, skipped_reason="disabled")
            for query in (plan.skipped_queries or [])
        ],
        "queries": [],
    }

    for index, query in enumerate(plan.queries, 1):
        searched_at = utc_now()
        print(f"[{index}/{len(plan.queries)}] Searching query '{query.id}': {query.query}")
        print(f"Maximum results requested: {query.max_results}")

        entry = serialize_query(query)
        entry.update(
            {
                "started_at": searched_at,
                "finished_at": None,
                "returned": 0,
                "output_csv": None,
                "partial_output_csv": None,
                "error": None,
                "warning": None,
                "providers": list(query.providers),
                "provider_runs": [],
                "search_strategy": {
                    "deduplicate_before_export": True,
                    "strict_target": not allow_partial,
                },
            }
        )

        try:
            search_result = execute_query_search(
                query,
                search_func=search_func,
                semantic_scholar_api_key=semantic_scholar_api_key,
                contact_email=contact_email,
                timeout=timeout,
            )
            papers = search_result.papers
            entry["provider_runs"] = search_result.provider_runs
            entry["returned"] = len(papers)

            if len(papers) < query.max_results:
                message = (
                    f"Insufficient search results for query '{query.id}': "
                    f"requested {query.max_results}, returned {len(papers)} after pagination."
                )
                if allow_partial:
                    entry["warning"] = message
                    print(f"Warning: {message}")
                else:
                    entry["error"] = message
                    print(f"Error: {message}")
                    if papers:
                        partial_csv = export_to_csv(
                            papers,
                            query,
                            output_path,
                            searched_at=searched_at,
                            run_timestamp=run_timestamp,
                            partial=True,
                        )
                        entry["partial_output_csv"] = partial_csv
                        print(f"Partial results exported to: {partial_csv}")
                    continue

            if papers:
                csv_filename = export_to_csv(
                    papers,
                    query,
                    output_path,
                    searched_at=searched_at,
                    run_timestamp=run_timestamp,
                )
                entry["output_csv"] = csv_filename
                print(f"Found {len(papers)} papers")
                print(f"Results exported to: {csv_filename}")
            else:
                print("No papers found.")
        except Exception as exc:
            entry["error"] = str(exc)
            print(f"Error during query '{query.id}': {exc}")
        finally:
            entry["finished_at"] = utc_now()
            manifest["queries"].append(entry)

    manifest["finished_at"] = utc_now()
    manifest_path = write_search_manifest(manifest, output_path, run_timestamp)
    print(f"Search manifest exported to: {manifest_path}")
    return manifest_path


def write_search_manifest(manifest: Dict, output_dir: str | Path, run_timestamp: str) -> Path:
    path = Path(output_dir) / f"search_run_{run_timestamp}.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def serialize_query(query: SearchQuery, skipped_reason: str | None = None) -> Dict:
    data = {
        "id": query.id,
        "query": query.query,
        "max_results": query.max_results,
        "providers": list(query.providers),
        "enabled": query.enabled,
    }
    if skipped_reason:
        data["skipped_reason"] = skipped_reason
    return data


def print_dry_run(plan: SearchPlan, project: str | None = None) -> None:
    print("Dry run: no external provider requests will be made and no CSV files will be written.")
    if project:
        print(f"Project: {project}")
    if plan.queries_file:
        print(f"Queries file: {plan.queries_file}")

    skipped_queries = plan.skipped_queries or []
    if skipped_queries:
        print(f"Skipped disabled queries: {len(skipped_queries)}")

    for index, query in enumerate(plan.queries, 1):
        providers = ", ".join(query.providers)
        print(f"[{index}/{len(plan.queries)}] {query.id}: {query.query} (max_results={query.max_results}, providers={providers})")


def main():
    """Main function to handle command line arguments and execute search."""
    parser = argparse.ArgumentParser(description='Search academic paper providers')
    parser.add_argument('--keyword', default=None, help='Search keyword')
    parser.add_argument('--query-id', '--query_id', dest='query_id', default=None, help='Query id for --keyword searches')
    parser.add_argument('--semantic-scholar-api-key', dest='semantic_scholar_api_key', default=None, help='Optional Semantic Scholar API key; defaults to SEMANTIC_SCHOLAR_API_KEY')
    parser.add_argument('--contact-email', dest='contact_email', default=None, help='Optional contact email for polite OpenAlex/Crossref requests')
    parser.add_argument('--timeout', type=float, default=20, help='Provider request timeout in seconds')
    parser.add_argument(
        '--providers',
        default=None,
        help='Comma-separated provider override, e.g. semantic_scholar,openalex,crossref,arxiv',
    )
    parser.add_argument(
        '--max-results',
        '--max_results',
        dest='max_results',
        type=int,
        default=DEFAULT_MAX_RESULTS,
        help=f'Required result target for --keyword searches (default: {DEFAULT_MAX_RESULTS})',
    )
    parser.add_argument('--output_dir', default='.', help='Directory where the search CSV should be written')
    parser.add_argument('--project', default=None, help='Project name or path; writes search CSVs to the project raw directory')
    parser.add_argument(
        '--queries_file',
        '--queries-file',
        dest='queries_file',
        default=None,
        help='YAML file with a queries list; defaults to the project queries.yaml when --project is provided',
    )
    parser.add_argument('--dry-run', action='store_true', help='Print the resolved query plan without calling external providers')
    parser.add_argument(
        '--allow-partial',
        action='store_true',
        help='Write standard raw CSVs even when fewer than max_results are returned',
    )
    
    args = parser.parse_args()

    plan = resolve_search_plan(
        args.keyword,
        args.query_id,
        args.queries_file,
        args.project,
        args.max_results,
        parse_provider_override(args.providers) if args.providers else None,
    )

    if args.dry_run:
        print_dry_run(plan, args.project)
        return

    semantic_scholar_api_key = args.semantic_scholar_api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
    output_dir = raw_dir(args.project) if args.project else args.output_dir
    run_search_plan(
        plan,
        output_dir,
        project=args.project,
        allow_partial=args.allow_partial,
        semantic_scholar_api_key=semantic_scholar_api_key,
        contact_email=args.contact_email,
        timeout=args.timeout,
    )


def execute_query_search(
    query: SearchQuery,
    *,
    search_func: Callable[[str, int], list[Dict] | SearchExecution] | None = None,
    semantic_scholar_api_key: str = "",
    contact_email: str | None = None,
    timeout: float = 20,
) -> SearchExecution:
    if search_func is not None:
        result = search_func(query.query, query.max_results)
        if isinstance(result, SearchExecution):
            return result
        return SearchExecution(papers=list(result), provider_runs=[])

    return search_multi_provider_papers(
        query,
        context=ProviderContext(
            semantic_scholar_api_key=semantic_scholar_api_key,
            contact_email=contact_email,
            timeout=timeout,
        ),
    )


def resolve_search_plan(
    keyword: str | None,
    query_id: str | None,
    queries_file: str | None,
    project: str | None,
    default_max_results: int,
    providers_override: tuple[str, ...] | None = None,
) -> SearchPlan:
    if keyword and keyword.strip():
        if default_max_results <= 0:
            raise SystemExit(f"Error: --max-results must be greater than 0: {default_max_results}")

        resolved_query_id = query_id or "one-off-query"
        try:
            validate_query_id(resolved_query_id, "--query-id")
        except ValueError as exc:
            raise SystemExit(f"Error: {exc}") from exc

        return SearchPlan(
            queries=[
                SearchQuery(
                    id=resolved_query_id,
                    query=keyword.strip(),
                    max_results=default_max_results,
                    providers=providers_override or DEFAULT_SEARCH_PROVIDERS,
                )
            ],
            queries_file=None,
            skipped_queries=[],
        )

    query_file = Path(queries_file) if queries_file else None
    if query_file is None and project:
        query_file = queries_path(project)

    if query_file is None:
        raise SystemExit("Error: --keyword is required unless --project or --queries-file is provided.")

    queries = load_queries(query_file)
    active_queries = [query for query in queries if query.enabled]
    skipped_queries = [query for query in queries if not query.enabled]

    if not active_queries:
        raise SystemExit(f"Error: No enabled queries found in {query_file}.")

    if providers_override:
        active_queries = [replace(query, providers=providers_override) for query in active_queries]

    return SearchPlan(queries=active_queries, queries_file=query_file, skipped_queries=skipped_queries)


def resolve_queries(
    keyword: str | None,
    queries_file: str | None,
    project: str | None,
    default_max_results: int,
) -> list[SearchQuery]:
    """Backward-friendly helper returning only active queries."""
    return resolve_search_plan(keyword, None, queries_file, project, default_max_results).queries


def parse_provider_override(value: str) -> tuple[str, ...]:
    providers = tuple(normalize_provider_name(part) for part in value.split(",") if part.strip())
    if not providers:
        raise SystemExit("Error: --providers must include at least one provider.")
    unsupported = [provider for provider in providers if provider not in SUPPORTED_SEARCH_PROVIDERS]
    if unsupported:
        raise SystemExit(f"Error: Unsupported provider(s): {', '.join(unsupported)}")
    return providers


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def timestamp_for_filename() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    

if __name__ == "__main__":
    main()
