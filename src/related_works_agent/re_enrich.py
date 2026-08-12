#!/usr/bin/env python3
"""
Re-enrichment Tool for Academic Papers.

This command re-processes incomplete rows from an existing enriched CSV file. It
uses the same structured-source-first enrichment as enrich_papers.py and keeps
LLM fallback disabled unless explicitly requested.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .cache import PaperCache
from .enrich_papers import (
    PaperEnricher,
    append_metadata_source,
    build_enriched_fieldnames,
    count_metadata_sources,
    count_values,
    finalize_enriched_record,
)
from .project import cache_path, enriched_path, load_project_config
from .records import is_missing
from .structured_sources import ENRICHED_METADATA_FIELDS


RE_ENRICH_STATUSES = {"partial", "failed"}
REFRESHABLE_FIELDS = [
    "abstract",
    "pdf_url",
    "authors",
    "year",
    "metadata_source",
    "enrichment_status",
]


@dataclass(frozen=True)
class ReEnrichmentCandidate:
    index: int
    paper: dict[str, str]
    reasons: tuple[str, ...]


async def main():
    """Main function to handle command line arguments and execute re-enrichment."""
    parser = argparse.ArgumentParser(description="Re-enrich incomplete paper metadata")
    parser.add_argument("--input", default="related_works_enriched.csv", help="Input CSV file path")
    parser.add_argument("--llm_provider_model", default=None, help='LLM provider and model combined (e.g., "deepseek/deepseek-chat"); defaults to the project.yaml llm config')
    parser.add_argument("--llm_api_key", default=None, help="API key for the LLM provider; defaults to the env var named by project.yaml llm.api_key_env")
    parser.add_argument("--llm_base_url", default=None, help="Custom base URL for the LLM API; defaults to the project.yaml llm.base_url")
    parser.add_argument("--project", default=None, help="Project name or path; re-enriches the project enriched CSV")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of incomplete papers to re-process (0 for all)")
    parser.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true", help="Print the re-enrichment plan without calling external sources or writing files")
    parser.add_argument("--no_structured_sources", action="store_true", help="Disable arXiv, Crossref, OpenAlex, and Semantic Scholar metadata lookup")
    parser.add_argument("--use-llm", "--use_llm", dest="use_llm", action="store_true", help="Enable LLM web extraction fallback")
    parser.add_argument("--no_llm", action="store_true", help="Disable LLM web extraction fallback")
    parser.add_argument("--contact_email", default=None, help="Optional email for polite structured API requests; also used for Unpaywall open-access lookup")
    parser.add_argument("--semantic-scholar-api-key", dest="semantic_scholar_api_key", default=None, help="Optional Semantic Scholar API key; defaults to SEMANTIC_SCHOLAR_API_KEY")
    parser.add_argument("--structured_timeout", type=float, default=20, help="Timeout in seconds for structured source requests")
    parser.add_argument("--llm-max-urls", "--llm_max_urls", dest="llm_max_urls", type=int, default=3, help="Maximum URL candidates to try with LLM web extraction")
    parser.add_argument("--llm-crawl-timeout", "--llm_crawl_timeout", dest="llm_crawl_timeout", type=float, default=30, help="crawl4ai page timeout in seconds for LLM web extraction")
    parser.add_argument("--cache_db", "--cache-db", dest="cache_db", default=None, help="SQLite cache path; defaults to the project metadata_cache.sqlite when --project is provided")
    parser.add_argument("--no_cache", "--no-cache", dest="no_cache", action="store_true", help="Disable SQLite metadata cache")
    parser.add_argument("--refresh_cache", "--refresh-cache", dest="refresh_cache", action="store_true", help="Ignore cached metadata and refresh existing enrichment fields from external sources")
    parser.add_argument("--manifest-output", "--manifest_output", dest="manifest_output", default=None, help="Optional re-enrichment manifest JSON path")

    args = parser.parse_args()

    input_file = enriched_path(args.project) if args.project else Path(args.input)
    cache_db = resolve_cache_db(args.project, args.cache_db, args.no_cache)

    if not input_file.exists():
        print(f"Error: Input file '{input_file}' does not exist.")
        return

    llm_provider_model, llm_api_key, llm_base_url = resolve_llm_web_config(
        project=args.project,
        provider_model=args.llm_provider_model,
        api_key=args.llm_api_key,
        base_url=args.llm_base_url,
    )

    use_llm = args.use_llm and not args.no_llm
    if use_llm and not llm_api_key:
        print("No LLM API key provided; LLM fallback is disabled.")
        use_llm = False
    if use_llm:
        print(f"LLM web extraction enabled: provider_model={llm_provider_model}, base_url={llm_base_url or 'default'}")
    if cache_db is not None and not args.dry_run:
        print(f"Using metadata cache: {cache_db}")

    enricher = PaperEnricher(
        llm_provider_model=llm_provider_model,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        use_structured_sources=not args.no_structured_sources,
        use_llm=use_llm,
        contact_email=args.contact_email,
        semantic_scholar_api_key=args.semantic_scholar_api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY", ""),
        structured_timeout=args.structured_timeout,
        llm_max_urls=args.llm_max_urls,
        llm_crawl_timeout=args.llm_crawl_timeout,
        cache=PaperCache(cache_db) if cache_db is not None and not args.dry_run else None,
        refresh_cache=args.refresh_cache,
    )

    try:
        manifest_path = await run_re_enrichment(
            input_file,
            enricher,
            project=args.project,
            limit=args.limit,
            dry_run=args.dry_run,
            refresh_existing=args.refresh_cache,
            manifest_output=args.manifest_output,
        )
        if manifest_path is not None:
            print(f"Re-enrichment manifest exported to: {manifest_path}")
    except Exception as exc:
        print(f"Error during re-enrichment: {exc}")
    finally:
        await enricher.close()


async def run_re_enrichment(
    input_file: str | Path,
    enricher: PaperEnricher,
    *,
    project: str | None = None,
    limit: int = 0,
    dry_run: bool = False,
    refresh_existing: bool = False,
    manifest_output: str | Path | None = None,
    run_timestamp: str | None = None,
) -> Path | None:
    input_path = Path(input_file)
    run_timestamp = run_timestamp or timestamp_for_filename()
    started_at = utc_now()

    print(f"Reading papers from {input_path}...")
    papers, input_fieldnames = read_enriched_csv(input_path)
    total_rows = len(papers)
    papers = normalize_enriched_rows(papers)
    before_summary = re_enrichment_summary(papers)

    candidates = select_re_enrichment_candidates(papers)
    selected_count = len(candidates)
    limited_candidates = candidates[:limit] if limit > 0 else candidates
    skipped_by_limit = max(0, selected_count - len(limited_candidates))

    print(f"Total rows: {total_rows}")
    print(f"Incomplete rows selected for re-enrichment: {selected_count}")
    if limit > 0:
        print(f"Processing limit: {limit}; rows skipped by limit: {skipped_by_limit}")

    plan_summary = {
        "project": project,
        "input_csv": str(input_path),
        "started_at": started_at,
        "finished_at": utc_now() if dry_run else None,
        "dry_run": dry_run,
        "limit": limit,
        "total_rows": total_rows,
        "selected_rows": selected_count,
        "processed_rows": 0,
        "updated_rows": 0,
        "changed_rows": 0,
        "skipped_by_limit": skipped_by_limit,
        "structured_sources_enabled": enricher.use_structured_sources,
        "llm_enabled": enricher.use_llm,
        "cache_enabled": enricher.cache is not None,
        "cache_hits": enricher.cache_hits,
        "cache_writes": enricher.cache_writes,
        "refresh_existing": refresh_existing,
        "before": before_summary,
        "after": before_summary if dry_run else None,
        "selection_reason_counts": count_selection_reasons(candidates),
        "selected_rows_preview": selected_rows_preview(candidates),
    }

    if dry_run:
        print_dry_run(plan_summary)
        return None

    processed_papers: list[dict[str, str]] = []
    changed_rows = 0
    updated_rows = 0
    changed_fields_by_row: list[dict[str, object]] = []

    if limited_candidates:
        print("Starting re-enrichment process...")
        papers_to_enrich = [
            prepare_re_enrichment_input(candidate.paper, refresh_existing=refresh_existing)
            for candidate in limited_candidates
        ]
        processed_papers = await enricher.process_papers(papers_to_enrich)

        for candidate, enriched_paper in zip(limited_candidates, processed_papers):
            original = papers[candidate.index]
            updated = merge_re_enriched_record(original, enriched_paper, overwrite=refresh_existing)
            changed_fields = changed_enriched_fields(original, updated)
            papers[candidate.index] = updated
            updated_rows += 1
            if changed_fields:
                changed_rows += 1
                changed_fields_by_row.append(
                    {
                        "row_index": candidate.index,
                        "title": updated.get("title", ""),
                        "changed_fields": changed_fields,
                    }
                )

    write_re_enriched_csv(input_path, papers, input_fieldnames)
    after_summary = re_enrichment_summary(papers)

    manifest = {
        **plan_summary,
        "finished_at": utc_now(),
        "processed_rows": len(processed_papers),
        "updated_rows": updated_rows,
        "changed_rows": changed_rows,
        "cache_hits": enricher.cache_hits,
        "cache_writes": enricher.cache_writes,
        "after": after_summary,
        "processed_status_counts": count_values(paper.get("enrichment_status") for paper in processed_papers),
        "processed_metadata_source_counts": count_metadata_sources(processed_papers),
        "changed_fields_preview": changed_fields_by_row[:20],
    }
    manifest_path = write_re_enrich_manifest(manifest, input_path, manifest_output, run_timestamp)

    print_re_enrichment_summary(manifest)
    print(f"Re-enriched data saved to {input_path}")
    return manifest_path


def read_enriched_csv(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return [dict(row) for row in reader], list(reader.fieldnames or [])


def write_re_enriched_csv(path: str | Path, papers: list[dict[str, str]], input_fieldnames: list[str]) -> None:
    output_path = Path(path)
    fieldnames = build_enriched_fieldnames(papers, input_fieldnames)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(papers)


def normalize_enriched_rows(papers: list[dict[str, str]]) -> list[dict[str, str]]:
    return [finalize_enriched_record(paper) for paper in papers]


def select_re_enrichment_candidates(papers: list[dict[str, str]]) -> list[ReEnrichmentCandidate]:
    candidates = []
    for index, paper in enumerate(papers):
        reasons = re_enrichment_reasons(paper)
        if reasons:
            candidates.append(ReEnrichmentCandidate(index=index, paper=paper, reasons=tuple(reasons)))
    return candidates


def re_enrichment_reasons(paper: dict[str, str]) -> list[str]:
    reasons = []
    status = str(paper.get("enrichment_status", "") or "").strip().lower()
    if status in RE_ENRICH_STATUSES:
        reasons.append(f"status_{status}")
    if is_missing(paper.get("abstract")):
        reasons.append("missing_abstract")
    if is_missing(paper.get("pdf_url")):
        reasons.append("missing_pdf_url")
    return list(dict.fromkeys(reasons))


def prepare_re_enrichment_input(paper: dict[str, str], *, refresh_existing: bool) -> dict[str, str]:
    prepared = dict(paper)
    if refresh_existing:
        for field in REFRESHABLE_FIELDS:
            prepared[field] = ""
    return prepared


def merge_re_enriched_record(
    original: dict[str, str],
    enriched: dict[str, str],
    *,
    overwrite: bool = False,
) -> dict[str, str]:
    updated = dict(original)
    for field in ENRICHED_METADATA_FIELDS:
        if field == "enrichment_status":
            continue
        value = enriched.get(field)
        if is_missing(value):
            continue
        if field == "metadata_source":
            updated[field] = str(value) if overwrite else append_metadata_source(updated.get(field), value)
        elif overwrite or is_missing(updated.get(field)):
            updated[field] = value
    return finalize_enriched_record(updated)


def changed_enriched_fields(before: dict[str, str], after: dict[str, str]) -> list[str]:
    changed = []
    for field in ENRICHED_METADATA_FIELDS:
        before_value = "" if is_missing(before.get(field)) else str(before.get(field))
        after_value = "" if is_missing(after.get(field)) else str(after.get(field))
        if before_value != after_value:
            changed.append(field)
    return changed


def count_selection_reasons(candidates: list[ReEnrichmentCandidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for candidate in candidates:
        for reason in candidate.reasons:
            counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


def selected_rows_preview(candidates: list[ReEnrichmentCandidate], *, limit: int = 20) -> list[dict[str, object]]:
    return [
        {
            "row_index": candidate.index,
            "title": candidate.paper.get("title", ""),
            "enrichment_status": candidate.paper.get("enrichment_status", ""),
            "reasons": list(candidate.reasons),
        }
        for candidate in candidates[:limit]
    ]


def re_enrichment_summary(papers: list[dict[str, str]]) -> dict[str, object]:
    return {
        "abstracts_found": sum(1 for paper in papers if not is_missing(paper.get("abstract"))),
        "pdf_urls_found": sum(1 for paper in papers if not is_missing(paper.get("pdf_url"))),
        "dois_found": sum(1 for paper in papers if not is_missing(paper.get("doi"))),
        "years_found": sum(1 for paper in papers if not is_missing(paper.get("year"))),
        "status_counts": count_values(paper.get("enrichment_status") for paper in papers),
        "metadata_source_counts": count_metadata_sources(papers),
    }


def write_re_enrich_manifest(
    manifest: dict[str, object],
    input_file: str | Path,
    manifest_output: str | Path | None,
    run_timestamp: str,
) -> Path:
    input_path = Path(input_file)
    manifest_path = Path(manifest_output) if manifest_output else input_path.parent / f"re_enrich_run_{run_timestamp}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def print_dry_run(plan: dict[str, object]) -> None:
    print("Dry run: no external source requests will be made and no files will be written.")
    print(f"Selected rows: {plan['selected_rows']}")
    print(f"Selection reason counts: {plan['selection_reason_counts']}")
    if plan["selected_rows_preview"]:
        print("Selected rows preview:")
        for row in plan["selected_rows_preview"]:
            print(f"  [{row['row_index']}] {row['title']} ({', '.join(row['reasons'])})")


def print_re_enrichment_summary(manifest: dict[str, object]) -> None:
    before = manifest["before"]
    after = manifest["after"]
    print("\nRe-enrichment Summary:")
    print(f"Total rows: {manifest['total_rows']}")
    print(f"Rows selected: {manifest['selected_rows']}")
    print(f"Rows processed: {manifest['processed_rows']}")
    print(f"Rows changed: {manifest['changed_rows']}")
    print(f"Rows skipped by limit: {manifest['skipped_by_limit']}")
    print(f"Status before: {before['status_counts']}")
    print(f"Status after: {after['status_counts']}")
    print(f"Abstracts found before/after: {before['abstracts_found']} -> {after['abstracts_found']}")
    print(f"PDF URLs found before/after: {before['pdf_urls_found']} -> {after['pdf_urls_found']}")
    print(f"Cache hits: {manifest['cache_hits']}")
    print(f"Cache writes: {manifest['cache_writes']}")


DEFAULT_LLM_PROVIDER_MODEL = "deepseek/deepseek-chat"


def resolve_llm_web_config(
    *,
    project: str | None,
    provider_model: str | None,
    api_key: str | None,
    base_url: str | None,
    environ: dict[str, str] | None = None,
) -> tuple[str, str | None, str | None]:
    """Resolve crawl4ai LLM web-extraction config.

    Precedence for each field: CLI argument > project.yaml llm config > built-in
    default. The API key itself is never stored in project.yaml; only the name of
    the environment variable (``api_key_env``) is, so the key is read from the
    environment. ``--llm_api_key`` still overrides everything when provided.
    """
    env = os.environ if environ is None else environ
    project_llm = _project_llm_config(project)

    resolved_provider_model = provider_model or _project_provider_model(project_llm) or DEFAULT_LLM_PROVIDER_MODEL
    resolved_base_url = base_url or _clean_str(project_llm.get("base_url")) or None

    resolved_api_key = api_key
    if not resolved_api_key:
        api_key_env = _clean_str(project_llm.get("api_key_env"))
        if api_key_env:
            resolved_api_key = env.get(api_key_env) or None

    return resolved_provider_model, resolved_api_key, resolved_base_url


def _project_llm_config(project: str | None) -> dict[str, object]:
    config = load_project_config(project)
    llm_config = config.get("llm") if isinstance(config, dict) else None
    return llm_config if isinstance(llm_config, dict) else {}


def _project_provider_model(project_llm: dict[str, object]) -> str | None:
    """Map a project.yaml llm block to a crawl4ai/litellm ``provider/model`` string.

    project.yaml stores an OpenAI-compatible ``provider`` label (used by ``rw
    rank``) plus a ``model``. crawl4ai/litellm expects a ``<provider>/<model>``
    identifier, and OpenAI-compatible custom endpoints are addressed via the
    ``openai/`` prefix combined with an explicit ``base_url``.
    """
    model = _clean_str(project_llm.get("model"))
    if not model:
        return None
    if "/" in model:
        return model
    provider = _clean_str(project_llm.get("provider")).lower()
    prefix = "openai" if provider in ("", "openai-compatible", "openai") else provider
    return f"{prefix}/{model}"


def _clean_str(value: object) -> str:
    if is_missing(value):
        return ""
    return str(value).strip()


def resolve_cache_db(project: str | None, cache_db: str | None, no_cache: bool) -> Path | None:
    if no_cache:
        return None
    if cache_db:
        return Path(cache_db)
    if project:
        return cache_path(project)
    return None


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def timestamp_for_filename() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


if __name__ == "__main__":
    asyncio.run(main())
