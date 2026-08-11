"""Search providers for Step 2 candidate discovery."""

from __future__ import annotations

import html
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .identifiers import (
    dedup_keys,
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_semantic_scholar_id,
    paper_identifier_fields,
)
from .queries import SearchQuery
from .structured_sources import (
    ARXIV_NS,
    abstract_from_inverted_index,
    arxiv_pdf_url,
    clean_metadata,
    first_text,
    format_crossref_author,
    join_authors,
    normalize_space,
    text_or_empty,
    user_agent,
    year_from_date,
    year_from_date_parts,
)


PROVIDER_PAGE_SIZE = 100
ARXIV_DELAY_SECONDS = 3.0
DEDUP_OVERFETCH_MIN_REMAINING = 20
DEDUP_OVERFETCH_MIN_EXTRA = 20
DEDUP_OVERFETCH_RATIO = 0.25


@dataclass
class ProviderContext:
    semantic_scholar_api_key: str = ""
    contact_email: str | None = None
    timeout: float = 20
    arxiv_delay_seconds: float = ARXIV_DELAY_SECONDS


@dataclass
class ProviderResult:
    papers: list[dict[str, object]] = field(default_factory=list)
    pages: list[dict[str, object]] = field(default_factory=list)
    error: str | None = None


@dataclass
class SearchExecution:
    papers: list[dict[str, object]]
    provider_runs: list[dict[str, object]]


ProviderSearcher = Callable[[str, int, ProviderContext], ProviderResult]


def search_multi_provider_papers(
    query: SearchQuery,
    *,
    context: ProviderContext | None = None,
    provider_searchers: Mapping[str, ProviderSearcher] | None = None,
) -> SearchExecution:
    """Search providers in configured order until max_results unique papers are collected."""
    context = context or ProviderContext()
    searchers = dict(default_provider_searchers())
    if provider_searchers:
        searchers.update(provider_searchers)

    papers: list[dict[str, object]] = []
    seen_keys: set[str] = set()
    provider_runs: list[dict[str, object]] = []

    for provider in query.providers:
        if len(papers) >= query.max_results:
            break

        searcher = searchers.get(provider)
        if searcher is None:
            provider_runs.append(
                {
                    "provider": provider,
                    "requested": 0,
                    "returned": 0,
                    "accepted": 0,
                    "pages": [],
                    "error": f"Unsupported provider: {provider}",
                }
            )
            continue

        remaining = query.max_results - len(papers)
        requested = provider_request_limit(remaining)
        result = searcher(query.query, requested, context)
        accepted = 0

        for provider_rank, paper in enumerate(result.papers, 1):
            row = normalize_provider_paper(provider, provider_rank, paper)
            paper_keys = all_dedup_keys(row) or [f"{provider}:{row.get('provider_id') or provider_rank}"]
            if any(key in seen_keys for key in paper_keys):
                continue
            seen_keys.update(paper_keys)
            papers.append(row)
            accepted += 1
            if len(papers) >= query.max_results:
                break

        provider_runs.append(
            {
                "provider": provider,
                "requested": requested,
                "returned": len(result.papers),
                "accepted": accepted,
                "pages": result.pages,
                "error": result.error,
            }
        )

    for position, paper in enumerate(papers, 1):
        paper["position"] = position

    return SearchExecution(papers=papers, provider_runs=provider_runs)


def default_provider_searchers() -> dict[str, ProviderSearcher]:
    return {
        "semantic_scholar": search_semantic_scholar,
        "openalex": search_openalex,
        "crossref": search_crossref,
        "arxiv": search_arxiv,
    }


def provider_request_limit(remaining: int) -> int:
    """Fetch a small buffer so provider duplicates do not under-fill the target."""
    if remaining < DEDUP_OVERFETCH_MIN_REMAINING:
        return remaining
    extra = max(DEDUP_OVERFETCH_MIN_EXTRA, int(remaining * DEDUP_OVERFETCH_RATIO))
    return remaining + extra


def normalize_provider_paper(provider: str, provider_rank: int, paper: Mapping[str, object]) -> dict[str, object]:
    row = {
        "provider": provider,
        "provider_rank": provider_rank,
        "provider_id": paper.get("provider_id", ""),
        "semantic_scholar_id": paper.get("semantic_scholar_id", ""),
        "openalex_id": paper.get("openalex_id", ""),
        "doi": paper.get("doi", ""),
        "arxiv_id": paper.get("arxiv_id", ""),
        "year": paper.get("year", ""),
        "authors": paper.get("authors", ""),
        "pdf_url": paper.get("pdf_url", ""),
        "position": paper.get("position", provider_rank),
        "title": paper.get("title", "N/A"),
        "link": paper.get("link", "N/A"),
        "publisher": paper.get("publisher", "N/A"),
        "snippet": paper.get("snippet", ""),
        "cited_by_count": paper.get("cited_by_count", ""),
        "cited_by_link": paper.get("cited_by_link", ""),
        "result_source": paper.get("result_source", provider),
    }
    row.update(paper_identifier_fields(row))
    return row


def all_dedup_keys(paper: Mapping[str, object]) -> list[str]:
    return [f"{basis}:{value}" for basis, value in dedup_keys(paper)]


def search_semantic_scholar(keyword: str, max_results: int, context: ProviderContext) -> ProviderResult:
    papers: list[dict[str, object]] = []
    pages: list[dict[str, object]] = []
    offset = 0
    fields = ",".join(
        [
            "paperId",
            "title",
            "abstract",
            "url",
            "year",
            "authors",
            "citationCount",
            "externalIds",
            "venue",
            "publicationVenue",
            "openAccessPdf",
        ]
    )

    while len(papers) < max_results:
        limit = min(PROVIDER_PAGE_SIZE, max_results - len(papers))
        params = {
            "query": keyword,
            "limit": str(limit),
            "offset": str(offset),
            "fields": fields,
        }
        headers = {}
        if context.semantic_scholar_api_key:
            headers["x-api-key"] = context.semantic_scholar_api_key

        data, error = http_get_json("https://api.semanticscholar.org/graph/v1/paper/search", params=params, headers=headers, context=context)
        items = data.get("data") if isinstance(data, dict) else []
        if not isinstance(items, list):
            items = []

        pages.append({"offset": offset, "limit": limit, "count": len(items), "error": error})
        papers.extend(parse_semantic_scholar_paper(item) for item in items if isinstance(item, dict))
        if error or len(items) < limit:
            return ProviderResult(papers=papers, pages=pages, error=error)
        offset += limit

    return ProviderResult(papers=papers, pages=pages)


def parse_semantic_scholar_paper(item: Mapping[str, Any]) -> dict[str, object]:
    external_ids = item.get("externalIds") if isinstance(item.get("externalIds"), dict) else {}
    publication_venue = item.get("publicationVenue") if isinstance(item.get("publicationVenue"), dict) else {}
    open_access_pdf = item.get("openAccessPdf") if isinstance(item.get("openAccessPdf"), dict) else {}
    paper_id = normalize_semantic_scholar_id(str(item.get("paperId", "") or ""))
    doi = normalize_doi(str(external_ids.get("DOI", "") or ""))
    arxiv_id = normalize_arxiv_id(str(external_ids.get("ArXiv", "") or ""))

    return clean_provider_paper(
        {
            "provider_id": paper_id,
            "semantic_scholar_id": paper_id,
            "doi": doi,
            "arxiv_id": arxiv_id,
            "year": item.get("year", ""),
            "authors": join_authors(author.get("name", "") for author in item.get("authors", []) if isinstance(author, dict)),
            "pdf_url": open_access_pdf.get("url", ""),
            "title": item.get("title", ""),
            "link": item.get("url", "") or doi_url(doi) or arxiv_abs_url(arxiv_id),
            "publisher": item.get("venue", "") or publication_venue.get("name", ""),
            "snippet": item.get("abstract", ""),
            "cited_by_count": item.get("citationCount", ""),
            "cited_by_link": semantic_scholar_url(paper_id),
            "result_source": "semantic_scholar",
        }
    )


def search_openalex(keyword: str, max_results: int, context: ProviderContext) -> ProviderResult:
    papers: list[dict[str, object]] = []
    pages: list[dict[str, object]] = []
    cursor = "*"

    while len(papers) < max_results:
        per_page = min(PROVIDER_PAGE_SIZE, max_results - len(papers))
        params = {
            "search": keyword,
            "per-page": str(per_page),
            "cursor": cursor,
        }
        if context.contact_email:
            params["mailto"] = context.contact_email

        data, error = http_get_json("https://api.openalex.org/works", params=params, context=context)
        items = data.get("results") if isinstance(data, dict) else []
        if not isinstance(items, list):
            items = []
        meta = data.get("meta") if isinstance(data, dict) else {}
        next_cursor = meta.get("next_cursor") if isinstance(meta, dict) else None

        pages.append({"cursor": cursor, "per_page": per_page, "count": len(items), "error": error})
        papers.extend(parse_openalex_search_work(item) for item in items if isinstance(item, dict))
        if error or len(items) < per_page or not next_cursor:
            return ProviderResult(papers=papers, pages=pages, error=error)
        cursor = str(next_cursor)

    return ProviderResult(papers=papers, pages=pages)


def parse_openalex_search_work(work: Mapping[str, Any]) -> dict[str, object]:
    primary_location = work.get("primary_location") if isinstance(work.get("primary_location"), dict) else {}
    source = primary_location.get("source") if isinstance(primary_location.get("source"), dict) else {}
    open_access = work.get("open_access") if isinstance(work.get("open_access"), dict) else {}
    doi = normalize_doi(str(work.get("doi", "") or ""))
    openalex_id = normalize_openalex_id(str(work.get("id", "") or ""))

    return clean_provider_paper(
        {
            "provider_id": openalex_id,
            "openalex_id": openalex_id,
            "doi": doi,
            "year": work.get("publication_year", ""),
            "authors": join_authors(openalex_author_names(work.get("authorships"))),
            "pdf_url": primary_location.get("pdf_url", "") or open_access.get("oa_url", ""),
            "title": work.get("display_name", ""),
            "link": doi_url(doi) or str(work.get("id", "") or ""),
            "publisher": source.get("display_name", ""),
            "snippet": abstract_from_inverted_index(work.get("abstract_inverted_index")),
            "cited_by_count": work.get("cited_by_count", ""),
            "cited_by_link": str(work.get("id", "") or ""),
            "result_source": "openalex",
        }
    )


def search_crossref(keyword: str, max_results: int, context: ProviderContext) -> ProviderResult:
    papers: list[dict[str, object]] = []
    pages: list[dict[str, object]] = []
    cursor = "*"

    while len(papers) < max_results:
        rows = min(PROVIDER_PAGE_SIZE, max_results - len(papers))
        params = {
            "query.bibliographic": keyword,
            "rows": str(rows),
            "cursor": cursor,
        }
        data, error = http_get_json("https://api.crossref.org/works", params=params, context=context)
        message = data.get("message") if isinstance(data, dict) else {}
        items = message.get("items") if isinstance(message, dict) else []
        if not isinstance(items, list):
            items = []
        next_cursor = message.get("next-cursor") if isinstance(message, dict) else None

        pages.append({"cursor": cursor, "rows": rows, "count": len(items), "error": error})
        papers.extend(parse_crossref_search_work(item) for item in items if isinstance(item, dict))
        if error or len(items) < rows or not next_cursor or next_cursor == cursor:
            return ProviderResult(papers=papers, pages=pages, error=error)
        cursor = str(next_cursor)

    return ProviderResult(papers=papers, pages=pages)


def parse_crossref_search_work(work: Mapping[str, Any]) -> dict[str, object]:
    doi = normalize_doi(str(work.get("DOI", "") or ""))
    link_items = work.get("link") if isinstance(work.get("link"), list) else []
    pdf_url = next(
        (
            str(item.get("URL"))
            for item in link_items
            if isinstance(item, dict) and "pdf" in str(item.get("content-type", "")).lower()
        ),
        "",
    )

    return clean_provider_paper(
        {
            "provider_id": doi,
            "doi": doi,
            "year": year_from_date_parts(work.get("published-print") or work.get("published-online") or work.get("issued")),
            "authors": join_authors(format_crossref_author(author) for author in work.get("author", []) if isinstance(author, dict)),
            "pdf_url": pdf_url,
            "title": first_text(work.get("title")),
            "link": str(work.get("URL", "") or "") or doi_url(doi),
            "publisher": first_text(work.get("container-title")) or str(work.get("publisher", "") or ""),
            "snippet": strip_crossref_abstract(str(work.get("abstract", "") or "")),
            "cited_by_count": work.get("is-referenced-by-count", ""),
            "cited_by_link": doi_url(doi),
            "result_source": "crossref",
        }
    )


def search_arxiv(keyword: str, max_results: int, context: ProviderContext) -> ProviderResult:
    papers: list[dict[str, object]] = []
    pages: list[dict[str, object]] = []
    start = 0

    while len(papers) < max_results:
        max_page_results = min(PROVIDER_PAGE_SIZE, max_results - len(papers))
        params = {
            "search_query": arxiv_search_query(keyword),
            "start": str(start),
            "max_results": str(max_page_results),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        text, error = http_get_text("https://export.arxiv.org/api/query", params=params, context=context)
        page_papers = parse_arxiv_search_response(text) if text else []
        pages.append({"start": start, "max_results": max_page_results, "count": len(page_papers), "error": error})
        papers.extend(page_papers)
        if error or len(page_papers) < max_page_results:
            return ProviderResult(papers=papers, pages=pages, error=error)
        start += max_page_results
        if len(papers) < max_results and context.arxiv_delay_seconds > 0:
            time.sleep(context.arxiv_delay_seconds)

    return ProviderResult(papers=papers, pages=pages)


def parse_arxiv_search_response(text: str) -> list[dict[str, object]]:
    root = ET.fromstring(text)
    papers = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        entry_id = text_or_empty(entry.find("atom:id", ARXIV_NS))
        arxiv_id = normalize_arxiv_id(entry_id.rsplit("/", 1)[-1])
        pdf_url = ""
        for link in entry.findall("atom:link", ARXIV_NS):
            if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                pdf_url = link.attrib.get("href", "")
                break

        papers.append(
            clean_provider_paper(
                {
                    "provider_id": arxiv_id,
                    "arxiv_id": arxiv_id,
                    "doi": normalize_doi(text_or_empty(entry.find("arxiv:doi", ARXIV_NS))),
                    "year": year_from_date(text_or_empty(entry.find("atom:published", ARXIV_NS))),
                    "authors": join_authors(
                        text_or_empty(author.find("atom:name", ARXIV_NS))
                        for author in entry.findall("atom:author", ARXIV_NS)
                    ),
                    "pdf_url": pdf_url or arxiv_pdf_url(arxiv_id),
                    "title": normalize_space(text_or_empty(entry.find("atom:title", ARXIV_NS))),
                    "link": entry_id,
                    "publisher": "arXiv",
                    "snippet": normalize_space(text_or_empty(entry.find("atom:summary", ARXIV_NS))),
                    "cited_by_count": "",
                    "cited_by_link": "",
                    "result_source": "arxiv",
                }
            )
        )
    return papers


def http_get_json(
    url: str,
    *,
    params: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    context: ProviderContext,
) -> tuple[dict[str, Any], str | None]:
    text, error = http_get_text(url, params=params, headers=headers, context=context)
    if error:
        return {}, error
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return {}, str(exc)


def http_get_text(
    url: str,
    *,
    params: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    context: ProviderContext,
) -> tuple[str, str | None]:
    if params:
        separator = "&" if urllib.parse.urlsplit(url).query else "?"
        url = url + separator + urllib.parse.urlencode(params)

    request_headers = {"User-Agent": user_agent(context.contact_email)}
    if headers:
        request_headers.update(headers)

    request = urllib.request.Request(url, headers=request_headers)
    try:
        with urllib.request.urlopen(request, timeout=context.timeout) as response:
            return response.read().decode("utf-8", errors="replace"), None
    except urllib.error.HTTPError as exc:
        return "", f"HTTP {exc.code}: {exc.reason}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return "", str(exc)


def clean_provider_paper(paper: Mapping[str, object]) -> dict[str, object]:
    cleaned = clean_metadata(paper)
    cleaned.update(paper_identifier_fields(cleaned))
    return cleaned


def openalex_author_names(authorships: Any) -> list[str]:
    if not isinstance(authorships, list):
        return []
    names = []
    for authorship in authorships:
        if not isinstance(authorship, dict):
            continue
        author = authorship.get("author")
        if isinstance(author, dict):
            names.append(str(author.get("display_name", "") or ""))
    return names


def arxiv_search_query(keyword: str) -> str:
    cleaned = " ".join(keyword.split())
    if not cleaned:
        return "all:*"
    if any(token in cleaned.upper().split() for token in ("AND", "OR", "NOT")) or ":" in cleaned:
        return cleaned
    return " AND ".join(f'all:{token}' for token in cleaned.split())


def doi_url(doi: str) -> str:
    return f"https://doi.org/{doi}" if doi else ""


def arxiv_abs_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else ""


def semantic_scholar_url(paper_id: str) -> str:
    return f"https://www.semanticscholar.org/paper/{paper_id}" if paper_id else ""


def strip_crossref_abstract(value: str) -> str:
    return normalize_space(html.unescape(value.replace("<jats:p>", " ").replace("</jats:p>", " "))) if value else ""
