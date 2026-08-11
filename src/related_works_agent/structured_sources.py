"""Structured academic metadata sources used before LLM-based enrichment."""

from __future__ import annotations

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from typing import Any

from .identifiers import (
    extract_arxiv_id,
    extract_doi,
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_semantic_scholar_id,
    paper_identifier_fields,
)
from .records import fill_missing, is_missing


ENRICHED_METADATA_FIELDS = [
    "abstract",
    "pdf_url",
    "doi",
    "arxiv_id",
    "semantic_scholar_id",
    "openalex_id",
    "authors",
    "year",
    "metadata_source",
    "enrichment_status",
]
SEMANTIC_SCHOLAR_FIELDS = ",".join(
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
ARXIV_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


def fetch_structured_metadata(
    paper: Mapping[str, object],
    *,
    contact_email: str | None = None,
    semantic_scholar_api_key: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    """Fetch metadata from arXiv, Crossref, OpenAlex, and Semantic Scholar."""
    base = dict(paper)
    base.update(paper_identifier_fields(base))

    merged: dict[str, str] = {}
    sources: list[str] = []

    arxiv_id = str(base.get("arxiv_id", "") or "")
    if arxiv_id:
        metadata = safe_fetch(fetch_arxiv_metadata, arxiv_id, timeout=timeout)
        if metadata:
            merged = merge_metadata(merged, metadata)
            sources.append("arxiv")

    doi = str(base.get("doi", "") or merged.get("doi", "") or "")
    if doi:
        metadata = safe_fetch(fetch_crossref_metadata, doi, contact_email=contact_email, timeout=timeout)
        if metadata:
            merged = merge_metadata(merged, metadata)
            sources.append("crossref")
    elif not is_missing(base.get("title")):
        metadata = safe_fetch(fetch_crossref_by_title, str(base.get("title")), contact_email=contact_email, timeout=timeout)
        if metadata:
            merged = merge_metadata(merged, metadata)
            sources.append("crossref")

    if should_try_openalex(base, merged):
        metadata = safe_fetch(fetch_openalex_metadata, base, merged, contact_email=contact_email, timeout=timeout)
        if metadata:
            merged = merge_metadata(merged, metadata)
            sources.append("openalex")

    if should_try_semantic_scholar(base, merged):
        metadata = safe_fetch(
            fetch_semantic_scholar_metadata,
            base,
            merged,
            api_key=semantic_scholar_api_key,
            timeout=timeout,
        )
        if metadata:
            merged = merge_metadata(merged, metadata)
            sources.append("semantic_scholar")

    if sources:
        merged["metadata_source"] = ";".join(sources)

    return merged


def safe_fetch(fetcher: Any, *args: Any, **kwargs: Any) -> dict[str, str]:
    try:
        return fetcher(*args, **kwargs)
    except Exception:
        return {}


def merge_metadata(existing: Mapping[str, object], updates: Mapping[str, object]) -> dict[str, str]:
    merged = fill_missing(dict(existing), dict(updates))
    merged.update(paper_identifier_fields(merged))
    return {key: str(value) for key, value in merged.items() if not is_missing(value)}


def should_try_openalex(base: Mapping[str, object], merged: Mapping[str, object]) -> bool:
    return any(
        is_missing(merged.get(field)) and is_missing(base.get(field))
        for field in ("abstract", "doi", "authors", "year", "pdf_url")
    )


def should_try_semantic_scholar(base: Mapping[str, object], merged: Mapping[str, object]) -> bool:
    return any(
        is_missing(merged.get(field)) and is_missing(base.get(field))
        for field in ("abstract", "doi", "authors", "year", "pdf_url")
    )


def fetch_arxiv_metadata(arxiv_id: str, *, timeout: float = 20) -> dict[str, str]:
    arxiv_id = normalize_arxiv_id(arxiv_id)
    if not arxiv_id:
        return {}

    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": arxiv_id})
    text = http_get_text(url, timeout=timeout)
    if not text:
        return {}

    return parse_arxiv_response(text, arxiv_id)


def parse_arxiv_response(text: str, arxiv_id: str = "") -> dict[str, str]:
    root = ET.fromstring(text)
    entry = root.find("atom:entry", ARXIV_NS)
    if entry is None:
        return {}

    entry_id = text_or_empty(entry.find("atom:id", ARXIV_NS))
    parsed_arxiv_id = extract_arxiv_id(entry_id) or normalize_arxiv_id(arxiv_id)
    published = text_or_empty(entry.find("atom:published", ARXIV_NS))
    doi = text_or_empty(entry.find("arxiv:doi", ARXIV_NS))

    return clean_metadata(
        {
            "title": normalize_space(text_or_empty(entry.find("atom:title", ARXIV_NS))),
            "abstract": normalize_space(text_or_empty(entry.find("atom:summary", ARXIV_NS))),
            "pdf_url": arxiv_pdf_url(parsed_arxiv_id),
            "doi": normalize_doi(doi),
            "arxiv_id": parsed_arxiv_id,
            "authors": join_authors(
                text_or_empty(author.find("atom:name", ARXIV_NS))
                for author in entry.findall("atom:author", ARXIV_NS)
            ),
            "year": year_from_date(published),
        }
    )


def arxiv_pdf_url(arxiv_id: str) -> str:
    if not arxiv_id:
        return ""
    return f"https://arxiv.org/pdf/{arxiv_id}"


def fetch_crossref_metadata(
    doi: str,
    *,
    contact_email: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    doi = normalize_doi(doi)
    if not doi:
        return {}

    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    data = http_get_json(url, contact_email=contact_email, timeout=timeout)
    message = data.get("message", {}) if isinstance(data, dict) else {}
    if not isinstance(message, dict):
        return {}

    return parse_crossref_work(message)


def parse_crossref_work(work: Mapping[str, Any]) -> dict[str, str]:
    link_items = work.get("link") if isinstance(work.get("link"), list) else []
    pdf_url = next(
        (
            str(item.get("URL"))
            for item in link_items
            if isinstance(item, dict) and "pdf" in str(item.get("content-type", "")).lower()
        ),
        "",
    )

    return clean_metadata(
        {
            "title": first_text(work.get("title")),
            "abstract": strip_markup(str(work.get("abstract", "") or "")),
            "pdf_url": pdf_url,
            "doi": normalize_doi(str(work.get("DOI", "") or "")),
            "authors": join_authors(format_crossref_author(author) for author in work.get("author", []) if isinstance(author, dict)),
            "year": year_from_date_parts(work.get("published-print") or work.get("published-online") or work.get("issued")),
        }
    )


def fetch_crossref_by_title(
    title: str,
    *,
    contact_email: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    params = {"query.title": title, "rows": "1"}
    data = http_get_json("https://api.crossref.org/works", params=params, contact_email=contact_email, timeout=timeout)
    message = data.get("message", {}) if isinstance(data, dict) else {}
    items = message.get("items") if isinstance(message, dict) else []
    if not items:
        return {}

    return parse_crossref_work(items[0])


def fetch_openalex_metadata(
    base: Mapping[str, object],
    existing: Mapping[str, object],
    *,
    contact_email: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    openalex_id = str(existing.get("openalex_id") or base.get("openalex_id") or "")
    if openalex_id:
        metadata = fetch_openalex_by_id(openalex_id, contact_email=contact_email, timeout=timeout)
        if metadata:
            return metadata

    doi = str(existing.get("doi") or base.get("doi") or "")
    if doi:
        metadata = fetch_openalex_by_doi(doi, contact_email=contact_email, timeout=timeout)
        if metadata:
            return metadata

    title = str(base.get("title", "") or "")
    if title:
        return fetch_openalex_by_title(title, contact_email=contact_email, timeout=timeout)

    return {}


def fetch_openalex_by_id(
    openalex_id: str,
    *,
    contact_email: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    openalex_id = normalize_openalex_id(openalex_id)
    if not openalex_id:
        return {}

    data = http_get_json(f"https://api.openalex.org/works/{urllib.parse.quote(openalex_id, safe='')}", contact_email=contact_email, timeout=timeout)
    if not data:
        return {}

    return parse_openalex_work(data)


def fetch_openalex_by_doi(
    doi: str,
    *,
    contact_email: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    doi = normalize_doi(doi)
    if not doi:
        return {}

    results = []
    for doi_filter in (doi, f"https://doi.org/{doi}"):
        params = {"filter": f"doi:{doi_filter}", "per-page": "1"}
        data = http_get_json("https://api.openalex.org/works", params=params, contact_email=contact_email, timeout=timeout)
        results = data.get("results") if isinstance(data, dict) else []
        if results:
            break

    if not results:
        return {}

    return parse_openalex_work(results[0])


def fetch_openalex_by_title(
    title: str,
    *,
    contact_email: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    params = {"search": title, "per-page": "1"}
    data = http_get_json("https://api.openalex.org/works", params=params, contact_email=contact_email, timeout=timeout)
    results = data.get("results") if isinstance(data, dict) else []
    if not results:
        return {}

    return parse_openalex_work(results[0])


def parse_openalex_work(work: Mapping[str, Any]) -> dict[str, str]:
    primary_location = work.get("primary_location") if isinstance(work.get("primary_location"), dict) else {}
    open_access = work.get("open_access") if isinstance(work.get("open_access"), dict) else {}
    pdf_url = (
        str(primary_location.get("pdf_url") or "")
        or str(open_access.get("oa_url") or "")
    )

    return clean_metadata(
        {
            "openalex_id": normalize_openalex_id(str(work.get("id", "") or "")),
            "title": str(work.get("display_name", "") or ""),
            "abstract": abstract_from_inverted_index(work.get("abstract_inverted_index")),
            "pdf_url": pdf_url,
            "doi": normalize_doi(str(work.get("doi", "") or "")),
            "authors": join_authors(openalex_authors(work.get("authorships"))),
            "year": str(work.get("publication_year", "") or ""),
        }
    )


def fetch_semantic_scholar_metadata(
    base: Mapping[str, object],
    existing: Mapping[str, object],
    *,
    api_key: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    semantic_scholar_id = str(existing.get("semantic_scholar_id") or base.get("semantic_scholar_id") or "")
    if semantic_scholar_id:
        metadata = fetch_semantic_scholar_by_id(semantic_scholar_id, api_key=api_key, timeout=timeout)
        if metadata:
            return metadata

    doi = str(existing.get("doi") or base.get("doi") or "")
    if doi:
        metadata = fetch_semantic_scholar_by_id(f"DOI:{normalize_doi(doi)}", api_key=api_key, timeout=timeout)
        if metadata:
            return metadata

    arxiv_id = str(existing.get("arxiv_id") or base.get("arxiv_id") or "")
    if arxiv_id:
        metadata = fetch_semantic_scholar_by_id(f"ARXIV:{normalize_arxiv_id(arxiv_id)}", api_key=api_key, timeout=timeout)
        if metadata:
            return metadata

    title = str(base.get("title", "") or "")
    if title:
        return fetch_semantic_scholar_by_title(title, api_key=api_key, timeout=timeout)

    return {}


def fetch_semantic_scholar_by_id(
    paper_id: str,
    *,
    api_key: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    paper_id = str(paper_id or "").strip()
    if not paper_id:
        return {}

    url = "https://api.semanticscholar.org/graph/v1/paper/" + urllib.parse.quote(paper_id, safe=":")
    data = http_get_json(url, params={"fields": SEMANTIC_SCHOLAR_FIELDS}, headers=semantic_scholar_headers(api_key), timeout=timeout)
    if not data:
        return {}

    return parse_semantic_scholar_work(data)


def fetch_semantic_scholar_by_title(
    title: str,
    *,
    api_key: str | None = None,
    timeout: float = 20,
) -> dict[str, str]:
    params = {"query": title, "limit": "1", "fields": SEMANTIC_SCHOLAR_FIELDS}
    data = http_get_json(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params=params,
        headers=semantic_scholar_headers(api_key),
        timeout=timeout,
    )
    items = data.get("data") if isinstance(data, dict) else []
    if not items:
        return {}

    return parse_semantic_scholar_work(items[0])


def parse_semantic_scholar_work(work: Mapping[str, Any]) -> dict[str, str]:
    external_ids = work.get("externalIds") if isinstance(work.get("externalIds"), dict) else {}
    publication_venue = work.get("publicationVenue") if isinstance(work.get("publicationVenue"), dict) else {}
    open_access_pdf = work.get("openAccessPdf") if isinstance(work.get("openAccessPdf"), dict) else {}

    paper_id = normalize_semantic_scholar_id(str(work.get("paperId", "") or ""))
    doi = normalize_doi(str(external_ids.get("DOI", "") or ""))
    arxiv_id = normalize_arxiv_id(str(external_ids.get("ArXiv", "") or ""))

    return clean_metadata(
        {
            "semantic_scholar_id": paper_id,
            "title": str(work.get("title", "") or ""),
            "abstract": str(work.get("abstract", "") or ""),
            "pdf_url": open_access_pdf.get("url", ""),
            "doi": doi,
            "arxiv_id": arxiv_id,
            "authors": join_authors(author.get("name", "") for author in work.get("authors", []) if isinstance(author, dict)),
            "year": str(work.get("year", "") or ""),
            "publisher": str(work.get("venue", "") or "") or str(publication_venue.get("name", "") or ""),
            "cited_by_count": str(work.get("citationCount", "") or ""),
            "link": str(work.get("url", "") or ""),
        }
    )


def openalex_authors(authorships: Any) -> list[str]:
    if not isinstance(authorships, list):
        return []

    authors = []
    for authorship in authorships:
        if not isinstance(authorship, dict):
            continue
        author = authorship.get("author")
        if isinstance(author, dict):
            authors.append(str(author.get("display_name", "") or ""))
    return authors


def abstract_from_inverted_index(index: Any) -> str:
    if not isinstance(index, dict):
        return ""

    positions: list[tuple[int, str]] = []
    for word, indexes in index.items():
        if not isinstance(indexes, list):
            continue
        for position in indexes:
            if isinstance(position, int):
                positions.append((position, str(word)))

    return " ".join(word for _position, word in sorted(positions))


def http_get_json(
    url: str,
    *,
    params: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    contact_email: str | None = None,
    timeout: float = 20,
) -> dict[str, Any]:
    text = http_get_text(url, params=params, headers=headers, contact_email=contact_email, timeout=timeout)
    if not text:
        return {}

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def http_get_text(
    url: str,
    *,
    params: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    contact_email: str | None = None,
    timeout: float = 20,
) -> str:
    if params:
        separator = "&" if urllib.parse.urlsplit(url).query else "?"
        url = url + separator + urllib.parse.urlencode(params)

    request_headers = {"User-Agent": user_agent(contact_email)}
    if headers:
        request_headers.update(headers)

    request = urllib.request.Request(url, headers=request_headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return ""


def user_agent(contact_email: str | None = None) -> str:
    base = "related-works-agent/0.1"
    if contact_email:
        return f"{base} (mailto:{contact_email})"
    return base


def semantic_scholar_headers(api_key: str | None = None) -> dict[str, str]:
    if not api_key:
        return {}
    return {"x-api-key": api_key}


def clean_metadata(metadata: Mapping[str, object]) -> dict[str, str]:
    return {
        key: normalize_space(str(value))
        for key, value in metadata.items()
        if not is_missing(value)
    }


def text_or_empty(element: ET.Element | None) -> str:
    if element is None or element.text is None:
        return ""
    return element.text


def first_text(value: Any) -> str:
    if isinstance(value, list) and value:
        return str(value[0] or "")
    if value is None:
        return ""
    return str(value)


def strip_markup(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value)
    return html.unescape(normalize_space(value))


def normalize_space(value: str) -> str:
    return " ".join(value.split())


def join_authors(authors: Any) -> str:
    cleaned = [normalize_space(str(author)) for author in authors if not is_missing(author)]
    return "; ".join(author for author in cleaned if author)


def format_crossref_author(author: Mapping[str, Any]) -> str:
    given = str(author.get("given", "") or "").strip()
    family = str(author.get("family", "") or "").strip()
    literal = str(author.get("name", "") or "").strip()
    return normalize_space(" ".join(part for part in (given, family) if part)) or literal


def year_from_date(value: str) -> str:
    match = re.search(r"\b(\d{4})\b", value)
    if not match:
        return ""
    return match.group(1)


def year_from_date_parts(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    parts = value.get("date-parts")
    if not isinstance(parts, list) or not parts or not isinstance(parts[0], list) or not parts[0]:
        return ""
    return str(parts[0][0])
