"""Paper identifier extraction and normalization helpers."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


DOI_REGEX = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
ARXIV_TEXT_REGEX = re.compile(
    r"(?:arxiv[:\s/]+|arxiv\.org/(?:abs|pdf|e-print)/)"
    r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)

IDENTIFIER_FIELDS = [
    "doi",
    "arxiv_id",
    "semantic_scholar_id",
    "openalex_id",
    "title_normalized",
    "url_hash",
    "dedup_key",
    "dedup_basis",
]


def paper_identifier_fields(paper: Mapping[str, object]) -> dict[str, str]:
    """Derive stable identifier fields for a paper row."""
    title = str(paper.get("title", "") or "")
    link = str(paper.get("link", "") or "")
    searchable_text = " ".join(str(value or "") for value in paper.values())

    doi = normalize_doi(str(paper.get("doi", "") or "")) or extract_doi(searchable_text)
    arxiv_id = normalize_arxiv_id(str(paper.get("arxiv_id", "") or "")) or extract_arxiv_id(searchable_text)
    semantic_scholar_id = normalize_semantic_scholar_id(str(paper.get("semantic_scholar_id", "") or ""))
    openalex_id = normalize_openalex_id(str(paper.get("openalex_id", "") or ""))
    title_normalized = normalize_title(title)
    url_hash = url_fingerprint(link)
    dedup_basis, dedup_value = primary_dedup_key(
        doi=doi,
        arxiv_id=arxiv_id,
        semantic_scholar_id=semantic_scholar_id,
        openalex_id=openalex_id,
        title_normalized=title_normalized,
        url_hash=url_hash,
    )

    return {
        "doi": doi,
        "arxiv_id": arxiv_id,
        "semantic_scholar_id": semantic_scholar_id,
        "openalex_id": openalex_id,
        "title_normalized": title_normalized,
        "url_hash": url_hash,
        "dedup_key": f"{dedup_basis}:{dedup_value}" if dedup_basis and dedup_value else "",
        "dedup_basis": dedup_basis,
    }


def dedup_keys(paper: Mapping[str, object]) -> list[tuple[str, str]]:
    """Return all usable deduplication keys in priority order."""
    fields = paper_identifier_fields(paper)
    keys = [
        ("doi", fields["doi"]),
        ("arxiv_id", fields["arxiv_id"]),
        ("semantic_scholar_id", fields["semantic_scholar_id"]),
        ("openalex_id", fields["openalex_id"]),
        ("title_normalized", fields["title_normalized"]),
        ("url_hash", fields["url_hash"]),
    ]
    return [(basis, value) for basis, value in keys if value]


def primary_dedup_key(
    *,
    doi: str,
    arxiv_id: str,
    semantic_scholar_id: str,
    openalex_id: str,
    title_normalized: str,
    url_hash: str,
) -> tuple[str, str]:
    for basis, value in (
        ("doi", doi),
        ("arxiv_id", arxiv_id),
        ("semantic_scholar_id", semantic_scholar_id),
        ("openalex_id", openalex_id),
        ("title_normalized", title_normalized),
        ("url_hash", url_hash),
    ):
        if value:
            return basis, value

    return "", ""


def extract_doi(text: str) -> str:
    match = DOI_REGEX.search(text)
    if not match:
        return ""
    return normalize_doi(match.group(0))


def normalize_doi(value: str) -> str:
    value = value.strip()
    if is_missing_identifier_value(value):
        return ""
    value = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^doi:\s*", "", value, flags=re.IGNORECASE)
    value = value.rstrip(".,;:)]}>")
    return value.lower()


def extract_arxiv_id(text: str) -> str:
    match = ARXIV_TEXT_REGEX.search(text)
    if not match:
        return ""
    return normalize_arxiv_id(match.group(1))


def normalize_arxiv_id(value: str) -> str:
    value = value.strip()
    if is_missing_identifier_value(value):
        return ""
    value = re.sub(r"^arxiv:\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\.pdf$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"v\d+$", "", value, flags=re.IGNORECASE)
    return value.lower()


def normalize_semantic_scholar_id(value: str) -> str:
    value = value.strip()
    if is_missing_identifier_value(value):
        return ""
    value = re.sub(r"^https?://(?:www\.)?semanticscholar\.org/paper/", "", value, flags=re.IGNORECASE)
    value = value.split("/")[-1]
    return value


def normalize_openalex_id(value: str) -> str:
    value = value.strip()
    if is_missing_identifier_value(value):
        return ""
    value = re.sub(r"^https?://openalex\.org/", "", value, flags=re.IGNORECASE)
    return value.upper()


def is_missing_identifier_value(value: str) -> bool:
    text = value.strip()
    return text == "" or text.upper() == "N/A" or text.lower() == "nan"


def normalize_title(title: str) -> str:
    title = unicodedata.normalize("NFKD", title)
    title = "".join(char for char in title if not unicodedata.combining(char))
    title = title.lower()
    title = re.sub(r"^\s*\[[^\]]+\]\s*", "", title)
    title = re.sub(r"&", " and ", title)
    title = re.sub(r"[^a-z0-9]+", " ", title)
    return " ".join(title.split())


def url_fingerprint(url: str) -> str:
    normalized = normalize_url(url)
    if not normalized:
        return ""
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]


def normalize_url(url: str) -> str:
    url = url.strip()
    if not url or url.upper() == "N/A":
        return ""

    parts = urlsplit(url)
    if not parts.scheme and not parts.netloc:
        return url

    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path.rstrip("/"),
            query,
            "",
        )
    )
