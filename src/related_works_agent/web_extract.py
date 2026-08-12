"""LLM-assisted web extraction for paper metadata."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import quote, urlsplit

from .identifiers import paper_identifier_fields
from .records import is_missing


UNPAYWALL_API = "https://api.unpaywall.org/v2/"

# Publisher hosts that tend to block crawlers or hide the abstract behind
# paywalls/JS. When we have an open-access alternative we prefer it over these.
PAYWALLED_HOSTS = (
    "sciencedirect.com",
    "ieeexplore.ieee.org",
    "link.springer.com",
    "dl.acm.org",
    "tandfonline.com",
    "onlinelibrary.wiley.com",
    "nature.com",
    "sagepub.com",
    "emerald.com",
    "worldscientific.com",
    "jstor.org",
)



LLM_WEB_METADATA_FIELDS = [
    "llm_crawl_url",
    "llm_crawl_status",
    "llm_crawl_error",
    "llm_extraction_source",
    "llm_extraction_evidence",
]

BLOCKED_PAGE_MARKERS = (
    "captcha",
    "human verification",
    "robot check",
    "access denied",
    "verify you are human",
)


@dataclass(frozen=True)
class WebExtractionResult:
    abstract: str = ""
    pdf_url: str = ""
    source_url: str = ""
    status: str = "not_attempted"
    error: str = ""
    evidence: str = ""

    def to_metadata(self) -> dict[str, str]:
        return {
            "abstract": self.abstract,
            "pdf_url": self.pdf_url,
            "llm_crawl_url": self.source_url,
            "llm_crawl_status": self.status,
            "llm_crawl_error": self.error,
            "llm_extraction_source": "crawl4ai_llm" if self.status == "success" else "N/A",
            "llm_extraction_evidence": self.evidence,
        }


def paper_info_schema() -> dict:
    """Build the extraction schema lazily so imports do not require pydantic."""
    from pydantic import BaseModel, Field

    class PaperInfo(BaseModel):
        is_academic_paper: bool = Field(
            ...,
            description="Whether the visible page content is for a specific academic paper.",
        )
        is_blocked_or_verification_page: bool = Field(
            ...,
            description="Whether the page is a captcha, login, access-denied, or human-verification page.",
        )
        title: str = Field(..., description="The paper title if visible; otherwise N/A.")
        abstract: str = Field(
            ...,
            description="The paper abstract exactly as visible on the page. If absent, return N/A. Do not summarize or invent.",
        )
        pdf_url: str = Field(
            ...,
            description="A direct or landing PDF URL visible on the page. If absent, return N/A.",
        )
        evidence: str = Field(
            ...,
            description="A short excerpt near the abstract/PDF evidence. If absent, return N/A.",
        )

    return PaperInfo.model_json_schema()


def candidate_urls(
    paper: dict[str, object],
    *,
    max_urls: int = 3,
    open_access_urls: list[str] | None = None,
) -> list[str]:
    """Return crawl candidates ordered to prefer open-access, low-block sources.

    Ordering rationale: open-access full-text (Unpaywall/arXiv/Semantic Scholar
    open PDF) is tried first because it is unlikely to be paywalled or blocked;
    the original ``link`` comes next unless it points at a known paywalled host,
    in which case it is demoted below the DOI resolver and open sources.
    """
    enriched = dict(paper)
    enriched.update(paper_identifier_fields(enriched))
    priority: list[str] = []
    fallback: list[str] = []
    seen: set[str] = set()

    def add(url: object, *, demote: bool = False) -> None:
        if is_missing(url):
            return
        text = str(url).strip()
        if not text or is_low_value_url(text) or text in seen:
            return
        seen.add(text)
        (fallback if demote else priority).append(text)

    # 1. Open-access full text discovered via Unpaywall / structured sources.
    for oa_url in open_access_urls or []:
        add(oa_url)

    # 2. arXiv abstract page and Semantic Scholar landing page (rarely blocked).
    arxiv_id = enriched.get("arxiv_id")
    if not is_missing(arxiv_id):
        add(f"https://arxiv.org/abs/{str(arxiv_id).strip()}")
    semantic_scholar_id = enriched.get("semantic_scholar_id")
    if not is_missing(semantic_scholar_id):
        add(f"https://www.semanticscholar.org/paper/{str(semantic_scholar_id).strip()}")

    # 3. Original bookmark link: prioritized unless it is a paywalled publisher.
    add(enriched.get("link"), demote=is_paywalled_host(enriched.get("link")))

    # 4. DOI resolver and any known PDF URL as further fallbacks.
    doi = enriched.get("doi")
    if not is_missing(doi):
        add(f"https://doi.org/{quote(str(doi).strip(), safe='/')}", demote=True)
    add(enriched.get("pdf_url"), demote=True)

    ordered = priority + fallback
    return ordered[:max(0, max_urls)]


def is_paywalled_host(url: object) -> bool:
    if is_missing(url):
        return False
    host = urlsplit(str(url)).netloc.lower()
    return any(host == blocked or host.endswith("." + blocked) or blocked in host for blocked in PAYWALLED_HOSTS)


def fetch_open_access_urls(
    paper: dict[str, object],
    *,
    contact_email: str | None = None,
    timeout: float = 15,
    opener: object | None = None,
) -> list[str]:
    """Look up open-access full-text URLs for a paper's DOI via Unpaywall.

    Returns an ordered list of candidate open-access URLs (best location first).
    Requires a contact email per Unpaywall's usage policy; without one, or on any
    network/parse error, returns an empty list so crawling degrades gracefully.
    """
    enriched = dict(paper)
    enriched.update(paper_identifier_fields(enriched))
    doi = enriched.get("doi")
    if is_missing(doi) or not contact_email:
        return []

    request_url = f"{UNPAYWALL_API}{quote(str(doi).strip(), safe='/')}?email={quote(str(contact_email).strip())}"
    try:
        data = _http_get_json(request_url, timeout=timeout, opener=opener)
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return []
    return parse_unpaywall_locations(data)


def parse_unpaywall_locations(data: object) -> list[str]:
    if not isinstance(data, dict):
        return []
    urls: list[str] = []
    seen: set[str] = set()

    def add(value: object) -> None:
        if is_missing(value):
            return
        text = str(value).strip()
        if text and text not in seen and not is_low_value_url(text):
            seen.add(text)
            urls.append(text)

    best = data.get("best_oa_location")
    if isinstance(best, dict):
        add(best.get("url_for_pdf"))
        add(best.get("url"))
        add(best.get("url_for_landing_page"))

    locations = data.get("oa_locations")
    if isinstance(locations, list):
        for location in locations:
            if isinstance(location, dict):
                add(location.get("url_for_pdf"))
                add(location.get("url"))
                add(location.get("url_for_landing_page"))

    return urls


def _http_get_json(url: str, *, timeout: float, opener: object | None = None) -> object:
    request = urllib.request.Request(url, headers={"User-Agent": "related-works-agent/1.0"})
    open_func = opener if opener is not None else urllib.request.urlopen
    with open_func(request, timeout=timeout) as response:  # type: ignore[operator]
        return json.loads(response.read().decode("utf-8"))


def is_low_value_url(url: str) -> bool:
    lowered = url.lower()
    host = urlsplit(url).netloc.lower()
    if "scholar.google." in host:
        return True
    if host in {"www.google.com", "google.com"}:
        return True
    return any(marker in lowered for marker in BLOCKED_PAGE_MARKERS)


async def extract_paper_metadata_from_web(
    paper: dict[str, object],
    *,
    llm_provider_model: str,
    llm_api_key: str,
    llm_base_url: str | None = None,
    max_urls: int = 3,
    timeout: float = 30,
    max_retries: int = 3,
    delay_before_return_html: float = 5,
    contact_email: str | None = None,
) -> WebExtractionResult:
    open_access_urls = fetch_open_access_urls(paper, contact_email=contact_email)
    urls = candidate_urls(paper, max_urls=max_urls, open_access_urls=open_access_urls)
    if not urls:
        return WebExtractionResult(status="no_url", error="No usable URL candidates")

    last_error = ""
    for url in urls:
        result = await extract_from_url(
            url,
            llm_provider_model=llm_provider_model,
            llm_api_key=llm_api_key,
            llm_base_url=llm_base_url,
            timeout=timeout,
            max_retries=max_retries,
            delay_before_return_html=delay_before_return_html,
        )
        if result.status == "success":
            return result
        last_error = f"{url}: {result.status}: {result.error}"

    return WebExtractionResult(source_url=urls[-1], status="no_abstract", error=last_error)


async def extract_from_url(
    url: str,
    *,
    llm_provider_model: str,
    llm_api_key: str,
    llm_base_url: str | None = None,
    timeout: float = 30,
    max_retries: int = 3,
    delay_before_return_html: float = 5,
) -> WebExtractionResult:
    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig, LLMConfig
        from crawl4ai.extraction_strategy import LLMExtractionStrategy
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency 'crawl4ai'. Install dependencies with 'pip install -r requirements.txt' or 'pip install -e .'."
        ) from exc

    llm_config_args = {"provider": llm_provider_model, "api_token": llm_api_key}
    if llm_base_url:
        llm_config_args["base_url"] = llm_base_url

    extraction_strategy = LLMExtractionStrategy(
        llm_config=LLMConfig(**llm_config_args),
        schema=paper_info_schema(),
        extraction_type="schema",
        instruction=(
            "Extract metadata from this academic paper page. Only use text visibly present on the page. "
            "Do not generate, infer, summarize, or paraphrase an abstract from the title. If the page is a search "
            "result, login page, captcha, human-verification page, or access-denied page, set "
            "is_blocked_or_verification_page=true and return N/A for abstract. Return the exact abstract if visible, "
            "a PDF URL if visible, and a short evidence excerpt near the extracted fields."
        ),
        extra_args={"temperature": 0.0, "max_tokens": 1200},
    )
    browser_config = BrowserConfig(headless=True, verbose=False, user_agent_mode="random")
    crawler_config = CrawlerRunConfig(
        extraction_strategy=extraction_strategy,
        cache_mode=CacheMode.BYPASS,
        delay_before_return_html=delay_before_return_html,
        page_timeout=int(timeout * 1000),
    )

    last_error = ""
    for _attempt in range(max(1, max_retries)):
        try:
            async with AsyncWebCrawler(config=browser_config) as crawler:
                crawl_result = await crawler.arun(url, config=crawler_config)
            if not crawl_result.success:
                last_error = str(getattr(crawl_result, "error_message", "crawl failed") or "crawl failed")
                continue
            data = parse_extracted_content(str(crawl_result.extracted_content or ""))
            if data.get("is_blocked_or_verification_page") is True:
                return WebExtractionResult(source_url=url, status="blocked", error="Blocked or verification page")
            abstract = normalize_extracted_value(data.get("abstract"))
            pdf_url = normalize_extracted_value(data.get("pdf_url"))
            if abstract or pdf_url:
                return WebExtractionResult(
                    abstract=abstract,
                    pdf_url=pdf_url,
                    source_url=url,
                    status="success",
                    evidence=normalize_extracted_value(data.get("evidence")),
                )
            last_error = "No abstract or PDF URL extracted"
        except Exception as exc:  # pragma: no cover - exercised with integration runs
            last_error = str(exc)

    return WebExtractionResult(source_url=url, status="failed", error=last_error)


def parse_extracted_content(content: str) -> dict[str, object]:
    if not content.strip():
        return {}
    data = json.loads(content)
    if isinstance(data, list):
        return dict(data[0]) if data and isinstance(data[0], dict) else {}
    return dict(data) if isinstance(data, dict) else {}


def normalize_extracted_value(value: object) -> str:
    if is_missing(value):
        return ""
    return str(value).strip()