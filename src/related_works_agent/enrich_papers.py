#!/usr/bin/env python3
"""
Paper Enrichment Tool
This script enriches paper data from structured academic sources first, with optional
crawl4ai LLMExtractionStrategy fallback for missing abstracts and PDF URLs.
"""

import argparse
import csv
import datetime
import json
import os
import time
from pathlib import Path
from typing import Callable, List, Dict, Optional

from .cache import PaperCache, enrichment_status
from .project import cache_path, candidates_path, enriched_path
from .records import ensure_fields, fill_missing, is_missing
from .structured_sources import ENRICHED_METADATA_FIELDS, fetch_structured_metadata, merge_metadata


def paper_info_schema() -> Dict:
    """Build the extraction schema lazily so CLI help does not require runtime dependencies."""
    from pydantic import BaseModel, Field

    class PaperInfo(BaseModel):
        """Pydantic model for paper information extraction."""

        abstract: str = Field(
            ...,
            description="The abstract/summary of the paper. If not found, return 'N/A'.",
        )
        pdf_url: str = Field(
            ...,
            description="The direct download URL for the PDF version. Look for links containing 'pdf' or 'download'. If not found, return 'N/A'.",
        )

    return PaperInfo.model_json_schema()


class PaperEnricher:
    def __init__(
        self,
        llm_provider_model: str = "openai/gpt-3.5-turbo",
        llm_api_key: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        max_retries: int = 3,
        delay: float = 1.0,
        use_structured_sources: bool = True,
        use_llm: bool = False,
        contact_email: Optional[str] = None,
        semantic_scholar_api_key: Optional[str] = None,
        structured_timeout: float = 20,
        cache: Optional[PaperCache] = None,
        refresh_cache: bool = False,
        structured_metadata_fetcher: Optional[Callable[..., dict[str, str]]] = None,
    ):
        """
        Initialize the paper enricher.
        
        Args:
            llm_provider_model: LLM provider and model combined (e.g., "openai/gpt-3.5-turbo", "deepseek/deepseek-chat")
            llm_api_key: API key for the LLM provider
            llm_base_url: Custom base URL for the LLM API (optional)
            max_retries: Maximum number of retries for failed requests
            delay: Delay between requests in seconds
            use_structured_sources: Whether to query structured sources before LLM extraction
            use_llm: Whether to use LLM web extraction as a fallback
            contact_email: Optional email for polite API identification
            semantic_scholar_api_key: Optional Semantic Scholar API key
            structured_timeout: Timeout for structured source HTTP requests
            cache: Optional paper metadata cache
            refresh_cache: Ignore cached values and refresh external metadata
            structured_metadata_fetcher: Optional injectable fetcher for tests
        """
        self.llm_provider_model = llm_provider_model
        self.llm_api_key = llm_api_key
        self.llm_base_url = llm_base_url
        self.max_retries = max_retries
        self.delay = delay
        self.use_structured_sources = use_structured_sources
        self.use_llm = use_llm
        self.contact_email = contact_email
        self.semantic_scholar_api_key = semantic_scholar_api_key
        self.structured_timeout = structured_timeout
        self.cache = cache
        self.refresh_cache = refresh_cache
        self.structured_metadata_fetcher = structured_metadata_fetcher or fetch_structured_metadata
        self.cache_hits = 0
        self.cache_writes = 0
        self.crawler = None
        
    async def crawl_and_extract(self, url: str) -> Optional[Dict]:
        """
        Crawl a web page using crawl4ai with LLMExtractionStrategy.
        
        Args:
            url: URL to crawl
            
        Returns:
            Dictionary with abstract and pdf_url or None if failed
        """
        if not self.llm_api_key:
            return None

        try:
            from crawl4ai import AsyncWebCrawler, CrawlerRunConfig, BrowserConfig, LLMConfig, CacheMode
            from crawl4ai.extraction_strategy import LLMExtractionStrategy
        except ImportError as exc:
            raise SystemExit(
                "Missing dependency 'crawl4ai'. "
                "Install dependencies with 'pip install -r requirements.txt' or 'pip install -e .'."
            ) from exc

        for attempt in range(self.max_retries):
            try:
                # Create LLMConfig with optional base_url
                llm_config_params = {
                    "provider": self.llm_provider_model,
                    "api_token": self.llm_api_key
                }
                if self.llm_base_url:
                    llm_config_params["base_url"] = self.llm_base_url
                
                llm_config = LLMConfig(**llm_config_params)
                
                # Create extraction strategy with Pydantic schema
                extraction_strategy = LLMExtractionStrategy(
                    llm_config=llm_config,
                    schema=paper_info_schema(),
                    extraction_type="schema",
                    instruction="""You are an expert academic research assistant. Extract the following information from this academic paper page:
                    
                    1. Abstract: The abstract/summary of the paper. If not found, return "N/A".
                    2. PDF URL: The direct download URL for the PDF version. Look for links containing "pdf" or "download". If not found, return "N/A".""",
                    extra_args={
                        "temperature": 0.1,
                        "max_tokens": 1000
                    }
                )
                
                # Create browser config
                browser_config = BrowserConfig(
                    headless=True,
                    verbose=False,
                    user_agent_mode="random"     # Use random user agents
                )
                
                # Create crawler run config with delay
                crawler_config = CrawlerRunConfig(
                    extraction_strategy=extraction_strategy,
                    cache_mode=CacheMode.BYPASS,
                    delay_before_return_html=5    # Wait 5 seconds for page to load
                )
                
                # Use async with to manage crawler lifecycle
                async with AsyncWebCrawler(config=browser_config) as crawler:
                    result = await crawler.arun(url, config=crawler_config)
                    if result.success and result.extracted_content:
                        # Parse the extracted content
                        extracted_data = json.loads(result.extracted_content)
                        
                        # Handle case where extracted_data might be a list
                        if isinstance(extracted_data, list):
                            if len(extracted_data) > 0:
                                # Take the first item if it's a list
                                extracted_data = extracted_data[0]
                            else:
                                # Return empty dict if list is empty
                                extracted_data = {}
                        
                        return extracted_data
                    else:
                        print(f"Attempt {attempt + 1} failed for {url}: {result.error_message if result else 'Unknown error'}")
                        
            except Exception as e:
                print(f"Attempt {attempt + 1} failed for {url}: {str(e)}")
            
            if attempt < self.max_retries - 1:
                time.sleep(self.delay)
        
        return None
    
    async def process_paper(self, paper: Dict) -> Dict:
        """
        Process a single paper: crawl its link and extract information using crawl4ai's LLM.
        
        Args:
            paper: Paper dictionary with title, link, publisher
            
        Returns:
            Enriched paper dictionary with abstract and pdf_url
        """
        enriched = dict(paper)
        url = enriched.get("link", "")
        
        print(f"Processing: {str(enriched.get('title', ''))[:50]}...")

        if self.cache is not None and not self.refresh_cache:
            cached = self.cache.lookup(enriched)
            if cached is not None:
                enriched = fill_missing(enriched, cached)
                self.cache_hits += 1
                if has_core_enrichment(enriched):
                    return finalize_enriched_record(enriched)

        if self.use_structured_sources:
            structured_info = self.structured_metadata_fetcher(
                enriched,
                contact_email=self.contact_email,
                semantic_scholar_api_key=self.semantic_scholar_api_key,
                timeout=self.structured_timeout,
            ) or {}
            structured_source = structured_info.get("metadata_source")
            enriched = merge_metadata(enriched, structured_info)
            if structured_source:
                enriched["metadata_source"] = append_metadata_source(enriched.get("metadata_source"), structured_source)
        
        needs_llm = (
            self.use_llm
            and self.llm_api_key
            and not is_missing(url)
            and (is_missing(enriched.get("abstract")) or is_missing(enriched.get("pdf_url")))
        )

        if needs_llm:
            extracted_info = await self.crawl_and_extract(str(url))
            if extracted_info:
                llm_info = {
                    "abstract": extracted_info.get("abstract", "N/A"),
                    "pdf_url": extracted_info.get("pdf_url", "N/A"),
                    "metadata_source": append_metadata_source(enriched.get("metadata_source"), "llm"),
                }
                enriched = fill_missing(enriched, llm_info)
                enriched["metadata_source"] = llm_info["metadata_source"]

        enriched = finalize_enriched_record(enriched)
        if self.cache is not None:
            self.cache.record_result(enriched)
            self.cache_writes += 1

        return enriched
    
    async def process_papers(self, papers: List[Dict]) -> List[Dict]:
        """
        Process multiple papers with progress tracking.
        
        Args:
            papers: List of paper dictionaries
            
        Returns:
            List of enriched paper dictionaries
        """
        from tqdm import tqdm

        enriched_papers = []
        
        for paper in tqdm(papers, desc="Processing papers"):
            enriched_paper = await self.process_paper(paper)
            enriched_papers.append(enriched_paper)
            time.sleep(0.5)  # Rate limiting
        
        return enriched_papers
    
    async def close(self):
        """Close the crawler resources."""
        if self.crawler is not None:
            await self.crawler.close()
        if self.cache is not None:
            self.cache.close()


async def main():
    """Main function to handle command line arguments and execute enrichment."""
    parser = argparse.ArgumentParser(description='Enrich paper metadata from structured sources with optional LLM fallback')
    parser.add_argument('--input', default='related_works_candidates.csv', help='Input CSV file path')
    parser.add_argument('--output', default='related_works_enriched.csv', help='Output CSV file path')
    parser.add_argument('--llm_provider_model', default='openai/gpt-3.5-turbo', help='LLM provider and model combined (e.g., "openai/gpt-3.5-turbo")')
    parser.add_argument('--llm_api_key', default=None, help='API key for the LLM provider')
    parser.add_argument('--llm_base_url', default=None, help='Custom base URL for the LLM API (optional)')
    parser.add_argument('--limit', type=int, default=0, help='Limit number of papers to process (0 for all)')
    parser.add_argument('--project', default=None, help='Project name or path; reads merged candidates and writes enriched output inside it')
    parser.add_argument('--no_structured_sources', action='store_true', help='Disable arXiv, Crossref, OpenAlex, and Semantic Scholar metadata lookup')
    parser.add_argument('--use-llm', '--use_llm', dest='use_llm', action='store_true', help='Enable LLM web extraction fallback')
    parser.add_argument('--no_llm', action='store_true', help='Disable LLM web extraction fallback')
    parser.add_argument('--contact_email', default=None, help='Optional email for polite structured API requests')
    parser.add_argument('--semantic-scholar-api-key', dest='semantic_scholar_api_key', default=None, help='Optional Semantic Scholar API key; defaults to SEMANTIC_SCHOLAR_API_KEY')
    parser.add_argument('--structured_timeout', type=float, default=20, help='Timeout in seconds for structured source requests')
    parser.add_argument('--cache_db', '--cache-db', dest='cache_db', default=None, help='SQLite cache path; defaults to the project metadata_cache.sqlite when --project is provided')
    parser.add_argument('--no_cache', '--no-cache', dest='no_cache', action='store_true', help='Disable SQLite metadata cache')
    parser.add_argument('--refresh_cache', '--refresh-cache', dest='refresh_cache', action='store_true', help='Ignore cached metadata and refresh external sources')
    parser.add_argument('--manifest-output', '--manifest_output', dest='manifest_output', default=None, help='Optional enrichment manifest JSON path')
    
    args = parser.parse_args()
    
    input_file = candidates_path(args.project) if args.project else Path(args.input)
    output_file = enriched_path(args.project) if args.project else Path(args.output)
    cache_db = resolve_cache_db(args.project, args.cache_db, args.no_cache)

    if not input_file.exists():
        print(f"Error: Input file '{input_file}' does not exist.")
        return

    use_llm = args.use_llm and not args.no_llm
    if use_llm and not args.llm_api_key:
        print("No LLM API key provided; LLM fallback is disabled.")
        use_llm = False
    if cache_db is not None:
        print(f"Using metadata cache: {cache_db}")
    
    # Initialize enricher
    enricher = PaperEnricher(
        llm_provider_model=args.llm_provider_model,
        llm_api_key=args.llm_api_key,
        llm_base_url=args.llm_base_url,
        use_structured_sources=not args.no_structured_sources,
        use_llm=use_llm,
        contact_email=args.contact_email,
        semantic_scholar_api_key=args.semantic_scholar_api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY", ""),
        structured_timeout=args.structured_timeout,
        cache=PaperCache(cache_db) if cache_db is not None else None,
        refresh_cache=args.refresh_cache,
    )
    
    try:
        manifest_path = await run_enrichment(
            input_file,
            output_file,
            enricher,
            limit=args.limit,
            project=args.project,
            manifest_output=args.manifest_output,
        )
        print(f"Enrichment manifest exported to: {manifest_path}")
            
    except Exception as e:
        print(f"Error during processing: {str(e)}")
    
    finally:
        await enricher.close()


async def run_enrichment(
    input_file: str | Path,
    output_file: str | Path,
    enricher: PaperEnricher,
    *,
    limit: int = 0,
    project: str | None = None,
    manifest_output: str | Path | None = None,
    run_timestamp: str | None = None,
) -> Path:
    input_path = Path(input_file)
    output_path = Path(output_file)
    run_timestamp = run_timestamp or timestamp_for_filename()
    started_at = utc_now()

    print(f"Reading papers from {input_path}...")
    papers, input_fieldnames = read_papers_csv(input_path)
    total_input_rows = len(papers)
    if limit > 0:
        papers = papers[:limit]

    print(f"Processing {len(papers)} papers...")
    enriched_papers = await enricher.process_papers(papers)
    write_enriched_csv(output_path, enriched_papers, input_fieldnames)
    print(f"Enriched data saved to {output_path}")

    summary = enrichment_summary(enriched_papers)
    print_enrichment_summary(summary, enricher)
    print_sample_results(enriched_papers)

    manifest = {
        "project": project,
        "input_csv": str(input_path),
        "output_csv": str(output_path),
        "started_at": started_at,
        "finished_at": utc_now(),
        "limit": limit,
        "total_input_rows": total_input_rows,
        "processed_rows": len(enriched_papers),
        "output_rows": len(enriched_papers),
        "structured_sources_enabled": enricher.use_structured_sources,
        "llm_enabled": enricher.use_llm,
        "cache_enabled": enricher.cache is not None,
        "cache_hits": enricher.cache_hits,
        "cache_writes": enricher.cache_writes,
        **summary,
    }
    return write_enrich_manifest(manifest, output_path, manifest_output, run_timestamp)


def read_papers_csv(path: str | Path) -> tuple[list[Dict], list[str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader), list(reader.fieldnames or [])


def write_enriched_csv(path: str | Path, papers: list[Dict], input_fieldnames: list[str] | None = None) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = build_enriched_fieldnames(papers, input_fieldnames or [])

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(papers)


def build_enriched_fieldnames(papers: list[Dict], input_fieldnames: list[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for field in [*input_fieldnames, *ENRICHED_METADATA_FIELDS]:
        if field not in seen:
            ordered.append(field)
            seen.add(field)

    for field in sorted({key for paper in papers for key in paper.keys()} - seen):
        ordered.append(field)
        seen.add(field)

    return ordered


def write_enrich_manifest(
    manifest: Dict,
    output_file: str | Path,
    manifest_output: str | Path | None,
    run_timestamp: str,
) -> Path:
    output_path = Path(output_file)
    manifest_path = Path(manifest_output) if manifest_output else output_path.parent / f"enrich_run_{run_timestamp}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def enrichment_summary(papers: list[Dict]) -> Dict:
    return {
        "abstracts_found": sum(1 for paper in papers if not is_missing(paper.get("abstract"))),
        "pdf_urls_found": sum(1 for paper in papers if not is_missing(paper.get("pdf_url"))),
        "dois_found": sum(1 for paper in papers if not is_missing(paper.get("doi"))),
        "years_found": sum(1 for paper in papers if not is_missing(paper.get("year"))),
        "status_counts": count_values(paper.get("enrichment_status") for paper in papers),
        "metadata_source_counts": count_metadata_sources(papers),
    }


def count_values(values) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if is_missing(value):
            value = "unknown"
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def count_metadata_sources(papers: list[Dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for paper in papers:
        source = paper.get("metadata_source")
        if is_missing(source):
            counts["none"] = counts.get("none", 0) + 1
            continue
        for part in str(source).split(";"):
            part = part.strip()
            if not part:
                continue
            counts[part] = counts.get(part, 0) + 1
    return dict(sorted(counts.items()))


def print_enrichment_summary(summary: Dict, enricher: PaperEnricher) -> None:
    print("\nSummary:")
    print(f"Total papers processed: {sum(summary['status_counts'].values())}")
    print(f"Papers with abstract found: {summary['abstracts_found']}")
    print(f"Papers with PDF URL found: {summary['pdf_urls_found']}")
    print(f"Papers with DOI found: {summary['dois_found']}")
    print(f"Papers with year found: {summary['years_found']}")
    print(f"Status counts: {summary['status_counts']}")
    print(f"Metadata source counts: {summary['metadata_source_counts']}")
    if enricher.cache is not None:
        print(f"Cache hits: {enricher.cache_hits}")
        print(f"Cache writes: {enricher.cache_writes}")


def print_sample_results(papers: list[Dict]) -> None:
    print("\nSample results:")
    for i, paper in enumerate(papers[:3], 1):
        print(f"{i}. {str(paper.get('title', ''))[:50]}...")
        print(f"   Abstract: {str(paper.get('abstract', 'N/A'))[:100]}...")
        print(f"   PDF URL: {str(paper.get('pdf_url', 'N/A'))[:50]}...")
        print(f"   Source: {paper.get('metadata_source', 'N/A')}")


def finalize_enriched_record(paper: Dict) -> Dict:
    enriched = dict(paper)
    enriched["enrichment_status"] = enrichment_status(enriched)
    return ensure_fields(enriched, ENRICHED_METADATA_FIELDS)


def append_metadata_source(existing: object, source: object) -> str:
    sources = []
    if not is_missing(existing):
        sources.extend(part.strip() for part in str(existing).split(";") if part.strip())
    if not is_missing(source):
        for part in str(source).split(";"):
            part = part.strip()
            if part and part not in sources:
                sources.append(part)
    return ";".join(sources)


def has_core_enrichment(paper: Dict) -> bool:
    return not is_missing(paper.get("abstract")) and not is_missing(paper.get("pdf_url"))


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
    import asyncio
    asyncio.run(main())
