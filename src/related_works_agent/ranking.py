#!/usr/bin/env python3
"""Rank enriched papers by LLM relevance judgments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .project import enriched_path, load_project_config, ranking_path
from .records import is_missing


DEFAULT_LLM_PROVIDER = "openai-compatible"
DEFAULT_LLM_MODEL = "gpt-4.1-mini"
DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLM_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 800
DEFAULT_TIMEOUT_SECONDS = 60.0
MAX_ABSTRACT_CHARS = 6000

RANKING_FIELDS = [
    "relevance_rank",
    "relevance_score",
    "relevance_label",
    "decision",
    "confidence",
    "relevance_reason",
    "matched_aspects",
    "missing_information",
    "ranking_query",
    "ranking_model",
    "relevance_rationale",
]

PAPER_CONTEXT_FIELDS = [
    "title",
    "abstract",
    "year",
    "authors",
    "publisher",
    "doi",
    "arxiv_id",
    "semantic_scholar_id",
    "openalex_id",
    "link",
    "pdf_url",
    "cited_by_count",
    "metadata_source",
    "query_id",
    "query",
    "snippet",
]

ALLOWED_LABELS = {"high", "medium", "low", "irrelevant"}
ALLOWED_DECISIONS = {"include", "maybe", "exclude"}


@dataclass(frozen=True)
class LLMRankingConfig:
    provider: str = DEFAULT_LLM_PROVIDER
    model: str = DEFAULT_LLM_MODEL
    base_url: str = DEFAULT_LLM_BASE_URL
    api_key: str | None = None
    api_key_env: str = DEFAULT_LLM_API_KEY_ENV
    api_key_source: str = "missing"
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def public_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "api_key_source": self.api_key_source,
            "api_key_present": bool(self.api_key),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout_seconds": self.timeout_seconds,
        }


@dataclass(frozen=True)
class RankingRunResult:
    output_csv: Path | None
    jsonl_output: Path | None
    manifest_output: Path | None
    processed_rows: int
    failed_rows: int
    dry_run: bool = False


class OpenAICompatibleChatClient:
    """Minimal OpenAI-compatible Chat Completions client."""

    def __init__(self, *, base_url: str, api_key: str, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def create_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            chat_completions_url(self.base_url),
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"LLM request failed with HTTP {exc.code}: {error_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM request failed: {exc.reason}") from exc

        data = json.loads(body)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("LLM response did not contain choices[0].message.content") from exc
        if not isinstance(content, str):
            raise ValueError("LLM response content was not a string")
        return content


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rank enriched papers by LLM relevance")
    parser.add_argument("--input", default="related_works_enriched.csv", help="Input enriched CSV file path")
    parser.add_argument("--project", default=None, help="Project name or path; reads enriched CSV and writes to exports/")
    parser.add_argument("--question", default=None, help="Research question or topic description")
    parser.add_argument("--question-file", default=None, help="File containing the research question or topic description")
    parser.add_argument("--abstract-file", default=None, help="File containing a target paper abstract or proposal")
    parser.add_argument("--output", default=None, help="Output ranked CSV path")
    parser.add_argument("--jsonl-output", default=None, help="Output JSONL audit path")
    parser.add_argument("--manifest-output", default=None, help="Output rank manifest path")
    parser.add_argument("--top", type=int, default=0, help="Keep only the top N papers in the ranking CSV")
    parser.add_argument("--limit", type=int, default=0, help="Only rank the first N rows; useful for smoke tests")
    parser.add_argument("--update-enriched", action="store_true", help="Write relevance fields back to the enriched CSV")
    parser.add_argument("--dry-run", action="store_true", help="Print the ranking plan without calling the LLM or writing files")
    parser.add_argument("--llm-provider", default=None, help="Provider label for the OpenAI-compatible endpoint")
    parser.add_argument("--llm-model", default=None, help=f"LLM model name (default: {DEFAULT_LLM_MODEL})")
    parser.add_argument("--llm-base-url", default=None, help=f"OpenAI-compatible base URL (default: {DEFAULT_LLM_BASE_URL})")
    parser.add_argument("--llm-api-key", default=None, help="LLM API key; prefer environment variables for normal use")
    parser.add_argument("--llm-api-key-env", default=None, help=f"Environment variable containing the API key (default: {DEFAULT_LLM_API_KEY_ENV})")
    parser.add_argument("--temperature", type=float, default=None, help=f"LLM temperature (default: {DEFAULT_TEMPERATURE})")
    parser.add_argument("--max-tokens", type=int, default=None, help=f"Max output tokens per paper (default: {DEFAULT_MAX_TOKENS})")
    parser.add_argument("--timeout", type=float, default=None, help=f"HTTP timeout seconds (default: {DEFAULT_TIMEOUT_SECONDS})")

    args = parser.parse_args(argv)

    input_file = enriched_path(args.project) if args.project else Path(args.input)
    if not input_file.exists():
        print(f"Error: Input file '{input_file}' does not exist.")
        return

    query_text = resolve_query_text(args.question, args.question_file, args.abstract_file)
    if not query_text.strip():
        print("Error: Provide --question, --question-file, or --abstract-file.")
        return

    try:
        llm_config = resolve_llm_config(
            project=args.project,
            provider=args.llm_provider,
            model=args.llm_model,
            base_url=args.llm_base_url,
            api_key=args.llm_api_key,
            api_key_env=args.llm_api_key_env,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout_seconds=args.timeout,
        )
        result = run_ranking(
            input_file=input_file,
            output_file=Path(args.output) if args.output else default_output_path(args.project),
            query_text=query_text,
            llm_config=llm_config,
            project=args.project,
            update_enriched=args.update_enriched,
            top=args.top,
            limit=args.limit,
            dry_run=args.dry_run,
            manifest_output=Path(args.manifest_output) if args.manifest_output else None,
            jsonl_output=Path(args.jsonl_output) if args.jsonl_output else None,
        )
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    if result.dry_run:
        return

    print(f"Ranked {result.processed_rows} papers from {input_file}")
    print(f"Failed rows: {result.failed_rows}")
    if result.output_csv:
        print(f"Wrote: {result.output_csv}")
    if result.jsonl_output:
        print(f"LLM audit JSONL: {result.jsonl_output}")
    if result.manifest_output:
        print(f"Rank manifest: {result.manifest_output}")
    if args.update_enriched:
        print(f"Updated enriched CSV: {input_file}")


def resolve_llm_config(
    *,
    project: str | None,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout_seconds: float | None = None,
    environ: Mapping[str, str] | None = None,
) -> LLMRankingConfig:
    env = os.environ if environ is None else environ
    project_llm = project_llm_config(project)

    resolved_provider = first_present(provider, env.get("LLM_PROVIDER"), project_llm.get("provider"), DEFAULT_LLM_PROVIDER)
    resolved_model = first_present(model, env.get("LLM_MODEL"), project_llm.get("model"), DEFAULT_LLM_MODEL)
    resolved_base_url = first_present(base_url, env.get("LLM_BASE_URL"), project_llm.get("base_url"), DEFAULT_LLM_BASE_URL)
    resolved_api_key_env = first_present(
        api_key_env,
        env.get("LLM_API_KEY_ENV"),
        project_llm.get("api_key_env"),
        DEFAULT_LLM_API_KEY_ENV,
    )

    resolved_api_key = api_key
    api_key_source = "cli" if api_key else "missing"
    if not resolved_api_key:
        env_value = env.get(str(resolved_api_key_env), "")
        if env_value:
            resolved_api_key = env_value
            api_key_source = f"env:{resolved_api_key_env}"
    if not resolved_api_key and resolved_api_key_env != "LLM_API_KEY":
        env_value = env.get("LLM_API_KEY", "")
        if env_value:
            resolved_api_key = env_value
            api_key_source = "env:LLM_API_KEY"

    resolved_temperature = coerce_float(
        first_present(temperature, env.get("LLM_TEMPERATURE"), project_llm.get("temperature"), DEFAULT_TEMPERATURE),
        "temperature",
    )
    resolved_max_tokens = coerce_positive_int(
        first_present(max_tokens, env.get("LLM_MAX_TOKENS"), project_llm.get("max_tokens"), DEFAULT_MAX_TOKENS),
        "max_tokens",
    )
    resolved_timeout = coerce_float(
        first_present(timeout_seconds, env.get("LLM_TIMEOUT"), project_llm.get("timeout_seconds"), DEFAULT_TIMEOUT_SECONDS),
        "timeout",
    )
    if resolved_timeout <= 0:
        raise ValueError("timeout must be greater than 0")

    return LLMRankingConfig(
        provider=str(resolved_provider),
        model=str(resolved_model),
        base_url=str(resolved_base_url),
        api_key=resolved_api_key,
        api_key_env=str(resolved_api_key_env),
        api_key_source=api_key_source,
        temperature=resolved_temperature,
        max_tokens=resolved_max_tokens,
        timeout_seconds=resolved_timeout,
    )


def project_llm_config(project: str | None) -> dict[str, Any]:
    config = load_project_config(project)
    llm_config = config.get("llm", {})
    if llm_config is None:
        return {}
    if not isinstance(llm_config, dict):
        raise ValueError("project.yaml llm must be a mapping")
    return llm_config


def run_ranking(
    *,
    input_file: str | Path,
    output_file: str | Path,
    query_text: str,
    llm_config: LLMRankingConfig,
    project: str | None = None,
    update_enriched: bool = False,
    top: int = 0,
    limit: int = 0,
    dry_run: bool = False,
    manifest_output: str | Path | None = None,
    jsonl_output: str | Path | None = None,
    client: Any | None = None,
    run_timestamp: str | None = None,
    show_progress: bool | None = None,
) -> RankingRunResult:
    input_path = Path(input_file)

    output_path = Path(output_file)
    papers = read_papers(input_path)
    if not papers:
        raise ValueError(f"No papers found in {input_path}.")
    if top < 0:
        raise ValueError("top must be greater than or equal to 0")
    if limit < 0:
        raise ValueError("limit must be greater than or equal to 0")

    selected = papers[:limit] if limit > 0 else papers
    timestamp = run_timestamp or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    resolved_jsonl_output = Path(jsonl_output) if jsonl_output else output_path.parent / f"llm_rank_run_{timestamp}.jsonl"
    resolved_manifest_output = Path(manifest_output) if manifest_output else output_path.parent / f"rank_run_{timestamp}.json"

    if dry_run:
        print_dry_run(
            input_path=input_path,
            output_path=output_path,
            jsonl_output=resolved_jsonl_output,
            manifest_output=resolved_manifest_output,
            total_rows=len(papers),
            selected_rows=len(selected),
            query_text=query_text,
            llm_config=llm_config,
        )
        return RankingRunResult(None, None, None, 0, 0, dry_run=True)

    if not llm_config.api_key and client is None:
        raise ValueError(
            f"Missing LLM API key. Pass --llm-api-key or set {llm_config.api_key_env}."
        )

    real_client = client is None
    if client is None:
        client = OpenAICompatibleChatClient(
            base_url=llm_config.base_url,
            api_key=str(llm_config.api_key),
            timeout_seconds=llm_config.timeout_seconds,
        )

    if show_progress is None:
        # Auto-enable only for real runs against a live endpoint when stderr is
        # an interactive terminal; stays quiet under test/pipe redirection.
        show_progress = real_client and sys.stderr.isatty()

    started_at = now_iso()
    ranked, audit_records = rank_papers(
        selected,
        query_text,
        client=client,
        llm_config=llm_config,
        show_progress=show_progress,
    )

    output_rows = ranked[:top] if top > 0 else ranked

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_papers(output_path, output_rows)

    resolved_jsonl_output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(resolved_jsonl_output, audit_records)

    if update_enriched:
        write_papers(input_path, restore_original_order(papers, ranked))

    failed_rows = sum(1 for record in audit_records if record.get("error"))
    manifest = build_manifest(
        project=project,
        input_path=input_path,
        output_path=output_path,
        jsonl_path=resolved_jsonl_output,
        query_text=query_text,
        llm_config=llm_config,
        total_rows=len(papers),
        selected_rows=len(selected),
        processed_rows=len(ranked),
        failed_rows=failed_rows,
        ranked_rows=ranked,
        top=top,
        limit=limit,
        update_enriched=update_enriched,
        started_at=started_at,
        finished_at=now_iso(),
    )
    resolved_manifest_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_manifest_output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return RankingRunResult(
        output_csv=output_path,
        jsonl_output=resolved_jsonl_output,
        manifest_output=resolved_manifest_output,
        processed_rows=len(ranked),
        failed_rows=failed_rows,
    )


def rank_papers(
    papers: list[dict[str, str]],
    query_text: str,
    *,
    client: Any,
    llm_config: LLMRankingConfig,
    show_progress: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    ranked = []
    audit_records = []

    total = len(papers)
    progress = ProgressReporter(total, enabled=show_progress)
    failed = 0

    for original_index, paper in enumerate(papers):
        payload = paper_payload(paper, original_index=original_index)
        messages = ranking_messages(query_text, payload)
        raw_response = ""
        error = ""

        try:
            raw_response = call_llm_with_retries(
                client=client,
                model=llm_config.model,
                messages=messages,
                temperature=llm_config.temperature,
                max_tokens=llm_config.max_tokens,
            )
            parsed = parse_ranking_response(raw_response)
        except Exception as exc:  # noqa: BLE001 - failures are recorded per paper.
            error = str(exc)
            parsed = failure_ranking(error)

        row = dict(paper)
        row.update(ranking_fields(parsed, query_text=query_text, model=llm_config.model))
        row["_original_index"] = str(original_index)
        ranked.append(row)
        audit_records.append(
            {
                "paper_index": original_index,
                "paper_id": paper_identity(paper),
                "title": field_value(paper, "title"),
                "input": payload,
                "response": raw_response,
                "parsed": parsed,
                "error": error or None,
                "model": llm_config.model,
                "created_at": now_iso(),
            }
        )

        if error:
            failed += 1
        progress.update(failed=failed)

    progress.close()

    ranked.sort(key=ranking_sort_key)
    for rank, paper in enumerate(ranked, 1):
        paper["relevance_rank"] = str(rank)
        paper.pop("_original_index", None)

    return ranked, audit_records


class ProgressReporter:
    """Lightweight single-line progress bar rendered to stderr.

    Writes to stderr so it never interferes with stdout that other tools or
    tests may capture. Silently no-ops when disabled or when there is nothing
    to report.
    """

    def __init__(self, total: int, *, enabled: bool, stream: Any | None = None) -> None:
        self.total = total
        self.enabled = enabled and total > 0
        self.stream = stream if stream is not None else sys.stderr
        self.count = 0
        self.started = time.monotonic()

    def update(self, *, failed: int = 0) -> None:
        if not self.enabled:
            return
        self.count += 1
        elapsed = max(time.monotonic() - self.started, 1e-9)
        rate = self.count / elapsed
        remaining = self.total - self.count
        eta = remaining / rate if rate > 0 else 0.0
        pct = self.count / self.total * 100
        bar_width = 24
        filled = int(bar_width * self.count / self.total)
        bar = "#" * filled + "-" * (bar_width - filled)
        line = (
            f"\rRanking [{bar}] {self.count}/{self.total} "
            f"({pct:5.1f}%) failed={failed} "
            f"{rate:0.2f} paper/s ETA {format_duration(eta)}"
        )
        self.stream.write(line)
        self.stream.flush()

    def close(self) -> None:
        if not self.enabled:
            return
        self.stream.write("\n")
        self.stream.flush()


def format_duration(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"



def call_llm_with_retries(
    *,
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    retries: int = 2,
) -> str:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return client.create_chat_completion(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - retried and then surfaced.
            last_error = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(str(last_error))


def ranking_messages(query_text: str, payload: dict[str, str]) -> list[dict[str, str]]:
    schema = {
        "relevance_score": "integer 0-100",
        "relevance_label": "one of: high, medium, low, irrelevant",
        "decision": "one of: include, maybe, exclude",
        "confidence": "integer 0-100",
        "relevance_reason": "short explanation grounded in the supplied metadata",
        "matched_aspects": ["specific matching topic/scenario aspects"],
        "missing_information": ["information that would improve the judgment, or empty list"],
    }
    return [
        {
            "role": "system",
            "content": (
                "You are an expert academic reviewer ranking papers for a related-work review. "
                "Use only the supplied metadata. If the title and abstract are insufficient, lower confidence and "
                "state the missing information. Return one strict JSON object only."
            ),
        },
        {
            "role": "user",
            "content": (
                "Research topic or scenario:\n"
                f"{query_text.strip()}\n\n"
                "Paper metadata JSON:\n"
                f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
                "Return JSON with this schema:\n"
                f"{json.dumps(schema, ensure_ascii=False)}"
            ),
        },
    ]


def parse_ranking_response(text: str) -> dict[str, object]:
    data = json.loads(extract_json_object(text))
    if not isinstance(data, dict):
        raise ValueError("LLM ranking response must be a JSON object")

    score = clamp_int(data.get("relevance_score"), 0, 100, default=0)
    confidence = clamp_int(data.get("confidence"), 0, 100, default=0)
    label = normalized_label(data.get("relevance_label"), score)
    decision = normalized_decision(data.get("decision"), score)

    return {
        "relevance_score": score,
        "relevance_label": label,
        "decision": decision,
        "confidence": confidence,
        "relevance_reason": clean_text(data.get("relevance_reason")),
        "matched_aspects": normalize_list(data.get("matched_aspects")),
        "missing_information": normalize_list(data.get("missing_information")),
    }


def extract_json_object(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("LLM response did not contain a JSON object")
    return stripped[start : end + 1]


def ranking_fields(parsed: dict[str, object], *, query_text: str, model: str) -> dict[str, str]:
    reason = clean_text(parsed.get("relevance_reason"))
    return {
        "relevance_rank": "",
        "relevance_score": str(clamp_int(parsed.get("relevance_score"), 0, 100, default=0)),
        "relevance_label": normalized_label(parsed.get("relevance_label"), clamp_int(parsed.get("relevance_score"), 0, 100, default=0)),
        "decision": normalized_decision(parsed.get("decision"), clamp_int(parsed.get("relevance_score"), 0, 100, default=0)),
        "confidence": str(clamp_int(parsed.get("confidence"), 0, 100, default=0)),
        "relevance_reason": reason,
        "matched_aspects": join_items(parsed.get("matched_aspects")),
        "missing_information": join_items(parsed.get("missing_information")),
        "ranking_query": compact_query(query_text),
        "ranking_model": model,
        "relevance_rationale": reason,
    }


def failure_ranking(error: str) -> dict[str, object]:
    return {
        "relevance_score": 0,
        "relevance_label": "irrelevant",
        "decision": "exclude",
        "confidence": 0,
        "relevance_reason": f"LLM ranking failed: {error}",
        "matched_aspects": [],
        "missing_information": ["LLM response unavailable"],
    }


def paper_payload(paper: dict[str, str], *, original_index: int) -> dict[str, str]:
    payload = {
        "paper_index": str(original_index),
        "paper_id": paper_identity(paper),
    }
    for field in PAPER_CONTEXT_FIELDS:
        text = field_value(paper, field)
        if field == "abstract" and len(text) > MAX_ABSTRACT_CHARS:
            text = text[:MAX_ABSTRACT_CHARS].rstrip() + "..."
        payload[field] = text
    return payload


def restore_original_order(original_papers: list[dict[str, str]], ranked: list[dict[str, str]]) -> list[dict[str, str]]:
    by_identity = {paper_identity(row): row for row in ranked}
    restored = []
    for paper in original_papers:
        restored.append(by_identity.get(paper_identity(paper), paper))
    return restored


def paper_identity(paper: dict[str, str]) -> str:
    for field in ("dedup_key", "doi", "arxiv_id", "semantic_scholar_id", "openalex_id", "link", "title"):
        value = paper.get(field)
        if not is_missing(value):
            return f"{field}:{value}"
    return str(id(paper))


def read_papers(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as csvfile:
        return [dict(row) for row in csv.DictReader(csvfile)]


def write_papers(path: str | Path, papers: list[dict[str, str]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ranked_fieldnames(papers)
    with open(path, "w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(papers)


def write_jsonl(path: str | Path, records: list[dict[str, object]]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_manifest(
    *,
    project: str | None,
    input_path: Path,
    output_path: Path,
    jsonl_path: Path,
    query_text: str,
    llm_config: LLMRankingConfig,
    total_rows: int,
    selected_rows: int,
    processed_rows: int,
    failed_rows: int,
    ranked_rows: list[dict[str, str]],
    top: int,
    limit: int,
    update_enriched: bool,
    started_at: str,
    finished_at: str,
) -> dict[str, object]:
    confidences = [clamp_int(row.get("confidence"), 0, 100, default=0) for row in ranked_rows]
    return {
        "step": "Step 6",
        "mode": "llm",
        "project": project,
        "input_csv": str(input_path),
        "output_csv": str(output_path),
        "jsonl_output": str(jsonl_path),
        "ranking_query": compact_query(query_text, limit=1000),
        "llm": llm_config.public_dict(),
        "total_input_rows": total_rows,
        "selected_rows": selected_rows,
        "processed_rows": processed_rows,
        "failed_rows": failed_rows,
        "top": top,
        "limit": limit,
        "update_enriched": update_enriched,
        "label_counts": dict(Counter(row.get("relevance_label", "") for row in ranked_rows)),
        "decision_counts": dict(Counter(row.get("decision", "") for row in ranked_rows)),
        "average_confidence": round(sum(confidences) / len(confidences), 2) if confidences else 0,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def print_dry_run(
    *,
    input_path: Path,
    output_path: Path,
    jsonl_output: Path,
    manifest_output: Path,
    total_rows: int,
    selected_rows: int,
    query_text: str,
    llm_config: LLMRankingConfig,
) -> None:
    print("Dry run: no LLM requests will be sent and no files will be written.")
    print(f"Input CSV: {input_path}")
    print(f"Output CSV: {output_path}")
    print(f"LLM audit JSONL: {jsonl_output}")
    print(f"Rank manifest: {manifest_output}")
    print(f"Papers to rank: {selected_rows}/{total_rows}")
    print(f"Ranking query: {compact_query(query_text)}")
    print(f"Provider: {llm_config.provider}")
    print(f"Model: {llm_config.model}")
    print(f"Base URL: {llm_config.base_url}")
    print(f"API key env: {llm_config.api_key_env}")


def resolve_query_text(question: str | None, question_file: str | None, abstract_file: str | None) -> str:
    parts = []
    if question:
        parts.append(question)
    for path in (question_file, abstract_file):
        if path:
            parts.append(Path(path).read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def default_output_path(project: str | None) -> Path:
    if project:
        return ranking_path(project)
    return Path("exports") / "relevance_ranking.csv"


def chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def ranking_sort_key(paper: dict[str, str]) -> tuple[int, int, int]:
    return (
        -clamp_int(paper.get("relevance_score"), 0, 100, default=0),
        -clamp_int(paper.get("confidence"), 0, 100, default=0),
        int(paper.get("_original_index", "0") or 0),
    )


def ranked_fieldnames(papers: list[dict[str, str]]) -> list[str]:
    seen = set()
    ordered = []

    for field in [*RANKING_FIELDS, *base_fieldnames()]:
        if field not in seen:
            ordered.append(field)
            seen.add(field)

    extras = sorted({field for paper in papers for field in paper.keys()} - seen)
    return [*ordered, *extras]


def base_fieldnames() -> list[str]:
    return [
        "title",
        "year",
        "authors",
        "publisher",
        "doi",
        "arxiv_id",
        "semantic_scholar_id",
        "openalex_id",
        "link",
        "pdf_url",
        "metadata_source",
        "abstract",
    ]


def first_present(*values: object) -> object:
    for value in values:
        if not is_missing(value):
            return value
    return ""


def field_value(paper: dict[str, str], field: str) -> str:
    value = paper.get(field)
    if is_missing(value):
        return ""
    return str(value).strip()


def clean_text(value: object) -> str:
    if is_missing(value):
        return ""
    return " ".join(str(value).split())


def normalize_list(value: object) -> list[str]:
    if is_missing(value):
        return []
    if isinstance(value, list):
        return [clean_text(item) for item in value if not is_missing(item)]
    return [clean_text(value)]


def join_items(value: object) -> str:
    return "; ".join(normalize_list(value))


def clamp_int(value: object, minimum: int, maximum: int, *, default: int) -> int:
    try:
        number = int(round(float(str(value).strip())))
    except (TypeError, ValueError):
        number = default
    return max(minimum, min(maximum, number))


def coerce_positive_int(value: object, field: str) -> int:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if number <= 0:
        raise ValueError(f"{field} must be greater than 0")
    return number


def coerce_float(value: object, field: str) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number") from exc


def normalized_label(value: object, score: int) -> str:
    label = clean_text(value).lower().replace(" ", "_")
    if label in ALLOWED_LABELS:
        return label
    return label_for_score(score)


def label_for_score(score: int) -> str:
    if score >= 75:
        return "high"
    if score >= 50:
        return "medium"
    if score >= 25:
        return "low"
    return "irrelevant"


def normalized_decision(value: object, score: int) -> str:
    decision = clean_text(value).lower().replace(" ", "_")
    if decision in ALLOWED_DECISIONS:
        return decision
    return decision_for_score(score)


def decision_for_score(score: int) -> str:
    if score >= 75:
        return "include"
    if score >= 50:
        return "maybe"
    return "exclude"


def compact_query(query_text: str, limit: int = 300) -> str:
    compact = " ".join(query_text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "..."


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


if __name__ == "__main__":
    main()
