#!/usr/bin/env python3
"""Generate a local QA report for a completed related-work project."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .project import CANDIDATES_FILENAME, ENRICHED_FILENAME, RANKING_FILENAME, project_path
from .records import is_missing


DEFAULT_REPORT_FILENAME = "project_report.md"
DEFAULT_TARGET_COUNT = 200

CHECKS = [
    ("Step 1 Project metadata", "project.yaml", True),
    ("Step 1 Query config", "queries.yaml", True),
    ("Step 2 Raw search CSV", "raw/*.csv", False),
    ("Step 2 Search manifest", "raw/search_run_*.json", False),
    ("Step 3 Merged candidates", f"merged/{CANDIDATES_FILENAME}", True),
    ("Step 3 Merge manifest", "merged/merge_run_*.json", False),
    ("Step 4 Enriched data", f"enriched/{ENRICHED_FILENAME}", True),
    ("Step 4 Enrich manifest", "enriched/enrich_run_*.json", False),
    ("Step 5 Re-enrich manifest", "enriched/re_enrich_run_*.json", False),
    ("Step 6 Ranking CSV", f"exports/{RANKING_FILENAME}", False),
    ("Step 6 LLM audit JSONL", "exports/llm_rank_run_*.jsonl", False),
    ("Step 6 Rank manifest", "exports/rank_run_*.json", False),
    ("Step 7 Markdown export", "exports/related_works.md", False),
    ("Step 7 BibTeX export", "exports/references.bib", False),
    ("Step 7 Matrix export", "exports/literature_matrix.csv", False),
]

METADATA_FIELDS = [
    "abstract",
    "pdf_url",
    "doi",
    "arxiv_id",
    "semantic_scholar_id",
    "openalex_id",
    "authors",
    "year",
]

MANIFEST_PATTERNS = [
    ("Step 2 Search", "raw/search_run_*.json"),
    ("Step 3 Merge", "merged/merge_run_*.json"),
    ("Step 4 Enrich", "enriched/enrich_run_*.json"),
    ("Step 5 Re-enrich", "enriched/re_enrich_run_*.json"),
    ("Step 6 Rank", "exports/rank_run_*.json"),
]


@dataclass(frozen=True)
class QAResult:
    report_path: Path
    status: str
    warnings: list[str]
    errors: list[str]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a project QA report")
    parser.add_argument("--project", required=True, help="Project name or path")
    parser.add_argument("--target-count", type=int, default=DEFAULT_TARGET_COUNT, help="Expected paper count")
    parser.add_argument("--output", default=None, help="Output project report path")

    args = parser.parse_args()

    try:
        result = run_qa(args.project, target_count=args.target_count, output=args.output)
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    print(f"QA status: {result.status}")
    print(f"Warnings: {len(result.warnings)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Wrote: {result.report_path}")


def run_qa(project: str, *, target_count: int = DEFAULT_TARGET_COUNT, output: str | Path | None = None) -> QAResult:
    if target_count <= 0:
        raise ValueError("--target-count must be greater than 0")

    root = project_path(project)
    if not root.exists():
        raise ValueError(f"Project does not exist: {root}")

    output_path = Path(output) if output else root / "exports" / DEFAULT_REPORT_FILENAME
    file_checks = build_file_checks(root)
    row_counts = build_row_counts(root, target_count)
    enriched_rows = read_csv_rows(root / "enriched" / ENRICHED_FILENAME)
    ranking_rows = ranking_source_rows(root, enriched_rows)
    metadata_coverage = build_metadata_coverage(enriched_rows)
    ranking_summary = build_ranking_summary(root, ranking_rows)
    traceability = build_traceability(root)
    warnings, errors = collect_issues(
        file_checks=file_checks,
        row_counts=row_counts,
        metadata_coverage=metadata_coverage,
        ranking_summary=ranking_summary,
    )
    status = overall_status(warnings, errors)

    report = render_report(
        project=project,
        root=root,
        target_count=target_count,
        status=status,
        warnings=warnings,
        errors=errors,
        file_checks=file_checks,
        row_counts=row_counts,
        metadata_coverage=metadata_coverage,
        ranking_summary=ranking_summary,
        traceability=traceability,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return QAResult(report_path=output_path, status=status, warnings=warnings, errors=errors)


def build_file_checks(root: Path) -> list[dict[str, object]]:
    checks = []
    for label, pattern, critical in CHECKS:
        matches = sorted(root.glob(pattern))
        checks.append(
            {
                "label": label,
                "pattern": pattern,
                "critical": critical,
                "status": "present" if matches else "missing",
                "count": len(matches),
                "latest": str(matches[-1].relative_to(root)) if matches else "",
            }
        )
    return checks


def build_row_counts(root: Path, target_count: int) -> list[dict[str, object]]:
    raw_rows = sum(count_csv_rows(path) or 0 for path in sorted((root / "raw").glob("*.csv")))
    stages = [
        ("raw search rows", raw_rows),
        ("merged candidates", count_csv_rows(root / "merged" / CANDIDATES_FILENAME)),
        ("enriched papers", count_csv_rows(root / "enriched" / ENRICHED_FILENAME)),
        ("ranked papers", count_csv_rows(root / "exports" / RANKING_FILENAME)),
        ("matrix rows", count_csv_rows(root / "exports" / "literature_matrix.csv")),
    ]
    rows = []
    for stage, count in stages:
        if count is None:
            status = "missing"
        elif count >= target_count:
            status = "pass"
        else:
            status = "warning"
        rows.append({"stage": stage, "rows": count, "target": target_count, "status": status})
    return rows


def build_metadata_coverage(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    total = len(rows)
    coverage = []
    for field in METADATA_FIELDS:
        present = sum(1 for row in rows if not is_missing(row.get(field)))
        coverage.append(
            {
                "field": field,
                "present": present,
                "total": total,
                "coverage": percentage(present, total),
            }
        )
    return coverage


def build_ranking_summary(root: Path, rows: list[dict[str, str]]) -> dict[str, object]:
    confidences = [parse_float(row.get("confidence")) for row in rows if not is_missing(row.get("confidence"))]
    jsonl_records = read_jsonl(latest_file(root, "exports/llm_rank_run_*.jsonl"))
    jsonl_failures = sum(1 for record in jsonl_records if record.get("error"))
    row_failures = sum(1 for row in rows if "llm ranking failed" in value(row, "relevance_reason").lower())
    missing_information_count = sum(1 for row in rows if not is_missing(row.get("missing_information")))
    return {
        "total": len(rows),
        "decision_counts": dict(Counter(value(row, "decision") for row in rows if value(row, "decision"))),
        "label_counts": dict(Counter(value(row, "relevance_label") for row in rows if value(row, "relevance_label"))),
        "average_confidence": round(sum(confidences) / len(confidences), 2) if confidences else 0,
        "ranking_failures": max(jsonl_failures, row_failures),
        "missing_information_count": missing_information_count,
    }


def build_traceability(root: Path) -> list[dict[str, str]]:
    rows = []
    for step, pattern in MANIFEST_PATTERNS:
        path = latest_file(root, pattern)
        if path is None:
            rows.append({"step": step, "manifest": "", "started_at": "", "finished_at": "", "metrics": "missing"})
            continue
        data = read_json(path)
        rows.append(
            {
                "step": step,
                "manifest": str(path.relative_to(root)),
                "started_at": str(data.get("started_at", "")),
                "finished_at": str(data.get("finished_at", "")),
                "metrics": manifest_metrics(step, data),
            }
        )
    return rows


def collect_issues(
    *,
    file_checks: list[dict[str, object]],
    row_counts: list[dict[str, object]],
    metadata_coverage: list[dict[str, object]],
    ranking_summary: dict[str, object],
) -> tuple[list[str], list[str]]:
    warnings = []
    errors = []

    for check in file_checks:
        if check["status"] != "missing":
            continue
        message = f"Missing {check['label']} ({check['pattern']})"
        if check["critical"]:
            errors.append(message)
        else:
            warnings.append(message)

    for row in row_counts:
        if row["status"] == "missing":
            warnings.append(f"Missing row count for {row['stage']}")
        elif row["status"] == "warning":
            warnings.append(f"{row['stage']} below target: {row['rows']}/{row['target']}")

    coverage_by_field = {item["field"]: item for item in metadata_coverage}
    for field in ("abstract", "authors", "year"):
        item = coverage_by_field.get(field)
        if item and item["present"] < item["total"]:
            warnings.append(f"Metadata field {field} incomplete: {item['present']}/{item['total']}")

    if int(ranking_summary.get("ranking_failures", 0)) > 0:
        warnings.append(f"LLM ranking failures: {ranking_summary['ranking_failures']}")

    return warnings, errors


def render_report(
    *,
    project: str,
    root: Path,
    target_count: int,
    status: str,
    warnings: list[str],
    errors: list[str],
    file_checks: list[dict[str, object]],
    row_counts: list[dict[str, object]],
    metadata_coverage: list[dict[str, object]],
    ranking_summary: dict[str, object],
    traceability: list[dict[str, str]],
) -> str:
    counts = {row["stage"]: row["rows"] for row in row_counts}
    exports_complete = all(
        check["status"] == "present"
        for check in file_checks
        if str(check["pattern"]).startswith("exports/")
    )
    lines = [
        "# Project QA Report",
        "",
        "## Summary",
        f"Status: {status}",
        f"Project: {project}",
        f"Project path: {root}",
        f"Target papers: {target_count}",
        f"Merged rows: {display_count(counts.get('merged candidates'))}",
        f"Enriched rows: {display_count(counts.get('enriched papers'))}",
        f"Ranked rows: {display_count(counts.get('ranked papers'))}",
        f"Exports: {'complete' if exports_complete else 'incomplete'}",
        f"Warnings: {len(warnings)}",
        f"Errors: {len(errors)}",
        "",
    ]

    lines.extend(render_issue_section("Errors", errors))
    lines.extend(render_issue_section("Warnings", warnings))
    lines.extend(render_file_checklist(file_checks))
    lines.extend(render_row_counts(row_counts))
    lines.extend(render_metadata_coverage(metadata_coverage))
    lines.extend(render_ranking_distribution(ranking_summary))
    lines.extend(render_traceability(traceability))
    return "\n".join(lines).rstrip() + "\n"


def render_issue_section(title: str, issues: list[str]) -> list[str]:
    lines = [f"## {title}"]
    if not issues:
        lines.append("None")
    else:
        lines.extend(f"- {escape_md(issue)}" for issue in issues)
    lines.append("")
    return lines


def render_file_checklist(checks: list[dict[str, object]]) -> list[str]:
    lines = [
        "## File Checklist",
        "| File | Pattern | Status | Count | Latest |",
        "|---|---|---|---:|---|",
    ]
    for check in checks:
        lines.append(
            "| "
            + " | ".join(
                [
                    escape_md(str(check["label"])),
                    f"`{escape_md(str(check['pattern']))}`",
                    escape_md(str(check["status"])),
                    str(check["count"]),
                    escape_md(str(check["latest"])),
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def render_row_counts(rows: list[dict[str, object]]) -> list[str]:
    lines = [
        "## Row Counts",
        "| Stage | Rows | Target | Status |",
        "|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {escape_md(str(row['stage']))} | {display_count(row['rows'])} | {row['target']} | {row['status']} |"
        )
    lines.append("")
    return lines


def render_metadata_coverage(rows: list[dict[str, object]]) -> list[str]:
    lines = [
        "## Metadata Coverage",
        "| Field | Present | Total | Coverage |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| `{row['field']}` | {row['present']} | {row['total']} | {row['coverage']} |")
    lines.append("")
    return lines


def render_ranking_distribution(summary: dict[str, object]) -> list[str]:
    lines = [
        "## Ranking Distribution",
        f"Ranked rows: {summary['total']}",
        f"Average confidence: {summary['average_confidence']}",
        f"LLM ranking failed: {summary['ranking_failures']}",
        f"Rows with missing_information: {summary['missing_information_count']}",
        "",
        "| Field | Value | Count |",
        "|---|---|---:|",
    ]
    for value_, count in sorted(dict(summary["decision_counts"]).items()):
        lines.append(f"| decision | {escape_md(str(value_))} | {count} |")
    for value_, count in sorted(dict(summary["label_counts"]).items()):
        lines.append(f"| relevance_label | {escape_md(str(value_))} | {count} |")
    lines.append("")
    return lines


def render_traceability(rows: list[dict[str, str]]) -> list[str]:
    lines = [
        "## Traceability",
        "| Step | Manifest | Started | Finished | Key Metrics |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    escape_md(row["step"]),
                    escape_md(row["manifest"]),
                    escape_md(row["started_at"]),
                    escape_md(row["finished_at"]),
                    escape_md(row["metrics"]),
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def latest_file(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.glob(pattern))
    return matches[-1] if matches else None


def latest_name(root: Path, pattern: str) -> str:
    path = latest_file(root, pattern)
    return str(path.relative_to(root)) if path else ""


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def count_csv_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    return len(read_csv_rows(path))


def ranking_source_rows(root: Path, enriched_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    ranking_csv = root / "exports" / RANKING_FILENAME
    if ranking_csv.exists():
        return read_csv_rows(ranking_csv)
    return [row for row in enriched_rows if not is_missing(row.get("relevance_score"))]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def read_jsonl(path: Path | str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    path = Path(path)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def manifest_metrics(step: str, data: dict[str, Any]) -> str:
    if not data:
        return "unreadable"
    if step == "Step 2 Search":
        queries = data.get("queries", [])
        returned = sum(int(item.get("returned", 0) or 0) for item in queries if isinstance(item, dict))
        errors = sum(1 for item in queries if isinstance(item, dict) and item.get("error"))
        return f"returned={returned}; errors={errors}"
    if step == "Step 3 Merge":
        return f"unique_rows={data.get('unique_rows', '')}; duplicates_removed={data.get('duplicates_removed', '')}"
    if step == "Step 4 Enrich":
        return f"processed_rows={data.get('processed_rows', '')}; status_counts={compact_json(data.get('status_counts', {}))}"
    if step == "Step 5 Re-enrich":
        return (
            f"selected_rows={data.get('selected_rows', '')}; "
            f"processed_rows={data.get('processed_rows', '')}; changed_rows={data.get('changed_rows', '')}"
        )
    if step == "Step 6 Rank":
        return (
            f"processed_rows={data.get('processed_rows', '')}; failed_rows={data.get('failed_rows', '')}; "
            f"average_confidence={data.get('average_confidence', '')}"
        )
    return ""


def compact_json(value_: object) -> str:
    return json.dumps(value_, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def overall_status(warnings: list[str], errors: list[str]) -> str:
    if errors:
        return "FAIL"
    if warnings:
        return "PASS WITH WARNINGS"
    return "PASS"


def percentage(present: int, total: int) -> str:
    if total <= 0:
        return "0%"
    return f"{present / total * 100:.1f}%"


def display_count(value_: object) -> str:
    return "missing" if value_ is None else str(value_)


def parse_float(value_: object) -> float:
    try:
        return float(str(value_).strip())
    except (TypeError, ValueError):
        return 0.0


def value(row: dict[str, str], field: str) -> str:
    raw = row.get(field, "")
    if is_missing(raw):
        return ""
    return " ".join(str(raw).split())


def escape_md(text: str) -> str:
    return text.replace("\n", " ").replace("\r", " ").replace("|", "\\|")


if __name__ == "__main__":
    main()
