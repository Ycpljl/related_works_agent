#!/usr/bin/env python3
"""Export enriched paper data into writing-oriented formats."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable

from .project import enriched_path, exports_dir
from .records import is_missing


DEFAULT_FILENAMES = {
    "markdown": "related_works.md",
    "bibtex": "references.bib",
    "matrix": "literature_matrix.csv",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export enriched paper data for related-work writing")
    parser.add_argument("--input", default="related_works_enriched.csv", help="Input enriched CSV file path")
    parser.add_argument("--project", default=None, help="Project name or path; reads enriched CSV and writes to exports/")
    parser.add_argument(
        "--format",
        choices=["all", "markdown", "bibtex", "matrix"],
        default="all",
        help="Export format (default: all)",
    )
    parser.add_argument("--output", default=None, help="Output file path for one format, or output directory for --format all")
    parser.add_argument("--abstract-chars", type=int, default=240, help="Maximum abstract characters in markdown tables")

    args = parser.parse_args()

    input_file = enriched_path(args.project) if args.project else Path(args.input)
    if not input_file.exists():
        print(f"Error: Input file '{input_file}' does not exist.")
        return

    papers = read_papers(input_file)
    if not papers:
        print(f"No papers found in {input_file}.")
        return

    outputs = export_papers(
        papers,
        fmt=args.format,
        output=args.output,
        project=args.project,
        abstract_chars=args.abstract_chars,
    )

    print(f"Exported {len(papers)} papers from {input_file}")
    for output in outputs:
        print(f"Wrote: {output}")


def read_papers(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as csvfile:
        return [dict(row) for row in csv.DictReader(csvfile)]


def export_papers(
    papers: list[dict[str, str]],
    *,
    fmt: str,
    output: str | None,
    project: str | None,
    abstract_chars: int,
) -> list[Path]:
    formats = ["markdown", "bibtex", "matrix"] if fmt == "all" else [fmt]
    outputs = []
    export_rows = sort_for_export(papers)

    for export_format in formats:
        output_path = resolve_output_path(export_format, output, project, multiple=fmt == "all")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        content = render_export(export_rows, export_format, abstract_chars=abstract_chars)
        output_path.write_text(content, encoding="utf-8")
        outputs.append(output_path)

    return outputs


def sort_for_export(papers: list[dict[str, str]]) -> list[dict[str, str]]:
    if not any(not is_missing(paper.get("relevance_rank")) for paper in papers):
        return papers

    return sorted(papers, key=relevance_sort_key)


def relevance_sort_key(paper: dict[str, str]) -> tuple[int, float, str]:
    rank = parse_int(value(paper, "relevance_rank"), default=10**9)
    score = parse_float(value(paper, "relevance_score"), default=-1.0)
    return (rank, -score, title_or_untitled(paper).lower())


def resolve_output_path(export_format: str, output: str | None, project: str | None, *, multiple: bool) -> Path:
    if output:
        output_path = Path(output)
        if multiple or output_path.suffix == "":
            return output_path / DEFAULT_FILENAMES[export_format]
        return output_path

    if project:
        return exports_dir(project) / DEFAULT_FILENAMES[export_format]

    return Path("exports") / DEFAULT_FILENAMES[export_format]


def render_export(papers: list[dict[str, str]], export_format: str, *, abstract_chars: int) -> str:
    if export_format == "markdown":
        return render_markdown_table(papers, abstract_chars=abstract_chars)
    if export_format == "bibtex":
        return render_bibtex(papers)
    if export_format == "matrix":
        return render_matrix_csv(papers)
    raise ValueError(f"Unsupported export format: {export_format}")


def render_markdown_table(papers: list[dict[str, str]], *, abstract_chars: int = 240) -> str:
    if any(has_relevance_fields(paper) for paper in papers):
        return render_ranked_markdown_table(papers, abstract_chars=abstract_chars)

    lines = [
        "# Related Works",
        "",
        "| # | Title | Year | Authors | Source | DOI/arXiv | Links | Abstract |",
        "|---:|---|---|---|---|---|---|---|",
    ]

    for index, paper in enumerate(papers, 1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    markdown_link(title_or_untitled(paper), value(paper, "link")),
                    markdown_escape(value(paper, "year")),
                    markdown_escape(short_authors(value(paper, "authors"))),
                    markdown_escape(value(paper, "publisher")),
                    markdown_escape(identifier_label(paper)),
                    link_label(paper),
                    markdown_escape(truncate(value(paper, "abstract"), abstract_chars)),
                ]
            )
            + " |"
        )

    return "\n".join(lines) + "\n"


def render_ranked_markdown_table(papers: list[dict[str, str]], *, abstract_chars: int = 240) -> str:
    lines = [
        "# Related Works",
        "",
        "| # | Rank | Decision | Score | Confidence | Title | Year | Authors | Source | Links | Relevance Reason | Abstract |",
        "|---:|---:|---|---:|---:|---|---|---|---|---|---|---|",
    ]

    for index, paper in enumerate(papers, 1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    markdown_escape(value(paper, "relevance_rank")),
                    markdown_escape(value(paper, "decision")),
                    markdown_escape(value(paper, "relevance_score")),
                    markdown_escape(value(paper, "confidence")),
                    markdown_link(title_or_untitled(paper), value(paper, "link")),
                    markdown_escape(value(paper, "year")),
                    markdown_escape(short_authors(value(paper, "authors"))),
                    markdown_escape(value(paper, "publisher")),
                    link_label(paper),
                    markdown_escape(truncate(relevance_reason(paper), 180)),
                    markdown_escape(truncate(value(paper, "abstract"), abstract_chars)),
                ]
            )
            + " |"
        )

    return "\n".join(lines) + "\n"


def render_bibtex(papers: list[dict[str, str]]) -> str:
    entries = []
    used_keys: set[str] = set()

    for paper in papers:
        key = unique_bibtex_key(paper, used_keys)
        used_keys.add(key)
        entry_type = bibtex_entry_type(paper)
        fields = bibtex_fields(paper)

        body = [f"@{entry_type}{{{key},"]
        for field, field_value in fields:
            body.append(f"  {field} = {{{bibtex_escape(field_value)}}},")
        body[-1] = body[-1].rstrip(",")
        body.append("}")
        entries.append("\n".join(body))

    return "\n\n".join(entries) + "\n"


def render_matrix_csv(papers: list[dict[str, str]]) -> str:
    fieldnames = [
        "title",
        "year",
        "relevance_rank",
        "relevance_score",
        "relevance_label",
        "decision",
        "confidence",
        "matched_aspects",
        "missing_information",
        "authors",
        "publisher",
        "doi",
        "arxiv_id",
        "link",
        "pdf_url",
        "metadata_source",
        "abstract",
        "relevance_reason",
        "research_problem",
        "method",
        "dataset_or_benchmark",
        "key_result",
        "notes",
    ]

    rows = []
    for paper in papers:
        rows.append({field: value(paper, field) for field in fieldnames})

    return csv_string(fieldnames, rows)


def csv_string(fieldnames: list[str], rows: list[dict[str, str]]) -> str:
    from io import StringIO

    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def bibtex_fields(paper: dict[str, str]) -> list[tuple[str, str]]:
    fields = [
        ("title", title_or_untitled(paper)),
        ("author", bibtex_authors(value(paper, "authors"))),
        ("year", value(paper, "year")),
        ("doi", value(paper, "doi")),
        ("url", first_present(value(paper, "pdf_url"), value(paper, "link"))),
    ]

    if not is_missing(paper.get("arxiv_id")):
        fields.extend(
            [
                ("eprint", value(paper, "arxiv_id")),
                ("archivePrefix", "arXiv"),
            ]
        )

    publisher = value(paper, "publisher")
    if publisher:
        fields.append(("note", publisher))

    return [(field, field_value) for field, field_value in fields if not is_missing(field_value)]


def bibtex_entry_type(paper: dict[str, str]) -> str:
    publisher = value(paper, "publisher").lower()
    if any(term in publisher for term in ("conference", "proceedings", "neurips", "icml", "iclr", "acl", "emnlp", "cvpr")):
        return "inproceedings"
    if "arxiv" in publisher or not is_missing(paper.get("arxiv_id")):
        return "misc"
    return "article"


def unique_bibtex_key(paper: dict[str, str], used_keys: set[str]) -> str:
    authors = split_authors(value(paper, "authors"))
    first_author = authors[0].split()[-1] if authors else "paper"
    year = value(paper, "year") or "nd"
    title_word = first_title_word(title_or_untitled(paper))
    base = sanitize_key(f"{first_author}{year}{title_word}") or "paper"
    key = base
    suffix = 2
    while key in used_keys:
        key = f"{base}{suffix}"
        suffix += 1
    return key


def first_title_word(title: str) -> str:
    for word in re.findall(r"[A-Za-z0-9]+", title):
        if word.lower() not in {"a", "an", "the", "and", "of", "for", "to", "in", "on"}:
            return word
    return "paper"


def sanitize_key(value_: str) -> str:
    return re.sub(r"[^A-Za-z0-9:_-]+", "", value_)


def bibtex_authors(authors: str) -> str:
    split = split_authors(authors)
    return " and ".join(split) if split else ""


def split_authors(authors: str) -> list[str]:
    if is_missing(authors):
        return []
    return [part.strip() for part in re.split(r"\s*;\s*", authors) if part.strip()]


def short_authors(authors: str, max_authors: int = 3) -> str:
    split = split_authors(authors)
    if not split:
        return ""
    if len(split) <= max_authors:
        return "; ".join(split)
    return "; ".join(split[:max_authors]) + "; et al."


def identifier_label(paper: dict[str, str]) -> str:
    doi = value(paper, "doi")
    arxiv_id = value(paper, "arxiv_id")
    labels = []
    if doi:
        labels.append(f"DOI: {doi}")
    if arxiv_id:
        labels.append(f"arXiv: {arxiv_id}")
    return "; ".join(labels)


def link_label(paper: dict[str, str]) -> str:
    labels = []
    link = value(paper, "link")
    pdf_url = value(paper, "pdf_url")
    if link:
        labels.append(f"[page]({markdown_escape(link)})")
    if pdf_url:
        labels.append(f"[pdf]({markdown_escape(pdf_url)})")
    return ", ".join(labels)


def has_relevance_fields(paper: dict[str, str]) -> bool:
    return any(
        not is_missing(paper.get(field))
        for field in (
            "relevance_rank",
            "relevance_score",
            "relevance_label",
            "decision",
            "confidence",
            "relevance_reason",
            "relevance_rationale",
        )
    )


def relevance_reason(paper: dict[str, str]) -> str:
    return first_present(value(paper, "relevance_reason"), value(paper, "relevance_rationale"))


def markdown_link(text: str, url: str) -> str:
    escaped = markdown_escape(text)
    if is_missing(url):
        return escaped
    return f"[{escaped}]({url})"


def markdown_escape(value_: str) -> str:
    return value_.replace("\n", " ").replace("\r", " ").replace("|", "\\|")


def bibtex_escape(value_: str) -> str:
    replacements = {
        "\\": "\\textbackslash{}",
        "{": "\\{",
        "}": "\\}",
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
    }
    return "".join(replacements.get(char, char) for char in value_)


def title_or_untitled(paper: dict[str, str]) -> str:
    return value(paper, "title") or "Untitled"


def value(paper: dict[str, str], field: str) -> str:
    raw = paper.get(field, "")
    if is_missing(raw):
        return ""
    return " ".join(str(raw).split())


def first_present(*values: str) -> str:
    return next((item for item in values if not is_missing(item)), "")


def truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return "." * max_chars
    return text[: max_chars - 3].rstrip() + "..."


def parse_int(text: str, *, default: int) -> int:
    try:
        return int(text)
    except (TypeError, ValueError):
        return default


def parse_float(text: str, *, default: float) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return default
