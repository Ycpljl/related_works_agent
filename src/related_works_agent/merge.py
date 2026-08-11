#!/usr/bin/env python3
"""
CSV Merger Tool
This script merges multiple CSV files from a directory, removes duplicate papers,
and creates a consolidated related_works_candidates.csv file.
"""

import argparse
from collections import Counter
import csv
import datetime
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import List, Dict

from .identifiers import IDENTIFIER_FIELDS, dedup_keys, paper_identifier_fields
from .project import candidates_path, raw_dir
from .records import is_missing


RAW_SEARCH_FILENAME_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*-\d{8}-\d{6}\.csv$")
RAW_SEARCH_REQUIRED_FIELDS = {
    "query_id",
    "query",
    "provider",
    "position",
    "title",
    "link",
    "searched_at",
}
INTERNAL_RAW_FILE_FIELD = "_source_raw_file"
SOURCE_AGGREGATE_FIELDS = [
    "source_query_ids",
    "source_providers",
    "source_positions",
    "source_raw_files",
    "duplicate_count",
]
BASE_FIELDNAMES = [
    "title",
    "link",
    "publisher",
    *IDENTIFIER_FIELDS,
    *SOURCE_AGGREGATE_FIELDS,
    "query_id",
    "query",
    "provider",
    "provider_rank",
    "provider_id",
    "semantic_scholar_id",
    "openalex_id",
    "year",
    "authors",
    "pdf_url",
    "position",
    "snippet",
    "cited_by_count",
    "cited_by_link",
    "result_source",
    "searched_at",
]


@dataclass
class RawReadResult:
    papers: list[Dict] = field(default_factory=list)
    input_files: list[dict] = field(default_factory=list)
    skipped_files: list[dict] = field(default_factory=list)
    scanned_csv_count: int = 0


def read_csv_files(directory: str) -> List[Dict]:
    """Backward-compatible wrapper returning only valid Step 2 raw rows."""
    return read_raw_search_csv_files(directory).papers


def read_raw_search_csv_files(directory: str | Path) -> RawReadResult:
    """
    Read Step 2 raw search CSV files in the specified directory.
    
    Args:
        directory: Path to directory containing CSV files
        
    Returns:
        Raw rows plus input and skipped file metadata
    """
    result = RawReadResult()
    directory_path = Path(directory)
    csv_files = sorted(directory_path.glob("*.csv"))
    result.scanned_csv_count = len(csv_files)
    
    if not csv_files:
        print(f"No CSV files found in directory: {directory}")
        return result
    
    print(f"Found {len(csv_files)} CSV files in directory: {directory}")
    
    for csv_file in csv_files:
        if not is_step2_raw_csv_file(csv_file):
            reason = "filename does not match Step 2 raw search pattern"
            result.skipped_files.append({"path": str(csv_file), "reason": reason})
            print(f"Skipped {csv_file.name}: {reason}")
            continue

        try:
            with open(csv_file, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                missing_fields = sorted(RAW_SEARCH_REQUIRED_FIELDS - set(reader.fieldnames or []))
                if missing_fields:
                    reason = f"missing required raw search fields: {', '.join(missing_fields)}"
                    result.skipped_files.append({"path": str(csv_file), "reason": reason})
                    print(f"Skipped {csv_file.name}: {reason}")
                    continue

                file_papers = []
                for row in reader:
                    row[INTERNAL_RAW_FILE_FIELD] = csv_file.name
                    file_papers.append(row)
                result.papers.extend(file_papers)
                result.input_files.append({"path": str(csv_file), "rows": len(file_papers)})
                print(f"Read {len(file_papers)} papers from {os.path.basename(csv_file)}")
        except Exception as e:
            reason = str(e)
            result.skipped_files.append({"path": str(csv_file), "reason": reason})
            print(f"Error reading file {csv_file}: {e}")
    
    return result


def is_step2_raw_csv_file(path: Path) -> bool:
    return bool(RAW_SEARCH_FILENAME_REGEX.fullmatch(path.name))


def remove_duplicates(papers: List[Dict]) -> tuple[List[Dict], Counter]:
    """
    Remove duplicate papers using DOI, arXiv ID, normalized title, and URL hash.
    
    Args:
        papers: List of paper dictionaries
        
    Returns:
        Deduplicated list of papers and duplicate counts by match basis
    """
    key_to_index: dict[str, int] = {}
    unique_papers = []
    duplicate_counts: Counter = Counter()

    for paper in papers:
        enriched = initialize_source_tracking(with_identifier_fields(paper))
        keys = dedup_keys(enriched)
        match = next(
            ((basis, value, key_to_index[f"{basis}:{value}"]) for basis, value in keys if f"{basis}:{value}" in key_to_index),
            None,
        )

        if match is None:
            unique_papers.append(enriched)
            paper_index = len(unique_papers) - 1
        else:
            match_basis, _match_value, paper_index = match
            duplicate_counts[match_basis] += 1
            aggregate_source_tracking(unique_papers[paper_index], enriched)
            merge_missing_fields(unique_papers[paper_index], enriched)
            merge_best_evidence_fields(unique_papers[paper_index], enriched)
            unique_papers[paper_index].update(paper_identifier_fields(unique_papers[paper_index]))

        for basis, value in dedup_keys(unique_papers[paper_index]):
            key_to_index[f"{basis}:{value}"] = paper_index

    return sort_merged_papers(unique_papers), duplicate_counts


def remove_duplicates_by_title(papers: List[Dict]) -> List[Dict]:
    """Backward-compatible wrapper for the old deduplication function name."""
    unique_papers, _duplicate_counts = remove_duplicates(papers)
    return unique_papers


def with_identifier_fields(paper: Dict) -> Dict:
    enriched = dict(paper)
    enriched.update(paper_identifier_fields(enriched))
    return enriched


def initialize_source_tracking(paper: Dict) -> Dict:
    enriched = dict(paper)
    query_id = str(enriched.get("query_id", "") or "").strip()
    provider = str(enriched.get("provider", "") or "").strip()
    position = str(enriched.get("position", "") or "").strip()
    raw_file = str(enriched.get(INTERNAL_RAW_FILE_FIELD, "") or "").strip()

    enriched["source_query_ids"] = join_unique_values([], [query_id])
    enriched["source_providers"] = join_unique_values([], [provider])
    enriched["source_positions"] = join_unique_values([], [format_source_position(query_id, position)])
    enriched["source_raw_files"] = join_unique_values([], [raw_file])
    enriched["duplicate_count"] = 1
    return enriched


def aggregate_source_tracking(existing: Dict, candidate: Dict) -> None:
    query_id = str(candidate.get("query_id", "") or "").strip()
    provider = str(candidate.get("provider", "") or "").strip()
    position = str(candidate.get("position", "") or "").strip()
    raw_file = str(candidate.get(INTERNAL_RAW_FILE_FIELD, "") or "").strip()

    existing["source_query_ids"] = join_unique_values(split_joined_values(existing.get("source_query_ids")), [query_id])
    existing["source_providers"] = join_unique_values(split_joined_values(existing.get("source_providers")), [provider])
    existing["source_positions"] = join_unique_values(
        split_joined_values(existing.get("source_positions")),
        [format_source_position(query_id, position)],
    )
    existing["source_raw_files"] = join_unique_values(split_joined_values(existing.get("source_raw_files")), [raw_file])
    existing["duplicate_count"] = coerce_int(existing.get("duplicate_count"), default=1) + 1


def merge_missing_fields(existing: Dict, candidate: Dict) -> None:
    for key, value in candidate.items():
        if key == INTERNAL_RAW_FILE_FIELD:
            continue
        if is_missing(existing.get(key)) and not is_missing(value):
            existing[key] = value


def merge_best_evidence_fields(existing: Dict, candidate: Dict) -> None:
    existing_citations = coerce_int(existing.get("cited_by_count"), default=-1)
    candidate_citations = coerce_int(candidate.get("cited_by_count"), default=-1)
    if candidate_citations > existing_citations:
        existing["cited_by_count"] = candidate.get("cited_by_count", "")
        existing["cited_by_link"] = candidate.get("cited_by_link", "")


def split_joined_values(value: object) -> list[str]:
    if is_missing(value):
        return []
    return [part.strip() for part in str(value).split(" | ") if part.strip()]


def join_unique_values(existing: list[str], new_values: list[str]) -> str:
    values: list[str] = []
    seen: set[str] = set()
    for value in [*existing, *new_values]:
        value = str(value or "").strip()
        if value and value not in seen:
            values.append(value)
            seen.add(value)
    return " | ".join(values)


def format_source_position(query_id: str, position: str) -> str:
    if query_id and position:
        return f"{query_id}:{position}"
    return position or query_id


def coerce_int(value: object, default: int = 0) -> int:
    if is_missing(value):
        return default
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def sort_merged_papers(papers: List[Dict]) -> List[Dict]:
    return sorted(
        papers,
        key=lambda paper: (
            -coerce_int(paper.get("duplicate_count")),
            -coerce_int(paper.get("cited_by_count")),
            str(paper.get("title_normalized", "") or ""),
        ),
    )


def export_to_csv(papers: List[Dict], output_file: str = "related_works_candidates.csv") -> str:
    """
    Export papers to CSV file.
    
    Args:
        papers: List of paper dictionaries
        output_file: Output CSV filename
        
    Returns:
        Path to the created CSV file
    """
    if not papers:
        print("No papers to export.")
        return ""
    
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    fieldnames = build_fieldnames(papers)

    # Write to CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction='ignore')
        
        writer.writeheader()
        for paper in papers:
            writer.writerow(paper)
    
    return output_file


def build_fieldnames(papers: List[Dict]) -> List[str]:
    seen = set()
    ordered = []

    for fieldname in BASE_FIELDNAMES:
        if fieldname not in seen:
            ordered.append(fieldname)
            seen.add(fieldname)

    extra_fields = sorted(
        {key for paper in papers for key in paper.keys()}
        - seen
        - {INTERNAL_RAW_FILE_FIELD}
    )
    return [*ordered, *extra_fields]


def run_merge(
    directory: str | Path,
    output_file: str | Path = "related_works_candidates.csv",
    project: str | None = None,
    manifest_output: str | Path | None = None,
    run_timestamp: str | None = None,
) -> Path | None:
    directory_path = Path(directory)
    output_path = Path(output_file)
    run_timestamp = run_timestamp or timestamp_for_filename()
    started_at = utc_now()

    print(f"Merging CSV files from directory: {directory_path}")

    read_result = read_raw_search_csv_files(directory_path)
    manifest = {
        "project": project,
        "raw_directory": str(directory_path),
        "output_csv": None,
        "started_at": started_at,
        "finished_at": None,
        "scanned_csv_count": read_result.scanned_csv_count,
        "input_files": read_result.input_files,
        "skipped_files": read_result.skipped_files,
        "total_raw_rows": len(read_result.papers),
        "unique_rows": 0,
        "duplicates_removed": 0,
        "duplicate_counts_by_basis": {},
    }

    if not read_result.papers:
        print("No valid Step 2 raw search rows found to process.")
        manifest["finished_at"] = utc_now()
        manifest_path = write_merge_manifest(manifest, output_path, manifest_output, run_timestamp)
        print(f"Merge manifest exported to: {manifest_path}")
        return None

    print(f"Total papers before deduplication: {len(read_result.papers)}")
    unique_papers, duplicate_counts = remove_duplicates(read_result.papers)
    print(f"Total papers after deduplication: {len(unique_papers)}")
    if duplicate_counts:
        duplicate_summary = ", ".join(f"{basis}: {count}" for basis, count in sorted(duplicate_counts.items()))
        print(f"Duplicates removed by: {duplicate_summary}")

    output_filename = export_to_csv(unique_papers, str(output_path))
    if output_filename:
        print(f"Merged results exported to: {output_filename}")

    manifest.update(
        {
            "output_csv": output_filename or None,
            "finished_at": utc_now(),
            "unique_rows": len(unique_papers),
            "duplicates_removed": len(read_result.papers) - len(unique_papers),
            "duplicate_counts_by_basis": dict(sorted(duplicate_counts.items())),
        }
    )
    manifest_path = write_merge_manifest(manifest, output_path, manifest_output, run_timestamp)
    print(f"Merge manifest exported to: {manifest_path}")
    return Path(output_filename) if output_filename else None


def write_merge_manifest(
    manifest: Dict,
    output_file: Path,
    manifest_output: str | Path | None,
    run_timestamp: str,
) -> Path:
    manifest_path = Path(manifest_output) if manifest_output else output_file.parent / f"merge_run_{run_timestamp}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def timestamp_for_filename() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def main():
    """Main function to handle command line arguments and execute merging."""
    parser = argparse.ArgumentParser(description='Merge CSV files and deduplicate papers')
    parser.add_argument('-d', '--directory', default=None, help='Directory containing CSV files to merge')
    parser.add_argument('--output', default='related_works_candidates.csv', help='Output CSV file path')
    parser.add_argument('--project', default=None, help='Project name or path; reads raw CSVs and writes merged candidates inside it')
    parser.add_argument('--manifest-output', '--manifest_output', dest='manifest_output', default=None, help='Optional merge manifest JSON path')
    
    args = parser.parse_args()
    
    directory = raw_dir(args.project) if args.project else args.directory
    output = candidates_path(args.project) if args.project else args.output

    if directory is None:
        print("Error: --directory is required unless --project is provided.")
        return

    # Check if directory exists
    if not os.path.isdir(directory):
        print(f"Error: Directory '{directory}' does not exist.")
        return
    
    run_merge(directory, output, project=args.project, manifest_output=args.manifest_output)
        

if __name__ == "__main__":
    main()
