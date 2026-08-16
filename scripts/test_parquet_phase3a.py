from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


RAW_PATH = Path("data/raw/nasdaq_exteral_data.csv")
TMP_DIR = Path("data/processed/_tmp_phase3a_parquet")
REPORT_PATH = Path("docs/phase3a_parquet_feasibility_report.md")
SUMMARY_PATH = Path("docs/phase3a_parquet_feasibility_summary.json")
LOG_PATH = Path("logs/phase3a_parquet_feasibility.log")
TARGET_START = "2015-01-01"
TARGET_END = "2023-12-31"
PHASE2_TARGET_ROWS = 5_971_447

IMPORTANT_COLUMNS = [
    "Date",
    "Article_title",
    "Stock_symbol",
    "Url",
    "Publisher",
    "Author",
    "Article",
    "Lsa_summary",
    "Luhn_summary",
    "Textrank_summary",
    "Lexrank_summary",
]


def configure_csv_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


def configure_logging() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def gib(num_bytes: int | float) -> float:
    return num_bytes / 1024**3


def quoted_csv_row_size(row: list[str]) -> int:
    size = 0
    for value in row:
        needs_quote = any(ch in value for ch in [",", '"', "\r", "\n"])
        field_size = len(value.encode("utf-8", errors="ignore"))
        if needs_quote:
            field_size += 2 + value.count('"')
        size += field_size
    size += max(len(row) - 1, 0)
    size += 2
    return size


def csv_header_size(columns: list[str]) -> int:
    return quoted_csv_row_size(columns)


def safe_remove_temp_files(tmp_dir: Path, workspace: Path) -> list[str]:
    removed = []
    resolved_workspace = workspace.resolve()
    resolved_tmp = tmp_dir.resolve()
    if resolved_workspace not in resolved_tmp.parents and resolved_tmp != resolved_workspace:
        raise RuntimeError(f"Refusing to remove temp files outside workspace: {resolved_tmp}")

    for path in tmp_dir.glob("phase3a_sample_*.parquet"):
        resolved = path.resolve()
        if resolved_workspace not in resolved.parents:
            raise RuntimeError(f"Refusing to remove file outside workspace: {resolved}")
        path.unlink()
        removed.append(str(resolved))

    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()
    return removed


def sample_target_rows(path: Path, sample_size: int, progress_every: int) -> dict:
    configure_csv_limit()
    random.seed(20260813)
    reservoir: list[list[str]] = []
    sample_csv_bytes = 0
    target_rows = 0
    total_rows = 0
    malformed_rows = 0
    year_counts = Counter()
    started = time.monotonic()
    last_log = started

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        columns = next(reader)
        idx = {column: i for i, column in enumerate(columns)}
        if "Date" not in idx:
            raise RuntimeError("Date column not found")

        for row in reader:
            total_rows += 1
            if len(row) != len(columns):
                malformed_rows += 1
                continue

            date_value = row[idx["Date"]].strip()
            date_key = date_value.split()[0] if date_value else ""
            if TARGET_START <= date_key <= TARGET_END:
                target_rows += 1
                year_counts[date_key[:4]] += 1
                if len(reservoir) < sample_size:
                    reservoir.append(row)
                    sample_csv_bytes += quoted_csv_row_size(row)
                else:
                    j = random.randint(0, target_rows - 1)
                    if j < sample_size:
                        sample_csv_bytes -= quoted_csv_row_size(reservoir[j])
                        reservoir[j] = row
                        sample_csv_bytes += quoted_csv_row_size(row)

            if total_rows % progress_every == 0 or time.monotonic() - last_log >= 300:
                logging.info(
                    "Scanned rows=%s, target_rows=%s, sample_rows=%s",
                    f"{total_rows:,}",
                    f"{target_rows:,}",
                    f"{len(reservoir):,}",
                )
                last_log = time.monotonic()

    sample_csv_bytes += csv_header_size(columns)
    return {
        "columns": columns,
        "rows": reservoir,
        "sample_csv_bytes": sample_csv_bytes,
        "total_rows_scanned": total_rows,
        "target_rows": target_rows,
        "malformed_rows": malformed_rows,
        "year_counts": dict(sorted(year_counts.items())),
        "duration_seconds": round(time.monotonic() - started, 2),
    }


def rows_to_table(columns: list[str], rows: list[list[str]]) -> pa.Table:
    arrays = []
    for i, column in enumerate(columns):
        arrays.append(pa.array((row[i] for row in rows), type=pa.string()))
    return pa.Table.from_arrays(arrays, names=columns)


def parquet_test(table: pa.Table, sample_csv_bytes: int, compression: str, tmp_dir: Path) -> dict:
    output = tmp_dir / f"phase3a_sample_{compression}.parquet"
    pq.write_table(
        table,
        output,
        compression=compression,
        use_dictionary=True,
        write_statistics=True,
    )
    size = output.stat().st_size
    read_table = pq.read_table(output)
    schema_columns = read_table.column_names
    missing_important = [col for col in IMPORTANT_COLUMNS if col not in schema_columns]
    return {
        "compression": compression,
        "path": str(output.resolve()),
        "size_bytes": size,
        "size_mib": round(size / 1024**2, 2),
        "compression_ratio_csv_to_parquet": round(sample_csv_bytes / size, 3),
        "read_back_rows": read_table.num_rows,
        "read_back_columns": read_table.num_columns,
        "schema_columns": schema_columns,
        "missing_important_columns": missing_important,
    }


def write_report(summary: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    result_rows = []
    for result in summary["parquet_results"]:
        result_rows.append(
            "| {compression} | {size_mib} MiB | {ratio}x | {estimate_gib} GiB | {remaining_gib} GiB |".format(
                compression=result["compression"],
                size_mib=result["size_mib"],
                ratio=result["compression_ratio_csv_to_parquet"],
                estimate_gib=result["estimated_full_2015_2023_size_gib"],
                remaining_gib=result["estimated_d_free_after_full_dataset_gib"],
            )
        )

    important_status = "All important columns were preserved in the Parquet read-back check."
    for result in summary["parquet_results"]:
        if result["missing_important_columns"]:
            important_status = (
                "Column preservation failed for "
                f"{result['compression']}: {result['missing_important_columns']}"
            )
            break

    best = summary["recommended"]
    report = f"""# Phase 3A Parquet Storage Feasibility Test

## Scope

This was a sample-only Parquet feasibility test. It did not create the full 2015-2023 working dataset, did not run NLP, did not download additional datasets, and did not modify the raw CSV.

## Inputs

- Raw CSV: `{summary['raw_file']['path']}`
- Raw CSV size: `{summary['raw_file']['size_bytes']:,}` bytes (`{summary['raw_file']['size_gib']}` GiB)
- Target period: `{TARGET_START}` through `{TARGET_END}`

## Sample

- Sampling method: streaming reservoir sample of target-period rows
- Rows scanned: `{summary['sample']['total_rows_scanned']:,}`
- Target-period rows found: `{summary['sample']['target_rows']:,}`
- Sample rows: `{summary['sample']['sample_rows']:,}`
- Sample CSV-equivalent size: `{summary['sample']['sample_csv_bytes']:,}` bytes (`{summary['sample']['sample_csv_size_mib']}` MiB)
- Malformed rows: `{summary['sample']['malformed_rows']:,}`
- Scan duration: `{summary['sample']['duration_seconds']}` seconds

## Parquet Results

| Compression | Sample Parquet size | CSV-to-Parquet ratio | Estimated full 2015-2023 size | Estimated D: free after full dataset |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(result_rows)}

## Column Preservation

{important_status}

Preserved columns:

```text
{chr(10).join(summary['columns'])}
```

## Recommendation

- Recommended compression: `{best['compression']}`
- Estimated full 2015-2023 Parquet size: `{best['estimated_full_2015_2023_size_gib']}` GiB
- Estimated D: free after creating full Parquet dataset: `{best['estimated_d_free_after_full_dataset_gib']}` GiB
- Safety conclusion: `{summary['safe_to_proceed']}`

Phase 3 should still write only one processed dataset, validate it thoroughly, and then stop before any raw-file deletion decision.

## Cleanup

- Temporary Parquet files removed: `{len(summary['cleanup']['removed_files'])}`
- Temporary directory remaining: `{summary['cleanup']['tmp_dir_exists_after_cleanup']}`
- Raw CSV unchanged after test: `{summary['raw_file']['unchanged_after_test']}`
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--progress-every", type=int, default=500_000)
    args = parser.parse_args()

    configure_logging()
    workspace = Path.cwd()
    raw_before = {
        "size_bytes": RAW_PATH.stat().st_size,
        "mtime_ns": RAW_PATH.stat().st_mtime_ns,
    }
    d_free_before = shutil.disk_usage("D:\\").free

    logging.info("Starting Phase 3A Parquet feasibility test")
    logging.info("Sample size requested: %s", f"{args.sample_size:,}")
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    sampled = sample_target_rows(RAW_PATH, args.sample_size, args.progress_every)
    table = rows_to_table(sampled["columns"], sampled["rows"])

    parquet_results = []
    for compression in ["snappy", "zstd"]:
        if not pa.Codec.is_available(compression):
            logging.warning("Skipping unavailable codec: %s", compression)
            continue
        result = parquet_test(table, sampled["sample_csv_bytes"], compression, TMP_DIR)
        result["estimated_full_2015_2023_size_bytes"] = int(
            result["size_bytes"] / len(sampled["rows"]) * sampled["target_rows"]
        )
        result["estimated_full_2015_2023_size_gib"] = round(
            gib(result["estimated_full_2015_2023_size_bytes"]), 2
        )
        result["estimated_d_free_after_full_dataset_gib"] = round(
            gib(d_free_before - result["estimated_full_2015_2023_size_bytes"]), 2
        )
        parquet_results.append(result)
        logging.info(
            "%s parquet sample=%s MiB estimate_full=%s GiB",
            compression,
            result["size_mib"],
            result["estimated_full_2015_2023_size_gib"],
        )

    if not parquet_results:
        raise RuntimeError("No Parquet compression codecs were available")

    recommended = min(parquet_results, key=lambda item: item["estimated_full_2015_2023_size_bytes"])
    safe_margin_gib = gib(d_free_before - recommended["estimated_full_2015_2023_size_bytes"])
    safe_to_proceed = (
        "Yes, using Parquet appears safe for full extraction after approval."
        if safe_margin_gib >= 8
        else "Caution: estimated remaining D: space is below the 8 GiB safety reserve."
    )

    removed_files = safe_remove_temp_files(TMP_DIR, workspace)
    raw_after = {
        "size_bytes": RAW_PATH.stat().st_size,
        "mtime_ns": RAW_PATH.stat().st_mtime_ns,
    }

    summary = {
        "raw_file": {
            "path": str(RAW_PATH.resolve()),
            "size_bytes": raw_before["size_bytes"],
            "size_gib": round(gib(raw_before["size_bytes"]), 2),
            "unchanged_after_test": raw_before == raw_after,
        },
        "columns": sampled["columns"],
        "sample": {
            "sample_rows": len(sampled["rows"]),
            "sample_csv_bytes": sampled["sample_csv_bytes"],
            "sample_csv_size_mib": round(sampled["sample_csv_bytes"] / 1024**2, 2),
            "total_rows_scanned": sampled["total_rows_scanned"],
            "target_rows": sampled["target_rows"],
            "phase2_target_rows_reference": PHASE2_TARGET_ROWS,
            "malformed_rows": sampled["malformed_rows"],
            "year_counts": sampled["year_counts"],
            "duration_seconds": sampled["duration_seconds"],
        },
        "disk": {
            "d_free_before_bytes": d_free_before,
            "d_free_before_gib": round(gib(d_free_before), 2),
            "c_free_after_gib": round(gib(shutil.disk_usage("C:\\").free), 2),
            "d_free_after_cleanup_gib": round(gib(shutil.disk_usage("D:\\").free), 2),
        },
        "parquet_results": parquet_results,
        "recommended": recommended,
        "safe_to_proceed": safe_to_proceed,
        "cleanup": {
            "removed_files": removed_files,
            "tmp_dir_exists_after_cleanup": TMP_DIR.exists(),
        },
    }
    write_report(summary)
    logging.info("Wrote %s", REPORT_PATH.resolve())
    logging.info("Wrote %s", SUMMARY_PATH.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
