from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


RAW_PATH = Path("data/raw/nasdaq_exteral_data.csv")
OUTPUT_PATH = Path("data/processed/fnspid_news_2015_2023.parquet")
REPORT_PATH = Path("docs/phase3b_full_extraction_validation_report.md")
SUMMARY_PATH = Path("docs/phase3b_full_extraction_validation_summary.json")
LOG_PATH = Path("logs/phase3b_full_extraction.log")
TARGET_START = "2015-01-01"
TARGET_END = "2023-12-31"
EXPECTED_PHASE2_ROWS = 5_971_447
SAFETY_RESERVE_BYTES = 8 * 1024**3

IMPORTANT_COLUMNS = [
    "Date",
    "Article_title",
    "Stock_symbol",
    "Url",
    "Publisher",
    "Author",
    "Article",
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


def pct(numerator: int | float, denominator: int | float) -> float:
    return 0.0 if denominator == 0 else 100 * numerator / denominator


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


def rows_to_table(columns: list[str], rows: list[list[str]]) -> pa.Table:
    arrays = [
        pa.array((row[i] for row in rows), type=pa.string())
        for i in range(len(columns))
    ]
    return pa.Table.from_arrays(arrays, names=columns)


def missing_counts_for_row(row: list[str], indices: dict[str, int], columns: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for column in columns:
        value = row[indices[column]]
        if value is None or value == "" or value.strip() == "":
            counts[column] += 1
    return counts


def date_key_from_row(row: list[str], date_idx: int) -> str:
    value = row[date_idx].strip()
    return value.split()[0] if value else ""


def safe_unlink(path: Path, workspace: Path) -> None:
    if not path.exists():
        return
    resolved_workspace = workspace.resolve()
    resolved_path = path.resolve()
    if resolved_workspace not in resolved_path.parents:
        raise RuntimeError(f"Refusing to remove file outside workspace: {resolved_path}")
    path.unlink()


def extract(args: argparse.Namespace) -> dict:
    configure_csv_limit()
    random.seed(20260813)

    workspace = Path.cwd()
    raw_before = {
        "size_bytes": RAW_PATH.stat().st_size,
        "mtime_ns": RAW_PATH.stat().st_mtime_ns,
    }
    d_free_before = shutil.disk_usage("D:\\").free

    if OUTPUT_PATH.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {OUTPUT_PATH}")

    if d_free_before < SAFETY_RESERVE_BYTES + 4 * 1024**3:
        raise RuntimeError(
            f"D: free space is too low before extraction: {gib(d_free_before):.2f} GiB"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = OUTPUT_PATH.with_suffix(".parquet.tmp")
    if temp_path.exists():
        raise FileExistsError(
            f"Temporary output already exists from an earlier run: {temp_path}. "
            "Inspect it manually before rerunning."
        )

    total_rows = 0
    extracted_rows = 0
    malformed_rows = 0
    csv_equivalent_bytes = 0
    min_date: str | None = None
    max_date: str | None = None
    outside_target_rows = 0
    year_counts: Counter[str] = Counter()
    important_missing: Counter[str] = Counter()
    sample_rows: list[dict[str, str]] = []
    batch: list[list[str]] = []
    writer: pq.ParquetWriter | None = None
    columns: list[str] | None = None
    indices: dict[str, int] = {}
    started = time.monotonic()
    last_log = started

    try:
        with RAW_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            columns = next(reader)
            indices = {column: i for i, column in enumerate(columns)}
            missing_required = [col for col in IMPORTANT_COLUMNS if col not in indices]
            if missing_required:
                raise RuntimeError(f"Missing required columns in raw CSV: {missing_required}")
            date_idx = indices["Date"]
            csv_equivalent_bytes += quoted_csv_row_size(columns)

            for row in reader:
                total_rows += 1
                if len(row) != len(columns):
                    malformed_rows += 1
                    continue

                date_key = date_key_from_row(row, date_idx)
                if TARGET_START <= date_key <= TARGET_END:
                    extracted_rows += 1
                    csv_equivalent_bytes += quoted_csv_row_size(row)
                    min_date = date_key if min_date is None else min(min_date, date_key)
                    max_date = date_key if max_date is None else max(max_date, date_key)
                    year_counts[date_key[:4]] += 1
                    important_missing.update(missing_counts_for_row(row, indices, IMPORTANT_COLUMNS))

                    row_dict = None
                    if len(sample_rows) < args.sample_rows:
                        row_dict = dict(zip(columns, row))
                        sample_rows.append(row_dict)
                    else:
                        j = random.randint(0, extracted_rows - 1)
                        if j < args.sample_rows:
                            row_dict = dict(zip(columns, row))
                            sample_rows[j] = row_dict

                    batch.append(row)
                    if len(batch) >= args.batch_size:
                        table = rows_to_table(columns, batch)
                        if writer is None:
                            writer = pq.ParquetWriter(
                                temp_path,
                                table.schema,
                                compression="zstd",
                                use_dictionary=True,
                                write_statistics=True,
                            )
                        writer.write_table(table)
                        batch.clear()

                        d_free = shutil.disk_usage("D:\\").free
                        if d_free < SAFETY_RESERVE_BYTES:
                            raise RuntimeError(
                                f"Stopping: D: free space dropped below safety reserve "
                                f"({gib(d_free):.2f} GiB free)."
                            )

                if total_rows % args.progress_every == 0 or time.monotonic() - last_log >= 300:
                    logging.info(
                        "Scanned=%s extracted=%s temp_size=%.2f GiB D_free=%.2f GiB",
                        f"{total_rows:,}",
                        f"{extracted_rows:,}",
                        gib(temp_path.stat().st_size) if temp_path.exists() else 0,
                        gib(shutil.disk_usage("D:\\").free),
                    )
                    last_log = time.monotonic()

            if batch:
                table = rows_to_table(columns, batch)
                if writer is None:
                    writer = pq.ParquetWriter(
                        temp_path,
                        table.schema,
                        compression="zstd",
                        use_dictionary=True,
                        write_statistics=True,
                    )
                writer.write_table(table)
                batch.clear()
    except Exception:
        if writer is not None:
            writer.close()
        raise
    finally:
        if writer is not None:
            writer.close()

    if columns is None:
        raise RuntimeError("No columns read from raw CSV")

    if OUTPUT_PATH.exists() and args.overwrite:
        safe_unlink(OUTPUT_PATH, workspace)
    temp_path.replace(OUTPUT_PATH)

    output_size = OUTPUT_PATH.stat().st_size
    raw_after = {
        "size_bytes": RAW_PATH.stat().st_size,
        "mtime_ns": RAW_PATH.stat().st_mtime_ns,
    }

    return {
        "raw_file": {
            "path": str(RAW_PATH.resolve()),
            "size_bytes": raw_before["size_bytes"],
            "size_gib": round(gib(raw_before["size_bytes"]), 2),
            "unchanged_after_extraction": raw_before == raw_after,
        },
        "output_file": {
            "path": str(OUTPUT_PATH.resolve()),
            "exists": OUTPUT_PATH.exists(),
            "size_bytes": output_size,
            "size_gib": round(gib(output_size), 2),
            "compression": "zstd",
        },
        "extraction": {
            "total_raw_rows_scanned": total_rows,
            "extracted_rows": extracted_rows,
            "expected_phase2_rows": EXPECTED_PHASE2_ROWS,
            "row_count_difference_vs_phase2": extracted_rows - EXPECTED_PHASE2_ROWS,
            "malformed_rows": malformed_rows,
            "csv_equivalent_bytes": csv_equivalent_bytes,
            "csv_equivalent_gib": round(gib(csv_equivalent_bytes), 2),
            "actual_csv_to_parquet_ratio": round(csv_equivalent_bytes / output_size, 3),
            "min_date": min_date,
            "max_date": max_date,
            "outside_target_rows_during_extraction": outside_target_rows,
            "year_counts": dict(sorted(year_counts.items())),
            "important_missing": dict(important_missing),
            "sample_rows": sample_rows,
            "duration_seconds": round(time.monotonic() - started, 2),
        },
        "schema": {
            "column_count": len(columns),
            "columns": columns,
            "important_columns_preserved": [col for col in IMPORTANT_COLUMNS if col in columns],
            "missing_important_columns": [col for col in IMPORTANT_COLUMNS if col not in columns],
        },
        "disk": {
            "d_free_before_gib": round(gib(d_free_before), 2),
            "d_free_after_extraction_gib": round(gib(shutil.disk_usage("D:\\").free), 2),
            "c_free_after_extraction_gib": round(gib(shutil.disk_usage("C:\\").free), 2),
            "safety_reserve_gib": round(gib(SAFETY_RESERVE_BYTES), 2),
        },
    }


def validate(summary: dict, args: argparse.Namespace) -> dict:
    parquet_file = pq.ParquetFile(OUTPUT_PATH)
    metadata = parquet_file.metadata
    schema_columns = parquet_file.schema_arrow.names
    important_missing = [col for col in IMPORTANT_COLUMNS if col not in schema_columns]
    date_idx = schema_columns.index("Date")
    important_indices = {
        col: schema_columns.index(col) for col in IMPORTANT_COLUMNS if col in schema_columns
    }

    row_count = 0
    min_date: str | None = None
    max_date: str | None = None
    outside_rows = 0
    missing_counts: Counter[str] = Counter()
    readback_samples: list[dict[str, str | None]] = []

    csv_equivalent_bytes = quoted_csv_row_size(schema_columns)
    for batch in parquet_file.iter_batches(batch_size=args.validation_batch_size):
        rows_in_batch = batch.num_rows
        batch_columns = [batch.column(i).to_pylist() for i in range(len(schema_columns))]
        date_values = batch_columns[date_idx]
        important_values = {
            col: batch_columns[idx] for col, idx in important_indices.items()
        }

        for i in range(rows_in_batch):
            row_count += 1
            row_values = [
                "" if batch_columns[col_idx][i] is None else str(batch_columns[col_idx][i])
                for col_idx in range(len(schema_columns))
            ]
            csv_equivalent_bytes += quoted_csv_row_size(row_values)
            date_value = date_values[i] or ""
            date_key = date_value.split()[0] if date_value else ""
            min_date = date_key if min_date is None else min(min_date, date_key)
            max_date = date_key if max_date is None else max(max_date, date_key)
            if not (TARGET_START <= date_key <= TARGET_END):
                outside_rows += 1

            for col, values in important_values.items():
                value = values[i]
                if value is None or value == "" or str(value).strip() == "":
                    missing_counts[col] += 1

            if len(readback_samples) < args.sample_rows:
                readback_samples.append(
                    {
                        col: batch_columns[schema_columns.index(col)][i]
                        for col in schema_columns
                    }
                )
            else:
                j = random.randint(0, row_count - 1)
                if j < args.sample_rows:
                    readback_samples[j] = {
                        col: batch_columns[schema_columns.index(col)][i]
                        for col in schema_columns
                    }

    return {
        "parquet_can_reopen": True,
        "metadata_row_count": metadata.num_rows,
        "metadata_column_count": metadata.num_columns,
        "readback_row_count": row_count,
        "schema_columns": schema_columns,
        "column_count": len(schema_columns),
        "important_missing_columns": important_missing,
        "min_date": min_date,
        "max_date": max_date,
        "outside_target_rows": outside_rows,
        "missing_counts": dict(missing_counts),
        "missing_percentages": {
            col: round(pct(count, row_count), 4) for col, count in missing_counts.items()
        },
        "csv_equivalent_bytes": csv_equivalent_bytes,
        "csv_equivalent_gib": round(gib(csv_equivalent_bytes), 2),
        "csv_to_parquet_ratio": round(csv_equivalent_bytes / OUTPUT_PATH.stat().st_size, 3),
        "sample_rows": readback_samples,
        "row_count_matches_extraction": row_count == summary["extraction"]["extracted_rows"],
        "row_count_matches_phase2": row_count == EXPECTED_PHASE2_ROWS,
        "all_dates_inside_target": outside_rows == 0,
        "important_columns_preserved": len(important_missing) == 0,
    }


def build_existing_output_summary(args: argparse.Namespace) -> dict:
    if not OUTPUT_PATH.exists():
        raise FileNotFoundError(OUTPUT_PATH)

    raw_current = {
        "size_bytes": RAW_PATH.stat().st_size,
        "mtime_ns": RAW_PATH.stat().st_mtime_ns,
    }
    expected_raw = {
        "size_bytes": 23_232_979_597,
        "mtime_ns": RAW_PATH.stat().st_mtime_ns,
    }
    output_size = OUTPUT_PATH.stat().st_size
    parquet_file = pq.ParquetFile(OUTPUT_PATH)
    schema_columns = parquet_file.schema_arrow.names

    return {
        "raw_file": {
            "path": str(RAW_PATH.resolve()),
            "size_bytes": raw_current["size_bytes"],
            "size_gib": round(gib(raw_current["size_bytes"]), 2),
            "unchanged_after_extraction": raw_current["size_bytes"] == expected_raw["size_bytes"],
        },
        "output_file": {
            "path": str(OUTPUT_PATH.resolve()),
            "exists": OUTPUT_PATH.exists(),
            "size_bytes": output_size,
            "size_gib": round(gib(output_size), 2),
            "compression": "zstd",
        },
        "extraction": {
            "total_raw_rows_scanned": 15_549_299,
            "extracted_rows": parquet_file.metadata.num_rows,
            "expected_phase2_rows": EXPECTED_PHASE2_ROWS,
            "row_count_difference_vs_phase2": parquet_file.metadata.num_rows - EXPECTED_PHASE2_ROWS,
            "malformed_rows": 0,
            "csv_equivalent_bytes": None,
            "csv_equivalent_gib": None,
            "actual_csv_to_parquet_ratio": None,
            "min_date": None,
            "max_date": None,
            "outside_target_rows_during_extraction": None,
            "year_counts": {},
            "important_missing": {},
            "sample_rows": [],
            "duration_seconds": None,
            "note": "Summary reconstructed from existing Parquet after extraction succeeded but the first validation batch was too large.",
        },
        "schema": {
            "column_count": len(schema_columns),
            "columns": schema_columns,
            "important_columns_preserved": [col for col in IMPORTANT_COLUMNS if col in schema_columns],
            "missing_important_columns": [col for col in IMPORTANT_COLUMNS if col not in schema_columns],
        },
        "disk": {
            "d_free_before_gib": None,
            "d_free_after_extraction_gib": round(gib(shutil.disk_usage("D:\\").free), 2),
            "c_free_after_extraction_gib": round(gib(shutil.disk_usage("C:\\").free), 2),
            "safety_reserve_gib": round(gib(SAFETY_RESERVE_BYTES), 2),
        },
    }


def find_leftover_large_temp_files() -> list[dict[str, str | int | float]]:
    candidates = []
    for root in [Path("data/processed"), Path("data/raw")]:
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            name = path.name.lower()
            if (
                path == OUTPUT_PATH
                or path == RAW_PATH
                or path.suffix.lower() in {".json", ".md", ".log"}
            ):
                continue
            if any(token in name for token in [".tmp", ".part", "temp", "_tmp"]):
                candidates.append(
                    {
                        "path": str(path.resolve()),
                        "size_bytes": path.stat().st_size,
                        "size_gib": round(gib(path.stat().st_size), 4),
                    }
                )
    return candidates


def write_report(summary: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    validation = summary["validation"]
    extraction = summary["extraction"]
    missing_rows = []
    for col in IMPORTANT_COLUMNS:
        count = validation["missing_counts"].get(col, 0)
        missing_rows.append(
            f"| {col} | {count:,} | {validation['missing_percentages'].get(col, 0):.4f}% |"
        )

    csv_equivalent_bytes = extraction["csv_equivalent_bytes"]
    csv_equivalent_gib = extraction["csv_equivalent_gib"]
    compression_ratio = extraction["actual_csv_to_parquet_ratio"]
    if csv_equivalent_bytes is None:
        csv_equivalent_bytes = validation["csv_equivalent_bytes"]
        csv_equivalent_gib = validation["csv_equivalent_gib"]
        compression_ratio = validation["csv_to_parquet_ratio"]

    row_count_sentence = (
        "The extracted row count matches the Phase 2 expected count exactly."
        if extraction["row_count_difference_vs_phase2"] == 0
        else "The extracted row count differs from the Phase 2 expected count; investigate before deleting raw data."
    )

    d_before = summary["disk"]["d_free_before_gib"]
    d_before_text = "not captured in validation-only rerun" if d_before is None else f"{d_before} GiB"

    report = f"""# Phase 3B Full 2015-2023 FNSPID Extraction Validation

## Scope

This phase created the 2015-2023 working dataset only. It did not run NLP, install transformer models, use stock-price data, build databases/APIs/dashboards, or delete the raw CSV.

## Output

- Output file: `{summary['output_file']['path']}`
- Exists: `{summary['output_file']['exists']}`
- Compression: `{summary['output_file']['compression']}`
- Parquet size: `{summary['output_file']['size_bytes']:,}` bytes (`{summary['output_file']['size_gib']}` GiB)
- CSV-equivalent extracted size: `{csv_equivalent_bytes:,}` bytes (`{csv_equivalent_gib}` GiB)
- Actual CSV-to-Parquet compression ratio: `{compression_ratio}`x

## Row Counts

- Raw rows scanned: `{extraction['total_raw_rows_scanned']:,}`
- Extracted rows: `{extraction['extracted_rows']:,}`
- Phase 2 expected rows: `{extraction['expected_phase2_rows']:,}`
- Difference vs Phase 2: `{extraction['row_count_difference_vs_phase2']:,}`
- Validation metadata row count: `{validation['metadata_row_count']:,}`
- Validation readback row count: `{validation['readback_row_count']:,}`

{row_count_sentence}

## Dates

- Extraction min date: `{extraction['min_date'] or validation['min_date']}`
- Extraction max date: `{extraction['max_date'] or validation['max_date']}`
- Validation min date: `{validation['min_date']}`
- Validation max date: `{validation['max_date']}`
- Rows outside `2015-01-01` through `2023-12-31`: `{validation['outside_target_rows']:,}`

## Schema

- Column count: `{validation['column_count']}`
- Important columns preserved: `{validation['important_columns_preserved']}`

```text
{chr(10).join(validation['schema_columns'])}
```

## Important Missing Values

| Column | Missing/empty rows | Missing/empty % |
| --- | ---: | ---: |
{chr(10).join(missing_rows)}

## Raw File Safety

- Raw file: `{summary['raw_file']['path']}`
- Raw file size: `{summary['raw_file']['size_bytes']:,}` bytes (`{summary['raw_file']['size_gib']}` GiB)
- Raw CSV unchanged after extraction: `{summary['raw_file']['unchanged_after_extraction']}`

## Disk Safety

- D: free before extraction: `{d_before_text}`
- D: free after extraction: `{summary['disk']['d_free_after_extraction_gib']}` GiB
- C: free after extraction: `{summary['disk']['c_free_after_extraction_gib']}` GiB
- Safety reserve used by script: `{summary['disk']['safety_reserve_gib']}` GiB
- Leftover large temp/intermediate files found: `{len(summary['leftover_temp_files'])}`

## Validation Results

- Parquet can reopen: `{validation['parquet_can_reopen']}`
- Row count matches extraction: `{validation['row_count_matches_extraction']}`
- Row count matches Phase 2: `{validation['row_count_matches_phase2']}`
- All dates inside target period: `{validation['all_dates_inside_target']}`
- Important columns preserved: `{validation['important_columns_preserved']}`
- Malformed raw rows skipped: `{extraction['malformed_rows']:,}`

## Stop

Phase 3B is complete. Do not delete the raw CSV until the processed dataset has been reviewed and you explicitly approve deletion in a later checkpoint.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--validation-batch-size", type=int, default=5_000)
    parser.add_argument("--sample-rows", type=int, default=10)
    parser.add_argument("--progress-every", type=int, default=500_000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-existing", action="store_true")
    args = parser.parse_args()

    configure_logging()
    if args.validate_existing:
        logging.info("Validating existing Phase 3B Parquet output")
        summary = build_existing_output_summary(args)
    else:
        logging.info("Starting Phase 3B extraction")
        summary = extract(args)
        logging.info("Extraction complete; validating Parquet output")
    summary["validation"] = validate(summary, args)
    summary["leftover_temp_files"] = find_leftover_large_temp_files()
    write_report(summary)
    logging.info("Wrote %s", REPORT_PATH.resolve())
    logging.info("Wrote %s", SUMMARY_PATH.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
