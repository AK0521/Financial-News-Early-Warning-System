from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pyarrow as pa
import pyarrow.parquet as pq


SOURCE_PARQUET = Path("data/processed/fnspid_news_2015_2023.parquet")
RAW_CSV = Path("data/raw/nasdaq_exteral_data.csv")
OUTPUT_PARQUET = Path("data/processed/fnspid_news_clean_2015_2023.parquet")
REPORT_DIR = Path("docs/phase3e_clean_dataset")
REPORT_PATH = REPORT_DIR / "phase3e_clean_dataset_report.md"
SUMMARY_PATH = REPORT_DIR / "phase3e_clean_dataset_summary.json"
UNRESOLVED_PATH = REPORT_DIR / "unresolved_company_rows_summary.json"
LOG_PATH = Path("logs/phase3e_clean_dataset.log")

EXPECTED_SOURCE_ROWS = 5_971_447
EXPECTED_SOURCE_BYTES = 4_776_261_318
EXPECTED_RAW_BYTES = 23_232_979_597
TARGET_START = "2015-01-01"
TARGET_END = "2023-12-31"
SAFETY_RESERVE_BYTES = 8 * 1024**3

SOURCE_COLUMNS = [
    "Unnamed: 0",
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

CLEAN_COLUMNS = [
    "event_group_id",
    "article_id",
    "article_datetime",
    "date",
    "stock_symbol",
    "article_title",
    "article_body",
    "text",
    "publisher",
    "author",
    "url",
    "source_row_id",
    "has_article_body",
    "text_length",
]


def setup_logging() -> None:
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
    return 0.0 if denominator == 0 else 100.0 * numerator / denominator


def clean(value: object) -> str:
    return "" if value is None else str(value).strip()


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def date_key(value: str) -> str:
    return value.split()[0] if value else ""


def hash_hex(value: str, prefix: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()[:24]
    return f"{prefix}_{digest}"


def hash_int(value: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=8).digest(),
        "big",
    )


def normalize_title_for_identity(title: str) -> str:
    return normalize_whitespace(title).lower()


def normalize_url(url: str) -> str:
    url = url.strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    if not parts.scheme or not parts.netloc:
        return ""

    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = re.sub(r"/+", "/", parts.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    # Remove common tracking query params but keep substantive query parameters.
    tracking_prefixes = ("utm_",)
    tracking_names = {"fbclid", "gclid", "mc_cid", "mc_eid"}
    kept_query = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        lowered = key.lower()
        if lowered in tracking_names or any(lowered.startswith(prefix) for prefix in tracking_prefixes):
            continue
        kept_query.append((key, value))
    query = urlencode(sorted(kept_query), doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


def article_identity(url: str, publisher: str, title: str, date_value: str) -> tuple[str, str]:
    normalized_url = normalize_url(url)
    if normalized_url:
        return "url", normalized_url
    fallback = "|".join(
        [
            normalize_whitespace(publisher).lower(),
            normalize_title_for_identity(title),
            date_key(date_value),
        ]
    )
    return "fallback_publisher_title_date", fallback


def source_row_id(source_value: str, row_number: int) -> str:
    if source_value:
        return f"fnspid_source_row:{source_value}"
    return f"fnspid_parquet_row:{row_number}"


def make_text(title: str, body: str) -> tuple[str, bool]:
    normalized_title = normalize_whitespace(title)
    normalized_body = normalize_whitespace(body)
    if normalized_body:
        return f"{normalized_title} [SEP] {normalized_body}", True
    return normalized_title, False


def table_from_records(records: list[dict[str, object]]) -> pa.Table:
    arrays = []
    for column in CLEAN_COLUMNS:
        if column == "has_article_body":
            arrays.append(pa.array((record[column] for record in records), type=pa.bool_()))
        elif column == "text_length":
            arrays.append(pa.array((record[column] for record in records), type=pa.int32()))
        else:
            arrays.append(pa.array((record[column] for record in records), type=pa.string()))
    return pa.Table.from_arrays(arrays, names=CLEAN_COLUMNS)


def get_compressions(path: Path) -> set[str]:
    parquet_file = pq.ParquetFile(path)
    compressions: set[str] = set()
    for row_group_idx in range(parquet_file.metadata.num_row_groups):
        row_group = parquet_file.metadata.row_group(row_group_idx)
        for column_idx in range(row_group.num_columns):
            compressions.add(row_group.column(column_idx).compression)
    return compressions


def inspect_source() -> dict[str, object]:
    if not SOURCE_PARQUET.exists():
        raise FileNotFoundError(SOURCE_PARQUET)
    if not RAW_CSV.exists():
        raise FileNotFoundError(RAW_CSV)
    parquet_file = pq.ParquetFile(SOURCE_PARQUET)
    columns = parquet_file.schema_arrow.names
    missing = [column for column in SOURCE_COLUMNS if column not in columns]
    if missing:
        raise RuntimeError(f"Source Parquet is missing expected columns: {missing}")
    if parquet_file.metadata.num_rows != EXPECTED_SOURCE_ROWS:
        raise RuntimeError(
            f"Unexpected source row count: {parquet_file.metadata.num_rows:,}; "
            f"expected {EXPECTED_SOURCE_ROWS:,}"
        )
    return {
        "source_path": str(SOURCE_PARQUET.resolve()),
        "source_size_bytes": SOURCE_PARQUET.stat().st_size,
        "source_mtime_ns": SOURCE_PARQUET.stat().st_mtime_ns,
        "source_rows": parquet_file.metadata.num_rows,
        "source_columns": columns,
        "raw_path": str(RAW_CSV.resolve()),
        "raw_size_bytes": RAW_CSV.stat().st_size,
        "raw_mtime_ns": RAW_CSV.stat().st_mtime_ns,
        "d_free_before_bytes": shutil.disk_usage("D:\\").free,
        "c_free_before_bytes": shutil.disk_usage("C:\\").free,
    }


def build_clean_dataset(args: argparse.Namespace, before: dict[str, object]) -> dict[str, object]:
    if OUTPUT_PARQUET.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_PARQUET}. Refusing to overwrite or delete it."
        )

    d_free = shutil.disk_usage("D:\\").free
    estimated_output_upper_bound = SOURCE_PARQUET.stat().st_size
    if d_free - estimated_output_upper_bound < SAFETY_RESERVE_BYTES:
        raise RuntimeError(
            "D: free space is too low for safe extraction. "
            f"Free={gib(d_free):.2f} GiB, estimated output upper bound="
            f"{gib(estimated_output_upper_bound):.2f} GiB, reserve={gib(SAFETY_RESERVE_BYTES):.2f} GiB"
        )

    temp_path = OUTPUT_PARQUET.with_suffix(".parquet.tmp")
    if temp_path.exists():
        raise FileExistsError(
            f"Temporary output exists from an earlier run: {temp_path}. "
            "Inspect manually before rerunning."
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    parquet = pq.ParquetFile(SOURCE_PARQUET)
    source_columns = parquet.schema_arrow.names

    writer: pq.ParquetWriter | None = None
    seen_article_company: set[int] = set()
    seen_article_ids: set[int] = set()
    article_first_ticker: dict[int, str] = {}
    multi_ticker_articles: set[int] = set()
    unique_symbols: set[str] = set()

    source_rows = 0
    tickered_rows = 0
    unresolved_rows = 0
    clean_rows = 0
    duplicate_article_company_rows = 0
    skipped_empty_title_or_text = 0
    outside_date_rows = 0
    body_present_rows = 0
    title_only_rows = 0
    unresolved_year_counts = Counter()
    unresolved_publisher_counts = Counter()
    clean_year_counts = Counter()
    clean_symbol_counts = Counter()
    text_source_counts = Counter()
    identity_method_counts = Counter()
    sample_records: list[dict[str, object]] = []

    pending: list[dict[str, object]] = []
    started = time.monotonic()
    last_log = started

    try:
        for batch in parquet.iter_batches(batch_size=args.read_batch_size, columns=SOURCE_COLUMNS):
            values = {column: batch.column(i).to_pylist() for i, column in enumerate(SOURCE_COLUMNS)}
            for i in range(batch.num_rows):
                source_rows += 1
                raw_datetime = clean(values["Date"][i])
                dk = date_key(raw_datetime)
                if not (TARGET_START <= dk <= TARGET_END):
                    outside_date_rows += 1

                ticker = clean(values["Stock_symbol"][i]).upper()
                publisher = clean(values["Publisher"][i])
                if not ticker:
                    unresolved_rows += 1
                    unresolved_year_counts[dk[:4] if dk else "missing_date"] += 1
                    unresolved_publisher_counts[publisher if publisher else "[missing]"] += 1
                    continue

                tickered_rows += 1
                title = clean(values["Article_title"][i])
                body = clean(values["Article"][i])
                text, has_body = make_text(title, body)
                if not title or not text:
                    skipped_empty_title_or_text += 1
                    continue

                identity_method, identity_value = article_identity(
                    clean(values["Url"][i]),
                    publisher,
                    title,
                    raw_datetime,
                )
                article_id = hash_hex(identity_value, "art")
                event_group_id = article_id
                article_hash = hash_int(article_id)
                article_company_hash = hash_int(f"{article_id}\x1f{ticker}")
                if article_company_hash in seen_article_company:
                    duplicate_article_company_rows += 1
                    continue

                seen_article_company.add(article_company_hash)
                seen_article_ids.add(article_hash)
                unique_symbols.add(ticker)
                first_ticker = article_first_ticker.get(article_hash)
                if first_ticker is None:
                    article_first_ticker[article_hash] = ticker
                elif first_ticker != ticker:
                    multi_ticker_articles.add(article_hash)

                if has_body:
                    body_present_rows += 1
                    text_source_counts["title_plus_body"] += 1
                else:
                    title_only_rows += 1
                    text_source_counts["title_only"] += 1
                clean_rows += 1
                clean_year_counts[dk[:4]] += 1
                clean_symbol_counts[ticker] += 1
                identity_method_counts[identity_method] += 1

                record = {
                    "event_group_id": event_group_id,
                    "article_id": article_id,
                    "article_datetime": raw_datetime,
                    "date": dk,
                    "stock_symbol": ticker,
                    "article_title": title,
                    "article_body": body,
                    "text": text,
                    "publisher": publisher,
                    "author": clean(values["Author"][i]),
                    "url": clean(values["Url"][i]),
                    "source_row_id": source_row_id(clean(values["Unnamed: 0"][i]), source_rows),
                    "has_article_body": has_body,
                    "text_length": len(text),
                }
                pending.append(record)

                if len(sample_records) < args.sample_rows:
                    sample_records.append(record)
                else:
                    j = random.randint(0, clean_rows - 1)
                    if j < args.sample_rows:
                        sample_records[j] = record

                if len(pending) >= args.write_batch_size:
                    table = table_from_records(pending)
                    if writer is None:
                        writer = pq.ParquetWriter(
                            temp_path,
                            table.schema,
                            compression="zstd",
                            use_dictionary=True,
                            write_statistics=True,
                        )
                    writer.write_table(table)
                    pending.clear()

                    current_free = shutil.disk_usage("D:\\").free
                    if current_free < SAFETY_RESERVE_BYTES:
                        raise RuntimeError(
                            "Stopping because D: free space dropped below safety reserve: "
                            f"{gib(current_free):.2f} GiB"
                        )

            now = time.monotonic()
            if now - last_log >= 120:
                temp_size = temp_path.stat().st_size if temp_path.exists() else 0
                logging.info(
                    "source=%s tickered=%s clean=%s duplicates=%s temp=%.2f GiB D_free=%.2f GiB",
                    f"{source_rows:,}",
                    f"{tickered_rows:,}",
                    f"{clean_rows:,}",
                    f"{duplicate_article_company_rows:,}",
                    gib(temp_size),
                    gib(shutil.disk_usage("D:\\").free),
                )
                last_log = now

        if pending:
            table = table_from_records(pending)
            if writer is None:
                writer = pq.ParquetWriter(
                    temp_path,
                    table.schema,
                    compression="zstd",
                    use_dictionary=True,
                    write_statistics=True,
                )
            writer.write_table(table)
            pending.clear()
    except Exception:
        if writer is not None:
            writer.close()
        raise
    finally:
        if writer is not None:
            writer.close()

    temp_path.replace(OUTPUT_PARQUET)

    return {
        "duration_seconds": round(time.monotonic() - started, 2),
        "source_rows": source_rows,
        "tickered_rows": tickered_rows,
        "unresolved_rows": unresolved_rows,
        "outside_date_rows": outside_date_rows,
        "clean_rows": clean_rows,
        "duplicate_article_company_rows": duplicate_article_company_rows,
        "skipped_empty_title_or_text": skipped_empty_title_or_text,
        "unique_article_ids": len(seen_article_ids),
        "unique_event_groups": len(seen_article_ids),
        "unique_stock_symbols": len(unique_symbols),
        "multi_ticker_article_groups": len(multi_ticker_articles),
        "body_present_rows": body_present_rows,
        "title_only_rows": title_only_rows,
        "text_source_counts": dict(text_source_counts),
        "identity_method_counts": dict(identity_method_counts),
        "clean_year_counts": dict(sorted(clean_year_counts.items())),
        "top_clean_symbols": [
            {"stock_symbol": symbol, "rows": count}
            for symbol, count in clean_symbol_counts.most_common(25)
        ],
        "sample_records": sample_records,
        "unresolved": {
            "total_source_rows": source_rows,
            "rows_with_ticker": tickered_rows,
            "rows_without_ticker": unresolved_rows,
            "percentage_excluded": round(pct(unresolved_rows, source_rows), 4),
            "year_distribution": dict(sorted(unresolved_year_counts.items())),
            "top_publishers": [
                {"publisher": publisher, "rows": count}
                for publisher, count in unresolved_publisher_counts.most_common(25)
            ],
        },
    }


def validate_output(args: argparse.Namespace) -> dict[str, object]:
    parquet = pq.ParquetFile(OUTPUT_PARQUET)
    columns = parquet.schema_arrow.names
    missing_columns = [column for column in CLEAN_COLUMNS if column not in columns]
    compressions = get_compressions(OUTPUT_PARQUET)

    row_count = 0
    min_date: str | None = None
    max_date: str | None = None
    outside_date_rows = 0
    missing_stock_symbol = 0
    missing_title = 0
    missing_text = 0
    text_rule_failures = 0
    duplicate_article_company_rows = 0
    seen_article_company: set[int] = set()
    seen_article_ids: set[int] = set()
    article_first_ticker: dict[int, str] = {}
    multi_ticker_articles: set[int] = set()
    unique_symbols: set[str] = set()
    body_present_rows = 0
    title_only_rows = 0
    source_row_id_missing = 0

    idx = {column: i for i, column in enumerate(columns)}

    for batch in parquet.iter_batches(batch_size=args.validation_batch_size, columns=CLEAN_COLUMNS):
        batch_values = {column: batch.column(i).to_pylist() for i, column in enumerate(CLEAN_COLUMNS)}
        for i in range(batch.num_rows):
            row_count += 1
            article_id = clean(batch_values["article_id"][i])
            ticker = clean(batch_values["stock_symbol"][i])
            title = clean(batch_values["article_title"][i])
            body = clean(batch_values["article_body"][i])
            text = clean(batch_values["text"][i])
            dk = clean(batch_values["date"][i])
            has_body = bool(batch_values["has_article_body"][i])

            if dk:
                min_date = dk if min_date is None else min(min_date, dk)
                max_date = dk if max_date is None else max(max_date, dk)
            if not (TARGET_START <= dk <= TARGET_END):
                outside_date_rows += 1
            if not ticker:
                missing_stock_symbol += 1
            if not title:
                missing_title += 1
            if not text:
                missing_text += 1
            if not clean(batch_values["source_row_id"][i]):
                source_row_id_missing += 1

            expected_text, expected_has_body = make_text(title, body)
            if expected_text != text or expected_has_body != has_body:
                text_rule_failures += 1
            if has_body:
                body_present_rows += 1
            else:
                title_only_rows += 1

            article_company_hash = hash_int(f"{article_id}\x1f{ticker}")
            if article_company_hash in seen_article_company:
                duplicate_article_company_rows += 1
            else:
                seen_article_company.add(article_company_hash)

            article_hash = hash_int(article_id)
            seen_article_ids.add(article_hash)
            unique_symbols.add(ticker)
            first_ticker = article_first_ticker.get(article_hash)
            if first_ticker is None:
                article_first_ticker[article_hash] = ticker
            elif first_ticker != ticker:
                multi_ticker_articles.add(article_hash)

    return {
        "file_exists": OUTPUT_PARQUET.exists(),
        "file_size_bytes": OUTPUT_PARQUET.stat().st_size,
        "file_size_gib": round(gib(OUTPUT_PARQUET.stat().st_size), 4),
        "parquet_opens": True,
        "metadata_row_count": parquet.metadata.num_rows,
        "readback_row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "missing_columns": missing_columns,
        "compressions": sorted(compressions),
        "uses_zstd": compressions == {"ZSTD"},
        "min_date": min_date,
        "max_date": max_date,
        "outside_date_rows": outside_date_rows,
        "missing_stock_symbol": missing_stock_symbol,
        "missing_title": missing_title,
        "missing_text": missing_text,
        "text_rule_failures": text_rule_failures,
        "source_row_id_missing": source_row_id_missing,
        "duplicate_article_id_stock_symbol_rows": duplicate_article_company_rows,
        "unique_article_ids": len(seen_article_ids),
        "unique_event_groups": len(seen_article_ids),
        "unique_stock_symbols": len(unique_symbols),
        "multi_ticker_article_groups": len(multi_ticker_articles),
        "body_present_rows": body_present_rows,
        "title_only_rows": title_only_rows,
    }


def find_large_temp_files() -> list[dict[str, object]]:
    findings = []
    for root in [Path("data/processed"), Path("data/raw")]:
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            lowered = path.name.lower()
            if any(token in lowered for token in [".tmp", ".part", "_tmp", "temp"]):
                findings.append(
                    {
                        "path": str(path.resolve()),
                        "size_bytes": path.stat().st_size,
                        "size_gib": round(gib(path.stat().st_size), 6),
                    }
                )
    return findings


def write_reports(summary: dict[str, object]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    UNRESOLVED_PATH.write_text(
        json.dumps(summary["build"]["unresolved"], indent=2),
        encoding="utf-8",
    )

    build = summary["build"]
    validation = summary["validation"]
    before = summary["before"]
    after = summary["after"]

    row_reduction = build["tickered_rows"] - build["clean_rows"]
    reduction_pct = pct(row_reduction, build["tickered_rows"])
    title_only_pct = pct(build["title_only_rows"], build["clean_rows"])
    body_present_pct = pct(build["body_present_rows"], build["clean_rows"])

    report = f"""# Phase 3E Clean NLP Dataset

## Scope

This phase created the clean NLP-ready article-company dataset only. It did not run sentiment analysis, install NLP models, generate embeddings, use stock-price data, build databases/APIs/dashboards, or delete/modify the raw/source datasets.

## Source

- Source Parquet: `{before['source_path']}`
- Source rows: `{before['source_rows']:,}`
- Source size: `{before['source_size_bytes']:,}` bytes
- Raw CSV: `{before['raw_path']}`
- Raw CSV size: `{before['raw_size_bytes']:,}` bytes

## Output

- Clean Parquet: `{summary['output_path']}`
- Compression: `ZSTD`
- File size: `{validation['file_size_bytes']:,}` bytes (`{validation['file_size_gib']}` GiB)
- Row count: `{validation['readback_row_count']:,}`
- Columns: `{validation['column_count']}`

```text
{chr(10).join(validation['columns'])}
```

## What Was Removed

- Rows without `Stock_symbol`: `{build['unresolved_rows']:,}`
- Repeated article-company rows removed by `article_id + stock_symbol`: `{build['duplicate_article_company_rows']:,}`
- Rows skipped because title/text was empty: `{build['skipped_empty_title_or_text']:,}`

Rows without ticker were not company-matched in this phase. They are summarized in `{UNRESOLVED_PATH}` and excluded from the clean article-company dataset.

## What Was Retained

- One record per article-company pair.
- Multi-ticker articles were preserved as separate records sharing the same `event_group_id`.
- Original title, article body, URL, publisher, author, timestamp, and source-row lineage were retained.

## Article Identity

The deterministic article identity is built as follows:

1. If a valid URL exists, normalize the URL by lowercasing scheme/host, removing fragments, collapsing path slashes, removing common tracking parameters, and sorting remaining query parameters.
2. If URL identity is unavailable, fall back to `publisher + normalized title + article date`.
3. `article_id = art_` plus the first 24 hex characters of SHA-256 over that identity.
4. `event_group_id = article_id`.

This makes records for the same underlying article share the same event id, while allowing multiple ticker records for that article.

Identity methods used:

```json
{json.dumps(build['identity_method_counts'], indent=2)}
```

## Text Construction

The `text` field follows the Phase 3D rule:

- If `Article` body exists: `Article_title + " [SEP] " + Article`
- If body is missing: `Article_title` only
- Repeated whitespace, newlines, and tabs are normalized
- Original title/body are preserved separately
- Numbers, ticker symbols, currency symbols, percentages, and financial terms are preserved

Text source distribution:

```json
{json.dumps(build['text_source_counts'], indent=2)}
```

- Title-only percentage: `{title_only_pct:.4f}%`
- Body-present percentage: `{body_present_pct:.4f}%`

## Deduplication

Deduplication was performed only at the article-company level:

- Key: `article_id + stock_symbol`
- Different tickers for the same article were not collapsed.
- Similar titles were not merged.
- URL-only global deduplication was not used.

Deduplication statistics:

- Tickered source rows: `{build['tickered_rows']:,}`
- Final clean rows: `{build['clean_rows']:,}`
- Deduplicated article-company rows: `{build['duplicate_article_company_rows']:,}`
- Reduction after deduplication: `{row_reduction:,}` rows (`{reduction_pct:.4f}%` of tickered rows)

## Multi-Ticker Articles

- Unique article IDs: `{validation['unique_article_ids']:,}`
- Unique event groups: `{validation['unique_event_groups']:,}`
- Multi-ticker article groups: `{validation['multi_ticker_article_groups']:,}`

Multi-ticker articles are preserved because this is a company-level risk monitoring system.

## Unresolved Company Rows

- Source rows: `{build['source_rows']:,}`
- Rows with ticker: `{build['tickered_rows']:,}`
- Rows without ticker: `{build['unresolved_rows']:,}`
- Excluded percentage: `{build['unresolved']['percentage_excluded']:.4f}%`

No Sentence Transformers, LLMs, or aggressive company matching were used.

## Validation Results

- Output file exists: `{validation['file_exists']}`
- Parquet opens successfully: `{validation['parquet_opens']}`
- Metadata row count: `{validation['metadata_row_count']:,}`
- Readback row count: `{validation['readback_row_count']:,}`
- Date range: `{validation['min_date']}` to `{validation['max_date']}`
- Rows outside 2015-2023: `{validation['outside_date_rows']:,}`
- Missing/empty `stock_symbol`: `{validation['missing_stock_symbol']:,}`
- Missing/empty `article_title`: `{validation['missing_title']:,}`
- Missing/empty `text`: `{validation['missing_text']:,}`
- Text rule failures: `{validation['text_rule_failures']:,}`
- Missing `source_row_id`: `{validation['source_row_id_missing']:,}`
- Duplicate `article_id + stock_symbol` rows: `{validation['duplicate_article_id_stock_symbol_rows']:,}`
- Compression values found: `{validation['compressions']}`
- Uses only ZSTD: `{validation['uses_zstd']}`

## Disk And Source Safety

- D: free before: `{before['d_free_before_gib']}` GiB
- D: free after: `{after['d_free_after_gib']}` GiB
- C: free before: `{before['c_free_before_gib']}` GiB
- C: free after: `{after['c_free_after_gib']}` GiB
- Source Parquet unchanged: `{summary['source_parquet_unchanged']}`
- Raw CSV unchanged: `{summary['raw_csv_unchanged']}`
- Large temp/intermediate files remaining: `{len(summary['large_temp_files'])}`

## Limitations And Risks

- `article_id` is URL-first. If two URLs point to the same syndicated article, they may remain separate.
- Rows without `Stock_symbol` are excluded from company-level records for now.
- Some broad market roundup articles remain and may need lower weighting later.
- Company names are not added because no deterministic company reference table has been introduced yet.
- The clean dataset is NLP-ready, but no model inference has been run.

## Files Created

- `{summary['output_path']}`
- `{REPORT_PATH.resolve()}`
- `{SUMMARY_PATH.resolve()}`
- `{UNRESOLVED_PATH.resolve()}`

## Stop

Phase 3E is complete. Do not proceed to Phase 4 until explicitly approved.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--read-batch-size", type=int, default=20_000)
    parser.add_argument("--write-batch-size", type=int, default=50_000)
    parser.add_argument("--validation-batch-size", type=int, default=20_000)
    parser.add_argument("--sample-rows", type=int, default=10)
    args = parser.parse_args()

    random.seed(20260814)
    setup_logging()

    logging.info("Inspecting Phase 3E source files")
    before = inspect_source()
    before["source_size_gib"] = round(gib(before["source_size_bytes"]), 4)
    before["raw_size_gib"] = round(gib(before["raw_size_bytes"]), 4)
    before["d_free_before_gib"] = round(gib(before["d_free_before_bytes"]), 4)
    before["c_free_before_gib"] = round(gib(before["c_free_before_bytes"]), 4)

    logging.info(
        "D free before %.2f GiB; estimated temporary requirement <= output file size plus small metadata",
        before["d_free_before_gib"],
    )
    build = build_clean_dataset(args, before)

    logging.info("Validating clean Parquet output")
    validation = validate_output(args)
    after = {
        "source_size_bytes": SOURCE_PARQUET.stat().st_size,
        "source_mtime_ns": SOURCE_PARQUET.stat().st_mtime_ns,
        "raw_size_bytes": RAW_CSV.stat().st_size,
        "raw_mtime_ns": RAW_CSV.stat().st_mtime_ns,
        "d_free_after_bytes": shutil.disk_usage("D:\\").free,
        "c_free_after_bytes": shutil.disk_usage("C:\\").free,
    }
    after["d_free_after_gib"] = round(gib(after["d_free_after_bytes"]), 4)
    after["c_free_after_gib"] = round(gib(after["c_free_after_bytes"]), 4)

    summary = {
        "phase": "3E",
        "output_path": str(OUTPUT_PARQUET.resolve()),
        "before": before,
        "build": build,
        "validation": validation,
        "after": after,
        "source_parquet_unchanged": (
            before["source_size_bytes"] == after["source_size_bytes"]
            and before["source_mtime_ns"] == after["source_mtime_ns"]
            and before["source_size_bytes"] == EXPECTED_SOURCE_BYTES
        ),
        "raw_csv_unchanged": (
            before["raw_size_bytes"] == after["raw_size_bytes"]
            and before["raw_mtime_ns"] == after["raw_mtime_ns"]
            and before["raw_size_bytes"] == EXPECTED_RAW_BYTES
        ),
        "large_temp_files": find_large_temp_files(),
        "explicitly_not_done": [
            "No FinBERT or ModernFinBERT installed",
            "No sentiment analysis",
            "No fine-tuning",
            "No Sentence Transformers",
            "No embeddings",
            "No stock-price data",
            "No database/API/dashboard work",
            "No raw CSV deletion",
            "No source Parquet modification",
        ],
    }
    write_reports(summary)
    logging.info("Wrote %s", REPORT_PATH.resolve())
    logging.info("Wrote %s", SUMMARY_PATH.resolve())
    logging.info("Wrote %s", UNRESOLVED_PATH.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
