from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable


RAW_PATH = Path("data/raw/nasdaq_exteral_data.csv")
REPORT_PATH = Path("docs/phase2_data_inspection_report.md")
SUMMARY_PATH = Path("docs/phase2_data_inspection_summary.json")
LOG_PATH = Path("logs/phase2_data_inspection.log")
TARGET_START = "2015-01-01"
TARGET_END = "2023-12-31"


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


TEXT_COLUMNS = [
    "Article_title",
    "Article",
    "Lsa_summary",
    "Luhn_summary",
    "Textrank_summary",
    "Lexrank_summary",
]


SENTIMENT_NAME_PATTERNS = (
    "sentiment",
    "polarity",
    "label",
    "score",
    "positive",
    "negative",
    "neutral",
)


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


def percent(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return 100.0 * numerator / denominator


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def stable_hash(value: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=8).digest(),
        "big",
    )


def quoted_csv_row_size(row: list[str]) -> int:
    size = 0
    for field_value in row:
        needs_quote = any(ch in field_value for ch in [",", '"', "\r", "\n"])
        field_size = len(field_value.encode("utf-8", errors="ignore"))
        if needs_quote:
            field_size += 2 + field_value.count('"')
        size += field_size
    size += max(len(row) - 1, 0)
    size += 2
    return size


class HyperLogLog:
    """Small approximate-cardinality sketch for high-cardinality CSV keys."""

    def __init__(self, p: int = 15) -> None:
        self.p = p
        self.m = 1 << p
        self.registers = bytearray(self.m)
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1 + 1.079 / self.m)

    def add(self, value: str) -> None:
        x = stable_hash(value)
        idx = x >> (64 - self.p)
        w = x & ((1 << (64 - self.p)) - 1)
        rank = self._rho(w, 64 - self.p)
        if rank > self.registers[idx]:
            self.registers[idx] = rank

    @staticmethod
    def _rho(value: int, width: int) -> int:
        if value == 0:
            return width + 1
        return width - value.bit_length() + 1

    def estimate(self) -> int:
        indicator = sum(2.0 ** -r for r in self.registers)
        raw = self.alpha * self.m * self.m / indicator
        zeros = self.registers.count(0)
        if raw <= 2.5 * self.m and zeros:
            raw = self.m * math.log(self.m / zeros)
        return int(round(raw))


@dataclass
class LengthStats:
    count: int = 0
    total: int = 0
    min_value: int | None = None
    max_value: int = 0
    sample: list[int] = field(default_factory=list)

    def add(self, value: str) -> None:
        length = len(value.strip())
        self.count += 1
        self.total += length
        self.max_value = max(self.max_value, length)
        self.min_value = length if self.min_value is None else min(self.min_value, length)
        if len(self.sample) < 100_000:
            self.sample.append(length)
        else:
            j = random.randint(0, self.count - 1)
            if j < len(self.sample):
                self.sample[j] = length

    def summary(self) -> dict[str, float | int | None]:
        result: dict[str, float | int | None] = {
            "count": self.count,
            "mean": round(self.total / self.count, 2) if self.count else 0,
            "min": self.min_value,
            "max": self.max_value,
        }
        if self.sample:
            sample_sorted = sorted(self.sample)
            for q in [0.25, 0.5, 0.75, 0.9, 0.99]:
                idx = min(int(q * (len(sample_sorted) - 1)), len(sample_sorted) - 1)
                result[f"p{int(q * 100)}"] = sample_sorted[idx]
        return result


def top_counter(counter: Counter[str], n: int = 20) -> list[dict[str, int | str]]:
    return [{"value": key, "count": count} for key, count in counter.most_common(n)]


def infer_column_purposes(columns: list[str]) -> dict[str, str]:
    purposes = {}
    for col in columns:
        lowered = col.lower()
        if col == "Unnamed: 0":
            purposes[col] = "Original row/index-like column from source export."
        elif "date" in lowered:
            purposes[col] = "Article timestamp/date."
        elif "title" in lowered:
            purposes[col] = "Article headline/title text."
        elif "symbol" in lowered or "ticker" in lowered:
            purposes[col] = "Company/ticker association field."
        elif lowered == "url":
            purposes[col] = "Article URL."
        elif "publisher" in lowered:
            purposes[col] = "Publisher/source metadata."
        elif "author" in lowered:
            purposes[col] = "Author/byline metadata."
        elif lowered == "article":
            purposes[col] = "Full article body/content text."
        elif "summary" in lowered:
            purposes[col] = "Precomputed extractive summary text from source dataset."
        else:
            purposes[col] = "Unclassified source column."
    return purposes


def read_header_and_sample(path: Path, sample_rows: int) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        columns = next(reader)
        sample = []
        for row in reader:
            if len(sample) >= sample_rows:
                break
            sample.append(dict(zip(columns, row)))
    return columns, sample


def inspect(path: Path, sample_rows: int, progress_every: int) -> dict:
    configure_csv_limit()
    random.seed(42)

    columns, first_sample = read_header_and_sample(path, sample_rows)
    col_index = {col: idx for idx, col in enumerate(columns)}
    important = [col for col in IMPORTANT_COLUMNS if col in col_index]
    sentiment_cols = [
        col
        for col in columns
        if any(pattern in col.lower() for pattern in SENTIMENT_NAME_PATTERNS)
    ]

    missing = Counter()
    empty_string = Counter()
    non_empty = Counter()
    length_stats = defaultdict(LengthStats)
    malformed_rows = 0
    row_count = 0
    date_parse_failures = 0
    min_date: str | None = None
    max_date: str | None = None
    has_time = False
    timezone_values = Counter()
    year_counts = Counter()
    target_count = 0
    target_estimated_csv_bytes = 0
    ticker_counts: Counter[str] = Counter()
    publisher_counts: Counter[str] = Counter()
    author_counts: Counter[str] = Counter()
    sentiment_value_counts: dict[str, Counter[str]] = defaultdict(Counter)
    bad_field_count_examples: list[dict] = []
    samples: list[dict[str, str]] = []

    hll = {
        "rows": HyperLogLog(),
        "urls": HyperLogLog(),
        "titles": HyperLogLog(),
        "normalized_titles": HyperLogLog(),
        "title_date_ticker": HyperLogLog(),
        "url_ticker": HyperLogLog(),
        "article_text": HyperLogLog(),
        "publishers": HyperLogLog(),
        "authors": HyperLogLog(),
    }
    hll_counts = Counter()
    url_first_ticker: dict[int, str] = {}
    url_multi_ticker_seen: set[int] = set()
    url_multi_ticker_sample: list[dict[str, str]] = []
    url_multi_scan_limit = 500_000

    started = time.monotonic()
    last_log = started
    file_size = path.stat().st_size

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if header != columns:
            raise RuntimeError("Header changed between sample and full scan")

        for row in reader:
            row_count += 1
            if len(row) != len(columns):
                malformed_rows += 1
                if len(bad_field_count_examples) < 5:
                    bad_field_count_examples.append(
                        {"row_number": row_count, "field_count": len(row)}
                    )
                continue

            row_dict = None
            if len(samples) < sample_rows:
                samples.append(dict(zip(columns, row)))
            else:
                j = random.randint(0, row_count - 1)
                if j < sample_rows:
                    row_dict = dict(zip(columns, row))
                    samples[j] = row_dict

            hll["rows"].add("\x1f".join(row))
            hll_counts["rows"] += 1

            for col in important:
                value = row[col_index[col]]
                if value is None:
                    missing[col] += 1
                elif value == "":
                    missing[col] += 1
                    empty_string[col] += 1
                elif value.strip() == "":
                    missing[col] += 1
                    empty_string[col] += 1
                else:
                    non_empty[col] += 1
                    if col in TEXT_COLUMNS:
                        length_stats[col].add(value)

            date_value = row[col_index["Date"]].strip() if "Date" in col_index else ""
            date_key = ""
            if date_value:
                parts = date_value.split()
                if parts:
                    date_key = parts[0]
                if len(parts) >= 2 and re.match(r"\d{2}:\d{2}:\d{2}", parts[1]):
                    has_time = True
                if len(parts) >= 3:
                    timezone_values[parts[2]] += 1
                if re.match(r"^\d{4}-\d{2}-\d{2}$", date_key):
                    min_date = date_key if min_date is None else min(min_date, date_key)
                    max_date = date_key if max_date is None else max(max_date, date_key)
                    year_counts[date_key[:4]] += 1
                    if TARGET_START <= date_key <= TARGET_END:
                        target_count += 1
                        target_estimated_csv_bytes += quoted_csv_row_size(row)
                else:
                    date_parse_failures += 1
            else:
                date_parse_failures += 1

            ticker = row[col_index["Stock_symbol"]].strip() if "Stock_symbol" in col_index else ""
            if ticker:
                ticker_counts[ticker] += 1

            publisher = row[col_index["Publisher"]].strip() if "Publisher" in col_index else ""
            if publisher:
                publisher_counts[publisher] += 1
                hll["publishers"].add(publisher)
                hll_counts["publishers"] += 1

            author = row[col_index["Author"]].strip() if "Author" in col_index else ""
            if author:
                author_counts[author] += 1
                hll["authors"].add(author)
                hll_counts["authors"] += 1

            url = row[col_index["Url"]].strip() if "Url" in col_index else ""
            if url:
                hll["urls"].add(url)
                hll_counts["urls"] += 1
                if ticker:
                    hll["url_ticker"].add(f"{url}\x1f{ticker}")
                    hll_counts["url_ticker"] += 1
                    if len(url_first_ticker) < url_multi_scan_limit or stable_hash(url) in url_first_ticker:
                        url_hash = stable_hash(url)
                        first = url_first_ticker.setdefault(url_hash, ticker)
                        if first != ticker:
                            url_multi_ticker_seen.add(url_hash)
                            if len(url_multi_ticker_sample) < 10:
                                url_multi_ticker_sample.append(
                                    {
                                        "url": url[:180],
                                        "first_ticker_seen": first,
                                        "another_ticker_seen": ticker,
                                    }
                                )

            title = row[col_index["Article_title"]].strip() if "Article_title" in col_index else ""
            if title:
                hll["titles"].add(title)
                hll_counts["titles"] += 1
                normalized_title = normalize_text(title)
                hll["normalized_titles"].add(normalized_title)
                hll_counts["normalized_titles"] += 1
                if date_key and ticker:
                    hll["title_date_ticker"].add(f"{normalized_title}\x1f{date_key}\x1f{ticker}")
                    hll_counts["title_date_ticker"] += 1

            article = row[col_index["Article"]].strip() if "Article" in col_index else ""
            if article:
                hll["article_text"].add(normalize_text(article))
                hll_counts["article_text"] += 1

            for col in sentiment_cols:
                value = row[col_index[col]].strip()
                if value:
                    sentiment_value_counts[col][value] += 1

            now = time.monotonic()
            if row_count % progress_every == 0 or now - last_log >= 300:
                processed_bytes = handle.buffer.tell()
                logging.info(
                    "Rows=%s, file=%.1f%%, target_rows=%s, D_free=%.2f GiB",
                    f"{row_count:,}",
                    percent(processed_bytes, file_size),
                    f"{target_count:,}",
                    gib(shutil.disk_usage(path.parent).free),
                )
                last_log = now

    unique_estimates = {name: sketch.estimate() for name, sketch in hll.items()}
    duplicate_estimates = {}
    for key, count in hll_counts.items():
        unique = unique_estimates.get(key, 0)
        duplicate_estimates[key] = max(count - unique, 0)

    return {
        "raw_file": {
            "path": str(path.resolve()),
            "size_bytes": file_size,
            "size_gib": round(gib(file_size), 2),
        },
        "scan": {
            "row_count": row_count,
            "malformed_rows": malformed_rows,
            "bad_field_count_examples": bad_field_count_examples,
            "duration_seconds": round(time.monotonic() - started, 2),
        },
        "schema": {
            "column_count": len(columns),
            "columns": columns,
            "purposes": infer_column_purposes(columns),
            "sentiment_like_columns": sentiment_cols,
        },
        "date": {
            "column": "Date" if "Date" in col_index else None,
            "format": "YYYY-MM-DD HH:MM:SS UTC",
            "min_date": min_date,
            "max_date": max_date,
            "has_timestamp": has_time,
            "timezone_values": dict(timezone_values.most_common(10)),
            "parse_failures": date_parse_failures,
            "year_counts": dict(sorted(year_counts.items())),
        },
        "target_2015_2023": {
            "row_count": target_count,
            "estimated_csv_size_bytes": target_estimated_csv_bytes,
            "estimated_csv_size_gib": round(gib(target_estimated_csv_bytes), 2),
        },
        "company": {
            "field": "Stock_symbol" if "Stock_symbol" in col_index else None,
            "unique_tickers": len(ticker_counts),
            "missing_ticker_rows": missing["Stock_symbol"],
            "top_tickers": top_counter(ticker_counts, 25),
            "sample_multi_ticker_url_count_seen": len(url_multi_ticker_seen),
            "multi_ticker_url_sample": url_multi_ticker_sample,
            "url_multi_ticker_detection_note": (
                "Memory-bounded scan over the first distinct URL hashes retained; "
                "URL+Ticker vs URL approximate cardinality also indicates whether "
                "articles are repeated for multiple tickers."
            ),
        },
        "availability": {
            col: {
                "non_empty": non_empty[col],
                "missing_or_empty": missing[col],
                "missing_or_empty_pct": round(percent(missing[col], row_count), 4),
                "empty_string": empty_string[col],
            }
            for col in important
        },
        "length_stats": {col: stats.summary() for col, stats in length_stats.items()},
        "duplicates": {
            "method_note": (
                "High-cardinality duplicate counts use HyperLogLog estimates to avoid "
                "large temporary indexes or full in-memory sets on a disk-constrained laptop."
            ),
            "hll_relative_standard_error_pct": round(1.04 / math.sqrt(1 << 15) * 100, 3),
            "counts": {
                key: {
                    "observations": hll_counts[key],
                    "estimated_unique": unique_estimates[key],
                    "estimated_duplicates": duplicate_estimates[key],
                    "estimated_duplicate_pct": round(percent(duplicate_estimates[key], hll_counts[key]), 4),
                }
                for key in sorted(hll_counts)
            },
        },
        "publishers": {
            "unique_publishers_estimated": unique_estimates["publishers"],
            "top_publishers": top_counter(publisher_counts, 25),
            "missing_publisher_rows": missing["Publisher"],
            "missing_publisher_pct": round(percent(missing["Publisher"], row_count), 4),
        },
        "authors": {
            "unique_authors_estimated": unique_estimates["authors"],
            "top_authors": top_counter(author_counts, 25),
            "missing_author_rows": missing["Author"],
            "missing_author_pct": round(percent(missing["Author"], row_count), 4),
        },
        "sentiment": {
            "sentiment_like_columns": sentiment_cols,
            "value_distributions": {
                col: dict(counter.most_common(20))
                for col, counter in sentiment_value_counts.items()
            },
        },
        "samples": {
            "first_rows": first_sample,
            "reservoir_rows": samples,
        },
        "disk": {
            "c_free_gib": round(gib(shutil.disk_usage("C:\\").free), 2),
            "d_free_gib": round(gib(shutil.disk_usage("D:\\").free), 2),
        },
    }


def markdown_table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    headers = list(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value).replace("\n", " ") for value in row) + " |")
    return "\n".join(lines)


def write_report(summary: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    row_count = summary["scan"]["row_count"]
    availability_rows = []
    for col, values in summary["availability"].items():
        availability_rows.append(
            [
                col,
                f"{values['non_empty']:,}",
                f"{values['missing_or_empty']:,}",
                f"{values['missing_or_empty_pct']:.2f}%",
            ]
        )

    duplicate_rows = []
    duplicate_map = {
        "rows": "Exact full rows",
        "urls": "URLs",
        "titles": "Titles",
        "normalized_titles": "Normalized titles",
        "title_date_ticker": "Normalized title + date + ticker",
        "article_text": "Normalized article text",
        "url_ticker": "URL + ticker pairs",
    }
    for key, label in duplicate_map.items():
        if key in summary["duplicates"]["counts"]:
            values = summary["duplicates"]["counts"][key]
            duplicate_rows.append(
                [
                    label,
                    f"{values['observations']:,}",
                    f"{values['estimated_unique']:,}",
                    f"{values['estimated_duplicates']:,}",
                    f"{values['estimated_duplicate_pct']:.2f}%",
                ]
            )

    year_rows = [[year, f"{count:,}"] for year, count in summary["date"]["year_counts"].items()]
    schema_rows = [
        [col, summary["schema"]["purposes"][col]] for col in summary["schema"]["columns"]
    ]
    top_ticker_rows = [
        [item["value"], f"{item['count']:,}"] for item in summary["company"]["top_tickers"][:15]
    ]
    top_publisher_rows = [
        [item["value"], f"{item['count']:,}"] for item in summary["publishers"]["top_publishers"][:15]
    ]

    sentiment_cols = summary["sentiment"]["sentiment_like_columns"]
    sentiment_text = (
        "No sentiment-related columns were found in the raw news CSV."
        if not sentiment_cols
        else "Sentiment-like columns found: " + ", ".join(sentiment_cols)
    )

    url_counts = summary["duplicates"]["counts"].get("urls", {})
    url_ticker_counts = summary["duplicates"]["counts"].get("url_ticker", {})
    multi_company_note = (
        "URL + ticker pairs are more numerous than unique URLs, and sampled repeated URLs "
        "show different tickers for the same URL. This means the dataset is article-company "
        "or article-ticker oriented: one news URL can appear in multiple rows when associated "
        "with multiple tickers."
        if url_ticker_counts.get("estimated_unique", 0) > url_counts.get("estimated_unique", 0)
        else "The scan did not find strong evidence that one URL maps to multiple tickers."
    )

    body_non_empty = summary["availability"].get("Article", {}).get("non_empty", 0)
    title_non_empty = summary["availability"].get("Article_title", {}).get("non_empty", 0)
    ticker_missing_pct = summary["availability"].get("Stock_symbol", {}).get("missing_or_empty_pct", 0)
    association_recommendation = (
        "FNSPID provides `Stock_symbol` on nearly all rows, so semantic company matching "
        "does not appear necessary for the next phase. We should use `Stock_symbol` as the "
        "primary company identifier and only revisit embeddings if later validation finds "
        "bad mappings or missing symbols."
        if ticker_missing_pct < 1
        else "`Stock_symbol` has meaningful missingness, so Phase 3 should inspect whether "
        "a fallback company-matching strategy is needed before considering embeddings."
    )

    estimated_size = summary["target_2015_2023"]["estimated_csv_size_gib"]
    d_free = summary["disk"]["d_free_gib"]
    disk_note = (
        "Creating a filtered uncompressed CSV appears possible but not generous on disk. "
        "Phase 3 should prefer a single efficient processed format, likely Parquet after "
        "installing `pyarrow`, and validate it before asking whether to delete the raw CSV."
        if estimated_size < max(d_free - 8, 0)
        else "Creating the filtered dataset as an uncompressed CSV is risky with current "
        "free space. Phase 3 should use a more compact format or free space only after "
        "explicit approval."
    )

    report = f"""# Phase 2 FNSPID News Data Inspection

## 1. Raw File Information

- Path: `{summary['raw_file']['path']}`
- Size: `{summary['raw_file']['size_bytes']:,}` bytes (`{summary['raw_file']['size_gib']}` GiB)
- Row count: `{row_count:,}`
- Column count: `{summary['schema']['column_count']}`
- Malformed rows: `{summary['scan']['malformed_rows']:,}`
- Scan duration: `{summary['scan']['duration_seconds']}` seconds

## 2. Schema

{markdown_table(['Column', 'Inferred purpose'], schema_rows)}

The CSV is UTF-8 text with comma delimiters and standard quoted fields. The source also contains four precomputed summary-text fields; these are not sentiment labels.

## 3. Date Information

- Date column: `{summary['date']['column']}`
- Observed format: `{summary['date']['format']}`
- Minimum date: `{summary['date']['min_date']}`
- Maximum date: `{summary['date']['max_date']}`
- Timestamp available: `{summary['date']['has_timestamp']}`
- Timezone values: `{summary['date']['timezone_values']}`
- Date parse failures: `{summary['date']['parse_failures']:,}`

{markdown_table(['Year', 'Records'], year_rows)}

## 4. 2015-2023 Subset

- Records from `2015-01-01` through `2023-12-31`: `{summary['target_2015_2023']['row_count']:,}`
- Estimated uncompressed CSV size: `{estimated_size}` GiB

This is an estimate only; Phase 3 should choose the storage format after testing a small chunk.

## 5. Company Association

- Company/ticker field: `{summary['company']['field']}`
- Unique tickers: `{summary['company']['unique_tickers']:,}`
- Missing ticker rows: `{summary['company']['missing_ticker_rows']:,}`
- Missing ticker percentage: `{ticker_missing_pct:.4f}%`

{markdown_table(['Ticker', 'Records'], top_ticker_rows)}

{multi_company_note}

{association_recommendation}

## 6. News Content Availability

- Records with non-empty title: `{title_non_empty:,}` (`{percent(title_non_empty, row_count):.2f}%`)
- Records with non-empty article body: `{body_non_empty:,}` (`{percent(body_non_empty, row_count):.2f}%`)

{markdown_table(['Column', 'Non-empty', 'Missing/empty', 'Missing/empty %'], availability_rows)}

## 7. Text Lengths

```json
{json.dumps(summary['length_stats'], indent=2)}
```

## 8. Duplicate Analysis

{summary['duplicates']['method_note']} Approximate relative standard error is about `{summary['duplicates']['hll_relative_standard_error_pct']}`%.

{markdown_table(['Key', 'Observations', 'Estimated unique', 'Estimated duplicates', 'Estimated duplicate %'], duplicate_rows)}

No rows were removed during this phase.

## 9. Publishers

- Estimated unique publishers: `{summary['publishers']['unique_publishers_estimated']:,}`
- Missing publisher rows: `{summary['publishers']['missing_publisher_rows']:,}`
- Missing publisher percentage: `{summary['publishers']['missing_publisher_pct']:.2f}%`

{markdown_table(['Publisher', 'Records'], top_publisher_rows)}

## 10. Sentiment Fields

{sentiment_text}

Sentiment should therefore be generated later with a pretrained financial sentiment model. No FinBERT, Modern-FinBERT, or other NLP model was run in Phase 2.

## 11. Recommended Next Step

Phase 3 should perform a chunked extraction for `2015-01-01` through `2023-12-31`, write exactly one efficient processed dataset, and then run validation before any raw-file deletion discussion. It should keep using `Stock_symbol` as the company identifier unless validation uncovers a concrete mapping problem.

## 12. Disk-Space Assessment

- Current C: free space: `{summary['disk']['c_free_gib']}` GiB
- Current D: free space: `{d_free}` GiB
- Estimated 2015-2023 uncompressed CSV size: `{estimated_size}` GiB

{disk_note}

The raw CSV should not be deleted until Phase 3 has created the processed dataset, validated row counts, dates, columns, random samples, and readability, and you explicitly approve deletion.
"""

    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, default=RAW_PATH)
    parser.add_argument("--sample-rows", type=int, default=20)
    parser.add_argument("--progress-every", type=int, default=250_000)
    args = parser.parse_args()

    configure_logging()
    if not args.path.exists():
        raise FileNotFoundError(args.path)

    logging.info("Starting Phase 2 inspection for %s", args.path.resolve())
    summary = inspect(args.path, args.sample_rows, args.progress_every)
    write_report(summary)
    logging.info("Wrote %s", REPORT_PATH.resolve())
    logging.info("Wrote %s", SUMMARY_PATH.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
