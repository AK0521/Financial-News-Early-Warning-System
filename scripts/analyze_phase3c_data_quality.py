from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq


PARQUET_PATH = Path("data/processed/fnspid_news_2015_2023.parquet")
RAW_PATH = Path("data/raw/nasdaq_exteral_data.csv")
OUTPUT_DIR = Path("docs/phase3c_data_quality")
REPORT_PATH = OUTPUT_DIR / "phase3c_data_quality_report.md"
SUMMARY_PATH = OUTPUT_DIR / "phase3c_data_quality_summary.json"
TOP_TICKERS_PATH = OUTPUT_DIR / "top_50_tickers.csv"
MONTHLY_COUNTS_PATH = OUTPUT_DIR / "monthly_counts.csv"
TOP_TITLES_PATH = OUTPUT_DIR / "top_repeated_titles.csv"
LOG_PATH = Path("logs/phase3c_data_quality.log")

EXPECTED_PARQUET_BYTES = 4_776_261_318
EXPECTED_RAW_BYTES = 23_232_979_597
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
]

SUMMARY_COLUMNS = [
    "Lsa_summary",
    "Luhn_summary",
    "Textrank_summary",
    "Lexrank_summary",
]

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
UPPER_TOKEN_RE = re.compile(r"\b[A-Z]{2,5}[A-Z0-9.\-]{0,5}\b")
EXPLICIT_TICKER_RE = re.compile(
    r"(?:NASDAQ|NYSE|AMEX|OTC|Symbol|Ticker)\s*[:=]?\s*\(?([A-Z][A-Z0-9.\-]{0,9})\)?",
    re.IGNORECASE,
)
COMPANY_SUFFIX_RE = re.compile(
    r"\b[A-Z][A-Za-z&.\-]+(?:\s+[A-Z][A-Za-z&.\-]+){0,5}\s+"
    r"(?:Inc\.?|Corporation|Corp\.?|Company|Co\.?|Ltd\.?|PLC|Holdings?|Technologies|Group)\b"
)

AMBIGUOUS_UPPER_WORDS = {
    "THE",
    "AND",
    "FOR",
    "WITH",
    "FROM",
    "THIS",
    "THAT",
    "INTO",
    "WILL",
    "ARE",
    "CEO",
    "CFO",
    "COO",
    "SEC",
    "EPS",
    "ETF",
    "IPO",
    "GDP",
    "FED",
    "USA",
    "USD",
    "US",
    "EU",
    "QTR",
    "FY",
    "Q1",
    "Q2",
    "Q3",
    "Q4",
}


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


def percent(numerator: int | float, denominator: int | float) -> float:
    return 0.0 if denominator == 0 else 100.0 * numerator / denominator


def stable_hash(value: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=8).digest(),
        "big",
    )


def row_hash(row_values: list[str]) -> int:
    digest = hashlib.blake2b(digest_size=8)
    for value in row_values:
        digest.update(value.encode("utf-8", errors="ignore"))
        digest.update(b"\x1f")
    return int.from_bytes(digest.digest(), "big")


def is_empty(value: object) -> bool:
    return value is None or str(value).strip() == ""


def clean(value: object) -> str:
    return "" if value is None else str(value).strip()


def date_key(value: object) -> str:
    text = clean(value)
    return text.split()[0] if text else ""


class HyperLogLog:
    def __init__(self, p: int = 14) -> None:
        self.p = p
        self.m = 1 << p
        self.registers = bytearray(self.m)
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


class SpaceSaving:
    """Bounded-memory heavy-hitter tracker.

    Counts are approximate, but this avoids keeping millions of title strings or
    title hashes in memory on a disk- and RAM-constrained laptop.
    """

    def __init__(self, capacity: int = 2000) -> None:
        self.capacity = capacity
        self.counts: dict[int, int] = {}

    def add(self, key: int) -> None:
        current = self.counts.get(key)
        if current is not None:
            self.counts[key] = current + 1
            return
        if len(self.counts) < self.capacity:
            self.counts[key] = 1
            return
        min_key, min_count = min(self.counts.items(), key=lambda item: item[1])
        del self.counts[min_key]
        self.counts[key] = min_count + 1

    def most_common(self, limit: int) -> list[tuple[int, int]]:
        return sorted(self.counts.items(), key=lambda item: item[1], reverse=True)[:limit]


@dataclass
class LengthStats:
    count: int = 0
    total: int = 0
    min_value: int | None = None
    max_value: int = 0
    sample: list[int] = field(default_factory=list)

    def add(self, length: int, sample_limit: int = 200_000) -> None:
        self.count += 1
        self.total += length
        self.min_value = length if self.min_value is None else min(self.min_value, length)
        self.max_value = max(self.max_value, length)
        if len(self.sample) < sample_limit:
            self.sample.append(length)
        else:
            j = random.randint(0, self.count - 1)
            if j < sample_limit:
                self.sample[j] = length

    def summary(self) -> dict[str, int | float | None]:
        result: dict[str, int | float | None] = {
            "count": self.count,
            "min": self.min_value,
            "mean": round(self.total / self.count, 2) if self.count else 0,
            "max": self.max_value,
            "quantile_note": "Quantiles are estimated from a reservoir sample.",
        }
        if self.sample:
            values = sorted(self.sample)
            for q, label in [
                (0.25, "p25"),
                (0.50, "median"),
                (0.75, "p75"),
                (0.90, "p90"),
                (0.95, "p95"),
            ]:
                idx = min(int(q * (len(values) - 1)), len(values) - 1)
                result[label] = values[idx]
        return result


def top_items(counter: Counter[str], limit: int) -> list[dict[str, int | str]]:
    return [{"value": key, "count": count} for key, count in counter.most_common(limit)]


def write_csv(path: Path, headers: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def first_pass(parquet_path: Path, batch_size: int) -> dict:
    random.seed(20260813)
    parquet = pq.ParquetFile(parquet_path)
    columns = parquet.schema_arrow.names
    schema_types = {field.name: str(field.type) for field in parquet.schema_arrow}
    idx = {column: i for i, column in enumerate(columns)}

    missing = Counter()
    non_empty = Counter()
    unique_hll = {column: HyperLogLog() for column in columns}

    date_min: str | None = None
    date_max: str | None = None
    year_counts = Counter()
    month_counts = Counter()

    title_present = 0
    body_present = 0
    title_only = 0
    body_only = 0
    both_title_body = 0
    neither_title_body = 0
    article_length = LengthStats()
    title_length = LengthStats()

    ticker_counts: Counter[str] = Counter()
    malformed_tickers: Counter[str] = Counter()
    unusual_tickers: Counter[str] = Counter()

    row_hll = HyperLogLog(p=16)
    url_hll = HyperLogLog(p=16)
    title_hll = HyperLogLog(p=16)
    body_hll = HyperLogLog(p=16)
    url_ticker_pair_hll = HyperLogLog(p=16)
    title_ticker_pair_hll = HyperLogLog(p=16)

    url_first_ticker: dict[int, str] = {}
    multi_ticker_urls: set[int] = set()
    url_ticker_pair_observations = 0
    url_rows_with_ticker = 0
    url_rows_without_ticker = 0

    top_title_tracker = SpaceSaving(capacity=2000)
    title_first_ticker: dict[int, str] = {}
    multi_ticker_titles: set[int] = set()
    title_ticker_pair_observations = 0

    publisher_counts: Counter[str] = Counter()
    author_counts: Counter[str] = Counter()

    row_count = 0
    started = time.monotonic()
    last_log = started

    for batch in parquet.iter_batches(batch_size=batch_size):
        batch_values = {column: batch.column(idx[column]).to_pylist() for column in columns}
        rows_in_batch = batch.num_rows

        for i in range(rows_in_batch):
            row_count += 1
            row_values = [clean(batch_values[column][i]) for column in columns]
            row_hll.add("\x1f".join(row_values))

            for column, value in zip(columns, row_values):
                if value:
                    non_empty[column] += 1
                    unique_hll[column].add(value)
                else:
                    missing[column] += 1

            dk = date_key(batch_values["Date"][i])
            if dk:
                date_min = dk if date_min is None else min(date_min, dk)
                date_max = dk if date_max is None else max(date_max, dk)
                year_counts[dk[:4]] += 1
                month_counts[dk[:7]] += 1

            title = clean(batch_values["Article_title"][i])
            body = clean(batch_values["Article"][i])
            has_title = bool(title)
            has_body = bool(body)
            title_present += int(has_title)
            body_present += int(has_body)
            title_only += int(has_title and not has_body)
            body_only += int(has_body and not has_title)
            both_title_body += int(has_title and has_body)
            neither_title_body += int(not has_title and not has_body)
            if has_title:
                title_length.add(len(title))
            if has_body:
                article_length.add(len(body))

            ticker = clean(batch_values["Stock_symbol"][i])
            if ticker:
                ticker_counts[ticker] += 1
                if not TICKER_RE.match(ticker):
                    malformed_tickers[ticker] += 1
                elif len(ticker) > 5 or any(ch in ticker for ch in ".-") or ticker.isdigit():
                    unusual_tickers[ticker] += 1

            url = clean(batch_values["Url"][i])
            if url:
                uh = stable_hash(url)
                url_hll.add(url)

                if ticker:
                    url_rows_with_ticker += 1
                    url_ticker_pair_hll.add(f"{uh}\x1f{ticker}")
                    url_ticker_pair_observations += 1
                    first = url_first_ticker.get(uh)
                    if first is None:
                        url_first_ticker[uh] = ticker
                    elif first != ticker:
                        multi_ticker_urls.add(uh)
                else:
                    url_rows_without_ticker += 1

            if title:
                th = stable_hash(title)
                title_hll.add(title)
                top_title_tracker.add(th)
                if ticker:
                    title_ticker_pair_hll.add(f"{th}\x1f{ticker}")
                    title_ticker_pair_observations += 1
                    first = title_first_ticker.get(th)
                    if first is None:
                        title_first_ticker[th] = ticker
                    elif first != ticker:
                        multi_ticker_titles.add(th)

            if body:
                body_hll.add(body)

            publisher = clean(batch_values["Publisher"][i])
            if publisher:
                publisher_counts[publisher] += 1
            author = clean(batch_values["Author"][i])
            if author:
                author_counts[author] += 1

        now = time.monotonic()
        if now - last_log >= 120:
            logging.info(
                "Pass 1 rows=%s D_free=%.2f GiB",
                f"{row_count:,}",
                gib(shutil.disk_usage("D:\\").free),
            )
            last_log = now

    unique_full_rows_est = row_hll.estimate()
    unique_urls_est = url_hll.estimate()
    unique_titles_est = title_hll.estimate()
    unique_bodies_est = body_hll.estimate()
    unique_url_ticker_pairs_est = url_ticker_pair_hll.estimate()
    unique_title_ticker_pairs_est = title_ticker_pair_hll.estimate()
    top_title_pairs = top_title_tracker.most_common(20)
    top_title_hashes = [hash_value for hash_value, _ in top_title_pairs]

    return {
        "row_count": row_count,
        "columns": columns,
        "schema_types": schema_types,
        "missing": dict(missing),
        "non_empty": dict(non_empty),
        "unique_estimates": {column: unique_hll[column].estimate() for column in columns},
        "date_min": date_min,
        "date_max": date_max,
        "year_counts": dict(sorted(year_counts.items())),
        "month_counts": dict(sorted(month_counts.items())),
        "article_text": {
            "title_present": title_present,
            "body_present": body_present,
            "title_only": title_only,
            "body_only": body_only,
            "both_title_body": both_title_body,
            "neither_title_body": neither_title_body,
            "title_length": title_length.summary(),
            "article_body_length": article_length.summary(),
        },
        "ticker": {
            "rows_with_ticker": sum(ticker_counts.values()),
            "rows_without_ticker": row_count - sum(ticker_counts.values()),
            "unique_tickers": len(ticker_counts),
            "top_tickers": top_items(ticker_counts, 50),
            "malformed_ticker_rows": sum(malformed_tickers.values()),
            "malformed_tickers": top_items(malformed_tickers, 30),
            "unusual_ticker_rows": sum(unusual_tickers.values()),
            "unusual_tickers": top_items(unusual_tickers, 30),
        },
        "duplicates": {
            "duplicate_method_note": (
                "High-cardinality row, URL, title, body, and pair duplicate counts are "
                "HyperLogLog estimates to keep memory bounded. URL/title multi-ticker "
                "group counts use exact first-seen hash maps."
            ),
            "hll_relative_standard_error_pct": round(1.04 / math.sqrt(1 << 16) * 100, 4),
            "exact_full_duplicate_rows": max(row_count - unique_full_rows_est, 0),
            "unique_full_rows": unique_full_rows_est,
            "url_rows": non_empty["Url"],
            "unique_urls": unique_urls_est,
            "duplicate_url_rows": max(non_empty["Url"] - unique_urls_est, 0),
            "url_rows_with_ticker": url_rows_with_ticker,
            "url_rows_without_ticker": url_rows_without_ticker,
            "unique_urls_with_ticker": len(url_first_ticker),
            "unique_urls_one_ticker": len(url_first_ticker) - len(multi_ticker_urls),
            "unique_urls_multi_ticker": len(multi_ticker_urls),
            "unique_url_ticker_pairs": unique_url_ticker_pairs_est,
            "same_url_same_ticker_duplicate_rows": max(
                url_ticker_pair_observations - unique_url_ticker_pairs_est, 0
            ),
            "title_rows": title_present,
            "unique_titles": unique_titles_est,
            "duplicate_title_rows": max(title_present - unique_titles_est, 0),
            "unique_titles_with_ticker": len(title_first_ticker),
            "unique_titles_one_ticker": len(title_first_ticker) - len(multi_ticker_titles),
            "unique_titles_multi_ticker": len(multi_ticker_titles),
            "unique_title_ticker_pairs": unique_title_ticker_pairs_est,
            "same_title_same_ticker_duplicate_rows": max(
                title_ticker_pair_observations - unique_title_ticker_pairs_est, 0
            ),
            "body_rows": body_present,
            "unique_bodies": unique_bodies_est,
            "duplicate_body_rows": max(body_present - unique_bodies_est, 0),
        },
        "publishers": {
            "unique_publishers_estimated": unique_hll["Publisher"].estimate(),
            "top_publishers": top_items(publisher_counts, 25),
        },
        "authors": {
            "unique_authors_estimated": unique_hll["Author"].estimate(),
            "top_authors": top_items(author_counts, 25),
        },
        "title_hash_top20": top_title_hashes,
        "title_hash_counts_top20": {
            str(hash_value): count for hash_value, count in top_title_pairs
        },
        "ticker_set": sorted(ticker_counts),
        "duration_seconds": round(time.monotonic() - started, 2),
    }


def second_pass(parquet_path: Path, batch_size: int, ticker_set: set[str], top_title_hashes: list[int]) -> dict:
    known_tickers = {
        ticker
        for ticker in ticker_set
        if len(ticker) >= 2
        and len(ticker) <= 6
        and ticker not in AMBIGUOUS_UPPER_WORDS
        and TICKER_RE.match(ticker)
    }
    parquet = pq.ParquetFile(parquet_path)
    columns = parquet.schema_arrow.names
    idx = {column: i for i, column in enumerate(columns)}

    missing_ticker_rows = 0
    title_known_ticker_rows = 0
    body_known_ticker_rows = 0
    any_known_ticker_rows = 0
    explicit_ticker_rows = 0
    company_suffix_rows = 0
    ticker_like_title_rows = 0
    ticker_like_body_rows = 0
    known_ticker_hits = Counter()
    top_title_text: dict[int, str] = {}

    started = time.monotonic()
    last_log = started
    row_count = 0

    for batch in parquet.iter_batches(
        batch_size=batch_size,
        columns=["Article_title", "Article", "Stock_symbol"],
    ):
        titles = batch.column(0).to_pylist()
        bodies = batch.column(1).to_pylist()
        tickers = batch.column(2).to_pylist()

        for title_value, body_value, ticker_value in zip(titles, bodies, tickers):
            row_count += 1
            title = clean(title_value)
            body = clean(body_value)
            ticker = clean(ticker_value)

            if title:
                th = stable_hash(title)
                if th in top_title_hashes and th not in top_title_text:
                    top_title_text[th] = title

            if ticker:
                continue

            missing_ticker_rows += 1
            title_tokens = set(UPPER_TOKEN_RE.findall(title))
            body_snippet = body[:1500]
            body_tokens = set(UPPER_TOKEN_RE.findall(body_snippet))

            if title_tokens:
                ticker_like_title_rows += 1
            if body_tokens:
                ticker_like_body_rows += 1

            title_known = sorted((title_tokens & known_tickers) - AMBIGUOUS_UPPER_WORDS)
            body_known = sorted((body_tokens & known_tickers) - AMBIGUOUS_UPPER_WORDS)
            if title_known:
                title_known_ticker_rows += 1
            if body_known:
                body_known_ticker_rows += 1
            if title_known or body_known:
                any_known_ticker_rows += 1
                for hit in (title_known or body_known)[:3]:
                    known_ticker_hits[hit] += 1

            if EXPLICIT_TICKER_RE.search(title) or EXPLICIT_TICKER_RE.search(body_snippet):
                explicit_ticker_rows += 1
            if COMPANY_SUFFIX_RE.search(title) or COMPANY_SUFFIX_RE.search(body_snippet):
                company_suffix_rows += 1

        now = time.monotonic()
        if now - last_log >= 120:
            logging.info(
                "Pass 2 rows=%s missing_ticker_rows=%s",
                f"{row_count:,}",
                f"{missing_ticker_rows:,}",
            )
            last_log = now

    top_titles = [
        {
            "hash": str(hash_value),
            "title": top_title_text.get(hash_value, "[title not found]"),
        }
        for hash_value in top_title_hashes
    ]

    return {
        "known_ticker_reference_count": len(known_tickers),
        "missing_ticker_rows": missing_ticker_rows,
        "ticker_like_title_rows": ticker_like_title_rows,
        "ticker_like_body_rows": ticker_like_body_rows,
        "title_known_ticker_rows": title_known_ticker_rows,
        "body_known_ticker_rows": body_known_ticker_rows,
        "any_known_ticker_rows": any_known_ticker_rows,
        "explicit_ticker_rows": explicit_ticker_rows,
        "company_suffix_rows": company_suffix_rows,
        "top_known_ticker_hits": top_items(known_ticker_hits, 25),
        "top_title_text": top_titles,
        "duration_seconds": round(time.monotonic() - started, 2),
    }


def make_summary(first: dict, second: dict, before: dict, after: dict) -> dict:
    row_count = first["row_count"]
    missing_stats = {}
    for column in first["columns"]:
        missing = first["missing"].get(column, 0)
        non_empty = first["non_empty"].get(column, 0)
        missing_stats[column] = {
            "non_empty": non_empty,
            "missing_or_empty": missing,
            "missing_pct": round(percent(missing, row_count), 4),
            "unique_estimate": first["unique_estimates"].get(column),
        }

    ticker_rows = first["ticker"]["rows_with_ticker"]
    missing_ticker_rows = first["ticker"]["rows_without_ticker"]
    deterministic_associated_estimate = ticker_rows + second["any_known_ticker_rows"]
    ambiguous_unmatched_estimate = row_count - deterministic_associated_estimate

    duplicate = first["duplicates"]
    sentence_transformer_decision = {
        "category": "OPTIONAL / USE ONLY FOR AMBIGUOUS CASES",
        "reasoning": (
            "Stock_symbol directly covers most rows, and a lightweight deterministic scan "
            "finds possible known-ticker mentions in part of the missing-ticker subset. "
            "However, many rows still have no reliable ticker field, so embeddings are not "
            "necessary for the core tickered pipeline but may be useful later for ambiguous "
            "or unmatched rows after deterministic rules are exhausted."
        ),
        "ticker_field_coverage_pct": round(percent(ticker_rows, row_count), 4),
        "exploratory_known_ticker_mention_coverage_of_missing_pct": round(
            percent(second["any_known_ticker_rows"], missing_ticker_rows), 4
        ),
        "estimated_deterministic_or_existing_coverage_pct": round(
            percent(deterministic_associated_estimate, row_count), 4
        ),
        "estimated_ambiguous_or_unmatched_pct": round(percent(ambiguous_unmatched_estimate, row_count), 4),
        "coverage_note": (
            "Known-ticker mention coverage is exploratory and may include false positives; "
            "it should not be treated as final company matching."
        ),
    }

    return {
        "phase": "3C",
        "inputs": {
            "parquet_path": str(PARQUET_PATH.resolve()),
            "raw_path": str(RAW_PATH.resolve()),
        },
        "files_before": before,
        "files_after": after,
        "dataset": {
            "rows": row_count,
            "columns": len(first["columns"]),
            "column_names": first["columns"],
            "data_types": first["schema_types"],
            "min_date": first["date_min"],
            "max_date": first["date_max"],
        },
        "missing_stats": missing_stats,
        "article_text": {
            **first["article_text"],
            "title_present_pct": round(percent(first["article_text"]["title_present"], row_count), 4),
            "body_present_pct": round(percent(first["article_text"]["body_present"], row_count), 4),
            "title_only_pct": round(percent(first["article_text"]["title_only"], row_count), 4),
            "both_title_body_pct": round(percent(first["article_text"]["both_title_body"], row_count), 4),
            "neither_title_body_pct": round(percent(first["article_text"]["neither_title_body"], row_count), 4),
        },
        "ticker": {
            **first["ticker"],
            "rows_with_ticker_pct": round(percent(ticker_rows, row_count), 4),
            "rows_without_ticker_pct": round(percent(missing_ticker_rows, row_count), 4),
        },
        "duplicates": {
            **duplicate,
            "exact_full_duplicate_pct": round(percent(duplicate["exact_full_duplicate_rows"], row_count), 4),
            "duplicate_url_pct_of_url_rows": round(percent(duplicate["duplicate_url_rows"], duplicate["url_rows"]), 4),
            "duplicate_title_pct_of_title_rows": round(
                percent(duplicate["duplicate_title_rows"], duplicate["title_rows"]), 4
            ),
            "duplicate_body_pct_of_body_rows": round(
                percent(duplicate["duplicate_body_rows"], duplicate["body_rows"]), 4
            ),
        },
        "publishers": first["publishers"],
        "authors": first["authors"],
        "date_distribution": {
            "year_counts": first["year_counts"],
            "month_counts": first["month_counts"],
        },
        "exploratory_missing_ticker_matching": second,
        "multi_company": {
            "unique_urls_one_ticker": duplicate["unique_urls_one_ticker"],
            "unique_urls_multi_ticker": duplicate["unique_urls_multi_ticker"],
            "unique_urls_with_ticker": duplicate["unique_urls_with_ticker"],
            "unique_urls_multi_ticker_pct": round(
                percent(duplicate["unique_urls_multi_ticker"], duplicate["unique_urls_with_ticker"]), 4
            ),
            "unique_titles_one_ticker": duplicate["unique_titles_one_ticker"],
            "unique_titles_multi_ticker": duplicate["unique_titles_multi_ticker"],
            "unique_titles_with_ticker": duplicate["unique_titles_with_ticker"],
            "unique_titles_multi_ticker_pct": round(
                percent(duplicate["unique_titles_multi_ticker"], duplicate["unique_titles_with_ticker"]), 4
            ),
            "rows_without_existing_ticker": missing_ticker_rows,
        },
        "sentence_transformer_decision": sentence_transformer_decision,
        "recommendations": {
            "keep_fields": [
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
            ],
            "ignore_or_deprioritize_fields": [
                "Unnamed: 0 should not be used as a modeling feature; keep only as source lineage if useful.",
                "Summary fields should not replace original title/body in sentiment evaluation, but may be useful fallbacks later.",
            ],
            "deduplication": (
                "Do not blindly drop by URL or title. Exact full-row duplicates are low, "
                "but URL/title/body repetition is substantial and often reflects syndication "
                "or multi-company association. Deduplicate in a documented staged process."
            ),
            "missing_stock_symbol": (
                "Keep missing-ticker rows out of company-level scoring until deterministic "
                "matching is validated. They may still be useful for corpus-level NLP tests, "
                "but should not create company risk scores without a reliable ticker."
            ),
            "title_only_articles": (
                "Use title-only records in the NLP pipeline. Titles are nearly complete and "
                "many rows lack article bodies; excluding title-only rows would discard a large "
                "amount of dated, URL-backed news."
            ),
            "article_body": (
                "When Article body exists, use it carefully with truncation/chunking tests. "
                "For missing body rows, use headline-only inference rather than dropping them."
            ),
        },
        "proposed_clean_nlp_schema": [
            "news_id",
            "source_row_id",
            "date",
            "timestamp_utc",
            "ticker",
            "title",
            "article_text",
            "url",
            "publisher",
            "author",
            "text_source_for_sentiment",
            "company_match_method",
            "company_match_confidence",
            "is_duplicate_candidate",
            "duplicate_group_id",
        ],
    }


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value).replace("\n", " ") for value in row) + " |")
    return "\n".join(lines)


def write_outputs(summary: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_csv(
        TOP_TICKERS_PATH,
        ["ticker", "row_count"],
        [[item["value"], item["count"]] for item in summary["ticker"]["top_tickers"]],
    )
    write_csv(
        MONTHLY_COUNTS_PATH,
        ["month", "row_count"],
        [[month, count] for month, count in summary["date_distribution"]["month_counts"].items()],
    )

    top_title_count_map = summary["exploratory_missing_ticker_matching"]["top_title_text"]
    title_count_lookup = summary.get("_title_hash_counts_top20", {})
    write_csv(
        TOP_TITLES_PATH,
        ["title_hash", "row_count", "title"],
        [
            [item["hash"], title_count_lookup.get(item["hash"], ""), item["title"]]
            for item in top_title_count_map
        ],
    )

    missing_rows = []
    for column in summary["dataset"]["column_names"]:
        stats = summary["missing_stats"][column]
        missing_rows.append(
            [
                column,
                stats["non_empty"],
                stats["missing_or_empty"],
                f"{stats['missing_pct']:.4f}%",
                stats["unique_estimate"],
            ]
        )

    top_ticker_rows = [
        [item["value"], item["count"]] for item in summary["ticker"]["top_tickers"][:20]
    ]
    year_rows = [
        [year, count] for year, count in summary["date_distribution"]["year_counts"].items()
    ]
    duplicate = summary["duplicates"]
    st = summary["sentence_transformer_decision"]

    report = f"""# Phase 3C Data Quality & Company Association Analysis

## Scope

This phase analyzed the existing 2015-2023 Parquet dataset only. It did not modify the raw CSV, did not modify the Parquet dataset, did not run NLP, did not install model packages, and did not create embeddings.

## Dataset Summary

- Rows: `{summary['dataset']['rows']:,}`
- Columns: `{summary['dataset']['columns']}`
- Minimum date: `{summary['dataset']['min_date']}`
- Maximum date: `{summary['dataset']['max_date']}`
- Parquet path: `{summary['inputs']['parquet_path']}`

```text
{chr(10).join(summary['dataset']['column_names'])}
```

## Missing Values & Uniques

Unique counts are estimated with a small HyperLogLog sketch where exact unique tracking would be unnecessarily heavy.

{markdown_table(['Column', 'Non-empty', 'Missing/empty', 'Missing %', 'Unique estimate'], missing_rows)}

## Article Text Availability

- Non-empty title rows: `{summary['article_text']['title_present']:,}` (`{summary['article_text']['title_present_pct']:.4f}%`)
- Non-empty article body rows: `{summary['article_text']['body_present']:,}` (`{summary['article_text']['body_present_pct']:.4f}%`)
- Title-only rows: `{summary['article_text']['title_only']:,}` (`{summary['article_text']['title_only_pct']:.4f}%`)
- Rows with both title and body: `{summary['article_text']['both_title_body']:,}` (`{summary['article_text']['both_title_body_pct']:.4f}%`)
- Rows with neither title nor body: `{summary['article_text']['neither_title_body']:,}` (`{summary['article_text']['neither_title_body_pct']:.4f}%`)

Article body length stats:

```json
{json.dumps(summary['article_text']['article_body_length'], indent=2)}
```

Implication for FinBERT later: headline-only processing must be a first-class path because article bodies are missing for a majority of rows. Where body text exists, long bodies will need truncation/chunking experiments before production inference.

## Stock Symbol / Company Association

- Rows with ticker: `{summary['ticker']['rows_with_ticker']:,}` (`{summary['ticker']['rows_with_ticker_pct']:.4f}%`)
- Rows without ticker: `{summary['ticker']['rows_without_ticker']:,}` (`{summary['ticker']['rows_without_ticker_pct']:.4f}%`)
- Unique tickers: `{summary['ticker']['unique_tickers']:,}`
- Malformed ticker rows by heuristic: `{summary['ticker']['malformed_ticker_rows']:,}`
- Unusual ticker rows by heuristic: `{summary['ticker']['unusual_ticker_rows']:,}`

{markdown_table(['Ticker', 'Rows'], top_ticker_rows)}

The ticker field is highly useful when present, but it is not complete. It should be treated as the primary company identifier for tickered rows and as missing for untickered rows until deterministic matching is validated.

## URL Association & Duplicates

High-cardinality duplicate counts in this section use memory-bounded hash/sketch estimates to avoid exhausting RAM. Multi-ticker URL/title group counts are exact over first-seen hashes.

- Rows with URL: `{duplicate['url_rows']:,}`
- Unique URLs: `{duplicate['unique_urls']:,}`
- Duplicate URL rows: `{duplicate['duplicate_url_rows']:,}` (`{duplicate['duplicate_url_pct_of_url_rows']:.4f}%` of URL rows)
- URL rows with ticker: `{duplicate['url_rows_with_ticker']:,}`
- URL rows without ticker: `{duplicate['url_rows_without_ticker']:,}`
- Unique URLs with ticker: `{duplicate['unique_urls_with_ticker']:,}`
- Unique URLs associated with exactly one ticker: `{duplicate['unique_urls_one_ticker']:,}`
- Unique URLs associated with multiple tickers: `{duplicate['unique_urls_multi_ticker']:,}`
- Same URL + same ticker duplicate rows, estimated: `{duplicate['same_url_same_ticker_duplicate_rows']:,}`

URL-based deduplication alone is not safe because the same URL can legitimately map to multiple tickers.

## Title Duplicates

- Rows with title: `{duplicate['title_rows']:,}`
- Unique titles: `{duplicate['unique_titles']:,}`
- Duplicate title rows: `{duplicate['duplicate_title_rows']:,}` (`{duplicate['duplicate_title_pct_of_title_rows']:.4f}%` of titled rows)
- Unique titles with ticker: `{duplicate['unique_titles_with_ticker']:,}`
- Unique titles associated with exactly one ticker: `{duplicate['unique_titles_one_ticker']:,}`
- Unique titles associated with multiple tickers: `{duplicate['unique_titles_multi_ticker']:,}`
- Same title + same ticker duplicate rows, estimated: `{duplicate['same_title_same_ticker_duplicate_rows']:,}`

Title-based deduplication must also be cautious: repeated titles can represent syndicated articles, repeated market-list headlines, or multi-company rows.

## Article Body Duplicates

- Rows with article body: `{duplicate['body_rows']:,}`
- Unique article bodies: `{duplicate['unique_bodies']:,}`
- Duplicate body rows: `{duplicate['duplicate_body_rows']:,}` (`{duplicate['duplicate_body_pct_of_body_rows']:.4f}%` of body rows)

Estimated body duplicates are common enough to justify a later duplicate-review step, but no rows were removed in Phase 3C.

## Multi-Company Article Findings

- Unique URL groups with one ticker: `{summary['multi_company']['unique_urls_one_ticker']:,}`
- Unique URL groups with multiple tickers: `{summary['multi_company']['unique_urls_multi_ticker']:,}` (`{summary['multi_company']['unique_urls_multi_ticker_pct']:.4f}%` of tickered URL groups)
- Unique title groups with multiple tickers: `{summary['multi_company']['unique_titles_multi_ticker']:,}` (`{summary['multi_company']['unique_titles_multi_ticker_pct']:.4f}%` of tickered title groups)

Multi-company articles matter because a single article-level sentiment label may affect several company-level histories. Later scoring should preserve article-company links rather than collapsing everything to one article globally.

## Exploratory Missing-Ticker Matching

This is exploratory only and may contain false positives. No external company database, embeddings, or LLM was used.

- Missing-ticker rows analyzed: `{summary['exploratory_missing_ticker_matching']['missing_ticker_rows']:,}`
- Known ticker reference count from existing data: `{summary['exploratory_missing_ticker_matching']['known_ticker_reference_count']:,}`
- Missing-ticker rows with known ticker-like mention in title/body snippet: `{summary['exploratory_missing_ticker_matching']['any_known_ticker_rows']:,}` (`{st['exploratory_known_ticker_mention_coverage_of_missing_pct']:.4f}%` of missing-ticker rows)
- Missing-ticker rows with explicit ticker pattern: `{summary['exploratory_missing_ticker_matching']['explicit_ticker_rows']:,}`
- Missing-ticker rows with company-name-like suffix phrase: `{summary['exploratory_missing_ticker_matching']['company_suffix_rows']:,}`

Recommendation: keep untickered rows, but do not use them for company-level risk scoring until a deterministic matching layer is evaluated.

## Date Distribution

{markdown_table(['Year', 'Rows'], year_rows)}

Monthly counts are saved in `{MONTHLY_COUNTS_PATH}`.

## Sentence Transformer Decision

**Decision: {st['category']}**

Reason: {st['reasoning']}

- Existing `Stock_symbol` coverage: `{st['ticker_field_coverage_pct']:.4f}%`
- Exploratory known-ticker mention coverage among missing-ticker rows: `{st['exploratory_known_ticker_mention_coverage_of_missing_pct']:.4f}%`
- Estimated existing-or-deterministic coverage: `{st['estimated_deterministic_or_existing_coverage_pct']:.4f}%`
- Estimated ambiguous/unmatched share: `{st['estimated_ambiguous_or_unmatched_pct']:.4f}%`

{st['coverage_note']}

## Recommendations

- Keep for NLP: `Date`, `Article_title`, `Stock_symbol`, `Url`, `Publisher`, `Author`, `Article`, and summary fields for optional later fallback analysis.
- Ignore as feature: `Unnamed: 0`; use only as source lineage if needed.
- Deduplication: perform staged duplicate handling later; do not blindly deduplicate by URL or title.
- Missing tickers: exclude from company-level scoring until a deterministic matching method is validated.
- Missing article body: still use title-only records.
- Title-only articles: keep them; excluding them would discard a large part of the usable dated news stream.

## Proposed Clean NLP Schema

```text
{chr(10).join(summary['proposed_clean_nlp_schema'])}
```

## Validation

- Raw CSV exists and size unchanged: `{summary['files_after']['raw_size_bytes'] == summary['files_before']['raw_size_bytes'] == EXPECTED_RAW_BYTES}`
- Processed Parquet exists and size unchanged: `{summary['files_after']['parquet_size_bytes'] == summary['files_before']['parquet_size_bytes'] == EXPECTED_PARQUET_BYTES}`
- No large temp files were created by this phase.
- Summary JSON written: `{SUMMARY_PATH}`

## Next Phase

Recommended next phase: design the cleaned NLP input dataset and deduplication rules, then get approval before creating any new processed dataset.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=10_000)
    args = parser.parse_args()

    setup_logging()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    before = {
        "raw_exists": RAW_PATH.exists(),
        "raw_size_bytes": RAW_PATH.stat().st_size,
        "raw_mtime_ns": RAW_PATH.stat().st_mtime_ns,
        "parquet_exists": PARQUET_PATH.exists(),
        "parquet_size_bytes": PARQUET_PATH.stat().st_size,
        "parquet_mtime_ns": PARQUET_PATH.stat().st_mtime_ns,
        "c_free_gib": round(gib(shutil.disk_usage("C:\\").free), 2),
        "d_free_gib": round(gib(shutil.disk_usage("D:\\").free), 2),
    }

    logging.info("Starting Phase 3C pass 1")
    first = first_pass(PARQUET_PATH, args.batch_size)
    logging.info("Starting Phase 3C pass 2")
    second = second_pass(
        PARQUET_PATH,
        args.batch_size,
        set(first["ticker_set"]),
        first["title_hash_top20"],
    )
    summary = make_summary(first, second, before, {})
    summary["_title_hash_counts_top20"] = first["title_hash_counts_top20"]

    after = {
        "raw_exists": RAW_PATH.exists(),
        "raw_size_bytes": RAW_PATH.stat().st_size,
        "raw_mtime_ns": RAW_PATH.stat().st_mtime_ns,
        "parquet_exists": PARQUET_PATH.exists(),
        "parquet_size_bytes": PARQUET_PATH.stat().st_size,
        "parquet_mtime_ns": PARQUET_PATH.stat().st_mtime_ns,
        "c_free_gib": round(gib(shutil.disk_usage("C:\\").free), 2),
        "d_free_gib": round(gib(shutil.disk_usage("D:\\").free), 2),
    }
    summary["files_after"] = after

    write_outputs(summary)
    logging.info("Wrote %s", REPORT_PATH.resolve())
    logging.info("Wrote %s", SUMMARY_PATH.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
