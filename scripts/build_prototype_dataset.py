from __future__ import annotations

import json
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_PARQUET = PROJECT_ROOT / "data/processed/fnspid_news_clean_2015_2023.parquet"
OUTPUT_DIR = PROJECT_ROOT / "data/prototype"
OUTPUT_PARQUET = OUTPUT_DIR / "news_prototype.parquet"
VALIDATION_JSON = OUTPUT_DIR / "news_prototype_validation.json"
TARGET_ROWS = 25_000
RANDOM_SEED = 20260816

KEEP_COLUMNS = [
    "article_id",
    "event_group_id",
    "source_row_id",
    "date",
    "stock_symbol",
    "article_title",
    "text",
    "has_article_body",
    "text_length",
]

POSITIVE_TERMS = {
    "beat",
    "beats",
    "upgrade",
    "upgraded",
    "bullish",
    "gain",
    "gains",
    "growth",
    "profit",
    "profits",
    "strong",
    "surge",
    "rally",
    "approval",
    "approved",
    "higher",
    "tops",
    "improved",
}

NEGATIVE_TERMS = {
    "miss",
    "misses",
    "cut",
    "cuts",
    "downgrade",
    "downgraded",
    "bearish",
    "loss",
    "losses",
    "decline",
    "drop",
    "falls",
    "plunge",
    "lawsuit",
    "probe",
    "investigation",
    "warning",
    "warns",
    "bankruptcy",
    "fraud",
    "weak",
    "risk",
    "recall",
    "halt",
    "slump",
}


def clean(value: object) -> str:
    return "" if value is None else str(value)


def sentiment_hint(title: str, text: str) -> str:
    snippet = f"{title} {text[:600]}".lower()
    tokens = re.findall(r"[a-z][a-z\-']+", snippet)
    pos = sum(1 for token in tokens if token in POSITIVE_TERMS)
    neg = sum(1 for token in tokens if token in NEGATIVE_TERMS)
    if pos > neg:
        return "positive_hint"
    if neg > pos:
        return "negative_hint"
    return "neutral_hint"


def reservoir_add(bucket: list[dict[str, object]], seen: int, record: dict[str, object], quota: int) -> None:
    if len(bucket) < quota:
        bucket.append(record)
        return
    j = random.randint(0, seen - 1)
    if j < quota:
        bucket[j] = record


def write_records(records: list[dict[str, object]]) -> None:
    arrays = []
    for column in KEEP_COLUMNS + ["sentiment_hint"]:
        if column == "has_article_body":
            arrays.append(pa.array((bool(r[column]) for r in records), type=pa.bool_()))
        elif column == "text_length":
            arrays.append(pa.array((int(r[column]) for r in records), type=pa.int32()))
        else:
            arrays.append(pa.array((clean(r[column]) for r in records), type=pa.string()))
    table = pa.Table.from_arrays(arrays, names=KEEP_COLUMNS + ["sentiment_hint"])
    pq.write_table(table, OUTPUT_PARQUET, compression="zstd", use_dictionary=True)


def validate_dataset() -> dict[str, object]:
    table = pq.read_table(OUTPUT_PARQUET)
    data = table.to_pydict()
    row_count = table.num_rows
    pair_counts = Counter(zip(data["article_id"], data["stock_symbol"]))
    date_values = [d for d in data["date"] if d]
    validation = {
        "path": str(OUTPUT_PARQUET.resolve()),
        "row_count": row_count,
        "file_size_bytes": OUTPUT_PARQUET.stat().st_size,
        "missing_ticker": sum(1 for value in data["stock_symbol"] if not clean(value).strip()),
        "missing_title": sum(1 for value in data["article_title"] if not clean(value).strip()),
        "missing_text": sum(1 for value in data["text"] if not clean(value).strip()),
        "date_min": min(date_values) if date_values else None,
        "date_max": max(date_values) if date_values else None,
        "duplicate_article_id_stock_symbol": sum(1 for count in pair_counts.values() if count > 1),
        "unique_tickers": len(set(data["stock_symbol"])),
        "year_counts": dict(Counter(str(d)[:4] for d in data["date"])),
        "sentiment_hint_counts": dict(Counter(data["sentiment_hint"])),
        "body_counts": dict(Counter("title_plus_body" if v else "title_only" for v in data["has_article_body"])),
        "columns": table.schema.names,
    }
    validation["valid"] = (
        20_000 <= row_count <= 30_000
        and validation["missing_ticker"] == 0
        and validation["missing_title"] == 0
        and validation["missing_text"] == 0
        and validation["duplicate_article_id_stock_symbol"] == 0
        and validation["date_min"] >= "2015-01-01"
        and validation["date_max"] <= "2023-12-31"
    )
    return validation


def main() -> int:
    random.seed(RANDOM_SEED)
    started = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    before_disk = {
        "d_free_gib": round(shutil.disk_usage("D:\\").free / 1024**3, 4),
        "c_free_gib": round(shutil.disk_usage("C:\\").free / 1024**3, 4),
    }

    parquet = pq.ParquetFile(CLEAN_PARQUET)
    quota = 1_050
    strata: dict[tuple[str, str, bool], list[dict[str, object]]] = defaultdict(list)
    strata_seen = Counter()
    fallback: list[dict[str, object]] = []
    fallback_seen = 0
    duplicate_guard: set[tuple[str, str]] = set()
    rows_seen = 0

    for batch in parquet.iter_batches(batch_size=50_000, columns=KEEP_COLUMNS):
        data = {column: batch.column(i).to_pylist() for i, column in enumerate(KEEP_COLUMNS)}
        for i in range(batch.num_rows):
            rows_seen += 1
            ticker = clean(data["stock_symbol"][i]).strip()
            title = clean(data["article_title"][i]).strip()
            text = clean(data["text"][i]).strip()
            date = clean(data["date"][i]).strip()
            article_id = clean(data["article_id"][i]).strip()
            pair = (article_id, ticker)
            if not ticker or not title or not text or not date or pair in duplicate_guard:
                continue
            duplicate_guard.add(pair)
            hint = sentiment_hint(title, text)
            record = {column: data[column][i] for column in KEEP_COLUMNS}
            record["sentiment_hint"] = hint
            key = (date[:4], hint, bool(data["has_article_body"][i]))
            strata_seen[key] += 1
            reservoir_add(strata[key], strata_seen[key], record, quota)

            fallback_seen += 1
            if len(fallback) < TARGET_ROWS:
                fallback.append(record)
            else:
                j = random.randint(0, fallback_seen - 1)
                if j < TARGET_ROWS:
                    fallback[j] = record

    records = [record for bucket in strata.values() for record in bucket]
    random.shuffle(records)
    if len(records) < TARGET_ROWS:
        existing = {(clean(r["article_id"]), clean(r["stock_symbol"])) for r in records}
        for record in fallback:
            key = (clean(record["article_id"]), clean(record["stock_symbol"]))
            if key in existing:
                continue
            records.append(record)
            existing.add(key)
            if len(records) >= TARGET_ROWS:
                break
    records = records[:TARGET_ROWS]
    write_records(records)

    validation = validate_dataset()
    validation.update(
        {
            "source_clean_parquet": str(CLEAN_PARQUET.resolve()),
            "target_rows": TARGET_ROWS,
            "rows_seen_from_clean_dataset": rows_seen,
            "random_seed": RANDOM_SEED,
            "sampling_method": "deterministic reservoir sampling stratified by year, heuristic sentiment bucket, and title/body availability",
            "duration_seconds": round(time.perf_counter() - started, 2),
            "disk_before": before_disk,
            "disk_after": {
                "d_free_gib": round(shutil.disk_usage("D:\\").free / 1024**3, 4),
                "c_free_gib": round(shutil.disk_usage("C:\\").free / 1024**3, 4),
            },
        }
    )
    VALIDATION_JSON.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(json.dumps(validation, indent=2))
    if not validation["valid"]:
        raise SystemExit("Prototype validation failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
