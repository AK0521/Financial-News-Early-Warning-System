from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = PROJECT_ROOT / "cache"

# Hugging Face reads cache paths during import, so set these before importing
# huggingface_hub/transformers. This keeps model artifacts on D:.
for _key, _path in {
    "HF_HOME": CACHE_ROOT / "huggingface",
    "HF_HUB_CACHE": CACHE_ROOT / "huggingface/hub",
    "HF_XET_CACHE": CACHE_ROOT / "huggingface/xet",
    "TRANSFORMERS_CACHE": CACHE_ROOT / "huggingface/transformers",
    "TORCH_HOME": CACHE_ROOT / "torch",
}.items():
    _path.mkdir(parents=True, exist_ok=True)
    os.environ[_key] = str(_path)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import model_info
from transformers import AutoModelForSequenceClassification, AutoTokenizer


CLEAN_PARQUET = PROJECT_ROOT / "data/processed/fnspid_news_clean_2015_2023.parquet"
OUTPUT_DIR = PROJECT_ROOT / "docs/phase4_nlp_benchmark"
SAMPLE_PARQUET = OUTPUT_DIR / "phase4_benchmark_sample.parquet"
REPORT_PATH = OUTPUT_DIR / "phase4_nlp_benchmark_report.md"
SUMMARY_PATH = OUTPUT_DIR / "phase4_nlp_benchmark_summary.json"
LOG_PATH = PROJECT_ROOT / "logs/phase4_nlp_benchmark.log"

MODEL_ID = "ProsusAI/finbert"
TARGET_SAMPLE_ROWS = 12_000
FINBERT_BENCHMARK_ROWS = 1_024
RANDOM_SEED = 20260814

SAMPLE_COLUMNS = [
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
    "beating",
    "raise",
    "raises",
    "raised",
    "upgrade",
    "upgraded",
    "outperform",
    "bullish",
    "gain",
    "gains",
    "growth",
    "profit",
    "profits",
    "record",
    "strong",
    "surge",
    "surges",
    "rally",
    "rallies",
    "positive",
    "approval",
    "approved",
    "expands",
    "expansion",
    "higher",
    "tops",
    "increase",
    "increases",
    "improved",
    "improves",
}

NEGATIVE_TERMS = {
    "miss",
    "misses",
    "missed",
    "cut",
    "cuts",
    "downgrade",
    "downgraded",
    "underperform",
    "bearish",
    "loss",
    "losses",
    "decline",
    "declines",
    "drop",
    "drops",
    "falls",
    "fell",
    "plunge",
    "plunges",
    "lawsuit",
    "probe",
    "investigation",
    "warning",
    "warns",
    "bankruptcy",
    "fraud",
    "weak",
    "negative",
    "risk",
    "risks",
    "recall",
    "halt",
    "slump",
    "slumps",
}


def setup_environment() -> None:
    cache_root = PROJECT_ROOT / "cache"
    values = {
        "TEMP": cache_root / "tmp",
        "TMP": cache_root / "tmp",
        "PIP_CACHE_DIR": cache_root / "pip",
        "HF_HOME": cache_root / "huggingface",
        "HF_HUB_CACHE": cache_root / "huggingface/hub",
        "HF_XET_CACHE": cache_root / "huggingface/xet",
        "TRANSFORMERS_CACHE": cache_root / "huggingface/transformers",
        "TORCH_HOME": cache_root / "torch",
    }
    for key, path in values.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def setup_logging() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def gib(num_bytes: int | float) -> float:
    return num_bytes / 1024**3


def pct(numerator: int | float, denominator: int | float) -> float:
    return 0.0 if denominator == 0 else 100 * numerator / denominator


def clean(value: object) -> str:
    return "" if value is None else str(value)


def hash64(value: str) -> int:
    import hashlib

    return int.from_bytes(hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=8).digest(), "big")


class HyperLogLog:
    def __init__(self, p: int = 14) -> None:
        self.p = p
        self.m = 1 << p
        self.registers = bytearray(self.m)
        self.alpha = 0.7213 / (1 + 1.079 / self.m)

    def add(self, value: str) -> None:
        x = hash64(value)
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

    def add(self, value: int, limit: int = 200_000) -> None:
        self.count += 1
        self.total += value
        self.min_value = value if self.min_value is None else min(self.min_value, value)
        self.max_value = max(self.max_value, value)
        if len(self.sample) < limit:
            self.sample.append(value)
        else:
            j = random.randint(0, self.count - 1)
            if j < limit:
                self.sample[j] = value

    def summary(self) -> dict[str, float | int | None]:
        result: dict[str, float | int | None] = {
            "count": self.count,
            "min": self.min_value,
            "mean": round(self.total / self.count, 2) if self.count else 0,
            "max": self.max_value,
        }
        if self.sample:
            values = sorted(self.sample)
            for q, label in [(0.25, "p25"), (0.5, "median"), (0.75, "p75"), (0.9, "p90"), (0.95, "p95"), (0.99, "p99")]:
                idx = min(int(q * (len(values) - 1)), len(values) - 1)
                result[label] = values[idx]
        return result


def inspect_and_sample(sample_size: int, batch_size: int) -> dict:
    random.seed(RANDOM_SEED)
    parquet = pq.ParquetFile(CLEAN_PARQUET)
    columns = parquet.schema_arrow.names
    missing = [column for column in SAMPLE_COLUMNS if column not in columns]
    if missing:
        raise RuntimeError(f"Clean Parquet missing expected columns: {missing}")

    text_length_stats = LengthStats()
    title_length_stats = LengthStats()
    year_counts = Counter()
    month_counts = Counter()
    ticker_counts = Counter()
    body_counts = Counter()
    event_hll = HyperLogLog(p=15)
    article_hll = HyperLogLog(p=15)
    event_first_ticker: dict[int, str] = {}
    multi_ticker_event_hashes: set[int] = set()

    strata: dict[tuple[str, bool], list[dict[str, object]]] = defaultdict(list)
    strata_seen = Counter()
    quota = max(1, sample_size // 18)
    fallback: list[dict[str, object]] = []
    fallback_seen = 0

    rows = 0
    started = time.perf_counter()
    for batch in parquet.iter_batches(batch_size=batch_size, columns=SAMPLE_COLUMNS):
        data = {column: batch.column(i).to_pylist() for i, column in enumerate(SAMPLE_COLUMNS)}
        for i in range(batch.num_rows):
            rows += 1
            date = clean(data["date"][i])
            year = date[:4]
            month = date[:7]
            has_body = bool(data["has_article_body"][i])
            ticker = clean(data["stock_symbol"][i])
            title = clean(data["article_title"][i])
            text = clean(data["text"][i])
            event_id = clean(data["event_group_id"][i])
            article_id = clean(data["article_id"][i])

            year_counts[year] += 1
            month_counts[month] += 1
            ticker_counts[ticker] += 1
            body_counts["title_plus_body" if has_body else "title_only"] += 1
            text_length_stats.add(int(data["text_length"][i]))
            title_length_stats.add(len(title))
            event_hll.add(event_id)
            article_hll.add(article_id)

            event_hash = hash64(event_id)
            first_ticker = event_first_ticker.get(event_hash)
            if first_ticker is None:
                event_first_ticker[event_hash] = ticker
            elif first_ticker != ticker:
                multi_ticker_event_hashes.add(event_hash)

            record = {column: data[column][i] for column in SAMPLE_COLUMNS}
            key = (year, has_body)
            strata_seen[key] += 1
            bucket = strata[key]
            if len(bucket) < quota:
                bucket.append(record)
            else:
                j = random.randint(0, strata_seen[key] - 1)
                if j < quota:
                    bucket[j] = record

            fallback_seen += 1
            if len(fallback) < sample_size:
                fallback.append(record)
            else:
                j = random.randint(0, fallback_seen - 1)
                if j < sample_size:
                    fallback[j] = record

    sample_records = [record for bucket in strata.values() for record in bucket]
    if len(sample_records) < sample_size:
        existing_ids = {record["source_row_id"] for record in sample_records}
        for record in fallback:
            if record["source_row_id"] not in existing_ids:
                sample_records.append(record)
                existing_ids.add(record["source_row_id"])
                if len(sample_records) >= sample_size:
                    break
    sample_records = sample_records[:sample_size]
    write_sample_parquet(sample_records)

    return {
        "duration_seconds": round(time.perf_counter() - started, 2),
        "metadata_rows": parquet.metadata.num_rows,
        "row_groups": parquet.metadata.num_row_groups,
        "columns": columns,
        "schema": {field.name: str(field.type) for field in parquet.schema_arrow},
        "rows_scanned": rows,
        "text_length": text_length_stats.summary(),
        "title_length": title_length_stats.summary(),
        "year_counts": dict(sorted(year_counts.items())),
        "monthly_volume_top10": [{"month": m, "rows": c} for m, c in month_counts.most_common(10)],
        "top_tickers": [{"ticker": t, "rows": c} for t, c in ticker_counts.most_common(25)],
        "body_counts": dict(body_counts),
        "body_present_pct": round(pct(body_counts["title_plus_body"], rows), 4),
        "title_only_pct": round(pct(body_counts["title_only"], rows), 4),
        "unique_event_groups_estimated": event_hll.estimate(),
        "unique_article_ids_estimated": article_hll.estimate(),
        "multi_ticker_event_groups_exact_hash_count": len(multi_ticker_event_hashes),
        "sample_rows": len(sample_records),
        "sample_path": str(SAMPLE_PARQUET.resolve()),
        "sample_size_bytes": SAMPLE_PARQUET.stat().st_size,
    }


def write_sample_parquet(records: list[dict[str, object]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    arrays = []
    for column in SAMPLE_COLUMNS:
        if column == "has_article_body":
            arrays.append(pa.array((bool(r[column]) for r in records), type=pa.bool_()))
        elif column == "text_length":
            arrays.append(pa.array((int(r[column]) for r in records), type=pa.int32()))
        else:
            arrays.append(pa.array((clean(r[column]) for r in records), type=pa.string()))
    table = pa.Table.from_arrays(arrays, names=SAMPLE_COLUMNS)
    pq.write_table(table, SAMPLE_PARQUET, compression="zstd", use_dictionary=True)


def read_sample_texts(limit: int | None = None) -> list[dict[str, object]]:
    table = pq.read_table(SAMPLE_PARQUET, columns=SAMPLE_COLUMNS)
    data = table.to_pydict()
    rows = []
    total = len(data["text"])
    n = total if limit is None else min(limit, total)
    for i in range(n):
        rows.append({column: data[column][i] for column in SAMPLE_COLUMNS})
    return rows


def lexicon_baseline(rows: list[dict[str, object]]) -> dict:
    token_re = re.compile(r"[A-Za-z][A-Za-z\-']+")
    started = time.perf_counter()
    labels = Counter()
    score_sum = 0
    for row in rows:
        tokens = [t.lower() for t in token_re.findall(clean(row["text"]))]
        pos = sum(1 for token in tokens if token in POSITIVE_TERMS)
        neg = sum(1 for token in tokens if token in NEGATIVE_TERMS)
        score = pos - neg
        score_sum += score
        if score > 0:
            labels["positive"] += 1
        elif score < 0:
            labels["negative"] += 1
        else:
            labels["neutral"] += 1
    elapsed = time.perf_counter() - started
    return {
        "rows": len(rows),
        "duration_seconds": round(elapsed, 4),
        "rows_per_second": round(len(rows) / elapsed, 2) if elapsed else None,
        "label_counts": dict(labels),
        "mean_score": round(score_sum / len(rows), 4) if rows else 0,
        "notes": "Fast transparent keyword baseline; not a production sentiment model.",
    }


def gpu_snapshot() -> dict[str, object]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode != 0:
            return {"available": False, "error": result.stderr.strip()}
        line = result.stdout.strip().splitlines()[0]
        name, total, used, util = [part.strip() for part in line.split(",")]
        return {
            "available": True,
            "name": name,
            "memory_total_mib": int(total),
            "memory_used_mib": int(used),
            "utilization_pct": int(util),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def inspect_model_info() -> dict:
    info = model_info(MODEL_ID, files_metadata=True)
    files = []
    total_size = 0
    for sibling in info.siblings:
        size = getattr(sibling, "size", None) or 0
        total_size += size
        files.append({"name": sibling.rfilename, "size_bytes": size})
    return {
        "model_id": MODEL_ID,
        "sha": info.sha,
        "pipeline_tag": info.pipeline_tag,
        "tags": sorted(info.tags or []),
        "library_name": info.library_name,
        "total_file_size_bytes": total_size,
        "total_file_size_mb": round(total_size / 1024**2, 2),
        "largest_files": sorted(files, key=lambda item: item["size_bytes"], reverse=True)[:8],
    }


def finbert_benchmark(rows: list[dict[str, object]], batch_size: int, max_length: int) -> dict:
    process = psutil.Process()
    gpu_before = gpu_snapshot()
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")

    started_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, use_safetensors=True)
    model.to(device)
    model.eval()
    load_seconds = time.perf_counter() - started_load
    memory_after_load_mb = process.memory_info().rss / 1024**2

    texts = [clean(row["text"]) for row in rows]
    label_counts = Counter()
    confidence_sum = 0.0
    preprocessing_seconds = 0.0
    inference_seconds = 0.0
    started_total = time.perf_counter()

    id2label = getattr(model.config, "id2label", {})
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            t0 = time.perf_counter()
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            preprocessing_seconds += time.perf_counter() - t0
            inputs = {key: value.to(device) for key, value in inputs.items()}
            t1 = time.perf_counter()
            outputs = model(**inputs)
            if cuda_available:
                torch.cuda.synchronize()
            inference_seconds += time.perf_counter() - t1
            probs = torch.softmax(outputs.logits.detach().cpu(), dim=1).numpy()
            for row_probs in probs:
                idx = int(np.argmax(row_probs))
                label = str(id2label.get(idx, idx)).lower()
                label_counts[label] += 1
                confidence_sum += float(row_probs[idx])

    total_seconds = time.perf_counter() - started_total
    gpu_after = gpu_snapshot()
    rows_per_second = len(rows) / total_seconds if total_seconds else 0
    return {
        "model_id": MODEL_ID,
        "rows": len(rows),
        "device": str(device),
        "torch_version": torch.__version__,
        "torch_cuda_available": cuda_available,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "batch_size": batch_size,
        "max_length": max_length,
        "model_load_seconds": round(load_seconds, 3),
        "preprocessing_seconds": round(preprocessing_seconds, 3),
        "inference_seconds": round(inference_seconds, 3),
        "total_scored_seconds": round(total_seconds, 3),
        "rows_per_second": round(rows_per_second, 4),
        "estimated_100k_seconds": round(100_000 / rows_per_second, 2) if rows_per_second else None,
        "estimated_1m_seconds": round(1_000_000 / rows_per_second, 2) if rows_per_second else None,
        "estimated_all_seconds": round(4_536_118 / rows_per_second, 2) if rows_per_second else None,
        "estimated_all_hours": round((4_536_118 / rows_per_second) / 3600, 2) if rows_per_second else None,
        "label_counts": dict(label_counts),
        "mean_confidence": round(confidence_sum / len(rows), 4) if rows else None,
        "process_rss_mb_after_load": round(memory_after_load_mb, 2),
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
    }


def seconds_to_hms(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def estimate_sentiment_output_size(rows: int = 4_536_118) -> dict:
    # Approximation for article_id, ticker, three float probabilities, label, model metadata.
    bytes_per_row_parquet = 90
    parquet_bytes = rows * bytes_per_row_parquet
    return {
        "assumed_bytes_per_row_parquet": bytes_per_row_parquet,
        "estimated_rows": rows,
        "estimated_parquet_bytes": parquet_bytes,
        "estimated_parquet_mb": round(parquet_bytes / 1024**2, 2),
        "note": "Order-of-magnitude estimate for compact Parquet sentiment outputs; actual size should be measured on a pilot.",
    }


def write_report(summary: dict) -> None:
    model = summary["model_info"]
    finbert = summary["finbert_benchmark"]
    lexicon = summary["lexicon_baseline"]
    inspect = summary["dataset_inspection"]
    output_size = summary["sentiment_output_size_estimate"]
    environment = summary["environment"]

    report = f"""# Phase 4 NLP Benchmark

## Scope

This phase benchmarked NLP approaches on a small representative sample from the clean Phase 3E dataset. It did not run inference on the full `4,536,118` rows, did not create sentiment outputs for the full dataset, did not use stock-price data, and did not build database/API/dashboard components.

## Dataset Inspection

- Clean dataset: `{CLEAN_PARQUET}`
- Rows: `{inspect['metadata_rows']:,}`
- Row groups: `{inspect['row_groups']}`
- Sample rows written: `{inspect['sample_rows']:,}`
- Sample file: `{inspect['sample_path']}`
- Sample size: `{inspect['sample_size_bytes']:,}` bytes
- Body-present rows: `{inspect['body_counts'].get('title_plus_body', 0):,}` (`{inspect['body_present_pct']:.4f}%`)
- Title-only rows: `{inspect['body_counts'].get('title_only', 0):,}` (`{inspect['title_only_pct']:.4f}%`)
- Estimated unique event groups: `{inspect['unique_event_groups_estimated']:,}`
- Exact multi-ticker event groups observed by hash: `{inspect['multi_ticker_event_groups_exact_hash_count']:,}`

Schema:

```text
{chr(10).join(inspect['columns'])}
```

Text length:

```json
{json.dumps(inspect['text_length'], indent=2)}
```

## Text Input Design

Use the Phase 3E `text` field:

- `article_title + " [SEP] " + article_body` when body exists
- `article_title` only when body is missing

Preserve `article_id`, `event_group_id`, `source_row_id`, `date`, `stock_symbol`, `article_title`, and `text` for every inference output.

## Model Candidate

Baseline transformer model: `{MODEL_ID}`

- Hugging Face SHA: `{model['sha']}`
- Pipeline tag: `{model['pipeline_tag']}`
- Library: `{model['library_name']}`
- Total repository file size from HF metadata: `{model['total_file_size_mb']}` MB
- Largest files: `{model['largest_files']}`

This model is a practical FinBERT baseline, but it should not be assumed final until compared against Modern-FinBERT and labeled evaluation datasets in a later phase.

## Runtime and Cache Location

- Python executable: `{environment['python_executable']}`
- Hugging Face home: `{environment['cache_paths']['hf_home']}`
- Hugging Face hub cache: `{environment['cache_paths']['hf_hub_cache']}`
- Torch cache: `{environment['cache_paths']['torch_home']}`
- Temp directory: `{environment['cache_paths']['temp']}`

The benchmark script sets these paths before importing Hugging Face/Transformers so model artifacts stay under the project cache on D:.

## Lightweight Baseline

Financial keyword baseline:

- Rows scored: `{lexicon['rows']:,}`
- Runtime: `{lexicon['duration_seconds']}` seconds
- Speed: `{lexicon['rows_per_second']}` rows/sec
- Label counts: `{lexicon['label_counts']}`

This is useful as a smoke-test and transparent speed baseline, not as the production sentiment model.

## FinBERT Benchmark

- Rows scored: `{finbert['rows']:,}`
- Device: `{finbert['device']}`
- Torch: `{finbert['torch_version']}`
- CUDA available in project venv: `{finbert['torch_cuda_available']}`
- Batch size: `{finbert['batch_size']}`
- Max tokens: `{finbert['max_length']}`
- Model load time: `{finbert['model_load_seconds']}` seconds
- Tokenization/preprocessing time: `{finbert['preprocessing_seconds']}` seconds
- Model inference time: `{finbert['inference_seconds']}` seconds
- Total scoring time: `{finbert['total_scored_seconds']}` seconds
- Throughput: `{finbert['rows_per_second']}` rows/sec
- Label counts: `{finbert['label_counts']}`
- Mean confidence: `{finbert['mean_confidence']}`

Estimated runtime at measured throughput:

- 100K rows: `{seconds_to_hms(finbert['estimated_100k_seconds'])}`
- 1M rows: `{seconds_to_hms(finbert['estimated_1m_seconds'])}`
- All `4,536,118` rows: `{seconds_to_hms(finbert['estimated_all_seconds'])}` (`{finbert['estimated_all_hours']}` hours)

GPU snapshot before/after:

```json
{json.dumps({'before': finbert['gpu_before'], 'after': finbert['gpu_after']}, indent=2)}
```

## Recommendation

1. Use FinBERT as the first transformer baseline, but do not run full inference yet.
2. The current project venv installed `torch` as CPU-only, so the RTX 3050 was detected by `nvidia-smi` but not usable by PyTorch in this run.
3. Full CPU inference over all rows is technically possible but slow. Before full inference, decide whether to install a CUDA-enabled Torch wheel into the project venv or run on a machine/cloud environment with stronger GPU support.
4. Sentence Transformers should not be used for baseline sentiment. They remain optional only for unresolved/ambiguous company matching.
5. Use a restartable batch inference pipeline with incremental Parquet output.
6. Use a pilot sequence: 10K rows, then 100K rows, then full run only after runtime and disk estimates are acceptable.

Recommended batch size from this run: `{finbert['batch_size']}` on CPU. Re-benchmark batch size if CUDA-enabled Torch is installed.

## Sentiment Output Size Estimate

Estimated compact Parquet output:

- Rows: `{output_size['estimated_rows']:,}`
- Assumed bytes/row: `{output_size['assumed_bytes_per_row_parquet']}`
- Estimated size: `{output_size['estimated_parquet_mb']}` MB

Actual output size should be measured on a 10K or 100K pilot.

## Phase 5 Recommendation

Phase 5 should:

- Fix the runtime decision: CPU-only local inference vs CUDA-enabled Torch install vs external GPU.
- Add a restartable sentiment inference script.
- Process only a 10K pilot first.
- Save article-level sentiment predictions incrementally.
- Avoid full 4.536M-row inference until pilot throughput and disk usage are accepted.

## Files Created

- `{SAMPLE_PARQUET}`
- `{REPORT_PATH}`
- `{SUMMARY_PATH}`

## Stop

Phase 4 is complete. Do not start Phase 5 until explicitly approved.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=TARGET_SAMPLE_ROWS)
    parser.add_argument("--scan-batch-size", type=int, default=50_000)
    parser.add_argument("--finbert-rows", type=int, default=FINBERT_BENCHMARK_ROWS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    setup_environment()
    setup_logging()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    before_disk = {
        "c_free_gib": round(gib(shutil.disk_usage("C:\\").free), 4),
        "d_free_gib": round(gib(shutil.disk_usage("D:\\").free), 4),
    }

    logging.info("Inspecting clean dataset and creating deterministic benchmark sample")
    dataset_inspection = inspect_and_sample(args.sample_size, args.scan_batch_size)
    sample_rows = read_sample_texts()
    lexicon = lexicon_baseline(sample_rows)
    finbert_rows = read_sample_texts(limit=args.finbert_rows)

    logging.info("Inspecting model metadata for %s", MODEL_ID)
    model_meta = inspect_model_info()
    logging.info("Running FinBERT benchmark on %s rows", len(finbert_rows))
    finbert = finbert_benchmark(finbert_rows, args.batch_size, args.max_length)

    after_disk = {
        "c_free_gib": round(gib(shutil.disk_usage("C:\\").free), 4),
        "d_free_gib": round(gib(shutil.disk_usage("D:\\").free), 4),
    }
    summary = {
        "phase": "4",
        "dataset_inspection": dataset_inspection,
        "model_info": model_meta,
        "lexicon_baseline": lexicon,
        "finbert_benchmark": finbert,
        "sentiment_output_size_estimate": estimate_sentiment_output_size(),
        "disk": {"before": before_disk, "after": after_disk},
        "environment": {
            "python_executable": str(Path(os.sys.executable).resolve()),
            "torch_version": torch.__version__,
            "torch_cuda_available": torch.cuda.is_available(),
            "cache_paths": {
                "hf_home": os.environ.get("HF_HOME"),
                "hf_hub_cache": os.environ.get("HF_HUB_CACHE"),
                "hf_xet_cache": os.environ.get("HF_XET_CACHE"),
                "transformers_cache": os.environ.get("TRANSFORMERS_CACHE"),
                "torch_home": os.environ.get("TORCH_HOME"),
                "temp": os.environ.get("TEMP"),
            },
            "device_recommendation": "CPU-only benchmark completed; install CUDA-enabled Torch separately before GPU full-run inference.",
        },
        "explicitly_not_done": [
            "No full-dataset NLP inference",
            "No sentiment output dataset for all rows",
            "No Sentence Transformers",
            "No fine-tuning",
            "No stock-price data",
            "No database/API/dashboard",
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary)
    logging.info("Wrote %s", REPORT_PATH)
    logging.info("Wrote %s", SUMMARY_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
