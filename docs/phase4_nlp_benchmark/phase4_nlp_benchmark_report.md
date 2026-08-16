# Phase 4 NLP Benchmark

## Scope

This phase benchmarked NLP approaches on a small representative sample from the clean Phase 3E dataset. It did not run inference on the full `4,536,118` rows, did not create sentiment outputs for the full dataset, did not use stock-price data, and did not build database/API/dashboard components.

## Dataset Inspection

- Clean dataset: `D:\Projects\financial-news-risk-monitor\data\processed\fnspid_news_clean_2015_2023.parquet`
- Rows: `4,536,118`
- Row groups: `91`
- Sample rows written: `12,000`
- Sample file: `D:\Projects\financial-news-risk-monitor\docs\phase4_nlp_benchmark\phase4_benchmark_sample.parquet`
- Sample size: `12,650,816` bytes
- Body-present rows: `2,268,527` (`50.0103%`)
- Title-only rows: `2,267,591` (`49.9897%`)
- Estimated unique event groups: `2,196,442`
- Exact multi-ticker event groups observed by hash: `684,646`

Schema:

```text
event_group_id
article_id
article_datetime
date
stock_symbol
article_title
article_body
text
publisher
author
url
source_row_id
has_article_body
text_length
```

Text length:

```json
{
  "count": 4536118,
  "min": 2,
  "mean": 2365.04,
  "max": 342158,
  "p25": 59,
  "median": 255,
  "p75": 3899,
  "p90": 5830,
  "p95": 7071,
  "p99": 13287
}
```

## Text Input Design

Use the Phase 3E `text` field:

- `article_title + " [SEP] " + article_body` when body exists
- `article_title` only when body is missing

Preserve `article_id`, `event_group_id`, `source_row_id`, `date`, `stock_symbol`, `article_title`, and `text` for every inference output.

## Model Candidate

Baseline transformer model: `ProsusAI/finbert`

- Hugging Face SHA: `4556d13015211d73dccd3fdd39d39232506f3e43`
- Pipeline tag: `text-classification`
- Library: `transformers`
- Total repository file size from HF metadata: `1253.48` MB
- Largest files: `[{'name': 'tf_model.h5', 'size_bytes': 438196200}, {'name': 'pytorch_model.bin', 'size_bytes': 437992753}, {'name': 'flax_model.msgpack', 'size_bytes': 437945404}, {'name': 'vocab.txt', 'size_bytes': 231508}, {'name': 'README.md', 'size_bytes': 1476}, {'name': 'config.json', 'size_bytes': 758}, {'name': '.gitattributes', 'size_bytes': 391}, {'name': 'tokenizer_config.json', 'size_bytes': 252}]`

This model is a practical FinBERT baseline, but it should not be assumed final until compared against Modern-FinBERT and labeled evaluation datasets in a later phase.

## Runtime and Cache Location

- Python executable: `D:\Projects\financial-news-risk-monitor\.venv\Scripts\python.exe`
- Hugging Face home: `D:\Projects\financial-news-risk-monitor\cache\huggingface`
- Hugging Face hub cache: `D:\Projects\financial-news-risk-monitor\cache\huggingface\hub`
- Torch cache: `D:\Projects\financial-news-risk-monitor\cache\torch`
- Temp directory: `D:\Projects\financial-news-risk-monitor\cache\tmp`
- Project Hugging Face cache after corrected run: `438,204,511` bytes

The benchmark script now sets these paths before importing Hugging Face/Transformers so model artifacts stay under the project cache on D:. A pre-fix run populated `C:\Users\athar\.cache\huggingface` with `438,204,511` bytes; it was left untouched.

## Lightweight Baseline

Financial keyword baseline:

- Rows scored: `12,000`
- Runtime: `19.2327` seconds
- Speed: `623.94` rows/sec
- Label counts: `{'neutral': 4972, 'positive': 6031, 'negative': 997}`

This is useful as a smoke-test and transparent speed baseline, not as the production sentiment model.

## FinBERT Benchmark

- Rows scored: `1,024`
- Device: `cpu`
- Torch: `2.13.0+cpu`
- CUDA available in project venv: `False`
- Batch size: `8`
- Max tokens: `128`
- Model load time: `56.136` seconds
- Tokenization/preprocessing time: `10.218` seconds
- Model inference time: `1025.78` seconds
- Total scoring time: `1036.452` seconds
- Throughput: `0.988` rows/sec
- Label counts: `{'negative': 297, 'positive': 372, 'neutral': 355}`
- Mean confidence: `0.8375`

Estimated runtime at measured throughput:

- 100K rows: `28h 6m 56s`
- 1M rows: `281h 9m 20s`
- All `4,536,118` rows: `1275h 21m 18s` (`1275.35` hours)

GPU snapshot before/after:

```json
{
  "before": {
    "available": true,
    "name": "NVIDIA GeForce RTX 3050 6GB Laptop GPU",
    "memory_total_mib": 6144,
    "memory_used_mib": 0,
    "utilization_pct": 0
  },
  "after": {
    "available": true,
    "name": "NVIDIA GeForce RTX 3050 6GB Laptop GPU",
    "memory_total_mib": 6144,
    "memory_used_mib": 106,
    "utilization_pct": 0
  }
}
```

## Recommendation

1. Use FinBERT as the first transformer baseline, but do not run full inference yet.
2. The current project venv installed `torch` as CPU-only, so the RTX 3050 was detected by `nvidia-smi` but not usable by PyTorch in this run.
3. Full CPU inference over all rows is technically possible but slow. Before full inference, decide whether to install a CUDA-enabled Torch wheel into the project venv or run on a machine/cloud environment with stronger GPU support.
4. Sentence Transformers should not be used for baseline sentiment. They remain optional only for unresolved/ambiguous company matching.
5. Use a restartable batch inference pipeline with incremental Parquet output.
6. Use a pilot sequence: 10K rows, then 100K rows, then full run only after runtime and disk estimates are acceptable.

Recommended batch size from this run: `8` on CPU. Re-benchmark batch size if CUDA-enabled Torch is installed.

## Sentiment Output Size Estimate

Estimated compact Parquet output:

- Rows: `4,536,118`
- Assumed bytes/row: `90`
- Estimated size: `389.34` MB

Actual output size should be measured on a 10K or 100K pilot.

## Phase 5 Recommendation

Phase 5 should:

- Fix the runtime decision: CPU-only local inference vs CUDA-enabled Torch install vs external GPU.
- Add a restartable sentiment inference script.
- Process only a 10K pilot first.
- Save article-level sentiment predictions incrementally.
- Avoid full 4.536M-row inference until pilot throughput and disk usage are accepted.

## Files Created

- `D:\Projects\financial-news-risk-monitor\docs\phase4_nlp_benchmark\phase4_benchmark_sample.parquet`
- `D:\Projects\financial-news-risk-monitor\docs\phase4_nlp_benchmark\phase4_nlp_benchmark_report.md`
- `D:\Projects\financial-news-risk-monitor\docs\phase4_nlp_benchmark\phase4_nlp_benchmark_summary.json`

## Stop

Phase 4 is complete. Do not start Phase 5 until explicitly approved.
