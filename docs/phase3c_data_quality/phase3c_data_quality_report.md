# Phase 3C Data Quality & Company Association Analysis

## Scope

This phase analyzed the existing 2015-2023 Parquet dataset only. It did not modify the raw CSV, did not modify the Parquet dataset, did not run NLP, did not install model packages, and did not create embeddings.

## Dataset Summary

- Rows: `5,971,447`
- Columns: `12`
- Minimum date: `2015-01-01`
- Maximum date: `2023-12-31`
- Parquet path: `D:\Projects\financial-news-risk-monitor\data\processed\fnspid_news_2015_2023.parquet`

```text
Unnamed: 0
Date
Article_title
Stock_symbol
Url
Publisher
Author
Article
Lsa_summary
Luhn_summary
Textrank_summary
Lexrank_summary
```

## Missing Values & Uniques

Unique counts are estimated with a small HyperLogLog sketch where exact unique tracking would be unnecessarily heavy.

| Column | Non-empty | Missing/empty | Missing % | Unique estimate |
| --- | --- | --- | --- | --- |
| Unnamed: 0 | 2271732 | 3699715 | 61.9568% | 2278094 |
| Date | 5971447 | 0 | 0.0000% | 476299 |
| Article_title | 5971447 | 0 | 0.0000% | 3145104 |
| Stock_symbol | 4549833 | 1421614 | 23.8069% | 8509 |
| Url | 5971447 | 0 | 0.0000% | 3666584 |
| Publisher | 2534656 | 3436791 | 57.5537% | 553 |
| Author | 208509 | 5762938 | 96.5082% | 21 |
| Article | 2542070 | 3429377 | 57.4296% | 1333888 |
| Lsa_summary | 2271724 | 3699723 | 61.9569% | 1508497 |
| Luhn_summary | 2271725 | 3699722 | 61.9569% | 1511712 |
| Textrank_summary | 2271725 | 3699722 | 61.9569% | 1522804 |
| Lexrank_summary | 2271725 | 3699722 | 61.9569% | 1511163 |

## Article Text Availability

- Non-empty title rows: `5,971,447` (`100.0000%`)
- Non-empty article body rows: `2,542,070` (`42.5704%`)
- Title-only rows: `3,429,377` (`57.4296%`)
- Rows with both title and body: `2,542,070` (`42.5704%`)
- Rows with neither title nor body: `0` (`0.0000%`)

Article body length stats:

```json
{
  "count": 2542070,
  "min": 1,
  "mean": 4251.68,
  "max": 342927,
  "quantile_note": "Quantiles are estimated from a reservoir sample.",
  "p25": 1866,
  "median": 3411,
  "p75": 5166,
  "p90": 6805,
  "p95": 8447
}
```

Implication for FinBERT later: headline-only processing must be a first-class path because article bodies are missing for a majority of rows. Where body text exists, long bodies will need truncation/chunking experiments before production inference.

## Stock Symbol / Company Association

- Rows with ticker: `4,549,833` (`76.1931%`)
- Rows without ticker: `1,421,614` (`23.8069%`)
- Unique tickers: `8,510`
- Malformed ticker rows by heuristic: `0`
- Unusual ticker rows by heuristic: `98,365`

| Ticker | Rows |
| --- | --- |
| BABA | 11546 |
| NVDA | 11191 |
| INTC | 11157 |
| TSLA | 10587 |
| WFC | 10483 |
| BROGW | 10456 |
| GILD | 10136 |
| BPYPO | 9979 |
| GOOG | 9930 |
| DIS | 9654 |
| BHFAL | 9614 |
| T | 9463 |
| AAPL | 9338 |
| AMD | 9139 |
| PMAY | 9108 |
| ACGLO | 9014 |
| DNOV | 8990 |
| GSEE | 8966 |
| CLSN | 8895 |
| FDEV | 8891 |

The ticker field is highly useful when present, but it is not complete. It should be treated as the primary company identifier for tickered rows and as missing for untickered rows until deterministic matching is validated.

## URL Association & Duplicates

High-cardinality duplicate counts in this section use memory-bounded hash/sketch estimates to avoid exhausting RAM. Multi-ticker URL/title group counts are exact over first-seen hashes.

- Rows with URL: `5,971,447`
- Unique URLs: `3,634,800`
- Duplicate URL rows: `2,336,647` (`39.1303%` of URL rows)
- URL rows with ticker: `4,549,833`
- URL rows without ticker: `1,421,614`
- Unique URLs with ticker: `2,213,555`
- Unique URLs associated with exactly one ticker: `1,528,909`
- Unique URLs associated with multiple tickers: `684,646`
- Same URL + same ticker duplicate rows, estimated: `7,486`

URL-based deduplication alone is not safe because the same URL can legitimately map to multiple tickers.

## Title Duplicates

- Rows with title: `5,971,447`
- Unique titles: `3,156,072`
- Duplicate title rows: `2,815,375` (`47.1473%` of titled rows)
- Unique titles with ticker: `1,934,546`
- Unique titles associated with exactly one ticker: `1,328,643`
- Unique titles associated with multiple tickers: `605,903`
- Same title + same ticker duplicate rows, estimated: `366,305`

Title-based deduplication must also be cautious: repeated titles can represent syndicated articles, repeated market-list headlines, or multi-company rows.

## Article Body Duplicates

- Rows with article body: `2,542,070`
- Unique article bodies: `1,319,719`
- Duplicate body rows: `1,222,351` (`48.0849%` of body rows)

Estimated body duplicates are common enough to justify a later duplicate-review step, but no rows were removed in Phase 3C.

## Multi-Company Article Findings

- Unique URL groups with one ticker: `1,528,909`
- Unique URL groups with multiple tickers: `684,646` (`30.9297%` of tickered URL groups)
- Unique title groups with multiple tickers: `605,903` (`31.3202%` of tickered title groups)

Multi-company articles matter because a single article-level sentiment label may affect several company-level histories. Later scoring should preserve article-company links rather than collapsing everything to one article globally.

## Exploratory Missing-Ticker Matching

This is exploratory only and may contain false positives. No external company database, embeddings, or LLM was used.

- Missing-ticker rows analyzed: `1,421,614`
- Known ticker reference count from existing data: `8,475`
- Missing-ticker rows with known ticker-like mention in title/body snippet: `147,900` (`10.4037%` of missing-ticker rows)
- Missing-ticker rows with explicit ticker pattern: `4,263`
- Missing-ticker rows with company-name-like suffix phrase: `106,279`

Recommendation: keep untickered rows, but do not use them for company-level risk scoring until a deterministic matching layer is evaluated.

## Date Distribution

| Year | Rows |
| --- | --- |
| 2015 | 1471301 |
| 2016 | 817956 |
| 2017 | 515523 |
| 2018 | 698590 |
| 2019 | 700151 |
| 2020 | 351832 |
| 2021 | 181623 |
| 2022 | 280354 |
| 2023 | 954117 |

Monthly counts are saved in `docs\phase3c_data_quality\monthly_counts.csv`.

## Sentence Transformer Decision

**Decision: OPTIONAL / USE ONLY FOR AMBIGUOUS CASES**

Reason: Stock_symbol directly covers most rows, and a lightweight deterministic scan finds possible known-ticker mentions in part of the missing-ticker subset. However, many rows still have no reliable ticker field, so embeddings are not necessary for the core tickered pipeline but may be useful later for ambiguous or unmatched rows after deterministic rules are exhausted.

- Existing `Stock_symbol` coverage: `76.1931%`
- Exploratory known-ticker mention coverage among missing-ticker rows: `10.4037%`
- Estimated existing-or-deterministic coverage: `78.6699%`
- Estimated ambiguous/unmatched share: `21.3301%`

Known-ticker mention coverage is exploratory and may include false positives; it should not be treated as final company matching.

## Recommendations

- Keep for NLP: `Date`, `Article_title`, `Stock_symbol`, `Url`, `Publisher`, `Author`, `Article`, and summary fields for optional later fallback analysis.
- Ignore as feature: `Unnamed: 0`; use only as source lineage if needed.
- Deduplication: perform staged duplicate handling later; do not blindly deduplicate by URL or title.
- Missing tickers: exclude from company-level scoring until a deterministic matching method is validated.
- Missing article body: still use title-only records.
- Title-only articles: keep them; excluding them would discard a large part of the usable dated news stream.

## Proposed Clean NLP Schema

```text
news_id
source_row_id
date
timestamp_utc
ticker
title
article_text
url
publisher
author
text_source_for_sentiment
company_match_method
company_match_confidence
is_duplicate_candidate
duplicate_group_id
```

## Validation

- Raw CSV exists and size unchanged: `True`
- Processed Parquet exists and size unchanged: `True`
- No large temp files were created by this phase.
- Summary JSON written: `docs\phase3c_data_quality\phase3c_data_quality_summary.json`

## Next Phase

Recommended next phase: design the cleaned NLP input dataset and deduplication rules, then get approval before creating any new processed dataset.
