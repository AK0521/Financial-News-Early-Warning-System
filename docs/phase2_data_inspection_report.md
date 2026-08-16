# Phase 2 FNSPID News Data Inspection

## 1. Raw File Information

- Path: `D:\Projects\financial-news-risk-monitor\data\raw\nasdaq_exteral_data.csv`
- Size: `23,232,979,597` bytes (`21.64` GiB)
- Row count: `15,549,299`
- Column count: `12`
- Malformed rows: `0`
- Scan duration: `2918.61` seconds

## 2. Schema

| Column | Inferred purpose |
| --- | --- |
| Unnamed: 0 | Original row/index-like column from source export. |
| Date | Article timestamp/date. |
| Article_title | Article headline/title text. |
| Stock_symbol | Company/ticker association field. |
| Url | Article URL. |
| Publisher | Publisher/source metadata. |
| Author | Author/byline metadata. |
| Article | Full article body/content text. |
| Lsa_summary | Precomputed extractive summary text from source dataset. |
| Luhn_summary | Precomputed extractive summary text from source dataset. |
| Textrank_summary | Precomputed extractive summary text from source dataset. |
| Lexrank_summary | Precomputed extractive summary text from source dataset. |

The CSV is UTF-8 text with comma delimiters and standard quoted fields. The source also contains four precomputed summary-text fields; these are not sentiment labels.

## 3. Date Information

- Date column: `Date`
- Observed format: `YYYY-MM-DD HH:MM:SS UTC`
- Minimum date: `1914-09-16`
- Maximum date: `2024-01-09`
- Timestamp available: `True`
- Timezone values: `{'UTC': 15549299}`
- Date parse failures: `0`

| Year | Records |
| --- | --- |
| 1914 | 5 |
| 1969 | 1 |
| 1999 | 3,081 |
| 2000 | 16,176 |
| 2001 | 21,974 |
| 2002 | 22,179 |
| 2003 | 21,557 |
| 2004 | 24,386 |
| 2005 | 30,718 |
| 2006 | 36,057 |
| 2007 | 464,439 |
| 2008 | 1,056,009 |
| 2009 | 961,342 |
| 2010 | 1,211,112 |
| 2011 | 1,586,808 |
| 2012 | 1,605,474 |
| 2013 | 1,259,792 |
| 2014 | 1,256,672 |
| 2015 | 1,471,301 |
| 2016 | 817,956 |
| 2017 | 515,523 |
| 2018 | 698,590 |
| 2019 | 700,151 |
| 2020 | 351,832 |
| 2021 | 181,623 |
| 2022 | 280,354 |
| 2023 | 954,117 |
| 2024 | 70 |

## 4. 2015-2023 Subset

- Records from `2015-01-01` through `2023-12-31`: `5,971,447`
- Estimated uncompressed CSV size: `16.45` GiB

This is an estimate only; Phase 3 should choose the storage format after testing a small chunk.

## 5. Company Association

- Company/ticker field: `Stock_symbol`
- Unique tickers: `8,552`
- Missing ticker rows: `9,804,627`
- Missing ticker percentage: `63.0551%`

| Ticker | Records |
| --- | --- |
| GILD | 12,376 |
| NVDA | 11,862 |
| QQQ | 11,813 |
| BABA | 11,625 |
| WFC | 11,301 |
| INTC | 11,157 |
| MRK | 10,774 |
| TSLA | 10,587 |
| KO | 10,521 |
| BROGW | 10,456 |
| BPYPO | 9,979 |
| GOOG | 9,930 |
| DIS | 9,654 |
| BHFAL | 9,614 |
| MU | 9,605 |

Follow-up exact hash scan over rows with both `Url` and `Stock_symbol`:

- Rows with both URL and ticker: `5,744,672`
- Unique URL hashes among tickered rows: `2,953,850`
- URL hashes associated with multiple tickers: `903,529`
- Extra URL-ticker links beyond the first ticker per URL: `2,775,993`
- Same URL + same ticker duplicate rows: `8,090`

This means the dataset is article-company/article-ticker oriented: one news URL can appear in multiple rows when associated with multiple tickers.

`Stock_symbol` is valuable when present, but it has meaningful missingness. Phase 3 should preserve `Stock_symbol` as the primary company identifier for tickered rows and explicitly decide how to handle untickered rows before considering any semantic matching approach.

## 6. News Content Availability

- Records with non-empty title: `15,549,298` (`100.00%`)
- Records with non-empty article body: `3,740,090` (`24.05%`)

| Column | Non-empty | Missing/empty | Missing/empty % |
| --- | --- | --- | --- |
| Date | 15,549,299 | 0 | 0.00% |
| Article_title | 15,549,298 | 1 | 0.00% |
| Stock_symbol | 5,744,672 | 9,804,627 | 63.06% |
| Url | 15,548,613 | 686 | 0.00% |
| Publisher | 4,026,643 | 11,522,656 | 74.10% |
| Author | 1,186,315 | 14,362,984 | 92.37% |
| Article | 3,740,090 | 11,809,209 | 75.95% |
| Lsa_summary | 2,491,777 | 13,057,522 | 83.97% |
| Luhn_summary | 2,491,778 | 13,057,521 | 83.97% |
| Textrank_summary | 2,491,778 | 13,057,521 | 83.97% |
| Lexrank_summary | 2,491,778 | 13,057,521 | 83.97% |

## 7. Text Lengths

```json
{
  "Article_title": {
    "count": 15549298,
    "mean": 64.07,
    "min": 1,
    "max": 512,
    "p25": 48,
    "p50": 59,
    "p75": 74,
    "p90": 96,
    "p99": 161
  },
  "Article": {
    "count": 3740090,
    "mean": 3618.92,
    "min": 1,
    "max": 342927,
    "p25": 1412,
    "p50": 2504,
    "p75": 4724,
    "p90": 6395,
    "p99": 18825
  },
  "Lsa_summary": {
    "count": 2491777,
    "mean": 571.9,
    "min": 33,
    "max": 53908,
    "p25": 435,
    "p50": 541,
    "p75": 653,
    "p90": 775,
    "p99": 1159
  },
  "Luhn_summary": {
    "count": 2491778,
    "mean": 587.0,
    "min": 1,
    "max": 54003,
    "p25": 425,
    "p50": 549,
    "p75": 685,
    "p90": 809,
    "p99": 1333
  },
  "Textrank_summary": {
    "count": 2491778,
    "mean": 619.94,
    "min": 1,
    "max": 53908,
    "p25": 457,
    "p50": 588,
    "p75": 730,
    "p90": 873,
    "p99": 1392
  },
  "Lexrank_summary": {
    "count": 2491778,
    "mean": 516.6,
    "min": 1,
    "max": 53908,
    "p25": 360,
    "p50": 471,
    "p75": 611,
    "p90": 778,
    "p99": 1115
  }
}
```

## 8. Duplicate Analysis

High-cardinality duplicate counts use HyperLogLog estimates to avoid large temporary indexes or full in-memory sets on a disk-constrained laptop. Approximate relative standard error is about `0.575`%.

| Key | Observations | Estimated unique | Estimated duplicates | Estimated duplicate % |
| --- | --- | --- | --- | --- |
| Exact full rows | 15,549,299 | 15,479,831 | 69,468 | 0.45% |
| URLs | 15,548,613 | 12,690,202 | 2,858,411 | 18.38% |
| Titles | 15,549,298 | 10,333,810 | 5,215,488 | 33.54% |
| Normalized titles | 15,549,298 | 10,496,305 | 5,052,993 | 32.50% |
| Normalized title + date + ticker | 5,744,672 | 5,563,824 | 180,848 | 3.15% |
| Normalized article text | 3,740,090 | 2,452,679 | 1,287,411 | 34.42% |
| URL + ticker pairs | 5,744,672 | 5,694,792 | 49,880 | 0.87% |

No rows were removed during this phase.

## 9. Publishers

- Estimated unique publishers: `1,145`
- Missing publisher rows: `11,522,656`
- Missing publisher percentage: `74.10%`

| Publisher | Records |
| --- | --- |
| Seeking Alpha | 897,219 |
| Zacks | 457,497 |
| Все | 453,762 |
| Paul Quintaro | 228,373 |
| GuruFocus | 212,433 |
| Lisa Levin | 186,979 |
| Benzinga Newsdesk | 150,484 |
| Investor's Business Daily | 135,194 |
| Charles Gross | 96,732 |
| Monica Gerson | 82,380 |
| webmaster | 79,982 |
| Eddie Staley | 57,254 |
| Hal Lindon | 49,047 |
| Политика | 40,716 |
| Общество | 35,202 |

## 10. Sentiment Fields

No sentiment-related columns were found in the raw news CSV.

Sentiment should therefore be generated later with a pretrained financial sentiment model. No FinBERT, Modern-FinBERT, or other NLP model was run in Phase 2.

## 11. Recommended Next Step

Phase 3 should perform a chunked extraction for `2015-01-01` through `2023-12-31`, write exactly one efficient processed dataset, and then run validation before any raw-file deletion discussion. It should keep using `Stock_symbol` as the company identifier unless validation uncovers a concrete mapping problem.

## 12. Disk-Space Assessment

- Current C: free space: `3.44` GiB
- Current D: free space: `28.16` GiB
- Estimated 2015-2023 uncompressed CSV size: `16.45` GiB

Creating a filtered uncompressed CSV appears possible but not generous on disk. Phase 3 should prefer a single efficient processed format, likely Parquet after installing `pyarrow`, and validate it before asking whether to delete the raw CSV.

The raw CSV should not be deleted until Phase 3 has created the processed dataset, validated row counts, dates, columns, random samples, and readability, and you explicitly approve deletion.
