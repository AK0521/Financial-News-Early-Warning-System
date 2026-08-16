# Phase 3A Parquet Storage Feasibility Test

## Scope

This was a sample-only Parquet feasibility test. It did not create the full 2015-2023 working dataset, did not run NLP, did not download additional datasets, and did not modify the raw CSV.

## Inputs

- Raw CSV: `D:\Projects\financial-news-risk-monitor\data\raw\nasdaq_exteral_data.csv`
- Raw CSV size: `23,232,979,597` bytes (`21.64` GiB)
- Target period: `2015-01-01` through `2023-12-31`

## Sample

- Sampling method: streaming reservoir sample of target-period rows
- Rows scanned: `15,549,299`
- Target-period rows found: `5,971,447`
- Sample rows: `100,000`
- Sample CSV-equivalent size: `300,465,715` bytes (`286.55` MiB)
- Malformed rows: `0`
- Scan duration: `1317.73` seconds

## Parquet Results

| Compression | Sample Parquet size | CSV-to-Parquet ratio | Estimated full 2015-2023 size | Estimated D: free after full dataset |
| --- | ---: | ---: | ---: | ---: |
| snappy | 155.42 MiB | 1.844x | 9.06 GiB | 18.98 GiB |
| zstd | 106.87 MiB | 2.681x | 6.23 GiB | 21.81 GiB |

## Column Preservation

All important columns were preserved in the Parquet read-back check.

Preserved columns:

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

## Recommendation

- Recommended compression: `zstd`
- Estimated full 2015-2023 Parquet size: `6.23` GiB
- Estimated D: free after creating full Parquet dataset: `21.81` GiB
- Safety conclusion: `Yes, using Parquet appears safe for full extraction after approval.`

Phase 3 should still write only one processed dataset, validate it thoroughly, and then stop before any raw-file deletion decision.

## Cleanup

- Temporary Parquet files removed: `2`
- Temporary directory remaining: `False`
- Raw CSV unchanged after test: `True`
