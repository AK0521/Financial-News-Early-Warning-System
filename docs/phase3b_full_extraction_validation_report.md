# Phase 3B Full 2015-2023 FNSPID Extraction Validation

## Scope

This phase created the 2015-2023 working dataset only. It did not run NLP, install transformer models, use stock-price data, build databases/APIs/dashboards, or delete the raw CSV.

## Output

- Output file: `D:\Projects\financial-news-risk-monitor\data\processed\fnspid_news_2015_2023.parquet`
- Exists: `True`
- Compression: `zstd`
- Parquet size: `4,776,261,318` bytes (`4.45` GiB)
- CSV-equivalent extracted size: `17,659,026,168` bytes (`16.45` GiB)
- Actual CSV-to-Parquet compression ratio: `3.697`x

## Row Counts

- Raw rows scanned: `15,549,299`
- Extracted rows: `5,971,447`
- Phase 2 expected rows: `5,971,447`
- Difference vs Phase 2: `0`
- Validation metadata row count: `5,971,447`
- Validation readback row count: `5,971,447`

The extracted row count matches the Phase 2 expected count exactly.

## Dates

- Extraction min date: `2015-01-01`
- Extraction max date: `2023-12-31`
- Validation min date: `2015-01-01`
- Validation max date: `2023-12-31`
- Rows outside `2015-01-01` through `2023-12-31`: `0`

## Schema

- Column count: `12`
- Important columns preserved: `True`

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

## Important Missing Values

| Column | Missing/empty rows | Missing/empty % |
| --- | ---: | ---: |
| Date | 0 | 0.0000% |
| Article_title | 0 | 0.0000% |
| Stock_symbol | 1,421,614 | 23.8069% |
| Url | 0 | 0.0000% |
| Publisher | 3,436,791 | 57.5537% |
| Author | 5,762,938 | 96.5082% |
| Article | 3,429,377 | 57.4296% |

## Raw File Safety

- Raw file: `D:\Projects\financial-news-risk-monitor\data\raw\nasdaq_exteral_data.csv`
- Raw file size: `23,232,979,597` bytes (`21.64` GiB)
- Raw CSV unchanged after extraction: `True`

## Disk Safety

- D: free before extraction: `28.04` GiB
- D: free after extraction: `23.6` GiB
- C: free after extraction: `0.54` GiB
- Safety reserve used by script: `8.0` GiB
- Leftover large temp/intermediate files found: `0`

## Validation Results

- Parquet can reopen: `True`
- Row count matches extraction: `True`
- Row count matches Phase 2: `True`
- All dates inside target period: `True`
- Important columns preserved: `True`
- Malformed raw rows skipped: `0`

## Stop

Phase 3B is complete. Do not delete the raw CSV until the processed dataset has been reviewed and you explicitly approve deletion in a later checkpoint.
