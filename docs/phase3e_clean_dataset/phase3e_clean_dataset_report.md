# Phase 3E Clean NLP Dataset

## Scope

This phase created the clean NLP-ready article-company dataset only. It did not run sentiment analysis, install NLP models, generate embeddings, use stock-price data, build databases/APIs/dashboards, or delete/modify the raw/source datasets.

## Source

- Source Parquet: `D:\Projects\financial-news-risk-monitor\data\processed\fnspid_news_2015_2023.parquet`
- Source rows: `5,971,447`
- Source size: `4,776,261,318` bytes
- Raw CSV: `D:\Projects\financial-news-risk-monitor\data\raw\nasdaq_exteral_data.csv`
- Raw CSV size: `23,232,979,597` bytes

## Output

- Clean Parquet: `D:\Projects\financial-news-risk-monitor\data\processed\fnspid_news_clean_2015_2023.parquet`
- Compression: `ZSTD`
- File size: `6,240,483,218` bytes (`5.8119` GiB)
- Row count: `4,536,118`
- Columns: `14`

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

## What Was Removed

- Rows without `Stock_symbol`: `1,421,614`
- Repeated article-company rows removed by `article_id + stock_symbol`: `13,715`
- Rows skipped because title/text was empty: `0`

Rows without ticker were not company-matched in this phase. They are summarized in `docs\phase3e_clean_dataset\unresolved_company_rows_summary.json` and excluded from the clean article-company dataset.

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
{
  "url": 4536118
}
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
{
  "title_plus_body": 2268527,
  "title_only": 2267591
}
```

- Title-only percentage: `49.9897%`
- Body-present percentage: `50.0103%`

## Deduplication

Deduplication was performed only at the article-company level:

- Key: `article_id + stock_symbol`
- Different tickers for the same article were not collapsed.
- Similar titles were not merged.
- URL-only global deduplication was not used.

Deduplication statistics:

- Tickered source rows: `4,549,833`
- Final clean rows: `4,536,118`
- Deduplicated article-company rows: `13,715`
- Reduction after deduplication: `13,715` rows (`0.3014%` of tickered rows)

## Multi-Ticker Articles

- Unique article IDs: `2,213,555`
- Unique event groups: `2,213,555`
- Multi-ticker article groups: `684,646`

Multi-ticker articles are preserved because this is a company-level risk monitoring system.

## Unresolved Company Rows

- Source rows: `5,971,447`
- Rows with ticker: `4,549,833`
- Rows without ticker: `1,421,614`
- Excluded percentage: `23.8069%`

No Sentence Transformers, LLMs, or aggressive company matching were used.

## Validation Results

- Output file exists: `True`
- Parquet opens successfully: `True`
- Metadata row count: `4,536,118`
- Readback row count: `4,536,118`
- Date range: `2015-01-01` to `2023-12-31`
- Rows outside 2015-2023: `0`
- Missing/empty `stock_symbol`: `0`
- Missing/empty `article_title`: `0`
- Missing/empty `text`: `0`
- Text rule failures: `0`
- Missing `source_row_id`: `0`
- Duplicate `article_id + stock_symbol` rows: `0`
- Compression values found: `['ZSTD']`
- Uses only ZSTD: `True`

## Disk And Source Safety

- D: free before: `23.5956` GiB
- D: free after: `17.7837` GiB
- C: free before: `8.694` GiB
- C: free after: `8.5658` GiB
- Source Parquet unchanged: `True`
- Raw CSV unchanged: `True`
- Large temp/intermediate files remaining: `0`

## Limitations And Risks

- `article_id` is URL-first. If two URLs point to the same syndicated article, they may remain separate.
- Rows without `Stock_symbol` are excluded from company-level records for now.
- Some broad market roundup articles remain and may need lower weighting later.
- Company names are not added because no deterministic company reference table has been introduced yet.
- The clean dataset is NLP-ready, but no model inference has been run.

## Files Created

- `D:\Projects\financial-news-risk-monitor\data\processed\fnspid_news_clean_2015_2023.parquet`
- `D:\Projects\financial-news-risk-monitor\docs\phase3e_clean_dataset\phase3e_clean_dataset_report.md`
- `D:\Projects\financial-news-risk-monitor\docs\phase3e_clean_dataset\phase3e_clean_dataset_summary.json`
- `D:\Projects\financial-news-risk-monitor\docs\phase3e_clean_dataset\unresolved_company_rows_summary.json`

## Stop

Phase 3E is complete. Do not proceed to Phase 4 until explicitly approved.
