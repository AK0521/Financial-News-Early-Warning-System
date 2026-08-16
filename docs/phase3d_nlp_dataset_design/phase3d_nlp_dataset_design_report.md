# Phase 3D - Clean NLP Dataset Design

## Scope

This phase designs the clean NLP input dataset only. It does not create the full cleaned dataset, run sentiment analysis, install NLP models, use stock-price data, build application services, or modify the validated source files.

Input dataset:

- `D:\Projects\financial-news-risk-monitor\data\processed\fnspid_news_2015_2023.parquet`
- Rows: `5,971,447`
- Date range: `2015-01-01` through `2023-12-31`
- Columns: `12`
- Size: about `4.45 GiB`

Relevant Phase 3C facts:

- Title coverage: `100.00%`
- Article body coverage: `42.57%`
- Title-only rows: `57.43%`
- `Stock_symbol` present: `4,549,833` rows (`76.19%`)
- `Stock_symbol` missing: `1,421,614` rows (`23.81%`)
- Unique tickers: `8,510`
- Estimated unique URL+ticker pairs: `4,542,347`
- Estimated unique title+ticker pairs: `4,183,528`
- Unique URL groups with multiple tickers: `684,646`
- Unique title groups with multiple tickers: `605,903`

## Recommended NLP Record

One clean NLP record should represent one **article-company sentiment opportunity**, not merely one URL. This matters because the same article URL or title can be associated with multiple tickers. For company-level risk monitoring, the later sentiment output must be attachable to a company/ticker and date.

The clean record should preserve source lineage, text, company association, and deduplication metadata.

| Column | Type | Required | Example | Meaning and reason |
| --- | --- | --- | --- | --- |
| `article_id` | string | Yes | `fnspid_2018_00000123` | Stable generated id for the source article-company record. Needed for joins, sentiment output, alerts, and restartable inference. |
| `source_dataset` | string | Yes | `FNSPID` | Dataset lineage. Needed for reproducibility. |
| `source_row_id` | string/null | No | `1398389.0` | Original `Unnamed: 0` value when present. Keep as lineage, not as a feature. |
| `published_at` | timestamp/string | Yes | `2018-08-16 00:00:00 UTC` | Original timestamp. Needed for temporal splits, backtesting, and daily aggregation. |
| `date` | date | Yes | `2018-08-16` | Normalized date for grouping and company-day features. |
| `ticker` | string/null | No | `AAPL` | Company identifier. Required for company-level scoring, nullable for unresolved articles. |
| `company_name` | string/null | No | `Apple Inc.` | Only include if deterministically available later. Do not invent it now. |
| `title` | string | Yes | `Apple supplier shares rise...` | Headline. It has 100% coverage and is always part of sentiment input. |
| `article_text` | string/null | No | body text | Full body when available. Only 42.57% coverage, so nullable. |
| `text_used_for_sentiment` | string | Yes | `Title [SEP] Body...` | Exact text passed to FinBERT/ModernFinBERT. Needed for reproducibility. |
| `text_source_for_sentiment` | string | Yes | `title_plus_body` or `title_only` | Explains how sentiment text was built. Needed for evaluation and debugging. |
| `text_char_length` | int | Yes | `842` | Helps filter too-short text and plan BERT truncation. |
| `url` | string | Yes | `https://...` | Source identity, deduplication, and traceability. URL coverage is 100%. |
| `normalized_url` | string | Yes | canonical URL | Used for deterministic deduplication. |
| `publisher` | string/null | No | `Seeking Alpha` | Source metadata. Useful for quality analysis and explainability. |
| `author` | string/null | No | `Lisa Levin` | Source metadata, sparse but worth retaining. |
| `company_match_method` | string | Yes | `source_stock_symbol` | How ticker was assigned. Prevents mixing reliable and weak matches. |
| `company_match_confidence` | float | Yes | `1.0` | Numeric confidence for filtering company-level scoring. |
| `company_match_status` | string | Yes | `resolved` or `unresolved` | Allows keeping unresolved articles while excluding them from scoring. |
| `is_multi_company_event` | bool | Yes | `true` | Marks articles associated with multiple tickers. Important for risk aggregation. |
| `event_group_id` | string | Yes | hash of normalized URL/title | Groups duplicated or multi-company records for explainability. |
| `duplicate_group_id` | string/null | No | hash group | Groups exact/likely duplicates. |
| `dedup_status` | string | Yes | `canonical`, `duplicate`, `review` | Allows staged deduplication without losing source evidence. |
| `canonical_record_id` | string/null | No | another `article_id` | Points duplicate records to retained canonical record. |
| `quality_flags` | list/string | Yes | `missing_body;multi_ticker_url` | Compact record-level quality notes. |
| `include_in_company_scoring` | bool | Yes | `true` | Only true for resolved, canonical article-company records. |
| `created_at` | timestamp | Yes | pipeline timestamp | Reproducibility and data versioning. |

## Text Selection

Considered strategies:

- **A. Title only**: maximizes consistency and avoids BERT length issues, but discards useful article body context for 42.57% of rows.
- **B. Article body when available, otherwise title**: uses body context, but loses the headline framing for body records.
- **C. Title + article body**: preserves headline and context where available, while falling back to title-only when body is missing.
- **D. Title and body as separate model inputs**: scientifically interesting, but doubles pipeline complexity and is better as an evaluation experiment.

Recommended primary strategy:

**Use `title + article body` when body exists; otherwise use `title` only.**

Implementation rule:

- If `Article` is non-empty: `text_used_for_sentiment = Article_title + " [SEP] " + Article`
- If `Article` is empty: `text_used_for_sentiment = Article_title`
- Store `text_source_for_sentiment` as `title_plus_body` or `title_only`
- Do not use summary fields as the default sentiment input

Why this is best for Version 1:

- It keeps 100% of records eligible for sentiment text construction.
- It uses richer context for the 42.57% of rows with article bodies.
- It does not discard the 57.43% title-only rows.
- It keeps the later FinBERT/Modern-FinBERT comparison straightforward.
- It allows later experiments comparing headline-only versus title-plus-body without changing the source dataset design.

BERT length warning:

Article bodies have median length around `3,411` characters and a maximum far above normal BERT limits. The future NLP phase should benchmark truncation strategies on samples before full inference.

## Deduplication Design

Phase 3C showed significant duplicate/repeated content:

- Estimated duplicate URL rows: `2,336,647`
- Estimated duplicate title rows: `2,815,375`
- Estimated duplicate article-body rows: `1,222,351`
- Estimated same URL + same ticker duplicate rows: `7,486`
- Estimated same title + same ticker duplicate rows: `366,305`

Important principle:

Do **not** deduplicate globally by URL or title alone, because many URL/title groups legitimately map to multiple tickers.

Recommended deduplication level:

**Article-company record**, not global article.

Definitions:

- **Exact duplicate**: same `normalized_url`, same `ticker`, same normalized title, same `published_at` date/timestamp, and same body hash when body exists.
- **Strong duplicate**: same `normalized_url + ticker`, even if minor metadata differs.
- **Likely duplicate**: same `ticker + normalized_title` within a short date window, or same `ticker + article_body_hash`.
- **Multi-company event**: same normalized URL or title associated with multiple tickers. This is not automatically a duplicate.

Canonical retention rule:

Keep the best record in a duplicate group, preferring:

1. Has non-empty `Article`
2. Has non-empty `Publisher`
3. Has non-empty `Author`
4. Longer usable sentiment text
5. Earliest timestamp
6. Stable source row order as final tie-breaker

Rejected/duplicate records should not vanish silently. They should be marked:

- `dedup_status = duplicate`
- `canonical_record_id = <retained article_id>`
- `duplicate_group_id = <group hash>`

For Version 1 company scoring:

- Start with exact/strong duplicate removal at `normalized_url + ticker`.
- Keep multi-ticker records as separate article-company rows sharing the same `event_group_id`.
- Add more aggressive title/body deduplication only after validating examples.

## Company Association Design

`Stock_symbol` is present for `76.19%` of rows. That is strong enough to use as the primary company association, but not complete enough to force every article into company scoring.

Recommended hierarchy:

| Priority | Method | Confidence | Use |
| ---: | --- | ---: | --- |
| 1 | `source_stock_symbol` | `1.00` | Existing valid `Stock_symbol`. Primary company association. |
| 2 | `url_or_source_deterministic` | `0.80` | Deterministic ticker hints from source URL or source metadata, only after validation. |
| 3 | `title_explicit_ticker` | `0.70` | Explicit patterns such as `(AAPL)`, `NASDAQ:AAPL`, `NYSE:MSFT`, after false-positive checks. |
| 4 | `company_name_dictionary` | `0.60` | Validated company-name dictionary, if added later. |
| 5 | `semantic_matching_optional` | `0.30` | Sentence Transformers only for ambiguous/unmatched cases if deterministic rules are insufficient. |
| 99 | `unresolved` | `0.00` | Keep article, exclude from company-level scoring. |

Do not force company matches. For unresolved records:

- Keep the article in the clean corpus.
- Set `ticker = null`.
- Set `company_match_method = unresolved`.
- Set `company_match_confidence = 0.0`.
- Set `include_in_company_scoring = false`.

## Multi-Ticker Articles

Phase 3C found:

- Unique URL groups with multiple tickers: `684,646`
- Unique title groups with multiple tickers: `605,903`

Recommended strategy:

**One source article can become multiple article-company records.**

Example:

- One URL mentions or is associated with `AAPL`, `MSFT`, and `GOOG`
- Store three article-company rows
- All share the same `event_group_id`
- Each has its own `ticker`
- Sentiment can be run once per unique text/event later, then joined to each company record if appropriate

Why this is best:

- The project is company-level risk monitoring.
- A single news event can affect multiple companies.
- Collapsing to a primary company would lose signal.
- Excluding multi-company articles would discard many useful records.

Future caution:

Some market-list articles such as “movers”, “upgrades”, “downgrades”, and “earnings before open” may be broad market roundup articles. These should receive quality flags and may need lower weight in company scoring.

## Data Quality Rules

| Condition | Rule |
| --- | --- |
| Missing title | Reject from NLP input. In current data this is effectively not an issue because title coverage is 100%. |
| Missing body | Keep. Use title-only sentiment text and flag `missing_body`. |
| Missing ticker | Keep as unresolved, but exclude from company-level scoring. |
| Malformed date | Reject or quarantine. Current validated dataset has dates inside 2015-2023. |
| Invalid URL | Keep only if title exists, but flag `invalid_url`; current processed dataset has URL coverage at 100%. |
| Very short text | Keep but flag if normalized sentiment text is below a threshold such as 15 characters. Review before model inference. |
| Exact duplicate article-company row | Keep canonical only for scoring; retain duplicate metadata. |
| Duplicate URL across different tickers | Do not collapse. Treat as multi-company event. |
| Duplicate title across different tickers | Do not collapse automatically. Treat as possible multi-company or syndicated event. |
| Duplicate body | Flag and deduplicate within ticker/date context, not globally. |
| Multi-company article | Preserve separate article-company rows with shared `event_group_id`. |
| Unresolved company | Keep for corpus-level analysis, exclude from company scoring. |

## Expected Filtering And Retention

These are estimates based on Phase 3C statistics, not final output counts.

Starting rows:

- All 2015-2023 rows: `5,971,447`

Core Version 1 company-scoring candidates:

- Rows with existing `Stock_symbol`: `4,549,833`
- After exact/strong `URL + ticker` deduplication: about `4,542,347`
- If more aggressive `title + ticker` deduplication is used: about `4,183,528`

Recommended expected range for the first full clean tickered NLP dataset:

**Approximately `4.18M` to `4.54M` article-company records**, depending on final deduplication strictness.

Unresolved rows:

- Missing `Stock_symbol`: `1,421,614`
- Exploratory known-ticker mentions among missing-ticker rows: `147,900`

Recommendation:

- Keep unresolved rows in a separate partition/status.
- Do not include unresolved rows in company-level scoring until deterministic company matching is validated.

## Storage Plan

Comparison:

| Format | Pros | Cons | Recommendation |
| --- | --- | --- | --- |
| Parquet | Compact, columnar, fast with PyArrow, preserves schema, proven safe in Phase 3A/3B | Less human-readable than CSV | Best intermediate format |
| CSV | Human-readable, simple | Too large, slow, weak typing, risky on current disk budget | Do not use for full clean dataset |
| PostgreSQL | Good for application serving and indexed queries | Heavy for first NLP intermediate; would duplicate data before app phase | Use later for curated application tables |

Recommended clean intermediate:

- Format: Parquet
- Compression: ZSTD
- Proposed future path: `D:\Projects\financial-news-risk-monitor\data\processed\fnspid_nlp_input_2015_2023.parquet`
- Do not create it until the next approved implementation phase.

Given the current D: free space, a well-designed clean Parquet should likely be smaller than or similar to the 4.45 GiB working Parquet if duplicate records are marked/filtered carefully. Still, the next phase should write a small pilot first and estimate full size before full creation.

## Future NLP Pipeline

Future flow:

1. Build clean NLP input records from the validated 2015-2023 Parquet.
2. Validate text construction, deduplication flags, and company association.
3. Evaluate pretrained FinBERT and Modern-FinBERT on external labeled datasets.
4. Run small pilot inference on clean FNSPID records.
5. Store article-level sentiment outputs:
   - `article_id`
   - `ticker`
   - `sentiment_label`
   - `positive_probability`
   - `negative_probability`
   - `neutral_probability`
   - `model_name`
   - `model_version`
   - `inference_timestamp`
6. Aggregate only news-derived sentiment into company-day features.
7. Build transparent company-level news risk scoring later.

Sentence Transformers fit only here:

- After deterministic company matching is implemented and evaluated
- Only for unresolved or ambiguous rows
- Only if the added coverage/accuracy justifies the complexity
- Not for sentiment classification
- Not for Version 1 core tickered pipeline unless evidence changes

## Decisions

- Recommended text strategy: **title plus article body when body exists; otherwise title only**
- Deduplication strategy: **article-company level, not global article level**
- Company matching: **use `Stock_symbol` first; keep unresolved rows unresolved**
- Multi-ticker handling: **one article can create multiple article-company records with shared event id**
- Unresolved articles: **keep, but exclude from company-level scoring**
- Sentence Transformers: **optional for ambiguous cases, not necessary for the core pipeline**
- Storage: **Parquet + ZSTD on D:**

## Next Phase

Recommended next phase:

Create a **small pilot clean NLP dataset builder** that:

- Reads a small sample from the validated Parquet
- Generates proposed `article_id`, `event_group_id`, `normalized_url`, text fields, and quality flags
- Applies the proposed company-match and dedup status rules
- Writes only a small pilot Parquet
- Validates counts and examples

Then stop and review before creating the full clean NLP dataset.

