# Interview Notes

## Architecture Explanation

The project is a financial-news-only risk monitor. It starts with a representative FNSPID prototype dataset, applies real FinBERT financial sentiment, generates MiniLM semantic embeddings for similar-news search, aggregates company-day signals, computes a transparent risk score, stores the runnable demo in SQLite, exposes FastAPI endpoints, and provides a Streamlit + Plotly dashboard.

## Model Choices

FinBERT was selected because it is a finance-domain BERT sequence-classification model with positive, negative, and neutral sentiment labels. It is used only for sentiment.

MiniLM was selected because `sentence-transformers/all-MiniLM-L6-v2` is small, fast, and produces 384-dimensional sentence embeddings suitable for semantic article similarity. It is not used for sentiment classification.

## Data Strategy

The full FNSPID experiment was pivoted to a small reproducible prototype. A deterministic 25,000-row sample was built from the clean Phase 3E Parquet using a fixed seed and strata across year, heuristic sentiment bucket, and title/body availability. The sample keeps `article_id`, `event_group_id`, `source_row_id`, `date`, `stock_symbol`, `article_title`, and `text`.

Deduplication is at the article-company level using `article_id + stock_symbol`.

Company association uses the provided `stock_symbol` field. Ambiguous rows without ticker had already been excluded in Phase 3E.

## Storage Choices

PostgreSQL is the intended production database because it supports relational constraints, indexes, analytical queries, and operational deployment. PostgreSQL was not available locally within the time box, so the runnable prototype uses SQLite and includes a generated PostgreSQL schema at `src/db/postgres_schema.sql`.

Redis is the intended production cache for company risk, sentiment summaries, and similar-news results. Redis was not available locally, so the API uses a `LocalTTLCache` fallback behind the same cache interface.

FastAPI was selected for typed API endpoints and easy service integration. Streamlit was selected for a fast, interview-friendly analytical dashboard.

## Risk Score

The risk score is a documented heuristic combining FinBERT negative probability, negative-news ratio, sentiment volatility, abnormal article volume, and optional semantic concentration. The formula is in `docs/mini_project/risk_scoring.md`.

## Scalability Considerations

Production would run inference in restartable batches, write incremental Parquet or database partitions, move model inference to a CUDA-enabled GPU environment, use PostgreSQL for serving tables, and use Redis for cached aggregates. For millions of rows, the CPU-only FinBERT benchmark is not acceptable.

## WHAT WAS ACTUALLY IMPLEMENTED

- 25,000-row deterministic prototype Parquet.
- Large raw/processed datasets deleted only after prototype validation.
- Real FinBERT inference on 1,000 prototype article titles.
- Real MiniLM embeddings for 500 prototype articles.
- Similar-news search using cosine similarity over MiniLM vectors.
- Prototype company-day risk scoring.
- SQLite database populated with companies, articles, sentiment scores, and daily risk.
- PostgreSQL schema generated, but PostgreSQL was not run locally.
- Redis cache interface implemented; local TTL fallback used because Redis was not installed/running.
- FastAPI backend implemented.
- Streamlit + Plotly dashboard implemented.
- Focused tests for data validation, sentiment outputs, embeddings, risk scoring, database, cache, and API health.

## Likely Interview Questions

**Why not process all 4.5M rows?**

Local Torch is CPU-only. Phase 4 showed full FinBERT inference would be impractically slow, so the project was pivoted to a reproducible prototype.

**Is this a trading signal?**

No. It is a prototype news-risk indicator. A production trading signal would require outcome labels, backtesting, calibration, and guardrails.

**Why use both FinBERT and MiniLM?**

FinBERT handles finance sentiment classification. MiniLM handles semantic similarity and clustering-style features. They solve different NLP tasks.

**What changes in production?**

Use CUDA-enabled batch inference, PostgreSQL, Redis, monitoring, restartable jobs, model/version metadata, calibration data, and broader evaluation.
