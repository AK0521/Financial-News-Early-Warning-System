# Financial News Risk Monitor

Small end-to-end prototype for monitoring company-level financial-news risk from FNSPID-style article-company records.

## Problem

Financial news creates a high-volume stream of company-specific signals. This project turns a representative news subset into sentiment, semantic similarity, daily aggregates, and a transparent prototype risk score.

## Architecture

```text
FNSPID prototype Parquet
  -> validation
  -> FinBERT sentiment
  -> MiniLM embeddings
  -> company/day aggregation
  -> heuristic risk scoring
  -> PostgreSQL
  -> Redis cache
  -> FastAPI
  -> Streamlit + Plotly dashboard
```

## Dataset

The repository was pivoted from a full-scale FNSPID experiment to a small working prototype. The current source dataset is:

```text
data/prototype/news_prototype.parquet
```

It contains 25,000 deterministic article-company records sampled across years, tickers, title/body availability, and heuristic sentiment language. The former large raw/processed datasets were deleted after prototype validation to recover disk space.

## NLP

FinBERT model: `ProsusAI/finbert`

- Used for financial sentiment.
- Prototype run scored 1,000 article titles.
- Stored positive, negative, neutral probabilities, sentiment label, and sentiment score.

MiniLM model: `sentence-transformers/all-MiniLM-L6-v2`

- Used for semantic embeddings and similar-news search.
- Prototype run embedded 500 article titles.
- Not used for sentiment classification.

## Risk Scoring

The score is a transparent 0-100 heuristic combining negative sentiment probability, negative-news ratio, sentiment volatility, abnormal news volume, and semantic concentration. See `docs/mini_project/risk_scoring.md`.

## Storage

The runnable prototype uses PostgreSQL and Redis through Docker Compose.

- PostgreSQL stores companies, articles, sentiment scores, and daily company risk.
- Redis caches repeated company risk API responses.
- SQLite remains only as the migration source artifact for the already-computed prototype results.

PostgreSQL was populated from:

```text
data/prototype/financial_news_risk_monitor.sqlite
```

## Run

```powershell
$env:POSTGRES_HOST="127.0.0.1"
$env:POSTGRES_PORT="5432"
$env:POSTGRES_DB="financial_news_risk_monitor"
$env:POSTGRES_USER="fnrm_user"
$env:POSTGRES_PASSWORD="fnrm_local_dev_password"
$env:REDIS_URL="redis://localhost:6379/0"

docker compose up -d
.\.venv\Scripts\python.exe scripts\migrate_sqlite_to_postgres.py
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

API health:

```text
GET /health
```

Useful endpoints:

- `GET /companies`
- `GET /companies/{ticker}/risk`
- `GET /companies/{ticker}/sentiment`
- `GET /companies/{ticker}/news`
- `GET /articles/{article_id}`
- `GET /articles/{article_id}/similar`

## Tests

```powershell
$env:POSTGRES_PASSWORD="fnrm_local_dev_password"
$env:REDIS_URL="redis://localhost:6379/0"
.\.venv\Scripts\python.exe -m pytest -q
```

## Limitations

- This is a prototype, not a production trading or market-risk system.
- Full-scale FinBERT inference was intentionally avoided because local Torch is CPU-only and Phase 4 measured it as too slow.
- Sentiment was run on a bounded prototype subset, not on the deleted full dataset.
