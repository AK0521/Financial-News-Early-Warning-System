# Mini Project Completion Report

## Status

The repository has been pivoted from the original full-scale 2015-2023 FNSPID experiment to a small, runnable Financial News Risk Monitor prototype.

This is a mini/prototype implementation, not the original full-scale production pipeline.

## What Was Actually Implemented

- Deterministic prototype dataset: 25,000 article-company records.
- Real FinBERT sentiment inference on 1,000 prototype records.
- Real Sentence Transformers / MiniLM embeddings on 500 prototype records.
- Similar-news search over the MiniLM embedding matrix.
- Transparent company-day risk scoring.
- PostgreSQL database populated with prototype data through Docker Compose.
- FastAPI backend implementation.
- Streamlit + Plotly dashboard implementation.
- Redis cache implementation verified for repeated company risk requests.
- README, risk-scoring documentation, and interview notes.
- Focused test suite.

## What Was Not Implemented Locally

- Full 4.5M-row FinBERT inference was not run.
- Full-dataset MiniLM embeddings were not run.
- No stock-price data, trading labels, or market backtest were added.

## Artifact Counts

- Prototype rows: 25,000.
- FinBERT-scored rows: 1,000.
- MiniLM embedded rows: 500.
- MiniLM embedding shape: 500 x 384.
- PostgreSQL `articles`: 1,000.
- PostgreSQL `sentiment_scores`: 1,000.
- PostgreSQL `daily_company_risk`: 997.
- PostgreSQL `companies`: 744.

## Model Usage

- FinBERT: `ProsusAI/finbert`.
- FinBERT was actually run on 1,000 prototype article titles.
- Sentence Transformers / MiniLM: `sentence-transformers/all-MiniLM-L6-v2`.
- MiniLM was actually run on 500 prototype article titles.
- FinBERT is used for financial sentiment.
- MiniLM is used for semantic embeddings and similar-news search, not sentiment classification.

## Database and Cache Status

- Runnable local database: PostgreSQL container `fnrm-postgres`.
- Migration source: SQLite at `data/prototype/financial_news_risk_monitor.sqlite`.
- Runnable local cache: Redis container `fnrm-redis`.
- API risk endpoint verifies Redis miss -> PostgreSQL lookup -> Redis write -> Redis hit.

## API and Dashboard Status

- FastAPI implementation exists at `api/main.py`.
- Streamlit dashboard exists at `app/streamlit_app.py`.
- FastAPI was temporarily started and verified against PostgreSQL + Redis, then stopped.
- Streamlit was temporarily started and returned HTTP 200, then stopped.

## Tests

Final quick validation:

```text
12 passed, 3 warnings in 15.54s
```

The warning is a Starlette/FastAPI test-client deprecation warning and does not indicate a project failure.

## Disk Cleanup

The following three large source datasets were intentionally deleted only after the 25,000-row prototype dataset was created and validated:

- `data/raw/nasdaq_exteral_data.csv`
- `data/processed/fnspid_news_2015_2023.parquet`
- `data/processed/fnspid_news_clean_2015_2023.parquet`

Deleted source-data bytes:

```text
34,249,724,133 bytes
31.90 GiB
```

Current quick-check free space:

- C: 33.6898 GiB.
- D: 47.6121 GiB.

No personal files, Windows folders, browser profiles, or system/application folders were touched.

## Key Files

- `data/prototype/news_prototype.parquet`
- `data/prototype/news_scored.parquet`
- `data/prototype/article_embeddings.npy`
- `data/prototype/embedding_index.parquet`
- `data/prototype/financial_news_risk_monitor.sqlite`
- `docker-compose.yml`
- `src/db/postgres_store.py`
- `data/prototype/mini_project_build_summary.json`
- `api/main.py`
- `app/streamlit_app.py`
- `src/db/postgres_schema.sql`
- `docs/mini_project/risk_scoring.md`
- `docs/mini_project/interview_notes.md`
- `README.md`

## Run Later

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

## Limitations

- This is a prototype risk indicator, not a scientifically validated market-risk model.
- Sentiment and embeddings were intentionally bounded to keep the demo runnable on local CPU-only Torch.
- Production deployment should add restartable batch inference, monitoring, secrets management, and GPU-backed model inference.
