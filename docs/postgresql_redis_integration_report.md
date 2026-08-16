# PostgreSQL and Redis Integration Report

## Result

PostgreSQL: **IMPLEMENTED**

Redis: **IMPLEMENTED**

Docker Compose: **WORKING**

The mini prototype now uses real PostgreSQL persistence and real Redis caching through Docker Compose. The existing SQLite database was used only as the trusted migration source for already-computed prototype records.

## Scope Guardrails Followed

- Did not recreate or restore deleted large datasets.
- Did not rerun the 2015-2023 extraction.
- Did not rerun FinBERT inference.
- Did not rerun Sentence Transformers / MiniLM embeddings.
- Did not regenerate the 25,000-row prototype.
- Did not download model weights again.
- Did not modify existing FinBERT/MiniLM artifacts.
- Did not leave FastAPI or Streamlit Python servers running.

## Docker Services

Created `docker-compose.yml` with:

- PostgreSQL `postgres:16-alpine`
- Redis `redis:7-alpine`
- PostgreSQL named volume `fnrm_postgres_data`
- Health checks for both services

Verified status:

```text
fnrm-postgres: healthy, 0.0.0.0:5432->5432
fnrm-redis: healthy, 0.0.0.0:6379->6379
```

Port checks:

```text
127.0.0.1:5432 true
127.0.0.1:6379 true
```

## PostgreSQL Database

Connection configuration is environment-variable based:

- `POSTGRES_HOST`
- `POSTGRES_PORT`
- `POSTGRES_DB`
- `POSTGRES_USER`
- `POSTGRES_PASSWORD`

Schema tables:

- `companies`
- `articles`
- `sentiment_scores`
- `daily_company_risk`

Migration source:

```text
data/prototype/financial_news_risk_monitor.sqlite
```

Actual PostgreSQL row counts after migration:

| Table | Rows |
| --- | ---: |
| `companies` | 744 |
| `articles` | 1,000 |
| `sentiment_scores` | 1,000 |
| `daily_company_risk` | 997 |

## Redis Cache

Redis is configured by:

```text
REDIS_URL=redis://localhost:6379/0
```

The FastAPI risk endpoint uses real Redis behavior:

```text
GET /companies/{ticker}/risk
```

Verified flow:

1. Redis key deleted for ticker `BABA`.
2. First request returned `cache_status = miss`.
3. API queried PostgreSQL and wrote the response to Redis with TTL.
4. Second request returned `cache_status = hit`.

## API Verification

FastAPI was started temporarily and stopped after validation.

Verified endpoints:

| Endpoint | Result |
| --- | --- |
| `GET /health` | `status=ok`, `database=postgresql`, `cache=redis` |
| `GET /companies` | returned 744 companies |
| `GET /companies/BABA/risk` first request | Redis miss |
| `GET /companies/BABA/risk` second request | Redis hit |

## Streamlit Verification

Streamlit was started temporarily against the PostgreSQL-backed application and returned HTTP 200. It was stopped after validation.

## Tests

Final test command:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_postgres_redis_integration.py tests\test_mini_project.py
```

Result:

```text
12 passed, 3 warnings in 15.54s
```

The warnings were deprecation warnings from FastAPI/Starlette test client and Redis `setex`; they do not invalidate the integration.

## Prototype Scale

- Prototype records: 25,000.
- FinBERT-scored records: 1,000.
- MiniLM embedded records: 500.
- MiniLM embedding matrix: 500 x 384.

FinBERT and MiniLM were not run on the full original dataset.

## Deleted Large Datasets

Confirmed still deleted:

- `data/raw/nasdaq_exteral_data.csv`
- `data/processed/fnspid_news_2015_2023.parquet`
- `data/processed/fnspid_news_clean_2015_2023.parquet`

## Disk Usage

Final quick check:

- C: `32.8864 GiB` free.
- D: `47.5704 GiB` free.

## Run Later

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

## Limitations

- The password shown above is a local development password for this prototype. Use proper secret management in production.
- The system is still a prototype risk indicator, not a validated trading model.
- Full-dataset NLP remains intentionally out of scope.
