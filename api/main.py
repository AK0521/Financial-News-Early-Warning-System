from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.cache.cache import create_cache
from src.db.store_factory import create_store


app = FastAPI(title="Financial News Risk Monitor", version="0.1.0")


class HealthResponse(BaseModel):
    status: str
    database: str
    database_reachable: bool
    cache: str
    cache_reachable: bool


def get_store():
    return create_store()


def get_cache():
    return create_cache(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        store = get_store()
        database_reachable = bool(store.ping()) if hasattr(store, "ping") else True
        database_name = getattr(store, "database_name", "sqlite")
    except Exception:
        database_reachable = False
        database_name = os.environ.get("DB_BACKEND", "postgresql")
    try:
        cache = get_cache()
        cache_reachable = cache.ping()
        cache_name = cache.name
    except Exception:
        cache_reachable = False
        cache_name = "redis"
    return HealthResponse(
        status="ok" if database_reachable and cache_reachable else "error",
        database=database_name,
        database_reachable=database_reachable,
        cache=cache_name,
        cache_reachable=cache_reachable,
    )


@app.get("/companies")
def companies() -> list[dict[str, Any]]:
    store = get_store()
    cache = get_cache()
    cached = cache.get("companies")
    if cached is not None:
        return cached
    result = store.list_companies()
    cache.set("companies", result, ttl_seconds=120)
    return result


@app.get("/companies/{ticker}/risk")
def company_risk(ticker: str) -> dict[str, Any]:
    store = get_store()
    cache = get_cache()
    key = f"risk:{ticker.upper()}"
    cached = cache.get(key)
    if cached is not None:
        cached["cache_status"] = "hit"
        return cached
    result = store.get_company_risk(ticker)
    if result is None:
        raise HTTPException(status_code=404, detail="Ticker not found")
    result["cache_status"] = "miss"
    cache.set(key, result, ttl_seconds=120)
    return result


@app.get("/companies/{ticker}/sentiment")
def company_sentiment(ticker: str) -> list[dict[str, Any]]:
    return get_store().get_company_sentiment(ticker)


@app.get("/companies/{ticker}/news")
def company_news(ticker: str, limit: int = 25) -> list[dict[str, Any]]:
    return get_store().get_company_news(ticker, limit=max(1, min(limit, 100)))


@app.get("/articles/{article_id}")
def article(article_id: str) -> dict[str, Any]:
    result = get_store().get_article(article_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Article not found")
    return result


@app.get("/articles/{article_id}/similar")
def similar_articles(article_id: str, top_k: int = 5) -> list[dict[str, Any]]:
    store = get_store()
    cache = get_cache()
    key = f"similar:{article_id}:{top_k}"
    cached = cache.get(key)
    if cached is not None:
        return cached
    result = store.similar_articles(article_id, top_k=max(1, min(top_k, 20)))
    cache.set(key, result, ttl_seconds=300)
    return result
