from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.cache.cache import RedisCache
from src.db.postgres_store import PostgresRiskMonitorStore


def _postgres_configured() -> bool:
    return bool(os.environ.get("POSTGRES_PASSWORD"))


pytestmark = pytest.mark.skipif(not _postgres_configured(), reason="PostgreSQL env vars are not configured")


def test_postgres_connection_and_counts() -> None:
    store = PostgresRiskMonitorStore()
    assert store.ping()
    assert store.counts() == {
        "companies": 744,
        "articles": 1000,
        "sentiment_scores": 1000,
        "daily_company_risk": 997,
    }


def test_redis_connection_and_hit() -> None:
    cache = RedisCache(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    assert cache.ping()
    cache.delete("pytest:redis-hit")
    assert cache.get("pytest:redis-hit") is None
    cache.set("pytest:redis-hit", {"cached": True}, ttl_seconds=60)
    assert cache.get("pytest:redis-hit") == {"cached": True}
    cache.delete("pytest:redis-hit")


def test_api_health_postgres_redis() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "postgresql"
    assert body["database_reachable"] is True
    assert body["cache"] == "redis"
    assert body["cache_reachable"] is True


def test_api_risk_cache_miss_then_hit() -> None:
    cache = RedisCache(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    store = PostgresRiskMonitorStore()
    ticker = store.list_companies()[0]["ticker"]
    cache.delete(f"risk:{ticker}")
    client = TestClient(app)

    first = client.get(f"/companies/{ticker}/risk")
    assert first.status_code == 200
    assert first.json()["cache_status"] == "miss"
    assert cache.get(f"risk:{ticker}") is not None

    second = client.get(f"/companies/{ticker}/risk")
    assert second.status_code == 200
    assert second.json()["cache_status"] == "hit"
    cache.delete(f"risk:{ticker}")
