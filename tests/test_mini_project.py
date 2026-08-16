from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.cache.cache import LocalTTLCache
from src.config import (
    BUILD_SUMMARY_JSON,
    EMBEDDING_MATRIX_NPY,
    NEWS_PROTOTYPE_PARQUET,
    SCORED_ARTICLES_PARQUET,
    SQLITE_DB_PATH,
)
from src.risk.scoring import compute_daily_risk


def test_prototype_validation() -> None:
    df = pd.read_parquet(NEWS_PROTOTYPE_PARQUET)
    assert 20_000 <= len(df) <= 30_000
    assert df["stock_symbol"].notna().all()
    assert df["article_title"].notna().all()
    assert df["text"].notna().all()
    assert not df.duplicated(["article_id", "stock_symbol"]).any()


def test_finbert_outputs_are_valid() -> None:
    scored = pd.read_parquet(SCORED_ARTICLES_PARQUET)
    assert len(scored) > 0
    probs = scored[["positive_probability", "negative_probability", "neutral_probability"]].sum(axis=1)
    assert np.allclose(probs.to_numpy(), 1.0, atol=0.01)
    assert set(scored["sentiment_label"]).issubset({"positive", "negative", "neutral"})


def test_embedding_matrix_shape() -> None:
    embeddings = np.load(EMBEDDING_MATRIX_NPY)
    assert embeddings.ndim == 2
    assert embeddings.shape[0] > 0
    assert embeddings.shape[1] == 384


def test_risk_score_bounds() -> None:
    scored = pd.read_parquet(SCORED_ARTICLES_PARQUET).head(20)
    risk = compute_daily_risk(scored)
    assert risk["risk_score"].between(0, 100).all()


def test_database_counts() -> None:
    with sqlite3.connect(SQLITE_DB_PATH) as conn:
        assert conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0] > 0
        assert conn.execute("SELECT COUNT(*) FROM sentiment_scores").fetchone()[0] > 0
        assert conn.execute("SELECT COUNT(*) FROM daily_company_risk").fetchone()[0] > 0


def test_local_cache_ttl() -> None:
    cache = LocalTTLCache()
    cache.set("answer", {"ok": True}, ttl_seconds=30)
    assert cache.get("answer") == {"ok": True}


def test_api_health() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["database"] in {"postgresql", "sqlite"}


def test_build_summary_exists() -> None:
    summary = json.loads(Path(BUILD_SUMMARY_JSON).read_text(encoding="utf-8"))
    assert summary["scored_rows"] > 0
    assert summary["embedded_rows"] > 0
