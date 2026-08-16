from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BUILD_SUMMARY_JSON,
    EMBEDDING_INDEX_PARQUET,
    EMBEDDING_MATRIX_NPY,
    FINBERT_MODEL_ID,
    MINILM_MODEL_ID,
    NEWS_PROTOTYPE_PARQUET,
    SCORED_ARTICLES_PARQUET,
    SQLITE_DB_PATH,
    configure_local_caches,
)
from src.data.prototype import load_prototype, validate_prototype
from src.db.sqlite_store import POSTGRES_SCHEMA_SQL, RiskMonitorStore
from src.nlp.embeddings import MiniLMEmbedder, save_embeddings
from src.nlp.finbert import FinBertScorer
from src.risk.scoring import RISK_WEIGHTS, compute_daily_risk


configure_local_caches()

DOCS_DIR = PROJECT_ROOT / "docs" / "mini_project"
POSTGRES_SCHEMA_PATH = PROJECT_ROOT / "src" / "db" / "postgres_schema.sql"


def semantic_concentration(index: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    if len(index) == 0:
        return pd.DataFrame(columns=["stock_symbol", "date", "semantic_concentration"])
    rows = []
    for (ticker, date), group in index.groupby(["stock_symbol", "date"]):
        positions = group.index.to_numpy()
        if len(positions) < 2:
            score = 0.0
        else:
            sub = embeddings[positions]
            similarity = sub @ sub.T
            mask = ~np.eye(len(sub), dtype=bool)
            score = float(np.mean(similarity[mask]))
        rows.append({"stock_symbol": ticker, "date": date, "semantic_concentration": round(max(score, 0.0), 4)})
    return pd.DataFrame(rows)


def choose_scoring_subset(df: pd.DataFrame, rows: int) -> pd.DataFrame:
    sampled = []
    per_bucket = max(rows // 27, 1)
    for _, group in df.groupby([df["date"].str[:4], "sentiment_hint"], sort=True):
        sampled.append(group.sample(n=min(per_bucket, len(group)), random_state=20260816))
    subset = pd.concat(sampled).drop_duplicates(["article_id", "stock_symbol"])
    if len(subset) < rows:
        extra = df.drop(subset.index).sample(n=min(rows - len(subset), len(df) - len(subset)), random_state=20260817)
        subset = pd.concat([subset, extra])
    return subset.sample(n=min(rows, len(subset)), random_state=20260818).reset_index(drop=True)


def main() -> int:
    started = time.perf_counter()
    finbert_rows = int(os.environ.get("MINI_PROJECT_FINBERT_ROWS", "1500"))
    embedding_rows = int(os.environ.get("MINI_PROJECT_EMBEDDING_ROWS", "750"))
    finbert_batch_size = int(os.environ.get("MINI_PROJECT_FINBERT_BATCH_SIZE", "16"))
    finbert_max_length = int(os.environ.get("MINI_PROJECT_FINBERT_MAX_LENGTH", "64"))

    before_disk = {
        "c_free_gib": round(shutil.disk_usage("C:\\").free / 1024**3, 4),
        "d_free_gib": round(shutil.disk_usage("D:\\").free / 1024**3, 4),
    }
    df = load_prototype(NEWS_PROTOTYPE_PARQUET)
    validation = validate_prototype(df)
    scored_input = choose_scoring_subset(df, finbert_rows)
    scored_input["article_key"] = scored_input["article_id"].astype(str) + "::" + scored_input["stock_symbol"].astype(str)
    sentiment_texts = scored_input["article_title"].astype(str).tolist()

    finbert = FinBertScorer(FINBERT_MODEL_ID)
    sentiment_rows, finbert_benchmark = finbert.score(
        sentiment_texts,
        batch_size=finbert_batch_size,
        max_length=finbert_max_length,
    )
    scored = pd.concat([scored_input.reset_index(drop=True), pd.DataFrame(sentiment_rows)], axis=1)
    scored["model_id"] = FINBERT_MODEL_ID
    scored.to_parquet(SCORED_ARTICLES_PARQUET, compression="zstd", index=False)

    embed_input = scored.head(min(embedding_rows, len(scored))).copy().reset_index(drop=True)
    embedder = MiniLMEmbedder(MINILM_MODEL_ID)
    embeddings, embedding_benchmark = embedder.encode(embed_input["article_title"].astype(str).tolist(), batch_size=32)
    save_embeddings(EMBEDDING_MATRIX_NPY, embeddings)
    embedding_index = embed_input[["article_key", "article_id", "stock_symbol", "date", "article_title"]].copy()
    embedding_index.to_parquet(EMBEDDING_INDEX_PARQUET, compression="zstd", index=False)

    semantic = semantic_concentration(embedding_index, embeddings)
    daily_risk = compute_daily_risk(scored, semantic=semantic)
    store = RiskMonitorStore(SQLITE_DB_PATH)
    store.load_artifacts(scored, daily_risk)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    POSTGRES_SCHEMA_PATH.write_text(POSTGRES_SCHEMA_SQL, encoding="utf-8")

    summary = {
        "prototype_validation": validation,
        "prototype_source_rows": int(len(df)),
        "scored_rows": int(len(scored)),
        "embedded_rows": int(len(embed_input)),
        "finbert_model": FINBERT_MODEL_ID,
        "minilm_model": MINILM_MODEL_ID,
        "finbert_benchmark": finbert_benchmark.__dict__,
        "embedding_benchmark": embedding_benchmark.__dict__,
        "risk_weights": RISK_WEIGHTS,
        "artifacts": {
            "scored_articles_parquet": str(SCORED_ARTICLES_PARQUET),
            "embedding_index_parquet": str(EMBEDDING_INDEX_PARQUET),
            "embedding_matrix_npy": str(EMBEDDING_MATRIX_NPY),
            "sqlite_db": str(SQLITE_DB_PATH),
            "postgres_schema": str(POSTGRES_SCHEMA_PATH),
        },
        "database_status": "SQLite fallback implemented and populated; PostgreSQL schema generated because local PostgreSQL was unavailable.",
        "redis_status": "Redis unavailable locally; API uses LocalTTLCache fallback behind the same cache interface.",
        "duration_seconds": round(time.perf_counter() - started, 2),
        "disk_before": before_disk,
        "disk_after": {
            "c_free_gib": round(shutil.disk_usage("C:\\").free / 1024**3, 4),
            "d_free_gib": round(shutil.disk_usage("D:\\").free / 1024**3, 4),
        },
    }
    BUILD_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
