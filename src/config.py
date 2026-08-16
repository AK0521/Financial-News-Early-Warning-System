from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROTOTYPE_DIR = DATA_DIR / "prototype"
DOCS_DIR = PROJECT_ROOT / "docs" / "mini_project"
CACHE_DIR = PROJECT_ROOT / "cache"

NEWS_PROTOTYPE_PARQUET = PROTOTYPE_DIR / "news_prototype.parquet"
SCORED_ARTICLES_PARQUET = PROTOTYPE_DIR / "news_scored.parquet"
EMBEDDING_INDEX_PARQUET = PROTOTYPE_DIR / "embedding_index.parquet"
EMBEDDING_MATRIX_NPY = PROTOTYPE_DIR / "article_embeddings.npy"
SQLITE_DB_PATH = PROTOTYPE_DIR / "financial_news_risk_monitor.sqlite"
BUILD_SUMMARY_JSON = PROTOTYPE_DIR / "mini_project_build_summary.json"

FINBERT_MODEL_ID = "ProsusAI/finbert"
MINILM_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def configure_local_caches() -> None:
    values = {
        "TEMP": CACHE_DIR / "tmp",
        "TMP": CACHE_DIR / "tmp",
        "PIP_CACHE_DIR": CACHE_DIR / "pip",
        "HF_HOME": CACHE_DIR / "huggingface",
        "HF_HUB_CACHE": CACHE_DIR / "huggingface" / "hub",
        "HF_XET_CACHE": CACHE_DIR / "huggingface" / "xet",
        "TRANSFORMERS_CACHE": CACHE_DIR / "huggingface" / "transformers",
        "TORCH_HOME": CACHE_DIR / "torch",
    }
    for key, path in values.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
