from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import CACHE_DIR, MINILM_MODEL_ID, configure_local_caches


configure_local_caches()

from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class EmbeddingBenchmark:
    rows: int
    model_load_seconds: float
    encode_seconds: float
    rows_per_second: float
    model_id: str
    dimensions: int


class MiniLMEmbedder:
    def __init__(self, model_id: str = MINILM_MODEL_ID) -> None:
        started = time.perf_counter()
        self.model_id = model_id
        self.model = SentenceTransformer(model_id, cache_folder=str(CACHE_DIR / "huggingface" / "sentence-transformers"))
        self.model_load_seconds = time.perf_counter() - started

    def encode(self, texts: list[str], batch_size: int = 32) -> tuple[np.ndarray, EmbeddingBenchmark]:
        started = time.perf_counter()
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        elapsed = time.perf_counter() - started
        benchmark = EmbeddingBenchmark(
            rows=len(texts),
            model_load_seconds=round(self.model_load_seconds, 4),
            encode_seconds=round(elapsed, 4),
            rows_per_second=round(len(texts) / elapsed, 4) if elapsed else 0.0,
            model_id=self.model_id,
            dimensions=int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        )
        return embeddings, benchmark


def save_embeddings(path: Path, embeddings: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embeddings.astype("float32"))


def load_embeddings(path: Path) -> np.ndarray:
    return np.load(path)


def most_similar(embeddings: np.ndarray, query_index: int, top_k: int = 5) -> list[tuple[int, float]]:
    if query_index < 0 or query_index >= len(embeddings):
        return []
    scores = embeddings @ embeddings[query_index]
    order = np.argsort(-scores)
    result = []
    for idx in order:
        if int(idx) == query_index:
            continue
        result.append((int(idx), float(scores[idx])))
        if len(result) >= top_k:
            break
    return result
