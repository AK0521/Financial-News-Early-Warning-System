from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

from src.config import FINBERT_MODEL_ID, configure_local_caches


configure_local_caches()

from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass(frozen=True)
class FinBertBenchmark:
    rows: int
    model_load_seconds: float
    inference_seconds: float
    rows_per_second: float
    device: str
    batch_size: int
    max_length: int


class FinBertScorer:
    def __init__(self, model_id: str = FINBERT_MODEL_ID, device: str | None = None) -> None:
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, use_safetensors=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.model_load_seconds = time.perf_counter() - started

    def score(self, texts: Iterable[str], batch_size: int = 16, max_length: int = 64) -> tuple[list[dict[str, object]], FinBertBenchmark]:
        rows = list(texts)
        started = time.perf_counter()
        results: list[dict[str, object]] = []
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                logits = self.model(**encoded).logits.detach().cpu()
                probabilities = torch.softmax(logits, dim=1).numpy()
                for probs in probabilities:
                    label_probs = {self.id2label[i]: float(probs[i]) for i in range(len(probs))}
                    positive = label_probs.get("positive", 0.0)
                    negative = label_probs.get("negative", 0.0)
                    neutral = label_probs.get("neutral", 0.0)
                    label = max(label_probs, key=label_probs.get)
                    results.append(
                        {
                            "positive_probability": positive,
                            "negative_probability": negative,
                            "neutral_probability": neutral,
                            "sentiment_label": label,
                            "sentiment_score": positive - negative,
                        }
                    )
        elapsed = time.perf_counter() - started
        benchmark = FinBertBenchmark(
            rows=len(rows),
            model_load_seconds=round(self.model_load_seconds, 4),
            inference_seconds=round(elapsed, 4),
            rows_per_second=round(len(rows) / elapsed, 4) if elapsed else 0.0,
            device=str(self.device),
            batch_size=batch_size,
            max_length=max_length,
        )
        return results, benchmark
