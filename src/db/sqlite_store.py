from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import EMBEDDING_INDEX_PARQUET, EMBEDDING_MATRIX_NPY, SQLITE_DB_PATH
from src.nlp.embeddings import load_embeddings, most_similar


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS companies (
    ticker TEXT PRIMARY KEY,
    article_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS articles (
    article_key TEXT PRIMARY KEY,
    article_id TEXT NOT NULL,
    stock_symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    event_group_id TEXT,
    source_row_id TEXT,
    article_title TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sentiment_scores (
    article_key TEXT PRIMARY KEY REFERENCES articles(article_key),
    positive_probability REAL NOT NULL,
    negative_probability REAL NOT NULL,
    neutral_probability REAL NOT NULL,
    sentiment_label TEXT NOT NULL,
    sentiment_score REAL NOT NULL,
    model_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_company_risk (
    stock_symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    risk_score REAL NOT NULL,
    avg_negative_probability REAL NOT NULL,
    negative_news_ratio REAL NOT NULL,
    sentiment_volatility REAL NOT NULL,
    article_count INTEGER NOT NULL,
    semantic_concentration REAL NOT NULL,
    PRIMARY KEY (stock_symbol, date)
);

CREATE INDEX IF NOT EXISTS idx_articles_ticker_date ON articles(stock_symbol, date);
CREATE INDEX IF NOT EXISTS idx_risk_ticker_date ON daily_company_risk(stock_symbol, date);
"""


POSTGRES_SCHEMA_SQL = SCHEMA_SQL.replace("REAL", "DOUBLE PRECISION").replace("INTEGER", "BIGINT")


class RiskMonitorStore:
    database_name = "sqlite"

    def __init__(self, db_path: Path = SQLITE_DB_PATH) -> None:
        self.db_path = db_path

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:
            return False

    def load_artifacts(self, scored: pd.DataFrame, daily_risk: pd.DataFrame) -> None:
        self.initialize()
        df = scored.copy()
        df["article_key"] = df["article_id"].astype(str) + "::" + df["stock_symbol"].astype(str)
        companies = df.groupby("stock_symbol").size().reset_index(name="article_count")
        companies = companies.rename(columns={"stock_symbol": "ticker"})
        article_cols = [
            "article_key",
            "article_id",
            "stock_symbol",
            "date",
            "event_group_id",
            "source_row_id",
            "article_title",
            "text",
        ]
        score_cols = [
            "article_key",
            "positive_probability",
            "negative_probability",
            "neutral_probability",
            "sentiment_label",
            "sentiment_score",
            "model_id",
        ]
        risk_cols = [
            "stock_symbol",
            "date",
            "risk_score",
            "avg_negative_probability",
            "negative_news_ratio",
            "sentiment_volatility",
            "article_count",
            "semantic_concentration",
        ]
        with self.connect() as conn:
            conn.execute("DELETE FROM companies")
            conn.execute("DELETE FROM sentiment_scores")
            conn.execute("DELETE FROM articles")
            conn.execute("DELETE FROM daily_company_risk")
            companies.to_sql("companies", conn, if_exists="append", index=False)
            df[article_cols].to_sql("articles", conn, if_exists="append", index=False)
            df[score_cols].to_sql("sentiment_scores", conn, if_exists="append", index=False)
            daily_risk[risk_cols].to_sql("daily_company_risk", conn, if_exists="append", index=False)

    def list_companies(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.ticker, c.article_count, r.risk_score, r.date
                FROM companies c
                LEFT JOIN (
                    SELECT stock_symbol, date, risk_score
                    FROM daily_company_risk r1
                    WHERE date = (SELECT MAX(date) FROM daily_company_risk r2 WHERE r2.stock_symbol = r1.stock_symbol)
                ) r ON r.stock_symbol = c.ticker
                ORDER BY c.article_count DESC, c.ticker
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_company_risk(self, ticker: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM daily_company_risk
                WHERE stock_symbol = ?
                ORDER BY date DESC
                LIMIT 1
                """,
                (ticker.upper(),),
            ).fetchone()
        return None if row is None else dict(row)

    def get_company_sentiment(self, ticker: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT a.date,
                       AVG(s.positive_probability) AS positive_probability,
                       AVG(s.negative_probability) AS negative_probability,
                       AVG(s.neutral_probability) AS neutral_probability,
                       AVG(s.sentiment_score) AS sentiment_score,
                       COUNT(*) AS article_count
                FROM articles a
                JOIN sentiment_scores s ON s.article_key = a.article_key
                WHERE a.stock_symbol = ?
                GROUP BY a.date
                ORDER BY a.date
                """,
                (ticker.upper(),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_company_news(self, ticker: str, limit: int = 25) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT a.*, s.negative_probability, s.sentiment_label, s.sentiment_score
                FROM articles a
                JOIN sentiment_scores s ON s.article_key = a.article_key
                WHERE a.stock_symbol = ?
                ORDER BY s.negative_probability DESC, a.date DESC
                LIMIT ?
                """,
                (ticker.upper(), limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_article(self, article_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT a.*, s.positive_probability, s.negative_probability, s.neutral_probability,
                       s.sentiment_label, s.sentiment_score
                FROM articles a
                JOIN sentiment_scores s ON s.article_key = a.article_key
                WHERE a.article_id = ? OR a.article_key = ?
                LIMIT 1
                """,
                (article_id, article_id),
            ).fetchone()
        return None if row is None else dict(row)

    def similar_articles(self, article_id: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not EMBEDDING_INDEX_PARQUET.exists() or not EMBEDDING_MATRIX_NPY.exists():
            return []
        index = pd.read_parquet(EMBEDDING_INDEX_PARQUET)
        matches = index.index[(index["article_id"] == article_id) | (index["article_key"] == article_id)].tolist()
        if not matches:
            return []
        embeddings = load_embeddings(EMBEDDING_MATRIX_NPY)
        similar = most_similar(embeddings, matches[0], top_k=top_k)
        keys = [index.iloc[idx]["article_key"] for idx, _ in similar]
        if not keys:
            return []
        placeholders = ",".join("?" for _ in keys)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT a.article_key, a.article_id, a.stock_symbol, a.date, a.article_title,
                       s.sentiment_label, s.sentiment_score
                FROM articles a
                JOIN sentiment_scores s ON s.article_key = a.article_key
                WHERE a.article_key IN ({placeholders})
                """,
                keys,
            ).fetchall()
        by_key = {row["article_key"]: dict(row) for row in rows}
        result = []
        for idx, score in similar:
            key = index.iloc[idx]["article_key"]
            item = by_key.get(key)
            if item:
                item["similarity"] = round(float(score), 4)
                result.append(item)
        return result
