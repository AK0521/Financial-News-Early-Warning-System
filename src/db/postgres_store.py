from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import SQLITE_DB_PATH


POSTGRES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS companies (
    ticker TEXT PRIMARY KEY,
    article_count BIGINT NOT NULL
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
    article_key TEXT PRIMARY KEY REFERENCES articles(article_key) ON DELETE CASCADE,
    positive_probability DOUBLE PRECISION NOT NULL,
    negative_probability DOUBLE PRECISION NOT NULL,
    neutral_probability DOUBLE PRECISION NOT NULL,
    sentiment_label TEXT NOT NULL,
    sentiment_score DOUBLE PRECISION NOT NULL,
    model_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_company_risk (
    stock_symbol TEXT NOT NULL,
    date TEXT NOT NULL,
    risk_score DOUBLE PRECISION NOT NULL,
    avg_negative_probability DOUBLE PRECISION NOT NULL,
    negative_news_ratio DOUBLE PRECISION NOT NULL,
    sentiment_volatility DOUBLE PRECISION NOT NULL,
    article_count BIGINT NOT NULL,
    semantic_concentration DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (stock_symbol, date)
);

CREATE INDEX IF NOT EXISTS idx_articles_ticker_date ON articles(stock_symbol, date);
CREATE INDEX IF NOT EXISTS idx_risk_ticker_date ON daily_company_risk(stock_symbol, date);
"""


@dataclass(frozen=True)
class PostgresConfig:
    host: str
    port: int
    database: str
    user: str
    password: str

    @classmethod
    def from_env(cls) -> "PostgresConfig":
        password = os.environ.get("POSTGRES_PASSWORD")
        if not password:
            raise RuntimeError("POSTGRES_PASSWORD must be set for PostgreSQL runtime")
        return cls(
            host=os.environ.get("POSTGRES_HOST", "127.0.0.1"),
            port=int(os.environ.get("POSTGRES_PORT", "5432")),
            database=os.environ.get("POSTGRES_DB", "financial_news_risk_monitor"),
            user=os.environ.get("POSTGRES_USER", "fnrm_user"),
            password=password,
        )

    def url(self) -> str:
        user = quote_plus(self.user)
        password = quote_plus(self.password)
        host = self.host
        database = quote_plus(self.database)
        return f"postgresql+psycopg://{user}:{password}@{host}:{self.port}/{database}"


def create_postgres_engine(config: PostgresConfig | None = None) -> Engine:
    return create_engine((config or PostgresConfig.from_env()).url(), pool_pre_ping=True)


class PostgresRiskMonitorStore:
    database_name = "postgresql"

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or create_postgres_engine()

    def initialize(self) -> None:
        with self.engine.begin() as conn:
            for statement in POSTGRES_SCHEMA_SQL.split(";"):
                if statement.strip():
                    conn.execute(text(statement))

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def counts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        with self.engine.connect() as conn:
            for table in ["companies", "articles", "sentiment_scores", "daily_company_risk"]:
                result[table] = int(conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one())
        return result

    def load_from_sqlite(self, sqlite_path=SQLITE_DB_PATH) -> dict[str, int]:
        import sqlite3

        self.initialize()
        sqlite_conn = sqlite3.connect(sqlite_path)
        try:
            companies = pd.read_sql_query("SELECT ticker, article_count FROM companies", sqlite_conn)
            articles = pd.read_sql_query("SELECT * FROM articles", sqlite_conn)
            sentiment = pd.read_sql_query("SELECT * FROM sentiment_scores", sqlite_conn)
            risk = pd.read_sql_query("SELECT * FROM daily_company_risk", sqlite_conn)
        finally:
            sqlite_conn.close()

        with self.engine.begin() as conn:
            conn.execute(text("TRUNCATE sentiment_scores, articles, daily_company_risk, companies RESTART IDENTITY CASCADE"))
            companies.to_sql("companies", conn, if_exists="append", index=False, method="multi")
            articles.to_sql("articles", conn, if_exists="append", index=False, method="multi")
            sentiment.to_sql("sentiment_scores", conn, if_exists="append", index=False, method="multi")
            risk.to_sql("daily_company_risk", conn, if_exists="append", index=False, method="multi")
        return self.counts()

    def list_companies(self) -> list[dict[str, Any]]:
        query = text(
            """
            SELECT c.ticker, c.article_count, r.risk_score, r.date
            FROM companies c
            LEFT JOIN LATERAL (
                SELECT date, risk_score
                FROM daily_company_risk
                WHERE stock_symbol = c.ticker
                ORDER BY date DESC
                LIMIT 1
            ) r ON TRUE
            ORDER BY c.article_count DESC, c.ticker
            """
        )
        with self.engine.connect() as conn:
            return [dict(row._mapping) for row in conn.execute(query)]

    def get_company_risk(self, ticker: str) -> dict[str, Any] | None:
        query = text(
            """
            SELECT * FROM daily_company_risk
            WHERE stock_symbol = :ticker
            ORDER BY date DESC
            LIMIT 1
            """
        )
        with self.engine.connect() as conn:
            row = conn.execute(query, {"ticker": ticker.upper()}).first()
        return None if row is None else dict(row._mapping)

    def get_company_sentiment(self, ticker: str) -> list[dict[str, Any]]:
        query = text(
            """
            SELECT a.date,
                   AVG(s.positive_probability) AS positive_probability,
                   AVG(s.negative_probability) AS negative_probability,
                   AVG(s.neutral_probability) AS neutral_probability,
                   AVG(s.sentiment_score) AS sentiment_score,
                   COUNT(*) AS article_count
            FROM articles a
            JOIN sentiment_scores s ON s.article_key = a.article_key
            WHERE a.stock_symbol = :ticker
            GROUP BY a.date
            ORDER BY a.date
            """
        )
        with self.engine.connect() as conn:
            return [dict(row._mapping) for row in conn.execute(query, {"ticker": ticker.upper()})]

    def get_company_news(self, ticker: str, limit: int = 25) -> list[dict[str, Any]]:
        query = text(
            """
            SELECT a.*, s.negative_probability, s.sentiment_label, s.sentiment_score
            FROM articles a
            JOIN sentiment_scores s ON s.article_key = a.article_key
            WHERE a.stock_symbol = :ticker
            ORDER BY s.negative_probability DESC, a.date DESC
            LIMIT :limit
            """
        )
        with self.engine.connect() as conn:
            return [dict(row._mapping) for row in conn.execute(query, {"ticker": ticker.upper(), "limit": limit})]

    def get_article(self, article_id: str) -> dict[str, Any] | None:
        query = text(
            """
            SELECT a.*, s.positive_probability, s.negative_probability, s.neutral_probability,
                   s.sentiment_label, s.sentiment_score
            FROM articles a
            JOIN sentiment_scores s ON s.article_key = a.article_key
            WHERE a.article_id = :article_id OR a.article_key = :article_id
            LIMIT 1
            """
        )
        with self.engine.connect() as conn:
            row = conn.execute(query, {"article_id": article_id}).first()
        return None if row is None else dict(row._mapping)

    def similar_articles(self, article_id: str, top_k: int = 5) -> list[dict[str, Any]]:
        from src.db.sqlite_store import RiskMonitorStore

        return RiskMonitorStore().similar_articles(article_id, top_k=top_k)
