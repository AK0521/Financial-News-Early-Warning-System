from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import NEWS_PROTOTYPE_PARQUET


def load_prototype(path: Path = NEWS_PROTOTYPE_PARQUET) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    return df


def validate_prototype(df: pd.DataFrame) -> dict[str, object]:
    pair_duplicates = df.duplicated(subset=["article_id", "stock_symbol"]).sum()
    return {
        "row_count": int(len(df)),
        "missing_ticker": int(df["stock_symbol"].isna().sum() + (df["stock_symbol"].astype(str).str.len() == 0).sum()),
        "missing_title": int(df["article_title"].isna().sum() + (df["article_title"].astype(str).str.len() == 0).sum()),
        "missing_text": int(df["text"].isna().sum() + (df["text"].astype(str).str.len() == 0).sum()),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "duplicate_article_id_stock_symbol": int(pair_duplicates),
        "unique_tickers": int(df["stock_symbol"].nunique()),
    }
