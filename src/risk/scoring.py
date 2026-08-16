from __future__ import annotations

import pandas as pd


RISK_WEIGHTS = {
    "negative_probability": 0.35,
    "negative_news_ratio": 0.25,
    "sentiment_volatility": 0.20,
    "abnormal_volume": 0.15,
    "semantic_concentration": 0.05,
}


def normalize(value: float, cap: float = 1.0) -> float:
    if cap <= 0:
        return 0.0
    return max(0.0, min(float(value) / cap, 1.0))


def compute_daily_risk(scored: pd.DataFrame, semantic: pd.DataFrame | None = None) -> pd.DataFrame:
    df = scored.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    df["is_negative"] = (df["sentiment_label"] == "negative").astype(float)
    daily_counts = df.groupby(["stock_symbol", "date"]).size().rename("article_count").reset_index()
    volume_reference = max(float(daily_counts["article_count"].quantile(0.95)), 1.0)

    grouped = (
        df.groupby(["stock_symbol", "date"])
        .agg(
            avg_negative_probability=("negative_probability", "mean"),
            negative_news_ratio=("is_negative", "mean"),
            sentiment_volatility=("sentiment_score", "std"),
            article_count=("article_id", "count"),
        )
        .reset_index()
    )
    grouped["sentiment_volatility"] = grouped["sentiment_volatility"].fillna(0.0)
    grouped["semantic_concentration"] = 0.0
    if semantic is not None and not semantic.empty:
        grouped = grouped.merge(semantic, on=["stock_symbol", "date"], how="left", suffixes=("", "_semantic"))
        grouped["semantic_concentration"] = grouped["semantic_concentration_semantic"].fillna(
            grouped["semantic_concentration"]
        )
        grouped = grouped.drop(columns=["semantic_concentration_semantic"])

    grouped["negative_probability_component"] = grouped["avg_negative_probability"].map(normalize)
    grouped["negative_ratio_component"] = grouped["negative_news_ratio"].map(normalize)
    grouped["volatility_component"] = grouped["sentiment_volatility"].map(lambda value: normalize(value, 1.0))
    grouped["volume_component"] = grouped["article_count"].map(lambda value: normalize(value, volume_reference))
    grouped["semantic_component"] = grouped["semantic_concentration"].map(normalize)
    grouped["risk_score"] = (
        RISK_WEIGHTS["negative_probability"] * grouped["negative_probability_component"]
        + RISK_WEIGHTS["negative_news_ratio"] * grouped["negative_ratio_component"]
        + RISK_WEIGHTS["sentiment_volatility"] * grouped["volatility_component"]
        + RISK_WEIGHTS["abnormal_volume"] * grouped["volume_component"]
        + RISK_WEIGHTS["semantic_concentration"] * grouped["semantic_component"]
    ) * 100
    grouped["risk_score"] = grouped["risk_score"].round(2)
    return grouped.sort_values(["stock_symbol", "date"]).reset_index(drop=True)


def latest_company_risk(daily_risk: pd.DataFrame) -> pd.DataFrame:
    ordered = daily_risk.sort_values(["stock_symbol", "date"])
    return ordered.groupby("stock_symbol").tail(1).sort_values("risk_score", ascending=False)
