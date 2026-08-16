from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.db.store_factory import create_store


st.set_page_config(page_title="Financial News Risk Monitor", layout="wide")
st.title("Financial News Risk Monitor")
st.caption("Prototype built from a representative FNSPID subset. Scores are heuristic risk indicators, not trading signals.")

try:
    store = create_store()
    if hasattr(store, "ping") and not store.ping():
        raise RuntimeError("Database ping failed")
except Exception as exc:
    st.error(f"Database connection failed: {exc}")
    st.stop()

companies = pd.DataFrame(store.list_companies())
if companies.empty:
    st.warning("No companies available in the prototype database.")
    st.stop()

tickers = companies["ticker"].tolist()
selected = st.sidebar.selectbox("Ticker", tickers, index=0)
risk = store.get_company_risk(selected)
sentiment = pd.DataFrame(store.get_company_sentiment(selected))
news = pd.DataFrame(store.get_company_news(selected, limit=20))

col1, col2, col3, col4 = st.columns(4)
col1.metric("Ticker", selected)
col2.metric("Current Risk", f"{risk['risk_score']:.2f}" if risk else "n/a")
col3.metric("Articles", int(companies.loc[companies["ticker"] == selected, "article_count"].iloc[0]))
col4.metric("Database", getattr(store, "database_name", "sqlite"))

if sentiment.empty:
    st.info("No sentiment series available for this ticker.")
else:
    sentiment["date"] = pd.to_datetime(sentiment["date"])
    line = px.line(
        sentiment,
        x="date",
        y=["positive_probability", "negative_probability", "neutral_probability"],
        title="Daily Sentiment Probabilities",
    )
    st.plotly_chart(line, use_container_width=True)

    volume = px.bar(sentiment, x="date", y="article_count", title="News Volume Over Time")
    st.plotly_chart(volume, use_container_width=True)

if not news.empty:
    labels = news["sentiment_label"].value_counts().reset_index()
    labels.columns = ["sentiment_label", "count"]
    pie = px.pie(labels, values="count", names="sentiment_label", title="Sentiment Distribution")
    st.plotly_chart(pie, use_container_width=True)

    st.subheader("Top Negative Articles")
    st.dataframe(
        news[["date", "article_title", "negative_probability", "sentiment_label", "sentiment_score"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Similar News")
    article_options = news["article_id"].tolist()
    selected_article = st.selectbox("Article", article_options)
    similar = pd.DataFrame(store.similar_articles(selected_article, top_k=5))
    if similar.empty:
        st.info("No MiniLM similar-news results for this article.")
    else:
        st.dataframe(
            similar[["date", "stock_symbol", "article_title", "similarity", "sentiment_label"]],
            use_container_width=True,
            hide_index=True,
        )
