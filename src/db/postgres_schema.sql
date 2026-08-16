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
