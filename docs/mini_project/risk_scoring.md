# Prototype Risk Scoring

This project uses a transparent 0-100 heuristic risk score for the runnable prototype. It is not a validated market-risk model and must not be interpreted as a trading signal.

## Inputs

Scores are computed per company per day from prototype article-company records that were actually processed by FinBERT.

- `avg_negative_probability`: mean FinBERT negative probability.
- `negative_news_ratio`: share of articles labeled negative by FinBERT.
- `sentiment_volatility`: standard deviation of `positive_probability - negative_probability`.
- `article_count`: number of scored articles for that company-day.
- `semantic_concentration`: mean MiniLM cosine similarity among embedded articles for the company-day, when at least two embedded articles are available.

## Formula

Each component is normalized to 0-1. Article volume is normalized by the 95th percentile of observed company-day article counts in the scored prototype subset.

```text
risk_score = 100 * (
    0.35 * negative_probability_component
  + 0.25 * negative_news_ratio_component
  + 0.20 * sentiment_volatility_component
  + 0.15 * abnormal_volume_component
  + 0.05 * semantic_concentration_component
)
```

## Limitations

- The score is a prototype indicator for news attention and sentiment pressure.
- It does not use stock prices, returns, realized volatility, fundamentals, or analyst labels.
- FinBERT was run on a bounded subset of the 25,000-row prototype because local Torch is CPU-only.
- MiniLM embeddings support similar-news search and semantic concentration; they are not used for sentiment classification.
- Production scoring would require calibration against labeled outcomes and a larger inference run.
