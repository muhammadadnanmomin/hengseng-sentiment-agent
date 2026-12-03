# Hong Kong and South Korea Stock Sentiment and Price Prediction Agent

## 1. Project Overview

This project explores the development of a Python-based financial sentiment analysis and stock price prediction pipeline for selected Hong Kong and South Korean equities.

The objective is to collect financial news and social discussion, process sentiment, align sentiment observations with historical market prices, and investigate whether the resulting information can help predict next-session stock returns.

The implementation includes data ingestion, preprocessing, sentiment analysis, market data alignment, baseline model training, and out-of-sample evaluation.

**Project status:** Research prototype. The data and evaluation pipelines have been implemented, but the available sentiment coverage is insufficient to validate a sentiment-based price prediction model.

## 2. Selected Assets

The project covers ten equities.

### Hong Kong

| Ticker | Company |
|---|---|
| 0700.HK | Tencent Holdings |
| 9988.HK | Alibaba Group |
| 3690.HK | Meituan |
| 1810.HK | Xiaomi Corporation |
| 0005.HK | HSBC Holdings |

### South Korea

| Ticker | Company |
|---|---|
| 005930.KS | Samsung Electronics |
| 000660.KS | SK Hynix |
| 005380.KS | Hyundai Motor |
| 066570.KS | LG Electronics |
| 000270.KS | Kia Corporation |

## 3. System Architecture

The implementation is organized into three main stages.

### Stage 1: Data ingestion

- Yahoo Finance: historical daily market prices.
- Naver Finance: South Korean stock discussion posts.
- LIHKG: Hong Kong discussion thread data.
- Exa: financial news search results.

### Stage 2: Data processing and sentiment analysis

- Timestamp normalization to UTC where applicable.
- Duplicate removal and data validation.
- Korean financial relevance detection.
- Korean sentiment classification using a lightweight lexicon.
- Traditional Chinese discussion processing using conservative keyword heuristics.
- English financial news sentiment analysis using VADER and additional financial phrase corrections.
- Daily sentiment aggregation and alignment with market prices.

### Stage 3: Prediction and evaluation

- Historical price feature engineering.
- Next-session return target construction.
- Chronological training and testing split.
- Zero-return baseline comparison.
- Random Forest regression.
- HistGradientBoosting regression.
- Overall and per-stock evaluation.

## 4. Data Collection and Coverage

### Market price data

Historical daily price data was collected for all ten selected equities.

| Metric | Result |
|---|---:|
| Total market price records | 4,895 |
| Hong Kong records | 2,465 |
| South Korean records | 2,430 |
| Assets covered | 10 |
| Historical coverage | 3 December 2024 – 3 December 2026 |
| Missing price values in validation | 0 |
| Duplicate price records in validation | 0 |

The latest available daily closing prices were used as historical market observations, not as live quotes.

### South Korean social data

The Naver Finance dataset contains:

- 1,005 unique posts after deduplication.
- Five selected stocks.
- 617 unique authors.
- Post text, timestamps and available engagement information.
- 664 posts classified as financially relevant by the keyword-based relevance filter.
- 165 improved target-name matches.

Post coverage was concentrated between 30 November and 2 December 2026.

Author follower counts were not available in the recovered dataset.

### Hong Kong social data

The recovered LIHKG dataset contains:

- 8 records from one Alibaba-related discussion thread.
- 1 original post and 7 replies.
- 2 explicit Alibaba keyword matches.
- Available like and dislike information.
- Missing follower counts, views and repost counts.

This is a very limited sample and should not be interpreted as representative Hong Kong investor sentiment.

### Financial news data

The Exa sample contains three manually structured Tencent-related news records.

The articles cover different dates and produce positive, negative and neutral sentiment results.

The sample is insufficient for broad news sentiment evaluation across all ten assets.

## 5. Sentiment Analysis Methodology

### Korean social sentiment

A lightweight Korean financial sentiment lexicon was implemented with positive, negative and neutral terms, along with selected negation and contrast handling.

A separate relevance filter identifies financially relevant posts, while target-relevance processing checks company-specific Korean aliases.

The system produced the following daily sentiment observations:

| Stock | Date | Posts | Average sentiment |
|---|---|---:|---:|
| LG Electronics | 2 Dec 2026 | 100 | -0.015873 |
| SK Hynix | 2 Dec 2026 | 101 | -0.026962 |
| Kia | 1 Dec 2026 | 37 | +0.096774 |
| Kia | 2 Dec 2026 | 63 | -0.030000 |
| Samsung Electronics | 2 Dec 2026 | 603 | -0.134891 |
| Hyundai Motor | 2 Dec 2026 | 101 | -0.140449 |

These scores are heuristic outputs, not validated estimates of actual investor sentiment.

### Hong Kong social sentiment

A conservative Traditional Chinese keyword-based sentiment processor was applied to the recovered LIHKG thread.

The analysis identified six records as general discussion, one as news-related language, and one as having unclear target opinion.

No validated Alibaba stock-direction opinion was identified.

### Financial news sentiment

VADER was used for English-language news sentiment, supplemented by financial phrase corrections to address cases where general-purpose sentiment scoring could misinterpret financial terminology.

The resulting scores are experimental and based on only three news records.

## 6. Sentiment and Price Alignment

Social and news sentiment observations were mapped to the next strictly later available trading session.

The implementation uses chronological date alignment and validates next-session closing prices independently for each ticker.

The Korean dataset produced six daily sentiment observations. Only one observation had an available next-day return target at the time of evaluation.

The combined market and news dataset contained three aligned news observations, two with an available next-session return target.

Missing sentiment observations were distinguished from genuine neutral sentiment using observation flags such as `has_news` and `sentiment_observed`.

## 7. Price Prediction Experiment

The current prediction experiment uses historical market-derived features rather than validated sentiment features.

Features include:

- Daily returns.
- Lagged returns.
- Rolling mean returns.
- Rolling volatility.
- Daily price range.
- Volume change.
- Closing price relative to moving averages.
- Ticker identity.

The target is the next trading session's return.

### Evaluation methodology

The data was split chronologically to avoid randomly mixing future observations into training data.

| Metric | Value |
|---|---:|
| Training records | 3,796 |
| Testing records | 960 |
| Training period ends | 15 July 2026 |
| Testing period starts | 16 July 2026 |

The following approaches were evaluated:

1. Zero-return baseline.
2. Random Forest Regressor.
3. HistGradientBoosting Regressor.

### Overall results

| Model | Average MAE | Average RMSE | Direction accuracy |
|---|---:|---:|---:|
| Zero-return baseline | 0.0257 | 0.0350 | 54.66% |
| Random Forest | 0.0267 | 0.0357 | 45.43% |
| Gradient Boosting | 0.0272 | 0.0364 | 48.45% |

### Findings

- Random Forest did not improve MAE over the zero-return baseline on any of the ten stocks.
- Gradient Boosting did not improve MAE over the zero-return baseline on any of the ten stocks.
- Random Forest achieved better directional accuracy than the zero-return baseline on only one stock.
- Gradient Boosting achieved better directional accuracy than the zero-return baseline on three stocks.

**Conclusion:** The current experiment does not demonstrate that either trained model provides an improvement over the simple zero-return baseline.

A prediction of exactly zero is classified as DOWN when calculating directional accuracy. This convention is applied consistently across the evaluated models.

## 8. Visual Outputs

The project generated interactive HTML visualizations for South Korean social data:

- `korean_post_volume.html`
- `korean_sentiment_distribution.html`
- `korean_relevance_distribution.html`

These visualize post volume, sentiment distribution and financial relevance distribution.

## 9. Known Limitations and Incomplete Requirements

The current implementation has several important limitations.

1. Only one social source was recovered for each exchange, rather than the required multiple social sources.
2. Hong Kong social data consists of one Alibaba-related LIHKG thread.
3. South Korean social data is concentrated over approximately two days, rather than a complete ten-day collection window.
4. Social author follower counts are unavailable.
5. News data contains only three Tencent-related records.
6. The sentiment classifiers use lightweight heuristics and have not undergone comprehensive real-world accuracy validation.
7. The current trained prediction models use price-derived features, not a validated combination of social and news sentiment features.
8. There is insufficient aligned sentiment and next-session price data to rigorously evaluate sentiment-based predictive performance.
9. A complete per-ticker live sentiment, position, support and resistance reporting system has not been validated.

Apify collection was limited by the available free usage quota. No additional paid data collection was performed.

## 10. Future Improvements

The next development phase should focus on:

- Collecting additional social sources for both exchanges.
- Expanding social data coverage to the full required period.
- Obtaining author-level engagement and follower information where available.
- Expanding financial news coverage across all ten assets.
- Validating sentiment classifiers against manually labelled samples.
- Building a properly aligned sentiment-based training dataset.
- Comparing price-only models against price-plus-sentiment models using identical chronological test periods.
- Performing additional out-of-sample validation and robustness testing.
- Developing a complete ticker-level reporting dashboard.

## 11. Conclusion

This project establishes a working foundation for a multi-market financial data and sentiment analysis pipeline.

It demonstrates data ingestion, data cleaning, multilingual sentiment processing, relevance filtering, daily aggregation, market-price alignment, feature engineering, and chronological model evaluation.

The current experiments also reveal that the tested machine learning models did not outperform a simple zero-return baseline.

The project should therefore be regarded as an experimental research prototype rather than a validated sentiment-driven stock prediction system.

The next priority is improving data coverage and validating whether sentiment features provide measurable predictive value beyond historical market information.

---

**Repository:** https://github.com/muhammadadnanmomin/hengseng-sentiment-agent

**Status:** Experimental prototype; further data collection, validation and development required.

## Latest Next-Trading-Session Forecast

A separate forecast-generation step refits the two experimental price-only
models on all historical records with known next-day returns, then generates
forecasts using the latest available market features.

- Market data as of: **2026-12-03**
- Historical training records: **4,756**
- Assets forecast: **10** (5 HKEX and 5 KRX)
- Model direction agreement: **6/10**
- Forecast horizon: **Next available trading session**

| Ticker | Asset | Latest Close | RF Return | RF Predicted Price | RF Direction | GB Return | GB Predicted Price | GB Direction |
|---|---|---:|---:|---:|---|---:|---:|---|
| 000270.KS | Kia Corporation | 99,000.0000 | +0.1136% | 99,112.4767 | UP | -0.3143% | 98,688.8724 | DOWN |
| 0005.HK | HSBC Holdings | 132.5000 | +0.1122% | 132.6487 | UP | +0.2835% | 132.8756 | UP |
| 000660.KS | SK Hynix | 1,337,000.0000 | +0.5680% | 1,344,593.4959 | UP | +0.5587% | 1,344,469.2028 | UP |
| 005380.KS | Hyundai Motor | 280,000.0000 | +0.1458% | 280,408.2274 | UP | +0.5154% | 281,443.1920 | UP |
| 005930.KS | Samsung Electronics | 201,000.0000 | +0.1371% | 201,275.4998 | UP | +0.3632% | 201,730.0413 | UP |
| 066570.KS | LG Electronics | 164,000.0000 | -0.2478% | 163,593.5654 | DOWN | -0.1054% | 163,827.0867 | DOWN |
| 0700.HK | Tencent Holdings | 342.4000 | +0.0800% | 342.6738 | UP | -0.0123% | 342.3578 | DOWN |
| 1810.HK | Xiaomi Corporation | 24.7000 | +0.0890% | 24.7220 | UP | -0.1208% | 24.6702 | DOWN |
| 3690.HK | Meituan | 65.8500 | +0.0773% | 65.9009 | UP | +0.4661% | 66.1569 | UP |
| 9988.HK | Alibaba Group | 86.3500 | +0.0873% | 86.4254 | UP | -0.0773% | 86.2832 | DOWN |

### Forecast validation

The generated CSV passed the following checks:

- 10 rows and 10 unique tickers.
- No duplicate tickers.
- No missing values in required forecast fields.
- Both models' predicted prices match their predicted returns and latest closes.
- Coverage includes all five configured assets on each exchange.

These checks establish data and calculation consistency, not predictive
accuracy. The forecasts are experimental and are not validated trading
signals. The models use price-derived features only; social and news
sentiment are not included in these forecasts because the collected
sentiment observations are insufficient for reliable out-of-sample
sentiment-model evaluation.

The generated CSV is stored locally at
`data/processed/next_day_forecast.csv`. Processed datasets are excluded
from version control, so reviewers must reproduce the pipeline using
the documented local data and setup.
