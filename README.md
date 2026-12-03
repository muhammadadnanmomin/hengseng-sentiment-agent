# Hong Kong & South Korea Market Sentiment and Price Prediction

An experimental Python project combining financial news, social-media discussions, market prices, sentiment analysis, and next-day stock-return modelling for selected Hong Kong and South Korean equities.

> **Project status:** Research prototype. Price-only baseline models have been evaluated out of sample. Sentiment-based price prediction has not yet been validated because the available sentiment dataset is too limited.

## 1. Project objectives

This project explores how financial news and social-media discussions can be processed and aligned with market data to study potential relationships between investor sentiment and stock-price movements.

It covers five Hong Kong-listed and five South Korean-listed companies.

## 2. Supported assets

### Hong Kong

| Ticker | Company |
|---|---|
| `0700.HK` | Tencent Holdings |
| `9988.HK` | Alibaba Group |
| `3690.HK` | Meituan |
| `1810.HK` | Xiaomi Corporation |
| `0005.HK` | HSBC Holdings |

### South Korea

| Ticker | Company |
|---|---|
| `005930.KS` | Samsung Electronics |
| `000660.KS` | SK Hynix |
| `005380.KS` | Hyundai Motor |
| `066570.KS` | LG Electronics |
| `000270.KS` | Kia Corporation |

## 3. Data sources

The prototype uses the following sources:

- **Market prices:** Yahoo Finance, retrieved using `yfinance`.
- **South Korean social data:** Naver Finance discussions collected through an Apify actor.
- **Hong Kong social data:** A LIHKG discussion thread collected through an Apify actor.
- **Financial news:** Exa search results.

Social and news collection is limited by the availability of collected records and API usage. The existing local analysis does not require additional paid data collection.

## 4. Technology stack

- Python 3.13
- Pandas and NumPy
- scikit-learn
- XGBoost
- yfinance
- VADER Sentiment
- Streamlit
- Plotly
- Apify
- Exa

## 5. Project structure

```text
hengseng-sentiment-agent/
|
|-- config/
|   `-- assets.py
|
|-- data/
|   |-- raw/
|   `-- processed/
|
|-- reports/
|   `-- FINAL_ASSESSMENT_REPORT.md
|
|-- src/
|   |-- ingestion/
|   `-- analysis/
|
|-- tests/
|
|-- .env.example
|-- .gitignore
|-- requirements.txt
`-- README.md
```

- `config/`: Asset and exchange configuration.
- `data/raw/`: Original collected data.
- `data/processed/`: Cleaned datasets and analysis outputs.
- `src/ingestion/`: Data loading, normalization, and preparation.
- `src/analysis/`: Sentiment analysis, feature preparation, alignment, and model evaluation.
- `tests/`: Validation, inspection, and reporting scripts.
- `reports/`: Assessment findings and limitations.

## 6. Setup

### Requirements

- Python 3.13 or a compatible Python version.
- Git.
- A virtual environment.

### Installation

Clone the repository:

```bash
git clone https://github.com/muhammadadnanmomin/hengseng-sentiment-agent.git
cd hengseng-sentiment-agent
```

Create and activate a virtual environment on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

### Environment variables

Create a local `.env` file if you need to run data-source integrations. Use `.env.example` as a reference.

**Never commit API keys, access tokens, or other credentials to GitHub.**

### Dataset availability

The raw and processed datasets used for the reported experiments are excluded from version control through `.gitignore`.

Consequently, cloning this repository does not automatically download the historical social-media and news datasets used in the assessment. Reproducing the reported results requires the corresponding input datasets.

Market-price data can be retrieved separately using the Yahoo Finance ingestion module.

## 7. Analysis workflow

The project is organized into these stages:

1. Load and validate market-price data.
2. Normalize and deduplicate collected social-media records.
3. Normalize financial news records.
4. Calculate sentiment scores and labels.
5. Aggregate sentiment by asset and date.
6. Align sentiment observations with subsequent trading sessions.
7. Prepare next-day return targets and price features.
8. Train and evaluate baseline prediction models.
9. Generate data-coverage and sentiment-analysis reports.

### Useful commands

Run the asset configuration validation:

```powershell
python -m tests.test_assets
```

Refresh market-price data:

```powershell
python -m src.ingestion.load_prices
```

Prepare the collected Naver social dataset:

```powershell
python -m src.ingestion.prepare_naver_social
```

Prepare the collected LIHKG social dataset:

```powershell
python -m src.ingestion.prepare_lihkg_social
```

Prepare the next-day training dataset:

```powershell
python -m src.analysis.prepare_training_data
```

Train and evaluate the price-only baseline models:

```powershell
python -m src.analysis.train_baseline
```

Generate the assessment data-coverage report:

```powershell
python -m tests.assessment_coverage_report
```

**Note:** These commands require their respective input files. Social and news processing commands depend on the collected raw datasets being available locally. Data-source collection may also require credentials and external network access.

## 8. Current data coverage

The latest local assessment run contains:

| Dataset | Records |
|---|---:|
| Market-price observations | 4,895 |
| Naver Finance social posts | 1,005 unique posts |
| LIHKG thread records | 8 |
| Exa news articles | 3 |

Market prices cover ten assets across approximately two years of daily observations.

The social and news datasets are much smaller and less evenly distributed than the price dataset.

## 9. Baseline model evaluation

The initial next-day return experiment used a chronological training and testing split.

The following figures represent averages across the ten assets:

| Model | Average MAE | Average RMSE | Directional accuracy |
|---|---:|---:|---:|
| Zero-return baseline | 0.0257 | 0.0350 | 54.66% |
| Random Forest | 0.0267 | 0.0357 | 45.43% |
| HistGradientBoosting | 0.0272 | 0.0364 | 48.45% |

The simple zero-return baseline performed better than both trained models on these evaluation results.

This is an important finding: the current trained models do not demonstrate an improvement over the baseline.

**These models use price-derived features, not validated sentiment features.** The available sentiment observations are insufficient for a reliable out-of-sample sentiment prediction experiment.

## 10. Important limitations

- Only one social-media source was collected for each exchange.
- The LIHKG dataset contains only one discussion thread.
- Naver Finance records are unevenly distributed across the five South Korean stocks.
- The available Exa news sample covers only Tencent.
- Author follower counts and some engagement fields are unavailable.
- Some sentiment labels rely on keyword-based heuristics and have not been validated against a manually labelled real-world dataset.
- Only a very small number of daily sentiment observations could be aligned with subsequent price targets.
- The current results should not be interpreted as investment recommendations or evidence of a profitable trading strategy.

## 11. Further development

Potential next steps include:

- Collecting more representative social-media data from additional sources.
- Expanding financial-news coverage across all ten assets.
- Improving Korean and Traditional Chinese sentiment classification.
- Validating sentiment labels against manually annotated samples.
- Building a sufficiently large, time-aligned sentiment dataset.
- Comparing price-only and sentiment-enhanced models using the same chronological test period.
- Adding exchange-level dashboards and asset-level summaries.

## 12. Assessment report

See [`reports/FINAL_ASSESSMENT_REPORT.md`](reports/FINAL_ASSESSMENT_REPORT.md) for the detailed data-coverage analysis, sentiment results, model evaluation, and project limitations.

---

**Disclaimer:** This project is for educational and research purposes only. It does not provide financial advice or guaranteed stock-price predictions.

## Latest Next-Trading-Session Forecast

The project now generates an experimental next-session forecast for all
10 configured assets using the latest available market data (**2026-12-03**).

- Historical training records: **4,756**
- Forecast coverage: **10 assets (5 HKEX, 5 KRX)**
- Random Forest / Gradient Boosting direction agreement: **6/10**
- Output: `data/processed/next_day_forecast.csv`

The forecast file passed structural checks: 10 unique tickers, no missing
required values, and consistent predicted-price calculations.

**Important:** These are price-only experimental forecasts, not validated
trading signals. Sentiment features are not used in these forecasts.
Actual next-session outcomes are required to evaluate forecast accuracy.
