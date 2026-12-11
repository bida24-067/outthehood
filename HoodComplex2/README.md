# HoodComplex2 — US30 (Dow Jones) Predictive Trading Model

A production-ready research framework for predictive trading on US30 (Wall Street 30 / OTC_DJI) on the Deriv platform. Includes real-time inference, risk-managed backtesting, paper trading, model drift detection, a FastAPI trade suggestion API, Docker deployment, CI/CD, and an interactive Streamlit dashboard.

---

## ⚠️ Important Disclaimer

**This is a research prototype, not a production trading system.**

- **90% accuracy is not achievable** in live financial markets. Realistic directional accuracy is ~52–60%.
- The current model baseline shows **~55% accuracy with negative expectancy** (-0.21 R per trade).
- **Do not trade real capital** without thorough testing, positive expectancy validation, and your own due diligence.
- Trade at your own risk. The authors are not responsible for any financial losses.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [What We Built](#what-we-built)
3. [Architecture](#architecture)
4. [Model Statistics](#model-statistics)
5. [Getting Started](#getting-started)
6. [Configuration](#configuration)
7. [API Endpoints](#api-endpoints)
8. [Dashboard](#dashboard)
9. [Risk Management](#risk-management)
10. [Testing & CI/CD](#testing--cicd)
11. [Deployment](#deployment)
12. [Version 2 Improvement Roadmap](#version-2-improvement-roadmap)
13. [Team Handover Notes](#team-handover-notes)

---

## Project Overview

**HoodComplex2** is a predictive trading system for US30 (Dow Jones Industrial Average) on the Deriv trading platform. The goal was to build a machine learning model that forecasts buy/sell/hold actions using real-time market data, with an interactive interface for trade suggestions, risk management, and performance monitoring.

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **US30 (Dow Jones)** | Real financial index with trend component, unlike Deriv's synthetic volatility indices which are RNG-generated and mean-reverting |
| **LightGBM** | Gradient-boosted trees outperform deep learning on tabular tick data with limited samples |
| **Walk-forward validation** | Prevents look-ahead bias in time-series data |
| **Purged k-fold cross-validation** | Prevents label leakage from overlapping windows |
| **ATR-based stops + R-multiple take profits** | Volatility-adaptive risk management |
| **Fixed fractional position sizing** | 1% of equity per trade, standard in professional trading |

---

## What We Built

### Core Components

| Component | Description | Status |
|-----------|-------------|--------|
| **Data Pipeline** | Deriv WebSocket client for historical + real-time tick data; Yahoo Finance fallback | ✅ Complete |
| **Feature Engineering** | 57 features: returns, volatility, RSI, MACD, Bollinger Bands, ATR, EMA/SMA, trend/momentum, lags, session features | ✅ Complete |
| **Model Training** | LightGBM/XGBoost with walk-forward validation, hyperparameter tuning, feature selection | ✅ Complete |
| **Backtesting** | Transaction-cost-aware with ATR stops, R-multiple take profits, expectancy/Sharpe/MDD metrics | ✅ Complete |
| **Real-time Inference** | WebSocket tick stream → features → model → signal with SL/TP and confidence levels | ✅ Complete |
| **Paper Trading Engine** | Simulated trading with equity tracking, position management, performance reporting | ✅ Complete |
| **Risk Management** | Circuit breakers, daily loss limits, cooldowns, position limits, consecutive-loss halts | ✅ Complete |
| **Trade Suggestion API** | FastAPI REST endpoints for predictions, SL/TP, risk state, model reload | ✅ Complete |
| **Interactive Dashboard** | Streamlit UI with 7 pages: dashboard, signal, model, risk, backtest, drift, data | ✅ Complete |
| **Model Drift Detection** | KS statistical tests for feature drift, performance degradation monitoring | ✅ Complete |
| **Configuration** | Pydantic settings with environment variables, no hardcoded secrets | ✅ Complete |
| **Testing** | 14 unit tests (data pipeline, features, risk manager) | ✅ Complete |
| **CI/CD** | GitHub Actions with multi-Python testing and model validation | ✅ Complete |
| **Deployment** | Dockerfile, docker-compose.yml, .env.example | ✅ Complete |
| **Documentation** | This README with quick start, config reference, risk management, deployment guide | ✅ Complete |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      HoodComplex2 Stack                         │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │  Streamlit  │  │  FastAPI    │  │  Deriv WebSocket API    │  │
│  │  Dashboard  │  │  (Port 8000)│  │  (Public + Authenticated)│  │
│  └──────┬──────┘  └──────┬──────┘  └───────────┬─────────────┘  │
│         │                │                     │                 │
│         ▼                ▼                     ▼                 │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │                    Application Layer                         │  │
│  │  • Trade Suggestion Service  • Risk Manager  • Paper Trading │  │
│  │  • Feature Engineer  • Model Trainer  • Drift Detector      │  │
│  └─────────────────────────────────────────────────────────────┘  │
│         │                │                     │                 │
│         ▼                ▼                     ▼                 │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │                    Data Layer                                │  │
│  │  • Historical Ticks (Parquet)  • Monitoring Logs  • Drift   │  │
│  │    (Deriv / Yahoo Finance)    (JSONL)          Reports      │  │
│  └─────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### Directory Structure

```
HoodComplex2/
├── config/                    # Pydantic-based configuration
├── data/
│   ├── raw/                   # Historical tick data (Parquet)
│   ├── monitoring/            # Performance monitoring logs (JSONL)
│   └── drift/                 # Model drift detection reports (JSONL)
├── models/                    # Trained model artifacts (.joblib)
├── src/
│   ├── api/                   # FastAPI trade suggestion API
│   ├── dashboard/             # Streamlit interactive dashboard
│   ├── data_pipeline/         # Deriv WebSocket client, ingestion
│   ├── features/              # Feature engineering (57 features)
│   ├── inference/             # Real-time inference service
│   ├── models/                # LightGBM/XGBoost training & tuning
│   ├── monitoring/            # Performance monitoring & drift detection
│   └── risk/                  # Backtesting, risk manager, paper trading
├── tests/                     # Unit tests (pytest)
├── Dockerfile                 # Container definition
├── docker-compose.yml         # Multi-service deployment
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
└── README.md                  # This file
```

---

## Model Statistics

### Training Data

| Source | Rows | Date Range | Granularity |
|--------|------|------------|-------------|
| Deriv OTC_DJI | ~1,000 | Same-day ticks | 1-minute |
| Yahoo Finance ^DJI | 6,840 | 60 days | 1-minute |

### Model Performance (Baseline)

| Metric | Deriv Data | Yahoo Finance Data |
|--------|------------|-------------------|
| Directional Accuracy | 55.44% | 51.05% |
| AUC-ROC | 0.553 | 0.515 |
| Features Used | 15 (selected from 57) | 15 (selected from 57) |
| Model Type | LightGBM | LightGBM |
| Validation | Walk-forward (5 splits) | Walk-forward (5 splits) |

### Top Features (Deriv Model)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | bb_width | 777 |
| 2 | vol_20 | 638 |
| 3 | close_lag_2 | 618 |
| 4 | macd_hist | 606 |
| 5 | atr_14 | 558 |
| 6 | rsi_14 | 551 |
| 7 | ema_dist_10 | 532 |
| 8 | ret_10 | 527 |
| 9 | sma_dist_20 | 501 |
| 10 | sma_dist_10 | 474 |

### Reality Check

- **90% accuracy is not achievable** on US30 or any liquid financial index
- Realistic directional accuracy: **52–60%**
- Current baseline expectancy: **negative** (-0.21 R per trade)
- Profitability requires: positive expectancy through risk management, not raw accuracy

---

## Getting Started

### Prerequisites

- Python 3.11+
- Deriv account (for live trading)
- Deriv App ID and API Token (from [developers.deriv.com](https://developers.deriv.com))

### 1. Clone and Install

```bash
cd HoodComplex2
pip install -r requirements.txt
pip install pydantic-settings fastapi uvicorn streamlit plotly streamlit-autorefresh
```

### 2. Configure Environment

Create a `.env` file based on `.env.example`:

```bash
cp .env.example .env
```

Edit `.env` with your values:

```bash
# Deriv API (REQUIRED for trading)
DERIV_APP_ID=your_app_id
DERIV_API_TOKEN=your_api_token
DERIV_USE_DEMO=true

# Model
MODEL_MIN_PROBABILITY=0.55

# Risk
RISK_RISK_PER_TRADE=0.01
RISK_MAX_DAILY_LOSS=0.05
RISK_CIRCUIT_BREAKER_LOSSES=5
```

### 3. Ingest Historical Data

```bash
# From Deriv (public API, ~2,000 ticks max)
python -c "
from src.data_pipeline.ingest import ingest_historical
import asyncio
asyncio.run(ingest_historical('OTC_DJI', count=5000))
"

# From Yahoo Finance (60 days, ~6,840 rows)
python -c "
from src.data_pipeline.yfinance_fetch import fetch_yfinance_1min
fetch_yfinance_1min(days=60)
"
```

### 4. Train the Model

```bash
python -c "
from src.data_pipeline.ingest import load_historical
from src.features.feature_engineer import FeatureEngineer
from src.models.model_improvement import ModelImprover

df = load_historical('OTC_DJI')
fe = FeatureEngineer()
feat_df = fe.build_features(df)
feature_cols = fe.get_feature_columns(feat_df)

improver = ModelImprover(n_splits=5)
trainer = improver.train_improved_model(feat_df, feature_cols, tune=True, feature_select=True, n_features=15)
trainer.save()
"
```

### 5. Start the API Server

```bash
python -m uvicorn src.api.trade_suggestion:app --host 0.0.0.0 --port 8000
```

### 6. Start the Dashboard

```bash
streamlit run src/dashboard/interactive_dashboard.py
```

The dashboard will be available at http://localhost:8501

### 7. Run Paper Trading (Recommended Before Live)

```bash
python -c "
from src.risk.live_paper_trading import run_live_paper_trading
import asyncio
asyncio.run(run_live_paper_trading(
    model_path='models/lightgbm_model.joblib',
    symbol='OTC_DJI',
    duration_seconds=300,  # Run for 5 minutes
))
"
```

---

## Configuration

All configuration is environment-variable driven via Pydantic settings:

| Variable | Default | Description |
|----------|---------|-------------|
| `DERIV_APP_ID` | (required) | Deriv application ID |
| `DERIV_API_TOKEN` | (required) | Deriv API token |
| `DERIV_USE_DEMO` | `true` | Use demo account |
| `MODEL_MODEL_TYPE` | `lightgbm` | Model type (lightgbm/xgboost) |
| `MODEL_MIN_PROBABILITY` | `0.55` | Min probability to trade |
| `MODEL_RETRAIN_INTERVAL_HOURS` | `24` | Hours between retraining |
| `RISK_RISK_PER_TRADE` | `0.01` | Risk per trade (1% of equity) |
| `RISK_INITIAL_EQUITY` | `10000.0` | Starting equity |
| `RISK_ATR_MULTIPLIER_SL` | `1.5` | Stop loss = 1.5 × ATR |
| `RISK_RR_RATIO` | `2.0` | Take profit = 2 × risk |
| `RISK_MAX_DAILY_LOSS` | `0.05` | Max daily loss (5%) |
| `RISK_MAX_CONCURRENT_POSITIONS` | `1` | Max open positions |
| `RISK_COOLDOWN_SECONDS` | `60` | Min seconds between trades |
| `RISK_CIRCUIT_BREAKER_LOSSES` | `5` | Halt after N consecutive losses |
| `HOODCOMPLEX_ENVIRONMENT` | `development` | development/staging/production |
| `HOODCOMPLEX_LOG_LEVEL` | `INFO` | Logging level |

---

## API Endpoints

Base URL: `http://localhost:8000`

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info and available endpoints |
| `/suggestion` | GET | Get current trade suggestion (BUY/SELL/HOLD with SL/TP) |
| `/status` | GET | Model status (loaded, type, features, accuracy, AUC) |
| `/risk` | GET | Current risk state (OK/warning/halted, daily metrics) |
| `/reload` | POST | Reload model from disk |

### Example Response: `/suggestion`

```json
{
  "symbol": "OTC_DJI",
  "timestamp": "2026-12-11T09:00:00+00:00",
  "signal": 1,
  "signal_text": "BUY",
  "probability": 0.62,
  "confidence": "medium",
  "price": 49000.0,
  "stop_loss": 48927.0,
  "take_profit": 49073.0,
  "atr": 4.88,
  "risk_per_trade": 0.01,
  "recommended_size": 2.05,
  "expected_r": 2.0
}
```

---

## Dashboard

The Streamlit dashboard runs on port 8501 and includes 7 pages:

| Page | Description |
|------|-------------|
| **Dashboard** | Overview with API status, current signal, model status, risk state |
| **Trading Signal** | Real-time signal with auto-refresh option |
| **Model Status** | Model health, accuracy, AUC, feature count, reload |
| **Risk Management** | Circuit breaker state, daily PnL, win rate, consecutive losses |
| **Backtesting** | Configurable backtest with equity curve and trade history |
| **Drift Detection** | Feature drift and performance degradation monitoring |
| **Data Management** | View data files and run ingestion commands |

---

## Risk Management

The system includes multiple layers of risk protection:

1. **ATR-based stop losses**: Stop loss = 1.5 × ATR (volatility-adaptive)
2. **R-multiple take profits**: Take profit = 2 × risk (2:1 reward:risk)
3. **Fixed fractional position sizing**: 1% of equity per trade
4. **Daily loss limit**: Circuit breaker at 5% daily loss
5. **Consecutive loss circuit breaker**: Halt after 5 consecutive losses
6. **Cooldown period**: 60 seconds minimum between trades
7. **Max concurrent positions**: 1 position at a time

---

## Testing & CI/CD

### Unit Tests

```bash
pip install pytest pytest-asyncio
python -m pytest tests/ -v
```

14 tests covering:
- Data pipeline (tick dataclass, config, ingestion)
- Feature engineering (feature columns, target binary, RSI range, no NaN)
- Risk manager (can trade, low confidence, circuit breaker, daily loss limit, cooldown, reset)

### CI/CD

GitHub Actions workflow (`.github/workflows/ci.yml`) runs on every push/PR:
- Tests on Python 3.11, 3.12, 3.13
- Linting with ruff
- Model validation (accuracy > 50%, AUC > 50%)

---

## Deployment

### Docker

```bash
# Build
docker build -t hoodcomplex2 .

# Run
docker run -p 8000:8000 \
  -e DERIV_APP_ID=your_app_id \
  -e DERIV_API_TOKEN=your_token \
  -e DERIV_USE_DEMO=true \
  hoodcomplex2
```

### Docker Compose

```bash
docker-compose up -d
```

### Production Checklist

- [ ] Set `HOODCOMPLEX_ENVIRONMENT=production`
- [ ] Use real Deriv API token (not demo)
- [ ] Run paper trading for 2–4 weeks to validate
- [ ] Review performance metrics and risk alerts
- [ ] Ensure positive expectancy before live trading
- [ ] Set up monitoring and alerting
- [ ] Configure proper secrets management (not .env in production)

---

## Version 2 Improvement Roadmap

### Priority 1: Model Expectancy (Critical)

The current model has negative expectancy. Before any live trading:

1. **More historical data**: Deriv public API caps at ~2,000 ticks. Upgrade to a paid Deriv API plan for 50k+ ticks.
2. **Regime detection**: Separate models for trending vs. ranging markets (US30 has distinct regimes).
3. **Ensemble methods**: Combine LightGBM + XGBoost + CatBoost for more robust predictions.
4. **Feature engineering**: Add economic calendar events (Fed decisions, NFP, CPI), volume profile, order flow.
5. **Different time horizons**: Test 5-minute, 15-minute, hourly predictions instead of 1-minute.

### Priority 2: Production Hardening

1. **Secrets management**: Use AWS Secrets Manager or HashiCorp Vault instead of .env files.
2. **Database**: Replace JSONL logs with PostgreSQL for trade history and monitoring.
3. **Authentication**: Add API key authentication to the FastAPI endpoints.
4. **Rate limiting**: Implement Redis-based rate limiting on API endpoints.
5. **Health checks**: Add Kubernetes liveness/readiness probes.

### Priority 3: Advanced Features

1. **Options pricing integration**: Use Deriv's contract pricing for optimal strike selection.
2. **Portfolio management**: Multi-symbol support (US30, US500, NAS100, forex pairs).
3. **Backtesting engine**: Vectorized backtesting with walk-forward optimization.
4. **Real-time alerts**: Email/Slack/Discord notifications for signals and risk events.
5. **Model explainability**: SHAP values for feature importance interpretation.

### Priority 4: Live Trading (Only After Positive Expectancy)

1. **Paper trading validation**: 2–4 weeks of profitable paper trading.
2. **Small live capital**: Start with minimal position sizes.
3. **Gradual scaling**: Increase position size only after sustained profitability.
4. **Daily review**: Manual review of all trades and model performance.

---

## Team Handover Notes

### For Developers

- All configuration is environment-variable driven (Pydantic settings)
- No hardcoded secrets — use `.env` or secret manager in production
- Model artifacts are saved as `.joblib` files in `models/`
- Data is stored as Parquet files in `data/raw/`
- Monitoring logs are JSONL in `data/monitoring/`
- Drift reports are JSONL in `data/drift/`

### For Traders

- The model generates BUY/SELL/HOLD signals with probability and confidence
- Stop-loss and take-profit levels are calculated using ATR (volatility-adaptive)
- Position sizing is risk-based (1% of equity per trade)
- Circuit breakers halt trading on daily loss limits or consecutive losses
- **Always review signals before executing** — the model is a decision support tool, not an autotrader

### For DevOps

- Dockerfile and docker-compose.yml provided for containerized deployment
- GitHub Actions CI/CD runs tests on every push/PR
- API runs on port 8000, dashboard on port 8501
- Health check endpoint: `GET /` on the API
- Model reload endpoint: `POST /reload` on the API

### Known Limitations

1. **Model expectancy is negative** — not profitable on baseline
2. **Deriv public API data cap** — ~2,000 ticks max per request
3. **No live trading yet** — requires Deriv App ID and API Token
4. **Single symbol** — US30 only (OTC_DJI)
5. **No options pricing integration** — Deriv contract pricing not yet integrated

---

## License

MIT
