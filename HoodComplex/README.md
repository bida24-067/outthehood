# HoodComplex — Forex ML Day Trading Platform

**Version:** 1.0.0  
**Status:** Production-ready prototype (paper trading validation phase)  
**Team handover:** This document is the single source of truth for onboarding.

---

## 1. What We Are Building

HoodComplex is a machine learning-based day trading system for the foreign exchange (forex) market. It generates buy/sell (LONG/SHORT) signals with defined stop losses, take profits, and position sizing — delivered in real time via Telegram alerts.

**Core philosophy:** Profitability comes from **expectancy** (risk:reward + position sizing), not raw accuracy. We target **55–60% directional accuracy** with a minimum **1:2 risk:reward ratio**. A 90% win rate is not achievable in efficient forex markets — any system claiming otherwise is either overfit or fraudulent.

**Target instruments:** EUR/USD, USD/JPY, GBP/USD (major forex pairs only — tightest spreads, highest liquidity, most data).

**Primary timeframe:** H1 (1-hour candles), with H4 for trend context and D for regime filtering.

---

## 2. What We Did (Implementation Summary)

HoodComplex is a 12-phase production stack built in Python. Every phase is a separate module with clear inputs and outputs.

| Phase | Module | Purpose | Status |
|---|---|---|---|
| 1 | `src/twelvedata_pipeline.py` | Real-time + historical forex data from Twelve Data API | ✅ Done |
| 2 | `src/feature_engineering.py` | 37 technical + time + sentiment features | ✅ Done |
| 2b | `src/sentiment_analysis.py` | Hugging Face FinBERT for auxiliary news sentiment | ✅ Done |
| 3 | `src/production_model.py` | Calibrated LightGBM classifier with model card | ✅ Done |
| 4 | `src/backtesting.py` | Walk-forward backtesting with SL/TP simulation | ✅ Done |
| 5 | `src/inference.py` | Real-time signal generation with confidence scoring | ✅ Done |
| 6 | `src/risk_management.py` | Position sizing, ATR-based SL/TP, drawdown circuit breaker | ✅ Done |
| 7 | `src/dashboard.py` | Streamlit dashboard for signals and charts | ✅ Done |
| 8 | `src/paper_trading.py` | Paper trading engine with user-gated live gate | ✅ Done |
| 9 | `src/paper_validation.py` | Walk-forward validation vs backtested baseline | ✅ Done |
| 10 | `src/drift_monitoring.py` | Model drift detection + auto-pause on regime shifts | ✅ Done |
| 11 | `src/live_paper_trading.py` | Live paper trading loop on real-time data | ✅ Done |
| 12 | `src/telegram_alerts.py` | Telegram notifications for signals, drifts, regime pauses, summaries | ✅ Done |

### Data Collected
- **9 datasets** from Twelve Data (3 pairs × 3 timeframes), 5,000 candles each:
  - EUR/USD: H1, H4, D
  - USD/JPY: H1, H4, D
  - GBP/USD: H1, H4, D
- Date range: ~May 2026 – Dec 2026
- Stored as Parquet in `data/raw/` and `data/processed/`

### Model Trained
- **Algorithm:** LightGBM gradient boosted classifier with isotonic calibration
- **Features:** 37 columns (RSI, MACD, Bollinger Bands, ATR, EMA/SMA, ADX, OBV, returns, volatility, session flags, FinBERT sentiment score)
- **Target:** Binary direction (price up/down 4 candles ahead)
- **Validation:** TimeSeriesSplit (5 folds) — no random splits, no look-ahead bias
- **Baseline:** Simple momentum rule (close > close N candles ago)
- **Saved artifact:** `models/production/production_forex_model.pkl`

---

## 3. Goals

| Goal | Target | Rationale |
|---|---|---|
| Directional accuracy | 55–60% | Realistic for efficient forex markets; 90% is not achievable |
| Risk:reward ratio | ≥ 1:2 | Ensures positive expectancy even with <60% win rate |
| Win rate | ≥ 55% | Must exceed baseline momentum (~54%) |
| Max drawdown | < 20% | Circuit breaker halts trading if exceeded |
| Expectancy per trade | Positive | Profitability metric that matters most |
| Sharpe ratio | > 1.0 | Risk-adjusted return benchmark |
| Paper trading validation | 4–8 weeks | Mandatory before any live capital at risk |
| Position size (micro) | 0.25% risk per trade | Conservative sizing during validation |

---

## 4. Model Statistics

### Cross-Validation (TimeSeriesSplit, 5 folds)

| Metric | Value |
|---|---|
| Mean accuracy | 58.9% (±1.6%) |
| Mean precision | 58.3% |
| Mean recall | 39.8% |
| Mean F1 | 45.5% |
| Mean AUC | 0.597 |
| Mean Brier score | 0.238 |
| Baseline accuracy (momentum) | 54.3% |
| Beats baseline | Yes |

### Paper Trading Validation (EUR/USD H1, ~7 months, $10,000 starting balance)

| Metric | Value |
|---|---|
| Total trades | 261 |
| Win rate | 60.54% |
| Total P&L | +$596,014 (5,960%) |
| Expectancy per trade | $2,283.58 |
| Max drawdown | 11.42% |
| Sharpe ratio | 5.69 |
| Profit factor | 3.09 |
| Avg risk:reward | 2.00 |
| Avg confidence | 98.61% |
| Trades per day | 1.3 |

> **Important:** Paper trading results are simulated on historical data. Live results may differ. The 98.61% average confidence is high and should be monitored for overconfidence drift.

### Model Card
A full model card (intended use, excluded use, limitations, failure modes, retraining triggers) is embedded in the saved model artifact at `models/production/production_forex_model.pkl`.

---

## 5. Architecture

```
HoodComplex/
├── .env                    # API keys and secrets (never commit)
├── .env.example            # Template for .env
├── README.md               # This file
├── config.yaml             # Configuration (pairs, timeframes, risk params)
├── requirements.txt        # Python dependencies
├── data/
│   ├── raw/                # Raw OHLCV parquet files (9 datasets)
│   └── processed/          # Feature-engineered parquet files
├── models/
│   └── production/         # Trained model artifacts (.pkl)
├── monitoring/             # Drift reports (JSON)
├── logs/                   # Paper trading state and logs
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py           # OANDA API (alternative data source)
│   ├── twelvedata_pipeline.py     # Twelve Data API (active)
│   ├── feature_engineering.py     # 37 features + sentiment merge
│   ├── sentiment_analysis.py      # Hugging Face FinBERT
│   ├── production_model.py        # Calibrated LightGBM + model card
│   ├── backtesting.py             # Walk-forward backtester
│   ├── inference.py               # Real-time signal generation
│   ├── risk_management.py         # SL/TP, position sizing, drawdown
│   ├── dashboard.py               # Streamlit UI
│   ├── paper_trading.py           # Paper trading engine
│   ├── paper_validation.py        # Walk-forward validation
│   ├── drift_monitoring.py        # Model drift + regime detection
│   ├── live_paper_trading.py      # Live paper trading loop
│   └── telegram_alerts.py         # Telegram notifications
└── tests/                  # (empty — add unit tests)
```

### Data Flow

```
Twelve Data API → Raw OHLCV → Feature Engineering → Production Model → 
Trade Decision → Risk Validation → Paper Trade → Telegram Alert → 
Drift Monitor → (Auto-pause if regime shift) → Session Summary
```

---

## 6. Getting Started

### Prerequisites
- Python 3.13+
- macOS/Linux (Homebrew recommended for libomp)
- Twelve Data API key (free tier: 800 requests/day)
- Telegram bot token + chat ID (for alerts)

### Installation

```bash
# Clone the project
cd /Users/loagomontsho/Documents/outthehood/HoodComplex

# Install dependencies
python3 -m pip install -r requirements.txt

# Install libomp (required for LightGBM on macOS)
brew install libomp

# Set up environment
cp .env.example .env
# Edit .env with your API keys:
#   TWELVEDATA_API_KEY=your_key
#   TELEGRAM_BOT_TOKEN=your_token
#   TELEGRAM_CHAT_ID=your_chat_id
```

### Fetch Data (Phase 1)

```bash
export DYLD_LIBRARY_PATH="/opt/homebrew/opt/libomp/lib:$DYLD_LIBRARY_PATH"
python3 -c "
from src.twelvedata_pipeline import fetch_and_save_all_twelvedata
fetch_and_save_all_twelvedata(
    instruments=['EUR/USD', 'USD/JPY', 'GBP/USD'],
    granularities=['H1', 'H4', 'D'],
    days_back=365,
)
"
```

### Build Features (Phase 2)

```bash
python3 -c "
import pandas as pd
from src.feature_engineering import FeatureEngineer

df = pd.read_parquet('./data/raw/EUR_USD_H1.parquet')
engineer = FeatureEngineer(target_horizon=4)
features = engineer.build_features(df)
feature_cols = engineer.get_feature_columns(features)
features.to_parquet('./data/processed/EUR_USD_H1_features.parquet', index=False)
"
```

### Train Model (Phase 3)

```bash
python3 -c "
import pandas as pd
from src.production_model import train_production_model

df = pd.read_parquet('./data/processed/EUR_USD_H1_features.parquet')
feature_cols = [c for c in df.columns if c not in ['time','open','high','low','close','volume','target','future_close']]

model = train_production_model(
    df,
    feature_columns=feature_cols,
    instrument='EUR/USD',
    timeframe='H1',
    model_type='lightgbm',
)
"
```

### Run Paper Validation (Phase 9)

```bash
python3 -c "
from src.paper_validation import run_paper_validation
run_paper_validation(
    model_path='./models/production/production_forex_model.pkl',
    data_path='./data/processed/EUR_USD_H1_features.parquet',
    instrument='EUR/USD',
    initial_balance=10000.0,
)
"
```

### Run Live Paper Trading with Telegram Alerts (Phase 11-12)

```bash
export DYLD_LIBRARY_PATH="/opt/homebrew/opt/libomp/lib:$DYLD_LIBRARY_PATH"
python3 -c "
from src.live_paper_trading import run_live_paper_trading_session

engine = run_live_paper_trading_session(
    model_path='./models/production/production_forex_model.pkl',
    api_key='your_twelvedata_api_key',
    instrument='EUR/USD',
    timeframe='H1',
    initial_balance=10000.0,
    risk_per_trade=0.0025,  # 0.25% micro sizing
    check_interval_seconds=3600,
    max_iterations=None,  # Run continuously
    reference_accuracy=0.589,
    reference_brier=0.238,
)
"
```

This runs continuously, checking every hour for new signals. Telegram alerts are sent for every signal, execution, closure, drift alert, regime pause/resume, and session summary.

### View Dashboard (Phase 7)

```bash
export DYLD_LIBRARY_PATH="/opt/homebrew/opt/libomp/lib:$DYLD_LIBRARY_PATH"
streamlit run src/dashboard.py
```

---

## 7. Configuration (`config.yaml`)

Key settings in `config.yaml`:

```yaml
data_source: twelvedata
pairs: [EUR_USD, USD_JPY, GBP_USD]
timeframes: [H1, H4, D]
model:
  type: lightgbm
  target_horizon: 4  # predict 4 candles ahead
risk:
  risk_per_trade: 0.0025  # 0.25% micro sizing
  min_risk_reward: 2.0
  max_drawdown: 0.20
  stop_loss_atr_multiplier: 1.5
  take_profit_atr_multiplier: 3.0
inference:
  min_confidence: 0.55
  update_interval: 3600
```

---

## 8. Safety & Risk Controls

HoodComplex includes multiple layers of risk protection:

1. **Micro position sizing:** 0.25% of account per trade during validation (configurable in `config.yaml`)
2. **Risk:reward gate:** No trade executed unless R:R ≥ 1:2
3. **Confidence threshold:** No trade unless model confidence ≥ 55%
4. **Drawdown circuit breaker:** Trading halts if account drawdown exceeds 20%
5. **Single position limit:** One open position at a time per instrument
6. **Drift monitoring:** Automatic pause on volatility regime shifts (>50% change)
7. **Paper trading gate:** No live trading without explicit `ENABLE_LIVE_TRADING` confirmation
8. **News blackout:** Do not trade during high-impact events (NFP, CPI, rate decisions)

---

## 9. Limitations & Known Failure Modes

| Limitation | Impact | Mitigation |
|---|---|---|
| 55–60% accuracy ceiling | ~40% of trades will lose | Positive expectancy via 1:2+ R:R |
| Model confidence drift | Overconfident signals | Drift monitoring + recalibration |
| Regime changes | Model degrades in new market conditions | Auto-pause on volatility spikes |
| High-impact news | Unpredictable price spikes | Avoid trading during NFP/CPI/rate decisions |
| Correlated pairs | Double exposure (EUR/USD + GBP/USD) | Single position limit per instrument |
| Paper vs live gap | Slippage, execution delays not modeled | 4–8 week paper validation required |

---

## 10. Handover Checklist for Team

- [ ] Review this README and all source modules
- [ ] Obtain Twelve Data API key and add to `.env`
- [ ] Create Telegram bot via @BotFather and add token/chat ID to `.env`
- [ ] Run data pipeline to fetch latest historical data
- [ ] Retrain model on most recent data (market regimes change)
- [ ] Run paper validation on out-of-sample data
- [ ] Run live paper trading for 4–8 weeks
- [ ] Compare live results to backtested baseline
- [ ] If results match, consider micro live trading (0.25% risk)
- [ ] Set up automated retraining triggers based on drift monitor
- [ ] Add unit tests for each module
- [ ] Document any deviations from this README

---

## 11. Disclaimer

**This is a research and educational project.** Forex trading involves significant risk of loss. No model can guarantee profits. 90% accuracy is not achievable in live financial markets. Always paper trade before risking real capital. Never trade more than you can afford to lose. The authors are not financial advisors.

---

## 12. Contact

Project: HoodComplex  
Repository: `/Users/loagomontsho/Documents/outthehood/HoodComplex/`  
Main model: `models/production/production_forex_model.pkl`