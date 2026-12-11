"""Streamlit dashboard for HoodComplex2.

Displays live trading signals, stop-loss/take-profit levels, equity curve,
model performance metrics, and feature importance.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_pipeline.ingest import load_historical
from src.features.feature_engineer import FeatureEngineer
from src.models.model_trainer import ModelTrainer
from src.risk.backtest import Backtester, BacktestConfig

st.set_page_config(
    page_title="HoodComplex2 — US30 Trading Model",
    page_icon="📈",
    layout="wide",
)

MODEL_DIR = Path(__file__).resolve().parents[3] / "models"
DATA_DIR = Path(__file__).resolve().parents[3] / "data"


@st.cache_data(show_spinner=False)
def load_data(symbol: str = "OTC_DJI") -> pd.DataFrame:
    """Load historical data for the given symbol."""
    try:
        return load_historical(symbol)
    except FileNotFoundError:
        st.error(f"No historical data found for {symbol}. Run data ingestion first.")
        return pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained model."""
    model_path = MODEL_DIR / "lightgbm_model.joblib"
    if not model_path.exists():
        return None
    return ModelTrainer.load(model_path)


@st.cache_data(show_spinner=False)
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features from raw data."""
    fe = FeatureEngineer()
    return fe.build_features(df)


@st.cache_data(show_spinner=False)
def run_backtest(
    feat_df: pd.DataFrame,
    feature_columns: list[str],
    risk_per_trade: float = 0.01,
    atr_multiplier_sl: float = 1.5,
    rr_ratio: float = 2.0,
    spread_points: float = 2.0,
    min_probability: float = 0.55,
):
    """Run backtest and return results."""
    model = load_model()
    if model is None:
        return None, None

    X = feat_df[feature_columns]
    pred, proba = model.predict(X)
    signals = model.predict_signal(X)

    bt = Backtester(
        config=BacktestConfig(
            risk_per_trade=risk_per_trade,
            atr_multiplier_sl=atr_multiplier_sl,
            rr_ratio=rr_ratio,
            spread_points=spread_points,
            min_probability=min_probability,
        )
    )
    result = bt.run(
        feat_df,
        signals,
        proba,
        atr_column="atr_14",
        close_column="close",
        time_column="timestamp",
    )
    return model, result


def main() -> None:
    st.title("📈 HoodComplex2 — US30 (Dow Jones) Trading Model")
    st.markdown(
        "Predictive trading model for US30 (Wall Street 30 / OTC_DJI) on Deriv. "
        "**Disclaimer:** This is a research prototype. 90% accuracy is not achievable "
        "in live financial markets. Realistic directional accuracy is ~52–60%. "
        "Profitability depends on expectancy and risk management, not raw accuracy."
    )

    # Sidebar controls
    st.sidebar.header("Configuration")
    symbol = st.sidebar.selectbox("Symbol", ["OTC_DJI"], index=0)
    risk_per_trade = st.sidebar.slider("Risk per trade (%)", 0.5, 5.0, 1.0, 0.5) / 100
    atr_multiplier_sl = st.sidebar.slider("ATR multiplier (stop loss)", 0.5, 3.0, 1.5, 0.1)
    rr_ratio = st.sidebar.slider("Risk:Reward ratio", 1.0, 5.0, 2.0, 0.1)
    spread_points = st.sidebar.slider("Spread (points)", 0.0, 10.0, 2.0, 0.5)
    min_probability = st.sidebar.slider("Min probability to trade", 0.50, 0.90, 0.55, 0.05)

    # Load data
    df = load_data(symbol)
    if df.empty:
        st.stop()

    st.subheader("📊 Market Data")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total ticks", len(df))
    with col2:
        st.metric("Current price", f"{df['close'].iloc[-1]:,.2f}")
    with col3:
        st.metric("Day high", f"{df['close'].max():,.2f}")
    with col4:
        st.metric("Day low", f"{df['close'].min():,.2f}")

    # Price chart
    st.line_chart(df.set_index("timestamp")["close"], height=300)

    # Build features
    with st.spinner("Building features..."):
        feat_df = build_features(df)
    feature_cols = [c for c in feat_df.columns if c not in {
        "timestamp", "symbol", "target_return", "target_direction",
        "open", "high", "low", "close", "volume", "bid", "ask",
    }]

    # Load model and run backtest
    model, result = run_backtest(
        feat_df,
        feature_cols,
        risk_per_trade=risk_per_trade,
        atr_multiplier_sl=atr_multiplier_sl,
        rr_ratio=rr_ratio,
        spread_points=spread_points,
        min_probability=min_probability,
    )

    if model is None:
        st.warning("No trained model found. Train the model first (see src/models/model_trainer.py).")
        st.stop()

    # Model performance
    st.subheader("🤖 Model Performance")
    history = model.training_history[-1] if model.training_history else {}
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", f"{history.get('mean_accuracy', 0):.2%}")
    with col2:
        st.metric("AUC", f"{history.get('mean_auc', 0):.3f}")
    with col3:
        st.metric("F1 Score", f"{history.get('mean_f1', 0):.3f}")
    with col4:
        st.metric("Log Loss", f"{history.get('mean_log_loss', 0):.4f}")

    # Feature importance
    st.subheader("🔍 Feature Importance (Top 15)")
    imp = model.feature_importance()
    st.bar_chart(imp.head(15).set_index("feature"))

    # Backtest results
    if result:
        st.subheader("💰 Backtest Results")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total trades", result.total_trades)
            st.metric("Win rate", f"{result.win_rate:.2%}")
        with col2:
            st.metric("Total PnL", f"{result.total_pnl:.2f}")
            st.metric("Expectancy (R)", f"{result.expectancy_r:.4f}")
        with col3:
            st.metric("Profit factor", f"{result.profit_factor:.2f}")
            st.metric("Max drawdown", f"{result.max_drawdown_pct:.2%}")
        with col4:
            st.metric("Sharpe ratio", f"{result.sharpe_ratio:.2f}")
            st.metric("Sortino ratio", f"{result.sortino_ratio:.2f}")

        bt = Backtester()
        st.text(bt.summary(result))

        # Equity curve
        if result.equity_curve:
            st.subheader("📈 Equity Curve")
            equity_df = pd.DataFrame({
                "timestamp": result.equity_times,
                "equity": result.equity_curve,
            }).set_index("timestamp")
            st.line_chart(equity_df, height=300)

        # Recent trades
        st.subheader("📋 Recent Trades")
        if result.trades:
            trades_df = pd.DataFrame([
                {
                    "entry_time": t.entry_time,
                    "exit_time": t.exit_time,
                    "direction": "BUY" if t.direction == 1 else "SELL",
                    "entry_price": f"{t.entry_price:.2f}",
                    "exit_price": f"{t.exit_price:.2f}" if t.exit_price else "—",
                    "pnl": f"{t.pnl:.2f}",
                    "pnl_r": f"{t.pnl_r:.3f}",
                    "exit_reason": t.exit_reason,
                }
                for t in result.trades[-20:]
            ])
            st.dataframe(trades_df, use_container_width=True)
        else:
            st.info("No trades executed in backtest.")

    # Current signal
    st.subheader("🎯 Current Signal")
    X_latest = feat_df[feature_cols].iloc[[-1]]
    pred, proba = model.predict(X_latest)
    signal = model.predict_signal(X_latest)[0]
    signal_text = "BUY" if signal == 1 else "SELL" if signal == -1 else "HOLD"
    signal_color = "green" if signal == 1 else "red" if signal == -1 else "gray"

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"**Signal:** :{signal_color}[{signal_text}]")
    with col2:
        st.metric("Probability", f"{proba[0]:.2%}")
    with col3:
        st.metric("Confidence", "High" if abs(proba[0] - 0.5) > 0.15 else "Medium" if abs(proba[0] - 0.5) > 0.08 else "Low")

    st.markdown("---")
    st.markdown(
        "*HoodComplex2 — Research prototype. Not financial advice. "
        "Trade at your own risk.*"
    )


if __name__ == "__main__":
    main()
