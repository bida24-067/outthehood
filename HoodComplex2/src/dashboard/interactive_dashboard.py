"""Interactive dashboard for HoodComplex2.

A comprehensive Streamlit interface for working with the predictive trading model:
- Real-time trade suggestions from the FastAPI backend
- Interactive backtesting with configurable parameters
- Model performance monitoring and drift detection
- Risk management controls and circuit breaker status
- Paper trading simulation with live data
- Equity curve visualization and trade history
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

logger = logging.getLogger(__name__)

# API configuration
API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="HoodComplex2 — US30 Trading Model",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .signal-buy {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .signal-sell {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .signal-hold {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .alert-critical {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.75rem;
        border-radius: 0.5rem;
        border: 1px solid #f5c6cb;
    }
    .alert-warning {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.75rem;
        border-radius: 0.5rem;
        border: 1px solid #ffeeba;
    }
    .alert-ok {
        background-color: #d4edda;
        color: #155724;
        padding: 0.75rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(endpoint: str, timeout: int = 10) -> Optional[dict]:
    """Make a GET request to the API."""
    try:
        response = requests.get(f"{API_BASE_URL}{endpoint}", timeout=timeout)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception:
        return None


def api_post(endpoint: str, timeout: int = 10) -> Optional[dict]:
    """Make a POST request to the API."""
    try:
        response = requests.post(f"{API_BASE_URL}{endpoint}", timeout=timeout)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception:
        return None


def check_api_health() -> bool:
    """Check if the API server is running."""
    result = api_get("/", timeout=5)
    return result is not None


def render_header() -> None:
    """Render the dashboard header."""
    st.title("📈 HoodComplex2 — US30 (Dow Jones) Trading Model")
    st.markdown(
        """
        **Predictive trading model for US30 (Wall Street 30 / OTC_DJI) on Deriv.**

        ⚠️ **Disclaimer:** This is a research prototype. 90% accuracy is not achievable
        in live financial markets. Realistic directional accuracy is ~52–60%. Profitability
        depends on expectancy and risk management, not raw accuracy. Not financial advice.
        """
    )


def render_api_status() -> None:
    """Render API connection status."""
    col1, col2 = st.columns([3, 1])
    with col1:
        if check_api_health():
            st.success("✅ API Server Connected")
        else:
            st.error("❌ API Server Not Running")
            st.info(
                "Start the API server with: `python -m uvicorn src.api.trade_suggestion:app --host 0.0.0.0 --port 8000`"
            )
    with col2:
        if st.button("🔄 Refresh Status"):
            st.rerun()


def render_signal_card(signal_data: dict) -> None:
    """Render a trading signal card."""
    signal = signal_data.get("signal", 0)
    signal_text = signal_data.get("signal_text", "HOLD")
    probability = signal_data.get("probability", 0.5)
    confidence = signal_data.get("confidence", "low")
    price = signal_data.get("price", 0.0)
    stop_loss = signal_data.get("stop_loss")
    take_profit = signal_data.get("take_profit")
    atr = signal_data.get("atr")

    if signal == 1:
        card_class = "signal-buy"
        emoji = "🟢"
    elif signal == -1:
        card_class = "signal-sell"
        emoji = "🔴"
    else:
        card_class = "signal-hold"
        emoji = "⚪"

    st.markdown(
        f"""
        <div class="{card_class}">
            <h3>{emoji} {signal_text}</h3>
            <p><strong>Symbol:</strong> OTC_DJI</p>
            <p><strong>Price:</strong> {price:,.2f}</p>
            <p><strong>Probability:</strong> {probability:.1%}</p>
            <p><strong>Confidence:</strong> {confidence.upper()}</p>
            {f"<p><strong>Stop Loss:</strong> {stop_loss:,.2f}</p>" if stop_loss else ""}
            {f"<p><strong>Take Profit:</strong> {take_profit:,.2f}</p>" if take_profit else ""}
            {f"<p><strong>ATR:</strong> {atr:.2f}</p>" if atr else ""}
            <p><strong>Time:</strong> {signal_data.get('timestamp', 'N/A')}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_signal_section() -> None:
    """Render the current signal section."""
    st.subheader("🎯 Current Trading Signal")

    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("🔄 Get Latest Signal", type="primary"):
            st.session_state["signal_refresh"] = True

    with col2:
        auto_refresh = st.checkbox("Auto-refresh (5s)", value=False)
        if auto_refresh:
            st_autorefresh(interval=5000, key="signal_autorefresh")

    if st.session_state.get("signal_refresh", True) or auto_refresh:
        result = api_get("/suggestion")
        if result:
            render_signal_card(result)

            # Additional metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Signal", result.get("signal_text", "HOLD"))
            with col2:
                st.metric("Probability", f"{result.get('probability', 0):.1%}")
            with col3:
                st.metric("Confidence", result.get("confidence", "low").upper())
            with col4:
                st.metric("Price", f"{result.get('price', 0):,.2f}")

            # Risk assessment
            if result.get("signal") != 0 and result.get("recommended_size"):
                st.info(
                    f"💡 **Suggested Position Size:** {result.get('recommended_size'):.2f} units "
                    f"(Risk: {result.get('risk_per_trade', 0):.1%} of equity)"
                )
        else:
            st.error("Failed to fetch signal from API")

        st.session_state["signal_refresh"] = False


def render_model_status() -> None:
    """Render model status section."""
    st.subheader("🤖 Model Status")

    result = api_get("/status")
    if result:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Model Loaded", "✅ Yes" if result.get("loaded") else "❌ No")
        with col2:
            st.metric("Model Type", result.get("model_type", "N/A"))
        with col3:
            st.metric("Features", result.get("feature_count", 0))
        with col4:
            acc = result.get("accuracy")
            st.metric("Accuracy", f"{acc:.1%}" if acc else "N/A")

        auc = result.get("auc")
        if auc:
            st.metric("AUC", f"{auc:.3f}")

        if st.button("🔄 Reload Model"):
            reload_result = api_post("/reload")
            if reload_result and reload_result.get("success"):
                st.success("Model reloaded successfully")
            else:
                st.error("Failed to reload model")
    else:
        st.error("Failed to fetch model status")


def render_risk_section() -> None:
    """Render risk management section."""
    st.subheader("⚠️ Risk Management")

    result = api_get("/risk")
    if result:
        state = result.get("state", "unknown")
        halt_reason = result.get("halt_reason")

        if state == "halted":
            st.markdown(
                f"""
                <div class="alert-critical">
                    <h4>🚨 TRADING HALTED</h4>
                    <p>{halt_reason}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif state == "warning":
            st.markdown(
                """
                <div class="alert-warning">
                    <h4>⚠️ WARNING</h4>
                    <p>Approaching risk limits</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="alert-ok">
                    <h4>✅ RISK OK</h4>
                    <p>Trading within limits</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        dm = result.get("daily_metrics")
        if dm:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Daily PnL", f"{dm.get('realized_pnl', 0):.2f}")
            with col2:
                st.metric("Trades Today", dm.get("trades_today", 0))
            with col3:
                st.metric("Win Rate", f"{dm.get('win_rate', 0):.1%}")
            with col4:
                st.metric("Consecutive Losses", dm.get("consecutive_losses", 0))
    else:
        st.error("Failed to fetch risk status")


def render_backtest_section() -> None:
    """Render the backtesting section."""
    st.subheader("📊 Backtesting")

    st.markdown(
        "Run a transaction-cost-aware backtest on historical data with configurable risk parameters."
    )

    col1, col2 = st.columns(2)
    with col1:
        risk_per_trade = st.slider("Risk per trade (%)", 0.5, 5.0, 1.0, 0.5) / 100
        atr_multiplier = st.slider("ATR multiplier (stop loss)", 0.5, 3.0, 1.5, 0.1)
    with col2:
        rr_ratio = st.slider("Risk:Reward ratio", 1.0, 5.0, 2.0, 0.1)
        spread_points = st.slider("Spread (points)", 0.0, 10.0, 2.0, 0.5)

    min_prob = st.slider("Min probability to trade", 0.50, 0.90, 0.55, 0.05)

    if st.button("🚀 Run Backtest", type="primary"):
        with st.spinner("Running backtest..."):
            # Load data and run backtest locally
            try:
                from src.data_pipeline.ingest import load_historical
                from src.features.feature_engineer import FeatureEngineer
                from src.models.model_trainer import ModelTrainer
                from src.risk.backtest import Backtester, BacktestConfig
                from pathlib import Path

                df = load_historical("OTC_DJI")
                fe = FeatureEngineer()
                feat_df = fe.build_features(df)
                feature_cols = [
                    c
                    for c in feat_df.columns
                    if c
                    not in {
                        "timestamp",
                        "symbol",
                        "target_return",
                        "target_direction",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "bid",
                        "ask",
                    }
                ]

                model_path = Path("models/lightgbm_model.joblib")
                if not model_path.exists():
                    st.error("No trained model found. Train the model first.")
                    return

                trainer = ModelTrainer.load(model_path)
                X = feat_df[feature_cols]
                pred, proba = trainer.predict(X)
                signals = trainer.predict_signal(X)

                bt = Backtester(
                    config=BacktestConfig(
                        risk_per_trade=risk_per_trade,
                        atr_multiplier_sl=atr_multiplier,
                        rr_ratio=rr_ratio,
                        spread_points=spread_points,
                        min_probability=min_prob,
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

                # Display results
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Trades", result.total_trades)
                    st.metric("Win Rate", f"{result.win_rate:.1%}")
                with col2:
                    st.metric("Total PnL", f"{result.total_pnl:.2f}")
                    st.metric("Expectancy (R)", f"{result.expectancy_r:.4f}")
                with col3:
                    st.metric("Profit Factor", f"{result.profit_factor:.2f}")
                    st.metric("Max Drawdown", f"{result.max_drawdown_pct:.2%}")
                with col4:
                    st.metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}")
                    st.metric("Sortino Ratio", f"{result.sortino_ratio:.2f}")

                # Equity curve
                if result.equity_curve:
                    st.subheader("📈 Equity Curve")
                    equity_df = pd.DataFrame(
                        {
                            "timestamp": result.equity_times,
                            "equity": result.equity_curve,
                        }
                    ).set_index("timestamp")
                    st.line_chart(equity_df, height=300)

                # Recent trades
                st.subheader("📋 Recent Trades")
                if result.trades:
                    trades_df = pd.DataFrame(
                        [
                            {
                                "Entry Time": t.entry_time,
                                "Exit Time": t.exit_time,
                                "Direction": "BUY" if t.direction == 1 else "SELL",
                                "Entry Price": f"{t.entry_price:.2f}",
                                "Exit Price": f"{t.exit_price:.2f}" if t.exit_price else "—",
                                "PnL": f"{t.pnl:.2f}",
                                "PnL (R)": f"{t.pnl_r:.3f}",
                                "Exit Reason": t.exit_reason,
                            }
                            for t in result.trades[-20:]
                        ]
                    )
                    st.dataframe(trades_df, use_container_width=True)
                else:
                    st.info("No trades executed in backtest.")

            except Exception as e:
                st.error(f"Backtest failed: {e}")


def render_drift_section() -> None:
    """Render the model drift detection section."""
    st.subheader("📉 Model Drift Detection")

    st.markdown(
        "Monitor feature distribution drift and performance degradation to detect when retraining is needed."
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔍 Check for Drift"):
            st.info(
                "Drift detection requires reference data and recent trades. "
                "Run the drift detection module to generate reports."
            )
    with col2:
        st.info(
            "Drift reports are saved to `data/drift/` directory."
        )

    # Show any existing drift reports
    drift_dir = Path("data/drift")
    if drift_dir.exists():
        drift_files = list(drift_dir.glob("*.jsonl"))
        if drift_files:
            st.subheader("📄 Recent Drift Reports")
            for f in sorted(drift_files, key=lambda x: x.stat().st_mtime, reverse=True)[:5]:
                st.text(f.name)
        else:
            st.info("No drift reports found yet.")
    else:
        st.info("Drift directory not found yet.")


def render_data_section() -> None:
    """Render the data management section."""
    st.subheader("📁 Data Management")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Historical Data**")
        data_dir = Path("data/raw")
        if data_dir.exists():
            for f in sorted(data_dir.glob("*.parquet")):
                df_size = f.stat().st_size / 1024
                st.text(f"{f.name} ({df_size:.1f} KB)")
        else:
            st.info("No data files found.")

    with col2:
        st.markdown("**Actions**")
        if st.button("📥 Fetch Deriv Data"):
            st.info(
                "Run: `python -c \"from src.data_pipeline.ingest import ingest_historical; import asyncio; asyncio.run(ingest_historical('OTC_DJI', count=5000))\"`"
            )
        if st.button("📊 Fetch Yahoo Finance Data"):
            st.info(
                "Run: `python -c \"from src.data_pipeline.yfinance_fetch import fetch_yfinance_1min; fetch_yfinance_1min(days=60)\"`"
            )


def render_sidebar() -> None:
    """Render the sidebar navigation."""
    st.sidebar.title("📊 Navigation")

    pages = {
        "🏠 Dashboard": "dashboard",
        "🎯 Trading Signal": "signal",
        "🤖 Model Status": "model",
        "⚠️ Risk Management": "risk",
        "📊 Backtesting": "backtest",
        "📉 Drift Detection": "drift",
        "📁 Data Management": "data",
    }

    for label, key in pages.items():
        if st.sidebar.button(label, key=f"nav_{key}", use_container_width=True):
            st.session_state["current_page"] = key

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "dashboard"

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Quick Actions")
    if st.sidebar.button("🔄 Refresh All Data"):
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        ### 📋 About HoodComplex2
        Predictive trading model for US30 (Dow Jones) on Deriv.
        
        **Version:** 1.0.0
        **Model:** LightGBM
        **Accuracy:** ~55% (realistic)
        
        ⚠️ Not financial advice. Trade at your own risk.
        """
    )


def main() -> None:
    """Main dashboard entry point."""
    render_header()
    render_sidebar()

    page = st.session_state.get("current_page", "dashboard")

    if page == "dashboard":
        render_api_status()
        st.markdown("---")
        render_signal_section()
        st.markdown("---")
        render_model_status()
        st.markdown("---")
        render_risk_section()

    elif page == "signal":
        render_api_status()
        st.markdown("---")
        render_signal_section()

    elif page == "model":
        render_api_status()
        st.markdown("---")
        render_model_status()

    elif page == "risk":
        render_api_status()
        st.markdown("---")
        render_risk_section()

    elif page == "backtest":
        render_backtest_section()

    elif page == "drift":
        render_drift_section()

    elif page == "data":
        render_data_section()


if __name__ == "__main__":
    main()
