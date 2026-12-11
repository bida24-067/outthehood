"""Phase 7: Dashboard — Streamlit interface for interacting with the model."""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd
import streamlit as st

# Page config
st.set_page_config(
    page_title="HoodComplex — Forex ML Trading",
    page_icon="📈",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar: Configuration
# ---------------------------------------------------------------------------
st.sidebar.title("HoodComplex")
st.sidebar.markdown("Forex ML Trading Platform")

st.sidebar.subheader("Settings")
instrument = st.sidebar.selectbox(
    "Instrument",
    ["EUR_USD", "USD_JPY", "GBP_USD", "USD_CHF", "AUD_USD", "USD_CAD", "NZD_USD"],
    index=0,
)
granularity = st.sidebar.selectbox(
    "Timeframe",
    ["H1", "H4", "D"],
    index=0,
)
min_confidence = st.sidebar.slider(
    "Min Confidence",
    min_value=0.5,
    max_value=0.95,
    value=0.6,
    step=0.05,
)

st.sidebar.subheader("Risk")
risk_per_trade = st.sidebar.slider(
    "Risk per Trade (%)",
    min_value=0.5,
    max_value=5.0,
    value=2.0,
    step=0.5,
) / 100.0
max_drawdown = st.sidebar.slider(
    "Max Drawdown (%)",
    min_value=5.0,
    max_value=50.0,
    value=20.0,
    step=5.0,
) / 100.0

# ---------------------------------------------------------------------------
# Main: Signal Display
# ---------------------------------------------------------------------------
st.title("📈 HoodComplex — Forex ML Signals")

# Load model if available
model_path = "./models/trained/forex_direction_model.pkl"
model = None
feature_columns = None

if os.path.exists(model_path):
    import joblib

    model_data = joblib.load(model_path)
    model = model_data["model"]
    feature_columns = model_data["feature_columns"]
    st.sidebar.success("✅ Model loaded")
else:
    st.sidebar.warning("⚠️ No trained model found. Train the model first.")

# Fetch and display recent data
if st.button("Refresh Signal") or "signal" not in st.session_state:
    if model is not None and feature_columns is not None:
        try:
            from .data_pipeline import OandaDataPipeline
            from .feature_engineering import FeatureEngineer
            from .inference import RealTimeInference

            pipeline = OandaDataPipeline(environment="practice")
            df = pipeline.get_candles(
                instrument=instrument,
                granularity=granularity,
                count=100,
            )

            if not df.empty:
                engineer = FeatureEngineer(target_horizon=4)
                feature_df = engineer.build_features(
                    df, include_target=False, drop_na=True
                )

                if not feature_df.empty:
                    latest = feature_df.iloc[[-1]]
                    X = latest[feature_columns]

                    proba = model.predict_proba(X)[0]
                    pred = model.predict(X)[0]
                    confidence = max(proba, 1 - proba)
                    price = float(latest["close"].iloc[0])
                    atr = (
                        float(latest["atr_14"].iloc[0])
                        if "atr_14" in latest.columns
                        else price * 0.01
                    )

                    if confidence < min_confidence:
                        direction = -1
                    elif pred == 1:
                        direction = 1
                    else:
                        direction = 0

                    direction_str = {1: "BUY", 0: "SELL", -1: "NO SIGNAL"}[direction]
                    color = {1: "green", 0: "red", -1: "gray"}[direction]

                    st.session_state["signal"] = {
                        "instrument": instrument,
                        "direction": direction_str,
                        "color": color,
                        "confidence": confidence,
                        "price": price,
                        "stop_loss": (
                            price - 1.5 * atr if direction == 1 else price + 1.5 * atr
                        ),
                        "take_profit": (
                            price + 3.0 * atr if direction == 1 else price - 3.0 * atr
                        ),
                        "atr": atr,
                        "timestamp": pd.Timestamp.now(tz="UTC"),
                    }
        except Exception as e:
            st.error(f"Error generating signal: {e}")

# Display signal
if "signal" in st.session_state:
    sig = st.session_state["signal"]
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Instrument", sig["instrument"])
    with col2:
        st.metric("Direction", sig["direction"])
    with col3:
        st.metric("Confidence", f"{sig['confidence']:.2%}")
    with col4:
        st.metric("Price", f"{sig['price']:.5f}")

    st.markdown("---")
    col5, col6 = st.columns(2)
    with col5:
        st.metric("Stop Loss", f"{sig['stop_loss']:.5f}")
    with col6:
        st.metric("Take Profit", f"{sig['take_profit']:.5f}")

    st.caption(f"Generated at: {sig['timestamp']}")

# ---------------------------------------------------------------------------
# Chart: Recent Price Data
# ---------------------------------------------------------------------------
st.subheader("Recent Price Data")

if model is not None and feature_columns is not None:
    try:
        from .data_pipeline import OandaDataPipeline

        pipeline = OandaDataPipeline(environment="practice")
        df = pipeline.get_candles(
            instrument=instrument,
            granularity=granularity,
            count=100,
        )

        if not df.empty:
            st.line_chart(df.set_index("time")["close"])
    except Exception as e:
        st.error(f"Error loading chart data: {e}")
else:
    st.info("Train the model to see live signals and charts.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "**HoodComplex** — Forex ML Trading Platform  \n"
    "Target: 55–60% directional accuracy with positive expectancy  \n"
    "⚠️ Not financial advice. Always paper trade before risking real capital."
)