"""Phase 2: Feature Engineering — technical indicators, price action, time features, and target variable."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pandas_ta as ta

from .sentiment_analysis import SentimentFeatureBuilder


class FeatureEngineer:
    """Build feature matrix from OHLCV data for ML model training."""

    def __init__(self, target_horizon: int = 4):
        """Args:
        target_horizon: Number of candles ahead to predict direction (default 4 = 4 hours for H1 data).
        """
        self.target_horizon = target_horizon

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators using pandas-ta.

        Indicators:
        - RSI (14): momentum oscillator
        - MACD: trend-following momentum
        - Bollinger Bands (20, 2): volatility bands
        - ATR (14): average true range for volatility
        - EMA/SMA (20, 50): trend direction
        - ADX (14): trend strength
        - OBV: volume-based pressure
        """
        df = df.copy()

        # RSI
        df["rsi_14"] = ta.rsi(df["close"], length=14)

        # MACD
        macd = ta.macd(df["close"], fast=12, slow=26, signal=9)
        if macd is not None:
            df["macd"] = macd["MACD_12_26_9"]
            df["macd_signal"] = macd["MACDs_12_26_9"]
            df["macd_hist"] = macd["MACDh_12_26_9"]

        # Bollinger Bands
        bb = ta.bbands(df["close"], length=20, std=2)
        if bb is not None:
            upper_col = [c for c in bb.columns if c.startswith("BBU_")][0]
            middle_col = [c for c in bb.columns if c.startswith("BBM_")][0]
            lower_col = [c for c in bb.columns if c.startswith("BBL_")][0]
            df["bb_upper"] = bb[upper_col]
            df["bb_middle"] = bb[middle_col]
            df["bb_lower"] = bb[lower_col]
            df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]
            df["bb_position"] = (df["close"] - df["bb_lower"]) / (
                df["bb_upper"] - df["bb_lower"]
            )

        # ATR
        df["atr_14"] = ta.atr(df["high"], df["low"], df["close"], length=14)

        # EMAs / SMAs
        df["ema_20"] = ta.ema(df["close"], length=20)
        df["ema_50"] = ta.ema(df["close"], length=50)
        df["sma_20"] = ta.sma(df["close"], length=20)
        df["sma_50"] = ta.sma(df["close"], length=50)

        # ADX (trend strength)
        adx = ta.adx(df["high"], df["low"], df["close"], length=14)
        if adx is not None:
            df["adx_14"] = adx["ADX_14"]
            df["plus_di"] = adx["DMP_14"]
            df["minus_di"] = adx["DMN_14"]

        # OBV
        df["obv"] = ta.obv(df["close"], df["volume"])

        return df

    def add_price_action_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price action features: returns, volatility, momentum."""
        df = df.copy()

        # Returns at multiple horizons
        for period in [1, 3, 6, 12, 24]:
            df[f"return_{period}"] = df["close"].pct_change(period)

        # Volatility (rolling std of returns)
        df["volatility_20"] = df["close"].pct_change().rolling(20).std()
        df["volatility_50"] = df["close"].pct_change().rolling(50).std()

        # Momentum (price vs SMA)
        df["price_vs_sma20"] = df["close"] / df["sma_20"] - 1
        df["price_vs_sma50"] = df["close"] / df["sma_50"] - 1

        # High-low range
        df["hl_range"] = (df["high"] - df["low"]) / df["close"]
        df["hl_range_20"] = df["hl_range"].rolling(20).mean()

        # Close position within day's range
        df["close_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"])

        return df

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features: hour, day of week, session."""
        df = df.copy()
        df["time"] = pd.to_datetime(df["time"])

        # Hour of day (UTC)
        df["hour"] = df["time"].dt.hour

        # Day of week (0=Monday, 6=Sunday)
        df["day_of_week"] = df["time"].dt.dayofweek

        # Session flags (UTC)
        # London: 08:00-17:00, New York: 13:00-22:00, Overlap: 13:00-17:00
        df["session_london"] = ((df["hour"] >= 8) & (df["hour"] < 17)).astype(int)
        df["session_newyork"] = ((df["hour"] >= 13) & (df["hour"] < 22)).astype(int)
        df["session_overlap"] = ((df["hour"] >= 13) & (df["hour"] < 17)).astype(int)
        df["session_asian"] = (
            ((df["hour"] >= 0) & (df["hour"] < 8)) | (df["hour"] >= 22)
        ).astype(int)

        return df

    def add_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create binary target: 1 if close N candles ahead > current close, else 0.

        Uses future returns — this is the label the model learns to predict.
        No look-ahead bias in training because target is computed on historical data.
        """
        df = df.copy()
        df["future_close"] = df["close"].shift(-self.target_horizon)
        df["target"] = (df["future_close"] > df["close"]).astype(int)
        return df

    def build_features(
        self,
        df: pd.DataFrame,
        include_target: bool = True,
        drop_na: bool = True,
        news_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Build complete feature matrix.

        Args:
            df: OHLCV DataFrame with columns: time, open, high, low, close, volume
            include_target: Whether to add the target variable
            drop_na: Whether to drop rows with NaN values
            news_df: Optional DataFrame with news headlines and timestamps for
                     sentiment features (columns: time, headline)

        Returns:
            Feature-ready DataFrame
        """
        df = self.add_technical_indicators(df)
        df = self.add_price_action_features(df)
        df = self.add_time_features(df)

        # Add sentiment features if news data provided
        if news_df is not None and not news_df.empty:
            sentiment_builder = SentimentFeatureBuilder()
            sentiment_builder.analyzer.load()
            news_with_sentiment = sentiment_builder.add_sentiment_features(
                news_df, news_column="headline", date_column="time"
            )
            df = sentiment_builder.merge_sentiment_into_features(
                df, news_with_sentiment,
                feature_date_column="time",
                news_date_column="time",
            )
        else:
            df["sentiment_score"] = 0.0

        if include_target:
            df = self.add_target_variable(df)

        if drop_na:
            df = df.dropna().reset_index(drop=True)

        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list[str]:
        """Return list of feature column names (excluding target and metadata)."""
        exclude = {
            "time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "complete",
            "future_close",
            "target",
        }
        return [c for c in df.columns if c not in exclude]


def build_features_from_parquet(
    instrument: str,
    granularity: str,
    target_horizon: int = 4,
    data_dir: str = "./data",
) -> tuple[pd.DataFrame, list[str]]:
    """Load parquet data and build features.

    Returns:
        (feature_df, feature_columns)
    """
    path = f"{data_dir}/raw/{instrument}_{granularity}.parquet"
    df = pd.read_parquet(path)

    engineer = FeatureEngineer(target_horizon=target_horizon)
    feature_df = engineer.build_features(df)
    feature_cols = engineer.get_feature_columns(feature_df)

    # Save processed features
    out_path = f"{data_dir}/features/{instrument}_{granularity}_features.parquet"
    import os

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    feature_df.to_parquet(out_path, index=False)

    return feature_df, feature_cols


if __name__ == "__main__":
    import sys

    # Quick test with synthetic data if no real data available
    import numpy as np

    n = 1000
    df = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=n, freq="h"),
            "open": np.random.randn(n).cumsum() + 100,
            "high": np.random.randn(n).cumsum() + 101,
            "low": np.random.randn(n).cumsum() + 99,
            "close": np.random.randn(n).cumsum() + 100,
            "volume": np.random.randint(100, 1000, n),
        }
    )
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)

    engineer = FeatureEngineer(target_horizon=4)
    result = engineer.build_features(df)
    feature_cols = engineer.get_feature_columns(result)

    print(f"Input shape: {df.shape}")
    print(f"Output shape: {result.shape}")
    print(f"Feature columns ({len(feature_cols)}): {feature_cols}")
    print(f"Target distribution: {result['target'].value_counts().to_dict()}")
    print("\nFeature engineering module works correctly!")