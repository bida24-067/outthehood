"""Feature engineering for HoodComplex2.

Builds model-ready features from raw tick data:
- Price returns (log returns, close-to-close)
- Volatility (rolling std, ATR)
- Technical indicators (RSI, MACD, Bollinger Bands, EMA/SMA)
- Trend and momentum features
- Lag features
- Time-based features
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""

    # Return windows (in bars/ticks)
    return_windows: tuple[int, ...] = (1, 2, 3, 5, 10)

    # Volatility windows
    vol_windows: tuple[int, ...] = (5, 10, 20)

    # EMA/SMA windows
    ema_windows: tuple[int, ...] = (5, 10, 20, 50)
    sma_windows: tuple[int, ...] = (10, 20, 50)

    # RSI window
    rsi_window: int = 14

    # MACD settings
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # Bollinger Bands
    bb_window: int = 20
    bb_std: float = 2.0

    # ATR window
    atr_window: int = 14

    # Lag windows
    lag_windows: tuple[int, ...] = (1, 2, 3, 5)

    # Target: forward return horizon (predict direction this many bars ahead)
    target_horizon: int = 1


class FeatureEngineer:
    """Builds features and targets from OHLC/tick data."""

    def __init__(self, config: Optional[FeatureConfig] = None) -> None:
        self.config = config or FeatureConfig()

    def _resample_to_ohlc(
        self, df: pd.DataFrame, rule: str = "1min"
    ) -> pd.DataFrame:
        """Resample tick data to OHLC candles.

        Expects columns: [timestamp, close] (and optionally bid, ask).
        """
        df = df.sort_values("timestamp").set_index("timestamp")
        ohlc = df["close"].resample(rule).ohlc()
        if "volume" in df.columns:
            ohlc["volume"] = df["volume"].resample(rule).sum()
        ohlc = ohlc.dropna()
        return ohlc.reset_index()

    @staticmethod
    def _ema(series: pd.Series, span: int) -> pd.Series:
        return series.ewm(span=span, adjust=False).mean()

    @staticmethod
    def _rsi(series: pd.Series, window: int) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)

    @staticmethod
    def _atr(df: pd.DataFrame, window: int) -> pd.Series:
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close = (df["low"] - df["close"].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.ewm(alpha=1 / window, adjust=False).mean()

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build all features from a DataFrame with [timestamp, close] columns.

        If only close is available, synthetic high/low are derived from close
        for ATR calculation.
        """
        df = df.sort_values("timestamp").reset_index(drop=True).copy()

        # Ensure we have OHLC; synthesize if only close available
        if "high" not in df.columns or "low" not in df.columns:
            df["high"] = df["close"]
            df["low"] = df["close"]
            df["open"] = df["close"].shift(1).fillna(df["close"])
        else:
            if "open" not in df.columns:
                df["open"] = df["close"].shift(1).fillna(df["close"])

        cfg = self.config
        close = df["close"]

        # ---- Returns ----
        for w in cfg.return_windows:
            df[f"ret_{w}"] = close.pct_change(w)
            df[f"log_ret_{w}"] = np.log(close / close.shift(w))

        # ---- Volatility ----
        for w in cfg.vol_windows:
            df[f"vol_{w}"] = close.pct_change().rolling(w).std()
            df[f"log_vol_{w}"] = np.log(close / close.shift(1)).rolling(w).std()

        # ---- EMA / SMA ----
        for w in cfg.ema_windows:
            df[f"ema_{w}"] = self._ema(close, w)
            df[f"ema_dist_{w}"] = (close - df[f"ema_{w}"]) / df[f"ema_{w}"]

        for w in cfg.sma_windows:
            df[f"sma_{w}"] = close.rolling(w).mean()
            df[f"sma_dist_{w}"] = (close - df[f"sma_{w}"]) / df[f"sma_{w}"]

        # ---- RSI ----
        df[f"rsi_{cfg.rsi_window}"] = self._rsi(close, cfg.rsi_window)

        # ---- MACD ----
        ema_fast = self._ema(close, cfg.macd_fast)
        ema_slow = self._ema(close, cfg.macd_slow)
        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = self._ema(df["macd"], cfg.macd_signal)
        df["macd_hist"] = df["macd"] - df["macd_signal"]

        # ---- Bollinger Bands ----
        bb_ma = close.rolling(cfg.bb_window).mean()
        bb_std = close.rolling(cfg.bb_window).std()
        df["bb_upper"] = bb_ma + cfg.bb_std * bb_std
        df["bb_lower"] = bb_ma - cfg.bb_std * bb_std
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / bb_ma
        df["bb_position"] = (close - df["bb_lower"]) / (
            df["bb_upper"] - df["bb_lower"]
        )

        # ---- ATR ----
        df[f"atr_{cfg.atr_window}"] = self._atr(df, cfg.atr_window)
        df[f"atr_pct_{cfg.atr_window}"] = df[f"atr_{cfg.atr_window}"] / close

        # ---- Trend / momentum ----
        df["price_momentum_5"] = close / close.shift(5) - 1
        df["price_momentum_10"] = close / close.shift(10) - 1
        df["trend_ema_5_20"] = df["ema_5"] - df["ema_20"]
        df["trend_ema_20_50"] = df["ema_20"] - df["ema_50"]

        # ---- Lag features ----
        for w in cfg.lag_windows:
            df[f"close_lag_{w}"] = close.shift(w)
            df[f"ret_lag_{w}"] = close.pct_change().shift(w)

        # ---- Time features ----
        ts = pd.to_datetime(df["timestamp"], utc=True)
        df["hour"] = ts.dt.hour
        df["day_of_week"] = ts.dt.dayofweek
        df["month"] = ts.dt.month
        df["is_us_session"] = ((ts.dt.hour >= 13) & (ts.dt.hour <= 21)).astype(int)
        df["is_eu_session"] = ((ts.dt.hour >= 7) & (ts.dt.hour <= 16)).astype(int)

        # ---- Target: forward direction ----
        future_close = close.shift(-cfg.target_horizon)
        df["target_return"] = (future_close / close) - 1
        df["target_direction"] = (df["target_return"] > 0).astype(int)

        # Drop rows with NaN (from indicators/warmup)
        df = df.dropna().reset_index(drop=True)

        logger.info(
            "Built features: %d rows, %d feature columns", len(df), df.shape[1]
        )
        return df

    def get_feature_columns(self, df: pd.DataFrame) -> list[str]:
        """Return the list of feature columns (excluding target and metadata)."""
        excluded = {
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
        return [c for c in df.columns if c not in excluded]

    def build_target(self, df: pd.DataFrame) -> pd.Series:
        """Return the target direction series."""
        return df["target_direction"].astype(int)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick smoke test with synthetic data
    import numpy as np

    n = 500
    ts = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")
    close = 49000 + np.cumsum(np.random.randn(n) * 10)
    df = pd.DataFrame({"timestamp": ts, "close": close})

    fe = FeatureEngineer()
    feat_df = fe.build_features(df)
    print(f"Features shape: {feat_df.shape}")
    print(f"Feature columns ({len(fe.get_feature_columns(feat_df))}):")
    print(fe.get_feature_columns(feat_df))
    print(f"\nTarget distribution:\n{feat_df['target_direction'].value_counts()}")
