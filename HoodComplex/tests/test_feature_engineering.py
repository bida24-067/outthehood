"""TDD tests for feature engineering module."""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import FeatureEngineer, build_features_from_parquet


@pytest.fixture
def sample_ohlcv():
    """Create synthetic OHLCV data for testing."""
    np.random.seed(42)
    n = 500
    close = 100 + np.cumsum(np.random.randn(n) * 0.01)
    df = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=n, freq="h"),
            "open": close * (1 + np.random.randn(n) * 0.001),
            "high": close * (1 + np.abs(np.random.randn(n)) * 0.002),
            "low": close * (1 - np.abs(np.random.randn(n)) * 0.002),
            "close": close,
            "volume": np.random.randint(100, 1000, n),
        }
    )
    df["high"] = df[["open", "close", "high"]].max(axis=1)
    df["low"] = df[["open", "close", "low"]].min(axis=1)
    return df


@pytest.fixture
def sample_news():
    """Create synthetic news data for testing."""
    return pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=50, freq="12h"),
            "headline": [
                "Fed holds rates steady",
                "ECB signals rate cut",
                "UK GDP beats expectations",
                "USD strengthens",
                "Inflation data higher",
            ]
            * 10,
        }
    )


class TestFeatureEngineer:
    """Test the FeatureEngineer class."""

    def test_add_technical_indicators(self, sample_ohlcv):
        """Test that technical indicators are added correctly."""
        engineer = FeatureEngineer(target_horizon=4)
        result = engineer.add_technical_indicators(sample_ohlcv)

        expected_cols = [
            "rsi_14", "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_middle", "bb_lower", "bb_width", "bb_position",
            "atr_14", "ema_20", "ema_50", "sma_20", "sma_50",
            "adx_14", "plus_di", "minus_di", "obv",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_add_price_action_features(self, sample_ohlcv):
        """Test price action features."""
        engineer = FeatureEngineer(target_horizon=4)
        # First add technical indicators (needed for price_vs_sma)
        result = engineer.add_technical_indicators(sample_ohlcv)
        result = engineer.add_price_action_features(result)

        expected_cols = [
            "return_1", "return_3", "return_6", "return_12", "return_24",
            "volatility_20", "volatility_50",
            "price_vs_sma20", "price_vs_sma50",
            "hl_range", "hl_range_20", "close_position",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_add_time_features(self, sample_ohlcv):
        """Test time-based features."""
        engineer = FeatureEngineer(target_horizon=4)
        result = engineer.add_time_features(sample_ohlcv)

        expected_cols = ["hour", "day_of_week", "session_london", "session_newyork", "session_overlap", "session_asian"]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

        # Verify session flags are binary
        for col in expected_cols[2:]:
            assert result[col].isin([0, 1]).all(), f"{col} should be binary"

    def test_add_target_variable(self, sample_ohlcv):
        """Test target variable creation."""
        engineer = FeatureEngineer(target_horizon=4)
        result = engineer.add_target_variable(sample_ohlcv)

        assert "target" in result.columns
        assert "future_close" in result.columns
        assert result["target"].isin([0, 1]).all()
        # Target should be 1 when future close > current close
        expected = (result["future_close"] > result["close"]).astype(int)
        assert (result["target"] == expected).all()

    def test_build_features_full_pipeline(self, sample_ohlcv, sample_news):
        """Test the complete feature building pipeline."""
        engineer = FeatureEngineer(target_horizon=4)
        result = engineer.build_features(sample_ohlcv, news_df=sample_news)

        assert "sentiment_score" in result.columns
        assert "target" in result.columns
        assert len(result) > 0
        assert result["sentiment_score"].between(-1, 1).all()

    def test_build_features_without_news(self, sample_ohlcv):
        """Test feature building without news data."""
        engineer = FeatureEngineer(target_horizon=4)
        result = engineer.build_features(sample_ohlcv, news_df=None)

        assert "sentiment_score" in result.columns
        assert (result["sentiment_score"] == 0.0).all()

    def test_get_feature_columns(self, sample_ohlcv):
        """Test feature column extraction."""
        engineer = FeatureEngineer(target_horizon=4)
        result = engineer.build_features(sample_ohlcv)
        feature_cols = engineer.get_feature_columns(result)

        exclude = {"time", "open", "high", "low", "close", "volume", "complete", "future_close", "target"}
        for col in feature_cols:
            assert col not in exclude, f"{col} should not be in exclude list"

    def test_drop_na(self, sample_ohlcv):
        """Test that NaN rows are dropped."""
        engineer = FeatureEngineer(target_horizon=4)
        result = engineer.build_features(sample_ohlcv, drop_na=True)

        assert result.isna().sum().sum() == 0, "No NaN values should remain"

    def test_target_horizon(self, sample_ohlcv):
        """Test different target horizons."""
        engineer_4 = FeatureEngineer(target_horizon=4)
        engineer_24 = FeatureEngineer(target_horizon=24)

        result_4 = engineer_4.build_features(sample_ohlcv)
        result_24 = engineer_24.build_features(sample_ohlcv)

        assert len(result_4) > len(result_24), "Shorter horizon should have more rows"


class TestBuildFeaturesFromParquet:
    """Test the convenience function."""

    def test_build_features_from_parquet(self, tmp_path, sample_ohlcv):
        """Test loading from parquet and building features."""
        import os

        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        features_dir = tmp_path / "features"
        features_dir.mkdir()

        sample_ohlcv.to_parquet(raw_dir / "EUR_USD_H1.parquet", index=False)

        feature_df, feature_cols = build_features_from_parquet(
            instrument="EUR_USD",
            granularity="H1",
            target_horizon=4,
            data_dir=str(tmp_path),
        )

        assert len(feature_df) > 0
        assert len(feature_cols) > 0
        assert "sentiment_score" in feature_df.columns
        assert "target" in feature_df.columns

        # Check output file was created
        assert (features_dir / "EUR_USD_H1_features.parquet").exists()