"""Unit tests for feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engineer import FeatureConfig, FeatureEngineer


@pytest.fixture
def sample_df() -> pd.DataFrame:
    n = 200
    ts = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")
    rng = np.random.RandomState(42)
    close = 49000 + np.cumsum(rng.randn(n) * 10)
    return pd.DataFrame({"timestamp": ts, "close": close})


def test_build_features_returns_dataframe(sample_df: pd.DataFrame) -> None:
    fe = FeatureEngineer()
    feat_df = fe.build_features(sample_df)
    assert isinstance(feat_df, pd.DataFrame)
    assert len(feat_df) > 0
    assert "target_direction" in feat_df.columns


def test_feature_columns_excluded(sample_df: pd.DataFrame) -> None:
    fe = FeatureEngineer()
    feat_df = fe.build_features(sample_df)
    feature_cols = fe.get_feature_columns(feat_df)
    assert "target_direction" not in feature_cols
    assert "timestamp" not in feature_cols
    assert "close" not in feature_cols
    assert len(feature_cols) > 0


def test_target_is_binary(sample_df: pd.DataFrame) -> None:
    fe = FeatureEngineer()
    feat_df = fe.build_features(sample_df)
    unique_vals = set(feat_df["target_direction"].unique())
    assert unique_vals.issubset({0, 1})


def test_no_nan_in_features(sample_df: pd.DataFrame) -> None:
    fe = FeatureEngineer()
    feat_df = fe.build_features(sample_df)
    feature_cols = fe.get_feature_columns(feat_df)
    assert feat_df[feature_cols].notna().all().all()


def test_rsi_range(sample_df: pd.DataFrame) -> None:
    fe = FeatureEngineer()
    feat_df = fe.build_features(sample_df)
    rsi_col = "rsi_14"
    assert rsi_col in feat_df.columns
    assert feat_df[rsi_col].min() >= 0
    assert feat_df[rsi_col].max() <= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
