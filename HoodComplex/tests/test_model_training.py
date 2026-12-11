"""TDD tests for production model training module."""

import numpy as np
import pandas as pd
import pytest

from src.production_model import (
    ModelConfig,
    ProductionForexModel,
    train_production_model,
)


@pytest.fixture
def sample_training_data():
    """Create synthetic training data with a learnable signal."""
    np.random.seed(42)
    n = 2000
    X = pd.DataFrame(
        {
            "f1": np.random.randn(n),
            "f2": np.random.randn(n),
            "f3": np.random.randn(n),
            "f4": np.random.randn(n),
            "f5": np.random.randn(n),
            "close": 100 + np.cumsum(np.random.randn(n) * 0.01),
        }
    )
    # Create target with slight signal from f1 and f2
    signal = X["f1"] + X["f2"] * 0.5
    y = ((signal + np.random.randn(n) * 0.5) > 0).astype(int)
    df = pd.concat([X, pd.Series(y, name="target")], axis=1)
    return df


class TestModelConfig:
    """Test the ModelConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = ModelConfig()
        assert config.model_type == "lightgbm"
        assert config.target_horizon == 4
        assert config.n_splits == 5
        assert config.min_accuracy == 0.52
        assert config.min_expectancy == 0.0
        assert config.risk_reward == 2.0
        assert config.calibration_method == "isotonic"
        assert config.random_state == 42

    def test_custom_values(self):
        """Test custom configuration values."""
        config = ModelConfig(
            model_type="xgboost",
            target_horizon=12,
            min_accuracy=0.55,
            risk_reward=3.0,
        )
        assert config.model_type == "xgboost"
        assert config.target_horizon == 12
        assert config.min_accuracy == 0.55
        assert config.risk_reward == 3.0


class TestProductionForexModel:
    """Test the ProductionForexModel class."""

    def test_problem_statement(self):
        """Test problem statement returns non-empty string."""
        statement = ProductionForexModel.problem_statement()
        assert isinstance(statement, str)
        assert len(statement) > 0

    def test_check_leakage_no_leakage(self, sample_training_data):
        """Test leakage detection with clean data."""
        model = ProductionForexModel()
        feature_cols = ["f1", "f2", "f3", "f4", "f5"]
        result = model.check_leakage(sample_training_data, feature_cols, "target")

        assert "leakage_detected" in result
        assert "issues" in result
        assert "recommendation" in result
        assert result["leakage_detected"] is False

    def test_check_leakage_with_leakage(self, sample_training_data):
        """Test leakage detection with leaked feature."""
        model = ProductionForexModel()
        # Add a feature perfectly correlated with target
        df = sample_training_data.copy()
        df["leaked_feature"] = df["target"]
        result = model.check_leakage(df, ["f1", "f2", "f3", "f4", "f5", "leaked_feature"], "target")

        assert result["leakage_detected"] is True
        assert len(result["issues"]) > 0

    def test_baseline_predictions(self, sample_training_data):
        """Test baseline prediction method."""
        model = ProductionForexModel()
        preds = model.baseline_predictions(sample_training_data, horizon=4, close_column="close")

        assert len(preds) == len(sample_training_data)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_baseline_predictions_no_close(self, sample_training_data):
        """Test baseline when close column is missing."""
        model = ProductionForexModel()
        df_no_close = sample_training_data.drop(columns=["close"])
        preds = model.baseline_predictions(df_no_close, horizon=4)

        assert len(preds) == len(df_no_close)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_train_with_validation(self, sample_training_data):
        """Test time-series cross-validation."""
        model = ProductionForexModel(config=ModelConfig(model_type="lightgbm"))
        X = sample_training_data[["f1", "f2", "f3", "f4", "f5"]]
        y = sample_training_data["target"]

        validation = model.train_with_validation(X, y, feature_columns=list(X.columns))

        assert validation.mean_accuracy > 0
        assert validation.std_accuracy >= 0
        assert validation.baseline_accuracy > 0
        assert isinstance(validation.beats_baseline, bool)
        assert len(validation.fold_results) == 5  # n_splits=5

    def test_fit_final(self, sample_training_data):
        """Test final model fitting."""
        model = ProductionForexModel(config=ModelConfig(model_type="lightgbm"))
        X = sample_training_data[["f1", "f2", "f3", "f4", "f5"]]
        y = sample_training_data["target"]

        metrics = model.fit_final(X, y, feature_columns=list(X.columns))

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert "auc" in metrics
        assert "brier" in metrics
        assert model.calibrated_model is not None
        assert model.threshold > 0

    def test_predict_with_decision(self, sample_training_data):
        """Test trade decision generation."""
        model = ProductionForexModel(config=ModelConfig(model_type="lightgbm"))
        X = sample_training_data[["f1", "f2", "f3", "f4", "f5"]]
        y = sample_training_data["target"]
        model.fit_final(X, y, feature_columns=list(X.columns))

        # Test with latest row
        latest = X.iloc[[-1]]
        current_price = 1.1000
        atr = 0.0050

        decision = model.predict_with_decision(
            latest,
            current_price=current_price,
            atr=atr,
            stop_loss_atr_mult=1.5,
            take_profit_atr_mult=3.0,
        )

        assert "direction" in decision
        assert "direction_str" in decision
        assert "confidence" in decision
        assert "probability_up" in decision
        assert "current_price" in decision
        assert "stop_loss" in decision
        assert "take_profit" in decision
        assert "risk_reward" in decision
        assert "trade_approved" in decision
        assert "threshold" in decision
        assert decision["direction"] in [-1, 0, 1]
        assert decision["direction_str"] in ["LONG", "SHORT", "NO_SIGNAL"]
        assert 0 <= decision["confidence"] <= 1

    def test_predict_with_decision_low_confidence(self, sample_training_data):
        """Test that low confidence results in NO_SIGNAL."""
        model = ProductionForexModel(config=ModelConfig(model_type="lightgbm"))
        X = sample_training_data[["f1", "f2", "f3", "f4", "f5"]]
        y = sample_training_data["target"]
        model.fit_final(X, y, feature_columns=list(X.columns))

        # Manually set threshold to 2.0 (impossible to exceed) to force NO_SIGNAL
        model.threshold = 2.0

        latest = X.iloc[[-1]]
        decision = model.predict_with_decision(
            latest,
            current_price=1.1000,
            atr=0.0050,
        )

        assert decision["direction"] == -1
        assert decision["direction_str"] == "NO_SIGNAL"
        assert decision["trade_approved"] is False

    def test_save_and_load(self, sample_training_data, tmp_path):
        """Test model save and load."""
        model = ProductionForexModel(config=ModelConfig(model_type="lightgbm"))
        X = sample_training_data[["f1", "f2", "f3", "f4", "f5"]]
        y = sample_training_data["target"]
        model.fit_final(X, y, feature_columns=list(X.columns))

        save_path = tmp_path / "test_model.pkl"
        saved_path = model.save(str(save_path))
        assert saved_path == str(save_path)

        # Load and verify
        loaded = ProductionForexModel.load(str(save_path))
        assert loaded.calibrated_model is not None
        assert loaded.feature_columns == model.feature_columns
        assert loaded.threshold == model.threshold
        assert loaded.metrics == model.metrics

    def test_get_feature_importance(self, sample_training_data):
        """Test feature importance after training."""
        model = ProductionForexModel(config=ModelConfig(model_type="lightgbm"))
        X = sample_training_data[["f1", "f2", "f3", "f4", "f5"]]
        y = sample_training_data["target"]
        model.fit_final(X, y, feature_columns=list(X.columns))

        importance = model.get_feature_importance()
        assert len(importance) == 5
        assert importance["importance"].sum() > 0


class TestTrainProductionModel:
    """Test the complete training pipeline."""

    def test_train_production_model(self, sample_training_data):
        """Test the full training pipeline."""
        model = train_production_model(
            sample_training_data,
            feature_columns=["f1", "f2", "f3", "f4", "f5"],
            instrument="EUR/USD",
            timeframe="H1",
            model_type="lightgbm",
        )

        assert isinstance(model, ProductionForexModel)
        assert model.calibrated_model is not None
        assert model.metrics is not None
        assert model.model_card is not None
        assert model.model_card.model_name == "HoodComplex-ForexDirection"
        assert model.model_card.version == "1.0.0"
        assert model.model_card.instrument == "EUR/USD"
        assert model.model_card.timeframe == "H1"

    def test_model_card_limitations(self, sample_training_data):
        """Test model card contains limitations."""
        model = train_production_model(
            sample_training_data,
            feature_columns=["f1", "f2", "f3", "f4", "f5"],
            instrument="EUR/USD",
            timeframe="H1",
        )

        assert len(model.model_card.limitations) > 0
        assert len(model.model_card.failure_modes) > 0
        assert len(model.model_card.intended_use) > 0
        assert len(model.model_card.excluded_use) > 0
