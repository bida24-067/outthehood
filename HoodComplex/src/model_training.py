"""Phase 3: Model Training — LightGBM/XGBoost classifier for forex direction prediction."""

from __future__ import annotations

import os
from typing import Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit


class ForexDirectionModel:
    """Train and manage a forex direction prediction model (LightGBM or XGBoost)."""

    def __init__(
        self,
        model_type: str = "lightgbm",
        random_state: int = 42,
        model_dir: str = "./models/trained",
    ):
        self.model_type = model_type
        self.random_state = random_state
        self.model_dir = model_dir
        self.model: Optional[object] = None
        self.feature_columns: Optional[list[str]] = None
        self.metrics: Optional[dict] = None

        os.makedirs(model_dir, exist_ok=True)

    def _create_model(self):
        """Create the underlying model instance."""
        if self.model_type == "lightgbm":
            return lgb.LGBMClassifier(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1,
            )
        elif self.model_type == "xgboost":
            return xgb.XGBClassifier(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=0,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_columns: Optional[list[str]] = None,
        validation_split: float = 0.2,
    ) -> dict:
        """Train the model with time-series-aware validation.

        Uses TimeSeriesSplit to avoid look-ahead bias.
        """
        if feature_columns is None:
            feature_columns = list(X.columns)
        self.feature_columns = feature_columns

        X_train = X[feature_columns]
        y_train = y

        # Time-series split: train on earlier data, validate on later data
        split_idx = int(len(X_train) * (1 - validation_split))
        X_fit = X_train.iloc[:split_idx]
        y_fit = y_train.iloc[:split_idx]
        X_val = X_train.iloc[split_idx:]
        y_val = y_train.iloc[split_idx:]

        self.model = self._create_model()

        if self.model_type == "lightgbm":
            self.model.fit(
                X_fit,
                y_fit,
                eval_set=[(X_val, y_val)],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
            )
        else:
            self.model.fit(
                X_fit,
                y_fit,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=50,
                verbose=False,
            )

        # Evaluate on validation set
        y_pred = self.model.predict(X_val)
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]

        self.metrics = self._compute_metrics(y_val, y_pred, y_pred_proba)
        return self.metrics

    def _compute_metrics(self, y_true, y_pred, y_pred_proba) -> dict:
        """Compute classification metrics."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "total_samples": int(len(y_true)),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict direction (0=down, 1=up)."""
        if self.model is None:
            raise ValueError("Model not trained yet.")
        if self.feature_columns is None:
            raise ValueError("Feature columns not set.")
        return self.model.predict(X[self.feature_columns])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probability of direction=1 (up)."""
        if self.model is None:
            raise ValueError("Model not trained yet.")
        if self.feature_columns is None:
            raise ValueError("Feature columns not set.")
        return self.model.predict_proba(X[self.feature_columns])[:, 1]

    def save(self, name: str = "forex_direction_model") -> str:
        """Save model to disk."""
        if self.model is None:
            raise ValueError("No model to save.")
        path = os.path.join(self.model_dir, f"{name}.pkl")
        joblib.dump(
            {
                "model": self.model,
                "model_type": self.model_type,
                "feature_columns": self.feature_columns,
                "metrics": self.metrics,
                "random_state": self.random_state,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str) -> "ForexDirectionModel":
        """Load model from disk."""
        data = joblib.load(path)
        instance = cls(
            model_type=data["model_type"],
            random_state=data["random_state"],
        )
        instance.model = data["model"]
        instance.feature_columns = data["feature_columns"]
        instance.metrics = data["metrics"]
        return instance

    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importance DataFrame."""
        if self.model is None:
            raise ValueError("Model not trained yet.")
        if self.feature_columns is None:
            raise ValueError("Feature columns not set.")

        if self.model_type == "lightgbm":
            importance = self.model.booster_.feature_importance(importance_type="gain")
        else:
            importance = self.model.feature_importances_

        return pd.DataFrame(
            {"feature": self.feature_columns, "importance": importance}
        ).sort_values("importance", ascending=False)


def train_from_features(
    feature_df: pd.DataFrame,
    feature_columns: list[str],
    model_type: str = "lightgbm",
    target_column: str = "target",
    model_name: str = "forex_direction_model",
) -> ForexDirectionModel:
    """Convenience function to train a model from a feature DataFrame.

    Returns the trained model instance.
    """
    model = ForexDirectionModel(model_type=model_type)
    X = feature_df[feature_columns]
    y = feature_df[target_column]
    metrics = model.train(X, y, feature_columns=feature_columns)
    print(f"Training complete. Metrics: {metrics}")
    model.save(name=model_name)
    return model


if __name__ == "__main__":
    import sys

    # Quick test with synthetic data
    np.random.seed(42)
    n = 2000
    X = pd.DataFrame(
        {
            "f1": np.random.randn(n),
            "f2": np.random.randn(n),
            "f3": np.random.randn(n),
            "f4": np.random.randn(n),
            "f5": np.random.randn(n),
        }
    )
    # Create target with slight signal
    y = ((X["f1"] + X["f2"] * 0.5 + np.random.randn(n) * 0.5) > 0).astype(int)

    model = ForexDirectionModel(model_type="lightgbm")
    metrics = model.train(X, y, feature_columns=list(X.columns))
    print(f"Metrics: {metrics}")
    print(f"Feature importance:\n{model.get_feature_importance()}")
    print("\nModel training module works correctly!")