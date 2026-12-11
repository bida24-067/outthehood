"""Model training for HoodComplex2.

Trains LightGBM/XGBoost classifiers for buy/sell/hold direction prediction
on US30 (OTC_DJI) tick data. Uses walk-forward validation and purged k-fold
cross-validation to prevent look-ahead bias.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class ModelConfig:
    """Configuration for model training."""

    model_type: str = "lightgbm"  # "lightgbm" or "xgboost"
    target_horizon: int = 1
    n_splits: int = 5
    embargo: int = 5  # bars to embargo between train/test (purged k-fold)

    # LightGBM hyperparameters
    lgb_params: dict = field(
        default_factory=lambda: {
            "objective": "binary",
            "metric": ["binary_logloss", "auc"],
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "min_child_samples": 20,
            "verbose": -1,
            "random_state": 42,
            "n_estimators": 500,
        }
    )

    # XGBoost hyperparameters
    xgb_params: dict = field(
        default_factory=lambda: {
            "objective": "binary:logistic",
            "eval_metric": ["logloss", "auc"],
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "n_estimators": 500,
            "random_state": 42,
            "verbosity": 0,
        }
    )

    early_stopping_rounds: int = 50
    threshold: float = 0.5  # classification threshold


class ModelTrainer:
    """Trains and evaluates direction-prediction models."""

    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        self.config = config or ModelConfig()
        self.model: Optional[object] = None
        self.feature_columns: list[str] = []
        self.training_history: list[dict] = []

    def _split_features_target(
        self, df: pd.DataFrame, feature_columns: list[str]
    ) -> tuple[pd.DataFrame, pd.Series]:
        X = df[feature_columns].copy()
        y = df["target_direction"].astype(int)
        return X, y

    def _create_model(self) -> object:
        if self.config.model_type == "lightgbm":
            return lgb.LGBMClassifier(**self.config.lgb_params)
        if self.config.model_type == "xgboost":
            return XGBClassifier(**self.config.xgb_params)
        raise ValueError(f"Unknown model type: {self.config.model_type}")

    def _evaluate_split(
        self, model: object, X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= self.config.threshold).astype(int)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "log_loss": log_loss(y_test, y_pred_proba),
        }
        try:
            metrics["roc_auc"] = roc_auc_score(y_test, y_pred_proba)
        except ValueError:
            metrics["roc_auc"] = float("nan")

        cm = confusion_matrix(y_test, y_pred)
        metrics["confusion_matrix"] = cm.tolist()
        metrics["n_test"] = len(y_test)
        metrics["n_pos_test"] = int(y_test.sum())
        metrics["n_neg_test"] = int((y_test == 0).sum())

        return metrics

    def train_walk_forward(
        self, df: pd.DataFrame, feature_columns: list[str]
    ) -> dict:
        """Train using walk-forward (expanding window) validation.

        Returns aggregated metrics across all folds.
        """
        X = df[feature_columns].copy()
        y = df["target_direction"].astype(int)

        tscv = TimeSeriesSplit(n_splits=self.config.n_splits)
        fold_metrics: list[dict] = []
        models: list[object] = []

        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model = self._create_model()

            if self.config.model_type == "lightgbm":
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_test, y_test)],
                    callbacks=[
                        lgb.early_stopping(
                            self.config.early_stopping_rounds, verbose=False
                        )
                    ],
                )
            else:
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_test, y_test)],
                    early_stopping_rounds=self.config.early_stopping_rounds,
                    verbose=False,
                )

            metrics = self._evaluate_split(model, X_test, y_test)
            metrics["fold"] = fold
            metrics["n_train"] = len(X_train)
            fold_metrics.append(metrics)
            models.append(model)

            logger.info(
                "Fold %d: accuracy=%.4f, auc=%.4f, f1=%.4f",
                fold,
                metrics["accuracy"],
                metrics["roc_auc"],
                metrics["f1"],
            )

        # Aggregate metrics
        agg = {
            "mean_accuracy": float(np.mean([m["accuracy"] for m in fold_metrics])),
            "std_accuracy": float(np.std([m["accuracy"] for m in fold_metrics])),
            "mean_auc": float(np.mean([m["roc_auc"] for m in fold_metrics])),
            "std_auc": float(np.std([m["roc_auc"] for m in fold_metrics])),
            "mean_f1": float(np.mean([m["f1"] for m in fold_metrics])),
            "mean_precision": float(
                np.mean([m["precision"] for m in fold_metrics])
            ),
            "mean_recall": float(np.mean([m["recall"] for m in fold_metrics])),
            "mean_log_loss": float(np.mean([m["log_loss"] for m in fold_metrics])),
            "n_folds": len(fold_metrics),
            "folds": fold_metrics,
        }

        # Train final model on all data
        self.model = self._create_model()
        self.model.fit(X, y)
        self.feature_columns = list(feature_columns)
        self.training_history.append(agg)

        logger.info(
            "Walk-forward complete: mean_accuracy=%.4f (+/- %.4f), mean_auc=%.4f",
            agg["mean_accuracy"],
            agg["std_accuracy"],
            agg["mean_auc"],
        )
        return agg

    def train_purged_kfold(
        self, df: pd.DataFrame, feature_columns: list[str]
    ) -> dict:
        """Train using purged k-fold cross-validation with embargo.

        Prevents label leakage from overlapping windows by removing
        `embargo` bars around each test fold.
        """
        X = df[feature_columns].copy()
        y = df["target_direction"].astype(int)
        n = len(X)
        fold_size = n // self.config.n_splits
        fold_metrics: list[dict] = []

        for fold in range(self.config.n_splits):
            start = fold * fold_size
            end = start + fold_size if fold < self.config.n_splits - 1 else n

            test_idx = np.arange(start, end)
            # Train on everything except test + embargo
            train_mask = np.ones(n, dtype=bool)
            embargo_start = max(0, start - self.config.embargo)
            embargo_end = min(n, end + self.config.embargo)
            train_mask[embargo_start:embargo_end] = False
            train_idx = np.where(train_mask)[0]

            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model = self._create_model()
            if self.config.model_type == "lightgbm":
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_test, y_test)],
                    callbacks=[
                        lgb.early_stopping(
                            self.config.early_stopping_rounds, verbose=False
                        )
                    ],
                )
            else:
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_test, y_test)],
                    early_stopping_rounds=self.config.early_stopping_rounds,
                    verbose=False,
                )

            metrics = self._evaluate_split(model, X_test, y_test)
            metrics["fold"] = fold
            metrics["n_train"] = len(X_train)
            fold_metrics.append(metrics)

            logger.info(
                "Purged fold %d: accuracy=%.4f, auc=%.4f, f1=%.4f",
                fold,
                metrics["accuracy"],
                metrics["roc_auc"],
                metrics["f1"],
            )

        agg = {
            "mean_accuracy": float(np.mean([m["accuracy"] for m in fold_metrics])),
            "std_accuracy": float(np.std([m["accuracy"] for m in fold_metrics])),
            "mean_auc": float(np.mean([m["roc_auc"] for m in fold_metrics])),
            "std_auc": float(np.std([m["roc_auc"] for m in fold_metrics])),
            "mean_f1": float(np.mean([m["f1"] for m in fold_metrics])),
            "n_folds": len(fold_metrics),
            "folds": fold_metrics,
            "embargo": self.config.embargo,
        }

        # Train final model on all data
        self.model = self._create_model()
        self.model.fit(X, y)
        self.feature_columns = list(feature_columns)
        self.training_history.append(agg)

        logger.info(
            "Purged k-fold complete: mean_accuracy=%.4f (+/- %.4f), mean_auc=%.4f",
            agg["mean_accuracy"],
            agg["std_accuracy"],
            agg["mean_auc"],
        )
        return agg

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predict direction and probability for input features.

        Returns:
            (predictions, probabilities) where predictions are 0/1 and
            probabilities are P(direction=1).
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet")
        X = X[self.feature_columns]
        proba = self.model.predict_proba(X)[:, 1]
        pred = (proba >= self.config.threshold).astype(int)
        return pred, proba

    def predict_signal(self, X: pd.DataFrame) -> np.ndarray:
        """Predict trading signal: 1=buy, -1=sell, 0=hold.

        Hold when probability is close to threshold (uncertain).
        """
        pred, proba = self.predict(X)
        # Hold zone: probability within 0.05 of threshold
        hold_mask = np.abs(proba - self.config.threshold) < 0.05
        signal = np.where(hold_mask, 0, np.where(pred == 1, 1, -1))
        return signal

    def save(self, path: Optional[Path] = None) -> Path:
        """Save the trained model and config to disk."""
        if self.model is None:
            raise RuntimeError("No model to save")
        path = path or (MODEL_DIR / f"{self.config.model_type}_model.joblib")
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model": self.model,
            "config": self.config,
            "feature_columns": self.feature_columns,
            "training_history": self.training_history,
        }
        joblib.dump(payload, path)
        logger.info("Model saved to %s", path)
        return path

    @classmethod
    def load(cls, path: Path) -> "ModelTrainer":
        """Load a trained model from disk."""
        payload = joblib.load(path)
        trainer = cls(config=payload["config"])
        trainer.model = payload["model"]
        trainer.feature_columns = payload["feature_columns"]
        trainer.training_history = payload.get("training_history", [])
        logger.info("Model loaded from %s", path)
        return trainer

    def feature_importance(self) -> pd.DataFrame:
        """Return feature importance DataFrame."""
        if self.model is None:
            raise RuntimeError("Model not trained yet")
        if hasattr(self.model, "feature_importances_"):
            imp = self.model.feature_importances_
        else:
            raise RuntimeError("Model does not support feature_importances_")
        return pd.DataFrame(
            {"feature": self.feature_columns, "importance": imp}
        ).sort_values("importance", ascending=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Smoke test with synthetic data
    import numpy as np

    n = 1000
    rng = np.random.RandomState(42)
    X = pd.DataFrame(
        {
            "f1": rng.randn(n),
            "f2": rng.randn(n),
            "f3": rng.randn(n),
        }
    )
    # Create a target with slight signal
    y = ((X["f1"] * 0.3 + X["f2"] * 0.2 + rng.randn(n) * 0.5) > 0).astype(int)
    df = pd.concat([X, pd.Series(y, name="target_direction")], axis=1)

    trainer = ModelTrainer(config=ModelConfig(model_type="lightgbm", n_splits=3))
    results = trainer.train_walk_forward(df, list(X.columns))
    print(f"\nWalk-forward results: {json.dumps(results, indent=2)[:1000]}")

    imp = trainer.feature_importance()
    print(f"\nFeature importance:\n{imp}")
