"""Model improvement for HoodComplex2.

Implements hyperparameter tuning, feature selection, and ensemble methods
to improve model accuracy and expectancy beyond the baseline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from .model_trainer import ModelConfig, ModelTrainer

logger = logging.getLogger(__name__)


@dataclass
class TuningResult:
    """Results of hyperparameter tuning."""

    best_params: dict
    best_score: float
    best_auc: float
    all_results: list[dict] = field(default_factory=list)


class ModelImprover:
    """Improves model performance through tuning and feature selection."""

    def __init__(
        self,
        base_config: Optional[ModelConfig] = None,
        n_splits: int = 5,
    ) -> None:
        self.base_config = base_config or ModelConfig()
        self.n_splits = n_splits

    def tune_hyperparameters(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        param_grid: Optional[dict] = None,
    ) -> TuningResult:
        """Tune LightGBM hyperparameters using time-series cross-validation.

        Args:
            df: DataFrame with features and target.
            feature_columns: List of feature column names.
            param_grid: Grid of parameters to search. If None, uses a default
                grid focused on regularization to prevent overfitting.

        Returns:
            TuningResult with best parameters and scores.
        """
        if param_grid is None:
            param_grid = {
                "num_leaves": [15, 31, 63],
                "learning_rate": [0.01, 0.05, 0.1],
                "feature_fraction": [0.6, 0.8, 1.0],
                "bagging_fraction": [0.6, 0.8, 1.0],
                "min_child_samples": [10, 20, 50],
                "lambda_l1": [0.0, 0.1, 1.0],
                "lambda_l2": [0.0, 0.1, 1.0],
            }

        X = df[feature_columns].copy()
        y = df["target_direction"].astype(int)

        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        best_score = -np.inf
        best_params: dict = {}
        all_results: list[dict] = []

        # Generate parameter combinations (simple grid, limited for speed)
        import itertools

        keys = list(param_grid.keys())
        values = list(param_grid.values())

        # Limit combinations to avoid excessive runtime
        max_combinations = 30
        combinations = list(itertools.product(*values))[:max_combinations]

        for combo in combinations:
            params = dict(zip(keys, combo))
            fold_scores: list[float] = []
            fold_aucs: list[float] = []

            for train_idx, test_idx in tscv.split(X):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                model_params = {
                    "objective": "binary",
                    "metric": "auc",
                    "boosting_type": "gbdt",
                    "verbose": -1,
                    "random_state": 42,
                    "n_estimators": 300,
                    **params,
                }
                model = lgb.LGBMClassifier(**model_params)
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_test, y_test)],
                    callbacks=[
                        lgb.early_stopping(30, verbose=False)
                    ],
                )

                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1]

                acc = accuracy_score(y_test, y_pred)
                try:
                    auc = roc_auc_score(y_test, y_proba)
                except ValueError:
                    auc = 0.5

                fold_scores.append(acc)
                fold_aucs.append(auc)

            mean_acc = float(np.mean(fold_scores))
            mean_auc = float(np.mean(fold_aucs))

            all_results.append(
                {
                    "params": params,
                    "mean_accuracy": mean_acc,
                    "mean_auc": mean_auc,
                }
            )

            # Primary metric: AUC (better for imbalanced/noisy targets)
            if mean_auc > best_score:
                best_score = mean_auc
                best_params = dict(params)

        logger.info(
            "Hyperparameter tuning complete: best_auc=%.4f, best_params=%s",
            best_score,
            best_params,
        )

        return TuningResult(
            best_params=best_params,
            best_score=best_score,
            best_auc=best_score,
            all_results=all_results,
        )

    def select_features(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        k: int = 20,
    ) -> list[str]:
        """Select top-k features using ANOVA F-value.

        Args:
            df: DataFrame with features and target.
            feature_columns: List of candidate feature columns.
            k: Number of features to select.

        Returns:
            List of selected feature column names.
        """
        X = df[feature_columns].copy()
        y = df["target_direction"].astype(int)

        # Remove any NaN rows
        mask = X.notna().all(axis=1) & y.notna()
        X = X[mask]
        y = y[mask]

        k = min(k, len(feature_columns))
        selector = SelectKBest(score_func=f_classif, k=k)
        selector.fit(X, y)

        selected_mask = selector.get_support()
        selected = [col for col, selected_flag in zip(feature_columns, selected_mask) if selected_flag]

        # Get scores for logging
        scores = selector.scores_
        feature_scores = list(zip(feature_columns, scores))
        feature_scores.sort(key=lambda x: x[1], reverse=True)

        logger.info(
            "Feature selection: selected %d/%d features",
            len(selected),
            len(feature_columns),
        )
        for col, score in feature_scores[:10]:
            logger.info("  %s: score=%.2f", col, score)

        return selected

    def train_improved_model(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        tune: bool = True,
        feature_select: bool = True,
        n_features: int = 20,
    ) -> ModelTrainer:
        """Train an improved model with optional tuning and feature selection.

        Args:
            df: DataFrame with features and target.
            feature_columns: List of candidate feature columns.
            tune: Whether to run hyperparameter tuning.
            feature_select: Whether to run feature selection.
            n_features: Number of features to select if feature_select is True.

        Returns:
            Trained ModelTrainer with the improved model.
        """
        selected_features = list(feature_columns)
        config = ModelConfig(
            model_type="lightgbm",
            n_splits=self.n_splits,
            lgb_params=self.base_config.lgb_params.copy(),
        )

        if tune:
            tuning_result = self.tune_hyperparameters(df, feature_columns)
            config.lgb_params.update(tuning_result.best_params)
            logger.info("Applied tuned hyperparameters: %s", tuning_result.best_params)

        if feature_select:
            selected_features = self.select_features(df, feature_columns, k=n_features)
            logger.info("Using %d selected features", len(selected_features))

        trainer = ModelTrainer(config=config)
        results = trainer.train_walk_forward(df, selected_features)

        logger.info(
            "Improved model: mean_accuracy=%.4f, mean_auc=%.4f",
            results["mean_accuracy"],
            results["mean_auc"],
        )

        return trainer


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick smoke test with synthetic data
    import numpy as np

    n = 800
    rng = np.random.RandomState(42)
    X = pd.DataFrame(
        {
            "f1": rng.randn(n),
            "f2": rng.randn(n),
            "f3": rng.randn(n),
            "f4": rng.randn(n),
            "f5": rng.randn(n),
        }
    )
    # Create target with signal in f1, f2
    y = ((X["f1"] * 0.4 + X["f2"] * 0.3 + rng.randn(n) * 0.6) > 0).astype(int)
    df = pd.concat([X, pd.Series(y, name="target_direction")], axis=1)

    improver = ModelImprover(n_splits=3)
    trainer = improver.train_improved_model(
        df,
        list(X.columns),
        tune=True,
        feature_select=True,
        n_features=3,
    )

    imp = trainer.feature_importance()
    print(f"\nTop features:\n{imp.head(5).to_string(index=False)}")
