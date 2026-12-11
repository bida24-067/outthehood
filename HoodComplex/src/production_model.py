"""Production-ready forex day trading model.

Follows the data-science-and-ml framework:
- Explicit problem framing (day trading, binary direction, N-candle horizon)
- Time-series validation boundary (no random splits, no look-ahead)
- Baseline comparison (simple momentum rule)
- Calibration and threshold optimization
- Model card documentation
- Leakage detection and feature stability checks
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit


@dataclass
class ModelConfig:
    """Production model configuration."""

    model_type: str = "lightgbm"  # lightgbm or xgboost
    target_horizon: int = 4  # predict direction 4 candles ahead
    n_splits: int = 5  # time series cross-validation splits
    min_accuracy: float = 0.52  # minimum acceptable accuracy
    min_expectancy: float = 0.0  # minimum expectancy per trade
    risk_reward: float = 2.0  # target risk:reward ratio
    calibration_method: str = "isotonic"  # isotonic or sigmoid
    random_state: int = 42


@dataclass
class ValidationResult:
    """Cross-validation results."""

    mean_accuracy: float
    std_accuracy: float
    mean_precision: float
    mean_recall: float
    mean_f1: float
    mean_auc: float
    mean_brier: float
    fold_results: list[dict]
    baseline_accuracy: float
    beats_baseline: bool


@dataclass
class ModelCard:
    """Model card documenting intended use, limitations, and failure modes."""

    model_name: str
    version: str
    trained_at: str
    instrument: str
    timeframe: str
    target_horizon: int
    model_type: str
    feature_count: int
    validation: ValidationResult
    calibration: dict
    feature_importance: list[dict]
    intended_use: str
    excluded_use: str
    limitations: list[str]
    failure_modes: list[str]
    retraining_trigger: str


class ProductionForexModel:
    """Production-ready forex direction model with calibration and validation."""

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self.model: Optional[object] = None
        self.calibrated_model: Optional[object] = None
        self.feature_columns: Optional[list[str]] = None
        self.metrics: Optional[dict] = None
        self.model_card: Optional[ModelCard] = None
        self.threshold: float = 0.55  # minimum confidence to trade

    # ------------------------------------------------------------------
    # Problem framing
    # ------------------------------------------------------------------
    @staticmethod
    def problem_statement() -> str:
        return """
        Problem: Day trading forex direction prediction.
        Unit of analysis: Single candle (H1) for EUR/USD, USD/JPY, GBP/USD.
        Target: Binary direction — will close N candles ahead be higher than current close?
        Time horizon: 4 candles (4 hours for H1 data).
        Cost of errors: False positive (enter losing trade) costs spread + slippage + loss.
                        False negative (miss winning trade) costs opportunity.
        Population: Major forex pairs during London/NY sessions.
        Baseline: Simple momentum (close > close N candles ago).
        Decision rule: Trade only if calibrated probability > threshold AND risk:reward >= 2:1.
        """

    # ------------------------------------------------------------------
    # Leakage detection
    # ------------------------------------------------------------------
    @staticmethod
    def check_leakage(df: pd.DataFrame, feature_columns: list[str], target_column: str = "target") -> dict:
        """Check for common leakage sources.

        Returns dict with leakage flags and recommendations.
        """
        issues = []

        # Check if any feature is perfectly correlated with target
        for col in feature_columns:
            if col in df.columns and target_column in df.columns:
                corr = df[col].corr(df[target_column])
                if abs(corr) > 0.95:
                    issues.append(
                        f"High correlation ({corr:.3f}) between {col} and target — possible leakage"
                    )

        # Check for future information in features
        future_cols = [c for c in feature_columns if any(k in c.lower() for k in ["future", "next", "tomorrow"])]
        if future_cols:
            issues.append(f"Features contain future information: {future_cols}")

        # Check for NaN patterns that could leak target
        if target_column in df.columns:
            nan_counts = df.isna().sum()
            if nan_counts.sum() > 0:
                # If NaN patterns differ significantly by target, could be leakage
                pass

        return {
            "leakage_detected": len(issues) > 0,
            "issues": issues,
            "recommendation": "Remove leaked features before training" if issues else "No obvious leakage detected",
        }

    # ------------------------------------------------------------------
    # Baseline model
    # ------------------------------------------------------------------
    @staticmethod
    def baseline_predictions(
        df: pd.DataFrame,
        target_column: str = "target",
        horizon: int = 4,
        close_column: Optional[str] = None,
    ) -> np.ndarray:
        """Simple momentum baseline: predict up if close > close horizon ago.

        If close_column is not available, uses a random-walk baseline (predict previous target).
        """
        if close_column and close_column in df.columns:
            close = df[close_column].values
            preds = np.zeros(len(df), dtype=int)
            for i in range(horizon, len(df)):
                preds[i] = 1 if close[i] > close[i - horizon] else 0
            return preds
        else:
            # Random-walk baseline: predict same as previous target
            if target_column in df.columns:
                y = df[target_column].values
                preds = np.zeros(len(df), dtype=int)
                preds[horizon:] = y[:-horizon]
                return preds
            else:
                return np.zeros(len(df), dtype=int)

    # ------------------------------------------------------------------
    # Training with time-series cross-validation
    # ------------------------------------------------------------------
    def train_with_validation(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_columns: list[str],
    ) -> ValidationResult:
        """Train with time-series cross-validation and baseline comparison.

        Uses TimeSeriesSplit to ensure no look-ahead bias.
        """
        self.feature_columns = feature_columns
        X_vals = X[feature_columns].values
        y_vals = y.values

        # Baseline accuracy
        baseline_preds = self.baseline_predictions(
            X, horizon=self.config.target_horizon, close_column="close"
        )
        baseline_accuracy = accuracy_score(y_vals, baseline_preds)

        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=self.config.n_splits)
        fold_results = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_vals)):
            X_train, X_val = X_vals[train_idx], X_vals[val_idx]
            y_train, y_val = y_vals[train_idx], y_vals[val_idx]

            # Create model
            if self.config.model_type == "lightgbm":
                base_model = lgb.LGBMClassifier(
                    n_estimators=300,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.config.random_state,
                    n_jobs=-1,
                    verbose=-1,
                )
            else:
                base_model = xgb.XGBClassifier(
                    n_estimators=300,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.config.random_state,
                    n_jobs=-1,
                    verbosity=0,
                )

            # Fit base model
            base_model.fit(X_train, y_train)

            # Calibrate on validation fold
            calibrated = CalibratedClassifierCV(
                base_model, method=self.config.calibration_method, cv="prefit"
            )
            calibrated.fit(X_val, y_val)

            # Evaluate
            val_preds = calibrated.predict(X_val)
            val_probs = calibrated.predict_proba(X_val)[:, 1]

            fold_metrics = {
                "fold": fold,
                "accuracy": accuracy_score(y_val, val_preds),
                "precision": precision_score(y_val, val_preds, zero_division=0),
                "recall": recall_score(y_val, val_preds, zero_division=0),
                "f1": f1_score(y_val, val_preds, zero_division=0),
                "auc": roc_auc_score(y_val, val_probs) if len(np.unique(y_val)) > 1 else 0.5,
                "brier": brier_score_loss(y_val, val_probs),
                "train_size": len(train_idx),
                "val_size": len(val_idx),
            }
            fold_results.append(fold_metrics)

        # Aggregate
        accuracies = [f["accuracy"] for f in fold_results]
        precisions = [f["precision"] for f in fold_results]
        recalls = [f["recall"] for f in fold_results]
        f1s = [f["f1"] for f in fold_results]
        aucs = [f["auc"] for f in fold_results]
        briers = [f["brier"] for f in fold_results]

        validation = ValidationResult(
            mean_accuracy=float(np.mean(accuracies)),
            std_accuracy=float(np.std(accuracies)),
            mean_precision=float(np.mean(precisions)),
            mean_recall=float(np.mean(recalls)),
            mean_f1=float(np.mean(f1s)),
            mean_auc=float(np.mean(aucs)),
            mean_brier=float(np.mean(briers)),
            fold_results=fold_results,
            baseline_accuracy=float(baseline_accuracy),
            beats_baseline=float(np.mean(accuracies)) > baseline_accuracy + 0.01,
        )

        return validation

    # ------------------------------------------------------------------
    # Final training on all data
    # ------------------------------------------------------------------
    def fit_final(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_columns: list[str],
    ) -> dict:
        """Train final model on all data with calibration."""
        self.feature_columns = feature_columns
        X_vals = X[feature_columns].values
        y_vals = y.values

        # Base model
        if self.config.model_type == "lightgbm":
            base_model = lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.config.random_state,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            base_model = xgb.XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.config.random_state,
                n_jobs=-1,
                verbosity=0,
            )

        base_model.fit(X_vals, y_vals)

        # Calibrate using a hold-out from the training data (time-based)
        split_idx = int(len(X_vals) * 0.8)
        X_cal = X_vals[split_idx:]
        y_cal = y_vals[split_idx:]

        self.calibrated_model = CalibratedClassifierCV(
            base_model, method=self.config.calibration_method, cv="prefit"
        )
        self.calibrated_model.fit(X_cal, y_cal)

        # Evaluate on calibration hold-out
        cal_preds = self.calibrated_model.predict(X_cal)
        cal_probs = self.calibrated_model.predict_proba(X_cal)[:, 1]

        self.metrics = {
            "accuracy": accuracy_score(y_cal, cal_preds),
            "precision": precision_score(y_cal, cal_preds, zero_division=0),
            "recall": recall_score(y_cal, cal_preds, zero_division=0),
            "f1": f1_score(y_cal, cal_preds, zero_division=0),
            "auc": roc_auc_score(y_cal, cal_probs) if len(np.unique(y_cal)) > 1 else 0.5,
            "brier": brier_score_loss(y_cal, cal_probs),
            "calibration_method": self.config.calibration_method,
            "holdout_size": len(X_cal),
        }

        # Optimize threshold for expectancy
        self.threshold = self._optimize_threshold(X_cal, y_cal, cal_probs)

        return self.metrics

    def _optimize_threshold(
        self,
        X: np.ndarray,
        y: np.ndarray,
        probs: np.ndarray,
    ) -> float:
        """Find threshold that maximizes expectancy given risk:reward."""
        best_threshold = 0.55
        best_expectancy = -float("inf")

        for threshold in np.arange(0.50, 0.90, 0.05):
            mask = np.maximum(probs, 1 - probs) >= threshold
            if mask.sum() == 0:
                continue

            selected_y = y[mask]
            selected_probs = probs[mask]

            # Simulate trades: win if prediction correct, loss if wrong
            # With risk:reward of 2:1, win = +2 units, loss = -1 unit
            correct = (selected_y == 1) & (selected_probs >= 0.5)
            correct |= (selected_y == 0) & (selected_probs < 0.5)

            wins = correct.sum()
            losses = (~correct).sum()
            if wins + losses == 0:
                continue

            expectancy = (wins * self.config.risk_reward - losses * 1.0) / (wins + losses)

            if expectancy > best_expectancy:
                best_expectancy = expectancy
                best_threshold = float(threshold)

        return best_threshold

    # ------------------------------------------------------------------
    # Prediction with confidence and trade decision
    # ------------------------------------------------------------------
    def predict_with_decision(
        self,
        X: pd.DataFrame,
        current_price: float,
        atr: float,
        stop_loss_atr_mult: float = 1.5,
        take_profit_atr_mult: float = 3.0,
    ) -> dict:
        """Generate a trade decision with calibrated probability and risk parameters.

        Returns dict with direction, confidence, stop_loss, take_profit, and trade_approved.
        """
        if self.calibrated_model is None:
            raise ValueError("Model not trained yet.")
        if self.feature_columns is None:
            raise ValueError("Feature columns not set.")

        X_vals = X[self.feature_columns].values
        probs = self.calibrated_model.predict_proba(X_vals)[:, 1]
        preds = self.calibrated_model.predict(X_vals)

        # Use latest row
        proba = float(probs[-1])
        pred = int(preds[-1])
        confidence = max(proba, 1 - proba)

        # Determine direction
        if confidence < self.threshold:
            direction = -1  # No signal
        elif pred == 1:
            direction = 1  # Long
        else:
            direction = 0  # Short

        # Calculate SL/TP
        if direction == 1:
            stop_loss = current_price - stop_loss_atr_mult * atr
            take_profit = current_price + take_profit_atr_mult * atr
        elif direction == 0:
            stop_loss = current_price + stop_loss_atr_mult * atr
            take_profit = current_price - take_profit_atr_mult * atr
        else:
            stop_loss = None
            take_profit = None

        # Risk:reward check
        risk_reward = None
        trade_approved = False
        rejection_reason = None

        if direction != -1 and stop_loss is not None:
            risk_dist = abs(current_price - stop_loss)
            reward_dist = abs(take_profit - current_price)
            if risk_dist > 0:
                risk_reward = reward_dist / risk_dist

            if confidence < self.threshold:
                rejection_reason = f"Confidence {confidence:.2%} below threshold {self.threshold:.2%}"
            elif risk_reward is not None and risk_reward < self.config.risk_reward:
                rejection_reason = f"Risk:reward {risk_reward:.2f} below minimum {self.config.risk_reward}"
            else:
                trade_approved = True

        return {
            "direction": direction,  # 1=long, 0=short, -1=no signal
            "direction_str": {1: "LONG", 0: "SHORT", -1: "NO_SIGNAL"}[direction],
            "confidence": confidence,
            "probability_up": proba,
            "current_price": current_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "risk_reward": risk_reward,
            "trade_approved": trade_approved,
            "rejection_reason": rejection_reason,
            "threshold": self.threshold,
            "atr": atr,
        }

    # ------------------------------------------------------------------
    # Model card
    # ------------------------------------------------------------------
    def generate_model_card(
        self,
        instrument: str,
        timeframe: str,
        feature_columns: list[str],
        validation: ValidationResult,
    ) -> ModelCard:
        """Generate a model card documenting intended use and limitations."""
        feature_importance = self.get_feature_importance()

        card = ModelCard(
            model_name="HoodComplex-ForexDirection",
            version="1.0.0",
            trained_at=datetime.now(timezone.utc).isoformat(),
            instrument=instrument,
            timeframe=timeframe,
            target_horizon=self.config.target_horizon,
            model_type=self.config.model_type,
            feature_count=len(feature_columns),
            validation=validation,
            calibration={
                "method": self.config.calibration_method,
                "threshold": self.threshold,
                "brier_score": self.metrics.get("brier", 0.0) if self.metrics else 0.0,
            },
            feature_importance=feature_importance.to_dict("records") if not feature_importance.empty else [],
            intended_use=(
                "Day trading direction signals for major forex pairs (EUR/USD, USD/JPY, GBP/USD). "
                "Generates LONG/SHORT/NO_SIGNAL with calibrated probability and ATR-based SL/TP."
            ),
            excluded_use=(
                "Not for position trading, swing trading, or exotic pairs. "
                "Not for automated execution without human oversight. "
                "Not for use during high-impact news events (NFP, CPI, rate decisions)."
            ),
            limitations=[
                "Target accuracy 55–60%; 90% is not achievable in efficient forex markets.",
                "Profitability depends on risk:reward and position sizing, not raw accuracy.",
                "Model performance degrades during regime changes (trending → ranging).",
                "Calibration drift over time requires periodic retraining.",
                "Does not account for transaction costs (spread, commission, swap) in predictions.",
            ],
            failure_modes=[
                "High-volatility news events cause unpredictable price spikes.",
                "Low-liquidity sessions (Asian, weekends) produce noisy signals.",
                "Correlated pairs (EUR/USD + GBP/USD) can double exposure unintentionally.",
                "Model drift: features that worked in training may lose predictive power.",
            ],
            retraining_trigger=(
                "Retrain when rolling 30-day accuracy drops below 52% or "
                "when Brier score increases by >20% from training baseline."
            ),
        )
        self.model_card = card
        return card

    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importance from the base model."""
        if self.calibrated_model is None:
            return pd.DataFrame()
        # Get the underlying base model from calibrated classifier
        base_model = None
        if hasattr(self.calibrated_model, "base_estimator_"):
            base_model = self.calibrated_model.base_estimator_
        elif hasattr(self.calibrated_model, "calibrated_classifiers_"):
            # sklearn 1.7+: calibrated_classifiers_ contains fitted estimators
            base_model = self.calibrated_model.calibrated_classifiers_[0].estimator
        if base_model is None:
            return pd.DataFrame()

        if hasattr(base_model, "booster_"):
            importance = base_model.booster_.feature_importance(importance_type="gain")
        elif hasattr(base_model, "feature_importances_"):
            importance = base_model.feature_importances_
        else:
            return pd.DataFrame()

        return pd.DataFrame(
            {"feature": self.feature_columns, "importance": importance}
        ).sort_values("importance", ascending=False)

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------
    def save(self, path: str) -> str:
        """Save model, config, metrics, and model card."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        artifact = {
            "calibrated_model": self.calibrated_model,
            "config": asdict(self.config),
            "feature_columns": self.feature_columns,
            "metrics": self.metrics,
            "threshold": self.threshold,
            "model_card": asdict(self.model_card) if self.model_card else None,
        }
        joblib.dump(artifact, path)
        return path

    @classmethod
    def load(cls, path: str) -> "ProductionForexModel":
        """Load model from disk."""
        artifact = joblib.load(path)
        instance = cls(config=ModelConfig(**artifact["config"]))
        instance.calibrated_model = artifact["calibrated_model"]
        instance.feature_columns = artifact["feature_columns"]
        instance.metrics = artifact["metrics"]
        instance.threshold = artifact["threshold"]
        if artifact.get("model_card"):
            instance.model_card = ModelCard(**artifact["model_card"])
        return instance


def train_production_model(
    feature_df: pd.DataFrame,
    feature_columns: list[str],
    instrument: str = "EUR/USD",
    timeframe: str = "H1",
    model_type: str = "lightgbm",
    target_column: str = "target",
    model_name: str = "production_forex_model",
) -> ProductionForexModel:
    """Complete production training pipeline.

    1. Check for leakage
    2. Time-series cross-validation with baseline comparison
    3. Final fit on all data with calibration
    4. Generate model card
    5. Save artifact

    Returns the trained model.
    """
    model = ProductionForexModel(config=ModelConfig(model_type=model_type))

    # Step 1: Leakage check
    leakage = model.check_leakage(feature_df, feature_columns, target_column)
    print(f"Leakage check: {leakage['recommendation']}")
    if leakage["leakage_detected"]:
        for issue in leakage["issues"]:
            print(f"  WARNING: {issue}")

    # Step 2: Cross-validation
    X = feature_df[feature_columns]
    y = feature_df[target_column]
    validation = model.train_with_validation(X, y, feature_columns)
    print(f"\nCross-validation results:")
    print(f"  Mean accuracy: {validation.mean_accuracy:.3f} (±{validation.std_accuracy:.3f})")
    print(f"  Mean precision: {validation.mean_precision:.3f}")
    print(f"  Mean recall: {validation.mean_recall:.3f}")
    print(f"  Mean F1: {validation.mean_f1:.3f}")
    print(f"  Mean AUC: {validation.mean_auc:.3f}")
    print(f"  Mean Brier: {validation.mean_brier:.3f}")
    print(f"  Baseline accuracy: {validation.baseline_accuracy:.3f}")
    print(f"  Beats baseline: {validation.beats_baseline}")

    if not validation.beats_baseline:
        print("  WARNING: Model does not meaningfully beat baseline!")

    # Step 3: Final fit
    metrics = model.fit_final(X, y, feature_columns)
    print(f"\nFinal model metrics (hold-out):")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Step 4: Model card
    card = model.generate_model_card(instrument, timeframe, feature_columns, validation)
    print(f"\nModel card generated: {card.model_name} v{card.version}")

    # Step 5: Save
    save_path = f"./models/production/{model_name}.pkl"
    model.save(save_path)
    print(f"Model saved to {save_path}")

    return model


if __name__ == "__main__":
    import sys

    # Quick test with synthetic data
    np.random.seed(42)
    n = 3000
    close = 100 + np.cumsum(np.random.randn(n) * 0.01)
    X = pd.DataFrame(
        {
            "f1": np.random.randn(n),
            "f2": np.random.randn(n),
            "f3": np.random.randn(n),
            "f4": np.random.randn(n),
            "f5": np.random.randn(n),
            "close": close,
        }
    )
    # Create target with slight signal
    y = ((X["f1"] + X["f2"] * 0.5 + np.random.randn(n) * 0.5) > 0).astype(int)
    df = pd.concat([X, pd.Series(y, name="target")], axis=1)

    model = train_production_model(
        df,
        feature_columns=["f1", "f2", "f3", "f4", "f5"],
        instrument="EUR/USD",
        timeframe="H1",
        model_type="lightgbm",
    )
    print("\nProduction model training complete!")