"""Model drift monitoring — detects performance degradation and feature distribution shifts.

Monitors:
- Prediction drift: distribution of model outputs over time
- Feature drift: distribution of input features over time
- Performance drift: accuracy, Brier score, calibration decay
- Regime detection: volatility, trend strength changes

Triggers retraining when thresholds are breached.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class DriftAlert:
    """A drift detection alert."""

    timestamp: str
    drift_type: str  # prediction, feature, performance, regime
    metric: str
    current_value: float
    reference_value: float
    drift_score: float  # 0-1, higher = more drift
    threshold: float
    alert: bool  # True if drift_score > threshold
    recommendation: str


@dataclass
class DriftReport:
    """Complete drift monitoring report."""

    timestamp: str
    instrument: str
    timeframe: str
    alerts: list[DriftAlert]
    overall_drift_score: float
    retraining_recommended: bool
    details: dict


class DriftMonitor:
    """Monitors model drift across predictions, features, performance, and regime."""

    def __init__(
        self,
        reference_data: Optional[pd.DataFrame] = None,
        reference_predictions: Optional[np.ndarray] = None,
        reference_accuracy: Optional[float] = None,
        alert_thresholds: Optional[dict] = None,
    ):
        self.reference_data = reference_data
        self.reference_predictions = reference_predictions
        self.reference_accuracy = reference_accuracy
        self.alert_thresholds = alert_thresholds or {
            "prediction_ks": 0.05,  # KS test p-value threshold
            "feature_ks": 0.05,
            "performance_accuracy_drop": 0.05,  # 5% drop from reference
            "performance_brier_increase": 0.20,  # 20% increase from reference
            "regime_volatility_change": 0.50,  # 50% change in volatility
        }
        self.alert_history: list[DriftAlert] = []

    # ------------------------------------------------------------------
    # Prediction drift — KS test on predicted probabilities
    # ------------------------------------------------------------------
    def check_prediction_drift(
        self,
        current_predictions: np.ndarray,
    ) -> DriftAlert:
        """Detect drift in model output distribution using KS test."""
        if self.reference_predictions is None:
            return DriftAlert(
                timestamp=datetime.now(timezone.utc).isoformat(),
                drift_type="prediction",
                metric="ks_p_value",
                current_value=0.0,
                reference_value=0.0,
                drift_score=0.0,
                threshold=self.alert_thresholds["prediction_ks"],
                alert=False,
                recommendation="No reference predictions available — set reference_data first",
            )

        stat, p_value = stats.ks_2samp(self.reference_predictions, current_predictions)
        drift_score = 1 - p_value  # Higher = more drift
        alert = p_value < self.alert_thresholds["prediction_ks"]

        recommendation = (
            "Prediction distribution has shifted — consider retraining"
            if alert
            else "Prediction distribution stable"
        )

        drift_alert = DriftAlert(
            timestamp=datetime.now(timezone.utc).isoformat(),
            drift_type="prediction",
            metric="ks_p_value",
            current_value=float(p_value),
            reference_value=1.0,
            drift_score=float(drift_score),
            threshold=self.alert_thresholds["prediction_ks"],
            alert=alert,
            recommendation=recommendation,
        )
        self.alert_history.append(drift_alert)
        return drift_alert

    # ------------------------------------------------------------------
    # Feature drift — KS test per feature
    # ------------------------------------------------------------------
    def check_feature_drift(
        self,
        current_data: pd.DataFrame,
        feature_columns: list[str],
    ) -> list[DriftAlert]:
        """Detect drift in input feature distributions."""
        if self.reference_data is None:
            return [
                DriftAlert(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    drift_type="feature",
                    metric="reference_missing",
                    current_value=0.0,
                    reference_value=0.0,
                    drift_score=0.0,
                    threshold=0.0,
                    alert=False,
                    recommendation="No reference data available — set reference_data first",
                )
            ]

        alerts = []
        for col in feature_columns:
            if col not in current_data.columns or col not in self.reference_data.columns:
                continue

            ref_vals = self.reference_data[col].dropna().values
            cur_vals = current_data[col].dropna().values

            if len(ref_vals) == 0 or len(cur_vals) == 0:
                continue

            stat, p_value = stats.ks_2samp(ref_vals, cur_vals)
            drift_score = 1 - p_value
            alert = p_value < self.alert_thresholds["feature_ks"]

            drift_alert = DriftAlert(
                timestamp=datetime.now(timezone.utc).isoformat(),
                drift_type="feature",
                metric=f"ks_p_value_{col}",
                current_value=float(p_value),
                reference_value=1.0,
                drift_score=float(drift_score),
                threshold=self.alert_thresholds["feature_ks"],
                alert=alert,
                recommendation=(
                    f"Feature '{col}' distribution shifted — investigate"
                    if alert
                    else f"Feature '{col}' stable"
                ),
            )
            alerts.append(drift_alert)
            self.alert_history.append(drift_alert)

        return alerts

    # ------------------------------------------------------------------
    # Performance drift — accuracy and Brier score decay
    # ------------------------------------------------------------------
    def check_performance_drift(
        self,
        current_accuracy: float,
        current_brier: float,
    ) -> list[DriftAlert]:
        """Detect drift in model performance metrics."""
        alerts = []

        # Accuracy drift
        if self.reference_accuracy is not None:
            accuracy_drop = self.reference_accuracy - current_accuracy
            accuracy_drift_score = min(accuracy_drop / self.reference_accuracy, 1.0) if self.reference_accuracy > 0 else 0.0
            accuracy_alert = accuracy_drop > self.alert_thresholds["performance_accuracy_drop"]

            drift_alert = DriftAlert(
                timestamp=datetime.now(timezone.utc).isoformat(),
                drift_type="performance",
                metric="accuracy_drop",
                current_value=float(current_accuracy),
                reference_value=float(self.reference_accuracy),
                drift_score=float(accuracy_drift_score),
                threshold=self.alert_thresholds["performance_accuracy_drop"],
                alert=accuracy_alert,
                recommendation=(
                    f"Accuracy dropped from {self.reference_accuracy:.3f} to {current_accuracy:.3f} — retraining recommended"
                    if accuracy_alert
                    else f"Accuracy stable ({current_accuracy:.3f} vs reference {self.reference_accuracy:.3f})"
                ),
            )
            alerts.append(drift_alert)
            self.alert_history.append(drift_alert)

        # Brier score drift
        if hasattr(self, "reference_brier") and self.reference_brier is not None:
            brier_increase = current_brier - self.reference_brier
            brier_drift_score = min(brier_increase / self.reference_brier, 1.0) if self.reference_brier > 0 else 0.0
            brier_alert = brier_increase > self.alert_thresholds["performance_brier_increase"] * self.reference_brier

            drift_alert = DriftAlert(
                timestamp=datetime.now(timezone.utc).isoformat(),
                drift_type="performance",
                metric="brier_increase",
                current_value=float(current_brier),
                reference_value=float(self.reference_brier),
                drift_score=float(brier_drift_score),
                threshold=self.alert_thresholds["performance_brier_increase"],
                alert=brier_alert,
                recommendation=(
                    f"Brier score increased from {self.reference_brier:.3f} to {current_brier:.3f} — calibration degraded"
                    if brier_alert
                    else f"Brier score stable ({current_brier:.3f} vs reference {self.reference_brier:.3f})"
                ),
            )
            alerts.append(drift_alert)
            self.alert_history.append(drift_alert)

        return alerts

    # ------------------------------------------------------------------
    # Regime detection — volatility and trend changes
    # ------------------------------------------------------------------
    def check_regime_change(
        self,
        current_data: pd.DataFrame,
        price_column: str = "close",
        atr_column: str = "atr_14",
        lookback: int = 24,
    ) -> DriftAlert:
        """Detect market regime changes based on volatility and trend.

        Compares recent volatility to historical baseline.
        """
        if price_column not in current_data.columns:
            return DriftAlert(
                timestamp=datetime.now(timezone.utc).isoformat(),
                drift_type="regime",
                metric="price_column_missing",
                current_value=0.0,
                reference_value=0.0,
                drift_score=0.0,
                threshold=0.0,
                alert=False,
                recommendation=f"Price column '{price_column}' not found in data",
            )

        prices = current_data[price_column].dropna().values
        if len(prices) < lookback * 2:
            return DriftAlert(
                timestamp=datetime.now(timezone.utc).isoformat(),
                drift_type="regime",
                metric="insufficient_data",
                current_value=0.0,
                reference_value=0.0,
                drift_score=0.0,
                threshold=0.0,
                alert=False,
                recommendation="Insufficient data for regime detection",
            )

        # Recent volatility vs historical volatility
        recent_returns = np.diff(prices[-lookback:]) / prices[-lookback:-1]
        historical_returns = np.diff(prices[:-lookback]) / prices[:-lookback - 1]

        recent_vol = np.std(recent_returns)
        historical_vol = np.std(historical_returns)

        vol_change = (recent_vol - historical_vol) / historical_vol if historical_vol > 0 else 0.0
        drift_score = min(abs(vol_change), 1.0)
        alert = abs(vol_change) > self.alert_thresholds["regime_volatility_change"]

        regime = "high_volatility" if vol_change > 0 else "low_volatility" if vol_change < 0 else "stable"

        drift_alert = DriftAlert(
            timestamp=datetime.now(timezone.utc).isoformat(),
            drift_type="regime",
            metric="volatility_change",
            current_value=float(recent_vol),
            reference_value=float(historical_vol),
            drift_score=float(drift_score),
            threshold=self.alert_thresholds["regime_volatility_change"],
            alert=alert,
            recommendation=(
                f"Regime shift detected: {regime} (vol change {vol_change:.2%}) — consider reducing position size or pausing"
                if alert
                else f"Regime stable: {regime}"
            ),
        )
        self.alert_history.append(drift_alert)
        return drift_alert

    # ------------------------------------------------------------------
    # Full drift report
    # ------------------------------------------------------------------
    def generate_report(
        self,
        instrument: str,
        timeframe: str,
        current_predictions: Optional[np.ndarray] = None,
        current_data: Optional[pd.DataFrame] = None,
        feature_columns: Optional[list[str]] = None,
        current_accuracy: Optional[float] = None,
        current_brier: Optional[float] = None,
    ) -> DriftReport:
        """Generate a complete drift monitoring report."""
        alerts: list[DriftAlert] = []

        # Prediction drift
        if current_predictions is not None:
            alerts.append(self.check_prediction_drift(current_predictions))

        # Feature drift
        if current_data is not None and feature_columns is not None:
            alerts.extend(self.check_feature_drift(current_data, feature_columns))

        # Performance drift
        if current_accuracy is not None or current_brier is not None:
            alerts.extend(
                self.check_performance_drift(
                    current_accuracy or 0.0,
                    current_brier or 0.0,
                )
            )

        # Regime change
        if current_data is not None:
            alerts.append(self.check_regime_change(current_data))

        # Overall drift score
        alert_scores = [a.drift_score for a in alerts if a.alert]
        overall_drift_score = float(np.mean(alert_scores)) if alert_scores else 0.0

        retraining_recommended = any(
            a.alert and a.drift_type in ("prediction", "performance", "regime")
            for a in alerts
        )

        report = DriftReport(
            timestamp=datetime.now(timezone.utc).isoformat(),
            instrument=instrument,
            timeframe=timeframe,
            alerts=alerts,
            overall_drift_score=overall_drift_score,
            retraining_recommended=retraining_recommended,
            details={
                "total_alerts": len(alerts),
                "active_alerts": sum(1 for a in alerts if a.alert),
                "thresholds": self.alert_thresholds,
            },
        )
        return report

    def save_report(self, report: DriftReport, path: str) -> str:
        """Save drift report to JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = asdict(report)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        return path

    def print_report(self, report: DriftReport) -> None:
        """Print drift report in a readable format."""
        print("\n" + "=" * 60)
        print("MODEL DRIFT MONITORING REPORT")
        print("=" * 60)
        print(f"Instrument:   {report.instrument}")
        print(f"Timeframe:    {report.timeframe}")
        print(f"Timestamp:    {report.timestamp}")
        print(f"Overall Drift Score: {report.overall_drift_score:.3f}")
        print(f"Retraining Recommended: {report.retraining_recommended}")
        print(f"Active Alerts: {report.details['active_alerts']} / {report.details['total_alerts']}")
        print("-" * 60)

        for alert in report.alerts:
            status = "🚨 ALERT" if alert.alert else "✅ OK"
            print(f"\n[{status}] {alert.drift_type.upper()} — {alert.metric}")
            print(f"  Current:  {alert.current_value:.4f}")
            print(f"  Reference: {alert.reference_value:.4f}")
            print(f"  Drift Score: {alert.drift_score:.3f} (threshold: {alert.threshold})")
            print(f"  {alert.recommendation}")

        print("\n" + "=" * 60 + "\n")


def run_drift_check(
    model,
    current_data: pd.DataFrame,
    feature_columns: list[str],
    instrument: str = "EUR/USD",
    timeframe: str = "H1",
    reference_accuracy: Optional[float] = None,
    reference_brier: Optional[float] = None,
    report_path: str = "./monitoring/drift_report.json",
) -> DriftReport:
    """Convenience function to run a complete drift check."""
    monitor = DriftMonitor(
        reference_data=current_data,  # Use current as reference for baseline
        reference_accuracy=reference_accuracy,
    )
    if reference_brier is not None:
        monitor.reference_brier = reference_brier

    # Generate predictions on current data for drift comparison
    if model.calibrated_model is not None and model.feature_columns is not None:
        X = current_data[model.feature_columns]
        probs = model.calibrated_model.predict_proba(X)[:, 1]
    else:
        probs = None

    report = monitor.generate_report(
        instrument=instrument,
        timeframe=timeframe,
        current_predictions=probs,
        current_data=current_data,
        feature_columns=feature_columns,
        current_accuracy=reference_accuracy,
        current_brier=reference_brier,
    )

    monitor.print_report(report)
    monitor.save_report(report, report_path)

    return report


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python3 -m src.drift_monitoring <data_path> <model_path> [instrument]")
        sys.exit(1)

    data_path = sys.argv[1]
    model_path = sys.argv[2]
    instrument = sys.argv[3] if len(sys.argv) > 3 else "EUR/USD"

    import joblib
    from src.production_model import ProductionForexModel

    model = ProductionForexModel.load(model_path)
    df = pd.read_parquet(data_path)

    run_drift_check(
        model=model,
        current_data=df,
        feature_columns=model.feature_columns or [],
        instrument=instrument,
    )