"""TDD tests for drift monitoring module."""

import numpy as np
import pandas as pd
import pytest

from src.drift_monitoring import DriftAlert, DriftMonitor, DriftReport


class TestDriftAlert:
    """Test the DriftAlert dataclass."""

    def test_creation(self):
        """Test DriftAlert creation."""
        alert = DriftAlert(
            timestamp="2024-01-01",
            drift_type="prediction",
            metric="ks_p_value",
            current_value=0.01,
            reference_value=0.5,
            drift_score=0.99,
            threshold=0.05,
            alert=True,
            recommendation="Retrain model",
        )
        assert alert.drift_type == "prediction"
        assert bool(alert.alert) is True
        assert alert.drift_score == 0.99


class TestDriftMonitor:
    """Test the DriftMonitor class."""

    def test_initialization(self):
        """Test DriftMonitor initialization."""
        monitor = DriftMonitor()
        assert monitor.reference_data is None
        assert monitor.reference_predictions is None
        assert monitor.reference_accuracy is None
        assert monitor.alert_thresholds["prediction_ks"] == 0.05
        assert monitor.alert_thresholds["feature_ks"] == 0.05
        assert monitor.alert_thresholds["performance_accuracy_drop"] == 0.05
        assert len(monitor.alert_history) == 0

    def test_custom_thresholds(self):
        """Test custom alert thresholds."""
        thresholds = {
            "prediction_ks": 0.01,
            "feature_ks": 0.01,
            "performance_accuracy_drop": 0.10,
            "performance_brier_increase": 0.30,
            "regime_volatility_change": 0.30,
        }
        monitor = DriftMonitor(alert_thresholds=thresholds)
        assert monitor.alert_thresholds["prediction_ks"] == 0.01

    def test_check_prediction_drift_no_reference(self):
        """Test prediction drift without reference data."""
        monitor = DriftMonitor()
        alert = monitor.check_prediction_drift(np.array([0.1, 0.2, 0.3]))

        assert bool(alert.alert) is False
        assert alert.drift_type == "prediction"
        assert "No reference predictions" in alert.recommendation

    def test_check_prediction_drift_with_reference(self):
        """Test prediction drift with reference data."""
        monitor = DriftMonitor(reference_predictions=np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        alert = monitor.check_prediction_drift(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))

        # Same distribution should not trigger alert
        assert bool(alert.alert) is False
        assert alert.drift_score == 0.0

    def test_check_prediction_drift_different_distribution(self):
        """Test prediction drift with different distribution."""
        monitor = DriftMonitor(reference_predictions=np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        alert = monitor.check_prediction_drift(np.array([0.8, 0.9, 0.95, 0.99, 1.0]))

        # Very different distribution should trigger alert
        assert bool(alert.alert) is True
        assert alert.drift_score > 0.5

    def test_check_feature_drift_no_reference(self):
        """Test feature drift without reference data."""
        monitor = DriftMonitor()
        df = pd.DataFrame({"feature1": [1, 2, 3]})
        alerts = monitor.check_feature_drift(df, ["feature1"])

        assert len(alerts) == 1
        assert bool(alerts[0].alert) is False
        assert "No reference data" in alerts[0].recommendation

    def test_check_feature_drift_stable(self):
        """Test feature drift with stable distribution."""
        monitor = DriftMonitor(
            reference_data=pd.DataFrame({"feature1": [1, 2, 3, 4, 5]})
        )
        df = pd.DataFrame({"feature1": [1, 2, 3, 4, 5]})
        alerts = monitor.check_feature_drift(df, ["feature1"])

        assert len(alerts) == 1
        assert bool(alerts[0].alert) is False

    def test_check_performance_drift_no_reference(self):
        """Test performance drift without reference accuracy."""
        monitor = DriftMonitor()
        alerts = monitor.check_performance_drift(current_accuracy=0.55, current_brier=0.25)

        # No reference accuracy, so no accuracy drift check
        accuracy_alerts = [a for a in alerts if a.metric == "accuracy_drop"]
        assert len(accuracy_alerts) == 0

    def test_check_performance_drift_with_reference(self):
        """Test performance drift with reference accuracy."""
        monitor = DriftMonitor(reference_accuracy=0.60)
        alerts = monitor.check_performance_drift(current_accuracy=0.50, current_brier=0.25)

        accuracy_alerts = [a for a in alerts if a.metric == "accuracy_drop"]
        assert len(accuracy_alerts) == 1
        # 0.50 vs 0.60 is a 16.7% drop, which exceeds 5% threshold
        assert accuracy_alerts[0].alert is True

    def test_check_performance_drift_stable(self):
        """Test performance drift when stable."""
        monitor = DriftMonitor(reference_accuracy=0.60)
        alerts = monitor.check_performance_drift(current_accuracy=0.58, current_brier=0.25)

        accuracy_alerts = [a for a in alerts if a.metric == "accuracy_drop"]
        assert len(accuracy_alerts) == 1
        # 0.58 vs 0.60 is a 3.3% drop, below 5% threshold
        assert accuracy_alerts[0].alert is False

    def test_check_regime_change_insufficient_data(self):
        """Test regime change with insufficient data."""
        monitor = DriftMonitor()
        df = pd.DataFrame({"close": [1.0, 2.0]})  # Only 2 rows
        alert = monitor.check_regime_change(df, lookback=24)

        assert bool(alert.alert) is False
        assert "Insufficient data" in alert.recommendation

    def test_check_regime_change_stable(self):
        """Test regime change with stable volatility."""
        np.random.seed(42)
        n = 200
        prices = 100 + np.cumsum(np.random.randn(n) * 0.01)
        df = pd.DataFrame({"close": prices})

        monitor = DriftMonitor()
        alert = monitor.check_regime_change(df, lookback=50)

        # Same data used for both recent and historical, so should be stable
        assert bool(alert.alert) is False

    def test_generate_report(self):
        """Test full drift report generation."""
        monitor = DriftMonitor()
        report = monitor.generate_report(
            instrument="EUR/USD",
            timeframe="H1",
        )

        assert isinstance(report, DriftReport)
        assert report.instrument == "EUR/USD"
        assert report.timeframe == "H1"
        assert isinstance(report.alerts, list)
        assert isinstance(report.retraining_recommended, bool)
        assert "total_alerts" in report.details

    def test_generate_report_with_alerts(self):
        """Test report generation with triggered alerts."""
        monitor = DriftMonitor(reference_accuracy=0.60)
        report = monitor.generate_report(
            instrument="EUR/USD",
            timeframe="H1",
            current_accuracy=0.45,  # Big drop from 0.60
        )

        assert report.retraining_recommended is True
        assert report.details["active_alerts"] > 0

    def test_overall_drift_score(self):
        """Test overall drift score calculation."""
        monitor = DriftMonitor(reference_accuracy=0.60)
        report = monitor.generate_report(
            instrument="EUR/USD",
            timeframe="H1",
            current_accuracy=0.45,
        )

        # Should have at least one alert with drift score > 0
        alert_scores = [a.drift_score for a in report.alerts if a.alert]
        if alert_scores:
            assert report.overall_drift_score > 0


class TestDriftReport:
    """Test the DriftReport dataclass."""

    def test_creation(self):
        """Test DriftReport creation."""
        report = DriftReport(
            timestamp="2024-01-01",
            instrument="EUR/USD",
            timeframe="H1",
            alerts=[],
            overall_drift_score=0.0,
            retraining_recommended=False,
            details={"total_alerts": 0, "active_alerts": 0},
        )
        assert report.instrument == "EUR/USD"
        assert report.retraining_recommended is False