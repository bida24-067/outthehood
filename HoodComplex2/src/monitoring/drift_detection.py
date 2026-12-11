"""Model drift detection for HoodComplex2.

Monitors model performance degradation and feature distribution drift
to alert when retraining is needed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

DRIFT_DIR = Path(__file__).resolve().parents[3] / "data" / "drift"


@dataclass
class DriftReport:
    """Result of a drift detection check."""

    timestamp: str
    feature: str
    reference_mean: float
    current_mean: float
    reference_std: float
    current_std: float
    ks_statistic: float
    ks_pvalue: float
    drift_detected: bool
    drift_score: float


@dataclass
class PerformanceDriftReport:
    """Result of performance drift detection."""

    timestamp: str
    window_start: str
    window_end: str
    n_trades: int
    win_rate: float
    expectancy_r: float
    profit_factor: float
    max_drawdown_pct: float
    sharpe_ratio: float
    performance_degraded: bool
    degradation_reasons: list[str] = field(default_factory=list)


class DriftDetector:
    """Detects feature distribution drift and performance degradation."""

    def __init__(
        self,
        reference_data: Optional[pd.DataFrame] = None,
        feature_columns: Optional[list[str]] = None,
        drift_dir: Optional[Path] = None,
    ) -> None:
        self.reference_data = reference_data
        self.feature_columns = feature_columns or []
        self.drift_dir = drift_dir or DRIFT_DIR
        self.drift_dir.mkdir(parents=True, exist_ok=True)
        self._drift_reports: list[DriftReport] = []
        self._performance_reports: list[PerformanceDriftReport] = []

    def set_reference(self, df: pd.DataFrame, feature_columns: list[str]) -> None:
        """Set the reference distribution for drift comparison."""
        self.reference_data = df
        self.feature_columns = list(feature_columns)
        logger.info("Reference distribution set with %d rows, %d features", len(df), len(feature_columns))

    def detect_feature_drift(
        self,
        current_data: pd.DataFrame,
        feature_columns: Optional[list[str]] = None,
        p_threshold: float = 0.05,
    ) -> list[DriftReport]:
        """Detect drift in feature distributions using Kolmogorov-Smirnov test.

        Compares current feature distributions against the reference distribution.
        A low p-value (< threshold) indicates the distributions are significantly
        different, suggesting drift.

        Args:
            current_data: Recent data to compare against reference.
            feature_columns: Features to check (defaults to all configured).
            p_threshold: P-value threshold for drift detection.

        Returns:
            List of DriftReport objects, one per feature.
        """
        if self.reference_data is None:
            raise ValueError("Reference data not set. Call set_reference() first.")

        cols = feature_columns or self.feature_columns
        reports: list[DriftReport] = []

        for col in cols:
            if col not in self.reference_data.columns or col not in current_data.columns:
                logger.warning("Feature %s not in data, skipping", col)
                continue

            ref_vals = self.reference_data[col].dropna().values
            cur_vals = current_data[col].dropna().values

            if len(ref_vals) < 10 or len(cur_vals) < 10:
                logger.warning("Insufficient data for %s, skipping", col)
                continue

            # Kolmogorov-Smirnov test
            ks_stat, p_value = stats.ks_2samp(ref_vals, cur_vals)

            drift_detected = p_value < p_threshold
            drift_score = float(ks_stat)

            report = DriftReport(
                timestamp=datetime.now(timezone.utc).isoformat(),
                feature=col,
                reference_mean=float(np.mean(ref_vals)),
                current_mean=float(np.mean(cur_vals)),
                reference_std=float(np.std(ref_vals)),
                current_std=float(np.std(cur_vals)),
                ks_statistic=float(ks_stat),
                ks_pvalue=float(p_value),
                drift_detected=drift_detected,
                drift_score=drift_score,
            )
            reports.append(report)
            self._drift_reports.append(report)

            if drift_detected:
                logger.warning(
                    "Drift detected in %s: KS=%.4f, p=%.4f, ref_mean=%.4f, cur_mean=%.4f",
                    col, ks_stat, p_value, report.reference_mean, report.current_mean,
                )

        self._persist_reports(reports)
        return reports

    def detect_performance_drift(
        self,
        recent_trades: list[dict],
        reference_win_rate: float = 0.55,
        reference_expectancy_r: float = 0.1,
        min_trades: int = 20,
    ) -> PerformanceDriftReport:
        """Detect performance degradation in recent trading.

        Compares recent trade performance against reference benchmarks.
        Flags degradation if win rate, expectancy, or profit factor fall
        below acceptable thresholds.

        Args:
            recent_trades: List of trade dicts with 'pnl' and 'pnl_r' keys.
            reference_win_rate: Expected win rate baseline.
            reference_expectancy_r: Expected expectancy in R units.
            min_trades: Minimum trades needed for a meaningful assessment.

        Returns:
            PerformanceDriftReport with degradation assessment.
        """
        now = datetime.now(timezone.utc)

        if len(recent_trades) < min_trades:
            return PerformanceDriftReport(
                timestamp=now.isoformat(),
                window_start="",
                window_end="",
                n_trades=len(recent_trades),
                win_rate=0.0,
                expectancy_r=0.0,
                profit_factor=0.0,
                max_drawdown_pct=0.0,
                sharpe_ratio=0.0,
                performance_degraded=False,
                degradation_reasons=["Insufficient trades for assessment"],
            )

        pnls = [t["pnl"] for t in recent_trades]
        pnls_r = [t.get("pnl_r", 0.0) for t in recent_trades]

        win_rate = sum(1 for p in pnls if p > 0) / len(pnls)
        expectancy_r = float(np.mean(pnls_r))
        gross_profit = sum(p for p in pnls if p > 0)
        gross_loss = abs(sum(p for p in pnls if p < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Drawdown
        equity = np.cumsum(pnls)
        running_max = np.maximum.accumulate(equity)
        drawdown = (running_max - equity) / np.maximum(running_max, 1)
        max_drawdown_pct = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

        # Sharpe (simplified)
        returns = np.array(pnls)
        sharpe = float(np.mean(returns) / np.std(returns) * np.sqrt(252)) if np.std(returns) > 0 else 0.0

        reasons: list[str] = []
        degraded = False

        if win_rate < reference_win_rate * 0.8:
            reasons.append(f"Win rate {win_rate:.2%} below {reference_win_rate * 0.8:.2%}")
            degraded = True

        if expectancy_r < reference_expectancy_r * 0.5:
            reasons.append(f"Expectancy {expectancy_r:.3f}R below {reference_expectancy_r * 0.5:.3f}R")
            degraded = True

        if profit_factor < 1.0:
            reasons.append(f"Profit factor {profit_factor:.2f} below 1.0")
            degraded = True

        if max_drawdown_pct > 0.10:
            reasons.append(f"Max drawdown {max_drawdown_pct:.2%} exceeds 10%")
            degraded = True

        report = PerformanceDriftReport(
            timestamp=now.isoformat(),
            window_start=recent_trades[0].get("timestamp", ""),
            window_end=recent_trades[-1].get("timestamp", ""),
            n_trades=len(recent_trades),
            win_rate=win_rate,
            expectancy_r=expectancy_r,
            profit_factor=profit_factor,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe,
            performance_degraded=degraded,
            degradation_reasons=reasons,
        )
        self._performance_reports.append(report)

        if degraded:
            logger.warning(
                "Performance degradation detected: %s",
                "; ".join(reasons),
            )

        return report

    def _persist_reports(self, reports: list[DriftReport]) -> None:
        """Persist drift reports to disk."""
        date = datetime.now(timezone.utc).strftime("%Y%m%d")
        path = self.drift_dir / f"feature_drift_{date}.jsonl"
        import json

        def _default(obj):
            if isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

        with open(path, "a") as f:
            for r in reports:
                f.write(json.dumps(r.__dict__, default=_default) + "\n")

    def get_drift_summary(self) -> dict:
        """Return a summary of all drift detection results."""
        feature_drifts = [r for r in self._drift_reports if r.drift_detected]
        perf_degraded = [r for r in self._performance_reports if r.performance_degraded]

        return {
            "total_feature_checks": len(self._drift_reports),
            "features_with_drift": len(feature_drifts),
            "drifted_features": [r.feature for r in feature_drifts],
            "total_performance_checks": len(self._performance_reports),
            "degraded_checks": len(perf_degraded),
            "latest_performance": (
                {
                    "win_rate": self._performance_reports[-1].win_rate,
                    "expectancy_r": self._performance_reports[-1].expectancy_r,
                    "profit_factor": self._performance_reports[-1].profit_factor,
                    "degraded": self._performance_reports[-1].performance_degraded,
                }
                if self._performance_reports
                else None
            ),
            "needs_retraining": len(feature_drifts) > 0 or len(perf_degraded) > 0,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Smoke test with synthetic data
    rng = np.random.RandomState(42)
    n = 1000

    # Reference data
    ref_df = pd.DataFrame(
        {
            "ret_1": rng.randn(n) * 0.01,
            "vol_10": np.abs(rng.randn(n)) * 0.02,
            "rsi_14": rng.uniform(20, 80, n),
        }
    )

    # Current data with drift in ret_1
    cur_df = pd.DataFrame(
        {
            "ret_1": rng.randn(n) * 0.01 + 0.005,  # Shifted mean
            "vol_10": np.abs(rng.randn(n)) * 0.02,
            "rsi_14": rng.uniform(20, 80, n),
        }
    )

    detector = DriftDetector()
    detector.set_reference(ref_df, ["ret_1", "vol_10", "rsi_14"])
    reports = detector.detect_feature_drift(cur_df)

    print(f"\nDrift reports ({len(reports)}):")
    for r in reports:
        print(f"  {r.feature}: KS={r.ks_statistic:.4f}, p={r.ks_pvalue:.4f}, drift={r.drift_detected}")

    # Performance drift test
    trades = [
        {"pnl": 10.0, "pnl_r": 0.1, "timestamp": "2026-01-01"},
        {"pnl": -5.0, "pnl_r": -0.05, "timestamp": "2026-01-02"},
        {"pnl": 8.0, "pnl_r": 0.08, "timestamp": "2026-01-03"},
    ] * 10  # 30 trades

    perf_report = detector.detect_performance_drift(
        trades,
        reference_win_rate=0.55,
        reference_expectancy_r=0.1,
        min_trades=20,
    )
    print(f"\nPerformance drift: degraded={perf_report.performance_degraded}")
    print(f"  Win rate: {perf_report.win_rate:.2%}")
    print(f"  Expectancy: {perf_report.expectancy_r:.3f}R")
    print(f"  Profit factor: {perf_report.profit_factor:.2f}")
    print(f"  Reasons: {perf_report.degradation_reasons}")

    print(f"\nDrift summary: {detector.get_drift_summary()}")
