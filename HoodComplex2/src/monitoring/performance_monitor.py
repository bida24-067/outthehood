"""Production monitoring for HoodComplex2.

Tracks model performance, signal distribution, equity curve, and drift
detection in real time. Logs metrics for alerting and audit.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

METRICS_DIR = Path(__file__).resolve().parents[3] / "data" / "monitoring"


@dataclass
class SignalMetric:
    """A single signal metric record."""

    timestamp: str
    symbol: str
    signal: int  # 1=buy, -1=sell, 0=hold
    probability: float
    confidence: str
    price: float
    stop_loss: Optional[float]
    take_profit: Optional[float]


@dataclass
class PerformanceSnapshot:
    """A performance snapshot at a point in time."""

    timestamp: str
    equity: float
    realized_pnl: float
    unrealized_pnl: float
    total_trades: int
    win_rate: float
    profit_factor: float
    max_drawdown_pct: float
    sharpe_ratio: float


class PerformanceMonitor:
    """Monitors trading performance and model signals in real time."""

    def __init__(self, metrics_dir: Optional[Path] = None) -> None:
        self.metrics_dir = metrics_dir or METRICS_DIR
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self._signal_log: list[SignalMetric] = []
        self._performance_log: list[PerformanceSnapshot] = []
        self._alerts: list[dict] = []

    def log_signal(self, signal_metric: SignalMetric) -> None:
        """Log a trading signal."""
        self._signal_log.append(signal_metric)
        self._persist_signal(signal_metric)

    def _persist_signal(self, metric: SignalMetric) -> None:
        """Append signal to daily log file."""
        date = metric.timestamp[:10]
        path = self.metrics_dir / f"signals_{date}.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(asdict(metric)) + "\n")

    def log_performance(self, snapshot: PerformanceSnapshot) -> None:
        """Log a performance snapshot."""
        self._performance_log.append(snapshot)
        self._check_alerts(snapshot)
        self._persist_performance(snapshot)

    def _persist_performance(self, snapshot: PerformanceSnapshot) -> None:
        """Append performance to daily log file."""
        date = snapshot.timestamp[:10]
        path = self.metrics_dir / f"performance_{date}.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(asdict(snapshot)) + "\n")

    def _check_alerts(self, snapshot: PerformanceSnapshot) -> None:
        """Check for alert conditions."""
        alerts = []

        if snapshot.max_drawdown_pct > 0.10:
            alerts.append(
                {
                    "type": "high_drawdown",
                    "severity": "critical",
                    "message": f"Max drawdown {snapshot.max_drawdown_pct:.2%} exceeds 10%",
                    "timestamp": snapshot.timestamp,
                }
            )

        if snapshot.total_trades > 10 and snapshot.win_rate < 0.40:
            alerts.append(
                {
                    "type": "low_win_rate",
                    "severity": "warning",
                    "message": f"Win rate {snapshot.win_rate:.2%} below 40%",
                    "timestamp": snapshot.timestamp,
                }
            )

        if snapshot.profit_factor < 1.0 and snapshot.total_trades > 20:
            alerts.append(
                {
                    "type": "negative_profit_factor",
                    "severity": "warning",
                    "message": f"Profit factor {snapshot.profit_factor:.2f} below 1.0",
                    "timestamp": snapshot.timestamp,
                }
            )

        for alert in alerts:
            self._alerts.append(alert)
            logger.warning("ALERT: %s - %s", alert["severity"].upper(), alert["message"])

    def get_recent_signals(self, limit: int = 100) -> list[SignalMetric]:
        """Return the most recent signals."""
        return self._signal_log[-limit:]

    def get_recent_performance(self, limit: int = 100) -> list[PerformanceSnapshot]:
        """Return the most recent performance snapshots."""
        return self._performance_log[-limit:]

    def get_alerts(self) -> list[dict]:
        """Return all alerts."""
        return list(self._alerts)

    def get_summary(self) -> dict:
        """Return a summary of monitored metrics."""
        if not self._performance_log:
            return {"status": "no_data"}

        latest = self._performance_log[-1]
        signals = self._signal_log
        buy_count = sum(1 for s in signals if s.signal == 1)
        sell_count = sum(1 for s in signals if s.signal == -1)
        hold_count = sum(1 for s in signals if s.signal == 0)

        return {
            "latest_equity": latest.equity,
            "realized_pnl": latest.realized_pnl,
            "total_trades": latest.total_trades,
            "win_rate": latest.win_rate,
            "profit_factor": latest.profit_factor,
            "max_drawdown_pct": latest.max_drawdown_pct,
            "sharpe_ratio": latest.sharpe_ratio,
            "signal_counts": {"buy": buy_count, "sell": sell_count, "hold": hold_count},
            "total_signals": len(signals),
            "alert_count": len(self._alerts),
            "status": "ok" if latest.max_drawdown_pct < 0.10 else "warning",
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    monitor = PerformanceMonitor()

    monitor.log_signal(
        SignalMetric(
            timestamp=datetime.now(timezone.utc).isoformat(),
            symbol="OTC_DJI",
            signal=1,
            probability=0.62,
            confidence="medium",
            price=49000.0,
            stop_loss=48950.0,
            take_profit=49100.0,
        )
    )

    monitor.log_performance(
        PerformanceSnapshot(
            timestamp=datetime.now(timezone.utc).isoformat(),
            equity=10100.0,
            realized_pnl=100.0,
            unrealized_pnl=0.0,
            total_trades=10,
            win_rate=0.60,
            profit_factor=1.5,
            max_drawdown_pct=0.03,
            sharpe_ratio=1.2,
        )
    )

    import json as _json

    print(_json.dumps(monitor.get_summary(), indent=2))
