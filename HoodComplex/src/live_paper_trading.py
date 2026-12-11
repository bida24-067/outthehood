"""Live paper trading engine — runs on real-time data, generates trade suggestions,
tracks paper positions, integrates drift monitoring, and compares live vs backtested results.

Designed for a 4-8 week validation period before any live capital is at risk.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional

import pandas as pd

from .production_model import ProductionForexModel
from .risk_management import RiskManager, TradePlan
from .twelvedata_pipeline import TwelveDataPipeline
from .drift_monitoring import DriftMonitor, DriftReport
from .telegram_alerts import TelegramAlerter


@dataclass
class LivePaperTrade:
    """A live paper trade record."""

    trade_id: str
    instrument: str
    direction: int  # 1=long, 0=short
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float
    entry_time: str
    confidence: float
    risk_reward: float
    exit_price: Optional[float] = None
    exit_time: Optional[str] = None
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    status: str = "open"  # open, closed_sl, closed_tp, closed_manual, expired
    exit_reason: Optional[str] = None


@dataclass
class LiveSessionSummary:
    """Summary of a live paper trading session."""

    session_id: str
    start_time: str
    end_time: Optional[str]
    instrument: str
    timeframe: str
    initial_balance: float
    current_balance: float
    total_pnl: float
    total_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    expectancy: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    profit_factor: float
    open_positions: int
    drift_alerts: int
    regime_pauses: int
    trades_per_day: float


class LivePaperTradingEngine:
    """Live paper trading engine that runs on real-time market data.

    Features:
    - Real-time data from Twelve Data API
    - Production model inference with calibrated probabilities
    - Micro position sizing (configurable, default 0.25% risk per trade)
    - Drift monitoring integration — pauses trading on regime shifts
    - Trade suggestion output (human-readable)
    - Performance tracking vs backtested baseline
    - Session persistence (save/load state)
    """

    def __init__(
        self,
        model: ProductionForexModel,
        api_key: str,
        instrument: str = "EUR/USD",
        timeframe: str = "H1",
        initial_balance: float = 10000.0,
        risk_per_trade: float = 0.0025,  # 0.25% micro position sizing
        stop_loss_atr_mult: float = 1.5,
        take_profit_atr_mult: float = 3.0,
        min_confidence: float = 0.55,
        session_id: Optional[str] = None,
        state_file: str = "./logs/live_paper_state.json",
    ):
        self.model = model
        self.api_key = api_key
        self.instrument = instrument
        self.timeframe = timeframe
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.risk_per_trade = risk_per_trade
        self.stop_loss_atr_mult = stop_loss_atr_mult
        self.take_profit_atr_mult = take_profit_atr_mult
        self.min_confidence = min_confidence
        self.session_id = session_id or f"live_paper_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        self.state_file = state_file

        self.data_pipeline = TwelveDataPipeline(api_key=api_key)
        self.risk_manager = RiskManager(account_balance=initial_balance)
        self.drift_monitor = DriftMonitor(reference_accuracy=None)
        self.telegram = TelegramAlerter()

        self.trades: list[LivePaperTrade] = []
        self.equity_curve: list[dict] = []
        self.drift_alerts: list[dict] = []
        self.regime_pauses = 0
        self._trade_counter = 0
        self._is_paused = False
        self._pause_reason = None

        os.makedirs(os.path.dirname(state_file), exist_ok=True)
        self._load_state()

        # Send system started alert
        self.telegram.send_system_status(
            status="started",
            message=f"Live paper trading started for {instrument} ({timeframe}) — ${initial_balance:,.2f} balance, {risk_per_trade:.2%} risk per trade",
        )

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------
    def _load_state(self) -> None:
        """Load saved session state if it exists."""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r") as f:
                    data = json.load(f)
                self.balance = data.get("balance", self.initial_balance)
                self._trade_counter = data.get("trade_counter", 0)
                self.regime_pauses = data.get("regime_pauses", 0)
                self._is_paused = data.get("is_paused", False)
                self._pause_reason = data.get("pause_reason")
                for t in data.get("trades", []):
                    self.trades.append(LivePaperTrade(**t))
                self.equity_curve = data.get("equity_curve", [])
                self.drift_alerts = data.get("drift_alerts", [])
            except (json.JSONDecodeError, KeyError, TypeError):
                pass

    def _save_state(self) -> None:
        """Save session state to disk."""
        data = {
            "session_id": self.session_id,
            "instrument": self.instrument,
            "timeframe": self.timeframe,
            "balance": self.balance,
            "trade_counter": self._trade_counter,
            "regime_pauses": self.regime_pauses,
            "is_paused": self._is_paused,
            "pause_reason": self._pause_reason,
            "trades": [asdict(t) for t in self.trades],
            "equity_curve": self.equity_curve,
            "drift_alerts": self.drift_alerts,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.state_file, "w") as f:
            json.dump(data, f, indent=2, default=str)

    # ------------------------------------------------------------------
    # Drift monitoring integration
    # ------------------------------------------------------------------
    def check_drift_and_regime(
        self,
        current_data: pd.DataFrame,
        feature_columns: list[str],
        reference_accuracy: float = 0.589,
        reference_brier: float = 0.238,
    ) -> DriftReport:
        """Run drift check and update pause state based on regime alerts."""
        monitor = DriftMonitor(reference_accuracy=reference_accuracy)
        monitor.reference_brier = reference_brier

        # Generate predictions on current data
        if self.model.calibrated_model is not None and self.model.feature_columns is not None:
            X = current_data[self.model.feature_columns]
            probs = self.model.calibrated_model.predict_proba(X)[:, 1]
        else:
            probs = None

        report = monitor.generate_report(
            instrument=self.instrument,
            timeframe=self.timeframe,
            current_predictions=probs,
            current_data=current_data,
            feature_columns=feature_columns,
            current_accuracy=reference_accuracy,
            current_brier=reference_brier,
        )

        # Check for regime pause
        for alert in report.alerts:
            if alert.drift_type == "regime" and alert.alert:
                if not self._is_paused:
                    self._is_paused = True
                    self._pause_reason = alert.recommendation
                    self.regime_pauses += 1
                    self.drift_alerts.append(
                        {
                            "timestamp": alert.timestamp,
                            "type": alert.drift_type,
                            "metric": alert.metric,
                            "recommendation": alert.recommendation,
                            "action": "trading_paused",
                        }
                    )
                    # Send Telegram regime pause alert
                    self.telegram.send_regime_pause(
                        instrument=self.instrument,
                        reason=alert.recommendation,
                    )
                break

        # Check if regime has stabilized (volatility back to normal)
        if self._is_paused:
            regime_alert = next(
                (a for a in report.alerts if a.drift_type == "regime"), None
            )
            if regime_alert and not regime_alert.alert:
                self._is_paused = False
                self._pause_reason = None
                self.drift_alerts.append(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "type": "regime",
                        "metric": "volatility_stabilized",
                        "recommendation": "Regime stabilized — trading resumed",
                        "action": "trading_resumed",
                    }
                )
                # Send Telegram regime resume alert
                self.telegram.send_regime_resume(
                    instrument=self.instrument,
                )

        self._save_state()
        return report

    # ------------------------------------------------------------------
    # Live data fetch
    # ------------------------------------------------------------------
    def fetch_latest_data(
        self,
        lookback_candles: int = 200,
    ) -> pd.DataFrame:
        """Fetch latest candle data from Twelve Data."""
        df = self.data_pipeline.get_candles(
            instrument=self.instrument,
            interval=self.timeframe,
            outputsize=lookback_candles,
        )
        return df

    # ------------------------------------------------------------------
    # Trade suggestion generation
    # ------------------------------------------------------------------
    def generate_trade_suggestion(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
    ) -> dict:
        """Generate a trade suggestion from the latest candle.

        Returns a dict with the trade decision, or a "no signal" result.
        """
        if df.empty:
            return {
                "action": "NO_DATA",
                "message": "No market data available",
                "trade_approved": False,
            }

        # Check if paused due to drift/regime
        if self._is_paused:
            return {
                "action": "PAUSED",
                "message": f"Trading paused: {self._pause_reason}",
                "trade_approved": False,
                "pause_reason": self._pause_reason,
            }

        # Check if we already have an open position
        if self._has_open_position():
            return {
                "action": "POSITION_OPEN",
                "message": "Already have an open position — wait for exit",
                "trade_approved": False,
            }

        # Get latest candle for inference
        latest = df.iloc[[-1]]
        X = latest[feature_columns]

        current_price = float(latest["close"].iloc[0])
        atr = float(latest["atr_14"].iloc[0]) if "atr_14" in latest.columns else current_price * 0.01

        # Generate model decision
        decision = self.model.predict_with_decision(
            X,
            current_price=current_price,
            atr=atr,
            stop_loss_atr_mult=self.stop_loss_atr_mult,
            take_profit_atr_mult=self.take_profit_atr_mult,
        )

        # Format as trade suggestion
        suggestion = {
            "action": decision["direction_str"],
            "instrument": self.instrument,
            "entry_price": decision["current_price"],
            "stop_loss": decision["stop_loss"],
            "take_profit": decision["take_profit"],
            "confidence": decision["confidence"],
            "risk_reward": decision["risk_reward"],
            "trade_approved": decision["trade_approved"],
            "rejection_reason": decision["rejection_reason"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "atr": decision["atr"],
        }

        if decision["trade_approved"]:
            # Calculate position size (micro: 0.25% risk)
            risk_amount = self.balance * self.risk_per_trade
            risk_distance = abs(decision["current_price"] - decision["stop_loss"])
            if risk_distance > 0:
                position_size = risk_amount / risk_distance
                suggestion["position_size"] = position_size
                suggestion["risk_amount"] = risk_amount
            else:
                suggestion["trade_approved"] = False
                suggestion["rejection_reason"] = "Invalid stop loss distance"

        # Send Telegram alert for trade signal
        if suggestion.get("trade_approved"):
            self.telegram.send_trade_signal(
                instrument=self.instrument,
                direction=suggestion["action"],
                entry_price=suggestion["entry_price"],
                stop_loss=suggestion["stop_loss"],
                take_profit=suggestion["take_profit"],
                confidence=suggestion["confidence"],
                risk_reward=suggestion.get("risk_reward", 0),
                position_size=suggestion.get("position_size", 0),
                risk_amount=suggestion.get("risk_amount", 0),
                atr=suggestion.get("atr", 0),
                timestamp=suggestion["timestamp"],
            )

        return suggestion

    # ------------------------------------------------------------------
    # Position management
    # ------------------------------------------------------------------
    def _has_open_position(self) -> bool:
        return any(t.status == "open" for t in self.trades)

    def execute_suggestion(self, suggestion: dict) -> Optional[LivePaperTrade]:
        """Execute an approved trade suggestion as a paper trade."""
        if not suggestion.get("trade_approved"):
            return None

        self._trade_counter += 1
        trade_id = f"LP_{self._trade_counter:06d}"

        trade = LivePaperTrade(
            trade_id=trade_id,
            instrument=self.instrument,
            direction=1 if suggestion["action"] == "LONG" else 0,
            entry_price=suggestion["entry_price"],
            stop_loss=suggestion["stop_loss"],
            take_profit=suggestion["take_profit"],
            position_size=suggestion.get("position_size", 0),
            entry_time=suggestion["timestamp"],
            confidence=suggestion["confidence"],
            risk_reward=suggestion.get("risk_reward", 0),
        )

        self.trades.append(trade)
        self._save_state()

        # Send Telegram execution alert
        self.telegram.send_trade_executed(
            trade_id=trade.trade_id,
            instrument=trade.instrument,
            direction="LONG" if trade.direction == 1 else "SHORT",
            entry_price=trade.entry_price,
            position_size=trade.position_size,
            confidence=trade.confidence,
        )

        return trade

    def check_exits(self, current_price: float, current_time: str) -> list[dict]:
        """Check if any open positions should be closed."""
        exits = []

        for trade in self.trades:
            if trade.status != "open":
                continue

            exit_reason = None
            exit_price = None

            if trade.direction == 1:  # Long
                if current_price <= trade.stop_loss:
                    exit_reason = "stop_loss"
                    exit_price = trade.stop_loss
                elif current_price >= trade.take_profit:
                    exit_reason = "take_profit"
                    exit_price = trade.take_profit
            else:  # Short
                if current_price >= trade.stop_loss:
                    exit_reason = "stop_loss"
                    exit_price = trade.stop_loss
                elif current_price <= trade.take_profit:
                    exit_reason = "take_profit"
                    exit_price = trade.take_profit

            if exit_reason:
                self._close_trade(trade, exit_price, current_time, exit_reason)
                exits.append(
                    {
                        "trade_id": trade.trade_id,
                        "direction": trade.direction,
                        "entry_price": trade.entry_price,
                        "exit_price": exit_price,
                        "pnl": trade.pnl,
                        "exit_reason": exit_reason,
                    }
                )

        if exits:
            self._save_state()

        return exits

    def _close_trade(
        self,
        trade: LivePaperTrade,
        exit_price: float,
        exit_time: str,
        exit_reason: str,
    ) -> None:
        trade.exit_price = exit_price
        trade.exit_time = exit_time
        trade.exit_reason = exit_reason
        trade.status = "closed"

        if trade.direction == 1:
            trade.pnl = (exit_price - trade.entry_price) * trade.position_size
        else:
            trade.pnl = (trade.entry_price - exit_price) * trade.position_size

        trade.pnl_pct = trade.pnl / (trade.entry_price * trade.position_size) * 100
        self.balance += trade.pnl

        # Send Telegram trade closed alert
        self.telegram.send_trade_closed(
            trade_id=trade.trade_id,
            instrument=trade.instrument,
            direction="LONG" if trade.direction == 1 else "SHORT",
            entry_price=trade.entry_price,
            exit_price=exit_price,
            pnl=trade.pnl,
            pnl_pct=trade.pnl_pct,
            exit_reason=exit_reason,
        )

    # ------------------------------------------------------------------
    # Equity curve
    # ------------------------------------------------------------------
    def record_equity(self, timestamp: str, current_price: float) -> None:
        """Record equity curve point."""
        open_pnl = 0.0
        for trade in self.trades:
            if trade.status == "open":
                if trade.direction == 1:
                    open_pnl += (current_price - trade.entry_price) * trade.position_size
                else:
                    open_pnl += (trade.entry_price - current_price) * trade.position_size

        total_equity = self.balance + open_pnl
        peak = max([e["equity"] for e in self.equity_curve] + [self.initial_balance])
        drawdown = (peak - total_equity) / peak if peak > 0 else 0.0

        self.equity_curve.append(
            {
                "time": timestamp,
                "balance": self.balance,
                "equity": total_equity,
                "drawdown": drawdown,
            }
        )

    # ------------------------------------------------------------------
    # Session summary
    # ------------------------------------------------------------------
    def get_session_summary(self) -> LiveSessionSummary:
        """Get current session summary."""
        closed = [t for t in self.trades if t.status == "closed"]
        total_trades = len(closed)

        if total_trades > 0:
            winning = [t for t in closed if t.pnl and t.pnl > 0]
            losing = [t for t in closed if t.pnl and t.pnl < 0]
            win_rate = len(winning) / total_trades
            total_pnl = sum(t.pnl for t in closed if t.pnl)
            expectancy = total_pnl / total_trades

            pnls = [t.pnl for t in closed if t.pnl is not None]
            if len(pnls) > 1 and pd.Series(pnls).std() > 0:
                sharpe = float(pd.Series(pnls).mean() / pd.Series(pnls).std() * (252 ** 0.5))
            else:
                sharpe = 0.0

            gross_profit = sum(t.pnl for t in winning if t.pnl)
            gross_loss = abs(sum(t.pnl for t in losing if t.pnl))
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        else:
            win_rate = 0.0
            total_pnl = 0.0
            expectancy = 0.0
            sharpe = 0.0
            profit_factor = 0.0

        # Max drawdown
        if self.equity_curve:
            equity_values = [e["equity"] for e in self.equity_curve]
            peak = equity_values[0]
            max_dd = 0.0
            for v in equity_values:
                peak = max(peak, v)
                dd = (peak - v) / peak
                max_dd = max(max_dd, dd)
            max_drawdown_pct = max_dd * 100
        else:
            max_drawdown_pct = 0.0

        # Trades per day
        if self.equity_curve:
            start = pd.to_datetime(self.equity_curve[0]["time"])
            end = pd.to_datetime(self.equity_curve[-1]["time"])
            days = max((end - start).days, 1)
            trades_per_day = total_trades / days
        else:
            trades_per_day = 0.0

        return LiveSessionSummary(
            session_id=self.session_id,
            start_time=self.equity_curve[0]["time"] if self.equity_curve else datetime.now(timezone.utc).isoformat(),
            end_time=self.equity_curve[-1]["time"] if self.equity_curve else None,
            instrument=self.instrument,
            timeframe=self.timeframe,
            initial_balance=self.initial_balance,
            current_balance=self.balance,
            total_pnl=total_pnl,
            total_pct=total_pnl / self.initial_balance * 100,
            total_trades=total_trades,
            winning_trades=len([t for t in closed if t.pnl and t.pnl > 0]) if closed else 0,
            losing_trades=len([t for t in closed if t.pnl and t.pnl < 0]) if closed else 0,
            win_rate=win_rate,
            expectancy=expectancy,
            max_drawdown=max_drawdown_pct * self.initial_balance / 100,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe,
            profit_factor=profit_factor,
            open_positions=len([t for t in self.trades if t.status == "open"]),
            drift_alerts=len(self.drift_alerts),
            regime_pauses=self.regime_pauses,
            trades_per_day=trades_per_day,
        )

    def print_summary(self) -> None:
        """Print session summary."""
        s = self.get_session_summary()
        print("\n" + "=" * 60)
        print("LIVE PAPER TRADING SESSION SUMMARY")
        print("=" * 60)
        print(f"Session ID:       {s.session_id}")
        print(f"Instrument:       {s.instrument} ({s.timeframe})")
        print(f"Start:            {s.start_time}")
        print(f"End:              {s.end_time or 'Ongoing'}")
        print(f"Initial Balance:  ${s.initial_balance:,.2f}")
        print(f"Current Balance:  ${s.current_balance:,.2f}")
        print(f"Total P&L:        ${s.total_pnl:,.2f} ({s.total_pct:.2f}%)")
        print(f"Total Trades:     {s.total_trades}")
        print(f"Winning:          {s.winning_trades}")
        print(f"Losing:           {s.losing_trades}")
        print(f"Win Rate:         {s.win_rate:.2%}")
        print(f"Expectancy:       ${s.expectancy:.2f} per trade")
        print(f"Max Drawdown:     {s.max_drawdown_pct:.2f}%")
        print(f"Sharpe Ratio:     {s.sharpe_ratio:.2f}")
        print(f"Profit Factor:    {s.profit_factor:.2f}")
        print(f"Open Positions:   {s.open_positions}")
        print(f"Drift Alerts:     {s.drift_alerts}")
        print(f"Regime Pauses:    {s.regime_pauses}")
        print(f"Trades/Day:       {s.trades_per_day:.1f}")
        print("=" * 60 + "\n")


def run_live_paper_trading_session(
    model_path: str,
    api_key: str,
    instrument: str = "EUR/USD",
    timeframe: str = "H1",
    initial_balance: float = 10000.0,
    risk_per_trade: float = 0.0025,  # 0.25% micro sizing
    check_interval_seconds: int = 3600,  # Check every hour
    max_iterations: Optional[int] = None,
    reference_accuracy: float = 0.589,
    reference_brier: float = 0.238,
) -> LivePaperTradingEngine:
    """Run a live paper trading session.

    This function:
    1. Loads the production model
    2. Fetches live data from Twelve Data
    3. Runs drift monitoring
    4. Generates trade suggestions
    5. Executes approved trades
    6. Checks exits on existing positions
    7. Records equity curve
    8. Saves state after each iteration

    Args:
        model_path: Path to saved production model
        api_key: Twelve Data API key
        instrument: Instrument to trade
        timeframe: Timeframe (H1, H4, D)
        initial_balance: Starting paper balance
        risk_per_trade: Risk per trade (default 0.25% for micro sizing)
        check_interval_seconds: Seconds between checks (default 1 hour)
        max_iterations: Max iterations (None = run forever)
        reference_accuracy: Backtested accuracy for drift comparison
        reference_brier: Backtested Brier score for drift comparison

    Returns:
        The running engine (caller can inspect state)
    """
    from .feature_engineering import FeatureEngineer

    model = ProductionForexModel.load(model_path)
    feature_columns = model.feature_columns or []

    engine = LivePaperTradingEngine(
        model=model,
        api_key=api_key,
        instrument=instrument,
        timeframe=timeframe,
        initial_balance=initial_balance,
        risk_per_trade=risk_per_trade,
    )

    iteration = 0
    while True:
        if max_iterations is not None and iteration >= max_iterations:
            break

        print(f"\n{'='*60}")
        print(f"Live Paper Trading — Iteration {iteration + 1}")
        print(f"Time: {datetime.now(timezone.utc).isoformat()}")
        print(f"{'='*60}")

        # Fetch latest data
        df = engine.fetch_latest_data(lookback_candles=200)
        if df.empty:
            print("No data received — skipping iteration")
            time.sleep(check_interval_seconds)
            iteration += 1
            continue

        # Build features
        engineer = FeatureEngineer(target_horizon=4)
        features = engineer.build_features(df, include_target=False, drop_na=True)

        if features.empty:
            print("No features generated — skipping iteration")
            time.sleep(check_interval_seconds)
            iteration += 1
            continue

        # Drift check
        drift_report = engine.check_drift_and_regime(
            features,
            feature_columns,
            reference_accuracy=reference_accuracy,
            reference_brier=reference_brier,
        )

        if drift_report.retraining_recommended:
            print("⚠️  Drift detected — retraining recommended")
            # Send Telegram drift alert for non-regime alerts
            for alert in drift_report.alerts:
                if alert.alert and alert.drift_type != "regime":
                    self.telegram.send_drift_alert(
                        instrument=self.instrument,
                        drift_type=alert.drift_type,
                        metric=alert.metric,
                        current_value=alert.current_value,
                        reference_value=alert.reference_value,
                        drift_score=alert.drift_score,
                        recommendation=alert.recommendation,
                        action="none",
                    )

        # Generate trade suggestion
        suggestion = engine.generate_trade_suggestion(features, feature_columns)

        print(f"\nSignal: {suggestion['action']}")
        if suggestion["trade_approved"]:
            print(f"  Entry: {suggestion['entry_price']:.5f}")
            print(f"  Stop Loss: {suggestion['stop_loss']:.5f}")
            print(f"  Take Profit: {suggestion['take_profit']:.5f}")
            print(f"  Confidence: {suggestion['confidence']:.2%}")
            print(f"  Risk:Reward: {suggestion.get('risk_reward', 0):.2f}")
            print(f"  Position Size: {suggestion.get('position_size', 0):.2f}")
            print(f"  Risk Amount: ${suggestion.get('risk_amount', 0):.2f}")

            # Execute the trade
            trade = engine.execute_suggestion(suggestion)
            if trade:
                print(f"  ✅ Trade executed: {trade.trade_id}")
        else:
            print(f"  No trade: {suggestion.get('rejection_reason', 'Not approved')}")

        # Check exits on open positions
        current_price = float(df["close"].iloc[-1])
        current_time = str(df["time"].iloc[-1])
        exits = engine.check_exits(current_price, current_time)

        for exit_info in exits:
            print(f"  📉 Position closed: {exit_info['trade_id']} — {exit_info['exit_reason']} — P&L: ${exit_info['pnl']:.2f}")

        # Record equity
        engine.record_equity(current_time, current_price)

        # Print session summary
        engine.print_summary()

        # Send Telegram session summary
        s = engine.get_session_summary()
        engine.telegram.send_session_summary(
            session_id=s.session_id,
            instrument=s.instrument,
            timeframe=s.timeframe,
            initial_balance=s.initial_balance,
            current_balance=s.current_balance,
            total_pnl=s.total_pnl,
            total_pct=s.total_pct,
            total_trades=s.total_trades,
            win_rate=s.win_rate,
            expectancy=s.expectancy,
            max_drawdown_pct=s.max_drawdown_pct,
            sharpe_ratio=s.sharpe_ratio,
            profit_factor=s.profit_factor,
            open_positions=s.open_positions,
            drift_alerts=s.drift_alerts,
            regime_pauses=s.regime_pauses,
            trades_per_day=s.trades_per_day,
        )

        # Save state
        engine._save_state()

        iteration += 1
        if max_iterations is None or iteration < max_iterations:
            print(f"\nNext check in {check_interval_seconds} seconds...")
            time.sleep(check_interval_seconds)

    return engine


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python3 -m src.live_paper_trading <model_path> <api_key> [instrument] [timeframe]")
        print("Example: python3 -m src.live_paper_trading ./models/production/production_forex_model.pkl YOUR_API_KEY EUR/USD H1")
        sys.exit(1)

    model_path = sys.argv[1]
    api_key = sys.argv[2]
    instrument = sys.argv[3] if len(sys.argv) > 3 else "EUR/USD"
    timeframe = sys.argv[4] if len(sys.argv) > 4 else "H1"

    engine = run_live_paper_trading_session(
        model_path=model_path,
        api_key=api_key,
        instrument=instrument,
        timeframe=timeframe,
        max_iterations=1,  # Single run for testing
    )
    engine.print_summary()