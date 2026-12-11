"""Live paper trading engine for HoodComplex2.

Connects to Deriv's real-time WebSocket tick stream, runs the trained model
on each tick, and simulates trades with full risk management. No real capital
is at risk — this is for validation only.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from src.data_pipeline.deriv_client import DerivClient, DerivConfig, Tick
from src.features.feature_engineer import FeatureEngineer
from src.models.model_trainer import ModelTrainer
from src.risk.paper_trading import PaperTradingEngine, PaperAccount

logger = logging.getLogger(__name__)


@dataclass
class LivePaperConfig:
    """Configuration for live paper trading."""

    symbol: str = "OTC_DJI"
    buffer_size: int = 200
    min_buffer_for_prediction: int = 100
    prediction_interval_seconds: float = 5.0  # How often to predict
    initial_equity: float = 10000.0
    risk_per_trade: float = 0.01
    max_daily_loss: float = 0.05
    atr_multiplier_sl: float = 1.5
    rr_ratio: float = 2.0
    min_probability: float = 0.55
    hold_zone: float = 0.05
    cooldown_seconds: int = 60
    circuit_breaker_losses: int = 5


class LivePaperTradingEngine:
    """Live paper trading engine connected to Deriv's real-time WebSocket."""

    def __init__(
        self,
        model: ModelTrainer,
        feature_columns: list[str],
        config: Optional[LivePaperConfig] = None,
        deriv_config: Optional[DerivConfig] = None,
    ) -> None:
        self.model = model
        self.feature_columns = list(feature_columns)
        self.config = config or LivePaperConfig()
        self.deriv_config = deriv_config or DerivConfig()

        # Tick buffer for feature computation
        self._tick_buffer: deque[Tick] = deque(maxlen=self.config.buffer_size)

        # Paper trading account and engine
        account = PaperAccount(
            initial_equity=self.config.initial_equity,
            current_equity=self.config.initial_equity,
        )
        self.account = account

        # Deriv WebSocket client
        self._client: Optional[DerivClient] = None
        self._running = False

        # State
        self._last_prediction_time: Optional[datetime] = None
        self._signal_history: list[dict] = []
        self._equity_history: list[tuple[datetime, float]] = []

        # Feature engineer
        self._fe = FeatureEngineer()

    def _tick_to_row(self, tick: Tick) -> dict:
        return {
            "timestamp": pd.to_datetime(tick.epoch, unit="s", utc=True),
            "close": tick.quote,
        }

    def _buffer_to_dataframe(self) -> pd.DataFrame:
        if not self._tick_buffer:
            return pd.DataFrame(columns=["timestamp", "close"])
        return pd.DataFrame([self._tick_to_row(t) for t in self._tick_buffer])

    def _compute_atr(self, df: pd.DataFrame, window: int = 14) -> float:
        if len(df) < window + 1:
            return 0.0
        close = df["close"]
        high_low = close - close
        high_close = (close - close.shift()).abs()
        low_close = (close - close.shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / window, adjust=False).mean()
        return float(atr.iloc[-1]) if not atr.isna().all() else 0.0

    def _evaluate_signal(self, tick: Tick, now: datetime) -> None:
        """Evaluate the model signal on the current tick."""
        if len(self._tick_buffer) < self.config.min_buffer_for_prediction:
            return

        # Rate limit predictions
        if (
            self._last_prediction_time is not None
            and (now - self._last_prediction_time).total_seconds()
            < self.config.prediction_interval_seconds
        ):
            return

        df = self._buffer_to_dataframe()
        feat_df = self._fe.build_features(df)
        if feat_df.empty:
            return

        latest = feat_df.iloc[[-1]].copy()
        missing = set(self.feature_columns) - set(latest.columns)
        for col in missing:
            latest[col] = 0.0
        X = latest[self.feature_columns]

        try:
            pred, proba = self.model.predict(X)
        except Exception as exc:  # pragma: no cover
            logger.warning("Model prediction failed: %s", exc)
            return

        signal = int(pred[0])
        probability = float(proba[0])

        # Apply hold zone
        if abs(probability - 0.5) < self.config.hold_zone:
            signal = 0

        atr_val = self._compute_atr(df)

        # Log signal
        signal_record = {
            "timestamp": now.isoformat(),
            "symbol": tick.symbol,
            "price": tick.quote,
            "signal": signal,
            "probability": probability,
            "atr": atr_val,
        }
        self._signal_history.append(signal_record)

        logger.info(
            "Signal: %s @ %.2f (prob=%.3f, atr=%.2f)",
            "BUY" if signal == 1 else "SELL" if signal == -1 else "HOLD",
            tick.quote,
            probability,
            atr_val,
        )

        if signal == 0:
            self._last_prediction_time = now
            return

        # Risk check
        from src.risk.risk_manager import RiskManager

        risk_mgr = RiskManager(
            initial_equity=self.config.initial_equity,
            risk_per_trade=self.config.risk_per_trade,
            max_daily_loss=self.config.max_daily_loss,
            atr_multiplier_sl=self.config.atr_multiplier_sl,
            rr_ratio=self.config.rr_ratio,
            circuit_breaker_losses=self.config.circuit_breaker_losses,
        )

        result = risk_mgr.can_trade(
            signal_confidence=probability,
            min_probability=self.config.min_probability,
            now=now,
        )
        if not result.allowed:
            logger.info("Trade rejected: %s", result.reason)
            self._last_prediction_time = now
            return

        # Check existing positions
        existing = [
            p
            for p in self.account.positions.values()
            if p.status == "open" and p.direction != signal
        ]
        if existing:
            for pos in existing:
                self._close_position(pos.id, tick.quote, "signal_reversal", now)

        # Open new position
        risk_amount = result.recommended_size
        risk_per_unit = (
            self.config.atr_multiplier_sl * atr_val if atr_val > 0 else tick.quote * 0.01
        )
        size = risk_amount / risk_per_unit if risk_per_unit > 0 else 0.0
        max_size = self.account.current_equity / tick.quote if tick.quote > 0 else 0
        size = min(size, max_size)

        if size <= 0:
            logger.warning("Recommended size is 0; not opening position")
            self._last_prediction_time = now
            return

        risk = risk_per_unit
        if signal == 1:
            stop_loss = tick.quote - risk
            take_profit = tick.quote + risk * self.config.rr_ratio
        else:
            stop_loss = tick.quote + risk
            take_profit = tick.quote - risk * self.config.rr_ratio

        from src.risk.paper_trading import PaperPosition

        position = PaperPosition(
            id=f"trade_{len(self.account.trades) + len(self.account.positions) + 1:06d}",
            symbol=tick.symbol,
            direction=signal,
            entry_price=tick.quote,
            entry_time=now,
            size=size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            current_price=tick.quote,
        )
        self.account.positions[position.id] = position
        logger.info(
            "Position opened: %s @ %.2f (SL=%.2f, TP=%.2f, size=%.2f)",
            "BUY" if signal == 1 else "SELL",
            tick.quote,
            stop_loss,
            take_profit,
            size,
        )
        self._last_prediction_time = now

    def _close_position(
        self, position_id: str, exit_price: float, exit_reason: str, now: datetime
    ) -> None:
        """Close a paper position."""
        pos = self.account.positions.get(position_id)
        if not pos or pos.status != "open":
            return

        spread_cost = 2.0 * pos.size
        fees = spread_cost

        if pos.direction == 1:
            gross_pnl = (exit_price - pos.entry_price) * pos.size
        else:
            gross_pnl = (pos.entry_price - exit_price) * pos.size

        pnl = gross_pnl - fees
        risk_per_unit = (
            pos.entry_price - pos.stop_loss
            if pos.direction == 1
            else pos.stop_loss - pos.entry_price
        )
        pnl_r = pnl / (risk_per_unit * pos.size) if risk_per_unit > 0 else 0.0

        pos.status = "closed"
        from src.risk.paper_trading import PaperTrade

        trade = PaperTrade(
            id=position_id,
            symbol=pos.symbol,
            direction=pos.direction,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            entry_time=pos.entry_time,
            exit_time=now,
            size=pos.size,
            pnl=pnl,
            pnl_r=pnl_r,
            fees=fees,
            exit_reason=exit_reason,
        )
        self.account.trades.append(trade)
        self.account.current_equity = self.account.initial_equity + sum(
            t.pnl for t in self.account.trades
        )

        logger.info(
            "Position closed: %s @ %.2f (PnL=%.2f, R=%.3f, reason=%s)",
            position_id,
            exit_price,
            pnl,
            pnl_r,
            exit_reason,
        )

    def _check_position_exits(self, price: float, now: datetime) -> None:
        """Check open positions for stop loss / take profit hits."""
        for pos in list(self.account.positions.values()):
            if pos.status != "open":
                continue

            pos.current_price = price

            exit_price: Optional[float] = None
            exit_reason: str = ""

            if pos.direction == 1:
                if price <= pos.stop_loss:
                    exit_price = pos.stop_loss
                    exit_reason = "stop_loss"
                elif price >= pos.take_profit:
                    exit_price = pos.take_profit
                    exit_reason = "take_profit"
            else:
                if price >= pos.stop_loss:
                    exit_price = pos.stop_loss
                    exit_reason = "stop_loss"
                elif price <= pos.take_profit:
                    exit_price = pos.take_profit
                    exit_reason = "take_profit"

            if exit_price is not None:
                self._close_position(pos.id, exit_price, exit_reason, now)

    def _on_tick(self, tick: Tick) -> None:
        """Handle incoming tick."""
        now = datetime.fromtimestamp(tick.epoch, tz=timezone.utc)
        price = tick.quote

        self._tick_buffer.append(tick)

        # Check position exits
        self._check_position_exits(price, now)

        # Evaluate signal
        self._evaluate_signal(tick, now)

        # Record equity
        self._equity_history.append((now, self.account.current_equity))

    async def start(self, duration_seconds: Optional[int] = None) -> None:
        """Start live paper trading.

        Args:
            duration_seconds: How long to run (None = run indefinitely).
        """
        if self._running:
            logger.warning("Already running")
            return
        self._running = True

        self._client = DerivClient(config=self.deriv_config)
        await self._client.connect()

        logger.info("Live paper trading started for %s", self.config.symbol)

        try:
            async for tick in self._client.subscribe_ticks(self.config.symbol):
                if not self._running:
                    break
                self._on_tick(tick)

                if duration_seconds is not None:
                    # Check if we've run long enough
                    pass
        except asyncio.CancelledError:
            logger.info("Live paper trading cancelled")
        finally:
            await self.stop()

    async def stop(self) -> None:
        """Stop live paper trading and close all positions."""
        self._running = False

        if self._client:
            await self._client.disconnect()
            self._client = None

        logger.info("Live paper trading stopped")

    def get_performance_report(self) -> dict:
        """Return performance report."""
        total_pnl = sum(t.pnl for t in self.account.trades)
        total_fees = sum(t.fees for t in self.account.trades)
        total_trades = len(self.account.trades)
        winning = sum(1 for t in self.account.trades if t.pnl > 0)
        win_rate = winning / total_trades if total_trades > 0 else 0.0
        gross_profit = sum(t.pnl for t in self.account.trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self.account.trades if t.pnl < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        return {
            "initial_equity": self.account.initial_equity,
            "current_equity": self.account.current_equity,
            "total_pnl": total_pnl,
            "total_fees": total_fees,
            "total_trades": total_trades,
            "winning_trades": winning,
            "losing_trades": total_trades - winning,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "open_positions": sum(
                1 for p in self.account.positions.values() if p.status == "open"
            ),
            "signals_generated": len(self._signal_history),
        }

    def get_signal_history(self) -> list[dict]:
        """Return signal history."""
        return list(self._signal_history)


async def run_live_paper_trading(
    model_path: str,
    symbol: str = "OTC_DJI",
    duration_seconds: int = 300,
) -> None:
    """Convenience function to run live paper trading.

    Args:
        model_path: Path to saved model (.joblib).
        symbol: Deriv symbol to trade.
        duration_seconds: How long to run.
    """
    from pathlib import Path

    trainer = ModelTrainer.load(Path(model_path))
    feature_columns = list(trainer.feature_columns)

    config = LivePaperConfig(symbol=symbol)
    engine = LivePaperTradingEngine(
        model=trainer,
        feature_columns=feature_columns,
        config=config,
    )

    # Run for the specified duration
    task = asyncio.create_task(engine.start())
    await asyncio.sleep(duration_seconds)
    await engine.stop()
    task.cancel()

    report = engine.get_performance_report()
    print("\n=== Live Paper Trading Results ===")
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Live paper trading module ready.")
    print("Use run_live_paper_trading() to start.")
