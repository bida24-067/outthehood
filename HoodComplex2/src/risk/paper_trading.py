"""Paper trading engine for HoodComplex2.

Simulates live trading with real-time market data without risking real capital.
Tracks equity, positions, performance metrics, and generates reports.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from src.data_pipeline.deriv_client import DerivClient, DerivConfig, Tick
from src.inference.inference_service import InferenceConfig, InferenceService, Signal
from src.features.feature_engineer import FeatureEngineer
from src.models.model_trainer import ModelTrainer
from src.risk.risk_manager import RiskManager

logger = logging.getLogger(__name__)


@dataclass
class PaperPosition:
    """A simulated open position."""

    id: str
    symbol: str
    direction: int  # 1 = buy, -1 = sell
    entry_price: float
    entry_time: datetime
    size: float
    stop_loss: Optional[float]
    take_profit: Optional[float]
    current_price: float
    unrealized_pnl: float = 0.0
    status: str = "open"  # open, closed

    @property
    def pnl(self) -> float:
        if self.direction == 1:
            return (self.current_price - self.entry_price) * self.size
        return (self.entry_price - self.current_price) * self.size


@dataclass
class PaperTrade:
    """A completed paper trade."""

    id: str
    symbol: str
    direction: int
    entry_price: float
    exit_price: float
    entry_time: datetime
    exit_time: datetime
    size: float
    pnl: float
    pnl_r: float
    fees: float
    exit_reason: str


@dataclass
class PaperAccount:
    """Paper trading account state."""

    initial_equity: float
    current_equity: float
    positions: dict[str, PaperPosition] = field(default_factory=dict)
    trades: list[PaperTrade] = field(default_factory=list)
    total_fees: float = 0.0

    @property
    def unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self.positions.values() if p.status == "open")

    @property
    def realized_pnl(self) -> float:
        return sum(t.pnl for t in self.trades)

    @property
    def total_pnl(self) -> float:
        return self.realized_pnl + self.unrealized_pnl

    @property
    def equity(self) -> float:
        return self.initial_equity + self.total_pnl

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        return sum(1 for t in self.trades if t.pnl > 0) / len(self.trades)

    @property
    def profit_factor(self) -> float:
        gross_profit = sum(t.pnl for t in self.trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in self.trades if t.pnl < 0))
        return gross_profit / gross_loss if gross_loss > 0 else float("inf")


class PaperTradingEngine:
    """Paper trading engine that connects to real-time data and simulates trades."""

    def __init__(
        self,
        model: ModelTrainer,
        feature_columns: list[str],
        account: Optional[PaperAccount] = None,
        risk_manager: Optional[RiskManager] = None,
        inference_config: Optional[InferenceConfig] = None,
        deriv_config: Optional[DerivConfig] = None,
    ) -> None:
        self.model = model
        self.feature_columns = list(feature_columns)
        self.account = account or PaperAccount(initial_equity=10000.0, current_equity=10000.0)
        self.risk_manager = risk_manager or RiskManager(
            initial_equity=self.account.initial_equity
        )
        self.inference_config = inference_config or InferenceConfig()
        self.deriv_config = deriv_config or DerivConfig()

        self._service: Optional[InferenceService] = None
        self._client: Optional[DerivClient] = None
        self._running = False
        self._trade_counter = 0
        self._equity_history: list[tuple[datetime, float]] = []

    def _next_trade_id(self) -> str:
        self._trade_counter += 1
        return f"trade_{self._trade_counter:06d}"

    def _on_signal(self, signal: Signal) -> None:
        """Handle a trading signal from the inference service."""
        if not self._running:
            return

        now = datetime.now(timezone.utc)

        # Risk check
        result = self.risk_manager.can_trade(
            signal_confidence=signal.probability,
            min_probability=self.inference_config.min_probability,
            now=now,
        )
        if not result.allowed:
            logger.info("Trade rejected: %s", result.reason)
            return

        # Check if we already have a position in the opposite direction
        existing = [
            p
            for p in self.account.positions.values()
            if p.status == "open" and p.direction != signal.signal
        ]
        if existing and signal.signal != 0:
            # Close opposing position
            for pos in existing:
                self._close_position(pos.id, signal.price, "signal_reversal", now)

        if signal.signal == 0:
            # Hold signal - close existing positions if we want flat on hold
            return

        # Open new position: size in units = risk_amount / risk_per_unit
        risk_amount = result.recommended_size
        atr = signal.atr or 0.0
        risk_per_unit = (
            self.inference_config.atr_multiplier_sl * atr
            if atr > 0
            else signal.price * 0.01
        )
        size = risk_amount / risk_per_unit if risk_per_unit > 0 else 0.0
        max_size = self.account.current_equity / signal.price if signal.price > 0 else 0
        size = min(size, max_size)

        if size <= 0:
            logger.warning("Recommended size is 0; not opening position")
            return

        risk = risk_per_unit

        if signal.signal == 1:
            stop_loss = signal.price - risk
            take_profit = signal.price + risk * self.inference_config.rr_ratio
        else:
            stop_loss = signal.price + risk
            take_profit = signal.price - risk * self.inference_config.rr_ratio

        position = PaperPosition(
            id=self._next_trade_id(),
            symbol=signal.symbol,
            direction=signal.signal,
            entry_price=signal.price,
            entry_time=now,
            size=size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            current_price=signal.price,
        )
        self.account.positions[position.id] = position
        self.risk_manager.open_position(
            {"id": position.id, "direction": position.signal if hasattr(position, 'signal') else position.direction}
        )
        logger.info(
            "Paper position opened: %s %s @ %.2f (SL=%.2f, TP=%.2f, size=%.2f)",
            "BUY" if signal.signal == 1 else "SELL",
            signal.symbol,
            signal.price,
            stop_loss,
            take_profit,
            size,
        )

    def _check_position_exits(self, price: float, now: datetime) -> None:
        """Check open positions for stop loss / take profit hits."""
        for pos in list(self.account.positions.values()):
            if pos.status != "open":
                continue

            pos.current_price = price
            pos.unrealized_pnl = pos.pnl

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

    def _close_position(
        self,
        position_id: str,
        exit_price: float,
        exit_reason: str,
        now: datetime,
    ) -> None:
        """Close a paper position and record the trade."""
        pos = self.account.positions.get(position_id)
        if not pos or pos.status != "open":
            return

        # Calculate fees (spread)
        spread_cost = 2.0 * pos.size  # 2 points spread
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

        pos.status = "closed"
        self.account.trades.append(trade)
        self.account.total_fees += fees
        self.account.current_equity = self.account.equity

        self.risk_manager.record_trade(pnl=pnl, is_win=pnl > 0, now=now)
        self.risk_manager.close_position(position_id)

        logger.info(
            "Paper position closed: %s @ %.2f (PnL=%.2f, R=%.3f, reason=%s)",
            position_id,
            exit_price,
            pnl,
            pnl_r,
            exit_reason,
        )

    def _on_tick(self, tick: Tick) -> None:
        """Handle incoming tick: update positions, check exits, and evaluate signals."""
        now = datetime.fromtimestamp(tick.epoch, tz=timezone.utc)
        price = tick.quote

        # Update position prices and check exits
        self._check_position_exits(price, now)

        # Evaluate model signal for new entries
        self._evaluate_signal(tick, now)

        # Record equity history
        self._equity_history.append((now, self.account.equity))

    def _evaluate_signal(self, tick: Tick, now: datetime) -> None:
        """Evaluate the model signal on the current tick and potentially open a position."""
        # Build a feature row from recent history
        # We need enough history to compute features; use the last N ticks
        # For simplicity, we buffer ticks and compute features on demand
        if not hasattr(self, "_tick_buffer"):
            self._tick_buffer: list[Tick] = []

        self._tick_buffer.append(tick)

        # Keep buffer bounded
        max_buffer = 200
        if len(self._tick_buffer) > max_buffer:
            self._tick_buffer = self._tick_buffer[-max_buffer:]

        if len(self._tick_buffer) < 50:
            return  # Not enough history for features

        # Build DataFrame from buffer
        rows = []
        for t in self._tick_buffer:
            rows.append({"timestamp": datetime.fromtimestamp(t.epoch, tz=timezone.utc), "close": t.quote})
        buffer_df = pd.DataFrame(rows)

        # Build features
        fe = FeatureEngineer()
        try:
            feat_df = fe.build_features(buffer_df)
        except Exception as exc:  # pragma: no cover
            logger.warning("Feature building failed: %s", exc)
            return

        if feat_df.empty:
            return

        # Get the latest feature row
        latest = feat_df.iloc[[-1]].copy()
        X = latest[self.feature_columns]

        # Predict
        try:
            pred, proba = self.model.predict(X)
        except Exception as exc:  # pragma: no cover
            logger.warning("Model prediction failed: %s", exc)
            return

        signal = int(pred[0])
        probability = float(proba[0])

        # Apply hold zone
        if abs(probability - 0.5) < self.inference_config.hold_zone:
            signal = 0

        # Compute ATR from buffer for stop loss placement
        atr_val = 0.0
        if len(feat_df) >= 15:
            high = feat_df["close"]
            low = feat_df["close"]
            close = feat_df["close"]
            high_low = high - low
            high_close = (high - close.shift()).abs()
            low_close = (low - close.shift()).abs()
            tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            atr_series = tr.ewm(alpha=1 / 14, adjust=False).mean()
            atr_val = float(atr_series.iloc[-1]) if not atr_series.isna().all() else 0.0

        # Emit signal through the signal handler
        self._on_signal_type(Signal(
            timestamp=now,
            symbol=tick.symbol,
            price=tick.quote,
            signal=signal,
            probability=probability,
            stop_loss=None,
            take_profit=None,
            atr=atr_val,
            confidence="low",
        ), now)

    def _on_signal_type(self, signal: Signal, now: datetime) -> None:
        """Handle a trading signal (internal version with explicit timestamp)."""
        if not self._running:
            return

        # Risk check
        result = self.risk_manager.can_trade(
            signal_confidence=signal.probability,
            min_probability=self.inference_config.min_probability,
            now=now,
        )
        if not result.allowed:
            return

        # Check if we already have a position in the opposite direction
        existing = [
            p
            for p in self.account.positions.values()
            if p.status == "open" and p.direction != signal.signal
        ]
        if existing and signal.signal != 0:
            # Close opposing position
            for pos in existing:
                self._close_position(pos.id, signal.price, "signal_reversal", now)

        if signal.signal == 0:
            return

        # Open new position: size in units = risk_amount / risk_per_unit
        risk_amount = result.recommended_size
        atr = signal.atr or 0.0
        risk_per_unit = (
            self.inference_config.atr_multiplier_sl * atr
            if atr > 0
            else signal.price * 0.01
        )
        size = risk_amount / risk_per_unit if risk_per_unit > 0 else 0.0
        max_size = self.account.current_equity / signal.price if signal.price > 0 else 0
        size = min(size, max_size)

        if size <= 0:
            logger.warning("Recommended size is 0; not opening position")
            return

        risk = risk_per_unit

        if signal.signal == 1:
            stop_loss = signal.price - risk
            take_profit = signal.price + risk * self.inference_config.rr_ratio
        else:
            stop_loss = signal.price + risk
            take_profit = signal.price - risk * self.inference_config.rr_ratio

        position = PaperPosition(
            id=self._next_trade_id(),
            symbol=signal.symbol,
            direction=signal.signal,
            entry_price=signal.price,
            entry_time=now,
            size=size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            current_price=signal.price,
        )
        self.account.positions[position.id] = position
        self.risk_manager.open_position(
            {"id": position.id, "direction": position.direction}
        )
        logger.info(
            "Paper position opened: %s %s @ %.2f (SL=%.2f, TP=%.2f, size=%.2f)",
            "BUY" if signal.signal == 1 else "SELL",
            signal.symbol,
            signal.price,
            stop_loss,
            take_profit,
            size,
        )

    async def start(self) -> None:
        """Start paper trading."""
        if self._running:
            logger.warning("Paper trading already running")
            return
        self._running = True

        self._client = DerivClient(config=self.deriv_config)
        await self._client.connect()

        # Set up inference service
        self._service = InferenceService(
            model=self.model,
            feature_columns=self.feature_columns,
            config=self.inference_config,
            deriv_config=self.deriv_config,
        )
        self._service.add_signal_callback(self._on_signal)

        logger.info("Paper trading engine started for %s", self.inference_config.symbol)

        try:
            async for tick in self._client.subscribe_ticks(self.inference_config.symbol):
                if not self._running:
                    break
                self._on_tick(tick)
                # Also feed tick to inference service for signal generation
                # (In a production system, this would be more decoupled)
        except asyncio.CancelledError:
            logger.info("Paper trading cancelled")
        finally:
            await self.stop()

    async def stop(self) -> None:
        """Stop paper trading and close all positions."""
        self._running = False

        # Close all open positions at last known price
        if self._service and self._service.get_last_signal():
            last_price = self._service.get_last_signal().price
            now = datetime.now(timezone.utc)
            for pos_id in list(self.account.positions.keys()):
                pos = self.account.positions[pos_id]
                if pos.status == "open":
                    self._close_position(pos_id, last_price, "engine_stop", now)

        if self._client:
            await self._client.disconnect()
            self._client = None

        logger.info("Paper trading engine stopped")

    def get_performance_report(self) -> dict:
        """Generate a performance report."""
        account = self.account
        return {
            "initial_equity": account.initial_equity,
            "current_equity": account.equity,
            "total_pnl": account.total_pnl,
            "realized_pnl": account.realized_pnl,
            "unrealized_pnl": account.unrealized_pnl,
            "total_fees": account.total_fees,
            "total_trades": len(account.trades),
            "win_rate": account.win_rate,
            "profit_factor": account.profit_factor,
            "open_positions": len(
                [p for p in account.positions.values() if p.status == "open"]
            ),
            "risk_state": self.risk_manager.state.value,
            "halt_reason": self.risk_manager.halt_reason,
        }

    def get_equity_curve(self) -> pd.DataFrame:
        """Return equity curve as DataFrame."""
        if not self._equity_history:
            return pd.DataFrame(columns=["timestamp", "equity"])
        return pd.DataFrame(self._equity_history, columns=["timestamp", "equity"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Paper trading engine module ready.")
