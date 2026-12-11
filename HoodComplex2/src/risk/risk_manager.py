"""Production risk management for HoodComplex2.

Implements circuit breakers, position limits, daily loss limits,
cooldown periods, and pre-trade risk checks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class RiskState(str, Enum):
    """Overall risk state of the trading system."""

    OK = "ok"
    WARNING = "warning"
    CRITICAL = "critical"
    HALTED = "halted"


@dataclass
class RiskCheckResult:
    """Result of a pre-trade risk check."""

    allowed: bool
    reason: str
    state: RiskState
    max_position_size: float
    recommended_size: float


@dataclass
class DailyRiskMetrics:
    """Daily risk tracking metrics."""

    date: str
    starting_equity: float
    current_equity: float
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    trades_today: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    consecutive_losses: int = 0
    max_consecutive_losses: int = 0
    last_trade_time: Optional[datetime] = None

    @property
    def daily_return(self) -> float:
        if self.starting_equity <= 0:
            return 0.0
        return self.realized_pnl / self.starting_equity

    @property
    def win_rate(self) -> float:
        if self.trades_today == 0:
            return 0.0
        return self.winning_trades / self.trades_today


class RiskManager:
    """Production risk manager with circuit breakers and position limits."""

    def __init__(
        self,
        initial_equity: float = 10000.0,
        risk_per_trade: float = 0.01,
        max_daily_loss: float = 0.05,
        max_concurrent_positions: int = 1,
        max_position_size: float = 100.0,
        cooldown_seconds: int = 60,
        circuit_breaker_losses: int = 5,
        atr_multiplier_sl: float = 1.5,
        rr_ratio: float = 2.0,
    ) -> None:
        self.initial_equity = initial_equity
        self.risk_per_trade = risk_per_trade
        self.max_daily_loss = max_daily_loss
        self.max_concurrent_positions = max_concurrent_positions
        self.max_position_size = max_position_size
        self.cooldown_seconds = cooldown_seconds
        self.circuit_breaker_losses = circuit_breaker_losses
        self.atr_multiplier_sl = atr_multiplier_sl
        self.rr_ratio = rr_ratio

        self._daily_metrics: Optional[DailyRiskMetrics] = None
        self._open_positions: list[dict] = []
        self._state = RiskState.OK
        self._halt_reason: Optional[str] = None

    def _reset_daily_if_needed(self, now: datetime) -> None:
        today = now.strftime("%Y-%m-%d")
        if self._daily_metrics is None or self._daily_metrics.date != today:
            starting_equity = (
                self._daily_metrics.current_equity
                if self._daily_metrics
                else self.initial_equity
            )
            self._daily_metrics = DailyRiskMetrics(
                date=today,
                starting_equity=starting_equity,
                current_equity=starting_equity,
            )
            logger.info("New trading day: %s, starting equity: %.2f", today, starting_equity)

    def update_equity(self, equity: float, now: Optional[datetime] = None) -> None:
        """Update current equity and check daily loss limits."""
        now = now or datetime.now(timezone.utc)
        self._reset_daily_if_needed(now)
        if self._daily_metrics:
            self._daily_metrics.current_equity = equity
            self._daily_metrics.realized_pnl = equity - self._daily_metrics.starting_equity

            # Check daily loss limit
            if self._daily_metrics.daily_return <= -self.max_daily_loss:
                self._halt(f"Daily loss limit reached: {self._daily_metrics.daily_return:.2%}")
            elif self._daily_metrics.daily_return <= -self.max_daily_loss * 0.8:
                self._state = RiskState.WARNING
                logger.warning(
                    "Approaching daily loss limit: %.2f%%",
                    self._daily_metrics.daily_return * 100,
                )

    def record_trade(
        self,
        pnl: float,
        is_win: bool,
        now: Optional[datetime] = None,
    ) -> None:
        """Record a completed trade for risk tracking."""
        now = now or datetime.now(timezone.utc)
        self._reset_daily_if_needed(now)
        if not self._daily_metrics:
            return

        self._daily_metrics.trades_today += 1
        self._daily_metrics.realized_pnl += pnl
        self._daily_metrics.last_trade_time = now

        if is_win:
            self._daily_metrics.winning_trades += 1
            self._daily_metrics.consecutive_losses = 0
        else:
            self._daily_metrics.losing_trades += 1
            self._daily_metrics.consecutive_losses += 1
            self._daily_metrics.max_consecutive_losses = max(
                self._daily_metrics.max_consecutive_losses,
                self._daily_metrics.consecutive_losses,
            )

        # Circuit breaker: consecutive losses
        if self._daily_metrics.consecutive_losses >= self.circuit_breaker_losses:
            self._halt(
                f"Circuit breaker: {self._daily_metrics.consecutive_losses} consecutive losses"
            )

    def _halt(self, reason: str) -> None:
        self._state = RiskState.HALTED
        self._halt_reason = reason
        logger.critical("TRADING HALTED: %s", reason)

    def can_trade(
        self,
        signal_confidence: float,
        min_probability: float,
        now: Optional[datetime] = None,
    ) -> RiskCheckResult:
        """Pre-trade risk check. Returns whether a trade is allowed and recommended size."""
        now = now or datetime.now(timezone.utc)
        self._reset_daily_if_needed(now)

        # Check if halted
        if self._state == RiskState.HALTED:
            return RiskCheckResult(
                allowed=False,
                reason=f"Trading halted: {self._halt_reason}",
                state=self._state,
                max_position_size=0.0,
                recommended_size=0.0,
            )

        # Check daily loss limit
        if self._daily_metrics and self._daily_metrics.daily_return <= -self.max_daily_loss:
            self._halt("Daily loss limit exceeded")
            return RiskCheckResult(
                allowed=False,
                reason="Daily loss limit exceeded",
                state=self._state,
                max_position_size=0.0,
                recommended_size=0.0,
            )

        # Check confidence threshold
        if signal_confidence < min_probability:
            return RiskCheckResult(
                allowed=False,
                reason=f"Signal confidence {signal_confidence:.2%} below threshold {min_probability:.2%}",
                state=self._state,
                max_position_size=0.0,
                recommended_size=0.0,
            )

        # Check cooldown
        if (
            self._daily_metrics
            and self._daily_metrics.last_trade_time
            and (now - self._daily_metrics.last_trade_time).total_seconds()
            < self.cooldown_seconds
        ):
            remaining = self.cooldown_seconds - (
                now - self._daily_metrics.last_trade_time
            ).total_seconds()
            return RiskCheckResult(
                allowed=False,
                reason=f"Cooldown active: {remaining:.0f}s remaining",
                state=self._state,
                max_position_size=0.0,
                recommended_size=0.0,
            )

        # Check concurrent positions
        if len(self._open_positions) >= self.max_concurrent_positions:
            return RiskCheckResult(
                allowed=False,
                reason=f"Max concurrent positions ({self.max_concurrent_positions}) reached",
                state=self._state,
                max_position_size=0.0,
                recommended_size=0.0,
            )

        # Calculate recommended position size
        equity = (
            self._daily_metrics.current_equity
            if self._daily_metrics
            else self.initial_equity
        )
        risk_amount = equity * self.risk_per_trade
        recommended_size = min(risk_amount, self.max_position_size)

        # Warning state if approaching limits
        state = self._state
        if self._daily_metrics and self._daily_metrics.daily_return <= -self.max_daily_loss * 0.5:
            state = RiskState.WARNING

        return RiskCheckResult(
            allowed=True,
            reason="Risk check passed",
            state=state,
            max_position_size=self.max_position_size,
            recommended_size=recommended_size,
        )

    def open_position(self, position: dict) -> None:
        """Register an open position."""
        self._open_positions.append(position)

    def close_position(self, position_id: str) -> None:
        """Remove a closed position."""
        self._open_positions = [p for p in self._open_positions if p.get("id") != position_id]

    @property
    def state(self) -> RiskState:
        return self._state

    @property
    def halt_reason(self) -> Optional[str]:
        return self._halt_reason

    @property
    def daily_metrics(self) -> Optional[DailyRiskMetrics]:
        return self._daily_metrics

    def reset(self) -> None:
        """Reset risk manager state (for testing)."""
        self._state = RiskState.OK
        self._halt_reason = None
        self._open_positions = []
        self._daily_metrics = None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    rm = RiskManager(initial_equity=10000.0, circuit_breaker_losses=3)

    # Simulate trades
    now = datetime.now(timezone.utc)
    for i in range(5):
        result = rm.can_trade(signal_confidence=0.6, min_probability=0.55, now=now)
        print(f"Trade {i+1}: allowed={result.allowed}, reason={result.reason}")
        rm.record_trade(pnl=-100.0, is_win=False, now=now)
        now += timedelta(minutes=1)

    result = rm.can_trade(signal_confidence=0.6, min_probability=0.55, now=now)
    print(f"\nAfter circuit breaker: allowed={result.allowed}, reason={result.reason}")
    print(f"State: {rm.state}")
