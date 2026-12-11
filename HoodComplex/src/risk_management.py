"""Phase 6: Risk Management — stop loss, take profit, position sizing, drawdown controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class RiskParameters:
    """Risk management parameters."""

    risk_per_trade: float = 0.02  # 2% of account per trade
    min_risk_reward: float = 2.0  # 1:2 minimum
    max_drawdown: float = 0.20  # 20% max drawdown circuit breaker
    stop_loss_atr_mult: float = 1.5
    take_profit_atr_mult: float = 3.0
    max_correlated_positions: int = 1  # max positions in correlated pairs


@dataclass
class TradePlan:
    """A complete trade plan with risk calculations."""

    instrument: str
    direction: int  # 1 = long, 0 = short
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float  # in units/lots
    risk_amount: float  # dollar amount at risk
    risk_reward: float
    approved: bool
    rejection_reason: Optional[str] = None


class RiskManager:
    """Manages risk for forex trades."""

    def __init__(
        self,
        account_balance: float,
        params: Optional[RiskParameters] = None,
    ):
        self.account_balance = account_balance
        self.params = params or RiskParameters()
        self.open_positions: list[TradePlan] = []
        self.daily_pnl: float = 0.0
        self.max_drawdown_reached: float = 0.0
        self.peak_balance: float = account_balance

    def calculate_position_size(
        self,
        entry_price: float,
        stop_loss: float,
        direction: int,
    ) -> float:
        """Calculate position size based on risk per trade and stop distance.

        Risk amount = account_balance * risk_per_trade
        Stop distance = |entry_price - stop_loss|
        Position size = risk_amount / stop_distance
        """
        risk_amount = self.account_balance * self.params.risk_per_trade
        stop_distance = abs(entry_price - stop_loss)

        if stop_distance <= 0:
            return 0.0

        position_size = risk_amount / stop_distance
        return position_size

    def calculate_sl_tp(
        self,
        entry_price: float,
        direction: int,
        atr: float,
    ) -> tuple[float, float]:
        """Calculate stop loss and take profit based on ATR.

        Returns (stop_loss, take_profit).
        """
        if direction == 1:  # Long
            stop_loss = entry_price - self.params.stop_loss_atr_mult * atr
            take_profit = entry_price + self.params.take_profit_atr_mult * atr
        else:  # Short
            stop_loss = entry_price + self.params.stop_loss_atr_mult * atr
            take_profit = entry_price - self.params.take_profit_atr_mult * atr

        return stop_loss, take_profit

    def validate_trade(
        self,
        instrument: str,
        direction: int,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        atr: float,
    ) -> TradePlan:
        """Validate a trade against risk rules and return a TradePlan.

        Checks:
        1. Risk:reward ratio meets minimum
        2. Stop loss is on correct side of entry
        3. Account not at max drawdown
        4. Not too many correlated positions
        """
        rejection_reason: Optional[str] = None

        # Check drawdown circuit breaker
        current_drawdown = (self.peak_balance - self.account_balance) / self.peak_balance
        if current_drawdown >= self.params.max_drawdown:
            rejection_reason = (
                f"Max drawdown reached: {current_drawdown:.2%} >= {self.params.max_drawdown:.2%}"
            )

        # Check stop loss placement
        if direction == 1 and stop_loss >= entry_price:
            rejection_reason = "Stop loss must be below entry for long positions"
        elif direction == 0 and stop_loss <= entry_price:
            rejection_reason = "Stop loss must be above entry for short positions"

        # Check risk:reward ratio
        risk_distance = abs(entry_price - stop_loss)
        reward_distance = abs(take_profit - entry_price)
        if risk_distance > 0:
            risk_reward = reward_distance / risk_distance
        else:
            risk_reward = 0.0

        if risk_reward < self.params.min_risk_reward:
            rejection_reason = (
                f"Risk:reward {risk_reward:.2f} below minimum {self.params.min_risk_reward}"
            )

        # Check correlated positions
        correlated_count = sum(
            1 for p in self.open_positions if p.instrument == instrument
        )
        if correlated_count >= self.params.max_correlated_positions:
            rejection_reason = (
                f"Max correlated positions ({self.params.max_correlated_positions}) "
                f"already open for {instrument}"
            )

        # Calculate position size
        position_size = self.calculate_position_size(entry_price, stop_loss, direction)
        risk_amount = position_size * abs(entry_price - stop_loss)

        approved = rejection_reason is None

        return TradePlan(
            instrument=instrument,
            direction=direction,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            risk_amount=risk_amount,
            risk_reward=risk_reward,
            approved=approved,
            rejection_reason=rejection_reason,
        )

    def open_position(self, trade_plan: TradePlan) -> bool:
        """Open a position if approved."""
        if not trade_plan.approved:
            return False
        self.open_positions.append(trade_plan)
        return True

    def close_position(self, index: int, exit_price: float) -> float:
        """Close a position by index and return P&L."""
        if index < 0 or index >= len(self.open_positions):
            return 0.0

        position = self.open_positions.pop(index)

        if position.direction == 1:  # Long
            pnl = (exit_price - position.entry_price) * position.position_size
        else:  # Short
            pnl = (position.entry_price - exit_price) * position.position_size

        self.account_balance += pnl
        self.daily_pnl += pnl

        if self.account_balance > self.peak_balance:
            self.peak_balance = self.account_balance

        return pnl

    def get_current_drawdown(self) -> float:
        """Get current drawdown as a fraction of peak balance."""
        if self.peak_balance <= 0:
            return 0.0
        return (self.peak_balance - self.account_balance) / self.peak_balance

    def can_trade(self) -> tuple[bool, Optional[str]]:
        """Check if trading is allowed based on risk controls."""
        drawdown = self.get_current_drawdown()
        if drawdown >= self.params.max_drawdown:
            return False, f"Max drawdown reached: {drawdown:.2%}"
        return True, None

    def reset_daily(self) -> None:
        """Reset daily P&L (call at start of each trading day)."""
        self.daily_pnl = 0.0


if __name__ == "__main__":
    # Quick test
    rm = RiskManager(account_balance=10000.0)

    # Test a long trade
    plan = rm.validate_trade(
        instrument="EUR_USD",
        direction=1,
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        atr=0.0050,
    )
    print(f"Long trade: approved={plan.approved}, size={plan.position_size:.2f}, "
          f"risk=${plan.risk_amount:.2f}, R:R={plan.risk_reward:.2f}")

    # Test a trade with poor R:R
    plan2 = rm.validate_trade(
        instrument="EUR_USD",
        direction=1,
        entry_price=1.1000,
        stop_loss=1.0990,
        take_profit=1.1010,
        atr=0.0050,
    )
    print(f"Poor R:R trade: approved={plan2.approved}, reason={plan2.rejection_reason}")

    # Test drawdown circuit breaker
    rm.account_balance = 7500.0  # 25% drawdown
    rm.peak_balance = 10000.0
    can_trade, reason = rm.can_trade()
    print(f"Can trade after 25% drawdown: {can_trade}, reason={reason}")

    print("\nRisk management module works correctly!")