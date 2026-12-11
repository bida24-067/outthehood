"""TDD tests for risk management module."""

import pytest

from src.risk_management import RiskManager, RiskParameters, TradePlan


class TestRiskParameters:
    """Test the RiskParameters dataclass."""

    def test_default_values(self):
        """Test default risk parameters."""
        params = RiskParameters()
        assert params.risk_per_trade == 0.02
        assert params.min_risk_reward == 2.0
        assert params.max_drawdown == 0.20
        assert params.stop_loss_atr_mult == 1.5
        assert params.take_profit_atr_mult == 3.0
        assert params.max_correlated_positions == 1

    def test_custom_values(self):
        """Test custom risk parameters."""
        params = RiskParameters(
            risk_per_trade=0.01,
            min_risk_reward=3.0,
            max_drawdown=0.10,
        )
        assert params.risk_per_trade == 0.01
        assert params.min_risk_reward == 3.0
        assert params.max_drawdown == 0.10


class TestRiskManager:
    """Test the RiskManager class."""

    def test_initialization(self):
        """Test RiskManager initialization."""
        rm = RiskManager(account_balance=10000.0)
        assert rm.account_balance == 10000.0
        assert rm.peak_balance == 10000.0
        assert rm.daily_pnl == 0.0
        assert len(rm.open_positions) == 0

    def test_calculate_position_size(self):
        """Test position size calculation."""
        rm = RiskManager(account_balance=10000.0)

        # Risk 2% of $10,000 = $200
        # Stop distance = $0.0050
        # Position size = $200 / $0.0050 = 40,000
        size = rm.calculate_position_size(
            entry_price=1.1000,
            stop_loss=1.0950,
            direction=1,
        )
        expected = (10000.0 * 0.02) / abs(1.1000 - 1.0950)
        assert abs(size - expected) < 0.01

    def test_calculate_position_size_zero_distance(self):
        """Test position size with zero stop distance."""
        rm = RiskManager(account_balance=10000.0)
        size = rm.calculate_position_size(
            entry_price=1.1000,
            stop_loss=1.1000,
            direction=1,
        )
        assert size == 0.0

    def test_calculate_sl_tp_long(self):
        """Test SL/TP calculation for long position."""
        rm = RiskManager(account_balance=10000.0)
        sl, tp = rm.calculate_sl_tp(
            entry_price=1.1000,
            direction=1,
            atr=0.0050,
        )
        assert sl == 1.1000 - 1.5 * 0.0050  # 1.0925
        assert tp == 1.1000 + 3.0 * 0.0050  # 1.1150

    def test_calculate_sl_tp_short(self):
        """Test SL/TP calculation for short position."""
        rm = RiskManager(account_balance=10000.0)
        sl, tp = rm.calculate_sl_tp(
            entry_price=1.1000,
            direction=0,
            atr=0.0050,
        )
        assert sl == 1.1000 + 1.5 * 0.0050  # 1.1075
        assert tp == 1.1000 - 3.0 * 0.0050  # 1.0850

    def test_validate_trade_approved(self):
        """Test trade validation when all checks pass."""
        rm = RiskManager(account_balance=10000.0)
        plan = rm.validate_trade(
            instrument="EUR_USD",
            direction=1,
            entry_price=1.1000,
            stop_loss=1.0950,
            take_profit=1.1150,  # 15 pips reward / 5 pips risk = 3.0 R:R
            atr=0.0050,
        )

        assert plan.approved is True
        assert plan.rejection_reason is None
        assert plan.position_size > 0
        assert plan.risk_amount > 0
        assert plan.risk_reward >= 2.0  # (1.1150-1.1000)/|1.1000-1.0950| = 3.0

    def test_validate_trade_poor_risk_reward(self):
        """Test trade validation with poor risk:reward."""
        rm = RiskManager(account_balance=10000.0)
        plan = rm.validate_trade(
            instrument="EUR_USD",
            direction=1,
            entry_price=1.1000,
            stop_loss=1.0990,
            take_profit=1.1010,
            atr=0.0050,
        )

        assert plan.approved is False
        assert plan.rejection_reason is not None
        assert "Risk:reward" in plan.rejection_reason

    def test_validate_trade_wrong_sl_side_long(self):
        """Test trade validation with SL above entry for long."""
        rm = RiskManager(account_balance=10000.0)
        plan = rm.validate_trade(
            instrument="EUR_USD",
            direction=1,
            entry_price=1.1000,
            stop_loss=1.1050,  # Above entry - wrong for long
            take_profit=1.1200,
            atr=0.0050,
        )

        assert plan.approved is False
        assert "Stop loss must be below entry" in plan.rejection_reason

    def test_validate_trade_wrong_sl_side_short(self):
        """Test trade validation with SL below entry for short."""
        rm = RiskManager(account_balance=10000.0)
        plan = rm.validate_trade(
            instrument="EUR_USD",
            direction=0,
            entry_price=1.1000,
            stop_loss=1.0950,  # Below entry - wrong for short
            take_profit=1.0800,
            atr=0.0050,
        )

        assert plan.approved is False
        assert "Stop loss must be above entry" in plan.rejection_reason

    def test_validate_trade_max_drawdown(self):
        """Test trade validation when max drawdown is reached."""
        rm = RiskManager(account_balance=10000.0)
        rm.peak_balance = 10000.0
        rm.account_balance = 7500.0  # 25% drawdown

        can_trade, reason = rm.can_trade()
        assert can_trade is False
        assert "Max drawdown" in reason

    def test_validate_trade_can_trade_normal(self):
        """Test can_trade when conditions are normal."""
        rm = RiskManager(account_balance=10000.0)
        can_trade, reason = rm.can_trade()
        assert can_trade is True
        assert reason is None

    def test_open_and_close_position(self):
        """Test opening and closing positions."""
        rm = RiskManager(account_balance=10000.0)

        plan = rm.validate_trade(
            instrument="EUR_USD",
            direction=1,
            entry_price=1.1000,
            stop_loss=1.0950,
            take_profit=1.1150,  # 3.0 R:R
            atr=0.0050,
        )
        assert plan.approved is True

        assert rm.open_position(plan) is True
        assert len(rm.open_positions) == 1

        # Close at take profit
        pnl = rm.close_position(0, 1.1150)
        assert pnl > 0  # Profitable long trade
        assert len(rm.open_positions) == 0
        assert rm.account_balance > 10000.0

    def test_close_position_invalid_index(self):
        """Test closing position with invalid index."""
        rm = RiskManager(account_balance=10000.0)
        pnl = rm.close_position(999, 1.1000)
        assert pnl == 0.0

    def test_get_current_drawdown(self):
        """Test drawdown calculation."""
        rm = RiskManager(account_balance=8000.0)
        rm.peak_balance = 10000.0
        drawdown = rm.get_current_drawdown()
        assert abs(drawdown - 0.20) < 0.001  # 20% drawdown

    def test_reset_daily(self):
        """Test daily P&L reset."""
        rm = RiskManager(account_balance=10000.0)
        rm.daily_pnl = 500.0
        rm.reset_daily()
        assert rm.daily_pnl == 0.0


class TestTradePlan:
    """Test the TradePlan dataclass."""

    def test_trade_plan_creation(self):
        """Test TradePlan creation."""
        plan = TradePlan(
            instrument="EUR_USD",
            direction=1,
            entry_price=1.1000,
            stop_loss=1.0950,
            take_profit=1.1100,
            position_size=40000.0,
            risk_amount=200.0,
            risk_reward=2.0,
            approved=True,
        )
        assert plan.instrument == "EUR_USD"
        assert plan.direction == 1
        assert plan.approved is True
        assert plan.rejection_reason is None