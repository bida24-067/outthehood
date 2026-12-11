"""Unit tests for risk management."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.risk.risk_manager import RiskManager, RiskState


@pytest.fixture
def rm() -> RiskManager:
    return RiskManager(
        initial_equity=10000.0,
        risk_per_trade=0.01,
        max_daily_loss=0.05,
        circuit_breaker_losses=3,
    )


def test_can_trade_ok(rm: RiskManager) -> None:
    now = datetime.now(timezone.utc)
    result = rm.can_trade(signal_confidence=0.6, min_probability=0.55, now=now)
    assert result.allowed is True
    assert result.state == RiskState.OK


def test_can_trade_low_confidence(rm: RiskManager) -> None:
    now = datetime.now(timezone.utc)
    result = rm.can_trade(signal_confidence=0.5, min_probability=0.55, now=now)
    assert result.allowed is False
    assert "below threshold" in result.reason


def test_circuit_breaker(rm: RiskManager) -> None:
    now = datetime.now(timezone.utc)
    for i in range(3):
        rm.record_trade(pnl=-100.0, is_win=False, now=now + timedelta(minutes=i))
    assert rm.state == RiskState.HALTED
    result = rm.can_trade(signal_confidence=0.6, min_probability=0.55, now=now)
    assert result.allowed is False
    assert "halted" in result.reason.lower()


def test_daily_loss_limit(rm: RiskManager) -> None:
    now = datetime.now(timezone.utc)
    # Simulate a large loss that exceeds daily limit
    rm.update_equity(equity=9400.0, now=now)  # 6% loss
    assert rm.state == RiskState.HALTED


def test_cooldown(rm: RiskManager) -> None:
    now = datetime.now(timezone.utc)
    result = rm.can_trade(signal_confidence=0.6, min_probability=0.55, now=now)
    assert result.allowed is True
    rm.record_trade(pnl=50.0, is_win=True, now=now)
    # Immediate second trade should be blocked by cooldown
    result2 = rm.can_trade(signal_confidence=0.6, min_probability=0.55, now=now)
    assert result2.allowed is False
    assert "cooldown" in result2.reason.lower()


def test_reset(rm: RiskManager) -> None:
    now = datetime.now(timezone.utc)
    for i in range(3):
        rm.record_trade(pnl=-100.0, is_win=False, now=now + timedelta(minutes=i))
    assert rm.state == RiskState.HALTED
    rm.reset()
    assert rm.state == RiskState.OK
    result = rm.can_trade(signal_confidence=0.6, min_probability=0.55, now=now)
    assert result.allowed is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
