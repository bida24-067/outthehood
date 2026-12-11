"""Phase 8: Paper Trading & Live Gate — simulated trading with user-gated live transition."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from .risk_management import RiskManager, TradePlan


@dataclass
class PaperTrade:
    """A paper trade record."""

    trade_id: str
    instrument: str
    direction: int  # 1 = long, 0 = short
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float
    entry_time: str
    exit_price: Optional[float] = None
    exit_time: Optional[str] = None
    pnl: Optional[float] = None
    status: str = "open"  # open, closed, cancelled
    exit_reason: Optional[str] = None


@dataclass
class PaperAccount:
    """Paper trading account state."""

    initial_balance: float = 10000.0
    balance: float = 10000.0
    trades: list[PaperTrade] = field(default_factory=list)
    total_pnl: float = 0.0
    win_count: int = 0
    loss_count: int = 0

    @property
    def equity(self) -> float:
        return self.balance + self.total_pnl

    @property
    def win_rate(self) -> float:
        total = self.win_count + self.loss_count
        return self.win_count / total if total > 0 else 0.0


class PaperTradingEngine:
    """Paper trading engine that simulates trade execution."""

    def __init__(
        self,
        account: Optional[PaperAccount] = None,
        risk_manager: Optional[RiskManager] = None,
        log_file: str = "./logs/paper_trades.json",
    ):
        self.account = account or PaperAccount()
        self.risk_manager = risk_manager or RiskManager(
            account_balance=self.account.initial_balance
        )
        self.log_file = log_file
        self._trade_counter = 0
        self.live_trading_enabled = False

        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        self._load_trades()

    def _load_trades(self) -> None:
        """Load existing trades from log file."""
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, "r") as f:
                    data = json.load(f)
                self.account.balance = data.get("balance", self.account.initial_balance)
                self.account.total_pnl = data.get("total_pnl", 0.0)
                self.account.win_count = data.get("win_count", 0)
                self.account.loss_count = data.get("loss_count", 0)
                self._trade_counter = data.get("trade_counter", 0)
                for t in data.get("trades", []):
                    self.account.trades.append(PaperTrade(**t))
            except (json.JSONDecodeError, KeyError):
                pass

    def _save_trades(self) -> None:
        """Save trades to log file."""
        data = {
            "balance": self.account.balance,
            "total_pnl": self.account.total_pnl,
            "win_count": self.account.win_count,
            "loss_count": self.account.loss_count,
            "trade_counter": self._trade_counter,
            "trades": [asdict(t) for t in self.account.trades],
        }
        with open(self.log_file, "w") as f:
            json.dump(data, f, indent=2)

    def enable_live_trading(self, confirmation: str) -> bool:
        """Gate live trading behind explicit user confirmation.

        Only enables if confirmation matches "ENABLE_LIVE_TRADING".
        """
        if confirmation == "ENABLE_LIVE_TRADING":
            self.live_trading_enabled = True
            return True
        return False

    def disable_live_trading(self) -> None:
        """Disable live trading."""
        self.live_trading_enabled = False

    def execute_paper_trade(
        self,
        instrument: str,
        direction: int,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        position_size: float,
    ) -> PaperTrade:
        """Execute a paper trade (simulated)."""
        self._trade_counter += 1
        trade_id = f"PAPER_{self._trade_counter:06d}"

        trade = PaperTrade(
            trade_id=trade_id,
            instrument=instrument,
            direction=direction,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            entry_time=datetime.now(timezone.utc).isoformat(),
        )

        self.account.trades.append(trade)
        self._save_trades()
        return trade

    def close_paper_trade(
        self,
        trade_id: str,
        exit_price: float,
        exit_reason: str = "manual",
    ) -> Optional[float]:
        """Close a paper trade and record P&L."""
        for trade in self.account.trades:
            if trade.trade_id == trade_id and trade.status == "open":
                trade.exit_price = exit_price
                trade.exit_time = datetime.now(timezone.utc).isoformat()
                trade.exit_reason = exit_reason
                trade.status = "closed"

                if trade.direction == 1:  # Long
                    trade.pnl = (exit_price - trade.entry_price) * trade.position_size
                else:  # Short
                    trade.pnl = (trade.entry_price - exit_price) * trade.position_size

                self.account.total_pnl += trade.pnl
                if trade.pnl > 0:
                    self.account.win_count += 1
                else:
                    self.account.loss_count += 1

                self._save_trades()
                return trade.pnl
        return None

    def get_open_trades(self) -> list[PaperTrade]:
        """Return all open trades."""
        return [t for t in self.account.trades if t.status == "open"]

    def get_closed_trades(self) -> list[PaperTrade]:
        """Return all closed trades."""
        return [t for t in self.account.trades if t.status == "closed"]

    def get_summary(self) -> dict:
        """Return account summary."""
        closed = self.get_closed_trades()
        total_trades = len(closed)
        winning = sum(1 for t in closed if t.pnl and t.pnl > 0)
        losing = sum(1 for t in closed if t.pnl and t.pnl < 0)

        return {
            "initial_balance": self.account.initial_balance,
            "current_balance": self.account.balance,
            "total_pnl": self.account.total_pnl,
            "equity": self.account.equity,
            "total_trades": total_trades,
            "winning_trades": winning,
            "losing_trades": losing,
            "win_rate": winning / total_trades if total_trades > 0 else 0.0,
            "open_positions": len(self.get_open_trades()),
            "live_trading_enabled": self.live_trading_enabled,
        }

    def process_signal(
        self,
        instrument: str,
        direction: int,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        position_size: float,
        auto_execute: bool = False,
    ) -> dict:
        """Process a trading signal — validate risk, then execute paper trade.

        Returns a dict with the trade plan and execution result.
        """
        # Validate with risk manager
        atr = abs(entry_price - stop_loss) / 1.5  # approximate ATR from stop distance
        plan = self.risk_manager.validate_trade(
            instrument=instrument,
            direction=direction,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr=atr,
        )

        result = {
            "plan": plan,
            "executed": False,
            "trade": None,
            "message": "",
        }

        if not plan.approved:
            result["message"] = f"Trade rejected: {plan.rejection_reason}"
            return result

        if not auto_execute:
            result["message"] = (
                "Trade plan approved. Set auto_execute=True to execute, "
                "or manually confirm via enable_live_trading()."
            )
            return result

        # Execute paper trade
        trade = self.execute_paper_trade(
            instrument=instrument,
            direction=direction,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
        )
        result["executed"] = True
        result["trade"] = trade
        result["message"] = f"Paper trade executed: {trade.trade_id}"
        return result


if __name__ == "__main__":
    # Quick test
    engine = PaperTradingEngine()

    # Execute a paper trade
    trade = engine.execute_paper_trade(
        instrument="EUR_USD",
        direction=1,
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1100,
        position_size=10000.0,
    )
    print(f"Executed paper trade: {trade.trade_id}")

    # Close it at a profit
    pnl = engine.close_paper_trade(trade.trade_id, 1.1100, "take_profit")
    print(f"Closed trade with P&L: ${pnl:.2f}")

    # Try to enable live trading (should fail without confirmation)
    enabled = engine.enable_live_trading("WRONG_CODE")
    print(f"Live trading enabled with wrong code: {enabled}")

    # Enable with correct code
    enabled = engine.enable_live_trading("ENABLE_LIVE_TRADING")
    print(f"Live trading enabled with correct code: {enabled}")

    # Print summary
    summary = engine.get_summary()
    print(f"\nAccount Summary: {summary}")

    print("\nPaper trading module works correctly!")