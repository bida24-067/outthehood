"""Paper trading validation engine — walk-forward simulation before live trading.

Simulates real-time trading on historical data to validate that live performance
matches backtested results. Runs the model candle-by-candle, generating signals
and tracking P&L as if trading in real time.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from .production_model import ProductionForexModel
from .risk_management import RiskManager, TradePlan


@dataclass
class PaperTrade:
    """A single paper trade record."""

    trade_id: str
    instrument: str
    direction: int  # 1=long, 0=short, -1=no signal
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float
    entry_time: str
    confidence: float
    exit_price: Optional[float] = None
    exit_time: Optional[str] = None
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    status: str = "open"  # open, closed_sl, closed_tp, closed_manual
    exit_reason: Optional[str] = None
    risk_reward: Optional[float] = None


@dataclass
class ValidationSummary:
    """Summary of paper trading validation results."""

    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    total_pnl: float
    total_pct: float
    expectancy: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    profit_factor: float
    avg_risk_reward: float
    avg_confidence: float
    trades_per_day: float
    start_date: str
    end_date: str
    initial_balance: float
    final_balance: float


class PaperValidationEngine:
    """Walk-forward paper trading validation.

    Replays historical data candle-by-candle, generating signals at each step
    and tracking outcomes as if trading in real time.
    """

    def __init__(
        self,
        model: ProductionForexModel,
        initial_balance: float = 10000.0,
        risk_per_trade: float = 0.02,
        stop_loss_atr_mult: float = 1.5,
        take_profit_atr_mult: float = 3.0,
        min_confidence: float = 0.55,
        log_file: str = "./logs/paper_validation.json",
    ):
        self.model = model
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.risk_per_trade = risk_per_trade
        self.stop_loss_atr_mult = stop_loss_atr_mult
        self.take_profit_atr_mult = take_profit_atr_mult
        self.min_confidence = min_confidence
        self.log_file = log_file

        self.risk_manager = RiskManager(
            account_balance=initial_balance,
        )
        self.trades: list[PaperTrade] = []
        self.equity_curve: list[dict] = []  # {time, balance, drawdown}
        self._trade_counter = 0

        os.makedirs(os.path.dirname(log_file), exist_ok=True)

    def run_validation(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        instrument: str = "EUR/USD",
    ) -> ValidationSummary:
        """Run walk-forward paper trading validation on historical data.

        Args:
            df: Historical OHLCV + feature DataFrame (must be sorted by time)
            feature_columns: List of feature column names for the model
            instrument: Instrument being traded

        Returns:
            ValidationSummary with performance metrics
        """
        df = df.sort_values("time").reset_index(drop=True)

        if len(df) < 100:
            raise ValueError("Insufficient data for validation (need >= 100 candles)")

        start_time = df["time"].iloc[0]
        end_time = df["time"].iloc[-1]

        for i in range(len(df) - 1):
            current = df.iloc[i]
            next_candle = df.iloc[i + 1]

            # Build feature row for current candle
            X = current[feature_columns].to_frame().T

            # Get current price and ATR
            current_price = float(current["close"])
            atr = float(current["atr_14"]) if "atr_14" in current.index else current_price * 0.01

            # Generate trade decision
            decision = self.model.predict_with_decision(
                X,
                current_price=current_price,
                atr=atr,
                stop_loss_atr_mult=self.stop_loss_atr_mult,
                take_profit_atr_mult=self.take_profit_atr_mult,
            )

            # Check if we can trade (risk controls)
            can_trade, _ = self.risk_manager.can_trade()

            # Manage existing open positions
            self._check_exits(next_candle, instrument)

            # Enter new position if signal approved
            if (
                decision["trade_approved"]
                and can_trade
                and decision["direction"] != -1
                and not self._has_open_position(instrument)
            ):
                self._enter_position(
                    instrument=instrument,
                    decision=decision,
                    entry_time=str(current["time"]),
                )

            # Record equity curve
            self._record_equity(current["time"], instrument)

        # Close any remaining open positions at the end
        if self.trades:
            last_price = float(df["close"].iloc[-1])
            for trade in self.trades:
                if trade.status == "open":
                    self._close_trade(trade, last_price, str(df["time"].iloc[-1]), "end_of_data")

        return self._compute_summary(start_time, end_time, instrument)

    def _enter_position(
        self,
        instrument: str,
        decision: dict,
        entry_time: str,
    ) -> None:
        """Enter a new paper position."""
        self._trade_counter += 1
        trade_id = f"PAPER_{self._trade_counter:06d}"

        # Calculate position size based on risk
        risk_amount = self.balance * self.risk_per_trade
        risk_distance = abs(decision["current_price"] - decision["stop_loss"])
        if risk_distance <= 0:
            return

        position_size = risk_amount / risk_distance

        trade = PaperTrade(
            trade_id=trade_id,
            instrument=instrument,
            direction=decision["direction"],
            entry_price=decision["current_price"],
            stop_loss=decision["stop_loss"],
            take_profit=decision["take_profit"],
            position_size=position_size,
            entry_time=entry_time,
            confidence=decision["confidence"],
            risk_reward=decision["risk_reward"],
        )

        self.trades.append(trade)

    def _check_exits(self, candle: pd.Series, instrument: str) -> None:
        """Check if any open positions should be closed based on next candle's high/low."""
        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])
        exit_time = str(candle["time"])

        for trade in self.trades:
            if trade.status != "open":
                continue

            if trade.direction == 1:  # Long
                if low <= trade.stop_loss:
                    self._close_trade(trade, trade.stop_loss, exit_time, "stop_loss")
                elif high >= trade.take_profit:
                    self._close_trade(trade, trade.take_profit, exit_time, "take_profit")
            elif trade.direction == 0:  # Short
                if high >= trade.stop_loss:
                    self._close_trade(trade, trade.stop_loss, exit_time, "stop_loss")
                elif low <= trade.take_profit:
                    self._close_trade(trade, trade.take_profit, exit_time, "take_profit")

    def _close_trade(
        self,
        trade: PaperTrade,
        exit_price: float,
        exit_time: str,
        exit_reason: str,
    ) -> None:
        """Close a paper trade and record P&L."""
        trade.exit_price = exit_price
        trade.exit_time = exit_time
        trade.exit_reason = exit_reason
        trade.status = "closed"

        if trade.direction == 1:  # Long
            trade.pnl = (exit_price - trade.entry_price) * trade.position_size
        else:  # Short
            trade.pnl = (trade.entry_price - exit_price) * trade.position_size

        trade.pnl_pct = trade.pnl / (trade.entry_price * trade.position_size) * 100
        self.balance += trade.pnl

    def _has_open_position(self, instrument: str) -> bool:
        """Check if there's already an open position for this instrument."""
        return any(t.status == "open" and t.instrument == instrument for t in self.trades)

    def _record_equity(self, timestamp, instrument: str) -> None:
        """Record equity curve point."""
        open_pnl = 0.0
        for trade in self.trades:
            if trade.status == "open":
                # Approximate unrealized P&L (would need current price)
                pass

        total_equity = self.balance + open_pnl
        peak = max([e["equity"] for e in self.equity_curve] + [self.initial_balance])
        drawdown = (peak - total_equity) / peak if peak > 0 else 0.0

        self.equity_curve.append(
            {
                "time": str(timestamp),
                "balance": self.balance,
                "equity": total_equity,
                "drawdown": drawdown,
            }
        )

    def _compute_summary(
        self,
        start_time,
        end_time,
        instrument: str,
    ) -> ValidationSummary:
        """Compute validation summary metrics."""
        closed = [t for t in self.trades if t.status == "closed"]
        total_trades = len(closed)

        if total_trades == 0:
            return ValidationSummary(
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                win_rate=0.0,
                total_pnl=0.0,
                total_pct=0.0,
                expectancy=0.0,
                max_drawdown=0.0,
                max_drawdown_pct=0.0,
                sharpe_ratio=0.0,
                profit_factor=0.0,
                avg_risk_reward=0.0,
                avg_confidence=0.0,
                trades_per_day=0.0,
                start_date=str(start_time),
                end_date=str(end_time),
                initial_balance=self.initial_balance,
                final_balance=self.balance,
            )

        winning = [t for t in closed if t.pnl and t.pnl > 0]
        losing = [t for t in closed if t.pnl and t.pnl < 0]

        win_rate = len(winning) / total_trades
        total_pnl = sum(t.pnl for t in closed if t.pnl)
        total_pct = total_pnl / self.initial_balance * 100
        expectancy = total_pnl / total_trades

        # Max drawdown from equity curve
        if self.equity_curve:
            equity_values = [e["equity"] for e in self.equity_curve]
            running_max = []
            peak = equity_values[0]
            for v in equity_values:
                peak = max(peak, v)
                running_max.append(peak)
            drawdowns = [(peak - v) / peak for peak, v in zip(running_max, equity_values)]
            max_drawdown = max(drawdowns) if drawdowns else 0.0
            max_drawdown_pct = max_drawdown * 100
        else:
            max_drawdown = 0.0
            max_drawdown_pct = 0.0

        # Sharpe ratio (simplified)
        pnls = [t.pnl for t in closed if t.pnl is not None]
        if len(pnls) > 1 and pd.Series(pnls).std() > 0:
            sharpe_ratio = float(pd.Series(pnls).mean() / pd.Series(pnls).std() * (252 ** 0.5))
        else:
            sharpe_ratio = 0.0

        # Profit factor
        gross_profit = sum(t.pnl for t in winning if t.pnl)
        gross_loss = abs(sum(t.pnl for t in losing if t.pnl))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Average risk:reward
        rrs = [t.risk_reward for t in closed if t.risk_reward is not None]
        avg_rr = sum(rrs) / len(rrs) if rrs else 0.0

        # Average confidence
        confs = [t.confidence for t in closed]
        avg_conf = sum(confs) / len(confs) if confs else 0.0

        # Trades per day
        days = (pd.to_datetime(end_time) - pd.to_datetime(start_time)).days
        trades_per_day = total_trades / max(days, 1)

        return ValidationSummary(
            total_trades=total_trades,
            winning_trades=len(winning),
            losing_trades=len(losing),
            win_rate=win_rate,
            total_pnl=total_pnl,
            total_pct=total_pct,
            expectancy=expectancy,
            max_drawdown=max_drawdown,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe_ratio,
            profit_factor=profit_factor,
            avg_risk_reward=avg_rr,
            avg_confidence=avg_conf,
            trades_per_day=trades_per_day,
            start_date=str(start_time),
            end_date=str(end_time),
            initial_balance=self.initial_balance,
            final_balance=self.balance,
        )

    def print_summary(self, summary: ValidationSummary) -> None:
        """Print validation summary in a readable format."""
        print("\n" + "=" * 60)
        print("PAPER TRADING VALIDATION RESULTS")
        print("=" * 60)
        print(f"Period:           {summary.start_date} to {summary.end_date}")
        print(f"Initial Balance:  ${summary.initial_balance:,.2f}")
        print(f"Final Balance:    ${summary.final_balance:,.2f}")
        print(f"Total P&L:        ${summary.total_pnl:,.2f} ({summary.total_pct:.2f}%)")
        print(f"Total Trades:     {summary.total_trades}")
        print(f"Winning Trades:   {summary.winning_trades}")
        print(f"Losing Trades:    {summary.losing_trades}")
        print(f"Win Rate:         {summary.win_rate:.2%}")
        print(f"Expectancy:       ${summary.expectancy:.2f} per trade")
        print(f"Max Drawdown:     {summary.max_drawdown_pct:.2f}%")
        print(f"Sharpe Ratio:     {summary.sharpe_ratio:.2f}")
        print(f"Profit Factor:    {summary.profit_factor:.2f}")
        print(f"Avg Risk:Reward:  {summary.avg_risk_reward:.2f}")
        print(f"Avg Confidence:   {summary.avg_confidence:.2%}")
        print(f"Trades/Day:       {summary.trades_per_day:.1f}")
        print("=" * 60 + "\n")

    def save_results(self, summary: ValidationSummary, path: Optional[str] = None) -> str:
        """Save validation results to JSON."""
        path = path or self.log_file
        os.makedirs(os.path.dirname(path), exist_ok=True)

        data = {
            "summary": asdict(summary),
            "trades": [asdict(t) for t in self.trades],
            "equity_curve": self.equity_curve,
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)

        return path


def run_paper_validation(
    model_path: str,
    data_path: str,
    instrument: str = "EUR/USD",
    timeframe: str = "H1",
    initial_balance: float = 10000.0,
) -> ValidationSummary:
    """Convenience function to run paper trading validation.

    Args:
        model_path: Path to saved production model (.pkl)
        data_path: Path to parquet file with features
        instrument: Instrument being traded
        timeframe: Timeframe of data
        initial_balance: Starting account balance

    Returns:
        ValidationSummary
    """
    model = ProductionForexModel.load(model_path)
    df = pd.read_parquet(data_path)

    feature_columns = model.feature_columns
    if feature_columns is None:
        raise ValueError("Model has no feature columns — may not be trained properly")

    engine = PaperValidationEngine(
        model=model,
        initial_balance=initial_balance,
    )

    summary = engine.run_validation(df, feature_columns, instrument=instrument)
    engine.print_summary(summary)
    engine.save_results(summary)

    return summary


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python3 -m src.paper_validation <model_path> <data_path> [instrument]")
        print("Example: python3 -m src.paper_validation ./models/production/production_forex_model.pkl ./data/processed/EUR_USD_H1_features.parquet EUR/USD")
        sys.exit(1)

    model_path = sys.argv[1]
    data_path = sys.argv[2]
    instrument = sys.argv[3] if len(sys.argv) > 3 else "EUR/USD"

    run_paper_validation(model_path, data_path, instrument=instrument)