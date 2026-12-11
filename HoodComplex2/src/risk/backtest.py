"""Transaction-cost-aware backtesting for HoodComplex2.

Simulates trades based on model signals with:
- ATR-based stop losses and R-multiple take profits
- Position sizing (fixed fractional)
- Spread and commission costs
- Performance metrics: expectancy, Sharpe, MDD, profit factor, win rate
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""

    # Position sizing
    risk_per_trade: float = 0.01  # 1% of equity per trade
    initial_equity: float = 10000.0

    # Risk management
    atr_multiplier_sl: float = 1.5  # Stop loss = 1.5 * ATR
    rr_ratio: float = 2.0  # Take profit = 2 * risk (R-multiple)

    # Transaction costs (in price units, e.g., points for US30)
    spread_points: float = 2.0  # Spread in index points
    commission_per_trade: float = 0.0  # Fixed commission per trade

    # Signal threshold for entering trades
    min_probability: float = 0.55  # Only trade if model confidence >= this

    # Max concurrent positions
    max_concurrent_positions: int = 1


@dataclass
class Trade:
    """A single simulated trade."""

    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp]
    direction: int  # 1 = buy, -1 = sell
    entry_price: float
    exit_price: Optional[float]
    stop_loss: Optional[float]
    take_profit: Optional[float]
    size: float  # position size (units)
    pnl: float = 0.0
    pnl_r: float = 0.0  # PnL in R units
    fees: float = 0.0
    exit_reason: str = ""  # "tp", "sl", "time", "signal"


@dataclass
class BacktestResult:
    """Results of a backtest run."""

    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    equity_times: list[pd.Timestamp] = field(default_factory=list)

    # Performance metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    total_pnl: float = 0.0
    total_pnl_r: float = 0.0
    expectancy: float = 0.0
    expectancy_r: float = 0.0
    profit_factor: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    avg_trade_pnl: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    max_consecutive_losses: int = 0


class Backtester:
    """Runs transaction-cost-aware backtests on model signals."""

    def __init__(self, config: Optional[BacktestConfig] = None) -> None:
        self.config = config or BacktestConfig()

    def run(
        self,
        df: pd.DataFrame,
        signals: np.ndarray,
        probabilities: np.ndarray,
        atr_column: str = "atr_14",
        close_column: str = "close",
        time_column: str = "timestamp",
    ) -> BacktestResult:
        """Run a backtest on the given data with model signals.

        Args:
            df: DataFrame with price data and features (must include ATR).
            signals: Array of trading signals (1=buy, -1=sell, 0=hold).
            probabilities: Array of model probabilities P(direction=1).
            atr_column: Column name for ATR values.
            close_column: Column name for close prices.
            time_column: Column name for timestamps.

        Returns:
            BacktestResult with trades and performance metrics.
        """
        cfg = self.config
        df = df.reset_index(drop=True)

        close = df[close_column].values
        atr = df[atr_column].values
        times = df[time_column].values

        n = len(df)
        equity = cfg.initial_equity
        equity_curve = [equity]
        equity_times = [pd.Timestamp(times[0]) if n > 0 else pd.Timestamp.now()]

        trades: list[Trade] = []
        open_trade: Optional[Trade] = None

        for i in range(n):
            price = close[i]
            atr_val = atr[i] if i < len(atr) else 0.0
            signal = signals[i] if i < len(signals) else 0
            prob = probabilities[i] if i < len(probabilities) else 0.5
            t = pd.Timestamp(times[i]) if i < len(times) else pd.Timestamp.now()

            # --- Manage open trade ---
            if open_trade is not None:
                exit_price = None
                exit_reason = ""

                if open_trade.direction == 1:  # Long
                    if price <= open_trade.stop_loss:
                        exit_price = open_trade.stop_loss
                        exit_reason = "sl"
                    elif price >= open_trade.take_profit:
                        exit_price = open_trade.take_profit
                        exit_reason = "tp"
                    elif signal == -1 and prob >= cfg.min_probability:
                        exit_price = price
                        exit_reason = "signal"
                else:  # Short
                    if price >= open_trade.stop_loss:
                        exit_price = open_trade.stop_loss
                        exit_reason = "sl"
                    elif price <= open_trade.take_profit:
                        exit_price = open_trade.take_profit
                        exit_reason = "tp"
                    elif signal == 1 and prob >= cfg.min_probability:
                        exit_price = price
                        exit_reason = "signal"

                if exit_price is not None:
                    # Calculate PnL
                    if open_trade.direction == 1:
                        gross_pnl = (exit_price - open_trade.entry_price) * open_trade.size
                    else:
                        gross_pnl = (open_trade.entry_price - exit_price) * open_trade.size

                    # Transaction costs: spread + commission
                    spread_cost = cfg.spread_points * open_trade.size
                    total_fees = spread_cost + cfg.commission_per_trade
                    pnl = gross_pnl - total_fees

                    # PnL in R units (risk = entry - stop for long, stop - entry for short)
                    if open_trade.direction == 1:
                        risk_per_unit = open_trade.entry_price - open_trade.stop_loss
                    else:
                        risk_per_unit = open_trade.stop_loss - open_trade.entry_price
                    pnl_r = pnl / (risk_per_unit * open_trade.size) if risk_per_unit > 0 else 0.0

                    open_trade.exit_price = exit_price
                    open_trade.exit_time = t
                    open_trade.pnl = pnl
                    open_trade.pnl_r = pnl_r
                    open_trade.fees = total_fees
                    open_trade.exit_reason = exit_reason
                    trades.append(open_trade)

                    equity += pnl
                    equity_curve.append(equity)
                    equity_times.append(t)
                    open_trade = None

            # --- Open new trade ---
            if open_trade is None and signal != 0 and prob >= cfg.min_probability:
                if cfg.max_concurrent_positions == 1 and any(
                    t.exit_time is None for t in trades
                ):
                    continue

                entry_price = price
                risk_per_unit = cfg.atr_multiplier_sl * atr_val if atr_val > 0 else price * 0.01

                # Position size: risk_per_trade * equity / (risk_per_unit * ... )
                # We size so that if stop is hit, we lose risk_per_trade * equity
                risk_amount = cfg.risk_per_trade * equity
                size = risk_amount / risk_per_unit if risk_per_unit > 0 else 0.0

                if signal == 1:  # Buy
                    stop_loss = entry_price - risk_per_unit
                    take_profit = entry_price + risk_per_unit * cfg.rr_ratio
                else:  # Sell
                    stop_loss = entry_price + risk_per_unit
                    take_profit = entry_price - risk_per_unit * cfg.rr_ratio

                open_trade = Trade(
                    entry_time=t,
                    exit_time=None,
                    direction=signal,
                    entry_price=entry_price,
                    exit_price=None,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    size=size,
                )

        # Close any remaining open trade at the last price
        if open_trade is not None:
            exit_price = close[-1]
            t = pd.Timestamp(times[-1]) if n > 0 else pd.Timestamp.now()
            if open_trade.direction == 1:
                gross_pnl = (exit_price - open_trade.entry_price) * open_trade.size
            else:
                gross_pnl = (open_trade.entry_price - exit_price) * open_trade.size
            spread_cost = cfg.spread_points * open_trade.size
            total_fees = spread_cost + cfg.commission_per_trade
            pnl = gross_pnl - total_fees
            risk_per_unit = (
                open_trade.entry_price - open_trade.stop_loss
                if open_trade.direction == 1
                else open_trade.stop_loss - open_trade.entry_price
            )
            pnl_r = pnl / (risk_per_unit * open_trade.size) if risk_per_unit > 0 else 0.0
            open_trade.exit_price = exit_price
            open_trade.exit_time = t
            open_trade.pnl = pnl
            open_trade.pnl_r = pnl_r
            open_trade.fees = total_fees
            open_trade.exit_reason = "time"
            trades.append(open_trade)
            equity += pnl
            equity_curve.append(equity)
            equity_times.append(t)

        return self._compute_metrics(trades, equity_curve, equity_times, cfg.initial_equity)

    def _compute_metrics(
        self,
        trades: list[Trade],
        equity_curve: list[float],
        equity_times: list[pd.Timestamp],
        initial_equity: float,
    ) -> BacktestResult:
        result = BacktestResult()
        result.trades = trades
        result.equity_curve = equity_curve
        result.equity_times = equity_times

        result.total_trades = len(trades)
        if result.total_trades == 0:
            logger.warning("No trades executed in backtest")
            return result

        pnls = [t.pnl for t in trades]
        pnls_r = [t.pnl_r for t in trades]

        result.winning_trades = sum(1 for p in pnls if p > 0)
        result.losing_trades = sum(1 for p in pnls if p < 0)
        result.win_rate = result.winning_trades / result.total_trades

        result.total_pnl = sum(pnls)
        result.total_pnl_r = sum(pnls_r)
        result.expectancy = result.total_pnl / result.total_trades
        result.expectancy_r = result.total_pnl_r / result.total_trades

        result.gross_profit = sum(p for p in pnls if p > 0)
        result.gross_loss = abs(sum(p for p in pnls if p < 0))
        result.profit_factor = (
            result.gross_profit / result.gross_loss if result.gross_loss > 0 else float("inf")
        )

        # Drawdown
        equity_arr = np.array(equity_curve)
        running_max = np.maximum.accumulate(equity_arr)
        drawdown = (running_max - equity_arr) / running_max
        result.max_drawdown = float(np.max(drawdown) * initial_equity) if len(drawdown) > 0 else 0.0
        result.max_drawdown_pct = float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

        # Sharpe ratio (using trade-level returns)
        if len(pnls) > 1:
            returns = np.array(pnls) / initial_equity
            avg_return = np.mean(returns)
            std_return = np.std(returns)
            result.sharpe_ratio = (
                avg_return / std_return * np.sqrt(252) if std_return > 0 else 0.0
            )
            downside = returns[returns < 0]
            if len(downside) > 0:
                downside_std = np.std(downside)
                result.sortino_ratio = (
                    avg_return / downside_std * np.sqrt(252) if downside_std > 0 else 0.0
                )

        result.avg_trade_pnl = float(np.mean(pnls))
        result.avg_win = (
            float(np.mean([p for p in pnls if p > 0])) if result.winning_trades > 0 else 0.0
        )
        result.avg_loss = (
            float(np.mean([p for p in pnls if p < 0])) if result.losing_trades > 0 else 0.0
        )

        # Max consecutive losses
        consecutive = 0
        max_consecutive = 0
        for p in pnls:
            if p < 0:
                consecutive += 1
                max_consecutive = max(max_consecutive, consecutive)
            else:
                consecutive = 0
        result.max_consecutive_losses = max_consecutive

        return result

    def summary(self, result: BacktestResult) -> str:
        """Return a human-readable summary of backtest results."""
        lines = [
            "=== Backtest Summary ===",
            f"Total trades: {result.total_trades}",
            f"Winning trades: {result.winning_trades}",
            f"Losing trades: {result.losing_trades}",
            f"Win rate: {result.win_rate:.2%}",
            f"Total PnL: {result.total_pnl:.2f}",
            f"Total PnL (R): {result.total_pnl_r:.2f}",
            f"Expectancy per trade: {result.expectancy:.2f}",
            f"Expectancy per trade (R): {result.expectancy_r:.4f}",
            f"Profit factor: {result.profit_factor:.2f}",
            f"Gross profit: {result.gross_profit:.2f}",
            f"Gross loss: {result.gross_loss:.2f}",
            f"Max drawdown: {result.max_drawdown:.2f} ({result.max_drawdown_pct:.2%})",
            f"Sharpe ratio: {result.sharpe_ratio:.2f}",
            f"Sortino ratio: {result.sortino_ratio:.2f}",
            f"Avg trade PnL: {result.avg_trade_pnl:.2f}",
            f"Avg win: {result.avg_win:.2f}",
            f"Avg loss: {result.avg_loss:.2f}",
            f"Max consecutive losses: {result.max_consecutive_losses}",
        ]
        return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Smoke test with synthetic data
    n = 500
    rng = np.random.RandomState(42)
    close = 49000 + np.cumsum(rng.randn(n) * 10)
    atr = np.abs(rng.randn(n) * 15) + 5
    times = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")
    df = pd.DataFrame({"timestamp": times, "close": close, "atr_14": atr})

    # Simple alternating signals for smoke test
    signals = np.tile([1, 0, -1, 0], n // 4 + 1)[:n]
    probabilities = np.full(n, 0.6)

    bt = Backtester()
    result = bt.run(df, signals, probabilities)
    print(bt.summary(result))
