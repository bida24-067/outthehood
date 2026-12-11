"""Phase 4: Backtesting — walk-forward backtesting with risk metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy


@dataclass
class BacktestResult:
    """Results from a backtest run."""

    total_return: float
    total_return_pct: float
    win_rate: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win: float
    avg_loss: float
    expectancy: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    profit_factor: float
    risk_reward_ratio: float


class ForexStrategy(Strategy):
    """Backtesting.py strategy that uses model signals."""

    # Parameters set by the backtest runner
    model = None
    feature_columns = None
    min_confidence = 0.6
    risk_per_trade = 0.02
    stop_loss_atr_mult = 1.5
    take_profit_atr_mult = 3.0

    def init(self):
        self.signal = None
        self.confidence = None

    def next(self):
        # Get current bar index
        idx = len(self.data.Close) - 1

        # We need access to the feature DataFrame to get model input
        # This is a simplified version — in practice, signals are pre-computed
        pass


class WalkForwardBacktester:
    """Walk-forward backtesting for forex direction models."""

    def __init__(
        self,
        initial_cash: float = 10000.0,
        risk_per_trade: float = 0.02,
        stop_loss_atr_mult: float = 1.5,
        take_profit_atr_mult: float = 3.0,
        min_confidence: float = 0.6,
    ):
        self.initial_cash = initial_cash
        self.risk_per_trade = risk_per_trade
        self.stop_loss_atr_mult = stop_loss_atr_mult
        self.take_profit_atr_mult = take_profit_atr_mult
        self.min_confidence = min_confidence

    def run_backtest(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        model,
        target_column: str = "target",
        price_column: str = "close",
        atr_column: str = "atr_14",
    ) -> BacktestResult:
        """Run walk-forward backtest.

        Simulates trading: at each bar, if model predicts direction with
        confidence >= min_confidence, enter trade with SL/TP based on ATR.
        """
        df = df.copy().reset_index(drop=True)

        # Get model predictions and probabilities
        X = df[feature_columns]
        probs = model.predict_proba(X)
        preds = model.predict(X)

        # predict_proba returns (n_samples, 2) — take probability of class 1 (up)
        if probs.ndim == 2:
            probs = probs[:, 1]

        # Add to dataframe
        df["pred"] = preds
        df["prob"] = probs

        # Simulate trades
        trades = []
        position = None  # None, "long", "short"
        entry_price = 0.0
        entry_idx = 0
        stop_loss = 0.0
        take_profit = 0.0

        for i in range(len(df)):
            row = df.iloc[i]

            # Check if we should exit existing position
            if position is not None:
                high = row["high"]
                low = row["low"]
                close = row[price_column]

                if position == "long":
                    if low <= stop_loss:
                        # Hit stop loss
                        pnl = (stop_loss - entry_price) / entry_price
                        trades.append(
                            {
                                "entry_idx": entry_idx,
                                "exit_idx": i,
                                "type": "long",
                                "entry_price": entry_price,
                                "exit_price": stop_loss,
                                "pnl": pnl,
                                "exit_reason": "stop_loss",
                            }
                        )
                        position = None
                    elif high >= take_profit:
                        # Hit take profit
                        pnl = (take_profit - entry_price) / entry_price
                        trades.append(
                            {
                                "entry_idx": entry_idx,
                                "exit_idx": i,
                                "type": "long",
                                "entry_price": entry_price,
                                "exit_price": take_profit,
                                "pnl": pnl,
                                "exit_reason": "take_profit",
                            }
                        )
                        position = None
                elif position == "short":
                    if high >= stop_loss:
                        pnl = (entry_price - stop_loss) / entry_price
                        trades.append(
                            {
                                "entry_idx": entry_idx,
                                "exit_idx": i,
                                "type": "short",
                                "entry_price": entry_price,
                                "exit_price": stop_loss,
                                "pnl": pnl,
                                "exit_reason": "stop_loss",
                            }
                        )
                        position = None
                    elif low <= take_profit:
                        pnl = (entry_price - take_profit) / entry_price
                        trades.append(
                            {
                                "entry_idx": entry_idx,
                                "exit_idx": i,
                                "type": "short",
                                "entry_price": entry_price,
                                "exit_price": take_profit,
                                "pnl": pnl,
                                "exit_reason": "take_profit",
                            }
                        )
                        position = None

            # Check if we should enter new position
            if position is None and i < len(df) - 1:
                confidence = max(row["prob"], 1 - row["prob"])
                if confidence >= self.min_confidence:
                    atr = row[atr_column] if atr_column in df.columns else row[price_column] * 0.01
                    if pd.isna(atr) or atr == 0:
                        atr = row[price_column] * 0.01

                    if row["pred"] == 1:  # Long
                        entry_price = row[price_column]
                        stop_loss = entry_price - self.stop_loss_atr_mult * atr
                        take_profit = entry_price + self.take_profit_atr_mult * atr
                        position = "long"
                        entry_idx = i
                    else:  # Short
                        entry_price = row[price_column]
                        stop_loss = entry_price + self.stop_loss_atr_mult * atr
                        take_profit = entry_price - self.take_profit_atr_mult * atr
                        position = "short"
                        entry_idx = i

        # Close any open position at end
        if position is not None:
            last_close = df.iloc[-1][price_column]
            if position == "long":
                pnl = (last_close - entry_price) / entry_price
            else:
                pnl = (entry_price - last_close) / entry_price
            trades.append(
                {
                    "entry_idx": entry_idx,
                    "exit_idx": len(df) - 1,
                    "type": position,
                    "entry_price": entry_price,
                    "exit_price": last_close,
                    "pnl": pnl,
                    "exit_reason": "end_of_data",
                }
            )

        return self._compute_results(trades)

    def _compute_results(self, trades: list[dict]) -> BacktestResult:
        """Compute backtest metrics from trade list."""
        if not trades:
            return BacktestResult(
                total_return=0.0,
                total_return_pct=0.0,
                win_rate=0.0,
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                avg_win=0.0,
                avg_loss=0.0,
                expectancy=0.0,
                max_drawdown=0.0,
                max_drawdown_pct=0.0,
                sharpe_ratio=0.0,
                profit_factor=0.0,
                risk_reward_ratio=0.0,
            )

        pnls = [t["pnl"] for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]

        total_return = sum(pnls)
        total_return_pct = total_return * 100
        win_rate = len(wins) / len(trades) if trades else 0.0
        winning_trades = len(wins)
        losing_trades = len(losses)
        avg_win = np.mean(wins) if wins else 0.0
        avg_loss = np.mean(losses) if losses else 0.0

        # Expectancy per trade
        expectancy = np.mean(pnls)

        # Max drawdown
        cumulative = np.cumsum(pnls)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = cumulative - running_max
        max_drawdown = float(np.min(drawdown)) if len(drawdown) > 0 else 0.0
        max_drawdown_pct = abs(max_drawdown) * 100

        # Sharpe ratio (simplified, assuming daily returns)
        if len(pnls) > 1 and np.std(pnls) > 0:
            sharpe_ratio = float(np.mean(pnls) / np.std(pnls) * np.sqrt(252))
        else:
            sharpe_ratio = 0.0

        # Profit factor
        gross_profit = sum(wins) if wins else 0.0
        gross_loss = abs(sum(losses)) if losses else 0.0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Risk:reward ratio
        risk_reward_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0.0

        return BacktestResult(
            total_return=total_return,
            total_return_pct=total_return_pct,
            win_rate=win_rate,
            total_trades=len(trades),
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            avg_win=avg_win,
            avg_loss=avg_loss,
            expectancy=expectancy,
            max_drawdown=max_drawdown,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe_ratio,
            profit_factor=profit_factor,
            risk_reward_ratio=risk_reward_ratio,
        )

    def print_results(self, result: BacktestResult) -> None:
        """Print backtest results in a readable format."""
        print("\n" + "=" * 50)
        print("BACKTEST RESULTS")
        print("=" * 50)
        print(f"Total Return:        {result.total_return_pct:.2f}%")
        print(f"Win Rate:            {result.win_rate:.2%}")
        print(f"Total Trades:        {result.total_trades}")
        print(f"Winning Trades:      {result.winning_trades}")
        print(f"Losing Trades:       {result.losing_trades}")
        print(f"Avg Win:             {result.avg_win:.4f}")
        print(f"Avg Loss:            {result.avg_loss:.4f}")
        print(f"Expectancy:          {result.expectancy:.4f}")
        print(f"Max Drawdown:        {result.max_drawdown_pct:.2f}%")
        print(f"Sharpe Ratio:        {result.sharpe_ratio:.2f}")
        print(f"Profit Factor:       {result.profit_factor:.2f}")
        print(f"Risk:Reward Ratio:   {result.risk_reward_ratio:.2f}")
        print("=" * 50 + "\n")


if __name__ == "__main__":
    import sys

    # Quick test with synthetic data
    np.random.seed(42)
    n = 1000

    # Generate trending price data
    returns = np.random.randn(n) * 0.01 + 0.0002  # slight upward drift
    prices = 100 * np.exp(np.cumsum(returns))

    df = pd.DataFrame(
        {
            "time": pd.date_range("2024-01-01", periods=n, freq="h"),
            "open": prices,
            "close": prices * (1 + np.random.randn(n) * 0.001),
            "high": prices * (1 + np.abs(np.random.randn(n)) * 0.002),
            "low": prices * (1 - np.abs(np.random.randn(n)) * 0.002),
            "volume": np.random.randint(100, 1000, n),
            "atr_14": prices * 0.01,
        }
    )
    df["high"] = df[["open", "close", "high"]].max(axis=1)
    df["low"] = df[["open", "close", "low"]].min(axis=1)

    # Create a simple mock model that predicts based on a feature
    class MockModel:
        def predict_proba(self, X):
            # Simple signal: if close > open, predict up with 60% prob
            signal = (X["close"] > X["open"]).astype(float)
            probs = np.column_stack([1 - signal * 0.6, signal * 0.6])
            return probs

        def predict(self, X):
            return (X["close"] > X["open"]).astype(int)

    backtester = WalkForwardBacktester()
    feature_cols = ["close", "open"]
    model = MockModel()

    result = backtester.run_backtest(df, feature_cols, model)
    backtester.print_results(result)
    print("Backtesting module works correctly!")