"""TDD tests for backtesting module."""

import numpy as np
import pandas as pd
import pytest

from src.backtesting import WalkForwardBacktester, BacktestResult


class TestBacktestResult:
    """Test the BacktestResult dataclass."""

    def test_default_values(self):
        """Test default backtest result values."""
        result = BacktestResult(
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
        assert result.total_trades == 0
        assert result.win_rate == 0.0


class TestWalkForwardBacktester:
    """Test the WalkForwardBacktester class."""

    def test_initialization(self):
        """Test backtester initialization."""
        bt = WalkForwardBacktester()
        assert bt.initial_cash == 10000.0
        assert bt.risk_per_trade == 0.02
        assert bt.stop_loss_atr_mult == 1.5
        assert bt.take_profit_atr_mult == 3.0
        assert bt.min_confidence == 0.6

    def test_custom_initialization(self):
        """Test backtester with custom parameters."""
        bt = WalkForwardBacktester(
            initial_cash=50000.0,
            risk_per_trade=0.01,
            stop_loss_atr_mult=2.0,
            take_profit_atr_mult=4.0,
            min_confidence=0.7,
        )
        assert bt.initial_cash == 50000.0
        assert bt.risk_per_trade == 0.01
        assert bt.stop_loss_atr_mult == 2.0
        assert bt.take_profit_atr_mult == 4.0
        assert bt.min_confidence == 0.7

    def test_run_backtest_profitable(self):
        """Test backtest with profitable mock model."""
        np.random.seed(42)
        n = 500

        # Generate trending price data
        returns = np.random.randn(n) * 0.01 + 0.0005  # slight upward drift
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

        # Mock model that predicts up when close > open
        class MockModel:
            def predict_proba(self, X):
                signal = (X["close"] > X["open"]).astype(float)
                probs = np.column_stack([1 - signal * 0.6, signal * 0.6])
                return probs

            def predict(self, X):
                return (X["close"] > X["open"]).astype(int)

        backtester = WalkForwardBacktester()
        result = backtester.run_backtest(
            df,
            feature_columns=["close", "open"],
            model=MockModel(),
        )

        assert isinstance(result, BacktestResult)
        assert result.total_trades >= 0
        assert 0 <= result.win_rate <= 1
        assert result.risk_reward_ratio >= 0
        assert result.max_drawdown_pct >= 0

    def test_run_backtest_no_trades(self):
        """Test backtest when no trades are generated."""
        np.random.seed(42)
        n = 100
        prices = 100 + np.cumsum(np.random.randn(n) * 0.01)

        df = pd.DataFrame(
            {
                "time": pd.date_range("2024-01-01", periods=n, freq="h"),
                "open": prices,
                "close": prices,
                "high": prices,
                "low": prices,
                "volume": np.random.randint(100, 1000, n),
                "atr_14": prices * 0.01,
            }
        )

        # Mock model that never generates signals (low confidence)
        class MockModel:
            def predict_proba(self, X):
                # Return 1D array of probabilities for class 1
                return np.full(len(X), 0.5)  # 50% - below confidence threshold

            def predict(self, X):
                return np.zeros(len(X), dtype=int)

        backtester = WalkForwardBacktester(min_confidence=0.9)
        result = backtester.run_backtest(
            df,
            feature_columns=["close", "open"],
            model=MockModel(),
        )

        assert result.total_trades == 0
        assert result.win_rate == 0.0
        assert result.total_return == 0.0

    def test_compute_results_empty(self):
        """Test result computation with no trades."""
        bt = WalkForwardBacktester()
        result = bt._compute_results([])

        assert result.total_trades == 0
        assert result.win_rate == 0.0
        assert result.total_return == 0.0
        assert result.expectancy == 0.0
        assert result.max_drawdown == 0.0
        assert result.sharpe_ratio == 0.0
        assert result.profit_factor == 0.0

    def test_print_results(self, capsys):
        """Test that print_results doesn't crash."""
        bt = WalkForwardBacktester()
        result = BacktestResult(
            total_return=100.0,
            total_return_pct=10.0,
            win_rate=0.6,
            total_trades=10,
            winning_trades=6,
            losing_trades=4,
            avg_win=0.02,
            avg_loss=-0.01,
            expectancy=0.008,
            max_drawdown=0.05,
            max_drawdown_pct=5.0,
            sharpe_ratio=1.5,
            profit_factor=2.0,
            risk_reward_ratio=2.0,
        )
        bt.print_results(result)
        captured = capsys.readouterr()
        assert "BACKTEST RESULTS" in captured.out