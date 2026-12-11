"""Run paper trading validation on new model (CI step)."""

import json
import os
from src.paper_validation import run_paper_validation


def main():
    instrument = os.getenv("INSTRUMENT", "EUR/USD")
    timeframe = os.getenv("TIMEFRAME", "H1")

    summary = run_paper_validation(
        model_path="./models/production/production_forex_model.pkl",
        data_path="./data/processed/EUR_USD_H1_features.parquet",
        instrument=instrument,
        timeframe=timeframe,
        initial_balance=10000.0,
    )

    print(f"Validation win rate: {summary.win_rate:.2%}")
    print(f"Validation total P&L: ${summary.total_pnl:.2f}")
    print(f"Validation max drawdown: {summary.max_drawdown_pct:.2f}%")

    # Save validation summary for Telegram step
    os.makedirs("./logs", exist_ok=True)
    with open("./logs/validation_summary.json", "w") as f:
        json.dump(
            {
                "win_rate": summary.win_rate,
                "total_pnl": summary.total_pnl,
                "total_pct": summary.total_pct,
                "total_trades": summary.total_trades,
                "max_drawdown_pct": summary.max_drawdown_pct,
                "sharpe_ratio": summary.sharpe_ratio,
                "profit_factor": summary.profit_factor,
                "expectancy": summary.expectancy,
            },
            f,
        )


if __name__ == "__main__":
    main()