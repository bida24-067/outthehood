"""Train production forex model (CI step)."""

import os
import pandas as pd
from src.production_model import train_production_model


def main():
    instrument = os.getenv("INSTRUMENT", "EUR/USD")
    timeframe = os.getenv("TIMEFRAME", "H1")
    model_type = os.getenv("MODEL_TYPE", "lightgbm")

    df = pd.read_parquet("./data/processed/EUR_USD_H1_features.parquet")
    feature_cols = [
        c
        for c in df.columns
        if c not in ["time", "open", "high", "low", "close", "volume", "target", "future_close"]
    ]

    model = train_production_model(
        df,
        feature_columns=feature_cols,
        instrument=instrument,
        timeframe=timeframe,
        model_type=model_type,
    )

    print("Model training complete")
    print(f"Metrics: {model.metrics}")
    print(f"Threshold: {model.threshold}")


if __name__ == "__main__":
    main()