"""Run drift monitoring check on new model (CI step)."""

import json
import os
import pandas as pd
from src.production_model import ProductionForexModel
from src.drift_monitoring import run_drift_check


def main():
    instrument = os.getenv("INSTRUMENT", "EUR/USD")
    timeframe = os.getenv("TIMEFRAME", "H1")
    reference_accuracy = float(os.getenv("REFERENCE_ACCURACY", "0.589"))
    reference_brier = float(os.getenv("REFERENCE_BRIER", "0.238"))

    model = ProductionForexModel.load("./models/production/production_forex_model.pkl")
    df = pd.read_parquet("./data/processed/EUR_USD_H1_features.parquet")

    report = run_drift_check(
        model=model,
        current_data=df,
        feature_columns=model.feature_columns or [],
        instrument=instrument,
        timeframe=timeframe,
        reference_accuracy=reference_accuracy,
        reference_brier=reference_brier,
        report_path="./monitoring/drift_report.json",
    )

    print(f"Retraining recommended: {report.retraining_recommended}")
    print(f"Overall drift score: {report.overall_drift_score:.3f}")
    print(f"Active alerts: {report.details['active_alerts']}")

    # Save drift summary for Telegram step
    os.makedirs("./monitoring", exist_ok=True)
    with open("./monitoring/drift_summary.json", "w") as f:
        json.dump(
            {
                "retraining_recommended": report.retraining_recommended,
                "overall_drift_score": report.overall_drift_score,
                "active_alerts": report.details["active_alerts"],
            },
            f,
        )


if __name__ == "__main__":
    main()