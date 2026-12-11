"""Send Telegram notification after CI retraining (CI step)."""

import json
import os
from src.telegram_alerts import TelegramAlerter


def main():
    instrument = os.getenv("INSTRUMENT", "EUR/USD")
    timeframe = os.getenv("TIMEFRAME", "H1")

    alerter = TelegramAlerter()

    # Read drift summary
    drift_alerts = 0
    retraining_recommended = False
    drift_score = 0.0
    if os.path.exists("./monitoring/drift_summary.json"):
        with open("./monitoring/drift_summary.json") as f:
            ds = json.load(f)
        drift_alerts = ds.get("active_alerts", 0)
        retraining_recommended = ds.get("retraining_recommended", False)
        drift_score = ds.get("overall_drift_score", 0.0)

    # Read validation summary
    win_rate = 0.0
    total_pnl = 0.0
    total_trades = 0
    max_drawdown_pct = 0.0
    if os.path.exists("./logs/validation_summary.json"):
        with open("./logs/validation_summary.json") as f:
            vs = json.load(f)
        win_rate = vs.get("win_rate", 0.0)
        total_pnl = vs.get("total_pnl", 0.0)
        total_trades = vs.get("total_trades", 0)
        max_drawdown_pct = vs.get("max_drawdown_pct", 0.0)

    message = (
        f"🔄 <b>Model Retraining Complete</b>\n"
        f"<b>Instrument:</b> {instrument} ({timeframe})\n"
        f"<b>Retraining Recommended:</b> {retraining_recommended}\n"
        f"<b>Drift Score:</b> {drift_score:.3f}\n"
        f"<b>Drift Alerts:</b> {drift_alerts}\n"
        f"<b>Validation Win Rate:</b> {win_rate:.2%}\n"
        f"<b>Validation P&L:</b> ${total_pnl:.2f}\n"
        f"<b>Validation Max DD:</b> {max_drawdown_pct:.2f}%\n"
        f"<b>Model saved:</b> models/production/production_forex_model.pkl"
    )

    if alerter.enabled:
        alerter._send(message)
        print("Telegram notification sent")
    else:
        print("Telegram not configured — skipping notification")


if __name__ == "__main__":
    main()