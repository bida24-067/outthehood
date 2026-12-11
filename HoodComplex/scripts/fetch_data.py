"""Fetch latest forex data from Twelve Data API (CI step)."""

import os
from src.twelvedata_pipeline import fetch_and_save_all_twelvedata


def main():
    api_key = os.getenv("TWELVEDATA_API_KEY", "")
    if not api_key:
        raise ValueError("TWELVEDATA_API_KEY environment variable is required")
    os.environ["TWELVEDATA_API_KEY"] = api_key

    results = fetch_and_save_all_twelvedata(
        instruments=["EUR/USD", "USD/JPY", "GBP/USD"],
        granularities=["H1", "H4", "D"],
        days_back=365,
    )
    print(f"Fetched {len(results)} datasets")
    for k, v in results.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()