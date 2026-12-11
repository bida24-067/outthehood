"""Phase 1: Data Pipeline — OANDA v20 API connection for historical + real-time forex data."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()


class OandaDataPipeline:
    """Fetch historical and real-time forex data from OANDA v20 API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        account_id: Optional[str] = None,
        environment: str = "practice",
    ):
        self.api_key = api_key or os.getenv("OANDA_API_KEY", "")
        self.account_id = account_id or os.getenv("OANDA_ACCOUNT_ID", "")
        self.environment = environment
        self.base_url = self._get_base_url(environment)
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        )

    @staticmethod
    def _get_base_url(environment: str) -> str:
        if environment == "live":
            return "https://api-fxtrade.oanda.com"
        return "https://api-fxpractice.oanda.com"

    def get_candles(
        self,
        instrument: str,
        granularity: str = "H1",
        count: int = 5000,
        from_time: Optional[datetime] = None,
        to_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch historical candlestick data from OANDA.

        Args:
            instrument: OANDA instrument name (e.g., "EUR_USD")
            granularity: Candle granularity (S5, S10, S15, S30, M1, M5, M15, M30, H1, H2, H3, H4, H6, H8, D, W, M)
            count: Number of candles (max 5000)
            from_time: Start datetime (UTC)
            to_time: End datetime (UTC)

        Returns:
            DataFrame with columns: time, open, high, low, close, volume, complete
        """
        url = f"{self.base_url}/v3/instruments/{instrument}/candles"
        params: dict = {"granularity": granularity, "count": min(count, 5000)}

        if from_time:
            params["from"] = from_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        if to_time:
            params["to"] = to_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        resp = self.session.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

        candles = []
        for c in data["candles"]:
            if not c["complete"]:
                continue
            candles.append(
                {
                    "time": pd.to_datetime(c["time"]),
                    "open": float(c["mid"]["o"]),
                    "high": float(c["mid"]["h"]),
                    "low": float(c["mid"]["l"]),
                    "close": float(c["mid"]["c"]),
                    "volume": int(c["volume"]),
                    "complete": c["complete"],
                }
            )

        df = pd.DataFrame(candles)
        if not df.empty:
            df = df.sort_values("time").reset_index(drop=True)
        return df

    def get_historical_range(
        self,
        instrument: str,
        granularity: str = "H1",
        days_back: int = 365,
    ) -> pd.DataFrame:
        """Fetch historical data for a date range.

        OANDA limits candles per request to 5000. For H1, that's ~208 days.
        We paginate if needed.
        """
        to_time = datetime.now(timezone.utc)
        from_time = to_time - timedelta(days=days_back)

        all_candles = []
        current_from = from_time

        while current_from < to_time:
            df = self.get_candles(
                instrument=instrument,
                granularity=granularity,
                count=5000,
                from_time=current_from,
                to_time=to_time,
            )
            if df.empty:
                break
            all_candles.append(df)
            # Move from_time forward to avoid re-fetching the last candle
            current_from = df["time"].iloc[-1] + timedelta(minutes=1)
            if len(df) < 5000:
                break

        if not all_candles:
            return pd.DataFrame()

        result = pd.concat(all_candles, ignore_index=True)
        result = result.drop_duplicates(subset="time").sort_values("time").reset_index(drop=True)
        return result

    def save_to_parquet(self, df: pd.DataFrame, instrument: str, granularity: str) -> str:
        """Save DataFrame to parquet file."""
        path = f"./data/raw/{instrument}_{granularity}.parquet"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_parquet(path, index=False)
        return path

    def load_from_parquet(self, instrument: str, granularity: str) -> pd.DataFrame:
        """Load DataFrame from parquet file."""
        path = f"./data/raw/{instrument}_{granularity}.parquet"
        if not os.path.exists(path):
            return pd.DataFrame()
        return pd.read_parquet(path)


def fetch_and_save_all(
    instruments: list[str],
    granularities: list[str],
    days_back: int = 365,
    api_key: Optional[str] = None,
    account_id: Optional[str] = None,
    environment: str = "practice",
) -> dict[str, str]:
    """Convenience function to fetch and save data for all instruments/granularities.

    Returns dict mapping "INSTRUMENT_GRANULARITY" -> file path.
    """
    pipeline = OandaDataPipeline(
        api_key=api_key, account_id=account_id, environment=environment
    )
    results: dict[str, str] = {}

    for instrument in instruments:
        for granularity in granularities:
            print(f"Fetching {instrument} {granularity} ({days_back} days back)...")
            df = pipeline.get_historical_range(
                instrument=instrument,
                granularity=granularity,
                days_back=days_back,
            )
            if not df.empty:
                path = pipeline.save_to_parquet(df, instrument, granularity)
                results[f"{instrument}_{granularity}"] = path
                print(f"  Saved {len(df)} candles to {path}")
            else:
                print(f"  No data returned for {instrument} {granularity}")

    return results


if __name__ == "__main__":
    # Example usage (requires OANDA_API_KEY env var)
    import sys

    if not os.getenv("OANDA_API_KEY"):
        print("Set OANDA_API_KEY environment variable to run this directly.")
        sys.exit(1)

    results = fetch_and_save_all(
        instruments=["EUR_USD", "USD_JPY", "GBP_USD"],
        granularities=["H1", "H4", "D"],
        days_back=365,
    )
    print(f"\nFetched {len(results)} datasets.")