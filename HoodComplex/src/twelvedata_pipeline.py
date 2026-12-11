"""Twelve Data API pipeline — alternative to OANDA for historical + real-time forex data.

Free tier: 800 requests/day, 15-minute delayed data (fine for development/backtesting).
No KYC required — just email signup at twelvedata.com.
"""

from __future__ import annotations

import os
from time import sleep
from typing import Optional

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()


class TwelveDataPipeline:
    """Fetch historical forex data from Twelve Data API."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("TWELVEDATA_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "Twelve Data API key required. Set TWELVEDATA_API_KEY env var "
                "or pass api_key parameter."
            )
        self.base_url = "https://api.twelvedata.com"
        self.session = requests.Session()

    # Twelve Data uses different symbols than OANDA (e.g., "EUR/USD" not "EUR_USD")
    @staticmethod
    def _format_symbol(instrument: str) -> str:
        """Convert OANDA-style instrument (EUR_USD) to Twelve Data format (EUR/USD)."""
        return instrument.replace("_", "/")

    @staticmethod
    def _format_interval(granularity: str) -> str:
        """Convert OANDA granularity to Twelve Data interval."""
        mapping = {
            "S5": "5sec",
            "S10": "10sec",
            "S15": "15sec",
            "S30": "30sec",
            "M1": "1min",
            "M5": "5min",
            "M15": "15min",
            "M30": "30min",
            "H1": "1h",
            "H2": "2h",
            "H3": "3h",
            "H4": "4h",
            "H6": "6h",
            "H8": "8h",
            "D": "1day",
            "W": "1week",
            "M": "1month",
        }
        return mapping.get(granularity, "1h")

    def get_candles(
        self,
        instrument: str,
        interval: str = "1h",
        outputsize: int = 5000,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch historical candlestick data from Twelve Data.

        Args:
            instrument: Symbol like "EUR/USD" or "EUR_USD" (auto-converted)
            interval: Time interval (1min, 5min, 15min, 30min, 1h, 4h, 1day, etc.)
            outputsize: Number of data points (max 5000 for free tier)
            from_date: Start date (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)
            to_date: End date (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)

        Returns:
            DataFrame with columns: time, open, high, low, close, volume
        """
        symbol = self._format_symbol(instrument)
        interval = self._format_interval(interval) if interval in [
            "S5", "S10", "S15", "S30", "M1", "M5", "M15", "M30",
            "H1", "H2", "H3", "H4", "H6", "H8", "D", "W", "M",
        ] else interval

        params = {
            "symbol": symbol,
            "interval": interval,
            "outputsize": min(outputsize, 5000),
            "apikey": self.api_key,
            "format": "JSON",
        }

        if from_date:
            params["start_date"] = from_date
        if to_date:
            params["end_date"] = to_date

        url = f"{self.base_url}/time_series"
        resp = self.session.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

        if "values" not in data:
            # API may return an error message
            msg = data.get("msg", "Unknown error")
            code = data.get("code", 400)
            raise RuntimeError(f"Twelve Data API error ({code}): {msg}")

        candles = []
        for c in data["values"]:
            candles.append(
                {
                    "time": pd.to_datetime(c["datetime"]),
                    "open": float(c["open"]),
                    "high": float(c["high"]),
                    "low": float(c["low"]),
                    "close": float(c["close"]),
                    "volume": int(c.get("volume", 0)) if c.get("volume") else 0,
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
        """Fetch historical data.

        Twelve Data free tier: max 5000 candles per request (~208 days at H1).
        Returns the most recent 5000 candles, which is sufficient for development.
        """
        return self.get_candles(
            instrument=instrument,
            interval=granularity,
            outputsize=5000,
        )

    def save_to_parquet(self, df: pd.DataFrame, instrument: str, granularity: str) -> str:
        """Save DataFrame to parquet file."""
        safe_instrument = instrument.replace("/", "_")
        path = f"./data/raw/{safe_instrument}_{granularity}.parquet"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_parquet(path, index=False)
        return path

    def load_from_parquet(self, instrument: str, granularity: str) -> pd.DataFrame:
        """Load DataFrame from parquet file."""
        safe_instrument = instrument.replace("/", "_")
        path = f"./data/raw/{safe_instrument}_{granularity}.parquet"
        if not os.path.exists(path):
            return pd.DataFrame()
        return pd.read_parquet(path)


def fetch_and_save_all_twelvedata(
    instruments: list[str],
    granularities: list[str],
    days_back: int = 365,
    api_key: Optional[str] = None,
) -> dict[str, str]:
    """Convenience function to fetch and save data for all instruments/granularities.

    Returns dict mapping "INSTRUMENT_GRANULARITY" -> file path.
    """
    pipeline = TwelveDataPipeline(api_key=api_key)
    results: dict[str, str] = {}

    for instrument in instruments:
        for granularity in granularities:
            print(f"Fetching {instrument} {granularity}...")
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
            # Rate limit: free tier allows 8 requests/minute
            sleep(8)

    return results


if __name__ == "__main__":
    import sys

    if not os.getenv("TWELVEDATA_API_KEY"):
        print("Set TWELVEDATA_API_KEY environment variable to run this directly.")
        sys.exit(1)

    results = fetch_and_save_all_twelvedata(
        instruments=["EUR/USD", "USD/JPY", "GBP/USD"],
        granularities=["H1", "H4", "D"],
        days_back=365,
    )
    print(f"\nFetched {len(results)} datasets.")