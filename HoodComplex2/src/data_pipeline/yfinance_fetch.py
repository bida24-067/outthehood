"""Yahoo Finance data fetcher with pagination for extended historical data.

Yahoo Finance limits 1-minute data to 8 days per request. This module
paginates through multiple requests to build a larger historical dataset
for robust model training.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def fetch_yfinance_1min(
    symbol: str = "^DJI",
    days: int = 60,
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Fetch 1-minute OHLCV data for the last N days using paginated requests.

    Yahoo Finance allows at most 8 days of 1-minute data per request.
    We split the range into 8-day chunks and concatenate.

    Args:
        symbol: Yahoo Finance ticker symbol (e.g., "^DJI" for Dow Jones).
        days: Number of days of historical data to fetch.
        output_dir: Directory to save the output Parquet file.

    Returns:
        DataFrame with columns [timestamp, open, high, low, close, volume, symbol].
    """
    output_dir = output_dir or DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    chunk_days = 7  # Stay under the 8-day limit
    all_chunks: list[pd.DataFrame] = []

    current_start = start
    while current_start < end:
        current_end = min(current_start + timedelta(days=chunk_days), end)
        logger.info(
            "Fetching %s from %s to %s", symbol, current_start.date(), current_end.date()
        )

        try:
            ticker = yf.Ticker(symbol)
            chunk = ticker.history(
                start=current_start,
                end=current_end,
                interval="1m",
                prepost=False,
            )
        except Exception as exc:  # pragma: no cover - network errors
            logger.exception("Failed to fetch chunk %s to %s: %s", current_start, current_end, exc)
            current_start = current_end
            continue

        if chunk is not None and not chunk.empty:
            chunk = chunk.reset_index()
            chunk = chunk.rename(
                columns={
                    "Datetime": "timestamp",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            chunk["symbol"] = symbol
            # Keep only needed columns
            keep = ["timestamp", "open", "high", "low", "close", "volume", "symbol"]
            chunk = chunk[[c for c in keep if c in chunk.columns]]
            all_chunks.append(chunk)
            logger.info("  Got %d rows", len(chunk))
        else:
            logger.warning("  No data for %s to %s", current_start, current_end)

        current_start = current_end

    if not all_chunks:
        logger.warning("No data fetched for %s", symbol)
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "symbol"])

    df = pd.concat(all_chunks, ignore_index=True)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Save to disk
    out_path = output_dir / f"{symbol}_yfinance_1min_{days}d.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("Saved %d rows to %s", len(df), out_path)

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = fetch_yfinance_1min(days=60)
    print(f"Fetched {len(df)} rows")
    if not df.empty:
        print(df.head())
        print(df.tail())
