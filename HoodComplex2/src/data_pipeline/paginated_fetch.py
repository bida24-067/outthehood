"""Paginated historical data fetcher for Deriv API.

Fetches large volumes of historical tick data by paginating through time
windows, since Deriv limits each ticks_history request to ~5000 ticks.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from .deriv_client import DerivClient, DerivConfig
from .ingest import DATA_DIR

logger = logging.getLogger(__name__)


async def fetch_paginated_history(
    symbol: str,
    start: datetime,
    end: Optional[datetime] = None,
    count_per_request: int = 5000,
    style: str = "ticks",
    granularity: Optional[int] = None,
    config: Optional[DerivConfig] = None,
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Fetch historical data across a time range using paginated requests.

    Deriv's ticks_history returns at most `count` ticks ending at `end`.
    We page backwards from `end` to `start` by using the earliest timestamp
    of each batch as the next `end`.

    Args:
        symbol: Deriv symbol (e.g., "OTC_DJI").
        start: Start datetime (UTC).
        end: End datetime (UTC). Defaults to now.
        count_per_request: Ticks per request (max ~5000).
        style: "ticks" or "candles".
        granularity: Candle width in seconds for candles style.
        config: Deriv client configuration.
        output_dir: Directory to save intermediate results.

    Returns:
        DataFrame with columns [timestamp, close, symbol] sorted ascending.
    """
    if end is None:
        end = datetime.now(timezone.utc)

    output_dir = output_dir or (DATA_DIR / "raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    client = DerivClient(config=config)
    await client.connect()

    all_data: list[dict] = []
    current_end = end
    start_epoch = int(start.timestamp())

    try:
        while True:
            end_epoch = int(current_end.timestamp())
            if end_epoch <= start_epoch:
                break

            logger.info(
                "Fetching batch ending %s for %s", current_end.isoformat(), symbol
            )
            batch = await client.get_ticks_history(
                symbol=symbol,
                count=count_per_request,
                end=str(end_epoch),
                style=style,
                granularity=granularity,
            )

            if not batch:
                logger.info("No more data returned; stopping pagination")
                break

            all_data.extend(batch)

            # Determine the earliest timestamp in this batch to page backwards
            earliest_time = min(int(d["time"]) for d in batch)
            if earliest_time <= start_epoch:
                # We've reached or passed the start
                break

            current_end = datetime.fromtimestamp(earliest_time, tz=timezone.utc)

            # Avoid infinite loop if timestamps aren't moving
            if current_end >= end:
                logger.warning("Timestamps not progressing; stopping pagination")
                break

            # Small delay to respect rate limits
            await asyncio.sleep(0.5)

    finally:
        await client.disconnect()

    if not all_data:
        logger.warning("No data fetched for %s from %s to %s", symbol, start, end)
        return pd.DataFrame(columns=["timestamp", "close", "symbol"])

    df = pd.DataFrame(all_data)
    df = df.rename(columns={"time": "timestamp", "price": "close"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["symbol"] = symbol
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # Save to disk
    out_path = output_dir / f"{symbol}_paginated_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("Saved %d ticks to %s", len(df), out_path)

    return df


async def fetch_recent_history(
    symbol: str,
    days: int = 7,
    count_per_request: int = 5000,
    config: Optional[DerivConfig] = None,
) -> pd.DataFrame:
    """Fetch recent historical data for the last N days."""
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    return await fetch_paginated_history(
        symbol=symbol,
        start=start,
        end=end,
        count_per_request=count_per_request,
        config=config,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    async def main() -> None:
        df = await fetch_recent_history("OTC_DJI", days=7)
        print(f"Fetched {len(df)} ticks for OTC_DJI over 7 days")
        if not df.empty:
            print(df.head())
            print(df.tail())

    asyncio.run(main())
