"""Historical and real-time data ingestion for HoodComplex2.

Fetches tick data from Deriv's public WebSocket API and persists it to
Parquet/CSV files for feature engineering and model training.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from .deriv_client import DerivClient, DerivConfig, Tick, fetch_historical_ticks

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


async def ingest_historical(
    symbol: str,
    count: int = 5000,
    output_dir: Optional[Path] = None,
    config: Optional[DerivConfig] = None,
) -> pd.DataFrame:
    """Fetch historical ticks for a symbol and save to disk.

    Args:
        symbol: Deriv symbol (e.g., "US30").
        count: Number of historical ticks to fetch.
        output_dir: Directory to save the output (defaults to data/raw/).
        config: Deriv client configuration.

    Returns:
        DataFrame with columns [time, price] sorted by time ascending.
    """
    output_dir = output_dir or (DATA_DIR / "raw")
    _ensure_dir(output_dir)

    logger.info("Ingesting %d historical ticks for %s", count, symbol)
    data = await fetch_historical_ticks(symbol=symbol, count=count, config=config)

    df = pd.DataFrame(data)
    if df.empty:
        logger.warning("No data returned for %s", symbol)
        return df

    df = df.rename(columns={"time": "timestamp", "price": "close"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["symbol"] = symbol
    df = df.sort_values("timestamp").reset_index(drop=True)

    out_path = output_dir / f"{symbol}_historical_ticks.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("Saved %d ticks to %s", len(df), out_path)

    return df


async def stream_real_time(
    symbol: str,
    output_dir: Optional[Path] = None,
    config: Optional[DerivConfig] = None,
    max_ticks: Optional[int] = None,
    on_tick_callback=None,
) -> pd.DataFrame:
    """Stream real-time ticks for a symbol and save to disk.

    Runs until cancelled or max_ticks is reached.

    Args:
        symbol: Deriv symbol to stream.
        output_dir: Directory to save output (defaults to data/raw/).
        config: Deriv client configuration.
        max_ticks: Stop after this many ticks (None = run indefinitely).
        on_tick_callback: Optional callback called with each Tick.

    Returns:
        DataFrame of streamed ticks.
    """
    output_dir = output_dir or (DATA_DIR / "raw")
    _ensure_dir(output_dir)

    client = DerivClient(config=config)
    await client.connect()

    ticks: list[dict] = []
    count = 0

    try:
        async for tick in client.subscribe_ticks(symbol):
            if on_tick_callback:
                try:
                    on_tick_callback(tick)
                except Exception as exc:  # pragma: no cover
                    logger.exception("Tick callback failed: %s", exc)

            ticks.append(
                {
                    "timestamp": pd.to_datetime(tick.epoch, unit="s", utc=True),
                    "close": tick.quote,
                    "bid": tick.bid,
                    "ask": tick.ask,
                    "symbol": symbol,
                }
            )
            count += 1
            if count % 100 == 0:
                logger.info("Streamed %d ticks for %s", count, symbol)

            if max_ticks and count >= max_ticks:
                break
    finally:
        await client.disconnect()

    df = pd.DataFrame(ticks)
    if not df.empty:
        df = df.sort_values("timestamp").reset_index(drop=True)
        out_path = output_dir / f"{symbol}_realtime_ticks_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.parquet"
        df.to_parquet(out_path, index=False)
        logger.info("Saved %d streamed ticks to %s", len(df), out_path)

    return df


def load_historical(symbol: str, input_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load previously ingested historical ticks from disk."""
    input_dir = input_dir or (DATA_DIR / "raw")
    path = input_dir / f"{symbol}_historical_ticks.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No historical data found at {path}")
    return pd.read_parquet(path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    async def main() -> None:
        df = await ingest_historical("US30", count=1000)
        print(f"Ingested {len(df)} ticks for US30")
        if not df.empty:
            print(df.head())

    asyncio.run(main())
