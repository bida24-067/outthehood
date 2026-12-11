"""Unit tests for the data pipeline."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pandas as pd
import pytest

from src.data_pipeline.deriv_client import DerivClient, DerivConfig, Tick
from src.data_pipeline.ingest import ingest_historical


def test_tick_dataclass() -> None:
    tick = Tick(symbol="OTC_DJI", epoch=1234567890, quote=49000.0, bid=48999.0, ask=49001.0)
    assert tick.symbol == "OTC_DJI"
    assert tick.quote == 49000.0
    assert tick.bid == 48999.0
    assert tick.ask == 49001.0


def test_deriv_config_defaults() -> None:
    config = DerivConfig()
    assert config.public_ws_url == "wss://api.derivws.com/trading/v1/options/ws/public"
    assert config.request_timeout == 30.0
    assert config.max_reconnects == 5


@pytest.mark.asyncio
async def test_ingest_historical_returns_dataframe() -> None:
    """Test that ingest_historical returns a DataFrame with expected columns."""
    df = await ingest_historical("OTC_DJI", count=100)
    assert isinstance(df, pd.DataFrame)
    if not df.empty:
        assert "timestamp" in df.columns
        assert "close" in df.columns
        assert "symbol" in df.columns
        assert (df["symbol"] == "OTC_DJI").all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
