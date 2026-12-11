"""Deriv WebSocket client for market data ingestion.

Connects to Deriv's public WebSocket API to fetch historical and real-time
tick data for US30 (Dow Jones) and other symbols. No authentication required
for market data endpoints.
"""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Optional

import certifi
import websockets

logger = logging.getLogger(__name__)


@dataclass
class Tick:
    """A single market tick."""

    symbol: str
    epoch: int
    quote: float
    bid: Optional[float] = None
    ask: Optional[float] = None


@dataclass
class Candle:
    """A single OHLC candle."""

    symbol: str
    epoch: int
    open: float
    high: float
    low: float
    close: float


@dataclass
class DerivConfig:
    """Configuration for the Deriv WebSocket client."""

    public_ws_url: str = "wss://api.derivws.com/trading/v1/options/ws/public"
    demo_ws_url: str = "wss://api.derivws.com/trading/v1/options/ws/demo"
    real_ws_url: str = "wss://api.derivws.com/trading/v1/options/ws/real"
    request_timeout: float = 30.0
    reconnect_delay: float = 5.0
    max_reconnects: int = 5


class DerivClient:
    """Async WebSocket client for Deriv market data."""

    def __init__(self, config: Optional[DerivConfig] = None) -> None:
        self.config = config or DerivConfig()
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._req_id_counter = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._tick_callbacks: list[Callable[[Tick], None]] = []
        self._lock = asyncio.Lock()

    def _next_req_id(self) -> int:
        self._req_id_counter += 1
        return self._req_id_counter

    def add_tick_callback(self, callback: Callable[[Tick], None]) -> None:
        """Register a callback to receive real-time ticks."""
        self._tick_callbacks.append(callback)

    async def connect(self, use_demo: bool = False, otp: Optional[str] = None) -> None:
        """Connect to the Deriv WebSocket endpoint.

        Args:
            use_demo: If True, connect to the demo endpoint (requires otp for
                authenticated access; public market data works without otp).
            otp: One-time password for authenticated demo/real access.
        """
        url = self.config.public_ws_url
        if otp:
            url = self.config.demo_ws_url if use_demo else self.config.real_ws_url
            url = f"{url}?otp={otp}"

        ssl_context = ssl.create_default_context(cafile=certifi.where())
        logger.info("Connecting to Deriv WebSocket: %s", url)
        self._ws = await websockets.connect(
            url, ssl=ssl_context, ping_interval=20, ping_timeout=10
        )
        logger.info("Connected to Deriv WebSocket")

    async def disconnect(self) -> None:
        """Close the WebSocket connection."""
        if self._ws:
            await self._ws.close()
            self._ws = None
            logger.info("Disconnected from Deriv WebSocket")

    async def _send(self, payload: dict) -> int:
        """Send a JSON payload and return the request id."""
        if not self._ws:
            raise RuntimeError("WebSocket not connected")
        req_id = self._next_req_id()
        payload["req_id"] = req_id
        await self._ws.send(json.dumps(payload))
        return req_id

    async def _recv(self) -> dict:
        """Receive and parse a JSON message from the WebSocket."""
        if not self._ws:
            raise RuntimeError("WebSocket not connected")
        raw = await asyncio.wait_for(self._ws.recv(), timeout=self.config.request_timeout)
        return json.loads(raw)

    async def _request(self, payload: dict) -> dict:
        """Send a request and wait for the matching response."""
        req_id = await self._send(payload)
        while True:
            msg = await self._recv()
            if msg.get("req_id") == req_id:
                return msg
            # Handle unsolicited tick messages while waiting
            if "tick" in msg:
                self._handle_tick(msg)

    def _handle_tick(self, msg: dict) -> None:
        """Route an incoming tick message to registered callbacks."""
        tick_data = msg.get("tick", {})
        symbol = msg.get("echo_req", {}).get("ticks", msg.get("symbol", ""))
        tick = Tick(
            symbol=symbol,
            epoch=int(tick_data.get("epoch", 0)),
            quote=float(tick_data.get("quote", 0)),
            bid=float(tick_data.get("bid")) if tick_data.get("bid") is not None else None,
            ask=float(tick_data.get("ask")) if tick_data.get("ask") is not None else None,
        )
        for cb in self._tick_callbacks:
            try:
                cb(tick)
            except Exception as exc:  # pragma: no cover - callback errors
                logger.exception("Tick callback failed: %s", exc)

    async def get_ticks_history(
        self,
        symbol: str,
        count: int = 5000,
        end: str = "latest",
        start: Optional[int] = None,
        style: str = "ticks",
        granularity: Optional[int] = None,
    ) -> list[dict]:
        """Fetch historical tick or candle data.

        Args:
            symbol: Deriv symbol (e.g., "US30", "1HZ10V").
            count: Number of ticks/candles to retrieve.
            end: End time ("latest" or epoch seconds).
            start: Start time in epoch seconds (default: 1 day ago).
            style: "ticks" or "candles".
            granularity: Candle width in seconds (60-86400) for candles style.

        Returns:
            List of history data points.
        """
        payload: dict = {
            "ticks_history": symbol,
            "count": count,
            "end": end,
            "style": style,
        }
        if start is not None:
            payload["start"] = start
        if granularity is not None:
            payload["granularity"] = granularity

        response = await self._request(payload)
        if "error" in response:
            raise RuntimeError(f"Deriv API error: {response['error']}")

        history = response.get("history", {})
        prices = history.get("prices", [])
        times = history.get("times", [])

        results: list[dict] = []
        for i, price in enumerate(prices):
            entry: dict = {"price": float(price)}
            if i < len(times):
                entry["time"] = int(times[i])
            results.append(entry)

        logger.info("Fetched %d history points for %s", len(results), symbol)
        return results

    async def subscribe_ticks(self, symbol: str) -> AsyncIterator[Tick]:
        """Subscribe to real-time tick stream for a symbol.

        Yields Tick objects as they arrive.
        """
        if not self._ws:
            raise RuntimeError("WebSocket not connected")

        await self._send({"ticks": symbol, "subscribe": 1})
        logger.info("Subscribed to ticks for %s", symbol)

        try:
            while True:
                msg = await self._recv()
                if "tick" in msg:
                    tick_data = msg["tick"]
                    yield Tick(
                        symbol=symbol,
                        epoch=int(tick_data.get("epoch", 0)),
                        quote=float(tick_data.get("quote", 0)),
                        bid=float(tick_data.get("bid")) if tick_data.get("bid") is not None else None,
                        ask=float(tick_data.get("ask")) if tick_data.get("ask") is not None else None,
                    )
        except asyncio.CancelledError:
            await self._send({"forget": symbol})
            logger.info("Unsubscribed from ticks for %s", symbol)
            raise

    async def get_symbols(self) -> list[dict]:
        """Query available symbols (active_symbols endpoint)."""
        response = await self._request({"active_symbols": "brief"})
        if "error" in response:
            raise RuntimeError(f"Deriv API error: {response['error']}")
        return response.get("active_symbols", [])


async def fetch_historical_ticks(
    symbol: str,
    count: int = 5000,
    config: Optional[DerivConfig] = None,
) -> list[dict]:
    """Convenience function to fetch historical ticks for a symbol.

    Connects, fetches, and disconnects automatically.
    """
    client = DerivClient(config=config)
    await client.connect()
    try:
        return await client.get_ticks_history(symbol=symbol, count=count)
    finally:
        await client.disconnect()


async def test_connection(symbol: str = "US30") -> bool:
    """Test connectivity to Deriv API and verify symbol availability.

    Returns True if the symbol is available and data can be fetched.
    """
    client = DerivClient()
    try:
        await client.connect()
        # Try to fetch a small amount of history to verify the symbol
        data = await client.get_ticks_history(symbol=symbol, count=10)
        logger.info("Connection test successful for %s: %d ticks", symbol, len(data))
        return len(data) > 0
    except Exception as exc:  # pragma: no cover - network errors
        logger.error("Connection test failed for %s: %s", symbol, exc)
        return False
    finally:
        await client.disconnect()


async def find_us30_symbol() -> Optional[str]:
    """Search available symbols for US30 / Dow Jones variants."""
    client = DerivClient()
    try:
        await client.connect()
        symbols = await client.get_symbols()
        matches = []
        for s in symbols:
            name = (s.get("display_name") or s.get("name") or "")
            symbol_id = s.get("symbol", "")
            combined = (name + " " + symbol_id).upper()
            if any(term in combined for term in ["US30", "DOW", "WALL STREET", "DJIA", "WALLSTREET"]):
                matches.append({"symbol": symbol_id, "display_name": name})
        logger.info("Found %d US30/Dow Jones symbols: %s", len(matches), matches)
        return matches[0]["symbol"] if matches else None
    except Exception as exc:  # pragma: no cover - network errors
        logger.error("Symbol search failed: %s", exc)
        return None
    finally:
        await client.disconnect()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    async def main() -> None:
        # First try direct US30
        success = await test_connection("US30")
        print(f"US30 direct test: {'PASS' if success else 'FAIL'}")

        # Then search for the correct symbol
        found = await find_us30_symbol()
        if found:
            print(f"Found US30 symbol: {found}")
            success2 = await test_connection(found)
            print(f"Test for {found}: {'PASS' if success2 else 'FAIL'}")
        else:
            print("No US30/Dow Jones symbol found on Deriv")
            # List some available symbols for reference
            client = DerivClient()
            await client.connect()
            symbols = await client.get_symbols()
            print(f"\nTotal symbols available: {len(symbols)}")
            print("Sample symbols:")
            for s in symbols[:20]:
                print(f"  {s.get('symbol')} - {s.get('display_name')}")
            await client.disconnect()

    asyncio.run(main())
