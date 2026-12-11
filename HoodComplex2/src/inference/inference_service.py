"""Real-time inference service for HoodComplex2.

Connects to Deriv's real-time tick WebSocket, maintains a rolling feature
buffer, runs the trained model on each new tick, and emits buy/sell/hold
signals with stop-loss and take-profit levels.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.data_pipeline.deriv_client import DerivClient, DerivConfig, Tick
from src.features.feature_engineer import FeatureConfig, FeatureEngineer
from src.models.model_trainer import ModelTrainer
from src.risk.backtest import BacktestConfig

logger = logging.getLogger(__name__)


@dataclass
class Signal:
    """A trading signal emitted by the inference service."""

    timestamp: pd.Timestamp
    symbol: str
    price: float
    signal: int  # 1 = buy, -1 = sell, 0 = hold
    probability: float  # P(direction=1)
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    atr: Optional[float] = None
    confidence: str = "low"  # low, medium, high


@dataclass
class InferenceConfig:
    """Configuration for the inference service."""

    symbol: str = "OTC_DJI"
    buffer_size: int = 200  # Number of ticks to keep in rolling buffer
    min_buffer_for_prediction: int = 100  # Minimum ticks before predicting
    resample_rule: str = "1min"  # Resample ticks to this frequency for features
    atr_multiplier_sl: float = 1.5
    rr_ratio: float = 2.0
    min_probability: float = 0.55
    hold_zone: float = 0.05  # Probability distance from threshold for "hold"


class InferenceService:
    """Real-time inference service: tick stream -> features -> model -> signal."""

    def __init__(
        self,
        model: ModelTrainer,
        feature_columns: list[str],
        config: Optional[InferenceConfig] = None,
        deriv_config: Optional[DerivConfig] = None,
    ) -> None:
        self.model = model
        self.feature_columns = list(feature_columns)
        self.config = config or InferenceConfig()
        self.deriv_config = deriv_config or DerivConfig()

        # Rolling tick buffer
        self._tick_buffer: deque[Tick] = deque(maxlen=self.config.buffer_size)

        # Feature engineer (for building features from buffered ticks)
        self._fe = FeatureEngineer()

        # Callbacks
        self._signal_callbacks: list[Callable[[Signal], None]] = []

        # State
        self._running = False
        self._last_signal: Optional[Signal] = None
        self._client: Optional[DerivClient] = None

    def add_signal_callback(self, callback: Callable[[Signal], None]) -> None:
        """Register a callback to receive trading signals."""
        self._signal_callbacks.append(callback)

    def _tick_to_row(self, tick: Tick) -> dict:
        return {"timestamp": pd.to_datetime(tick.epoch, unit="s", utc=True), "close": tick.quote}

    def _buffer_to_dataframe(self) -> pd.DataFrame:
        if not self._tick_buffer:
            return pd.DataFrame(columns=["timestamp", "close"])
        return pd.DataFrame([self._tick_to_row(t) for t in self._tick_buffer])

    def _compute_atr(self, df: pd.DataFrame, window: int = 14) -> float:
        """Compute the most recent ATR value from the buffer."""
        if len(df) < window + 1:
            return 0.0
        high = df["close"]
        low = df["close"]
        close = df["close"]
        high_low = high - low
        high_close = (high - close.shift()).abs()
        low_close = (low - close.shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / window, adjust=False).mean()
        return float(atr.iloc[-1]) if not atr.isna().all() else 0.0

    def _build_feature_row(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Build a single feature row from the buffered data.

        Uses FeatureEngineer.build_features on the buffer and returns
        the last row's feature values.
        """
        if len(df) < self.config.min_buffer_for_prediction:
            return None

        # Build full features
        feat_df = self._fe.build_features(df)
        if feat_df.empty:
            return None

        # Take the last row
        last = feat_df.iloc[[-1]].copy()
        # Ensure all feature columns are present
        missing = set(self.feature_columns) - set(last.columns)
        if missing:
            logger.warning("Missing feature columns: %s", missing)
            for col in missing:
                last[col] = 0.0
        return last[self.feature_columns]

    def _emit_signal(
        self,
        timestamp: pd.Timestamp,
        price: float,
        signal: int,
        probability: float,
        atr: float,
    ) -> None:
        """Build and emit a Signal to all registered callbacks."""
        cfg = self.config
        sl = tp = None
        if atr > 0:
            risk = cfg.atr_multiplier_sl * atr
            if signal == 1:
                sl = price - risk
                tp = price + risk * cfg.rr_ratio
            elif signal == -1:
                sl = price + risk
                tp = price - risk * cfg.rr_ratio

        # Confidence based on distance from threshold
        dist = abs(probability - 0.5)
        if dist >= 0.15:
            confidence = "high"
        elif dist >= 0.08:
            confidence = "medium"
        else:
            confidence = "low"

        sig = Signal(
            timestamp=timestamp,
            symbol=self.config.symbol,
            price=price,
            signal=signal,
            probability=probability,
            stop_loss=sl,
            take_profit=tp,
            atr=atr,
            confidence=confidence,
        )
        self._last_signal = sig
        logger.info(
            "Signal: %s %s @ %.2f (prob=%.3f, conf=%s, SL=%.2f, TP=%.2f)",
            "BUY" if signal == 1 else "SELL" if signal == -1 else "HOLD",
            self.config.symbol,
            price,
            probability,
            confidence,
            sl if sl else 0,
            tp if tp else 0,
        )
        for cb in self._signal_callbacks:
            try:
                cb(sig)
            except Exception as exc:  # pragma: no cover
                logger.exception("Signal callback failed: %s", exc)

    async def _on_tick(self, tick: Tick) -> None:
        """Handle an incoming tick: buffer it, compute features, predict."""
        self._tick_buffer.append(tick)

        if len(self._tick_buffer) < self.config.min_buffer_for_prediction:
            return

        df = self._buffer_to_dataframe()
        feat_row = self._build_feature_row(df)
        if feat_row is None:
            return

        # Predict
        pred, proba = self.model.predict(feat_row)
        signal = int(pred[0])
        probability = float(proba[0])

        # Apply hold zone
        if abs(probability - 0.5) < self.config.hold_zone:
            signal = 0

        # Compute ATR for SL/TP
        atr = self._compute_atr(df)

        # Only emit if signal changed from last
        if (
            self._last_signal is None
            or self._last_signal.signal != signal
            or abs(self._last_signal.probability - probability) > 0.02
        ):
            ts = pd.to_datetime(tick.epoch, unit="s", utc=True)
            self._emit_signal(ts, tick.quote, signal, probability, atr)

    async def start(self) -> None:
        """Start the real-time inference service."""
        if self._running:
            logger.warning("Inference service already running")
            return
        self._running = True

        self._client = DerivClient(config=self.deriv_config)
        await self._client.connect()
        self._client.add_tick_callback(lambda tick: asyncio.create_task(self._on_tick(tick)))

        logger.info("Inference service started for %s", self.config.symbol)
        try:
            async for _ in self._client.subscribe_ticks(self.config.symbol):
                if not self._running:
                    break
        except asyncio.CancelledError:
            logger.info("Inference service cancelled")
        finally:
            await self.stop()

    async def stop(self) -> None:
        """Stop the inference service."""
        self._running = False
        if self._client:
            await self._client.disconnect()
            self._client = None
        logger.info("Inference service stopped")

    def get_last_signal(self) -> Optional[Signal]:
        """Return the most recent signal."""
        return self._last_signal


async def run_inference(
    model_path: str,
    symbol: str = "OTC_DJI",
    duration_seconds: int = 60,
) -> None:
    """Convenience: load a model and run inference for a duration.

    Args:
        model_path: Path to saved model (.joblib).
        symbol: Deriv symbol to trade.
        duration_seconds: How long to run before stopping.
    """
    trainer = ModelTrainer.load(__import__("pathlib").Path(model_path))
    feature_columns = trainer.feature_columns

    service = InferenceService(
        model=trainer,
        feature_columns=feature_columns,
        config=InferenceConfig(symbol=symbol),
    )

    def on_signal(sig: Signal) -> None:
        print(
            f"[{sig.timestamp}] {sig.symbol} {sig.signal} "
            f"(prob={sig.probability:.3f}, conf={sig.confidence}) "
            f"SL={sig.stop_loss} TP={sig.take_profit}"
        )

    service.add_signal_callback(on_signal)

    # Run for the specified duration
    task = asyncio.create_task(service.start())
    await asyncio.sleep(duration_seconds)
    await service.stop()
    task.cancel()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Inference service module ready. Use run_inference() to start.")
