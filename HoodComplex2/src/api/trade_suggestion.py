"""Trade suggestion API for HoodComplex2.

Provides REST endpoints for getting model predictions and trade suggestions
on US30 (OTC_DJI). Includes current signal, stop-loss/take-profit levels,
confidence, and risk-managed position sizing.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.data_pipeline.ingest import load_historical
from src.features.feature_engineer import FeatureEngineer
from src.models.model_trainer import ModelTrainer
from src.risk.risk_manager import RiskManager

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parents[3] / "models"


class TradeSuggestion(BaseModel):
    """A trade suggestion from the model."""

    symbol: str
    timestamp: str
    signal: int  # 1 = buy, -1 = sell, 0 = hold
    signal_text: str  # "BUY", "SELL", "HOLD"
    probability: float  # P(direction=1)
    confidence: str  # "low", "medium", "high"
    price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    atr: Optional[float] = None
    risk_per_trade: float
    recommended_size: Optional[float] = None
    expected_r: Optional[float] = None


class ModelStatus(BaseModel):
    """Model status information."""

    loaded: bool
    model_type: str
    feature_count: int
    accuracy: Optional[float] = None
    auc: Optional[float] = None


class TradeSuggestionService:
    """Service that generates trade suggestions from the trained model."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        symbol: str = "OTC_DJI",
        risk_per_trade: float = 0.01,
        initial_equity: float = 10000.0,
        atr_multiplier_sl: float = 1.5,
        rr_ratio: float = 2.0,
        min_probability: float = 0.55,
    ) -> None:
        self.model_path = model_path or (MODEL_DIR / "lightgbm_model.joblib")
        self.symbol = symbol
        self.model: Optional[ModelTrainer] = None
        self.feature_columns: list[str] = []
        self.model_accuracy: Optional[float] = None
        self.model_auc: Optional[float] = None
        self.risk_manager = RiskManager(
            initial_equity=initial_equity,
            risk_per_trade=risk_per_trade,
            atr_multiplier_sl=atr_multiplier_sl,
            rr_ratio=rr_ratio,
        )
        self.min_probability = min_probability
        self._fe = FeatureEngineer()
        self._load_model()

    def _load_model(self) -> None:
        """Load the trained model from disk."""
        if not self.model_path.exists():
            logger.warning("Model file not found: %s", self.model_path)
            return
        try:
            self.model = ModelTrainer.load(self.model_path)
            self.feature_columns = list(self.model.feature_columns)
            if self.model.training_history:
                h = self.model.training_history[-1]
                self.model_accuracy = h.get("mean_accuracy")
                self.model_auc = h.get("mean_auc")
            logger.info(
                "Model loaded: %s features, accuracy=%.4f",
                len(self.feature_columns),
                self.model_accuracy or 0,
            )
        except Exception:  # pragma: no cover
            logger.exception("Failed to load model")

    def reload_model(self) -> bool:
        """Reload the model from disk. Returns True if successful."""
        try:
            self._load_model()
            return self.model is not None
        except Exception:
            return False

    def get_suggestion(self) -> TradeSuggestion:
        """Generate a trade suggestion based on the latest market data."""
        if self.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        try:
            df = load_historical(self.symbol)
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail="No market data available")

        if df.empty:
            raise HTTPException(status_code=503, detail="No market data available")

        feat_df = self._fe.build_features(df)
        if feat_df.empty:
            raise HTTPException(status_code=503, detail="Feature engineering failed")

        latest = feat_df.iloc[[-1]].copy()
        missing = set(self.feature_columns) - set(latest.columns)
        for col in missing:
            latest[col] = 0.0
        X = latest[self.feature_columns]

        pred, proba = self.model.predict(X)
        signal = int(pred[0])
        probability = float(proba[0])

        if abs(probability - 0.5) < 0.05:
            signal = 0

        atr_val = self._compute_atr(feat_df)

        now = datetime.now(timezone.utc)
        risk_result = self.risk_manager.can_trade(
            signal_confidence=probability,
            min_probability=self.min_probability,
            now=now,
        )

        signal_text = "BUY" if signal == 1 else "SELL" if signal == -1 else "HOLD"
        dist = abs(probability - 0.5)
        confidence = "high" if dist >= 0.15 else "medium" if dist >= 0.08 else "low"

        stop_loss = take_profit = recommended_size = expected_r = None

        if signal != 0 and risk_result.allowed and atr_val > 0:
            risk = 1.5 * atr_val
            price = float(latest["close"].iloc[0])
            if signal == 1:
                stop_loss = price - risk
                take_profit = price + risk * self.risk_manager.rr_ratio
            else:
                stop_loss = price + risk
                take_profit = price - risk * self.risk_manager.rr_ratio

            recommended_size = risk_result.recommended_size
            expected_r = self.risk_manager.rr_ratio

        return TradeSuggestion(
            symbol=self.symbol,
            timestamp=now.isoformat(),
            signal=signal,
            signal_text=signal_text,
            probability=probability,
            confidence=confidence,
            price=float(latest["close"].iloc[0]),
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr=atr_val,
            risk_per_trade=self.risk_manager.risk_per_trade,
            recommended_size=recommended_size,
            expected_r=expected_r,
        )

    def _compute_atr(self, df: pd.DataFrame, window: int = 14) -> float:
        """Compute the most recent ATR value."""
        if len(df) < window + 1:
            return 0.0
        close = df["close"]
        high_low = close - close
        high_close = (close - close.shift()).abs()
        low_close = (close - close.shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / window, adjust=False).mean()
        return float(atr.iloc[-1]) if not atr.isna().all() else 0.0

    def get_model_status(self) -> ModelStatus:
        """Return model status information."""
        return ModelStatus(
            loaded=self.model is not None,
            model_type=self.model.config.model_type if self.model else "none",
            feature_count=len(self.feature_columns),
            accuracy=self.model_accuracy,
            auc=self.model_auc,
        )

    def get_risk_state(self) -> dict:
        """Return current risk manager state."""
        dm = self.risk_manager.daily_metrics
        return {
            "state": self.risk_manager.state.value,
            "halt_reason": self.risk_manager.halt_reason,
            "daily_metrics": (
                {
                    "date": dm.date,
                    "current_equity": dm.current_equity,
                    "realized_pnl": dm.realized_pnl,
                    "trades_today": dm.trades_today,
                    "win_rate": dm.win_rate,
                    "consecutive_losses": dm.consecutive_losses,
                }
                if dm
                else None
            ),
        }


service = TradeSuggestionService()

app = FastAPI(title="HoodComplex2 Trade Suggestion API", version="1.0.0")


@app.get("/", response_model=dict)
async def root() -> dict:
    return {
        "name": "HoodComplex2 Trade Suggestion API",
        "version": "1.0.0",
        "symbol": service.symbol,
        "endpoints": ["/suggestion", "/status", "/risk", "/reload"],
    }


@app.get("/suggestion", response_model=TradeSuggestion)
async def get_suggestion() -> TradeSuggestion:
    return service.get_suggestion()


@app.get("/status", response_model=ModelStatus)
async def get_status() -> ModelStatus:
    return service.get_model_status()


@app.get("/risk", response_model=dict)
async def get_risk() -> dict:
    return service.get_risk_state()


@app.post("/reload", response_model=dict)
async def reload_model() -> dict:
    success = service.reload_model()
    return {"success": success, "loaded": service.model is not None}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
