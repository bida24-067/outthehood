"""Production configuration using Pydantic settings.

Loads configuration from environment variables with sensible defaults.
All sensitive values (API tokens, secrets) should be set via environment
variables or a .env file, never committed to version control.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class DerivSettings(BaseSettings):
    """Deriv API configuration."""

    app_id: str = Field(default="", description="Deriv application ID")
    api_token: str = Field(default="", description="Deriv API token (PAT or OAuth)")
    use_demo: bool = Field(default=True, description="Use demo account")
    public_ws_url: str = Field(
        default="wss://api.derivws.com/trading/v1/options/ws/public"
    )
    demo_ws_url: str = Field(
        default="wss://api.derivws.com/trading/v1/options/ws/demo"
    )
    real_ws_url: str = Field(
        default="wss://api.derivws.com/trading/v1/options/ws/real"
    )
    default_symbol: str = Field(default="OTC_DJI")

    @field_validator("api_token")
    @classmethod
    def _warn_if_missing_token(cls, v: str) -> str:
        if not v:
            import warnings

            warnings.warn(
                "No Deriv API token set. Trading endpoints will not work. "
                "Set DERIV_API_TOKEN environment variable.",
                stacklevel=2,
            )
        return v

    model_config = {"env_prefix": "deriv_"}


class ModelSettings(BaseSettings):
    """Model training and inference configuration."""

    model_type: str = Field(default="lightgbm")
    target_horizon: int = Field(default=1)
    n_splits: int = Field(default=5)
    early_stopping_rounds: int = Field(default=50)
    min_probability: float = Field(default=0.55)
    hold_zone: float = Field(default=0.05)
    retrain_interval_hours: int = Field(default=24)
    min_training_samples: int = Field(default=1000)

    model_config = {"env_prefix": "model_"}


class RiskSettings(BaseSettings):
    """Risk management configuration."""

    risk_per_trade: float = Field(default=0.01)
    initial_equity: float = Field(default=10000.0)
    atr_multiplier_sl: float = Field(default=1.5)
    rr_ratio: float = Field(default=2.0)
    spread_points: float = Field(default=2.0)
    max_daily_loss: float = Field(default=0.05)  # 5% max daily loss
    max_concurrent_positions: int = Field(default=1)
    max_position_size: float = Field(default=100.0)
    cooldown_seconds: int = Field(default=60)  # Min seconds between trades
    circuit_breaker_losses: int = Field(default=5)  # Stop after N consecutive losses

    model_config = {"env_prefix": "risk_"}


class DashboardSettings(BaseSettings):
    """Dashboard configuration."""

    port: int = Field(default=8501)
    host: str = Field(default="localhost")
    refresh_interval_seconds: int = Field(default=5)

    model_config = {"env_prefix": "dashboard_"}


class Settings(BaseSettings):
    """Aggregate application settings."""

    deriv: DerivSettings = Field(default_factory=DerivSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    dashboard: DashboardSettings = Field(default_factory=DashboardSettings)
    log_level: str = Field(default="INFO")
    environment: str = Field(default="development")  # development, staging, production

    model_config = {"env_prefix": "hoodcomplex_"}


# Global settings instance
settings = Settings()
