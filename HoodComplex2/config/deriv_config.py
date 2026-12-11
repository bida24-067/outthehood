"""Deriv API configuration for HoodComplex2."""

# Deriv WebSocket endpoints
DERIV_PUBLIC_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"
DERIV_DEMO_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/demo"
DERIV_REAL_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/real"

# Deriv REST API base URL
DERIV_REST_BASE_URL = "https://api.derivws.com"

# Symbols to trade - US30 (Dow Jones) and alternatives
# Confirmed on Deriv: OTC_DJI = "Wall Street 30" (market: indices)
US30_SYMBOLS = [
    "OTC_DJI",        # Confirmed Deriv symbol for Wall Street 30 / US30
    "US30",           # Fallback candidate
    "Wall Street 30", # Alternative name on Deriv
]

# Volatility indices (kept for reference/comparison)
VOLATILITY_SYMBOLS = ["1HZ10V", "1HZ25V", "1HZ75V"]

# Default symbol for the model
DEFAULT_SYMBOL = "US30"

# Data ingestion settings
TICKS_HISTORY_COUNT = 5000  # Number of historical ticks to fetch
TICKS_HISTORY_STYLE = "ticks"  # "ticks" or "candles"
GRANULARITY = 60  # Candle width in seconds (1 minute)

# Rate limits (requests per minute)
RATE_LIMIT_PROPOSAL_BUY_SELL = 80
RATE_LIMIT_PORTFOLIO_PROFIT_STATEMENT = 30
RATE_LIMIT_OTHER = 220

# Model settings
TARGET_SYMBOL = DEFAULT_SYMBOL
TRAIN_TEST_SPLIT = 0.8
WALK_FORWARD_WINDOWS = 5
