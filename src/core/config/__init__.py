"""Configuration: defaults, file loading, coercion, accounts and the Config schema.

A package rather than one 969-line module. Imported as ``from src.core.config import X``
exactly as before -- the split is behind this facade, so no caller changed.
"""

from __future__ import annotations

from .defaults import (
    ALGORITHM_EQUITY_CAP,
    ALGORITHM_IDS,
    ALPACA_BASE_URL,
    ALPACA_DATA_FEED,
    ALPHA_VANTAGE_MAX_SYMBOLS,
    ALPHA_VANTAGE_NEWS_CSV,
    ALPHA_VANTAGE_NEWS_LIMIT,
    ALPHA_VANTAGE_NEWS_LOOKBACK_DAYS,
    ALPHA_VANTAGE_REQUEST_DELAY_SECONDS,
    BACKTEST_PERIOD,
    BACKTEST_STARTING_EQUITY,
    CASH_BUFFER,
    CASH_EQUIVALENTS,
    CONFIG_FILE,
    DEFAULT_STRATEGY_ID,
    DIVIDEND_PROVIDER_ORDER,
    EOD_MARKET_DATA_PROVIDER_ORDER,
    HISTORY_EXTRA_BUFFER_DAYS,
    INTRADAY_MARKET_DATA_PROVIDER_ORDER,
    KILL_SWITCH,
    MARKET_DATA_BAR_MINUTES,
    MARKET_DATA_CACHE_TTL_SECONDS,
    MARKET_DATA_PROVIDER_ORDER,
    MAX_PORTFOLIO_EXPOSURE,
    MAX_WEIGHT_PER_SYMBOL,
    MIN_TRADE_DOLLARS,
    MOMENTUM_LOOKBACK_DAYS,
    NEWS_SENTIMENT_CACHE_TTL_SECONDS,
    NEWS_SENTIMENT_PROVIDER_ORDER,
    REBALANCE_THRESHOLD,
    SYMBOLS,
    TRADABLES_CSV,
    TRANSACTION_COST_BPS,
    UNNAMED_ACCOUNT_ID,
)
from .paths import (
    config_file_path,
)
from .yaml_io import (
    load_config_document,
    config_transaction,
    save_config_document,
    save_universe_symbols,
)
from .accounts import (
    UnknownAccountError,
    get_account_broker_type,
)
from .schema import (
    Config,
    get_config,
)


__all__ = [
    "ALGORITHM_EQUITY_CAP",
    "ALGORITHM_IDS",
    "ALPACA_BASE_URL",
    "ALPACA_DATA_FEED",
    "ALPHA_VANTAGE_MAX_SYMBOLS",
    "ALPHA_VANTAGE_NEWS_CSV",
    "ALPHA_VANTAGE_NEWS_LIMIT",
    "ALPHA_VANTAGE_NEWS_LOOKBACK_DAYS",
    "ALPHA_VANTAGE_REQUEST_DELAY_SECONDS",
    "BACKTEST_PERIOD",
    "BACKTEST_STARTING_EQUITY",
    "CASH_BUFFER",
    "CASH_EQUIVALENTS",
    "CONFIG_FILE",
    "Config",
    "DEFAULT_STRATEGY_ID",
    "DIVIDEND_PROVIDER_ORDER",
    "EOD_MARKET_DATA_PROVIDER_ORDER",
    "HISTORY_EXTRA_BUFFER_DAYS",
    "INTRADAY_MARKET_DATA_PROVIDER_ORDER",
    "KILL_SWITCH",
    "MARKET_DATA_BAR_MINUTES",
    "MARKET_DATA_CACHE_TTL_SECONDS",
    "MARKET_DATA_PROVIDER_ORDER",
    "MAX_PORTFOLIO_EXPOSURE",
    "MAX_WEIGHT_PER_SYMBOL",
    "MIN_TRADE_DOLLARS",
    "MOMENTUM_LOOKBACK_DAYS",
    "NEWS_SENTIMENT_CACHE_TTL_SECONDS",
    "NEWS_SENTIMENT_PROVIDER_ORDER",
    "REBALANCE_THRESHOLD",
    "SYMBOLS",
    "TRADABLES_CSV",
    "TRANSACTION_COST_BPS",
    "UNNAMED_ACCOUNT_ID",
    "UnknownAccountError",
    "config_file_path",
    "get_account_broker_type",
    "get_config",
    "load_config_document",
    "config_transaction",
    "save_config_document",
    "save_universe_symbols",
]
