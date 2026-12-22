"""Where providers are declared.

The one file to edit when adding a data source. Entries are lazy ``"module:name"`` paths, so
importing this module does not import yfinance, alpaca-py, or anything else a provider happens
to need -- a provider that is unconfigured or whose dependency is missing fails only for the
call that wanted it, not at application start.
"""

from __future__ import annotations

from ..common.registry import Registry
from .base import MarketDataProvider

#: Market-data providers. One class per vendor, answering both price and bars via the
#: read-through cache supplied by :class:`~src.connectors.base.MarketDataProvider`.
MARKET_PROVIDERS: dict[str, str] = {
    "alpaca": "src.connectors.market.alpaca:Alpaca",
    "schwab": "src.connectors.market.schwab:Schwab",
    "yfinance": "src.connectors.market.yfinance:YFinance",
}




MARKET_DATA: Registry[MarketDataProvider] = Registry(
    "market data provider", MarketDataProvider, MARKET_PROVIDERS
)


def market_provider(name: str, config) -> MarketDataProvider:
    """The provider registered under ``name``, constructed against ``config``."""
    return MARKET_DATA.create(name, config)
