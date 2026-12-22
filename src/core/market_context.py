from __future__ import annotations

from abc import ABC, abstractmethod

import logging
from datetime import datetime, timezone
from typing import Any

from src.brokerages.alpaca.client import create_data_client
from src.connectors import (
    fetch_market_history,
)
from src.core.interfaces import AlgorithmContext
from src.core.options import is_osi_symbol
from src.data import fetch_daily_bars
from src.data.state_store import algorithm_state_key, load_state

logger = logging.getLogger(__name__)


class ContextSource(ABC):
    """Where an :class:`AlgorithmContext`'s data comes from.

    ``build_algorithm_context`` used to do two jobs at once -- decide *what* an algorithm's
    ``requirements`` mean, and *fetch* it from live feeds. Only the second differs between a
    live run and a replay, but because they were fused the backtester had to assemble its own
    context by hand. That is the kind of duplication that goes stale silently: an algorithm
    declaring a new data need got it live and not in the backtest, and nothing failed.

    Sourcing is the seam, so it is the thing with implementations.
    """

    @abstractmethod
    def timestamp(self) -> datetime:
        """The moment this context describes. ``plan`` may read no data after it."""

    @abstractmethod
    def latest_prices(self, symbols: list[str], config) -> dict[str, float]:
        ...

    @abstractmethod
    def daily_bars(self, symbols: list[str], requirements, config) -> dict[str, Any]:
        ...

    @abstractmethod
    def intraday_bars(self, symbols: list[str], requirements, config) -> dict[str, Any]:
        ...

    def extra(self) -> dict[str, Any]:
        return {}

    def capabilities(self, requirements, config) -> dict[str, Any]:
        """Live handles an algorithm may *call* during ``plan``, rather than data handed to it.

        Separate from :meth:`extra` because these are gated on what the algorithm declared, and
        separate from the fetch methods because what to fetch is not knowable in advance: an
        option chain is chosen by the strategy at plan time, from a trend it has only just
        computed. Declaring the underlyings up front and discovering the contracts at plan time
        is the narrowest way to express that.

        Defaults to nothing, which is what a replay gets unless it supplies its own -- so an
        algorithm reaching for a capability in a backtest fails loudly rather than silently
        planning against a live feed at some other point in time.
        """
        return {}


class LiveContextSource(ContextSource):
    """Satisfies requirements from the live feeds, through the connector layer.

    Prices come from the one entry point, :func:`load_latest_prices`: live quotes while
    the market is open, stored bars otherwise or on failure. Quote metadata rides along
    via :meth:`extra` so a caller can show *which* kind of price it got -- the dashboard
    uses this to flag prices that are not live prints. With ``as_of`` set, bars are
    fetched ending at that timestamp and prices come from the bar store only, since a
    snapshot of a past moment must not price against "now".
    """

    def __init__(
        self,
        data_client: Any = None,
        config=None,
        as_of: datetime | None = None,
    ) -> None:
        self._data_client = data_client or (create_data_client(config) if config is not None else None)
        self._as_of = as_of
        self._price_quotes: dict[str, dict[str, Any]] = {}

    @property
    def data_client(self) -> Any:
        return self._data_client

    def timestamp(self) -> datetime:
        return self._as_of or datetime.now(timezone.utc)

    def latest_prices(self, symbols: list[str], config) -> dict[str, float]:
        from ..connectors import load_latest_prices, prices_from_store

        if self._as_of is not None:
            quotes = prices_from_store([symbol.upper() for symbol in symbols])
        else:
            quotes = load_latest_prices(symbols, config, data_client=self._data_client)
        self._price_quotes = quotes

        prices: dict[str, float] = {}
        for symbol, quote in quotes.items():
            try:
                price = float(quote.get("price") or 0.0)
            except (TypeError, ValueError):
                continue
            if price > 0:
                prices[str(symbol).upper()] = price
        return prices

    def daily_bars(self, symbols: list[str], requirements, config) -> dict[str, Any]:
        return fetch_daily_bars(
            # The symbols the algorithm asked for, not the global universe: an algorithm
            # trading a name outside config.symbols used to receive no daily bars for it and
            # silently score it as flat, which reads as a market fact rather than a data gap.
            symbols,
            requirements.daily_lookback_days,
            ma_days=requirements.daily_ma_days,
            extra_buffer_days=requirements.daily_extra_buffer_days,
            data_client=self._data_client,
            include_latest=self._as_of is None,
            config=config,
            end_date=self._as_of,
        )

    def intraday_bars(self, symbols: list[str], requirements, config) -> dict[str, Any]:
        return fetch_market_history(
            symbols,
            config,
            lookback_minutes=requirements.intraday_lookback_minutes,
            bar_minutes=requirements.preferred_bar_minutes,
            data_client=self._data_client,
            end_date=self._as_of,
        )

    def extra(self) -> dict[str, Any]:
        return {"data_client": self._data_client, "price_quotes": self._price_quotes}

    def capabilities(self, requirements, config) -> dict[str, Any]:
        """Bind the option-chain and pre-market readers, when the algorithm asked for them.

        Bound to ``config`` and to this source's ``as_of`` so the algorithm supplies only what
        it knows -- an underlying, a DTE window -- and cannot accidentally read across the
        moment the context describes.
        """
        from ..connectors.market.schwab_options import (
            fetch_option_chain,
            fetch_option_price_history,
            fetch_premarket_summary,
        )

        handles: dict[str, Any] = {}
        if getattr(requirements, "needs_option_chains", False):
            def option_chain(underlying: str, **kwargs: Any):
                return fetch_option_chain(config, underlying, as_of=self.timestamp().date(), **kwargs)
            handles["option_chain"] = option_chain

            def option_history(osi: str, **kwargs: Any):
                return fetch_option_price_history(config, osi, as_of=self.timestamp(), **kwargs)
            handles["option_history"] = option_history
        if getattr(requirements, "needs_premarket", False):
            def premarket(symbol: str):
                return fetch_premarket_summary(config, symbol, as_of=self.timestamp())
            handles["premarket"] = premarket
        return handles


def build_algorithm_context(
    config,
    requirements,
    *,
    algorithm_id: str = "",
    positions: dict[str, int] | None = None,
    cost_basis: dict[str, float] | None = None,
    equity: float = 0.0,
    data_client: Any = None,
    source: ContextSource | None = None,
    as_of: datetime | None = None,
) -> AlgorithmContext:
    """Satisfy ``requirements`` and return the context ``plan`` will read.

    The single place a context is assembled, live or replayed. The live runner, the dashboard
    signal view, the MCP agent and the backtester all go through here, so an algorithm that
    declares a new data need gets it everywhere at once -- which was the original intent, and
    was true of everything except the backtester until ``source`` existed.

    When ``as_of`` is provided without an explicit ``source``, a ``LiveContextSource`` is
    created that fetches bars ending at that timestamp and prices from the bar store.
    """
    positions = positions or {}
    source = source or LiveContextSource(data_client=data_client, config=config, as_of=as_of)

    price_symbols = sorted(set(requirements.price_symbols or config.symbols) | set(positions))
    latest_prices = source.latest_prices(price_symbols, config)

    # Bars are fetched for the symbols that *have* bars. A held option contract arrives here
    # through ``positions`` and needs a mark -- the lifecycle prices its exit against it -- but
    # no equity bar provider carries an OSI symbol. Asking anyway walked the whole provider
    # waterfall per contract: Schwab reported it uncovered, yfinance looked it up as a delisted
    # ticker and failed, and one held position added roughly eight seconds to every run, on a
    # request the dashboard gives up on. Chain quotes and the contract's own price history are
    # fetched separately, through ``capabilities``.
    bar_symbols = [symbol for symbol in price_symbols if not is_osi_symbol(symbol)]

    daily_bars_by_symbol: dict[str, Any] = {}
    if requirements.daily_lookback_days:
        daily_bars_by_symbol = source.daily_bars(bar_symbols, requirements, config)

    intraday_bars_by_symbol: dict[str, Any] = {}
    if requirements.intraday_lookback_minutes:
        intraday_bars_by_symbol = source.intraday_bars(bar_symbols, requirements, config)

    # Read here, so an algorithm never reaches into the store during its own run. Under a
    # replay this resolves against the throwaway dict ``ephemeral_state`` installs, which is
    # what keeps a backtest from reading -- and then overwriting -- the live account's memory.
    state: dict[str, Any] = {}
    if requirements.needs_state:
        loaded = load_state(algorithm_state_key(algorithm_id, getattr(config, "account_id", "")), {})
        state = dict(loaded) if isinstance(loaded, dict) else {}

    return AlgorithmContext(
        config=config,
        daily_bars_by_symbol=daily_bars_by_symbol,
        intraday_bars_by_symbol=intraday_bars_by_symbol,
        positions=positions,
        cost_basis=dict(cost_basis or {}),
        latest_prices=latest_prices,
        equity=equity,
        account_id=getattr(config, "account_id", ""),
        state=state,
        timestamp=source.timestamp(),
        extra={**source.extra(), **source.capabilities(requirements, config)},
    )
