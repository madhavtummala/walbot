"""Type coercion, parsing, and configuration helper utilities.

Consolidates scalar conversions, symbol list parsing, and the typed config loader so
algorithms, brokerages, and API payloads share a single set of robust, single-purpose
functions.
"""

from __future__ import annotations

import dataclasses
import math
import os
from typing import Any, Mapping, Sequence, TypeVar

T = TypeVar("T")


def as_float(value: Any, default: float = 0.0) -> float:
    """Coerce value to a float, returning default if None, invalid, or not finite.

    Infinite as well as NaN, which it used to let through: ``math.isnan`` alone passes ``inf``
    on to whatever asked for a number, where it survives arithmetic silently and only surfaces
    as an unserialisable weight or a NaN much later. The private ``_finite`` copies this
    replaces all used ``isfinite``, so the shared helper was the lenient one.
    """
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def as_int(value: Any, default: int = 0) -> int:
    """Coerce value to an integer, returning default if None or invalid."""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


#: The one truth table. There were five, and they disagreed: ``y`` was true only in the config
#: reader, an unrecognised string was ``True`` here (via ``bool(value)``) and ``False`` in the
#: dashboard's controls, and the Telegram provider tested the *false* set and defaulted to on --
#: so a typo'd value enabled notifications there and disabled the same setting everywhere else.
TRUE_WORDS = frozenset({"true", "1", "yes", "y", "on"})
FALSE_WORDS = frozenset({"false", "0", "no", "n", "off"})


def as_bool(value: Any, default: bool = False) -> bool:
    """Coerce value to boolean, falling back to ``default`` for anything unrecognised.

    Unrecognised means unrecognised: ``as_bool("maybe")`` used to reach ``bool(value)`` and
    return ``True``, which turns a typo in a config file into an enabled feature.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in TRUE_WORDS:
            return True
        if normalized in FALSE_WORDS:
            return False
        return default
    return bool(value)


def parse_symbols(value: Any, default: Sequence[str] = ()) -> list[str]:
    """Parse a comma-separated string or a list into upper-cased, stripped symbols.

    An explicitly empty *list* means an empty universe and is honoured. Only an absent value
    or a blank string means "unset", and takes the default. The two used to be conflated, so
    writing ``defensive_universe: []`` to turn a sleeve off silently restored the five-name
    default instead -- a setting that looks obeyed and is not.
    """
    if value is None:
        return list(default)
    if isinstance(value, str):
        parsed = [item.strip().upper() for item in value.split(",") if item.strip()]
        return parsed or list(default)
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip().upper() for item in value if str(item).strip()]
    return list(default)


def json_number(value: Any) -> float | None:
    """Coerce value to a JSON-safe float, mapping non-finite values to None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def env_ref(value: Any, default: str = "") -> str:
    """Resolve a ``${ENV_NAME}`` indirection, or pass a literal through.

    Lets a config file name an environment variable in place of a secret, so the yaml stays
    committable.
    """
    if value is None:
        return default
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        return os.getenv(value[2:-1], default)
    return str(value)


def direct_or_env(section: dict[str, Any], key: str, env_key: str, fallback_env: str = "") -> str:
    """A credential, from the config directly, from the env var it names, or from a default var.

    One resolution order for every secret in the project. It was previously written out three
    times -- ``config.coercion`` twice, once for accounts and once for providers, and the
    Telegram provider byte-for-byte again -- so where a secret could be spelled depended on
    which of the three read it.
    """
    if section.get(key):
        return env_ref(section.get(key), "")
    env_name = str(section.get(env_key) or "").strip()
    if env_name:
        return os.getenv(env_name, "")
    return os.getenv(fallback_env, "") if fallback_env else ""


def as_text(value: Any, default: str = "") -> str:
    """Coerce value to a stripped string, falling back when it is empty or absent."""
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def as_symbol(value: Any, default: str = "") -> str:
    """Coerce value to an upper-cased ticker."""
    return as_text(value, default).upper()


def tuning_section(config: Any, algorithm_id: str) -> dict[str, Any]:
    """The saved tuning for an algorithm: its ``algorithms.<algorithm_id>`` section."""
    sections = getattr(config, "algorithm_configs", None)
    section = sections.get(algorithm_id) if isinstance(sections, dict) else None
    return section if isinstance(section, dict) else {}


#: The config key holding an algorithm's nested plan. Not a tuning knob -- it is a structure,
#: not a scalar, so it is excluded from the knob explainers the dashboard renders.
PLAN_KEY = "plan"


def raw_plan(config: Any, algorithm_id: str, key: str = PLAN_KEY) -> dict[str, Any]:
    """An algorithm's plan section as written in ``algorithms.<algorithm_id>.<key>``, unsanitized.

    Read off the config object rather than carried on a tuning dataclass, which is a flat set of
    scalars coerced by declared type -- a nested structure does not survive that path. Both
    algorithms that configure a nested plan (Dippy DCA's monthly budgets, Options Maxxing's board)
    need it for the same reason, which is why it lives here rather than twice in their configs.

    Unsanitized because two callers want different things from it: sanitizing for the universe
    here would make "which configured symbols are *not* tradable?" unanswerable. No plan
    configured means buy nothing, never a built-in fallback basket.
    """
    plan = tuning_section(config, algorithm_id).get(key)
    return plan if isinstance(plan, dict) else {}


def as_symbol_map(value: Any, default: Mapping[str, str] | None = None) -> dict[str, str]:
    """Read a symbol -> label mapping, upper-casing the keys.

    Without this a ``dict`` field falls through to :func:`as_text` and arrives as the string
    repr of itself, which reads as "the setting does nothing" rather than as a mistake -- the
    exact failure the type-driven dispatch below exists to prevent.
    """
    if not isinstance(value, Mapping):
        return dict(default or {})
    return {str(key).strip().upper(): str(label).strip() for key, label in value.items() if str(key).strip()}


def _coercer_for(field: dataclasses.Field) -> Any:
    """How one dataclass field reads a raw config value, decided by its declared type.

    Type-driven rather than spelled out per field, because spelling it out is what made these
    loaders 80 lines each and let a new knob be added to the dataclass and forgotten in the
    parser -- where it reads as "the setting does nothing" rather than as a mistake.
    """
    declared = field.metadata.get("coerce")
    if declared == "symbol":
        return as_symbol
    if declared == "symbols":
        return parse_symbols

    annotation = field.type if isinstance(field.type, str) else getattr(field.type, "__name__", "")
    if "dict" in annotation:
        return as_symbol_map
    if "list" in annotation:
        return parse_symbols
    if "bool" in annotation:
        return as_bool
    if "float" in annotation:
        return as_float
    if "int" in annotation:
        return as_int
    return as_text


def load_tuning(cls: type[T], raw: Mapping[str, Any] | None) -> T:
    """Build a frozen tuning dataclass from a saved config section.

    Every field is read by name and coerced by its declared type; a field the section does not
    mention keeps the dataclass default.
    """
    section = raw if isinstance(raw, dict) else {}
    defaults = cls()
    values = {
        field.name: _coercer_for(field)(section.get(field.name), getattr(defaults, field.name))
        for field in dataclasses.fields(cls)
        if field.init
    }
    return cls(**values)


