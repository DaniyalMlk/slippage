"""Loading orders, fills and bars from CSV.

The formats are deliberately plain, one row per record with a header line:

``orders.csv``
    ``order_id, symbol, side, quantity, decision_time, arrival_time`` and an
    optional ``decision_price``.
``fills.csv``
    ``order_id, timestamp, quantity, price`` and an optional ``commission``.
``bars.csv``
    ``symbol, timestamp, open, high, low, close, volume``.

Timestamps are ISO 8601. Every error names the file and line it came from: a
TCA run over ten thousand fills that fails with "could not convert string to
float" and no location is a run nobody can fix.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from .exceptions import SlippageError, ValidationError
from .fees import FeeSchedule, Tier
from .series import BarSeries
from .types import Bar, Fill, Liquidity, Order, Side

__all__ = [
    "BAR_COLUMNS",
    "FILL_COLUMNS",
    "ORDER_COLUMNS",
    "InputError",
    "load_bars",
    "load_fee_schedule",
    "load_orders",
    "read_rows",
    "write_bars",
    "write_orders",
]

_T = TypeVar("_T")

ORDER_COLUMNS = ("order_id", "symbol", "side", "quantity", "decision_time", "arrival_time")
FILL_COLUMNS = ("order_id", "timestamp", "quantity", "price")
BAR_COLUMNS = ("symbol", "timestamp", "open", "high", "low", "close", "volume")


class InputError(SlippageError):
    """A row in an input file could not be read, with its location."""


def read_rows(path: str | Path, required: tuple[str, ...]) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield ``(line_number, row)`` pairs, checking the header first."""
    source = Path(path)
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in required if c not in header]
        if missing:
            raise InputError(f"{source}: missing column(s) {', '.join(missing)}")
        reader.fieldnames = header
        for row in reader:
            yield reader.line_num, {k: (v or "").strip() for k, v in row.items() if k}


def _field(
    source: Path, line: int, row: dict[str, str], name: str, parse: Callable[[str], _T]
) -> _T:
    raw = row.get(name, "")
    try:
        return parse(raw)
    except (ValueError, ValidationError) as error:
        raise InputError(f"{source}:{line}: bad {name} {raw!r}: {error}") from None


def _optional_float(raw: str) -> float | None:
    return float(raw) if raw else None


def load_orders(orders_path: str | Path, fills_path: str | Path) -> dict[str, Order]:
    """Load orders and attach their fills, keyed by ``order_id``."""
    orders_file = Path(orders_path)
    fills_file = Path(fills_path)

    fills: defaultdict[str, list[Fill]] = defaultdict(list)
    for line, row in read_rows(fills_file, FILL_COLUMNS):
        try:
            fill = Fill(
                timestamp=_field(fills_file, line, row, "timestamp", datetime.fromisoformat),
                quantity=_field(fills_file, line, row, "quantity", float),
                price=_field(fills_file, line, row, "price", float),
                commission=_field(
                    fills_file, line, row, "commission", lambda s: float(s) if s else 0.0
                ),
                venue=row.get("venue") or None,
                rebate=_field(fills_file, line, row, "rebate", lambda s: float(s) if s else 0.0),
                liquidity=_field(
                    fills_file,
                    line,
                    row,
                    "liquidity",
                    lambda s: Liquidity.parse(s) if s else None,
                ),
            )
        except ValidationError as error:
            raise InputError(f"{fills_file}:{line}: {error}") from None
        fills[row["order_id"]].append(fill)

    orders: dict[str, Order] = {}
    for line, row in read_rows(orders_file, ORDER_COLUMNS):
        order_id = row["order_id"]
        if not order_id:
            raise InputError(f"{orders_file}:{line}: empty order_id")
        if order_id in orders:
            raise InputError(f"{orders_file}:{line}: duplicate order_id {order_id!r}")
        try:
            orders[order_id] = Order(
                symbol=row["symbol"],
                side=_field(orders_file, line, row, "side", Side.parse),
                quantity=_field(orders_file, line, row, "quantity", float),
                decision_time=_field(
                    orders_file, line, row, "decision_time", datetime.fromisoformat
                ),
                arrival_time=_field(orders_file, line, row, "arrival_time", datetime.fromisoformat),
                fills=tuple(fills.pop(order_id, [])),
                decision_price=_field(orders_file, line, row, "decision_price", _optional_float),
            )
        except ValidationError as error:
            raise InputError(f"{orders_file}:{line}: order {order_id!r}: {error}") from None

    if fills:
        orphans = ", ".join(sorted(fills)[:5])
        raise InputError(f"{fills_file}: fills reference unknown order(s): {orphans}")
    return orders


def load_bars(path: str | Path) -> dict[str, BarSeries]:
    """Load bars grouped into one series per symbol."""
    source = Path(path)
    grouped: defaultdict[str, list[Bar]] = defaultdict(list)
    for line, row in read_rows(source, BAR_COLUMNS):
        try:
            bar = Bar(
                timestamp=_field(source, line, row, "timestamp", datetime.fromisoformat),
                open=_field(source, line, row, "open", float),
                high=_field(source, line, row, "high", float),
                low=_field(source, line, row, "low", float),
                close=_field(source, line, row, "close", float),
                volume=_field(source, line, row, "volume", float),
                vwap=_field(source, line, row, "vwap", _optional_float),
            )
        except ValidationError as error:
            raise InputError(f"{source}:{line}: {error}") from None
        grouped[row["symbol"]].append(bar)
    series: dict[str, BarSeries] = {}
    for symbol, bars in grouped.items():
        try:
            series[symbol] = BarSeries(bars)
        except ValidationError as error:
            raise InputError(f"{source}: {symbol}: {error}") from None
    return series


def write_orders(
    orders: Mapping[str, Order], orders_path: str | Path, fills_path: str | Path
) -> None:
    """Write orders and their fills in the format :func:`load_orders` reads."""
    with Path(orders_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([*ORDER_COLUMNS, "decision_price"])
        for order_id, order in orders.items():
            writer.writerow(
                [
                    order_id,
                    order.symbol,
                    order.side.value,
                    repr(order.quantity),
                    order.decision_time.isoformat(),
                    order.arrival_time.isoformat(),
                    "" if order.decision_price is None else repr(order.decision_price),
                ]
            )
    with Path(fills_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        # Optional columns are written only when some fill uses them, so a book
        # without venues or rebates round-trips to the same file as before.
        fills = [f for order in orders.values() for f in order.fills]
        venued = any(f.venue is not None for f in fills)
        rebated = any(f.rebate for f in fills)
        flagged = any(f.liquidity is not None for f in fills)
        optional = (
            *(("venue",) if venued else ()),
            *(("rebate",) if rebated else ()),
            *(("liquidity",) if flagged else ()),
        )
        writer.writerow([*FILL_COLUMNS, "commission", *optional])
        for order_id, order in orders.items():
            for fill in order.fills:
                writer.writerow(
                    [
                        order_id,
                        fill.timestamp.isoformat(),
                        repr(fill.quantity),
                        repr(fill.price),
                        repr(fill.commission),
                        *((fill.venue or "",) if venued else ()),
                        *((repr(fill.rebate),) if rebated else ()),
                        *((fill.liquidity.value if fill.liquidity else "",) if flagged else ()),
                    ]
                )


def write_bars(series: Mapping[str, BarSeries], path: str | Path) -> None:
    """Write bars in the format :func:`load_bars` reads.

    The optional ``vwap`` column is written only when some bar carries one, so a
    book without published VWAPs round-trips to the same file as before.
    """
    published = any(bar.vwap is not None for bars in series.values() for bar in bars)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([*BAR_COLUMNS, "vwap"] if published else BAR_COLUMNS)
        for symbol, bars in series.items():
            for bar in bars:
                row = [
                    symbol,
                    bar.timestamp.isoformat(),
                    repr(bar.open),
                    repr(bar.high),
                    repr(bar.low),
                    repr(bar.close),
                    repr(bar.volume),
                ]
                if published:
                    row.append("" if bar.vwap is None else repr(bar.vwap))
                writer.writerow(row)


def _load_tiers(file: Path, document: dict[str, object], key: str) -> dict[str, list[Tier]]:
    """One of the schedule's tier tables: venue to a list of [threshold, rate] pairs."""
    table = document.get(key, {})
    if not isinstance(table, dict):
        raise InputError(f"{file}: '{key}' must be an object mapping venue to a list of tiers")
    tiers: dict[str, list[Tier]] = {}
    for venue, steps in table.items():
        if not isinstance(steps, list):
            raise InputError(f"{file}: the {key} at {venue!r} must be a list")
        tiers[venue] = []
        for step in steps:
            if not isinstance(step, list) or len(step) != 2:
                raise InputError(
                    f"{file}: a tier in {key} at {venue!r} is a [threshold, rate] pair, "
                    f"got {step!r}"
                )
            tiers[venue].append(Tier(step[0], step[1]))
    return tiers


def load_fee_schedule(path: str | Path) -> FeeSchedule:
    """Read a fee schedule from JSON.

    The document is ``{"venues": {name: rate}, "tiers": {name: [[threshold,
    rate], ...]}, "default": rate, "rebates": {name: rate}, "rebate_tiers":
    {name: [[threshold, rate], ...]}, "inverted": [name, ...]}``, every key
    optional. A tier is a pair: the shares at the venue from which it applies,
    and its per-share fee or rebate. A rebate is paid per share for liquidity
    added at the venue, in place of its fee, or for liquidity removed at a
    venue listed in ``inverted``. Without a ``default`` a fill at an unlisted
    venue is refused when the schedule is applied. Any other key is refused
    here, so a misspelt ``"defualt"`` cannot silently leave the schedule
    without one.
    """
    file = Path(path)
    try:
        document = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise InputError(f"{file}: not valid JSON: {error.msg} at line {error.lineno}") from None
    if not isinstance(document, dict):
        raise InputError(f"{file}: a fee schedule is a JSON object, got {type(document).__name__}")
    known = {"venues", "tiers", "default", "rebates", "rebate_tiers", "inverted"}
    unknown = sorted(set(document) - known)
    if unknown:
        raise InputError(
            f"{file}: unknown key(s) {unknown}; expected 'venues', 'tiers', 'default', "
            "'rebates', 'rebate_tiers' and 'inverted'"
        )
    venues = document.get("venues", {})
    if not isinstance(venues, dict):
        raise InputError(f"{file}: 'venues' must be an object mapping venue to rate")
    rebates = document.get("rebates")
    if rebates is not None and not isinstance(rebates, dict):
        raise InputError(f"{file}: 'rebates' must be an object mapping venue to rate")
    inverted = document.get("inverted")
    if inverted is not None and not isinstance(inverted, list):
        raise InputError(f"{file}: 'inverted' must be a list of venue names")
    try:
        tiers = _load_tiers(file, document, "tiers")
        rebate_tiers = _load_tiers(file, document, "rebate_tiers")
        return FeeSchedule(
            venues,
            default=document.get("default"),
            tiers=tiers or None,
            rebates=rebates,
            inverted=inverted,
            rebate_tiers=rebate_tiers or None,
        )
    except ValidationError as error:
        raise InputError(f"{file}: {error}") from None
