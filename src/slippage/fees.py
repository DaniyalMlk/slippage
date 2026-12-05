"""Explicit fees that depend on where a fill happened.

:func:`slippage.build_report` used to take one ``fees_per_share`` for the whole
book, although every :class:`~slippage.types.Fill` already records the venue it
traded on. A book that crossed on one exchange and rested on another paid two
different rates, and the report could only charge it one.

A :class:`FeeSchedule` maps a venue name to a per-share rate, with an optional
``default`` for fills that carry no venue or name one the schedule does not
list.

**An unpriced fill is refused, not charged nothing.** Without a ``default``, a
fill whose venue is missing from the schedule raises and names the order, the
fill and the venue. The alternative -- treating it as free -- is the failure
that matters here: a venue name misspelt in one row of a fills file would
quietly take that venue's fees out of the book's explicit cost, and the report
would look cheaper rather than wrong. Supply a ``default`` to say on purpose
what an unlisted venue costs.

Rates are non-negative. A maker rebate is a negative fee, and the measurement
side of this library refuses a negative explicit cost everywhere -- see the
known gaps in the README -- so a schedule refuses one too rather than being the
single entry point where a rebate could be recorded.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .exceptions import ValidationError
from .types import Fill, Order

__all__ = [
    "FeeSchedule",
]


def _rate(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValidationError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0.0:
        raise ValidationError(f"{name} must be a finite non-negative rate, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class FeeSchedule:
    """Per-share fees keyed by venue.

    ``venues`` maps a venue name, exactly as it appears on a fill, to the fee
    charged per executed share there. ``default`` prices a fill with no venue or
    with one the mapping does not name; leave it ``None`` to have such a fill
    refused instead.
    """

    venues: Mapping[str, float]
    default: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.venues, Mapping):
            raise ValidationError(f"venues must be a mapping, got {type(self.venues).__name__}")
        checked: dict[str, float] = {}
        for venue, value in self.venues.items():
            if not isinstance(venue, str) or not venue:
                raise ValidationError(f"a venue name must be a non-empty string, got {venue!r}")
            checked[venue] = _rate(f"the fee at {venue!r}", value)
        if not checked and self.default is None:
            raise ValidationError("a fee schedule needs at least one venue or a default")
        if self.default is not None:
            object.__setattr__(self, "default", _rate("the default fee", self.default))
        object.__setattr__(self, "venues", MappingProxyType(checked))

    def __hash__(self) -> int:
        return hash((tuple(sorted(self.venues.items())), self.default))

    def per_share(self, venue: str | None) -> float:
        """The fee charged on one share executed at ``venue``."""
        if venue is not None and venue in self.venues:
            return self.venues[venue]
        if self.default is not None:
            return self.default
        if venue is None:
            raise ValidationError("a fill names no venue and the schedule has no default")
        raise ValidationError(
            f"venue {venue!r} is not in the fee schedule and the schedule has no default; "
            f"listed venues are {sorted(self.venues)}"
        )

    def fill_fee(self, fill: Fill) -> float:
        """The fee on one fill: its quantity at its venue's rate."""
        return self.per_share(fill.venue) * fill.quantity

    def order_fees(self, order: Order, order_id: str = "") -> float:
        """The total fee on an order's fills, each at its own venue's rate.

        ``order_id`` only labels the error when a fill cannot be priced.
        """
        total = 0.0
        for index, fill in enumerate(order.fills):
            try:
                total += self.fill_fee(fill)
            except ValidationError as error:
                label = f"order {order_id!r}" if order_id else "an order"
                raise ValidationError(f"{label}, fill {index}: {error}") from None
        return total
