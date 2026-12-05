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

**A tiered venue charges every share at the tier the volume reached.** Exchange
fee tiers are not marginal like income tax: the volume traded at a venue over the
billing period decides which tier the member is in, and that tier's rate then
applies to all of the period's shares there. So :class:`Tier` thresholds are
read against the whole book's shares at the venue -- or against a volume the
caller supplies, when the book is not the whole billing period -- and one more
share that crosses a threshold can lower the total fee. That is the schedule
behaving correctly, not a discontinuity to smooth over.

Rates are non-negative. A maker rebate is a negative fee, and the measurement
side of this library refuses a negative explicit cost everywhere -- see the
known gaps in the README -- so a schedule refuses one too rather than being the
single entry point where a rebate could be recorded.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from types import MappingProxyType

from .exceptions import ValidationError
from .types import Fill, Order

__all__ = [
    "FeeSchedule",
    "Tier",
    "billing_volumes",
]


def _rate(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValidationError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0.0:
        raise ValidationError(f"{name} must be a finite non-negative rate, got {value!r}")
    return float(value)


def _venue_name(venue: object) -> str:
    if not isinstance(venue, str) or not venue:
        raise ValidationError(f"a venue name must be a non-empty string, got {venue!r}")
    return venue


@dataclass(frozen=True)
class Tier:
    """One step of a venue's volume tiers.

    ``per_share`` applies to every share at the venue once the period's volume
    there is at least ``threshold`` shares, until the next tier's threshold.
    """

    threshold: float
    per_share: float

    def __post_init__(self) -> None:
        threshold = self.threshold
        if isinstance(threshold, bool) or not isinstance(threshold, int | float):
            raise ValidationError(f"a tier threshold must be a number, got {threshold!r}")
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValidationError(
                f"a tier threshold must be a finite non-negative share count, got {threshold!r}"
            )
        object.__setattr__(self, "threshold", float(threshold))
        object.__setattr__(self, "per_share", _rate("a tier's fee", self.per_share))


def _check_tiers(venue: str, tiers: Sequence[Tier]) -> tuple[Tier, ...]:
    if isinstance(tiers, str | bytes) or not isinstance(tiers, Sequence):
        raise ValidationError(f"the tiers at {venue!r} must be a sequence of Tier")
    steps = tuple(tiers)
    if not steps:
        raise ValidationError(f"the tiers at {venue!r} are empty")
    for step in steps:
        if not isinstance(step, Tier):
            raise ValidationError(f"the tiers at {venue!r} must be Tier, got {step!r}")
    if steps[0].threshold != 0.0:
        raise ValidationError(
            f"the first tier at {venue!r} must start at 0 shares, got {steps[0].threshold!r}; "
            "otherwise a small enough volume has no rate"
        )
    for before, after in pairwise(steps):
        if after.threshold <= before.threshold:
            raise ValidationError(
                f"tier thresholds at {venue!r} must strictly increase, "
                f"got {before.threshold!r} then {after.threshold!r}"
            )
    return steps


@dataclass(frozen=True)
class FeeSchedule:
    """Per-share fees keyed by venue.

    ``venues`` maps a venue name, exactly as it appears on a fill, to the fee
    charged per executed share there. ``tiers`` maps a venue to volume tiers
    instead; a venue may appear in one mapping or the other, not both.
    ``default`` prices a fill with no venue or with one neither mapping names;
    leave it ``None`` to have such a fill refused instead.
    """

    venues: Mapping[str, float]
    default: float | None = None
    tiers: Mapping[str, Sequence[Tier]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.venues, Mapping):
            raise ValidationError(f"venues must be a mapping, got {type(self.venues).__name__}")
        checked: dict[str, float] = {}
        for venue, value in self.venues.items():
            checked[_venue_name(venue)] = _rate(f"the fee at {venue!r}", value)
        tiered: dict[str, tuple[Tier, ...]] = {}
        if self.tiers is not None:
            if not isinstance(self.tiers, Mapping):
                raise ValidationError(f"tiers must be a mapping, got {type(self.tiers).__name__}")
            for venue, steps in self.tiers.items():
                name = _venue_name(venue)
                if name in checked:
                    raise ValidationError(
                        f"venue {name!r} has both a flat fee and tiers; give it one or the other"
                    )
                tiered[name] = _check_tiers(name, steps)
        if not checked and not tiered and self.default is None:
            raise ValidationError("a fee schedule needs at least one venue or a default")
        if self.default is not None:
            object.__setattr__(self, "default", _rate("the default fee", self.default))
        object.__setattr__(self, "venues", MappingProxyType(checked))
        object.__setattr__(self, "tiers", MappingProxyType(tiered))

    def __hash__(self) -> int:
        tiers = self.tiers or {}
        return hash(
            (
                tuple(sorted(self.venues.items())),
                self.default,
                tuple(sorted((venue, tuple(steps)) for venue, steps in tiers.items())),
            )
        )

    @property
    def tiered(self) -> bool:
        """Whether any venue's rate depends on the volume traded there."""
        return bool(self.tiers)

    def per_share(self, venue: str | None, volume: float | None = None) -> float:
        """The fee charged on one share executed at ``venue``.

        ``volume`` is the shares traded at the venue over the billing period. It
        is read only for a tiered venue, and a tiered venue refuses to be priced
        without it.
        """
        tiers = self.tiers or {}
        if venue is not None and venue in self.venues:
            return self.venues[venue]
        if venue is not None and venue in tiers:
            if volume is None:
                raise ValidationError(
                    f"venue {venue!r} is tiered, and its rate needs the volume traded there"
                )
            if not math.isfinite(volume) or volume < 0.0:
                raise ValidationError(
                    f"the volume at {venue!r} must be a finite non-negative share count, "
                    f"got {volume!r}"
                )
            rate = tiers[venue][0].per_share
            for step in tiers[venue]:
                if volume >= step.threshold:
                    rate = step.per_share
            return rate
        if self.default is not None:
            return self.default
        if venue is None:
            raise ValidationError("a fill names no venue and the schedule has no default")
        listed = sorted({*self.venues, *tiers})
        raise ValidationError(
            f"venue {venue!r} is not in the fee schedule and the schedule has no default; "
            f"listed venues are {listed}"
        )

    def venue_volumes(self, orders: Iterable[Order]) -> dict[str, float]:
        """Shares executed at each tiered venue across ``orders``."""
        tiers = self.tiers or {}
        volumes = dict.fromkeys(tiers, 0.0)
        for order in orders:
            for fill in order.fills:
                if fill.venue in volumes:
                    volumes[fill.venue] += fill.quantity
        return volumes

    def fill_fee(self, fill: Fill, volumes: Mapping[str, float] | None = None) -> float:
        """The fee on one fill: its quantity at its venue's rate.

        ``volumes`` supplies the billing period's shares at each tiered venue.
        """
        volume = None if volumes is None or fill.venue is None else volumes.get(fill.venue)
        return self.per_share(fill.venue, volume) * fill.quantity

    def order_fees(
        self, order: Order, order_id: str = "", volumes: Mapping[str, float] | None = None
    ) -> float:
        """The total fee on an order's fills, each at its own venue's rate.

        ``order_id`` only labels the error when a fill cannot be priced, and
        ``volumes`` is passed through to :meth:`fill_fee`.
        """
        total = 0.0
        for index, fill in enumerate(order.fills):
            try:
                total += self.fill_fee(fill, volumes)
            except ValidationError as error:
                label = f"order {order_id!r}" if order_id else "an order"
                raise ValidationError(f"{label}, fill {index}: {error}") from None
        return total


def billing_volumes(
    schedule: FeeSchedule,
    orders: Iterable[Order],
    supplied: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """The volume each tiered venue's rate is read against.

    With nothing ``supplied`` it is the book's own shares at the venue, so the
    book is taken to be the whole billing period. A ``supplied`` volume covers
    the case where it is not: it must name every tiered venue and no other, and
    may not be less than the book's own shares there, since the period's volume
    includes the book.
    """
    book = schedule.venue_volumes(orders)
    if supplied is None:
        return book
    unknown = sorted(set(supplied) - set(book))
    if unknown:
        raise ValidationError(f"volumes were given for {unknown}, which are not tiered venues")
    missing = sorted(set(book) - set(supplied))
    if missing:
        raise ValidationError(f"no volume was given for the tiered venue(s) {missing}")
    volumes: dict[str, float] = {}
    for venue, traded in book.items():
        given = supplied[venue]
        numeric = isinstance(given, int | float) and not isinstance(given, bool)
        if not numeric or not math.isfinite(given):
            raise ValidationError(f"the volume at {venue!r} must be a finite number, got {given!r}")
        if given < traded:
            raise ValidationError(
                f"the volume at {venue!r} is {given!r} shares, less than the {traded!r} "
                "this book traded there; the billing period includes the book"
            )
        volumes[venue] = float(given)
    return volumes
