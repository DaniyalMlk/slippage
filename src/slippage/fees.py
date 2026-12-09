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

**A maker rebate replaces the fee; it is not a negative one.** Every rate here
is non-negative, as every explicit cost is across the library. ``rebates``
maps a venue to what it pays per share for liquidity added, and a fill there
that added liquidity earns that rebate *instead of* the venue's fee; one that
removed liquidity pays the fee as before. A fill at a rebate venue that does
not say which it did is refused rather than guessed, for the reason an
unlisted venue is: either guess moves the book's explicit cost by the fee plus
the rebate on that fill, and nothing in the report would show it.

**An inverted venue swaps the two sides.** Some venues pay the taker and charge
the maker, to draw marketable flow away from the maker-taker venues. A venue
named in ``inverted`` credits its rebate to a fill that removed liquidity and
charges its fee to one that added it. It must have a rebate: an inverted venue
with nothing to pay the taker is an ordinary venue, and naming it would
change nothing except the reader's understanding of the schedule.

**A rebate can be tiered as a fee can.** ``rebate_tiers`` maps a venue to
:class:`Tier` steps of rebate, read the way fee tiers are: against the shares
the venue traded over the billing period, all of them, and applying to every
share. A venue's rebate is flat or tiered, not both.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from types import MappingProxyType

from .exceptions import ValidationError
from .types import Fill, Liquidity, Order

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
    leave it ``None`` to have such a fill refused instead. ``rebates`` maps a
    venue to the per-share rebate a fill there earns by adding liquidity, in
    place of the fee; a venue may have a rebate whether its fee is flat, tiered
    or the default. ``inverted`` names the venues whose rebate goes to
    liquidity removed and whose fee is charged on liquidity added; each must
    have a rebate. ``rebate_tiers`` maps a venue to volume tiers of rebate
    instead of one rate; a venue may appear in ``rebates`` or here, not both.
    """

    venues: Mapping[str, float]
    default: float | None = None
    tiers: Mapping[str, Sequence[Tier]] | None = None
    rebates: Mapping[str, float] | None = None
    inverted: Collection[str] | None = None
    rebate_tiers: Mapping[str, Sequence[Tier]] | None = None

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
        credited: dict[str, float] = {}
        if self.rebates is not None:
            if not isinstance(self.rebates, Mapping):
                raise ValidationError(
                    f"rebates must be a mapping, got {type(self.rebates).__name__}"
                )
            for venue, value in self.rebates.items():
                credited[_venue_name(venue)] = _rate(f"the rebate at {venue!r}", value)
        rebate_tiered: dict[str, tuple[Tier, ...]] = {}
        if self.rebate_tiers is not None:
            if not isinstance(self.rebate_tiers, Mapping):
                raise ValidationError(
                    f"rebate_tiers must be a mapping, got {type(self.rebate_tiers).__name__}"
                )
            for venue, steps in self.rebate_tiers.items():
                name = _venue_name(venue)
                if name in credited:
                    raise ValidationError(
                        f"venue {name!r} has both a flat rebate and rebate tiers; "
                        "give it one or the other"
                    )
                rebate_tiered[name] = _check_tiers(name, steps)
        swapped: frozenset[str] = frozenset()
        if self.inverted is not None:
            if isinstance(self.inverted, str | bytes) or not isinstance(self.inverted, Collection):
                raise ValidationError(
                    f"inverted must be a collection of venue names, got {self.inverted!r}"
                )
            swapped = frozenset(_venue_name(venue) for venue in self.inverted)
            unpaid = sorted(swapped - set(credited) - set(rebate_tiered))
            if unpaid:
                raise ValidationError(
                    f"inverted venue(s) {unpaid} have no rebate; an inverted venue pays the "
                    "taker, so it needs a rate in rebates or rebate_tiers"
                )
        object.__setattr__(self, "inverted", swapped)
        object.__setattr__(self, "rebate_tiers", MappingProxyType(rebate_tiered))
        object.__setattr__(self, "venues", MappingProxyType(checked))
        object.__setattr__(self, "tiers", MappingProxyType(tiered))
        object.__setattr__(self, "rebates", MappingProxyType(credited))

    def __hash__(self) -> int:
        tiers = self.tiers or {}
        return hash(
            (
                tuple(sorted(self.venues.items())),
                self.default,
                tuple(sorted((venue, tuple(steps)) for venue, steps in tiers.items())),
                tuple(sorted((self.rebates or {}).items())),
                tuple(sorted(self.inverted or ())),
                tuple(
                    sorted(
                        (venue, tuple(steps)) for venue, steps in (self.rebate_tiers or {}).items()
                    )
                ),
            )
        )

    @property
    def tiered(self) -> bool:
        """Whether any venue's fee or rebate depends on the volume traded there."""
        return bool(self.tiers) or bool(self.rebate_tiers)

    def _tiered_venues(self) -> set[str]:
        return {*(self.tiers or {}), *(self.rebate_tiers or {})}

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
            return _tier_rate(venue, tiers[venue], volume)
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
        """Shares executed at each venue with fee or rebate tiers across ``orders``."""
        volumes = dict.fromkeys(sorted(self._tiered_venues()), 0.0)
        for order in orders:
            for fill in order.fills:
                if fill.venue in volumes:
                    volumes[fill.venue] += fill.quantity
        return volumes

    def rewarded(self, venue: str) -> Liquidity | None:
        """The side of the book ``venue`` pays a rebate to, or ``None`` if it pays none."""
        if venue not in (self.rebates or {}) and venue not in (self.rebate_tiers or {}):
            return None
        return Liquidity.REMOVED if venue in (self.inverted or ()) else Liquidity.ADDED

    def _earns_rebate(self, fill: Fill) -> bool:
        """Whether ``fill`` is at a rebate venue, on the side the venue pays."""
        side = None if fill.venue is None else self.rewarded(fill.venue)
        if side is None:
            return False
        if fill.liquidity is None:
            raise ValidationError(
                f"venue {fill.venue!r} pays a rebate for liquidity {side.value}, and the fill "
                "does not say whether it added liquidity or removed it"
            )
        return fill.liquidity is side

    def fill_fee(self, fill: Fill, volumes: Mapping[str, float] | None = None) -> float:
        """The fee on one fill: its quantity at its venue's rate.

        ``volumes`` supplies the billing period's shares at each tiered venue. A
        fill that earns its venue's rebate pays no fee; see :meth:`fill_rebate`.
        """
        if self._earns_rebate(fill):
            return 0.0
        volume = None if volumes is None or fill.venue is None else volumes.get(fill.venue)
        return self.per_share(fill.venue, volume) * fill.quantity

    def rebate_per_share(self, venue: str, volume: float | None = None) -> float:
        """The rebate one share earns at ``venue``, on the side the venue pays.

        ``volume`` is the shares traded at the venue over the billing period,
        read only for tiered rebates, which refuse to be priced without it.
        """
        rebates = self.rebates or {}
        if venue in rebates:
            return rebates[venue]
        steps = (self.rebate_tiers or {}).get(venue)
        if steps is None:
            return 0.0
        if volume is None:
            raise ValidationError(
                f"venue {venue!r} has rebate tiers, and its rebate needs the volume traded there"
            )
        return _tier_rate(venue, steps, volume)

    def fill_rebate(self, fill: Fill, volumes: Mapping[str, float] | None = None) -> float:
        """The rebate one fill earns: its quantity at its venue's rebate, if on the side paid.

        ``volumes`` supplies the billing period's shares at each tiered venue.
        """
        if not self._earns_rebate(fill):
            return 0.0
        assert fill.venue is not None
        volume = None if volumes is None else volumes.get(fill.venue)
        return self.rebate_per_share(fill.venue, volume) * fill.quantity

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
                raise ValidationError(f"{_label(order_id)}, fill {index}: {error}") from None
        return total

    def order_rebates(
        self, order: Order, order_id: str = "", volumes: Mapping[str, float] | None = None
    ) -> float:
        """The total rebate the schedule credits on an order's fills.

        ``order_id`` only labels the error when a fill cannot be credited, and
        ``volumes`` is passed through to :meth:`fill_rebate`.
        """
        total = 0.0
        for index, fill in enumerate(order.fills):
            try:
                total += self.fill_rebate(fill, volumes)
            except ValidationError as error:
                raise ValidationError(f"{_label(order_id)}, fill {index}: {error}") from None
        return total


def _tier_rate(venue: str, steps: Sequence[Tier], volume: float) -> float:
    """The rate of the tier ``volume`` reached, which applies to every share."""
    if not math.isfinite(volume) or volume < 0.0:
        raise ValidationError(
            f"the volume at {venue!r} must be a finite non-negative share count, got {volume!r}"
        )
    rate = steps[0].per_share
    for step in steps:
        if volume >= step.threshold:
            rate = step.per_share
    return rate


def _label(order_id: str) -> str:
    return f"order {order_id!r}" if order_id else "an order"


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
