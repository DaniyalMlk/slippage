"""Rebates worked out from a venue schedule.

One order, worked by hand. XNAS charges 0.0030 a share and pays 0.0020 for
liquidity added; ARCX charges 0.0025 and pays nothing.

====  =====  =======  ===============  ========
fill  venue  shares   liquidity        outcome
====  =====  =======  ===============  ========
1     XNAS   1,000    added            rebate 2.00, no fee
2     XNAS     500    removed          fee 1.50
3     ARCX     400    added            fee 1.00 (no rebate there)
4     XNAS     200    added            rebate 0.40, no fee
====  =====  =======  ===============  ========

Fees 2.50, rebates 2.40.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from slippage import FeeSchedule, Fill, Liquidity, Order, Side, Tier
from slippage.exceptions import ValidationError

T0 = datetime(2026, 3, 2, 9, 30)
ADDED, REMOVED = Liquidity.ADDED, Liquidity.REMOVED
SCHEDULE = FeeSchedule({"XNAS": 0.0030, "ARCX": 0.0025}, rebates={"XNAS": 0.0020})


def fill(minute: int, venue: str | None, shares: float, liquidity: Liquidity | None) -> Fill:
    return Fill(
        timestamp=T0 + timedelta(minutes=minute),
        quantity=shares,
        price=20.0,
        venue=venue,
        liquidity=liquidity,
    )


def worked(*fills: Fill, side: Side = Side.BUY) -> Order:
    if not fills:
        fills = (
            fill(1, "XNAS", 1_000.0, ADDED),
            fill(2, "XNAS", 500.0, REMOVED),
            fill(3, "ARCX", 400.0, ADDED),
            fill(4, "XNAS", 200.0, ADDED),
        )
    return Order(
        symbol="ACME",
        side=side,
        quantity=sum(f.quantity for f in fills),
        decision_time=T0,
        arrival_time=T0,
        fills=fills,
        decision_price=20.0,
    )


class TestSchedule:
    def test_the_worked_order_by_hand(self) -> None:
        order = worked()
        assert [SCHEDULE.fill_fee(f) for f in order.fills] == pytest.approx(
            [0.0, 1.50, 1.00, 0.0], rel=1e-12, abs=0.0
        )
        assert [SCHEDULE.fill_rebate(f) for f in order.fills] == pytest.approx(
            [2.00, 0.0, 0.0, 0.40], rel=1e-12, abs=0.0
        )
        assert SCHEDULE.order_fees(order) == pytest.approx(2.50, rel=1e-12, abs=0.0)
        assert SCHEDULE.order_rebates(order) == pytest.approx(2.40, rel=1e-12, abs=0.0)

    def test_without_rebates_the_same_order_pays_every_fee(self) -> None:
        """The rebate replaces the fee: taking it out restores the XNAS fees on 1,200 shares."""
        plain = FeeSchedule({"XNAS": 0.0030, "ARCX": 0.0025})
        assert plain.order_fees(worked()) == pytest.approx(2.50 + 1_200 * 0.0030, rel=1e-12)
        assert plain.order_rebates(worked()) == 0.0

    def test_a_venue_without_a_rebate_does_not_read_liquidity(self) -> None:
        """Existing books carry no liquidity flag, and must price exactly as before."""
        order = worked(fill(1, "ARCX", 400.0, None))
        assert SCHEDULE.order_fees(order) == pytest.approx(1.00, rel=1e-12)
        assert SCHEDULE.order_rebates(order) == 0.0

    def test_an_unflagged_fill_at_a_rebate_venue_is_refused_and_named(self) -> None:
        order = worked(fill(1, "ARCX", 400.0, ADDED), fill(2, "XNAS", 100.0, None))
        for price in (SCHEDULE.order_fees, SCHEDULE.order_rebates):
            with pytest.raises(ValidationError) as raised:
                price(order, "ORD7")
            message = str(raised.value)
            assert "order 'ORD7', fill 1" in message
            assert "'XNAS'" in message
            assert "added liquidity or removed it" in message

    def test_the_default_can_be_the_fee_a_rebate_replaces(self) -> None:
        schedule = FeeSchedule({}, default=0.0030, rebates={"EDGX": 0.0032})
        order = worked(fill(1, "EDGX", 100.0, ADDED), fill(2, "EDGX", 100.0, REMOVED))
        assert schedule.order_fees(order) == pytest.approx(0.30, rel=1e-12)
        assert schedule.order_rebates(order) == pytest.approx(0.32, rel=1e-12)

    def test_a_tiered_venue_can_pay_a_rebate(self) -> None:
        schedule = FeeSchedule(
            {},
            tiers={"XNAS": [Tier(0, 0.0030), Tier(1_000, 0.0020)]},
            rebates={"XNAS": 0.0015},
        )
        order = worked(fill(1, "XNAS", 600.0, ADDED), fill(2, "XNAS", 600.0, REMOVED))
        volumes = schedule.venue_volumes([order])
        # Both fills count towards the tier, which the 1,200 shares reached.
        assert volumes == {"XNAS": 1_200.0}
        assert schedule.order_fees(order, volumes=volumes) == pytest.approx(1.20, rel=1e-12)
        assert schedule.order_rebates(order) == pytest.approx(0.90, rel=1e-12)

    @pytest.mark.parametrize("rate", [-0.002, float("nan"), "0.002", True])
    def test_a_rebate_that_is_not_a_non_negative_number_is_refused(self, rate: object) -> None:
        """A rebate is given as the amount earned, so a negative one is a sign error."""
        with pytest.raises(ValidationError, match="rebate"):
            FeeSchedule({"XNAS": 0.003}, rebates={"XNAS": rate})  # type: ignore[dict-item]

    def test_rebates_must_be_a_mapping(self) -> None:
        with pytest.raises(ValidationError, match="rebates must be a mapping"):
            FeeSchedule({"XNAS": 0.003}, rebates=[("XNAS", 0.002)])  # type: ignore[arg-type]

    def test_the_schedule_does_not_follow_the_dict_it_was_built_from(self) -> None:
        given = {"XNAS": 0.0020}
        schedule = FeeSchedule({"XNAS": 0.003}, rebates=given)
        given["XNAS"] = 1.0
        assert schedule.rebates == {"XNAS": 0.0020}

    def test_rebates_take_part_in_equality_and_hashing(self) -> None:
        one = FeeSchedule({"XNAS": 0.003}, rebates={"XNAS": 0.002})
        same = FeeSchedule({"XNAS": 0.003}, rebates={"XNAS": 0.002})
        other = FeeSchedule({"XNAS": 0.003}, rebates={"XNAS": 0.001})
        assert one == same and hash(one) == hash(same)
        assert one != other
        assert one != FeeSchedule({"XNAS": 0.003})
