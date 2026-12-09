"""Rebate tiers, read the way fee tiers are.

One order, worked by hand. XNAS charges 0.0030 and pays makers 0.0020 a share,
or 0.0029 once the period's volume there reaches 1,600 shares. BATY is
inverted: it charges makers 0.0018 and pays takers 0.0010, or 0.0016 from
1,000 shares.

====  =====  =======  ===============  =====================
fill  venue  shares   liquidity        outcome
====  =====  =======  ===============  =====================
1     XNAS   1,000    added            rebate at the tier
2     XNAS     400    removed          fee 1.20
3     BATY     600    removed          rebate at the tier
4     XNAS     200    added            rebate at the tier
5     BATY     300    added            fee 0.54
====  =====  =======  ===============  =====================

XNAS traded 1,600 shares, exactly the threshold, so its makers earn 0.0029: 1,200 x 0.0029 = 3.48.
BATY traded 900, below its threshold, so its taker earns 0.0010: 0.60. Fees
1.74, rebates 4.08.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from conftest import make_bar

from slippage import FeeSchedule, Fill, Liquidity, Order, Side, Tier, billing_volumes
from slippage.cli import main
from slippage.exceptions import ValidationError
from slippage.io import InputError, load_fee_schedule, write_bars, write_orders
from slippage.report import build_report
from slippage.series import BarSeries

T0 = datetime(2026, 3, 2, 9, 30)
ADDED, REMOVED = Liquidity.ADDED, Liquidity.REMOVED
VENUES = {"XNAS": 0.0030, "BATY": 0.0018}
STEPS = {
    "XNAS": [Tier(0.0, 0.0020), Tier(1_600.0, 0.0029)],
    "BATY": [Tier(0.0, 0.0010), Tier(1_000.0, 0.0016)],
}
SCHEDULE = FeeSchedule(VENUES, rebate_tiers=STEPS, inverted={"BATY"})
BARS = {"ACME": BarSeries([make_bar(n, 20.0) for n in range(10)])}
DOCUMENT = {
    "venues": VENUES,
    "rebate_tiers": {
        venue: [[t.threshold, t.per_share] for t in steps] for venue, steps in STEPS.items()
    },
    "inverted": ["BATY"],
}


def fill(minute: int, venue: str, shares: float, liquidity: Liquidity) -> Fill:
    return Fill(
        timestamp=T0 + timedelta(minutes=minute),
        quantity=shares,
        price=20.0,
        venue=venue,
        liquidity=liquidity,
    )


def worked(removed_at_xnas: float = 400.0, side: Side = Side.BUY) -> Order:
    fills = (
        fill(1, "XNAS", 1_000.0, ADDED),
        fill(2, "XNAS", removed_at_xnas, REMOVED),
        fill(3, "BATY", 600.0, REMOVED),
        fill(4, "XNAS", 200.0, ADDED),
        fill(5, "BATY", 300.0, ADDED),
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
        volumes = SCHEDULE.venue_volumes([order])
        assert volumes == {"BATY": 900.0, "XNAS": 1_600.0}
        assert [SCHEDULE.fill_fee(f, volumes) for f in order.fills] == pytest.approx(
            [0.0, 1.20, 0.0, 0.0, 0.54], rel=1e-12, abs=0.0
        )
        assert [SCHEDULE.fill_rebate(f, volumes) for f in order.fills] == pytest.approx(
            [2.90, 0.0, 0.60, 0.58, 0.0], rel=1e-12, abs=0.0
        )
        assert SCHEDULE.order_fees(order, "", volumes) == pytest.approx(1.74, rel=1e-12, abs=0.0)
        assert SCHEDULE.order_rebates(order, "", volumes) == pytest.approx(4.08, rel=1e-12, abs=0.0)

    def test_one_share_short_of_the_tier_drops_every_shares_rebate(self) -> None:
        # 399 shares removed instead of 400 leaves XNAS at 1,599: all 1,200
        # shares added fall back to 0.0020, 1.08 less, for one share less.
        short = worked(removed_at_xnas=399.0)
        volumes = SCHEDULE.venue_volumes([short])
        assert volumes["XNAS"] == 1_599.0
        reached = SCHEDULE.order_rebates(worked(), "", SCHEDULE.venue_volumes([worked()]))
        assert reached - SCHEDULE.order_rebates(short, "", volumes) == pytest.approx(
            1.08, rel=1e-9, abs=0.0
        )

    def test_the_rate_is_read_at_the_threshold_inclusively(self) -> None:
        assert SCHEDULE.rebate_per_share("XNAS", 1_599.0) == 0.0020
        assert SCHEDULE.rebate_per_share("XNAS", 1_600.0) == 0.0029

    def test_a_tiered_rebate_without_a_volume_is_refused_and_named(self) -> None:
        with pytest.raises(ValidationError) as raised:
            SCHEDULE.order_rebates(worked(), "ORD9")
        message = str(raised.value)
        assert "order 'ORD9', fill 0" in message
        assert "rebate tiers" in message

    def test_a_venue_with_both_kinds_of_rebate_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="both a flat rebate and rebate tiers"):
            FeeSchedule(VENUES, rebates={"XNAS": 0.002}, rebate_tiers=STEPS)

    @pytest.mark.parametrize(
        "steps, message",
        [
            ([Tier(100.0, 0.002)], "must start at 0 shares"),
            ([Tier(0.0, 0.002), Tier(0.0, 0.003)], "strictly increase"),
            ([], "empty"),
        ],
    )
    def test_rebate_tiers_obey_the_fee_tiers_rules(self, steps: list[Tier], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            FeeSchedule(VENUES, rebate_tiers={"XNAS": steps})

    def test_an_inverted_venue_may_have_only_tiered_rebates(self) -> None:
        assert SCHEDULE.rewarded("BATY") is REMOVED
        assert SCHEDULE.rewarded("XNAS") is ADDED

    def test_a_schedule_with_only_rebate_tiers_is_tiered(self) -> None:
        assert SCHEDULE.tiered
        assert not FeeSchedule(VENUES, rebates={"XNAS": 0.002}).tiered

    def test_rebate_tiers_take_part_in_equality_and_hashing(self) -> None:
        again = FeeSchedule(VENUES, rebate_tiers=dict(STEPS), inverted=["BATY"])
        assert again == SCHEDULE
        assert hash(again) == hash(SCHEDULE)
        lower = FeeSchedule(
            VENUES,
            rebate_tiers={**STEPS, "XNAS": [Tier(0.0, 0.0020), Tier(1_600.0, 0.0028)]},
            inverted=["BATY"],
        )
        assert lower != SCHEDULE


class TestBillingVolumes:
    def test_a_supplied_volume_must_name_the_rebate_tiered_venues(self) -> None:
        with pytest.raises(ValidationError, match=r"tiered venue\(s\) \['BATY'\]"):
            billing_volumes(SCHEDULE, [worked()], {"XNAS": 1_600.0})

    def test_the_period_can_reach_a_tier_the_book_did_not(self) -> None:
        volumes = billing_volumes(SCHEDULE, [worked()], {"XNAS": 1_600.0, "BATY": 5_000.0})
        # BATY's taker now earns 0.0016: 0.96 instead of 0.60.
        assert SCHEDULE.order_rebates(worked(), "", volumes) == pytest.approx(
            4.44, rel=1e-12, abs=0.0
        )


class TestReport:
    @pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
    def test_the_report_reads_the_tier_the_book_reached(self, side: Side) -> None:
        total = build_report({"o": worked(side=side)}, BARS, fee_schedule=SCHEDULE).total()
        assert total.components["fees"] == pytest.approx(1.74, rel=1e-12, abs=0.0)
        assert total.components["rebates"] == pytest.approx(-4.08, rel=1e-12, abs=0.0)

    def test_the_reports_fee_volumes_reach_the_rebates(self) -> None:
        total = build_report(
            {"o": worked()},
            BARS,
            fee_schedule=SCHEDULE,
            fee_volumes={"XNAS": 1_600.0, "BATY": 5_000.0},
        ).total()
        assert total.components["rebates"] == pytest.approx(-4.44, rel=1e-12, abs=0.0)

    def test_a_fill_recording_its_own_rebate_at_a_tiered_venue_is_still_refused(self) -> None:
        # The double-counting check asks the schedule what it would credit, and
        # at a tiered venue that needs the volume; without it, the check itself
        # failed with a message about volume instead of the one it exists for.
        order = worked()
        first = order.fills[0]
        recorded = Fill(
            timestamp=first.timestamp,
            quantity=first.quantity,
            price=first.price,
            venue=first.venue,
            liquidity=first.liquidity,
            rebate=1.0,
        )
        doubled = Order(
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            decision_time=order.decision_time,
            arrival_time=order.arrival_time,
            fills=(recorded, *order.fills[1:]),
            decision_price=order.decision_price,
        )
        with pytest.raises(ValidationError, match="not both"):
            build_report({"o": doubled}, BARS, fee_schedule=SCHEDULE)


class TestFiles:
    def test_the_json_schedule_reads_rebate_tiers(self, tmp_path: Path) -> None:
        path = tmp_path / "fees.json"
        path.write_text(json.dumps(DOCUMENT), encoding="utf-8")
        assert load_fee_schedule(path) == SCHEDULE

    @pytest.mark.parametrize(
        "table, message",
        [
            ([["XNAS", 0.002]], "'rebate_tiers' must be an object"),
            ({"XNAS": [[0, 0.002, 1]]}, r"a tier in rebate_tiers at 'XNAS' is a \[threshold"),
            ({"XNAS": [[10, 0.002]]}, "must start at 0 shares"),
        ],
    )
    def test_a_bad_rebate_tiers_entry_names_the_file(
        self, tmp_path: Path, table: object, message: str
    ) -> None:
        path = tmp_path / "fees.json"
        path.write_text(json.dumps({"venues": VENUES, "rebate_tiers": table}), encoding="utf-8")
        with pytest.raises(InputError, match=message) as raised:
            load_fee_schedule(path)
        assert "fees.json" in str(raised.value)

    def test_the_tca_command_reads_rebate_tiers_end_to_end(self, tmp_path: Path) -> None:
        write_orders({"o": worked()}, tmp_path / "orders.csv", tmp_path / "fills.csv")
        write_bars(BARS, tmp_path / "bars.csv")
        (tmp_path / "fees.json").write_text(json.dumps(DOCUMENT), encoding="utf-8")
        argv = [
            "tca",
            "--json",
            "--orders", str(tmp_path / "orders.csv"),
            "--fills", str(tmp_path / "fills.csv"),
            "--bars", str(tmp_path / "bars.csv"),
            "--fee-schedule", str(tmp_path / "fees.json"),
        ]  # fmt: skip
        out = io.StringIO()
        assert main(argv, out=out) == 0
        components = json.loads(out.getvalue())["total"]["components"]
        assert components["rebates"] == pytest.approx(-4.08, rel=1e-12, abs=0.0)
        out = io.StringIO()
        volumes = ["--fee-volume", "XNAS=1600", "--fee-volume", "BATY=5000"]
        assert main([*argv, *volumes], out=out) == 0
        components = json.loads(out.getvalue())["total"]["components"]
        assert components["rebates"] == pytest.approx(-4.44, rel=1e-12, abs=0.0)
