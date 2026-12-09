"""Inverted venues: the rebate goes to the taker and the fee to the maker.

One order, worked by hand. XNAS is maker-taker: it charges 0.0030 a share and
pays 0.0020 for liquidity added. BATY is inverted: it charges 0.0018 for
liquidity added and pays 0.0015 for liquidity removed.

====  =====  =======  ===============  ========
fill  venue  shares   liquidity        outcome
====  =====  =======  ===============  ========
1     XNAS   1,000    added            rebate 2.00, no fee
2     BATY     600    removed          rebate 0.90, no fee
3     BATY     300    added            fee 0.54
4     XNAS     500    removed          fee 1.50
====  =====  =======  ===============  ========

Fees 2.04, rebates 2.90.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from conftest import make_bar

from slippage import FeeSchedule, Fill, Liquidity, Order, Side
from slippage.cli import main
from slippage.exceptions import ValidationError
from slippage.io import InputError, load_fee_schedule, write_bars, write_orders
from slippage.report import build_report
from slippage.series import BarSeries

T0 = datetime(2026, 3, 2, 9, 30)
ADDED, REMOVED = Liquidity.ADDED, Liquidity.REMOVED
RATES = {"venues": {"XNAS": 0.0030, "BATY": 0.0018}, "rebates": {"XNAS": 0.0020, "BATY": 0.0015}}
SCHEDULE = FeeSchedule(RATES["venues"], rebates=RATES["rebates"], inverted={"BATY"})
BARS = {"ACME": BarSeries([make_bar(n, 20.0) for n in range(10)])}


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
            fill(2, "BATY", 600.0, REMOVED),
            fill(3, "BATY", 300.0, ADDED),
            fill(4, "XNAS", 500.0, REMOVED),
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
            [0.0, 0.0, 0.54, 1.50], rel=1e-12, abs=0.0
        )
        assert [SCHEDULE.fill_rebate(f) for f in order.fills] == pytest.approx(
            [2.00, 0.90, 0.0, 0.0], rel=1e-12, abs=0.0
        )
        assert SCHEDULE.order_fees(order) == pytest.approx(2.04, rel=1e-12, abs=0.0)
        assert SCHEDULE.order_rebates(order) == pytest.approx(2.90, rel=1e-12, abs=0.0)

    def test_each_venue_says_which_side_it_pays(self) -> None:
        assert SCHEDULE.rewarded("XNAS") is ADDED
        assert SCHEDULE.rewarded("BATY") is REMOVED
        assert FeeSchedule({"ARCX": 0.0025}).rewarded("ARCX") is None

    @pytest.mark.parametrize("liquidity", [ADDED, REMOVED])
    def test_inverting_a_venue_is_flipping_every_fill_there(self, liquidity: Liquidity) -> None:
        # The same venue and rates, maker-taker and inverted. Each fill is
        # priced under the inverted schedule exactly as the fill on the other
        # side of the book is priced under the maker-taker one.
        plain = FeeSchedule({"V": 0.003}, rebates={"V": 0.002})
        inverted = FeeSchedule({"V": 0.003}, rebates={"V": 0.002}, inverted=["V"])
        other = REMOVED if liquidity is ADDED else ADDED
        here, there = fill(1, "V", 700.0, liquidity), fill(1, "V", 700.0, other)
        assert inverted.fill_fee(here) == plain.fill_fee(there)
        assert inverted.fill_rebate(here) == plain.fill_rebate(there)

    def test_every_fill_pays_one_or_earns_the_other_and_never_both(self) -> None:
        for f in worked().fills:
            assert (SCHEDULE.fill_fee(f) == 0.0) != (SCHEDULE.fill_rebate(f) == 0.0)

    def test_an_unflagged_fill_at_an_inverted_venue_names_the_side_it_pays(self) -> None:
        order = worked(fill(1, "BATY", 100.0, None))
        with pytest.raises(ValidationError) as raised:
            SCHEDULE.order_rebates(order, "ORD3")
        message = str(raised.value)
        assert "order 'ORD3', fill 0" in message
        assert "liquidity removed" in message

    def test_an_inverted_venue_with_no_rebate_is_refused(self) -> None:
        with pytest.raises(ValidationError, match=r"\['ARCX'\] have no rebate"):
            FeeSchedule({"ARCX": 0.0025, "XNAS": 0.003}, rebates={"XNAS": 0.002}, inverted={"ARCX"})

    def test_a_bare_string_is_not_a_set_of_venues(self) -> None:
        # Iterating "BATY" would invert four venues called B, A, T and Y.
        with pytest.raises(ValidationError, match="collection of venue names"):
            FeeSchedule(RATES["venues"], rebates=RATES["rebates"], inverted="BATY")

    @pytest.mark.parametrize("name", ["", 7])
    def test_a_venue_name_that_is_not_a_name(self, name: object) -> None:
        with pytest.raises(ValidationError, match="non-empty string"):
            FeeSchedule({"X": 0.003}, rebates={"X": 0.002}, inverted=[name])  # type: ignore[list-item]

    def test_inversion_takes_part_in_equality_and_hashing(self) -> None:
        plain = FeeSchedule(RATES["venues"], rebates=RATES["rebates"])
        again = FeeSchedule(RATES["venues"], rebates=RATES["rebates"], inverted=["BATY"])
        assert plain != SCHEDULE
        assert again == SCHEDULE
        assert hash(again) == hash(SCHEDULE)
        assert FeeSchedule(RATES["venues"], rebates=RATES["rebates"], inverted=()) == plain

    def test_the_schedule_does_not_follow_the_set_it_was_built_from(self) -> None:
        names = {"BATY"}
        schedule = FeeSchedule(RATES["venues"], rebates=RATES["rebates"], inverted=names)
        names.add("XNAS")
        assert schedule.rewarded("XNAS") is ADDED


class TestReport:
    @pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
    def test_the_report_charges_and_credits_by_the_venues_side(self, side: Side) -> None:
        report = build_report({"o": worked(side=side)}, BARS, fee_schedule=SCHEDULE)
        components = report.total().components
        assert components["fees"] == pytest.approx(2.04, rel=1e-12, abs=0.0)
        assert components["rebates"] == pytest.approx(-2.90, rel=1e-12, abs=0.0)

    def test_reading_baty_as_maker_taker_overstates_the_book_by_99_cents(self) -> None:
        # Fill 2 loses a 0.90 rebate and pays a 1.08 fee; fill 3 stops paying
        # 0.54 and earns 0.45. Net 0.90 + 1.08 - 0.54 - 0.45 = 0.99 worse.
        plain = FeeSchedule(RATES["venues"], rebates=RATES["rebates"])
        wrong = build_report({"o": worked()}, BARS, fee_schedule=plain).total()
        right = build_report({"o": worked()}, BARS, fee_schedule=SCHEDULE).total()
        assert wrong.total - right.total == pytest.approx(0.99, rel=1e-9, abs=0.0)
        for name in ("delay", "trading", "opportunity", "commission"):
            assert wrong.components[name] == right.components[name], name


class TestFiles:
    def test_the_json_schedule_reads_inverted_venues(self, tmp_path: Path) -> None:
        path = tmp_path / "fees.json"
        path.write_text(json.dumps({**RATES, "inverted": ["BATY"]}), encoding="utf-8")
        assert load_fee_schedule(path) == SCHEDULE

    @pytest.mark.parametrize(
        "inverted, message",
        [("BATY", "'inverted' must be a list"), (["ARCX"], "have no rebate")],
    )
    def test_a_bad_inverted_entry_names_the_file(
        self, tmp_path: Path, inverted: object, message: str
    ) -> None:
        path = tmp_path / "fees.json"
        path.write_text(json.dumps({**RATES, "inverted": inverted}), encoding="utf-8")
        with pytest.raises(InputError, match=message) as raised:
            load_fee_schedule(path)
        assert "fees.json" in str(raised.value)

    def test_the_tca_command_prices_an_inverted_venue_end_to_end(self, tmp_path: Path) -> None:
        write_orders({"o": worked()}, tmp_path / "orders.csv", tmp_path / "fills.csv")
        write_bars(BARS, tmp_path / "bars.csv")
        (tmp_path / "fees.json").write_text(
            json.dumps({**RATES, "inverted": ["BATY"]}), encoding="utf-8"
        )
        out = io.StringIO()
        code = main(
            [
                "tca",
                "--json",
                "--orders", str(tmp_path / "orders.csv"),
                "--fills", str(tmp_path / "fills.csv"),
                "--bars", str(tmp_path / "bars.csv"),
                "--fee-schedule", str(tmp_path / "fees.json"),
            ],
            out=out,
        )  # fmt: skip
        assert code == 0
        components = json.loads(out.getvalue())["total"]["components"]
        assert components["fees"] == pytest.approx(2.04, rel=1e-12, abs=0.0)
        assert components["rebates"] == pytest.approx(-2.90, rel=1e-12, abs=0.0)
