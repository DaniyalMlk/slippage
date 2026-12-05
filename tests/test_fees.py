from __future__ import annotations

import io
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from slippage import FeeSchedule, Tier, billing_volumes, load_fee_schedule
from slippage.cli import main
from slippage.exceptions import ValidationError
from slippage.io import InputError, load_orders
from slippage.report import build_report
from slippage.synthetic import SyntheticBook, synthetic_book
from slippage.types import Order

VENUES = ("XNAS", "ARCX", "BATS")
RATES = {"XNAS": 0.0030, "ARCX": 0.0025, "BATS": 0.0010}


def with_venues(orders: dict[str, Order], venues: tuple[str | None, ...]) -> dict[str, Order]:
    """The same book, its fills assigned to ``venues`` in rotation."""
    out: dict[str, Order] = {}
    counter = 0
    for order_id, order in orders.items():
        fills = []
        for fill in order.fills:
            fills.append(replace(fill, venue=venues[counter % len(venues)]))
            counter += 1
        out[order_id] = replace(order, fills=tuple(fills))
    return out


@pytest.fixture(scope="module")
def book() -> SyntheticBook:
    return synthetic_book(np.random.default_rng(5), symbols=4, orders=30)


@pytest.fixture(scope="module")
def routed(book: SyntheticBook) -> dict[str, Order]:
    return with_venues(book.orders, VENUES)


class TestSchedule:
    def test_each_fill_pays_its_own_venues_rate(self, routed: dict[str, Order]) -> None:
        schedule = FeeSchedule(RATES)
        for order_id, order in routed.items():
            by_hand = 0.0
            for fill in order.fills:
                assert fill.venue is not None
                by_hand += RATES[fill.venue] * fill.quantity
            assert schedule.order_fees(order, order_id) == by_hand

    def test_the_default_prices_an_unlisted_venue_and_a_missing_one(self) -> None:
        schedule = FeeSchedule({"XNAS": 0.003}, default=0.002)
        assert schedule.per_share("XNAS") == 0.003
        assert schedule.per_share("EDGX") == 0.002
        assert schedule.per_share(None) == 0.002

    def test_a_default_alone_is_a_flat_rate(self) -> None:
        assert FeeSchedule({}, default=0.004).per_share("anything") == 0.004

    def test_an_unpriced_venue_is_refused_and_named(self) -> None:
        schedule = FeeSchedule({"XNAS": 0.003, "ARCX": 0.002})
        with pytest.raises(ValidationError, match=r"'EDGX'.*\['ARCX', 'XNAS'\]"):
            schedule.per_share("EDGX")
        with pytest.raises(ValidationError, match="names no venue"):
            schedule.per_share(None)

    def test_the_refusal_names_the_order_and_the_fill(self, routed: dict[str, Order]) -> None:
        schedule = FeeSchedule({"XNAS": 0.003})
        order_id, order, position = next(
            (oid, o, i)
            for oid, o in routed.items()
            for i, f in enumerate(o.fills)
            if f.venue != "XNAS"
        )
        with pytest.raises(ValidationError, match=rf"order '{order_id}', fill {position}: "):
            schedule.order_fees(order, order_id)

    def test_a_venue_matches_exactly(self) -> None:
        # Not case-folded: "xnas" and "XNAS" in one fills file are a data problem
        # to see, not two spellings to merge.
        with pytest.raises(ValidationError, match="'xnas'"):
            FeeSchedule({"XNAS": 0.003}).per_share("xnas")

    @pytest.mark.parametrize("rate", [-0.001, math.nan, math.inf, -math.inf, True, "0.003", None])
    def test_a_rate_that_is_not_a_non_negative_number_is_refused(self, rate: object) -> None:
        with pytest.raises(ValidationError, match="'XNAS'"):
            FeeSchedule({"XNAS": rate})  # type: ignore[dict-item]

    @pytest.mark.parametrize("rate", [-0.001, math.nan, True])
    def test_so_is_such_a_default(self, rate: object) -> None:
        with pytest.raises(ValidationError, match="default"):
            FeeSchedule({"XNAS": 0.003}, default=rate)  # type: ignore[arg-type]

    @pytest.mark.parametrize("name", ["", 3, None])
    def test_a_venue_name_must_be_a_non_empty_string(self, name: object) -> None:
        with pytest.raises(ValidationError, match="venue name"):
            FeeSchedule({name: 0.003})  # type: ignore[dict-item]

    def test_an_empty_schedule_prices_nothing_and_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="at least one venue or a default"):
            FeeSchedule({})

    def test_the_schedule_does_not_follow_the_dict_it_was_built_from(self) -> None:
        rates = {"XNAS": 0.003}
        schedule = FeeSchedule(rates)
        rates["XNAS"] = 0.5
        assert schedule.per_share("XNAS") == 0.003
        with pytest.raises(TypeError):
            schedule.venues["XNAS"] = 0.5  # type: ignore[index]

    def test_equal_schedules_are_equal_and_hash_alike(self) -> None:
        a = FeeSchedule({"XNAS": 0.003, "ARCX": 0.002}, default=0.001)
        b = FeeSchedule({"ARCX": 0.002, "XNAS": 0.003}, default=0.001)
        assert a == b
        assert hash(a) == hash(b)
        assert a != FeeSchedule({"XNAS": 0.003, "ARCX": 0.002})


class TestReport:
    def test_one_rate_everywhere_is_the_flat_fee_exactly(
        self, book: SyntheticBook, routed: dict[str, Order]
    ) -> None:
        # The schedule path and the flat path must be the same arithmetic when
        # the schedule says the same thing, to the last bit.
        flat = build_report(routed, book.bars, fees_per_share=0.002)
        scheduled = build_report(
            routed, book.bars, fee_schedule=FeeSchedule(dict.fromkeys(VENUES, 0.002))
        )
        for a, b in zip(flat.orders, scheduled.orders, strict=True):
            assert a.shortfall.fees == pytest.approx(b.shortfall.fees, rel=1e-15, abs=0.0)
            assert a.total_bps == pytest.approx(b.total_bps, rel=1e-12, abs=0.0)

    def test_the_fees_land_in_the_explicit_component_and_nowhere_else(
        self, book: SyntheticBook, routed: dict[str, Order]
    ) -> None:
        bare = build_report(routed, book.bars)
        priced = build_report(routed, book.bars, fee_schedule=FeeSchedule(RATES))
        schedule = FeeSchedule(RATES)
        for a, b in zip(bare.orders, priced.orders, strict=True):
            assert a.shortfall.fees == 0.0
            assert b.shortfall.fees == schedule.order_fees(routed[b.order_id], b.order_id)
            assert b.shortfall.implicit == a.shortfall.implicit
            assert b.shortfall.total - a.shortfall.total == pytest.approx(b.shortfall.fees)

    def test_rates_that_differ_by_venue_move_the_book(
        self, book: SyntheticBook, routed: dict[str, Order]
    ) -> None:
        cheap = FeeSchedule(dict(RATES, XNAS=0.0))
        dear = FeeSchedule(RATES)
        a = build_report(routed, book.bars, fee_schedule=cheap).total()
        b = build_report(routed, book.bars, fee_schedule=dear).total()
        xnas_shares = sum(f.quantity for o in routed.values() for f in o.fills if f.venue == "XNAS")
        assert xnas_shares > 0
        assert b.total - a.total == pytest.approx(0.003 * xnas_shares)

    def test_a_flat_rate_beside_a_schedule_is_refused(
        self, book: SyntheticBook, routed: dict[str, Order]
    ) -> None:
        with pytest.raises(ValidationError, match="not both"):
            build_report(routed, book.bars, fees_per_share=0.001, fee_schedule=FeeSchedule(RATES))

    def test_an_unpriced_venue_stops_the_report(self, book: SyntheticBook) -> None:
        # The synthetic book's fills carry no venue at all.
        with pytest.raises(ValidationError, match="names no venue"):
            build_report(book.orders, book.bars, fee_schedule=FeeSchedule(RATES))


class TestLoading:
    def write(self, tmp_path: Path, document: object) -> Path:
        path = tmp_path / "fees.json"
        path.write_text(json.dumps(document))
        return path

    def test_a_schedule_round_trips(self, tmp_path: Path) -> None:
        path = self.write(tmp_path, {"venues": RATES, "default": 0.002})
        assert load_fee_schedule(path) == FeeSchedule(RATES, default=0.002)

    def test_the_default_may_be_left_out_or_null(self, tmp_path: Path) -> None:
        assert load_fee_schedule(self.write(tmp_path, {"venues": RATES})).default is None
        assert load_fee_schedule(self.write(tmp_path, {"venues": RATES, "default": None})) == (
            FeeSchedule(RATES)
        )

    def test_a_misspelt_key_is_refused_rather_than_ignored(self, tmp_path: Path) -> None:
        path = self.write(tmp_path, {"venues": RATES, "defualt": 0.002})
        with pytest.raises(InputError, match="'defualt'"):
            load_fee_schedule(path)

    @pytest.mark.parametrize(
        ("document", "message"),
        [
            ([1, 2], "JSON object"),
            ({"venues": [0.003]}, "'venues' must be an object"),
            ({"venues": {"XNAS": -1}}, "non-negative"),
            ({}, "at least one venue"),
        ],
    )
    def test_a_bad_document_names_the_file(
        self, tmp_path: Path, document: object, message: str
    ) -> None:
        with pytest.raises(InputError, match=message) as caught:
            load_fee_schedule(self.write(tmp_path, document))
        assert "fees.json" in str(caught.value)

    def test_text_that_is_not_json_is_named_with_a_line(self, tmp_path: Path) -> None:
        path = tmp_path / "fees.json"
        path.write_text('{"venues": {\n  "XNAS": 0.003,\n}}')
        # 3.13's decoder names the trailing comma on line 2; earlier ones report
        # the closing brace that follows it on line 3. Either is a usable line.
        with pytest.raises(InputError, match=r"not valid JSON: .* at line [23]$"):
            load_fee_schedule(path)


class CommandFiles:
    """A sample book whose fills rotate across three venues, and a runner."""

    @pytest.fixture(scope="class")
    @classmethod
    def files(cls, tmp_path_factory: pytest.TempPathFactory) -> Path:
        folder = tmp_path_factory.mktemp("venues")
        assert main(["sample-data", "--out", str(folder), "--seed", "3", "--orders", "20"],
                    out=io.StringIO()) == 0  # fmt: skip
        fills = folder / "fills.csv"
        lines = fills.read_text().splitlines()
        rows = [lines[0] + ",venue"]
        rows += [f"{line},{VENUES[i % 3]}" for i, line in enumerate(lines[1:])]
        fills.write_text("\n".join(rows) + "\n")
        (folder / "fees.json").write_text(json.dumps({"venues": RATES}))
        (folder / "partial.json").write_text(json.dumps({"venues": {"XNAS": 0.003}}))
        return folder

    def tca(self, folder: Path, *extra: str) -> tuple[int, str]:
        out = io.StringIO()
        code = main(
            [
                                "tca",
                "--json",
                "--orders", str(folder / "orders.csv"),
                "--fills", str(folder / "fills.csv"),
                "--bars", str(folder / "bars.csv"),
                *extra,
            ],
            out=out,
        )  # fmt: skip
        return code, out.getvalue()


class TestCommand(CommandFiles):
    def test_the_schedule_reaches_the_report(self, files: Path) -> None:
        code, text = self.tca(files, "--fee-schedule", str(files / "fees.json"))
        assert code == 0
        rows = json.loads(text)["orders"]
        book = load_orders(files / "orders.csv", files / "fills.csv")
        schedule = FeeSchedule(RATES)
        assert len(rows) == len(book) == 20
        for row in rows:
            expected = schedule.order_fees(book[row["order_id"]])
            assert row["components"]["fees"] == pytest.approx(expected, rel=1e-12, abs=0.0)
        assert sum(row["components"]["fees"] for row in rows) > 0.0

    def test_an_unpriced_venue_is_an_error_message_and_not_a_traceback(
        self, files: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, _ = self.tca(files, "--fee-schedule", str(files / "partial.json"))
        assert code != 0
        err = capsys.readouterr().err
        assert "'ARCX'" in err or "'BATS'" in err
        assert "Traceback" not in err

    def test_the_two_fee_options_cannot_be_given_together(
        self, files: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as caught:
            self.tca(files, "--fees-per-share", "0.001", "--fee-schedule", str(files / "fees.json"))
        assert caught.value.code == 2
        assert "not allowed with" in capsys.readouterr().err


TIERS = (Tier(0, 0.0030), Tier(1_000, 0.0020), Tier(5_000, 0.0010))


class TestTiers:
    @pytest.mark.parametrize(
        ("volume", "rate"),
        [
            (0.0, 0.0030),
            (999.0, 0.0030),
            (1_000.0, 0.0020),
            (4_999.5, 0.0020),
            (5_000.0, 0.0010),
            (1e12, 0.0010),
        ],
    )
    def test_the_rate_is_the_tier_the_volume_reached(self, volume: float, rate: float) -> None:
        schedule = FeeSchedule({}, tiers={"XNAS": TIERS})
        assert schedule.per_share("XNAS", volume) == rate

    def test_the_tier_applies_to_every_share_and_not_only_those_above_it(self) -> None:
        # Exchange tiers are not marginal, so one more share can lower the bill.
        schedule = FeeSchedule({}, tiers={"XNAS": TIERS})
        below = 999 * schedule.per_share("XNAS", 999)
        above = 1_000 * schedule.per_share("XNAS", 1_000)
        assert above < below
        assert below == pytest.approx(2.997)
        assert above == pytest.approx(2.0)

    def test_a_tiered_venue_will_not_be_priced_without_its_volume(self) -> None:
        schedule = FeeSchedule({}, tiers={"XNAS": TIERS})
        with pytest.raises(ValidationError, match=r"tiered.*needs the volume"):
            schedule.per_share("XNAS")

    @pytest.mark.parametrize("volume", [-1.0, math.nan, math.inf])
    def test_a_volume_must_be_a_finite_share_count(self, volume: float) -> None:
        schedule = FeeSchedule({}, tiers={"XNAS": TIERS})
        with pytest.raises(ValidationError, match="finite non-negative share count"):
            schedule.per_share("XNAS", volume)

    def test_flat_and_tiered_venues_live_side_by_side(self) -> None:
        schedule = FeeSchedule({"ARCX": 0.0025}, default=0.004, tiers={"XNAS": TIERS})
        assert schedule.tiered
        assert schedule.per_share("ARCX", 10_000) == 0.0025
        assert schedule.per_share("EDGX") == 0.004
        assert not FeeSchedule({"ARCX": 0.0025}).tiered

    def test_a_venue_cannot_be_both_flat_and_tiered(self) -> None:
        with pytest.raises(ValidationError, match="both a flat fee and tiers"):
            FeeSchedule({"XNAS": 0.003}, tiers={"XNAS": TIERS})

    @pytest.mark.parametrize(
        ("steps", "message"),
        [
            ((), "empty"),
            ((Tier(100, 0.003),), "start at 0 shares"),
            ((Tier(0, 0.003), Tier(0, 0.002)), "strictly increase"),
            ((Tier(0, 0.003), Tier(500, 0.002), Tier(400, 0.001)), "strictly increase"),
            (((0, 0.003),), "must be Tier"),
            ("tiers", "sequence of Tier"),
        ],
    )
    def test_malformed_tiers_are_refused_and_named(self, steps: object, message: str) -> None:
        with pytest.raises(ValidationError, match=message) as caught:
            FeeSchedule({}, tiers={"XNAS": steps})  # type: ignore[dict-item]
        assert "'XNAS'" in str(caught.value)

    @pytest.mark.parametrize(
        ("threshold", "rate", "message"),
        [
            (-1, 0.003, "threshold"),
            (math.inf, 0.003, "threshold"),
            (True, 0.003, "threshold"),
            (0, -0.001, "tier's fee"),
            (0, math.nan, "tier's fee"),
        ],
    )
    def test_a_tier_checks_its_own_numbers(
        self, threshold: float, rate: float, message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            Tier(threshold, rate)

    def test_tiers_take_part_in_equality_and_hashing(self) -> None:
        a = FeeSchedule({}, tiers={"XNAS": TIERS})
        b = FeeSchedule({}, tiers={"XNAS": list(TIERS)})
        assert a == b
        assert hash(a) == hash(b)
        assert a != FeeSchedule({}, tiers={"XNAS": TIERS[:2]})


class TestBillingVolumes:
    @pytest.fixture(scope="class")
    @classmethod
    def schedule(cls) -> FeeSchedule:
        return FeeSchedule({"ARCX": 0.0025, "BATS": 0.0010}, tiers={"XNAS": TIERS})

    def test_the_book_is_the_period_unless_told_otherwise(
        self, schedule: FeeSchedule, routed: dict[str, Order]
    ) -> None:
        traded = sum(f.quantity for o in routed.values() for f in o.fills if f.venue == "XNAS")
        assert billing_volumes(schedule, routed.values()) == {"XNAS": traded}
        assert schedule.venue_volumes(routed.values()) == {"XNAS": traded}

    def test_a_supplied_volume_replaces_the_books(
        self, schedule: FeeSchedule, routed: dict[str, Order]
    ) -> None:
        assert billing_volumes(schedule, routed.values(), {"XNAS": 1e9}) == {"XNAS": 1e9}

    def test_a_period_cannot_have_traded_less_than_the_book(
        self, schedule: FeeSchedule, routed: dict[str, Order]
    ) -> None:
        with pytest.raises(ValidationError, match="includes the book"):
            billing_volumes(schedule, routed.values(), {"XNAS": 1.0})

    @pytest.mark.parametrize(
        ("supplied", "message"),
        [
            ({}, "no volume was given.*'XNAS'"),
            ({"XNAS": 1e9, "ARCX": 1e9}, r"\['ARCX'\].*not tiered"),
            ({"XNAS": math.nan}, "finite number"),
            ({"XNAS": "lots"}, "finite number"),
        ],
    )
    def test_supplied_volumes_must_name_exactly_the_tiered_venues(
        self,
        schedule: FeeSchedule,
        routed: dict[str, Order],
        supplied: dict[str, float],
        message: str,
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            billing_volumes(schedule, routed.values(), supplied)


class TestTieredReport:
    def test_the_books_volume_picks_one_tier_for_every_xnas_share(
        self, book: SyntheticBook, routed: dict[str, Order]
    ) -> None:
        schedule = FeeSchedule({"ARCX": 0.0025, "BATS": 0.0010}, tiers={"XNAS": TIERS})
        traded = schedule.venue_volumes(routed.values())["XNAS"]
        rate = schedule.per_share("XNAS", traded)
        flat = FeeSchedule({"ARCX": 0.0025, "BATS": 0.0010, "XNAS": rate})
        tiered = build_report(routed, book.bars, fee_schedule=schedule)
        equivalent = build_report(routed, book.bars, fee_schedule=flat)
        for a, b in zip(tiered.orders, equivalent.orders, strict=True):
            assert a.shortfall.fees == b.shortfall.fees

    def test_a_larger_billing_period_reaches_a_cheaper_tier(
        self, book: SyntheticBook, routed: dict[str, Order]
    ) -> None:
        schedule = FeeSchedule({"ARCX": 0.0025, "BATS": 0.0010}, tiers={"XNAS": TIERS})
        traded = schedule.venue_volumes(routed.values())["XNAS"]
        assert traded > 5_000
        # Pin the book to the top tier by its own volume, then claim a period
        # whose volume sits in the bottom tier: refused, since it is too small.
        with pytest.raises(ValidationError, match="includes the book"):
            build_report(routed, book.bars, fee_schedule=schedule, fee_volumes={"XNAS": 999})
        dear = FeeSchedule(
            {"ARCX": 0.0025, "BATS": 0.0010},
            tiers={"XNAS": (Tier(0, 0.003), Tier(10 * traded, 0.001))},
        )
        alone = build_report(routed, book.bars, fee_schedule=dear).total()
        period = build_report(
            routed, book.bars, fee_schedule=dear, fee_volumes={"XNAS": 10 * traded}
        ).total()
        assert alone.total - period.total == pytest.approx(0.002 * traded)

    def test_volumes_without_a_schedule_are_refused(self, book: SyntheticBook) -> None:
        with pytest.raises(ValidationError, match="only through a fee_schedule"):
            build_report(book.orders, book.bars, fee_volumes={"XNAS": 1.0})


class TestTieredLoading:
    def test_tiers_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "fees.json"
        path.write_text(
            json.dumps(
                {
                    "venues": {"ARCX": 0.0025},
                    "tiers": {"XNAS": [[0, 0.003], [1000, 0.002], [5000, 0.001]]},
                }
            )
        )
        assert load_fee_schedule(path) == FeeSchedule({"ARCX": 0.0025}, tiers={"XNAS": TIERS})

    @pytest.mark.parametrize(
        ("tiers", "message"),
        [
            ([], "'tiers' must be an object"),
            ({"XNAS": 0.003}, "must be a list"),
            ({"XNAS": [[0, 0.003, 1]]}, r"\[threshold, rate\] pair"),
            ({"XNAS": [[10, 0.003]]}, "start at 0 shares"),
        ],
    )
    def test_bad_tiers_name_the_file(self, tmp_path: Path, tiers: object, message: str) -> None:
        path = tmp_path / "fees.json"
        path.write_text(json.dumps({"tiers": tiers}))
        with pytest.raises(InputError, match=message) as caught:
            load_fee_schedule(path)
        assert "fees.json" in str(caught.value)


class TestTieredCommand(CommandFiles):
    def test_a_period_volume_on_the_command_line_moves_the_fees(self, files: Path) -> None:
        (files / "tiered.json").write_text(
            json.dumps(
                {
                    "venues": {"ARCX": 0.0025, "BATS": 0.0010},
                    "tiers": {"XNAS": [[0, 0.003], [1e12, 0.0]]},
                }
            )
        )
        schedule = ["--fee-schedule", str(files / "tiered.json")]
        code, alone = self.tca(files, *schedule)
        assert code == 0
        code, period = self.tca(files, *schedule, "--fee-volume", "XNAS=1e12")
        assert code == 0
        book = load_orders(files / "orders.csv", files / "fills.csv")
        xnas = sum(f.quantity for o in book.values() for f in o.fills if f.venue == "XNAS")
        assert xnas > 0
        drop = sum(r["components"]["fees"] for r in json.loads(alone)["orders"]) - sum(
            r["components"]["fees"] for r in json.loads(period)["orders"]
        )
        assert drop == pytest.approx(0.003 * xnas, rel=1e-12)

    @pytest.mark.parametrize(
        ("argument", "message"),
        [("XNAS", "VENUE=SHARES"), ("XNAS=lots", "not a number"), ("=5", "VENUE=SHARES")],
    )
    def test_a_malformed_volume_is_a_message(
        self, files: Path, capsys: pytest.CaptureFixture[str], argument: str, message: str
    ) -> None:
        code, _ = self.tca(
            files, "--fee-schedule", str(files / "fees.json"), "--fee-volume", argument
        )
        assert code != 0
        err = capsys.readouterr().err
        assert message in err
        assert "Traceback" not in err

    def test_a_venue_given_twice_is_refused(
        self, files: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, _ = self.tca(
            files,
            "--fee-schedule", str(files / "fees.json"),
            "--fee-volume", "XNAS=1", "--fee-volume", "XNAS=2",
        )  # fmt: skip
        assert code != 0
        assert "twice" in capsys.readouterr().err
