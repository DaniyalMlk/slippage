"""Maker rebates: recorded as a credited, non-negative amount.

The worked order from ``test_shortfall`` is reused with rebates added to its
fills. Its breakdown without them is known by hand -- delay 1,000, trading 1,100,
opportunity 1,200, commission 70, fees 5, total 3,375 -- so a rebate of ``r``
must leave every implicit component alone and lower the total to ``3,375 - r``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_bar
from hypothesis import given, settings
from hypothesis import strategies as st
from test_shortfall import worked_order, worked_prices

from slippage.exceptions import ValidationError
from slippage.io import InputError, load_orders, write_orders
from slippage.report import COMPONENTS, build_report
from slippage.series import BarSeries
from slippage.shortfall import implementation_shortfall, shortfall_from_totals
from slippage.types import Fill, Order, Side


def rebated_order(side: Side = Side.BUY, first: float = 6.0, second: float = 8.0) -> Order:
    """The worked order with a rebate on each of its two fills."""
    base = worked_order(side)
    fills = tuple(
        Fill(
            timestamp=fill.timestamp,
            quantity=fill.quantity,
            price=fill.price,
            commission=fill.commission,
            rebate=rebate,
        )
        for fill, rebate in zip(base.fills, (first, second), strict=True)
    )
    return Order(
        symbol=base.symbol,
        side=base.side,
        quantity=base.quantity,
        decision_time=base.decision_time,
        arrival_time=base.arrival_time,
        fills=fills,
        decision_price=base.decision_price,
    )


class TestShortfall:
    @pytest.mark.parametrize("side", list(Side))
    def test_the_total_is_lower_by_exactly_the_rebate(self, side: Side) -> None:
        plain = implementation_shortfall(worked_order(side), fees=5.0, **worked_prices(side))
        rebated = implementation_shortfall(rebated_order(side), fees=5.0, **worked_prices(side))
        assert plain.total == pytest.approx(3_375.0)
        assert rebated.rebates == 14.0
        assert rebated.total == pytest.approx(3_361.0)
        assert rebated.explicit == pytest.approx(61.0)

    @pytest.mark.parametrize("side", list(Side))
    def test_no_implicit_component_moves(self, side: Side) -> None:
        plain = implementation_shortfall(worked_order(side), fees=5.0, **worked_prices(side))
        rebated = implementation_shortfall(rebated_order(side), fees=5.0, **worked_prices(side))
        for name in ("delay", "trading", "opportunity", "commission", "fees"):
            assert getattr(rebated, name) == getattr(plain, name), name

    @pytest.mark.parametrize("side", list(Side))
    def test_the_components_still_add_to_the_total(self, side: Side) -> None:
        rebated = implementation_shortfall(rebated_order(side), fees=5.0, **worked_prices(side))
        components = rebated.components()
        assert components["rebates"] == -14.0
        assert sum(components.values()) == pytest.approx(rebated.total, rel=1e-15, abs=0.0)
        assert sum(rebated.components_bps().values()) == pytest.approx(
            rebated.total_bps, rel=1e-15, abs=0.0
        )

    def test_explicit_cost_is_negative_when_rebates_exceed_it(self) -> None:
        """A rebate larger than commission and fees is a net credit, and says so."""
        order = rebated_order(first=50.0, second=60.0)
        rebated = implementation_shortfall(order, fees=5.0, **worked_prices(Side.BUY))
        assert rebated.explicit == pytest.approx(70.0 + 5.0 - 110.0)
        assert rebated.explicit < 0.0

    def test_no_rebate_is_a_positive_zero(self) -> None:
        """A signed zero would print as ``-0.0`` in every report on an ordinary book."""
        plain = implementation_shortfall(worked_order(), fees=5.0, **worked_prices(Side.BUY))
        assert json.dumps(plain.components()["rebates"]) == "0.0"

    def test_from_totals_takes_rebates(self) -> None:
        breakdown = shortfall_from_totals(
            side=Side.BUY,
            quantity=1_000.0,
            filled_quantity=800.0,
            executed_notional=9_600.0,
            decision_price=12.0,
            arrival_price=12.0,
            final_price=12.0,
            commission=5.0,
            rebates=2.0,
        )
        # Bought 800 at an average of exactly 12.00 against 12.00 everywhere: the
        # only costs are the commission and, credited, the rebate.
        assert breakdown.implicit == 0.0
        assert breakdown.total == 3.0

    @pytest.mark.parametrize("bad", [-1.0, float("nan"), float("-inf")])
    def test_from_totals_refuses_a_negative_rebate(self, bad: float) -> None:
        with pytest.raises(ValidationError, match="rebates must be non-negative"):
            shortfall_from_totals(
                side=Side.SELL,
                quantity=1_000.0,
                filled_quantity=800.0,
                executed_notional=9_600.0,
                decision_price=12.0,
                arrival_price=12.0,
                final_price=12.0,
                rebates=bad,
            )

    def test_a_rebate_on_nothing_executed_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="no executed shares"):
            shortfall_from_totals(
                side=Side.BUY,
                quantity=1_000.0,
                filled_quantity=0.0,
                executed_notional=0.0,
                decision_price=12.0,
                arrival_price=12.0,
                final_price=12.5,
                rebates=1.0,
            )

    @settings(max_examples=200, deadline=None)
    @given(
        rebates=st.floats(min_value=0.0, max_value=1e5),
        commission=st.floats(min_value=0.0, max_value=1e5),
        fees=st.floats(min_value=0.0, max_value=1e5),
        side=st.sampled_from(list(Side)),
    )
    def test_the_rebate_moves_only_the_total(
        self, rebates: float, commission: float, fees: float, side: Side
    ) -> None:
        arguments = {
            "side": side,
            "quantity": 1_000.0,
            "filled_quantity": 700.0,
            "executed_notional": 700.0 * 20.3,
            "decision_price": 20.0,
            "arrival_price": 20.1,
            "final_price": 20.6,
            "commission": commission,
            "fees": fees,
        }
        plain = shortfall_from_totals(**arguments)  # type: ignore[arg-type]
        rebated = shortfall_from_totals(**arguments, rebates=rebates)  # type: ignore[arg-type]
        assert rebated.implicit == plain.implicit
        assert rebated.total == pytest.approx(plain.total - rebates, rel=1e-12, abs=1e-9)


class TestReport:
    def bars(self) -> dict[str, BarSeries]:
        return {"ACME": BarSeries([make_bar(n, 50.0 + 0.1 * n) for n in range(10)])}

    def test_rebates_is_a_report_component(self) -> None:
        assert COMPONENTS[-1] == "rebates"

    def test_the_book_aggregate_credits_the_rebates(self) -> None:
        plain = build_report({"a": worked_order()}, self.bars()).total()
        rebated = build_report({"a": rebated_order()}, self.bars()).total()
        assert rebated.components["rebates"] == -14.0
        assert plain.components["rebates"] == 0.0
        assert rebated.total == pytest.approx(plain.total - 14.0)

    def test_the_json_report_carries_the_component(self) -> None:
        report = build_report({"a": rebated_order()}, self.bars()).to_dict()
        assert report["total"]["components"]["rebates"] == -14.0  # type: ignore[index]
        json.dumps(report, allow_nan=False)


class TestFiles:
    def test_rebates_round_trip_through_csv(self, tmp_path: Path) -> None:
        orders = {"a": rebated_order(), "b": worked_order(Side.SELL)}
        write_orders(orders, tmp_path / "orders.csv", tmp_path / "fills.csv")
        header = (tmp_path / "fills.csv").read_text(encoding="utf-8").splitlines()[0]
        assert header.endswith(",commission,rebate")
        back = load_orders(tmp_path / "orders.csv", tmp_path / "fills.csv")
        assert back["a"].total_rebate == 14.0
        assert back["b"].total_rebate == 0.0

    def test_a_book_without_rebates_writes_no_rebate_column(self, tmp_path: Path) -> None:
        write_orders({"a": worked_order()}, tmp_path / "orders.csv", tmp_path / "fills.csv")
        header = (tmp_path / "fills.csv").read_text(encoding="utf-8").splitlines()[0]
        assert "rebate" not in header

    def test_a_negative_rebate_in_a_file_is_refused_with_its_line(self, tmp_path: Path) -> None:
        (tmp_path / "orders.csv").write_text(
            "order_id,symbol,side,quantity,decision_time,arrival_time\n"
            "a,ACME,buy,100,2026-03-02T09:30:00,2026-03-02T09:31:00\n",
            encoding="utf-8",
        )
        (tmp_path / "fills.csv").write_text(
            "order_id,timestamp,quantity,price,rebate\na,2026-03-02T09:32:00,100,50.0,-0.2\n",
            encoding="utf-8",
        )
        with pytest.raises(InputError, match=r"fills\.csv:2: rebate must be non-negative"):
            load_orders(tmp_path / "orders.csv", tmp_path / "fills.csv")
