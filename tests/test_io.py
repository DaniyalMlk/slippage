from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from slippage.fees import FeeSchedule
from slippage.io import InputError, load_bars, load_orders, write_bars, write_orders
from slippage.synthetic import synthetic_book
from slippage.types import Fill, Liquidity, Order, Side

ORDERS = """order_id,symbol,side,quantity,decision_time,arrival_time,decision_price
A1,ACME,buy,1000,2026-03-02T09:30:00,2026-03-02T09:31:00,50.00
A2,ACME,S,500,2026-03-02T10:00:00,2026-03-02T10:00:00,
"""

FILLS = """order_id,timestamp,quantity,price,commission
A1,2026-03-02T09:32:00,400,50.05,4
A1,2026-03-02T09:35:00,600,50.08,
A2,2026-03-02T10:05:00,200,49.90,2
"""

BARS = """symbol,timestamp,open,high,low,close,volume
ACME,2026-03-02T09:31:00,50.02,50.06,50.00,50.04,12000
ACME,2026-03-02T09:30:00,50.00,50.03,49.98,50.02,15000
ZETA,2026-03-02T09:30:00,10.00,10.01,9.99,10.00,500
"""


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def load(tmp_path: Path, orders: str = ORDERS, fills: str = FILLS) -> dict[str, object]:
    return dict(load_orders(write(tmp_path, "o.csv", orders), write(tmp_path, "f.csv", fills)))


class TestOrders:
    def test_orders_carry_their_fills(self, tmp_path: Path) -> None:
        orders = load_orders(write(tmp_path, "o.csv", ORDERS), write(tmp_path, "f.csv", FILLS))
        a1, a2 = orders["A1"], orders["A2"]
        assert a1.side is Side.BUY
        assert a1.decision_price == 50.0
        assert a1.filled_quantity == 1_000.0
        assert a1.total_commission == 4.0
        assert a1.arrival_time == datetime(2026, 3, 2, 9, 31)
        assert a2.side is Side.SELL
        assert a2.decision_price is None
        assert a2.unfilled_quantity == 300.0

    def test_missing_column_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match=r"missing column.*arrival_time"):
            load(tmp_path, orders="order_id,symbol,side,quantity,decision_time\n")

    def test_bad_number_names_file_and_line(self, tmp_path: Path) -> None:
        bad = FILLS.replace("50.08", "fifty")
        with pytest.raises(InputError, match=r"f\.csv:3: bad price 'fifty'"):
            load(tmp_path, fills=bad)

    def test_bad_timestamp(self, tmp_path: Path) -> None:
        bad = ORDERS.replace("2026-03-02T09:31:00", "yesterday")
        with pytest.raises(InputError, match=r"o\.csv:2: bad arrival_time"):
            load(tmp_path, orders=bad)

    def test_bad_side(self, tmp_path: Path) -> None:
        bad = ORDERS.replace(",buy,", ",hold,")
        with pytest.raises(InputError, match=r"o\.csv:2: bad side 'hold'"):
            load(tmp_path, orders=bad)

    def test_overfilled_order_is_reported_with_its_id(self, tmp_path: Path) -> None:
        bad = FILLS.replace("A1,2026-03-02T09:35:00,600", "A1,2026-03-02T09:35:00,900")
        with pytest.raises(InputError, match=r"order 'A1'.*exceeds"):
            load(tmp_path, fills=bad)

    def test_negative_fill_is_reported(self, tmp_path: Path) -> None:
        bad = FILLS.replace(",400,", ",-400,")
        with pytest.raises(InputError, match=r"f\.csv:2"):
            load(tmp_path, fills=bad)

    def test_duplicate_order_id(self, tmp_path: Path) -> None:
        dup = ORDERS + "A1,ACME,buy,1,2026-03-02T09:30:00,2026-03-02T09:30:00,50\n"
        with pytest.raises(InputError, match="duplicate order_id 'A1'"):
            load(tmp_path, orders=dup)

    def test_orphan_fills_are_reported(self, tmp_path: Path) -> None:
        orphan = FILLS + "ZZ9,2026-03-02T10:05:00,1,1,0\n"
        with pytest.raises(InputError, match=r"unknown order.*ZZ9"):
            load(tmp_path, fills=orphan)

    def test_whitespace_in_header_and_cells_is_tolerated(self, tmp_path: Path) -> None:
        spaced = ORDERS.replace("order_id,symbol", "order_id , symbol").replace(
            "A2,ACME", " A2 , ACME"
        )
        orders = load(tmp_path, orders=spaced)
        assert set(orders) == {"A1", "A2"}


class TestBars:
    def test_bars_are_grouped_and_sorted(self, tmp_path: Path) -> None:
        series = load_bars(write(tmp_path, "b.csv", BARS))
        assert set(series) == {"ACME", "ZETA"}
        acme = series["ACME"]
        assert [b.timestamp.minute for b in acme] == [30, 31]
        assert acme.total_volume() == 27_000.0

    def test_inconsistent_bar_is_located(self, tmp_path: Path) -> None:
        bad = BARS.replace("50.02,50.06,50.00,50.04", "50.02,49.00,50.00,50.04")
        with pytest.raises(InputError, match=r"b\.csv:2"):
            load_bars(write(tmp_path, "b.csv", bad))

    def test_duplicate_bar_is_reported_by_symbol(self, tmp_path: Path) -> None:
        dup = BARS + "ACME,2026-03-02T09:30:00,50.00,50.03,49.98,50.02,1\n"
        with pytest.raises(InputError, match="ACME: duplicate"):
            load_bars(write(tmp_path, "b.csv", dup))


def test_round_trip_preserves_a_book_exactly(tmp_path: Path) -> None:
    book = synthetic_book(np.random.default_rng(4), symbols=3, orders=15)
    write_orders(book.orders, tmp_path / "o.csv", tmp_path / "f.csv")
    write_bars(book.bars, tmp_path / "b.csv")
    assert load_orders(tmp_path / "o.csv", tmp_path / "f.csv") == book.orders
    loaded = load_bars(tmp_path / "b.csv")
    assert {s: list(b) for s, b in loaded.items()} == {s: list(b) for s, b in book.bars.items()}


def test_round_trip_keeps_each_fills_venue(tmp_path: Path) -> None:
    """The synthetic book above puts no fill on a venue, so it cannot see one lost.

    A venue dropped on the way out comes back as ``None``, and a venue fee
    schedule without a default then refuses the whole book.
    """
    when = datetime(2026, 3, 2, 9, 31)
    order = Order(
        symbol="ACME",
        side=Side.BUY,
        quantity=300.0,
        decision_time=when,
        arrival_time=when,
        fills=(
            Fill(timestamp=when, quantity=100.0, price=50.0, venue="XNAS"),
            Fill(timestamp=when, quantity=100.0, price=50.0),
            Fill(timestamp=when, quantity=100.0, price=50.0, venue="ARCX"),
        ),
    )
    write_orders({"a": order}, tmp_path / "o.csv", tmp_path / "f.csv")
    back = load_orders(tmp_path / "o.csv", tmp_path / "f.csv")
    assert back == {"a": order}
    assert sorted(f.venue or "" for f in back["a"].fills) == ["", "ARCX", "XNAS"]
    schedule = FeeSchedule({"XNAS": 0.003, "ARCX": 0.002}, default=0.001)
    assert schedule.order_fees(back["a"]) == pytest.approx(0.6, abs=1e-12)


def test_a_book_without_venues_writes_no_venue_column(tmp_path: Path) -> None:
    book = synthetic_book(np.random.default_rng(4), symbols=1, orders=2)
    write_orders(book.orders, tmp_path / "o.csv", tmp_path / "f.csv")
    header = (tmp_path / "f.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == "order_id,timestamp,quantity,price,commission"


def test_liquidity_round_trips_and_reads_exchange_indicators(tmp_path: Path) -> None:
    when = datetime(2026, 3, 2, 9, 31)
    order = Order(
        symbol="ACME",
        side=Side.SELL,
        quantity=300.0,
        decision_time=when,
        arrival_time=when,
        fills=(
            Fill(timestamp=when, quantity=100.0, price=50.0, liquidity=Liquidity.ADDED),
            Fill(timestamp=when, quantity=100.0, price=50.0),
            Fill(timestamp=when, quantity=100.0, price=50.0, liquidity=Liquidity.REMOVED),
        ),
    )
    write_orders({"a": order}, tmp_path / "o.csv", tmp_path / "f.csv")
    header = (tmp_path / "f.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.endswith(",commission,liquidity")
    assert load_orders(tmp_path / "o.csv", tmp_path / "f.csv") == {"a": order}

    (tmp_path / "f.csv").write_text(
        "order_id,timestamp,quantity,price,liquidity\n"
        "a,2026-03-02T09:31:00,100,50,A\n"
        "a,2026-03-02T09:31:00,100,50,R\n",
        encoding="utf-8",
    )
    back = load_orders(tmp_path / "o.csv", tmp_path / "f.csv")["a"]
    assert [f.liquidity for f in back.fills] == [Liquidity.ADDED, Liquidity.REMOVED]


def test_unreadable_liquidity_is_refused_with_its_line(tmp_path: Path) -> None:
    (tmp_path / "o.csv").write_text(ORDERS, encoding="utf-8")
    (tmp_path / "f.csv").write_text(
        "order_id,timestamp,quantity,price,liquidity\na1,2026-03-02T09:32:00,400,50.05,X\n",
        encoding="utf-8",
    )
    with pytest.raises(InputError, match=r"f\.csv:2: bad liquidity 'X'"):
        load_orders(tmp_path / "o.csv", tmp_path / "f.csv")
