"""A bar's published VWAP, and what it makes exact.

The ex-own benchmark subtracts an order's own notional from the bars'. Without
a published VWAP the bars' notional is an estimate built from the typical
price, so the subtraction is only as good as that estimate. With one it is the
real traded value, and the ex-own price is the other participants' VWAP to the
last few bits. These tests build the prints first and derive the bars from them,
so "the other participants' VWAP" is a number known independently of the code.
"""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import make_bar, minute

from slippage import Bar, BarSeries, Benchmark, Fill, Order, Side, own_share, score_order
from slippage.exceptions import ValidationError
from slippage.io import InputError, load_bars, write_bars

# Two one-minute bars. Each is a list of (price, quantity, own?) prints.
PRINTS: tuple[tuple[tuple[float, float, bool], ...], ...] = (
    ((100.00, 4_000, False), (100.40, 1_000, True), (99.70, 3_000, False), (100.90, 500, False)),
    ((100.80, 2_000, False), (101.10, 1_500, True), (100.20, 6_000, False), (100.60, 800, True)),
)


def bars_from_prints(*, published: bool) -> BarSeries:
    bars = []
    for n, prints in enumerate(PRINTS):
        prices = [p for p, _, _ in prints]
        volume = sum(q for _, q, _ in prints)
        vwap = sum(p * q for p, q, _ in prints) / volume
        bars.append(
            Bar(
                timestamp=minute(n),
                open=prices[0],
                high=max(prices),
                low=min(prices),
                close=prices[-1],
                volume=volume,
                vwap=vwap if published else None,
            )
        )
    return BarSeries(bars)


def own_order() -> Order:
    fills = []
    for n, prints in enumerate(PRINTS):
        for k, (price, quantity, own) in enumerate(prints):
            if own:
                at = minute(n) + timedelta(seconds=10 * (k + 1))
                fills.append(Fill(timestamp=at, quantity=quantity, price=price))
    total = sum(f.quantity for f in fills)
    return Order(
        symbol="SYM",
        side=Side.BUY,
        quantity=total,
        decision_time=minute(0),
        arrival_time=minute(0),
        fills=tuple(fills),
    )


def others_vwap() -> float:
    others = [(p, q) for prints in PRINTS for p, q, own in prints if not own]
    return sum(p * q for p, q in others) / sum(q for _, q in others)


class TestExOwnBenchmark:
    def test_with_published_vwaps_it_is_the_other_participants_vwap(self) -> None:
        series = bars_from_prints(published=True)
        score = score_order(own_order(), series, Benchmark.INTERVAL_VWAP_EX_OWN)
        assert score.benchmark_price == pytest.approx(others_vwap(), rel=1e-13, abs=0.0)

    def test_with_typical_prices_it_is_not(self) -> None:
        # The same prints, the same volumes, only the notional estimated. The
        # miss is a fact about these prints; what matters is that it is not
        # zero, so the exact row above is the published VWAP's doing.
        series = bars_from_prints(published=False)
        score = score_order(own_order(), series, Benchmark.INTERVAL_VWAP_EX_OWN)
        miss = abs(score.benchmark_price - others_vwap())
        assert miss > 1e-3

    def test_the_market_vwap_is_every_prints_vwap(self) -> None:
        series = bars_from_prints(published=True)
        every = [(p, q) for prints in PRINTS for p, q, _ in prints]
        expected = sum(p * q for p, q in every) / sum(q for _, q in every)
        score = score_order(own_order(), series, Benchmark.INTERVAL_VWAP)
        assert score.benchmark_price == pytest.approx(expected, rel=1e-13, abs=0.0)

    def test_the_market_notional_contains_the_orders_exactly(self) -> None:
        share = own_share(own_order(), bars_from_prints(published=True))
        others = sum(p * q for prints in PRINTS for p, q, own in prints if not own)
        assert share.market_notional - share.notional == pytest.approx(others, rel=1e-13, abs=0)


class TestBar:
    def test_average_price_falls_back_on_the_typical_price(self) -> None:
        bar = make_bar(0, 100.0)
        assert bar.vwap is None
        assert bar.average_price == bar.typical_price
        assert bar.notional == bar.typical_price * bar.volume

    def test_a_published_vwap_is_the_average_price_and_sets_the_notional(self) -> None:
        bar = Bar(minute(0), 100.0, 101.0, 99.0, 100.5, 2_000.0, vwap=99.25)
        assert bar.average_price == 99.25
        assert bar.notional == 99.25 * 2_000.0

    def test_twap_ignores_a_published_vwap(self) -> None:
        plain = BarSeries([make_bar(0, 100.0), make_bar(1, 101.0)])
        published = BarSeries([replace_vwap(b, b.low) for b in plain])
        assert published.twap() == plain.twap()
        assert published.vwap() != plain.vwap()

    @pytest.mark.parametrize("vwap", [98.99, 101.01, 0.0, -1.0, math.nan, math.inf])
    def test_a_vwap_outside_the_bar_or_not_a_price_is_refused(self, vwap: float) -> None:
        with pytest.raises(ValidationError, match="vwap"):
            Bar(minute(0), 100.0, 101.0, 99.0, 100.5, 2_000.0, vwap=vwap)

    @pytest.mark.parametrize("vwap", [99.0, 101.0])
    def test_the_ends_of_the_range_are_prices_that_traded(self, vwap: float) -> None:
        assert Bar(minute(0), 100.0, 101.0, 99.0, 100.5, 2_000.0, vwap=vwap).vwap == vwap

    def test_a_bar_that_traded_nothing_has_no_vwap(self) -> None:
        with pytest.raises(ValidationError, match="no volume has no average price"):
            Bar(minute(0), 100.0, 101.0, 99.0, 100.5, 0.0, vwap=100.0)

    def test_a_window_can_mix_published_and_estimated_bars(self) -> None:
        a = Bar(minute(0), 100.0, 101.0, 99.0, 100.5, 1_000.0, vwap=99.5)
        b = make_bar(1, 102.0, volume=3_000.0)
        series = BarSeries([a, b])
        expected = (99.5 * 1_000.0 + b.typical_price * 3_000.0) / 4_000.0
        assert series.vwap() == pytest.approx(expected, rel=1e-15, abs=0.0)


def replace_vwap(bar: Bar, vwap: float) -> Bar:
    return Bar(bar.timestamp, bar.open, bar.high, bar.low, bar.close, bar.volume, vwap=vwap)


class TestFiles:
    def test_published_vwaps_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "bars.csv"
        series = {"SYM": bars_from_prints(published=True)}
        write_bars(series, path)
        assert "vwap" in path.read_text().splitlines()[0]
        assert list(load_bars(path)["SYM"]) == list(series["SYM"])

    def test_a_book_without_them_writes_the_same_file_as_before(self, tmp_path: Path) -> None:
        path = tmp_path / "bars.csv"
        write_bars({"SYM": bars_from_prints(published=False)}, path)
        header = path.read_text().splitlines()[0]
        assert header == "symbol,timestamp,open,high,low,close,volume"
        assert all(bar.vwap is None for bar in load_bars(path)["SYM"])

    def test_some_bars_published_and_some_not(self, tmp_path: Path) -> None:
        path = tmp_path / "bars.csv"
        mixed = BarSeries([replace_vwap(make_bar(0, 100.0), 100.0), make_bar(1, 101.0)])
        write_bars({"SYM": mixed}, path)
        loaded = list(load_bars(path)["SYM"])
        assert [bar.vwap for bar in loaded] == [100.0, None]

    def test_a_bad_vwap_is_named_with_its_line(self, tmp_path: Path) -> None:
        path = tmp_path / "bars.csv"
        path.write_text(
            "symbol,timestamp,open,high,low,close,volume,vwap\n"
            f"SYM,{minute(0).isoformat()},100,101,99,100.5,1000,100.2\n"
            f"SYM,{minute(1).isoformat()},100,101,99,100.5,1000,105\n"
        )
        with pytest.raises(InputError, match=r"bars\.csv:3:.*vwap 105"):
            load_bars(path)


def test_the_readme_quotes_this_fixtures_figures() -> None:
    """The paragraph naming this file states its two numbers; keep them read."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    start = readme.index("Where the venue or the data vendor publishes each bar's VWAP")
    paragraph = " ".join(readme[start : readme.index("\n\n", start)].split())
    exact = score_order(
        own_order(), bars_from_prints(published=True), Benchmark.INTERVAL_VWAP_EX_OWN
    )
    rough = score_order(
        own_order(), bars_from_prints(published=False), Benchmark.INTERVAL_VWAP_EX_OWN
    )
    assert exact.benchmark_price == others_vwap()
    assert f"is {others_vwap():.4f}, the ex-own" in paragraph
    miss = rough.benchmark_price - others_vwap()
    assert f"and {miss:.2f} away from it, about {round(miss / others_vwap() * 1e4)} bps" in (
        paragraph
    )
