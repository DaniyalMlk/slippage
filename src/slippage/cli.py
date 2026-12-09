"""The ``slippage`` command.

Four subcommands:

``tca``
    Implementation shortfall report over a book of orders read from CSV.
``schedule``
    An execution schedule: the Almgren-Chriss closed form for linear impact
    without constraints, the dynamic programme otherwise.
``frontier``
    Expected cost against risk across a range of risk aversions.
``placement``
    Rest a limit order or cross the spread, priced.
``sample-data``
    Write a synthetic book to CSV, to try ``tca`` without real data.

Every subcommand takes ``--json`` for machine-readable output. Errors in the
inputs exit with status 2 and a one-line message naming the problem, rather
than a traceback.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections.abc import Sequence
from datetime import time as dt_time
from datetime import timedelta
from pathlib import Path
from typing import NamedTuple, TextIO

import numpy as np

from . import __version__
from .adaptive import (
    AdaptiveProblem,
    LiquidityRegime,
    RegimeChain,
    adaptivity_gain,
    simulate_policy,
    solve_adaptive,
    static_schedule,
)
from .alpha import (
    forecast_objective,
    forecast_schedule,
    forecast_value,
    proportional_tilt,
)
from .basket import (
    BasketProblem,
    basket_trajectory,
    compare_to_independent,
    hedge_direction,
)
from .capacity import (
    Capacity,
    Mandate,
    UnboundedCapacityError,
    alpha_floor,
    break_even_at_horizon,
    break_even_at_participation,
    break_even_continuum,
    uniform_optimal_horizon,
)
from .exceptions import SlippageError, ValidationError
from .execution import ExecutionProblem, efficient_frontier, optimal_trajectory
from .impact import ImpactModel, LinearImpact, PowerLawImpact
from .io import load_bars, load_fee_schedule, load_orders, write_bars, write_orders
from .placement import (
    Outcome,
    Placement,
    evaluate,
    monitoring_shift,
    simulate_placement,
    terminal_probability,
)
from .report import COMPONENTS, TcaReport, build_report
from .reversion import DEFAULT_HORIZONS, reversion_profile
from .robustness import (
    continuous_regret,
    misspecification,
    robust_urgency,
    urgency_number,
    urgency_ratio,
)
from .routing import (
    Outflow,
    RoutingProblem,
    Venue,
    allocation_cost,
    exhaustive_route,
    marginal_cross,
    marginal_posted,
    proportional_allocation,
    route,
)
from .scheduling import schedule_objective, solve_schedule
from .series import BarSeries
from .shortfall import DelayBasis
from .spread import (
    Estimator,
    estimate_spread,
    score_estimators,
)
from .synthetic import synthetic_book
from .tracking import (
    TrackingFrontierPoint,
    TrackingProblem,
    compare_objectives,
    fit_volume_covariance,
    tracking_frontier,
    tracking_moments,
)
from .transient import (
    ExponentialDecay,
    PowerLawDecay,
    optimal_transient_schedule,
    residual_impact,
)
from .volume import VolumeProfile

__all__ = ["main"]


def _float_list(text: str) -> list[float]:
    try:
        return [float(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated numbers, got {text!r}"
        ) from None


def _add_problem_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("problem")
    group.add_argument("--quantity", type=float, required=True, help="shares to execute")
    group.add_argument("--horizon", type=float, required=True, help="time available")
    group.add_argument("--periods", type=int, required=True, help="number of intervals")
    group.add_argument(
        "--volatility",
        type=float,
        required=True,
        help="price volatility per square root of the horizon's time unit, in price units",
    )
    impact = parser.add_argument_group("impact, in the same time unit as the horizon")
    impact.add_argument("--gamma", type=float, default=0.0, help="permanent impact per share")
    impact.add_argument("--eta", type=float, required=True, help="temporary impact coefficient")
    impact.add_argument("--epsilon", type=float, default=0.0, help="fixed cost per share")
    impact.add_argument(
        "--beta", type=float, default=None, help="temporary impact exponent (default: linear)"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slippage", description="Transaction cost analysis and optimal execution."
    )
    # The version is read from the package rather than from installed metadata,
    # so that the answer is the same whether the copy in reach was installed
    # from a wheel, from an sdist, editable, or not installed at all.
    parser.add_argument("--version", action="version", version=f"slippage {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    tca = sub.add_parser("tca", help="implementation shortfall report over a book of orders")
    tca.add_argument(
        "--orders", type=Path, required=True, help="the order book: one target per order"
    )
    tca.add_argument("--fills", type=Path, required=True, help="the fills those orders got")
    tca.add_argument(
        "--bars",
        type=Path,
        required=True,
        help="price and volume bars, which supply the arrival and closing marks",
    )
    fees = tca.add_mutually_exclusive_group()
    fees.add_argument(
        "--fees-per-share",
        type=float,
        default=0.0,
        help="commission and exchange fees, charged on executed shares",
    )
    fees.add_argument(
        "--fee-schedule",
        type=Path,
        default=None,
        help='a JSON file of per-share fees by venue, {"venues": {...}, "default": ...}; '
        "each fill is charged at the rate of the venue it traded on, and a venue with "
        '"tiers" at the tier its volume reached; "rebates" credits a fill that added '
        "liquidity there (the fills file's liquidity column) in place of the fee, or one "
        'that removed it at a venue listed in "inverted"; "rebate_tiers" tiers a rebate '
        "as a fee is tiered",
    )
    tca.add_argument(
        "--fee-volume",
        action="append",
        default=None,
        metavar="VENUE=SHARES",
        help="the billing period's shares at a venue with fee or rebate tiers, when the book "
        "is not the whole period; repeat for each such venue. Without it the book's own "
        "shares decide the tier",
    )
    tca.add_argument(
        "--delay-basis",
        choices=[b.value for b in DelayBasis],
        default=DelayBasis.ORDER.value,
        help="which shares delay cost is charged on. A convention, not a fact: "
        "'order' charges the full target, since the whole order sat idle, and "
        "'executed' charges only what traded. Both split the same total -- only "
        "the boundary between delay and opportunity moves.",
    )
    tca.add_argument(
        "--group-by",
        choices=["symbol", "side"],
        default="symbol",
        help="which breakdown to print beside the total",
    )
    tca.add_argument(
        "--outlier-threshold",
        type=float,
        default=3.5,
        help="modified z-score above which an order is flagged. Built on the "
        "median and the MAD rather than the mean and the standard deviation, "
        "which outliers inflate until they hide themselves.",
    )
    tca.add_argument("--json", action="store_true", help="machine readable output")

    schedule = sub.add_parser("schedule", help="compute an execution schedule")
    _add_problem_arguments(schedule)
    schedule.add_argument(
        "--risk-aversion",
        type=float,
        required=True,
        help="how much variance of the unexecuted position costs, per unit of "
        "it. Zero trades at a constant rate; raising it front-loads the "
        "schedule, and the curvature it buys goes as its square root.",
    )
    schedule.add_argument(
        "--lot-size",
        type=float,
        default=None,
        help="round every trade to a multiple of this. Omitted, the schedule is continuous.",
    )
    schedule.add_argument(
        "--max-trade",
        type=_float_list,
        default=None,
        help="per-period ceiling on the trade, one value or one per period",
    )
    schedule.add_argument(
        "--min-trade",
        type=_float_list,
        default=None,
        help="per-period floor on the trade, one value or one per period",
    )
    schedule.add_argument("--json", action="store_true", help="machine readable output")

    forecast = sub.add_parser(
        "forecast",
        help="the optimal schedule under a price forecast",
        description=(
            "Solves the Almgren-Chriss problem with a per-period price forecast "
            "added. Writing the schedule as the remaining holdings makes the "
            "constraint hold by construction and the forecast term telescopes to "
            "a diagonal one, so the optimum is a tridiagonal solve rather than a "
            "search. The report leads with what the forecast is worth in basis "
            "points and what share of that a tuned proportional tilt recovers, "
            "because on a smooth forecast the answer is nearly all of it."
        ),
    )
    _add_problem_arguments(forecast)
    forecast.add_argument(
        "--risk-aversion",
        type=float,
        required=True,
        help="how much variance of the unexecuted position costs, per unit of it",
    )
    forecast.add_argument(
        "--drifts",
        type=_float_list,
        default=None,
        help="per-period expected price moves, comma separated, one per period",
    )
    forecast.add_argument(
        "--profile",
        choices=("flat", "decaying", "spike", "reversing"),
        default="decaying",
        help="a named forecast shape, used when --drifts is omitted",
    )
    forecast.add_argument(
        "--drift",
        type=float,
        default=0.02,
        help="size of the named profile, in price per share per period",
    )
    forecast.add_argument(
        "--tilt",
        type=float,
        default=0.04,
        help="strength of the proportional-tilt heuristic to compare against",
    )
    forecast.add_argument(
        "--price", type=float, default=50.0, help="share price, for the basis points"
    )
    forecast.add_argument("--json", action="store_true", help="machine readable output")

    robust = sub.add_parser(
        "robust",
        help="what getting the impact or volatility wrong costs",
        description=(
            "An Almgren-Chriss schedule sees the impact coefficient, the "
            "volatility and the risk aversion only through one combination, "
            "lambda sigma^2 / eta_tilde, so misspecification is a question about "
            "a single number. The report contrasts how wrong the cost forecast is "
            "with how wrong the trades are: the first is first order in the "
            "parameter error and the second only second order, because the "
            "schedule sits at an optimum."
        ),
    )
    _add_problem_arguments(robust)
    robust.add_argument(
        "--risk-aversion",
        type=float,
        required=True,
        help="how much variance of the unexecuted position costs, per unit of it",
    )
    robust.add_argument(
        "--factors",
        type=_float_list,
        default=[0.5, 0.8, 0.9, 1.1, 1.25, 2.0],
        help="multiples of the true urgency ratio to suppose were believed",
    )
    robust.add_argument(
        "--range",
        type=float,
        default=2.0,
        help="factor either way over which the robust schedule is hedged",
    )
    robust.add_argument("--json", action="store_true", help="machine readable output")

    frontier = sub.add_parser("frontier", help="expected cost against risk")
    _add_problem_arguments(frontier)
    frontier.add_argument(
        "--risk-aversions",
        type=_float_list,
        default=[0.0, 1e-8, 1e-7, 1e-6, 1e-5],
        help="the risk aversions to trace the frontier over, cheapest first. "
        "The default spans four decades, which is where the curve bends.",
    )
    frontier.add_argument("--json", action="store_true", help="machine readable output")

    marks = sub.add_parser(
        "markouts",
        help="post-trade mark-outs: which part of the impact came back",
        description=(
            "Splits the price move over each order's window into the part that "
            "persisted and the part that reverted. Pass --benchmark: at these "
            "horizons the market's move is larger than the impact being measured."
        ),
    )
    marks.add_argument(
        "--orders", type=Path, required=True, help="the order book: one target per order"
    )
    marks.add_argument("--fills", type=Path, required=True, help="the fills those orders got")
    marks.add_argument(
        "--bars", type=Path, required=True, help="price and volume bars, which supply the marks"
    )
    marks.add_argument(
        "--horizons",
        type=_horizon_list,
        default=list(DEFAULT_HORIZONS),
        metavar="MINUTES",
        help="comma-separated minutes after completion. Default 1,5,15,30,60.",
    )
    marks.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="bars for an index, whose move is subtracted from every mark-out",
    )
    marks.add_argument(
        "--benchmark-symbol",
        default=None,
        help="which symbol in --benchmark to use, if it holds more than one",
    )
    marks.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="how much of the benchmark's move to subtract. Defaults to 1.",
    )
    marks.add_argument("--json", action="store_true", help="machine readable output")

    liquidate = sub.add_parser(
        "basket",
        help="liquidate a basket, with the legs solved together",
        description=(
            "Reads a CSV of holdings and a covariance matrix and solves the "
            "liquidation jointly, which is not the same as solving each leg on its "
            "own: a hedged pair carries almost no risk while both legs are on, so "
            "the joint schedule keeps them on together. Reports the eigen-"
            "directions the basket is really liquidated along, and the same "
            "problem solved leg by leg for comparison."
        ),
    )
    liquidate.add_argument(
        "--holdings",
        type=Path,
        required=True,
        help="CSV with columns symbol,quantity,eta,gamma. Quantities are signed, "
        "positive long. eta and gamma are that leg's own impact coefficients.",
    )
    liquidate.add_argument(
        "--covariance",
        type=Path,
        required=True,
        help="CSV of the covariance matrix, one row per asset in the order the "
        "holdings file gives them, no header. In currency per share squared per "
        "unit of the horizon's clock.",
    )
    liquidate.add_argument(
        "--cross-impact",
        type=Path,
        default=None,
        help="CSV of the full temporary impact matrix, replacing the diagonal "
        "built from the holdings file. Trading one name moves the others, and with "
        "this the schedules couple even when the returns do not.",
    )
    liquidate.add_argument("--horizon", type=float, default=1.0, help="time available")
    liquidate.add_argument("--periods", type=int, default=20, help="number of intervals")
    liquidate.add_argument(
        "--risk-aversion",
        type=float,
        required=True,
        help="how much variance of the unexecuted position costs, per unit of it",
    )
    liquidate.add_argument(
        "--compare",
        action="store_true",
        help="also solve it leg by leg and report what the joint solution saves",
    )
    liquidate.add_argument("--json", action="store_true", help="machine readable output")

    transient = sub.add_parser(
        "transient",
        help="schedule against a decay kernel rather than a trading rate",
        description=(
            "The rate models charge for the current trading speed, so their "
            "temporary impact is gone the instant the speed is zero. A decay "
            "kernel lets it come back at a rate instead, which is what "
            "`slippage markouts` measures. The cost-minimising schedule is then a "
            "linear solve, and for an exponential kernel it comes out as a block, "
            "a constant rate, and a block."
        ),
    )
    transient.add_argument("--quantity", type=float, required=True, help="shares to execute")
    transient.add_argument("--horizon", type=float, required=True, help="time available")
    transient.add_argument("--periods", type=int, required=True, help="number of intervals")
    transient.add_argument(
        "--gamma", type=float, default=0.0, help="permanent impact, price per share"
    )
    transient.add_argument(
        "--eta", type=float, required=True, help="transient impact, price per share"
    )
    transient.add_argument(
        "--half-life",
        dest="half_life",
        type=float,
        default=None,
        help="decay half-life in the same units as --horizon",
    )
    transient.add_argument(
        "--resilience",
        type=float,
        default=None,
        help="decay rate per unit time; the same parameter as --half-life",
    )
    transient.add_argument(
        "--exponent",
        type=float,
        default=None,
        help="use a power-law kernel with this exponent, scaled by --half-life",
    )
    transient.add_argument("--json", action="store_true", help="machine readable output")

    adaptive = sub.add_parser(
        "adaptive",
        help="adapt the schedule to the liquidity regime, and price the option",
        description=(
            "Every other schedule here is fixed before the first share trades, "
            "which is right when impact and volatility are constant: nothing is "
            "revealed that the plan should depend on. This one lets liquidity "
            "switch between two regimes on a Markov chain the trader observes "
            "before trading into, and reports what reacting to it is worth "
            "against the best schedule that still has to be fixed in advance. "
            "The comparison is not against either regime's own schedule: a "
            "static trader who knows the chain's law uses the expected "
            "coefficients period by period, and beating that is the only gain "
            "adapting can claim."
        ),
    )
    adaptive.add_argument("--quantity", type=float, required=True, help="shares to execute")
    adaptive.add_argument("--horizon", type=float, required=True, help="time available")
    adaptive.add_argument("--periods", type=int, required=True, help="number of intervals")
    adaptive.add_argument(
        "--gamma", type=float, default=0.0, help="permanent impact, price per share"
    )
    adaptive.add_argument(
        "--eta",
        type=float,
        required=True,
        help="temporary impact of the liquid regime, price per share per unit time",
    )
    adaptive.add_argument(
        "--illiquid-eta",
        dest="illiquid_eta",
        type=float,
        required=True,
        help="temporary impact of the illiquid regime, in the same units",
    )
    adaptive.add_argument("--volatility", type=float, required=True, help="of the liquid regime")
    adaptive.add_argument(
        "--illiquid-volatility",
        dest="illiquid_volatility",
        type=float,
        default=None,
        help="of the illiquid regime; defaults to the liquid one's",
    )
    adaptive.add_argument(
        "--persistence",
        type=float,
        required=True,
        help=(
            "probability a regime repeats next period. Worth nothing to adapt to "
            "at either one or zero: both are perfectly predictable chains"
        ),
    )
    adaptive.add_argument(
        "--risk-aversion",
        dest="risk_aversion",
        type=float,
        default=0.0,
        help="lambda on the running variance penalty",
    )
    adaptive.add_argument(
        "--start",
        type=int,
        default=0,
        choices=(0, 1),
        help="regime the order starts in: 0 liquid, 1 illiquid",
    )
    adaptive.add_argument(
        "--draws",
        type=int,
        default=0,
        help=(
            "simulate this many regime paths and report the realised objective, "
            "which shares no arithmetic with the recursion"
        ),
    )
    adaptive.add_argument("--seed", type=int, default=0, help="seed for the simulated price paths")
    adaptive.add_argument("--json", action="store_true", help="machine readable output")

    placement = sub.add_parser(
        "placement",
        help="rest a limit order or cross the spread, priced",
        description=(
            "Prices the decision to rest a buy limit order below the mid "
            "against crossing immediately, under a Brownian mid with a drift. "
            "Three results are worth reading before the price. The fill "
            "probability is a running-minimum probability, which is exactly "
            "twice the chance of merely ending below the limit. Conditional on "
            "filling, the expected mid at the horizon is exactly the limit "
            "price, so the adverse selection cancels the whole apparent "
            "saving. And the expected cost therefore depends on the distance "
            "only through the fill probability, with the standard deviation "
            "rising in the same direction -- so there is no frontier here, and "
            "the table printed by --sweep is there to show that rather than to "
            "be optimised over."
        ),
    )
    placement.add_argument(
        "--distance",
        type=float,
        required=True,
        help="how far below the arrival mid the order rests, in price units",
    )
    placement.add_argument(
        "--horizon",
        type=float,
        required=True,
        help="how long it rests before being crossed, in the volatility's time unit",
    )
    placement.add_argument(
        "--volatility",
        type=float,
        required=True,
        help="of the mid, in price units per root time unit",
    )
    placement.add_argument(
        "--drift",
        type=float,
        default=0.0,
        help="of the mid, per time unit. Positive runs away from a buyer",
    )
    placement.add_argument(
        "--half-spread",
        dest="half_spread",
        type=float,
        default=0.0,
        help="paid when the order has to cross",
    )
    placement.add_argument(
        "--taker-fee", dest="taker_fee", type=float, default=0.0, help="paid on crossing"
    )
    placement.add_argument(
        "--maker-rebate",
        dest="maker_rebate",
        type=float,
        default=0.0,
        help="earned when the resting order fills",
    )
    placement.add_argument(
        "--sweep",
        type=float,
        nargs="+",
        default=None,
        metavar="SD",
        help="also evaluate these distances, in standard deviations of the mid",
    )
    placement.add_argument(
        "--draws",
        type=int,
        default=0,
        help=(
            "simulate this many paths and report the fill frequency, which is "
            "biased low by discrete monitoring and is reported beside the "
            "continuity-corrected formula for that reason"
        ),
    )
    placement.add_argument(
        "--steps", type=int, default=1000, help="observations per simulated path"
    )
    placement.add_argument(
        "--seed", type=int, default=0, help="seed for the simulated queue and fills"
    )
    placement.add_argument("--json", action="store_true", help="machine readable output")

    vwap = sub.add_parser(
        "vwap",
        help="tracking error against a volume-weighted benchmark, and its floor",
        description=(
            "Every other schedule here minimises cost against the arrival price, "
            "which stands still. A VWAP benchmark is built from the same prices "
            "the order trades at, so what matters is the difference between our "
            "participation and the market's -- and a schedule matching the "
            "realised volume curve would have zero tracking error on every path. "
            "Volume uncertainty is the only thing stopping it, so the report "
            "leads with the irreducible floor that uncertainty sets, which no "
            "schedule crosses."
        ),
    )
    vwap.add_argument("--quantity", type=float, required=True, help="order size in shares")
    vwap.add_argument(
        "--profile",
        type=float,
        nargs="+",
        required=True,
        metavar="W",
        help="expected share of volume in each bucket; normalised",
    )
    vwap.add_argument(
        "--dispersion",
        type=float,
        nargs="+",
        default=None,
        metavar="SD",
        help="cross-day standard deviation of each bucket's share",
    )
    vwap.add_argument(
        "--concentration",
        type=float,
        default=None,
        help="Dirichlet concentration, instead of fitting one to --dispersion",
    )
    vwap.add_argument(
        "--volatility",
        type=float,
        required=True,
        help="fractional price standard deviation over one bucket",
    )
    vwap.add_argument("--price", type=float, default=1.0, help="arrival price")
    vwap.add_argument(
        "--bucket-hours",
        dest="bucket_hours",
        type=float,
        default=1.0,
        help="bucket length in the units --eta is quoted in",
    )
    vwap.add_argument(
        "--eta", type=float, default=None, help="temporary impact, price per share per unit time"
    )
    vwap.add_argument("--gamma", type=float, default=0.0, help="permanent impact, price per share")
    vwap.add_argument(
        "--risk-aversion",
        dest="risk_aversion",
        type=float,
        nargs="+",
        default=None,
        metavar="L",
        help="weights on tracking variance; traces the frontier against --eta",
    )
    vwap.add_argument(
        "--compare",
        type=float,
        nargs="+",
        default=None,
        metavar="W",
        help="score another schedule, such as an arrival-price trajectory, against VWAP",
    )
    vwap.add_argument("--json", action="store_true", help="machine readable output")

    capacity = sub.add_parser(
        "capacity",
        help="the size at which executing the trade consumes the alpha",
        description=(
            "Reports the break-even size under both conventions in use, because "
            "they disagree about what limits capacity. Holding the horizon fixed "
            "makes cost per share linear in the size. Holding the participation "
            "rate fixed makes the temporary impact per share constant in the size, "
            "so it sets a floor on the alpha required rather than a limit on the "
            "size, and the permanent impact sets the limit. A rate whose floor is "
            "above the alpha has no capacity at any size, and no horizon rescues "
            "it, because the rate is what chose the horizon."
        ),
    )
    capacity.add_argument(
        "--alpha", type=float, required=True, help="expected gain per share, in price units"
    )
    capacity.add_argument(
        "--volume", type=float, required=True, help="volume per unit time, in shares"
    )
    capacity.add_argument(
        "--volatility",
        type=float,
        required=True,
        help="price volatility per square root of the time unit, in price units",
    )
    capacity.add_argument("--gamma", type=float, default=0.0, help="permanent impact per share")
    capacity.add_argument("--eta", type=float, required=True, help="temporary impact coefficient")
    capacity.add_argument("--epsilon", type=float, default=0.0, help="fixed cost per share")
    capacity.add_argument(
        "--horizon", type=float, default=1.0, help="the horizon to hold fixed, in time units"
    )
    capacity.add_argument(
        "--participations",
        type=_float_list,
        default=[0.02, 0.05, 0.10, 0.25],
        help="participation rates to tabulate, as fractions of volume",
    )
    capacity.add_argument(
        "--periods-per-unit-time",
        dest="periods_per_unit_time",
        type=int,
        default=390,
        help="trading intervals in one unit of time",
    )
    capacity.add_argument(
        "--risk-aversion",
        dest="risk_aversion",
        type=float,
        default=0.0,
        help="mean-variance penalty; a positive value also reports an optimal horizon",
    )
    capacity.add_argument("--json", action="store_true", help="machine readable output")

    routing = sub.add_parser(
        "route",
        help="split one order across venues with random available liquidity",
        description=(
            "Decides where to put an order: how much to cross now and how "
            "much to post at each venue, when the liquidity that arrives at "
            "each venue is random. Three results are worth reading beside "
            "the answer. A posted lot is worth the probability that it is "
            "both reached and needed, and those belong to different venues -- "
            "the per-venue table prints both. Venues are therefore ranked by "
            "their liquidity at the margin and not by their average "
            "liquidity, and the two orderings do disagree. And how far past "
            "the target to post is a question about the unwind cost alone: "
            "set --unwind-cost to zero and the answer commits more than twice "
            "the target."
        ),
    )
    routing.add_argument("--target", type=int, required=True, help="lots to buy")
    routing.add_argument(
        "--venue",
        action="append",
        default=[],
        metavar="NAME:MEAN:SUPPORT[:REBATE]",
        help=(
            "a venue whose available liquidity is geometric with this mean, "
            "truncated at this many lots. Repeat for each venue"
        ),
    )
    routing.add_argument(
        "--histogram",
        action="append",
        default=[],
        metavar="NAME:C0,C1,...[:REBATE]",
        help=(
            "a venue whose available liquidity is the empirical histogram "
            "C0,C1,... of lots observed per interval. Counts, not probabilities"
        ),
    )
    routing.add_argument(
        "--taker-cost",
        dest="taker_cost",
        type=float,
        required=True,
        help="per lot, paid on the opening cross",
    )
    routing.add_argument(
        "--sweep-cost",
        dest="sweep_cost",
        type=float,
        required=True,
        help="per lot, paid on whatever is still unfilled at the end",
    )
    routing.add_argument(
        "--unwind-cost",
        dest="unwind_cost",
        type=float,
        default=0.0,
        help="per lot, paid on an over-execution. Zero means posting everywhere is free",
    )
    routing.add_argument("--lot", type=float, default=1.0, help="shares per lot")
    routing.add_argument(
        "--radius",
        type=int,
        default=3,
        help=(
            "lots the local search may move at once. Three finds the exhaustive "
            "optimum on every instance measured; one misses about one in thirty"
        ),
    )
    routing.add_argument(
        "--exhaustive",
        action="store_true",
        help="also enumerate every allocation and report the gap, if the problem is small enough",
    )
    routing.add_argument("--json", action="store_true", help="machine readable output")

    spread = sub.add_parser(
        "spread",
        help="estimate the half-spread from bars, and see whether it means anything",
        description=(
            "Runs Roll, Corwin-Schultz and Abdi-Ranaldo over a file of bars "
            "and prints all three, because they disagree and the disagreement "
            "is the information. Each is reported with the share of windows it "
            "refused and its value before those refusals were floored at zero; "
            "an unfloored value at or below zero means the whole reported "
            "spread is the flooring. With --score it instead runs the model the "
            "estimators are derived under, where the spread is known, and "
            "reports the bias, the dispersion and the standard error of each."
        ),
    )
    spread.add_argument("--bars", type=Path, help="CSV of OHLCV bars")
    spread.add_argument("--symbol", default=None, help="which symbol, if the file holds several")
    spread.add_argument(
        "--score",
        type=float,
        default=None,
        help="score the estimators against this known spread instead, as a fraction",
    )
    spread.add_argument("--days", type=int, default=252, help="days per simulated run")
    spread.add_argument("--ticks", type=int, default=78, help="trades a day in the simulation")
    spread.add_argument("--runs", type=int, default=200, help="simulated runs to average")
    spread.add_argument(
        "--volatility", type=float, default=0.02, help="daily volatility of the efficient price"
    )
    spread.add_argument(
        "--seed", type=int, default=1000, help="seed for the bars, when they are simulated"
    )
    spread.add_argument("--json", action="store_true", help="machine readable output")

    sample = sub.add_parser("sample-data", help="write a synthetic book to CSV")
    sample.add_argument(
        "--out", type=Path, required=True, help="directory to write the three files into"
    )
    sample.add_argument("--seed", type=int, default=0, help="seed for the generated book")
    sample.add_argument("--orders", type=int, default=60, help="how many orders to write")
    sample.add_argument(
        "--symbols", type=int, default=8, help="how many symbols to spread them over"
    )
    return parser


# -- tca --------------------------------------------------------------------


def _print_report(report: TcaReport, group_by: str, threshold: float, out: TextIO) -> None:
    total = report.total()
    print(
        f"{total.orders} orders, paper notional {total.paper_notional:,.0f}, "
        f"shortfall {total.total:,.0f} ({total.total_bps:+.2f} bps)",
        file=out,
    )
    print(file=out)
    header = f"{'':<12}{'orders':>7}" + "".join(f"{c:>13}" for c in COMPONENTS) + f"{'total':>11}"
    print(header, file=out)
    print("-" * len(header), file=out)

    def line(name: str, orders: int, bps: dict[str, float], total_bps: float) -> None:
        cells = "".join(f"{bps[c]:>13.2f}" for c in COMPONENTS)
        print(f"{name:<12}{orders:>7}{cells}{total_bps:>11.2f}", file=out)

    groups = report.group_by(lambda r: r.symbol if group_by == "symbol" else r.side.value)
    for name, agg in groups.items():
        line(name, agg.orders, agg.bps(), agg.total_bps)
    print("-" * len(header), file=out)
    line("all", total.orders, total.bps(), total.total_bps)
    print("(basis points of paper notional)", file=out)

    _print_vwap_contamination(report, out)

    flagged = report.outliers(threshold)
    print(file=out)
    if not flagged:
        print(f"no outliers at a modified z-score of {threshold}", file=out)
        return
    print(f"outliers at a modified z-score of {threshold}:", file=out)
    for row, z in flagged:
        print(
            f"  {row.order_id:<10} {row.symbol:<8} {row.side.value:<4} "
            f"{row.total_bps:+9.2f} bps   z = {z:+.1f}",
            file=out,
        )


def _print_vwap_contamination(report: TcaReport, out: TextIO) -> None:
    """What the VWAP figures would be against a benchmark these orders did not set.

    Printed rather than left in the JSON because the uncorrected number is the
    one that gets read, and it is smaller by the participation rate: a book
    trading a fifth of the volume under-reports its VWAP cost by a fifth.
    """
    pairs = [
        (row.vwap_bps, row.vwap_ex_own_bps, row.benchmark_participation)
        for row in report.orders
        if row.vwap_bps is not None
        and row.vwap_ex_own_bps is not None
        and row.benchmark_participation is not None
    ]
    if not pairs:
        return
    reported = sum(value for value, _, _ in pairs) / len(pairs)
    honest = sum(value for _, value, _ in pairs) / len(pairs)
    rates = sorted(rate for _, _, rate in pairs)
    median = rates[len(rates) // 2]
    mean_rate = sum(rates) / len(rates)
    print(file=out)
    print(
        f"VWAP cost over {len(pairs)} filled order(s): {reported:+.2f} bps against the bars "
        f"as recorded\nand {honest:+.2f} against a benchmark these orders had no part in "
        "setting. Exchange volume\nincludes their own prints, so order by order the first is "
        "(1 - p) times the second, with\np the share of volume taken: a median of "
        f"{median:.1%} and a mean of {mean_rate:.1%}.",
        file=out,
    )
    # The book-level ratio is not 1 - mean(p), and saying so is the point: the
    # line above would otherwise invite arithmetic that does not hold. On the
    # shipped sample book the participation rate and the cost correlate at
    # 0.54, so the average moves further than either rate suggests.
    if honest != 0.0:
        implied = reported / honest
        if implied < 1.0 - mean_rate:
            print(
                f"The book moves by a factor of {implied:.2f} rather than "
                f"{1.0 - mean_rate:.2f}, because the orders\nthat took the most volume are "
                "the ones that cost the most.",
                file=out,
            )


def _venue_volumes(pairs: list[str]) -> dict[str, float]:
    volumes: dict[str, float] = {}
    for pair in pairs:
        venue, sep, shares = pair.partition("=")
        if not sep or not venue:
            raise ValidationError(f"--fee-volume takes VENUE=SHARES, got {pair!r}")
        if venue in volumes:
            raise ValidationError(f"--fee-volume names {venue!r} twice")
        try:
            volumes[venue] = float(shares)
        except ValueError:
            raise ValidationError(f"--fee-volume {pair!r}: {shares!r} is not a number") from None
    return volumes


def _run_tca(args: argparse.Namespace, out: TextIO) -> None:
    orders = load_orders(args.orders, args.fills)
    bars = load_bars(args.bars)
    schedule = None if args.fee_schedule is None else load_fee_schedule(args.fee_schedule)
    volumes = None if args.fee_volume is None else _venue_volumes(args.fee_volume)
    report = build_report(
        orders,
        bars,
        fees_per_share=args.fees_per_share,
        fee_schedule=schedule,
        fee_volumes=volumes,
        delay_basis=DelayBasis(args.delay_basis),
    )
    if args.json:
        json.dump(report.to_dict(), out, indent=2)
        print(file=out)
    else:
        _print_report(report, args.group_by, args.outlier_threshold, out)


# -- mark-outs ---------------------------------------------------------------


def _horizon_list(text: str) -> list[timedelta]:
    minutes = _float_list(text)
    for value in minutes:
        if value <= 0.0:
            raise argparse.ArgumentTypeError(
                f"a mark-out horizon is a positive number of minutes, got {value!r}"
            )
    return [timedelta(minutes=value) for value in minutes]


def _run_markouts(args: argparse.Namespace, out: TextIO) -> None:
    orders = load_orders(args.orders, args.fills)
    bars = load_bars(args.bars)
    benchmark: BarSeries | None = None
    if args.benchmark is not None:
        series = load_bars(args.benchmark)
        if args.benchmark_symbol is not None:
            try:
                benchmark = series[args.benchmark_symbol]
            except KeyError:
                raise ValidationError(
                    f"{args.benchmark} has no symbol {args.benchmark_symbol!r}; it has "
                    f"{', '.join(sorted(series))}"
                ) from None
        elif len(series) == 1:
            benchmark = next(iter(series.values()))
        else:
            raise ValidationError(
                f"{args.benchmark} holds {len(series)} symbols; name one with --benchmark-symbol"
            )
    profile = reversion_profile(
        orders.values(),
        bars,
        horizons=args.horizons,
        benchmark=benchmark,
        beta=args.beta,
    )
    payload: dict[str, object] = {
        "orders": profile.orders,
        "benchmark_adjusted": profile.benchmark_adjusted,
        "beta": args.beta if profile.benchmark_adjusted else None,
        "mean_realised_bps": profile.mean_realised_bps,
        "mean_impact_bps": profile.mean_impact_bps,
        "impact_standard_error": profile.impact_standard_error,
        "reverted_fraction": profile.reverted_fraction,
        "horizons": [
            {
                "minutes": point.horizon.total_seconds() / 60.0,
                "orders": point.orders,
                "mean_permanent_bps": point.mean_permanent_bps if point.orders else None,
                "standard_error": point.standard_error if point.orders else None,
                "mean_reverted_bps": point.mean_reverted_bps if point.orders else None,
                "reverted_fraction": point.reverted_fraction(profile.mean_impact_bps)
                if point.orders
                else None,
            }
            for point in profile.points
        ],
    }
    try:
        decay = profile.decay()
        payload["decay"] = {
            "half_life_seconds": decay.half_life.total_seconds(),
            "asymptote_bps": decay.asymptote_bps,
            "amplitude_bps": decay.amplitude_bps,
            "permanent_fraction": decay.permanent_fraction,
            "r_squared": decay.r_squared,
        }
    except SlippageError as refused:
        # Reported rather than raised: the curve is still worth printing when no
        # half-life can be read off it, and *why* it could not is the finding.
        payload["decay"] = None
        payload["decay_refused"] = str(refused)
    if args.json:
        json.dump(payload, out, indent=2, allow_nan=False)
        print(file=out)
        return

    adjustment = (
        f"market-adjusted at beta {args.beta:g}"
        if profile.benchmark_adjusted
        else "NOT market-adjusted"
    )
    print(
        f"Mark-outs over {profile.orders} orders, {adjustment}\n",
        file=out,
    )
    print(
        f"  realised cost against arrival   {profile.mean_realised_bps:8.2f} bps",
        file=out,
    )
    print(
        f"  impact at completion            {profile.mean_impact_bps:8.2f} bps "
        f"+/- {profile.impact_standard_error:.2f}\n",
        file=out,
    )
    print(
        f"  {'horizon':>9}  {'orders':>6}  {'persisted':>12}  {'reverted':>9}  {'of impact':>9}",
        file=out,
    )
    for point in profile.points:
        if not point.orders:
            print(
                f"  {point.horizon.total_seconds() / 60.0:7.0f}m  {0:6d}  {'no data':>12}",
                file=out,
            )
            continue
        fraction = point.reverted_fraction(profile.mean_impact_bps)
        print(
            f"  {point.horizon.total_seconds() / 60.0:7.0f}m  {point.orders:6d}  "
            f"{point.mean_permanent_bps:7.2f} +/-{point.standard_error:4.2f}  "
            f"{point.mean_reverted_bps:9.2f}  "
            f"{'--' if fraction is None else format(fraction, '9.1%')}",
            file=out,
        )
    decayed = payload["decay"]
    if isinstance(decayed, dict):
        print(
            f"\n  half-life {decayed['half_life_seconds']:.0f}s, heading for "
            f"{decayed['asymptote_bps']:.2f} bps of permanent impact "
            f"(r-squared {decayed['r_squared']:.3f})",
            file=out,
        )
    else:
        print(f"\n  no half-life: {payload['decay_refused']}", file=out)
    if not profile.benchmark_adjusted:
        print(
            "\n  No benchmark was given. Over an hour a stock's own move is tens of "
            "basis points\n  against single figures of impact, so most of the numbers "
            "above are the market's.\n  Pass --benchmark with an index series.",
            file=out,
        )


# -- schedule and frontier --------------------------------------------------


def _impact(args: argparse.Namespace) -> ImpactModel:
    if args.beta is None or args.beta == 1.0:
        return LinearImpact(gamma=args.gamma, eta=args.eta, epsilon=args.epsilon)
    return PowerLawImpact(gamma=args.gamma, eta=args.eta, beta=args.beta, epsilon=args.epsilon)


def _one_or_many(values: list[float] | None) -> float | list[float] | None:
    if values is None:
        return None
    return values[0] if len(values) == 1 else values


def _run_forecast(args: argparse.Namespace, out: TextIO) -> None:
    """The optimal schedule under a forecast, beside the blind one it beats.

    Two numbers justify the command and neither is the schedule. The saving in
    basis points says whether the forecast is worth acting on at all -- usually
    less than a tenth of one, which is a surprise. And the share a tuned
    proportional tilt recovers says whether it is worth acting on *this* way:
    nearly all of it on a smooth forecast, and much less on a sharp one, which
    is the regime where the exact solve earns its keep.
    """
    impact = _impact(args)
    if not isinstance(impact, LinearImpact):
        raise SlippageError(
            "a forecast schedule needs linear impact: the objective is quadratic "
            "in the schedule, which is what makes the optimum a linear solve "
            "rather than a search. Use the schedule command for a power law."
        )
    problem = ExecutionProblem(
        quantity=args.quantity,
        horizon=args.horizon,
        periods=args.periods,
        volatility=args.volatility,
        impact=impact,
    )
    drifts = _forecast_of(args, problem)
    result = forecast_schedule(problem, args.risk_aversion, drifts)
    blind = optimal_trajectory(problem, args.risk_aversion)
    tilted = proportional_tilt(problem, args.risk_aversion, drifts, args.tilt)
    tilt_objective = forecast_objective(problem, args.risk_aversion, tilted, drifts)

    if args.json:
        payload = {
            "quantity": problem.quantity,
            "periods": problem.periods,
            "risk_aversion": args.risk_aversion,
            "drifts": drifts,
            "trades": list(result.trajectory.trades),
            "holdings": list(result.trajectory.holdings),
            "forecast_cost": result.forecast_cost,
            "objective": result.objective,
            "blind_objective": result.blind_objective,
            "saving": result.saving,
            "saving_bps": result.saving_bps(args.price),
            "closed_form_value": forecast_value(problem, args.risk_aversion, drifts),
            "round_trips": result.round_trips,
            "worst_trade": result.worst_trade,
            "understated_fixed_cost": result.understated_fixed_cost,
            "tilt_strength": args.tilt,
            "tilt_objective": tilt_objective,
            "tilt_recovered": (result.blind_objective - tilt_objective) / result.saving
            if result.saving != 0.0
            else 0.0,
        }
        json.dump(payload, out, indent=2)
        print(file=out)
        return

    print(
        f"{problem.quantity:,.0f} shares over {problem.periods} periods, "
        f"risk aversion {args.risk_aversion:g}",
        file=out,
    )
    print(
        f"forecast saving {result.saving:,.2f} "
        f"({result.saving_bps(args.price):+.4f} bps at {args.price:g})",
        file=out,
    )
    print(file=out)
    header = f"{'period':>7}{'drift':>12}{'optimal':>14}{'blind':>14}{'shift':>12}"
    print(header, file=out)
    print("-" * len(header), file=out)
    for index, (trade, base) in enumerate(
        zip(result.trajectory.trades, blind.trades, strict=True), start=1
    ):
        print(
            f"{index:>7}{drifts[index - 1]:>12.5f}{trade:>14,.0f}"
            f"{base:>14,.0f}{trade - base:>12,.0f}",
            file=out,
        )
    print("-" * len(header), file=out)
    print(
        f"\nclosed-form value of the forecast: "
        f"{forecast_value(problem, args.risk_aversion, drifts):,.2f}"
        "  (mu' G mu / 2, no solve in it)",
        file=out,
    )
    if result.saving != 0.0:
        share = (result.blind_objective - tilt_objective) / result.saving
        print(
            f"a proportional tilt of {args.tilt:g} recovers {share:.1%} of it",
            file=out,
        )
    if result.round_trips:
        print(
            f"\nthe optimum trades backwards: worst period "
            f"{result.worst_trade:,.0f} shares. A negative rate is a different "
            "trade and not a smaller cost, so the impact model refuses to price "
            "this schedule.",
            file=out,
        )
        if result.understated_fixed_cost > 0.0:
            print(
                f"the fixed per-share cost is no longer schedule-independent; "
                f"the objective is short by {result.understated_fixed_cost:,.2f}",
                file=out,
            )


def _forecast_of(args: argparse.Namespace, problem: ExecutionProblem) -> list[float]:
    """Per-period drifts, from a file or from a named profile.

    The profiles are here because a forecast is the one input a reader is
    least likely to have in a file when trying the command, and because the
    measurements worth reproducing are stated on them.
    """
    if args.drifts is not None:
        values = [float(value) for value in args.drifts]
        if len(values) != problem.periods:
            raise SlippageError(f"--drifts has {len(values)} values for {problem.periods} periods")
        return values
    size = args.drift
    periods = problem.periods
    if args.profile == "flat":
        return [size] * periods
    if args.profile == "decaying":
        return [size * (1.0 - index / periods) for index in range(periods)]
    if args.profile == "spike":
        middle = periods // 2
        return [size if index == middle else 0.0 for index in range(periods)]
    reversal = periods // 2
    return [size if index < reversal else -size for index in range(periods)]


def _run_schedule(args: argparse.Namespace, out: TextIO) -> None:
    impact = _impact(args)
    constrained = args.max_trade is not None or args.min_trade is not None
    tau = args.horizon / args.periods
    if isinstance(impact, LinearImpact) and not constrained and args.lot_size is None:
        problem = ExecutionProblem(
            quantity=args.quantity,
            horizon=args.horizon,
            periods=args.periods,
            volatility=args.volatility,
            impact=impact,
        )
        trajectory = optimal_trajectory(problem, args.risk_aversion)
        method = "closed form"
        trades = list(trajectory.trades)
        expected, variance = trajectory.expected_cost, trajectory.variance
    else:
        lot = args.lot_size if args.lot_size is not None else args.quantity / 1000
        plan = solve_schedule(
            quantity=args.quantity,
            horizon=args.horizon,
            periods=args.periods,
            volatility=args.volatility,
            impact=impact,
            risk_aversion=args.risk_aversion,
            lot_size=lot,
            max_trade=_one_or_many(args.max_trade),
            min_trade=_one_or_many(args.min_trade),
        )
        method = f"dynamic programme, lot {lot:g}"
        trades = plan.trades
        expected = schedule_objective(impact, trades, tau, args.volatility, 0.0)
        held = args.quantity
        variance = 0.0
        for n in trades:
            held -= n
            variance += held * held
        variance *= args.volatility**2 * tau

    if args.json:
        payload = {
            "method": method,
            "trades": trades,
            "expected_cost": expected,
            "std": math.sqrt(variance),
            "objective": expected + args.risk_aversion * variance,
        }
        json.dump(payload, out, indent=2)
        print(file=out)
        return
    print(f"method: {method}", file=out)
    print(f"{'period':>6}{'start':>10}{'trade':>14}{'remaining':>14}", file=out)
    remaining = args.quantity
    for k, n in enumerate(trades):
        remaining -= n
        print(f"{k:>6}{k * tau:>10.4g}{n:>14,.0f}{max(remaining, 0.0):>14,.0f}", file=out)
    print(
        f"\nexpected cost {expected:,.0f}, standard deviation {math.sqrt(variance):,.0f}", file=out
    )


def _run_robust(args: argparse.Namespace, out: TextIO) -> None:
    """What getting the parameters wrong costs, and the schedule that hedges it.

    The headline is the contrast between two columns: the cost forecast is wrong
    to first order in the parameter error and the trades only to second, so a
    model that is badly wrong about the bill can still be very nearly right
    about the schedule.
    """
    impact = _impact(args)
    if not isinstance(impact, LinearImpact):
        raise ValidationError(
            "misspecification is defined here for linear impact only; drop --beta"
        )
    truth = ExecutionProblem(
        quantity=args.quantity,
        horizon=args.horizon,
        periods=args.periods,
        volatility=args.volatility,
        impact=impact,
    )
    ratio = urgency_ratio(truth, args.risk_aversion)
    rows = []
    for factor in args.factors:
        if factor <= 0.0:
            raise ValidationError(f"each factor must be positive, got {factor!r}")
        believed = ExecutionProblem(
            quantity=truth.quantity,
            horizon=truth.horizon,
            periods=truth.periods,
            volatility=truth.volatility * math.sqrt(factor),
            impact=impact,
        )
        got = misspecification(believed, truth, args.risk_aversion)
        limit = continuous_regret(got.believed_ratio, got.true_ratio, truth.horizon)
        rows.append((factor, got, limit))
    robust = robust_urgency(truth, args.risk_aversion, ratio / args.range, ratio * args.range)

    if args.json:
        payload = {
            "urgency_ratio": ratio,
            "urgency_number": urgency_number(truth, args.risk_aversion),
            "cases": [
                {
                    "believed_factor": factor,
                    "ratio_error": got.ratio_error,
                    "forecast_error": got.forecast_fraction,
                    "regret_fraction": got.regret_fraction,
                    "forecast_to_regret": got.forecast_to_regret,
                    "continuous_limit": limit,
                }
                for factor, got, limit in rows
            ],
            "robust": {
                "range": args.range,
                "ratio": robust.ratio,
                "worst_regret": robust.worst_regret,
                "worst_at": robust.worst_at,
                "geometric_worst": robust.geometric_worst,
                "arithmetic_worst": robust.arithmetic_worst,
            },
        }
        json.dump(payload, out, indent=2)
        print(file=out)
        return

    print(
        f"urgency ratio lambda sigma^2 / eta_tilde: {ratio:.6g} "
        f"({urgency_number(truth, args.risk_aversion):.4g} half-lives of horizon)",
        file=out,
    )
    print(
        "\nThe schedule sees the parameters only through that ratio, so a belief is one number.",
        file=out,
    )
    print(
        f"\n{'believed':>10}{'ratio err':>12}{'forecast err':>14}"
        f"{'regret':>12}{'ratio':>9}{'continuum':>12}",
        file=out,
    )
    for factor, got, limit in rows:
        ratio_text = (
            "inf" if got.forecast_to_regret == math.inf else f"{got.forecast_to_regret:.0f}"
        )
        print(
            f"{factor:>9.3g}x{got.ratio_error:>+11.2%}{got.forecast_fraction:>+14.2%}"
            f"{got.regret_fraction:>12.4%}{ratio_text:>9}{limit:>12.4%}",
            file=out,
        )
    print(
        "\nThe forecast error is first order in the parameter error and the regret is second,",
        file=out,
    )
    print(
        "so the ratio between them grows without bound as the estimate improves.",
        file=out,
    )
    print(
        f"\nOver a range of a factor of {args.range:g} either way, the urgency that "
        f"minimises the worst case",
        file=out,
    )
    print(
        f"is {robust.ratio:.6g}, above the geometric midpoint {ratio:.6g} "
        f"because the cost of being",
        file=out,
    )
    print(
        f"wrong rises with urgency. It guarantees {robust.worst_regret:.3%} against "
        f"{robust.geometric_worst:.3%} for the",
        file=out,
    )
    print(
        f"midpoint and {robust.arithmetic_worst:.3%} for the arithmetic mean of the "
        f"range; the worst case falls at",
        file=out,
    )
    print(f"a true ratio of {robust.worst_at:.6g}.", file=out)


def _run_transient(args: argparse.Namespace, out: TextIO) -> None:
    """Schedule against a decay kernel rather than against a trading rate.

    The interesting column is the saving against a constant rate, because it is
    zero at both extremes of resilience and the reason is different at each end:
    decay fast enough and the constant rate is already optimal, decay slowly
    enough and every schedule ties.
    """
    if args.half_life is not None and args.resilience is not None:
        raise SlippageError(
            "give either --half-life or --resilience, not both; they are the same "
            "parameter written two ways"
        )
    if args.half_life is None and args.resilience is None:
        raise SlippageError("the kernel needs a decay rate: pass --half-life or --resilience")
    tau = args.horizon / args.periods
    kernel: ExponentialDecay | PowerLawDecay
    if args.exponent is not None:
        if args.half_life is None:
            raise SlippageError("a power-law kernel is scaled by --half-life, not --resilience")
        kernel = PowerLawDecay(
            permanent=args.gamma,
            transient=args.eta,
            exponent=args.exponent,
            scale=args.half_life,
        )
    else:
        resilience = (
            args.resilience if args.resilience is not None else math.log(2.0) / args.half_life
        )
        kernel = ExponentialDecay(permanent=args.gamma, transient=args.eta, resilience=resilience)
    plan = optimal_transient_schedule(kernel, args.quantity, args.periods, tau)
    horizons = [multiple * tau for multiple in (0.0, 1.0, 2.0, 5.0, 10.0)]
    residual = residual_impact(kernel, list(plan.trades), tau, horizons)
    if args.json:
        payload = {
            "kernel": type(kernel).__name__,
            "instantaneous_impact_per_share": kernel.value(0.0),
            "permanent_impact_per_share": kernel.permanent,
            "trades": list(plan.trades),
            "cost": plan.cost,
            "uniform_cost": plan.uniform_cost,
            "saving": plan.saving,
            "front_load": plan.front_load,
            "residual_impact": [
                {"periods_after": multiple, "impact": value}
                for multiple, value in zip((0.0, 1.0, 2.0, 5.0, 10.0), residual, strict=True)
            ],
        }
        json.dump(payload, out, indent=2)
        print(file=out)
        return
    print(f"kernel: {type(kernel).__name__}", file=out)
    print(
        f"impact per share: {kernel.value(0.0):.6g} now, {kernel.permanent:.6g} permanent",
        file=out,
    )
    print(f"{'period':>6}{'start':>10}{'trade':>14}{'remaining':>14}", file=out)
    remaining = args.quantity
    for index, size in enumerate(plan.trades):
        remaining -= size
        print(
            f"{index:>6}{index * tau:>10.4g}{size:>14,.0f}{remaining:>14,.0f}",
            file=out,
        )
    print(
        f"\ncost {plan.cost:,.0f} against {plan.uniform_cost:,.0f} at a constant rate: "
        f"{100.0 * plan.saving:.3f}% saved, first slice {plan.front_load:.3g}x uniform",
        file=out,
    )
    print("\nimpact left after the order, in periods:", file=out)
    for multiple, value in zip((0.0, 1.0, 2.0, 5.0, 10.0), residual, strict=True):
        print(f"{multiple:>10.0f}{value:>16.6g}", file=out)


def _run_frontier(args: argparse.Namespace, out: TextIO) -> None:
    impact = _impact(args)
    if not isinstance(impact, LinearImpact):
        raise SlippageError("the frontier uses the closed form, which needs linear impact")
    problem = ExecutionProblem(
        quantity=args.quantity,
        horizon=args.horizon,
        periods=args.periods,
        volatility=args.volatility,
        impact=impact,
    )
    points = efficient_frontier(problem, args.risk_aversions)
    rows = [
        {
            "risk_aversion": lam,
            "expected_cost": t.expected_cost,
            "std": t.std,
            "half_life": None if math.isinf(t.half_life) else t.half_life,
            "first_trade": t.trades[0],
        }
        for lam, t in zip(args.risk_aversions, points, strict=True)
    ]
    if args.json:
        json.dump(rows, out, indent=2)
        print(file=out)
        return
    print(f"{'lambda':>10}{'E[cost]':>14}{'sd':>14}{'half-life':>11}{'first trade':>14}", file=out)
    for row in rows:
        half = "inf" if row["half_life"] is None else f"{row['half_life']:.3g}"
        print(
            f"{row['risk_aversion']:>10g}{row['expected_cost']:>14,.0f}{row['std']:>14,.0f}"
            f"{half:>11}{row['first_trade']:>14,.0f}",
            file=out,
        )


def _run_vwap(args: argparse.Namespace, out: TextIO) -> None:
    """Tracking error against a moving benchmark, and the part of it nobody can remove.

    The floor is the first number because it is the one that decides whether any
    of the rest is worth acting on. A schedule 2 basis points worse than optimal
    against a 20 basis point floor is inside what a desk can measure; the same 2
    against a 1 basis point floor is not.

    ``--compare`` is the number that separates two things usually lumped together.
    An arrival-price trajectory front-loads, which is the right answer to a
    different question, and scoring it here says what that answer costs when the
    benchmark is VWAP.
    """
    weights = list(args.profile)
    total = sum(weights)
    if total <= 0.0:
        raise SlippageError("the profile weights sum to zero")
    fractions = tuple(one / total for one in weights)
    dispersion: tuple[float, ...] = ()
    if args.dispersion is not None:
        if len(args.dispersion) != len(fractions):
            raise SlippageError(
                f"--dispersion has {len(args.dispersion)} entries and --profile has "
                f"{len(fractions)}"
            )
        dispersion = tuple(float(one) for one in args.dispersion)
    if args.dispersion is None and args.concentration is None:
        raise SlippageError(
            "volume uncertainty is what makes a VWAP benchmark unreachable, so it "
            "has to come from somewhere: pass --dispersion, which "
            "volume.estimate_profile measures, or --concentration directly"
        )
    profile = VolumeProfile(
        fractions=fractions,
        bucket=timedelta(hours=args.bucket_hours),
        session_open=dt_time(9, 30),
        dispersion=dispersion,
        days=0,
    )
    uncertainty = fit_volume_covariance(profile, concentration=args.concentration)
    problem = TrackingProblem(
        shares=args.quantity,
        profile=profile,
        volatility=args.volatility,
        bucket_hours=args.bucket_hours,
    )
    matched = tracking_moments(problem, problem.expected, uncertainty)

    payload: dict[str, object] = {
        "buckets": problem.buckets,
        "irreducible_bps": matched.irreducible_bps,
        "tracking_error_bps": matched.tracking_error_bps,
        "concentration": uncertainty.concentration,
        "dispersion_fit_error": uncertainty.dispersion_error,
        "schedule": [float(one) for one in problem.expected],
    }
    points: tuple[TrackingFrontierPoint, ...] = ()
    if args.risk_aversion is not None:
        if args.eta is None:
            raise SlippageError("a frontier against tracking error needs --eta")
        model = LinearImpact(gamma=args.gamma, eta=args.eta, epsilon=0.0)
        points = tracking_frontier(
            problem, uncertainty, model, args.risk_aversion, price=args.price
        )
        payload["frontier"] = [
            {
                "risk_aversion": one.risk_aversion,
                "impact_bps": one.impact_bps,
                "tracking_error_bps": one.tracking_error_bps,
                "schedule": list(one.schedule),
            }
            for one in points
        ]
    if args.compare is not None:
        if len(args.compare) != problem.buckets:
            raise SlippageError(
                f"--compare has {len(args.compare)} entries and --profile has {problem.buckets}"
            )
        comparison = compare_objectives(problem, uncertainty, args.compare)
        payload["comparison"] = {
            "vwap_schedule_error_bps": comparison.vwap_schedule_error_bps,
            "other_schedule_error_bps": comparison.other_schedule_error_bps,
            "excess_bps": comparison.excess_bps,
            "excess_over_floor": comparison.excess_over_floor,
        }

    if args.json:
        print(json.dumps(payload, indent=2), file=out)
        return

    print(f"buckets                    {problem.buckets}", file=out)
    print(f"irreducible floor          {matched.irreducible_bps:.4f} bp", file=out)
    print(f"volume-matching schedule   {matched.tracking_error_bps:.4f} bp", file=out)
    print(
        f"Dirichlet concentration    {uncertainty.concentration:.4f}"
        f"  (worst dispersion miss {uncertainty.dispersion_error:.1%})",
        file=out,
    )
    if points:
        print(file=out)
        print(f"{'lambda':>14}{'impact bp':>12}{'tracking bp':>14}", file=out)
        for point in points:
            print(
                f"{point.risk_aversion:>14.4g}{point.impact_bps:>12.4f}"
                f"{point.tracking_error_bps:>14.4f}",
                file=out,
            )
    if args.compare is not None:
        comparison = compare_objectives(problem, uncertainty, args.compare)
        print(file=out)
        print(
            f"the schedule given tracks at {comparison.other_schedule_error_bps:.4f} bp "
            f"against the volume curve's {comparison.vwap_schedule_error_bps:.4f} bp: "
            f"{comparison.excess_bps:+.4f} bp, which is "
            f"{comparison.excess_over_floor:+.2f} times the floor",
            file=out,
        )


def _run_sample(args: argparse.Namespace, out: TextIO) -> None:
    book = synthetic_book(
        np.random.default_rng(args.seed), symbols=args.symbols, orders=args.orders
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_orders(book.orders, args.out / "orders.csv", args.out / "fills.csv")
    write_bars(book.bars, args.out / "bars.csv")
    fills = sum(len(o.fills) for o in book.orders.values())
    print(
        f"wrote {len(book.orders)} orders, {fills} fills and {len(book.bars)} symbols' bars "
        f"to {args.out}",
        file=out,
    )


def _read_matrix(path: Path, size: int, name: str) -> list[list[float]]:
    """Read a square matrix of numbers, naming the line that is wrong.

    No header, one row per asset, in the order the holdings file gives them.
    Errors name the line for the same reason the rest of this interface does: a
    matrix is pasted together by hand and "row 3 has 2 entries" is different
    information from a traceback out of a dataclass.
    """
    rows: list[list[float]] = []
    for number, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = [field for field in line.replace(",", " ").split() if field]
        try:
            values = [float(field) for field in fields]
        except ValueError:
            raise SlippageError(
                f"{name}, line {number}: {line!r} is not a row of numbers"
            ) from None
        if len(values) != size:
            raise SlippageError(
                f"{name}, line {number} has {len(values)} entries for {size} assets"
            )
        rows.append(values)
    if len(rows) != size:
        raise SlippageError(f"{name} has {len(rows)} rows for {size} assets")
    return rows


def _run_basket(args: argparse.Namespace, out: TextIO) -> None:
    names: list[str] = []
    quantities: list[float] = []
    etas: list[float] = []
    gammas: list[float] = []
    with args.holdings.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"symbol", "quantity", "eta", "gamma"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SlippageError(f"the holdings file is missing {', '.join(sorted(missing))}")
        for number, row in enumerate(reader, start=2):
            try:
                quantities.append(float(row["quantity"]))
                etas.append(float(row["eta"]))
                gammas.append(float(row["gamma"]))
            except (TypeError, ValueError):
                raise SlippageError(
                    f"the holdings file, line {number}: a number is missing or unreadable"
                ) from None
            names.append(str(row["symbol"]))
    if not names:
        raise SlippageError("the holdings file has no rows in it")
    size = len(names)
    covariance = _read_matrix(args.covariance, size, "the covariance file")
    if args.cross_impact is not None:
        temporary = _read_matrix(args.cross_impact, size, "the cross-impact file")
    else:
        temporary = [
            [etas[row] if row == column else 0.0 for column in range(size)] for row in range(size)
        ]
    permanent = [
        [gammas[row] if row == column else 0.0 for column in range(size)] for row in range(size)
    ]
    problem = BasketProblem(
        holdings=tuple(quantities),
        temporary=tuple(tuple(row) for row in temporary),
        permanent=tuple(tuple(row) for row in permanent),
        covariance=tuple(tuple(row) for row in covariance),
        horizon=args.horizon,
        periods=args.periods,
        names=tuple(names),
    )
    solved = basket_trajectory(problem, args.risk_aversion)
    payload: dict[str, object] = {
        "assets": list(solved.names),
        "risk_aversion": args.risk_aversion,
        "expected_cost": solved.expected_cost,
        "std": solved.std,
        "objective": solved.objective,
        "directions": [
            {
                "risk_per_impact": one.risk_per_impact,
                "kappa": one.kappa,
                "half_life": None if math.isinf(one.half_life) else one.half_life,
                "weights": list(one.weights),
            }
            for one in solved.directions
        ],
        "holdings": [list(row) for row in solved.holdings],
    }
    comparison = None
    if args.compare:
        comparison = compare_to_independent(problem, args.risk_aversion)
        payload["independent"] = {
            "expected_cost": comparison.independent.expected_cost,
            "std": comparison.independent.std,
            "objective": comparison.independent.objective,
        }
        payload["objective_saving"] = comparison.objective_saving
        payload["peak_risk_ratio"] = comparison.peak_risk_ratio
        try:
            payload["exposure_ratio"] = comparison.exposure_ratio()
            payload["hedge_direction"] = list(hedge_direction(problem))
        except ValidationError as refusal:
            # Not an error: on a symmetric basket both schedules keep the hedge
            # exactly and the ratio is one rounding error over another. Saying so
            # is more useful than printing a number that means nothing.
            payload["exposure_ratio"] = None
            payload["exposure_note"] = str(refusal)
    if args.json:
        json.dump(payload, out, indent=2)
        print(file=out)
        return
    print(
        f"{size} assets over {args.periods} intervals, risk aversion {args.risk_aversion:g}\n",
        file=out,
    )
    print(f"expected cost {solved.expected_cost:,.0f}   sd {solved.std:,.0f}", file=out)
    print(f"{'direction':>32}{'risk/impact':>14}{'half-life':>12}", file=out)
    for one in solved.directions:
        weights = " ".join(f"{value:+.3f}" for value in one.weights)
        half = "inf" if math.isinf(one.half_life) else f"{one.half_life:.3g}"
        print(f"{weights:>32}{one.risk_per_impact:>14.4g}{half:>12}", file=out)
    print(
        "\nA basket is liquidated along these directions, each at its own pace. "
        "The riskiest per unit of impact is worked off first; a direction with "
        "little risk in it is cheap to hold and is left until the end, which is "
        "why a hedged pair comes off as a pair.",
        file=out,
    )
    if comparison is not None:
        print(
            f"\nSolved leg by leg the cost is "
            f"{comparison.independent.expected_cost:,.0f} against "
            f"{solved.expected_cost:,.0f}, and the joint solution improves on the "
            f"whole objective by {comparison.objective_saving:.2%}.",
            file=out,
        )
        try:
            print(
                f"At its worst the leg-by-leg schedule leaves "
                f"{comparison.exposure_ratio():.1f} times as much exposure along "
                f"the direction the basket starts flat in, which is the part the "
                f"totals do not show.",
                file=out,
            )
        except ValidationError as refusal:
            print(str(refusal), file=out)
        print(
            f"Its peak one-interval variance is {comparison.peak_risk_ratio:.2f} "
            f"times the joint solution's: below one means the joint schedule is "
            f"deliberately the riskier one moment to moment, because a hedged "
            f"basket is cheap to hold and the optimal schedule holds it longer.",
            file=out,
        )


def _run_adaptive(args: argparse.Namespace, out: TextIO) -> None:
    """Price the option to react, against the best schedule that cannot.

    The number to read is the saving, and it is zero at both ends of the
    persistence range for the same underlying reason: a chain that never moves
    and a chain that strictly alternates are both perfectly predictable, and a
    static schedule can use either. Only uncertainty is worth reacting to.
    """
    if not 0.0 <= args.persistence <= 1.0:
        raise SlippageError(f"--persistence is a probability, got {args.persistence!r}")
    leave = 1.0 - args.persistence
    liquid = LiquidityRegime(
        impact=LinearImpact(gamma=args.gamma, eta=args.eta),
        volatility=args.volatility,
        label="liquid",
    )
    illiquid = LiquidityRegime(
        impact=LinearImpact(gamma=args.gamma, eta=args.illiquid_eta),
        volatility=(
            args.volatility if args.illiquid_volatility is None else args.illiquid_volatility
        ),
        label="illiquid",
    )
    chain = RegimeChain(
        regimes=(liquid, illiquid),
        transitions=((args.persistence, leave), (leave, args.persistence)),
    )
    problem = AdaptiveProblem(
        quantity=args.quantity,
        horizon=args.horizon,
        periods=args.periods,
        chain=chain,
    )
    policy = solve_adaptive(problem, args.risk_aversion)
    fixed = static_schedule(problem, args.risk_aversion, args.start)
    gain = adaptivity_gain(problem, args.risk_aversion, args.start)

    remaining = args.quantity
    static_fractions = []
    for size in fixed.trades:
        static_fractions.append(size / remaining if remaining > 0.0 else 0.0)
        remaining -= size

    simulated = (
        simulate_policy(policy, args.start, draws=args.draws, seed=args.seed)
        if args.draws > 0
        else None
    )

    if args.json:
        payload: dict[str, object] = {
            "start": chain.regimes[args.start].name,
            "adaptive_objective": gain.adaptive,
            "static_objective": gain.static,
            "saved": gain.saved,
            "saved_fraction": gain.fraction,
            "static_expected_impact": fixed.expected_impact,
            "static_expected_risk": fixed.expected_risk,
            "periods": [
                {
                    "period": index,
                    "static_fraction": static_fractions[index],
                    "liquid_fraction": policy.fractions[index][0],
                    "illiquid_fraction": policy.fractions[index][1],
                }
                for index in range(problem.periods)
            ],
        }
        if simulated is not None:
            payload["simulated"] = {
                "mean": simulated.mean,
                "standard_error": simulated.standard_error,
                "draws": simulated.draws,
                "covers_the_recursion": simulated.covers(gain.adaptive),
            }
        json.dump(payload, out, indent=2)
        print(file=out)
        return

    print(f"starting regime: {chain.regimes[args.start].name}", file=out)
    print(
        f"objective: {gain.adaptive:.6g} adapting against {gain.static:.6g} fixed in advance",
        file=out,
    )
    print(
        f"saving: {gain.saved:.6g} ({100.0 * gain.fraction:.3f}% of the static objective)",
        file=out,
    )
    print(
        f"{'period':>6}{'static':>12}{'liquid':>12}{'illiquid':>12}{'liquid/static':>16}",
        file=out,
    )
    for index in range(problem.periods):
        reference = static_fractions[index]
        liquid_fraction, illiquid_fraction = policy.fractions[index]
        ratio = liquid_fraction / reference if reference > 0.0 else float("nan")
        print(
            f"{index:>6}{reference:>12.6f}{liquid_fraction:>12.6f}"
            f"{illiquid_fraction:>12.6f}{ratio:>16.3f}",
            file=out,
        )
    if simulated is not None:
        errors = (
            abs(simulated.mean - gain.adaptive) / simulated.standard_error
            if simulated.standard_error > 0.0
            else 0.0
        )
        print(
            f"simulated over {simulated.draws} paths: {simulated.mean:.6g} "
            f"+/- {simulated.standard_error:.4g}, {errors:.2f} standard errors "
            f"from the recursion",
            file=out,
        )
    print(
        "A persistence of one or of zero is worth nothing to adapt to: the first "
        "never moves and the second strictly alternates, so a schedule fixed in "
        "advance can use either.",
        file=out,
    )


def _run_placement(args: argparse.Namespace, out: TextIO) -> None:
    """Price resting against crossing, and show why there is nothing to optimise.

    The table under ``--sweep`` is the point of the command. Both the expected
    cost and its standard deviation rise with the distance, so a reader looking
    for the distance that trades one off against the other will not find it:
    the answer is always the tightest price the book allows. What changes that
    is the drift, and the same table at a non-zero ``--drift`` shows by how
    much.
    """
    resting = Placement(
        distance=args.distance,
        horizon=args.horizon,
        volatility=args.volatility,
        drift=args.drift,
        half_spread=args.half_spread,
        taker_fee=args.taker_fee,
        maker_rebate=args.maker_rebate,
    )
    outcome = evaluate(resting)
    deviation = resting.deviation
    terminal = terminal_probability(resting)

    swept: list[tuple[float, Outcome]] = []
    if args.sweep:
        for multiple in args.sweep:
            if multiple <= 0.0:
                raise SlippageError(
                    f"--sweep takes positive multiples of a standard deviation, got {multiple!r}"
                )
        swept = [(multiple, evaluate(resting.at(multiple * deviation))) for multiple in args.sweep]

    drawn = None
    corrected = None
    if args.draws > 0:
        drawn = simulate_placement(
            resting,
            paths=args.draws,
            steps=args.steps,
            rng=np.random.default_rng(args.seed),
        )
        shift = monitoring_shift(args.volatility, args.horizon, args.steps)
        corrected = evaluate(resting.at(args.distance + shift)).fill_probability

    if args.json:
        payload: dict[str, object] = {
            "deviation": deviation,
            "standardised_distance": resting.standardised_distance,
            "fill_probability": outcome.fill_probability,
            "terminal_probability": terminal,
            "running_over_terminal": outcome.fill_probability / terminal,
            "expected_cost": outcome.expected_cost,
            "cost_deviation": outcome.cost_deviation,
            "cost_if_filled": outcome.cost_if_filled,
            "mid_if_filled": outcome.mid_if_filled,
            "mid_if_unfilled": outcome.mid_if_unfilled,
            "chase_cost": outcome.chase_cost,
            "crossing_cost": outcome.crossing_cost,
            "advantage": outcome.advantage,
        }
        if swept:
            payload["sweep"] = [
                {
                    "deviations": multiple,
                    "distance": multiple * deviation,
                    "fill_probability": each.fill_probability,
                    "expected_cost": each.expected_cost,
                    "cost_deviation": each.cost_deviation,
                }
                for multiple, each in swept
            ]
        if drawn is not None and corrected is not None:
            payload["simulated"] = {
                "fill_probability": drawn.fill_probability,
                "standard_error": drawn.fill_error,
                "expected_cost": drawn.expected_cost,
                "cost_standard_error": drawn.cost_error,
                "cost_deviation": drawn.cost_deviation,
                "paths": drawn.paths,
                "steps": drawn.steps,
                "monitoring_bias": outcome.fill_probability / drawn.fill_probability - 1.0,
                "corrected_formula": corrected,
                "corrected_gap": corrected / drawn.fill_probability - 1.0,
            }
        json.dump(payload, out, indent=2)
        print(file=out)
        return

    print(f"one standard deviation of the mid over the horizon: {deviation:.6g}", file=out)
    print(f"resting {resting.standardised_distance:.4f} standard deviations out", file=out)
    print(
        f"fill probability: {outcome.fill_probability:.6f}, against "
        f"{terminal:.6f} for merely ending below the limit "
        f"(ratio {outcome.fill_probability / terminal:.6f})",
        file=out,
    )
    print(
        f"mid conditional on a fill: {outcome.mid_if_filled:.6g}, against a limit "
        f"price of {-resting.distance:.6g}",
        file=out,
    )
    print(f"mid conditional on a miss: {outcome.mid_if_unfilled:.6g}", file=out)
    print(
        f"expected cost: {outcome.expected_cost:.6g} +/- {outcome.cost_deviation:.6g}, "
        f"against {outcome.crossing_cost:.6g} to cross now "
        f"(advantage {outcome.advantage:.6g})",
        file=out,
    )
    if swept:
        print(f"{'sd out':>8}{'fill':>12}{'mean cost':>14}{'deviation':>14}", file=out)
        for multiple, each in swept:
            print(
                f"{multiple:>8.3f}{each.fill_probability:>12.6f}"
                f"{each.expected_cost:>14.6g}{each.cost_deviation:>14.6g}",
                file=out,
            )
        print(
            "Both columns move the same way, so there is no distance that trades "
            "one against the other: rest at the tightest price the book allows.",
            file=out,
        )
    if drawn is not None and corrected is not None:
        print(
            f"simulated over {drawn.paths} paths of {drawn.steps} steps: "
            f"{drawn.fill_probability:.6f} +/- {drawn.fill_error:.6f}",
            file=out,
        )
        bias = outcome.fill_probability / drawn.fill_probability - 1.0
        gap = corrected / drawn.fill_probability - 1.0
        print(
            f"discrete monitoring reads {100.0 * bias:.4f}% low; the "
            f"continuity-corrected formula gives {corrected:.6f}, "
            f"{100.0 * gap:+.4f}% from the simulation",
            file=out,
        )


class _RateRow(NamedTuple):
    """One participation rate, and either its capacity or why it has none."""

    rate: float
    floor: float
    found: Capacity | None
    #: ``None`` when the rate has a capacity, ``"unbounded"`` when the search
    #: ran off its ceiling, and otherwise the refusal in full.
    refusal: str | None


def _rate_text(rate: float) -> str:
    """A participation rate as a percentage, without a width that collides.

    One decimal place reads 0.1% and 0.05% as the same rate, and patient rates
    are exactly the ones this command is now able to answer.
    """
    return f"{rate * 100.0:.4g}%"


def _run_capacity(args: argparse.Namespace, out: TextIO) -> None:
    """Break-even size under both conventions, which disagree about the limit.

    Prints the fixed-horizon capacity, then the participation table with the
    alpha floor beside each rate, because the floor is the number that decides
    whether a rate is viable at all and no horizon rescues a rate above it.
    """
    mandate = Mandate(
        alpha=args.alpha,
        volume=args.volume,
        volatility=args.volatility,
        impact=LinearImpact(gamma=args.gamma, eta=args.eta, epsilon=args.epsilon),
        periods_per_unit_time=args.periods_per_unit_time,
        risk_aversion=args.risk_aversion,
    )
    payload: dict[str, object] = {
        "alpha": mandate.alpha,
        "volume": mandate.volume,
        "risk_aversion": mandate.risk_aversion,
    }

    fixed = break_even_at_horizon(mandate, args.horizon, uniform=True)
    payload["fixed_horizon"] = {
        "horizon": fixed.horizon,
        "quantity": fixed.quantity,
        "volume_days": fixed.volume_days,
        "cost_per_share": fixed.cost_per_share,
        "continuum": break_even_continuum(mandate, horizon=args.horizon),
    }

    rates: list[_RateRow] = []
    for participation in args.participations:
        floor = alpha_floor(mandate, participation)
        try:
            found = break_even_at_participation(mandate, participation)
        except UnboundedCapacityError:
            rates.append(_RateRow(participation, floor, None, "unbounded"))
        except ValidationError as refusal:
            # One rate the model cannot describe must not take the rates it can
            # describe down with it. The reason travels with the row.
            rates.append(_RateRow(participation, floor, None, str(refusal)))
        else:
            rates.append(_RateRow(participation, floor, found, None))
    payload["participation"] = [
        {
            "participation": row.rate,
            "alpha_floor": row.floor,
            "quantity": None if row.found is None else row.found.quantity,
            "volume_days": None if row.found is None else row.found.volume_days,
            "horizon": None if row.found is None else row.found.horizon,
            "headroom": None if row.found is None else row.found.headroom,
            "refused": row.refusal,
        }
        for row in rates
    ]

    if mandate.risk_aversion > 0.0:
        best = uniform_optimal_horizon(mandate, fixed.quantity)
        payload["optimal_horizon"] = {
            "horizon": best.horizon,
            "half_life": best.half_life,
            "half_lives": best.half_lives,
            "net_alpha": best.net_alpha,
            "interior": best.interior,
        }

    if args.json:
        print(json.dumps(payload, indent=2, default=float), file=out)
        return

    print(
        f"alpha {mandate.alpha:.6f} per share, volume {mandate.volume:,.0f} per period",
        file=out,
    )
    print(
        f"at a fixed horizon of {fixed.horizon:g}: {fixed.quantity:,.0f} shares "
        f"= {fixed.volume_days:.3f} periods of volume, costing {fixed.cost_per_share:.6f}",
        file=out,
    )
    continuum = break_even_continuum(mandate, horizon=args.horizon)
    reason = (
        "the 1 - 1/N on the permanent term"
        if mandate.risk_aversion == 0.0
        else "mostly the risk penalty, which the continuum expression does not carry"
    )
    print(
        f"  the continuum formula says {continuum:,.0f}, which is "
        f"{continuum / fixed.quantity - 1.0:+.6f} of it: {reason}",
        file=out,
    )
    print(file=out)
    print(
        f"  {'rate':>6}  {'alpha floor':>12}  {'capacity':>14}  {'periods':>9}  {'horizon':>9}",
        file=out,
    )
    for row in rates:
        if row.found is None:
            print(
                f"  {_rate_text(row.rate):>6}  {row.floor:>12.6f}  "
                f"{'none':>14}  {'-':>9}  {'-':>9}",
                file=out,
            )
        else:
            print(
                f"  {_rate_text(row.rate):>6}  {row.floor:>12.6f}  {row.found.quantity:>14,.0f}  "
                f"{row.found.volume_days:>9.2f}  {row.found.horizon:>9.2f}",
                file=out,
            )
    print(
        "  a rate whose floor is above the alpha has no capacity at any size: the "
        "temporary impact of the rate itself is already the whole edge",
        file=out,
    )
    for row in rates:
        if row.refusal is not None and row.refusal != "unbounded":
            print(f"  {_rate_text(row.rate)}: {row.refusal}", file=out)
    if mandate.risk_aversion > 0.0:
        best = uniform_optimal_horizon(mandate, fixed.quantity)
        print(file=out)
        print(
            f"the horizon that maximises net alpha is {best.horizon:.4f}, which is "
            f"{best.half_lives:.4f} half-lives of {best.half_life:.4f} -- and it does "
            "not depend on the size at all",
            file=out,
        )


# -- route ------------------------------------------------------------------


class _VenueRow(NamedTuple):
    """One line of the per-venue table, and one object in the JSON payload."""

    venue: str
    posted: int
    support: int
    mean_liquidity: float
    expected_fill: float
    rebate: float
    next_lot_reached: float
    next_lot_needed: float
    next_lot_change: float


def _parse_venue(spec: str) -> Venue:
    """``NAME:MEAN:SUPPORT[:REBATE]``, a geometric outflow with that mean."""
    parts = spec.split(":")
    if len(parts) not in (3, 4):
        raise SlippageError(f"--venue takes NAME:MEAN:SUPPORT[:REBATE], got {spec!r}")
    name = parts[0]
    try:
        mean = float(parts[1])
        support = int(parts[2])
        rebate = float(parts[3]) if len(parts) == 4 else 0.0
    except ValueError as error:
        raise SlippageError(f"--venue {spec!r}: {error}") from error
    return Venue(name, Outflow.geometric(mean, support), rebate=rebate)


def _parse_histogram(spec: str) -> Venue:
    """``NAME:C0,C1,...[:REBATE]``, an empirical outflow from counts."""
    parts = spec.split(":")
    if len(parts) not in (2, 3):
        raise SlippageError(f"--histogram takes NAME:C0,C1,...[:REBATE], got {spec!r}")
    name = parts[0]
    try:
        counts = [float(count) for count in parts[1].split(",")]
        rebate = float(parts[2]) if len(parts) == 3 else 0.0
    except ValueError as error:
        raise SlippageError(f"--histogram {spec!r}: {error}") from error
    return Venue(name, Outflow.from_counts(counts), rebate=rebate)


def _run_routing(args: argparse.Namespace, out: TextIO) -> None:
    """Route one order, and show what the decision rests on.

    The per-venue table prints ``reached`` and ``needed`` at the margin --
    the probability that one more lot there would trade, and the probability
    that it would also have been wanted. Those are the two factors of the
    closed-form marginal, and they belong to different venues: the first to
    this one, the second to every other. A venue whose ``reached`` has gone
    to zero is full in the only sense that matters.
    """
    venues = [_parse_venue(spec) for spec in args.venue]
    venues.extend(_parse_histogram(spec) for spec in args.histogram)
    if not venues:
        raise SlippageError("give at least one --venue or --histogram")
    problem = RoutingProblem(
        target=args.target,
        venues=tuple(venues),
        taker_cost=args.taker_cost,
        sweep_cost=args.sweep_cost,
        unwind_cost=args.unwind_cost,
        lot=args.lot,
    )
    routed = route(problem, radius=args.radius)
    baseline = allocation_cost(problem, proportional_allocation(problem))

    rows: list[_VenueRow] = []
    for index, venue in enumerate(problem.venues):
        marginal = marginal_posted(problem, routed.allocation, index)
        posted = routed.allocation.posted[index]
        rows.append(
            _VenueRow(
                venue=venue.name,
                posted=posted,
                support=venue.outflow.support,
                mean_liquidity=venue.outflow.mean,
                expected_fill=venue.outflow.expected_fill(posted),
                rebate=venue.rebate,
                next_lot_reached=marginal.reached,
                next_lot_needed=marginal.needed,
                next_lot_change=marginal.change,
            )
        )
    next_cross = marginal_cross(problem, routed.allocation)

    gap: float | None = None
    if args.exhaustive:
        best = exhaustive_route(problem)
        gap = routed.cost.total - best.cost.total

    cost = routed.cost
    if args.json:
        payload: dict[str, object] = {
            "target": problem.target,
            "cross": routed.allocation.taker,
            "posted": list(routed.allocation.posted),
            "committed": routed.allocation.committed,
            "committed_over_target": routed.allocation.committed / problem.target,
            "expected_passive_fill": cost.expected_passive_fill,
            "expected_shortfall": cost.expected_shortfall,
            "expected_excess": cost.expected_excess,
            "completion": cost.completion,
            "cost": {
                "cross": cost.cross,
                "rebate": cost.rebate,
                "sweep": cost.sweep,
                "unwind": cost.unwind,
                "total": cost.total,
                "per_share": cost.per_share,
            },
            "proportional_per_share": baseline.per_share,
            "saving_over_proportional": baseline.per_share - cost.per_share,
            "venues": [row._asdict() for row in rows],
            "next_cross": {
                "reached": next_cross.reached,
                "needed": next_cross.needed,
                "change": next_cross.change,
            },
            "local_search": {"lots_placed": routed.steps, "moves": routed.polished},
        }
        if gap is not None:
            payload["gap_to_exhaustive"] = gap
        json.dump(payload, out, indent=2, allow_nan=False)
        print(file=out)
        return

    print(
        f"target {problem.target} lots, cross {routed.allocation.taker}, "
        f"committed {routed.allocation.committed} "
        f"({routed.allocation.committed / problem.target:.2f}x the target)",
        file=out,
    )
    print(file=out)
    header = (
        f"{'venue':<10}{'posted':>7}{'support':>8}{'E[A]':>8}{'E[fill]':>9}"
        f"{'rebate':>9}{'reached':>9}{'needed':>8}{'next lot':>10}"
    )
    print(header, file=out)
    print("-" * len(header), file=out)
    for row in rows:
        print(
            f"{row.venue:<10}{row.posted:>7}{row.support:>8}"
            f"{row.mean_liquidity:>8.2f}{row.expected_fill:>9.2f}"
            f"{row.rebate:>9.3f}{row.next_lot_reached:>9.3f}"
            f"{row.next_lot_needed:>8.3f}{row.next_lot_change:>+10.4f}",
            file=out,
        )
    print("-" * len(header), file=out)
    print(
        f"{'cross':<10}{routed.allocation.taker:>7}{'':>8}{'':>8}{'':>9}{'':>9}"
        f"{next_cross.reached:>9.3f}{next_cross.needed:>8.3f}{next_cross.change:>+10.4f}",
        file=out,
    )
    print("(reached and needed are for one MORE lot there; next lot is its cost change)", file=out)
    print(file=out)
    print(
        f"expected fill {cost.expected_passive_fill + routed.allocation.taker:.2f} lots, "
        f"shortfall {cost.expected_shortfall:.2f}, over-execution {cost.expected_excess:.2f}, "
        f"completion {cost.completion:.1%}",
        file=out,
    )
    print(
        f"cost: cross {cost.cross:+.4f}  rebate {cost.rebate:+.4f}  "
        f"sweep {cost.sweep:+.4f}  unwind {cost.unwind:+.4f}  "
        f"total {cost.total:+.4f} ({cost.per_share:+.5f} per share)",
        file=out,
    )
    print(
        f"splitting the target by average liquidity instead: "
        f"{baseline.per_share:+.5f} per share, "
        f"{baseline.per_share - cost.per_share:+.5f} worse",
        file=out,
    )
    if gap is not None:
        print(
            f"exhaustive search over every allocation: gap {gap:+.3e}"
            + (" (optimal)" if gap <= 1e-12 else ""),
            file=out,
        )


def _run_spread(args: argparse.Namespace, out: TextIO) -> None:
    """Estimate the half-spread the rest of the library takes as an argument.

    Three estimators over the same bars, because they disagree and the
    disagreement is informative. What the command prints beside each number
    is the share of windows the estimator refused and its value before those
    refusals were floored at zero: an unfloored value at or below zero means
    the reported spread is the flooring and nothing else, which happens
    routinely at the spread-to-volatility ratios of liquid names.

    With ``--score`` it runs the model the estimators are derived under
    instead, where the spread is known, and reports what each one does to it.
    """
    if args.score is not None:
        rows = score_estimators(
            days=args.days,
            spread=args.score,
            volatility=args.volatility,
            runs=args.runs,
            ticks=args.ticks,
            seed=args.seed,
        )
        payload = {
            "truth_bps": args.score * 10000.0,
            "days": args.days,
            "ticks": args.ticks,
            "runs": args.runs,
            "volatility": args.volatility,
            "estimators": [
                {
                    "estimator": row.estimator.value,
                    "mean_bps": row.mean * 10000.0,
                    "bias": row.bias,
                    "rmse_bps": row.rmse * 10000.0,
                    "dispersion_bps": row.dispersion * 10000.0,
                    "standard_error_bps": row.standard_error * 10000.0,
                    "refusal_rate": row.refusal_rate,
                    "unfloored_mean_bps": row.unfloored_mean * 10000.0,
                }
                for row in rows
            ],
        }
        if args.json:
            print(json.dumps(payload, indent=2, default=float), file=out)
            return
        print(
            f"A spread of {args.score * 10000:.1f}bp against a daily volatility of "
            f"{args.volatility:.4f} -- a ratio of {args.score / args.volatility:.3f} "
            f"-- over {args.runs} runs of {args.days} days at {args.ticks} ticks.\n",
            file=out,
        )
        header = [
            "estimator",
            "mean bp",
            "bias",
            "rmse bp",
            "sd bp",
            "se bp",
            "refused",
            "unfloored bp",
        ]
        widths = [16, 9, 9, 9, 9, 8, 9, 13]
        row_text = "  ".join(name.ljust(width) for name, width in zip(header, widths, strict=True))
        print(row_text, file=out)
        print("  ".join("-" * width for width in widths), file=out)
        for row in payload["estimators"]:
            cells = [
                str(row["estimator"]),
                f"{row['mean_bps']:.2f}",
                f"{row['bias'] * 100:+.2f}%",
                f"{row['rmse_bps']:.2f}",
                f"{row['dispersion_bps']:.2f}",
                f"{row['standard_error_bps']:.2f}",
                f"{row['refusal_rate'] * 100:.1f}%",
                f"{row['unfloored_mean_bps']:.2f}",
            ]
            line = "  ".join(cell.ljust(width) for cell, width in zip(cells, widths, strict=True))
            print(line, file=out)
        empty = [
            row["estimator"]
            for row in payload["estimators"]
            if float(row["unfloored_mean_bps"]) <= 0.0
        ]
        if empty:
            print(
                "\nBefore flooring, "
                + " and ".join(str(one) for one in empty)
                + " came out at or below zero: at this ratio the whole of the "
                "reported spread is the flooring, not an estimate.",
                file=out,
            )
        inflation = max(
            (
                float(row["rmse_bps"]) / float(row["dispersion_bps"])
                for row in payload["estimators"]
                if float(row["dispersion_bps"]) > 0.0
            ),
            default=1.0,
        )
        print(
            f"\nThe standard error is the dispersion over the root of the run count, "
            f"not the rmse: the rmse is measured about the truth and so carries the "
            f"bias, which here makes it {inflation:.1f}x the dispersion for the worst "
            f"of the three.",
            file=out,
        )
        return

    if args.bars is None:
        raise SlippageError("--bars is required unless --score is given")
    grouped = load_bars(args.bars)
    if args.symbol is not None:
        if args.symbol not in grouped:
            raise SlippageError(
                f"{args.symbol} is not in {args.bars}; it has {', '.join(sorted(grouped))}"
            )
        series = grouped[args.symbol]
    elif len(grouped) == 1:
        series = next(iter(grouped.values()))
    else:
        raise SlippageError(f"{args.bars} holds {len(grouped)} symbols; name one with --symbol")
    bars = list(series)
    estimates = [estimate_spread(bars, one) for one in Estimator]
    payload = {
        "bars": len(bars),
        "estimators": [
            {
                "estimator": one.estimator.value,
                "spread_bps": one.basis_points,
                "half_spread": one.half_spread,
                "windows": one.windows,
                "refusal_rate": one.rejection_rate,
                "unfloored_bps": one.unfloored * 10000.0,
            }
            for one in estimates
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=float), file=out)
        return
    print(f"{len(bars)} bars.\n", file=out)
    header = ["estimator", "spread bp", "half spread", "refused", "unfloored bp"]
    widths = [16, 11, 13, 9, 13]
    row_text = "  ".join(name.ljust(width) for name, width in zip(header, widths, strict=True))
    print(row_text, file=out)
    print("  ".join("-" * width for width in widths), file=out)
    for row in payload["estimators"]:
        cells = [
            str(row["estimator"]),
            f"{row['spread_bps']:.2f}",
            f"{row['half_spread']:.6f}",
            f"{row['refusal_rate'] * 100:.1f}%",
            f"{row['unfloored_bps']:.2f}",
        ]
        line = "  ".join(cell.ljust(width) for cell, width in zip(cells, widths, strict=True))
        print(line, file=out)
    print(
        "\nThe half-spread column is what `slippage placement --half-spread` "
        "takes, as a fraction of price. Read the last column first: an "
        "unfloored value at or below zero means the estimator found nothing "
        "and the number beside it is the flooring.",
        file=out,
    )


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    stream = sys.stdout if out is None else out
    args = build_parser().parse_args(argv)
    runners = {
        "tca": _run_tca,
        "markouts": _run_markouts,
        "schedule": _run_schedule,
        "forecast": _run_forecast,
        "robust": _run_robust,
        "frontier": _run_frontier,
        "basket": _run_basket,
        "transient": _run_transient,
        "adaptive": _run_adaptive,
        "placement": _run_placement,
        "vwap": _run_vwap,
        "capacity": _run_capacity,
        "route": _run_routing,
        "spread": _run_spread,
        "sample-data": _run_sample,
    }
    try:
        runners[args.command](args, stream)
    except BrokenPipeError:
        # The reader went away (``slippage tca ... | head``). Point stdout at
        # devnull so the interpreter's final flush does not raise again.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 1
    except (SlippageError, OSError) as error:
        print(f"slippage: error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
