"""Synthetic but realistic warehouse history.

No real company data is used anywhere in this project. Instead this module
simulates two years of daily operations for ten generic rock-drilling and
maintenance consumables, reproducing the demand patterns a spare-parts
warehouse actually sees:

* **fast movers** with an upward trend and a mild annual cycle,
* **steady** items with little structure beyond the working week,
* **seasonal** items whose demand dips in the monsoon months,
* **intermittent / lumpy** items that sell on only some days, sometimes in
  large project orders.

Every product shares a working-week pattern (Monday–Friday full shifts, a
half shift on Saturday, closed on Sunday).

The simulator then runs an (s, Q) replenishment policy on top of the demand:
the planner revises the reorder point every 90 days from trailing demand,
purchase orders arrive after a noisy lead time as new batches, and each day's
demand is issued FIFO with :func:`inventory_forecast.inventory.allocate_fifo`,
the same rule the API uses. Demand that cannot be met from stock is lost, so
the recorded consumption is censored at stock-outs, as in a real WMS.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

import numpy as np
from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from inventory_forecast.inventory import allocate_fifo
from inventory_forecast.models import (
    TRX_CONSUMPTION,
    TRX_RECEIPT,
    InventoryBatch,
    InventoryTransaction,
    Product,
)

# Monday .. Sunday multipliers, normalised below so that ``base_daily`` is the
# average demand per calendar day.
_WORK_WEEK = np.array([1.10, 1.15, 1.10, 1.05, 1.00, 0.55, 0.0])
WEEKLY_PATTERN = _WORK_WEEK / _WORK_WEEK.mean()

# Day of year at which the annual cycle peaks (early March, the height of the
# dry-season mining activity); the trough falls in the monsoon months.
SEASONAL_PEAK_DOY = 60

RECEIPT_TIME = time(7, 30)
ISSUE_TIME = time(13, 0)


@dataclass(frozen=True)
class ProductSpec:
    code: str
    name: str
    category: str
    uom: str
    profile: str  # fast | steady | seasonal | intermittent
    unit_cost: float
    lead_time_days: int
    shelf_life_days: int | None
    base_daily: float  # average units per calendar day at the start
    trend_per_year: float = 0.0  # e.g. 0.10 = +10 % per year
    seasonal_amplitude: float = 0.0  # 0.3 = +/-30 % around the mean
    dispersion: float = 8.0  # negative-binomial shape; lower = noisier
    occurrence_prob: float = 1.0  # < 1 for intermittent items
    spike_prob: float = 0.0  # chance per working day of a project order
    spike_size: float = 0.0  # project order size, in days of average demand


CATALOG: tuple[ProductSpec, ...] = (
    ProductSpec(
        "BIT-076",
        "Button bit 76 mm",
        "Drilling consumables",
        "EA",
        "fast",
        145.0,
        14,
        None,
        22.0,
        trend_per_year=0.12,
        seasonal_amplitude=0.15,
        dispersion=10.0,
    ),
    ProductSpec(
        "ROD-T45",
        "Drill rod T45, 3.66 m",
        "Drilling consumables",
        "EA",
        "steady",
        310.0,
        21,
        None,
        6.0,
        trend_per_year=0.03,
        dispersion=6.0,
    ),
    ProductSpec(
        "SHK-T45",
        "Shank adapter T45",
        "Drilling consumables",
        "EA",
        "intermittent",
        420.0,
        21,
        None,
        1.1,
        occurrence_prob=0.45,
        dispersion=3.0,
    ),
    ProductSpec(
        "CPL-T45",
        "Coupling sleeve T45",
        "Drilling consumables",
        "EA",
        "steady",
        95.0,
        14,
        None,
        4.5,
        dispersion=5.0,
    ),
    ProductSpec(
        "GRS-400",
        "Thread grease cartridge 400 g",
        "Lubricants",
        "EA",
        "fast",
        6.5,
        7,
        730,
        35.0,
        trend_per_year=0.06,
        seasonal_amplitude=0.25,
        dispersion=12.0,
    ),
    ProductSpec(
        "OIL-H20",
        "Hydraulic oil, 20 L drum",
        "Lubricants",
        "EA",
        "seasonal",
        78.0,
        10,
        1095,
        5.0,
        seasonal_amplitude=0.45,
        dispersion=6.0,
    ),
    ProductSpec(
        "FLT-HYD",
        "Hydraulic filter element",
        "Maintenance spares",
        "EA",
        "steady",
        34.0,
        14,
        None,
        3.2,
        trend_per_year=-0.04,
        dispersion=5.0,
    ),
    ProductSpec(
        "GLV-NIT",
        "Nitrile work gloves (pair)",
        "PPE",
        "PR",
        "fast",
        1.8,
        5,
        1095,
        60.0,
        trend_per_year=0.05,
        seasonal_amplitude=0.10,
        dispersion=15.0,
    ),
    ProductSpec(
        "HSE-12",
        "Hydraulic hose assembly 1/2 in",
        "Maintenance spares",
        "EA",
        "intermittent",
        56.0,
        10,
        None,
        1.6,
        occurrence_prob=0.30,
        dispersion=2.0,
        spike_prob=0.02,
        spike_size=12.0,
    ),
    ProductSpec(
        "ORK-KIT",
        "O-ring seal kit",
        "Maintenance spares",
        "KIT",
        "intermittent",
        22.0,
        7,
        1825,
        1.4,
        occurrence_prob=0.40,
        dispersion=3.0,
        spike_prob=0.01,
        spike_size=8.0,
    ),
)


def expected_daily_demand(spec: ProductSpec, days: Sequence[date]) -> np.ndarray:
    """Mean demand per day before noise: level x trend x week x season."""
    t_years = np.arange(len(days)) / 365.25
    weekday = np.array([d.weekday() for d in days])
    doy = np.array([d.timetuple().tm_yday for d in days])
    trend = (1.0 + spec.trend_per_year) ** t_years
    season = 1.0 + spec.seasonal_amplitude * np.cos(2 * math.pi * (doy - SEASONAL_PEAK_DOY) / 365.25)
    return spec.base_daily * trend * WEEKLY_PATTERN[weekday] * season


def sample_demand(spec: ProductSpec, days: Sequence[date], rng: np.random.Generator) -> np.ndarray:
    """Draw integer daily demand for one product."""
    mean = expected_daily_demand(spec, days)
    open_day = mean > 0
    # Intermittent items: demand occurs on a fraction of days, so the size of
    # each occurrence is scaled up to keep the long-run mean at ``mean``.
    occurs = rng.random(len(days)) < spec.occurrence_prob
    size_mean = mean / spec.occurrence_prob
    k = spec.dispersion
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(size_mean > 0, k / (k + size_mean), 1.0)
    demand = rng.negative_binomial(k, p)
    if spec.occurrence_prob < 1.0:
        # an occurrence is at least one unit
        demand = np.where(occurs, np.maximum(demand, 1), 0)
    if spec.spike_prob > 0:
        spikes = (rng.random(len(days)) < spec.spike_prob) & open_day
        demand = demand + spikes * rng.poisson(spec.base_daily * spec.spike_size, len(days))
    return np.where(open_day, demand, 0).astype(int)


@dataclass
class ProductStats:
    product_code: str
    demand_units: int = 0
    fulfilled_units: int = 0
    stockout_days: int = 0
    receipts: int = 0

    @property
    def fill_rate(self) -> float:
        return self.fulfilled_units / self.demand_units if self.demand_units else 1.0


@dataclass
class SimulatedHistory:
    start_date: date
    end_date: date
    products: list[dict] = field(default_factory=list)
    batches: list[dict] = field(default_factory=list)
    transactions: list[dict] = field(default_factory=list)
    stats: list[ProductStats] = field(default_factory=list)


def _reorder_policy(recent: np.ndarray, lead_time: int) -> tuple[int, int]:
    """(reorder point s, order quantity Q) from trailing daily demand."""
    mean = float(recent.mean())
    std = float(recent.std())
    s = math.ceil(mean * lead_time + 1.65 * std * math.sqrt(lead_time))
    q = max(math.ceil(mean * 28), 5)
    return s, q


class _ProductRun:
    """Day-by-day replenishment simulation for one product."""

    def __init__(self, spec: ProductSpec, history: SimulatedHistory, first_batch_id: int) -> None:
        self.spec = spec
        self.history = history
        self.next_batch_id = first_batch_id
        self.stats = ProductStats(spec.code)
        self.open_batches: list[dict] = []  # batch rows with stock left, FIFO order
        self.pipeline: list[tuple[date, int]] = []  # open purchase orders (arrival, qty)

    @property
    def on_hand(self) -> int:
        return sum(b["remaining_qty"] for b in self.open_batches)

    def receive(self, day: date, qty: int) -> None:
        received_at = datetime.combine(day, RECEIPT_TIME)
        shelf = self.spec.shelf_life_days
        row = {
            "batch_id": self.next_batch_id,
            "product_code": self.spec.code,
            "received_qty": qty,
            "remaining_qty": qty,
            "received_at": received_at,
            "expiry_date": day + timedelta(days=shelf) if shelf else None,
        }
        self.stats.receipts += 1
        self.history.batches.append(row)
        self.history.transactions.append(
            {
                "batch_id": row["batch_id"],
                "trx_type": TRX_RECEIPT,
                "quantity": qty,
                "occurred_at": received_at,
                "reference": f"PO receipt {self.spec.code}-{self.stats.receipts:04d}",
            }
        )
        self.open_batches.append(row)
        self.next_batch_id += 1

    def issue(self, day: date, wanted: int) -> None:
        """Issue up to ``wanted`` units FIFO; the shortfall is lost demand."""
        issued = min(wanted, self.on_hand)
        self.stats.demand_units += wanted
        self.stats.fulfilled_units += issued
        if issued < wanted:
            self.stats.stockout_days += 1
        if issued == 0:
            return
        issued_at = datetime.combine(day, ISSUE_TIME)
        by_id = {b["batch_id"]: b for b in self.open_batches}
        open_stock = [(b["batch_id"], b["remaining_qty"]) for b in self.open_batches]
        for alloc in allocate_fifo(open_stock, issued):
            by_id[alloc.batch_id]["remaining_qty"] -= alloc.quantity
            self.history.transactions.append(
                {
                    "batch_id": alloc.batch_id,
                    "trx_type": TRX_CONSUMPTION,
                    "quantity": alloc.quantity,
                    "occurred_at": issued_at,
                    "reference": "Goods issue to production",
                }
            )
        self.open_batches = [b for b in self.open_batches if b["remaining_qty"] > 0]

    def run(self, calendar: list[date], demand: np.ndarray, rng: np.random.Generator) -> None:
        spec = self.spec
        # Planner's initial view: the expected demand of the first quarter.
        s, q = _reorder_policy(expected_daily_demand(spec, calendar[:90]), spec.lead_time_days)
        # Opening stock: one batch received three weeks before the history starts.
        self.receive(calendar[0] - timedelta(days=21), s + q)

        for i, day in enumerate(calendar):
            # Quarterly policy review using the last 90 days of recorded demand.
            if i >= 90 and i % 90 == 0:
                s, q = _reorder_policy(demand[i - 90 : i], spec.lead_time_days)
            # 1. Receive purchase orders due today.
            for _, qty in [po for po in self.pipeline if po[0] == day]:
                self.receive(day, qty)
            self.pipeline = [po for po in self.pipeline if po[0] != day]
            # 2. Issue today's demand.
            self.issue(day, int(demand[i]))
            # 3. Reorder when the inventory position falls to the reorder point.
            position = self.on_hand + sum(qty for _, qty in self.pipeline)
            if position <= s:
                lead = max(1, spec.lead_time_days + int(rng.integers(-2, 4)))
                self.pipeline.append((day + timedelta(days=lead), q))


def simulate_history(
    end_date: date,
    days: int,
    seed: int,
    catalog: Sequence[ProductSpec] = CATALOG,
) -> SimulatedHistory:
    """Simulate ``days`` days of demand and replenishment ending on ``end_date``."""
    start_date = end_date - timedelta(days=days - 1)
    calendar = [start_date + timedelta(days=i) for i in range(days)]
    history = SimulatedHistory(start_date=start_date, end_date=end_date)
    next_batch_id = 1

    for idx, spec in enumerate(catalog):
        rng = np.random.default_rng([seed, idx])
        demand = sample_demand(spec, calendar, rng)
        history.products.append(
            {
                "product_code": spec.code,
                "name": spec.name,
                "category": spec.category,
                "uom": spec.uom,
                "demand_profile": spec.profile,
                "unit_cost": spec.unit_cost,
                "lead_time_days": spec.lead_time_days,
                "shelf_life_days": spec.shelf_life_days,
                "created_at": datetime.combine(start_date - timedelta(days=30), RECEIPT_TIME),
            }
        )
        run = _ProductRun(spec, history, next_batch_id)
        run.run(calendar, demand, rng)
        next_batch_id = run.next_batch_id
        history.stats.append(run.stats)

    return history


def seed_database(
    session: Session,
    *,
    end_date: date,
    days: int,
    seed: int,
    catalog: Sequence[ProductSpec] = CATALOG,
) -> SimulatedHistory:
    """Bulk-load a simulated history into an empty database."""
    if session.scalar(select(func.count()).select_from(Product)):
        raise RuntimeError("Database already contains products; re-run with --reset.")
    history = simulate_history(end_date, days, seed, catalog)
    session.execute(insert(Product), history.products)
    session.execute(insert(InventoryBatch), history.batches)
    session.execute(insert(InventoryTransaction), history.transactions)
    session.flush()
    return history
