"""From forecasts to purchase decisions: safety stock and reorder points.

Policy: continuous review with an order-up-to level.

* Lead-time demand  ``D_L``  = forecast summed over the supplier lead time.
* Safety stock      ``SS``   = z(service level) x sigma_L, where sigma_L is
  the root-mean-square of the model's **back-tested** forecast error summed
  over ``L`` days (RMS rather than std-dev, so a biased model pays for its
  bias). The usual shortcut, sigma_daily x sqrt(L), assumes daily
  errors are independent; forecast errors are autocorrelated, so the
  shortcut understates risk. Measuring L-day errors directly avoids that
  assumption. The shortcut is used only as a fallback when the lead time is
  longer than the backtest horizon.
* Reorder point     ``ROP``  = D_L + SS
* Order-up-to level ``S``    = forecast over (L + review period) + SS
* If stock on hand <= ROP, order ``S - on_hand``.

For comparison the plan also reports the safety stock the seasonal-naive
baseline would need for the same service level. The difference is the
inventory that better forecasting frees up.

Known simplifications (see README): open purchase orders are not tracked, so
on-hand stands in for inventory position, and lead times are treated as fixed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PlanLine:
    product_code: str
    model: str
    on_hand: int
    lead_time_days: int
    avg_daily_forecast: float
    lead_time_demand: float
    sigma_lead_time: float
    safety_stock: int
    reorder_point: int
    order_up_to: int
    days_of_cover: float | None  # None when no demand is forecast
    reorder_now: bool
    order_qty: int
    order_value: float
    baseline_safety_stock: int | None = None  # same service level, seasonal-naive errors

    def as_dict(self) -> dict:
        return asdict(self)


def lead_time_error_sigma(errors: pd.DataFrame, lead_time: int) -> float:
    """RMS of the forecast error summed over ``lead_time`` consecutive days.

    ``errors`` holds back-test rows with ``fold``, ``ds`` and ``error``
    (forecast - actual). Windows never cross fold boundaries, because each
    fold is a separate forecast made from a separate origin.
    """
    sums = []
    for _, fold in errors.sort_values("ds").groupby("fold"):
        e = fold["error"].to_numpy(dtype=float)
        if len(e) >= lead_time:
            window_sums = np.convolve(e, np.ones(lead_time), mode="valid")
            sums.extend(window_sums)
    if len(sums) >= 5:
        return float(np.sqrt(np.mean(np.square(sums))))
    daily = float(np.sqrt(np.mean(np.square(errors["error"].to_numpy(dtype=float)))))
    return float(daily * math.sqrt(lead_time))


def plan_product(
    *,
    product_code: str,
    model: str,
    forecast: pd.Series,
    errors: pd.DataFrame,
    on_hand: int,
    lead_time_days: int,
    unit_cost: float,
    service_level: float,
    review_period_days: int,
    baseline_errors: pd.DataFrame | None = None,
) -> PlanLine:
    if len(forecast) < lead_time_days + review_period_days:
        raise ValueError("forecast horizon must cover lead time + review period")
    z = NormalDist().inv_cdf(service_level)
    lead_demand = float(forecast.iloc[:lead_time_days].sum())
    cover_demand = float(forecast.iloc[: lead_time_days + review_period_days].sum())
    sigma = lead_time_error_sigma(errors, lead_time_days)
    safety = math.ceil(z * sigma)
    rop = math.ceil(lead_demand + safety)
    order_up_to = math.ceil(cover_demand + safety)
    avg = float(forecast.mean())
    reorder = on_hand <= rop
    qty = max(order_up_to - on_hand, 0) if reorder else 0
    baseline_safety = None
    if baseline_errors is not None and not baseline_errors.empty:
        baseline_safety = math.ceil(z * lead_time_error_sigma(baseline_errors, lead_time_days))
    return PlanLine(
        product_code=product_code,
        model=model,
        on_hand=on_hand,
        lead_time_days=lead_time_days,
        avg_daily_forecast=round(avg, 2),
        lead_time_demand=round(lead_demand, 1),
        sigma_lead_time=round(sigma, 1),
        safety_stock=safety,
        reorder_point=rop,
        order_up_to=order_up_to,
        days_of_cover=round(on_hand / avg, 1) if avg > 0 else None,
        reorder_now=reorder,
        order_qty=qty,
        order_value=round(qty * unit_cost, 2),
        baseline_safety_stock=baseline_safety,
    )
