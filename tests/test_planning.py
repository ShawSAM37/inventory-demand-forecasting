import math
from statistics import NormalDist

import pandas as pd
import pytest

from inventory_forecast.planning import lead_time_error_sigma, plan_product


def _errors(values, folds=1):
    rows = []
    for f in range(folds):
        for i, e in enumerate(values):
            rows.append({"fold": f + 1, "ds": pd.Timestamp("2025-01-01") + pd.Timedelta(days=i), "error": e})
    return pd.DataFrame(rows)


def test_sigma_uses_lead_time_window_sums():
    # Constant +1 error: every 3-day window sums to 3, so the RMS is exactly 3.
    assert lead_time_error_sigma(_errors([1.0] * 10), 3) == pytest.approx(3.0)


def test_sigma_falls_back_to_sqrt_rule_for_long_lead_times():
    sigma = lead_time_error_sigma(_errors([2.0, -2.0, 2.0]), 9)
    assert sigma == pytest.approx(2.0 * 3)


def test_plan_reorders_below_reorder_point():
    forecast = pd.Series([10.0] * 28)
    errs = _errors([1.0] * 28)
    line = plan_product(
        product_code="X",
        model="m",
        forecast=forecast,
        errors=errs,
        on_hand=50,
        lead_time_days=7,
        unit_cost=2.0,
        service_level=0.95,
        review_period_days=7,
        baseline_errors=_errors([2.0] * 28),
    )
    z = NormalDist().inv_cdf(0.95)
    assert line.safety_stock == math.ceil(z * 7)
    assert line.reorder_point == math.ceil(70 + line.safety_stock)
    assert line.order_up_to == math.ceil(140 + line.safety_stock)
    assert line.reorder_now and line.order_qty == line.order_up_to - 50
    assert line.order_value == pytest.approx(line.order_qty * 2.0)
    assert line.baseline_safety_stock == math.ceil(z * 14)
    assert line.days_of_cover == 5.0


def test_plan_holds_when_stock_is_sufficient():
    line = plan_product(
        product_code="X",
        model="m",
        forecast=pd.Series([1.0] * 28),
        errors=_errors([0.5] * 28),
        on_hand=500,
        lead_time_days=7,
        unit_cost=1.0,
        service_level=0.9,
        review_period_days=7,
    )
    assert not line.reorder_now and line.order_qty == 0
