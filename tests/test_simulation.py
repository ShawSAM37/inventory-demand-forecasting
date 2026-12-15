from collections import defaultdict
from datetime import date

import numpy as np
import pytest

from inventory_forecast.simulate import CATALOG, WEEKLY_PATTERN, simulate_history

END = date(2025, 7, 31)


@pytest.fixture(scope="module")
def history():
    return simulate_history(END, 365, seed=11)


def test_is_deterministic():
    a = simulate_history(END, 120, seed=3)
    b = simulate_history(END, 120, seed=3)
    assert a.transactions == b.transactions


def test_covers_catalog_and_period(history):
    assert [p["product_code"] for p in history.products] == [s.code for s in CATALOG]
    issues = [t for t in history.transactions if t["trx_type"] == "CONSUMPTION"]
    assert min(t["occurred_at"].date() for t in issues) >= history.start_date
    assert max(t["occurred_at"].date() for t in issues) <= END


def test_warehouse_is_closed_on_sundays(history):
    assert WEEKLY_PATTERN[6] == 0
    assert all(
        t["occurred_at"].weekday() != 6 for t in history.transactions if t["trx_type"] == "CONSUMPTION"
    )


def test_ledger_balances_per_batch(history):
    issued = defaultdict(int)
    for t in history.transactions:
        if t["trx_type"] == "CONSUMPTION":
            issued[t["batch_id"]] += t["quantity"]
    for b in history.batches:
        assert 0 <= b["remaining_qty"] <= b["received_qty"]
        assert b["received_qty"] - issued[b["batch_id"]] == b["remaining_qty"]


def test_stock_is_issued_fifo_and_never_before_receipt(history):
    """Replay the ledger: every issue must come from the oldest batch with stock."""
    batches = {b["batch_id"]: b for b in history.batches}
    remaining = {}
    events = sorted(history.transactions, key=lambda t: (t["occurred_at"], t["trx_type"] != "RECEIPT"))
    for t in events:
        batch = batches[t["batch_id"]]
        code = batch["product_code"]
        if t["trx_type"] == "RECEIPT":
            remaining[t["batch_id"]] = t["quantity"]
            continue
        assert t["batch_id"] in remaining, "issued from a batch before it was received"
        older_with_stock = [
            bid
            for bid, qty in remaining.items()
            if qty > 0
            and batches[bid]["product_code"] == code
            and (batches[bid]["received_at"], bid) < (batch["received_at"], t["batch_id"])
        ]
        assert not older_with_stock, f"FIFO violated for {code}"
        remaining[t["batch_id"]] -= t["quantity"]
        assert remaining[t["batch_id"]] >= 0


def test_service_level_is_realistic(history):
    fill_rates = np.array([s.fill_rate for s in history.stats])
    assert (fill_rates > 0.85).all() and (fill_rates <= 1).all()
