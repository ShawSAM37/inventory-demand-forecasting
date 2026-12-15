from datetime import datetime

from inventory_forecast.data import load_daily_demand
from inventory_forecast.inventory import consume_fifo, receive


def test_daily_demand_fills_gaps_with_zero(session, product):
    receive(session, "TEST-1", 100, received_at=datetime(2024, 12, 20))
    consume_fifo(session, "TEST-1", 3, occurred_at=datetime(2025, 1, 1, 10))
    consume_fifo(session, "TEST-1", 2, occurred_at=datetime(2025, 1, 1, 15))
    consume_fifo(session, "TEST-1", 4, occurred_at=datetime(2025, 1, 4, 9))
    session.commit()
    demand = load_daily_demand(session)
    # Starts at the first issue (not the earlier receipt), one row per day.
    assert list(demand.index.strftime("%m-%d")) == ["01-01", "01-02", "01-03", "01-04"]
    assert demand["TEST-1"].tolist() == [5.0, 0.0, 0.0, 4.0]


def test_empty_database(session, product):
    assert load_daily_demand(session).empty
