import pytest
from fastapi.testclient import TestClient

from inventory_forecast.api import create_app


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine)) as c:
        yield c


@pytest.fixture
def seeded_client(seeded_engine):
    with TestClient(create_app(seeded_engine)) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_receipt_and_fifo_consumption_flow(client, product):
    r1 = client.post(
        "/receipts", json={"product_code": "TEST-1", "quantity": 10, "received_at": "2025-01-01T08:00:00"}
    )
    r2 = client.post(
        "/receipts", json={"product_code": "TEST-1", "quantity": 10, "received_at": "2025-01-05T08:00:00"}
    )
    assert r1.status_code == r2.status_code == 201
    first, second = r1.json()["batch_id"], r2.json()["batch_id"]

    r = client.post("/consumption", json={"product_code": "TEST-1", "quantity": 12})
    assert r.status_code == 200
    assert r.json()["allocations"] == [
        {"batch_id": first, "quantity": 10},
        {"batch_id": second, "quantity": 2},
    ]
    [line] = client.get("/stock").json()
    assert line["on_hand"] == 8 and line["open_batches"] == 1
    batches = client.get("/products/TEST-1/batches", params={"include_empty": True}).json()
    assert [b["remaining_qty"] for b in batches] == [0, 8]


def test_consumption_errors(client, product):
    assert client.post("/consumption", json={"product_code": "TEST-1", "quantity": 1}).status_code == 409
    assert client.post("/consumption", json={"product_code": "NOPE", "quantity": 1}).status_code == 404
    assert client.post("/consumption", json={"product_code": "TEST-1", "quantity": 0}).status_code == 422


def test_products_and_forecast(seeded_client):
    codes = [p["product_code"] for p in seeded_client.get("/products").json()]
    assert codes == ["BIT-076", "HSE-12", "OIL-H20"]
    r = seeded_client.get("/forecast/BIT-076", params={"model": "weekday_average", "horizon": 14})
    body = r.json()
    assert r.status_code == 200 and len(body["points"]) == 14
    assert body["total"] == pytest.approx(sum(p["yhat"] for p in body["points"]), abs=0.1)
    assert seeded_client.get("/forecast/NOPE").status_code == 404
    assert seeded_client.get("/forecast/BIT-076", params={"model": "magic"}).status_code == 422


def test_replenishment_auto(seeded_client):
    r = seeded_client.get("/replenishment/OIL-H20")
    assert r.status_code == 200
    plan = r.json()
    assert plan["model"] != "prophet"
    assert plan["reorder_point"] >= plan["safety_stock"] >= 0
    assert plan["baseline_safety_stock"] is not None
