from datetime import datetime

import pytest

from inventory_forecast.inventory import (
    Allocation,
    InsufficientStockError,
    UnknownProductError,
    allocate_fifo,
    consume_fifo,
    on_hand,
    receive,
    stock_overview,
)
from inventory_forecast.models import TRX_CONSUMPTION, InventoryTransaction


class TestAllocateFifo:
    def test_takes_oldest_batch_first(self):
        assert allocate_fifo([(1, 10), (2, 10)], 4) == [Allocation(1, 4)]

    def test_splits_across_batches_in_order(self):
        assert allocate_fifo([(1, 3), (2, 5), (3, 9)], 10) == [
            Allocation(1, 3),
            Allocation(2, 5),
            Allocation(3, 2),
        ]

    def test_exact_quantity_empties_batches(self):
        assert allocate_fifo([(1, 3), (2, 2)], 5) == [Allocation(1, 3), Allocation(2, 2)]

    def test_skips_empty_batches(self):
        assert allocate_fifo([(1, 0), (2, 5)], 2) == [Allocation(2, 2)]

    def test_insufficient_stock_allocates_nothing(self):
        with pytest.raises(InsufficientStockError) as err:
            allocate_fifo([(1, 3), (2, 2)], 6)
        assert (err.value.requested, err.value.available) == (6, 5)

    @pytest.mark.parametrize("qty", [0, -1])
    def test_rejects_non_positive_quantity(self, qty):
        with pytest.raises(ValueError):
            allocate_fifo([(1, 5)], qty)


def test_receive_creates_batch_and_receipt(session, product):
    batch = receive(session, "TEST-1", 50, received_at=datetime(2025, 1, 1, 8))
    session.commit()
    assert batch.remaining_qty == batch.received_qty == 50
    assert [t.trx_type for t in batch.transactions] == ["RECEIPT"]
    assert on_hand(session, "TEST-1") == 50


def test_consume_fifo_uses_receipt_order_not_insert_order(session, product):
    newer = receive(session, "TEST-1", 10, received_at=datetime(2025, 2, 1))
    older = receive(session, "TEST-1", 10, received_at=datetime(2025, 1, 1))
    allocations = consume_fifo(session, "TEST-1", 15)
    session.commit()
    assert allocations == [Allocation(older.batch_id, 10), Allocation(newer.batch_id, 5)]
    assert older.remaining_qty == 0 and newer.remaining_qty == 5
    issued = session.query(InventoryTransaction).filter_by(trx_type=TRX_CONSUMPTION).count()
    assert issued == 2


def test_insufficient_stock_changes_nothing(session, product):
    receive(session, "TEST-1", 5)
    session.commit()
    with pytest.raises(InsufficientStockError):
        consume_fifo(session, "TEST-1", 6)
    session.rollback()
    assert on_hand(session, "TEST-1") == 5
    assert session.query(InventoryTransaction).filter_by(trx_type=TRX_CONSUMPTION).count() == 0


def test_unknown_product(session):
    with pytest.raises(UnknownProductError):
        receive(session, "NOPE", 1)
    with pytest.raises(UnknownProductError):
        consume_fifo(session, "NOPE", 1)


def test_shelf_life_sets_expiry(session, product):
    product.shelf_life_days = 30
    batch = receive(session, "TEST-1", 1, received_at=datetime(2025, 1, 1))
    assert str(batch.expiry_date) == "2025-01-31"


def test_stock_overview_includes_products_without_stock(session, product):
    [line] = stock_overview(session)
    assert (line.product_code, line.on_hand, line.open_batches) == ("TEST-1", 0, 0)
