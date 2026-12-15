"""Warehouse operations: goods receipt, FIFO goods issue and stock queries.

The allocation rule lives in :func:`allocate_fifo`, a pure function, so the
API, the CLI and the history simulator all issue stock the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from inventory_forecast.models import (
    TRX_CONSUMPTION,
    TRX_RECEIPT,
    InventoryBatch,
    InventoryTransaction,
    Product,
    utcnow,
)


class InventoryError(Exception):
    """Base class for warehouse-operation errors."""


class UnknownProductError(InventoryError, LookupError):
    def __init__(self, product_code: str) -> None:
        super().__init__(f"Unknown product: {product_code}")
        self.product_code = product_code


class InsufficientStockError(InventoryError, ValueError):
    def __init__(self, requested: int, available: int) -> None:
        super().__init__(f"Insufficient stock: requested {requested}, available {available}")
        self.requested = requested
        self.available = available


@dataclass(frozen=True)
class Allocation:
    batch_id: int
    quantity: int


def allocate_fifo(open_batches: Sequence[tuple[int, int]], quantity: int) -> list[Allocation]:
    """Split ``quantity`` across batches, oldest first.

    ``open_batches`` is a sequence of ``(batch_id, remaining_qty)`` already in
    FIFO order (receipt time, then batch id). Raises
    :class:`InsufficientStockError` without allocating anything if the batches
    cannot cover the full quantity: a goods issue is all-or-nothing.
    """
    if quantity <= 0:
        raise ValueError("quantity must be positive")
    available = sum(remaining for _, remaining in open_batches)
    if available < quantity:
        raise InsufficientStockError(quantity, available)

    allocations: list[Allocation] = []
    outstanding = quantity
    for batch_id, remaining in open_batches:
        if outstanding == 0:
            break
        take = min(remaining, outstanding)
        if take > 0:
            allocations.append(Allocation(batch_id, take))
            outstanding -= take
    return allocations


def _require_product(session: Session, product_code: str) -> Product:
    product = session.get(Product, product_code)
    if product is None:
        raise UnknownProductError(product_code)
    return product


def receive(
    session: Session,
    product_code: str,
    quantity: int,
    *,
    received_at: datetime | None = None,
    expiry_date: date | None = None,
    reference: str | None = None,
) -> InventoryBatch:
    """Book a goods receipt as a new batch plus its RECEIPT transaction."""
    if quantity <= 0:
        raise ValueError("quantity must be positive")
    product = _require_product(session, product_code)
    received_at = received_at or utcnow()
    if expiry_date is None and product.shelf_life_days:
        expiry_date = (received_at + timedelta(days=product.shelf_life_days)).date()

    batch = InventoryBatch(
        product_code=product_code,
        received_qty=quantity,
        remaining_qty=quantity,
        received_at=received_at,
        expiry_date=expiry_date,
    )
    session.add(batch)
    session.flush()  # assigns batch_id
    session.add(
        InventoryTransaction(
            batch_id=batch.batch_id,
            trx_type=TRX_RECEIPT,
            quantity=quantity,
            occurred_at=received_at,
            reference=reference or "Goods receipt",
        )
    )
    session.flush()
    return batch


def consume_fifo(
    session: Session,
    product_code: str,
    quantity: int,
    *,
    occurred_at: datetime | None = None,
    reference: str | None = None,
) -> list[Allocation]:
    """Issue ``quantity`` units of a product from its oldest batches first.

    The batch rows are selected ``FOR UPDATE``: a no-op on SQLite (which locks
    the whole database on write) but a row lock on PostgreSQL/MySQL, so two
    concurrent issues cannot draw the same stock. The caller owns the
    transaction and decides when to commit.
    """
    _require_product(session, product_code)
    batches = list(
        session.scalars(
            select(InventoryBatch)
            .where(
                InventoryBatch.product_code == product_code,
                InventoryBatch.remaining_qty > 0,
            )
            .order_by(InventoryBatch.received_at, InventoryBatch.batch_id)
            .with_for_update()
        )
    )
    allocations = allocate_fifo([(b.batch_id, b.remaining_qty) for b in batches], quantity)

    occurred_at = occurred_at or utcnow()
    by_id = {b.batch_id: b for b in batches}
    for alloc in allocations:
        by_id[alloc.batch_id].remaining_qty -= alloc.quantity
        session.add(
            InventoryTransaction(
                batch_id=alloc.batch_id,
                trx_type=TRX_CONSUMPTION,
                quantity=alloc.quantity,
                occurred_at=occurred_at,
                reference=reference or "Goods issue (FIFO)",
            )
        )
    session.flush()
    return allocations


@dataclass(frozen=True)
class StockLine:
    product_code: str
    name: str
    uom: str
    on_hand: int
    open_batches: int
    oldest_receipt: datetime | None
    next_expiry: date | None


def stock_overview(session: Session) -> list[StockLine]:
    """Stock on hand per product, with the age of the oldest open batch."""
    open_batch = InventoryBatch.remaining_qty > 0
    stmt = (
        select(
            Product.product_code,
            Product.name,
            Product.uom,
            func.coalesce(func.sum(InventoryBatch.remaining_qty), 0),
            func.count(InventoryBatch.batch_id),
            func.min(InventoryBatch.received_at),
            func.min(InventoryBatch.expiry_date),
        )
        .outerjoin(InventoryBatch, (InventoryBatch.product_code == Product.product_code) & open_batch)
        .group_by(Product.product_code)
        .order_by(Product.product_code)
    )
    return [StockLine(*row) for row in session.execute(stmt)]


def on_hand(session: Session, product_code: str) -> int:
    _require_product(session, product_code)
    total = session.scalar(
        select(func.coalesce(func.sum(InventoryBatch.remaining_qty), 0)).where(
            InventoryBatch.product_code == product_code
        )
    )
    return int(total or 0)
