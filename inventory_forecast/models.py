"""Relational schema of the mini warehouse-management system.

``products`` 1 ── * ``inventory_batches`` 1 ── * ``inventory_transactions``

* A **batch** is one goods receipt of a product. It keeps both the received
  and the remaining quantity, so stock on hand is ``SUM(remaining_qty)`` and
  the full movement history can still be audited from the transactions.
* A **transaction** is an immutable ledger row: a receipt into a batch, a
  consumption (goods issue) out of a batch, or a manual adjustment.

Quantities are whole units (EA, packs, drums); fractional quantities would
call for ``Numeric`` columns on a database with a native decimal type.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import CheckConstraint, Date, DateTime, ForeignKey, Index, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from inventory_forecast.db import Base

TRX_RECEIPT = "RECEIPT"
TRX_CONSUMPTION = "CONSUMPTION"
TRX_ADJUSTMENT = "ADJUSTMENT"
TRX_TYPES = (TRX_RECEIPT, TRX_CONSUMPTION, TRX_ADJUSTMENT)


def utcnow() -> datetime:
    """Naive UTC timestamp (SQLite has no timezone-aware datetime type)."""
    return datetime.now(UTC).replace(tzinfo=None)


class Product(Base):
    __tablename__ = "products"

    product_code: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(50))
    uom: Mapped[str] = mapped_column(String(10))
    demand_profile: Mapped[str] = mapped_column(String(20))
    unit_cost: Mapped[float]
    lead_time_days: Mapped[int]
    shelf_life_days: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    batches: Mapped[list[InventoryBatch]] = relationship(back_populates="product")

    __table_args__ = (
        CheckConstraint("lead_time_days > 0", name="ck_products_lead_time"),
        CheckConstraint("unit_cost >= 0", name="ck_products_unit_cost"),
    )


class InventoryBatch(Base):
    __tablename__ = "inventory_batches"

    batch_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    product_code: Mapped[str] = mapped_column(ForeignKey("products.product_code"))
    received_qty: Mapped[int]
    remaining_qty: Mapped[int]
    received_at: Mapped[datetime] = mapped_column(DateTime)
    expiry_date: Mapped[date | None] = mapped_column(Date)

    product: Mapped[Product] = relationship(back_populates="batches")
    transactions: Mapped[list[InventoryTransaction]] = relationship(back_populates="batch")

    __table_args__ = (
        CheckConstraint("received_qty > 0", name="ck_batches_received_qty"),
        CheckConstraint(
            "remaining_qty >= 0 AND remaining_qty <= received_qty",
            name="ck_batches_remaining_qty",
        ),
        # Serves the FIFO lookup: oldest open batch of a product first.
        Index("ix_batches_fifo", "product_code", "received_at", "batch_id"),
    )


class InventoryTransaction(Base):
    __tablename__ = "inventory_transactions"

    trx_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    batch_id: Mapped[int] = mapped_column(ForeignKey("inventory_batches.batch_id"), index=True)
    trx_type: Mapped[str] = mapped_column(String(20))
    quantity: Mapped[int]
    occurred_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    reference: Mapped[str | None] = mapped_column(String(100))

    batch: Mapped[InventoryBatch] = relationship(back_populates="transactions")

    __table_args__ = (
        CheckConstraint("trx_type IN ('RECEIPT', 'CONSUMPTION', 'ADJUSTMENT')", name="ck_trx_type"),
        CheckConstraint("quantity > 0", name="ck_trx_quantity"),
        Index("ix_trx_type_time", "trx_type", "occurred_at"),
    )
