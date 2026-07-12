# app/fifo.py
from decimal import Decimal
from datetime import datetime
from sqlalchemy.orm import Session
from sqlalchemy import and_
from app.models import InventoryBatch, InventoryTransaction

def fifo_consume(db: Session, product_code: str, qty_needed: Decimal) -> list[int]:
    if qty_needed <= 0:
        raise ValueError("Quantity must be > 0")

    # Lock-like behavior is limited in SQLite; we keep it simple for local runs.
    batches = (
        db.query(InventoryBatch)
        .filter(
            and_(
                InventoryBatch.product_code == product_code,
                InventoryBatch.is_active == True,
                InventoryBatch.quantity > 0,
            )
        )
        .order_by(InventoryBatch.goods_receipt_date.asc(), InventoryBatch.batch_id.asc())
        .all()
    )

    total_available = sum(b.quantity for b in batches)
    if total_available < qty_needed:
        raise ValueError(f"Insufficient stock: need {qty_needed}, available {total_available}")

    remaining = qty_needed
    affected_batches = []

    for b in batches:
        if remaining <= 0:
            break
        take = min(b.quantity, remaining)
        b.quantity -= take
        if b.quantity == 0:
            b.is_active = False

        trx = InventoryTransaction(
            batch_id=b.batch_id,
            trx_type="CONSUMPTION",
            quantity=take,
            timestamp=datetime.utcnow(),
            reference=f"FIFO consume {take} from batch {b.batch_id}",
        )
        db.add(trx)
        affected_batches.append(b.batch_id)
        remaining -= take

    db.commit()
    return affected_batches
