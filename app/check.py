from app.database import SessionLocal
from app.models import Product, InventoryTransaction, InventoryBatch
from sqlalchemy import func

db = SessionLocal()

prods = db.query(Product).all()
print("Products:", [p.product_code for p in prods])

for p in prods:
    cnt = (
        db.query(func.count(InventoryTransaction.trx_id))
        .join(InventoryBatch, InventoryBatch.batch_id == InventoryTransaction.batch_id)
        .filter(
            InventoryBatch.product_code == p.product_code,
            InventoryTransaction.trx_type == "CONSUMPTION",
        )
        .scalar()
    )

    first_ts = (
        db.query(func.min(InventoryTransaction.timestamp))
        .join(InventoryBatch, InventoryBatch.batch_id == InventoryTransaction.batch_id)
        .filter(
            InventoryBatch.product_code == p.product_code,
            InventoryTransaction.trx_type == "CONSUMPTION",
        )
        .scalar()
    )

    last_ts = (
        db.query(func.max(InventoryTransaction.timestamp))
        .join(InventoryBatch, InventoryBatch.batch_id == InventoryTransaction.batch_id)
        .filter(
            InventoryBatch.product_code == p.product_code,
            InventoryTransaction.trx_type == "CONSUMPTION",
        )
        .scalar()
    )

    print(p.product_code, "consumption rows:", cnt, "range:", first_ts, "→", last_ts)

db.close()
