# app/data_generator_min.py
from decimal import Decimal
from datetime import datetime, timedelta
from typing import List
import random
from sqlalchemy.orm import Session
from app.models import Product, InventoryBatch, InventoryTransaction

class MiniDataGenerator:
    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.now = datetime.utcnow()

    def _rnd(self, a: int, b: int) -> int:
        return random.randint(a, b)

    def generate_products(self, db: Session, count: int = 10) -> List[Product]:
        items = []
        for i in range(1, count + 1):
            code = f"PROD-{i:03d}"
            name = f"Sample Product {i:03d}"
            uom = random.choice(["EA", "KG", "L"])
            shelf = random.choice([None, 180, 365])
            p = Product(product_code=code, name=name, uom=uom, shelf_life_days=shelf)
            db.add(p)
            items.append(p)
        db.commit()
        return items

    def generate_batches(self, db: Session, product_code: str, n: int = 4) -> List[InventoryBatch]:
        batches = []
        for _ in range(n):
            days_ago = self._rnd(60, 120)
            gr_date = self.now - timedelta(days=days_ago)
            qty = Decimal(str(self._rnd(300, 1200)))
            expiry = gr_date + timedelta(days=self._rnd(180, 720))
            b = InventoryBatch(
                product_code=product_code,
                quantity=qty,
                goods_receipt_date=gr_date,
                expiry_date=expiry,
                is_active=True
            )
            db.add(b)
            db.flush()
            db.add(InventoryTransaction(
                batch_id=b.batch_id,
                trx_type="RECEIPT",
                quantity=qty,
                timestamp=gr_date,
                reference="Initial receipt"
            ))
            batches.append(b)
        db.commit()
        return batches

    def generate_consumption_history(self, db: Session, batches: List[InventoryBatch], days: int = 120):
        start = self.now - timedelta(days=days)
        for i in range(days):
            day = start + timedelta(days=i)
            b = random.choice(batches)
            draw = Decimal(str(self._rnd(5, 20)))
            take = draw if b.quantity >= draw else b.quantity
            if take <= 0:
                non_empty = [x for x in batches if x.quantity > 0]
                if not non_empty:
                    break
                b = random.choice(non_empty)
                take = Decimal("1.0") if b.quantity >= 1 else b.quantity
                if take <= 0:
                    break
            b.quantity -= take
            if b.quantity == 0:
                b.is_active = False
            db.add(InventoryTransaction(
                batch_id=b.batch_id,
                trx_type="CONSUMPTION",
                quantity=take,
                timestamp=day,
                reference="synthetic daily usage"
            ))
        db.commit()

def run_min_generator(db: Session, n_products: int = 10, batches_per_product: int = 4, days_history: int = 120):
    if db.query(Product).count() > 0:
        return {"status": "skipped", "reason": "products already exist"}
    gen = MiniDataGenerator(seed=42)
    products = gen.generate_products(db, n_products)
    total_batches = 0
    for p in products:
        batches = gen.generate_batches(db, p.product_code, batches_per_product)
        gen.generate_consumption_history(db, batches, days_history)
        total_batches += len(batches)
    total_trx = db.query(InventoryTransaction).count()
    return {"status": "ok", "products": len(products), "batches": total_batches, "transactions": total_trx}
