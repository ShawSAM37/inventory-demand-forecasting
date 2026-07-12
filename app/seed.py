# seed.py
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Any
from app.database import engine, SessionLocal, Base
from app.data_generator_min import run_min_generator
from app.models import Product, InventoryBatch, InventoryTransaction

DB_FILE = Path("wms.db")

@contextmanager
def session_scope():
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

def create_tables() -> None:
    Base.metadata.create_all(bind=engine)

def summarize(db) -> Dict[str, Any]:
    return {
        "products": db.query(Product).count(),
        "batches": db.query(InventoryBatch).count(),
        "transactions": db.query(InventoryTransaction).count(),
    }

def main() -> None:
    # Optional: reset
    # if DB_FILE.exists():
    #     DB_FILE.unlink()
    create_tables()
    with session_scope() as db:
        result = run_min_generator(db, n_products=10, batches_per_product=4, days_history=120)
        summary = summarize(db)
    print("=== Seed Result ===")
    print(result)
    print("=== DB Summary ===")
    print(summary)
    if DB_FILE.exists():
        print(f"SQLite file: {DB_FILE.resolve()}")

if __name__ == "__main__":
    main()
