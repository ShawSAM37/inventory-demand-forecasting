# app/main.py
from decimal import Decimal
from fastapi import FastAPI, HTTPException, Query
from sqlalchemy.orm import Session
from app.database import Base, engine, SessionLocal
from app.models import Product, InventoryBatch
from app.fifo import fifo_consume
from typing import List
from sqlalchemy.orm import Session
from app.models import Product
from app.forecast_service import forecast_one, forecast_all
from app.database import SessionLocal

Base.metadata.create_all(bind=engine)
app = FastAPI(title="Mini WMS (Local)")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/")
def health():
    return {"status": "ok"}

@app.get("/products")
def list_products():
    db: Session = next(get_db())
    items = db.query(Product).all()
    return [{"product_code": p.product_code, "name": p.name, "uom": p.uom} for p in items]

@app.get("/batches")
def list_batches(product_code: str | None = None, active_only: bool = True):
    db: Session = next(get_db())
    q = db.query(InventoryBatch)
    if product_code:
        q = q.filter(InventoryBatch.product_code == product_code)
    if active_only:
        q = q.filter(InventoryBatch.is_active == True)
    rows = q.order_by(InventoryBatch.goods_receipt_date.asc(), InventoryBatch.batch_id.asc()).all()
    return [
        {
            "batch_id": r.batch_id,
            "product_code": r.product_code,
            "quantity": float(r.quantity),
            "goods_receipt_date": r.goods_receipt_date.isoformat(),
            "is_active": r.is_active,
        }
        for r in rows
    ]

@app.post("/consume")
def consume(product_code: str = Query(...), quantity: float = Query(..., gt=0)):
    db: Session = next(get_db())
    try:
        affected = fifo_consume(db, product_code, Decimal(str(quantity)))
        return {"status": "success", "batches_affected": affected, "quantity": quantity}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
@app.get("/forecast")
def get_forecast(product_code: str, days: int = 30):
    db: Session = next(get_db())
    return forecast_one(db, product_code, days)

@app.get("/forecast/all")
def get_forecasts(days: int = 30):
    db: Session = next(get_db())
    codes: List[str] = [p.product_code for p in db.query(Product).all()]
    return forecast_all(db, codes, days)