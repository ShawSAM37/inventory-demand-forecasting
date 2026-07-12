# app/models.py
from sqlalchemy import (
    Column, Integer, String, Numeric, DateTime, Boolean, ForeignKey, Index
)
from sqlalchemy.orm import relationship
from datetime import datetime
from app.database import Base

class Product(Base):
    __tablename__ = "products"
    product_code = Column(String(50), primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    uom = Column(String(20), nullable=False)
    shelf_life_days = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    batches = relationship("InventoryBatch", back_populates="product")

class InventoryBatch(Base):
    __tablename__ = "inventory_batches"
    batch_id = Column(Integer, primary_key=True, autoincrement=True)
    product_code = Column(String(50), ForeignKey("products.product_code"), index=True, nullable=False)
    quantity = Column(Numeric(14, 4), nullable=False)
    goods_receipt_date = Column(DateTime, default=datetime.utcnow, index=True, nullable=False)
    expiry_date = Column(DateTime, nullable=True)
    is_active = Column(Boolean, default=True, index=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    product = relationship("Product", back_populates="batches")
    transactions = relationship("InventoryTransaction", back_populates="batch")
    __table_args__ = (
        Index("idx_fifo", "product_code", "is_active", "goods_receipt_date", "batch_id"),
    )

class InventoryTransaction(Base):
    __tablename__ = "inventory_transactions"
    trx_id = Column(Integer, primary_key=True, autoincrement=True)
    batch_id = Column(Integer, ForeignKey("inventory_batches.batch_id"), index=True, nullable=False)
    trx_type = Column(String(20), nullable=False)  # RECEIPT | CONSUMPTION | ADJUSTMENT
    quantity = Column(Numeric(14, 4), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True, nullable=False)
    reference = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    batch = relationship("InventoryBatch", back_populates="transactions")
