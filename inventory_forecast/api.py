"""REST API for the mini-WMS (FastAPI).

Run with ``python -m inventory_forecast serve`` and open http://127.0.0.1:8000/docs
for the interactive OpenAPI documentation.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import date, datetime
from enum import Enum
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from inventory_forecast import __version__
from inventory_forecast.db import init_db, make_engine, make_session_factory
from inventory_forecast.forecasters import MODELS
from inventory_forecast.inventory import (
    InsufficientStockError,
    UnknownProductError,
    consume_fifo,
    receive,
    stock_overview,
)
from inventory_forecast.models import InventoryBatch, Product

# ---------------------------------------------------------------- schemas


class ProductOut(BaseModel):
    product_code: str
    name: str
    category: str
    uom: str
    demand_profile: str
    unit_cost: float
    lead_time_days: int
    shelf_life_days: int | None


class StockOut(BaseModel):
    product_code: str
    name: str
    uom: str
    on_hand: int
    open_batches: int
    oldest_receipt: datetime | None
    next_expiry: date | None


class BatchOut(BaseModel):
    batch_id: int
    product_code: str
    received_qty: int
    remaining_qty: int
    received_at: datetime
    expiry_date: date | None


class ReceiptIn(BaseModel):
    product_code: str
    quantity: int = Field(gt=0)
    received_at: datetime | None = None
    expiry_date: date | None = None
    reference: str | None = Field(default=None, max_length=100)


class ConsumptionIn(BaseModel):
    product_code: str
    quantity: int = Field(gt=0)
    occurred_at: datetime | None = None
    reference: str | None = Field(default=None, max_length=100)


class AllocationOut(BaseModel):
    batch_id: int
    quantity: int


class ConsumptionOut(BaseModel):
    product_code: str
    quantity: int
    allocations: list[AllocationOut]


class ForecastPoint(BaseModel):
    date: date
    yhat: float
    yhat_lower: float | None
    yhat_upper: float | None


class ForecastOut(BaseModel):
    product_code: str
    model: str
    horizon: int
    total: float
    points: list[ForecastPoint]


class PlanOut(BaseModel):
    product_code: str
    model: str
    on_hand: int
    lead_time_days: int
    avg_daily_forecast: float
    lead_time_demand: float
    sigma_lead_time: float
    safety_stock: int
    reorder_point: int
    order_up_to: int
    days_of_cover: float | None
    reorder_now: bool
    order_qty: int
    order_value: float
    baseline_safety_stock: int | None


ModelName = Enum("ModelName", {name: name for name in MODELS}, type=str)
PlanModelName = Enum("PlanModelName", {"auto": "auto", **{name: name for name in MODELS}}, type=str)

# ------------------------------------------------------------------ app


def get_session(request: Request) -> Iterator[Session]:
    session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()


SessionDep = Annotated[Session, Depends(get_session)]


def _optional(value: float) -> float | None:
    return None if math.isnan(value) else round(float(value), 3)


def create_app(engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        eng = engine or make_engine()
        init_db(eng)
        app.state.session_factory = make_session_factory(eng)
        yield
        if engine is None:
            eng.dispose()

    app = FastAPI(
        title="Mini-WMS: inventory demand forecasting",
        version=__version__,
        description="FIFO batch inventory, demand forecasts and replenishment plans.",
        lifespan=lifespan,
    )

    def require_product(session: Session, code: str) -> Product:
        product = session.get(Product, code)
        if product is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown product: {code}")
        return product

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/products", response_model=list[ProductOut], tags=["inventory"])
    def list_products(session: SessionDep):
        return session.scalars(select(Product).order_by(Product.product_code)).all()

    @app.get("/stock", response_model=list[StockOut], tags=["inventory"])
    def stock(session: SessionDep):
        return [vars(line) for line in stock_overview(session)]

    @app.get("/products/{product_code}/batches", response_model=list[BatchOut], tags=["inventory"])
    def list_batches(session: SessionDep, product_code: str, include_empty: bool = False):
        require_product(session, product_code)
        stmt = select(InventoryBatch).where(InventoryBatch.product_code == product_code)
        if not include_empty:
            stmt = stmt.where(InventoryBatch.remaining_qty > 0)
        return session.scalars(stmt.order_by(InventoryBatch.received_at, InventoryBatch.batch_id)).all()

    @app.post("/receipts", response_model=BatchOut, status_code=status.HTTP_201_CREATED, tags=["inventory"])
    def post_receipt(session: SessionDep, body: ReceiptIn):
        try:
            batch = receive(
                session,
                body.product_code,
                body.quantity,
                received_at=body.received_at,
                expiry_date=body.expiry_date,
                reference=body.reference,
            )
        except UnknownProductError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
        session.commit()
        return batch

    @app.post(
        "/consumption",
        response_model=ConsumptionOut,
        tags=["inventory"],
        responses={409: {"description": "Insufficient stock (nothing is issued)"}},
    )
    def post_consumption(session: SessionDep, body: ConsumptionIn):
        try:
            allocations = consume_fifo(
                session,
                body.product_code,
                body.quantity,
                occurred_at=body.occurred_at,
                reference=body.reference,
            )
        except UnknownProductError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
        except InsufficientStockError as exc:
            session.rollback()
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        session.commit()
        return ConsumptionOut(
            product_code=body.product_code,
            quantity=body.quantity,
            allocations=[AllocationOut(batch_id=a.batch_id, quantity=a.quantity) for a in allocations],
        )

    @app.get("/forecast/{product_code}", response_model=ForecastOut, tags=["forecasting"])
    def forecast(
        session: SessionDep,
        product_code: str,
        model: ModelName = ModelName.weekday_average,
        horizon: Annotated[int, Query(ge=1, le=180)] = 28,
    ):
        from inventory_forecast.pipeline import forecast_product

        require_product(session, product_code)
        fc = forecast_product(session, product_code, model.value, horizon)
        points = [
            ForecastPoint(
                date=ts.date(),
                yhat=round(row.yhat, 3),
                yhat_lower=_optional(row.yhat_lower),
                yhat_upper=_optional(row.yhat_upper),
            )
            for ts, row in fc.iterrows()
        ]
        return ForecastOut(
            product_code=product_code,
            model=model,
            horizon=horizon,
            total=round(float(fc["yhat"].sum()), 2),
            points=points,
        )

    @app.get("/replenishment/{product_code}", response_model=PlanOut, tags=["forecasting"])
    def replenishment(
        session: SessionDep,
        product_code: str,
        model: PlanModelName = PlanModelName.auto,
        service_level: Annotated[float, Query(gt=0.5, lt=1.0)] = 0.95,
    ):
        """Back-test, pick a model (``auto`` = best baseline by RMSSE) and size the next order."""
        from inventory_forecast.pipeline import plan_single_product

        require_product(session, product_code)
        line, _ = plan_single_product(session, product_code, model=model.value, service_level=service_level)
        return line.as_dict()

    return app


app = create_app()
