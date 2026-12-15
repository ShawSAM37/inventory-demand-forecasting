"""Turn the transaction ledger into daily demand series."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from inventory_forecast.models import TRX_CONSUMPTION, InventoryTransaction, Product

_DAILY_CONSUMPTION_SQL = text(
    """
    SELECT b.product_code      AS product_code,
           DATE(t.occurred_at) AS ds,
           SUM(t.quantity)     AS y
    FROM inventory_transactions AS t
    JOIN inventory_batches      AS b ON b.batch_id = t.batch_id
    WHERE t.trx_type = :trx_type
    GROUP BY b.product_code, DATE(t.occurred_at)
    ORDER BY b.product_code, ds
    """
)


def history_bounds(session: Session) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Calendar period of the demand history.

    Starts at the first goods issue (opening-stock receipts can predate it)
    and ends at the last ledger entry of any kind, so a quiet final day still
    counts as a zero-demand day.
    """
    first = session.scalar(
        select(func.min(InventoryTransaction.occurred_at)).where(
            InventoryTransaction.trx_type == TRX_CONSUMPTION
        )
    )
    last = session.scalar(select(func.max(InventoryTransaction.occurred_at)))
    if first is None or last is None:
        return None
    return pd.Timestamp(first).normalize(), pd.Timestamp(last).normalize()


def load_daily_demand(session: Session) -> pd.DataFrame:
    """Daily consumed units, one column per product, one row per calendar day.

    Days without any goods issue are real zero-demand days (the warehouse is
    closed on Sundays, slow movers skip days), so the series are reindexed
    over the full ledger period and the gaps are filled with 0. A plain
    ``GROUP BY`` would silently drop those days and distort every model.
    """
    bounds = history_bounds(session)
    codes = list(session.scalars(select(Product.product_code).order_by(Product.product_code)))
    if bounds is None:
        return pd.DataFrame(columns=codes, dtype=float)

    rows = pd.read_sql(_DAILY_CONSUMPTION_SQL, session.connection(), params={"trx_type": TRX_CONSUMPTION})
    calendar = pd.date_range(*bounds, freq="D", name="ds")
    if rows.empty:
        return pd.DataFrame(0.0, index=calendar, columns=codes)
    rows["ds"] = pd.to_datetime(rows["ds"])
    wide = rows.pivot(index="ds", columns="product_code", values="y")
    wide = wide.reindex(index=calendar, columns=codes).fillna(0.0).astype(float)
    wide.columns.name = None
    return wide


def load_product_demand(session: Session, product_code: str) -> pd.Series:
    demand = load_daily_demand(session)
    if product_code not in demand.columns:
        raise KeyError(product_code)
    return demand[product_code].rename(product_code)
