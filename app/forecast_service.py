# app/forecast_service.py
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session
from prophet import Prophet
from typing import List, Dict, Any

def load_daily_consumption(db: Session, product_code: str) -> pd.DataFrame:
    sql = text("""
        SELECT DATE(t.timestamp) AS ds,
               SUM(CAST(t.quantity AS FLOAT)) AS y
        FROM inventory_transactions t
        JOIN inventory_batches b ON b.batch_id = t.batch_id
        WHERE b.product_code = :product_code
          AND t.trx_type = 'CONSUMPTION'
        GROUP BY DATE(t.timestamp)
        ORDER BY ds;
    """)
    df = pd.read_sql(sql, db.bind, params={"product_code": product_code})
    return df

def ensure_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.groupby("ds", as_index=False)["y"].sum()
    all_days = pd.date_range(df["ds"].min(), df["ds"].max(), freq="D")
    df = df.set_index("ds").reindex(all_days, fill_value=0.0).rename_axis("ds").reset_index()
    return df

def forecast_one(db: Session, product_code: str, days: int) -> Dict[str, Any]:
    df = load_daily_consumption(db, product_code)
    df = ensure_daily_series(df)
    if len(df) < 2:
        return {"product_code": product_code, "status": "insufficient_data"}

    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    m.fit(df)
    future = m.make_future_dataframe(periods=days)
    fcst = m.predict(future)
    out = fcst[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days)
    out["product_code"] = product_code
    return {
        "product_code": product_code,
        "status": "ok",
        "days": days,
        "total_predicted": float(out["yhat"].sum()),
        "forecast": out.to_dict(orient="records"),
    }

def forecast_all(db: Session, product_codes: List[str], days: int) -> Dict[str, Any]:
    results = []
    for code in product_codes:
        results.append(forecast_one(db, code, days))
    return {
        "status": "ok",
        "days": days,
        "results": results
    }
