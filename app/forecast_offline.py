# app/forecast_offline.py
import warnings
warnings.filterwarnings("ignore", message="Importing plotly failed")

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session
from prophet import Prophet

def load_daily_consumption(db: Session, product_code: str) -> pd.DataFrame:
    """
    Returns a daily DataFrame with columns: ds (datetime64[ns]), y (float)
    """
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
    if not df.empty:
        df["ds"] = pd.to_datetime(df["ds"])
    return df

def ensure_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fills missing days between min(ds) and max(ds) with y=0 to ensure a contiguous
    daily time series Prophet can fit robustly. [Prophet expects ds,y columns] [web:22][web:117]
    """
    if df.empty:
        return df
    df = df.groupby("ds", as_index=False)["y"].sum()
    all_days = pd.date_range(df["ds"].min(), df["ds"].max(), freq="D")
    df = df.set_index("ds").reindex(all_days, fill_value=0.0).rename_axis("ds").reset_index()
    return df

def forecast_df(df: pd.DataFrame, days: int, future_only: bool = True) -> pd.DataFrame:
    """
    Trains Prophet and returns a DataFrame of predictions with columns:
    ds, yhat, yhat_lower, yhat_upper

    - future_only=True: return the next `days` future predictions. [web:22]
    - future_only=False: return the last `days` historical predictions to enable
      overlap with actuals for backtesting comparison. [web:109]
    """
    if len(df) < 2:
        return pd.DataFrame(columns=["ds", "yhat", "yhat_lower", "yhat_upper"])

    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    m.fit(df)

    if future_only:
        future = m.make_future_dataframe(periods=days)  # adds future days after max(ds) [web:22]
        fcst = m.predict(future)
        return fcst[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days)
    else:
        # No future periods; get in-sample predictions over history (then slice last N days) [web:109]
        future = m.make_future_dataframe(periods=0)
        fcst = m.predict(future)
        hist = fcst[["ds", "yhat", "yhat_lower", "yhat_upper"]]
        return hist.iloc[-days:]
