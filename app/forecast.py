# forecast.py
import warnings
warnings.filterwarnings("ignore", message="Importing plotly failed", category=UserWarning)

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy import func
from prophet import Prophet
from pathlib import Path

DB_URL = "sqlite:///./wms.db"
PRODUCT_CODE = ""   # leave blank to auto-select best product
FORECAST_DAYS = 30
OUTPUT_DIR = Path(".")

engine = create_engine(DB_URL)
SessionLocal = sessionmaker(bind=engine)

def pick_best_product() -> str:
    # choose product with the most CONSUMPTION rows
    from app.models import Product, InventoryBatch, InventoryTransaction
    db: Session = SessionLocal()
    try:
        rows = []
        prods = db.query(Product).all()
        for p in prods:
            cnt = db.query(func.count(InventoryTransaction.trx_id))\
                .join(InventoryBatch, InventoryBatch.batch_id==InventoryTransaction.batch_id)\
                .filter(InventoryBatch.product_code==p.product_code,
                        InventoryTransaction.trx_type=="CONSUMPTION")\
                .scalar()
            rows.append((p.product_code, cnt))
        rows.sort(key=lambda x: x[1], reverse=True)
        return rows[0][0] if rows and rows[0][1] and rows[0][1] >= 2 else ""
    finally:
        db.close()

def load_daily_consumption(product_code: str) -> pd.DataFrame:
    sql = """
    SELECT DATE(t.timestamp) AS ds,
           SUM(CAST(t.quantity AS FLOAT)) AS y
    FROM inventory_transactions t
    JOIN inventory_batches b ON b.batch_id = t.batch_id
    WHERE b.product_code = :product_code
      AND t.trx_type = 'CONSUMPTION'
    GROUP BY DATE(t.timestamp)
    ORDER BY ds;
    """
    df = pd.read_sql(text(sql), engine, params={"product_code": product_code})
    return df

def ensure_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.groupby("ds", as_index=False)["y"].sum()
    all_days = pd.date_range(df["ds"].min(), df["ds"].max(), freq="D")
    df = df.set_index("ds").reindex(all_days, fill_value=0.0).rename_axis("ds").reset_index()
    return df

def run_forecast(product_code: str, periods: int):
    df = load_daily_consumption(product_code)
    df = ensure_daily_series(df)
    if len(df) < 2:
        print(f"Not enough data to forecast for {product_code} (need ≥2 days).")
        return
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    m.fit(df)
    future = m.make_future_dataframe(periods=periods)
    fcst = m.predict(future)
    out = fcst[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)
    out_file = OUTPUT_DIR / f"forecast_{product_code}_{periods}d.csv"
    out.to_csv(out_file, index=False)
    total = out["yhat"].sum()
    print(f"✅ {product_code}: forecast saved -> {out_file.resolve()} | total {periods}-day demand ≈ {total:.1f}")

if __name__ == "__main__":
    code = PRODUCT_CODE.strip() or pick_best_product()
    if not code:
        print("No suitable product found with ≥2 consumption rows.")
    else:
        run_forecast(code, FORECAST_DAYS)
s