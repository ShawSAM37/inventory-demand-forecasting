# forecast_all.py
import warnings
warnings.filterwarnings("ignore", message="Importing plotly failed", category=UserWarning)

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from prophet import Prophet
from pathlib import Path
from typing import List, Tuple

DB_URL = "sqlite:///./wms.db"
FORECAST_DAYS = 30
OUTPUT_DIR = Path("forecasts")
OUTPUT_DIR.mkdir(exist_ok=True)

engine = create_engine(DB_URL)
SessionLocal = sessionmaker(bind=engine)

def list_products() -> List[str]:
    from app.models import Product
    db = SessionLocal()
    try:
        return [p.product_code for p in db.query(Product).all()]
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
    return pd.read_sql(text(sql), engine, params={"product_code": product_code})

def ensure_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.groupby("ds", as_index=False)["y"].sum()
    all_days = pd.date_range(df["ds"].min(), df["ds"].max(), freq="D")
    df = df.set_index("ds").reindex(all_days, fill_value=0.0).rename_axis("ds").reset_index()
    return df

def forecast_one(product_code: str, periods: int) -> Tuple[str, str, float]:
    df = load_daily_consumption(product_code)
    df = ensure_daily_series(df)
    if len(df) < 2:
        return (product_code, "skipped (insufficient data)", 0.0)

    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    m.fit(df)
    future = m.make_future_dataframe(periods=periods)
    fcst = m.predict(future)
    out = fcst[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)

    out_file = OUTPUT_DIR / f"forecast_{product_code}_{periods}d.csv"
    out.to_csv(out_file, index=False)
    total = float(out["yhat"].sum())
    return (product_code, str(out_file), total)

def main():
    products = list_products()
    if not products:
        print("No products found.")
        return

    summary_rows = []
    for code in products:
        try:
            code, path_or_status, total = forecast_one(code, FORECAST_DAYS)
            if "skipped" in path_or_status:
                print(f"⚠️ {code}: {path_or_status}")
                summary_rows.append({
                    "product_code": code,
                    "status": path_or_status,
                    "forecast_csv": "",
                    "total_predicted": ""
                })
            else:
                print(f"✅ {code}: forecast saved -> {path_or_status} | total {FORECAST_DAYS}-day ≈ {total:.1f}")
                summary_rows.append({
                    "product_code": code,
                    "status": "ok",
                    "forecast_csv": path_or_status,
                    "total_predicted": f"{total:.2f}"
                })
        except Exception as e:
            print(f"❌ {code}: error {e}")
            summary_rows.append({
                "product_code": code,
                "status": f"error: {e}",
                "forecast_csv": "",
                "total_predicted": ""
            })

    # Write summary CSV
    summary_df = pd.DataFrame(summary_rows)
    summary_path = OUTPUT_DIR / f"summary_{FORECAST_DAYS}d.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSummary written to: {summary_path.resolve()}")

if __name__ == "__main__":
    main()
