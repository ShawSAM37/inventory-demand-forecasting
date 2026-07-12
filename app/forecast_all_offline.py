# forecast_all_offline.py
import pandas as pd
from pathlib import Path
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine
from app.database import DATABASE_URL
from app.models import Product
from app.forecast_offline import load_daily_consumption, ensure_daily_series, forecast_df

FORECAST_DAYS = 30
OUT_DIR = Path("forecasts")
OUT_DIR.mkdir(exist_ok=True)

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)

def main():
    db = SessionLocal()
    products = [p.product_code for p in db.query(Product).all()]
    summary = []

    for code in products:
        df = load_daily_consumption(db, code)
        df = ensure_daily_series(df)

        # 1) Future predictions (next N days)
        fut_path = ""
        fut_total = ""
        fut_df = forecast_df(df, FORECAST_DAYS, future_only=True)
        if not fut_df.empty:
            fut_path = OUT_DIR / f"forecast_future_{code}_{FORECAST_DAYS}d.csv"
            fut_df.to_csv(fut_path, index=False)
            fut_total = f"{float(fut_df['yhat'].sum()):.2f}"

        # 2) Historical predictions (last N days of history for backtesting overlap)
        hist_path = ""
        hist_df = forecast_df(df, FORECAST_DAYS, future_only=False)
        if not hist_df.empty:
            hist_path = OUT_DIR / f"forecast_hist_{code}_{FORECAST_DAYS}d.csv"
            hist_df.to_csv(hist_path, index=False)

        status = "ok" if (fut_path or hist_path) else "skipped"
        print(f"✅ {code}: {status} | future_csv={str(fut_path) if fut_path else '-'} | hist_csv={str(hist_path) if hist_path else '-'}")

        summary.append({
            "product_code": code,
            "status": status,
            "future_csv": str(fut_path) if fut_path else "",
            "future_total_predicted": fut_total,
            "historical_csv": str(hist_path) if hist_path else ""
        })

    pd.DataFrame(summary).to_csv(OUT_DIR / f"summary_{FORECAST_DAYS}d.csv", index=False)
    db.close()

if __name__ == "__main__":
    main()
