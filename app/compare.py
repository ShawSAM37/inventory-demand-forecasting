# compare_actuals_vs_forecast.py
import warnings
warnings.filterwarnings("ignore", message="Importing plotly failed")

import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path
import matplotlib.pyplot as plt
from tabulate import tabulate
import numpy as np

DB_URL = "sqlite:///./wms.db"
FORECAST_DAYS = 30
FORECAST_DIR = Path("forecasts")
OUT_DIR = Path("comparisons")
OUT_DIR.mkdir(exist_ok=True)

def load_actuals(engine, days: int) -> pd.DataFrame:
    sql = text(f"""
        WITH daily AS (
            SELECT
                b.product_code AS product_code,
                DATE(t.timestamp) AS ds,
                SUM(CAST(t.quantity AS FLOAT)) AS actual_y
            FROM inventory_transactions t
            JOIN inventory_batches b ON b.batch_id = t.batch_id
            WHERE t.trx_type = 'CONSUMPTION'
            GROUP BY b.product_code, DATE(t.timestamp)
        )
        SELECT product_code, ds, actual_y
        FROM daily
        WHERE ds >= DATE('now', '-{days} day')
        ORDER BY product_code, ds;
    """)
    with create_engine(DB_URL, connect_args={"check_same_thread": False}).connect() as conn:
        df = pd.read_sql(sql, conn)
    if not df.empty:
        df["ds"] = pd.to_datetime(df["ds"])
    return df

def load_hist_forecasts(days: int) -> pd.DataFrame:
    files = list(FORECAST_DIR.glob(f"forecast_hist_*_{days}d.csv"))
    rows = []
    for f in files:
        # filename: forecast_hist_{code}_{days}d.csv
        parts = f.name.split("_")
        # ['forecast', 'hist', '{code}', '{days}d.csv']
        if len(parts) < 4:
            continue
        code = parts[2]
        df = pd.read_csv(f)
        if df.empty:
            continue
        df["product_code"] = code
        df["ds"] = pd.to_datetime(df["ds"])
        rows.append(df[["product_code", "ds", "yhat", "yhat_lower", "yhat_upper"]])
    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame(columns=["product_code", "ds", "yhat", "yhat_lower", "yhat_upper"])

def join_actuals_forecasts(actuals: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    df = actuals.merge(preds, on=["product_code", "ds"], how="inner")
    if df.empty:
        return df
    df["abs_err"] = (df["actual_y"] - df["yhat"]).abs()
    denom = df["actual_y"].replace({0: np.nan})
    df["pct_err"] = (df["abs_err"] / denom) * 100.0
    return df

def compute_metrics(df_joined: pd.DataFrame) -> pd.DataFrame:
    if df_joined.empty:
        return pd.DataFrame(columns=["product_code","days_compared","MAE","MAPE"])
    agg = df_joined.groupby("product_code").agg(
        days_compared=("ds", "count"),
        MAE=("abs_err", "mean"),
        MAPE=("pct_err", "mean")
    ).reset_index()
    agg["MAE"] = agg["MAE"].round(2)
    agg["MAPE"] = agg["MAPE"].round(2)
    return agg

def save_outputs(df_joined: pd.DataFrame, metrics: pd.DataFrame, days: int):
    daily_path = OUT_DIR / f"actual_vs_forecast_hist_{days}d.csv"
    metrics_path = OUT_DIR / f"metrics_hist_{days}d.csv"
    df_joined.to_csv(daily_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    print(f"Saved:\n- {daily_path}\n- {metrics_path}")
    if not metrics.empty:
        print("\nAccuracy (historical backtest):")
        print(tabulate(metrics.sort_values("MAPE", na_position="last"),
                       headers="keys", tablefmt="github", showindex=False, floatfmt=".2f"))

def plot_overlays(df_joined: pd.DataFrame, days: int, max_products: int = 6):
    if df_joined.empty:
        return
    products = df_joined["product_code"].unique()[:max_products]
    for p in products:
        sub = df_joined[df_joined["product_code"] == p].sort_values("ds").copy()
        if sub.empty: continue
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(sub["ds"], sub["actual_y"], label="Actual", color="#2ca02c")
        ax.plot(sub["ds"], sub["yhat"], label="Forecast (hist)", color="#1f77b4")
        ax.fill_between(sub["ds"], sub["yhat_lower"], sub["yhat_upper"], color="#1f77b4", alpha=0.15, label="95% CI")
        ax.set_title(f"{p} — last {days} days: Actual vs Historical Forecast")
        ax.set_xlabel("Date"); ax.set_ylabel("Units"); ax.grid(True, alpha=0.3); ax.legend()
        fig.tight_layout()
        out = OUT_DIR / f"{p}_actual_vs_hist_{days}d.png"
        fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved overlays (historical) for up to {len(products)} products in {OUT_DIR}")

def main():
    actuals = load_actuals(create_engine(DB_URL, connect_args={"check_same_thread": False}), FORECAST_DAYS)
    preds = load_hist_forecasts(FORECAST_DAYS)
    if actuals.empty:
        print("No actuals found. Seed and ensure consumption history exists.")
        return
    if preds.empty:
        print("No historical forecast CSVs found. Run forecast_all_offline.py first (it now writes forecast_hist_* files).")
        return
    joined = join_actuals_forecasts(actuals, preds)
    if joined.empty:
        print("No overlapping dates in historical comparison. Verify timestamps and ranges.")
        return
    metrics = compute_metrics(joined)
    save_outputs(joined, metrics, FORECAST_DAYS)
    plot_overlays(joined, FORECAST_DAYS, max_products=6)

if __name__ == "__main__":
    main()
