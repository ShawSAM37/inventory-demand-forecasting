# report_forecasts.py
import pandas as pd
import requests
from pathlib import Path
import matplotlib.pyplot as plt

API_BASE = "http://localhost:8000"
DAYS = 30
OUT_DIR = Path("reports")
OUT_DIR.mkdir(exist_ok=True)

def fetch_all_forecasts(days: int) -> pd.DataFrame:
    resp = requests.get(f"{API_BASE}/forecast/all", params={"days": days}, timeout=60)
    resp.raise_for_status()
    data = resp.json()["results"]
    rows = []
    for r in data:
        if r.get("status") != "ok":
            continue
        for rec in r["forecast"]:
            rows.append({
                "product_code": r["product_code"],
                "date": rec["ds"],
                "yhat": rec["yhat"],
                "yhat_lower": rec["yhat_lower"],
                "yhat_upper": rec["yhat_upper"],
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

def tabulate_totals(df: pd.DataFrame) -> pd.DataFrame:
    totals = df.groupby("product_code", as_index=False)["yhat"].sum()
    totals = totals.rename(columns={"yhat": f"predicted_total_{DAYS}d"})
    return totals.sort_values(f"predicted_total_{DAYS}d", ascending=False)

def save_tables(df: pd.DataFrame, totals: pd.DataFrame):
    df.to_csv(OUT_DIR / f"forecast_daily_{DAYS}d.csv", index=False)
    totals.to_csv(OUT_DIR / f"forecast_totals_{DAYS}d.csv", index=False)
    print(f"Saved tables:\n- {OUT_DIR / f'forecast_daily_{DAYS}d.csv'}\n- {OUT_DIR / f'forecast_totals_{DAYS}d.csv'}")

def plot_per_product(df: pd.DataFrame):
    for p, sub in df.groupby("product_code"):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(sub["date"], sub["yhat"], label="Forecast", color="#1f77b4")
        ax.fill_between(sub["date"], sub["yhat_lower"], sub["yhat_upper"], color="#1f77b4", alpha=0.2, label="95% CI")
        ax.set_title(f"{p} — {DAYS}-day forecast")
        ax.set_xlabel("Date")
        ax.set_ylabel("Predicted demand")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out = OUT_DIR / f"{p}_forecast_{DAYS}d.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
    print("Saved per-product PNG charts in reports/")

def plot_small_multiples(df: pd.DataFrame, max_products: int = 9):
    products = df["product_code"].unique()[:max_products]
    n = len(products)
    if n == 0:
        return
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3), sharex=True, sharey=False)
    axes = axes.flatten() if n > 1 else [axes]
    for i, p in enumerate(products):
        sub = df[df["product_code"] == p]
        ax = axes[i]
        ax.plot(sub["date"], sub["yhat"], color="#1f77b4")
        ax.fill_between(sub["date"], sub["yhat_lower"], sub["yhat_upper"], color="#1f77b4", alpha=0.2)
        ax.set_title(p, fontsize=10)
        ax.grid(True, alpha=0.3)
    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{DAYS}-day Forecasts (first {len(products)} products)", y=0.98, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = OUT_DIR / f"forecasts_grid_{DAYS}d.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved small-multiples grid: {out}")

def main():
    df = fetch_all_forecasts(DAYS)
    if df.empty:
        print("No forecast data returned. Ensure API is running and data exists.")
        return
    totals = tabulate_totals(df)
    save_tables(df, totals)
    plot_per_product(df)
    plot_small_multiples(df, max_products=9)

if __name__ == "__main__":
    main()
