# report_offline.py
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from tabulate import tabulate

FORECAST_DAYS = 30
FORECAST_DIR = Path("forecasts")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

def load_all_forecasts() -> pd.DataFrame:
    files = list(FORECAST_DIR.glob(f"forecast_*_{FORECAST_DAYS}d.csv"))
    rows = []
    for f in files:
        # filename: forecast_{code}_{days}d.csv
        parts = f.name.split("_")
        # accept both forecast_future_* and forecast_hist_* as well
        # pattern examples: forecast_PROD-001_30d.csv OR forecast_future_PROD-001_30d.csv
        if len(parts) >= 3 and parts[0] == "forecast" and parts[-1].endswith("d.csv"):
            if parts[1] in ("future", "hist"):
                code = parts[2]
            else:
                code = parts[1]
        else:
            # fallback: original simple pattern
            code = f.name.split("_")[1]

        df = pd.read_csv(f)
        if df.empty:
            continue
        df["product_code"] = code
        df["ds"] = pd.to_datetime(df["ds"])
        rows.append(df[["product_code", "ds", "yhat", "yhat_lower", "yhat_upper"]])

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["product_code", "ds", "yhat", "yhat_lower", "yhat_upper"]
    )

def save_tables(df: pd.DataFrame):
    daily = df.rename(columns={"ds": "date"})[
        ["product_code", "date", "yhat", "yhat_lower", "yhat_upper"]
    ]
    totals = (
        daily.groupby("product_code", as_index=False)["yhat"]
        .sum()
        .rename(columns={"yhat": f"predicted_total_{FORECAST_DAYS}d"})
        .sort_values(f"predicted_total_{FORECAST_DAYS}d", ascending=False)
    )
    daily_path = REPORT_DIR / f"forecast_daily_{FORECAST_DAYS}d.csv"
    totals_path = REPORT_DIR / f"forecast_totals_{FORECAST_DAYS}d.csv"
    daily.to_csv(daily_path, index=False)
    totals.to_csv(totals_path, index=False)
    print(f"Saved:\n- {daily_path}\n- {totals_path}")
    print("\nTop totals:")
    print(
        tabulate(
            totals.head(10),
            headers="keys",
            tablefmt="github",
            showindex=False,
            floatfmt=".2f",
        )
    )

def plot_per_product(df: pd.DataFrame, limit: int | None = None):
    """
    Generate one PNG per product in reports/. Set limit to cap the number of products.
    """
    products = df["product_code"].unique()
    if limit is not None:
        products = products[:limit]

    for p in products:
        sub = df[df["product_code"] == p].drop_duplicates(subset=["ds"]).sort_values("ds")
        if sub.empty:
            continue

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(sub["ds"], sub["yhat"], label="Forecast", color="#1f77b4", linewidth=2)
        ax.fill_between(
            sub["ds"],
            sub["yhat_lower"],
            sub["yhat_upper"],
            color="#1f77b4",
            alpha=0.2,
            label="95% CI",
        )
        ax.set_title(f"{p} — {FORECAST_DAYS}-day forecast")
        ax.set_xlabel("Date")
        ax.set_ylabel("Predicted demand")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out = REPORT_DIR / f"{p}_forecast_{FORECAST_DAYS}d.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)

    print(f"Saved {len(products)} per-product PNG charts in {REPORT_DIR}/")

def main():
    df = load_all_forecasts()
    if df.empty:
        print("No per-product forecast CSVs found. Run forecast_all_offline.py first.")
        return
    save_tables(df)
    # Generate a chart per product; set limit=None to render all
    plot_per_product(df, limit=None)

if __name__ == "__main__":
    main()
