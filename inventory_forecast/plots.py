"""Static report figures (PNG) for the README and the results folder."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk only

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from inventory_forecast.forecasters import MODELS

# Validated categorical slots (blue, orange) plus neutral inks.
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
ACTUAL = "#4d4d4d"
GRID = "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list(
    "good_bad", ["#1b64be", "#84b9f3", "#efefef", "#f39c9c", "#c62e2f"]
)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
    }
)


def _label(model: str) -> str:
    return MODELS[model].label if model in MODELS else model


def _date_axis(ax, interval_months: int = 1) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval_months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y" if interval_months > 2 else "%b"))


def demand_overview(demand: pd.DataFrame, profiles: dict[str, str], path: Path) -> Path:
    """Small multiples: weekly demand per product over the whole history."""
    weekly = demand.resample("W-SUN").sum().iloc[1:-1]  # drop partial weeks
    n = len(weekly.columns)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.6 * rows), sharex=True)
    for ax, code in zip(axes.flat, weekly.columns, strict=False):
        ax.plot(weekly.index, weekly[code], color=BLUE, linewidth=1.5)
        ax.set_title(f"{code}  ·  {profiles.get(code, '')}", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", labelrotation=0, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(
        f"Simulated weekly demand (units/week), {demand.index[0]:%b %Y} – {demand.index[-1]:%b %Y}",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
    return path


def accuracy_heatmap(metrics: pd.DataFrame, best: pd.Series, path: Path, metric: str = "RMSSE") -> Path:
    """Products x models grid of the headline metric, centred at 1.0 (= seasonal naive)."""
    grid = metrics.pivot(index="product_code", columns="model", values=metric)
    grid = grid[grid.mean().sort_values().index]  # best model on average first
    values = grid.to_numpy()
    norm = TwoSlopeNorm(vmin=min(0.5, np.nanmin(values)), vcenter=1.0, vmax=max(1.5, np.nanmax(values)))

    fig, ax = plt.subplots(figsize=(1.45 * len(grid.columns) + 2.5, 0.48 * len(grid) + 1.6))
    image = ax.imshow(values, cmap=DIVERGING, norm=norm, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(grid.columns)), [_label(m) for m in grid.columns], rotation=20, ha="right")
    ax.set_yticks(range(len(grid.index)), grid.index)
    for i, code in enumerate(grid.index):
        for j, model in enumerate(grid.columns):
            is_best = best.get(code) == model
            ax.text(
                j,
                i,
                f"{values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color=INK,
                fontweight="bold" if is_best else "normal",
            )
            if is_best:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, lw=1.6))
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label(f"{metric}  (< 1 beats last-week baseline)", color=INK_2)
    ax.set_title(f"Back-test {metric} by product and model  ·  boxed = selected model", pad=10)
    fig.savefig(path)
    plt.close(fig)
    return path


def backtest_weekly(
    predictions: pd.DataFrame,
    product_code: str,
    model: str,
    path: Path,
    baseline: str = "seasonal_naive",
    profile: str = "",
) -> Path:
    """Weekly actual vs. forecast across the back-test folds for one product."""
    sel = predictions[predictions["product_code"] == product_code]

    def weekly(m: str, col: str) -> pd.Series:
        s = sel[sel["model"] == m].set_index("ds")[col].resample("W-SUN")
        totals, days = s.sum(), s.count()
        return totals[days == 7]  # drop partial first/last weeks

    actual = weekly(model, "actual")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(actual.index, actual, color=ACTUAL, linewidth=2.0, marker="o", markersize=4)
    series = [(model, BLUE), (baseline, ORANGE)] if baseline != model else [(model, BLUE)]
    for m, color in series:
        s = weekly(m, "yhat")
        ax.plot(s.index, s, color=color, linewidth=2.0)
    # Direct labels at the right edge, nudged apart so they never collide.
    ends = [("Actual", actual.iloc[-1])] + [(_label(m), weekly(m, "yhat").iloc[-1]) for m, _ in series]
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    last_y = -np.inf
    for text, y in sorted(ends, key=lambda e: e[1]):
        y = max(y, last_y + 0.07 * span)
        last_y = y
        ax.annotate(
            text,
            (actual.index[-1], y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
            annotation_clip=False,
        )
    for boundary in sel.groupby("fold")["ds"].min().iloc[1:]:
        ax.axvline(boundary, color=GRID, linewidth=1.2, linestyle="--", zorder=0)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("units / week")
    _date_axis(ax)
    title = f"{product_code}{'  ·  ' + profile if profile else ''}: held-out weekly demand vs forecast"
    ax.set_title(title, pad=18)
    ax.text(
        0,
        1.0,
        "Dashed lines: forecast origins (each fold sees only data before its line)",
        transform=ax.transAxes,
        fontsize=8.5,
        color=INK_2,
        va="bottom",
    )
    ax.margins(x=0.02)
    fig.subplots_adjust(right=0.82)
    fig.savefig(path)
    plt.close(fig)
    return path


def forecast_plot(history: pd.Series, forecast: pd.DataFrame, title: str, path: Path) -> Path:
    """Last 12 weeks of daily history plus the forward forecast."""
    recent = history.iloc[-84:]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(recent.index, recent, color=ACTUAL, linewidth=1.4, label="History")
    ax.plot(forecast.index, forecast["yhat"], color=BLUE, linewidth=2.0, label="Forecast")
    if forecast["yhat_lower"].notna().any():
        ax.fill_between(
            forecast.index,
            forecast["yhat_lower"],
            forecast["yhat_upper"],
            color=BLUE,
            alpha=0.15,
            linewidth=0,
            label="90% interval",
        )
    ax.set_ylim(bottom=0)
    ax.set_ylabel("units / day")
    _date_axis(ax)
    ax.set_title(title)
    ax.legend(loc="upper left", ncols=3, fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return path
