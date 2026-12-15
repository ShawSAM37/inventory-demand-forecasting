"""End-to-end workflows shared by the CLI, the API and the dashboard."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from inventory_forecast import config, plots
from inventory_forecast.data import load_daily_demand
from inventory_forecast.evaluation import BacktestResult, backtest
from inventory_forecast.forecasters import BASELINES, MODELS, get_forecaster
from inventory_forecast.inventory import stock_overview
from inventory_forecast.models import Product
from inventory_forecast.planning import PlanLine, lead_time_error_sigma, plan_product


@dataclass
class ReportResult:
    demand: pd.DataFrame
    backtest: BacktestResult
    plan: pd.DataFrame
    forecasts: pd.DataFrame
    files: list[Path] = field(default_factory=list)


def _products(session: Session) -> dict[str, Product]:
    return {p.product_code: p for p in session.scalars(select(Product))}


def build_plan(
    session: Session,
    demand: pd.DataFrame,
    result: BacktestResult,
    *,
    service_level: float = config.SERVICE_LEVEL,
    review_period_days: int = config.REVIEW_PERIOD_DAYS,
    horizon: int = config.BACKTEST_HORIZON_DAYS,
    model_override: str | None = None,
) -> tuple[list[PlanLine], pd.DataFrame]:
    """Forecast each product with its selected model and size the next order."""
    products = _products(session)
    stock = {line.product_code: line.on_hand for line in stock_overview(session)}
    best = result.best_models()
    lines, forecasts = [], []
    for code in demand.columns:
        product = products[code]
        model = model_override or best[code]
        steps = max(horizon, product.lead_time_days + review_period_days)
        fc = get_forecaster(model).forecast(demand[code], steps)
        forecasts.append(fc.assign(product_code=code, model=model).reset_index())
        lines.append(
            plan_product(
                product_code=code,
                model=model,
                forecast=fc["yhat"],
                errors=result.errors(code, model),
                on_hand=int(stock.get(code, 0)),
                lead_time_days=product.lead_time_days,
                unit_cost=product.unit_cost,
                service_level=service_level,
                review_period_days=review_period_days,
                baseline_errors=result.errors(code, "seasonal_naive"),
            )
        )
    return lines, pd.concat(forecasts, ignore_index=True)


def run_report(
    session: Session,
    out_dir: Path = config.RESULTS_DIR,
    *,
    models: Sequence[str],
    horizon: int = config.BACKTEST_HORIZON_DAYS,
    n_folds: int = config.BACKTEST_FOLDS,
    service_level: float = config.SERVICE_LEVEL,
    review_period_days: int = config.REVIEW_PERIOD_DAYS,
    figures: bool = True,
    progress: Callable[[str], None] | None = None,
) -> ReportResult:
    """Backtest, select a model per product, plan replenishment, write results."""
    demand = load_daily_demand(session)
    if demand.empty or demand.to_numpy().sum() == 0:
        raise RuntimeError("No consumption history found. Run `seed` first.")
    result = backtest(demand, models, horizon=horizon, n_folds=n_folds, progress=progress)
    lines, forecasts = build_plan(
        session,
        demand,
        result,
        service_level=service_level,
        review_period_days=review_period_days,
        horizon=horizon,
    )
    plan = pd.DataFrame([line.as_dict() for line in lines])
    plan.attrs["service_level"] = service_level

    out_dir.mkdir(parents=True, exist_ok=True)
    files = []

    def write_csv(df: pd.DataFrame, name: str, **kwargs) -> None:
        path = out_dir / name
        df.to_csv(path, **kwargs)
        files.append(path)

    write_csv(result.metrics.round(4), "backtest_metrics.csv", index=False)
    write_csv(result.leaderboard().round(4), "model_leaderboard.csv")
    write_csv(plan, "replenishment_plan.csv", index=False)
    write_csv(
        forecasts[["product_code", "model", "ds", "yhat", "yhat_lower", "yhat_upper"]].round(
            {"yhat": 3, "yhat_lower": 3, "yhat_upper": 3}
        ),
        "forecast_next_days.csv",
        index=False,
    )

    files.append(_write_summary(session, result, plan, out_dir / "summary.md", horizon, n_folds))

    if figures:
        products = _products(session)
        profiles = {c: p.demand_profile for c, p in products.items()}
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(exist_ok=True)
        best = result.best_models()
        files.append(plots.demand_overview(demand, profiles, fig_dir / "demand_overview.png"))
        files.append(plots.accuracy_heatmap(result.metrics, best, fig_dir / "accuracy_heatmap.png"))
        # One example per demand profile.
        for profile in ("fast", "seasonal", "intermittent", "steady"):
            code = next((c for c in demand.columns if profiles[c] == profile), None)
            if code is None:
                continue
            files.append(
                plots.backtest_weekly(
                    result.predictions,
                    code,
                    best[code],
                    fig_dir / f"backtest_{code}.png",
                    profile=profile,
                )
            )

    return ReportResult(demand, result, plan, forecasts, files)


def _md(df: pd.DataFrame, **kwargs) -> str:
    return df.to_markdown(**kwargs)


def _write_summary(
    session: Session,
    result: BacktestResult,
    plan: pd.DataFrame,
    path: Path,
    horizon: int,
    n_folds: int,
) -> Path:
    """Markdown digest of a report run (the source of the README's numbers)."""
    products = _products(session)
    board = result.leaderboard()
    board.index = [MODELS[m].label for m in board.index]

    best = result.best_models()
    grid = result.metrics.pivot(index="product_code", columns="model", values="RMSSE")
    winners = pd.DataFrame(
        {
            "profile": [products[c].demand_profile for c in grid.index],
            "selected model": [MODELS[best[c]].label for c in grid.index],
            "RMSSE": [grid.loc[c, best[c]] for c in grid.index],
            "vs seasonal naive": [
                f"{grid.loc[c, best[c]] / grid.loc[c, 'seasonal_naive'] - 1:+.0%}"
                if "seasonal_naive" in grid.columns
                else "n/a"
                for c in grid.index
            ],
        },
        index=grid.index,
    )

    lines = [
        "# Report summary",
        "",
        f"Back-test: {n_folds} rolling-origin folds x {horizon} days "
        f"({result.predictions['ds'].min():%d %b %Y} to {result.predictions['ds'].max():%d %b %Y}).",
        "",
        "## Model leaderboard (mean over products, lower is better)",
        "",
        _md(board.round(3)),
        "",
        "## Volume-weighted error, all products pooled",
        "",
        "Per-product WAPE (above) is averaged with equal weight per product, so slow",
        "movers dominate it. Pooled over all volume, and over the 14-day totals that",
        "replenishment actually depends on:",
        "",
        _md(_pooled_wape(result).round(3)),
        "",
        "## Selected model per product",
        "",
        _md(winners.round(3)),
        "",
        "## Replenishment plan",
        "",
        _md(plan.drop(columns=["lead_time_demand", "sigma_lead_time"]), index=False),
        "",
        "## Safety stock needed for the same service level, by forecast source",
        "",
        _md(_safety_stock_by_source(result, plan, products), index=False),
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _pooled_wape(result: BacktestResult, block: int = 14) -> pd.DataFrame:
    """Volume-weighted WAPE of daily values and of ``block``-day totals."""
    pr = result.predictions.copy()
    pr["block"] = pr.groupby(["product_code", "model", "fold"]).cumcount() // block
    sums = pr.groupby(["product_code", "model", "fold", "block"])[["yhat", "actual"]].sum()

    daily = (pr["yhat"] - pr["actual"]).abs().groupby(pr["model"]).sum() / pr.groupby("model")["actual"].sum()
    blocks = (sums["yhat"] - sums["actual"]).abs().groupby(level="model").sum() / sums.groupby(level="model")[
        "actual"
    ].sum()
    table = pd.DataFrame({"daily WAPE": daily, f"{block}-day WAPE": blocks}).sort_values("daily WAPE")
    table.index = [MODELS[m].label for m in table.index]
    return table


def _safety_stock_by_source(
    result: BacktestResult, plan: pd.DataFrame, products: dict[str, Product]
) -> pd.DataFrame:
    """Capital in safety stock if every product used one forecast source."""
    z = NormalDist().inv_cdf(float(plan.attrs.get("service_level", config.SERVICE_LEVEL)))
    sources = {"Selected model per product": None}
    sources.update({MODELS[m].label: m for m in ("weekday_average", "seasonal_naive")})
    rows = []
    for label, model in sources.items():
        value = 0.0
        for code in plan["product_code"]:
            chosen = model or plan.set_index("product_code").loc[code, "model"]
            errors = result.errors(code, chosen)
            if errors.empty:
                break
            sigma = lead_time_error_sigma(errors, products[code].lead_time_days)
            value += math.ceil(z * sigma) * products[code].unit_cost
        else:
            rows.append({"forecast source": label, "safety stock value": round(value)})
    table = pd.DataFrame(rows)
    if not table.empty:
        worst = table["safety stock value"].max()
        table["vs worst"] = [f"{v / worst - 1:+.0%}" for v in table["safety stock value"]]
    return table


def forecast_product(session: Session, product_code: str, model: str, horizon: int) -> pd.DataFrame:
    demand = load_daily_demand(session)
    if product_code not in demand.columns:
        raise KeyError(product_code)
    return get_forecaster(model).forecast(demand[product_code], horizon)


def plan_single_product(
    session: Session,
    product_code: str,
    *,
    model: str = "auto",
    service_level: float = config.SERVICE_LEVEL,
    review_period_days: int = config.REVIEW_PERIOD_DAYS,
) -> tuple[PlanLine, pd.DataFrame]:
    """Back-test and plan one product. ``model='auto'`` picks the best baseline.

    The API uses this per request, so ``auto`` deliberately leaves Prophet
    out to keep responses fast; ask for ``model=prophet`` explicitly, or run
    the full report for the complete comparison.
    """
    demand = load_daily_demand(session)
    if product_code not in demand.columns:
        raise KeyError(product_code)
    one = demand[[product_code]]
    models = BASELINES if model == "auto" else [model]
    result = backtest(one, models, horizon=config.BACKTEST_HORIZON_DAYS, n_folds=config.BACKTEST_FOLDS)
    lines, forecasts = build_plan(
        session, one, result, service_level=service_level, review_period_days=review_period_days
    )
    return lines[0], forecasts
