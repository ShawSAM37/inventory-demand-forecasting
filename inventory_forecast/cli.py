"""Command-line interface: ``python -m inventory_forecast <command>``."""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from tabulate import tabulate

from inventory_forecast import config
from inventory_forecast.db import init_db, make_engine, make_session_factory, session_scope
from inventory_forecast.forecasters import ALL_MODELS, MODELS, prophet_available


def _table(df: pd.DataFrame, **kwargs) -> str:
    return tabulate(df, headers="keys", tablefmt="github", floatfmt=".3g", **kwargs)


def _session_factory(args: argparse.Namespace):
    engine = make_engine(args.db)
    init_db(engine)
    return make_session_factory(engine)


def _parse_end_date(value: str) -> date:
    if value == "today":
        return date.today() - timedelta(days=1)
    return date.fromisoformat(value)


def cmd_seed(args: argparse.Namespace) -> int:
    from inventory_forecast.simulate import seed_database

    engine = make_engine(args.db)
    init_db(engine, reset=args.reset)
    factory = make_session_factory(engine)
    with session_scope(factory) as session:
        history = seed_database(session, end_date=args.end_date, days=args.days, seed=args.seed)
    stats = pd.DataFrame(
        [
            {
                "product": s.product_code,
                "demand": s.demand_units,
                "fulfilled": s.fulfilled_units,
                "fill_rate": f"{s.fill_rate:.1%}",
                "stockout_days": s.stockout_days,
                "receipts": s.receipts,
            }
            for s in history.stats
        ]
    )
    print(
        f"Seeded {len(history.products)} products, {len(history.batches)} batches, "
        f"{len(history.transactions)} transactions "
        f"({history.start_date} to {history.end_date}) into {engine.url}"
    )
    print("\nSimulated (s, Q) policy performance:")
    print(_table(stats, showindex=False))
    return 0


def cmd_stock(args: argparse.Namespace) -> int:
    from inventory_forecast.inventory import stock_overview

    with session_scope(_session_factory(args)) as session:
        lines = stock_overview(session)
    df = pd.DataFrame([vars(line) for line in lines])
    print(_table(df, showindex=False) if not df.empty else "No products. Run `seed` first.")
    return 0


def _resolve_models(requested: list[str] | None) -> list[str]:
    models = requested or ALL_MODELS
    if "prophet" in models and not prophet_available():
        print("Prophet is not installed; continuing with the baselines only.", file=sys.stderr)
        models = [m for m in models if m != "prophet"]
    return models


def cmd_report(args: argparse.Namespace) -> int:
    from inventory_forecast.pipeline import run_report

    models = _resolve_models(args.models)

    def progress(msg: str) -> None:
        if args.verbose:
            print("  " + msg, flush=True)

    with session_scope(_session_factory(args)) as session:
        print(f"Back-testing {', '.join(models)} on {args.folds} x {args.horizon}-day folds ...", flush=True)
        result = run_report(
            session,
            args.out,
            models=models,
            horizon=args.horizon,
            n_folds=args.folds,
            service_level=args.service_level,
            figures=not args.no_figures,
            progress=progress,
        )
        n_products = result.demand.shape[1]

    board = result.backtest.leaderboard()
    board.index = [MODELS[m].label for m in board.index]
    print(f"\nModel leaderboard (mean over {n_products} products; RMSSE/MASE < 1 beats last week):")
    print(_table(board))
    print("\nReplenishment plan:")
    cols = [
        "product_code",
        "model",
        "on_hand",
        "reorder_point",
        "safety_stock",
        "days_of_cover",
        "reorder_now",
        "order_qty",
    ]
    print(_table(result.plan[cols], showindex=False))
    print(f"\nWrote {len(result.files)} files to {args.out}")
    return 0


def cmd_forecast(args: argparse.Namespace) -> int:
    from inventory_forecast.pipeline import forecast_product

    with session_scope(_session_factory(args)) as session:
        fc = forecast_product(session, args.product, args.model, args.horizon)
    fc.index = fc.index.date
    print(
        f"{args.product}: {MODELS[args.model].label}, next {args.horizon} days "
        f"(total {fc['yhat'].sum():.0f} units)"
    )
    print(_table(fc.round(2)))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    if args.db:
        os.environ["WMS_DATABASE_URL"] = args.db
    uvicorn.run("inventory_forecast.api:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m inventory_forecast",
        description="Mini-WMS with FIFO stock, demand forecasting and replenishment planning.",
    )
    parser.add_argument("--db", help="SQLAlchemy URL (default: data/wms.db or $WMS_DATABASE_URL)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("seed", help="simulate warehouse history into the database")
    p.add_argument("--reset", action="store_true", help="drop and recreate all tables first")
    p.add_argument(
        "--end-date",
        type=_parse_end_date,
        default=config.DEMO_END_DATE,
        help=f"last simulated day, YYYY-MM-DD or 'today' (default {config.DEMO_END_DATE})",
    )
    p.add_argument("--days", type=int, default=config.DEMO_HISTORY_DAYS)
    p.add_argument("--seed", type=int, default=config.DEMO_RANDOM_SEED)
    p.set_defaults(func=cmd_seed)

    p = sub.add_parser("stock", help="show stock on hand per product")
    p.set_defaults(func=cmd_stock)

    p = sub.add_parser("report", help="back-test models, plan replenishment, write results/")
    p.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        metavar="MODEL",
        help=f"subset of: {', '.join(MODELS)} (default: all)",
    )
    p.add_argument("--horizon", type=int, default=config.BACKTEST_HORIZON_DAYS)
    p.add_argument("--folds", type=int, default=config.BACKTEST_FOLDS)
    p.add_argument("--service-level", type=float, default=config.SERVICE_LEVEL)
    p.add_argument("--out", type=Path, default=config.RESULTS_DIR)
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true", help="print each fold as it runs")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("forecast", help="forecast one product")
    p.add_argument("product")
    p.add_argument("--model", choices=list(MODELS), default="weekday_average")
    p.add_argument("--horizon", type=int, default=28)
    p.set_defaults(func=cmd_forecast)

    p = sub.add_parser("serve", help="run the REST API (FastAPI + uvicorn)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
