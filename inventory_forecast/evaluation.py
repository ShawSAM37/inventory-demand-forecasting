"""Rolling-origin backtesting and forecast-accuracy metrics.

Each fold trains a model only on data before a cutoff and scores it on the
next ``horizon`` days it has never seen; the cutoff then moves forward by one
horizon. Scoring a model on the same days it was fitted on (in-sample fit)
says nothing about forecast accuracy, and was the main flaw of the original
version of this project.

Metrics
-------
MAE    mean absolute error, in units/day.
RMSE   root mean squared error, which penalises big misses.
WAPE   sum |error| / sum actual. A volume-weighted percentage error that
       stays defined on zero-demand days, unlike MAPE, which divides by each
       day's actual and blows up on slow movers and closed days.
MASE   MAE divided by the in-sample MAE of a seasonal-naive forecast. Below
       1.0 means the model beats "same as last week". Comparable across
       products of very different volumes.
RMSSE  The squared-error version of MASE (the M5 competition metric). This
       is the headline metric and the one used to pick a model per product.
       Absolute-error metrics are minimised by the *median*, which is zero on
       most days for an intermittent item, so MAE and MASE reward a model
       that forecasts nothing; such a model would never trigger a
       replenishment order. Squared error is minimised by the *mean*, which
       is the quantity a stock plan needs.
Bias   sum(forecast - actual) / sum actual. Positive means over-forecasting
       (excess stock); negative means under-forecasting (stock-outs).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from inventory_forecast.forecasters import get_forecaster


@dataclass(frozen=True)
class Fold:
    number: int
    train: pd.Series
    test: pd.Series


def rolling_origin_folds(series: pd.Series, horizon: int, n_folds: int) -> Iterator[Fold]:
    """Yield ``n_folds`` consecutive train/test splits ending at the last day."""
    if len(series) < horizon * (n_folds + 4):
        raise ValueError(f"{len(series)} days of history is too short for {n_folds} folds of {horizon} days")
    for k in range(n_folds):
        cutoff = len(series) - (n_folds - k) * horizon
        yield Fold(k + 1, series.iloc[:cutoff], series.iloc[cutoff : cutoff + horizon])


def seasonal_naive_scales(train: pd.Series, season: int = 7) -> tuple[float, float]:
    """In-sample MAE and MSE of the seasonal-naive forecast.

    These are the denominators of MASE and RMSSE respectively.
    """
    values = train.to_numpy(dtype=float)
    if len(values) <= season:
        return float("nan"), float("nan")
    diff = values[season:] - values[:-season]
    return float(np.mean(np.abs(diff))), float(np.mean(diff**2))


def score(
    actual: np.ndarray,
    forecast: np.ndarray,
    mae_scale: float | np.ndarray,
    mse_scale: float | np.ndarray,
) -> dict[str, float]:
    """Accuracy metrics; scales may be per-row arrays when folds are pooled."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    err = forecast - actual
    total = actual.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "RMSSE": float(np.sqrt(np.mean(err**2 / mse_scale))),
            "MASE": float(np.mean(np.abs(err) / mae_scale)),
            "WAPE": float(np.abs(err).sum() / total) if total > 0 else float("nan"),
            "Bias": float(err.sum() / total) if total > 0 else float("nan"),
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err**2))),
        }


@dataclass
class BacktestResult:
    predictions: pd.DataFrame  # product_code, model, fold, ds, actual, yhat, ...
    metrics: pd.DataFrame  # one row per product x model

    def best_models(self, metric: str = "RMSSE") -> pd.Series:
        """Best model per product by the given metric (lower is better)."""
        ranked = self.metrics.sort_values(["product_code", metric, "model"])
        return ranked.groupby("product_code")["model"].first()

    def leaderboard(self) -> pd.DataFrame:
        """Average accuracy per model, plus how many products each model wins."""
        wins = self.best_models().value_counts()
        board = (
            self.metrics.groupby("model")[["RMSSE", "MASE", "WAPE", "Bias"]]
            .mean()
            .assign(products_won=lambda d: wins.reindex(d.index).fillna(0).astype(int))
            .sort_values("RMSSE")
        )
        return board

    def errors(self, product_code: str, model: str) -> pd.DataFrame:
        sel = self.predictions[
            (self.predictions["product_code"] == product_code) & (self.predictions["model"] == model)
        ]
        return sel.assign(error=sel["yhat"] - sel["actual"])


def backtest(
    demand: pd.DataFrame,
    models: Iterable[str],
    *,
    horizon: int,
    n_folds: int,
    progress: Callable[[str], None] | None = None,
) -> BacktestResult:
    """Backtest every model on every product column of ``demand``."""
    models = list(models)
    pred_frames = []
    for code in demand.columns:
        series = demand[code]
        for fold in rolling_origin_folds(series, horizon, n_folds):
            mae_scale, mse_scale = seasonal_naive_scales(fold.train)
            for name in models:
                if progress:
                    progress(f"{code} fold {fold.number}/{n_folds} {name}")
                fc = get_forecaster(name).forecast(fold.train, horizon)
                pred_frames.append(
                    pd.DataFrame(
                        {
                            "product_code": code,
                            "model": name,
                            "fold": fold.number,
                            "ds": fold.test.index,
                            "actual": fold.test.to_numpy(),
                            "yhat": fc["yhat"].to_numpy(),
                            "yhat_lower": fc["yhat_lower"].to_numpy(),
                            "yhat_upper": fc["yhat_upper"].to_numpy(),
                            "mae_scale": mae_scale,
                            "mse_scale": mse_scale,
                        }
                    )
                )
    predictions = pd.concat(pred_frames, ignore_index=True)
    metric_rows = [
        {
            "product_code": code,
            "model": model,
            **score(g["actual"], g["yhat"], g["mae_scale"], g["mse_scale"]),
        }
        for (code, model), g in predictions.groupby(["product_code", "model"], sort=True)
    ]
    return BacktestResult(predictions, pd.DataFrame(metric_rows))
