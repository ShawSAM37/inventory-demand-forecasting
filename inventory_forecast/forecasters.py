"""Forecasting models behind one small interface.

Every model takes a daily history (``pd.Series`` with a ``DatetimeIndex``)
and returns a frame indexed by the next ``horizon`` days with columns
``yhat``, ``yhat_lower`` and ``yhat_upper``. Baselines leave the interval
columns empty; replenishment uses back-tested errors for safety stock rather
than model intervals, so every model is treated the same way.

Prophet is only one of the candidates. A forecasting model is worth keeping
only if it beats the simple baselines on held-out data, which is what
:mod:`inventory_forecast.evaluation` checks.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
import pandas as pd

COLUMNS = ["yhat", "yhat_lower", "yhat_upper"]


def _future_index(history: pd.Series, horizon: int) -> pd.DatetimeIndex:
    start = history.index[-1] + pd.Timedelta(days=1)
    return pd.date_range(start, periods=horizon, freq="D", name="ds")


def _frame(history: pd.Series, horizon: int, yhat, lower=np.nan, upper=np.nan) -> pd.DataFrame:
    out = pd.DataFrame(
        {"yhat": yhat, "yhat_lower": lower, "yhat_upper": upper},
        index=_future_index(history, horizon),
    )
    return out.clip(lower=0.0)


class Forecaster(ABC):
    name: ClassVar[str]
    label: ClassVar[str]

    @abstractmethod
    def forecast(self, history: pd.Series, horizon: int) -> pd.DataFrame: ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class Naive(Forecaster):
    """Tomorrow looks like today."""

    name = "naive"
    label = "Naive (last value)"

    def forecast(self, history: pd.Series, horizon: int) -> pd.DataFrame:
        return _frame(history, horizon, float(history.iloc[-1]))


class SeasonalNaive(Forecaster):
    """Next week repeats last week: the standard benchmark for daily data."""

    name = "seasonal_naive"
    label = "Seasonal naive (last week)"
    season = 7

    def forecast(self, history: pd.Series, horizon: int) -> pd.DataFrame:
        last_season = history.iloc[-self.season :].to_numpy()
        return _frame(history, horizon, np.resize(last_season, horizon))


class MovingAverage(Forecaster):
    """Flat forecast at the mean of the last four weeks."""

    name = "moving_average"
    label = "Moving average (28 d)"
    window = 28

    def forecast(self, history: pd.Series, horizon: int) -> pd.DataFrame:
        return _frame(history, horizon, float(history.iloc[-self.window :].mean()))


class SeasonalMovingAverage(Forecaster):
    """Average of the same weekday over the last eight weeks.

    Keeps the weekly shape of seasonal naive but averages out the noise.
    """

    name = "weekday_average"
    label = "Weekday average (8 wk)"
    weeks = 8

    def forecast(self, history: pd.Series, horizon: int) -> pd.DataFrame:
        recent = history.iloc[-7 * self.weeks :]
        by_weekday = recent.groupby(recent.index.dayofweek).mean()
        future = _future_index(history, horizon)
        yhat = by_weekday.reindex(future.dayofweek).fillna(0.0).to_numpy()
        return _frame(history, horizon, yhat)


class CrostonSBA(Forecaster):
    """Croston's method with the Syntetos-Boylan bias correction.

    Built for intermittent demand: it smooths the size of non-zero demands
    and the interval between them separately and forecasts their ratio.
    """

    name = "croston_sba"
    label = "Croston (SBA)"
    alpha = 0.1

    def forecast(self, history: pd.Series, horizon: int) -> pd.DataFrame:
        values = history.to_numpy(dtype=float)
        nonzero = np.flatnonzero(values > 0)
        if len(nonzero) == 0:
            return _frame(history, horizon, 0.0)
        size = values[nonzero[0]]
        interval = float(nonzero[0] + 1)
        periods_since = 1
        for v in values[nonzero[0] + 1 :]:
            if v > 0:
                size += self.alpha * (v - size)
                interval += self.alpha * (periods_since - interval)
                periods_since = 1
            else:
                periods_since += 1
        rate = (1 - self.alpha / 2) * size / interval
        return _frame(history, horizon, rate)


class ProphetForecaster(Forecaster):
    """Prophet with weekly and (given two years of history) yearly seasonality.

    Sundays have zero demand by construction (the warehouse is closed), and
    Prophet's additive model cannot reproduce a hard zero, so closed days are
    passed as a ``closed`` regressor so the model can learn their level.
    """

    name = "prophet"
    label = "Prophet"
    interval_width = 0.90

    def forecast(self, history: pd.Series, horizon: int) -> pd.DataFrame:
        from prophet import Prophet  # imported lazily: slow and optional

        for noisy in ("prophet", "cmdstanpy"):
            logging.getLogger(noisy).setLevel(logging.ERROR)

        df = pd.DataFrame({"ds": history.index, "y": history.to_numpy(dtype=float)})
        df["closed"] = (df["ds"].dt.dayofweek == 6).astype(float)
        model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=len(df) >= 2 * 365,
            daily_seasonality=False,
            interval_width=self.interval_width,
        )
        model.add_regressor("closed", standardize=False)
        model.fit(df)
        future = pd.DataFrame({"ds": _future_index(history, horizon)})
        future["closed"] = (future["ds"].dt.dayofweek == 6).astype(float)
        pred = model.predict(future)
        out = _frame(
            history,
            horizon,
            pred["yhat"].to_numpy(),
            pred["yhat_lower"].to_numpy(),
            pred["yhat_upper"].to_numpy(),
        )
        # A closed day is a known zero, not a forecast.
        out.loc[out.index.dayofweek == 6, COLUMNS] = 0.0
        return out


MODELS: dict[str, type[Forecaster]] = {
    cls.name: cls
    for cls in (Naive, SeasonalNaive, MovingAverage, SeasonalMovingAverage, CrostonSBA, ProphetForecaster)
}
BASELINES = ["naive", "seasonal_naive", "moving_average", "weekday_average", "croston_sba"]
ALL_MODELS = [*BASELINES, "prophet"]


def get_forecaster(name: str) -> Forecaster:
    try:
        return MODELS[name]()
    except KeyError:
        raise ValueError(f"Unknown model {name!r}; choose from {', '.join(MODELS)}") from None


def prophet_available() -> bool:
    try:
        import prophet  # noqa: F401
    except ImportError:
        return False
    return True
