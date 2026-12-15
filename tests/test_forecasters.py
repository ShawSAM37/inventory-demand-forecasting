import numpy as np
import pandas as pd
import pytest

from inventory_forecast.forecasters import BASELINES, get_forecaster, prophet_available


@pytest.fixture
def weekly_series():
    idx = pd.date_range("2024-01-01", periods=140, freq="D")  # starts on a Monday
    pattern = np.array([10, 12, 11, 10, 9, 5, 0], dtype=float)
    return pd.Series(np.tile(pattern, 20), index=idx)


@pytest.mark.parametrize("name", BASELINES)
def test_baselines_return_future_frame(name, weekly_series):
    fc = get_forecaster(name).forecast(weekly_series, 10)
    assert list(fc.columns) == ["yhat", "yhat_lower", "yhat_upper"]
    assert fc.index[0] == weekly_series.index[-1] + pd.Timedelta(days=1)
    assert len(fc) == 10 and (fc["yhat"] >= 0).all()


def test_seasonal_naive_repeats_last_week(weekly_series):
    fc = get_forecaster("seasonal_naive").forecast(weekly_series, 14)
    assert fc["yhat"].tolist() == weekly_series.iloc[-7:].tolist() * 2


def test_weekday_average_recovers_pattern(weekly_series):
    fc = get_forecaster("weekday_average").forecast(weekly_series, 7)
    assert fc["yhat"].tolist() == [10, 12, 11, 10, 9, 5, 0]


def test_croston_on_intermittent_series():
    s = pd.Series([0, 0, 4, 0, 0, 4, 0, 0, 4] * 10, index=pd.date_range("2024-01-01", periods=90))
    rate = get_forecaster("croston_sba").forecast(s, 3)["yhat"].iloc[0]
    assert rate == pytest.approx(4 / 3 * (1 - 0.05), rel=0.05)


def test_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        get_forecaster("magic")


@pytest.mark.slow
@pytest.mark.skipif(not prophet_available(), reason="prophet not installed")
def test_prophet_learns_weekly_pattern_and_closed_days(weekly_series):
    fc = get_forecaster("prophet").forecast(weekly_series, 7)
    assert fc.loc[fc.index.dayofweek == 6, "yhat"].eq(0).all()
    assert fc["yhat"].iloc[:5].mean() == pytest.approx(10.4, abs=1.0)
    assert (fc["yhat_upper"] >= fc["yhat"]).all()
