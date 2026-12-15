import numpy as np
import pandas as pd
import pytest

from inventory_forecast.evaluation import backtest, rolling_origin_folds, score, seasonal_naive_scales


def test_folds_never_leak_the_future():
    s = pd.Series(range(400), index=pd.date_range("2024-01-01", periods=400))
    folds = list(rolling_origin_folds(s, horizon=28, n_folds=4))
    assert len(folds) == 4
    for fold in folds:
        assert fold.train.index.max() < fold.test.index.min()
        assert len(fold.test) == 28
    assert folds[-1].test.index[-1] == s.index[-1]
    assert [f.test.index[0] for f in folds] == sorted(f.test.index[0] for f in folds)


def test_folds_reject_short_history():
    with pytest.raises(ValueError):
        list(rolling_origin_folds(pd.Series(range(50), index=pd.date_range("2024-01-01", periods=50)), 28, 4))


def test_score_values():
    m = score(np.array([10.0, 0.0, 5.0]), np.array([8.0, 1.0, 5.0]), mae_scale=2.0, mse_scale=4.0)
    assert m["MAE"] == pytest.approx(1.0)
    assert m["RMSE"] == pytest.approx(np.sqrt(5 / 3))
    assert m["WAPE"] == pytest.approx(3 / 15)
    assert m["Bias"] == pytest.approx(-1 / 15)
    assert m["MASE"] == pytest.approx(0.5)
    assert m["RMSSE"] == pytest.approx(np.sqrt(5 / 3 / 4))


def test_seasonal_naive_scale_of_perfect_weekly_series_is_zero():
    s = pd.Series(np.tile([1.0, 2, 3, 4, 5, 6, 0], 10))
    assert seasonal_naive_scales(s) == (0.0, 0.0)


def test_backtest_ranks_the_right_model():
    idx = pd.date_range("2024-01-01", periods=364)
    rng = np.random.default_rng(0)
    weekly = np.tile([10, 12, 11, 10, 9, 5, 0], 52) + rng.normal(0, 1, 364).clip(-4, 4)
    demand = pd.DataFrame({"A": weekly.clip(0)}, index=idx)
    result = backtest(demand, ["naive", "weekday_average"], horizon=14, n_folds=3)
    assert result.best_models()["A"] == "weekday_average"
    assert set(result.metrics.columns) >= {"RMSSE", "MASE", "WAPE", "Bias"}
    board = result.leaderboard()
    assert board.index[0] == "weekday_average" and board["products_won"].sum() == 1
