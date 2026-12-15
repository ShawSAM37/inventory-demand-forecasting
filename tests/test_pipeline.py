from inventory_forecast.db import make_session_factory, session_scope
from inventory_forecast.pipeline import run_report


def test_report_writes_results(seeded_engine, tmp_path):
    with session_scope(make_session_factory(seeded_engine)) as session:
        result = run_report(
            session,
            tmp_path,
            models=["seasonal_naive", "weekday_average", "croston_sba"],
            horizon=14,
            n_folds=3,
        )
    names = {p.name for p in result.files}
    assert {
        "backtest_metrics.csv",
        "model_leaderboard.csv",
        "replenishment_plan.csv",
        "forecast_next_days.csv",
        "summary.md",
        "demand_overview.png",
        "accuracy_heatmap.png",
    } <= names
    assert len(result.plan) == 3
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Model leaderboard" in summary and "Safety stock needed" in summary
