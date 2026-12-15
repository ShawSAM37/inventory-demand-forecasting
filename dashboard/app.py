"""Streamlit dashboard for the mini-WMS.

    pip install -e ".[dashboard]"
    streamlit run dashboard/app.py

Reads the same database as the CLI and API (``data/wms.db`` or
``$WMS_DATABASE_URL``) and the CSVs that ``python -m inventory_forecast report``
writes to ``results/``.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from inventory_forecast import config
from inventory_forecast.data import load_daily_demand
from inventory_forecast.db import init_db, make_engine, make_session_factory, session_scope
from inventory_forecast.forecasters import BASELINES, MODELS, get_forecaster, prophet_available
from inventory_forecast.inventory import stock_overview
from inventory_forecast.models import Product

BLUE, ORANGE, INK_2 = "#257de0", "#f47230", "#666666"

st.set_page_config(page_title="Mini-WMS forecasting", layout="wide")


@st.cache_resource
def session_factory():
    engine = make_engine()
    init_db(engine)
    return make_session_factory(engine)


@st.cache_data(ttl=60)
def load_state() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with session_scope(session_factory()) as session:
        demand = load_daily_demand(session)
        stock = pd.DataFrame([vars(s) for s in stock_overview(session)])
        products = pd.DataFrame(
            [
                {
                    "product_code": p.product_code,
                    "name": p.name,
                    "category": p.category,
                    "profile": p.demand_profile,
                    "unit_cost": p.unit_cost,
                    "lead_time_days": p.lead_time_days,
                }
                for p in session.query(Product).order_by(Product.product_code)
            ]
        )
    return demand, stock, products


@st.cache_data(show_spinner="Fitting model ...")
def cached_forecast(code: str, model: str, horizon: int, history: pd.Series) -> pd.DataFrame:
    return get_forecaster(model).forecast(history, horizon)


def read_result(name: str) -> pd.DataFrame | None:
    path = config.RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


demand, stock, products = load_state()
if products.empty:
    st.error("The database is empty. Run `python -m inventory_forecast seed` first.")
    st.stop()

plan = read_result("replenishment_plan.csv")
metrics = read_result("backtest_metrics.csv")

st.title("Inventory demand forecasting")
st.caption(
    f"Simulated warehouse history {demand.index[0]:%d %b %Y} to {demand.index[-1]:%d %b %Y}. "
    "All data is synthetic."
)

# ------------------------------------------------------------------ KPIs
stock_value = (
    stock.set_index("product_code")["on_hand"] * products.set_index("product_code")["unit_cost"]
).sum()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Products", len(products))
k2.metric("Stock value on hand", f"{stock_value:,.0f}")
if plan is not None:
    k3.metric("Products at/below reorder point", int(plan["reorder_now"].sum()))
    k4.metric("Suggested order value", f"{plan['order_value'].sum():,.0f}")
else:
    k3.info("Run `python -m inventory_forecast report` for the replenishment plan.")

tab_product, tab_plan, tab_models, tab_stock = st.tabs(
    ["Product forecast", "Replenishment plan", "Model comparison", "Stock & batches"]
)

# --------------------------------------------------------- product forecast
with tab_product:
    left, mid, right = st.columns([2, 2, 1])
    labels = {r.product_code: f"{r.product_code} · {r.name} ({r.profile})" for r in products.itertuples()}
    code = left.selectbox("Product", list(labels), format_func=labels.get)
    model_choices = BASELINES + (["prophet"] if prophet_available() else [])
    default_model = "weekday_average"
    if plan is not None and code in set(plan["product_code"]):
        default_model = plan.set_index("product_code").loc[code, "model"]
    model = mid.selectbox(
        "Model",
        model_choices,
        index=model_choices.index(default_model) if default_model in model_choices else 0,
        format_func=lambda m: MODELS[m].label,
    )
    horizon = right.number_input("Horizon (days)", 7, 120, 28, step=7)

    history = demand[code]
    fc = cached_forecast(code, model, int(horizon), history)
    recent = history.iloc[-112:].rename("units").to_frame().reset_index()
    future = fc.reset_index()

    base = alt.Chart(recent).encode(x=alt.X("ds:T", title=None))
    hist_line = base.mark_line(color=INK_2, strokeWidth=1.5).encode(
        y=alt.Y("units:Q", title="units / day"),
        tooltip=[alt.Tooltip("ds:T", title="date"), alt.Tooltip("units:Q", title="actual")],
    )
    fc_line = (
        alt.Chart(future)
        .mark_line(color=BLUE, strokeWidth=2)
        .encode(
            x="ds:T",
            y="yhat:Q",
            tooltip=[
                alt.Tooltip("ds:T", title="date"),
                alt.Tooltip("yhat:Q", title="forecast", format=".1f"),
            ],
        )
    )
    layers = [hist_line, fc_line]
    if future["yhat_lower"].notna().any():
        layers.insert(
            0,
            alt.Chart(future)
            .mark_area(color=BLUE, opacity=0.15)
            .encode(x="ds:T", y="yhat_lower:Q", y2="yhat_upper:Q"),
        )
    st.altair_chart(alt.layer(*layers).properties(height=320), width="stretch")
    st.caption(
        f"Grey: last 16 weeks of goods issues. Blue: {MODELS[model].label} forecast, "
        f"{fc['yhat'].sum():,.0f} units over {horizon} days."
        + (" Shaded: 90% interval." if future["yhat_lower"].notna().any() else "")
    )

# ---------------------------------------------------------- replenishment
with tab_plan:
    if plan is None:
        st.info("No plan yet. Run `python -m inventory_forecast report`.")
    else:
        view = plan.merge(products[["product_code", "name"]], on="product_code")
        view["model"] = view["model"].map(lambda m: MODELS[m].label)
        st.dataframe(
            view[
                [
                    "product_code",
                    "name",
                    "model",
                    "on_hand",
                    "safety_stock",
                    "reorder_point",
                    "order_up_to",
                    "days_of_cover",
                    "reorder_now",
                    "order_qty",
                    "order_value",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"Service level {config.SERVICE_LEVEL:.0%}. Safety stock = z × RMS of the selected model's "
            "back-tested lead-time forecast error; reorder when on-hand ≤ reorder point."
        )

# --------------------------------------------------------- model comparison
with tab_models:
    if metrics is None:
        st.info("No back-test results yet. Run `python -m inventory_forecast report`.")
    else:
        metric = st.radio("Metric", ["RMSSE", "MASE", "WAPE", "Bias"], horizontal=True)
        m = metrics.assign(model=metrics["model"].map(lambda x: MODELS[x].label))
        centre = 0.0 if metric == "Bias" else 1.0
        spread = (m[metric] - centre).abs()
        m["ink"] = (spread > 0.6 * spread.max()).map({True: "white", False: "#191919"})
        heat = (
            alt.Chart(m)
            .mark_rect(stroke="white", strokeWidth=2)
            .encode(
                x=alt.X(
                    "model:N",
                    title=None,
                    sort=alt.EncodingSortField(metric, op="mean"),
                    axis=alt.Axis(labelAngle=-25, labelLimit=220, labelOverlap=False),
                ),
                y=alt.Y("product_code:N", title=None),
                color=alt.Color(
                    f"{metric}:Q",
                    scale=alt.Scale(scheme="redblue", reverse=True, domainMid=centre),
                ),
                tooltip=["product_code", "model", alt.Tooltip(f"{metric}:Q", format=".3f")],
            )
        )
        text = heat.mark_text(fontSize=11).encode(
            text=alt.Text(f"{metric}:Q", format=".2f"),
            color=alt.condition(alt.datum.ink == "white", alt.value("white"), alt.value("#191919")),
        )
        st.altair_chart((heat + text).properties(height=420), width="stretch")
        st.caption(
            "Rolling-origin back-test on held-out data. RMSSE/MASE below 1 beat the "
            "'same as last week' forecast; WAPE is volume-weighted % error; Bias > 0 is over-forecasting."
        )

# ------------------------------------------------------------ stock & batches
with tab_stock:
    st.dataframe(stock, hide_index=True, width="stretch")
    pick = st.selectbox("Show open batches for", list(labels), format_func=labels.get, key="batches")
    with session_scope(session_factory()) as session:
        from inventory_forecast.models import InventoryBatch

        rows = (
            session.query(InventoryBatch)
            .filter(InventoryBatch.product_code == pick, InventoryBatch.remaining_qty > 0)
            .order_by(InventoryBatch.received_at, InventoryBatch.batch_id)
            .all()
        )
        batches = pd.DataFrame(
            [
                {
                    "batch_id": b.batch_id,
                    "received_at": b.received_at,
                    "received_qty": b.received_qty,
                    "remaining_qty": b.remaining_qty,
                    "expiry_date": b.expiry_date,
                }
                for b in rows
            ]
        )
    st.caption("FIFO order: the top batch is issued first.")
    st.dataframe(batches, hide_index=True, width="stretch")
