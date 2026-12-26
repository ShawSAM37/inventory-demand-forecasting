# Inventory Demand Forecasting & Replenishment

[![CI](https://github.com/ShawSAM37/inventory-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/ShawSAM37/inventory-demand-forecasting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)

A mini warehouse-management system (WMS) that tracks stock in FIFO batches,
forecasts daily demand per item, checks every forecasting model against
held-out data, and turns the winning forecast into safety stock, reorder
points and order quantities.

**Internship project, Sandvik (summer 2025).** This public version runs only
on simulated data. It contains no Sandvik data, systems or proprietary
information, and the item names are generic industrial consumables.

**[Read the case study →](https://shawsam37.github.io/work/inventory/)**

![Back-test accuracy by product and model](results/figures/accuracy_heatmap.png)

## Results at a glance

Ten items, three years of simulated daily history (Aug 2022 – Jul 2025), six
28-day rolling-origin back-test folds (Feb – Jul 2025). Every number below
comes from data the model had never seen
([`results/summary.md`](results/summary.md)).

| Model | RMSSE ↓ | MASE ↓ | WAPE ↓ | Bias | Items won |
|---|---:|---:|---:|---:|---:|
| **Prophet** (weekly + yearly seasonality, closed-day regressor) | **0.73** | **0.79** | **64%** | −5.3% | **9 / 10** |
| Weekday average (8 weeks) | 0.77 | 0.85 | 68% | +1.5% | 0 |
| Croston SBA (intermittent-demand method) | 0.95 | 1.13 | 81% | −1.0% | 1 |
| Moving average (28 days) | 0.95 | 1.13 | 82% | +1.4% | 0 |
| Seasonal naive ("same as last week") | 1.04 | 1.09 | 85% | +6.3% | 0 |
| Naive ("same as yesterday") | 1.24 | 1.38 | 94% | +8.6% | 0 |

RMSSE and MASE are scaled against a last-week forecast, so values below 1
beat it. The WAPE column gives each item equal weight, so the three
intermittent items (daily WAPE above 100%) pull it up. Pooled over all
volume, Prophet's error is **30% per day and 10% on 14-day totals**, and
14-day totals are what replenishment depends on.

**What this means for inventory.** At the same 95% service level, safety
stock sized from the selected models' back-tested errors ties up **43% less
capital** than safety stock sized from the "same as last week" forecast:

| Forecast source | Safety-stock value | vs. last-week forecast |
|---|---:|---:|
| Selected model per item (mostly Prophet) | 38,492 | **−43%** |
| Weekday average for every item | 39,610 | −42% |
| Seasonal naive for every item | 67,798 | — |

**Findings**

1. **Most of the gain comes from modelling the working week.** A weekday
   average captures almost all of the saving. Prophet is the most accurate
   model on 9 of 10 items, but its extra accuracy barely changes the safety
   stock while costing far more compute. In production I would deploy the
   weekday average first and keep Prophet only where it clearly pays off,
   such as items with a strong annual cycle.
2. **Prophet needs help with closed days.** Its additive model cannot
   produce a hard zero on Sundays. Adding a `closed` regressor and pinning
   closed days to zero made Prophet the best model overall.
3. **Choose the metric before the model.** On intermittent items, MAE and
   MASE reward a forecast of zero, because the median day has no demand.
   Plain naive "won" two items that way, and it would never trigger a
   purchase order. Models are therefore selected on **RMSSE** (the M5
   competition metric), which targets the mean. MAPE is not reported at
   all: it is undefined on zero-demand days.
4. **Reactive reordering struggles with seasonality.** In the simulation,
   the reorder policy with quarterly reviews reaches a 94.9% fill rate on the
   seasonal oil drum, against 98.5–99.7% on steady items. Seasonal items are where
   forecast-driven reorder points matter most.

## How it works

```mermaid
flowchart LR
    S[simulate.py<br/>3 years of demand +<br/>s,Q replenishment] -->|FIFO goods issues,<br/>PO receipts| DB[(SQLite / any SQL DB<br/>products · batches ·<br/>transactions)]
    API[FastAPI<br/>receipts · FIFO issues] <--> DB
    DB --> D[data.py<br/>ledger → daily series<br/>zero-filled]
    D --> B[evaluation.py<br/>rolling-origin back-test<br/>6 models × 6 folds]
    B -->|best model by RMSSE<br/>+ its error profile| P[planning.py<br/>safety stock · ROP ·<br/>order-up-to]
    P --> R[results/ · dashboard · API]
```

### 1. Warehouse data model

```mermaid
erDiagram
    products ||--o{ inventory_batches : "received as"
    inventory_batches ||--o{ inventory_transactions : "moved by"
    products {
        string product_code PK
        string name
        string category
        string demand_profile
        float unit_cost
        int lead_time_days
        int shelf_life_days
    }
    inventory_batches {
        int batch_id PK
        string product_code FK
        int received_qty
        int remaining_qty
        datetime received_at
        date expiry_date
    }
    inventory_transactions {
        int trx_id PK
        int batch_id FK
        string trx_type "RECEIPT | CONSUMPTION | ADJUSTMENT"
        int quantity
        datetime occurred_at
    }
```

Each goods receipt creates a **batch**. Each goods issue is split across
batches **oldest first** (FIFO) and written as immutable ledger rows. Check
constraints keep `0 ≤ remaining_qty ≤ received_qty` at the database level, a
composite index serves the FIFO lookup, and the batch rows are read with
`SELECT … FOR UPDATE`, which on PostgreSQL row-locks them so two concurrent
issues cannot draw the same stock (SQLite serialises writes anyway). An issue is all-or-nothing: if stock is short, nothing is booked
and the API returns `409`.

### 2. Realistic simulated history

Without real data, the simulator has to produce demand with the structure a
spare-parts warehouse actually sees, or the forecasting comparison is
meaningless:

![Simulated weekly demand](results/figures/demand_overview.png)

* **Working week:** full shifts Monday–Friday, a half shift on Saturday,
  closed on Sunday.
* **Four demand profiles:** fast movers with trend, steady items, a
  monsoon-seasonal item, and intermittent/lumpy items with occasional
  project orders.
* **Negative-binomial noise:** over-dispersed, unlike plain Poisson noise.
* **A real replenishment loop:** an (s, Q) policy reviewed every quarter,
  purchase orders with noisy lead times arriving as new batches, and FIFO
  issues through the same allocation function the API uses. Unmet demand is
  lost, so recorded consumption is censored at stock-outs, as in a real WMS.

The tests replay the full ledger and assert that every issue came from the
oldest batch with stock and that nothing was issued before it was received.

### 3. Honest evaluation

Each fold trains only on data before its cutoff and forecasts the next 28
days. The cutoff then moves forward 28 days, six times. Six models compete,
from naive baselines up to Prophet, and each item gets the model with the
lowest RMSSE.

![Held-out forecast vs actual, seasonal item](results/figures/backtest_OIL-H20.png)

### 4. From forecast to purchase order

For each item, using its selected model:

* **Safety stock** = z(95%) × RMS of the model's back-tested forecast error
  **summed over the supplier lead time**. Forecast errors are
  autocorrelated, so the textbook σ·√L shortcut understates risk.
  Measuring L-day error sums directly avoids that assumption. RMS rather
  than standard deviation means a biased model pays for its bias.
* **Reorder point** = lead-time demand forecast + safety stock.
* **Order-up-to** = forecast over (lead time + 7-day review) + safety stock.
* When stock on hand ≤ reorder point, order up to the target level
  ([`results/replenishment_plan.csv`](results/replenishment_plan.csv)).

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,dashboard]"

python -m inventory_forecast seed --reset   # simulate 3 years into data/wms.db
python -m inventory_forecast report         # back-test, plan, write results/ (~30 s)
python -m inventory_forecast stock          # stock on hand per item
python -m inventory_forecast forecast OIL-H20 --model prophet --horizon 14

python -m inventory_forecast serve          # REST API → http://127.0.0.1:8000/docs
streamlit run dashboard/app.py              # interactive dashboard
pytest                                      # 46 tests
```

`seed --end-date today` simulates a history that ends yesterday instead of
on the fixed demo date. Set `WMS_DATABASE_URL` to use another database, for
example PostgreSQL.

### REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/products`, `/stock` | Catalogue; stock on hand with oldest-batch age and next expiry |
| `GET` | `/products/{code}/batches` | Open batches in FIFO order |
| `POST` | `/receipts` | Book a goods receipt (new batch) |
| `POST` | `/consumption` | FIFO goods issue → batch allocations; `409` if stock is short |
| `GET` | `/forecast/{code}?model=&horizon=` | Daily forecast from any of the six models |
| `GET` | `/replenishment/{code}?model=auto` | Back-test, pick the best model, size the next order |

```bash
curl -X POST localhost:8000/consumption -H "Content-Type: application/json" \
     -d '{"product_code": "BIT-076", "quantity": 40}'
# {"product_code":"BIT-076","quantity":40,"allocations":[{"batch_id":41,"quantity":40}]}
```

### Dashboard

`streamlit run dashboard/app.py` opens four tabs: forecasts for any item and
model with prediction intervals, the replenishment plan, an interactive
accuracy heatmap, and stock with open batches in FIFO order.

## Project layout

```
inventory_forecast/
  models.py       SQLAlchemy 2.0 schema with check constraints and FIFO index
  inventory.py    goods receipt, FIFO goods issue, stock queries
  simulate.py     demand profiles + (s, Q) replenishment simulation
  data.py         ledger → zero-filled daily demand matrix
  forecasters.py  naive, seasonal naive, moving / weekday average, Croston SBA, Prophet
  evaluation.py   rolling-origin back-test; RMSSE, MASE, WAPE, bias
  planning.py     safety stock, reorder point, order-up-to level
  pipeline.py     report workflow shared by CLI, API and dashboard
  api.py          FastAPI app
  cli.py          `python -m inventory_forecast …`
dashboard/app.py  Streamlit dashboard
tests/            unit, ledger-replay, API and pipeline tests
results/          generated report: CSVs, summary.md, figures/
```

## Limitations and next steps

* **Simulated data.** The demand patterns are realistic, but conclusions
  about which model wins hold for these patterns only. The pipeline is the
  reusable part: point `WMS_DATABASE_URL` at a real ledger and re-run
  `report`.
* **Censored demand.** Recorded consumption understates true demand on
  stock-out days. Flagging stock-out days and excluding or imputing them
  would sharpen forecasts.
* **Open purchase orders are not modelled.** The plan uses stock on hand,
  not inventory position. A `purchase_orders` table is the obvious next
  addition.
* **Fixed lead times in the plan.** The simulator varies lead times;
  planning with lead-time variance would enlarge safety stock where
  suppliers are unreliable.
* **Policy replay.** Re-running the simulation with the forecast-driven
  reorder points, to measure fill rate and average stock directly, would
  close the loop.

## Stack

Python · SQLAlchemy 2.0 · SQLite/PostgreSQL · FastAPI · pandas · NumPy ·
Prophet · Matplotlib · Streamlit/Altair · pytest · Ruff · GitHub Actions

## Author & License

Sameer Shaw — [shawsam37.github.io](https://shawsam37.github.io) · [GitHub](https://github.com/ShawSAM37)

Released under the [MIT License](LICENSE).
