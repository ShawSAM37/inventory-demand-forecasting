# Report summary

Back-test: 6 rolling-origin folds x 28 days (14 Feb 2025 to 31 Jul 2025).

## Model leaderboard (mean over products, lower is better)

|                            |   RMSSE |   MASE |   WAPE |   Bias |   products_won |
|:---------------------------|--------:|-------:|-------:|-------:|---------------:|
| Prophet                    |   0.731 |  0.791 |  0.64  | -0.053 |              9 |
| Weekday average (8 wk)     |   0.773 |  0.845 |  0.676 |  0.015 |              0 |
| Croston (SBA)              |   0.951 |  1.125 |  0.809 | -0.01  |              1 |
| Moving average (28 d)      |   0.952 |  1.127 |  0.819 |  0.014 |              0 |
| Seasonal naive (last week) |   1.037 |  1.09  |  0.848 |  0.063 |              0 |
| Naive (last value)         |   1.238 |  1.377 |  0.94  |  0.086 |              0 |

## Volume-weighted error, all products pooled

Per-product WAPE (above) is averaged with equal weight per product, so slow
movers dominate it. Pooled over all volume, and over the 14-day totals that
replenishment actually depends on:

|                            |   daily WAPE |   14-day WAPE |
|:---------------------------|-------------:|--------------:|
| Prophet                    |        0.3   |         0.099 |
| Weekday average (8 wk)     |        0.326 |         0.102 |
| Seasonal naive (last week) |        0.412 |         0.151 |
| Moving average (28 d)      |        0.505 |         0.107 |
| Croston (SBA)              |        0.506 |         0.107 |
| Naive (last value)         |        0.612 |         0.391 |

## Selected model per product

| product_code   | profile      | selected model   |   RMSSE | vs seasonal naive   |
|:---------------|:-------------|:-----------------|--------:|:--------------------|
| BIT-076        | fast         | Prophet          |   0.758 | -36%                |
| CPL-T45        | steady       | Prophet          |   0.696 | -28%                |
| FLT-HYD        | steady       | Prophet          |   0.706 | -29%                |
| GLV-NIT        | fast         | Prophet          |   0.817 | -18%                |
| GRS-400        | fast         | Prophet          |   0.698 | -21%                |
| HSE-12         | intermittent | Prophet          |   0.696 | -36%                |
| OIL-H20        | seasonal     | Prophet          |   0.691 | -41%                |
| ORK-KIT        | intermittent | Croston (SBA)    |   0.739 | -10%                |
| ROD-T45        | steady       | Prophet          |   0.766 | -37%                |
| SHK-T45        | intermittent | Prophet          |   0.732 | -30%                |

## Replenishment plan

| product_code   | model       |   on_hand |   lead_time_days |   avg_daily_forecast |   safety_stock |   reorder_point |   order_up_to |   days_of_cover | reorder_now   |   order_qty |   order_value |   baseline_safety_stock |
|:---------------|:------------|----------:|-----------------:|---------------------:|---------------:|----------------:|--------------:|----------------:|:--------------|------------:|--------------:|------------------------:|
| BIT-076        | prophet     |       750 |               14 |                28.31 |             66 |             454 |           655 |            26.5 | False         |           0 |             0 |                     127 |
| CPL-T45        | prophet     |       112 |               14 |                 4.83 |             20 |              85 |           120 |            23.2 | False         |           0 |             0 |                      27 |
| FLT-HYD        | prophet     |        65 |               14 |                 2.74 |             16 |              51 |            71 |            23.8 | False         |           0 |             0 |                      33 |
| GLV-NIT        | prophet     |      1085 |                5 |                63.36 |            107 |             387 |           828 |            17.1 | False         |           0 |             0 |                     123 |
| GRS-400        | prophet     |      1010 |                7 |                35.7  |             67 |             315 |           570 |            28.3 | False         |           0 |             0 |                      86 |
| HSE-12         | prophet     |        26 |               10 |                 1.69 |             28 |              49 |            59 |            15.4 | True          |          33 |          1848 |                      31 |
| OIL-H20        | prophet     |       124 |               10 |                 3.58 |             18 |              51 |            77 |            34.7 | False         |           0 |             0 |                      43 |
| ORK-KIT        | croston_sba |        15 |                7 |                 1.29 |             14 |              24 |            33 |            11.6 | True          |          18 |           396 |                      18 |
| ROD-T45        | prophet     |       179 |               21 |                 6.85 |             43 |             188 |           235 |            26.1 | True          |          56 |         17360 |                      73 |
| SHK-T45        | prophet     |        46 |               21 |                 1.29 |             22 |              51 |            59 |            35.6 | True          |          13 |          5460 |                      40 |

## Safety stock needed for the same service level, by forecast source

| forecast source            |   safety stock value | vs worst   |
|:---------------------------|---------------------:|:-----------|
| Selected model per product |                38492 | -43%       |
| Weekday average (8 wk)     |                39610 | -42%       |
| Seasonal naive (last week) |                67798 | +0%        |

