# Intermittency-Aware Model Selection for Retail Demand Forecasting

Route each Walmart (M5) product-store series to either a Croston-family statistical method
or a machine-learning method by its demand pattern, then measure the result on **inventory
cost** and **extreme-tail accuracy** — not accuracy alone.

Everything is reproducible in Python. The notebooks are already run (results and figures are
saved inside them), so you can **just open a notebook to read it**, or re-run it to reproduce.

## One-time setup

```bash
uv venv --python 3.12
uv pip install -e .
brew install libomp            # macOS only, needed by xgboost/lightgbm
```

The project path contains spaces, so the Jupyter kernel has `PYTHONPATH` baked into its `env`
(`.venv/share/jupyter/kernels/python3/kernel.json`). If you recreate the venv, re-add it.

Also download the M5 data from Kaggle into `data/m5-forecasting-accuracy/`
(calendar.csv, sell_prices.csv, sales_train_evaluation.csv, sales_train_validation.csv).

## How to run

Open all notebooks in order and "Run All":

```bash
uv run jupyter lab          # then open notebooks/ and run 01 -> 11 in order
```

Or run one headless from the terminal:

```bash
PYTHONPATH="$PWD" uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_loading.ipynb
```

**Run them in order 01 -> 11** — each stage reads the previous stage's files in `outputs/`.
Two notebooks are slow because they train nine gradient-boosted models: **06 (~9 min)** and
**10 (~9 min)**. Everything else is seconds to ~1 minute.

## What each notebook does, and what to look for

| # | Notebook | Time | What it makes | What you should catch |
|---|----------|------|---------------|-----------------------|
| 01 | data_loading | secs | fig 01 | The data: 30,490 product-store series, 2011-2016, and how sparse it is (lots of zero days). |
| 02 | sbc_classification | ~15s | `sbc_classification.csv`, figs 02 | **~91% of series are intermittent/lumpy** (jumpy). Only ~6% smooth. This is why routing could matter. |
| 03 | statistical_baseline | ~15s | `forecast_CrostonSBA/TSB/CrostonClassic.parquet` | The Croston-for-all baseline. Its forecast is a flat demand rate per series. |
| 04 | ml_baseline | ~75s | `forecast_lightgbm.parquet`, fig 04 | The ML-for-all baseline (global LightGBM) and which features matter most. |
| 05 | baseline_comparison | secs | `baseline_rmsse.parquet`, fig 05 | **ML beats Croston most on smooth series, least on jumpy ones** (point accuracy). The core routing motivation. |
| 06 | quantile_forecasts | ~9 min | `quantile_CrostonSBA/lightgbm.parquet` | Both baselines become full probability forecasts (9 quantiles 0.005-0.995). |
| 07 | tail_evaluation | secs | fig 07 | **At the 0.995 upper tail, ML beats Croston most on lumpy/intermittent** - a different story than accuracy. |
| 08 | inventory_simulation | ~1 min | `inventory_by_label/category.parquet`, figs 08 | **The best method flips with the service level**; at very high service Croston catches up (calibration figure explains why). |
| 09 | pattern_router | secs | `router_pattern_assignment.csv`, fig 09 | The fast label rule (smooth->ML, rest->Croston). Beats Croston a little; far cheaper to run than ML; more robust at the extreme. |
| 10 | cost_router | ~9 min | `quantile_lightgbm_validation.parquet`, fig 10 | Pick each series' method by a leakage-free validation backtest. Routes 35-56% to ML and is the **most robust** policy. |
| 11 | synthesis | ~2 min | figs 11 | **The head-to-head of all 5 policies** on accuracy, tails, and cost, plus the two-stage "dial", and the answers to RQ1-RQ4. |

## The figures and tables that go in the thesis

- **Ch 4 motivation:** `figures/02_sbc_map.png`, `figures/05_baseline_comparison.png`
- **Axis 2 (tails):** `figures/07_tail_0995.png`
- **Axis 1 (cost):** `figures/08_cost_vs_service.png`, `figures/08_calibration.png`
- **Routers / main result:** `figures/09_router_cost_vs_service.png`, `figures/10_all_policies_cost.png`,
  `figures/11_all_policies_cost.png`, `figures/11_accuracy_tail.png`, `figures/11_two_stage_dial.png`

## Headline findings

- ~91% of M5 product-store series are intermittent/lumpy.
- Accuracy, extreme-tail quality, and inventory cost rank the methods **differently** - so routing
  cannot be judged on accuracy alone.
- "Always use ML" is cheapest at low service but the **most expensive** policy at very high service.
- A cost-aware router is the **most robust** policy across service levels (never the worst).
- The two-stage router is a dial: cost-testing ~70% of series captures the full routing benefit.
