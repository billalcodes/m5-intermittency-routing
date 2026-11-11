import numpy as np
import pandas as pd

from . import config, data, panel, quantiles

SERVICE_LEVELS = [0.50, 0.75, 0.90, 0.95, 0.975, 0.99, 0.995]


def series_price(sales, prices, calendar, train_last=None):
    test_days = data.test_day_columns(sales, train_last)
    d2wk = dict(zip(calendar["d"], calendar["wm_yr_wk"]))
    weeks = sorted({d2wk[d] for d in test_days})
    sub = prices[prices["wm_yr_wk"].isin(weeks)]
    mean_price = sub.groupby(["store_id", "item_id"])["sell_price"].mean()
    keys = pd.MultiIndex.from_arrays([sales["store_id"].to_numpy(), sales["item_id"].to_numpy()])
    return np.nan_to_num(mean_price.reindex(keys).to_numpy(), nan=0.0)


def statistical_order_levels(point_wide, sales, taus, train_last=None):
    long = quantiles.point_to_quantiles(point_wide, sales, list(taus), train_last=train_last)
    return {tau: long[long["q"] == tau].drop(columns="q").reset_index(drop=True) for tau in taus}


def ml_order_levels(quantile_long, taus, ids):
    grid = np.array(quantiles.QUANTILES)
    ordered = quantile_long.sort_values(["id", "q"])
    uids = ordered["id"].to_numpy()[:: len(grid)]
    blocks = ordered[panel.FCOLS].to_numpy().reshape(len(uids), len(grid), config.HORIZON)
    position = pd.Series(np.arange(len(uids)), index=uids).reindex(ids).to_numpy()
    blocks = blocks[position]
    levels = {}
    for tau in taus:
        idx = int(np.clip(np.searchsorted(grid, tau), 1, len(grid) - 1))
        q0, q1 = grid[idx - 1], grid[idx]
        weight = (tau - q0) / (q1 - q0)
        level = blocks[:, idx - 1, :] * (1 - weight) + blocks[:, idx, :] * weight
        wide = pd.DataFrame(level, columns=panel.FCOLS)
        wide.insert(0, "id", ids)
        levels[tau] = wide
    return levels


def newsvendor_cost(sales, order_wide, tau, price, train_last=None):
    ids = sales["id"].to_numpy()
    actual = panel.test_actuals(sales, train_last)[panel.FCOLS].to_numpy().astype(float)
    stock = panel.align_to(order_wide, ids)[panel.FCOLS].to_numpy().astype(float)
    excess = np.maximum(stock - actual, 0.0)
    shortfall = np.maximum(actual - stock, 0.0)
    underage = tau / (1.0 - tau)
    holding = excess.sum(axis=1)
    short_units = shortfall.sum(axis=1)
    unit_cost = holding + underage * short_units
    demand = actual.sum(axis=1)
    return pd.DataFrame(
        {
            "id": ids,
            "cost_units": unit_cost,
            "cost_dollars": unit_cost * price,
            "holding_units": holding,
            "short_units": short_units,
            "period_service": (actual <= stock).mean(axis=1),
            "fill_rate": np.where(demand > 0, 1.0 - short_units / np.where(demand > 0, demand, 1.0), 1.0),
        }
    )


def simulate(sales, order_levels_by_method, taus, price, train_last=None):
    parts = []
    for method, by_tau in order_levels_by_method.items():
        for tau in taus:
            frame = newsvendor_cost(sales, by_tau[tau], tau, price, train_last)
            frame["method"] = method
            frame["tau"] = tau
            parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def by_group(sim, meta, group_col):
    labelled = sim.merge(meta[["id", group_col]], on="id", how="left")
    keys = ["method", "tau", group_col]
    grouped = labelled.groupby(keys).agg(
        series=("id", "size"),
        cost_units=("cost_units", "sum"),
        cost_dollars=("cost_dollars", "sum"),
        holding_units=("holding_units", "sum"),
        short_units=("short_units", "sum"),
        period_service=("period_service", "mean"),
        fill_rate=("fill_rate", "mean"),
    ).reset_index().rename(columns={group_col: "group"})
    overall = labelled.groupby(["method", "tau"]).agg(
        series=("id", "size"),
        cost_units=("cost_units", "sum"),
        cost_dollars=("cost_dollars", "sum"),
        holding_units=("holding_units", "sum"),
        short_units=("short_units", "sum"),
        period_service=("period_service", "mean"),
        fill_rate=("fill_rate", "mean"),
    ).reset_index()
    overall["group"] = "ALL"
    return pd.concat([grouped, overall], ignore_index=True)


def relative_to(table, baseline_method, cost_col="cost_units"):
    base = table[table["method"] == baseline_method][["tau", "group", cost_col]]
    base = base.rename(columns={cost_col: "base"})
    merged = table.merge(base, on=["tau", "group"], how="left")
    merged["vs_base_pct"] = 100.0 * (merged[cost_col] / merged["base"] - 1.0)
    return merged


def save(table, name):
    config.ensure_dirs()
    path = config.OUTPUTS_DIR / f"{name}.parquet"
    table.to_parquet(path, index=False)
    return path
