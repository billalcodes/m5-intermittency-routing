import numpy as np
import pandas as pd

from . import config, data

FCOLS = [f"F{i}" for i in range(1, config.HORIZON + 1)]


def training_matrix(sales, train_last=None):
    return sales[data.train_day_columns(sales, train_last)].to_numpy()


def test_actuals(sales, train_last=None):
    cols = data.test_day_columns(sales, train_last)
    frame = pd.DataFrame(sales[cols].to_numpy(), columns=FCOLS)
    frame.insert(0, "id", sales["id"].to_numpy())
    return frame


def long_for_statsforecast(sales, calendar, day_cols=None, train_last=None):
    if day_cols is None:
        day_cols = data.train_day_columns(sales, train_last)
    d2date = dict(zip(calendar["d"], calendar["date"]))
    long = sales.melt(id_vars=["id"], value_vars=day_cols, var_name="d", value_name="y")
    long["ds"] = long["d"].map(d2date)
    long = long.rename(columns={"id": "unique_id"})
    return long[["unique_id", "ds", "y"]]


def rmsse_scale(sales, train_last=None):
    matrix = training_matrix(sales, train_last).astype(float)
    mask = matrix > 0
    has_demand = mask.any(axis=1)
    first = mask.argmax(axis=1)
    scales = np.full(matrix.shape[0], np.nan)
    for i in range(matrix.shape[0]):
        if not has_demand[i]:
            continue
        segment = matrix[i, first[i]:]
        if segment.shape[0] < 2:
            continue
        value = np.mean(np.diff(segment) ** 2)
        if value > 0:
            scales[i] = value
    return scales


def dollar_weights(sales, prices, calendar, train_last=None):
    last28 = data.train_day_columns(sales, train_last)[-config.HORIZON:]
    d2wk = dict(zip(calendar["d"], calendar["wm_yr_wk"]))
    weeks = [d2wk[d] for d in last28]
    lookup = prices[prices["wm_yr_wk"].isin(set(weeks))].set_index(
        ["store_id", "item_id", "wm_yr_wk"]
    )["sell_price"]
    keys = pd.MultiIndex.from_arrays([sales["store_id"].to_numpy(), sales["item_id"].to_numpy()])
    units = sales[last28].to_numpy().astype(float)
    price_matrix = np.zeros_like(units)
    for j, week in enumerate(weeks):
        week_prices = lookup.xs(week, level="wm_yr_wk")
        price_matrix[:, j] = week_prices.reindex(keys).to_numpy()
    price_matrix = np.nan_to_num(price_matrix)
    return (units * price_matrix).sum(axis=1)


def align_to(frame, ids):
    return frame.set_index("id").reindex(ids).reset_index()
