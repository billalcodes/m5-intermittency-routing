import lightgbm as lgb
import numpy as np
import pandas as pd

from .. import config, panel


def full_matrix(sales):
    cols = [c for c in sales.columns if c.startswith("d_")]
    return sales[cols].to_numpy().astype(np.float32), cols


def _feature_columns(matrix, day_indices):
    n_rows = matrix.shape[0]
    width = len(day_indices)
    cumulative = np.zeros((n_rows, matrix.shape[1] + 1), dtype=np.float64)
    np.cumsum(matrix, axis=1, out=cumulative[:, 1:])
    features = {}
    for lag in config.ML_LAGS:
        block = np.zeros((n_rows, width), dtype=np.float32)
        for j, t in enumerate(day_indices):
            if t - lag >= 0:
                block[:, j] = matrix[:, t - lag]
        features[f"lag_{lag}"] = block
    for window in config.ML_ROLL:
        block = np.full((n_rows, width), np.nan, dtype=np.float32)
        for j, t in enumerate(day_indices):
            end = t - config.HORIZON + 1
            start = end - window
            if start >= 0:
                block[:, j] = (cumulative[:, end] - cumulative[:, start]) / window
        features[f"rmean_{window}"] = block
    return features


def _snap_matrix(calendar, day_names, states):
    cal = calendar.set_index("d")
    per_state = np.vstack(
        [cal.loc[day_names, f"snap_{s}"].to_numpy() for s in ["CA", "TX", "WI"]]
    )
    code = pd.Series(states).map({"CA": 0, "TX": 1, "WI": 2}).to_numpy()
    return per_state[code]


def build_frame(sales, calendar, prices, day_indices, with_target, include_id=True):
    matrix, cols = full_matrix(sales)
    features = _feature_columns(matrix, day_indices)
    width = len(day_indices)
    n_rows = matrix.shape[0]
    day_names = [cols[t] for t in day_indices]

    cal = calendar.set_index("d")
    wday = np.tile(cal.loc[day_names, "wday"].to_numpy().astype(np.int8), n_rows)
    month = np.tile(cal.loc[day_names, "month"].to_numpy().astype(np.int8), n_rows)
    event = np.tile(cal.loc[day_names, "event_name_1"].notna().to_numpy().astype(np.int8), n_rows)
    weeks = np.tile(cal.loc[day_names, "wm_yr_wk"].to_numpy(), n_rows)
    snap = _snap_matrix(calendar, day_names, sales["state_id"].to_numpy()).ravel().astype(np.int8)

    frame = {
        "wm_yr_wk": weeks,
        "wday": wday,
        "month": month,
        "event": event,
        "snap": snap,
    }
    if include_id:
        frame["id"] = np.repeat(sales["id"].to_numpy(), width)
    for name, block in features.items():
        frame[name] = block.ravel()
    for column in config.ML_CATEGORICALS:
        frame[column] = np.repeat(sales[column].to_numpy(), width)
    if with_target:
        frame["y"] = matrix[:, day_indices].ravel()

    frame = pd.DataFrame(frame)
    prices_small = prices.rename(columns={"sell_price": "price"})
    frame = frame.merge(prices_small, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    mean_price = prices.groupby(["store_id", "item_id"])["sell_price"].mean().rename("mean_price")
    frame = frame.merge(mean_price, on=["store_id", "item_id"], how="left")
    frame["price_rel"] = frame["price"] / frame["mean_price"]
    return frame


def _encode(frame, encoders):
    for column in config.ML_CATEGORICALS:
        frame[column] = pd.Categorical(frame[column], categories=encoders[column]).codes
    return frame


def _encoders(sales):
    return {column: sorted(sales[column].unique()) for column in config.ML_CATEGORICALS}


FEATURES = (
    [f"lag_{l}" for l in config.ML_LAGS]
    + [f"rmean_{w}" for w in config.ML_ROLL]
    + ["wday", "month", "event", "snap", "price", "price_rel"]
    + config.ML_CATEGORICALS
)


def _params():
    return dict(
        objective="tweedie",
        tweedie_variance_power=1.1,
        metric="rmse",
        learning_rate=0.05,
        num_leaves=127,
        min_data_in_leaf=100,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        num_threads=0,
        verbosity=-1,
    )


def train(sales, calendar, prices, window=None, num_boost_round=400, train_last=None):
    train_last = train_last or config.TRAIN_LAST_DAY
    window = window or config.ML_TRAIN_WINDOW_DAYS
    start = train_last - window
    day_indices = list(range(start, train_last))
    frame = build_frame(sales, calendar, prices, day_indices, with_target=True, include_id=False)
    encoders = _encoders(sales)
    frame = _encode(frame, encoders)
    dataset = lgb.Dataset(
        frame[FEATURES],
        label=frame["y"],
        categorical_feature=config.ML_CATEGORICALS,
        free_raw_data=True,
    )
    model = lgb.train(_params(), dataset, num_boost_round=num_boost_round)
    return model, encoders


def predict(model, encoders, sales, calendar, prices, train_last=None):
    train_last = train_last or config.TRAIN_LAST_DAY
    day_indices = list(range(train_last, train_last + config.HORIZON))
    frame = build_frame(sales, calendar, prices, day_indices, with_target=False)
    encoded = _encode(frame.copy(), encoders)
    preds = model.predict(encoded[FEATURES])
    preds = np.clip(preds, 0, None).reshape(len(sales), config.HORIZON)
    wide = pd.DataFrame(preds, columns=panel.FCOLS)
    wide.insert(0, "id", sales["id"].to_numpy())
    return wide


def _quantile_params(alpha):
    params = _params()
    params["objective"] = "quantile"
    params["alpha"] = alpha
    params.pop("tweedie_variance_power", None)
    return params


def train_quantiles(sales, calendar, prices, quantiles, window=None, num_boost_round=300, train_last=None):
    train_last = train_last or config.TRAIN_LAST_DAY
    window = window or config.ML_TRAIN_WINDOW_DAYS
    start = train_last - window
    day_indices = list(range(start, train_last))
    frame = build_frame(sales, calendar, prices, day_indices, with_target=True, include_id=False)
    encoders = _encoders(sales)
    frame = _encode(frame, encoders)
    dataset = lgb.Dataset(
        frame[FEATURES],
        label=frame["y"],
        categorical_feature=config.ML_CATEGORICALS,
        free_raw_data=False,
    )
    models = {}
    for alpha in quantiles:
        models[alpha] = lgb.train(_quantile_params(alpha), dataset, num_boost_round=num_boost_round)
    return models, encoders


def predict_quantiles(models, encoders, sales, calendar, prices, train_last=None):
    train_last = train_last or config.TRAIN_LAST_DAY
    day_indices = list(range(train_last, train_last + config.HORIZON))
    frame = build_frame(sales, calendar, prices, day_indices, with_target=False)
    features = _encode(frame.copy(), encoders)[FEATURES]
    parts = []
    for alpha, model in models.items():
        preds = np.clip(model.predict(features), 0, None).reshape(len(sales), config.HORIZON)
        wide = pd.DataFrame(preds, columns=panel.FCOLS)
        wide.insert(0, "id", sales["id"].to_numpy())
        wide.insert(1, "q", alpha)
        parts.append(wide)
    return pd.concat(parts, ignore_index=True)


def save(wide, name="lightgbm"):
    config.ensure_dirs()
    path = config.OUTPUTS_DIR / f"forecast_{name}.parquet"
    wide.to_parquet(path, index=False)
    return path
