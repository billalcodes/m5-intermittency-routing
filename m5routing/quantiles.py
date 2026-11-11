import numpy as np
import pandas as pd
from scipy import stats

from . import config, panel

QUANTILES = [0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995]
TAILS = [0.005, 0.995]


def _active_segments(sales, train_last=None):
    matrix = panel.training_matrix(sales, train_last).astype(float)
    mask = matrix > 0
    has_demand = mask.any(axis=1)
    first = mask.argmax(axis=1)
    return matrix, has_demand, first


def spl_scale(sales, train_last=None):
    matrix, has_demand, first = _active_segments(sales, train_last)
    scales = np.full(matrix.shape[0], np.nan)
    for i in range(matrix.shape[0]):
        if not has_demand[i]:
            continue
        segment = matrix[i, first[i]:]
        if segment.shape[0] < 2:
            continue
        value = np.mean(np.abs(np.diff(segment)))
        if value > 0:
            scales[i] = value
    return scales


def daily_dispersion(sales, train_last=None):
    matrix, has_demand, first = _active_segments(sales, train_last)
    mean = np.full(matrix.shape[0], np.nan)
    var = np.full(matrix.shape[0], np.nan)
    for i in range(matrix.shape[0]):
        if not has_demand[i]:
            continue
        segment = matrix[i, first[i]:]
        mean[i] = segment.mean()
        var[i] = segment.var()
    phi = np.where(mean > 0, var / np.where(mean > 0, mean, 1.0), 1.0)
    return phi


def _quantile_values(mu, phi, q):
    values = np.zeros_like(mu, dtype=float)
    positive = mu > 0
    poisson = positive & (phi <= 1.0)
    negbin = positive & (phi > 1.0)
    values[poisson] = stats.poisson.ppf(q, mu[poisson])
    size = mu[negbin] / (phi[negbin] - 1.0)
    prob = size / (size + mu[negbin])
    values[negbin] = stats.nbinom.ppf(q, size, prob)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def point_to_quantiles(point_wide, sales, quantiles=QUANTILES, train_last=None):
    ids = sales["id"].to_numpy()
    aligned = panel.align_to(point_wide, ids)
    mu = aligned["F1"].to_numpy().astype(float)
    phi = daily_dispersion(sales, train_last)
    parts = []
    for q in quantiles:
        values = _quantile_values(mu, phi, q)
        wide = pd.DataFrame(np.repeat(values[:, None], config.HORIZON, axis=1), columns=panel.FCOLS)
        wide.insert(0, "id", ids)
        wide.insert(1, "q", q)
        parts.append(wide)
    return pd.concat(parts, ignore_index=True)


def enforce_monotone(quantile_long, quantiles=QUANTILES):
    ordered = quantile_long.sort_values(["id", "q"])
    blocks = ordered[panel.FCOLS].to_numpy().reshape(-1, len(quantiles), config.HORIZON)
    blocks = np.maximum.accumulate(blocks, axis=1)
    ordered[panel.FCOLS] = blocks.reshape(-1, config.HORIZON)
    return ordered


def save(quantile_long, name):
    config.ensure_dirs()
    path = config.OUTPUTS_DIR / f"quantile_{name}.parquet"
    quantile_long.to_parquet(path, index=False)
    return path


def _pinball(actual, forecast, q):
    diff = actual - forecast
    return np.where(diff >= 0, q * diff, (q - 1.0) * diff)


def scaled_pinball(sales, quantile_long, scale, quantiles=QUANTILES, train_last=None):
    ids = sales["id"].to_numpy()
    actuals = panel.test_actuals(sales, train_last)[panel.FCOLS].to_numpy().astype(float)
    rows = []
    for q in quantiles:
        wide = panel.align_to(quantile_long[quantile_long["q"] == q].drop(columns="q"), ids)
        forecast = wide[panel.FCOLS].to_numpy().astype(float)
        loss = _pinball(actuals, forecast, q).mean(axis=1) / scale
        rows.append(pd.DataFrame({"id": ids, "q": q, "spl": loss}))
    return pd.concat(rows, ignore_index=True)


def summary(spl_table, labels, weights, ids):
    frame = spl_table.merge(
        pd.DataFrame({"id": ids, "label": labels, "weight": weights}), on="id", how="left"
    )
    frame = frame[np.isfinite(frame["spl"])]
    rows = []
    for q, group in frame.groupby("q"):
        row = {"q": q, "spl_mean": group["spl"].mean(),
               "wspl": np.average(group["spl"], weights=group["weight"])}
        rows.append(row)
    return pd.DataFrame(rows).set_index("q")


def summary_by_label(spl_table, labels, weights, ids, quantiles=TAILS):
    frame = spl_table.merge(
        pd.DataFrame({"id": ids, "label": labels, "weight": weights}), on="id", how="left"
    )
    frame = frame[np.isfinite(frame["spl"]) & frame["q"].isin(quantiles)]
    rows = []
    for (label, q), group in frame.groupby(["label", "q"]):
        rows.append({"label": label, "q": q,
                     "wspl": np.average(group["spl"], weights=group["weight"])})
    return pd.DataFrame(rows).pivot(index="label", columns="q", values="wspl")
