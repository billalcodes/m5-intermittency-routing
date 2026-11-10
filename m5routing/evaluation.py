import numpy as np
import pandas as pd

from . import panel


def evaluate(sales, forecasts, classification, prices, calendar):
    ids = sales["id"].to_numpy()
    actuals = panel.test_actuals(sales)[panel.FCOLS].to_numpy().astype(float)
    scale = panel.rmsse_scale(sales)
    weights = panel.dollar_weights(sales, prices, calendar)
    labels = classification.set_index("id").reindex(ids)["label"].to_numpy()

    result = pd.DataFrame({"id": ids, "label": labels, "weight": weights, "scale": scale})
    for name, wide in forecasts.items():
        aligned = panel.align_to(wide, ids)[panel.FCOLS].to_numpy().astype(float)
        mse = np.mean((actuals - aligned) ** 2, axis=1)
        result[name] = np.sqrt(mse / scale)
    return result


def _weighted(values, weights):
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return np.nan
    return np.average(values[mask], weights=weights[mask])


def summary(result, method_names):
    valid = result[np.isfinite(result["scale"])].copy()
    rows = []
    for label, group in valid.groupby("label"):
        row = {"label": label, "series": len(group)}
        for name in method_names:
            row[f"{name}_mean"] = group[name].mean()
            row[f"{name}_wrmsse"] = _weighted(group[name].to_numpy(), group["weight"].to_numpy())
        rows.append(row)
    overall = {"label": "ALL", "series": len(valid)}
    for name in method_names:
        overall[f"{name}_mean"] = valid[name].mean()
        overall[f"{name}_wrmsse"] = _weighted(valid[name].to_numpy(), valid["weight"].to_numpy())
    rows.append(overall)
    return pd.DataFrame(rows).set_index("label")


def save(result, name="baseline_rmsse"):
    from . import config

    config.ensure_dirs()
    path = config.OUTPUTS_DIR / f"{name}.parquet"
    result.to_parquet(path, index=False)
    return path
