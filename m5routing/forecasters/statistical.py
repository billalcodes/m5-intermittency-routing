import warnings

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import CrostonClassic, CrostonSBA, TSB

from .. import config, panel

METHODS = ["CrostonClassic", "CrostonSBA", "TSB"]


def _models():
    return [CrostonClassic(), CrostonSBA(), TSB(alpha_d=0.1, alpha_p=0.1)]


def forecast_all(sales, calendar, h=None, train_last=None):
    h = h or config.HORIZON
    warnings.filterwarnings("ignore")
    parts = []
    for _, group in sales.groupby("store_id", sort=False):
        long = panel.long_for_statsforecast(group, calendar, train_last=train_last)
        engine = StatsForecast(models=_models(), freq="D", n_jobs=1)
        parts.append(engine.forecast(df=long, h=h))
    return pd.concat(parts, ignore_index=True)


def to_wide(long_forecast, method):
    ordered = long_forecast.sort_values(["unique_id", "ds"])
    values = ordered[method].to_numpy().reshape(-1, config.HORIZON)
    ids = ordered["unique_id"].to_numpy()[:: config.HORIZON]
    wide = pd.DataFrame(values, columns=panel.FCOLS)
    wide.insert(0, "id", ids)
    wide[panel.FCOLS] = wide[panel.FCOLS].clip(lower=0)
    return wide


def save(wide, method):
    config.ensure_dirs()
    path = config.OUTPUTS_DIR / f"forecast_{method}.parquet"
    wide.to_parquet(path, index=False)
    return path
