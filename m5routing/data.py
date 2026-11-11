import pandas as pd

from . import config


def load_calendar():
    return pd.read_csv(config.CALENDAR_PATH, parse_dates=["date"])


def load_prices():
    return pd.read_csv(config.PRICES_PATH)


def load_sales(phase="evaluation"):
    path = config.SALES_EVALUATION_PATH if phase == "evaluation" else config.SALES_VALIDATION_PATH
    return pd.read_csv(path)


def day_columns(sales):
    return [c for c in sales.columns if c.startswith("d_")]


def train_day_columns(sales, train_last=None):
    train_last = train_last or config.TRAIN_LAST_DAY
    available = set(sales.columns)
    return [f"d_{i}" for i in range(1, train_last + 1) if f"d_{i}" in available]


def test_day_columns(sales, train_last=None, horizon=None):
    train_last = train_last or config.TRAIN_LAST_DAY
    horizon = horizon or config.HORIZON
    available = set(sales.columns)
    return [f"d_{i}" for i in range(train_last + 1, train_last + 1 + horizon) if f"d_{i}" in available]


def day_to_date(calendar):
    return dict(zip(calendar["d"], calendar["date"]))


def date_range(sales, calendar):
    days = day_columns(sales)
    mapping = day_to_date(calendar)
    dates = [mapping[d] for d in days if d in mapping]
    return min(dates), max(dates)


def zero_fraction(sales):
    days = day_columns(sales)
    values = sales[days].to_numpy()
    return float((values == 0).mean())
