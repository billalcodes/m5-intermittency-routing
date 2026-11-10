import numpy as np
import pandas as pd

from . import config, data


def _first_nonzero_index(matrix):
    mask = matrix > 0
    has_demand = mask.any(axis=1)
    first = mask.argmax(axis=1)
    return first, has_demand


def compute_intermittency(matrix):
    matrix = matrix.astype(float)
    n_days = matrix.shape[1]
    first, has_demand = _first_nonzero_index(matrix)
    active_days = np.where(has_demand, n_days - first, 0).astype(float)
    nonzero_days = (matrix > 0).sum(axis=1).astype(float)
    total = matrix.sum(axis=1)
    total_sq = (matrix ** 2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        adi = np.where(nonzero_days > 0, active_days / nonzero_days, np.nan)
        cv2 = np.where(nonzero_days > 0, nonzero_days * total_sq / (total ** 2) - 1.0, np.nan)
    cv2 = np.where((~np.isnan(cv2)) & (cv2 < 0), 0.0, cv2)
    return adi, cv2, active_days, nonzero_days


def label_from_rule(adi, cv2):
    labels = np.full(adi.shape, "dead", dtype=object)
    valid = ~np.isnan(adi)
    low_adi = adi < config.ADI_THRESHOLD
    low_cv2 = cv2 < config.CV2_THRESHOLD
    labels[valid & low_adi & low_cv2] = "smooth"
    labels[valid & low_adi & ~low_cv2] = "erratic"
    labels[valid & ~low_adi & low_cv2] = "intermittent"
    labels[valid & ~low_adi & ~low_cv2] = "lumpy"
    return labels


def classify(sales):
    columns = data.train_day_columns(sales)
    matrix = sales[columns].to_numpy()
    adi, cv2, active_days, nonzero_days = compute_intermittency(matrix)
    labels = label_from_rule(adi, cv2)
    return pd.DataFrame(
        {
            "id": sales["id"].to_numpy(),
            "item_id": sales["item_id"].to_numpy(),
            "dept_id": sales["dept_id"].to_numpy(),
            "cat_id": sales["cat_id"].to_numpy(),
            "store_id": sales["store_id"].to_numpy(),
            "state_id": sales["state_id"].to_numpy(),
            "adi": adi,
            "cv2": cv2,
            "active_days": active_days,
            "nonzero_days": nonzero_days,
            "label": labels,
        }
    )


def save_classification(frame, path=None):
    config.ensure_dirs()
    path = path or (config.OUTPUTS_DIR / "sbc_classification.csv")
    frame.to_csv(path, index=False)
    return path
