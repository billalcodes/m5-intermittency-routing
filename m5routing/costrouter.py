import numpy as np
import pandas as pd

from . import config, inventory, router


def validation_simulation(sales, order_by_method, taus, price, train_last):
    return inventory.simulate(sales, order_by_method, taus, price, train_last=train_last)


def select_at(val_sim, tau):
    sub = val_sim[val_sim["tau"] == tau][["id", "method", "cost_units"]]
    winners = sub.loc[sub.groupby("id")["cost_units"].idxmin(), ["id", "method"]]
    return winners.reset_index(drop=True)


def select_all(val_sim, taus):
    return {tau: select_at(val_sim, tau) for tau in taus}


def test_cost(sales, test_order_by_method, assignments, taus, price, name="cost_router"):
    parts = []
    for tau in taus:
        levels = router.assemble_order_levels(assignments[tau], test_order_by_method, [tau])
        frame = inventory.newsvendor_cost(sales, levels[tau], tau, price)
        frame["tau"] = tau
        frame["method"] = name
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def borderline_mask(classification, margin=0.25):
    adi = classification["adi"].to_numpy()
    cv2 = classification["cv2"].to_numpy()
    near_adi = np.abs(adi - config.ADI_THRESHOLD) <= config.ADI_THRESHOLD * margin
    near_cv2 = np.abs(cv2 - config.CV2_THRESHOLD) <= config.CV2_THRESHOLD * margin
    return near_adi | near_cv2


def two_stage_assign(classification, cost_assignment, pattern_map, margin=0.25):
    border = borderline_mask(classification, margin)
    frame = classification[["id", "label"]].copy()
    frame["method"] = frame["label"].map(pattern_map)
    cost_map = dict(zip(cost_assignment["id"], cost_assignment["method"]))
    border_ids = frame["id"].to_numpy()[border]
    frame.loc[border, "method"] = [cost_map.get(i) for i in border_ids]
    return frame, float(border.mean())


def two_stage_all(classification, assignments, pattern_map, taus, margin=0.25):
    out = {}
    for tau in taus:
        out[tau], _ = two_stage_assign(classification, assignments[tau], pattern_map, margin)
    return out


def mix_by_tau(assignments, taus):
    rows = []
    for tau in taus:
        counts = assignments[tau]["method"].value_counts()
        rows.append(
            {
                "tau": tau,
                "lightgbm": int(counts.get("lightgbm", 0)),
                "CrostonSBA": int(counts.get("CrostonSBA", 0)),
                "ml_pct": round(100.0 * counts.get("lightgbm", 0) / counts.sum(), 1),
            }
        )
    return pd.DataFrame(rows).set_index("tau")
