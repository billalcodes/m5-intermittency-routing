import pandas as pd

from . import inventory, router


def validation_simulation(sales, order_by_method, taus, price, train_last):
    return inventory.simulate(sales, order_by_method, taus, price, train_last=train_last)


def select_at(val_sim, tau):
    sub = val_sim[val_sim["tau"] == tau][["id", "method", "cost_units"]]
    winners = sub.loc[sub.groupby("id")["cost_units"].idxmin(), ["id", "method"]]
    return winners.reset_index(drop=True)


def select_all(val_sim, taus):
    return {tau: select_at(val_sim, tau) for tau in taus}


def test_cost(sales, test_order_by_method, assignments, taus, price):
    parts = []
    for tau in taus:
        levels = router.assemble_order_levels(assignments[tau], test_order_by_method, [tau])
        frame = inventory.newsvendor_cost(sales, levels[tau], tau, price)
        frame["tau"] = tau
        frame["method"] = "cost_router"
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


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
