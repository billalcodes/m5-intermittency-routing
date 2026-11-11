import pandas as pd

STRICT = {
    "smooth": "lightgbm",
    "erratic": "CrostonSBA",
    "intermittent": "CrostonSBA",
    "lumpy": "CrostonSBA",
    "dead": "CrostonSBA",
}

ADI = {
    "smooth": "lightgbm",
    "erratic": "lightgbm",
    "intermittent": "CrostonSBA",
    "lumpy": "CrostonSBA",
    "dead": "CrostonSBA",
}


def assign(classification, routing_map):
    frame = classification[["id", "label"]].copy()
    frame["method"] = frame["label"].map(routing_map)
    return frame


def mix(assignment):
    counts = assignment["method"].value_counts()
    share = (assignment["method"].value_counts(normalize=True) * 100).round(1)
    return pd.DataFrame({"series": counts, "pct": share})


def assemble_point(assignment, point_by_method):
    parts = []
    for method, group in assignment.groupby("method"):
        wide = point_by_method[method].set_index("id").reindex(group["id"]).reset_index()
        parts.append(wide)
    return pd.concat(parts, ignore_index=True)


def assemble_quantiles(assignment, quantile_by_method):
    parts = []
    for method, group in assignment.groupby("method"):
        ids = set(group["id"].tolist())
        table = quantile_by_method[method]
        parts.append(table[table["id"].isin(ids)])
    return pd.concat(parts, ignore_index=True)


def assemble_order_levels(assignment, order_by_method, taus):
    out = {}
    for tau in taus:
        parts = []
        for method, group in assignment.groupby("method"):
            wide = order_by_method[method][tau].set_index("id").reindex(group["id"]).reset_index()
            parts.append(wide)
        out[tau] = pd.concat(parts, ignore_index=True)
    return out
