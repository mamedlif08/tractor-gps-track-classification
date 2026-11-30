"""
Part 2, steps 2-3: travel-time model for the road graph.

    python travel_model.py

Every pass over a graph edge (data/graph/traversals/) is one training row:
    target   : speed on that edge, km/h  (time = length / speed)
    features : edge length, the edge's usual speed and number of passes (from the training days
               only), hour of day, day of week, month, machine type (tractor / harvester), model

The last 20% of days are held out as the test period, so the model is checked on days it never saw.
It is compared with two simple baselines:
    - one speed for every edge (the median of the training days)
    - each edge's own average speed from the training days
Writes data/graph/travel_model.joblib and data/graph/travel_model_report.md
"""
import glob
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

GRAPH = "data/graph"
FEATURES = ["length_m", "edge_speed", "edge_passes", "hour", "dow", "month", "machine_type", "model"]
CATEGORICAL = ["machine_type", "model"]
TOP_MODELS = 30


def load_traversals() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(GRAPH, "traversals", "*.parquet")))
    if not files:
        raise SystemExit("No traversals found: run build_graph.py first")
    t = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    edges = pd.read_parquet(os.path.join(GRAPH, "edges.parquet"), columns=["u", "v"])
    t = t.merge(edges, on=["u", "v"])          # only edges that made it into the graph
    t["speed"] = t["dist_m"] / t["dt_s"] * 3.6
    d = pd.to_datetime(t["day"])
    t["dow"], t["month"] = d.dt.dayofweek, d.dt.month
    return t


def edge_stats(train: pd.DataFrame) -> pd.DataFrame:
    g = train.groupby(["u", "v"]).agg(sum_d=("dist_m", "sum"), sum_t=("dt_s", "sum"), edge_passes=("dt_s", "size"))
    g["edge_speed"] = g["sum_d"] / g["sum_t"] * 3.6
    return g[["edge_speed", "edge_passes"]].reset_index()


def encode(df: pd.DataFrame, cats: dict) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].where(X[c].isin(cats[c]), "other"), categories=cats[c] + ["other"]).codes
    return X


def mae_time(df: pd.DataFrame, pred_speed) -> float:
    pred_t = df["dist_m"] / np.clip(pred_speed, 1, None) * 3.6
    return float(np.mean(np.abs(pred_t - df["dt_s"])))


def main():
    t = load_traversals()
    days = sorted(t["day"].unique())
    cut = days[int(len(days) * 0.8)] if len(days) >= 5 else days[-1]
    train, test = t[t["day"] < cut].copy(), t[t["day"] >= cut].copy()
    if train.empty or test.empty:
        raise SystemExit("Not enough days for a train / test split")

    stats = edge_stats(train)
    global_speed = float(train["speed"].median())
    for df in (train, test):
        df_m = df.merge(stats, on=["u", "v"], how="left")
        df["edge_speed"] = df_m["edge_speed"].fillna(global_speed).values
        df["edge_passes"] = df_m["edge_passes"].fillna(0).values
        df["length_m"] = df["dist_m"]

    cats = {"machine_type": sorted(train["machine_type"].dropna().unique().tolist()),
            "model": train["model"].value_counts().head(TOP_MODELS).index.tolist()}
    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=50,
        categorical_features=[FEATURES.index(c) for c in CATEGORICAL], random_state=0)
    model.fit(encode(train, cats), train["speed"].clip(1, 60))

    pred = model.predict(encode(test, cats))
    res = {
        "one speed for all edges": mae_time(test, np.full(len(test), global_speed)),
        "each edge's own average": mae_time(test, test["edge_speed"].values),
        "ML model (gradient boosting)": mae_time(test, pred),
    }
    best = min(res, key=res.get)

    # the final model is refit on all days, with edge stats from all days, for routing
    all_stats = edge_stats(t)
    t_m = t.merge(all_stats, on=["u", "v"], how="left")
    t["edge_speed"], t["edge_passes"], t["length_m"] = t_m["edge_speed"].values, t_m["edge_passes"].values, t["dist_m"]
    model.fit(encode(t, cats), t["speed"].clip(1, 60))
    joblib.dump({"model": model, "cats": cats, "features": FEATURES, "edge_stats": all_stats,
                 "global_speed": float(t["speed"].median())}, os.path.join(GRAPH, "travel_model.joblib"))

    lines = [f"| {k} | {v:.1f} s |" for k, v in res.items()]
    text = (
        "# Travel-time model\n\n"
        f"Training rows (edge passes): {len(train):,}  |  test rows: {len(test):,}\n"
        f"Train days: {days[0]} .. {cut} (excl.)  |  test days: {cut} .. {days[-1]}\n\n"
        "Mean absolute error of the time to drive one graph edge (~50 m), test days:\n\n"
        "| Method | Error |\n|---|---|\n" + "\n".join(lines) + "\n\n"
        f"Best: **{best}**\n"
    )
    with open(os.path.join(GRAPH, "travel_model_report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("Saved:", os.path.join(GRAPH, "travel_model.joblib"))


def predict_edge_times(edges: pd.DataFrame, hour: int, machine_type: str, model_name: str, month: int,
                       dow: int = 2, bundle=None) -> np.ndarray:
    """Predicted seconds to drive each edge for one scenario. Used by routing.py."""
    b = bundle or joblib.load(os.path.join(GRAPH, "travel_model.joblib"))
    e = edges[["u", "v", "length_m"]].merge(b["edge_stats"], on=["u", "v"], how="left")
    X = pd.DataFrame({
        "length_m": e["length_m"].values,
        "edge_speed": e["edge_speed"].fillna(b["global_speed"]).values,
        "edge_passes": e["edge_passes"].fillna(0).values,
        "hour": hour, "dow": dow, "month": month,
        "machine_type": machine_type, "model": model_name,
    })
    speed = np.clip(b["model"].predict(encode(X, b["cats"])), 1, 60)
    return e["length_m"].values / speed * 3.6


if __name__ == "__main__":
    main()