"""
Part 2, step 5: compare recommended routes with the trips tractors really drove.

    python evaluate_routes.py

1. From the Part 1 segments, find real trips between two different fields: a tractor works in
   geozone A, then drives only on roads (stops allowed), then works in geozone B, within 3 hours.
   Saved once to data/graph/trips.parquet.
2. For each trip, ask the router for the best route A -> B for the same hour and machine type.
3. Report how much distance and time the recommended routes would save.
Writes data/routes/route_evaluation.md and route_evaluation.csv
"""
import glob
import os

import geopandas as gpd
import numpy as np
import pandas as pd

SEG_DIR = "data/segments"
GRAPH = "data/graph"
OUT = "data/routes"
TRIPS = os.path.join(GRAPH, "trips.parquet")
MAX_TRIP_S = 3 * 3600
MIN_TRIP_KM = 0.3


def find_trips() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(os.path.join(SEG_DIR, "????-??-??.parquet"))):
        s = gpd.read_parquet(f)
        if not len(s) or "data_quality" not in s:
            continue
        s = s[s["data_quality"] == "dense"].sort_values(["unit", "start_time"])
        for unit, g in s.groupby("unit"):
            g = g.reset_index(drop=True)
            i = 0
            while i < len(g):
                a = g.iloc[i]
                if a["class"] != "defined_field" or pd.isna(a["geozone_id"]):
                    i += 1
                    continue
                j, road = i + 1, []
                while j < len(g) and g.iloc[j]["class"] == "road":
                    road.append(g.iloc[j])
                    j += 1
                if road and j < len(g):
                    b = g.iloc[j]
                    elapsed = (b["start_time"] - a["end_time"]).total_seconds()
                    if (b["class"] == "defined_field" and pd.notna(b["geozone_id"])
                            and b["geozone_id"] != a["geozone_id"] and elapsed <= MAX_TRIP_S):
                        km = sum(r["length_m"] for r in road) / 1000
                        if km >= MIN_TRIP_KM:
                            rows.append({
                                "unit": int(unit), "day": a["day"], "from_gz": int(a["geozone_id"]),
                                "to_gz": int(b["geozone_id"]), "km": km,
                                "minutes": sum(r["duration_s"] for r in road) / 60,
                                "elapsed_min": elapsed / 60,
                                "hour": a["end_time"].tz_convert("Asia/Baku").hour,
                                "machine_type": a["machine_type"], "model": a["model"],
                                "coords": [list(c) for r in road for c in r.geometry.coords],
                            })
                i = j if j > i else i + 1
    return pd.DataFrame(rows)


def load_trips() -> pd.DataFrame:
    if os.path.exists(TRIPS):
        return pd.read_parquet(TRIPS)
    t = find_trips()
    os.makedirs(GRAPH, exist_ok=True)
    if len(t):
        t.to_parquet(TRIPS)
    return t


def historical_trips(a: int, b: int) -> pd.DataFrame:
    t = load_trips()
    if t.empty:
        return t
    return t[(t["from_gz"] == a) & (t["to_gz"] == b)]


NEIGHBOUR_KM = 0.3      # best route shorter than this: the fields touch, the trip had another purpose
DETOUR_RATIO = 2.0      # real trip more than 2x the best route: went somewhere else on the way


def main():
    import argparse
    import time
    from routing import Router
    ap = argparse.ArgumentParser()
    ap.add_argument("--reroute", action="store_true",
                    help="route all trips again even if route_evaluation.csv already exists")
    args = ap.parse_args()

    trips = load_trips()
    if trips.empty:
        print("No field-to-field trips found in the segments.")
        return
    print(f"Real trips between two different fields: {len(trips)}")
    trips = trips.reset_index(drop=True)
    trips["trip_id"] = trips.index
    trips["month"] = pd.to_datetime(trips["day"].astype(str)).dt.month
    common_model = trips.groupby("machine_type")["model"].agg(lambda s: s.mode().iloc[0]).to_dict()

    # routes from an earlier run are reused, only the new columns are computed
    key = ["unit", "day", "from_gz", "to_gz", "actual_km"]
    old_csv = os.path.join(OUT, "route_evaluation.csv")
    known = None
    if os.path.exists(old_csv) and not args.reroute:
        old = pd.read_csv(old_csv)
        if {"route_km", "route_min"} <= set(old.columns):
            old["day"] = old["day"].astype(str).str[:10]
            known = old.drop_duplicates(key).set_index(key)[["route_km", "route_min"]]
            print(f"Reusing {len(known)} routes from {old_csv} (use --reroute to recompute)")

    t0 = time.time()
    router = Router()                     # the graph is loaded once
    print(f"Graph loaded in {time.time() - t0:.0f} s. Routing trips...")
    rows, done, skipped = [], 0, 0
    for (hour, mtype, month), g in trips.groupby(["hour", "machine_type", "month"]):
        router.set_conditions(int(hour), mtype, common_model.get(mtype, "MTZ 80x"), int(month))
        for r in g.itertuples():
            done += 1
            k = (r.unit, str(r.day)[:10], r.from_gz, r.to_gz, round(r.km, 2))
            if known is not None and k in known.index:
                route_km, route_min = known.loc[k, "route_km"], known.loc[k, "route_min"]
            else:
                try:
                    best = router.route(int(r.from_gz), int(r.to_gz))
                except ValueError:
                    skipped += 1
                    continue
                route_km, route_min = best["km"], best["minutes"]
            rows.append({"trip_id": r.trip_id, "unit": r.unit, "day": r.day,
                         "from_gz": r.from_gz, "to_gz": r.to_gz,
                         "actual_km": round(r.km, 2), "actual_min": round(r.minutes, 1),
                         "actual_drive_min": round(router.path_minutes(r.coords), 1),
                         "route_km": round(float(route_km), 2), "route_min": round(float(route_min), 1)})
            if done % 500 == 0:
                print(f"  {done}/{len(trips)} trips, {time.time() - t0:.0f} s")
    print(f"Compared {len(rows)} trips, {skipped} not connected in the graph, {time.time() - t0:.0f} s")
    res = pd.DataFrame(rows)
    if res.empty:
        print("No trip could be routed (fields not connected in the graph).")
        return

    res["saved_km"] = (res["actual_km"] - res["route_km"]).round(2)
    res["saved_drive_min"] = (res["actual_drive_min"] - res["route_min"]).round(1)
    res["stops_min"] = (res["actual_min"] - res["actual_drive_min"]).clip(lower=0).round(1)
    ratio = res["actual_km"] / res["route_km"].where(res["route_km"] > 0)
    res["kind"] = np.where(res["route_km"] < NEIGHBOUR_KM, "neighbour fields",
                   np.where(ratio > DETOUR_RATIO, "big detour", "direct"))

    def block(d: pd.DataFrame) -> str:
        if d.empty:
            return "_no trips_\n"
        return (
            "| | Real trips | Recommended | Saved |\n|---|---|---|---|\n"
            f"| Total distance | {d['actual_km'].sum():.0f} km | {d['route_km'].sum():.0f} km | "
            f"{d['saved_km'].sum():.0f} km ({d['saved_km'].sum() / d['actual_km'].sum():.0%}) |\n"
            f"| Total driving time (model, no stops) | {d['actual_drive_min'].sum() / 60:.0f} h | "
            f"{d['route_min'].sum() / 60:.0f} h | {d['saved_drive_min'].sum() / 60:.0f} h "
            f"({d['saved_drive_min'].sum() / max(d['actual_drive_min'].sum(), 1e-9):.0%}) |\n"
            f"| Median distance | {d['actual_km'].median():.2f} km | {d['route_km'].median():.2f} km | "
            f"{d['saved_km'].median():.2f} km |\n"
            f"| Shorter by > 100 m | | | {(d['saved_km'] > 0.1).mean():.0%} of trips |\n"
        )

    direct = res[res["kind"] == "direct"]
    counts = res["kind"].value_counts()
    text = (
        "# Recommended routes vs real trips\n\n"
        f"Real field-to-field trips found: {len(trips)}; compared: {len(res)} "
        f"({len(trips) - len(res)} have no road connection in the graph).\n\n"
        "Driving time is compared fairly: the model's time along the real path vs along the "
        "recommended path. Stops on the way (waiting, unloading, breaks) are counted separately, "
        f"because a better route does not remove them: {res['stops_min'].sum() / 60:.0f} h in total.\n\n"
        "## Trip kinds\n\n"
        f"- **direct**: {counts.get('direct', 0)} trips. Real trip at most {DETOUR_RATIO:.0f}x the best route; "
        "the difference is the route choice. **These are the savings.**\n"
        f"- **big detour**: {counts.get('big detour', 0)} trips. Real trip more than {DETOUR_RATIO:.0f}x the best route; "
        "most likely the tractor went somewhere else on the way (base, fuel, another job). Not counted as savings.\n"
        f"- **neighbour fields**: {counts.get('neighbour fields', 0)} trips. The fields touch "
        f"(best route under {NEIGHBOUR_KM} km), the trip had another purpose. Not counted.\n\n"
        "## Savings on direct trips\n\n" + block(direct) +
        "\n## All compared trips (upper bound, includes detours)\n\n" + block(res) +
        "\n## Biggest savings on direct trips\n\n```\n" +
        direct.sort_values("saved_km", ascending=False)
              .head(10)[["unit", "day", "from_gz", "to_gz", "actual_km", "route_km", "saved_km",
                         "actual_drive_min", "route_min", "stops_min"]].to_string(index=False) +
        "\n```\n"
    )
    os.makedirs(OUT, exist_ok=True)
    res.to_csv(old_csv, index=False)
    with open(os.path.join(OUT, "route_evaluation.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("Saved:", os.path.join(OUT, "route_evaluation.md"))


if __name__ == "__main__":
    main()