"""
Run the classification on random tractor-days and prepare a sample for hand labelling.

Usage:
    python batch_run.py --start YYYY-MM-DD --end YYYY-MM-DD    # 10 random days x 4 tractors, 50 segments per class
    python batch_run.py --start YYYY-MM-DD --end YYYY-MM-DD --days 12 --units 5 --per-class 60 --seed 7

Writes to data/batch/:
    segments.geojson   all classified segments (one row = one segment, with segment_id)
    points.csv         cleaned points of every tractor-day (to show context while labelling)
    geozones.geojson   geozones near the tracks
    label_sample.csv   segment_ids chosen for hand labelling (stratified by predicted class)
"""
import argparse
import os
import random
from datetime import date, timedelta

import geopandas as gpd
import pandas as pd

import track_pipeline as tp
from day_map import load_geozones, ROADS_PATH
from find_active import active_units

OUT_DIR = "data/batch"
MIN_CELLS = 30          # skip machines that hardly moved that day


def load_all_roads():
    if not os.path.exists(ROADS_PATH):
        print("Roads file not found, road distance will be empty")
        return None
    roads = gpd.read_file(ROADS_PATH)
    return roads.to_crs(4326) if roads.crs and roads.crs.to_epsg() != 4326 else roads


def pick_days(n, start, end, rng):
    all_days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return sorted(rng.sample(all_days, min(n, len(all_days))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--units", type=int, default=4, help="tractors per day")
    ap.add_argument("--per-class", type=int, default=50, help="segments per class to label")
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD, inclusive")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(OUT_DIR, exist_ok=True)
    roads_all = load_all_roads()

    all_segs, all_points, all_gz = [], [], []
    days = pick_days(args.days, date.fromisoformat(args.start), date.fromisoformat(args.end), rng)

    for d in days:
        day = d.isoformat()
        units = active_units(day)
        units = units[units["type"].isin(["tractor", "harvester"]) & (units["cells"] >= MIN_CELLS)]
        if units.empty:
            print(f"{day}: no active tractors")
            continue
        chosen = units.sample(n=min(args.units, len(units)), random_state=rng.randint(0, 10**6))

        for unit_id in chosen["unit_id"]:
            unit_id = int(unit_id)
            try:
                points = tp.load_points(unit_id, day)
                if len(points) < 20:
                    continue
                pad = 0.05
                lat_min, lat_max = points["lat"].min() - pad, points["lat"].max() + pad
                lon_min, lon_max = points["lon"].min() - pad, points["lon"].max() + pad
                gz = load_geozones(lat_min, lat_max, lon_min, lon_max)
                roads = roads_all.cx[lon_min:lon_max, lat_min:lat_max] if roads_all is not None else None

                segs, pts, _ = tp.run(points, gz, roads)
                if segs.empty:
                    continue
                segs = segs.reset_index(drop=True)
                segs["day"] = day
                segs["segment_id"] = [f"{unit_id}_{day}_{i}" for i in range(len(segs))]
                all_segs.append(segs)

                p = pts[["unit_id", "location_time", "lat", "lon", "speed", "standing"]].copy()
                p["day"] = day
                all_points.append(p)
                if gz is not None and not gz.empty:
                    all_gz.append(gz[["id", "area_ha", "geometry"]])

                print(f"{day} unit {unit_id}: {len(segs)} segments "
                      f"{segs['class'].value_counts().to_dict()}")
            except Exception as e:  # one bad tractor-day should not stop the batch
                print(f"{day} unit {unit_id}: ERROR {e}")

    if not all_segs:
        print("Nothing classified")
        return

    segs = gpd.GeoDataFrame(pd.concat(all_segs, ignore_index=True), crs=4326)
    out = segs.copy()
    out["start_time"] = out["start_time"].astype(str)
    out["end_time"] = out["end_time"].astype(str)
    out.to_file(os.path.join(OUT_DIR, "segments.geojson"), driver="GeoJSON")

    pts = pd.concat(all_points, ignore_index=True)
    pts["location_time"] = pts["location_time"].astype(str)
    pts.to_csv(os.path.join(OUT_DIR, "points.csv"), index=False)

    if all_gz:
        gz = gpd.GeoDataFrame(pd.concat(all_gz, ignore_index=True), crs=4326).drop_duplicates("id")
        gz.to_file(os.path.join(OUT_DIR, "geozones.geojson"), driver="GeoJSON")

    # stratified sample for labelling; shuffle so the labeller cannot guess the class from the order
    parts = []
    for cls, g in segs.groupby("class"):
        parts.append(g.sample(n=min(args.per_class, len(g)), random_state=args.seed))
    sample = pd.concat(parts).sample(frac=1, random_state=args.seed)
    sample[["segment_id"]].to_csv(os.path.join(OUT_DIR, "label_sample.csv"), index=False)

    print("\n=== Batch done ===")
    print("Tractor-days:", len(all_segs))
    print("Segments by class:", segs["class"].value_counts().to_dict())
    print("Sample to label:", len(sample), sample["class"].value_counts().to_dict())
    print("Next: streamlit run label_app.py")


if __name__ == "__main__":
    main()