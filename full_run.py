"""
Classify the whole period for all tractors and harvesters. One Trino query per day.

Usage:
    python full_run.py --start YYYY-MM-DD --end YYYY-MM-DD
    python full_run.py --start YYYY-MM-DD --end YYYY-MM-DD --overwrite                       # redo days that are already done

Output:
    data/segments/YYYY-MM-DD.parquet   one file per day: unit, plate, model, machine_type,
                                       start_time, end_time, geometry, class, geozone_id,
                                       length_m, duration_s, ...
    data/segments/run_log.csv          what happened on each day

Days already in data/segments/ are skipped, so you can stop with Ctrl+C and continue later.
"""
import argparse
import os
import time
from datetime import date, timedelta

import geopandas as gpd
import pandas as pd

import track_pipeline as tp
from db import query
from geo_cache import get_geozones, get_roads, clip
from units import machine_type, split_unit_name

OUT_DIR = "data/segments"
FLEET = tp.FLEET
PAD = 0.05


def load_day(day: str) -> pd.DataFrame:
    sql = f"""
        SELECT unit_id, unit_name, location_time, lat, lon, speed, course,
               satellites_count, params_values
        FROM {FLEET}
        WHERE "date" BETWEEN DATE '{day}' - INTERVAL '1' DAY AND DATE '{day}'
          AND location_time >= TIMESTAMP '{day} 00:00:00 Asia/Baku'
          AND location_time <  TIMESTAMP '{day} 00:00:00 Asia/Baku' + INTERVAL '1' DAY
    """
    df = query(sql)
    if df.empty:
        return df
    df["location_time"] = pd.to_datetime(df["location_time"], utc=True).dt.tz_convert("Asia/Baku")
    return df


def process_day(day: str, geozones, roads) -> tuple[gpd.GeoDataFrame | None, dict]:
    t0 = time.time()
    df = load_day(day)
    log = {"day": day, "points": len(df), "units": 0, "units_ok": 0, "segments": 0, "errors": 0}
    if df.empty:
        return None, log

    names = df.groupby("unit_id")["unit_name"].first()
    types = names.map(lambda n: machine_type(split_unit_name(n)[1]))
    keep = types[types.isin(["tractor", "harvester"])].index
    df = df[df["unit_id"].isin(keep)]
    log["units"] = int(df["unit_id"].nunique())

    parts = []
    for unit_id, pts in df.groupby("unit_id"):
        if len(pts) < 3:
            continue
        pts = pts.sort_values("location_time")
        try:
            lat_min, lat_max = pts["lat"].min() - PAD, pts["lat"].max() + PAD
            lon_min, lon_max = pts["lon"].min() - PAD, pts["lon"].max() + PAD
            segs, _, _ = tp.run(pts,
                                clip(geozones, lat_min, lat_max, lon_min, lon_max),
                                clip(roads, lat_min, lat_max, lon_min, lon_max))
            if not segs.empty:
                segs["day"] = day
                parts.append(segs)
            log["units_ok"] += 1
        except Exception as e:
            log["errors"] += 1
            print(f"  unit {unit_id}: ERROR {e}")

    log["seconds"] = round(time.time() - t0)
    if not parts:
        return None, log
    out = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)
    log["segments"] = len(out)
    return out, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD, inclusive")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    geozones = get_geozones()
    roads = get_roads()

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    days = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    log_path = os.path.join(OUT_DIR, "run_log.csv")

    for day in days:
        path = os.path.join(OUT_DIR, f"{day}.parquet")
        if os.path.exists(path) and not args.overwrite:
            print(f"{day}: already done, skip")
            continue
        segs, log = process_day(day, geozones, roads)
        if segs is not None:
            segs.to_parquet(path)
            counts = segs["class"].value_counts().to_dict()
        else:
            # empty marker so the day is not re-queried next time
            gpd.GeoDataFrame({"class": []}, geometry=[], crs=4326).to_parquet(path)
            counts = {}
        print(f"{day}: {log['units']} machines, {log['segments']} segments {counts}, "
              f"{log.get('seconds', 0)} s, errors {log['errors']}")
        pd.DataFrame([log]).to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)

    print("\nDone. Segments are in", OUT_DIR)


if __name__ == "__main__":
    main()