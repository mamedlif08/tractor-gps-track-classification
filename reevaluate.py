"""
Check the CURRENT rules against your existing hand labels, without labelling again.

Why a separate script: when the rules change, segments are cut differently, so the old
segment_ids no longer match. Here every labelled segment is treated as a time interval
(tractor + start..end + your label). The tractor-day is re-classified with the current
track_pipeline.py, and the predicted class of the interval is the class that covers most
of its time.

Usage:
    python reevaluate.py

The first run downloads the raw points of the labelled tractor-days into data/batch/raw/
(a few minutes). Later runs read them from disk and take seconds, so you can change
CONFIG in track_pipeline.py and re-run as often as you like.
Writes data/batch/reevaluation.md
"""
import os

import geopandas as gpd
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import track_pipeline as tp
from geo_cache import get_geozones, get_roads, clip

BATCH = "data/batch"
RAW_DIR = os.path.join(BATCH, "raw")
CLASSES = ["road", "defined_field", "undefined_field"]
PAD = 0.05


def raw_points(unit: int, day: str) -> pd.DataFrame:
    path = os.path.join(RAW_DIR, f"{unit}_{day}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = tp.load_points(unit, day)
    os.makedirs(RAW_DIR, exist_ok=True)
    df.to_parquet(path)
    return df


def predict_intervals(intervals: pd.DataFrame, segs: gpd.GeoDataFrame) -> pd.DataFrame:
    """For each labelled interval: seconds covered by each predicted class."""
    rows = []
    for r in intervals.itertuples():
        cover = {c: 0.0 for c in CLASSES}
        if segs is not None and not segs.empty:
            s0 = segs["start_time"].clip(lower=r.start_time)
            s1 = segs["end_time"].clip(upper=r.end_time)
            ov = (s1 - s0).dt.total_seconds().clip(lower=0)
            for c in CLASSES:
                cover[c] = float(ov[segs["class"] == c].sum())
        total = max((r.end_time - r.start_time).total_seconds(), 1.0)
        covered = sum(cover.values())
        # not covered by any moving segment = standing / dropped as noise -> not field work -> road
        none = max(total - covered, 0.0)
        pred = max(cover, key=cover.get) if covered >= 0.3 * total else "road"
        rows.append({"segment_id": r.segment_id, "true": r.label, "pred": pred,
                     "duration_s": total, "uncovered_share": round(none / total, 2),
                     **{f"t_{c}": cover[c] for c in CLASSES}, "t_none": none})
    return pd.DataFrame(rows)


def main():
    labels = pd.read_csv(os.path.join(BATCH, "labels.csv"))
    labels = labels[labels["label"] != "unsure"]
    segs_old = gpd.read_file(os.path.join(BATCH, "segments.geojson"))
    iv = labels.merge(segs_old[["segment_id", "unit", "day", "start_time", "end_time"]], on="segment_id")
    iv["start_time"] = pd.to_datetime(iv["start_time"], utc=True)
    iv["end_time"] = pd.to_datetime(iv["end_time"], utc=True)
    iv["day"] = iv["day"].astype(str).str[:10]

    geozones_all, roads_all = get_geozones(), get_roads()
    results = []
    for (unit, day), part in iv.groupby(["unit", "day"]):
        pts = raw_points(int(unit), day)
        if pts.empty:
            continue
        lat_min, lat_max = pts["lat"].min() - PAD, pts["lat"].max() + PAD
        lon_min, lon_max = pts["lon"].min() - PAD, pts["lon"].max() + PAD
        segs, _, _ = tp.run(pts, clip(geozones_all, lat_min, lat_max, lon_min, lon_max),
                            clip(roads_all, lat_min, lat_max, lon_min, lon_max))
        if not segs.empty:
            segs = segs.copy()
            segs["start_time"] = pd.to_datetime(segs["start_time"], utc=True)
            segs["end_time"] = pd.to_datetime(segs["end_time"], utc=True)
        results.append(predict_intervals(part, segs))
        print(f"{day} unit {unit}: {len(part)} labelled intervals checked")

    res = pd.concat(results, ignore_index=True)

    rep_seg = classification_report(res["true"], res["pred"], labels=CLASSES, zero_division=0, digits=3)
    cm_seg = pd.DataFrame(confusion_matrix(res["true"], res["pred"], labels=CLASSES),
                          index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])

    # by time: how many hours of each true class the current rules put into each class
    hours = res.groupby("true")[[f"t_{c}" for c in CLASSES] + ["t_none"]].sum() / 3600
    hours.columns = [f"pred {c}" for c in CLASSES] + ["standing / noise"]
    hours = hours.reindex(CLASSES).fillna(0).round(1)
    correct_h = sum(hours.loc[c, f"pred {c}"] for c in CLASSES)
    field_total = hours.drop(columns="standing / noise").sum().sum()

    errors = res[res["true"] != res["pred"]].sort_values("duration_s", ascending=False)

    text = (
        "# Re-evaluation of the current rules on the hand labels\n\n"
        f"Labelled intervals: {len(res)}\n\n"
        f"## By segment (class that covers most of the labelled interval)\n\n```\n{rep_seg}\n"
        f"Confusion matrix:\n{cm_seg.to_string()}\n```\n\n"
        f"## By time (hours)\n\n```\n{hours.to_string()}\n\n"
        f"Time accuracy on moving time: {correct_h / max(field_total, 1e-9):.3f}\n```\n\n"
        f"## Still wrong (longest first)\n\n```\n"
        f"{errors[['segment_id', 'true', 'pred', 'duration_s', 'uncovered_share']].head(30).to_string(index=False)}\n```\n"
    )
    out = os.path.join(BATCH, "reevaluation.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print("Saved:", out)


if __name__ == "__main__":
    main()