"""
Pre-flight check before the long full_run.py. Takes about a minute.

    python check_setup.py

Checks:
  1. all project files are present and the pipeline version is the latest
  2. the connection to Trino works
  3. the geozone and road caches load
  4. the pipeline runs without errors on tractor-days that FAILED before
     (the "LinearRing" error), on a normal busy day and on a sparse winter day

If everything says OK, run:
    python full_run.py --start YYYY-MM-DD --end YYYY-MM-DD --overwrite
"""
import csv
import os
import sys
import traceback

REQUIRED = ["db.py", "units.py", "track_pipeline.py", "geo_cache.py", "full_run.py", "app.py",
            "classify_day.py", "find_active.py", "day_map.py", ".env"]
EXPECTED_VERSION = "v5.5"

# tractor-days to test: the ones that crashed before + a normal day + a sparse day
def load_test_days(path="test_days.csv"):
    """Local, git-ignored file with columns unit,day,why (see test_days.example.csv)."""
    if not os.path.exists(path):
        print(f"[INFO] {path} not found, skipping the tractor-day tests")
        return []
    with open(path, encoding="utf-8") as f:
        return [(int(r["unit"]), r["day"], r.get("why", "")) for r in csv.DictReader(f)]


TEST_DAYS = load_test_days()


def step(name, fn):
    try:
        msg = fn()
        print(f"[OK]   {name}" + (f": {msg}" if msg else ""))
        return True
    except Exception as e:
        print(f"[FAIL] {name}: {e}")
        traceback.print_exc(limit=3)
        return False


def main():
    ok = True

    missing = [f for f in REQUIRED if not os.path.exists(f)]
    ok &= step("project files", lambda: (_ for _ in ()).throw(FileNotFoundError(f"missing {missing}"))
               if missing else "all present")

    import track_pipeline as tp
    ok &= step("pipeline version", lambda: tp.PIPELINE_VERSION if tp.PIPELINE_VERSION == EXPECTED_VERSION
               else (_ for _ in ()).throw(RuntimeError(
                   f"found {tp.PIPELINE_VERSION}, expected {EXPECTED_VERSION}: replace track_pipeline.py")))

    from db import query
    ok &= step("Trino connection", lambda: f"{query('SELECT 1 AS x')['x'][0]} returned")

    from geo_cache import get_geozones, get_roads, clip
    holder = {}

    def load_gz():
        holder["gz"] = get_geozones()
        has_z = bool(holder["gz"].geometry.has_z.any())
        if has_z:
            raise RuntimeError("geozone cache still has 3D shapes: delete data/cache/geozones.parquet and re-run")
        return f"{len(holder['gz'])} geozones, all 2D"

    def load_roads():
        holder["roads"] = get_roads()
        return f"{0 if holder['roads'] is None else len(holder['roads'])} road lines"

    ok &= step("geozone cache", load_gz)
    ok &= step("roads cache", load_roads)
    if not ok:
        print("\nFix the FAIL lines above first.")
        sys.exit(1)

    pad = 0.05
    for unit, day, why in TEST_DAYS:
        def run_one(unit=unit, day=day):
            pts = tp.load_points(unit, day)
            if pts.empty:
                return "no points that day (nothing to test, fine)"
            la0, la1 = pts["lat"].min() - pad, pts["lat"].max() + pad
            lo0, lo1 = pts["lon"].min() - pad, pts["lon"].max() + pad
            segs, _, rep = tp.run(pts, clip(holder["gz"], la0, la1, lo0, lo1), clip(holder["roads"], la0, la1, lo0, lo1))
            counts = segs["class"].value_counts().to_dict() if not segs.empty else {}
            return f"{rep.get('raw')} points, mode {rep.get('mode')}, segments {counts}"
        ok &= step(f"unit {unit} {day} ({why})", run_one)

    print()
    if ok:
        print("ALL OK. Start the final run:")
        print("    python full_run.py --start YYYY-MM-DD --end YYYY-MM-DD --overwrite")
    else:
        print("Something failed: send the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()