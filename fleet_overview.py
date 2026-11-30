"""
When were many tractors working? Counts per day and per month over a period.

Usage:
    python fleet_overview.py YYYY-MM-DD YYYY-MM-DD    # start and end (both included)

One query to Trino, then everything is counted locally. Days are UTC days (the "date" partition).
"working" = visited at least 30 different ~100 x 100 m squares that day (not just parked).
Saves data/overview_by_day.csv
"""
import os
import sys

import pandas as pd

from db import query
from units import machine_type, split_unit_name

from db import FLEET_TABLE as FLEET
WORKING_CELLS = 30


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: python fleet_overview.py START END   (YYYY-MM-DD)")
    start, end = sys.argv[1], sys.argv[2]
    print(f"Querying {start} .. {end}, this can take a few minutes...")

    # Fast version for an overview: group by the "date" partition (UTC day, close enough here)
    # and use approx_distinct instead of an exact count(DISTINCT), which is much heavier.
    sql = f"""
        SELECT "date" AS day,
               unit_id, unit_name,
               count(*) AS n_points,
               approx_distinct(CAST(round(lat, 3) AS varchar) || '_' || CAST(round(lon, 3) AS varchar)) AS cells
        FROM {FLEET}
        WHERE "date" BETWEEN DATE '{start}' AND DATE '{end}'
          AND satellites_count >= 4
        GROUP BY 1, 2, 3
    """
    df = query(sql)
    if df.empty:
        print("No data")
        return

    names = df.groupby("unit_id")["unit_name"].first()
    types = names.map(lambda n: machine_type(split_unit_name(n)[1]))
    df["type"] = df["unit_id"].map(types)
    df = df[df["type"].isin(["tractor", "harvester"])].copy()
    df["day"] = pd.to_datetime(df["day"])
    df["working"] = df["cells"] >= WORKING_CELLS

    by_day = df.pivot_table(index="day", columns="type", values="unit_id", aggfunc="count", fill_value=0)
    by_day.columns = [f"{c}s_reporting" for c in by_day.columns]
    working = df[df["working"]].pivot_table(index="day", columns="type", values="unit_id",
                                             aggfunc="count", fill_value=0)
    working.columns = [f"{c}s_working" for c in working.columns]
    pts = df.groupby("day")["n_points"].sum().rename("points")
    by_day = by_day.join(working, how="left").join(pts).fillna(0).astype(int)
    by_day["points_per_machine"] = (by_day["points"] / by_day.filter(like="_reporting").sum(axis=1)).round(0)

    by_month = by_day.resample("MS").agg({**{c: "mean" for c in by_day.columns if c != "points"}, "points": "sum"})
    by_month.index = by_month.index.strftime("%Y-%m")
    print("\n=== Average per day, by month ===")
    print(by_month.round(0).astype(int).to_string())

    if "tractors_working" in by_day.columns:
        print("\n=== Top 15 days by working tractors ===")
        print(by_day.sort_values("tractors_working", ascending=False).head(15).to_string())

    os.makedirs("data", exist_ok=True)
    by_day.to_csv("data/overview_by_day.csv")
    print("\nSaved: data/overview_by_day.csv")


if __name__ == "__main__":
    main()