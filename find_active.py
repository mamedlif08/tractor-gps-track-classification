"""
Find tractors that actually worked on a day or over a period (not parked all the time).

"cells" = how many different ~100 x 100 m squares the machine visited.
A parked machine with GPS jitter stays in a few cells; a working one visits hundreds.

Usage:
    python find_active.py YYYY-MM-DD                  # one day
    python find_active.py YYYY-MM-DD YYYY-MM-DD       # a period (both days included), one query
"""
import sys

from db import query
from units import machine_type, split_unit_name

from db import FLEET_TABLE as FLEET


def _active(start: str, end: str):
    sql = f"""
        SELECT unit_id, unit_name,
               count(DISTINCT CAST(round(lat, 3) AS varchar) || '_' || CAST(round(lon, 3) AS varchar)) AS cells,
               count(DISTINCT date(location_time AT TIME ZONE 'Asia/Baku')) AS days,
               count_if(speed > 3) AS moving_points,
               count(*) AS n_points
        FROM {FLEET}
        WHERE "date" BETWEEN DATE '{start}' - INTERVAL '1' DAY AND DATE '{end}'
          AND location_time >= TIMESTAMP '{start} 00:00:00 Asia/Baku'
          AND location_time <  TIMESTAMP '{end} 00:00:00 Asia/Baku' + INTERVAL '1' DAY
          AND satellites_count >= 5
        GROUP BY 1, 2
    """
    df = query(sql)
    if df.empty:
        return df
    df["model"] = df["unit_name"].map(lambda s: split_unit_name(s)[1])
    df["type"] = df["model"].map(machine_type)
    return df


def active_units(day: str):
    """All units that moved on this Baku day, with machine type and activity measures."""
    return _active(day, day)


def active_units_period(start: str, end: str):
    return _active(start, end)


def main():
    if len(sys.argv) not in (2, 3):
        print("Usage: python find_active.py <YYYY-MM-DD> [<YYYY-MM-DD end>]")
        sys.exit(1)
    start = sys.argv[1]
    end = sys.argv[2] if len(sys.argv) == 3 else start
    df = _active(start, end)
    if df.empty:
        print("No data in this period")
        return

    print(df["type"].value_counts().to_string(), "\n")

    top = (df[df["type"].isin(["tractor", "harvester"])]
           .sort_values("cells", ascending=False)
           .head(20))
    cols = ["unit_id", "unit_name", "type", "days", "cells", "moving_points", "n_points"]
    print(top[cols].to_string(index=False))

    unknown = df[df["type"] == "unknown"]["model"].unique()
    if len(unknown):
        print("\nUnknown models (add a rule in units.py):", list(unknown))


if __name__ == "__main__":
    main()