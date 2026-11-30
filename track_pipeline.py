"""
Part 1 pipeline, rule-based (v5: tuned on the first hand-labelled evaluation).

points -> clean -> stop detection -> moving runs -> chunks -> classify -> merged segments

Classes:
    road             - driving between places
    defined_field    - working inside a geozone polygon
    undefined_field  - field-like work outside any geozone

All thresholds live in CONFIG so they are easy to tune.
"""
import json

import geopandas as gpd
import shapely
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiPoint, Point

from db import query
from units import split_unit_name, machine_type

PIPELINE_VERSION = "v5.5"
from db import FLEET_TABLE as FLEET

CONFIG = {
    # cleaning
    "min_satellites": 4,
    "max_hdop": 3.0,
    "max_jump_speed_kmh": 60,      # implied speed between two points above this = GPS jump
    # stops / GPS jitter
    "stop_window": 5,              # points before and after
    "stop_radius_m": 40,           # if the machine moved less than this over the window, it is standing
    # segment splitting
    "max_gap_s": 300,
    "max_gap_m": 1000,
    "chunk_s": 300,                # outside geozones, classify in ~5 minute chunks
    "min_chunk_points": 4,
    # defined field
    "geozone_share": 0.6,          # share of chunk points inside one geozone
    # road vs undefined field
    "road_dist_m": 25,             # median distance to nearest road
    "road_straightness": 0.6,
    "road_speed_kmh": 12,
    "uturn_angle": 150,            # heading change counted as a U-turn
    "field_uturns": 2,
    "field_speed_kmh": 10,
    "field_straightness": 0.4,
    "field_min_width_m": 15,       # field passes are side by side; a road out-and-back is one narrow line
    "field_max_speed_kmh": 15,     # nobody works a field at 25+ km/h
    # v5, after the first hand-labelled evaluation
    "uncertain_block_field_s": 1200,  # 20+ min of slow straight passes covering an area = field work
    "uncertain_block_width_m": 50,
    "block_fold_straightness": 0.35,  # below this the block goes back and forth (field passes)
    "field_area_buffer_m": 40,     # area of neighbouring field work, grown by this
    "field_area_share": 0.6,       # share of a block's points inside that area to count as field
    "short_field_m": 800,          # an isolated short "field" between roads = yard / village manoeuvre
    "short_field_s": 1200,
    "transit_max_m": 1500,         # outside-geozone "field" next to geozone work shorter than this = edge road
    # sparse mode (Jan - early Sep: about one point every 30-60 min per machine)
    "sparse_median_gap_s": 180,    # if the median gap between points is larger, use sparse mode
    "sparse_max_gap_s": 3 * 3600,  # do not connect two points further apart in time than this
    "sparse_still_m": 50,          # two points closer than this = the machine did not move
    "sparse_drift_m": 300,         # speed ~0 at both points and moved less than this = GPS drift, not work
    "sparse_min_segment_m": 200,   # sparse segments shorter than this are noise (parked machine), drop them
    "sparse_work_speed_kmh": 3,    # sparse "field" needs this speed at both points
}


# ---------------------------------------------------------------- loading

def load_points(unit_id: int, day: str) -> pd.DataFrame:
    sql = f"""
        SELECT unit_id, unit_name, location_time, lat, lon, speed, course,
               satellites_count, params_values
        FROM {FLEET}
        WHERE "date" BETWEEN DATE '{day}' - INTERVAL '1' DAY AND DATE '{day}'
          AND location_time >= TIMESTAMP '{day} 00:00:00 Asia/Baku'
          AND location_time <  TIMESTAMP '{day} 00:00:00 Asia/Baku' + INTERVAL '1' DAY
          AND unit_id = {unit_id}
        ORDER BY location_time
    """
    df = query(sql)
    df["location_time"] = pd.to_datetime(df["location_time"], utc=True).dt.tz_convert("Asia/Baku")
    return df


def _hdop(params: str):
    if not params or params == "{}":
        return np.nan
    try:
        return json.loads(params).get("hdop", np.nan)
    except (ValueError, AttributeError):
        return np.nan


# ---------------------------------------------------------------- geometry helpers

def to_metric(df: pd.DataFrame) -> gpd.GeoDataFrame:
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")
    return gdf.to_crs(gdf.estimate_utm_crs())


def _step_dist(x, y):
    d = np.hypot(np.diff(x), np.diff(y))
    return np.concatenate([[0.0], d])


def _bearing(x, y):
    """Bearing of each step in degrees, computed from coordinates (the 'course' field is noisy)."""
    b = np.degrees(np.arctan2(np.diff(x), np.diff(y))) % 360
    return np.concatenate([[np.nan], b])


def _angle_diff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


# ---------------------------------------------------------------- 1. cleaning

def clean(gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    c = CONFIG
    report = {"raw": len(gdf)}

    gdf = gdf.sort_values("location_time").drop_duplicates("location_time")
    report["after_duplicates"] = len(gdf)

    gdf = gdf[gdf["satellites_count"].fillna(0) >= c["min_satellites"]]
    report["after_satellites"] = len(gdf)

    gdf = gdf.assign(hdop=gdf["params_values"].map(_hdop))
    gdf = gdf[~(gdf["hdop"] > c["max_hdop"])]
    report["after_hdop"] = len(gdf)

    # drop impossible jumps: compare each point with the last kept point
    keep, last = [], None
    xs, ys = gdf.geometry.x.values, gdf.geometry.y.values
    ts = gdf["location_time"].values.astype("datetime64[s]").astype(np.int64)
    for i in range(len(gdf)):
        if last is None:
            keep.append(True)
            last = i
            continue
        dt = max(ts[i] - ts[last], 1)
        v = np.hypot(xs[i] - xs[last], ys[i] - ys[last]) / dt * 3.6
        ok = v <= c["max_jump_speed_kmh"]
        keep.append(ok)
        if ok:
            last = i
    gdf = gdf[np.array(keep, dtype=bool)].reset_index(drop=True)
    report["after_jumps"] = len(gdf)
    return gdf, report


# ---------------------------------------------------------------- 2. stops

def mark_stops(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """A point is 'standing' if ALL points in the window around it (stop_window points
    before and after) stay within stop_radius_m of the window's median position.
    This catches both speed = 0 and the GPS 'star' jitter around a parked machine,
    but not U-turns in a field (there the points spread far from the median)."""
    k, r = CONFIG["stop_window"], CONFIG["stop_radius_m"]
    x, y = gdf.geometry.x.values, gdf.geometry.y.values
    n = len(gdf)
    standing = np.zeros(n, dtype=bool)
    for i in range(n):
        a, b = max(0, i - k), min(n, i + k + 1)
        wx, wy = x[a:b], y[a:b]
        d = np.hypot(wx - np.median(wx), wy - np.median(wy))
        standing[i] = np.quantile(d, 0.8) < r   # 80%: one GPS spike does not break a stop
    gdf = gdf.copy()
    gdf["standing"] = standing
    return gdf


# ---------------------------------------------------------------- 3. runs and chunks

def split_runs(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """run_id: consecutive moving points with no big time/distance gap."""
    c = CONFIG
    gdf = gdf.copy()
    dt = gdf["location_time"].diff().dt.total_seconds().fillna(0).values
    dd = _step_dist(gdf.geometry.x.values, gdf.geometry.y.values)
    new_run = (dt > c["max_gap_s"]) | (dd > c["max_gap_m"]) | (gdf["standing"].values != np.roll(gdf["standing"].values, 1))
    new_run[0] = True
    gdf["run_id"] = np.cumsum(new_run)
    return gdf


def attach_geozones(gdf: gpd.GeoDataFrame, geozones: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Which geozone each point is in. The join is done in EPSG:4326 and in 2D: some geozones
    are stored in 3D with an empty (NaN) height, and reprojecting them to metres produced
    "Points of LinearRing do not form a closed linestring", which crashed the whole tractor-day."""
    gdf = gdf.copy()
    if geozones is None or geozones.empty:
        gdf["geozone_id"] = np.nan
        return gdf
    pts = gdf[["geometry"]].to_crs(4326)
    gz = geozones[["id", "geometry"]].copy()
    gz["geometry"] = shapely.force_2d(gz.geometry.values)
    try:
        j = gpd.sjoin(pts, gz, how="left", predicate="within")
    except Exception:
        # last resort: keep only geozones that survive a geometry check
        ok = []
        for g in gz.geometry:
            try:
                ok.append(g is not None and g.is_valid)
            except Exception:
                ok.append(False)
        j = gpd.sjoin(pts, gz[ok], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    gdf["geozone_id"] = j["id"].values
    return gdf


def attach_road_distance(gdf: gpd.GeoDataFrame, roads: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    if roads is None or roads.empty:
        gdf["road_dist"] = np.nan
        return gdf
    r = roads[["geometry"]].to_crs(gdf.crs)
    j = gpd.sjoin_nearest(gdf[["geometry"]], r, how="left", max_distance=500, distance_col="road_dist")
    j = j[~j.index.duplicated(keep="first")]
    gdf["road_dist"] = j["road_dist"].values  # NaN = more than 500 m from any road
    return gdf


def make_chunks(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Inside a moving run: new chunk when the geozone changes or every chunk_s seconds."""
    gdf = gdf.copy()
    chunk_ids = np.zeros(len(gdf), dtype=int)
    cid = 0
    for _, idx in gdf.groupby("run_id").groups.items():
        sub = gdf.loc[idx]
        start_t = sub["location_time"].iloc[0]
        prev_gz = sub["geozone_id"].iloc[0]
        cid += 1
        for i, (t, gz) in zip(idx, zip(sub["location_time"], sub["geozone_id"])):
            gz_changed = not (pd.isna(gz) and pd.isna(prev_gz)) and gz != prev_gz
            if gz_changed or (t - start_t).total_seconds() > CONFIG["chunk_s"]:
                cid += 1
                start_t = t
            prev_gz = gz
            chunk_ids[gdf.index.get_loc(i)] = cid
    gdf["chunk_id"] = chunk_ids
    return gdf


# ---------------------------------------------------------------- 4. features and rules

def chunk_features(sub: gpd.GeoDataFrame) -> dict:
    x, y = sub.geometry.x.values, sub.geometry.y.values
    steps = _step_dist(x, y)
    path = steps.sum()
    net = np.hypot(x[-1] - x[0], y[-1] - y[0])
    dur = (sub["location_time"].iloc[-1] - sub["location_time"].iloc[0]).total_seconds()

    # U-turns: heading two steps back vs two steps ahead differs by ~180 degrees
    b = _bearing(x, y)
    uturns = 0
    i = 2
    while i < len(b) - 2:
        if not np.isnan(b[i - 1]) and not np.isnan(b[i + 2]) and _angle_diff(b[i - 1], b[i + 2]) > CONFIG["uturn_angle"]:
            uturns += 1
            i += 3  # do not count the same turn twice
        else:
            i += 1

    # width = short side of the smallest rotated rectangle around the points.
    # Field work: several passes side by side -> wide. Driving there and back on one road -> narrow.
    width = 0.0
    if len(sub) >= 3:
        rect = MultiPoint(list(zip(x, y))).minimum_rotated_rectangle
        if rect.geom_type == "Polygon":
            c = list(rect.exterior.coords)
            sides = [np.hypot(c[i + 1][0] - c[i][0], c[i + 1][1] - c[i][1]) for i in range(2)]
            width = float(min(sides))

    gz = sub["geozone_id"].dropna()
    top_gz, gz_share = (gz.mode().iloc[0], (gz == gz.mode().iloc[0]).sum() / len(sub)) if len(gz) else (np.nan, 0.0)

    return {
        "n_points": len(sub),
        "length_m": path,
        "duration_s": dur,
        "speed_med": float(np.nanmedian(sub["speed"])) if sub["speed"].notna().any() else 0.0,
        "speed_std": float(np.nanstd(sub["speed"])) if sub["speed"].notna().any() else 0.0,
        "straightness": net / path if path > 0 else 0.0,
        "uturns": uturns,
        "width_m": width,
        "road_dist_med": float(np.nanmedian(sub["road_dist"])) if sub["road_dist"].notna().any() else 9999.0,
        "geozone_id": top_gz,
        "geozone_share": gz_share,
    }


def classify_chunk(f: dict) -> str:
    """Returns road / defined_field / undefined_field, or 'uncertain' for straight, slow chunks
    with no U-turns (could be one long pass in a field or slow driving on a dirt road).
    Uncertain chunks are resolved later from their neighbours."""
    c = CONFIG
    if f["geozone_share"] >= c["geozone_share"]:
        return "defined_field"
    # fast and straight is driving, whatever the U-turn counter says
    # (on sparse points a road bend or a GPS wobble can look like a U-turn)
    if f["speed_med"] >= c["road_speed_kmh"] and f["straightness"] >= c["road_straightness"]:
        return "road"
    field_pattern = f["speed_med"] < c["field_max_speed_kmh"] and (
        f["uturns"] >= c["field_uturns"]
        or (f["straightness"] < c["field_straightness"] and f["speed_med"] < c["field_speed_kmh"])
    )
    on_road = f["road_dist_med"] <= c["road_dist_m"]
    if field_pattern and f["width_m"] >= c["field_min_width_m"] and not on_road:
        return "undefined_field"
    if field_pattern:
        return "uncertain"   # back and forth along one line: usually a road, decided by neighbours
    if f["road_dist_med"] <= c["road_dist_m"] and f["straightness"] >= c["road_straightness"]:
        return "road"
    return "uncertain"


def _block_width(geoms) -> float:
    pts = [pt for g in geoms for pt in g.coords]
    if len(pts) < 3:
        return 0.0
    rect = MultiPoint(pts).minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return 0.0
    c = list(rect.exterior.coords)
    return float(min(np.hypot(c[i + 1][0] - c[i][0], c[i + 1][1] - c[i][1]) for i in range(2)))


def _block_straightness(geoms) -> float:
    """Net displacement / path length of a block of chunks. A trip (even on a curvy road)
    goes somewhere: high. Field passes go back and forth and end near the start: low."""
    pts = [pt for g in geoms for pt in g.coords]
    if len(pts) < 2:
        return 1.0
    xy = np.array(pts)
    path = float(np.hypot(*np.diff(xy, axis=0).T).sum())
    net = float(np.hypot(*(xy[-1] - xy[0])))
    return net / path if path > 0 else 1.0


def _inside_field_area(chunks, cls, runs, i, j) -> bool:
    """Do most points of uncertain block i..j lie inside the area of the neighbouring field work
    (the whole run of field chunks next to it, buffered by field_area_buffer_m)?"""
    c = CONFIG
    geoms = []
    for start, step in ((i - 1, -1), (j + 1, 1)):
        k = start
        while 0 <= k < len(cls) and runs[k] == runs[i] and cls[k] in ("undefined_field", "defined_field"):
            geoms.append(chunks.geometry.iloc[k])
            k += step
    if not geoms:
        return False
    pts = [pt for g in geoms for pt in g.coords]
    if len(pts) < 3:
        return False
    area = MultiPoint(pts).convex_hull.buffer(c["field_area_buffer_m"])
    block_pts = [pt for g in chunks.geometry.iloc[i:j + 1] for pt in g.coords]
    if not block_pts:
        return False
    inside = sum(area.contains(Point(p)) for p in block_pts)
    return inside / len(block_pts) >= c["field_area_share"]


def resolve_uncertain(chunks: gpd.GeoDataFrame) -> list[str]:
    """Decide blocks of consecutive 'uncertain' chunks (same run) together.

    Look at the nearest decided chunk on each side (not only the direct neighbour):
      - field on both sides                                  -> field
      - field on one side and the block is slow              -> field
      - long slow block whose passes cover an area           -> field (long straight passes,
        e.g. centre-pivot fields: 5-minute chunks of a 1.5 km pass have no U-turn in them)
      - otherwise                                            -> road
    """
    c = CONFIG
    cls = chunks["class"].tolist()
    runs = chunks["run_id"].tolist()
    out = list(cls)
    n = len(cls)
    blocks = []
    i = 0
    while i < n:
        if cls[i] != "uncertain":
            i += 1
            continue
        j = i
        while j + 1 < n and cls[j + 1] == "uncertain" and runs[j + 1] == runs[i]:
            j += 1
        left = cls[i - 1] if i > 0 and runs[i - 1] == runs[i] else None
        right = cls[j + 1] if j + 1 < n and runs[j + 1] == runs[i] else None
        block = chunks.iloc[i:j + 1]
        speed = float(block["speed_med"].median())
        dur = float(block["duration_s"].sum())
        slow = speed < c["field_speed_kmh"]
        is_field = lambda x: x in ("undefined_field", "defined_field")

        # a block that goes somewhere (even slowly, even on a curvy road) is a trip, not field work:
        # e.g. driving back from the field with a trailer at 8 km/h right after working
        folds_back = _block_straightness(block.geometry) < c["block_fold_straightness"]

        if is_field(left) and is_field(right):
            decision = "undefined_field"          # a straight pass between two field parts
        elif (is_field(left) or is_field(right)) and slow and (folds_back or _inside_field_area(chunks, cls, runs, i, j)):
            # next to field work: field if it goes back and forth, or if it stays inside the
            # area that the field work covers (e.g. the first long pass); a trip that leaves
            # the area is a road (e.g. driving home slowly with a trailer)
            decision = "undefined_field"
        elif slow and folds_back and dur >= c["uncertain_block_field_s"] \
                and _block_width(block.geometry) >= c["uncertain_block_width_m"]:
            decision = "undefined_field"
        else:
            decision = "road"
        for k in range(i, j + 1):
            out[k] = decision
        blocks.append((i, j, slow, decision))
        i = j + 1

    # second pass: blocks first made road but slow and next to field work are checked again
    # against the field area grown by the first pass (e.g. the first long pass of a field,
    # whose neighbours were themselves 'uncertain' before the first pass)
    is_f = lambda x: x in ("undefined_field", "defined_field")
    for i, j, slow, decision in blocks:
        if decision != "road" or not slow:
            continue
        left = out[i - 1] if i > 0 and runs[i - 1] == runs[i] else None
        right = out[j + 1] if j + 1 < n and runs[j + 1] == runs[i] else None
        if (is_f(left) or is_f(right)) and _inside_field_area(chunks, out, runs, i, j):
            for k in range(i, j + 1):
                out[k] = "undefined_field"
    return out


def _groups(chunks: gpd.GeoDataFrame) -> pd.Series:
    gz_key = [str(int(g)) if (c == "defined_field" and pd.notna(g)) else "-"
              for c, g in zip(chunks["class"], chunks["geozone_id"])]
    key = pd.Series([f"{c}|{g}|{r}" for c, g, r in zip(chunks["class"], gz_key, chunks["run_id"])],
                    index=chunks.index)
    return (key != key.shift()).cumsum()


def drop_short_fields(chunks: gpd.GeoDataFrame) -> list[str]:
    """A short 'undefined field' group with no field next to it (same run) is a manoeuvre
    in a yard, base or village, not field work -> road."""
    c = CONFIG
    cls = chunks["class"].tolist()
    groups = _groups(chunks)
    order = list(dict.fromkeys(groups))
    info = {}
    for g in order:
        part = chunks[groups == g]
        info[g] = (part["class"].iloc[0], part["run_id"].iloc[0],
                   float(part["length_m"].sum()), float(part["duration_s"].sum()), part.index)
    for k, g in enumerate(order):
        klass, run, length, dur, idx = info[g]
        if klass != "undefined_field":
            continue
        neigh = []
        for h in (k - 1, k + 1):
            if 0 <= h < len(order) and info[order[h]][1] == run:
                neigh.append(info[order[h]][0])
        short = length < c["short_field_m"] and dur < c["short_field_s"]
        # 1. short "field" with no field work next to it: yard / base / village manoeuvre
        lonely = short and not any(x in ("undefined_field", "defined_field") for x in neigh)
        # 2. "field" outside geozones between or beside work INSIDE a geozone: the tractor is
        #    driving along the field edge road from one part of the geozone to another
        transit = (length < c["transit_max_m"] and dur < c["short_field_s"]
                   and "defined_field" in neigh and "undefined_field" not in neigh)
        if lonely or transit:
            for i in idx:
                cls[chunks.index.get_loc(i)] = "road"
    return cls


# ---------------------------------------------------------------- 5. merge into output segments

def build_segments(gdf: gpd.GeoDataFrame, unit_id: int, unit_name: str) -> gpd.GeoDataFrame:
    plate, model = split_unit_name(unit_name)
    rows = []
    moving = gdf[~gdf["standing"]]
    for cid, sub in moving.groupby("chunk_id", sort=True):
        if len(sub) < CONFIG["min_chunk_points"]:
            continue
        f = chunk_features(sub)
        rows.append({
            "chunk_id": cid,
            "run_id": sub["run_id"].iloc[0],
            "class": classify_chunk(f),
            "start_time": sub["location_time"].iloc[0],
            "end_time": sub["location_time"].iloc[-1],
            "geometry": LineString(list(zip(sub.geometry.x, sub.geometry.y))),
            **f,
        })
    if not rows:
        return gpd.GeoDataFrame(columns=["class", "geometry"], geometry="geometry", crs=gdf.crs)

    chunks = gpd.GeoDataFrame(rows, geometry="geometry", crs=gdf.crs).sort_values("start_time").reset_index(drop=True)
    chunks["class"] = resolve_uncertain(chunks)
    chunks["class"] = drop_short_fields(chunks)

    # merge consecutive chunks of the same run with the same class (and same geozone)
    chunks["group"] = _groups(chunks)

    segs = []
    for _, g in chunks.groupby("group", sort=True):
        coords = []
        for line in g.geometry:
            coords.extend(line.coords)
        segs.append({
            "unit": unit_id,
            "plate": plate,
            "model": model,
            "machine_type": machine_type(model),
            "start_time": g["start_time"].iloc[0],
            "end_time": g["end_time"].iloc[-1],
            "geometry": LineString(coords),
            "class": g["class"].iloc[0],
            "geozone_id": g["geozone_id"].iloc[0] if g["class"].iloc[0] == "defined_field" else np.nan,
            "uturns": int(g["uturns"].sum()),
            "speed_med": round(float(g["speed_med"].median()), 1),
            "straightness": round(float(g["straightness"].median()), 2),
            "width_m": round(float(g["width_m"].max()), 1),
        })
    segs = gpd.GeoDataFrame(segs, geometry="geometry", crs=gdf.crs)
    segs["length_m"] = segs.geometry.length.round(1)
    segs["duration_s"] = (segs["end_time"] - segs["start_time"]).dt.total_seconds()
    return segs.to_crs(4326)


# ---------------------------------------------------------------- full run for one unit-day

def classify_sparse(gdf: gpd.GeoDataFrame, unit_id: int, unit_name: str) -> gpd.GeoDataFrame:
    """Sparse data: there is no track shape to analyse, so classify each step between two
    consecutive points from what the two points say (geozone, reported speed, distance to road),
    then merge consecutive steps of the same class. Approximate by design."""
    c = CONFIG
    plate, model = split_unit_name(unit_name)
    x, y = gdf.geometry.x.values, gdf.geometry.y.values
    t = gdf["location_time"].values
    gz = gdf["geozone_id"].values
    spd = gdf["speed"].fillna(0).values
    rd = gdf["road_dist"].values

    steps = []
    for i in range(len(gdf) - 1):
        dt = (t[i + 1] - t[i]) / np.timedelta64(1, "s")
        dist = float(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]))
        if dt <= 0 or dt > c["sparse_max_gap_s"] or dist < c["sparse_still_m"]:
            continue  # data gap, or the machine was standing
        if max(spd[i], spd[i + 1]) < 2 and dist < c["sparse_drift_m"]:
            continue  # standing at both points, the small shift is GPS drift
        same_gz = pd.notna(gz[i]) and gz[i] == gz[i + 1]
        any_gz = gz[i] if pd.notna(gz[i]) else gz[i + 1]
        fast = max(spd[i], spd[i + 1]) >= c["road_speed_kmh"]
        near_road = (pd.notna(rd[i]) and rd[i] <= c["road_dist_m"]) or (pd.notna(rd[i + 1]) and rd[i + 1] <= c["road_dist_m"])
        if same_gz:
            cls, g = "defined_field", gz[i]
        elif fast or near_road:
            cls, g = "road", np.nan
        elif pd.notna(any_gz):
            cls, g = "defined_field", any_gz
        elif min(spd[i], spd[i + 1]) >= c["sparse_work_speed_kmh"]:
            # outside geozones and off the road we only call it field work when the machine
            # was moving at working speed at BOTH sampled moments
            cls, g = "undefined_field", np.nan
        else:
            continue  # slow shuffle in a yard, base or factory, or GPS drift: not field work
        steps.append({"i": i, "class": cls, "geozone_id": g, "dt": dt})

    if not steps:
        return gpd.GeoDataFrame(columns=["class", "geometry"], geometry="geometry", crs=gdf.crs).to_crs(4326)

    segs, cur = [], None
    for st in steps:
        cont = (cur is not None and st["i"] == cur["last"] + 1 and st["class"] == cur["class"]
                and (st["class"] != "defined_field" or st["geozone_id"] == cur["geozone_id"]))
        if cont:
            cur["last"] = st["i"]
        else:
            if cur:
                segs.append(cur)
            cur = {"first": st["i"], "last": st["i"], "class": st["class"], "geozone_id": st["geozone_id"]}
    segs.append(cur)

    rows = []
    for sg in segs:
        a, b = sg["first"], sg["last"] + 1
        rows.append({
            "unit": unit_id, "plate": plate, "model": model, "machine_type": machine_type(model),
            "start_time": gdf["location_time"].iloc[a], "end_time": gdf["location_time"].iloc[b],
            "geometry": LineString(list(zip(x[a:b + 1], y[a:b + 1]))),
            "class": sg["class"], "geozone_id": sg["geozone_id"],
            "uturns": np.nan, "speed_med": float(np.median(spd[a:b + 1])),
            "straightness": np.nan, "width_m": np.nan,
        })
    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=gdf.crs)
    out["length_m"] = out.geometry.length.round(1)
    out["duration_s"] = (out["end_time"] - out["start_time"]).dt.total_seconds()
    # a parked machine with GPS drift can still make a few short "moves": drop tiny segments
    out = out[out["length_m"] >= c["sparse_min_segment_m"]].reset_index(drop=True)
    return out.to_crs(4326)


def run(points: pd.DataFrame, geozones, roads) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, dict]:
    unit_id = int(points["unit_id"].iloc[0])
    unit_name = points["unit_name"].iloc[0]
    n_raw = len(points)
    # missing or (0, 0) coordinates break geometry; drop them first
    points = points[points["lat"].notna() & points["lon"].notna()
                    & ~((points["lat"] == 0) & (points["lon"] == 0))]
    # keep only points inside a generous box around Azerbaijan; garbage coordinates far away
    # turn into inf after projection and break the geometry maths
    points = points[points["lat"].between(36, 45) & points["lon"].between(42, 53)]
    if len(points) == 0:
        empty = gpd.GeoDataFrame(columns=["class", "geometry"], geometry="geometry", crs=4326)
        return empty, gpd.GeoDataFrame(points, geometry=[], crs=4326), {"raw": n_raw, "mode": "empty"}
    gdf = to_metric(points)
    gdf, report = clean(gdf)
    report = {"raw": n_raw, "after_bad_coords": report.pop("raw"), **report}

    gaps = gdf["location_time"].diff().dt.total_seconds()
    sparse = len(gdf) < 2 or gaps.median() > CONFIG["sparse_median_gap_s"]
    report["mode"] = "sparse" if sparse else "dense"

    if sparse:
        gdf = attach_geozones(gdf, geozones)
        gdf = attach_road_distance(gdf, roads)
        gdf["standing"] = False
        segs = classify_sparse(gdf, unit_id, unit_name) if len(gdf) >= 2 else \
            gpd.GeoDataFrame(columns=["class", "geometry"], geometry="geometry", crs=4326)
    else:
        gdf = mark_stops(gdf)
        report["standing_points"] = int(gdf["standing"].sum())
        gdf = split_runs(gdf)
        gdf = attach_geozones(gdf, geozones)
        gdf = attach_road_distance(gdf, roads)
        gdf = make_chunks(gdf)
        segs = build_segments(gdf, unit_id, unit_name)

    if not segs.empty:
        segs["data_quality"] = report["mode"]
    return segs, gdf.to_crs(4326), report


def summary(segs: gpd.GeoDataFrame) -> pd.DataFrame:
    if segs.empty:
        return pd.DataFrame()
    s = segs.groupby("class").agg(km=("length_m", "sum"), hours=("duration_s", "sum"), segments=("class", "size"))
    s["km"] = (s["km"] / 1000).round(2)
    s["hours"] = (s["hours"] / 3600).round(2)
    return s