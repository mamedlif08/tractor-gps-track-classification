"""
Part 2, step 1: road graph from the road segments classified in Part 1.

    python build_graph.py                                  # all days in data/segments
    python build_graph.py --start YYYY-MM-DD --end YYYY-MM-DD

How it works
  1. Take every "road" segment with dense data (data_quality = dense).
  2. Lay a 50 m grid over the country. Every cell a tractor drove through is a candidate node;
     two cells passed one after the other are joined by an edge.
  3. Each pass over an edge is one observation ("traversal"): distance, time, tractor, model,
     hour, day. Time inside a road segment is spread along it at the segment's average speed
     (the segments keep start and end time, not the time of every point).
  4. Edges seen at least --min-count times are kept (one-off GPS noise drops out).
     Edge weights: mean travel time, distance, mean speed, number of passes, number of tractors.
  5. Field access: where a tractor left the road and started working in a geozone (or the other
     way round), the road cell is linked to that geozone. These are the entry / exit points.

Output (data/graph/)
  nodes.parquet           node id, lon, lat, degree
  edges.parquet           u, v, length_m, time_s, speed_kmh, passes, tractors, geometry
  field_access.parquet    geozone_id, node, passes        (where tractors enter / leave fields)
  traversals/<day>.parquet every single pass over an edge (training data for the travel-time model)
  graph_map.html          map of the network, coloured by speed
"""
import argparse
import glob
import os

import folium
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

SEG_DIR = "data/segments"
OUT_DIR = "data/graph"
METRIC_CRS = 32639             # UTM 39N, metres, covers Azerbaijan well enough
CELL = 50.0                    # grid cell size, m
STEP = 20.0                    # densify road lines every 20 m before snapping
KEY_MUL = 1_000_000            # cell key = ix * KEY_MUL + iy
MIN_SPEED, MAX_SPEED = 2, 60   # km/h, plausible tractor speed on a pass
ACCESS_GAP_S = 600             # road and field segments closer than this in time are "connected"
ACCESS_SNAP_M = 300            # an entry point must be this close to a graph node


def cell_key(x, y):
    return np.floor(x / CELL).astype(np.int64) * KEY_MUL + np.floor(y / CELL).astype(np.int64)


def key_center(keys):
    ix, iy = keys // KEY_MUL, keys % KEY_MUL
    return (ix + 0.5) * CELL, (iy + 0.5) * CELL


def load_days(start, end):
    files = sorted(glob.glob(os.path.join(SEG_DIR, "????-??-??.parquet")))
    out = []
    for f in files:
        day = os.path.basename(f)[:10]
        if (start and day < start) or (end and day > end):
            continue
        g = gpd.read_parquet(f)
        if len(g):
            out.append((day, g))
    return out


def traversals_for_day(day: str, segs: gpd.GeoDataFrame) -> pd.DataFrame:
    road = segs[(segs["class"] == "road") & (segs.get("data_quality", "dense") == "dense")
                & (segs["duration_s"] > 0) & (segs["length_m"] > 0)].copy()
    if road.empty:
        return pd.DataFrame()
    road["seg_speed"] = road["length_m"] / road["duration_s"] * 3.6
    road = road[road["seg_speed"].between(MIN_SPEED, MAX_SPEED)].reset_index(drop=True)
    if road.empty:
        return pd.DataFrame()

    lines = shapely.segmentize(road.geometry.to_crs(METRIC_CRS).values, STEP)
    xy, idx = shapely.get_coordinates(lines, return_index=True)
    pts = pd.DataFrame({"seg": idx, "x": xy[:, 0], "y": xy[:, 1]})
    first = pts["seg"].ne(pts["seg"].shift())
    step = np.hypot(pts["x"].diff(), pts["y"].diff()).where(~first, 0.0).fillna(0.0)
    pts["cum"] = step.groupby(pts["seg"]).cumsum()
    seg_len = pts.groupby("seg")["cum"].transform("max").replace(0, np.nan)
    start = road["start_time"].values.astype("datetime64[s]").astype(np.int64)
    dur = road["duration_s"].values
    pts["t"] = start[pts["seg"]] + pts["cum"] / seg_len * dur[pts["seg"]]
    pts["key"] = cell_key(pts["x"].values, pts["y"].values)

    # keep the first sample of each run of the same cell inside a segment
    new_cell = pts["key"].ne(pts["key"].shift()) | first
    cells = pts[new_cell].reset_index(drop=True)
    same_seg = cells["seg"].eq(cells["seg"].shift(-1))
    a, b = cells[same_seg], cells.shift(-1)[same_seg]

    u, v = a["key"].values, b["key"].values.astype(np.int64)
    ux, uy = key_center(u)
    vx, vy = key_center(v)
    dist = np.hypot(vx - ux, vy - uy)
    dt = b["t"].values - a["t"].values
    seg_i = a["seg"].values
    local = road["start_time"].dt.tz_convert("Asia/Baku")
    trav = pd.DataFrame({
        "u": np.minimum(u, v), "v": np.maximum(u, v),
        "dist_m": dist.astype(np.float32), "dt_s": dt.astype(np.float32),
        "unit": road["unit"].values[seg_i].astype(np.int64),
        "model": road["model"].values[seg_i],
        "machine_type": road["machine_type"].values[seg_i],
        "hour": local.dt.hour.values[seg_i].astype(np.int8),
        "day": day,
    })
    trav = trav[(trav["dt_s"] > 0) & (trav["dist_m"] > 0)]
    sp = trav["dist_m"] / trav["dt_s"] * 3.6
    return trav[sp.between(MIN_SPEED, MAX_SPEED)].reset_index(drop=True)


def field_access_for_day(segs: gpd.GeoDataFrame) -> pd.DataFrame:
    """Road cell where a tractor went from road into a geozone, or from a geozone onto the road."""
    s = segs[segs.get("data_quality", "dense") == "dense"].sort_values(["unit", "start_time"])
    rows = []
    for _, g in s.groupby("unit"):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            gap = (b["start_time"] - a["end_time"]).total_seconds()
            if gap > ACCESS_GAP_S:
                continue
            if a["class"] == "road" and b["class"] == "defined_field" and pd.notna(b["geozone_id"]):
                rows.append((int(b["geozone_id"]), a.geometry.coords[-1]))
            elif a["class"] == "defined_field" and b["class"] == "road" and pd.notna(a["geozone_id"]):
                rows.append((int(a["geozone_id"]), b.geometry.coords[0]))
    if not rows:
        return pd.DataFrame(columns=["geozone_id", "lon", "lat"])
    return pd.DataFrame({"geozone_id": [r[0] for r in rows],
                         "lon": [r[1][0] for r in rows], "lat": [r[1][1] for r in rows]})


def draw_map(edges: gpd.GeoDataFrame, path: str, max_edges: int = 40000):
    e = edges.sort_values("passes", ascending=False).head(max_edges)
    c = e.geometry.union_all().centroid
    m = folium.Map(location=[c.y, c.x], zoom_start=9, tiles=None)
    folium.TileLayer("OpenStreetMap", name="OSM").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Satellite", show=False,
    ).add_to(m)

    def color(sp):
        return "#C62828" if sp < 10 else "#EF6C00" if sp < 20 else "#2E7D32"

    folium.GeoJson(
        e[["speed_kmh", "passes", "tractors", "geometry"]].assign(speed_kmh=e["speed_kmh"].round(1)),
        name="Road graph",
        style_function=lambda f: {"color": color(f["properties"]["speed_kmh"]),
                                  "weight": 2 + min(f["properties"]["passes"], 50) / 10, "opacity": 0.8},
        tooltip=folium.GeoJsonTooltip(fields=["speed_kmh", "passes", "tractors"],
                                      aliases=["Speed, km/h", "Passes", "Tractors"]),
    ).add_to(m)
    legend = """<div style="position:fixed;bottom:20px;left:20px;z-index:9999;background:white;padding:10px 14px;
      border-radius:6px;box-shadow:0 1px 6px rgba(0,0,0,.3);font:13px sans-serif">
      <b>Road graph</b><br>
      <span style="color:#C62828">&#9644;</span> under 10 km/h<br>
      <span style="color:#EF6C00">&#9644;</span> 10&#8211;20 km/h<br>
      <span style="color:#2E7D32">&#9644;</span> over 20 km/h<br>thicker = more passes</div>"""
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl().add_to(m)
    m.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--min-count", type=int, default=2, help="keep edges passed at least this many times")
    args = ap.parse_args()

    os.makedirs(os.path.join(OUT_DIR, "traversals"), exist_ok=True)
    days = load_days(args.start, args.end)
    if not days:
        print("No segment files found in", SEG_DIR)
        return

    access_parts = []
    for day, segs in days:
        trav = traversals_for_day(day, segs)
        if not trav.empty:
            trav.to_parquet(os.path.join(OUT_DIR, "traversals", f"{day}.parquet"))
        access_parts.append(field_access_for_day(segs))
        print(f"{day}: {len(trav)} edge passes")

    files = [os.path.join(OUT_DIR, "traversals", f"{d}.parquet") for d, _ in days
             if os.path.exists(os.path.join(OUT_DIR, "traversals", f"{d}.parquet"))]
    trav = pd.concat([pd.read_parquet(f, columns=["u", "v", "dist_m", "dt_s", "unit"]) for f in files],
                     ignore_index=True)

    agg = trav.groupby(["u", "v"]).agg(passes=("dt_s", "size"), sum_dt=("dt_s", "sum"),
                                       dist=("dist_m", "first"), tractors=("unit", "nunique")).reset_index()
    agg = agg[agg["passes"] >= args.min_count].copy()
    agg["time_s"] = (agg["sum_dt"] / agg["passes"]).round(1)
    agg["length_m"] = agg["dist"].round(1)
    agg["speed_kmh"] = (agg["length_m"] / agg["time_s"] * 3.6).round(1)

    # nodes and geometry back in lon/lat
    to_ll = Transformer.from_crs(METRIC_CRS, 4326, always_xy=True)
    node_ids = np.unique(np.concatenate([agg["u"].values, agg["v"].values]))
    nx_, ny_ = key_center(node_ids)
    nlon, nlat = to_ll.transform(nx_, ny_)
    nodes = pd.DataFrame({"node": node_ids, "lon": nlon, "lat": nlat})
    pos = dict(zip(nodes["node"], zip(nodes["lon"], nodes["lat"])))
    geoms = shapely.linestrings([[pos[a], pos[b]] for a, b in zip(agg["u"], agg["v"])])
    edges = gpd.GeoDataFrame(agg[["u", "v", "length_m", "time_s", "speed_kmh", "passes", "tractors"]],
                             geometry=geoms, crs=4326)

    G = nx.Graph()
    G.add_weighted_edges_from(zip(edges["u"], edges["v"], edges["time_s"]), weight="time_s")
    deg = dict(G.degree())
    nodes["degree"] = nodes["node"].map(deg).astype(int)
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    comp_of = {n: k for k, c in enumerate(comps) for n in c}
    nodes["component"] = nodes["node"].map(comp_of).astype(int)

    # field access: snap entry / exit points to the nearest graph node
    acc = pd.concat(access_parts, ignore_index=True)
    field_access = pd.DataFrame(columns=["geozone_id", "node", "passes"])
    if len(acc):
        to_m = Transformer.from_crs(4326, METRIC_CRS, always_xy=True)
        ax, ay = to_m.transform(acc["lon"].values, acc["lat"].values)
        tree = cKDTree(np.column_stack([nx_, ny_]))
        d, i = tree.query(np.column_stack([ax, ay]))
        acc["node"] = node_ids[i]
        acc = acc[d <= ACCESS_SNAP_M]
        field_access = acc.groupby(["geozone_id", "node"]).size().reset_index(name="passes")

    nodes.to_parquet(os.path.join(OUT_DIR, "nodes.parquet"))
    edges.to_parquet(os.path.join(OUT_DIR, "edges.parquet"))
    field_access.to_parquet(os.path.join(OUT_DIR, "field_access.parquet"))
    draw_map(edges, os.path.join(OUT_DIR, "graph_map.html"))

    print("\n=== Road graph ===")
    print(f"Days used:            {len(days)} ({days[0][0]} .. {days[-1][0]})")
    print(f"Edge passes (all):    {len(trav):,}")
    print(f"Nodes:                {len(nodes):,}")
    print(f"Edges (passes >= {args.min_count}): {len(edges):,}")
    print(f"Network length:       {edges['length_m'].sum() / 1000:,.0f} km")
    print(f"Intersections (deg>=3): {(nodes['degree'] >= 3).sum():,}")
    print(f"Connected parts:      {len(comps)} (largest has {len(comps[0]):,} nodes)" if comps else "")
    print(f"Median edge speed:    {edges['speed_kmh'].median():.1f} km/h")
    print(f"Fields with known entry points: {field_access['geozone_id'].nunique() if len(field_access) else 0}")
    print(f"\nSaved to {OUT_DIR}/  (open graph_map.html in a browser)")


if __name__ == "__main__":
    main()