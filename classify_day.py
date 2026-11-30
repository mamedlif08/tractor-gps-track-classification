"""
Classify one tractor over one day or a period of days and draw it.

Usage:
    python classify_day.py <unit_id> YYYY-MM-DD                 # one day
    python classify_day.py <unit_id> YYYY-MM-DD YYYY-MM-DD      # a period (both days included)

Each day is classified on its own (dense or sparse mode is chosen per day),
then all days are drawn on one map. Every day is a separate layer, so you can switch days on and off.
"""
import os
import sys
from datetime import date, timedelta

import folium
import geopandas as gpd
import pandas as pd

import track_pipeline as tp
from geo_cache import get_geozones, get_roads, clip

OUT_DIR = "data/classified"
PAD = 0.05
COLORS = {"road": "#000000", "defined_field": "#2e7d32", "undefined_field": "#d32f2f"}
LABELS = {"road": "Road", "defined_field": "Defined field", "undefined_field": "Undefined field"}
TOOLTIP = ["day", "class", "geozone_id", "start", "end", "km", "min", "speed_med", "uturns", "straightness", "width_m"]


def build_map(segs, points, geozones, summ, path, title):
    m = folium.Map(location=[points["lat"].mean(), points["lon"].mean()], zoom_start=14, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Satellite",
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OSM").add_to(m)

    if geozones is not None and not geozones.empty:
        folium.GeoJson(
            geozones[["id", "area_ha", "geometry"]],
            name="Geozones",
            style_function=lambda _: {"color": "#66bb6a", "weight": 1.5, "fillColor": "#66bb6a", "fillOpacity": 0.15},
            tooltip=folium.GeoJsonTooltip(fields=["id", "area_ha"]),
        ).add_to(m)

    if "standing" in points.columns:
        standing = points[points["standing"]]
        st = folium.FeatureGroup(name="Standing / parked points", show=False)
        for r in standing.itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=2, color="#9e9e9e", fill=True).add_to(st)
        st.add_to(m)

    if not segs.empty:
        seg = segs.copy()
        seg["start"] = seg["start_time"].dt.strftime("%H:%M")
        seg["end"] = seg["end_time"].dt.strftime("%H:%M")
        seg["km"] = (seg["length_m"] / 1000).round(2)
        seg["min"] = (seg["duration_s"] / 60).round(1)
        seg["geozone_id"] = seg["geozone_id"].astype("Int64").astype(str).replace("<NA>", "")
        for col in ["speed_med", "uturns", "straightness", "width_m"]:
            if col not in seg.columns:
                seg[col] = None
        # one layer per day, each with a white halo so black roads stay visible on satellite imagery
        for day, part in seg.groupby("day", sort=True):
            label = day + (" (sparse data)" if "data_quality" in part and (part["data_quality"] == "sparse").any() else "")
            fg = folium.FeatureGroup(name=label)
            folium.GeoJson(part[["geometry"]],
                           style_function=lambda _: {"color": "#ffffff", "weight": 8, "opacity": 0.8}).add_to(fg)
            folium.GeoJson(
                part[TOOLTIP + ["geometry"]],
                style_function=lambda f: {"color": COLORS[f["properties"]["class"]], "weight": 4, "opacity": 0.9},
                tooltip=folium.GeoJsonTooltip(fields=TOOLTIP),
            ).add_to(fg)
            fg.add_to(m)

    rows = ""
    for cls in ["road", "defined_field", "undefined_field"]:
        km = summ.loc[cls, "km"] if cls in summ.index else 0
        h = summ.loc[cls, "hours"] if cls in summ.index else 0
        rows += (f'<tr><td><span style="display:inline-block;width:14px;height:4px;background:{COLORS[cls]};'
                 f'margin-right:6px;vertical-align:middle"></span>{LABELS[cls]}</td>'
                 f'<td style="text-align:right;padding-left:12px">{km} km</td>'
                 f'<td style="text-align:right;padding-left:12px">{h} h</td></tr>')
    box = f"""
    <div style="position:fixed;bottom:20px;left:20px;z-index:9999;background:white;padding:10px 14px;
                border-radius:6px;box-shadow:0 1px 6px rgba(0,0,0,.3);font:13px sans-serif">
      <b>{title}</b><table style="margin-top:6px">{rows}</table>
    </div>"""
    m.get_root().html.add_child(folium.Element(box))
    folium.LayerControl(collapsed=False).add_to(m)
    if not segs.empty:
        minx, miny, maxx, maxy = segs.total_bounds
        m.fit_bounds([[miny, minx], [maxy, maxx]])
    m.save(path)


def classify_period(unit_id: int, days: list[str]):
    geozones_all, roads_all = get_geozones(), get_roads()
    all_segs, all_pts, unit_name = [], [], None
    for day in days:
        points = tp.load_points(unit_id, day)
        if points.empty:
            print(f"{day}: no points")
            continue
        unit_name = points["unit_name"].iloc[0]
        lat_min, lat_max = points["lat"].min() - PAD, points["lat"].max() + PAD
        lon_min, lon_max = points["lon"].min() - PAD, points["lon"].max() + PAD
        segs, pts, report = tp.run(points,
                                   clip(geozones_all, lat_min, lat_max, lon_min, lon_max),
                                   clip(roads_all, lat_min, lat_max, lon_min, lon_max))
        counts = segs["class"].value_counts().to_dict() if not segs.empty else {}
        print(f"{day}: {report['raw']} points, mode {report['mode']}, segments {counts}")
        if not segs.empty:
            segs["day"] = day
            all_segs.append(segs)
        all_pts.append(pts)
    segs = gpd.GeoDataFrame(pd.concat(all_segs, ignore_index=True), crs=4326) if all_segs else \
        gpd.GeoDataFrame(columns=["class", "day", "geometry"], geometry="geometry", crs=4326)
    pts = pd.concat(all_pts, ignore_index=True) if all_pts else pd.DataFrame()
    return segs, pts, unit_name, geozones_all


def per_day_table(segs: gpd.GeoDataFrame) -> pd.DataFrame:
    t = segs.pivot_table(index="day", columns="class", values="length_m", aggfunc="sum", fill_value=0) / 1000
    h = segs.pivot_table(index="day", columns="class", values="duration_s", aggfunc="sum", fill_value=0) / 3600
    t.columns = [f"{c}_km" for c in t.columns]
    h.columns = [f"{c}_h" for c in h.columns]
    return pd.concat([t, h], axis=1).round(2)


def main():
    if len(sys.argv) not in (3, 4):
        print("Usage: python classify_day.py <unit_id> <YYYY-MM-DD> [<YYYY-MM-DD end>]")
        sys.exit(1)
    unit_id = int(sys.argv[1])
    start = date.fromisoformat(sys.argv[2])
    end = date.fromisoformat(sys.argv[3]) if len(sys.argv) == 4 else start
    days = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]

    segs, pts, unit_name, geozones_all = classify_period(unit_id, days)
    if pts.empty:
        print("No points for this tractor in this period")
        return

    summ = tp.summary(segs)
    print("\n=== Summary for the period ===")
    print(summ.to_string() if not summ.empty else "no moving segments")
    if len(days) > 1 and not segs.empty:
        print("\n=== By day ===")
        print(per_day_table(segs).to_string())

    lat_min, lat_max = pts["lat"].min() - PAD, pts["lat"].max() + PAD
    lon_min, lon_max = pts["lon"].min() - PAD, pts["lon"].max() + PAD
    geozones = clip(geozones_all, lat_min, lat_max, lon_min, lon_max)

    os.makedirs(OUT_DIR, exist_ok=True)
    period = days[0] if len(days) == 1 else f"{days[0]}_{days[-1]}"
    base = os.path.join(OUT_DIR, f"{unit_id}_{period}")
    if not segs.empty:
        out = segs.copy()
        out["start_time"] = out["start_time"].astype(str)
        out["end_time"] = out["end_time"].astype(str)
        out.to_file(base + ".geojson", driver="GeoJSON")
    title = f"{unit_name} | {days[0]}" + ("" if len(days) == 1 else f" – {days[-1]}")
    build_map(segs, pts, geozones, summ, base + ".html", title)
    print("\nSaved:", base + ".html")


if __name__ == "__main__":
    main()