"""
Hand-labelling app for classified segments.

Run after batch_run.py:
    streamlit run label_app.py

Shows one segment at a time on satellite imagery (blue line) with the tractor's track
around it (grey points) and geozones (green). The predicted class is hidden on purpose,
so it does not influence your answer. Labels are saved to data/batch/labels.csv after every click.
"""
import os
from datetime import datetime

import folium
import numpy as np
import geopandas as gpd
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

BATCH = "data/batch"
LABELS_PATH = os.path.join(BATCH, "labels.csv")
CONTEXT_MIN = 15  # minutes of track shown before and after the segment

LABELS = [
    ("road", "Road"),
    ("defined_field", "Field inside geozone"),
    ("undefined_field", "Field outside geozones"),
    ("unsure", "Not sure / skip"),
]


@st.cache_data
def load_data():
    segs = gpd.read_file(os.path.join(BATCH, "segments.geojson"))
    segs["start_time"] = pd.to_datetime(segs["start_time"], utc=True)
    segs["end_time"] = pd.to_datetime(segs["end_time"], utc=True)
    pts = pd.read_csv(os.path.join(BATCH, "points.csv"))
    pts["location_time"] = pd.to_datetime(pts["location_time"], utc=True)
    gz_path = os.path.join(BATCH, "geozones.geojson")
    gz = gpd.read_file(gz_path) if os.path.exists(gz_path) else None
    sample = pd.read_csv(os.path.join(BATCH, "label_sample.csv"))["segment_id"].tolist()
    return segs.set_index("segment_id"), pts, gz, sample


def load_labels() -> pd.DataFrame:
    if os.path.exists(LABELS_PATH):
        return pd.read_csv(LABELS_PATH)
    return pd.DataFrame(columns=["segment_id", "label", "labelled_at"])


def save_label(segment_id: str, label: str):
    labels = load_labels()
    labels = labels[labels["segment_id"] != segment_id]
    row = pd.DataFrame([{"segment_id": segment_id, "label": label,
                         "labelled_at": datetime.now().isoformat(timespec="seconds")}])
    pd.concat([labels, row], ignore_index=True).to_csv(LABELS_PATH, index=False)


def build_map(seg, context, gz):
    xs = [x for x, y in seg.geometry.coords if np.isfinite(x) and np.isfinite(y)]
    ys = [y for x, y in seg.geometry.coords if np.isfinite(x) and np.isfinite(y)]
    minx, miny, maxx, maxy = min(xs), min(ys), max(xs), max(ys)
    m = folium.Map(tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Satellite",
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OSM", show=False).add_to(m)

    if gz is not None:
        # only geozones close to the segment line: a long road trip crosses a whole region,
        # and drawing thousands of polygons froze the page
        near = gz.cx[minx - 0.02:maxx + 0.02, miny - 0.02:maxy + 0.02]
        if len(near) > 50:
            near = near[near.intersects(seg.geometry.buffer(0.005))]   # ~500 m around the line
        near = near.head(800)
        if not near.empty:
            folium.GeoJson(
                near[["id", "geometry"]], name="Geozones",
                style_function=lambda _: {"color": "#66bb6a", "weight": 2, "fillOpacity": 0.1},
            ).add_to(m)

    ctx = context.dropna(subset=["lat", "lon"])
    if len(ctx) > 400:  # keep the page light: show every n-th point
        ctx = ctx.iloc[::len(ctx) // 400 + 1]
    for r in ctx.itertuples():
        folium.CircleMarker([r.lat, r.lon], radius=2, color="#bdbdbd", fill=True, fill_opacity=0.8,
                            tooltip=f"{r.location_time:%H:%M:%S} | {r.speed} km/h").add_to(m)

    coords = [(lat, lon) for lon, lat in seg.geometry.coords if np.isfinite(lat) and np.isfinite(lon)]
    if len(coords) > 2000:
        coords = coords[::len(coords) // 2000 + 1] + [coords[-1]]
    folium.PolyLine(coords, color="#ffffff", weight=8, opacity=0.8).add_to(m)
    folium.PolyLine(coords, color="#1e88e5", weight=4).add_to(m)
    folium.CircleMarker(coords[0], radius=6, color="#1e88e5", fill=True, tooltip="start").add_to(m)

    m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(30, 30))
    folium.LayerControl().add_to(m)
    return m


def main():
    st.set_page_config(page_title="Segment labelling", layout="wide")
    segs, pts, gz, sample = load_data()
    labels = load_labels()
    done = set(labels["segment_id"])

    todo = [s for s in sample if s not in done]
    st.sidebar.header("Progress")
    st.sidebar.progress(len(done & set(sample)) / max(len(sample), 1))
    st.sidebar.write(f"{len(done & set(sample))} of {len(sample)} labelled")
    if len(labels):
        st.sidebar.write(labels["label"].value_counts())
        last = labels.iloc[-1]
        st.sidebar.caption(f"Last: {last['segment_id']} -> {last['label']}")
        if st.sidebar.button("Undo last label", width="stretch"):
            labels.iloc[:-1].to_csv(LABELS_PATH, index=False)
            st.session_state.current = last["segment_id"]   # show that segment again
            st.rerun()

    if "current" not in st.session_state or st.session_state.current in done \
            or st.session_state.current not in sample:
        st.session_state.current = todo[0] if todo else None

    sid = st.session_state.current
    if sid is None:
        st.success("All segments are labelled. Run: python evaluate.py")
        return

    seg = segs.loc[sid]
    unit_id = int(sid.split("_")[0])
    t0 = seg["start_time"] - pd.Timedelta(minutes=CONTEXT_MIN)
    t1 = seg["end_time"] + pd.Timedelta(minutes=CONTEXT_MIN)
    context = pts[(pts["unit_id"] == unit_id) & (pts["location_time"] >= t0) & (pts["location_time"] <= t1)]

    day = str(seg["day"])[:10]
    t0s = seg["start_time"].tz_convert("Asia/Baku").strftime("%H:%M")
    t1s = seg["end_time"].tz_convert("Asia/Baku").strftime("%H:%M")
    st.subheader(f"{seg['plate']} {seg['model']} | {day} | {t0s}–{t1s}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Length", f"{seg['length_m'] / 1000:.2f} km")
    c2.metric("Duration", f"{seg['duration_s'] / 60:.0f} min")
    c3.metric("Avg speed", f"{seg['length_m'] / max(seg['duration_s'], 1) * 3.6:.1f} km/h")

    st.caption("Blue line = segment to label (big dot = start). Grey points = the same tractor "
               f"{CONTEXT_MIN} min before and after. Green = geozones. What was the tractor doing on the blue line?")

    st_folium(build_map(seg, context, gz), height=560, use_container_width=True, key=f"map_{sid}")

    cols = st.columns(len(LABELS))
    for col, (value, text) in zip(cols, LABELS):
        if col.button(text, key=f"{value}_{sid}", width="stretch"):
            save_label(sid, value)
            remaining = [s for s in todo if s != sid]
            st.session_state.current = remaining[0] if remaining else None
            st.rerun()


if __name__ == "__main__":
    main()