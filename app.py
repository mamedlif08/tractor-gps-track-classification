"""
Part 1b + Part 2 UI.

    streamlit run app.py

Page "Tracks" (Part 1b): one tractor, one day, track coloured by class.
Page "Routes" (Part 2): recommended route between two fields (or the best order to visit several),
next to the trips tractors really drove; plus the comparison with real trips.

Filters: date and tractor plate.
Map: road = black, defined field = green, undefined field = red, geozones as an overlay.
Summary: km and hours on road, in defined fields and in undefined fields.

If full_run.py already processed the day, results are read from data/segments/.
Otherwise the day is classified on the fly (slower, but works for any date).
"""
import os
from datetime import date

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import track_pipeline as tp
from find_active import active_units
from geo_cache import get_geozones, get_roads, clip

SEG_DIR = "data/segments"
PAD = 0.05
COLORS = {"road": "#000000", "defined_field": "#2e7d32", "undefined_field": "#d32f2f"}
LABELS = {"road": "Road", "defined_field": "Defined field", "undefined_field": "Undefined field"}


# ---------------------------------------------------------------- data access (cached)

@st.cache_resource
def cached_geozones():
    return get_geozones()


@st.cache_resource
def cached_roads():
    return get_roads()


def stored_day_path(day: str) -> str:
    return os.path.join(SEG_DIR, f"{day}.parquet")


@st.cache_data(show_spinner="Loading the day...")
def stored_day(day: str) -> gpd.GeoDataFrame | None:
    path = stored_day_path(day)
    if not os.path.exists(path):
        return None
    g = gpd.read_parquet(path)
    return g if len(g) else None


@st.cache_data(show_spinner="Finding tractors that worked this day (about a minute)...")
def live_units(day: str) -> pd.DataFrame:
    u = active_units(day)
    u = u[u["type"].isin(["tractor", "harvester"]) & (u["cells"] >= 5)].copy()
    u["plate"] = u["unit_name"].map(lambda s: s.split()[0] if s else "")
    return u[["unit_id", "plate", "model", "type", "cells"]]


@st.cache_data(show_spinner="Classifying the track...")
def live_classify(unit_id: int, day: str):
    points = tp.load_points(unit_id, day)
    if points.empty:
        return None
    lat_min, lat_max = points["lat"].min() - PAD, points["lat"].max() + PAD
    lon_min, lon_max = points["lon"].min() - PAD, points["lon"].max() + PAD
    segs, _, _ = tp.run(points,
                        clip(cached_geozones(), lat_min, lat_max, lon_min, lon_max),
                        clip(cached_roads(), lat_min, lat_max, lon_min, lon_max))
    return segs if not segs.empty else None


# ---------------------------------------------------------------- map and summary

def build_map(segs: gpd.GeoDataFrame):
    minx, miny, maxx, maxy = segs.total_bounds
    m = folium.Map(tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Satellite",
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OSM", show=False).add_to(m)

    gz = clip(cached_geozones(), miny - 0.02, maxy + 0.02, minx - 0.02, maxx + 0.02)
    if gz is not None and not gz.empty:
        folium.GeoJson(
            gz[["id", "area_ha", "geometry"]], name="Geozones",
            style_function=lambda _: {"color": "#66bb6a", "weight": 1.5, "fillColor": "#66bb6a", "fillOpacity": 0.15},
            tooltip=folium.GeoJsonTooltip(fields=["id", "area_ha"], aliases=["Geozone", "Area, ha"]),
        ).add_to(m)

    s = segs.copy()
    s["start"] = s["start_time"].dt.tz_convert("Asia/Baku").dt.strftime("%H:%M")
    s["end"] = s["end_time"].dt.tz_convert("Asia/Baku").dt.strftime("%H:%M")
    s["km"] = (s["length_m"] / 1000).round(2)
    s["min"] = (s["duration_s"] / 60).round(0)
    s["geozone"] = s["geozone_id"].astype("Int64").astype(str).replace("<NA>", "")
    s = s[["class", "geozone", "start", "end", "km", "min", "geometry"]]

    folium.GeoJson(s[["geometry"]], control=False,
                   style_function=lambda _: {"color": "#ffffff", "weight": 8, "opacity": 0.8}).add_to(m)
    folium.GeoJson(
        s, name="Track",
        style_function=lambda f: {"color": COLORS[f["properties"]["class"]], "weight": 4, "opacity": 0.95},
        tooltip=folium.GeoJsonTooltip(fields=["class", "geozone", "start", "end", "km", "min"],
                                      aliases=["Class", "Geozone", "Start", "End", "Km", "Min"]),
    ).add_to(m)
    m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(20, 20))
    folium.LayerControl().add_to(m)
    return m


def show_summary(segs: gpd.GeoDataFrame):
    cols = st.columns(3)
    for col, cls in zip(cols, ["road", "defined_field", "undefined_field"]):
        part = segs[segs["class"] == cls]
        km = part["length_m"].sum() / 1000
        hours = part["duration_s"].sum() / 3600
        col.markdown(
            f'<div style="border-left:5px solid {COLORS[cls]};padding:4px 12px">'
            f'<div style="font-size:14px;color:#666">{LABELS[cls]}</div>'
            f'<div style="font-size:24px;font-weight:600">{km:.1f} km</div>'
            f'<div style="font-size:15px">{int(hours)} h {int(round((hours % 1) * 60))} min</div></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------- page

def available_days() -> list:
    if not os.path.isdir(SEG_DIR):
        return []
    return sorted(date.fromisoformat(f[:10]) for f in os.listdir(SEG_DIR)
                  if f.endswith(".parquet") and f[:4].isdigit())


def main():
    st.title("Tractor track classification")

    with st.sidebar:
        st.header("Filters")
        days = available_days()
        if not days:
            st.warning("No classified days yet: run full_run.py first.")
            st.stop()
        day = st.date_input("Date", value=days[-1], min_value=days[0], max_value=days[-1]).isoformat()

        stored = stored_day(day)
        if stored is not None:
            # field hours per tractor, so tractors that worked in fields come first in the list
            tmp = stored.assign(field_s=stored["duration_s"].where(stored["class"] != "road", 0))
            units = (tmp.groupby(["unit", "plate", "model"])["field_s"].sum()
                     .reset_index().rename(columns={"unit": "unit_id"}))
            units["field_h"] = (units["field_s"] / 3600).round(1)
            st.caption("Source: full run results. Tractors with the most field work are at the top.")
        else:
            units = live_units(day)
            st.caption("Source: classified on the fly (run full_run.py to make this faster)")

        if units.empty:
            st.warning("No working tractors on this day")
            return

        if "field_h" in units.columns:
            units = units.sort_values(["field_h", "plate"], ascending=[False, True])
            options = {f"{r.plate}  {r.model}  |  field {r.field_h} h": int(r.unit_id) for r in units.itertuples()}
        else:
            units = units.sort_values("cells", ascending=False)
            options = {f"{r.plate}  {r.model}": int(r.unit_id) for r in units.itertuples()}
        choice = st.selectbox("Tractor plate", list(options.keys()))
        unit_id = options[choice]

    segs = stored[stored["unit"] == unit_id] if stored is not None else live_classify(unit_id, day)
    if segs is None or segs.empty:
        st.info("No moving segments for this tractor on this day")
        return

    st.subheader(f"{choice.split('  |')[0]} | {day}")
    if "data_quality" in segs.columns and (segs["data_quality"] == "sparse").any():
        st.warning("Sparse GPS data on this day (about one point every 30-60 minutes). "
                   "The track is drawn point to point and the classes are approximate.")
    show_summary(segs)
    st_folium(build_map(segs), height=620, use_container_width=True, returned_objects=[], key=f"{unit_id}_{day}")

    with st.expander("Segments table"):
        t = segs.drop(columns="geometry").copy()
        t["start_time"] = t["start_time"].dt.tz_convert("Asia/Baku").dt.strftime("%H:%M")
        t["end_time"] = t["end_time"].dt.tz_convert("Asia/Baku").dt.strftime("%H:%M")
        cols = [c for c in ["start_time", "end_time", "class", "geozone_id", "length_m", "duration_s",
                            "speed_med", "uturns", "width_m"] if c in t.columns]
        st.dataframe(t[cols], width="stretch", hide_index=True)


# ---------------------------------------------------------------- Part 2: routes

GRAPH_DIR = "data/graph"
EVAL_CSV = "data/routes/route_evaluation.csv"
EVAL_MD = "data/routes/route_evaluation.md"


@st.cache_resource(show_spinner="Loading the road graph (once)...")
def cached_router():
    from routing import Router
    return Router()


@st.cache_data
def cached_trips() -> pd.DataFrame:
    from evaluate_routes import load_trips
    return load_trips()


@st.cache_data
def cached_evaluation() -> pd.DataFrame | None:
    return pd.read_csv(EVAL_CSV) if os.path.exists(EVAL_CSV) else None


def common_model(machine_type: str) -> str:
    t = cached_trips()
    t = t[t["machine_type"] == machine_type] if len(t) else t
    return t["model"].mode().iloc[0] if len(t) else "MTZ 80x"


def route_card(col, title, km, minutes, color, note=""):
    big = f"{km:.1f} km" if km is not None else f"{minutes:.0f} min"
    small = f"{minutes:.0f} min{note}" if km is not None else note
    col.markdown(
        f'<div style="border-left:5px solid {color};padding:4px 12px">'
        f'<div style="font-size:14px;color:#666">{title}</div>'
        f'<div style="font-size:24px;font-weight:600">{big}</div>'
        f'<div style="font-size:15px">{small}</div></div>',
        unsafe_allow_html=True,
    )


def routes_page():
    from routing import make_map
    st.title("Routes between fields")
    if not os.path.exists(os.path.join(GRAPH_DIR, "edges.parquet")):
        st.warning("No road graph yet: run build_graph.py and travel_model.py first")
        return

    ev = cached_evaluation()
    with st.sidebar:
        st.header("Route")
        mode = st.radio("What to plan", ["Two fields", "Visit several fields"], horizontal=True)
        if mode == "Two fields":
            pick = None
            if ev is not None:
                top = ev[ev["kind"] == "direct"] if "kind" in ev.columns else ev
                top = top.sort_values("saved_km", ascending=False).drop_duplicates(["from_gz", "to_gz"]).head(30)
                examples = ["(type the ids below)"] + [
                    f"{int(r.from_gz)} -> {int(r.to_gz)}  |  real {r.actual_km:.1f} km, best {r.route_km:.1f} km"
                    for r in top.itertuples()]
                pick = st.selectbox("Examples with the biggest savings", examples)
            a0, b0 = (0, 0)
            if pick and "->" in pick:
                a0, b0 = [int(x) for x in pick.split("|")[0].split("->")]
            a = st.number_input("From field (geozone id)", value=a0, step=1, format="%d")
            b = st.number_input("To field (geozone id)", value=b0, step=1, format="%d")
        else:
            ids_text = st.text_input("Geozone ids, first one is the start", "")
        st.header("Conditions")
        hour = st.slider("Hour of departure", 0, 23, 9)
        mtype = st.selectbox("Machine", ["tractor", "harvester"])
        month = st.selectbox("Month", list(range(1, 11)), index=8,
                             format_func=lambda m: date(2000, m, 1).strftime("%B"))

    router = cached_router()
    cond = (hour, mtype, month)
    if getattr(router, "_cond", None) != cond:
        with st.spinner("Predicting travel times for these conditions..."):
            router.set_conditions(hour, mtype, common_model(mtype), month)
        router._cond = cond
    st.caption(f"Edge weights: {router.weight_source}, month {month}")

    try:
        if mode == "Two fields":
            if not a or not b:
                st.info("Pick an example or type two geozone ids in the sidebar")
                return
            res = router.route(int(a), int(b))
            trips = cached_trips()
            hist = trips[(trips["from_gz"] == a) & (trips["to_gz"] == b)] if len(trips) else trips
            c1, c2, c3 = st.columns(3)
            route_card(c1, "Recommended route", res["km"], res["minutes"], "#1565C0")
            if len(hist):
                route_card(c2, f"Real trips ({len(hist)}), median", hist["km"].median(),
                           hist["minutes"].median(), "#757575", " incl. stops")
                saved = hist["km"].median() - res["km"]
                c3.markdown(
                    f'<div style="border-left:5px solid #2e7d32;padding:4px 12px">'
                    f'<div style="font-size:14px;color:#666">Difference (median trip)</div>'
                    f'<div style="font-size:24px;font-weight:600">{saved:+.1f} km</div>'
                    f'<div style="font-size:15px">positive = the recommended route is shorter</div></div>',
                    unsafe_allow_html=True)
            else:
                c2.info("No real trips between these two fields in the data")
            st.caption(f"Start: {res['access_from']}. End: {res['access_to']}.")
            m = make_map(router, [res], list(hist["coords"]) if len(hist) else None)
            st_folium(m, height=620, use_container_width=True, returned_objects=[], key=f"r_{a}_{b}_{cond}")
        else:
            ids = [int(x) for x in ids_text.replace(";", ",").replace(" ", ",").split(",") if x.strip()]
            if len(ids) < 2 or len(ids) > 10:
                st.warning("Give between 2 and 10 geozone ids")
                return
            with st.spinner("Finding the best order..."):
                res = router.visit_order(ids)
            c1, c2 = st.columns(2)
            route_card(c1, "Best order", res["km"], res["minutes"], "#1565C0")
            route_card(c2, "In the order given", None, res["given_order_minutes"], "#757575", "driving time")
            st.markdown("**Order:** " + " → ".join(map(str, res["order"])))
            st.dataframe(pd.DataFrame([{"leg": i + 1, "from": l["from"], "to": l["to"],
                                        "km": round(l["km"], 1), "min": round(l["minutes"])}
                                       for i, l in enumerate(res["legs"])]), hide_index=True)
            m = make_map(router, res["legs"])
            st_folium(m, height=620, use_container_width=True, returned_objects=[], key=f"v_{ids}_{cond}")
    except ValueError as e:
        st.error(str(e))

    if os.path.exists(EVAL_MD):
        with st.expander("Comparison with real trips (evaluate_routes.py)"):
            st.markdown(open(EVAL_MD, encoding="utf-8").read())


def app():
    st.set_page_config(page_title="Tractor tracks", layout="wide")
    page = st.sidebar.radio("Page", ["Tracks", "Routes"], horizontal=True)
    if page == "Tracks":
        main()
    else:
        routes_page()


if __name__ == "__main__":
    app()