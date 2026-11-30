"""
Draw one tractor's track for one day on a map, together with geozones and roads.

Usage:
    python day_map.py <unit_id> YYYY-MM-DD
"""
import os
import sys

import folium
import geopandas as gpd
import pandas as pd
from shapely import wkb, make_valid

from db import query

from db import FLEET_TABLE as FLEET
from db import GEOZONE_TABLE as GEO
ROADS_PATH = "data/raw/roads.geojson"
OUT_DIR = "data/maps"


def load_points(unit_id: int, day: str) -> pd.DataFrame:
    # The "date" partition is a UTC day, so a Baku day (UTC+4) spans two partitions.
    # Read both partitions, then keep only points inside the local Baku day.
    sql = f"""
        SELECT unit_id, unit_name, location_time, lat, lon, speed, course,
               satellites_count, on_field, geofence_id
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


def load_geozones(lat_min, lat_max, lon_min, lon_max) -> gpd.GeoDataFrame:
    # CDC table: keep only the latest version of each geozone, drop deleted ones
    sql = f"""
        SELECT id, area_ha, srid, wkb
        FROM (
            SELECT id, area_ha, geometry.srid AS srid, geometry.wkb AS wkb, __deleted,
                   row_number() OVER (PARTITION BY id ORDER BY __source_ts_ns DESC) AS rn
            FROM {GEO}
            WHERE center_lat BETWEEN {lat_min} AND {lat_max}
              AND center_lng BETWEEN {lon_min} AND {lon_max}
        )
        WHERE rn = 1 AND coalesce(__deleted, 'false') <> 'true'
    """
    df = query(sql)
    if df.empty:
        return gpd.GeoDataFrame(df, geometry=[], crs="EPSG:4326")

    def to_geom(v):
        # some geozones have broken polygons (e.g. ring not closed): skip them instead of crashing
        try:
            g = wkb.loads(bytes.fromhex(v)) if isinstance(v, str) else wkb.loads(bytes(v))
            return g if g.is_valid else make_valid(g)
        except Exception:
            return None

    geoms = df["wkb"].map(to_geom)
    bad = geoms.isna().sum()
    if bad:
        print(f"Skipped {bad} geozones with broken geometry")
    gdf = gpd.GeoDataFrame(df.drop(columns="wkb"), geometry=geoms, crs="EPSG:4326")
    return gdf[gdf.geometry.notna()].reset_index(drop=True)


def load_roads(bbox) -> gpd.GeoDataFrame | None:
    if not os.path.exists(ROADS_PATH):
        print(f"Roads file not found at {ROADS_PATH}, skipping roads layer")
        return None
    # Read the whole file first: if it is not in EPSG:4326, a bbox in degrees matches nothing
    roads = gpd.read_file(ROADS_PATH)
    print("\nRoads file CRS:", roads.crs)
    print("Roads file total features:", len(roads))
    print("Roads geometry types:", roads.geom_type.value_counts().to_dict())
    if roads.crs is None:
        roads = roads.set_crs(4326)
    elif roads.crs.to_epsg() != 4326:
        roads = roads.to_crs(4326)
    print("Roads bounds (lon/lat):", [round(v, 4) for v in roads.total_bounds])
    minx, miny, maxx, maxy = bbox
    return roads.cx[minx:maxx, miny:maxy]


def print_stats(df: pd.DataFrame):
    gaps = df["location_time"].diff().dt.total_seconds()
    print("\n=== Track stats ===")
    print("Tractor:", df["unit_name"].iloc[0])
    print("Points:", len(df))
    print("From", df["location_time"].min(), "to", df["location_time"].max())
    print("Duplicate timestamps:", df["location_time"].duplicated().sum())
    print("Gap between points, s (median / p90 / max):",
          gaps.median(), gaps.quantile(0.9), gaps.max())
    print("Share of points with speed = 0:", round((df["speed"] == 0).mean(), 3))
    print("Satellites (min / median / max):",
          df["satellites_count"].min(), df["satellites_count"].median(), df["satellites_count"].max())
    print("on_field = true share:", round(df["on_field"].fillna(False).mean(), 3))
    print("geofence_id values:", df["geofence_id"].value_counts().head(10).to_dict())


def build_map(df, geozones, roads, path):
    center = [df["lat"].mean(), df["lon"].mean()]
    m = folium.Map(location=center, zoom_start=14, tiles="OpenStreetMap")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Satellite",
    ).add_to(m)

    if geozones is not None and not geozones.empty:
        folium.GeoJson(
            geozones[["id", "area_ha", "geometry"]],
            name="Geozones",
            style_function=lambda _: {"color": "#2e7d32", "weight": 2, "fillColor": "#66bb6a", "fillOpacity": 0.25},
            tooltip=folium.GeoJsonTooltip(fields=["id", "area_ha"]),
        ).add_to(m)

    if roads is not None and not roads.empty:
        folium.GeoJson(
            roads[["geometry"]],
            name="Roads",
            style_function=lambda _: {"color": "#555555", "weight": 2, "opacity": 0.7},
        ).add_to(m)

    track = folium.FeatureGroup(name="Track")
    folium.PolyLine(df[["lat", "lon"]].values.tolist(), color="#1565c0", weight=2, opacity=0.8).add_to(track)
    for r in df.itertuples():
        moving = r.speed and r.speed > 0
        folium.CircleMarker(
            [r.lat, r.lon],
            radius=2,
            color="#1565c0" if moving else "#9e9e9e",
            fill=True,
            fill_opacity=0.9,
            tooltip=f"{r.location_time:%H:%M:%S} | {r.speed} km/h | course {r.course} | sats {r.satellites_count}",
        ).add_to(track)
    track.add_to(m)

    folium.LayerControl().add_to(m)
    m.save(path)


def main():
    if len(sys.argv) != 3:
        print("Usage: python src/day_map.py <unit_id> <YYYY-MM-DD>")
        sys.exit(1)
    unit_id, day = int(sys.argv[1]), sys.argv[2]

    df = load_points(unit_id, day)
    if df.empty:
        print("No points for this tractor on this day")
        return
    print_stats(df)

    pad = 0.05  # degrees, about 5 km around the track
    lat_min, lat_max = df["lat"].min() - pad, df["lat"].max() + pad
    lon_min, lon_max = df["lon"].min() - pad, df["lon"].max() + pad

    geozones = load_geozones(lat_min, lat_max, lon_min, lon_max)
    print("Geozones near track:", len(geozones))
    roads = load_roads((lon_min, lat_min, lon_max, lat_max))
    print("Road features near track:", 0 if roads is None else len(roads))

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{unit_id}_{day}.html")
    build_map(df, geozones, roads, path)
    print("\nMap saved:", path)


if __name__ == "__main__":
    main()