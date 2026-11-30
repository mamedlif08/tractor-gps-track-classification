"""
Local cache of geozones and roads, so the full run and the UI do not re-read them every time.

    data/cache/geozones.parquet   all valid geozones (latest version, not deleted), EPSG:4326
    data/cache/roads.parquet      roads from data/raw/roads.geojson converted to EPSG:4326

Delete a file to rebuild it (e.g. when the geozone table changes).
"""
import os

import geopandas as gpd
import shapely
from shapely import wkb, make_valid

from db import query

CACHE_DIR = "data/cache"
GEOZONES_PATH = os.path.join(CACHE_DIR, "geozones.parquet")
ROADS_PATH = os.path.join(CACHE_DIR, "roads.parquet")
ROADS_SOURCE = "data/raw/roads.geojson"
from db import GEOZONE_TABLE as GEO


def _to_geom(v):
    """Parse a geozone, drop the height (Z), repair invalid shapes, drop what cannot be repaired."""
    try:
        g = wkb.loads(bytes.fromhex(v)) if isinstance(v, str) else wkb.loads(bytes(v))
        # some geozones are stored in 3D with an empty (NaN) height; the outline itself is closed,
        # but reprojecting such a polygon breaks it. We only need 2D.
        g = shapely.force_2d(g)
        if not g.is_valid:
            g = make_valid(g)
        shapely.transform(g, lambda c: c)   # raises on unclosed rings
        return g
    except Exception:
        try:
            g = g.buffer(0)
            shapely.transform(g, lambda c: c)
            return g if not g.is_empty else None
        except Exception:
            return None


def get_geozones() -> gpd.GeoDataFrame:
    if os.path.exists(GEOZONES_PATH):
        return gpd.read_parquet(GEOZONES_PATH)
    print("Building geozone cache (one-time)...")
    sql = f"""
        SELECT id, area_ha, wkb
        FROM (
            SELECT id, area_ha, geometry.wkb AS wkb, __deleted,
                   row_number() OVER (PARTITION BY id ORDER BY __source_ts_ns DESC) AS rn
            FROM {GEO}
        )
        WHERE rn = 1 AND coalesce(__deleted, 'false') <> 'true'
    """
    df = query(sql)
    geoms = df["wkb"].map(_to_geom)
    print(f"Geozones: {len(df)}, broken and skipped: {int(geoms.isna().sum())}")
    gdf = gpd.GeoDataFrame(df.drop(columns="wkb"), geometry=geoms, crs="EPSG:4326")
    gdf = gdf[gdf.geometry.notna()].reset_index(drop=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    gdf.to_parquet(GEOZONES_PATH)
    return gdf


def get_roads() -> gpd.GeoDataFrame | None:
    if os.path.exists(ROADS_PATH):
        return gpd.read_parquet(ROADS_PATH)
    if not os.path.exists(ROADS_SOURCE):
        print(f"Roads file not found at {ROADS_SOURCE}")
        return None
    print("Building roads cache (one-time)...")
    roads = gpd.read_file(ROADS_SOURCE)[["geometry"]]
    roads = roads.set_crs(4326) if roads.crs is None else roads.to_crs(4326)
    os.makedirs(CACHE_DIR, exist_ok=True)
    roads.to_parquet(ROADS_PATH)
    return roads


def clip(gdf, lat_min, lat_max, lon_min, lon_max):
    if gdf is None:
        return None
    return gdf.cx[lon_min:lon_max, lat_min:lat_max]