# Tractor track classification and route optimization

Turns raw fleet GPS points of tractors and harvesters into labelled track segments, builds a road graph
from them and recommends routes between fields. Data is read from Trino (table names are set in `.env`).

- **Part 1**: split each machine's day into segments and classify them as
  **road**, **defined field** (inside a known geozone) or **undefined field** (field work outside any geozone).
- **Part 1b**: a map UI to view any machine on any day.
- **Part 2**: a road graph built from the tracks, an ML model of travel time, the best route between fields
  and the best order to visit several fields, compared with the trips the machines really drove.

## Results

| | |
|---|---|
| Classification quality (hand-labelled sample) | 87.5% of segments, 94.1% of time classified correctly |
| Road | precision 0.84, recall 0.94 |
| Defined field | precision 0.90, recall 1.00 |
| Undefined field | precision 0.95, recall 0.65 |
| Travel-time model, error per ~50 m edge | 3.2 s (one speed for all: 3.5 s; edge average: 3.2 s) |
| Route recommendations vs real trips | similar distance, noticeably shorter driving time (model estimate) |

The time saving is a model estimate: both the real path and the recommended path are timed with the same
model, without stops. Trips between touching fields and trips with a big detour (more than 2x the best route,
most likely a stop at a base or a fuel station) are not counted.

## Setup

```
python -m venv .venv
.venv\Scripts\activate           (Windows)   |   source .venv/bin/activate   (Linux / macOS)
pip install -r requirements.txt
```

Create a `.env` file next to the scripts (never commit it):

```
TRINO_HOST=...
TRINO_PORT=443
TRINO_USER=...
TRINO_PASSWORD=...
FLEET_TABLE=catalog.schema.gps_points
GEOZONE_TABLE=catalog.schema.geozones
```

Copy `.env.example` to `.env`. Roads go to `data/raw/roads.geojson` (e.g. an OpenStreetMap export). No data is included in this repository.

## How to run, in order

| Step | Command | Time | Output |
|---|---|---|---|
| 0. Check everything works | `python check_setup.py` | ~1 min | all lines `[OK]` |
| 1. Classify the whole period | `python full_run.py --start YYYY-MM-DD --end YYYY-MM-DD` | several hours | `data/segments/YYYY-MM-DD.parquet`, `run_log.csv`, `failed_days.csv` |
| 2. Road graph | `python build_graph.py` | 10–30 min | `data/graph/` nodes, edges, field entries, `graph_map.html` |
| 3. Travel-time model | `python travel_model.py` | a few min | `data/graph/travel_model.joblib`, report |
| 4. Compare with real trips | `python evaluate_routes.py` | ~10 min | `data/routes/route_evaluation.md` / `.csv` |
| 5. UI | `streamlit run app.py` | | browser, pages **Tracks** and **Routes** |

Notes:
- `full_run.py` skips days that already exist (add `--overwrite` to redo them), retries on network errors and
  writes days it could not load to `failed_days.csv`; run it again for those dates.
- `evaluate_routes.py` reuses routes from an earlier run; `--reroute` recomputes them.
- One route from the command line:
  `python routing.py --from <geozone_id> --to <geozone_id> --hour 9 --type tractor`
  Several fields: `python routing.py --visit <id1> <id2> <id3> ...`

## Output table (Part 1)

`data/segments/YYYY-MM-DD.parquet`, one row per segment:

| Column | Meaning |
|---|---|
| `day` | Baku date |
| `unit`, `plate`, `model`, `machine_type` | machine |
| `start_time`, `end_time` | UTC timestamps (the UI shows Asia/Baku time) |
| `geometry` | LineString, EPSG:4326 |
| `class` | `road`, `defined_field`, `undefined_field` |
| `geozone_id` | geozone for defined field segments |
| `length_m`, `duration_s` | length and duration |
| `speed_med`, `uturns`, `straightness`, `width_m` | features the class was decided from |
| `data_quality` | `dense` or `sparse` (one point every 30–60 min) |

## How the classification works (Part 1)

1. **Load** one Baku day (two UTC date partitions + a time filter).
2. **Clean**: duplicates, few satellites, high HDOP, impossible jumps (> 60 km/h between points),
   broken coordinates outside Azerbaijan.
3. **Stops**: a point is a stop if 80% of its ±5 neighbours lie within 40 m.
4. **Runs**: the track is cut at pauses > 5 min, jumps > 1 km and stop / move changes.
5. **Chunks** of 5 minutes (also cut where the geozone changes), with features: median speed, straightness,
   U-turns (≥ 150°), working width, distance to the nearest road, share of points inside a geozone.
6. **Rules** per chunk:
   - ≥ 60% of points in a geozone → defined field
   - fast (≥ 12 km/h) and straight → road
   - slow with U-turns or zig-zags, wider than 15 m and away from roads → undefined field
   - otherwise uncertain
7. **Uncertain blocks** are decided by their neighbours and by the shape of the whole block
   (does it fold back, does it stay inside the area worked as a field).
8. **Clean-up**: short lonely "fields" (manoeuvres at a base) and short transits along a field edge become road.
9. **Sparse days** (median gap > 3 min) are classified step by step between points.

Quality was checked by hand-labelling a random sample in `label_app.py`
(`batch_run.py` → `label_app.py` → `evaluate.py` / `reevaluate.py`).

## How routing works (Part 2)

1. **Graph** (`build_graph.py`): road segments are snapped to 50 m cells (UTM 39N). Each cell is a node;
   two cells passed one after the other are an edge with length, time, speed and number of passes.
   Edges passed only once are dropped as GPS noise. Field entry points are the nodes where machines
   left the road into a geozone.
2. **Travel-time model** (`travel_model.py`): scikit-learn `HistGradientBoostingRegressor`, trained on
   millions of edge passes. Features: edge length, edge average speed, edge popularity, hour, weekday, month,
   machine type, model. Target: speed (time = length / speed). Split by time: train on earlier days,
   test on the latest ones.
3. **Route** (`routing.py`): Dijkstra over the graph with the model's times for the chosen hour, machine and month,
   from the field's entry points to the other field's entry points.
4. **Several fields**: open travelling-salesman problem solved with OR-Tools (time limit 5 s).
5. **Evaluation** (`evaluate_routes.py`): real trips field A → road only → field B (≤ 3 h, ≥ 0.3 km) compared
   with the recommended route for the same hour, machine type and month.

## Files

| File | Purpose |
|---|---|
| `db.py` | Trino connection (reads `.env`) |
| `units.py` | plate and model from the unit name; machine type (tractor / harvester / excluded) |
| `track_pipeline.py` | the classification: cleaning, stops, chunks, features, rules, segments |
| `geo_cache.py` | local cache of geozones (2D, repaired geometry) and roads |
| `full_run.py` | classify the whole period |
| `check_setup.py` | pre-flight check before the long run |
| `app.py` | UI: **Tracks** (Part 1b) and **Routes** (Part 2) |
| `build_graph.py` | road graph from the road segments |
| `travel_model.py` | travel-time model |
| `routing.py` | best route between fields, best visiting order, map |
| `evaluate_routes.py` | recommended routes vs real trips |
| `classify_day.py` | one machine, one day or period → HTML map (debugging) |
| `day_map.py` | raw GPS points of one machine-day on a map |
| `find_active.py` | which machines worked on a day or period |
| `fleet_overview.py` | machines working per day and month |
| `batch_run.py`, `label_app.py`, `evaluate.py`, `reevaluate.py` | quality check: sample, hand labels, precision / recall |

## Known limitations

- On sparse days trackers send one point every 30–60 minutes; classes on those days are approximate.
- Short pieces of work at the edge of a field can end up as road.
- Driving along a geozone border is sometimes counted as defined field.
- Some field pairs are not connected in the graph (the road between them was driven only once, or the
  graph part is separate).
- Time savings are a model estimate, not a measurement.