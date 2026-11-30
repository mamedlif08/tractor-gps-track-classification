"""
Part 2, step 4: recommended route between fields on the road graph.

    python routing.py --from <geozone_id> --to <geozone_id>                     # two geozone ids
    python routing.py --from <geozone_id> --to <geozone_id> --hour 8 --type tractor --model "MTZ 80x"
    python routing.py --visit <id1> <id2> <id3> ...             # best order to visit several fields

Edge weights are the travel times the model predicts for that hour, machine type and model
(travel_model.py); without a trained model the edges' average observed times are used.
A field is reached through the road nodes where tractors really entered / left it
(field_access.parquet); a field never entered in the data is joined to the nearest road node.
Writes an HTML map to data/routes/.
"""
import argparse
import os
from datetime import date

import folium
import networkx as nx
import numpy as np
import pandas as pd
import geopandas as gpd
from pyproj import Transformer
from scipy.spatial import cKDTree

GRAPH = "data/graph"
OUT = "data/routes"
METRIC_CRS = 32639
NEAREST_MAX_M = 2000      # a field without observed entries must be this close to the road graph
ACCESS_TOP = 3            # use up to this many most-used entry nodes per field


class Router:
    """Loads the graph once. Change hour / machine type / month with set_conditions()
    without reloading anything (evaluate_routes.py routes thousands of trips this way)."""

    def __init__(self, hour=9, machine_type="tractor", model_name="MTZ 80x", month=None):
        self.nodes = pd.read_parquet(os.path.join(GRAPH, "nodes.parquet"))
        self.edges = gpd.read_parquet(os.path.join(GRAPH, "edges.parquet")).reset_index(drop=True)
        self.access = pd.read_parquet(os.path.join(GRAPH, "field_access.parquet"))
        self.pos = dict(zip(self.nodes["node"], zip(self.nodes["lon"], self.nodes["lat"])))

        # each graph edge keeps only its row number; the weights live in self.W
        self.G = nx.Graph()
        for i, (u, v, length) in enumerate(zip(self.edges["u"], self.edges["v"], self.edges["length_m"])):
            self.G.add_edge(int(u), int(v), i=i, length=float(length))

        self.bundle, self._X = None, None
        model_path = os.path.join(GRAPH, "travel_model.joblib")
        if os.path.exists(model_path):
            import joblib
            self.bundle = joblib.load(model_path)
            b = self.bundle
            e = self.edges[["u", "v", "length_m"]].merge(b["edge_stats"], on=["u", "v"], how="left")
            self._X = pd.DataFrame({
                "length_m": e["length_m"].values,
                "edge_speed": e["edge_speed"].fillna(b["global_speed"]).values,
                "edge_passes": e["edge_passes"].fillna(0).values,
            })
        self.set_conditions(hour, machine_type, model_name, month)

        to_m = Transformer.from_crs(4326, METRIC_CRS, always_xy=True)
        self.nx_, self.ny_ = to_m.transform(self.nodes["lon"].values, self.nodes["lat"].values)
        self.tree = cKDTree(np.column_stack([self.nx_, self.ny_]))
        self.to_m = to_m
        self._geozones = None
        self._access_cache = {}

    def set_conditions(self, hour=9, machine_type="tractor", model_name="MTZ 80x", month=None, dow=2):
        """Edge weights (seconds) for one scenario."""
        if self.bundle is None:
            self.W = self.edges["time_s"].values.astype(float)
            self.weight_source = "average observed time"
            self._typical_mps = float(np.median(self.edges["length_m"].values / np.clip(self.W, 0.1, None)))
            return
        from travel_model import encode
        X = self._X.copy()
        X["hour"], X["dow"], X["month"] = hour, dow, month or date.today().month
        X["machine_type"], X["model"] = machine_type, model_name
        speed = np.clip(self.bundle["model"].predict(encode(X, self.bundle["cats"])), 1, 60)
        self.W = self.edges["length_m"].values / speed * 3.6
        self.weight_source = f"ML model (hour {hour}, {machine_type}, {model_name})"
        self._typical_mps = float(np.median(self.edges["length_m"].values / np.clip(self.W, 0.1, None)))

    def _w(self, u, v, d):
        i = d.get("i", -1)
        return 0.0 if i < 0 else self.W[i]

    # ----------------------------------------------------------------- fields
    def geozones(self):
        if self._geozones is None:
            from geo_cache import get_geozones
            self._geozones = get_geozones().set_index("id")
        return self._geozones

    def field_nodes(self, gz_id: int) -> tuple[list[int], str]:
        if gz_id in self._access_cache:
            return self._access_cache[gz_id]
        acc = self.access[self.access["geozone_id"] == gz_id].sort_values("passes", ascending=False)
        nodes = [int(n) for n in acc["node"].head(ACCESS_TOP) if int(n) in self.G]
        if nodes:
            res = (nodes, "observed entry points")
        else:
            if gz_id not in self.geozones().index:
                raise ValueError(f"geozone {gz_id} not found")
            c = self.geozones().loc[gz_id].geometry.centroid
            x, y = self.to_m.transform(c.x, c.y)
            d, i = self.tree.query([x, y])
            if d > NEAREST_MAX_M:
                raise ValueError(f"geozone {gz_id} is {d / 1000:.1f} km from the nearest known road")
            res = ([int(self.nodes["node"].iloc[i])], f"nearest road node ({d:.0f} m away)")
        self._access_cache[gz_id] = res
        return res

    # ----------------------------------------------------------------- routing
    def route(self, a: int, b: int) -> dict:
        na, how_a = self.field_nodes(a)
        nb, how_b = self.field_nodes(b)
        G = self.G
        # temporary start / end nodes joined to the fields' entry points (removed right after)
        G.add_edges_from([("SRC", n) for n in na])
        G.add_edges_from([(n, "DST") for n in nb])
        try:
            path = nx.dijkstra_path(G, "SRC", "DST", weight=self._w)
        except nx.NetworkXNoPath:
            raise ValueError(f"no road connection between {a} and {b} in the graph")
        finally:
            G.remove_nodes_from(["SRC", "DST"])
        path = path[1:-1]
        idx = [G[u][v]["i"] for u, v in zip(path, path[1:])]
        secs = float(self.W[idx].sum()) if idx else 0.0
        km = sum(G[u][v]["length"] for u, v in zip(path, path[1:])) / 1000
        return {"from": a, "to": b, "nodes": path, "minutes": secs / 60, "km": km,
                "access_from": how_a, "access_to": how_b,
                "coords": [self.pos[n] for n in path]}

    def path_minutes(self, coords) -> float:
        """Driving time the model gives for a path someone really drove (list of [lon, lat]),
        snapped to the same 50 m cells as the graph. Stops on the way are not counted, so this
        can be compared with route()['minutes'] fairly."""
        import shapely
        from shapely.geometry import LineString
        from build_graph import cell_key, key_center, STEP
        if coords is None or len(coords) < 2:
            return 0.0
        xy0 = np.array([[float(c[0]), float(c[1])] for c in coords])
        xs, ys = self.to_m.transform(xy0[:, 0], xy0[:, 1])
        line = shapely.segmentize(LineString(np.column_stack([xs, ys])), STEP)
        xy = shapely.get_coordinates(line)
        keys = cell_key(xy[:, 0], xy[:, 1])
        keys = keys[np.r_[True, keys[1:] != keys[:-1]]]
        speed_mps = self._typical_mps
        secs = 0.0
        for a, b in zip(keys[:-1], keys[1:]):
            a, b = int(a), int(b)
            if self.G.has_edge(a, b):
                secs += self.W[self.G[a][b]["i"]]
            else:   # a piece of the path the graph does not know: typical speed
                ax, ay = key_center(np.array([a]))
                bx, by = key_center(np.array([b]))
                secs += float(np.hypot(bx - ax, by - ay)[0]) / speed_mps
        return secs / 60

    def visit_order(self, fields: list[int]) -> dict:
        """Best order to visit all fields, starting at the first one (open route, no return)."""
        n = len(fields)
        M = np.zeros((n, n))
        legs = {}
        for i in range(n):
            for j in range(n):
                if i != j:
                    r = self.route(fields[i], fields[j])
                    M[i, j], legs[(i, j)] = r["minutes"], r
        order = solve_open_tsp(M)
        route_legs = [legs[(order[k], order[k + 1])] for k in range(n - 1)]
        return {"order": [fields[k] for k in order], "legs": route_legs,
                "minutes": sum(l["minutes"] for l in route_legs), "km": sum(l["km"] for l in route_legs),
                "given_order_minutes": sum(M[k, k + 1] for k in range(n - 1))}


def solve_open_tsp(M: np.ndarray) -> list[int]:
    """Open TSP from node 0 with OR-Tools; a dummy end node makes the route open."""
    n = len(M)
    if n <= 2:
        return list(range(n))
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
        big = np.zeros((n + 1, n + 1))
        big[:n, :n] = M
        cost = (big * 60).round().astype(int)          # seconds as integers
        mgr = pywrapcp.RoutingIndexManager(n + 1, 1, [0], [n])
        rt = pywrapcp.RoutingModel(mgr)
        cb = rt.RegisterTransitCallback(lambda i, j: int(cost[mgr.IndexToNode(i), mgr.IndexToNode(j)]))
        rt.SetArcCostEvaluatorOfAllVehicles(cb)
        p = pywrapcp.DefaultRoutingSearchParameters()
        p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        p.time_limit.seconds = 5
        sol = rt.SolveWithParameters(p)
        order, idx = [], rt.Start(0)
        while not rt.IsEnd(idx):
            order.append(mgr.IndexToNode(idx))
            idx = sol.Value(rt.NextVar(idx))
        return order
    except ImportError:  # nearest neighbour if OR-Tools is not installed
        order, left = [0], set(range(1, n))
        while left:
            nxt = min(left, key=lambda j: M[order[-1], j])
            order.append(nxt)
            left.remove(nxt)
        return order


def draw(router: Router, legs: list[dict], path: str, history: list[list] | None = None):
    make_map(router, legs, history).save(path)


def make_map(router: Router, legs: list[dict], history: list[list] | None = None) -> folium.Map:
    """Folium map: fields, historical trips (grey) and the recommended legs (blue)."""
    pts = [c for l in legs for c in l["coords"]]
    if history:
        pts += [c for h in history for c in h]
    lon = [p[0] for p in pts]
    lat = [p[1] for p in pts]
    m = folium.Map(tiles=None)
    folium.TileLayer("OpenStreetMap", name="OSM").add_to(m)
    folium.TileLayer(tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri", name="Satellite", show=False).add_to(m)
    gz = router.geozones()
    ids = {l["from"] for l in legs} | {l["to"] for l in legs}
    shown = gz.loc[[i for i in ids if i in gz.index]].reset_index()
    if len(shown):
        folium.GeoJson(shown[["id", "geometry"]], name="Fields",
                       style_function=lambda _: {"color": "#2E7D32", "weight": 2, "fillOpacity": 0.25},
                       tooltip=folium.GeoJsonTooltip(fields=["id"], aliases=["Geozone"])).add_to(m)
    if history:
        hg = folium.FeatureGroup(name="Historical trips")
        for h in history:
            folium.PolyLine([(float(c[1]), float(c[0])) for c in h], color="#757575", weight=3, opacity=0.6).add_to(hg)
        hg.add_to(m)
    for k, l in enumerate(legs, 1):
        line = [(y, x) for x, y in l["coords"]]
        folium.PolyLine(line, color="#ffffff", weight=9, opacity=0.9).add_to(m)
        folium.PolyLine(line, color="#1565C0", weight=5,
                        tooltip=f"Leg {k}: {l['from']} -> {l['to']}, {l['km']:.1f} km, {l['minutes']:.0f} min").add_to(m)
    m.fit_bounds([[min(lat), min(lon)], [max(lat), max(lon)]], padding=(30, 30))
    folium.LayerControl().add_to(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="a", type=int)
    ap.add_argument("--to", dest="b", type=int)
    ap.add_argument("--visit", type=int, nargs="+", help="several geozone ids, first = start")
    ap.add_argument("--hour", type=int, default=9)
    ap.add_argument("--type", default="tractor", help="tractor or harvester")
    ap.add_argument("--model", default="MTZ 80x")
    ap.add_argument("--month", type=int, default=None)
    args = ap.parse_args()

    r = Router(args.hour, args.type, args.model, args.month)
    os.makedirs(OUT, exist_ok=True)
    print("Edge weights:", r.weight_source)

    if args.visit:
        res = r.visit_order(args.visit)
        print("\nBest order:", " -> ".join(map(str, res["order"])))
        for l in res["legs"]:
            print(f"  {l['from']} -> {l['to']}: {l['km']:.1f} km, {l['minutes']:.0f} min")
        print(f"Total: {res['km']:.1f} km, {res['minutes']:.0f} min "
              f"(in the given order: {res['given_order_minutes']:.0f} min)")
        path = os.path.join(OUT, "visit_" + "_".join(map(str, args.visit)) + ".html")
        draw(r, res["legs"], path)
    elif args.a and args.b:
        res = r.route(args.a, args.b)
        print(f"\n{args.a} -> {args.b}: {res['km']:.1f} km, {res['minutes']:.0f} min")
        print(f"  start: {res['access_from']}; end: {res['access_to']}")
        from evaluate_routes import historical_trips
        hist = historical_trips(args.a, args.b)
        if len(hist):
            print(f"  historical trips between these fields: {len(hist)}, "
                  f"median {hist['km'].median():.1f} km, {hist['minutes'].median():.0f} min")
        path = os.path.join(OUT, f"route_{args.a}_{args.b}.html")
        draw(r, [res], path, history=list(hist["coords"]) if len(hist) else None)
    else:
        ap.error("give --from and --to, or --visit")
    print("Map:", path)


if __name__ == "__main__":
    main()