"""Live ObLoS route simulation: OSRM + Overpass + width-fallback, ported to Python.

Reimplements `models/ObLoS/website/src/{osrm-api-client,overpass-api-client,
obstacle-data-processing}.tsx` headlessly, so a user-submitted (start, end)
point pair produces a real `(timestamp, lossTime)` obstruction trace without
running the browser app. Kept in Python (not a Node subprocess) per project
decision, so the whole backend stays one language/runtime.

Pipeline, mirroring the original exactly (see research notes in
docs/plans -- recovered by reading the TS source directly this session):

  1. `fetch_route()` -- GET {osrm_url}/route/v1/car/{lon1},{lat1};{lon2},{lat2}
     with the same params the website uses (annotations=true,
     geometries=geojson, overview=full, steps=false). Builds one
     `RouteSegment` per consecutive node pair in the annotation.

  2. `fetch_overpass_obstacles()` -- ONE Overpass QL query (not one per
     segment/crossing -- confirmed by reading overpass-client.tsx) that:
       a. reconstructs the *ways* the route actually uses from the route
          segments' *begin-node* ids alone (OSRM's annotation only gives node
          ids, not way ids; the route's very last node is never a segment's
          begin_node so it's excluded, matching
          `getOverpassObstacleQuery`'s `segments.map(s => s.begin_node)`) --
          by splitting that node-id list into even/odd subsets and
          intersecting `way(bn)` ("by node") queries on each, since any way
          spanning >=2 consecutive route nodes will contain both an even-
          and an odd-indexed node;
       b. tags tunnels on those route ways (`way.route[tunnel]`);
       c. finds bridges/crossings above the route
          (`way(around.route:0)[bridge]`), excluding ways already adjacent
          to (i.e. part of) the route itself.
     The exact query template is reproduced verbatim in
     `_build_overpass_query()`.

  3. `compute_obstacle_loss()` -- for each tunnel/crossing, checks which
     route segment(s) it intersects (via shapely, replacing turf.js's
     `lineIntersect`), resolves obstruction width through the same 4-tier
     fallback (`bast_width -> osm_width -> est_width -> nn_width`) reading
     the existing `obstacle_data.json` from disk, and computes
     `time_under_obstruction = obstructed_distance_m / speed_m_s`.
     Geodesic (haversine) length is used throughout instead of shapely's
     native (degree-space, non-metric) `.length`, matching turf's
     `length(geom, {units: 'meters'})`.

Known limitation, stated rather than hidden: this is a faithful
reimplementation from reading the original source, not validated
byte-for-byte against the live website (no browser/Node runtime in the dev
environment used to build this). Unit tests in
`backend/tests/test_oblos_live.py` use small synthetic fixtures with
hand-computed expected results instead. Cross-check against the real
website's output before relying on this for the conference demo.

Scope limitation (inherent to the original, not this port): this only
predicts loss from cataloged BASt/OSM bridge and tunnel crossings -- the only
obstruction source that's actually mappable in advance for a route nobody
has driven yet. It does NOT model trees, buildings, terrain, or any other
real-world obstruction source, so its event density is much lower than the
pre-recorded `clipped_measurements` drives' real measured GNSS-loss traces
(which capture every real-world cause). Confirmed on a real 116km route
(Gescher -> Wallenhorst, crossing the A1/A30/A31): ~0.5 events/km here vs.
10-90 events/km in the real recorded drives -- an expected gap given the
different scope, not under-detection (see docs/VALIDATION.md's scope-limits
section for the full diagnostic).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field

import pandas as pd
import requests
from shapely.geometry import LineString

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OBSTACLE_DATA_PATH = os.path.join(REPO_ROOT, "models", "ObLoS", "website", "public", "obstacle_data.json")
SIM_CACHE_DIR = os.path.join(REPO_ROOT, "traces", "oblos_sim_cache")

DEFAULT_OSRM_URL = os.environ.get("COSME_OSRM_URL", "http://localhost:5000")
# self-hosted, per website's own hardcoded default; overridable via
# COSME_OSRM_URL because "localhost" only reaches the self-hosted OSRM
# instance when the backend runs on the host itself -- the dockerized
# backend (docker/Dockerfile.backend) sets COSME_OSRM_URL to the osrm
# container's name on the shared cosme-link network instead.
DEV_PUBLIC_OSRM_URL = "https://router.project-osrm.org"  # dev-only fallback, confirmed reachable
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

EARTH_RADIUS_M = 6_371_000.0


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def _geodesic_length_m(coords: list[tuple[float, float]]) -> float:
    """coords: list of (lon, lat). Matches turf's length(geom, {units:'meters'})."""
    return sum(_haversine_m(*coords[i], *coords[i + 1]) for i in range(len(coords) - 1))


@dataclass
class RouteSegment:
    index: int
    begin_node: int
    end_node: int
    begin_coord: tuple[float, float]  # (lon, lat)
    end_coord: tuple[float, float]
    distance_m: float
    duration_s: float
    speed_mps: float
    distance_along_route_m: float
    duration_along_route_s: float
    time_under_obstruction_s: float = 0.0


@dataclass
class RouteResult:
    segments: list[RouteSegment]
    geometry: list[tuple[float, float]]  # full route polyline, (lon, lat)
    node_ids: list[int]


def fetch_route(start_lat: float, start_lon: float, end_lat: float, end_lon: float,
                 osrm_url: str = DEFAULT_OSRM_URL, timeout_s: float = 15.0) -> RouteResult:
    """Mirrors osrm-api-client.tsx's lookupRoute() request shape exactly."""
    url = f"{osrm_url}/route/v1/car/{start_lon},{start_lat};{end_lon},{end_lat}"
    params = {
        "alternatives": "false",
        "steps": "false",
        "annotations": "true",
        "geometries": "geojson",
        "overview": "full",
    }
    try:
        resp = requests.get(url, params=params, timeout=timeout_s)
    except requests.exceptions.ConnectionError as e:
        # Confirmed live: a stopped-but-not-removed cosme-osrm container drops out of Docker's
        # embedded DNS, so this specific failure mode is a real "Name or service not known" --
        # not a generic network hiccup -- and it's now EXPECTED to happen occasionally even with
        # cosme-osrm's restart policy (see docker-compose.yml), during the ~30-90s it takes to
        # reload the whole-Germany dataset after a restart. Surface something a user can act on
        # instead of a raw urllib3/requests traceback.
        raise RuntimeError(
            f"Could not reach the OSRM routing service at {osrm_url} ({type(e).__name__}) -- "
            f"it may be down or still loading its dataset after a restart (this can take up to "
            f"~90s for the whole-Germany dataset). Check `docker ps` / `docker logs cosme-osrm`, "
            f"or GET /api/system/health, and retry in a moment."
        ) from e
    except requests.exceptions.Timeout as e:
        raise RuntimeError(
            f"OSRM routing service at {osrm_url} did not respond within {timeout_s:.0f}s -- "
            f"it may be overloaded or still starting up. Retry in a moment."
        ) from e
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != "Ok":
        raise RuntimeError(f"OSRM routing failed: {data.get('code')} - {data.get('message', '')}")

    leg = data["routes"][0]["legs"][0]
    ann = leg["annotation"]
    coords = [tuple(c) for c in data["routes"][0]["geometry"]["coordinates"]]  # (lon, lat)
    # OSRM (at least the public demo server) can encode large node ids as
    # JSON floats (e.g. 11434944250.0) rather than ints -- coerce, since
    # Overpass QL's node(id:...) syntax rejects a trailing ".0".
    node_ids = [int(n) for n in ann["nodes"]]

    segments = []
    dist_cum, dur_cum = 0.0, 0.0
    n = len(ann["distance"])
    for i in range(n):
        seg = RouteSegment(
            index=i,
            begin_node=node_ids[i],
            end_node=node_ids[i + 1],
            begin_coord=coords[i],
            end_coord=coords[i + 1],
            distance_m=ann["distance"][i],
            duration_s=ann["duration"][i],
            speed_mps=ann["speed"][i] if ann["speed"][i] else (
                ann["distance"][i] / ann["duration"][i] if ann["duration"][i] else 0.0
            ),
            distance_along_route_m=dist_cum,
            duration_along_route_s=dur_cum,
        )
        segments.append(seg)
        dist_cum += seg.distance_m
        dur_cum += seg.duration_s

    return RouteResult(segments=segments, geometry=coords, node_ids=node_ids)


def _build_overpass_query(node_ids: list[int]) -> str:
    """Verbatim port of overpass-client.tsx's getOverpassObstacleQuery()."""
    even = ",".join(str(n) for n in node_ids[0::2])
    odd = ",".join(str(n) for n in node_ids[1::2])
    return f"""[out:json][timeout:500];
node(id:{even});
way(bn)[highway]->.route_a;
._ -> .nodes_a;
node(id:{odd});
way(bn)[highway]->.route_b;
._ -> .nodes_b;
(.nodes_a; .nodes_b;)->._;
way(bn)->.adjacent;

way.route_a.route_b->.route;
.route out count;
.route out body;

way.route[tunnel]->.tunnels;
.tunnels out count;
.tunnels out geom;

(.route; - way.route[man_made="bridge"];)->.route;
way(around.route:0)[bridge][man_made!="bridge"]->.bridges;
(.bridges; - .adjacent;)->.crossing;
.crossing out ids geom;
"""


@dataclass
class OverpassWay:
    id: int
    geometry: list[tuple[float, float]] = field(default_factory=list)  # (lon, lat)
    tags: dict = field(default_factory=dict)


# overpass-api.de's Apache front-end returns a blanket 406 Not Acceptable for
# requests.post()'s default "python-requests/X.Y" User-Agent (confirmed: the
# exact same query succeeds with any non-default UA) -- not a rate limit, and
# not specific to this project's traffic volume.
_OVERPASS_HEADERS = {"User-Agent": "COSME/1.0 (SIGCOMM26 demo; github.com/cosme)"}


def fetch_overpass_obstacles(node_ids: list[int], overpass_url: str = OVERPASS_URL,
                              timeout_s: float = 60.0) -> tuple[list[OverpassWay], list[OverpassWay]]:
    """Runs the single combined Overpass query; returns (tunnels, crossings)."""
    query = _build_overpass_query(node_ids)
    resp = requests.post(overpass_url, data={"data": query}, timeout=timeout_s, headers=_OVERPASS_HEADERS)
    resp.raise_for_status()
    elements = resp.json().get("elements", [])

    def _way_from_element(el: dict) -> OverpassWay:
        geom = [(pt["lon"], pt["lat"]) for pt in el.get("geometry", [])]
        return OverpassWay(id=el["id"], geometry=geom, tags=el.get("tags", {}))

    idx = 0

    def _read_count() -> int:
        nonlocal idx
        el = elements[idx]
        idx += 1
        return int(el.get("tags", {}).get("ways", 0))

    n_route = _read_count()
    idx += n_route  # route ways themselves (`out body`) are not needed further; skip

    n_tunnels = _read_count()
    tunnels = [_way_from_element(elements[idx + i]) for i in range(n_tunnels)]
    idx += n_tunnels

    crossings = [_way_from_element(el) for el in elements[idx:]]
    return tunnels, crossings


_obstacle_data_cache: dict | None = None


def _load_obstacle_data(path: str = OBSTACLE_DATA_PATH) -> dict:
    global _obstacle_data_cache
    if _obstacle_data_cache is None:
        with open(path) as f:
            _obstacle_data_cache = json.load(f)
    return _obstacle_data_cache


def _resolve_width(way_id: int, obstacle_data: dict, used_bast_ids: set) -> float | None:
    """Mirrors obstacle-data-processing.tsx lines 97-105's EXCLUSIVE bast/bwnr gate.

    When both `bast_width` and `bwnr_tbwnr` are present, BAST is the only
    source ever consulted for this crossing -- if its bridge-width record
    (`bwnr_tbwnr`) has already been counted for another crossing on the same
    physical bridge, the contribution is zero, NOT a fall-through to
    osm/est/nn. The osm->est->nn waterfall only applies when the crossing
    has no BAST record at all (missing `bast_width` or `bwnr_tbwnr`).
    Double-counting one bridge's width across multiple route-segment
    crossings would otherwise inflate obstruction time.
    """
    info = obstacle_data.get(str(way_id))
    if info is None:
        return None
    bast_width = info.get("bast_width")
    bwnr = info.get("bwnr_tbwnr")
    # obstacle-data-processing.tsx:97 uses JS truthiness (`if (crossing.bast_width &&
    # crossing.bwnr_tbwnr)`), not a null-check -- a bast_width of exactly 0 there falls
    # through to the osm/est/nn waterfall rather than being treated as valid BAST data.
    # Matched here with plain truthiness (moot for the real 360k-entry obstacle_data.json,
    # which has zero bast_width==0 or falsy-bwnr entries, but kept for byte-level fidelity).
    if bast_width and bwnr:
        if bwnr in used_bast_ids:
            return None  # exclusive gate: this bridge already counted -- no fallback
        used_bast_ids.add(bwnr)
        return bast_width
    if info.get("osm_width") is not None:
        return info["osm_width"]
    if info.get("est_width") is not None:
        return info["est_width"]
    return info.get("nn_width")


def compute_obstacle_loss(segments: list[RouteSegment], tunnels: list[OverpassWay],
                           crossings: list[OverpassWay], obstacle_data: dict | None = None) -> list[RouteSegment]:
    """Mutates and returns `segments` with `time_under_obstruction_s` filled in."""
    obstacle_data = obstacle_data if obstacle_data is not None else _load_obstacle_data()
    used_bast_ids: set = set()
    segment_lines = [LineString([seg.begin_coord, seg.end_coord]) for seg in segments]

    # Tunnels: obstruction length = the tunnel's own geometry length (no width lookup).
    for tunnel in tunnels:
        if len(tunnel.geometry) < 2:
            continue
        tunnel_line = LineString(tunnel.geometry)
        obstructed_m = _geodesic_length_m(tunnel.geometry)
        for i, seg_line in enumerate(segment_lines):
            if seg_line.intersects(tunnel_line):
                seg = segments[i]
                speed = seg.speed_mps or 0.0
                if speed > 0:
                    seg.time_under_obstruction_s += obstructed_m / speed
                break  # first intersecting segment only, matching the original

    # Crossings (bridges): width via 4-tier fallback; obstructed distance = crossing width.
    for crossing in crossings:
        if len(crossing.geometry) < 2:
            continue
        crossing_line = LineString(crossing.geometry)
        width = _resolve_width(crossing.id, obstacle_data, used_bast_ids)
        if width is None:
            continue
        for i, seg_line in enumerate(segment_lines):
            if seg_line.intersects(crossing_line):
                seg = segments[i]
                speed = seg.speed_mps or 0.0
                if speed > 0:
                    seg.time_under_obstruction_s += width / speed
                break

    return segments


def segments_to_trace(segments: list[RouteSegment]) -> pd.DataFrame:
    """(timestamp, lossTime, lat, lon) rows -- extends oblos.load_obstruction_trace()'s
    (timestamp, lossTime) contract with coordinates so the frontend can plot obstruction
    markers on the map for a live-simulated route the same way it already does for a real
    drive's GPS-matched `obstruction_markers` (see GET /api/drives/{drive}/route). Uses
    each segment's own begin_coord -- already computed, no extra lookup needed."""
    rows = [
        {
            "timestamp": seg.duration_along_route_s, "lossTime": seg.time_under_obstruction_s,
            "lat": seg.begin_coord[1], "lon": seg.begin_coord[0],
        }
        for seg in segments if seg.time_under_obstruction_s > 0
    ]
    return pd.DataFrame(rows, columns=["timestamp", "lossTime", "lat", "lon"])


# Bump on any change to compute_obstacle_loss/_resolve_width/the Overpass
# query that changes the loss numbers for a given route -- old cache entries
# under the previous key would otherwise silently keep serving results
# computed with the bug.
# v2: fixed _resolve_width's BAST/bwnr_tbwnr gate to be exclusive (a
# used bwnr now contributes zero, not a fall-through to osm/est/nn width).
# v3: fetch_overpass_obstacles() now receives the route's begin-node ids
# only (dropping the final node, matching getOverpassObstacleQuery's
# `segments.map(s => s.begin_node)`), and _resolve_width uses JS-style
# truthiness for bast_width (a literal 0 now falls through) instead of an
# is-not-None check.
# v4: segments_to_trace() rows now also carry lat/lon (obstruction markers were
# invisible on the map for live-simulated routes -- old cached results lack
# the new columns).
_CACHE_VERSION = "v4"


def _cache_key(start_lat: float, start_lon: float, end_lat: float, end_lon: float) -> str:
    rounded = f"{_CACHE_VERSION}_{start_lat:.4f}_{start_lon:.4f}_{end_lat:.4f}_{end_lon:.4f}"
    return hashlib.sha1(rounded.encode()).hexdigest()[:16]


def simulate_route(start_lat: float, start_lon: float, end_lat: float, end_lon: float,
                    osrm_url: str = DEFAULT_OSRM_URL, overpass_url: str = OVERPASS_URL,
                    cache_dir: str = SIM_CACHE_DIR, use_cache: bool = True) -> dict:
    """End-to-end: OSRM route -> Overpass obstacles -> loss trace. Disk-cached by rounded endpoints.

    Returns {"trace": DataFrame(timestamp, lossTime, lat, lon), "polyline": [(lat, lon), ...]}.
    """
    os.makedirs(cache_dir, exist_ok=True)
    key = _cache_key(start_lat, start_lon, end_lat, end_lon)
    cache_path = os.path.join(cache_dir, f"{key}.json")

    if use_cache and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        return {
            "trace": pd.DataFrame(cached["trace"], columns=["timestamp", "lossTime", "lat", "lon"]),
            "polyline": [tuple(p) for p in cached["polyline"]],
        }

    route = fetch_route(start_lat, start_lon, end_lat, end_lon, osrm_url=osrm_url)
    # overpass-client.tsx:99-104 builds its even/odd node lists from
    # `segments.map(s => s.begin_node)` -- one entry per segment, which is the route's
    # node list MINUS its very last node (the last node is only ever an end_node, never
    # a begin_node). `route.node_ids` is the full N+1-node list; drop the last one to
    # match exactly (previously the full list was passed, a byte-level deviation from
    # the original -- harmless in practice since it can only ADD candidate ways to the
    # Overpass route-recognition sets, never drop one the original found, but fixed for
    # fidelity since this function is meant to be a faithful port).
    tunnels, crossings = fetch_overpass_obstacles(route.node_ids[:-1], overpass_url=overpass_url)
    segments = compute_obstacle_loss(route.segments, tunnels, crossings)
    trace = segments_to_trace(segments)
    polyline = [(lat, lon) for lon, lat in route.geometry]  # flip to (lat, lon) for Leaflet

    with open(cache_path, "w") as f:
        json.dump({"trace": trace.to_dict(orient="records"), "polyline": [list(p) for p in polyline]}, f)

    return {"trace": trace, "polyline": polyline}


if __name__ == "__main__":
    import sys

    lat1, lon1, lat2, lon2 = 52.27, 8.05, 52.10, 9.35  # Osnabrück-ish -> Hannover-ish, dev smoke test
    result = simulate_route(lat1, lon1, lat2, lon2, osrm_url=DEV_PUBLIC_OSRM_URL, use_cache=False)
    print(f"polyline points: {len(result['polyline'])}")
    print(f"loss events: {len(result['trace'])}")
    print(result["trace"].head())
