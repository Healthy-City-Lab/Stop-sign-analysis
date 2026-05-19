#!/usr/bin/env python3
from __future__ import annotations
"""
05_map_matching.py
==================
Map-matches GPS traces to OSM road network using the Leuven HMM library.
Produces per-participant CSVs with matched OSM way IDs, road names,
and posted speed limits merged back onto the 12.5 Hz time series.

Dependencies (in addition to requirements.txt):
    pip install leuvenmapmatching

Input:  GPS_DIR/ (*_gps_pipeline.parquet)
        MERGED_DIR/ (*_merged_12p5hz.csv)
        ALBERTA_ROADS, ONTARIO_ROADS, SASK_ROADS  (.pkl)
Output: MAPMATCH_DIR/ (*_merged_12p5hz_with_mapmatch.csv)
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    GPS_DIR, MERGED_DIR, MAPMATCH_DIR,
    ALBERTA_ROADS, ONTARIO_ROADS, SASK_ROADS,
)
# ─────────────────────────────────────────────────────────────────────────────

import argparse as _ap
def _parse_pid_arg():
    p = _ap.ArgumentParser(add_help=False)
    p.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None,
                   metavar="PID",
                   help="Process only these participant IDs (e.g. --pid C101 C108). "
                        "Default: all participants found on disk.")
    args, _ = p.parse_known_args()
    return set(args.pids) if args.pids else None
_PID_FILTER = _parse_pid_arg()

def _pid_match(pid_str):
    """Return True if this participant should be processed."""
    if _PID_FILTER is None:
        return True
    return any(pid_str.upper().startswith(p.upper()) or p.upper() in pid_str.upper()
               for p in _PID_FILTER)



import ast
import math
import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)

from leuvenmapmatching.map.inmem import InMemMap
from leuvenmapmatching.matcher.distance import DistanceMatcher


@dataclass
class CFG:
    gps_parquet_dir:      Path = GPS_DIR
    gps_parquet_glob:     str  = "*_gps_pipeline.parquet"

    merged_12hz_dir:      Path = MERGED_DIR
    merged_12hz_glob:     str  = "*_merged_12p5hz.csv"

    alberta_roads_pkl:    Path = ALBERTA_ROADS
    ontario_roads_pkl:    Path = ONTARIO_ROADS
    saskatchewan_roads_pkl: Path = SASK_ROADS

    output_dir:           Path = MAPMATCH_DIR.parent
    save_merge_back: bool = True

    # trip splitting
    trip_gap_s: float = 180.0

    # GPS cleaning
    min_points_per_trip: int = 5
    max_jump_m: float = 250.0
    min_lat: float = 40.0
    max_lat: float = 70.0
    min_lon: float = -150.0
    max_lon: float = -50.0

    # local road subset
    trip_bbox_buffer_deg: float = 0.01
    min_local_roads: int = 20
    max_local_roads_warn: int = 50000

    # Leuven
    max_dist_init_m: float = 30.0
    max_dist_m: float = 40.0
    min_prob_norm: float = 0.001
    non_emitting_states: bool = True
    obs_noise_m: float = 20.0
    dist_noise_m: float = 20.0
    max_lattice_width: int = 5
    only_edges: bool = True

    # merge-back
    merge_back_tolerance_s: float = 3.0

    # map-match validity threshold
    mm_valid_threshold_m: float = 40.0

    # None = run all participants
    participant_whitelist: Optional[list[str]] = None

    # region heuristics
    alberta_bbox: tuple[float, float, float, float] = (48.0, 60.5, -120.0, -109.0)
    ontario_bbox: tuple[float, float, float, float] = (41.0, 57.5, -95.5, -74.0)
    sask_bbox: tuple[float, float, float, float] = (48.5, 60.5, -110.5, -101.0)


CFG_ = CFG()

CFG_.output_dir.mkdir(parents=True, exist_ok=True)
(CFG_.output_dir / "gps_mapmatched_csv").mkdir(parents=True, exist_ok=True)
(CFG_.output_dir / "logs").mkdir(parents=True, exist_ok=True)
if CFG_.save_merge_back:
    (CFG_.output_dir / "merged_12p5hz_with_mapmatch").mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(msg, flush=True)


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    R = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def safe_literal_geometry(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return x
    if pd.isna(x):
        return None
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return None
    return None


def canonical_maxspeed_kmh(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.integer, np.floating)):
        v = float(val)
        return v if np.isfinite(v) else np.nan

    s = str(val).strip().lower()
    if not s:
        return np.nan

    s = s.replace("km/h", "").replace("kph", "").strip()

    if ";" in s:
        vals = []
        for part in s.split(";"):
            part = part.strip().replace("mph", "").strip()
            try:
                vals.append(float(part))
            except Exception:
                pass
        return float(min(vals)) if vals else np.nan

    if "mph" in s:
        try:
            return float(s.replace("mph", "").strip()) * 1.60934
        except Exception:
            return np.nan

    try:
        return float(s)
    except Exception:
        return np.nan


def find_first_existing(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def participant_from_path(path: Path) -> str:
    return path.stem.split("_")[0]


def normalize_gps_columns(df: pd.DataFrame) -> pd.DataFrame:
    time_col = find_first_existing(df, [
        "hawkUtcTime", "utc_datetime", "timestamp", "time", "datetime", "hawkUtcTime_ms"
    ])
    lat_col = find_first_existing(df, ["lat", "latitude", "gps_lat"])
    lon_col = find_first_existing(df, ["lon", "longitude", "gps_lon"])
    speed_col = find_first_existing(df, ["speed", "speed_kmh", "gps_speed"])

    if time_col is None or lat_col is None or lon_col is None:
        raise ValueError(f"Missing required columns. Found: {list(df.columns)}")

    out = pd.DataFrame()

    if time_col == "hawkUtcTime_ms":
        out["hawkUtcTime"] = pd.to_datetime(df[time_col], unit="ms", utc=True, errors="coerce")
    else:
        out["hawkUtcTime"] = pd.to_datetime(df[time_col], utc=True, errors="coerce")

    out["lat"] = pd.to_numeric(df[lat_col], errors="coerce")
    out["lon"] = pd.to_numeric(df[lon_col], errors="coerce")
    out["speed"] = pd.to_numeric(df[speed_col], errors="coerce") if speed_col else np.nan

    return out


def clean_gps(df: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["hawkUtcTime", "lat", "lon"])

    df = df[
        df["lat"].between(cfg.min_lat, cfg.max_lat) &
        df["lon"].between(cfg.min_lon, cfg.max_lon)
    ].copy()

    df = df.sort_values("hawkUtcTime").drop_duplicates(subset=["hawkUtcTime"], keep="first")
    df.reset_index(drop=True, inplace=True)

    if df.empty:
        return df

    df["dt"] = df["hawkUtcTime"].diff().dt.total_seconds()

    if len(df) > 1:
        jumps = [np.nan]
        for i in range(1, len(df)):
            jumps.append(haversine_m(
                df.iloc[i - 1]["lat"], df.iloc[i - 1]["lon"],
                df.iloc[i]["lat"], df.iloc[i]["lon"]
            ))
        df["jump_m"] = jumps

        bad_jump = (df["jump_m"] > cfg.max_jump_m) & (df["dt"] <= 5)
        df = df[~bad_jump].copy()

    df = df.sort_values("hawkUtcTime").reset_index(drop=True)
    return df


def add_trip_id(df: pd.DataFrame, trip_gap_s: float) -> pd.DataFrame:
    df = df.copy()
    dt = df["hawkUtcTime"].diff().dt.total_seconds().fillna(0)
    df["trip_id"] = (dt > trip_gap_s).cumsum().astype(int)
    return df


def pick_region_from_points(df: pd.DataFrame, cfg: CFG) -> str:
    lat = float(df["lat"].median())
    lon = float(df["lon"].median())

    def in_bbox(lat_, lon_, bbox):
        min_lat, max_lat, min_lon, max_lon = bbox
        return min_lat <= lat_ <= max_lat and min_lon <= lon_ <= max_lon

    if in_bbox(lat, lon, cfg.alberta_bbox):
        return "alberta"
    if in_bbox(lat, lon, cfg.ontario_bbox):
        return "ontario"
    if in_bbox(lat, lon, cfg.sask_bbox):
        return "saskatchewan"
    return "unknown"


def load_roads_df(pkl_path: Path) -> pd.DataFrame:
    roads = pd.read_pickle(pkl_path).copy()

    roads["osm_id"] = pd.to_numeric(roads["osm_id"], errors="coerce")
    roads = roads.dropna(subset=["osm_id", "geometry"]).copy()
    roads["osm_id"] = roads["osm_id"].astype(int)

    roads["geometry"] = roads["geometry"].apply(safe_literal_geometry)
    roads = roads[roads["geometry"].notna()].copy()

    def is_valid_geom(g):
        return isinstance(g, (list, tuple)) and len(g) >= 2

    roads = roads[roads["geometry"].apply(is_valid_geom)].copy()

    if "name" not in roads.columns:
        roads["name"] = np.nan
    if "maxspeed" not in roads.columns:
        roads["maxspeed"] = np.nan

    roads["road_name"] = roads["name"].astype(str).replace("nan", "")
    roads["maxspeed_kmh"] = roads["maxspeed"].apply(canonical_maxspeed_kmh)

    def compute_bbox(geom):
        xs = [p[0] for p in geom]
        ys = [p[1] for p in geom]
        return min(xs), min(ys), max(xs), max(ys)

    bboxes = roads["geometry"].apply(compute_bbox)
    roads["min_lon"] = bboxes.apply(lambda x: x[0])
    roads["min_lat"] = bboxes.apply(lambda x: x[1])
    roads["max_lon"] = bboxes.apply(lambda x: x[2])
    roads["max_lat"] = bboxes.apply(lambda x: x[3])

    return roads[[
        "osm_id", "geometry", "road_name", "maxspeed_kmh",
        "min_lon", "min_lat", "max_lon", "max_lat"
    ]].copy()


def subset_roads_for_trip(trip_df: pd.DataFrame, roads_df: pd.DataFrame, buffer_deg: float) -> pd.DataFrame:
    min_lat = trip_df["lat"].min() - buffer_deg
    max_lat = trip_df["lat"].max() + buffer_deg
    min_lon = trip_df["lon"].min() - buffer_deg
    max_lon = trip_df["lon"].max() + buffer_deg

    local = roads_df[
        (roads_df["max_lon"] >= min_lon) &
        (roads_df["min_lon"] <= max_lon) &
        (roads_df["max_lat"] >= min_lat) &
        (roads_df["min_lat"] <= max_lat)
    ].copy()

    return local


def build_local_graph(local_roads_df: pd.DataFrame, graph_name: str) -> InMemMap:
    graph = InMemMap(
        name=graph_name,
        use_latlon=True,
        use_rtree=True,
        index_edges=True,
    )

    node_counter = 0
    coord_to_node = {}

    def get_node_id(lon: float, lat: float) -> int:
        nonlocal node_counter
        key = (round(lon, 7), round(lat, 7))
        if key not in coord_to_node:
            node_id = node_counter
            coord_to_node[key] = node_id
            graph.add_node(node_id, (lat, lon))
            node_counter += 1
        return coord_to_node[key]

    edge_seen = set()

    for row in local_roads_df.itertuples(index=False):
        geom = row.geometry
        pts = []
        for p in geom:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                lon, lat = float(p[0]), float(p[1])
                pts.append((lon, lat))

        if len(pts) < 2:
            continue

        for i in range(len(pts) - 1):
            lon1, lat1 = pts[i]
            lon2, lat2 = pts[i + 1]
            n1 = get_node_id(lon1, lat1)
            n2 = get_node_id(lon2, lat2)
            if n1 == n2:
                continue

            if (n1, n2) not in edge_seen:
                graph.add_edge(n1, n2)
                edge_seen.add((n1, n2))
            if (n2, n1) not in edge_seen:
                graph.add_edge(n2, n1)
                edge_seen.add((n2, n1))

    return graph


def nearest_way_from_point(lat: float, lon: float, roads_df: pd.DataFrame):
    if roads_df.empty:
        return None, np.nan, np.nan, "", np.nan, np.nan

    px, py = lon, lat
    best = None
    best_deg = np.inf
    best_qx = np.nan
    best_qy = np.nan

    for row in roads_df.itertuples(index=False):
        geom = row.geometry
        for i in range(len(geom) - 1):
            ax, ay = float(geom[i][0]), float(geom[i][1])
            bx, by = float(geom[i + 1][0]), float(geom[i + 1][1])

            dx, dy = bx - ax, by - ay
            if dx == 0 and dy == 0:
                qx, qy = ax, ay
                ddeg = math.hypot(px - qx, py - qy)
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
                t = max(0.0, min(1.0, t))
                qx = ax + t * dx
                qy = ay + t * dy
                ddeg = math.hypot(px - qx, py - qy)

            if ddeg < best_deg:
                best_deg = ddeg
                best = row
                best_qx = qx
                best_qy = qy

    if best is None:
        return None, np.nan, np.nan, "", np.nan, np.nan

    return (
        int(best.osm_id),
        float(best_qy),
        float(best_qx),
        str(best.road_name),
        float(best.maxspeed_kmh) if pd.notna(best.maxspeed_kmh) else np.nan,
        float(best_deg * 111000.0),
    )


def match_trip(trip_df: pd.DataFrame, local_roads_df: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    trip_df = trip_df.sort_values("hawkUtcTime").reset_index(drop=True).copy()
    if len(trip_df) < cfg.min_points_per_trip or local_roads_df.empty:
        return pd.DataFrame()

    graph = build_local_graph(local_roads_df, f"trip_{int(trip_df['trip_id'].iloc[0])}")
    path = [(float(r.lat), float(r.lon)) for r in trip_df.itertuples(index=False)]

    matcher = DistanceMatcher(
        graph,
        max_dist_init=cfg.max_dist_init_m,
        max_dist=cfg.max_dist_m,
        obs_noise=cfg.obs_noise_m,
        dist_noise=cfg.dist_noise_m,
        min_prob_norm=cfg.min_prob_norm,
        non_emitting_states=cfg.non_emitting_states,
        max_lattice_width=cfg.max_lattice_width,
        only_edges=cfg.only_edges,
    )

    try:
        matcher.match(path)
    except Exception as e:
        log(f"    Trip {int(trip_df['trip_id'].iloc[0])} failed: {e}")
        return pd.DataFrame()

    rows = []
    for row in trip_df.itertuples(index=False):
        matched_osm_id, matched_lat, matched_lon, road_name, maxspeed_kmh, match_dist_m = nearest_way_from_point(
            float(row.lat), float(row.lon), local_roads_df
        )

        mm_valid = pd.notna(match_dist_m) and (float(match_dist_m) <= cfg.mm_valid_threshold_m)

        rows.append({
            "hawkUtcTime": row.hawkUtcTime,
            "trip_id": int(row.trip_id),
            "lat": float(row.lat),
            "lon": float(row.lon),
            "speed": row.speed,
            "matched_osm_id": matched_osm_id,
            "matched_lat": matched_lat,
            "matched_lon": matched_lon,
            "match_dist_m": match_dist_m,
            "mm_valid": bool(mm_valid),
            "road_name": road_name,
            "maxspeed_kmh": maxspeed_kmh,
        })

    return pd.DataFrame(rows)


def merge_back_to_12hz(mm_df: pd.DataFrame, merged_csv_path: Path, out_csv_path: Path, tolerance_s: float, cfg: CFG) -> None:
    merged = pd.read_csv(merged_csv_path, low_memory=False)
    merged["hawkUtcTime"] = pd.to_datetime(merged["hawkUtcTime"], utc=True, errors="coerce")
    merged = merged.sort_values("hawkUtcTime").reset_index(drop=True)

    mm = mm_df.copy()
    mm["hawkUtcTime"] = pd.to_datetime(mm["hawkUtcTime"], utc=True, errors="coerce")
    mm = mm.sort_values("hawkUtcTime").reset_index(drop=True)

    keep_cols = [
        "hawkUtcTime",
        "trip_id",
        "matched_osm_id",
        "matched_lat",
        "matched_lon",
        "match_dist_m",
        "mm_valid",
        "road_name",
        "maxspeed_kmh",
    ]
    mm = mm[keep_cols].copy()

    merged2 = pd.merge_asof(
        merged,
        mm,
        on="hawkUtcTime",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=tolerance_s),
        suffixes=("", "_mm")
    )

    if "trip_id_mm" in merged2.columns:
        if "trip_id" in merged.columns:
            merged2.drop(columns=["trip_id_mm"], inplace=True)
        else:
            merged2.rename(columns={"trip_id_mm": "trip_id"}, inplace=True)

    # ensure mm_valid exists and is consistent
    if "mm_valid" not in merged2.columns:
        merged2["mm_valid"] = False

    merged2["mm_valid"] = merged2["mm_valid"].fillna(False).astype(bool)

    # extra safety: invalidate rows with missing or too-large distance
    merged2.loc[
        merged2["match_dist_m"].isna() |
        (pd.to_numeric(merged2["match_dist_m"], errors="coerce") > cfg.mm_valid_threshold_m),
        "mm_valid"
    ] = False

    merged2.to_csv(out_csv_path, index=False)


def summarize_matches(mm_df: pd.DataFrame, pid: str, cfg: CFG) -> None:
    total = len(mm_df)
    matched = mm_df["matched_osm_id"].notna().sum()
    valid = mm_df["mm_valid"].sum()

    d = pd.to_numeric(mm_df["match_dist_m"], errors="coerce")
    summary = {
        "participant_id": pid,
        "rows": total,
        "matched_rows": int(matched),
        "matched_pct": float(100.0 * matched / total) if total else np.nan,
        "valid_rows": int(valid),
        "valid_pct": float(100.0 * valid / total) if total else np.nan,
        "dist_median": float(d.median()) if len(d.dropna()) else np.nan,
        "dist_p90": float(d.quantile(0.90)) if len(d.dropna()) else np.nan,
        "dist_p95": float(d.quantile(0.95)) if len(d.dropna()) else np.nan,
        "dist_p99": float(d.quantile(0.99)) if len(d.dropna()) else np.nan,
        "dist_max": float(d.max()) if len(d.dropna()) else np.nan,
    }

    out_path = cfg.output_dir / "logs" / f"{pid}_mapmatch_summary.csv"
    pd.DataFrame([summary]).to_csv(out_path, index=False)


def run_one_participant(gps_path: Path, roads_lookup: dict[str, pd.DataFrame], cfg: CFG) -> None:
    pid = participant_from_path(gps_path)

    if cfg.participant_whitelist and pid not in cfg.participant_whitelist:
        return

    log("=" * 80)
    log(f"Participant: {pid}")
    log(f"GPS parquet: {gps_path}")

    gps_raw = pd.read_parquet(gps_path)
    gps = normalize_gps_columns(gps_raw)
    gps = clean_gps(gps, cfg)

    if gps.empty:
        log("  No usable GPS rows after cleaning.")
        return

    gps = add_trip_id(gps, cfg.trip_gap_s)
    region = pick_region_from_points(gps, cfg)

    if region not in roads_lookup:
        log(f"  Region '{region}' not available. Skipping.")
        return

    roads_df = roads_lookup[region]

    log(f"  Region chosen: {region}")
    log(f"  GPS rows after cleaning: {len(gps):,}")
    log(f"  Trips: {gps['trip_id'].nunique()}")

    mm_parts = []
    trip_groups = gps.groupby("trip_id", sort=True)

    for trip_id, trip_df in tqdm(trip_groups, total=gps["trip_id"].nunique(), desc=f"Matching {pid}"):
        if len(trip_df) < cfg.min_points_per_trip:
            continue

        local_roads = subset_roads_for_trip(trip_df, roads_df, cfg.trip_bbox_buffer_deg)

        if len(local_roads) < cfg.min_local_roads:
            continue

        if len(local_roads) > cfg.max_local_roads_warn:
            log(f"  Warning: trip {trip_id} has large local road subset: {len(local_roads):,}")

        mm_trip = match_trip(trip_df, local_roads, cfg)
        if not mm_trip.empty:
            mm_parts.append(mm_trip)

    if not mm_parts:
        log("  No successful trip matches.")
        return

    mm_df = pd.concat(mm_parts, ignore_index=True)
    mm_df.insert(0, "participant_id", pid)
    mm_df["region"] = region

    out_mm_csv = cfg.output_dir / "gps_mapmatched_csv" / f"{pid}_gps_mapmatched.csv"
    mm_df.to_csv(out_mm_csv, index=False)
    log(f"  Saved GPS mapmatched CSV: {out_mm_csv}")

    summarize_matches(mm_df, pid, cfg)

    if cfg.save_merge_back:
        merged_candidates = sorted(cfg.merged_12hz_dir.glob(f"{pid}*_merged_12p5hz.csv"))
        if merged_candidates:
            out_merged = cfg.output_dir / "merged_12p5hz_with_mapmatch" / f"{pid}_merged_12p5hz_with_mapmatch.csv"
            merge_back_to_12hz(mm_df, merged_candidates[0], out_merged, cfg.merge_back_tolerance_s, cfg)
            log(f"  Saved merged 12.5 Hz + mapmatch CSV: {out_merged}")
        else:
            log(f"  No merged 12.5 Hz CSV found for {pid}; skipping merge-back.")


def main():
    cfg = CFG_

    log("Loading road PKLs...")
    roads_lookup = {}

    if cfg.alberta_roads_pkl.exists():
        log(f"Loading Alberta roads: {cfg.alberta_roads_pkl}")
        roads_lookup["alberta"] = load_roads_df(cfg.alberta_roads_pkl)

    if cfg.ontario_roads_pkl.exists():
        log(f"Loading Ontario roads: {cfg.ontario_roads_pkl}")
        roads_lookup["ontario"] = load_roads_df(cfg.ontario_roads_pkl)

    if cfg.saskatchewan_roads_pkl.exists():
        log(f"Loading Saskatchewan roads: {cfg.saskatchewan_roads_pkl}")
        roads_lookup["saskatchewan"] = load_roads_df(cfg.saskatchewan_roads_pkl)

    if not roads_lookup:
        raise RuntimeError("No road PKLs loaded.")

    gps_files = sorted(cfg.gps_parquet_dir.glob(cfg.gps_parquet_glob))
    gps_files = [f for f in gps_files if _pid_match(f.name.split('_')[0])]
    if not gps_files:
        raise RuntimeError(f"No GPS parquet files found in {cfg.gps_parquet_dir}")

    log(f"Found {len(gps_files)} GPS parquet files")

    for gps_path in gps_files:
        try:
            run_one_participant(gps_path, roads_lookup, cfg)
        except Exception as e:
            log(f"ERROR for {gps_path.name}: {e}")

    log("Done.")


if __name__ == "__main__":
    main()