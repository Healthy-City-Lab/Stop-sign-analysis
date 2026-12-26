#!/usr/bin/env python3
from __future__ import annotations
"""
06_associate_stop_signs.py
Direction-aware stop sign encounter detection.
Input:  MAPMATCH_DIR/
Output: STOPS_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    MAPMATCH_DIR,
    STOPS_DIR,
    STOP_SIGNS_PKL,
    ALBERTA_ROADS,
    ONTARIO_ROADS,
    SASK_ROADS,
)
# ─────────────────────────────────────────────────────────────────────────────

import argparse as _ap
def _parse_pid_arg():
    p = _ap.ArgumentParser(add_help=False)
    p.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None,
                   metavar="PID",
                   help="Process only these participant IDs (e.g. --pid C001 C002). "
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

"""
STEP 3 v5-style + consolidation: Direction-aware Stop Sign Encounter Detection
Adapted for the new Leuven map-matched merged 12.5 Hz files.

Input:
  MAPMATCH_DIR/*.csv

Output:
  STOPS_DIR/*.csv

This version follows the old v5 logic and adds a consolidation pass for 12.5 Hz data:
  - stop_signs_relinked_v3.pkl
  - province-specific road lookups
  - node->way expansion
  - same-road-name cross-street filtering
  - <= 10 m proximity
  - vehicle heading must face the sign (<= 90 deg)
  - direction tag / road-bearing filter (45 deg tolerance)
  - initial encounter IDs by sign-change + position-gap
  - NEW: merge fragmented adjacent encounter blocks for the same stop sign within small gaps
"""


import gc
import logging
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

GPS_DIR  = MAPMATCH_DIR
GPS_GLOB = "*_merged_12p5hz_with_mapmatch.csv"

STOP_SIGNS_PKL_ = STOP_SIGNS_PKL

ALBERTA_ROADS_PKL = ALBERTA_ROADS
ONTARIO_ROADS_PKL = ONTARIO_ROADS
SASKATCHEWAN_ROADS_PKL = SASK_ROADS

OUTPUT_DIR = STOPS_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = OUTPUT_DIR / ".checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = OUTPUT_DIR / "step3_v5_newpipeline.log"

APPROACH_DIST_M = 10.0
MAX_ANGLE_DIFF = 90.0
DIR_TOLERANCE = 45.0

# Only use rows with valid map-matching if available.
REQUIRE_MM_VALID = True

# NEW: consolidation parameters for 12.5 Hz fragmentation
# Merge adjacent encounter blocks when:
#   same trip_id
#   same ss_osm_id
#   and small gap in rows/time/space
MERGE_MAX_ROW_GAP = 25          # about 2 sec at 12.5 Hz
MERGE_MAX_TIME_GAP_S = 2.5
MERGE_MAX_SPATIAL_GAP_M = 20.0

# Set to e.g. {"C001"} for testing.
PARTICIPANT_WHITELIST = None

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
log = logging.getLogger(__name__)


# ============================================================
# GEOMETRY
# ============================================================

def haversine_m_vec(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.asin(math.sqrt(max(0.0, min(1.0, a))))


def bearing_between(lon1, lat1, lon2, lat2) -> float:
    lat1r, lat2r = np.radians(lat1), np.radians(lat2)
    dlam = np.radians(lon2 - lon1)
    x = np.sin(dlam) * np.cos(lat2r)
    y = np.cos(lat1r) * np.sin(lat2r) - np.sin(lat1r) * np.cos(lat2r) * np.cos(dlam)
    return float((np.degrees(np.arctan2(x, y)) + 360) % 360)


def angle_diff(a: float, b: float) -> float:
    d = abs(float(a) - float(b)) % 360
    return d if d <= 180 else 360 - d


def way_bearing_from_geometry(geometry) -> float | None:
    try:
        coords = list(geometry)
        if len(coords) < 2:
            return None
        lon1, lat1 = coords[0]
        lon2, lat2 = coords[-1]
        return bearing_between(lon1, lat1, lon2, lat2)
    except Exception:
        return None


def direction_tag_to_mode(tag) -> str:
    if pd.isna(tag) or tag == "":
        return "unknown"
    t = str(tag).strip().lower()
    if t == "forward":
        return "forward"
    if t == "backward":
        return "backward"
    if t in ("both", "yes"):
        return "both"
    return f"compass:{tag}"


def direction_passes(vehicle_bearing: float, way_bearing: float | None, dir_mode: str) -> bool:
    if dir_mode == "unknown" or way_bearing is None:
        return True
    if dir_mode == "both":
        return True
    if dir_mode == "forward":
        return angle_diff(vehicle_bearing, way_bearing) <= DIR_TOLERANCE
    if dir_mode == "backward":
        opp = (way_bearing + 180) % 360
        return angle_diff(vehicle_bearing, opp) <= DIR_TOLERANCE
    if dir_mode.startswith("compass:"):
        raw = dir_mode.split(":", 1)[1]
        compass = {
            "n": 0, "ne": 45, "e": 90, "se": 135,
            "s": 180, "sw": 225, "w": 270, "nw": 315
        }
        key = raw.strip().lower()
        if key in compass:
            return angle_diff(vehicle_bearing, compass[key]) <= DIR_TOLERANCE
        try:
            return angle_diff(vehicle_bearing, float(raw)) <= DIR_TOLERANCE
        except ValueError:
            pass
        for p in [p.strip().lower() for p in key.replace(";", " ").split()]:
            if p in compass and angle_diff(vehicle_bearing, compass[p]) <= DIR_TOLERANCE:
                return True
        return False
    return True


# ============================================================
# ROAD LOOKUPS
# ============================================================

def build_road_lookups(roads_pkl: Path, region: str):
    node_to_ways: dict[int, set[int]] = {}
    way_bearing: dict[int, float] = {}
    way_name: dict[int, str] = {}

    log.info("  Building road lookups for %s …", region)

    if not roads_pkl.exists():
        log.warning("  %s not found — skipping %s.", roads_pkl.name, region)
        return {}, {}, {}

    roads = pd.read_pickle(roads_pkl)

    for _, row in roads.iterrows():
        try:
            way_id = int(row["osm_id"])
        except Exception:
            continue

        geometry = row.get("geometry")
        way_nodes = row.get("way_nodes")
        name = row.get("name")

        if pd.notna(name) and str(name).strip():
            way_name[way_id] = str(name).strip().lower()

        brng = way_bearing_from_geometry(geometry) if geometry is not None else None
        if brng is not None:
            way_bearing[way_id] = brng

        if way_nodes is not None:
            for node in way_nodes:
                try:
                    nid = int(node)
                except Exception:
                    continue
                node_to_ways.setdefault(nid, set()).add(way_id)

    log.info(
        "    %d nodes | %d way bearings | %d named ways",
        len(node_to_ways), len(way_bearing), len(way_name)
    )
    return node_to_ways, way_bearing, way_name


# ============================================================
# STOP SIGN INDEX
# ============================================================

class StopSignIndex:
    def __init__(
        self,
        stops: pd.DataFrame,
        node_to_ways_ab: dict, way_bearing_ab: dict, way_name_ab: dict,
        node_to_ways_on: dict, way_bearing_on: dict, way_name_on: dict,
        node_to_ways_sk: dict, way_bearing_sk: dict, way_name_sk: dict,
    ):
        log.info("Building stop sign index …")
        stops = stops.copy().reset_index(drop=True)

        way_sets = []
        way_bearings = []
        dir_modes = []
        cross_filtered = 0

        for _, row in stops.iterrows():
            osm_node = row.get("osm_id")
            primary = row.get("way_id")
            region = row.get("region", "")
            dir_tag = row.get("tag_direction")

            if region == "alberta":
                n2w, wb, wn = node_to_ways_ab, way_bearing_ab, way_name_ab
            elif region == "ontario":
                n2w, wb, wn = node_to_ways_on, way_bearing_on, way_name_on
            elif region == "saskatchewan":
                n2w, wb, wn = node_to_ways_sk, way_bearing_sk, way_name_sk
            else:
                n2w, wb, wn = {}, {}, {}

            primary_id = int(float(primary)) if pd.notna(primary) else None
            primary_name = wn.get(primary_id) if primary_id is not None else None

            wset = set()
            if primary_id is not None:
                wset.add(primary_id)

            if pd.notna(osm_node):
                try:
                    node_id = int(float(osm_node))
                except Exception:
                    node_id = None
                if node_id is not None:
                    for neighbor_id in n2w.get(node_id, set()):
                        if neighbor_id == primary_id:
                            wset.add(neighbor_id)
                            continue
                        neighbor_name = wn.get(neighbor_id)
                        if primary_name is None or neighbor_name == primary_name:
                            wset.add(neighbor_id)
                        else:
                            cross_filtered += 1

            way_sets.append(wset)

            brng = wb.get(primary_id) if primary_id is not None else None
            if brng is None:
                for wid in wset:
                    brng = wb.get(wid)
                    if brng is not None:
                        break
            way_bearings.append(brng)
            dir_modes.append(direction_tag_to_mode(dir_tag))

        stops["way_set"] = way_sets
        stops["way_bearing"] = way_bearings
        stops["dir_mode"] = dir_modes

        expanded = sum(1 for ws in way_sets if len(ws) > 1)
        log.info(
            "  %d signs | %d expanded | %d with bearings | %d cross-street excluded",
            len(stops),
            expanded,
            sum(1 for b in way_bearings if b is not None),
            cross_filtered,
        )
        log.info("  Direction modes:\n%s", pd.Series(dir_modes).value_counts().to_string())

        self.stops = stops
        self.way_to_signs: dict[int, list[int]] = {}
        for i, wset in enumerate(way_sets):
            for wid in wset:
                self.way_to_signs.setdefault(wid, []).append(i)

        self.lats = pd.to_numeric(stops["lat"], errors="coerce").values.astype(np.float64)
        self.lons = pd.to_numeric(stops["lon"], errors="coerce").values.astype(np.float64)
        log.info("  %d unique way_ids in index.", len(self.way_to_signs))

    def candidates_for_way(self, way_id: int) -> list[int]:
        return self.way_to_signs.get(int(way_id), [])


# ============================================================
# INPUT HELPERS
# ============================================================

def participant_id_from_file(fp: Path) -> str:
    return fp.name.split("_")[0]


def detect_file_regions(df: pd.DataFrame) -> set[str]:
    regions = set()
    if "region" in df.columns:
        vals = df["region"].dropna().astype(str).str.lower().unique().tolist()
        regions.update(v for v in vals if v in {"alberta", "ontario", "saskatchewan"})
    if regions:
        return regions

    lat = pd.to_numeric(df["lat"], errors="coerce")
    lon = pd.to_numeric(df["lon"], errors="coerce")
    lat_med = float(lat.median())
    lon_med = float(lon.median())

    if 48.0 <= lat_med <= 60.5 and -120.0 <= lon_med <= -109.0:
        regions.add("alberta")
    elif 41.0 <= lat_med <= 57.5 and -95.5 <= lon_med <= -74.0:
        regions.add("ontario")
    elif 48.5 <= lat_med <= 60.5 and -110.5 <= lon_med <= -101.0:
        regions.add("saskatchewan")
    return regions


def choose_bearing_column(df: pd.DataFrame) -> str | None:
    for c in ["bearing", "angle", "heading", "gps_heading_deg"]:
        if c in df.columns:
            return c
    return None


# ============================================================
# DETECTION
# ============================================================

def process_df(df: pd.DataFrame, idx: StopSignIndex) -> pd.DataFrame:
    df = df.copy()

    df["hawkUtcTime"] = pd.to_datetime(
        df["hawkUtcTime"],
        utc=True,
        format="mixed",
        errors="coerce",
    )
    df = df.dropna(subset=["hawkUtcTime"]).copy()

    if "trip_id" not in df.columns:
        raise ValueError("Input file missing trip_id")
    df["trip_id"] = pd.to_numeric(df["trip_id"], errors="coerce")
    df = df.dropna(subset=["trip_id"]).copy()
    df["trip_id"] = df["trip_id"].astype(np.int64)

    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["matched_osm_id"] = pd.to_numeric(df.get("matched_osm_id"), errors="coerce")

    if "mm_valid" not in df.columns:
        df["mm_valid"] = False
    df["mm_valid"] = df["mm_valid"].fillna(False).astype(bool)

    df = df.sort_values(["trip_id", "hawkUtcTime"]).reset_index(drop=True)

    df["ss_encounter"] = False
    df["ss_osm_id"] = None
    df["ss_way_id"] = None
    df["ss_matched_way"] = None
    df["ss_dist_m"] = np.nan
    df["ss_lat"] = np.nan
    df["ss_lon"] = np.nan
    df["ss_direction"] = None
    df["ss_dir_mode"] = None
    df["ss_encounter_id"] = None
    df["ss_angle_diff"] = np.nan
    df["ss_link_method"] = None

    has_road = df["matched_osm_id"].notna()
    has_gps = df["lat"].notna() & df["lon"].notna()
    active = has_road & has_gps
    if REQUIRE_MM_VALID:
        active &= df["mm_valid"]

    if active.sum() == 0:
        return df

    bear_col = choose_bearing_column(df)

    road_ids = pd.to_numeric(
        df.loc[active, "matched_osm_id"], errors="coerce"
    ).dropna().astype(np.int64)

    for road_id, grp_idx in road_ids.groupby(road_ids).groups.items():
        candidates = idx.candidates_for_way(int(road_id))
        if not candidates:
            continue

        rows = df.loc[grp_idx]
        g_lats = rows["lat"].values.astype(np.float64)
        g_lons = rows["lon"].values.astype(np.float64)

        if bear_col is not None:
            g_bears = pd.to_numeric(rows[bear_col], errors="coerce").values
        else:
            g_bears = np.full(len(rows), np.nan)

        s_lats = idx.lats[candidates]
        s_lons = idx.lons[candidates]

        for gi, g_lat, g_lon, g_bear in zip(grp_idx, g_lats, g_lons, g_bears):
            dists = haversine_m_vec(g_lat, g_lon, s_lats, s_lons)
            within = np.where(dists <= APPROACH_DIST_M)[0]
            if len(within) == 0:
                continue

            best_local = within[np.argmin(dists[within])]
            best_si = candidates[best_local]
            dist = float(dists[best_local])
            s_lat = float(idx.lats[best_si])
            s_lon = float(idx.lons[best_si])
            s_row = idx.stops.iloc[best_si]
            way_brng = s_row["way_bearing"]
            dir_mode = s_row["dir_mode"]

            bear_to_sign = bearing_between(g_lon, g_lat, s_lon, s_lat)
            if not np.isnan(g_bear):
                adiff = angle_diff(float(g_bear), bear_to_sign)
                if adiff > MAX_ANGLE_DIFF:
                    continue
            else:
                adiff = np.nan

            if not np.isnan(g_bear) and not direction_passes(float(g_bear), way_brng, dir_mode):
                continue

            df.at[gi, "ss_encounter"] = True
            df.at[gi, "ss_osm_id"] = s_row.get("osm_id")
            df.at[gi, "ss_way_id"] = s_row.get("way_id")
            df.at[gi, "ss_matched_way"] = int(road_id)
            df.at[gi, "ss_dist_m"] = dist
            df.at[gi, "ss_lat"] = s_lat
            df.at[gi, "ss_lon"] = s_lon
            df.at[gi, "ss_direction"] = s_row.get("tag_direction")
            df.at[gi, "ss_dir_mode"] = dir_mode
            df.at[gi, "ss_angle_diff"] = adiff
            df.at[gi, "ss_link_method"] = s_row.get("link_method")

    return df


# ============================================================
# GROUPING: INITIAL + CONSOLIDATION
# ============================================================

def assign_initial_encounter_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Old v5 logic:
      one event = one continuous block of rows at same stop sign
      new event if sign changes OR there is a position gap
    """
    df = df.copy()
    df["ss_encounter_id"] = None

    df = df.sort_values(["trip_id", "hawkUtcTime"]).reset_index(drop=True)

    full_enc = (df["ss_encounter"] == True).values
    if full_enc.sum() == 0:
        return df

    full_osm = df["ss_osm_id"].values
    enc_positions = np.where(full_enc)[0]
    enc_osm = full_osm[enc_positions]

    sign_changed = np.concatenate([[True], enc_osm[1:] != enc_osm[:-1]])
    pos_gap = np.concatenate([[False], np.diff(enc_positions) > 1])

    new_event = sign_changed | pos_gap
    event_nums = np.cumsum(new_event)
    enc_ids = np.array([f"enc_{n:06d}" for n in event_nums], dtype=object)

    enc_id_col = np.full(len(df), None, dtype=object)
    enc_id_col[enc_positions] = enc_ids
    df["ss_encounter_id"] = enc_id_col

    return df


def consolidate_encounters(df: pd.DataFrame) -> pd.DataFrame:
    """
    New step for 12.5 Hz data:
    merge adjacent encounter blocks if they are:
      - same trip_id
      - same ss_osm_id
      - close in rows/time/space
    """
    df = df.copy()
    df = df.sort_values(["trip_id", "hawkUtcTime"]).reset_index(drop=True)

    enc = df[df["ss_encounter"] == True].copy()
    if enc.empty:
        return df

    blocks = []
    for enc_id, block in enc.groupby("ss_encounter_id", sort=False):
        if pd.isna(enc_id):
            continue
        blocks.append({
            "old_id": enc_id,
            "trip_id": int(block["trip_id"].iloc[0]),
            "ss_osm_id": block["ss_osm_id"].iloc[0],
            "start_idx": int(block.index.min()),
            "end_idx": int(block.index.max()),
            "start_time": block["hawkUtcTime"].iloc[0],
            "end_time": block["hawkUtcTime"].iloc[-1],
            "start_lat": float(pd.to_numeric(block["lat"], errors="coerce").iloc[0]),
            "start_lon": float(pd.to_numeric(block["lon"], errors="coerce").iloc[0]),
            "end_lat": float(pd.to_numeric(block["lat"], errors="coerce").iloc[-1]),
            "end_lon": float(pd.to_numeric(block["lon"], errors="coerce").iloc[-1]),
        })

    if not blocks:
        return df

    blocks_df = pd.DataFrame(blocks).sort_values(["trip_id", "start_idx"]).reset_index(drop=True)

    merged_group_ids = []
    current_group = 1
    merged_group_ids.append(current_group)

    for i in range(1, len(blocks_df)):
        prev = blocks_df.iloc[i - 1]
        cur = blocks_df.iloc[i]

        same_trip = prev["trip_id"] == cur["trip_id"]
        same_sign = prev["ss_osm_id"] == cur["ss_osm_id"]

        row_gap = int(cur["start_idx"] - prev["end_idx"] - 1)
        time_gap_s = (pd.Timestamp(cur["start_time"]) - pd.Timestamp(prev["end_time"])).total_seconds()
        spatial_gap_m = haversine_m(
            prev["end_lat"], prev["end_lon"],
            cur["start_lat"], cur["start_lon"]
        )

        should_merge = (
            same_trip
            and same_sign
            and (
                row_gap <= MERGE_MAX_ROW_GAP
                or time_gap_s <= MERGE_MAX_TIME_GAP_S
                or spatial_gap_m <= MERGE_MAX_SPATIAL_GAP_M
            )
        )

        if should_merge:
            merged_group_ids.append(current_group)
        else:
            current_group += 1
            merged_group_ids.append(current_group)

    blocks_df["merged_group"] = merged_group_ids

    old_to_new = {}
    for group_id, g in blocks_df.groupby("merged_group", sort=False):
        new_id = f"enc_{int(group_id):06d}"
        for old_id in g["old_id"].tolist():
            old_to_new[old_id] = new_id

    df.loc[df["ss_encounter"] == True, "ss_encounter_id"] = (
        df.loc[df["ss_encounter"] == True, "ss_encounter_id"].map(old_to_new)
    )

    return df


# ============================================================
# CHECKPOINTS
# ============================================================

def _done(fname: str) -> bool:
    out_name = fname.replace("_merged_12p5hz_with_mapmatch.csv", "_merged_12p5hz_with_mapmatch_stops_v5.csv")
    return (CHECKPOINT_DIR / f"{fname}.done").exists() and (OUTPUT_DIR / out_name).exists()


def _mark_done(fname: str) -> None:
    (CHECKPOINT_DIR / f"{fname}.done").touch()


def _mark_failed(fname: str, e: Exception) -> None:
    (CHECKPOINT_DIR / f"{fname}.failed").write_text(str(e))


# ============================================================
# MAIN FILE RUNNER
# ============================================================

def process_file(fp: Path, idx: StopSignIndex):
    log.info("\n%s\nProcessing: %s", "=" * 65, fp.name)

    if _done(fp.name):
        log.info("  ⏭ Already done.")
        return fp.name, True, "skipped"

    try:
        df = pd.read_csv(fp, low_memory=False)
        df = process_df(df, idx)
        df = assign_initial_encounter_ids(df)
        df = consolidate_encounters(df)

        out_name = fp.name.replace(
            "_merged_12p5hz_with_mapmatch.csv",
            "_merged_12p5hz_with_mapmatch_stops_v5.csv",
        )
        out_path = OUTPUT_DIR / out_name
        df.to_csv(out_path, index=False)

        enc_pts = int(df["ss_encounter"].sum())
        events = df.loc[df["ss_encounter"] == True, "ss_encounter_id"].nunique()

        log.info("  ✅ %d encounter pts | %d events", enc_pts, events)
        _mark_done(fp.name)
        return fp.name, True, f"{enc_pts} pts | {events} events"

    except Exception as e:
        _mark_failed(fp.name, e)
        log.exception("  ❌ Failed: %s", fp.name)
        return fp.name, False, str(e)


# ============================================================
# MAIN
# ============================================================

def main():
    log.info(
        "\n%s\nSTEP 3 v5-STYLE — DIRECTION-AWARE STOP SIGN DETECTION\n%s",
        "=" * 65, "=" * 65
    )
    log.info("GPS input     : %s", GPS_DIR)
    log.info("Approach dist : %sm", APPROACH_DIST_M)
    log.info("Max angle     : %s°", MAX_ANGLE_DIFF)
    log.info("Dir tolerance : %s°", DIR_TOLERANCE)
    log.info("Grouping      : sign-change + position-gap, then consolidation for 12.5 Hz")

    log.info("\nLoading stop signs …")
    stops = pd.read_pickle(STOP_SIGNS_PKL)
    log.info("  %d signs", len(stops))
    if "region" in stops.columns:
        log.info("  Regions: %s", stops["region"].fillna("unknown").value_counts().to_dict())

    files = sorted(GPS_DIR.glob(GPS_GLOB))
    files = [f for f in files if _pid_match(f.name.split('_')[0])]
    if PARTICIPANT_WHITELIST is not None:
        files = [fp for fp in files if participant_id_from_file(fp) in PARTICIPANT_WHITELIST]

    log.info("\nFiles: %d", len(files))

    for i, fp in enumerate(files):
        log.info("─" * 65)
        log.info("[%d/%d] %s", i + 1, len(files), fp.name)

        header_cols = pd.read_csv(fp, nrows=0).columns.tolist()
        usecols = [c for c in ["region", "lat", "lon"] if c in header_cols]
        if not usecols:
            raise ValueError(f"{fp.name} missing region and lat/lon columns needed for region detection")

        df_head = pd.read_csv(fp, usecols=usecols, low_memory=False)
        needed = detect_file_regions(df_head)
        del df_head
        gc.collect()

        log.info("  Regions needed: %s", needed)

        n2w_ab, wb_ab, wn_ab = {}, {}, {}
        n2w_on, wb_on, wn_on = {}, {}, {}
        n2w_sk, wb_sk, wn_sk = {}, {}, {}

        if "alberta" in needed:
            n2w_ab, wb_ab, wn_ab = build_road_lookups(ALBERTA_ROADS_PKL, "alberta")
        if "ontario" in needed:
            n2w_on, wb_on, wn_on = build_road_lookups(ONTARIO_ROADS_PKL, "ontario")
        if "saskatchewan" in needed:
            n2w_sk, wb_sk, wn_sk = build_road_lookups(SASKATCHEWAN_ROADS_PKL, "saskatchewan")

        idx = StopSignIndex(
            stops,
            n2w_ab, wb_ab, wn_ab,
            n2w_on, wb_on, wn_on,
            n2w_sk, wb_sk, wn_sk,
        )

        fname, ok, msg = process_file(fp, idx)
        log.info("  %s %s — %s", "✅" if ok else "❌", fname, msg)

        del idx, n2w_ab, wb_ab, wn_ab, n2w_on, wb_on, wn_on, n2w_sk, wb_sk, wn_sk
        gc.collect()

    log.info("\n%s\nSUMMARY\n%s", "=" * 65, "=" * 65)
    total_enc = 0
    total_pts = 0

    for fp in sorted(OUTPUT_DIR.glob("*_stops_v5.csv")):
        try:
            df = pd.read_csv(fp, usecols=["ss_encounter", "ss_encounter_id"], low_memory=False)
            enc = int(df["ss_encounter"].sum())
            pts = len(df)
            events = df.loc[df["ss_encounter"] == True, "ss_encounter_id"].nunique()
            total_enc += enc
            total_pts += pts
            log.info("  %s: %d enc pts | %d events", fp.name, enc, events)
        except Exception:
            pass

    pct = (total_enc / total_pts * 100.0) if total_pts else 0.0
    log.info("\nTOTAL: %d / %d pts (%.2f%%)", total_enc, total_pts, pct)
    log.info("✅ STEP 3 v5-STYLE COMPLETE — Output: %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()