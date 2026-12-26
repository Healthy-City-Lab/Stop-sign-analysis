#!/usr/bin/env python3
from __future__ import annotations
"""
08_filter_stop_windows.py
First-pass filtering of extracted windows (trip start/end, coverage, bad OSM nodes).
Input:  WINDOWS_RAW_DIR/
Output: WINDOWS_FILT_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    WINDOWS_RAW_DIR,
    STOPS_DIR,
    WINDOWS_FILT_DIR,
    STOP_SIGNS_PKL,
    OSM_BASE,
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
Filter extracted stop-sign windows before behaviour classification.

This script is designed to follow the same filtering logic used in the older
stop-sign pipeline, adapted to the new workflow where windows have already been
extracted first.

Filters implemented
-------------------
1. trip_start        : likely cold-start / parked-at-trip-start artefact
2. trip_end          : likely parked / trip-end artefact
3. parked            : stop sign falls inside parking lot polygon (optional)
4. window_approach   : insufficient approach-side coverage before the sign
5. window_distance   : insufficient overall usable window coverage
6. bad_osm_node      : globally suspicious OSM stop-sign node used too often
7. inconsistent_sign : encounter contains conflicting stop-sign IDs/metadata

Outputs
-------
For each participant file:
  - full filtered audit CSV with one row per original trajectory row
  - keep-only CSV containing rows for windows that passed all filters
  - encounter-level summary CSV

A master encounter summary is also written across all participants.
"""


import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    import pickle
    from shapely.geometry import Point
    from shapely.strtree import STRtree
    HAS_SHAPELY = True
except Exception:
    HAS_SHAPELY = False


# =============================================================================
# CONFIG
# =============================================================================
WINDOW_DIR = WINDOWS_RAW_DIR
RAW_DIR = STOPS_DIR
OUT_DIR = WINDOWS_FILT_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

PARKING_LOTS_PKL = OSM_BASE / "parking_lots" / "parking_lots_all.pkl"

# Same thresholds used in the older pipeline
TRIP_START_MOVE_M = 100.0
TRIP_START_SECONDS_ELAPSED = 120.0
TRIP_END_RESUME_M = 100.0
TRIP_END_SECONDS_REMAINING = 120.0
BAD_NODE_ENC_THRESHOLD = 100

# Coverage logic mirrored from old "wrong_window" / window validity checks
COVERAGE_PRE_M = -10.0   # must reach at least this far before sign
COVERAGE_POST_M = 5.0    # must reach at least this far after sign
FULL_WINDOW_PRE_M = -30.0
FULL_WINDOW_POST_M = 20.0
ANCHOR_TOL_M = 3.0       # closest row should be reasonably near 0 m

# Raw fallback for distance integration if GPS is not usable
IMU_DT = 1.0 / 12.5

# Province lookup for parking lot filtering.
# The default fallback (below) infers province from participant ID prefix:
#   C* → alberta,  T* → ontario,  S* → saskatchewan
# Add entries here only if a participant drove across province boundaries,
# e.g. "P999": ["alberta", "saskatchewan"]
PARTICIPANT_PROVINCES: dict[str, list[str]] = {}


# =============================================================================
# HELPERS
# =============================================================================
def get_pid_from_name(name: str) -> str:
    m = re.match(r"([A-Z]\d+)", name)
    return m.group(1) if m else Path(name).stem.split("_")[0]


def choose_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def parse_time_series(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        out = pd.to_datetime(s, errors="coerce", utc=True)
        if out.notna().any():
            return out
    vals = pd.to_numeric(s, errors="coerce")
    if vals.notna().sum() == 0:
        return pd.to_datetime(pd.Series([pd.NaT] * len(s)))
    med = vals.dropna().median()
    if med < 2e10:
        vals = vals * 1000.0
    return pd.to_datetime(vals, unit="ms", errors="coerce", utc=True)


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def haversine_path_m(lat: np.ndarray, lon: np.ndarray) -> float:
    if len(lat) < 2:
        return 0.0
    mask = np.isfinite(lat) & np.isfinite(lon)
    lat = lat[mask]
    lon = lon[mask]
    if len(lat) < 2:
        return 0.0
    keep = np.ones(len(lat), dtype=bool)
    keep[1:] = (lat[1:] != lat[:-1]) | (lon[1:] != lon[:-1])
    lat = lat[keep]
    lon = lon[keep]
    if len(lat) < 2:
        return 0.0
    return float(np.nansum(haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])))


@dataclass
class EncounterDecision:
    participant_id: str
    encounter_id: str
    n_rows: int
    keep_for_classification: bool
    filter_reason: str
    trip_start_flag: bool
    trip_end_flag: bool
    parked_flag: bool
    window_approach_flag: bool
    window_distance_flag: bool
    bad_osm_flag: bool
    inconsistent_sign_flag: bool
    dist_min_m: float
    dist_max_m: float
    anchor_abs_m: float
    stop_sign_id: str
    trip_id: str
    t_first: str
    t_last: str
    notes: str = ""


class ParkingLookup:
    def __init__(self, pkl_path: Path):
        self.ready = False
        self.lookup = {}
        if not HAS_SHAPELY or not pkl_path.exists():
            return
        try:
            gdf = pickle.load(open(pkl_path, "rb"))
            if "province" not in gdf.columns:
                geoms = list(gdf.geometry.values)
                if geoms:
                    self.lookup["all"] = (STRtree(geoms), geoms)
                    self.ready = True
                return
            for prov, grp in gdf.groupby(gdf["province"].str.lower()):
                geoms = list(grp.geometry.values)
                if geoms:
                    self.lookup[str(prov)] = (STRtree(geoms), geoms)
            self.ready = bool(self.lookup)
        except Exception:
            self.ready = False

    def point_in_parking(self, lat: float, lon: float, pid: str) -> bool:
        if not self.ready or pd.isna(lat) or pd.isna(lon):
            return False
        provinces = PARTICIPANT_PROVINCES.get(pid, [])
        if not provinces:
            prefix = pid[:1].upper()
            provinces = {"C": ["alberta"], "T": ["ontario"], "S": ["saskatchewan"]}.get(prefix, ["all"])
        pt = Point(float(lon), float(lat))
        for prov in provinces:
            key = prov.lower()
            if key not in self.lookup:
                continue
            tree, geoms = self.lookup[key]
            for idx in tree.query(pt):
                if geoms[idx].contains(pt):
                    return True
        return False


# =============================================================================
# CORE LOGIC
# =============================================================================
def find_raw_file(pid: str) -> Optional[Path]:
    cands = sorted(RAW_DIR.glob(f"{pid}*.csv"))
    if cands:
        return cands[0]
    return None


def load_raw_minimal(raw_fp: Path) -> pd.DataFrame:
    raw = pd.read_csv(raw_fp, low_memory=False)
    time_col = choose_col(raw, ["hawkUtcTime", "hawkUtcTime_ms", "utc_datetime"])
    trip_col = choose_col(raw, ["trip_id"])
    speed_col = choose_col(raw, ["speed", "speed_kmh"])
    lat_col = choose_col(raw, ["lat"])
    lon_col = choose_col(raw, ["lon"])

    keep = [c for c in [time_col, trip_col, speed_col, lat_col, lon_col] if c is not None]
    raw = raw[keep].copy()
    rename = {}
    if time_col: rename[time_col] = "_ts_src"
    if trip_col: rename[trip_col] = "trip_id"
    if speed_col: rename[speed_col] = "speed"
    if lat_col: rename[lat_col] = "lat"
    if lon_col: rename[lon_col] = "lon"
    raw = raw.rename(columns=rename)
    raw["_ts"] = parse_time_series(raw["_ts_src"])
    raw["speed"] = pd.to_numeric(raw.get("speed"), errors="coerce")
    raw["lat"] = pd.to_numeric(raw.get("lat"), errors="coerce")
    raw["lon"] = pd.to_numeric(raw.get("lon"), errors="coerce")
    if "trip_id" not in raw.columns:
        raw["trip_id"] = 0
    raw = raw.sort_values(["trip_id", "_ts"], na_position="last").reset_index(drop=True)
    return raw


def build_bad_osm_node_set(window_files: list[Path], enc_col_name_guess: str, osm_col_name_guess: str) -> set[str]:
    node_counts: dict[str, int] = {}
    for fp in window_files:
        try:
            tmp = pd.read_csv(fp, low_memory=False, usecols=lambda c: c in {enc_col_name_guess, osm_col_name_guess, "ss_encounter_id", "window_ss_osm_id"})
        except Exception:
            tmp = pd.read_csv(fp, low_memory=False)
        enc_col = choose_col(tmp, [enc_col_name_guess, "ss_encounter_id", "window_encounter_id"])
        osm_col = choose_col(tmp, [osm_col_name_guess, "window_ss_osm_id", "ss_osm_id"])
        if enc_col is None or osm_col is None:
            continue
        enc_summary = tmp[tmp[enc_col].notna()].groupby(enc_col, sort=False)[osm_col].first().dropna()
        for node_id in enc_summary.astype(str):
            node = node_id.strip()
            if node and node.lower() not in {"nan", "none"}:
                node_counts[node] = node_counts.get(node, 0) + 1
    return {node for node, cnt in node_counts.items() if cnt >= BAD_NODE_ENC_THRESHOLD}


def evaluate_trip_start_end(enc_df: pd.DataFrame, raw_df: Optional[pd.DataFrame], time_col: str, trip_col: Optional[str]) -> tuple[bool, bool, str]:
    if raw_df is None or time_col is None or "_ts" not in enc_df.columns:
        return False, False, "raw_unavailable"

    enc_ts = enc_df["_ts"].dropna()
    if enc_ts.empty:
        return False, False, "window_time_missing"

    trip_id = enc_df[trip_col].iloc[0] if trip_col and trip_col in enc_df.columns else 0
    raw_trip = raw_df[raw_df["trip_id"] == trip_id].copy() if "trip_id" in raw_df.columns else raw_df.copy()
    raw_trip = raw_trip[raw_trip["_ts"].notna()].sort_values("_ts")
    if raw_trip.empty:
        return False, False, "raw_trip_empty"

    t_first = enc_ts.min()
    t_last = enc_ts.max()

    # Trip start logic: from trip start to first window row
    before_df = raw_trip[raw_trip["_ts"] <= t_first].copy()
    if before_df.empty:
        trip_start_flag = False
    else:
        secs_elapsed = float((t_first - raw_trip["_ts"].iloc[0]).total_seconds())
        if {"lat", "lon"}.issubset(before_df.columns) and before_df[["lat", "lon"]].notna().any().any():
            dist_before_m = haversine_path_m(before_df["lat"].to_numpy(), before_df["lon"].to_numpy())
        else:
            dist_before_m = float(np.nansum(before_df["speed"].fillna(0).to_numpy() / 3.6 * IMU_DT))
        trip_start_flag = (secs_elapsed < TRIP_START_SECONDS_ELAPSED) and (dist_before_m < TRIP_START_MOVE_M)

    # Trip end logic: from last window row to trip end
    after_df = raw_trip[raw_trip["_ts"] >= t_last].copy()
    if after_df.empty:
        trip_end_flag = False
    else:
        secs_remaining = float((raw_trip["_ts"].iloc[-1] - t_last).total_seconds())
        if {"lat", "lon"}.issubset(after_df.columns) and after_df[["lat", "lon"]].notna().any().any():
            dist_after_m = haversine_path_m(after_df["lat"].to_numpy(), after_df["lon"].to_numpy())
        else:
            dist_after_m = float(np.nansum(after_df["speed"].fillna(0).to_numpy() / 3.6 * IMU_DT))
        trip_end_flag = (secs_remaining < TRIP_END_SECONDS_REMAINING) and (dist_after_m < TRIP_END_RESUME_M)

    return trip_start_flag, trip_end_flag, "ok"


def process_file(fp: Path, bad_nodes: set[str], parking_lookup: ParkingLookup) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pid = get_pid_from_name(fp.name)
    df = pd.read_csv(fp, low_memory=False)

    enc_col = choose_col(df, ["enc_id_merged", "ss_encounter_id", "window_encounter_id"])
    dist_col = choose_col(df, ["window_dist_m"])
    time_col = choose_col(df, ["hawkUtcTime", "hawkUtcTime_ms", "utc_datetime"])
    trip_col = choose_col(df, ["trip_id"])
    lat_col = choose_col(df, ["lat"])
    lon_col = choose_col(df, ["lon"])
    osm_col = choose_col(df, ["window_ss_osm_id", "ss_osm_id"])
    sign_lat_col = choose_col(df, ["window_ss_lat", "ss_lat"])
    sign_lon_col = choose_col(df, ["window_ss_lon", "ss_lon"])

    if enc_col is None or dist_col is None:
        raise ValueError(f"{fp.name}: missing encounter or window distance column")

    df[dist_col] = pd.to_numeric(df[dist_col], errors="coerce")
    if time_col:
        df["_ts"] = parse_time_series(df[time_col])
    else:
        df["_ts"] = pd.NaT

    raw_fp = find_raw_file(pid)
    raw_df = load_raw_minimal(raw_fp) if raw_fp and raw_fp.exists() else None

    decisions: list[EncounterDecision] = []

    for enc_id, enc in df[df[enc_col].notna()].groupby(enc_col, sort=False):
        enc = enc.copy().sort_values("_ts", na_position="last")
        d = pd.to_numeric(enc[dist_col], errors="coerce")
        d_nonan = d.dropna()

        dist_min = float(d_nonan.min()) if len(d_nonan) else np.nan
        dist_max = float(d_nonan.max()) if len(d_nonan) else np.nan
        anchor_abs = float(np.nanmin(np.abs(d_nonan.to_numpy()))) if len(d_nonan) else np.nan

        # 1) window distance / approach coverage
        window_approach_flag = (not np.isfinite(dist_min)) or (dist_min > COVERAGE_PRE_M)
        window_distance_flag = (
            (not np.isfinite(dist_min)) or (not np.isfinite(dist_max)) or
            (dist_min > COVERAGE_PRE_M) or (dist_max < COVERAGE_POST_M) or
            (anchor_abs > ANCHOR_TOL_M)
        )

        # 2) stop sign consistency within the encounter
        inconsistent_sign_flag = False
        stop_sign_id = ""
        if osm_col and osm_col in enc.columns:
            vals = enc[osm_col].dropna().astype(str).str.strip()
            uniq = [v for v in vals.unique().tolist() if v and v.lower() not in {"nan", "none"}]
            stop_sign_id = uniq[0] if uniq else ""
            if len(uniq) > 1:
                inconsistent_sign_flag = True
        else:
            meta_cols = [c for c in enc.columns if c.startswith("window_ss_")]
            for c in meta_cols:
                vals = enc[c].dropna().astype(str).str.strip().unique().tolist()
                vals = [v for v in vals if v and v.lower() not in {"nan", "none"}]
                if len(vals) > 1:
                    inconsistent_sign_flag = True
                    break

        # 3) bad OSM node globally
        bad_osm_flag = bool(stop_sign_id and stop_sign_id in bad_nodes)

        # 4) parked / parking lot
        parked_flag = False
        if sign_lat_col and sign_lon_col and sign_lat_col in enc.columns and sign_lon_col in enc.columns:
            ss_lat = pd.to_numeric(enc[sign_lat_col], errors="coerce").dropna()
            ss_lon = pd.to_numeric(enc[sign_lon_col], errors="coerce").dropna()
            if len(ss_lat) and len(ss_lon):
                parked_flag = parking_lookup.point_in_parking(float(ss_lat.iloc[0]), float(ss_lon.iloc[0]), pid)

        # fallback: if stop-sign coords missing, optionally use trajectory rows
        if not parked_flag and lat_col and lon_col and lat_col in enc.columns and lon_col in enc.columns:
            for lat, lon in zip(pd.to_numeric(enc[lat_col], errors="coerce"), pd.to_numeric(enc[lon_col], errors="coerce")):
                if parking_lookup.point_in_parking(lat, lon, pid):
                    parked_flag = True
                    break

        # 5) trip start / trip end artefact checks using raw trip
        trip_start_flag, trip_end_flag, trip_note = evaluate_trip_start_end(enc, raw_df, time_col, trip_col)

        # Final decision order follows your requested pre-classification filter chain
        reason = "keep"
        if trip_end_flag:
            reason = "trip_end"
        elif trip_start_flag:
            reason = "trip_start"
        elif parked_flag:
            reason = "parked"
        elif window_approach_flag:
            reason = "window_approach"
        elif window_distance_flag:
            reason = "window_distance"
        elif inconsistent_sign_flag:
            reason = "inconsistent_sign"
        elif bad_osm_flag:
            reason = "bad_osm_node"

        keep = (reason == "keep")
        decisions.append(
            EncounterDecision(
                participant_id=pid,
                encounter_id=str(enc_id),
                n_rows=int(len(enc)),
                keep_for_classification=keep,
                filter_reason=reason,
                trip_start_flag=bool(trip_start_flag),
                trip_end_flag=bool(trip_end_flag),
                parked_flag=bool(parked_flag),
                window_approach_flag=bool(window_approach_flag),
                window_distance_flag=bool(window_distance_flag),
                bad_osm_flag=bool(bad_osm_flag),
                inconsistent_sign_flag=bool(inconsistent_sign_flag),
                dist_min_m=dist_min,
                dist_max_m=dist_max,
                anchor_abs_m=anchor_abs,
                stop_sign_id=stop_sign_id,
                trip_id=str(enc[trip_col].iloc[0]) if trip_col and trip_col in enc.columns else "",
                t_first=str(enc["_ts"].min()) if enc["_ts"].notna().any() else "",
                t_last=str(enc["_ts"].max()) if enc["_ts"].notna().any() else "",
                notes=trip_note,
            )
        )

    dec_df = pd.DataFrame([asdict(x) for x in decisions])
    keep_ids = set(dec_df.loc[dec_df["keep_for_classification"], "encounter_id"].astype(str))

    df["_enc_id_str"] = df[enc_col].astype(str)
    merged = df.merge(dec_df, left_on="_enc_id_str", right_on="encounter_id", how="left")
    merged = merged.drop(columns=["_enc_id_str"])

    keep_df = merged[merged["keep_for_classification"] == True].copy()
    return merged, keep_df, dec_df


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    window_files = sorted(
        fp for fp in WINDOW_DIR.glob("*_stop_windows_v5c.csv")
        if not fp.name.startswith("ALL_")
    )
    window_files = [f for f in window_files if _pid_match(f.name.split('_')[0])]
    if not window_files:
        raise FileNotFoundError(f"No window files found in {WINDOW_DIR}")

    # infer names from first file for bad-node scan
    probe = pd.read_csv(window_files[0], nrows=5)
    enc_guess = choose_col(probe, ["enc_id_merged", "ss_encounter_id", "window_encounter_id"]) or "enc_id_merged"
    osm_guess = choose_col(probe, ["window_ss_osm_id", "ss_osm_id"]) or "window_ss_osm_id"

    bad_nodes = build_bad_osm_node_set(window_files, enc_guess, osm_guess)
    parking_lookup = ParkingLookup(PARKING_LOTS_PKL)

    all_summaries = []
    master_stats = []

    print(f"Found {len(window_files)} window files")
    print(f"Bad OSM nodes flagged globally: {len(bad_nodes)} (threshold >= {BAD_NODE_ENC_THRESHOLD})")
    print(f"Parking lookup enabled: {parking_lookup.ready}")

    for fp in window_files:
        pid = get_pid_from_name(fp.name)
        print(f"\nProcessing {pid}\nInput: {fp}")
        merged, keep_df, dec_df = process_file(fp, bad_nodes, parking_lookup)

        out_full = OUT_DIR / fp.name.replace("_stop_windows_v5c.csv", "_stop_windows_v5c_filtered_audit.csv")
        out_keep = OUT_DIR / fp.name.replace("_stop_windows_v5c.csv", "_stop_windows_v5c_keep_for_classification.csv")
        out_sum = SUMMARY_DIR / fp.name.replace("_stop_windows_v5c.csv", "_stop_window_filter_summary_v5c.csv")

        merged.to_csv(out_full, index=False)
        keep_df.to_csv(out_keep, index=False)
        dec_df.to_csv(out_sum, index=False)

        stats = {
            "participant_id": pid,
            "n_windows_total": int(len(dec_df)),
            "n_windows_kept": int(dec_df["keep_for_classification"].sum()),
            "n_windows_removed": int((~dec_df["keep_for_classification"]).sum()),
            "trip_start": int(dec_df["trip_start_flag"].sum()),
            "trip_end": int(dec_df["trip_end_flag"].sum()),
            "parked": int(dec_df["parked_flag"].sum()),
            "window_approach": int(dec_df["window_approach_flag"].sum()),
            "window_distance": int(dec_df["window_distance_flag"].sum()),
            "bad_osm": int(dec_df["bad_osm_flag"].sum()),
            "inconsistent_sign": int(dec_df["inconsistent_sign_flag"].sum()),
        }
        master_stats.append(stats)
        all_summaries.append(dec_df)

        print(f"Saved audit:   {out_full}")
        print(f"Saved keep:    {out_keep}")
        print(f"Saved summary: {out_sum}")
        print(f"Windows kept:  {stats['n_windows_kept']} / {stats['n_windows_total']}")

    master_sum_df = pd.concat(all_summaries, ignore_index=True) if all_summaries else pd.DataFrame()
    master_stats_df = pd.DataFrame(master_stats)

    master_sum_csv = SUMMARY_DIR / "ALL_stop_window_filter_summary_v5c.csv"
    master_stats_csv = SUMMARY_DIR / "ALL_stop_window_filter_counts_v5c.csv"
    master_sum_df.to_csv(master_sum_csv, index=False)
    master_stats_df.to_csv(master_stats_csv, index=False)

    manifest = {
        "window_dir": str(WINDOW_DIR),
        "raw_dir": str(RAW_DIR),
        "out_dir": str(OUT_DIR),
        "summary_dir": str(SUMMARY_DIR),
        "n_files": len(window_files),
        "bad_osm_threshold": BAD_NODE_ENC_THRESHOLD,
        "coverage_pre_m": COVERAGE_PRE_M,
        "coverage_post_m": COVERAGE_POST_M,
        "trip_start_move_m": TRIP_START_MOVE_M,
        "trip_start_seconds": TRIP_START_SECONDS_ELAPSED,
        "trip_end_move_m": TRIP_END_RESUME_M,
        "trip_end_seconds": TRIP_END_SECONDS_REMAINING,
    }
    with open(SUMMARY_DIR / "filter_manifest_v5c.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nDONE")
    print(f"Saved master summary: {master_sum_csv}")
    print(f"Saved master counts:  {master_stats_csv}")


if __name__ == "__main__":
    main()