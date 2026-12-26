#!/usr/bin/env python3
from __future__ import annotations
"""
17r_classify_freeflow_50m_median.py
Final classification: higher-speed encounters vs the median max-min speed of
the participant's own 50-m free-flow windows.
Input: STOPS_DIR/ + SPEED_DIR/ (step 04r speed by default; step 04 if STOP_SIGN_SPEED_SOURCE=kf)
       + CALGARY_ENC_DIR/ (step 17a output)
Output: FREEFLOW_50M_DIR/ + REVISED_CLASS_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    STOPS_DIR,
    SPEED_DIR,
    CALGARY_ENC_DIR,
    FREEFLOW_50M_DIR,
    REVISED_CLASS_DIR,
    EXCLUDED_SIGN_IDS,
)
# ─────────────────────────────────────────────────────────────────────────────

"""
freeflow_50m_median_classifier.py
=================================
Revised classification of the higher-speed branch (minimum speed > 8.047 km/h)
using participant-specific 50-m free-flow control windows and the SAME
statistic as the stop-sign encounter:

    event speed range     = max(speed) - min(speed) over the -30/+20 m window
    free-flow reference   = MEDIAN of max(speed) - min(speed) over that
                            participant's 50-m free-flow windows
    event range > median  -> moderate_deceleration
    otherwise             -> no_stop

Full stop / brief stop / rolling stop are taken unchanged from step 17a.

Speed signal: the classifier's combined speed, min(GPS, KF) per row, is used
for BOTH the encounter and the free-flow windows (KF joined onto the continuous
file exactly as in merge_kf_speed_to_final4.py: merge_asof on hawkUtcTime_ms,
80 ms tolerance).

Free-flow windows follow matched_freeflow_speeddrop_sensitivity_v2.py:
non-overlapping 50 m windows (Haversine distance, >= 45 m coverage,
>= 10 rows), every row > 30 m from a stop sign and not in an encounter, one
posted speed limit, plausible speed for that limit, and the window must start
at >= 0.65 x the posted limit.

Reference tiers (first with >= 5 windows wins, as in the final manuscript
analysis; no borrowing from other participants):
    participant_exact_speed_zone      same posted limit
    participant_adjacent_speed_zone   posted limit within +/-10 km/h
    participant_all_eligible_freeflow all of the participant's windows
    unresolved_no_participant_reference

Encounters at OSM nodes listed in the excluded-sign file (settings
EXCLUDED_SIGN_IDS; e.g. nodes tagged as stop signs in OSM that are actually
yield signs on the ground) are flagged exclude_yield_sign=True and left out of
the summary counts. The shipped list is empty: add your own node IDs after
checking them.

Phases:
    build     STOPS_DIR/*_stops_v5.csv + KF_DIR -> WINDOWS_OUT/<PID>_freeflow_50m_windows.csv
    classify  CLASS_DIR (step 17a) + windows    -> CLASS_OUT/<PID>_encounter_classification_revised_median.csv

Usage:
    python pipeline/17r_classify_freeflow_50m_median.py                   # both phases, all participants
    python pipeline/17r_classify_freeflow_50m_median.py --pid C003 T001
    python pipeline/17r_classify_freeflow_50m_median.py --phase classify
"""


import argparse
import gc
import re
import numpy as np
import pandas as pd

# ── Window rules and helpers (verbatim from matched_freeflow_speeddrop_sensitivity_v2.py) ──
WINDOW_LENGTH_M = 50.0              # same total length as -30 m to +20 m
WINDOW_STRIDE_M = 50.0              # non-overlapping control windows
MIN_WINDOW_COVERAGE_M = 45.0        # allow small spatial discretization error
MIN_ROWS_PER_WINDOW = 10            # protects against sparse/broken windows
MIN_SPEED_KMH = 1.0
MAX_SPEED_KMH = 160.0
NEAR_STOP_DIST_M = 30.0
MAX_SPEED_OVER_LIMIT_FACTOR = 1.30
LOW_LIMITS = {10.0, 15.0, 20.0, 30.0}
LOW_LIMIT_FAST_SPEED_CUTOFF = 60.0
FREEFLOW_START_FRAC = 0.65
CANON_LIMITS = np.array(
    [10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130],
    dtype=float,
)
LIMIT_MIN, LIMIT_MAX = 10.0, 130.0


def to_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(
        ["1", "1.0", "true", "t", "yes", "y"]
    )


def canonicalize_limit(x) -> float:
    try:
        x = float(x)
    except Exception:
        return np.nan
    if not np.isfinite(x) or x <= 0 or x > 200:
        return np.nan
    return float(CANON_LIMITS[np.argmin(np.abs(CANON_LIMITS - x))])


def haversine_vector_m(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Vectorized step distances between consecutive lat/lon observations."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    out = np.zeros(len(lat), dtype=float)
    if len(lat) < 2:
        return out

    valid = (
        np.isfinite(lat[:-1]) & np.isfinite(lon[:-1]) &
        np.isfinite(lat[1:]) & np.isfinite(lon[1:])
    )
    if not np.any(valid):
        return out

    r = 6371000.0
    p1 = np.radians(lat[:-1][valid])
    p2 = np.radians(lat[1:][valid])
    dp = p2 - p1
    dl = np.radians(lon[1:][valid] - lon[:-1][valid])
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    d = 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    idx = np.where(valid)[0] + 1
    out[idx] = d
    return out


# ============================================================
# CONFIG
# ============================================================
STOPS_GLOB = "*_merged_12p5hz_with_mapmatch_stops_v5.csv"
KF_DIR = SPEED_DIR      # step 04r speed by default; step 04 if STOP_SIGN_SPEED_SOURCE=kf
KF_GLOB = "{pid}_merged_12p5hz_with_kf_speed.csv"
CLASS_DIR = CALGARY_ENC_DIR
ENC_GLOB = "*_encounter_classification_final5_qc_gps_kf.csv"
ROWS_NAME = "{pid}_rows_labeled_final5_qc_gps_kf.csv"

WINDOWS_OUT = FREEFLOW_50M_DIR
CLASS_OUT = REVISED_CLASS_DIR

KF_MERGE_TOL_MS = 80            # same as merge_kf_speed_to_final4.py
CHUNK_ROWS = 1_000_000
ROLLING_STOP_CEIL_KMH = 8.047
MIN_REFERENCE_WINDOWS = 5
ADJACENT_ZONE_TOLERANCE_KMH = 10.0

YIELD_SIGN_OSM_IDS = set(EXCLUDED_SIGN_IDS)   # from config/excluded_sign_ids.txt (empty by default)

OLD_TO_NEW = {
    "full_stop": "full_stop",
    "candidate_full_stop": "brief_stop",
    "rolling_stop": "rolling_stop",
}
CLASS_ORDER = ["full_stop", "brief_stop", "rolling_stop", "moderate_deceleration",
               "no_stop", "unresolved", "unclassified"]


def pid_from_name(name: str) -> str:
    m = re.match(r"([A-Z]\d+)", name)
    return m.group(1) if m else name.split("_")[0]


# ============================================================
# PHASE 1: 50-m free-flow windows on combined speed
# ============================================================
def load_continuous(stops_fp: Path, kf_fp: Path | None) -> pd.DataFrame:
    cols = ["hawkUtcTime_ms", "trip_id", "lat", "lon", "speed", "maxspeed_kmh",
            "ss_dist_m", "ss_encounter"]
    header = pd.read_csv(stops_fp, nrows=0).columns
    missing = [c for c in cols if c not in header]
    if missing:
        raise ValueError(f"{stops_fp.name}: missing columns {missing}")

    # Chunked read with compact dtypes: the continuous files are 1-3 GB and
    # this machine has ~8 GB RAM, so never let the CSV parser hold it all.
    parts = []
    for chunk in pd.read_csv(
        stops_fp, usecols=cols, chunksize=CHUNK_ROWS,
        dtype={"hawkUtcTime_ms": "float64", "trip_id": "float64", "lat": "float64",
               "lon": "float64", "speed": "float32", "maxspeed_kmh": "float32",
               "ss_dist_m": "float32", "ss_encounter": "object"},
    ):
        chunk["ss_encounter"] = to_bool_series(chunk["ss_encounter"]).astype(bool)
        parts.append(chunk.dropna(subset=["hawkUtcTime_ms"]))
    df = pd.concat(parts, ignore_index=True)
    del parts
    df = df.sort_values("hawkUtcTime_ms", kind="stable").reset_index(drop=True)

    if kf_fp is not None and kf_fp.exists():
        kf = pd.concat(
            (c.dropna(subset=["hawkUtcTime_ms"]) for c in pd.read_csv(
                kf_fp, usecols=["hawkUtcTime_ms", "speed_kf_kmh"], chunksize=CHUNK_ROWS,
                dtype={"hawkUtcTime_ms": "float64", "speed_kf_kmh": "float32"})),
            ignore_index=True,
        )
        kf = kf.sort_values("hawkUtcTime_ms", kind="stable").drop_duplicates("hawkUtcTime_ms")
        df = pd.merge_asof(df, kf, on="hawkUtcTime_ms", direction="nearest",
                           tolerance=KF_MERGE_TOL_MS)
        del kf
    else:
        df["speed_kf_kmh"] = np.nan

    gps = df["speed"].to_numpy(dtype=float)
    kfv = df["speed_kf_kmh"].to_numpy(dtype=float)
    combined = np.fmin(gps, kfv)            # NaN only when both are NaN
    df["speed_combined_kmh"] = combined
    df["kf_available"] = np.isfinite(kfv)
    return df


def build_windows(pid: str, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sp = df["speed_combined_kmh"].to_numpy(dtype=float)
    lim = df["maxspeed_kmh"].map(canonicalize_limit).to_numpy(dtype=float)

    basic = (
        df["trip_id"].notna().to_numpy() & df["lat"].notna().to_numpy()
        & df["lon"].notna().to_numpy() & np.isfinite(sp) & np.isfinite(lim)
        & (sp >= MIN_SPEED_KMH) & (sp <= MAX_SPEED_KMH)
        & (lim >= LIMIT_MIN) & (lim <= LIMIT_MAX)
    )
    d = df["ss_dist_m"].to_numpy(dtype=float)
    eligible = basic & (~np.isfinite(d) | (d > NEAR_STOP_DIST_M))
    eligible &= ~df["ss_encounter"].to_numpy(dtype=bool)
    with np.errstate(invalid="ignore"):
        eligible &= sp <= MAX_SPEED_OVER_LIMIT_FACTOR * lim
        eligible &= ~(np.isin(lim, list(LOW_LIMITS)) & (sp > LOW_LIMIT_FAST_SPEED_CUTOFF))

    qc = {"participant_id": pid, "rows": len(df), "rows_eligible": int(eligible.sum()),
          "kf_coverage": float(df["kf_available"].mean()) if len(df) else np.nan,
          "windows_generated": 0, "windows_kept": 0}

    out = []
    trip = df["trip_id"].to_numpy(dtype=float)
    lat = df["lat"].to_numpy(dtype=float)
    lon = df["lon"].to_numpy(dtype=float)
    t_ms = df["hawkUtcTime_ms"].to_numpy(dtype=float)

    # rows are time-sorted; group contiguous rows per trip id
    order = np.argsort(trip, kind="stable")
    trip_sorted = trip[order]
    bounds = np.flatnonzero(np.diff(trip_sorted)) + 1
    for idx in np.split(order, bounds):
        if len(idx) < MIN_ROWS_PER_WINDOW or not np.isfinite(trip[idx[0]]):
            continue
        idx = np.sort(idx)     # time order within the trip
        cum = np.cumsum(haversine_vector_m(lat[idx], lon[idx]))
        total = float(cum[-1])
        if total < WINDOW_LENGTH_M:
            continue
        el = eligible[idx]
        bad_prefix = np.concatenate([[0], np.cumsum(~el)])
        starts = np.arange(0.0, total - WINDOW_LENGTH_M + 1e-9, WINDOW_STRIDE_M)
        i0s = np.searchsorted(cum, starts, side="left")
        i1s = np.searchsorted(cum, starts + WINDOW_LENGTH_M, side="right")
        s_trip, l_trip = sp[idx], lim[idx]
        for start_d, i0, i1 in zip(starts, i0s, i1s):
            if i1 - i0 < MIN_ROWS_PER_WINDOW:
                continue
            qc["windows_generated"] += 1
            cov = float(cum[i1 - 1] - cum[i0])
            if cov < MIN_WINDOW_COVERAGE_M:
                continue
            if bad_prefix[i1] - bad_prefix[i0] > 0:     # whole window must be eligible
                continue
            wl = l_trip[i0:i1]
            if wl.min() != wl.max():                    # one speed-limit context
                continue
            limit = float(wl[0])
            ws = s_trip[i0:i1]
            if ws[0] < FREEFLOW_START_FRAC * limit:     # must start in free flow
                continue
            out.append({
                "participant_id": pid,
                "trip_id": int(trip[idx[0]]),
                "window_start_m": float(start_d),
                "actual_coverage_m": cov,
                "n_rows": int(i1 - i0),
                "maxspeed_kmh": limit,
                "start_speed_kmh": float(ws[0]),
                "min_speed_kmh": float(ws.min()),
                "max_speed_kmh": float(ws.max()),
                "speed_range_kmh": float(ws.max() - ws.min()),
                "start_time_ms": float(t_ms[idx][i0]),
                "end_time_ms": float(t_ms[idx][i1 - 1]),
            })
            qc["windows_kept"] += 1
    return pd.DataFrame(out), qc


def phase_build(pids: set | None, force: bool) -> None:
    WINDOWS_OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(STOPS_DIR.glob(STOPS_GLOB))
    if pids:
        files = [f for f in files if pid_from_name(f.name) in pids]
    if not files:
        raise FileNotFoundError(f"No continuous files in {STOPS_DIR}")
    qcs = []
    for fp in files:
        pid = pid_from_name(fp.name)
        out_fp = WINDOWS_OUT / f"{pid}_freeflow_50m_windows.csv"
        if out_fp.exists() and not force:
            print(f"  {pid}: SKIP (windows exist)", flush=True)
            continue
        kf_fp = KF_DIR / KF_GLOB.format(pid=pid)
        print(f"  {pid}: building 50-m windows (KF file: {'yes' if kf_fp.exists() else 'NO'})", flush=True)
        df = load_continuous(fp, kf_fp)
        win, qc = build_windows(pid, df)
        del df
        gc.collect()
        win.to_csv(out_fp, index=False)
        qcs.append(qc)
        print(f"  {pid}: {qc['windows_kept']:,} windows kept of {qc['windows_generated']:,} "
              f"(KF coverage {qc['kf_coverage']:.1%})", flush=True)
    if qcs:
        qc_fp = WINDOWS_OUT / "freeflow_50m_windows_qc.csv"
        old = pd.read_csv(qc_fp) if qc_fp.exists() else pd.DataFrame()
        new = pd.DataFrame(qcs)
        if not old.empty:
            old = old[~old["participant_id"].isin(new["participant_id"])]
        pd.concat([old, new], ignore_index=True).to_csv(qc_fp, index=False)


# ============================================================
# PHASE 2: revised classification
# ============================================================
def pick_reference(zone: float, win: pd.DataFrame) -> tuple[str, pd.Series]:
    pools = []
    if np.isfinite(zone):
        pools.append(("participant_exact_speed_zone",
                      win.loc[np.isclose(win["maxspeed_kmh"], zone, atol=0.5, rtol=0), "speed_range_kmh"]))
        pools.append(("participant_adjacent_speed_zone",
                      win.loc[(win["maxspeed_kmh"] - zone).abs() <= ADJACENT_ZONE_TOLERANCE_KMH,
                              "speed_range_kmh"]))
    pools.append(("participant_all_eligible_freeflow", win["speed_range_kmh"]))
    for tier, pool in pools:
        pool = pd.to_numeric(pool, errors="coerce").dropna()
        if len(pool) >= MIN_REFERENCE_WINDOWS:
            return tier, pool
    return "unresolved_no_participant_reference", pd.Series(dtype=float)


def encounter_osm_ids(pid: str) -> dict:
    fp = CLASS_DIR / ROWS_NAME.format(pid=pid)
    if not fp.exists() or fp.stat().st_size < 10:    # participant with no encounters
        return {}
    hdr = pd.read_csv(fp, nrows=0).columns
    enc_col = next((c for c in ["enc_id_merged", "encounter_id", "ss_encounter_id"] if c in hdr), None)
    if enc_col is None or "ss_osm_id" not in hdr:
        return {}
    r = pd.read_csv(fp, usecols=[enc_col, "ss_osm_id"], low_memory=False).dropna()
    r["ss_osm_id"] = pd.to_numeric(r["ss_osm_id"], errors="coerce")
    return r.dropna().groupby(enc_col)["ss_osm_id"].agg(lambda s: int(s.mode().iloc[0])).to_dict()


def phase_classify(pids: set | None) -> None:
    CLASS_OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(fp for fp in CLASS_DIR.glob(ENC_GLOB) if not fp.name.startswith("ALL_"))
    if pids:
        files = [f for f in files if pid_from_name(f.name) in pids]
    if not files:
        raise FileNotFoundError(f"No step-17a encounter files in {CLASS_DIR}")

    all_rows = []
    for fp in files:
        pid = pid_from_name(fp.name)
        enc = pd.read_csv(fp, low_memory=False)
        win_fp = WINDOWS_OUT / f"{pid}_freeflow_50m_windows.csv"
        win = pd.read_csv(win_fp) if win_fp.exists() else pd.DataFrame(
            columns=["maxspeed_kmh", "speed_range_kmh"])
        osm = encounter_osm_ids(pid)

        tiers, n_ref, med, revised = [], [], [], []
        for _, e in enc.iterrows():
            old = str(e["enc_class"]).strip().lower()
            min_sp = pd.to_numeric(e.get("min_combined_speed_kmh"), errors="coerce")
            drop = pd.to_numeric(e.get("speed_drop_kmh"), errors="coerce")
            if old in OLD_TO_NEW:
                revised.append(OLD_TO_NEW[old]); tiers.append(""); n_ref.append(np.nan); med.append(np.nan)
                continue
            if old not in ("candidate_rolling_stop", "no_stop") or not np.isfinite(min_sp):
                revised.append("unclassified"); tiers.append(""); n_ref.append(np.nan); med.append(np.nan)
                continue
            zone = pd.to_numeric(e.get("maxspeed_kmh_context"), errors="coerce")
            tier, pool = pick_reference(float(zone) if pd.notna(zone) else np.nan, win)
            m = float(pool.median()) if len(pool) else np.nan
            tiers.append(tier); n_ref.append(len(pool)); med.append(m)
            if not np.isfinite(m) or not np.isfinite(drop):
                revised.append("unresolved")
            else:
                revised.append("moderate_deceleration" if drop > m else "no_stop")

        enc["revised_class"] = revised
        enc["reference_tier"] = tiers
        enc["n_reference_windows"] = n_ref
        enc["freeflow_median_range_kmh"] = med
        enc["ss_osm_id"] = enc["encounter_id"].map(osm)
        enc["exclude_yield_sign"] = enc["ss_osm_id"].isin(YIELD_SIGN_OSM_IDS)
        enc.to_csv(CLASS_OUT / f"{pid}_encounter_classification_revised_median.csv", index=False)
        all_rows.append(enc)

        kept = enc[~enc["exclude_yield_sign"]]
        counts = kept["revised_class"].value_counts().to_dict()
        print(f"  {pid}: {len(kept)} encounters "
              f"({int(enc['exclude_yield_sign'].sum())} yield-sign excluded) | "
              + ", ".join(f"{k} {counts[k]}" for k in CLASS_ORDER if k in counts), flush=True)

    allf = pd.concat(all_rows, ignore_index=True)
    summ = CLASS_OUT / "summaries"
    summ.mkdir(exist_ok=True)
    allf.to_csv(summ / "ALL_encounter_classification_revised_median.csv", index=False)
    kept = allf[~allf["exclude_yield_sign"]]
    tab = (kept.groupby("participant_id")["revised_class"].value_counts()
           .unstack(fill_value=0).reindex(columns=[c for c in CLASS_ORDER if c in kept["revised_class"].unique()]))
    tab["total"] = tab.sum(axis=1)
    tab.to_csv(summ / "ALL_revised_class_counts_by_participant.csv")
    kept["reference_tier"].replace("", np.nan).value_counts().to_csv(summ / "ALL_reference_tier_counts.csv")
    print("\nTotals (yield-sign encounters excluded):")
    print(kept["revised_class"].value_counts().to_string())


def main():
    global WINDOWS_OUT, CLASS_OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "classify", "all"], default="all")
    ap.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None,
                    help="Process only these participant IDs (e.g. --pid C001).")
    ap.add_argument("--force", action="store_true", help="rebuild existing window files")
    ap.add_argument("--out-dir", default=None,
                    help="write windows/classifications here instead of under BASE (for checks)")
    args = ap.parse_args()
    if args.out_dir:
        WINDOWS_OUT = Path(args.out_dir) / "freeflow_50m_windows"
        CLASS_OUT = Path(args.out_dir) / "stop_classification_revised_median"
    pids = set(args.pids) if args.pids else None
    if args.phase in ("build", "all"):
        print("Phase 1: 50-m free-flow windows", flush=True)
        phase_build(pids, args.force)
    if args.phase in ("classify", "all"):
        print("\nPhase 2: revised median classification", flush=True)
        phase_classify(pids)


if __name__ == "__main__":
    main()
