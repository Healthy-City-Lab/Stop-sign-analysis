"""
core/data_loader.py
====================
Loads encounter-level stop sign classification data from two cohort formats:

  Cohort A (C* participants)
    Source: stop_classification_v5c_final5/
    Format: one CSV per participant, one row per encounter
    Key columns: participant_id, enc_class, min_combined_speed_kmh,
                 zero_run_s, speed_drop_kmh, maxspeed_kmh_context,
                 baseline_std_used_kmh, ss_lat, ss_lon, trip_id

  Cohort B (T* participants)
    Source: Data_approach_windows_v6_reclassified_imuspeed/
    Format: one CSV per participant, many rows per encounter (time-series)
    Key columns: window_encounter_id (or enc_id_merged), enc_class,
                 speed_imu_kmh, hawkUtcTime_ms, ss_lat, ss_lon,
                 matched_highway_type

Both formats are normalised to a common encounter-level schema before plotting.

Output schema (one row per encounter):
    pid                  str     participant ID (e.g. C101, T104)
    site                 str     site identifier (e.g. "cohort_a" or "cohort_b")
    ss_encounter_id      str/int encounter identifier
    enc_class            str     classification label (see CLASS_ORDER in settings)
    speed_imu_kmh_min    float   minimum approach speed (km/h)
    zero_run_s           float   duration at zero speed (seconds) — cohort A only
    speed_drop_kmh       float   max-to-min speed drop (km/h) — cohort A only
    matched_maxspeed     float   posted speed limit (km/h)
    matched_highway_type str     OSM highway tag
    snapped_lat/lon      float   stop sign coordinates
    trip_id              str/int trip identifier
    ts_ms                int     UTC timestamp (ms) — cohort B only
    hour_local           float   local clock hour
"""
from __future__ import annotations

import gc
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

_CACHE: dict = {}


def clear_cache() -> None:
    """Clear the in-memory file cache."""
    _CACHE.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Cohort A (C*) loader — encounter-level CSVs
# ─────────────────────────────────────────────────────────────────────────────

def load_cohort_a_encounters(
    c_dir: Path,
    pids: Optional[List[str]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load cohort A encounter-level CSVs.

    Parameters
    ----------
    c_dir : Path
        Directory containing files matching C*_encounter_classification_*.csv
    pids : list of str, optional
        Restrict to these participant IDs.  None = load all.
    verbose : bool
        Print per-participant counts.

    Returns
    -------
    pd.DataFrame
        One row per encounter, normalised column names.
    """
    cache_key = f"cohort_a_{c_dir}_{sorted(pids or [])}"
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    files = sorted(Path(c_dir).glob("C*_encounter_classification_*.csv"))
    if pids:
        files = [f for f in files if f.name.split("_")[0] in pids]
    if not files:
        print(f"[WARN] No cohort A encounter CSVs found in: {c_dir}")
        return pd.DataFrame()

    dfs = []
    for fp in files:
        pid = fp.name.split("_")[0]
        try:
            df = pd.read_csv(fp, low_memory=False)

            # Normalise participant id column
            if "participant_id" in df.columns:
                df = df.rename(columns={"participant_id": "pid"})
            else:
                df["pid"] = pid

            # Normalise encounter id
            if "encounter_id" in df.columns:
                df = df.rename(columns={"encounter_id": "ss_encounter_id"})

            # Normalise speed column names
            if "min_combined_speed_kmh" in df.columns:
                df = df.rename(columns={"min_combined_speed_kmh": "speed_imu_kmh_min"})
            if "max_combined_speed_kmh" in df.columns:
                df = df.rename(columns={"max_combined_speed_kmh": "speed_imu_kmh_max"})
            if "maxspeed_kmh_context" in df.columns:
                df = df.rename(columns={"maxspeed_kmh_context": "matched_maxspeed"})

            dfs.append(df)
            if verbose:
                print(f"  {pid}: {len(df):,} encounters")
        except Exception as exc:
            print(f"  [WARN] {pid}: could not load ({exc})")

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    combined["site"] = "cohort_a"
    _CACHE[cache_key] = combined
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# Cohort B (T*) loader — row-level window CSVs → collapsed to encounter level
# ─────────────────────────────────────────────────────────────────────────────

def load_cohort_b_encounters(
    t_dir: Path,
    pids: Optional[List[str]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load cohort B row-level window CSVs and collapse to one row per encounter.

    Parameters
    ----------
    t_dir : Path
        Directory containing files matching T*.csv
    pids : list of str, optional
        Restrict to these participant IDs.
    verbose : bool
        Print per-participant counts.

    Returns
    -------
    pd.DataFrame
        One row per encounter, normalised column names.
    """
    cache_key = f"cohort_b_{t_dir}_{sorted(pids or [])}"
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    files = sorted(Path(t_dir).glob("T*.csv"))
    # Drop Windows Zone.Identifier artifacts
    files = [f for f in files if "Zone.Identifier" not in f.name]
    if pids:
        files = [f for f in files if f.name.split("_")[0] in pids]
    if not files:
        print(f"[WARN] No cohort B window CSVs found in: {t_dir}")
        return pd.DataFrame()

    dfs = []
    for fp in files:
        pid = fp.name.split("_")[0]
        try:
            df = pd.read_csv(fp, low_memory=False)
            df["pid"] = pid

            # Resolve encounter id column
            enc_col = next(
                (c for c in ["enc_id_merged", "window_encounter_id", "ss_encounter_id"]
                 if c in df.columns),
                None,
            )
            if enc_col is None:
                print(f"  [WARN] {pid}: no encounter id column — skipping")
                continue
            df["ss_encounter_id"] = df[enc_col]

            enc = _collapse_to_encounter(df)
            dfs.append(enc)
            if verbose:
                print(f"  {pid}: {len(enc):,} encounters (from {len(df):,} rows)")
        except Exception as exc:
            print(f"  [WARN] {pid}: could not load ({exc})")
        finally:
            gc.collect()

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    combined["site"] = "cohort_b"
    _CACHE[cache_key] = combined
    return combined


def _collapse_to_encounter(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce a row-per-timestep window DataFrame to one row per encounter."""
    passthrough_cols = [
        "enc_class", "matched_highway_type", "matched_road_name",
        "matched_maxspeed", "trip_id", "pid",
        "ss_lat", "ss_lon", "ss_osm_id",
    ]
    rows = []
    for (pid, eid), grp in df.groupby(["pid", "ss_encounter_id"], sort=False):
        row: dict = {"pid": pid, "ss_encounter_id": eid}

        # First-value columns
        for col in passthrough_cols:
            if col in grp.columns:
                vals = grp[col].dropna()
                row[col] = vals.iloc[0] if len(vals) else np.nan

        # Speed metrics — min/mean from the approach window
        for spd_col in ["speed_imu_kmh", "speed", "enc_speed_imu_min"]:
            if spd_col in grp.columns:
                vals = pd.to_numeric(grp[spd_col], errors="coerce").dropna()
                if len(vals):
                    row["speed_imu_kmh_min"]  = float(vals.min())
                    row["speed_imu_kmh_mean"] = float(vals.mean())
                break

        # Timestamp (earliest in window = encounter start)
        if "hawkUtcTime_ms" in grp.columns:
            ts = pd.to_numeric(grp["hawkUtcTime_ms"], errors="coerce").dropna()
            if len(ts):
                row["ts_ms"] = int(ts.min())

        # Location — prefer snapped stop-sign coordinates
        for lat_col, lon_col in [
            ("ss_lat", "ss_lon"),
            ("snapped_lat", "snapped_lon"),
            ("lat", "lon"),
        ]:
            if lat_col in grp.columns and lon_col in grp.columns:
                lats = grp[lat_col].dropna()
                lons = grp[lon_col].dropna()
                if len(lats) and len(lons):
                    row["snapped_lat"] = float(lats.iloc[0])
                    row["snapped_lon"] = float(lons.iloc[0])
                    break

        rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Main loader — combines both cohorts
# ─────────────────────────────────────────────────────────────────────────────

def load_encounters(
    pids: Optional[List[str]] = None,
    cohort_a_dir: Optional[Path] = None,
    cohort_b_dir: Optional[Path] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load and combine encounter data from both cohorts.

    Parameters
    ----------
    pids : list of str, optional
        Restrict to these participant IDs.  None = load everything found.
    cohort_a_dir : Path, optional
        Override the cohort A directory from settings.
    cohort_b_dir : Path, optional
        Override the cohort B directory from settings.
    verbose : bool
        Print loading progress.

    Returns
    -------
    pd.DataFrame
        Combined encounter DataFrame (one row per encounter).
    """
    from config.settings import CALGARY_ENC_DIR, TORONTO_WIN_DIR

    c_dir = Path(cohort_a_dir or CALGARY_ENC_DIR)
    t_dir = Path(cohort_b_dir or TORONTO_WIN_DIR)

    c_pids = [p for p in pids if p.upper().startswith("C")] if pids else None
    t_pids = [p for p in pids if p.upper().startswith("T")] if pids else None

    dfs = []

    if c_dir.exists():
        if verbose:
            print("\n── Cohort A (C*) ────────────────────────────────────────────")
        c_df = load_cohort_a_encounters(c_dir, pids=c_pids, verbose=verbose)
        if not c_df.empty:
            dfs.append(c_df)
    else:
        print(f"[INFO] Cohort A directory not found, skipping: {c_dir}")

    if t_dir.exists():
        if verbose:
            print("\n── Cohort B (T*) ────────────────────────────────────────────")
        t_df = load_cohort_b_encounters(t_dir, pids=t_pids, verbose=verbose)
        if not t_df.empty:
            dfs.append(t_df)
    else:
        print(f"[INFO] Cohort B directory not found, skipping: {t_dir}")

    if not dfs:
        print("[ERROR] No encounter data loaded. Check your directory paths.")
        return pd.DataFrame()

    enc_df = pd.concat(dfs, ignore_index=True)

    # ── Normalise enc_class column ────────────────────────────────────────────
    if "enc_class" not in enc_df.columns:
        for alt in ["enc_classification", "classification", "class"]:
            if alt in enc_df.columns:
                enc_df = enc_df.rename(columns={alt: "enc_class"})
                break
    if "enc_class" not in enc_df.columns:
        enc_df["enc_class"] = "unknown"
    enc_df["enc_class"] = (
        enc_df["enc_class"].fillna("unknown").str.lower().str.strip()
    )

    # ── Derive local hour from UTC timestamps (cohort B only) ─────────────────
    if "ts_ms" in enc_df.columns:
        enc_df["datetime_utc"] = pd.to_datetime(
            enc_df["ts_ms"], unit="ms", utc=True, errors="coerce"
        )
        from config.settings import SITE_UTC_OFFSETS
        utc_offset = enc_df["site"].map(SITE_UTC_OFFSETS).fillna(-6)
        enc_df["hour_local"] = (enc_df["datetime_utc"].dt.hour + utc_offset) % 24

    n_c = int((enc_df["site"] == "cohort_a").sum()) if "site" in enc_df.columns else "?"
    n_t = int((enc_df["site"] == "cohort_b").sum()) if "site" in enc_df.columns else "?"
    n_p = enc_df["pid"].nunique() if "pid" in enc_df.columns else "?"
    print(
        f"\n✓ Loaded {len(enc_df):,} encounters from {n_p} participants "
        f"(Cohort A: {n_c}, Cohort B: {n_t})"
    )
    return enc_df


# ─────────────────────────────────────────────────────────────────────────────
# Participant summary
# ─────────────────────────────────────────────────────────────────────────────

def make_participant_summary(enc_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate encounter-level data to one row per participant.

    Columns produced:
        pid, site, n_encounters,
        n_<class>, pct_<class>  (for each class in CLASS_ORDER),
        compliance_rate,
        mean_speed_imu_kmh_min, median_speed_imu_kmh_min,
        mean_zero_run_s, median_zero_run_s  (cohort A only)
    """
    if enc_df is None or enc_df.empty:
        return pd.DataFrame()

    from config.settings import CLASS_ORDER
    rows = []
    for pid, grp in enc_df.groupby("pid"):
        n = len(grp)
        row: dict = {"pid": pid}

        # Site
        if "site" in grp.columns:
            row["site"] = grp["site"].iloc[0]

        row["n_encounters"] = n
        vc = grp["enc_class"].value_counts()
        for cls in CLASS_ORDER:
            cnt = int(vc.get(cls, 0))
            row[f"n_{cls}"]   = cnt
            row[f"pct_{cls}"] = round(100.0 * cnt / n, 2) if n > 0 else 0.0

        # Compliance = full_stop + rolling_stop (broadly)
        compliant = row.get("n_full_stop", 0) + row.get("n_rolling_stop", 0)
        row["compliance_rate"] = round(100.0 * compliant / n, 2) if n > 0 else 0.0

        # Speed stats
        for spd_col in ["speed_imu_kmh_min", "speed_min"]:
            if spd_col in grp.columns:
                vals = pd.to_numeric(grp[spd_col], errors="coerce").dropna()
                if len(vals):
                    row["mean_speed_imu_kmh_min"]   = round(float(vals.mean()), 3)
                    row["median_speed_imu_kmh_min"] = round(float(vals.median()), 3)
                break

        # Stop duration stats (cohort A pipeline)
        if "zero_run_s" in grp.columns:
            stop_enc = grp[grp["enc_class"].isin(["full_stop", "candidate_full_stop"])]
            vals = pd.to_numeric(stop_enc["zero_run_s"], errors="coerce").dropna()
            if len(vals):
                row["mean_zero_run_s"]   = round(float(vals.mean()), 3)
                row["median_zero_run_s"] = round(float(vals.median()), 3)

        rows.append(row)

    return pd.DataFrame(rows)
