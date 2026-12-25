#!/usr/bin/env python3
"""
19_classify_final.py
Final stop classes on the rebuilt speed (rules in core/freeflow.py).
Input:  REVISED_CLASS_DIR/<PID>_encounter_classification_revised_median.csv  (step 17r:
            zero_run_s, min_combined_speed_kmh, maxspeed_kmh_context, exclude_yield_sign)
        WINDOWS_FINAL5_DIR/<PID>_final5_keep.csv                             (step 15b: window rows)
        STOPS_DIR/<PID>_merged_12p5hz_with_mapmatch_stops_v5.csv             (step 06: continuous rows)
        SPEED_DIR/<PID>_merged_12p5hz_with_kf_speed.csv                      (step 04r: rebuilt speed)
Output: FINAL_CLASS_DIR/<PID>_final_classes.csv  and  FINAL_CLASS_DIR/ALL_final_classes.csv

Columns (no positions):
    participant_id, encounter_id, zero_run_s, v_min_comb, exclude_yield_sign, class_17r,
    class_final          main result: free-flow windows on the selected speed (rebuilt by default)
    class_final_gpsref   sensitivity: free-flow windows on GPS speed (as the original manuscript helper)
    n, k, dur, D3        higher-speed encounters: window samples, split index, duration (s), ordered drop (km/h)
    tier_*, nwin_*, ref_*  reference tier, number of matched free-flow windows, P50 reference (km/h)

Usage:
    python pipeline/19_classify_final.py                 # all participants with a 17r file
    python pipeline/19_classify_final.py --pid C001
    python pipeline/19_classify_final.py --combine-only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (FINAL_CLASS_DIR, REVISED_CLASS_DIR, SPEED_DIR, STOPS_DIR,  # noqa: E402
                             WINDOWS_FINAL5_DIR)
from core import freeflow as F  # noqa: E402

SPEED_TOL_S = 0.08     # rebuilt speed joined to the continuous rows by nearest time within 80 ms


def run_pid(pid: str) -> pd.DataFrame:
    t0 = time.time()
    E = pd.read_csv(REVISED_CLASS_DIR / f"{pid}_encounter_classification_revised_median.csv")
    keep = ["participant_id", "encounter_id", "zero_run_s", "min_combined_speed_kmh", "maxspeed_kmh_context",
            "revised_class", "exclude_yield_sign"]
    E = E[[c for c in keep if c in E.columns]].rename(columns={"min_combined_speed_kmh": "v_min_comb",
                                                               "revised_class": "class_17r"})
    if "participant_id" not in E:
        E.insert(0, "participant_id", pid)
    E["class_final"] = [F.low_class(z, v) for z, v in zip(E.zero_run_s.astype(float), E.v_min_comb.astype(float))]
    E["limit"] = pd.to_numeric(E.get("maxspeed_kmh_context"), errors="coerce").map(F.canonicalize_limit)
    hs = E[E.class_final == "HIGH"].copy()
    info = ""
    if len(hs):
        w = pd.read_csv(WINDOWS_FINAL5_DIR / f"{pid}_final5_keep.csv",
                        usecols=lambda c: c in {"encounter_id", "hawkUtcTime_ms", "window_dist_m", "speed", "speed_kf_kmh"})
        w = w[w.encounter_id.isin(hs.encounter_id)]
        w["v"] = pd.to_numeric(w.get("speed_kf_kmh"), errors="coerce").fillna(pd.to_numeric(w.speed, errors="coerce"))
        w = w.dropna(subset=["v"]).sort_values(["encounter_id", "hawkUtcTime_ms"])
        hs, need = F.encounter_drop_stats(hs, w)

        df, diag = F.load_control_file(STOPS_DIR / f"{pid}_merged_12p5hz_with_mapmatch_stops_v5.csv", pid)
        if df.empty:
            raise RuntimeError(f"{pid}: no free-flow rows ({diag.get('status')})")
        Wg = F.windows(df, need)                     # GPS-speed reference (sensitivity)
        R = pd.read_csv(SPEED_DIR / f"{pid}_merged_12p5hz_with_kf_speed.csv",
                        usecols=["hawkUtcTime_ms", "speed_kf_kmh"],
                        dtype={"hawkUtcTime_ms": "int64", "speed_kf_kmh": "float32"})
        R["_t"] = R.hawkUtcTime_ms / 1000.0
        df["_row"] = np.arange(len(df))
        m = pd.merge_asof(df[["_t", "_row"]].sort_values("_t"), R[["_t", "speed_kf_kmh"]].sort_values("_t"),
                          on="_t", direction="nearest", tolerance=SPEED_TOL_S).sort_values("_row")
        vr = m.speed_kf_kmh.to_numpy(float)
        cover = float(np.isfinite(vr).mean())
        # Free-flow rows were selected (incl. the IQR fences) on the continuous file's speed;
        # the windows themselves use the selected (rebuilt) speed, as in the original analysis.
        df["speed_kmh"] = vr
        df["_eligible"] = df["_eligible"].to_numpy(bool) & np.isfinite(vr) & (vr >= F.MIN_FREEFLOW_SPEED_KMH)
        Wr = F.windows(df, need)
        del df, R, m
        hs = F.classify_high(hs, Wr, "class_rs")
        hs = F.classify_high(hs, Wg, "class_gpsref")
        info = f", speed coverage of continuous rows {cover:.1%}"
        cols = ["encounter_id", "class_rs", "class_gpsref", "n", "k", "dur", "D3", "tier_class_rs", "nwin_class_rs",
                "ref_class_rs", "tier_class_gpsref", "nwin_class_gpsref", "ref_class_gpsref"]
        E = E.drop(columns="class_final").merge(hs[[c for c in cols if c in hs.columns]], on="encounter_id", how="left")
        low = pd.Series([F.low_class(z, v) for z, v in zip(E.zero_run_s.astype(float), E.v_min_comb.astype(float))],
                        index=E.index)
        E["class_final"] = E.class_rs.fillna(low)
        E["class_final_gpsref"] = E.class_gpsref.fillna(low)
        E = E.drop(columns=["class_rs", "class_gpsref"])
    else:
        E["class_final_gpsref"] = E.class_final
    E = E.drop(columns=["maxspeed_kmh_context"], errors="ignore")
    print(f"{pid}: {len(E)} encounters, {len(hs)} higher-speed{info}, {time.time() - t0:.0f} s | "
          f"{E.class_final.value_counts().to_dict()}", flush=True)
    return E


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None, metavar="PID")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--combine-only", action="store_true")
    a = ap.parse_args()
    FINAL_CLASS_DIR.mkdir(parents=True, exist_ok=True)
    if not a.combine_only:
        pids = sorted(f.name.split("_")[0] for f in REVISED_CLASS_DIR.glob("*_encounter_classification_revised_median.csv"))
        if a.pids:
            pids = [p for p in pids if p.upper() in {x.upper() for x in a.pids}]
        for pid in pids:
            out = FINAL_CLASS_DIR / f"{pid}_final_classes.csv"
            if out.exists() and not a.force:
                print(f"{pid}: SKIP (already exists)")
                continue
            run_pid(pid).to_csv(out, index=False)
    parts = sorted(FINAL_CLASS_DIR.glob("*_final_classes.csv"))
    parts = [p for p in parts if not p.name.startswith("ALL_")]
    if parts:
        A = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        A.to_csv(FINAL_CLASS_DIR / "ALL_final_classes.csv", index=False)
        print(f"combined: {len(A)} encounters, {A.participant_id.nunique()} participants")


if __name__ == "__main__":
    main()
