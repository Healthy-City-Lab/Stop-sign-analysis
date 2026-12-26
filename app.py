#!/usr/bin/env python3
"""
app.py — Stop Sign Behaviour Analysis
======================================
Generates three plots from pre-classified encounter data:

  1. Classification distribution  (stacked bar per participant + summary by site)
  2. Minimum approach speed       (violin plot by classification)
  3. Stop duration                (violin plot for stopping encounters)

Quick start
-----------
    # Set your data directory:
    export STOP_SIGN_BASE_DIR=/path/to/your/project

    # Run analysis — saves plots to outputs/stop_sign_plots/
    python app.py

    # Specific participants only:
    python app.py --pids C001 C002 T003

    # Custom output folder:
    python app.py --out /path/to/my/figures

    # Show plots on-screen as well (requires a display):
    python app.py --show

    # Verbose loading:
    python app.py --verbose

Usage as a library
------------------
    from app import run_analysis
    enc_df, part_df, paths = run_analysis(pids=["C001", "C002"])
"""
import argparse
import sys
from pathlib import Path

# ── make sure local modules resolve regardless of working directory ───────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt

from config.settings import CALGARY_ENC_DIR, TORONTO_WIN_DIR, OUTPUT_DIR
from core.data_loader import load_encounters, make_participant_summary
from analysis.stop_analysis import (
    classification_breakdown,
    speed_stats_by_class,
    stop_duration_stats,
    participant_class_table,
)
from plots.visualizations import (
    classification_stacked_bar,
    classification_summary_bar,
    speed_distribution,
    stop_duration_distribution,
)


# ─────────────────────────────────────────────────────────────────────────────
def run_analysis(
    pids: list = None,
    cohort_a_dir: Path = None,
    cohort_b_dir: Path = None,
    output_dir: Path = None,
    show: bool = False,
    verbose: bool = True,
) -> tuple:
    """
    Load data and produce all three target plots.

    Parameters
    ----------
    pids : list of str, optional
        Participant IDs to include.  None = all participants found on disk.
    cohort_a_dir : Path, optional
        Override STOP_SIGN_COHORT_A_DIR.
    cohort_b_dir : Path, optional
        Override STOP_SIGN_COHORT_B_DIR.
    output_dir : Path, optional
        Override STOP_SIGN_OUTPUT_DIR.
    show : bool
        If True, display figures interactively (requires a display).
    verbose : bool
        Print loading and analysis progress.

    Returns
    -------
    tuple of (enc_df, part_df, saved_paths)
        enc_df      : encounter-level DataFrame
        part_df     : participant-level summary DataFrame
        saved_paths : list of Path objects for saved figures
    """
    out = Path(output_dir or OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  STOP SIGN BEHAVIOUR ANALYSIS")
    print("═" * 60)

    enc_df = load_encounters(
        pids=pids,
        cohort_a_dir=cohort_a_dir,
        cohort_b_dir=cohort_b_dir,
        verbose=verbose,
    )

    if enc_df.empty:
        print("[ERROR] No data loaded. Check your paths in config/settings.py")
        return enc_df, None, []

    part_df = make_participant_summary(enc_df)

    saved: list = []

    # ── Plot 1a: stacked bar per participant ───────────────────────────────────
    print("\n[1/3] Classification plots…")
    if not part_df.empty:
        p = out / "01a_classification_per_participant.png"
        fig = classification_stacked_bar(
            part_df, title="Stop Sign Classification per Participant",
            save_path=p,
        )
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p)

    # ── Plot 1b: summary bar by site ──────────────────────────────────────────
    if "site" in enc_df.columns and enc_df["site"].nunique() > 1:
        bd = classification_breakdown(enc_df, group_by="site")
        if not bd.empty:
            p = out / "01b_classification_by_site.png"
            fig = classification_summary_bar(
                bd, group_col="site",
                title="Classification Distribution by Site",
                save_path=p,
            )
            if show:
                plt.show()
            plt.close(fig)
            saved.append(p)
    else:
        # Single-site or unknown — show overall breakdown
        enc_df_tmp = enc_df.copy()
        enc_df_tmp["cohort"] = "all"
        bd = classification_breakdown(enc_df_tmp, group_by="cohort")
        if not bd.empty:
            p = out / "01b_classification_overall.png"
            fig = classification_summary_bar(
                bd, group_col="cohort",
                title="Overall Classification Distribution",
                save_path=p,
            )
            if show:
                plt.show()
            plt.close(fig)
            saved.append(p)

    # ── Plot 2: minimum approach speed ────────────────────────────────────────
    print("\n[2/3] Minimum approach speed distribution…")
    spd_col = next(
        (c for c in ["speed_imu_kmh_min", "speed_min"] if c in enc_df.columns), None
    )
    if spd_col:
        stats_df = speed_stats_by_class(enc_df, spd_col=spd_col)
        if verbose and not stats_df.empty:
            print(stats_df.to_string(index=False))
        p = out / "02_min_approach_speed.png"
        fig = speed_distribution(
            enc_df, spd_col=spd_col,
            title="Minimum Approach Speed by Classification",
            save_path=p,
        )
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p)
    else:
        print("  [SKIP] No speed column found in data")

    # ── Plot 3: stop duration ─────────────────────────────────────────────────
    print("\n[3/3] Stop duration distribution…")
    if "zero_run_s" in enc_df.columns:
        dur_stats = stop_duration_stats(enc_df)
        if verbose and not dur_stats.empty:
            print(dur_stats.to_string(index=False))
        p = out / "03_stop_duration.png"
        fig = stop_duration_distribution(
            enc_df, dur_col="zero_run_s",
            title="Stop Duration (Full Stop Encounters)",
            save_path=p,
        )
        if show:
            plt.show()
        plt.close(fig)
        saved.append(p)
    else:
        print("  [SKIP] zero_run_s column not present (cohort B data does not carry this column)")

    # ── Save summary CSVs ─────────────────────────────────────────────────────
    enc_csv  = out / "encounter_summary.csv"
    part_csv = out / "participant_summary.csv"
    enc_df.to_csv(enc_csv, index=False)
    part_df.to_csv(part_csv, index=False)
    saved += [enc_csv, part_csv]

    print("\n" + "═" * 60)
    print(f"  Done.  {len([p for p in saved if str(p).endswith('.png')])} plots saved to:")
    print(f"  {out}")
    print("═" * 60 + "\n")

    return enc_df, part_df, saved


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stop Sign Behaviour Analysis — generates classification, "
                    "speed, and stop-duration plots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  python app.py
  python app.py --pids C001 C002 T003
  python app.py --cohort-a-dir /data/stop_classification_v5c_final5
  python app.py --out /results/figures --show
  python app.py --verbose
        """,
    )
    p.add_argument(
        "--pids", nargs="*", default=None,
        metavar="PID",
        help="Participant IDs to include (e.g. C001 C002 T003).  "
             "Default: all participants found on disk.",
    )
    p.add_argument(
        "--cohort-a-dir", default=None, metavar="DIR",
        help="Path to cohort A encounter CSVs "
             "(overrides STOP_SIGN_COHORT_A_DIR env var and settings.py).",
    )
    p.add_argument(
        "--cohort-b-dir", default=None, metavar="DIR",
        help="Path to cohort B window CSVs "
             "(overrides STOP_SIGN_COHORT_B_DIR env var and settings.py).",
    )
    p.add_argument(
        "--out", default=None, metavar="DIR",
        help="Output directory for figures and CSVs "
             "(overrides STOP_SIGN_OUTPUT_DIR env var).",
    )
    p.add_argument(
        "--show", action="store_true",
        help="Display plots interactively (requires a GUI / display).",
    )
    p.add_argument(
        "--verbose", action="store_true",
        help="Print per-participant loading counts and per-class statistics.",
    )
    return p


def main():
    args = _build_parser().parse_args()
    run_analysis(
        pids=args.pids,
        cohort_a_dir=Path(args.cohort_a_dir) if args.cohort_a_dir else None,
        cohort_b_dir=Path(args.cohort_b_dir) if args.cohort_b_dir else None,
        output_dir=Path(args.out) if args.out else None,
        show=args.show,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
