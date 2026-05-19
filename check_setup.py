#!/usr/bin/env python3
"""
check_setup.py
==============
Verify your environment and data paths before running app.py.

Usage:
    python check_setup.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def check():
    print("\n" + "═" * 62)
    print("  Stop Sign Behaviour — Setup Check")
    print("═" * 62)

    # ── 1. Python packages ────────────────────────────────────────────────────
    print("\n[ Python packages ]\n")
    required = ["pandas", "numpy", "scipy", "matplotlib", "pyarrow"]
    optional = ["tqdm"]

    all_ok = True
    for pkg in required:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "?")
            print(f"  ✓  {pkg:<16}  {ver}")
        except ImportError:
            print(f"  ✗  {pkg:<16}  NOT FOUND  ← required")
            all_ok = False

    for pkg in optional:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "?")
            print(f"  ✓  {pkg:<16}  {ver}  (optional)")
        except ImportError:
            print(f"  ~  {pkg:<16}  not installed  (optional)")

    if not all_ok:
        print("\n  Install missing packages:")
        print("    conda env update -f environment.yml")
        print("    # or")
        print("    pip install -r requirements.txt")

    # ── 2. Config paths ───────────────────────────────────────────────────────
    print("\n[ Configured paths ]\n")
    from config.settings import (
        BASE_DIR, CALGARY_ENC_DIR, TORONTO_WIN_DIR, OUTPUT_DIR,
        STOP_SIGNS_PKL, ALBERTA_ROADS, ONTARIO_ROADS,
    )

    def _chk(path, label, required=True):
        p = Path(path)
        if p.exists():
            if p.is_dir():
                n = len(list(p.iterdir()))
                print(f"  ✓  {label}")
                print(f"       {p}  ({n} items)")
            else:
                kb = p.stat().st_size / 1024
                print(f"  ✓  {label}")
                print(f"       {p}  ({kb:.0f} KB)")
        elif required:
            print(f"  ✗  {label}  ← NOT FOUND")
            print(f"       expected: {p}")
        else:
            print(f"  ~  {label}  (optional — not found)")
            print(f"       expected: {p}")

    _chk(BASE_DIR,         "BASE_DIR (project root)")
    _chk(CALGARY_ENC_DIR,  "Cohort A encounter CSVs  (STOP_SIGN_COHORT_A_DIR)")
    _chk(TORONTO_WIN_DIR,  "Cohort B window CSVs     (STOP_SIGN_COHORT_B_DIR)")

    print()
    _chk(STOP_SIGNS_PKL,   "Stop signs PKL  (pipeline only)", required=False)
    _chk(ALBERTA_ROADS,    "Alberta roads   (pipeline only)", required=False)
    _chk(ONTARIO_ROADS,    "Ontario roads   (pipeline only)", required=False)

    # ── 3. Encounter file inventory ───────────────────────────────────────────
    print("\n[ Encounter file inventory ]\n")
    import re

    c_dir = Path(CALGARY_ENC_DIR)
    t_dir = Path(TORONTO_WIN_DIR)

    if c_dir.exists():
        c_files = sorted(c_dir.glob("C*_encounter_classification_*.csv"))
        if c_files:
            print(f"  Cohort A CSVs found: {len(c_files)}")
            for f in c_files[:5]:
                kb = f.stat().st_size / 1024
                print(f"    {f.name}  ({kb:.0f} KB)")
            if len(c_files) > 5:
                print(f"    … and {len(c_files) - 5} more")
        else:
            print("  ✗  No C*_encounter_classification_*.csv files found")
            print(f"       in: {c_dir}")
    else:
        print(f"  Cohort A directory not found: {c_dir}")

    print()
    if t_dir.exists():
        t_files = sorted(
            f for f in t_dir.glob("T*.csv")
            if "Zone.Identifier" not in f.name
        )
        if t_files:
            print(f"  Cohort B CSVs found: {len(t_files)}")
            for f in t_files[:5]:
                kb = f.stat().st_size / 1024
                print(f"    {f.name}  ({kb:.0f} KB)")
            if len(t_files) > 5:
                print(f"    … and {len(t_files) - 5} more")
        else:
            print("  ~  No T*.csv files found (cohort B is optional)")
    else:
        print(f"  Cohort B directory not found (optional): {t_dir}")

    # ── 4. Quick column check ─────────────────────────────────────────────────
    print("\n[ Column check — first available cohort A file ]\n")
    if c_dir.exists():
        sample = next(c_dir.glob("C*_encounter_classification_*.csv"), None)
        if sample:
            import pandas as pd
            df = pd.read_csv(sample, nrows=3)
            required_cols = {"enc_class", "participant_id", "encounter_id"}
            nice_cols     = {"min_combined_speed_kmh", "zero_run_s", "speed_drop_kmh"}
            found = set(df.columns)
            print(f"  File: {sample.name}")
            print(f"  Rows (sample): {len(df)}")
            for col in sorted(required_cols):
                sym = "✓" if col in found else "✗"
                print(f"  {sym}  {col}")
            for col in sorted(nice_cols):
                sym = "✓" if col in found else "~"
                label = "" if col in found else "  (optional — stop duration/speed plots)"
                print(f"  {sym}  {col}{label}")

    # ── 5. Next steps ─────────────────────────────────────────────────────────
    print("\n" + "═" * 62)
    print("  Next steps:")
    print()
    print("  1. Set your data path:")
    print("       export STOP_SIGN_BASE_DIR=/path/to/your/project")
    print()
    print("  2. Run the analysis:")
    print("       python app.py")
    print()
    print("  3. Or specify a participant subset:")
    print("       python app.py --pids C101 C108 T103")
    print()
    print("  4. See all options:")
    print("       python app.py --help")
    print("═" * 62 + "\n")


if __name__ == "__main__":
    check()
