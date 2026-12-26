# Changelog

## 2.0.0 — more filtering of stop-sign encounters and updated stop classes

### Added

- `pipeline/15b_sign_road_approach_filter.py`: removes encounters where the
  vehicle was not on the sign's road or the sign does not face the direction
  of travel.
- `config/excluded_sign_ids.txt` (empty) and `STOP_SIGN_EXCLUDED_SIGNS`:
  specific sign locations can be excluded from classification.
- `pipeline/17r_classify_freeflow_50m_median.py`: 50-m free-flow windows for
  each driver.
- `pipeline/19_classify_final.py` + `core/freeflow.py`: final classes (full /
  brief / rolling stop, moderate deceleration, no stop). The higher-speed
  branch compares the ordered speed drop before the sign with the driver's
  own matched free-flow windows. A GPS-reference version is included for
  sensitivity checks.
- `pipeline/01_prepare_pipeline_inputs.py`: prepares the input files.
- `STOP_SIGN_FINAL_CLASS_DIR`.
- `tools/synthetic.py` (synthetic example data) and `tests/test_core.py`.
- `docs/METHODS.md` (rules, thresholds and their basis) and `docs/LIMITATIONS.md`.

### Changed

- Step 02: calibration window for stationary periods widened to 8–300 s.
- Step 03 accepts both cohort prefixes.
- Step 17a writes explicit columns when a participant has no encounters.
- Examples use placeholder participant codes (`C001`, `T001`, …).
- `.gitignore` blocks all common data formats and pipeline output folders.

## 1.0.0 — initial release
