# Changelog

## 2.0.0 — rebuilt speed and final stop classes

### Added
- `pipeline/04r_rebuild_speed.py` + `core/speed_rebuild.py`: rebuilt 12.5 Hz
  speed (segment de-overlap, each GPS fix used once with latency correction,
  per-trip accelerometer fit, Kalman filter + RTS smoother, no long dead
  reckoning). Same file and column names as step 04, so steps 15 and 17r read
  it unchanged.
- `pipeline/19_classify_final.py` + `core/freeflow.py`: final classes (full /
  brief / rolling stop, moderate deceleration, no stop). The higher-speed
  branch compares the ordered speed drop before the sign with the driver's
  own matched free-flow windows. A GPS-reference version is included for
  sensitivity checks.
- `pipeline/01_prepare_pipeline_inputs.py`, `pipeline/15b_sign_road_approach_filter.py`,
  `pipeline/17r_classify_freeflow_50m_median.py`.
- `config/excluded_sign_ids.txt` (empty) and `STOP_SIGN_EXCLUDED_SIGNS`.
- `STOP_SIGN_SPEED_SOURCE` (`rebuilt` default, `kf` legacy), `STOP_SIGN_REBUILT_SPEED_DIR`,
  `STOP_SIGN_FINAL_CLASS_DIR`.
- `tools/validate_speed_vs_can.py`, `tools/synthetic.py`, `tests/test_core.py`.
- `docs/METHODS.md` (rules, thresholds and their basis) and `docs/LIMITATIONS.md`.

### Changed
- Steps 15 and 17r read the speed selected by `STOP_SIGN_SPEED_SOURCE`.
- Step 02: calibration window for stationary periods widened to 8–300 s.
- Step 03 accepts both cohort prefixes.
- Step 17a writes explicit columns when a participant has no encounters.
- Examples use placeholder participant codes (`C001`, `T001`, …).
- `.gitignore` blocks all common data formats and pipeline output folders.

### Deprecated
- Step 04 (legacy Kalman speed): kept only to reproduce earlier outputs.

## 1.0.0 — initial release
