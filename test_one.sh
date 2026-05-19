#!/usr/bin/env bash
# test_one.sh
# ===========
# Runs the full pipeline end-to-end for a single participant and
# opens the output plots.
#
# Usage:
#   bash test_one.sh C101
#   bash test_one.sh C101 --show     # display plots on screen too
#
# Requirements:
#   export STOP_SIGN_BASE_DIR=/path/to/your/project
#   conda activate batch_env

set -e  # stop on first error

PID=${1:?Usage: bash test_one.sh C101}
SHOW=${2:-""}
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
PIPE="$REPO_DIR/pipeline"

if [ -z "$STOP_SIGN_BASE_DIR" ]; then
  echo "ERROR: STOP_SIGN_BASE_DIR is not set."
  echo "  Run: export STOP_SIGN_BASE_DIR=/path/to/your/project"
  exit 1
fi

echo ""
echo "══════════════════════════════════════════════════════"
echo "  End-to-end test: $PID"
echo "  Data root: $STOP_SIGN_BASE_DIR"
echo "══════════════════════════════════════════════════════"

run() {
  local step="$1"; shift
  echo ""
  echo "── Step $step ──────────────────────────────────────────"
  python "$PIPE/${step}"*.py --pid "$PID"
}

run 02   # IMU rotation
run 03   # merge + downsample
run 04   # Kalman filter speed
run 05   # map matching
run 06   # associate stop signs
run 07   # extract stop windows
run 08   # filter stop windows
run 09   # bearing filter
run 10   # traffic signal filter
run 11   # directional quality filter
run 12   # speed limit filter
run 13   # minor stop filter
run 14   # road bleed filter
run 15   # merge KF speed
run 16   # build freeflow baseline
run 17a  # classify cohort A

echo ""
echo "── Generating plots ────────────────────────────────────"
python "$REPO_DIR/app.py" \
  --pids "$PID" \
  --out "$STOP_SIGN_BASE_DIR/outputs/test_${PID}" \
  --verbose \
  $( [ "$SHOW" = "--show" ] && echo "--show" )

echo ""
echo "══════════════════════════════════════════════════════"
echo "  Done. Plots saved to:"
echo "  $STOP_SIGN_BASE_DIR/outputs/test_${PID}/"
echo "══════════════════════════════════════════════════════"
