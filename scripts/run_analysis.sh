#!/bin/bash
# Every analysis of the thesis results (Ch. 6), then the figures.
#
# Usage, from the repository root:
#   scripts/run_analysis.sh                 all steps
#   scripts/run_analysis.sh benchmark own   only these steps
#   FORCE=1 scripts/run_analysis.sh own     redo a step even if its results exist
#
# Steps (results go to results/, figures to thesis/figures/):
#   benchmark    35 Benchmark subjects, the 6 speller targets, all methods, with and
#                without artifact rejection; artifact ratios               (~25 min)
#   benchmark40  35 subjects, all 40 targets, CCA/FBCCA/TRCA family: the check
#                against Wang et al. 2017 and Nakanishi et al. 2018        (~90 min)
#   own          the four own calibrations: methods vs. window, latency sweep,
#                cross-session transfer, artifact ratios                   (~25 min)
#   online       every online run (data/online_runs.csv), replayed at other
#                latencies                                                  (~3 min)
#   timing       flip logs of the own sessions (calibrations and the online runs of
#                the thesis) and the flicker tests up to them              (seconds)
#   keystroke    copying the 500 phrases with and without suggestions, then
#                100 phrases with simulated classifier errors               (~40 min)
#   figures      thesis/figures/make_results.py: every figure whose results exist
# A step is skipped if its main result file exists, unless FORCE=1.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
OUT=results
# The own dataset (thesis Sec. 4.1): four 10-block calibrations, all of the author
SESSION1=data/recordings/S02_20261116_195733.npz    # Nov 16
SESSION2=data/recordings/S01_20261125_184924.npz    # Nov 25
SESSION3=data/recordings/S01_20261127_190432.npz    # Nov 27
SESSION4=data/recordings/S01_20261201_192939.npz    # Dec 1 (the one that trained the online runs)
SESSIONS="$SESSION1 $SESSION2 $SESSION3 $SESSION4"
OWN_LATENCY=0.14         # s, Benchmark's value; no session has the Nov 10 timestamp lead
SUBJECTS=$(seq -s ' ' 1 35)

needed() {  # needed <file>: true if the step that makes <file> must run
  [ "${FORCE:-0}" = 1 ] || [ ! -f "$1" ]
}

step_benchmark() {
  local missing
  missing=$(for s in $SUBJECTS; do [ -f data/benchmark/S$s.mat ] || echo -n "S$s "; done)
  if [ -n "$missing" ]; then
    echo "Missing Benchmark files: $missing(see PLAN.md, Tools: Datasets)"; exit 1
  fi
  if needed $OUT/benchmark_6.csv; then
    $PY scripts/compare_methods.py --data benchmark --subjects $SUBJECTS --name benchmark_6
  fi
  if needed $OUT/benchmark_6_raw.csv; then
    $PY scripts/compare_methods.py --data benchmark --subjects $SUBJECTS \
      --trial-ratio 0 --channel-ratio 0 --name benchmark_6_raw
  fi
  if needed $OUT/ratios_benchmark_trials.csv; then
    $PY scripts/artifact_ratios.py --data benchmark --subjects $SUBJECTS --window 2 \
      --name ratios_benchmark
  fi
}

step_benchmark40() {
  if needed $OUT/benchmark_40.csv; then
    $PY scripts/compare_methods.py --data benchmark --targets all --subjects $SUBJECTS \
      --methods CCA FBCCA TRCA eTRCA FB-eTRCA --windows 0.25 0.5 0.75 1.0 1.25 1.5 1.75 2.0 \
      --name benchmark_40
  fi
}

step_own() {
  local windows="0.5 1 1.5 2 2.5 3 4"
  if needed $OUT/own.csv; then
    $PY scripts/compare_methods.py --data recording --recordings $SESSIONS \
      --latency $OWN_LATENCY --windows $windows --name own
  fi
  if needed $OUT/own_raw.csv; then
    $PY scripts/compare_methods.py --data recording --recordings $SESSIONS \
      --latency $OWN_LATENCY --windows $windows --trial-ratio 0 --channel-ratio 0 \
      --name own_raw
  fi
  if needed $OUT/own_latency.csv; then
    $PY scripts/latency_sweep.py --recordings $SESSIONS \
      --latencies 0.14 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 --windows 1 2 \
      --methods CCA FBCCA CCA-norm FBCCA-norm eTRCA FB-eTRCA --name own_latency
  fi
  if needed $OUT/cross_session.csv; then
    $PY scripts/cross_session.py --recordings $SESSIONS --windows 1 2 3 \
      --latencies $OWN_LATENCY $OWN_LATENCY $OWN_LATENCY $OWN_LATENCY --name cross_session
  fi
  if needed $OUT/ratios_own_trials.csv; then
    $PY scripts/artifact_ratios.py --data recording --recordings $SESSIONS \
      --latency $OWN_LATENCY --window 2 --name ratios_own
  fi
}

step_online() {
  if needed $OUT/online_runs.csv; then
    $PY scripts/analyse_online.py --runs data/online_runs.csv \
      --replay-latencies 0.14 0.3 0.5 0.6 0.7 --name online
  fi
}

step_timing() {
  # The flip logs of the four own sessions: the calibration and the online runs of the
  # thesis (Table 6.1). On Dec 1 only the calibration that trained the online runs and
  # the two FBCCA-norm runs (s5_run5, s5_run6); the FB-eTRCA attempts are left out.
  # Then every flicker test up to Dec 1.
  $PY scripts/analyse_timing.py data/recordings/S02_20261116_*flips.npz \
    data/recordings/S01_20261125_*flips.npz \
    data/recordings/S01_20261127_*flips.npz \
    data/recordings/S01_20261201_193816_flips.npz \
    data/recordings/S01_20261201_195911_online_flips.npz \
    data/recordings/S01_20261201_200509_online_flips.npz \
    results/timing/flicker_202610*.npz results/timing/flicker_202611*.npz \
    results/timing/flicker_20261201_*.npz --name timing
}

step_keystroke() {
  if needed $OUT/keystroke_savings_sim.csv; then
    $PY scripts/keystroke_savings.py --accuracies 0.7 0.75 0.8 0.85 0.9 0.95 1.0 \
      --name keystroke_savings
  fi
}

step_figures() {
  $PY thesis/figures/make_results.py
}

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(benchmark benchmark40 own online timing keystroke figures)
for step in "${steps[@]}"; do
  case $step in
    benchmark | benchmark40 | own | online | timing | keystroke | figures)
      echo "=== $step ==="; "step_$step" ;;
    *) echo "Unknown step: $step"; exit 1 ;;
  esac
done
