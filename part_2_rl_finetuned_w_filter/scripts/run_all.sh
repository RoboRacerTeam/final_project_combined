#!/usr/bin/env bash
# Headless full evaluation on the UNSEEN maps only (Bodek, Monza, track3_loop), each at 4 friction levels (nominal, 0.5, 0.3, 1.5),
# x (solo + 1 gap-follow opponent) x 6 arms, twice (trained speed 6.0 and cap 3.5). The training map (Spielberg) is not included.
# 5th argument 'sanity' adds the Spielberg conditions (labelled SANITY, never pooled).
# usage (inside the container, after sourcing the workspace):
#   bash $(ros2 pkg prefix robustness_eval_racer)/share/robustness_eval_racer/scripts/run_all.sh [seeds=10] [workers=8] [secs=60]
set -e
SEEDS=${1:-10}; WORKERS=${2:-8}; SECS=${3:-60}; DIRECTION=${4:-cw}   # cw (default, = Spielberg training direction) | ccw | both
SANITY=""; [ "${5:-}" = "sanity" ] && SANITY="--include_training_map"
OUT=${ROBUSTNESS_OUT:-$HOME/robustness_eval_results/run_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$OUT"
for CAP in 6.0 3.5; do
  ros2 run robustness_eval_racer run_eval --opponent both $SANITY --direction "$DIRECTION" --seeds "$SEEDS" --secs "$SECS" --workers "$WORKERS" \
       --max_speed "$CAP" --out "$OUT/cap_$CAP" 2>&1 | grep -v -i "integrator is RK4" | tee "$OUT/cap_$CAP.log"
done
echo "results: $OUT/cap_6.0 and $OUT/cap_3.5 (summary.csv, pooled_arms_unseen.csv, primary_ftfilterON_vs_ftcontrolON.csv, episodes.csv)"
