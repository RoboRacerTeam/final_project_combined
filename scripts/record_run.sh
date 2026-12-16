#!/usr/bin/env bash
# Record one run into ~/runs/<date>_<time>_<name>/
#   bag/       rosbag2 (mcap): poses, odom, scan, drive, detections, /rl/markers (predicted lines),
#              /rl/action, /rl/decision (JSON: action, mask, policy probabilities, opponent,
#              controller probabilities, predicted lines), track, map, tf
#   camera/    raw.mp4, det.mp4 (boxes + time stamp), frames.csv (one row per frame: box, depth,
#              detection in the map, why skipped) -- written by opp_detect
#   params_*.yaml   the parameters rl_ego_real / opp_controller ran with
#
# Our car (opp_detect + rl_ego_real running):   scripts/record_run.sh pass1
# Opponent car (its own pose = ground truth):    ROLE=opp scripts/record_run.sh pass1
# Ctrl+C stops.
set -u
ROOT=${RUNS:-$HOME/runs}
RUN=$ROOT/$(date +%Y%m%d_%H%M%S)${1:+_$1}${ROLE:+_$ROLE}
mkdir -p "$RUN"

if [ "${ROLE:-}" = "opp" ]; then
  TOPICS="/pf/pose/odom /odom /drive /scan /tf /tf_static"
  NODE=/opp_predict_opp_controller
else
  TOPICS="/pf/pose/odom /odom /scan /drive /opp_detection /rl/markers /rl/action /rl/decision \
/opp_predict/track /map /tf /tf_static /sensors/core"
  NODE=/opp_predict_rl_ego_real
fi

ros2 param dump "$NODE" > "$RUN/params_${NODE#/}.yaml" 2>/dev/null || echo "note: $NODE not running (no params saved)"
git -C "$(dirname "$0")/.." rev-parse --short HEAD > "$RUN/git_commit.txt" 2>/dev/null
date +%s.%N > "$RUN/start_time.txt"

ros2 bag record -o "$RUN/bag" $TOPICS > "$RUN/bag.log" 2>&1 &
BAG=$!

if [ "${ROLE:-}" != "opp" ]; then
  timeout 5 ros2 topic pub -w 1 --once /opp_predict/record std_msgs/msg/String "{data: '$RUN/camera'}" \
    > /dev/null 2>&1 || echo "WARNING: opp_detect is not running: no camera recording"
fi

stop() {
  trap - INT TERM
  if [ "${ROLE:-}" != "opp" ]; then
    timeout 5 ros2 topic pub -w 1 --once /opp_predict/record std_msgs/msg/String "{data: ''}" \
      > /dev/null 2>&1
  fi
  kill -INT "$BAG" 2>/dev/null
  wait "$BAG" 2>/dev/null
  date +%s.%N > "$RUN/stop_time.txt"
  echo
  echo "saved: $RUN"
  du -sh "$RUN"/* 2>/dev/null
  exit 0
}
trap stop INT TERM

echo "recording -> $RUN   (Ctrl+C to stop)"
wait "$BAG"
stop
