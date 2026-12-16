#!/usr/bin/env bash
# LIVE (ROS, real time) evaluation: every arm in one or more conditions, one launch per arm (each exits by itself).
# usage: bash run_live_all.sh "bodek_cw monza_mu0.5" [n_starts=5] [episode_s=60] [opponent=false] [rviz=false]
# time: n_starts x episode_s x 6 arms per condition (5 x 60 s x 6 = 30 min)
CONDS=${1:-monza_cw}; N=${2:-5}; EP=${3:-60.0}; OPP=${4:-false}; RVIZ=${5:-false}
ARMS="scratch_filterOFF scratch_filterON ftcontrol_filterOFF ftcontrol_filterON ftfilter_filterOFF ftfilter_filterON"
for C in $CONDS; do
  for A in $ARMS; do
    echo "=== $C / $A"
    ros2 launch robustness_eval_racer live_eval_launch.py condition:=$C arm:=$A n_starts:=$N episode_s:=$EP opponent:=$OPP rviz:=$RVIZ
    sleep 2
  done
done
echo "results: ~/robustness_eval_results/live/<condition>/live_episodes.csv"
