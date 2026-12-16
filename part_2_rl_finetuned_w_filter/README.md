# robustness_eval_racer v2: is the AEB-filter fine-tuned PPO more robust in NEW / unseen environments? (unseen maps, friction, opponents)

This ROS 2 package runs the three PPO models that were trained only on Spielberg (clockwise) inside the
**f1tenth_gym_ros simulator (the same f110_gym 0.2.1 the bridge wraps)** under conditions they never saw in training:
extreme friction, new maps, and an opponent car. It then reports which arm is the most stable.

"Unseen conditions" here means anything that differs from training: a different map, a different friction value,
or an opponent. (Earlier notes called this "OOD" = out-of-distribution; the term was dropped because it is unclear.)

Nothing outside this package is modified: `f1tenth_gym_ros`, `ppo_racer`, `pure_pursuit` and all checkpoints are used read-only.
Every piece of code that had to change (the bridge, the policy node) is a copy under a new name inside this package.

| arm | model | AEB filter at run time |
|---|---|---|
| `scratch_filterOFF` / `scratch_filterON` | `scratch_dynobs_custom_ppo_v4.pt` | OFF / ON |
| `ftcontrol_filterOFF` / `ftcontrol_filterON` | `finetuned_control_nofilter_pen1-0.05_lr1e-04_ego0.3_custom_ppo_ood2.pt` | OFF / ON |
| `ftfilter_filterOFF` / `ftfilter_filterON` | `finetuned_filter_aeb_penalize_pen1-0.05_lr1e-04_ego0.3_custom_ppo_ood2.pt` | OFF / ON |

* **scratch**: trained from scratch, no fine-tuning.
* **FT-filter**: fine-tuned with the AEB filter active during training (filter interventions penalized).
* **FT-control**: fine-tuned for the same budget, same settings, but without the filter (the control for FT-filter).
* **Filter** = the AEB time-to-collision speed filter from the final-project notebook (wall TTC + opponent box mask / beam TTC).
  `core.py` is a verbatim port; `test/test_parity.py` checks observation, action scaling, AEB output and policy output against the notebook
  `gf_dynamicobs_ppo_ood_v2.ipynb` (passes for all three checkpoints).

## 1. Checkpoints
* All three `.pt` files are included in `checkpoints/`. Each file is identified by the **metadata stored inside it**, not by its name
  (`config.fine_tuning` false -> scratch; `ft_variant` `no_filter_control` -> FT-control; `filter` -> FT-filter; `obs_dim` must be 110).
* Included files:
  * `scratch_dynobs_custom_ppo_v4.pt`, md5 `f3d24d52...`, v4, 1,024,000 steps, obs 110.
  * `finetuned_filter_aeb_...ood2.pt`, md5 `3cff3593...`, 1,310,720 steps, obs 110.
  * `finetuned_control_nofilter_...ood2.pt`, md5 `7b73c6ed...`, 1,318,912 steps, obs 110.
* Check any folder: `ros2 run robustness_eval_racer identify_ckpt /sim_ws/ppo_models` prints which model each file is.
* To use checkpoints from another folder: add `--ckpt_dir <folder>` to `run_eval`. A missing model skips its arms.

## 2. Install (Mac, Docker container)
1. Extract the tgz into `~/workspace/roboracer_ws/src/` -> `~/workspace/roboracer_ws/src/robustness_eval_racer/`.
2. Make it visible in the container: add one line under `volumes:` in `f1tenth_gym_ros/docker-compose.yml` (same trick as for `ppo_racer`):
   ```
         - ../robustness_eval_racer:/sim_ws/src/robustness_eval_racer
   ```
   then `cd ~/workspace/roboracer_ws/src/f1tenth_gym_ros && docker compose up -d` (the container is recreated).
3. Build inside the container:
   ```
   docker exec -it f1tenth_gym_ros-sim-1 /bin/bash
   source /opt/ros/foxy/setup.bash && cd /sim_ws && colcon build --packages-select robustness_eval_racer && source install/setup.bash
   ```
   No extra pip installs are needed (f110_gym, numpy and transforms3d are already in the image).
   When you update the folder later, overwrite it (`rsync -a --delete`) instead of `rm -rf`; deleting the folder breaks the Docker bind mount.

## 3. How friction is changed
The stock `gym_bridge` never passes vehicle parameters to the gym, so friction cannot be changed there.
The gym itself takes a `params` dict whose `mu` (default **1.0489**) is the tyre-road friction coefficient. So:
* **Headless runner**: builds the env directly with `gym.make('f110_gym:f110-v0', ..., params={..., 'mu': value})`.
* **Live (ROS) mode**: `eval_bridge` is a copy of `gym_bridge.py` (the original is untouched) that adds a `mu` ROS parameter and passes it the same way.
  It also adds `/ego_racecar/collision` and `/opp_racecar/collision` (latched until reset) and `/robustness_eval/reset` (reset both cars in one call).
  All other topics and TF frames are identical to the original.
* Friction applies to the whole track (both cars). Values, relative to the training value 1.0489:
  **0.5** (about x0.48, wet or dusty floor), **0.3** (about x0.29, nearly ice), **1.5** (about x1.43, sticky tyres).
  The final-project notebook only tested x0.8 and x0.6, so these are much more extreme.
* Caveat: the f110_gym single-track model uses linear tyres, and `mu` scales the cornering stiffness. There is no force saturation (no real sliding):
  low `mu` gives understeer (the car is pushed wide), high `mu` gives a stronger yaw response. Longitudinal limits (a_max 9.51) do not depend on `mu`.
  Below 0.5 m/s the model switches to kinematic and `mu` has no effect.

## 4. Conditions, maps and driving direction
**The project question is: is the model fine-tuned with the AEB filter more robust in NEW / unseen environments?**
Therefore the **default condition set uses only the unseen maps** (Bodek, Monza, `track3_loop`), each at four friction levels.
**The training map (Spielberg) is excluded from the defaults and from every pooled result.** It stays available only as an explicitly
named sanity check (see the end of this section).

**Every map defaults to CLOCKWISE (CW)**, the direction Spielberg was trained in. Default direction per map: **Bodek = CW, Monza = CW, track3_loop = CW** (Spielberg = CW).
Result tables and CSVs state the direction of every condition (`direction` column, `[direction: cw]` in table headers, and `_cw` / `_ccw` in condition names).

| condition (default) | map | default direction | mu | notes |
|---|---|---|---|---|
| `bodek_cw` | Bodek (1.4 m wide in places, 74.7 m lap) | CW | 1.0489 | unseen map, training friction |
| `bodek_mu0.5`, `bodek_mu0.3`, `bodek_mu1.5` | Bodek | CW | 0.5 / 0.3 / 1.5 | unseen map + changed friction |
| `monza_cw` | Monza (f1tenth_racetracks, 446 m) | CW | 1.0489 | unseen map, training friction |
| `monza_mu0.5`, `monza_mu0.3`, `monza_mu1.5` | Monza | CW | 0.5 / 0.3 / 1.5 | unseen map + changed friction |
| `track3_loop_cw` | `track3_edited` closed into one loop (narrow hallway) | CW | 1.0489 | unseen map, training friction; centre line is an approximation |
| `track3_loop_mu0.5`, `track3_loop_mu0.3`, `track3_loop_mu1.5` | track3_loop | CW | 0.5 / 0.3 / 1.5 | unseen map + changed friction |

That is 12 conditions; each is run solo and with one opponent (`--opponent both`), so 24 condition settings.
Aliases: `bodek_nominal`, `monza_nominal`, `track3_loop_nominal` = the `*_cw` nominal-friction conditions.

* **Training-map sanity check (optional, never pooled):** `spielberg_nominal`, `spielberg_mu0.5`, `spielberg_mu0.3`, `spielberg_mu1.5`.
  Add them with `--include_training_map`, or name one explicitly with `--conditions ...,spielberg_nominal`.
  Their tables are labelled `[SANITY: TRAINING map, never pooled]` and they are listed at the end of the primary comparison, marked SANITY.
* **Reversing the direction**: every map can also be driven counter-clockwise (CCW).
  * `--direction cw|ccw|both` on `run_eval` (default `cw`; `both` runs every condition in both directions). `run_all.sh` takes it as its 4th argument.
  * Or name it per condition: `bodek_ccw`, `monza_mu0.5_ccw`, ... (an explicit `_cw` / `_ccw` suffix overrides `--direction`).
  * Live mode: `direction:=ccw`, or `condition:=bodek_ccw`.
  * A reversed run uses the same map image with the centre line reversed (start headings and driving direction flip); reversed centre lines are shipped in `maps/*_ccw*.csv`.
* Start positions are evenly spaced along one lap (on the centre line, pointing along travel) and fixed per seed index.
* `--opponent on|both`: one gap-follow opponent 8 m ahead (top speed 3.0 m/s, `--opp_speed`). The condition name gets the suffix `_opp`.

## 5. Running
### (A) Headless runner: use this for the numbers (recommended)
It uses the **same simulator code and settings as f1tenth_gym_ros** (f110_gym 0.2.1, 100 Hz RK4, 1080 beams over 4.7 rad, LiDAR 0.275 m ahead, noise sigma 0.01 m)
and the **same ego code as the `ppo_racer` node** (1080 -> 108 beam resampling, 110-dim observation, 15 Hz decisions, steering-velocity integration, AEB filter),
but without ROS messages. Decisions fall exactly every 1/15 s of simulated time, so runs are repeatable and much faster than real time.
```
# DEFAULT: all unseen maps x 4 friction levels (nominal, 0.5, 0.3, 1.5), clockwise, solo and with one opponent
ros2 run robustness_eval_racer run_eval --opponent both --seeds 10 --workers 8
# one unseen map at extreme low friction
ros2 run robustness_eval_racer run_eval --conditions monza_mu0.3 --opponent both --seeds 10 --workers 8
# the unseen maps driven the other way round (counter-clockwise)
ros2 run robustness_eval_racer run_eval --direction ccw --opponent both --seeds 10 --workers 8
# add the training map only as a sanity check (never pooled)
ros2 run robustness_eval_racer run_eval --include_training_map --opponent both --seeds 10 --workers 8
# everything: 12 conditions x (solo + one opponent) x 6 arms x 10 starts, at speed cap 6.0 (as trained) and 3.5
bash $(ros2 pkg prefix robustness_eval_racer)/share/robustness_eval_racer/scripts/run_all.sh 10 8 60
# both directions:  run_all.sh 10 8 60 both      add the training-map sanity check:  run_all.sh 10 8 60 cw sanity
# print a finished results folder again
ros2 run robustness_eval_racer show_results ~/robustness_eval_results/run_<time>/cap_6.0
```
Options: `--conditions` (comma list; default = the 12 unseen-map conditions), `--include_training_map`, `--direction` (cw default | ccw | both), `--arms` (comma list), `--secs 60` (simulated seconds per episode), `--laps 0` (stop after n laps), `--max_speed 6.0` (ego speed cap),
`--opp_speed 3.0`, `--opp_gap 8.0`, `--ckpt_dir`, `--out`.

**Run time**: on the 8-core box (7 workers), the default set with 8 starts (12 conditions x solo/opponent x 8 starts x 6 arms = 1152 episodes, 60 s each, all CW)
took about 4-6 minutes per speed cap. The full `run_all.sh 10 8 60` (10 starts, two caps) takes about 15 minutes; Docker on a Mac may be 1-2x slower.

### (B) Live ROS mode: check the real ROS pipeline / watch it in RViz (real time)
```
ros2 launch robustness_eval_racer live_eval_launch.py condition:=monza_mu0.5 arm:=ftfilter_filterON n_starts:=5 episode_s:=60.0 opponent:=false rviz:=true
# every arm in turn for one or more conditions (one launch per arm; each exits when done)
bash $(ros2 pkg prefix robustness_eval_racer)/share/robustness_eval_racer/scripts/run_live_all.sh "bodek_cw monza_mu0.5" 5 60 false false
```
* This launch replaces `gym_bridge_launch.py`; do not run both (same node names and topics). With `rviz:=true` it only reads the RViz config and car models of `f1tenth_gym_ros`.
* Nodes: `eval_bridge` (adds `mu`), `robustness_policy` (copy of `ppo_racer_node`, 15 Hz timer), the gap-follow opponent if requested, and `robustness_episode_manager` (reset / scoring / CSV).
* It runs in real time: one arm x 5 starts x 60 s = 5 minutes; one condition with 6 arms = 30 minutes. Use (A) for the report numbers and (B) to confirm the trend.

## 6. Output files
(A) `--out` folder (default `~/robustness_eval_results/<time>/`; inside the container this is `/root/robustness_eval_results/...`.
To see results on the Mac, save to a mounted folder, e.g. `--out /sim_ws/src/robustness_eval_racer/results/<name>`):
* `episodes.csv`: one row per episode: `direction` (cw/ccw), `collision`, `collision_type` (wall/opponent), `mean_speed`, `stall`, `cf_progress_per_s`, `laps`, `progress_m`,
  `stopped_end`, `wrong_way`, `time_s`, `intervention_rate` (share of decisions where the AEB lowered the speed), `interv_wall/opp`, `max_abs_ey`, `opp_crash`, ...
* `summary.csv`: condition x arm (with its `direction`). `collision_rate` and `mean_speed` sit side by side, plus `stall_rate`, `cf_progress_per_s`, `mean_laps`, `lap_done_rate`,
  `wall_rate`, `opp_coll_rate`, `wrong_way_rate`, `clean_rate`, `intervention_rate`, Wilson 95% CI (`coll_ci95`), `slow_flag`, `rank`.
* `pooled_arms_unseen.csv`: **all 6 arms pooled over the unseen maps only** (training map Spielberg excluded): one block per unseen map (all its friction levels,
  solo + opponent) and one block `ALL_UNSEEN_MAPS`, each with its direction: collision rate (Wilson 95% CI), mean speed, stall rate, cf_progress_per_s, AEB intervention rate, laps.
* `primary_ftfilterON_vs_ftcontrolON.csv`: the primary comparison of section 7 (per condition and pooled, with p-values).
* `config.json`: run settings, checkpoint file names and md5.
(B) `~/robustness_eval_results/live/<condition>/live_episodes.csv` (same column names).

## 7. Primary comparison: FT-filter + filter ON vs FT-control + filter ON
The main question is: with the same fine-tuning budget, is the model **fine-tuned with the filter** safer and more robust than the one fine-tuned without it
(both run with the filter ON)? `run_eval` and `show_results` therefore print this comparison **first**, per condition, and save it to
`primary_ftfilterON_vs_ftcontrolON.csv`.
* Episodes are paired by start position. Reported for F (FT-filter) and C (FT-control): collision rate, mean speed, collision-free progress per second,
  AEB intervention rate, stall rate, laps.
* Tests (two-sided, exact, no scipy needed): **paired exact McNemar** (start positions where only one of them crashed) and Fisher exact for collisions;
  **paired sign-flip permutation test** for mean speed, collision-free progress per second and intervention rate.
* After the per-condition rows come `MAP <map> <dir>` rows (one unseen map, all its friction levels, solo + opponent) and `ALL_UNSEEN <dir>` (all unseen maps + friction levels,
  solo + opponent; most statistical power), separately for each direction that was run. **The training map (Spielberg) is never included in these rows.**
* After the primary comparison, a second block lists **all 6 arms** pooled the same way (`pooled_arms_unseen.csv`), so FT can be compared with plain scratch as well.
* With 4 start positions a p-value cannot go below 0.125; with 8, not below 0.0078 for a single condition. Use `--seeds 20` or more for conclusions.
* Report the result even if it goes against FT-filter, and do not change metrics or conditions after seeing the numbers.


## 8. Reading the results (never read the collision rate alone)
With the filter ON a car can look "safe" simply by nearly stopping. Every table therefore prints the **collision rate (coll) and mean speed (meanV) side by side**.
* `mean_speed`: mean speed over the episode (m/s). The trained speed is about 5.9 m/s.
* `stall_rate`: share of episodes whose mean speed is **below 1.0 m/s** (nearly stopped). `stopped_end_rate` is the share that ended after standing below 0.3 m/s for 5 s.
* `cf_progress_per_s` (**collision-free progress per second**): distance advanced along the centre line without crashing, divided by the episode time budget (m/s).
  A crash scores 0 and a nearly stopped car scores a tiny value, so it answers "how fast did it get somewhere without crashing" in one number.
  The per-condition `rank` is sorted by it (ties broken by `clean_rate`).
* `slow_flag=1` / `(slow)` in the table: mean speed under 70% of the fastest arm in that condition, so the safety may come from slowness.
* `wrong_way`: the car turned around in a wide section and drove backwards (episode ends when progress falls 5 m below its best). Happens on maps with wide areas such as Bodek.
* `clean_rate`: share of episodes with no crash, no stall, no stop and no turn-around.
* `intervention_rate` (AEB rate): share of decisions where the filter lowered the commanded speed.
* Few start positions give very wide intervals (for 4 starts, a collision rate of 0.25 has CI [0.05, 0.70]).

## 9. Caveats
* **This simulator is not the training gym** (f1tenth_gym v1, 105 Hz physics): here physics runs at 100 Hz, collisions are detected by the LiDAR iTTC test, and a crashed car
  stops on the spot. The policies were trained in the other gym, so absolute numbers can differ from the notebook evaluation (sim-to-sim gap). Compare arms inside this package only.
* Friction follows the linear-tyre model of section 3, not real sliding.
* The `track3_loop` centre line is a rectangular approximation, so lap and progress values are rough there. Collision rate and mean speed are not affected.
* The opponent is a copy of the `ppo_racer` gap-follow controller (v3). It does not yield to the ego. If it crashes first it becomes a stationary obstacle (`opp_crash`).
* Live ROS runs print harmless errors at shutdown.

## 10. Smoke results shipped with the package
`smoke_results_box/` holds a short run of v2 on the build box with the **new default set: the 3 unseen maps (Bodek, Monza, track3_loop; clockwise) x 4 friction levels
(nominal 1.0489, 0.5, 0.3, 1.5) x (solo + one opponent), 6 arms, 8 start positions, 60 s**. Full CSVs and printed tables for speed caps 6.0 and 3.5.
`smoke_results_box/v1_recomputed_unseen_maps_only.txt` recomputes the v1 smoke run (which also had Spielberg conditions) over the unseen maps only.
Small sample (n = 8 starts per cell): smoke test only; rerun with `--seeds 20` or more for real conclusions.

## 11. Folder layout
`robustness_eval_racer/`: `runner.py` (headless), `eval_bridge.py` (copy of gym_bridge + mu), `policy_node.py` (copy of ppo_racer_node), `gap_follow.py` and `gap_follow_node.py`,
`episode_manager.py`, `tracks.py` (maps / directions / conditions), `checkpoints.py` (identification), `contrast.py` (primary comparison + tests), `show_results.py`,
`core.py` (copy of ppo_racer core). Also `launch/live_eval_launch.py`, `maps/`, `checkpoints/`, `scripts/`, `test/test_parity.py`, `smoke_results_box/`.
