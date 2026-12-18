# f1t-hier-rl

Hierarchical RL for overtaking on a 1/10-scale RoboRacer (F1TENTH) car. Penn ESE 6150 final
project, Fall 2026, Team 14. Report: [PDF](docs/report.pdf)

## Team

<p align="center">
<b>Isabella Huang</b><br>
<a href="https://github.com/IzzyHuang215">GitHub</a> · ihuangg@engineering.upenn.edu · <a href="https://www.linkedin.com/in/ihuangg">LinkedIn</a> · <a href="https://izzyhuang.com">Website</a>
</p>

<p align="center">
<b>Xuan Luo</b><br>
<a href="https://github.com/XuanLuo-CN">GitHub</a> · xuanluo@engineering.upenn.edu
</p>

<p align="center">
<b>Louis Han</b><br>
<a href="https://github.com/euyseok-han">GitHub</a> · louishan@engineering.upenn.edu
</p>

<p align="center">
<b>Lukas Vacek</b><br>
<a href="https://github.com/lukvacek">GitHub</a> · vacek@engineering.upenn.edu
</p>

## Problem

Overtaking in head-to-head racing is hard for two reasons. The opponent's intent is hidden (we
don't know what controller it runs), and the two cars react to each other. The usual options
all fall short here:

- PID / Follow-the-Gap are purely reactive and have no model of the opponent, so they can't plan a pass.
- MPC / MPPI treat the opponent as a moving obstacle that doesn't react to us; attack and defense have to be hand-designed in the cost.
- End-to-end RL has to learn perception, driving and tactics all at once from raw LiDAR/camera, which takes a big model and millions of samples, and transfers badly to the real car.

**Our contribution:** a hierarchical pipeline where RL only makes the tactical decision (which
line, which braking mode), based on a particle filter that infers the opponent's controller and
predicts its path. Perception, prediction and low-level control are classical, so the policy is
small, trains in about an hour on Colab CPUs, and runs in real time on the Jetson.

## Method

<p align="center"><img src="docs/images/pipeline.png" width="480"></p>

1. **Detect the opponent.** RT-DETRv2 (TensorRT on the Jetson) finds the opponent in the camera image. LiDAR points projected into the box give its range, and with our own PF pose we get its position on the map.
2. **Predict its trajectory.** A particle filter where each particle is a guess of the opponent's controller (Pure Pursuit, MPC or RRT, the team's own controllers from earlier labs) plus its parameters and state. P(controller) is the total weight of each controller, and the top hypotheses are rolled out 2 s ahead.
3. **Decide our action.** A MaskablePPO policy picks one of 6 actions every 0.1 s. Lane changes that would overlap a predicted opponent path are masked out.
4. **Execute.** Pure Pursuit follows the chosen line and ACC keeps a safe gap.

<p align="center"><img src="docs/images/pf_demo.gif" width="420"></p>
<p align="center"><em>Particle filter: each car is one particle, opacity = weight.</em></p>

<p align="center"><img src="docs/images/lanes_braking.png" width="640"></p>
<p align="center"><em>6 actions: line (right / center / left) × braking mode (normal / late).</em></p>

**Policy.** The observation has 185 values: ego state (53, incl. speed, track curvature ahead and a
binned LiDAR scan), up to 3 opponents (42 each: relative position, speed, controller
probabilities, 3 predicted paths) and the action mask (6). Ego and opponent features go through
separate MLPs, the opponents are combined with 4-head attention + max-pool so their number and
order don't matter, then a [256, 256] MLP gives the policy and value.

**Reward** (per step):

| Term | Weight |
|---|---|
| Progress | +0.05 / m |
| Relative progress (ego − mean opponent) | +0.5 / m |
| Pass / being passed | ±3 |
| Lane change | −0.02 |
| Near miss | −0.05 |
| Collision (episode ends) | −10 |

**Training.** Bodek map only, f1tenth_gym (JAX) on an 8-core Colab CPU runtime, about 300k steps
per hour. Curriculum from 1 to 3 opponents running PP, MPC or RRT at 2.0–3.5 m/s, with random
start positions, controller parameters and 0–100 ms actuation delay. The ego sees opponents only
through a simulated camera (69° FOV, 12 m range, missed detections, occlusion, noise).

## Results

### Training

![Training curves](docs/images/training_curves.png)

Reward rises quickly and the policy finishes first almost every episode while there is one
opponent. When the 2nd and 3rd opponents are added, reward drops and the final rank spreads to
1.5–2.5 because the races get harder.

### Simulation

| Bodek: 3 opponents (1 PP + 2 RRT) | Levine: 2 opponents (PP + RRT) |
|:---:|:---:|
| ![Sim Bodek](docs/images/sim_bodek.gif) | ![Sim Levine](docs/images/sim_levine.gif) |

GIFs at 2x speed. Levine was never seen in training.

![Overtake breakdown](docs/images/overtake_filmstrip.png)

One overtake on Bodek against a Pure Pursuit opponent: our car closes in, moves out, draws level
and finishes ahead in about 3 s.

What we saw:

- The policy learns not only to overtake but also to take faster lines through corners.
- The particle filter predicts well in free air, but is less sure when the opponent is following another car under ACC, since PP, RRT and MPC then drive almost the same.
- Once the opponent leaves our camera view, its estimate gets no new measurements and drifts.

### Real car

<<<<<<< HEAD
Levine hallway, speed cap 2.5 m/s, one opponent running RRT. Our car passes on the outside
(right). In Foxglove the chosen strategy is drawn as a line: orange = outside (right), green =
inside (left).
=======
One run in Levine hall way, same run from three views:
>>>>>>> 0bdf4b0876dc6b6dec5751d97ae6e448d39425dc

<p align="center"><img src="docs/images/real_overhead.gif" width="520"><br><em>Overhead</em></p>
<p align="center"><img src="docs/images/real_foxglove.gif" width="520"><br><em>Foxglove</em></p>
<p align="center"><img src="docs/images/real_camera.gif" width="520"><br><em>Onboard camera: detection and distance</em></p>

## Challenges

- **Policy just followed.** Our first reward weighted forward progress more and the pass bonus less, and the policy learned to sit behind slower cars. We switched to relative progress against the opponents and a larger pass bonus.
- **Training speed.** Running the particle filter at every training step was too slow, so during training the policy gets the true controller with added noise, and the real filter is only used at test time.
- **MPC is expensive.** Every MPC particle re-solves an optimization, so the sim filter only has a few MPC particles and the real-car filter uses PP and RRT only.
- **Noisy detections.** The probabilities are updated conservatively so one bad frame can't flip the controller estimate, and particles that drift too far from the detection are moved back.
- **Sim to real.** We project the pose 0.1 s ahead for sensor-to-servo latency, low-pass the steering, use a longer Pure Pursuit lookahead, and started at a low speed cap.
- **Cutting back in too early.** With a forward-only camera, the car can't see the opponent once it is beside us, and early on our rear wheel clipped its front after passes. `pass_hold` keeps our line for a moment after a pass.

## Limitations and future work

- **Forward-only perception (69° FOV).** We can attack but not defend, and the estimate drifts once the opponent is out of view. A wider camera or LiDAR-based tracking of cars beside and behind us would fix both.
- **Low real-car speed.** At 2.5 m/s there's little braking before corners, so late braking barely differs from normal braking. Next step is testing at higher speeds.
- **Narrow Levine hallway.** The three lines are close together, so ACC often sees the opponent in our lane and the car mostly follows.
- **Jetson compute.** No MPC hypotheses on the real car.
- **Only one opponent on the real car.** The policy was trained against up to 3; we'd like to test that on hardware.
- **Train with the filter in the loop** (or with filter-like noise from real logs) so the policy sees the same uncertainty as at test time.

## How to run

We used Ubuntu 24.04, ROS 2 Jazzy and [f1tenth_gym_ros](https://github.com/f1tenth/f1tenth_gym_ros).
Python packages: `pip install -r requirements.txt`.

In every terminal:

```bash
source /opt/ros/jazzy/setup.bash
source ~/sim_ws/install/setup.bash
source ~/sim_ws/.venv/bin/activate
cd f1t-hier-rl
export OPP_TRACK=bodek    # or levine; has to match the map the bridge runs
```

### Simulation

Make the bridge config once per map:

```bash
OPP_TRACK=bodek  python3 -m opp_predict.ros.make_sim_config --out sim_opp_predict.yaml
OPP_TRACK=levine python3 -m opp_predict.ros.make_sim_config \
    --map ~/sim_ws/src/f1tenth_gym_ros/maps/levine_blocked --out sim_levine_blocked.yaml
```

Then in four terminals:

```bash
# 1. bridge
ros2 launch f1tenth_gym_ros gym_bridge_launch.py config:=$PWD/sim_opp_predict.yaml

# 2. opponents
python3 -m opp_predict.ros.opponents --ros-args -p labels:="pure_pursuit,mpc,rrt" -p opp_speed:=2.5

# 3. our car
python3 -m opp_predict.ros.rl_ego --ros-args -p model:=./model/pilot_v2.zip \
    -p pred:=pf -p obs:=camera -p opp_speed:=2.5 -p labels:="pure_pursuit,mpc,rrt" -p pf_models:="pure_pursuit,rrt"

# 4. reset all cars to the start
python3 -m opp_predict.ros.reset_race --config sim_opp_predict.yaml
```

`labels` and `opp_speed` in 2 and 3 have to be the same. `pred:=oracle` gives the policy the true
controllers, and without `model` our car just follows. MPC is slow, which is why it's left out of
`pf_models` here.

In Foxglove: 3D panel with `/rl/markers` and `/opp_predict/track`, image panels with
`/opp_predict/probs` and `/opp_predict/legend`.

### Real car

Bring up the VESC and LiDAR and start the particle filter localization first. Localization has to
run on the same map as `maps/$OPP_TRACK` (real-car nodes default to `track3`). Use a different
`ROS_DOMAIN_ID` on each car.

```bash
# our car: detection
python3 -m opp_predict.real.opp_detect --engine <path/to/rtdetrv2.engine>

# our car: policy + control
python3 -m opp_predict.real.rl_ego_real --ros-args -p model:=./model/pilot_v2.zip \
    -p max_speed:=2.5 -p pass_commit:=1 -p opp_speed:=1.0

# opponent car
python3 -m opp_predict.real.opp_controller --ros-args -p controller:=pure_pursuit -p max_speed:=1.0
```

`opp_speed` should be roughly the opponent's real speed. `pass_hold:=1.5` keeps our car out
for a bit after a pass. For the first runs we used `speed_scale:=0.5`.

What we'd check first: run only `opp_detect` and see if `/opp_detection` sits on the opponent in
Foxglove, then `rl_ego_real` alone, then both cars with a slow opponent.

The launch files in `launch/` start the same things with one command
(`ros2 launch launch/sim.launch.py --show-args` lists the options).

### Training

`notebooks/colab_rl.ipynb` trains the policy on Colab, `notebooks/colab_finetune.ipynb`
fine-tunes `pilot_v2`.

## License

MIT
