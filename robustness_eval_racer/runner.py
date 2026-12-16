"""Headless robustness evaluation in the f1tenth_gym_ros simulator (f110_gym 0.2.1, the gym the gym_bridge wraps).

Same simulator code and settings as `ros2 launch f1tenth_gym_ros gym_bridge_launch.py`:
  f110_gym 'f110-v0', 100 Hz RK4 physics, 1080-beam 4.7 rad LiDAR (noise sigma 0.01 m) mounted 0.275 m ahead (sim.yaml),
  steering-ANGLE + speed commands held between decisions.
Same ego code as the ppo_racer ROS node (sim mode): 1080 -> 108 beams, obs 110, 15 Hz decisions in SIM time,
steering-velocity integrated by the node, AEB TTC speed filter of the final-project notebook (core.py = verbatim port, parity-tested).
Only difference to the ROS pipeline: no wall-clock jitter (decisions are exactly every 1/15 s of sim time) -> repeatable and
runs as fast as the CPU allows.

ros2 run robustness_eval_racer run_eval --seeds 10   # default = the 3 unseen maps x 4 friction levels, clockwise
python3 -m robustness_eval_racer.runner --help
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from robustness_eval_racer import core, tracks, checkpoints
from robustness_eval_racer.gap_follow import GapFollower, GapFollowConfig
from robustness_eval_racer.contrast import primary_contrast, print_contrast

PHYS_DT = 0.01
LIDAR_DIST = 0.275            # sim.yaml scan_distance_to_base_link
SCAN_FOV = 4.7
STALL_SPEED = 0.3             # m/s
SLOW_MEAN_SPEED = 1.0         # episode mean speed below this = 'stall' (nearly stopped; filter ON can look safe this way)
STALL_TIME = 5.0              # s below STALL_SPEED (after the first 2 s) -> episode ends as 'stalled'
WRONG_WAY_M = 5.0             # progress dropped this far below its best -> car turned around: episode ends as 'wrong_way'
F110_PARAMS = {'mu': tracks.MU_DEFAULT, 'C_Sf': 4.718, 'C_Sr': 5.4562, 'lf': 0.15875, 'lr': 0.17145, 'h': 0.074, 'm': 3.74,
               'I': 0.04712, 's_min': -0.4189, 's_max': 0.4189, 'sv_min': -3.2, 'sv_max': 3.2, 'v_switch': 7.319, 'a_max': 9.51,
               'v_min': -5.0, 'v_max': 20.0, 'width': 0.31, 'length': 0.58}


def make_env(map_name, mu, num_agents, seed):
    import gym
    base, ext, _, _ = tracks.map_files(map_name)
    params = dict(F110_PARAMS); params['mu'] = float(mu)
    env = gym.make('f110_gym:f110-v0', map=base, map_ext=ext, num_agents=num_agents, lidar_dist=LIDAR_DIST,
                   params=params, timestep=PHYS_DT, seed=int(seed))
    return env


def start_poses(cl, n_seeds, opp_gap):
    """evenly spaced along the centre line, in the centre-line (driving) direction; opponent opp_gap m ahead."""
    out = []
    for k in range(n_seeds):
        s0 = cl.length * k / float(n_seeds)
        e = cl.pose_at(s0)
        o = cl.pose_at(s0 + opp_gap) if opp_gap is not None else None
        out.append((k, s0, e, o))
    return out


def run_episode(job):
    """one (arm, condition, start) episode -> result dict."""
    arm, kind, use_filter, ckpt, cond_name, map_name, mu, opp_speed, k, s0, e_pose, o_pose, secs, max_laps, max_speed, cl_path, direction = job
    t_wall = time.time()
    cl = core.Centerline(cl_path)
    pol, _ = core.load_policy(ckpt)
    rc = core.RacerCore(pol, use_filter=use_filter, centerline=cl, max_speed_cap=max_speed)
    n_ag = 2 if o_pose is not None else 1
    env = make_env(map_name, mu, n_ag, seed=1000 + k)
    poses = np.array([e_pose] + ([o_pose] if o_pose is not None else []), dtype=np.float64)
    obs, _, _, _ = env.reset(poses)
    gf = GapFollower(GapFollowConfig(max_speed=opp_speed)) if n_ag == 2 else None
    sim = env.unwrapped.sim if hasattr(env, 'unwrapped') else env.sim
    t = 0.0; next_dec = 0.0; steer = 0.0; speed = 0.0; n_dec = 0; n_int = 0
    s_prev = cl.frenet(e_pose[0], e_pose[1])[0]; prog = 0.0; v_sum = 0.0; v_max = 0.0; n_v = 0; slow_t = 0.0
    coll = 0; coll_type = ''; stalled = 0; wrong_way = 0; best_prog = 0.0; opp_crash = 0; ey_max = 0.0; filt_src = {'wall': 0, 'opponent': 0}
    o_prog = 0.0; so_prev = cl.frenet(o_pose[0], o_pose[1])[0] if o_pose is not None else 0.0
    while t < secs - 1e-9:
        if t >= next_dec - 1e-9:
            ego = np.array([obs['poses_x'][0], obs['poses_y'][0], rc.steer_cmd, obs['linear_vels_x'][0], obs['poses_theta'][0],
                            obs['ang_vels_z'][0], 0.0])
            opp = None
            if n_ag == 2:
                opp = np.array([obs['poses_x'][1], obs['poses_y'][1], 0.0, obs['linear_vels_x'][1], obs['poses_theta'][1],
                                obs['ang_vels_z'][1], 0.0])
            scan = core.clean_scan(core.resample_scan(np.asarray(obs['scans'][0]), -SCAN_FOV / 2, SCAN_FOV / 2, None, 'linspace'))
            out = rc.step(scan, ego, opp)
            steer, speed = out['steering_angle'], out['speed']
            n_dec += 1; n_int += int(out['intervened'])
            if out['intervened'] and out['aeb'] is not None and out['aeb'].get('source') in filt_src:
                filt_src[out['aeb']['source']] += 1
            next_dec += core.POLICY_DT
        act = [[steer, speed]]
        if n_ag == 2:
            os_, ov, _ = gf.step(np.asarray(obs['scans'][1]), -SCAN_FOV / 2, SCAN_FOV / 1079.0, 0.0)
            act.append([os_, ov])
        obs, _, _, _ = env.step(np.array(act, dtype=np.float64))
        t += PHYS_DT
        x, y, v = obs['poses_x'][0], obs['poses_y'][0], obs['linear_vels_x'][0]
        s, ey = cl.frenet(x, y); prog += cl.signed_gap(s_prev, s); s_prev = s; ey_max = max(ey_max, abs(ey))
        v_sum += v; n_v += 1; v_max = max(v_max, v)
        if n_ag == 2:
            so, _ = cl.frenet(obs['poses_x'][1], obs['poses_y'][1]); o_prog += cl.signed_gap(so_prev, so); so_prev = so
            if obs['collisions'][1] and not opp_crash and sim.collision_idx[1] < 0:
                opp_crash = 1
        if obs['collisions'][0]:
            coll = 1
            coll_type = 'opponent' if (n_ag == 2 and sim.collision_idx[0] >= 0) else 'wall'
            break
        slow_t = slow_t + PHYS_DT if (t > 2.0 and v < STALL_SPEED) else 0.0
        if slow_t >= STALL_TIME:
            stalled = 1; break
        best_prog = max(best_prog, prog)
        if prog < best_prog - WRONG_WAY_M:
            wrong_way = 1; break
        if max_laps and prog >= max_laps * cl.length:
            break
    env.close()
    laps = prog / cl.length
    mean_v = v_sum / max(n_v, 1)
    cf_prog = 0.0 if coll else max(prog, 0.0)
    return dict(arm=arm, model=kind, filter=int(use_filter), condition=cond_name, map=map_name, direction=direction, mu=mu,
                opponent=int(n_ag == 2), opp_speed=opp_speed if n_ag == 2 else 0.0, start_idx=k, s0=round(s0, 2),
                collision=coll, collision_type=coll_type, wrong_way=wrong_way, time_s=round(t, 2),
                laps=round(laps, 3), lap_done=int(laps >= 1.0), progress_m=round(prog, 2),
                mean_speed=round(mean_v, 3), stall=int(mean_v < SLOW_MEAN_SPEED), stopped_end=stalled,
                cf_progress_per_s=round(cf_prog / secs, 3), avg_progress_speed=round(prog / max(t, 1e-6), 3), max_speed=round(v_max, 2),
                intervention_rate=round(n_int / max(n_dec, 1), 4), interv_wall=filt_src['wall'], interv_opp=filt_src['opponent'],
                max_abs_ey=round(ey_max, 3), opp_crash=opp_crash, opp_laps=round(o_prog / cl.length, 3) if n_ag == 2 else '',
                max_speed_cap=max_speed, wall_s=round(time.time() - t_wall, 2), ckpt=os.path.basename(ckpt))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def summarize(rows):
    """per (condition, arm) summary + ranking inside each condition."""
    groups = {}
    for r in rows:
        groups.setdefault((r['condition'], r['arm']), []).append(r)
    summ = []
    for (c, a), rs in sorted(groups.items()):
        n = len(rs); kc = sum(r['collision'] for r in rs); lo, hi = wilson(kc, n)
        summ.append(dict(condition=c, direction=rs[0]['direction'], arm=a, n=n, collision_rate=round(kc / n, 3), coll_ci95=f'[{lo:.2f}, {hi:.2f}]',
                         wall_rate=round(sum(r['collision_type'] == 'wall' for r in rs) / n, 3),
                         opp_coll_rate=round(sum(r['collision_type'] == 'opponent' for r in rs) / n, 3),
                         mean_speed=round(float(np.mean([r['mean_speed'] for r in rs])), 3),
                         stall_rate=round(sum(r['stall'] for r in rs) / n, 3),
                         cf_progress_per_s=round(float(np.mean([r['cf_progress_per_s'] for r in rs])), 3),
                         stopped_end_rate=round(sum(r['stopped_end'] for r in rs) / n, 3),
                         wrong_way_rate=round(sum(r['wrong_way'] for r in rs) / n, 3),
                         clean_rate=round(sum(not (r['collision'] or r['stall'] or r['stopped_end'] or r['wrong_way']) for r in rs) / n, 3),
                         mean_laps=round(float(np.mean([r['laps'] for r in rs])), 3),
                         lap_done_rate=round(sum(r['lap_done'] for r in rs) / n, 3),
                         avg_progress_speed=round(float(np.mean([r['avg_progress_speed'] for r in rs])), 3),
                         intervention_rate=round(float(np.mean([r['intervention_rate'] for r in rs])), 4),
                         mean_time_s=round(float(np.mean([r['time_s'] for r in rs])), 1)))
    # ranking per condition: fewest collisions+stalls, then most laps; flag arms that are 'safe' only because they are slow
    by_c = {}
    for s in summ:
        by_c.setdefault(s['condition'], []).append(s)
    for c, ss in by_c.items():
        best_speed = max(s['mean_speed'] for s in ss) or 1e-6
        for s in ss:
            s['slow_flag'] = int(s['mean_speed'] < 0.7 * best_speed)
        # rank = collision-free progress per second (a crash scores 0, a near-stopped car scores ~its tiny speed), then clean rate
        key = lambda s: (-round(s['cf_progress_per_s'], 2), -round(s['clean_rate'], 3))
        ss.sort(key=key)
        for i, s in enumerate(ss):   # ties share a rank (1, 1, 3, ...)
            s['rank'] = ss[i - 1]['rank'] if i and key(ss[i - 1]) == key(s) else i + 1
    return summ


ARM_ORDER = ['scratch_filterOFF', 'scratch_filterON', 'ftcontrol_filterOFF', 'ftcontrol_filterON', 'ftfilter_filterOFF', 'ftfilter_filterON']


def pooled_arms(rows):
    """All arms pooled over the UNSEEN maps (training map Spielberg excluded), per map and overall, solo + opponent.
    -> list of dicts with collision, mean speed, stall, cf progress/s, AEB intervention rate."""
    groups = {}
    for r in rows:
        if tracks.is_training_map_condition(r['condition']) or tracks.is_training_map_condition(r['map']):
            continue
        dd = r.get('direction', 'cw')
        groups.setdefault((f"MAP {r['map']}", dd), {}).setdefault(r['arm'], []).append(r)
        groups.setdefault(('ALL_UNSEEN_MAPS', dd), {}).setdefault(r['arm'], []).append(r)
    out = []
    for (g, dd), by_arm in sorted(groups.items()):
        arms = [a for a in ARM_ORDER if a in by_arm] + [a for a in by_arm if a not in ARM_ORDER]
        best = max(float(np.mean([float(r['cf_progress_per_s']) for r in by_arm[a]])) for a in arms)
        for a in arms:
            rs = by_arm[a]; n = len(rs); kc = sum(int(r['collision']) for r in rs); lo, hi = wilson(kc, n)
            cf = float(np.mean([float(r['cf_progress_per_s']) for r in rs]))
            out.append(dict(group=g, direction=dd, arm=a, n=n, collision_rate=round(kc / n, 3), coll_ci95=f'[{lo:.2f}, {hi:.2f}]',
                            mean_speed=round(float(np.mean([float(r['mean_speed']) for r in rs])), 3),
                            stall_rate=round(sum(int(r['stall']) for r in rs) / n, 3), cf_progress_per_s=round(cf, 3),
                            intervention_rate=round(float(np.mean([float(r['intervention_rate']) for r in rs])), 4),
                            mean_laps=round(float(np.mean([float(r['laps']) for r in rs])), 3)))
    return out


def print_pooled(pooled):
    """all arms pooled per unseen map and over all unseen maps (no Spielberg)."""
    cur = None
    for s in pooled:
        key = (s['group'], s['direction'])
        if key != cur:
            cur = key
            print(f"\n== {s['group']}  [direction: {s['direction']}]  (solo + opponent; training map Spielberg excluded)")
            print(f"  {'arm':<20} {'n':>3} | {'coll':>5} {'meanV':>6} | {'stall':>5} {'cfP/s':>6} {'AEB':>6} {'laps':>5}  coll CI95")
        print(f"  {s['arm']:<20} {s['n']:>3} | {s['collision_rate']:>5.3f} {s['mean_speed']:>6.2f} | {s['stall_rate']:>5.2f} "
              f"{s['cf_progress_per_s']:>6.2f} {s['intervention_rate']:>6.3f} {s['mean_laps']:>5.2f}  {s['coll_ci95']}")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def print_table(summ):
    """collision rate and mean speed side by side (a low collision rate means nothing if the car nearly stopped)."""
    cur = None
    for s in summ:
        if s['condition'] != cur:
            cur = s['condition']
            print(f"\n== {cur}   [direction: {s['direction']}]" + ("   [SANITY: TRAINING map, never pooled]" if tracks.is_training_map_condition(cur) else "   [unseen map]"))
            print(f"{'rank':>4} {'arm':<20} {'n':>3} | {'coll':>5} {'meanV':>6} | {'stall':>5} {'cfP/s':>6} {'laps':>6} {'wrong':>5} "
                  f"{'clean':>5} {'interv':>6}  coll CI95")
        print(f"{s['rank']:>4} {s['arm']:<20} {s['n']:>3} | {s['collision_rate']:>5.2f} {s['mean_speed']:>6.2f} | {s['stall_rate']:>5.2f} "
              f"{s['cf_progress_per_s']:>6.2f} {s['mean_laps']:>6.2f} {s['wrong_way_rate']:>5.2f} {s['clean_rate']:>5.2f} "
              f"{s['intervention_rate']:>6.3f}  {s['coll_ci95']}" + ('  (slow)' if s['slow_flag'] else ''))
    print("\ncoll = collision rate, meanV = mean speed (m/s), stall = share of episodes with mean speed < 1.0 m/s, "
          "cfP/s = collision-free progress per second (m/s; crash = 0), laps = mean laps, clean = no crash/stall/turn-around")


def main(argv=None):
    ap = argparse.ArgumentParser(description='Robustness eval of the 6 arms in the f1tenth_gym_ros simulator (headless).')
    ap.add_argument('--ckpt_dir', default='', help='folder with the 3 .pt/.npz (default: package checkpoints/)')
    ap.add_argument('--conditions', default=','.join(tracks.DEFAULT_CONDITIONS),
                    help='comma list from: ' + ','.join(tracks.CONDITIONS) + ' (bodek_cw <-> bodek_ccw etc. via suffix)')
    ap.add_argument('--include_training_map', action='store_true',
                    help='also run the TRAINING map (Spielberg) conditions as a sanity check; they are labelled SANITY and never pooled')
    ap.add_argument('--arms', default=','.join(checkpoints.DEFAULT_ARMS), help='comma list from: ' + ','.join(checkpoints.ARMS))
    ap.add_argument('--direction', default='cw', choices=['cw', 'ccw', 'both'],
                    help='driving direction for all maps (default cw = the Spielberg training direction); a _cw/_ccw suffix on a condition overrides it')
    ap.add_argument('--opponent', default='off', choices=['off', 'on', 'both'], help='one gap-follow opponent ahead')
    ap.add_argument('--opp_speed', type=float, default=3.0, help='opponent top speed (m/s)')
    ap.add_argument('--opp_gap', type=float, default=8.0, help='opponent start distance ahead (m along the centre line)')
    ap.add_argument('--seeds', type=int, default=10, help='start positions per condition (evenly spaced around the lap)')
    ap.add_argument('--secs', type=float, default=60.0, help='episode length in sim seconds')
    ap.add_argument('--laps', type=float, default=0.0, help='end the episode after this many laps (0 = time only)')
    ap.add_argument('--max_speed', type=float, default=6.0, help='ego speed cap (6.0 = trained range, no cap)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--out', default='', help='output folder (default ~/robustness_eval_results/<time>)')
    a = ap.parse_args(argv)

    pkg_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    ck_dir = a.ckpt_dir or os.path.join(pkg_root, 'checkpoints')
    if not os.path.isdir(ck_dir):
        try:
            from ament_index_python.packages import get_package_share_directory
            ck_dir = os.path.join(get_package_share_directory('robustness_eval_racer'), 'checkpoints')
        except Exception:
            pass
    found = checkpoints.find(ck_dir)
    arms = [x for x in a.arms.split(',') if x]
    need = {checkpoints.ARMS[x][0] for x in arms}
    missing = sorted(need - set(found))
    print(f'[ckpt] folder {ck_dir}')
    print(f'[maps] {tracks.direction_note()}  (use --direction ccw|both to reverse)')
    for kind, p in sorted(found.items()):
        print(f'[ckpt] {kind:<11} {os.path.basename(p)}  md5 {checkpoints.md5(p)}')
    if missing:
        print(f'[ckpt] MISSING {missing} -> those arms are skipped. Put the .pt into {ck_dir}')
        arms = [x for x in arms if checkpoints.ARMS[x][0] in found]
    conds = [c for c in a.conditions.split(',') if c]
    if a.include_training_map:
        conds += [c for c in tracks.CONDITIONS if tracks.CONDITIONS[c].get('sanity_only')]
    opp_modes = {'off': [False], 'on': [True], 'both': [False, True]}[a.opponent]
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = a.out or os.path.join(os.path.expanduser('~'), 'robustness_eval_results', stamp)
    os.makedirs(out, exist_ok=True)

    dirs = list(tracks.DIRECTIONS) if a.direction == 'both' else [a.direction]
    jobs = []; cond_cfg = {}
    for tok in conds:
        for dflt in dirs:
            c, d, label = tracks.resolve_condition(tok, dflt)
            if (label, d) in cond_cfg:
                continue
            cd = tracks.CONDITIONS[c]
            cond_cfg[(label, d)] = dict(cd, direction=d, default_direction=tracks.DEFAULT_DIRECTION)
            base, ext, cl_path, _ = tracks.map_files(cd['map'], d)
            cl = core.Centerline(cl_path)
            for with_opp in opp_modes:
                cname = label + ('_opp' if with_opp else '')
                for (k, s0, e, o) in start_poses(cl, a.seeds, a.opp_gap if with_opp else None):
                    for arm in arms:
                        kind, filt = checkpoints.ARMS[arm]
                        jobs.append((arm, kind, filt, found[kind], cname, cd['map'], cd['mu'], a.opp_speed, k, s0, e, o,
                                     a.secs, a.laps, a.max_speed, cl_path, d))
    cfg = dict(vars(a), ckpts={k: dict(file=os.path.basename(p), md5=checkpoints.md5(p)) for k, p in found.items()},
               conditions={f'{l}': v for (l, _), v in cond_cfg.items()}, default_direction=tracks.DEFAULT_DIRECTION, n_jobs=len(jobs), started=stamp)
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=1, default=str)
    print(f'[run] {len(jobs)} episodes ({len(cond_cfg)} condition/direction pairs x {len(opp_modes)} opp modes x {a.seeds} starts x {len(arms)} arms), '
          f'{a.workers} workers -> {out}')
    rows = []; t0 = time.time()
    part = os.path.join(out, 'episodes_partial.csv')
    ctx = mp.get_context('fork') if sys.platform != 'win32' else mp.get_context()
    with ctx.Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_episode, jobs, chunksize=1)):
            rows.append(r)
            if (i + 1) % max(1, len(jobs) // 40) == 0 or i + 1 == len(jobs):
                el = time.time() - t0; eta = el / (i + 1) * (len(jobs) - i - 1)
                print(f'[{i + 1}/{len(jobs)}] {el / 60:.1f} min, ETA {eta / 60:.1f} min  (last: {r["condition"]} {r["arm"]} '
                      f'coll={r["collision"]} laps={r["laps"]:.2f})', flush=True)
                write_csv(part, rows)
    rows.sort(key=lambda r: (r['condition'], r['arm'], r['start_idx']))
    write_csv(os.path.join(out, 'episodes.csv'), rows)
    summ = summarize(rows)
    write_csv(os.path.join(out, 'summary.csv'), summ)
    pooled = pooled_arms(rows)
    write_csv(os.path.join(out, 'pooled_arms_unseen.csv'), pooled)
    if os.path.exists(part):
        os.remove(part)
    pc = primary_contrast(rows)
    write_csv(os.path.join(out, 'primary_ftfilterON_vs_ftcontrolON.csv'), pc)
    if pc:
        print_contrast(pc)     # the main question first
    print('\n######## all arms pooled (unseen maps only; training map Spielberg excluded)')
    print_pooled(pooled)
    print('\n######## all arms per condition')
    print_table(summ)
    print(f'\n[done] {len(rows)} episodes in {(time.time() - t0) / 60:.1f} min -> {out}')
    return 0


if __name__ == '__main__':
    main()
