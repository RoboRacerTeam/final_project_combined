#!/usr/bin/env python3
"""Parity test: ppo_racer.core vs the notebook's OWN code (parsed from gf_dynamicobs_ppo_ood_v2.ipynb).
Needs numpy + torch (+ f1tenth_gym v1 for the LiDAR resampling check). No ROS.
  NB_PATH=/path/gf_dynamicobs_ppo_ood_v2.ipynb [PT_PATH=/path/real.pt] python3 test/test_parity.py"""
import ast, json, math, os, sys, tempfile, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from robustness_eval_racer import core  # noqa

NB = os.environ.get('NB_PATH', '/workspace/gf_dynamicobs_ppo_work/gf_dynamicobs_ppo_ood_v2.ipynb')
PT = os.environ.get('PT_PATH', '')


def notebook_namespace():
    import torch, torch.nn as nn
    from torch.distributions import Normal
    nb = json.load(open(NB))
    src = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    tree = ast.parse(src)
    ns = dict(math=math, np=np, torch=torch, nn=nn, Normal=Normal)
    want_funcs = {'ego_frame', 'aeb_safe_speed', 'aeb_command_speed', 'orthogonal_init'}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.If)):
            names = [t.id for t in getattr(node, 'targets', [getattr(node, 'target', None)]) if isinstance(t, ast.Name)]
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
                names = [e.id for e in node.targets[0].elts if isinstance(e, ast.Name)]
            text = ast.get_source_segment(src, node)
            if isinstance(node, ast.If) and 'AEB_' not in text.split(':')[0]:
                continue
            if isinstance(node, ast.If) or (names and all(n.isupper() or n.startswith(('AEB_', 'GAP_')) for n in names)):
                try: exec(compile(ast.Module([node], []), 'nb', 'exec'), ns)
                except Exception: pass
        elif isinstance(node, ast.FunctionDef) and node.name in want_funcs:
            exec(compile(ast.Module([node], []), 'nb', 'exec'), ns)
        elif isinstance(node, ast.ClassDef) and node.name == 'ActorCritic':
            exec(compile(ast.Module([node], []), 'nb', 'exec'), ns)
        elif isinstance(node, ast.ClassDef) and node.name == 'F1TenthDynamicOpponentWrapper':
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name in ('_observation', '_scale_action'):
                    exec(compile(ast.Module([f], []), 'nb', 'exec'), ns); ns['W' + f.name] = ns.pop(f.name)
    return ns


def check_constants(ns):
    names = [n for n in dir(core) if n.isupper() and not n.startswith('_') and n != 'NPZ_HINT']
    bad = {}
    for n in names:
        if n in ns:
            a, b = getattr(core, n), ns[n]
            if isinstance(a, float) or isinstance(b, float):
                if abs(float(a) - float(b)) > 1e-12: bad[n] = (a, b)
            elif a != b: bad[n] = (a, b)
    missing = [n for n in names if n not in ns and n not in ('TRAIN_FOV', 'MAX_STEER_VEL', 'OBS_DIM', 'ACT_DIM')]
    assert not bad, f'constant mismatch {bad}'
    assert not missing, f'constants not found in notebook: {missing}'
    print(f'[ok] {len(names)} constants identical to the notebook')


def check_obs_action(ns, rng):
    fake = types.SimpleNamespace(obs_scan=None, max_steer_vel=core.MAX_STEER_VEL)
    for _ in range(2000):
        scan = rng.uniform(0.0, 15.0, 108).astype(np.float32)
        scan[rng.random(108) < 0.03] = np.inf
        st = np.array([0, 0, rng.uniform(-0.5, 0.5), rng.uniform(-1, 8), 0, 0, 0], np.float32)
        a = ns['W_observation'](fake, {'agent_0': {'scan': scan, 'std_state': st}})
        b = core.build_observation(scan, st[3], st[2])
        assert a.shape == b.shape == (110,) and a.dtype == b.dtype and np.array_equal(a, b), (a - b)
        act = rng.uniform(-1.5, 1.5, 2)
        assert np.allclose(ns['W_scale_action'](fake, act), core.scale_action(act))
    print('[ok] observation (110,) float32 bit-identical, action scaling identical (2000 random cases)')


def rand_state(rng, opp=False, ego=None):
    if opp:
        d = rng.uniform(0.3, 8.0); a = rng.uniform(-0.8, 0.8)
        x = ego[0] + d * math.cos(ego[4] + a); y = ego[1] + d * math.sin(ego[4] + a)
        return np.array([x, y, 0, rng.uniform(0, 6), ego[4] + rng.uniform(-0.6, 0.6), 0, 0])
    return np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-0.42, 0.42), rng.uniform(0, 7), rng.uniform(-3, 3), rng.uniform(-2, 2), 0])


def check_aeb(ns, rng):
    n_trig = 0
    for k in range(5000):
        ego = rand_state(rng); opp = rand_state(rng, True, ego) if rng.random() < 0.8 else None
        scan = rng.uniform(0.2, 10.0, 108); prev = None if rng.random() < 0.1 else scan + rng.uniform(-0.3, 0.6, 108)
        if opp is not None and rng.random() < 0.5:   # put real opponent-body returns into the scan
            ang = np.linspace(core.GAP_ANGLE_MIN, core.GAP_ANGLE_MAX, 108)
            rx, ry = core.ego_frame(ego, opp[:2]); dist = math.hypot(rx - 0.275, ry) - 0.2; bear = math.atan2(ry, rx - 0.275)
            m = np.abs(ang - bear) < 0.12; scan[m] = max(dist, 0.05)
        fr = (rng.uniform(-2, 12), rng.uniform(-1, 1), rng.uniform(-1, 1)) if rng.random() < 0.5 else None
        kw = dict(frenet=fr, latched=bool(rng.random() < 0.3), prev_scan=prev, steer_vel_cmd=rng.uniform(-3.2, 3.2),
                  latched_wall=bool(rng.random() < 0.3), opp_range_rate=rng.uniform(-5, 5))
        a = ns['aeb_safe_speed'](ego, scan, opp, **kw); b = core.aeb_safe_speed(ego, scan, opp, **kw)
        assert a.keys() == b.keys(), (a.keys(), b.keys())
        for key in a:
            assert (a[key] == b[key]) or (isinstance(a[key], float) and math.isclose(a[key], b[key], rel_tol=0, abs_tol=1e-12)), (k, key, a[key], b[key])
        rl = rng.uniform(1.5, 6.0)
        assert ns['aeb_command_speed'](rl, ego[3], a) == core.aeb_command_speed(rl, ego[3], b)
        n_trig += a['source'] != ''
    print(f'[ok] AEB aeb_safe_speed / aeb_command_speed identical on 5000 random scenes ({n_trig} with the filter acting)')


def check_policy(ns, rng):
    import torch
    paths = []
    net = ns['ActorCritic'](110, 2)   # random weights, notebook init
    tmp = tempfile.mkdtemp()
    p_rand = os.path.join(tmp, 'random_policy.pt')
    torch.save({'model': net.state_dict(), 'obs_dim': 110, 'act_dim': 2, 'config': {'run_tag': 'random'}}, p_rand); paths.append(p_rand)
    with torch.no_grad():   # perturb so outputs are not ~0 (actor_mean init gain 0.01)
        for p in net.parameters(): p.add_(torch.randn_like(p) * 0.3)
    p_rand2 = os.path.join(tmp, 'random_policy2.pt')
    torch.save({'model': net.state_dict(), 'obs_dim': 110, 'act_dim': 2}, p_rand2); paths.append(p_rand2)
    if PT and os.path.isfile(PT): paths.append(PT)
    for p in paths:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        ref = ns['ActorCritic'](ck['obs_dim'], ck['act_dim']); ref.load_state_dict(ck['model']); ref.eval()
        pol, meta = core.load_policy(p)
        # npz route
        w = {k: v.numpy() for k, v in ck['model'].items() if k.startswith(('actor.', 'actor_mean.'))}
        npz = os.path.join(tmp, 'x.npz'); np.savez(npz, **w); pol2, _ = core.load_policy(npz)
        err = 0.0
        for _ in range(500):
            obs = core.build_observation(rng.uniform(0, 12, 108), rng.uniform(0, 6), rng.uniform(-0.42, 0.42))
            with torch.no_grad(): a, _, _ = ref.act(torch.as_tensor(obs, dtype=torch.float32), deterministic=True)
            a = a.numpy().astype(np.float64)
            err = max(err, float(np.max(np.abs(a - pol(obs)))), float(np.max(np.abs(a - pol2(obs)))))
        assert err < 1e-5, err
        print(f'[ok] policy {os.path.basename(p)}: deterministic action == notebook ActorCritic.act (max |diff| {err:.1e}, .pt and .npz)')


def check_resample_angles():
    tgt = core.train_beam_angles()
    cases = [('gym_ros 1080 / fov 4.7 (linspace)', 1080, -2.35, 2.35, 4.7 / 1080, 'linspace'),
             ('Hokuyo UST-10LX 1081 / 270 deg (increment)', 1081, -2.356194, 2.356194, 0.004363323, 'increment'),
             ('LiDAR 720 / 270 deg reversed (increment)', 720, 2.356194, -2.356194, -4.712389 / 719, 'increment')]
    for name, n, amin, amax, inc, mode in cases:
        src = np.linspace(amin, amax, n) if mode == 'linspace' else amin + np.arange(n) * inc
        got = core.resample_scan(src, amin, amax, inc, mode)   # "ranges" = the beam angles themselves
        err = np.max(np.abs(got - tgt))
        assert err <= abs(src[1] - src[0]) * 0.5 + 0.01, (name, err)
        print(f'[ok] resample {name}: picked beam angle within {err * 180 / math.pi:.2f} deg of every training angle')


def check_resample():
    try:
        from f1tenth_gym.envs.lidar.laser_models import ScanSimulator2D
    except Exception as e:
        print('[skip] resample check (f1tenth_gym v1 not installed):', e); return
    cl = core.Centerline(os.path.join(HERE, '..', 'maps', 'Spielberg_centerline_cw.csv'))
    s108 = ScanSimulator2D(108, core.TRAIN_FOV); s108.set_map('Spielberg')     # training LiDAR
    s1080 = ScanSimulator2D(1080, 4.7); s1080.set_map('Spielberg')             # f1tenth_gym_ros LiDAR (1080 beams, fov 4.7)
    rng = np.random.default_rng(0); errs = []
    for _ in range(300):
        x, y, th = cl.pose_at(rng.uniform(0, cl.length))
        pose = np.array([x, y, th + rng.uniform(-0.3, 0.3)])
        a = np.clip(s108.scan(pose, None), 0, 10); raw = s1080.scan(pose, None)
        b = core.clean_scan(core.resample_scan(raw, -2.35, 2.35, 4.7 / 1080, 'linspace'))
        errs.append(np.abs(a - b))
    e = np.concatenate(errs)
    print(f'[ok] 1080-beam (fov 4.7) -> 108 resample vs native training scan on 300 Spielberg poses: median |diff| {np.median(e):.3f} m, '
          f'95% {np.percentile(e, 95):.3f} m, max {e.max():.2f} m (max = beams grazing an edge)')
    assert np.median(e) < 0.02


if __name__ == '__main__':
    rng = np.random.default_rng(123)
    ns = notebook_namespace()
    check_constants(ns); check_obs_action(ns, rng); check_aeb(ns, rng); check_policy(ns, rng); check_resample_angles(); check_resample()
    print('ALL PARITY CHECKS PASSED')
