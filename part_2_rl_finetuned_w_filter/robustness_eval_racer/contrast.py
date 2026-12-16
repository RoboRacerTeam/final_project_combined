"""PRIMARY comparison: FT-filter (AEB-trained) with runtime filter ON  vs  FT-control (same FT budget, trained without filter) with filter ON.
Per condition (paired by start position): collision, mean speed, collision-free progress/s, AEB intervention rate, stall rate,
plus simple exact tests (no scipy needed):
  collision : Fisher exact (two-sided) and paired exact McNemar (discordant start positions)
  cf_progress_per_s, mean_speed, intervention_rate : paired sign-flip permutation test on the mean difference (exact up to 2^16)
"""
import itertools

from robustness_eval_racer import tracks
import math
import random

A_ARM, B_ARM = 'ftfilter_filterON', 'ftcontrol_filterON'


def _logc(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact(a, b, c, d):
    """two-sided Fisher exact p for [[a, b], [c, d]]."""
    n1, n2, m1 = a + b, c + d, a + c; n = n1 + n2
    lo, hi = max(0, m1 - n2), min(n1, m1)
    pr = lambda x: math.exp(_logc(n1, x) + _logc(n2, m1 - x) - _logc(n, m1))
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= p0 * (1 + 1e-9)))


def mcnemar_exact(b, c):
    """paired exact McNemar: b = only A crashed, c = only B crashed."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.exp(_logc(n, i) - n * math.log(2)) for i in range(k + 1)))


def paired_perm(diffs, n_mc=20000, seed=0):
    """two-sided sign-flip permutation p for mean(diffs) != 0."""
    d = [x for x in diffs]
    n = len(d)
    if n == 0:
        return float('nan')
    obs = abs(sum(d))
    if all(abs(x) < 1e-12 for x in d):
        return 1.0
    if n <= 16:
        cnt = 0; tot = 0
        for signs in itertools.product((1, -1), repeat=n):
            tot += 1; cnt += abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-12
        return cnt / tot
    rng = random.Random(seed); cnt = 0
    for _ in range(n_mc):
        cnt += abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12
    return (cnt + 1) / (n_mc + 1)


def _is_train(r):
    return tracks.is_training_map_condition(r['condition']) or tracks.is_training_map_condition(r.get('map', ''))


def primary_contrast(rows):
    """PRIMARY: FT-filter + filter ON vs FT-control + filter ON, per condition, per unseen map (solo + opponent) and pooled.
    Rows on the TRAINING map (Spielberg) are never pooled; they are listed at the end, marked SANITY."""
    by = {}
    for r in rows:
        if r['arm'] in (A_ARM, B_ARM):
            by.setdefault(r['condition'], {}).setdefault(r['arm'], {})[int(r['start_idx'])] = r
    out, sanity = [], []
    nf, nf_tot = {}, [0]
    pooled, per_map = {}, {}
    for c in sorted(by):
        if A_ARM not in by[c] or B_ARM not in by[c]:
            continue
        ks = sorted(set(by[c][A_ARM]) & set(by[c][B_ARM]))
        A = [by[c][A_ARM][k] for k in ks]; B = [by[c][B_ARM][k] for k in ks]
        if _is_train(A[0]):
            res = _compare(c, A, B); res['condition'] = c + '  [SANITY: training map]'
            sanity.append(res); continue
        out.append(_compare(c, A, B))
        dd = str(A[0].get('direction', 'cw')); mp = str(A[0].get('map', c))
        if not c.endswith('_opp'):
            nf[mp] = nf.get(mp, 0) + 1; nf_tot[0] += 1
        for store, key in ((pooled, dd), (per_map, (mp, dd))):
            store.setdefault(key, {A_ARM: [], B_ARM: []})
            store[key][A_ARM] += A; store[key][B_ARM] += B
    for (mp, dd), pp in sorted(per_map.items()):
        tag = ' (all friction levels, solo+opp pooled)' if nf.get(mp, 0) > 2 else ' (solo+opp pooled)'
        out.append(_compare(f'MAP {mp} {dd}{tag}', pp[A_ARM], pp[B_ARM]))
    for dd, pp in sorted(pooled.items()):
        tag = ' (all unseen maps + friction levels, solo+opp pooled)' if nf_tot[0] > len(per_map) * 2 else ' (all unseen maps, solo+opp pooled)'
        out.append(_compare(f'ALL_UNSEEN {dd}{tag}', pp[A_ARM], pp[B_ARM]))
    return out + sanity


def _f(r, k):
    return float(r[k])


def _compare(c, A, B):
    n = len(A)
    m = lambda X, k: sum(_f(r, k) for r in X) / max(len(X), 1)
    ca = sum(int(_f(r, 'collision')) for r in A); cb = sum(int(_f(r, 'collision')) for r in B)
    b_only = sum(int(_f(a, 'collision')) and not int(_f(b, 'collision')) for a, b in zip(A, B))
    c_only = sum(int(_f(b, 'collision')) and not int(_f(a, 'collision')) for a, b in zip(A, B))
    res = dict(condition=c, direction=str(A[0].get('direction', 'cw')), n_pairs=n,
               coll_ftfilter=round(ca / n, 3), coll_ftcontrol=round(cb / n, 3),
               p_coll_fisher=round(fisher_exact(ca, n - ca, cb, n - cb), 4), p_coll_mcnemar=round(mcnemar_exact(b_only, c_only), 4),
               meanV_ftfilter=round(m(A, 'mean_speed'), 3), meanV_ftcontrol=round(m(B, 'mean_speed'), 3),
               p_meanV=round(paired_perm([_f(a, 'mean_speed') - _f(b, 'mean_speed') for a, b in zip(A, B)]), 4),
               cfps_ftfilter=round(m(A, 'cf_progress_per_s'), 3), cfps_ftcontrol=round(m(B, 'cf_progress_per_s'), 3),
               p_cfps=round(paired_perm([_f(a, 'cf_progress_per_s') - _f(b, 'cf_progress_per_s') for a, b in zip(A, B)]), 4),
               interv_ftfilter=round(m(A, 'intervention_rate'), 4), interv_ftcontrol=round(m(B, 'intervention_rate'), 4),
               p_interv=round(paired_perm([_f(a, 'intervention_rate') - _f(b, 'intervention_rate') for a, b in zip(A, B)]), 4),
               stall_ftfilter=round(m(A, 'stall'), 3), stall_ftcontrol=round(m(B, 'stall'), 3),
               laps_ftfilter=round(m(A, 'laps'), 3), laps_ftcontrol=round(m(B, 'laps'), 3))
    better = []
    if res['cfps_ftfilter'] > res['cfps_ftcontrol']:
        better.append('cfP/s')
    if res['coll_ftfilter'] < res['coll_ftcontrol']:
        better.append('coll')
    res['ftfilter_better_on'] = '+'.join(better) or '-'
    return res


def print_contrast(rows_c):
    print('\n######## PRIMARY: FT-filter + filter ON  vs  FT-control + filter ON  (same FT budget; paired by start position)')
    print(f"'condition' and{'dir':>3} {'n':>3} | {'coll F/C':>11} {'p_McN':>6} {'p_Fis':>6} | {'meanV F/C':>11} {'p':>6} | "
          f"{'cfP/s F/C':>11} {'p':>6} | {'interv F/C':>13} {'p':>6} | {'stall F/C':>11} | F better on")
    for r in rows_c:
        print(f"{r['condition'][:58]:<58} {r['direction']:>3} {r['n_pairs']:>3} | {r['coll_ftfilter']:>5.2f}/{r['coll_ftcontrol']:<5.2f} {r['p_coll_mcnemar']:>6.3f} "
              f"{r['p_coll_fisher']:>6.3f} | {r['meanV_ftfilter']:>5.2f}/{r['meanV_ftcontrol']:<5.2f} {r['p_meanV']:>6.3f} | "
              f"{r['cfps_ftfilter']:>5.2f}/{r['cfps_ftcontrol']:<5.2f} {r['p_cfps']:>6.3f} | {r['interv_ftfilter']:>6.3f}/{r['interv_ftcontrol']:<6.3f} "
              f"{r['p_interv']:>6.3f} | {r['stall_ftfilter']:>5.2f}/{r['stall_ftcontrol']:<5.2f} | {r['ftfilter_better_on']}")
    print("F = FT-filter, C = FT-control (both with the runtime AEB filter ON). coll = collision rate, meanV = mean speed m/s, "
          "cfP/s = collision-free progress per second, interv = share of decisions where the AEB lowered the speed, "
          "stall = share of episodes with mean speed < 1.0 m/s. p: two-sided exact tests (McNemar / Fisher for collisions, "
          "paired sign-flip permutation for the rest). With few start positions p-values cannot get small (n=4 -> min p 0.125).")
