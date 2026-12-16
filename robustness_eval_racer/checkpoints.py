"""Find the three checkpoints and tell them apart from their own metadata (not the file name)."""
import glob
import hashlib
import os

from robustness_eval_racer import core

REAL_NAMES = {
    'scratch': 'scratch_dynobs_custom_ppo_v4.pt',
    'ft_filter': 'finetuned_filter_aeb_penalize_pen1-0.05_lr1e-04_ego0.3_custom_ppo_ood2.pt',
    'ft_control': 'finetuned_control_nofilter_pen1-0.05_lr1e-04_ego0.3_custom_ppo_ood2.pt',
}
# arm name -> (model, filter on at run time)
ARMS = {
    'scratch_filterOFF': ('scratch', False), 'scratch_filterON': ('scratch', True),
    'ftcontrol_filterOFF': ('ft_control', False), 'ftcontrol_filterON': ('ft_control', True),
    'ftfilter_filterOFF': ('ft_filter', False), 'ftfilter_filterON': ('ft_filter', True),
}
DEFAULT_ARMS = list(ARMS)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def identify(path):
    """-> ('scratch' | 'ft_filter' | 'ft_control' | None, info dict). Uses config.fine_tuning / ft_variant / filter_type saved by the notebook."""
    ck = core.load_pt_without_torch(path) if path.endswith('.pt') else None
    if ck is None or not isinstance(ck, dict):
        return None, {}
    cfg = ck.get('config', {}) or {}
    info = dict(obs_dim=ck.get('obs_dim'), act_dim=ck.get('act_dim'), global_step=int(ck.get('global_step', -1)),
                fine_tuning=cfg.get('fine_tuning'), ft_variant=cfg.get('ft_variant'), filter_type=cfg.get('filter_type'),
                intervention_mode=cfg.get('intervention_mode'), run_tag=cfg.get('run_tag'), version=cfg.get('version'))
    if ck.get('obs_dim') != 110:
        return None, info
    if not cfg.get('fine_tuning', False):
        kind = 'scratch'
    else:
        tag = '%s %s' % (cfg.get('ft_variant', ''), cfg.get('run_tag', ''))
        if 'control' in tag or 'nofilter' in tag:       # final-project checkpoints: ft_variant 'no_filter_control'
            kind = 'ft_control'
        elif 'filter' in tag:                            # final-project checkpoints: ft_variant 'filter'
            kind = 'ft_filter'
        else:
            kind = None
    return kind, info


def find(ckpt_dir):
    """Look at every .pt in ckpt_dir; return {kind: path} using metadata. Exactly one file per kind is expected."""
    found = {}
    for p in sorted(glob.glob(os.path.join(ckpt_dir, '*.pt'))):
        try:
            kind, _ = identify(p)
        except Exception:
            kind = None
        if kind is None:
            continue
        if kind in found and os.path.basename(p) != REAL_NAMES[kind]:
            continue   # prefer the file with the real name if there are copies
        found[kind] = p
    return found


def main(argv=None):
    """ros2 run robustness_eval_racer identify_ckpt <folder or .pt files>: print which model each checkpoint is (from its metadata)."""
    import sys
    args = (argv if argv is not None else sys.argv[1:]) or ['.']
    files = []
    for a in args:
        files += sorted(glob.glob(os.path.join(a, '*.pt'))) if os.path.isdir(a) else [a]
    for p in files:
        try:
            kind, info = identify(p)
        except Exception as ex:
            kind, info = None, {'error': str(ex)}
        print(f'{os.path.basename(p)}\n   -> {kind}  (real name: {REAL_NAMES.get(kind, "?")})  md5 {md5(p)}\n   {info}')


if __name__ == '__main__':
    main()
