"""Maps, driving directions, friction levels and evaluation conditions.

Question: is a model fine-tuned with the AEB filter more robust in NEW / unseen environments (maps, friction, opponents)?
The training map (Spielberg) is therefore excluded from the default conditions and from every pooled result.

Every map defaults to CLOCKWISE (cw), the direction Spielberg was trained in; `--direction ccw` (or a `_ccw` suffix) reverses it.
  Bodek      : unseen race map, default CLOCKWISE (narrow: 1.4 m in places, lap 74.7 m). The original race line was CCW; the CW file is its reverse.
  Monza      : unseen f1tenth_racetracks map, default clockwise.
  track3_loop: unseen, the track3_edited hallway closed into one loop (approx. centre line; ~1.5 m wide hallway), default clockwise.
  Spielberg  : the TRAINING track; optional sanity check only (never pooled).
Reversed runs use the same map image with the centre line (driving direction and start headings) reversed.
"""
import os

MU_DEFAULT = 1.0489          # f1tenth_gym / f1tenth_gym_ros default tyre-road friction (training value)

MAPS = {
    # name: (map image base name in maps/, image ext, {direction: centre-line csv}, seen-in-training?)
    'spielberg': ('Spielberg_map', '.png', {'cw': 'Spielberg_centerline_cw.csv', 'ccw': 'Spielberg_centerline_ccw.csv'}, True),
    'monza': ('Monza_map', '.png', {'cw': 'Monza_centerline_cw.csv', 'ccw': 'Monza_centerline_ccw.csv'}, False),
    'bodek': ('bodek_race', '.png', {'cw': 'bodek_race_cw_centerline.csv', 'ccw': 'bodek_race_ccw_centerline.csv'}, False),
    'track3_loop': ('track3_loop', '.pgm', {'cw': 'track3_loop_centerline_cw.csv', 'ccw': 'track3_loop_centerline_ccw.csv'}, False),
}
DEFAULT_DIRECTION = 'cw'     # every map defaults to CLOCKWISE, the direction Spielberg was trained in
DIRECTIONS = ('cw', 'ccw')

TRAINING_MAP = 'spielberg'   # all models were trained only on Spielberg (clockwise)
# condition name -> dict(map, mu, ...).  DEFAULT = unseen maps x friction levels (each x solo / one opponent via --opponent).
# Spielberg (the training map) is NOT a default condition: it is kept only as an explicitly named sanity check
# (`--include_training_map`), is labelled SANITY, and is never pooled.
FRICTION_LEVELS = [('', MU_DEFAULT), ('_mu0.5', 0.5), ('_mu0.3', 0.3), ('_mu1.5', 1.5)]
_FRICTION_NOTE = {'': 'training friction 1.0489', '_mu0.5': 'low friction 0.5 (about 0.48x)', '_mu0.3': 'extreme low friction 0.3 (about 0.29x; icy)',
                  '_mu1.5': 'high friction 1.5 (about 1.43x; sticky tyres)'}
UNSEEN_MAPS = ('bodek', 'monza', 'track3_loop')
CONDITIONS = {}
for _m in UNSEEN_MAPS:
    for _suf, _mu in FRICTION_LEVELS:
        _base = _m + (_suf if _suf else '_cw')          # 'bodek_cw', 'bodek_mu0.5', ...
        CONDITIONS[_base] = dict(map=_m, mu=_mu, note=f'unseen map, {_FRICTION_NOTE[_suf]}')
for _suf, _mu in FRICTION_LEVELS:
    CONDITIONS['spielberg' + (_suf if _suf else '_nominal')] = dict(
        map='spielberg', mu=_mu, sanity_only=True, note=f'TRAINING map (sanity check only, never pooled), {_FRICTION_NOTE[_suf]}')
DEFAULT_CONDITIONS = [c for c, v in CONDITIONS.items() if not v.get('sanity_only')]
ALIASES = {'bodek_nominal': 'bodek_cw', 'monza_nominal': 'monza_cw', 'track3_loop_nominal': 'track3_loop_cw'}


def is_training_map_condition(name):
    """True for anything on the training map (Spielberg), which must never enter pooled results."""
    return 'spielberg' in str(name)


def resolve_condition(token, direction=DEFAULT_DIRECTION):
    """token like 'bodek_cw', 'bodek_ccw', 'monza_mu0.5', 'monza_mu0.5_ccw', 'spielberg_nominal' -> (base condition, direction, label).
    An explicit `_cw` / `_ccw` suffix in the token overrides `direction`. Labels of map conditions always state the direction."""
    token = ALIASES.get(token, token)
    d = direction
    base = token
    if token not in CONDITIONS:
        for suf in ('_ccw', '_cw'):
            if token.endswith(suf):
                stem = token[:-len(suf)]
                for cand in (stem + '_cw', stem, ALIASES.get(stem, '')):
                    if cand in CONDITIONS:
                        base, d = cand, suf[1:]; break
                else:
                    continue
                break
        if base not in CONDITIONS:
            raise KeyError(f'unknown condition {token!r}; choose from {list(CONDITIONS)} (optionally with _cw / _ccw suffix)')
    stem = base[:-3] if base.endswith('_cw') else base
    label = f'{stem}_{d}' if (base.endswith('_cw') or d != DEFAULT_DIRECTION) else base
    return base, d, label


def direction_note():
    """one-line text with the default direction of every map (for tables and README)."""
    return 'default direction: ' + ', '.join(f'{m}={DEFAULT_DIRECTION.upper()}' for m in MAPS)


def maps_dir():
    """maps/ next to the package source, or share/robustness_eval_racer/maps after colcon build."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, '..', 'maps'), os.path.join(here, 'maps')):
        if os.path.isdir(d):
            return os.path.abspath(d)
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('robustness_eval_racer'), 'maps')
    except Exception:
        raise FileNotFoundError('maps/ folder not found')


def map_files(name, direction=DEFAULT_DIRECTION):
    """-> (map base path without extension, image ext, centre-line csv for that driving direction, seen-in-training?)"""
    base, ext, cls, seen = MAPS[name]
    d = maps_dir()
    return os.path.join(d, base), ext, os.path.join(d, cls[direction]), seen
