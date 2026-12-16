"""Print a results folder again (summary.csv): collision rate and mean speed side by side, plus the overall ranking.
ros2 run robustness_eval_racer show_results ~/robustness_eval_results/run_xxx/cap_6.0"""
import csv
import os
import sys

from robustness_eval_racer.runner import print_table, pooled_arms, print_pooled
from robustness_eval_racer.contrast import primary_contrast, print_contrast


def _num(v):
    try:
        return int(v) if v.isdigit() else float(v)
    except Exception:
        return v


def main(argv=None):
    for d in (argv if argv is not None else sys.argv[1:]) or ['.']:
        p = os.path.join(d, 'summary.csv')
        rows = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(open(p))]
        print(f'##### {d}')
        ep = os.path.join(d, 'episodes.csv')
        if os.path.exists(ep):
            pc = primary_contrast(list(csv.DictReader(open(ep))))
            if pc:
                print_contrast(pc)
        print('\n######## all arms per condition')
        print_table(rows)
        if os.path.exists(ep):
            print('\n######## all arms pooled (unseen maps only; training map Spielberg excluded)')
            print_pooled(pooled_arms(list(csv.DictReader(open(ep)))))
    return 0


if __name__ == '__main__':
    sys.exit(main())
