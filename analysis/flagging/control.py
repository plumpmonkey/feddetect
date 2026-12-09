"""Flagged shares of the known-only controls, by region, against each region's calibration share.

For each base-condition control (seeds 100 to 102), client and region, the monitor's flags in
the fresh windows of rounds 4 to 29 are compared with the flags its calibration observations
predict. A region holds the observations the monitor's copy of the classifier assigns to one
initial class. The prediction for a round is the window's regional count times the share of
the region's half-B calibration observations that are flagged in that round's record, so a
calibration set that grows or changes with a monitor update is used as it stood in each round.
The 'All' rows pool the three regions, against the share of all half-B calibration
observations.

Reads the runs' own client-round records. Writes derived/flagging/control/region_flags.csv.
"""
import glob
import json
from pathlib import Path

import pandas as pd

from analysis import results
from analysis.flagging import REGIONS, run_dir

SEEDS = [100, 101, 102]
FRESH = range(4, 30)


def records(seed):
    d = run_dir(seed, 'control')
    for p in sorted(glob.glob(str(d / 'r*-c*.json'))):
        rec = json.load(open(p))
        rnd = int(Path(p).name[1:].split('-')[0])
        if rnd in FRESH:
            yield rnd, rec


def main():
    rows = []
    for seed in SEEDS:
        acc = {}
        seen = set()
        for rnd, rec in records(seed):
            cid = rec['cid']
            assert (rnd, cid) not in seen
            seen.add((rnd, cid))
            assert not rec.get('win_n_other') and not rec.get('win_halfb_n_other')
            assert sum(rec[f'win_n_{k}'] for k in REGIONS) == rec['win_n_total']
            assert sum(rec[f'win_flag_{k}'] for k in REGIONS) == rec['win_flag_total']
            cal_n = sum(rec[f'win_halfb_n_{k}'] for k in REGIONS)
            cal_f = sum(rec[f'win_halfb_f_{k}'] for k in REGIONS)
            parts = [(name, rec[f'win_n_{k}'], rec[f'win_flag_{k}'], rec[f'win_halfb_n_{k}'], rec[f'win_halfb_f_{k}'])
                     for k, name in REGIONS.items()]
            parts.append(('All', rec['win_n_total'], rec['win_flag_total'], cal_n, cal_f))
            for name, n, f, cn, cf in parts:
                a = acc.setdefault((cid, name), dict(windows=0, window_n=0, window_flags=0, expected_flags=0.0))
                a['windows'] += 1
                a['window_n'] += n
                a['window_flags'] += f
                a['expected_flags'] += n * cf / cn
        assert len(seen) == 10 * len(FRESH), (seed, len(seen))
        for (cid, name), a in acc.items():
            rows.append(dict(seed=seed, client=cid, region=name, **a))

    t = pd.DataFrame(rows).sort_values(['seed', 'client', 'region'])
    t['window_share'] = t.window_flags / t.window_n
    t['calibration_share'] = t.expected_flags / t.window_n
    t.to_csv(results.output_dir('derived', 'flagging', 'control') / 'region_flags.csv', index=False)

    for name in ['Benign', 'DDoS', 'DoS', 'All']:
        s = t[t.region == name]
        diff = 100 * (s.window_share - s.calibration_share)
        print(f'{name:6s} window {100 * s.window_share.min():.2f} to {100 * s.window_share.max():.2f} %, '
              f'calibration {100 * s.calibration_share.min():.2f} to {100 * s.calibration_share.max():.2f} %, '
              f'window minus calibration {diff.min():+.2f} to {diff.max():+.2f} pp')


if __name__ == '__main__':
    main()
