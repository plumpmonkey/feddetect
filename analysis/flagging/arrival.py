"""Flagged shares and region scores of FedDetect when Mirai and Spoofing arrive, base condition.

For FedDetect's arrival runs (seeds 110 to 112), in the round Mirai arrives (8) and the round
Spoofing arrives (12), each client's flags in each initial-class region of its window are set
beside the share of that region's half-B calibration observations flagged in the same round's
record. A region holds the observations the monitor's copy of the classifier assigns to one
initial class. The server's region scores for the alarms of those rounds are read from its log,
on the log10 scale the implementation stores, with the pooled and single-client branches.

Reads the runs' own records. Writes derived/flagging/arrival/region_flags.csv and region_scores.csv.
"""
import glob
import json
import re

import pandas as pd

from analysis import results
from analysis.flagging import REGIONS, run_dir

SEEDS = [110, 111, 112]
ROUNDS = {8: 'Mirai', 12: 'Spoofing'}
SCORE = re.compile(r"(\d+): log10p (-?[\d.]+) \(pooled (-?[\d.]+), single-client (-?[\d.]+); (\d+) rate and (\d+) MMD terms\)")
TAU = re.compile(r"below (-?[\d.]+) \(pooled")


def main():
    out = results.output_dir('derived', 'flagging', 'arrival')
    flags, scores = [], []
    for seed in SEEDS:
        d = run_dir(seed, 'arrival')
        for rnd, family in ROUNDS.items():
            paths = sorted(glob.glob(str(d / f'r{rnd:02d}-c*.json')))
            assert len(paths) == 10, (seed, rnd, len(paths))
            for p in paths:
                rec = json.load(open(p))
                for k, name in REGIONS.items():
                    n, f = rec[f'win_n_{k}'], rec[f'win_flag_{k}']
                    cn, cf = rec[f'win_halfb_n_{k}'], rec[f'win_halfb_f_{k}']
                    assert n > 0 and cn > 0, (seed, rnd, rec['cid'], name)
                    flags.append(dict(seed=seed, round=rnd, arriving=family, client=rec['cid'], region=name,
                                      window_n=n, window_flags=f, calibration_n=cn, calibration_flags=cf))
            log = open(d / 'server.log').read().splitlines()
            regions = [ln for ln in log if ln.startswith(f'INFO:server:Round {rnd}: ANNOTATION - regions ')]
            alarms = [ln for ln in log if ln.startswith(f'INFO:server:Round {rnd}: ANNOTATION - alarm=')]
            assert len(regions) == 1 and len(alarms) == 1, (seed, rnd, len(regions), len(alarms))
            taus = set(TAU.findall(alarms[0]))
            assert len(taus) <= 1
            tau = float(taus.pop()) if taus else None
            for region, score, pooled, single, rate_terms, mmd_terms in SCORE.findall(regions[0]):
                score = float(score)
                scores.append(dict(seed=seed, round=rnd, arriving=family, region=REGIONS.get(int(region), int(region)),
                                   log10_score=score, log10_pooled=float(pooled), log10_single=float(single),
                                   rate_terms=int(rate_terms), mmd_terms=int(mmd_terms), log10_tau=tau,
                                   alarm=f'"{region}: log10p' in alarms[0]))

    t = pd.DataFrame(flags)
    t['window_share'] = t.window_flags / t.window_n
    t['calibration_share'] = t.calibration_flags / t.calibration_n
    t.to_csv(out / 'region_flags.csv', index=False)
    s = pd.DataFrame(scores)
    s.to_csv(out / 'region_scores.csv', index=False)

    for (rnd, name), g in t.groupby(['round', 'region']):
        diff = 100 * (g.window_share - g.calibration_share)
        print(f'round {rnd} {name:6s} window {100 * g.window_share.min():.1f} to {100 * g.window_share.max():.1f} %, '
              f'calibration {100 * g.calibration_share.min():.2f} to {100 * g.calibration_share.max():.2f} %, '
              f'window minus calibration {diff.min():+.1f} to {diff.max():+.1f} pp')
    print(s.to_string(index=False))


if __name__ == '__main__':
    main()
