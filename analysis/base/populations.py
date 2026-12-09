"""The same predictions scored on the known-class populations and on the full common test.

Three populations of the one fixed common test (2,940,447 rows, all eight classes):
  full              every row
  initial known     rows of the classes known from the start: Benign, DDoS and DoS
  expanding known   rows of the classes the evaluated model has an output for, read from the
                    round's own aggregate `mapping`, which the runner computes before that
                    round's evaluation. A supervised reference has every output of its condition
                    from round 1 (run_observation_supervised.py), so for it this is the full test.
Accuracy on a population is the sum of its classes' diagonal counts over its rows, from the
integer confusion matrix, which is what the runner evaluated. Per-class recall has the same
denominator in every population that contains the class, and no filtered recall in one that
does not.

Writes derived/base/data/a1_trajectory.csv (every run and round) and a1_class_recall.csv (every
class at F = 29 and E = 57), for the held-out runs of the base condition.
"""
import csv
import json

import numpy as np

from analysis.base.common import COND, CONTROLS, SEEDS, data_dir, run_dir

NAMES = {0: 'Benign', 1: 'DDoS', 2: 'Mirai', 3: 'Reconnaissance', 4: 'Spoofing', 5: 'Web', 6: 'BruteForce', 7: 'DoS'}
ORDER = (0, 1, 7, 2, 4, 3, 5, 6)
INITIAL = (0, 1, 7)
TEST_ROWS = 2940447
BLOCK = 'primary held-out'
CONDITION = dict(name=COND, F=29, E=57, arrivals={2: 8, 4: 12, 3: 16, 5: 20, 6: 24}, n=8, initial=INITIAL,
                 names=NAMES, order=ORDER)
KNOWN_ONLY = {'control'}


def runs():
    out = [dict(block=BLOCK, seed=s, arm='control', path=run_dir('control', s)) for s in CONTROLS]
    for s in SEEDS:
        for arm in ('method', 'periodic', 'non-adaptive', 'chronological', 'supervised'):
            out.append(dict(block=BLOCK, seed=s, arm=arm, path=run_dir(arm, s)))
    for run in out:
        run['stream'] = 'known-only' if run['arm'] in KNOWN_ONLY else 'arrival'
    return out


def load(run):
    """Every round's confusion and the classes the evaluated model could predict."""
    cond = CONDITION
    d = run['path']
    started = json.loads((d / 'started.json').read_text())
    complete = json.loads((d / 'complete.json').read_text())
    final = cond['E']
    assert started['final_round'] == final, (d, started['final_round'])
    assert complete.get('rounds', final) == final, d
    n = cond['n']
    rounds = {}
    for r in range(1, final + 1):
        a = json.loads((d / f'r{r:02d}-aggregate.json').read_text())
        assert a['round'] == r
        assert a['confusion_rows'] == [f'class{i}' for i in range(n)]
        assert a['confusion_columns'] == [f'class{i}' for i in range(n)]
        cm = np.asarray(a['confusion'], dtype=np.int64)
        assert cm.shape == (n, n) and cm.sum() == TEST_ROWS
        if a.get('mapping') is None:
            # every output from round 1: a full-partition reference
            assert run['arm'] == 'supervised' and started.get('arm') == 'supervised_fedavg', d
            known = set(range(n))
        else:
            mapping = {int(k): int(v) for k, v in a['mapping'].items()}
            assert sorted(mapping.values()) == list(range(len(mapping))), (d, r)
            known = set(mapping)
            if 'head_width' in a:
                assert a['head_width'] == len(mapping)
        # the mapping is the evaluated head: no output predicts a class outside it
        for c in range(n):
            if c not in known:
                assert cm[:, c].sum() == 0, (d, r, c)
        rounds[r] = dict(cm=cm, known=known, confirmations=a.get('confirmations'))
    return started, rounds


def accuracy(cm, classes):
    classes = sorted(classes)
    rows = int(cm[classes].sum())
    hits = int(sum(cm[c, c] for c in classes))
    return hits, rows, hits / rows


def names(classes):
    return ', '.join(NAMES[k] for k in ORDER if k in classes)


def excluded_status(c, r, known, stream='arrival'):
    """Why a class with rows in the common test is outside the expanding known population."""
    if stream == 'known-only':
        return 'never presented in a known-only stream'
    a = CONDITION['arrivals'].get(c)
    if a is None:
        return 'never presented in this condition'
    if r < a:
        return f'not yet arrived (a = {a})'
    return f'arrived at {a}, no output yet'


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (data_dir() / f'{name}.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print('wrote', name, len(rows))


def main():
    traj, recall_rows = [], []
    by_space = None
    cond = CONDITION
    ncls, cname, order = cond['n'], cond['names'], cond['order']
    for run in runs():
        started, rounds = load(run)
        sup = rounds[1]['cm'].sum(axis=1)
        if by_space is None:
            by_space = sup
        assert (sup == by_space).all(), 'every run must score the same common test'
        supports = sup
        for r, x in rounds.items():
            cm, known = x['cm'], x['known']
            if r > 1 and known != rounds[r - 1]['known']:
                assert rounds[r - 1]['known'] < known, (run['path'], r)
            hf, nf, af = accuracy(cm, range(ncls))
            hi, ni, ai = accuracy(cm, cond['initial'])
            hk, nk, ak = accuracy(cm, known)
            excl = [c for c in order if c not in known and supports[c] > 0]
            endpoint = 'F' if r == cond['F'] else 'E' if r == cond['E'] else ''
            base = dict(block=run['block'], condition=cond['name'], seed=run['seed'], arm=run['arm'], round=r)
            row = dict(base, endpoint=endpoint, known_classes=names(known), n_known_classes=len(known),
                       n_classes=ncls,
                       rows_full=nf, rows_initial=ni, rows_known=nk,
                       correct_full=hf, correct_initial=hi, correct_known=hk,
                       acc_full=af, acc_initial=ai, acc_known=ak,
                       rows_outside_known=nf - nk, share_outside_known=(nf - nk) / nf,
                       outside_known=names(excl), n_outside_known=len(excl),
                       outside_known_status='; '.join(f'{cname[c]}: {excluded_status(c, r, known, run["stream"])}' for c in excl))
            traj.append(row)
            if endpoint:
                for c in order:
                    rec = cm[c, c] / supports[c]
                    recall_rows.append(dict(base, endpoint=endpoint, cls=cname[c], support=int(supports[c]),
                                            correct=int(cm[c, c]), recall_full=rec,
                                            in_initial=c in cond['initial'], in_known=c in known,
                                            recall_known_population=rec if c in known else '',
                                            recall_initial_population=rec if c in cond['initial'] else '',
                                            status='' if c in known else excluded_status(c, r, known, run['stream'])))
    write_csv('a1_trajectory', traj)
    write_csv('a1_class_recall', recall_rows)


if __name__ == '__main__':
    main()
