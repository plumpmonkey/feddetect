"""Per-round, per-class metrics of the base condition's held-out arrival runs and references.

Every number is recomputed from the common-test confusion counts each aggregate record holds,
with the runners' definitions: recall is hits over the class's test rows, precision is hits over
the rows predicted as the class. Where the runners write a precision of 0 for a class no row was
predicted as, this reader leaves it undefined (NaN), and `check_against_record` confirms that
this is the only place the two disagree.

An output exists for a class at round r when the round-r aggregate's `mapping` names it (method,
periodic and chronological reference; the mapping a record holds is the head that round was
evaluated with). The supervised reference has the complete eight-class head from round 1, as
its `started.json` records. A class without an output has a recall of 0 by construction, which
`has_output` keeps apart from a measured zero.

Labelled support at round r, federation totals over the ten clients:
  acquired   labels of the class revealed in rounds 1 to r: the client ledgers for the method and
             the periodic control (every purpose and use), `stream_labels_supplied_by_class` for
             the chronological reference. The supervised reference acquires none; it fits its
             full partition from round 1
  fitted     distinct rows of the class in round r's fit, `fitted_by_class` in each client's
             round record, historical rows included
"""
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.base.common import SEEDS, declaration, run_dir

NAMES = {0: 'Benign', 1: 'DDoS', 7: 'DoS', 2: 'Mirai', 4: 'Spoofing', 3: 'Reconnaissance', 5: 'Web', 6: 'BruteForce'}
ORDER = (0, 1, 7, 2, 4, 3, 5, 6)
ARMS = ('method', 'periodic', 'chronological', 'supervised')

_decl = declaration()
T0 = int(_decl['initial_training_rounds'])
ARRIVAL = {int(a['class']): int(a['onset']) + T0 for a in _decl['arrivals']}   # a: onset window plus T0
INITIAL = tuple(int(c) for c in _decl['initial_classes'])
F = T0 + int(_decl['observation_intervals'])                                    # last fresh window
E = int(_decl['final_round'])
assert ARRIVAL == {2: 8, 4: 12, 3: 16, 5: 20, 6: 24} and (F, E) == (29, 57), (ARRIVAL, F, E)


def _ledger_by_round(d):
    """Labels revealed per round and class, federation total, from every client ledger."""
    out = defaultdict(lambda: defaultdict(int))
    paths = sorted(glob.glob(str(d / 'annotation' / 'client_*_ledger.json')))
    assert len(paths) == 10, (d, len(paths))
    for p in paths:
        for v in json.load(open(p)).values():
            out[int(v[1])][int(v[0])] += 1
    return out


def check_against_record(agg, recall, precision):
    """The recomputed values against the runner's own: recall equal everywhere, precision equal
    wherever it is defined and recorded as 0 wherever this reader leaves it undefined."""
    rr, rp = np.asarray(agg['recall'], float), np.asarray(agg['precision'], float)
    assert np.allclose(recall, rr, rtol=0, atol=1e-12), (agg['round'], recall, rr)
    defined = ~np.isnan(precision)
    assert np.allclose(precision[defined], rp[defined], rtol=0, atol=1e-12)
    assert np.all(rp[~defined] == 0)


def read_run(arm, seed):
    """One row per round and class, plus the run's confirmations."""
    d = run_dir(arm, seed)
    if arm == 'supervised':
        assert json.loads((d / 'started.json').read_text())['head'] == 'complete 8-class'
    ledger = _ledger_by_round(d) if arm in ('method', 'periodic') else None
    acquired = np.zeros(8, dtype=np.int64)
    rows = []
    rounds = sorted(int(os.path.basename(p)[1:3]) for p in glob.glob(str(d / 'r*-aggregate.json')))
    assert rounds == list(range(1, E + 1)), (arm, seed, rounds[:3], rounds[-3:])
    confirmations = []
    for r in rounds:
        agg = json.loads((d / f'r{r:02d}-aggregate.json').read_text())
        assert agg['confusion_rows'] == agg['confusion_columns'] == [f'class{i}' for i in range(8)]
        cm = np.asarray(agg['confusion'], dtype=np.int64)
        support, predicted, hits = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
        assert np.all(support > 0)
        recall = hits / support
        precision = np.where(predicted > 0, hits / np.where(predicted > 0, predicted, 1), np.nan)
        check_against_record(agg, recall, precision)
        bfa = cm[0, 1:].sum() * 100000 / support[0]
        assert abs(bfa - float(agg['benign_false_attacks_per_100000'])) < 1e-9
        heads = set(range(8)) if arm == 'supervised' else {int(k) for k in agg['mapping']}
        clients = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(d / f'r{r:02d}-c*.json')))]
        assert len(clients) == 10
        fitted = np.sum([np.asarray(c['fitted_by_class'], dtype=np.int64) for c in clients], axis=0)
        if arm == 'chronological':
            acquired = np.sum([np.asarray(c['stream_labels_supplied_by_class'], dtype=np.int64) for c in clients], axis=0)
        elif ledger is not None:
            acquired = acquired + np.array([ledger[r].get(c, 0) for c in range(8)], dtype=np.int64)
        if r == E and arm in ('method', 'periodic'):
            confirmations = [(int(x['class']), int(x['round'])) for x in agg['confirmations']]
        for c in range(8):
            rows.append(dict(arm=arm, seed=seed, round=r, cls=c, name=NAMES[c], has_output=c in heads,
                             head_width=len(heads), test_rows=int(support[c]), hits=int(hits[c]),
                             predicted=int(predicted[c]), recall=float(recall[c]),
                             precision=float(precision[c]),
                             to_benign=float(cm[c, 0] / support[c]) if c else np.nan,
                             benign_false_attacks_per_100000=float(bfa),
                             acquired=int(acquired[c]) if arm != 'supervised' else np.nan,
                             fitted=int(fitted[c])))
    if ledger is not None:
        assert sum(sum(v.values()) for v in ledger.values()) == int(acquired.sum())
    return pd.DataFrame(rows), confirmations


def load():
    frames, conf = [], {}
    for arm in ARMS:
        for seed in SEEDS:
            df, c = read_run(arm, seed)
            frames.append(df)
            conf[(arm, seed)] = c
    return pd.concat(frames, ignore_index=True), conf


def value(T, arm, seed, r, c, col):
    x = T[(T.arm == arm) & (T.seed == seed) & (T['round'] == r) & (T.cls == c)][col]
    assert len(x) == 1, (arm, seed, r, c, col, len(x))
    return x.iloc[0]
