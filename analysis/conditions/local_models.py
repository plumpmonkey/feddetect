"""Local against aggregated recognition, evaluated offline on the common test.

A client-round record's `heldout_recall_<class>` scores the global model the client received,
before its local fit, on that client's own held-out rows, so it cannot compare a client's
locally fitted model with the aggregate. This script loads the weights each client handed
back after its fit in round r (`r<r>-c<client>.npz`) and the round's FedAvg aggregate of
them (`r<r>-aggregate.npz`), and scores both on the same common test with the runner's
own `evaluate`, under the round's own class mapping and the runner's TensorFlow settings,
after checking both test files against the digests the run recorded in `started.json`.
Before any client is scored, the aggregate's confusion matrix must reproduce the one the run
recorded for that round exactly; a run that does not reproduce stops the script.

Rounds: each arriving class's a + 5, F and E, from the condition's declaration. Runs: the
method arrivals of the two client allocations and of the base condition. The common test
arrays are read from a prepared export (`inputs/test_x.npy`, `inputs/test_y.npy`), given by
--export or FEDDETECT_EXPORT, by default `data/export` in the repository. Writes
data/local.csv: run, round, model (aggregate or the client id), true class and the
confusion row, predicted class 0 to 7.

    python -m analysis.conditions.local_models [--export DIR] [run ...]
"""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from analysis import results
from analysis.conditions import common as C

RUNS = [f'{C.SHORT[c]}-{s}-arrival' for c in (C.BASE,) + C.ALLOCATIONS for s in C.SEEDS]


def export_root(given=None):
    return Path(given or os.environ.get('FEDDETECT_EXPORT') or results.REPO / 'data' / 'export').resolve()


class _Watch:
    def check(self):
        pass


def score(run, export):
    from training import configure_tf
    configure_tf()
    from model import load_model
    from run_observation_annotated import evaluate
    info = next(r for r in C.inventory() if r['run'] == run)
    d = C.absolute(info['path'])
    dec = C.declaration(info['condition'], info['seed'])
    data = Path(export) / 'inputs'
    recorded = json.loads((d / 'started.json').read_text())['provenance']['files']
    for name in ('test_x.npy', 'test_y.npy'):
        digest = hashlib.sha256((data / name).read_bytes()).hexdigest()
        if digest != recorded[name]:
            raise SystemExit(f'{run}: {name} differs from the file the run recorded')
    tx = np.load(data / 'test_x.npy', mmap_mode='r')
    ty = np.load(data / 'test_y.npy', mmap_mode='r')
    rounds = sorted({a + 5 for a in dec['arrival'].values()} | {dec['F'], dec['E']})
    rows = []
    for r in rounds:
        agg = json.loads((d / f'r{r:02d}-aggregate.json').read_text())
        mapping = {int(k): int(v) for k, v in agg['mapping'].items()}
        models = [('aggregate', d / f'r{r:02d}-aggregate.npz')]
        models += [(str(c), d / f'r{r:02d}-c{c}.npz') for c in C.client_ids(d, r)]
        assert len(models) == dec['clients'] + 1
        for name, path in models:
            with np.load(path) as z:
                weights = [z[f'arr_{i}'] for i in range(len(z.files))]
            assert weights[-1].shape[0] == len(mapping), (run, r, name, weights[-1].shape, mapping)
            model = load_model(46, len(mapping), .001, has_other_class=False)
            model.set_weights(weights)
            ev = evaluate(model, tx, ty, mapping, _Watch(), False, 8)
            if name == 'aggregate' and ev['confusion'] != agg['confusion']:
                raise SystemExit(f'{run} round {r}: the aggregate does not reproduce its recorded confusion')
            for c, row in enumerate(ev['confusion']):
                rows.append(dict(run=run, round=r, model=name, true=c, **{f'pred_{j}': int(v) for j, v in enumerate(row)}))
        print(f'{run} round {r}: aggregate reproduced, {dec["clients"]} clients scored', flush=True)
    return rows


def main(runs=None, export=None):
    runs = runs or RUNS
    export = export_root(export)
    with ProcessPoolExecutor(max_workers=min(len(runs), 9)) as pool:
        scored = list(pool.map(partial(score, export=str(export)), runs))
    rows = [x for r in scored for x in r]
    with open(C.derived('data') / 'local.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f'local.csv: {len(rows)} rows')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Score client and aggregate models on the common test.')
    ap.add_argument('--export', help='the prepared export holding inputs/test_x.npy and inputs/test_y.npy')
    ap.add_argument('runs', nargs='*', help='runs to score, by default every method run of the three allocations')
    a = ap.parse_args()
    main(a.runs, a.export)
