"""The runs of the arrival-order, Spoofing-prevalence and client-allocation conditions,
their declarations and one reader for every role.

Six conditions: the base condition (`stratified10-five-abundant-first`), the two client
allocations (skewed HalfBenign and OneClass) and three stratified variants of the base
condition (rare classes first, half and double Spoofing). Each has method, chronological and
supervised runs at seeds 110 to 112; the base condition and the two allocations also have
known-only controls. The stratified variants have no supervised run of their own: their
supervised inputs equal the base condition's, so their supervised reference is the base
condition's run at the same seed, marked reused.

Every recall and precision is recomputed from the common-test confusion counts in each round's
aggregate record and checked against the runner's own values: precision with no positive
predictions is left undefined where the runner wrote 0.
"""
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis import ledgers, results

BASE = 'stratified10-five-abundant-first'
ALLOCATIONS = ('halfbenign10-skew-five-30pct', 'oneclass7-shared-background-five')
VARIANTS = ('stratified10-five-rare-first', 'stratified10-five-spoofing-half', 'stratified10-five-spoofing-double')
CONDITIONS = (BASE,) + ALLOCATIONS + VARIANTS
# Short names key the run names and the per-condition table files; 'primary' is the base condition.
SHORT = {BASE: 'primary', ALLOCATIONS[0]: 'halfbenign', ALLOCATIONS[1]: 'one-holder',
         VARIANTS[0]: 'rare-first', VARIANTS[1]: 'spoofing-half', VARIANTS[2]: 'spoofing-double'}
SEEDS = (110, 111, 112)
CONTROL_SEEDS = {BASE: (100, 101, 102), ALLOCATIONS[0]: (200, 201, 202), ALLOCATIONS[1]: (200, 201, 202)}
NAMES = {0: 'Benign', 1: 'DDoS', 7: 'DoS', 2: 'Mirai', 4: 'Spoofing', 3: 'Reconnaissance', 5: 'Web', 6: 'BruteForce'}
ORDER = (0, 1, 7, 2, 4, 3, 5, 6)
ARM = {'arrival': 'method', 'control': 'control', 'chronological': 'chronological', 'supervised': 'supervised'}


def derived(*parts):
    """A directory under the package's derived output."""
    return results.output_dir('derived', 'conditions', *parts)


def manifest(cond, seed):
    return json.loads(results.corpus_manifest(f'{cond}-seed{seed}').read_text())


def declaration(cond, seed):
    """Arrival rounds and horizons from the condition's own manifest: a = onset window + T0."""
    m = manifest(cond, seed)
    t0 = int(m['initial_training_rounds'])
    return dict(clients=len(m['clients']), initial=tuple(int(c) for c in m['initial_classes']),
                arrival={int(c): int(onset) + t0 for c, onset, _ in m['arrivals']},
                declared_per_window={int(c): int(n) for c, _, n in m['arrivals']},
                T0=t0, F=t0 + int(m['observation_intervals']), E=int(m['final_round']),
                cap=int(m['run_cap']), window=int(m['window_size']))


def run_id(cond, seed, role):
    """The archive's run id for a condition, seed and role. Method and control runs are the
    session-policy runs."""
    fields = dict(condition=cond, seed=seed, role=role)
    if role in ('arrival', 'control'):
        fields['policy'] = 'session'
    found = results.select(**fields)
    assert len(found) == 1, (fields, found)
    return found[0]['run_id']


def run_path(cond, seed, role):
    """(directory holding the run's records, attempt id, whether the run is reused)."""
    reused = False
    if cond in VARIANTS and role == 'supervised':
        cond, reused = BASE, True
    d = results.run_dir(run_id(cond, seed, role))
    acc = json.loads((d / 'acceptance.json').read_text())
    assert acc.get('accepted') is True, (cond, seed, role)
    return d, acc['launch_id'], reused


def relative(d):
    """A run directory as a path relative to the results archive."""
    return Path(d).relative_to(results.results_root()).as_posix()


def absolute(path):
    """A run directory recorded relative to the results archive."""
    return results.results_root() / path


def inventory():
    out = []
    for cond in CONDITIONS:
        roles = ('arrival', 'chronological', 'supervised')
        for seed in SEEDS:
            for role in roles:
                d, attempt, reused = run_path(cond, seed, role)
                out.append(dict(run=f'{SHORT[cond]}-{seed}-{role}', condition=cond, short=SHORT[cond], seed=seed,
                                role=role, arm=ARM[role], reused_from_primary=reused, path=relative(d),
                                attempt=attempt))
        for seed in CONTROL_SEEDS.get(cond, ()):
            d, attempt, reused = run_path(cond, seed, 'control')
            out.append(dict(run=f'{SHORT[cond]}-{seed}-control', condition=cond, short=SHORT[cond], seed=seed,
                            role='control', arm='control', reused_from_primary=False, path=relative(d),
                            attempt=attempt))
    return out


def rounds_of(d):
    return sorted(int(os.path.basename(p)[1:3]) for p in glob.glob(str(Path(d) / 'r*-aggregate.json')))


def client_ids(d, r):
    return sorted(int(os.path.basename(p).split('-c')[1][:-5]) for p in glob.glob(str(Path(d) / f'r{r:02d}-c*.json')))


def check_against_record(agg, recall, precision):
    rr, rp = np.asarray(agg['recall'], float), np.asarray(agg['precision'], float)
    assert np.allclose(recall, rr, rtol=0, atol=1e-12), (agg['round'], recall, rr)
    defined = ~np.isnan(precision)
    assert np.allclose(precision[defined], rp[defined], rtol=0, atol=1e-12)
    assert np.all(rp[~defined] == 0)


def read_rounds(d, role, K, E):
    """Per round: confusion counts, recomputed recall and precision, the head, fitted and
    acquired federation support, and (round E) the confirmations."""
    d = Path(d)
    rounds = rounds_of(d)
    assert rounds == list(range(1, E + 1)), (d, rounds[:2], rounds[-2:])
    if role == 'supervised':
        assert json.loads((d / 'started.json').read_text())['head'] == 'complete 8-class'
    ledger_by_round = defaultdict(lambda: np.zeros(8, dtype=np.int64))
    if role in ('arrival', 'control'):
        for led in ledgers.ledgers(d).values():
            for r, c in zip(led['round'].tolist(), led['label'].tolist()):
                ledger_by_round[int(r)][int(c)] += 1
    acquired = np.zeros(8, dtype=np.int64)
    out, confirmations = [], []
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
        heads = set(range(8)) if role == 'supervised' else {int(k) for k in agg['mapping']}
        cids = client_ids(d, r)
        assert len(cids) == K, (d, r, cids)
        clients = [json.loads((d / f'r{r:02d}-c{c}.json').read_text()) for c in cids]
        fitted = np.sum([np.asarray(c['fitted_by_class'], dtype=np.int64) for c in clients], axis=0)
        if role == 'chronological':
            acquired = np.sum([np.asarray(c['stream_labels_supplied_by_class'], dtype=np.int64) for c in clients], axis=0)
        elif role in ('arrival', 'control'):
            acquired = acquired + ledger_by_round[r]
        if r == E and role in ('arrival', 'control'):
            confirmations = [(int(x['class']), int(x['round'])) for x in agg['confirmations']]
        out.append(dict(round=r, cm=cm, recall=recall, precision=precision, heads=heads, bfa=float(bfa),
                        fitted=fitted, acquired=acquired.copy() if role != 'supervised' else None,
                        annotation=agg.get('annotation') or {}))
    if role in ('arrival', 'control'):
        assert int(sum(v.sum() for v in ledger_by_round.values())) == int(acquired.sum())
    return out, confirmations
