"""The HalfBenign study's runs, declarations and one reader for every run kind.

The study gives the same observations to ten clients in two allocations. Under HalfBenign,
clients 0, 2, 4, 6 and 8 receive only Benign observations; under the matched stratified
allocation every client receives similar proportions. Each allocation has nineteen
known-only calibration producers (seeds 260 to 278), known-only controls of the alarm-driven
and periodic arms (seeds 300 to 304), and arrival runs of the alarm-driven arm, the periodic
arm and the chronological reference (seeds 310 to 314). The runs are those of the results
archive with study `halfbenign`.

Every recall and precision is recomputed from the common-test confusion counts in each
round's aggregate record and checked against the runner's own values: precision with no
positive prediction is left undefined where the runner wrote 0. Labels come from the client
ledgers after their reconciliation with the client-round records (`analysis.ledgers`).
"""
import glob
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis import ledgers, results

STUDY = 'halfbenign'
HB = 'halfbenign10-paired-benign-2000'
ST = 'stratified10-paired-benign-2000'
CONDITIONS = (HB, ST)
SHORT = {HB: 'halfbenign', ST: 'stratified'}
LABEL = {HB: 'HalfBenign', ST: 'Stratified'}
NAMES = {0: 'Benign', 1: 'DDoS', 7: 'DoS', 2: 'Mirai', 4: 'Spoofing', 3: 'Reconnaissance', 5: 'Web', 6: 'BruteForce'}
ORDER = (0, 1, 7, 2, 4, 3, 5, 6)
INITIAL = (0, 1, 7)
ARRIVING = (2, 4, 3, 5, 6)                 # arrival order, from the manifests
ATTACKS = (1, 2, 3, 4, 5, 6, 7)
CONTROL_SEEDS = (300, 301, 302, 303, 304)
ARRIVAL_SEEDS = (310, 311, 312, 313, 314)
CALIBRATION_SEEDS = tuple(range(260, 279))
EVEN = (0, 2, 4, 6, 8)                     # benign-only under HalfBenign; checked against each manifest
ODD = (1, 3, 5, 7, 9)
ARM_LABEL = {'alarm': 'Alarm-driven', 'periodic': 'Periodic', 'chronological': 'Chronological', 'producer': 'Producer'}

# archive role and acquisition policy -> (arm, set, stream kind)
ROLE = {('calibration', 'session'): ('producer', 'calibration', 'known_only'),
        ('control', 'session'): ('alarm', 'held-out', 'known_only'),
        ('control', 'periodic'): ('periodic', 'held-out', 'known_only'),
        ('arrival', 'session'): ('alarm', 'held-out', 'arrival'),
        ('arrival', 'periodic'): ('periodic', 'held-out', 'arrival'),
        ('chronological', ''): ('chronological', 'held-out', 'arrival')}


def data_dir():
    return results.output_dir('derived', 'halfbenign', 'data')


def tables_dir():
    return results.output_dir('derived', 'halfbenign', 'tables')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def job_name(cond, seed, kind, arm):
    """The study's label for a run: C (calibration), K (known-only control), A (arrival), with the arm."""
    if kind == 'calibration':
        return f'C-{cond}-seed{seed}'
    tag = {('control', 'alarm'): 'K-session', ('control', 'periodic'): 'K-periodic', ('arrival', 'alarm'): 'A-session',
           ('arrival', 'periodic'): 'A-periodic', ('chronological', 'chronological'): 'A-chron'}[(kind, arm)]
    return f'{tag}-{cond}-seed{seed}'


def inventory():
    """Every run of the study in the archive, in archive order, with its run directory."""
    out = []
    for row in results.select(study=STUDY):
        arm, block, stream_kind = ROLE[(row['role'], row['policy'])]
        cond, seed, kind = row['condition'], int(row['seed']), row['role']
        path = results.run_dir(row['run_id'])
        local_eval = path / 'local-eval.json'
        out.append(dict(job=job_name(cond, seed, kind, arm), run_id=row['run_id'], set=block, condition=cond,
                        short=SHORT[cond], seed=seed, arm=arm, kind=kind, stream_kind=stream_kind,
                        accepted=True, path=str(path), local_eval=str(local_eval) if local_eval.exists() else ''))
    assert len({r['job'] for r in out}) == len(out)
    return out


def corpus_name(cond, seed):
    return f'{cond}-seed{seed}'


def manifest_path(cond, seed):
    return results.corpus_manifest(corpus_name(cond, seed))


def manifest(cond, seed):
    return json.loads(manifest_path(cond, seed).read_text())


def declaration(cond, seed):
    """Rounds and allowances from the corpus manifest: a = onset window + T0, F = T0 + windows."""
    m = manifest(cond, seed)
    t0 = int(m['initial_training_rounds'])
    attack_rows = [sum(int(n) for c, n in enumerate(cl['stream_counts']) if c != 0)
                   + sum(int(n) for c, n in enumerate(cl['partition_counts']) if c != 0) for cl in m['clients']]
    benign_only = tuple(i for i, n in enumerate(attack_rows) if n == 0)
    return dict(clients=len(m['clients']), initial=tuple(int(c) for c in m['initial_classes']),
                arrival={int(c): int(onset) + t0 for c, onset, _ in m['arrivals']},
                declared_per_window={int(c): int(n) for c, _, n in m['arrivals']},
                T0=t0, F=t0 + int(m['observation_intervals']), E=int(m['final_round']),
                cap=int(m['run_cap']), ceiling=int(m['session_ceiling']), budget=int(m['budget_per_client']),
                window=int(m['window_size']), benign_only=benign_only, stream_kind=m['stream_kind'])


def group_of(cond, cid):
    """Client group: benign-only or mixed under HalfBenign; under stratified the same client ids,
    so a paired comparison can name the five clients that are benign-only in the other condition."""
    if cond == HB:
        return 'benign-only' if cid in EVEN else 'mixed'
    return 'stratified-even' if cid in EVEN else 'stratified-odd'


def rounds_of(d):
    return sorted(int(os.path.basename(p)[1:3]) for p in glob.glob(str(Path(d) / 'r*-aggregate.json')))


def client_ids(d, r):
    return sorted(int(os.path.basename(p).split('-c')[1][:-5]) for p in glob.glob(str(Path(d) / f'r{r:02d}-c*.json')))


def metrics_from_confusion(cm):
    cm = np.asarray(cm, dtype=np.int64)
    support, predicted, hits = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    recall = np.where(support > 0, hits / np.where(support > 0, support, 1), np.nan)
    precision = np.where(predicted > 0, hits / np.where(predicted > 0, predicted, 1), np.nan)
    bfa = cm[0, 1:].sum() * 100000 / support[0]
    return recall, precision, float(bfa)


def check_against_record(rec, recall, precision, bfa, where):
    rr, rp = np.asarray(rec['recall'], float), np.asarray(rec['precision'], float)
    assert np.allclose(recall, rr, rtol=0, atol=1e-12), (where, recall, rr)
    defined = ~np.isnan(precision)
    assert np.allclose(precision[defined], rp[defined], rtol=0, atol=1e-12), where
    assert np.all(rp[~defined] == 0), where
    assert abs(bfa - float(rec['benign_false_attacks_per_100000'])) < 1e-9, where


def read_rounds(d, kind, K, E):
    """Per round: confusion counts, recomputed recall and precision (checked against the runner),
    the head, fitted rows and aggregation weights by client, cumulative acquired federation labels by
    class, the annotation record. Returns (rounds, round-E confirmations, comparisons checked)."""
    d = Path(d)
    rounds = rounds_of(d)
    assert rounds == list(range(1, E + 1)), (d, rounds[:2], rounds[-2:])
    ledger_by_round = defaultdict(lambda: np.zeros(8, dtype=np.int64))
    if kind in ('arrival', 'control', 'calibration'):
        for led in ledgers.ledgers(d).values():
            for r, c in zip(led['round'].tolist(), led['label'].tolist()):
                ledger_by_round[int(r)][int(c)] += 1
    acquired = np.zeros(8, dtype=np.int64)
    out, confirmations, checked = [], [], 0
    for r in rounds:
        agg = json.loads((d / f'r{r:02d}-aggregate.json').read_text())
        assert agg['confusion_rows'] == agg['confusion_columns'] == [f'class{i}' for i in range(8)]
        cm = np.asarray(agg['confusion'], dtype=np.int64)
        assert np.all(cm.sum(axis=1) > 0)
        recall, precision, bfa = metrics_from_confusion(cm)
        check_against_record(agg, recall, precision, bfa, (str(d), r))
        checked += 1
        heads = {int(k) for k in agg['mapping']}
        cids = client_ids(d, r)
        assert cids == list(range(K)), (d, r, cids)
        clients = [json.loads((d / f'r{r:02d}-c{c}.json').read_text()) for c in cids]
        fitted = np.sum([np.asarray(c['fitted_by_class'], dtype=np.int64) for c in clients], axis=0)
        weights = [int(c['distinct_fitted']) for c in clients]
        if kind == 'chronological':
            acquired = np.sum([np.asarray(c['stream_labels_supplied_by_class'], dtype=np.int64) for c in clients], axis=0)
        else:
            acquired = acquired + ledger_by_round[r]
        if r == E and kind != 'chronological':
            confirmations = [(int(x['class']), int(x['round'])) for x in agg.get('confirmations') or []]
        out.append(dict(round=r, cm=cm, recall=recall, precision=precision, heads=heads, bfa=bfa,
                        fitted=fitted, weights=weights, acquired=acquired.copy(),
                        annotation=agg.get('annotation') or {}, expanded=agg.get('expanded')))
    if kind != 'chronological':
        assert int(sum(v.sum() for v in ledger_by_round.values())) == int(acquired.sum())
    return out, confirmations, checked


def clopper_pearson(k, n, level=0.95):
    """Exact two-sided binomial interval for k events in n runs."""
    from scipy.stats import beta
    a = 1 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi
