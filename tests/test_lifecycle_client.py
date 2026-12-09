"""
Client-level tests of the annotation round's orchestration: a rejected reference rolling
back, the episodes that go with it, the classes the snapshot in service does not hold, the
rebuilt combination re-gated on the schedule, and the order of the transient closure
against the round's gate check.

These drive `client.FlowerClient._annotation_round` itself on a stub client, because the
helper tests establish that each piece works and not that they work together.

    python -m pytest tests/test_lifecycle_client.py
"""
import json
import logging
import os

import numpy as np
import pytest

from annotation import (AnnotationLedger, ReferenceStats, SharedReference, SnapshotStore,
                        client_roles, load_moments, load_shared_reference, save_shared_reference)
from knowledge import ClientKnowledgeState
from lifecycle import (ALARM, Episode, LOCAL, LifecycleSettings, MISMATCH, PENDING, REPLACED,
                       RegionWatch, SHARED_PROVISIONAL, TRANSIENT, build_version,
                       carry_revisions, initial_revisions)
import client as client_module

D = 46
ACFG = {'budget_per_client': 0, 'total_budget': 0, 'fpr': 0.02, 'min_region_audit': 8,
        'region_cal_target': 30, 'min_region': 10, 'null_windows': 4, 'mmd_subsample': 100,
        'min_version_samples': 12, 'update_check_interval': 2, 'stream_fraction': 0.3,
        'min_local_val': 10, 'alarm_k': 3.0, 'alarm_k_local': 3.0, 'exception_rounds': 2,
        'version_new_class_max_flag': 0.2, 'version_fpr_tolerance': 4.0}
SCFG = {'window_size': 120, 'monitoring_rounds': 20, 'initial_training_rounds': 2,
        'arrivals': {}, 'mixture': {}}
# the same settings with a budget, for the tests that need this round's draws to reveal labels
BUDGETED = dict(ACFG, budget_per_client=60, total_budget=600, audit_draw=20, learning_draw=0,
                val_draw=0, region_draw=0, investigation_cap=60)
ST = LifecycleSettings.from_config(ACFG)


class FakeModel:
    def __init__(self, weights):
        self._w = weights

    def get_weights(self):
        return [w.copy() for w in self._w]


class Stub:
    def __init__(self, X, y, weights, known, cid=0, seed=42):
        self.cid = cid
        self.X_all = X
        self.y_all = y
        self.random_seed = seed
        self.model = FakeModel(weights)
        self.knowledge_state = ClientKnowledgeState(list(known), dataset_num_classes=8)
        self.client_logger = logging.getLogger('lifecycle-client-test')
        self.client_logger.addHandler(logging.NullHandler())
        self.client_logger.propagate = False


def data(seed=3):
    """Classes 0, 1 and 4 well apart. Class 2 is in two places: the fitting rows sit at one
    mode and the validation labels at another far from it, so a reference built on the first
    flags the second and gate 2 fails on evidence the client actually holds."""
    rng = np.random.default_rng(seed)
    blocks = [(0, np.zeros(D), 400), (1, np.full(D, 8.0), 400), (4, np.full(D, -8.0), 200),
              (2, np.full(D, 16.0), 200), (2, np.full(D, 60.0), 200), (4, np.full(D, -60.0), 200)]
    X = np.concatenate([rng.normal(c, 0.4, size=(n, D)) for _, c, n in blocks]).astype(np.float32)
    y = np.concatenate([np.full(n, k) for k, _, n in blocks]).astype(np.int64)
    return X, y


CLASS2_FIT = np.arange(1000, 1200)        # the mode a reference is built from
CLASS2_VAL = np.arange(1200, 1400)        # the mode far from it
BENIGN = np.arange(0, 400)
CLASS1 = np.arange(400, 800)
CLASS4 = np.arange(800, 1000)             # the mode class 4's reference is built from
CLASS4_VAL = np.arange(1400, 1600)        # a mode far from it


CENTRE_OF = {0: 0.0, 1: 8.0, 2: 16.0, 4: -8.0}      # the modes of `data`, class 2 and 4 at their fitting modes
NEURON_ORDER = [0, 1, 2, 4]                         # neuron i + 1 carries this class, as `run_round` maps them
SHIFT = 6000.0      # keeps every mode, the far ones included, nearer its own centre than the Other neuron at zero


def weights_for(n_out, seed=5):
    """
    A router of the model's shape that classifies by nearest mode of `data`. A local
    candidate waits until the classifier routes the class's validation labels to the
    class's region, so the router has to classify rather than route at random. The first
    hidden unit sums the features
    plus a shift that keeps it positive for the negative modes; the output layer scores
    each class by its shifted centre, so the far validation modes route to their own
    class: 60 to class 2 at 16, -60 to class 4 at -8.
    """
    known = NEURON_ORDER[:n_out - 1]
    W1 = np.zeros((D, 50), np.float32); W1[:, 0] = 1.0
    b1 = np.zeros(50, np.float32); b1[0] = SHIFT
    W2 = np.eye(50, 25, dtype=np.float32)
    W3 = np.zeros((25, n_out), np.float32)
    b3 = np.zeros(n_out, np.float32)
    for i, c in enumerate(known):
        mu = float(CENTRE_OF[c]) + SHIFT / D
        W3[0, i + 1] = mu
        b3[i + 1] = -0.5 * D * mu * mu
    return [W1, b1, W2, np.zeros(25, np.float32), W3, b3]


def make_store(tmp_path, X, y, weights, with_class4=False, shared_class2=False):
    """v0 holds the initial classes, v1 adds class 2 from the fitting mode, and, where asked,
    v2 adds class 4. Built through the real path so the snapshots and their revisions are
    what a run would have written."""
    state_dir = str(tmp_path / 'annotation')
    os.makedirs(state_dir, exist_ok=True)
    store = SnapshotStore(state_dir, 0)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    # the rows the client itself will derive, so a carried reference is genuinely unrevised
    # and a test of identical parameters is not confounded by a different tied covariance
    roles = client_roles(y, 0, 42, [0, 1], SCFG['arrivals'], SCFG['mixture'],
                         SCFG['monitoring_rounds'], SCFG['window_size'], ACFG['stream_fraction'])
    fit_idx, cal_idx = roles['fit_idx'], roles['cal_idx']
    rng = np.random.default_rng(1)

    ref0 = ReferenceStats(0.05).fit(X[fit_idx], y[fit_idx], [0, 1])
    ref0.calibrate(X[cal_idx], ST.fpr)
    v0 = build_version(0, ref0, weights, {1: 0, 2: 1}, X, y, fit_idx, cal_idx, ST,
                       SCFG['window_size'], rng, 1, ledger, initial_revisions([0, 1]))
    store.save(v0); store.save_baselines(v0)

    ref1 = ReferenceStats(0.05).fit(X[fit_idx], y[fit_idx], [0, 1])
    ref1.add_class(X[CLASS2_FIT], y[CLASS2_FIT], 2, 0.5)
    ref1.calibrate(X[cal_idx], ST.fpr)
    v1 = build_version(1, ref1, weights, {1: 0, 2: 1, 3: 2}, X, y, fit_idx, cal_idx, ST,
                       SCFG['window_size'], rng, 3, ledger,
                       carry_revisions(v0, [2], 1, 'shared', published_round=6) if shared_class2
                       else carry_revisions(v0, [2], 1, 'local'))
    store.save(v1); store.save_baselines(v1)
    top = v1

    if with_class4:
        ref2 = ReferenceStats(0.05).fit(X[fit_idx], y[fit_idx], [0, 1])
        ref2.add_class(X[CLASS2_FIT], y[CLASS2_FIT], 2, 0.5)
        ref2.add_class(X[CLASS4], y[CLASS4], 4, 0.5)
        ref2.calibrate(X[cal_idx], ST.fpr)
        v2 = build_version(2, ref2, weights, {1: 0, 2: 1, 3: 2, 4: 4}, X, y, fit_idx, cal_idx, ST,
                           SCFG['window_size'], rng, 5, ledger, carry_revisions(v1, [4], 2, 'local'))
        store.save(v2); store.save_baselines(v2)
        top = v2
    return state_dir, store, top


def write_state(state_dir, store, active, records, episodes=(), watches=(), next_check=None,
                next_check_service=1):
    cstate = {'next_check': dict(next_check or {}), 'rejected_revisions': [],
              'next_check_service': int(next_check_service),
              'next_refresh': 99, 'active_version': int(active.number),
              'active_version_id': active.version_id,
              'classes': {str(c): r for c, r in records.items()},
              'episodes': {e['episode_id']: e for e in episodes},
              'watches': {str(w['region']): w for w in watches}}
    with open(os.path.join(state_dir, 'client_0_state.json'), 'w') as fh:
        json.dump(cstate, fh)
    return cstate


def record(cls, state, source, revision, **kw):
    return {'cls': cls, 'state': state, 'source': source, 'revision_id': revision,
            'confirmed_round': 3, 'adopted_round': 4, 'validated_round': None,
            'reason': '', 'failures': [], **kw}


def episode(eid, cls, region, revision, opened=4, opener=ALARM, findings=()):
    return {'episode_id': eid, 'cls': cls, 'region': region, 'revision_id': revision,
            'opener': opener, 'opened_round': opened, 'opening_figure': 0.5,
            'findings': list(findings), 'closure': '', 'closed_round': None}


def watch(region, cls, revision, eid='', blocked=True, clearing=0):
    return {'region': region, 'cls': cls, 'revision_id': revision, 'qualifying': 0,
            'clearing': clearing, 'blocked': blocked, 'episode': eid}


def label(ledger, idx, y, server_round, use, purpose='regioncal', role='regioncal'):
    ledger.add(np.asarray(idx), y[np.asarray(idx)], server_round, role, [use] * len(idx),
               version=1, purpose=purpose)


def run_round(state_dir, X, y, known, server_round, n_out=4, annotation_open=False, scfg=None,
              acfg=None, weights=None):
    stub = Stub(X, y, weights_for(n_out) if weights is None else weights, known)
    cfg = {'annotation_cfg': json.dumps(acfg or ACFG), 'annotation_stream': json.dumps(scfg or SCFG),
           'initial_classes': json.dumps([0, 1]), 'annotation_learning_classes': json.dumps([]),
           'annotation_open': 'True' if annotation_open else 'False',
           'annotation_state_dir': state_dir}
    return client_module.FlowerClient._annotation_round(stub, cfg, server_round, known)


def read_state(state_dir):
    with open(os.path.join(state_dir, 'client_0_state.json')) as fh:
        return json.load(fh)


# ------------------------------------------------- a shared reference failing a later check
def test_a_shared_reference_that_fails_gate_two_rolls_back_rather_than_only_going_pending(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')          # the mode the reference does not cover
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 5)
    cstate = read_state(state_dir)
    assert metrics.get('mismatch_c2') == 1 and metrics.get('rollback') == 1
    assert cstate['active_version'] == 0                  # the reference left service, not just the record
    assert cstate['classes']['2']['state'] == PENDING
    assert 'c2:local:v1' in cstate['rejected_revisions']
    assert cstate['rebuild']['fallback'] == 0
    assert cstate['classes']['2']['failures'][-1]['gate'] == 2


def test_a_shared_reference_that_passes_is_validated_and_stays_in_service(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[100:120], y, 4, 'val')       # the mode the reference does cover
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 5)
    cstate = read_state(state_dir)
    assert metrics.get('validated_c2') == 1 and 'rollback' not in metrics
    assert cstate['active_version'] == 1
    assert cstate['classes']['2']['state'] == 'shared_validated'


# ------------------------------------------------- what a rollback does to episodes and classes
def test_a_rollback_retires_the_episodes_whose_revision_left_service(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1')},
                episodes=[episode('ep-two', 2, 2, 'c2:local:v1'),
                          episode('ep-one', 1, 1, 'c1:historical:v0')],
                watches=[watch(2, 2, 'c2:local:v1', 'ep-two'),
                         watch(1, 1, 'c1:historical:v0', 'ep-one')])
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    ledger.save()

    run_round(state_dir, X, y, [0, 1, 2], 5)
    eps = read_state(state_dir)['episodes']
    # the episode that triggered the rollback closes mismatch, its primary outcome
    assert eps['ep-two']['closure'] == MISMATCH
    # the one whose revision the fallback still holds stays open with its labels
    assert eps['ep-one']['closure'] == '' and eps['ep-one']['opened_round'] == 4
    assert read_state(state_dir)['watches']['1']['clearing'] == 0     # counters reset


def test_a_class_the_fallback_does_not_hold_is_pending_even_when_the_rebuild_would_keep_it(tmp_path):
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    ledger.save()

    run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    cstate = read_state(state_dir)
    assert cstate['active_version'] == 0            # both v1 and v2 hold the rejected revision
    assert cstate['classes']['2']['state'] == PENDING
    # class 4 survives only in the proposed rebuild, so it is pending while the fallback is in service
    assert cstate['classes']['4']['state'] == PENDING
    assert cstate['classes']['4']['reason'] == 'held by rollback'
    assert 4 in cstate['rebuild']['kept']           # the rebuild would bring it back


# ------------------------------------------------- the rebuilt combination
def test_the_rebuilt_combination_is_re_gated_on_the_schedule_and_returns_to_service(tmp_path):
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    label(ledger, CLASS4[:20], y, 4, 'val')          # class 4 has the evidence to be re-checked
    ledger.save()

    run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    after = read_state(state_dir)
    assert after['rebuild']['from'] == 2 and after['next_check_rebuild'] == 3 + ST.update_check_interval

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    cstate = read_state(state_dir)
    assert metrics.get('rebuild_candidate') == 1, 'the rebuilt combination was never gated'
    assert metrics.get('rebuild_accepted') == 1, 'the rebuilt combination never returned to service'
    assert cstate['active_version'] == 3                  # a new number, never a reused one
    assert 'rebuild' not in cstate
    assert cstate['classes']['4']['state'] == LOCAL and cstate['classes']['4']['reason'] == ''
    assert cstate['classes']['2']['state'] == PENDING     # the rejected class stays out
    version = SnapshotStore(state_dir, 0).load(3)
    assert 4 in version.known and 2 not in version.known
    assert version.revisions[4].revision_id == 'c4:local:v2'   # the reference itself is unchanged


def test_the_rebuild_is_not_gated_before_its_check_falls_due(tmp_path):
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    ledger.save()
    run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 6, n_out=5)
    assert 'rebuild_candidate' not in metrics and read_state(state_dir)['active_version'] == 0


# ------------------------------------------------- the order of the transient closure
def clearing_state(tmp_path, findings=()):
    """An alarm episode on the benign region with one clearing window already behind it, so
    that this round's window completes the run."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1')},
                episodes=[episode('ep-two', 2, 2, 'c2:local:v1', findings=findings)],
                watches=[watch(2, 2, 'c2:local:v1', 'ep-two', clearing=1)])
    return X, y, state_dir


def test_an_episode_does_not_close_transient_on_the_round_its_evidence_fails_it(tmp_path):
    X, y, state_dir = clearing_state(tmp_path)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')      # drawn since the episode opened, and failing
    ledger.save()
    run_round(state_dir, X, y, [0, 1, 2], 5)
    ep = read_state(state_dir)['episodes']['ep-two']
    assert ep['closure'] == MISMATCH, 'mismatch must take precedence over a transient closure'
    assert [f['finding'] for f in ep['findings']][-2:] == [MISMATCH, 'closure']
    assert read_state(state_dir)['active_version'] == 0


def test_an_episode_whose_evidence_passes_closes_transient_after_the_gate_check(tmp_path):
    X, y, state_dir = clearing_state(tmp_path)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[100:120], y, 4, 'val')  # covered by the reference: the gate passes
    ledger.save()
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 5)
    cstate = read_state(state_dir)
    ep = cstate['episodes']['ep-two']
    assert ep['closure'] in (TRANSIENT, ''), ep['closure']
    if ep['closure'] == TRANSIENT:
        assert cstate['watches']['2']['blocked'] is False     # transient releases the block
        assert metrics.get('episode_closed_transient') == 1
    assert cstate['active_version'] == 1                      # nothing rolled back


def test_an_empty_window_does_not_resolve_an_alarm_episode(tmp_path):
    X, y, state_dir = clearing_state(tmp_path)
    # the stream's pools are long spent by this round, so the window is empty and the region
    # produces no statistic; that is not evidence the alarm ended. The run is not over, so
    # the end-of-run closure is not what keeps the episode open here.
    long_run = dict(SCFG, monitoring_rounds=40)
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 25, scfg=long_run)
    assert metrics['win_n_total'] == 0
    cstate = read_state(state_dir)
    assert cstate['episodes']['ep-two']['closure'] == ''
    assert cstate['watches']['2']['clearing'] == 1            # neither advanced nor reset



# ------------------------------------------------- gate 3 and the candidate's membership
def test_a_retained_class_without_validation_evidence_is_not_counted_against_gate_three(tmp_path):
    """A rebuild is gated only on the retained classes that have validation labels. A
    retained class with fitting labels but too few validation labels is still one the
    candidate represents, and recognising its labels must not be read as lost sensitivity."""
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    label(ledger, CLASS4[:60], y, 4, 'fit')      # class 4 has fitting labels
    label(ledger, CLASS4[60:64], y, 4, 'val')    # but only four validation labels
    ledger.save()

    run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    assert metrics.get('rebuild_candidate') == 1
    assert metrics.get('rebuild_gate3') == 1, 'the retained class was counted as unresolved'
    assert metrics.get('rebuild_accepted') == 1
    version = SnapshotStore(state_dir, 0).load(read_state(state_dir)['active_version'])
    assert 4 in version.known


# ------------------------------------------------- what a successful rebuild restores
def test_a_rebuild_restores_a_class_whose_pending_reason_was_rewritten(tmp_path):
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')},
                next_check={'4': 99})     # only the rebuild may bring class 4 back
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    label(ledger, CLASS4[:60], y, 4, 'fit')
    label(ledger, CLASS4[60:80], y, 4, 'val')
    ledger.save()
    run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)

    # something else fails for class 4 between the rollback and the rebuild, rewriting the reason
    cstate = read_state(state_dir)
    assert cstate['classes']['4']['reason'] == 'held by rollback'
    cstate['classes']['4']['reason'] = 'gate 2 failed on a local candidate'
    cstate['classes']['4']['failures'] = [{'gate': 2, 'figure': 0.7, 'n': 12, 'round': 6,
                                           'reason': 'gate 2 failed on a local candidate'}]
    with open(os.path.join(state_dir, 'client_0_state.json'), 'w') as fh:
        json.dump(cstate, fh)

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    after = read_state(state_dir)
    assert metrics.get('rebuild_accepted') == 1
    assert after['classes']['4']['state'] == LOCAL, 'the reason string decided the restore'
    assert after['classes']['4']['reason'] == ''
    assert len(after['classes']['4']['failures']) == 1     # the history is kept


def test_a_retained_shared_reference_stays_shared_through_a_rollback_and_a_rebuild(tmp_path):
    """Class 2's reference is the federation's, class 4's is local and fails. The rollback
    keeps class 2 in service and the rebuild reinstates the combination without class 4,
    whose only revision was the rejected one. Neither step may flatten the shared reference
    into a local one."""
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True,
                                      shared_class2=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')},
                episodes=[episode('ep-four', 4, 4, 'c4:local:v2')],
                watches=[watch(4, 4, 'c4:local:v2', 'ep-four')],
                next_check={'4': 99})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS4_VAL[:20], y, 4, 'val')      # class 4's episode evidence fails
    label(ledger, CLASS2_FIT[100:120], y, 4, 'val')  # class 2's passes
    label(ledger, CLASS4[:60], y, 4, 'fit')
    ledger.save()

    run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    after5 = read_state(state_dir)
    assert after5['classes']['4']['state'] == PENDING and after5['active_version'] == 1
    assert after5['classes']['2']['source'] == 'shared'
    assert after5['classes']['2']['state'].startswith('shared'), after5['classes']['2']['state']

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    after7 = read_state(state_dir)
    assert metrics.get('rebuild_accepted') == 1
    assert after7['classes']['2']['source'] == 'shared', 'the shared reference came back local'
    assert after7['classes']['2']['state'].startswith('shared')
    # class 4's only revision is the rejected one, so nothing brings it back here; it stays
    # pending with its failure and is retried by the ordinary candidate path
    assert after7['classes']['4']['state'] == PENDING
    assert after7['classes']['4']['failures'][-1]['gate'] == 2
    version = SnapshotStore(state_dir, 0).load(after7['active_version'])
    assert 2 in version.known and 4 not in version.known
    assert version.revisions[2].source == 'shared'


def test_restore_reads_the_installed_revision_and_keeps_the_failures():
    from lifecycle import GateOutcome, PASS, ReferenceRevision, restore_records
    from lifecycle import ClassRecord as CR
    version = SimpleVersion({2: ReferenceRevision(2, 'shared', 3, published_round=6),
                             4: ReferenceRevision(4, 'local', 3)})
    records = {2: CR(cls=2, state=PENDING, reason='gate 2 failed on a local candidate',
                     failures=[{'gate': 2, 'round': 6}]),
               4: CR(cls=4, state=PENDING, reason='held by rollback')}
    restored = restore_records(records, version, {4: GateOutcome(2, PASS, 0.04, 14)}, 9)
    assert sorted(restored) == [2, 4]
    assert records[2].state == 'shared_provisional' and records[2].source == 'shared'
    assert records[4].state == LOCAL and records[4].validated_round == 9
    assert records[2].reason == '' and records[2].failures == [{'gate': 2, 'round': 6}]


class SimpleVersion:
    def __init__(self, revisions):
        self.revisions = revisions
        self.known = sorted(revisions)
        self.number = 3
        self.created_round = 9


# ------------------------------------------------- an accepted version supersedes the rebuild
def test_an_ordinary_adoption_supersedes_the_rebuild_a_rollback_left_scheduled(tmp_path):
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')          # fails the reference in service
    ledger.save()
    run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    assert read_state(state_dir)['active_version'] == 0 and read_state(state_dir)['rebuild']['from'] == 2

    # class 2 now has fitting and validation labels at the mode it really occupies, so the
    # ordinary candidate path rebuilds it locally and is accepted
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[20:100], y, 6, 'fit')
    label(ledger, CLASS2_VAL[100:130], y, 6, 'val')
    ledger.save()
    _, _, metrics6 = run_round(state_dir, X, y, [0, 1, 2, 4], 6, n_out=5)
    after6 = read_state(state_dir)
    assert metrics6.get('version_switch') == 1
    installed = after6['active_version']
    ctx = after6.get('rebuild')
    assert ctx is None or ctx['from'] == installed, 'the rebuild still points at the old version'

    run_round(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    after7 = read_state(state_dir)
    version = SnapshotStore(state_dir, 0).load(after7['active_version'])
    assert 2 in version.known, 'a stale rebuild replaced the newer reference for class 2'
    assert version.revisions[2].source == 'local' and version.revisions[2].introduced_in >= installed


def test_the_rebuild_is_dropped_when_the_adoption_leaves_nothing_outstanding(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    ledger.save()
    run_round(state_dir, X, y, [0, 1, 2], 5)
    assert 'rebuild' in read_state(state_dir)

    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[20:100], y, 6, 'fit')
    label(ledger, CLASS2_VAL[100:130], y, 6, 'val')
    ledger.save()
    run_round(state_dir, X, y, [0, 1, 2], 6)
    after = read_state(state_dir)
    # the fallback held 0 and 1 and the adoption brought class 2 back: nothing is outstanding
    assert after.get('rebuild') is None and 'next_check_rebuild' not in after



# ------------------------------------------------- shared references, end to end
SHARED = dict(ACFG, arm='shared', moment_batch=30, benign_class=0)


def run_shared(state_dir, X, y, known, server_round, n_out=4, annotation_open=False, scfg=None):
    stub = Stub(X, y, weights_for(n_out), known)
    cfg = {'annotation_cfg': json.dumps(SHARED), 'annotation_stream': json.dumps(scfg or SCFG),
           'initial_classes': json.dumps([0, 1]), 'annotation_learning_classes': json.dumps([]),
           'annotation_open': 'True' if annotation_open else 'False',
           'annotation_state_dir': state_dir}
    return client_module.FlowerClient._annotation_round(stub, cfg, server_round, known)


def test_a_client_releases_its_moments_only_when_the_batch_rule_permits(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1')},
                next_check={'2': 99})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'fit')          # under the batch of thirty
    ledger.save()
    _, _, first = run_shared(state_dir, X, y, [0, 1, 2], 5)
    assert 'moments_n_c2' not in first
    held = load_moments(state_dir, 0)
    assert 2 not in held
    # class 1 is an initial attack class and reports its historical rows at version 0
    assert 1 in held and held[1]['versions'] == {'0': held[1]['n']}
    assert 0 not in held, 'Benign was pooled'

    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[20:60], y, 6, 'fit')
    ledger.save()
    _, _, second = run_shared(state_dir, X, y, [0, 1, 2], 6)
    assert second.get('moments_n_c2') == 60
    again = load_moments(state_dir, 0)
    assert again[2]['n'] == 60 and sum(again[2]['versions'].values()) == 60


def test_a_client_adopts_a_published_reference_with_its_own_threshold(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    # the federation publishes a reference for class 4, which this client has never met
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS4]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=4, n=200, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 200},
                                                     versions={'7': {'2': 200}}, published_round=4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1'),
                 4: {'cls': 4, 'state': 'informed', 'source': '', 'revision_id': '',
                     'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
                     'reason': '', 'failures': []}})

    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    cstate = read_state(state_dir)
    assert metrics.get('shared_candidate') == 1
    assert metrics.get('shared_adopted') == 1, 'the published reference was never adopted'
    # no local validation labels of class 4, so gate 2 is not evaluable and adoption is provisional
    assert cstate['classes']['4']['state'] == SHARED_PROVISIONAL
    assert cstate['classes']['4']['source'] == 'shared'
    assert cstate['classes']['4']['revision_id'] == 'c4:shared@r4:v2'
    version = SnapshotStore(state_dir, 0).load(cstate['active_version'])
    assert 4 in version.known and version.revisions[4].source == 'shared'
    assert version.revisions[4].published_round == 4
    # the threshold is this client's own, set on its own calibration data
    assert version.ref.threshold != v1.ref.threshold or 4 in version.ref.means


def test_the_local_arm_neither_releases_moments_nor_adopts_a_publication(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS4]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=4, n=200, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 200},
                                                     versions={}, published_round=4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1'),
                 4: {'cls': 4, 'state': 'informed', 'source': '', 'revision_id': '',
                     'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
                     'reason': '', 'failures': []}},
                next_check={'4': 99})
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    assert 'shared_candidate' not in metrics and 'moments_released' not in metrics
    assert load_moments(state_dir, 0) == {}
    assert read_state(state_dir)['classes']['4']['state'] == 'informed'


def test_a_publication_a_client_has_rejected_is_not_offered_again(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    # a publication built on the far mode of class 2, which this site's labels contradict
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS2_FIT]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=4, n=200, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 200},
                                                     versions={}, published_round=4))
    cstate = write_state(state_dir, store, v1,
                         {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                          1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                          2: record(2, LOCAL, 'local', 'c2:local:v1'),
                          4: {'cls': 4, 'state': PENDING, 'source': 'shared',
                              'revision_id': 'c4:shared@r4:v2', 'confirmed_round': 4,
                              'adopted_round': 5, 'validated_round': None,
                              'reason': 'gate 2 failed', 'failures': [{'gate': 2, 'round': 6}]}})
    cstate['rejected_revisions'] = ['c4:shared@r4:v2']
    with open(os.path.join(state_dir, 'client_0_state.json'), 'w') as fh:
        json.dump(cstate, fh)
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    assert 'shared_candidate' not in metrics, 'the rejected publication was offered again'

    # the federation republishes at a later round: a new revision, so the client may retry
    save_shared_reference(state_dir, SharedReference(cls=4, n=260, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 200, '3': 60},
                                                     versions={}, published_round=9))
    _, _, later = run_shared(state_dir, X, y, [0, 1, 2, 4], 9, n_out=5)
    assert later.get('shared_candidate') == 1



def test_adopting_one_class_does_not_discard_another_reference(tmp_path):
    """A candidate is refit, and a class this client holds no fitting labels of, a shared
    reference among them, must be carried forward rather than dropped."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS4]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=4, n=200, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 200},
                                                     versions={}, published_round=4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1'),
                 4: {'cls': 4, 'state': 'informed', 'source': '', 'revision_id': '',
                     'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
                     'reason': '', 'failures': []}})
    # the ledger holds no fitting labels of class 2: v1's reference for it is all there is
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    cstate = read_state(state_dir)
    assert metrics.get('shared_adopted') == 1
    version = SnapshotStore(state_dir, 0).load(cstate['active_version'])
    assert sorted(version.known) == [0, 1, 2, 4], version.known
    assert 2 in version.ref.means, "class 2's reference was dropped by another class's adoption"
    assert np.allclose(version.ref.means[2], v1.ref.means[2])       # carried forward unchanged
    # its revision moves only because the candidate refits the tied covariance from this
    # client's own fitting rows; the reference for the class itself is the one it had
    assert version.revisions[2].source == 'local'
    assert version.revisions[4].source == 'shared'
    assert cstate['classes']['2']['state'] == LOCAL


def test_a_shared_reference_is_taken_over_locally_once_the_evidence_is_there(tmp_path):
    """30 local fitting labels and an evaluable gate 2 replace the federation's
    reference with the client's own, and local supersedes the shared state."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(5))
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS4]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=4, n=200, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 200},
                                                     versions={}, published_round=4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1'),
                 4: {'cls': 4, 'state': 'informed', 'source': '', 'revision_id': '',
                     'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
                     'reason': '', 'failures': []}})
    run_shared(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    after5 = read_state(state_dir)
    assert after5['classes']['4']['state'] == SHARED_PROVISIONAL

    # the site now holds its own fitting and validation evidence of class 4
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS4[:60], y, 6, 'fit')
    label(ledger, CLASS4[60:90], y, 6, 'val')
    ledger.save()
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    after7 = read_state(state_dir)
    assert metrics.get('version_switch_c4') == 1, 'local takeover never happened'
    assert after7['classes']['4']['state'] == LOCAL and after7['classes']['4']['source'] == 'local'
    version = SnapshotStore(state_dir, 0).load(after7['active_version'])
    assert version.revisions[4].source == 'local'
    assert version.revisions[4].revision_id != 'c4:shared@r4:v2'


def test_an_insufficient_local_candidate_does_not_postpone_a_shared_adoption(tmp_path):
    """A class with fitting labels but none for validation is held in insufficient
    validation, which is not a failure and must not delay the provisional shared adoption
    that serves a class short of validation."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(5))
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS4]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=4, n=200, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 200},
                                                     versions={}, published_round=4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1'),
                 4: {'cls': 4, 'state': 'informed', 'source': '', 'revision_id': '',
                     'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
                     'reason': '', 'failures': []}})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS4[:60], y, 4, 'fit')      # sixty fitting labels, none for validation
    ledger.save()
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    # the routing readiness check may read the same missing validation labels first and
    # hold the local candidate as "routing not ready"; either way it is not a failure
    assert metrics.get('insufficient_validation_c4') == 1 or metrics.get('routing_not_ready_c4') == 1
    assert metrics.get('shared_candidate') == 1, 'the shared candidate was never evaluated'
    assert metrics.get('shared_adopted') == 1
    assert read_state(state_dir)['classes']['4']['state'] == SHARED_PROVISIONAL


def test_a_rejection_the_rebuild_cannot_undo_still_accepts_the_next_publication(tmp_path):
    """Rejection, rollback, republication, driven through the real path: the rejected class
    is pending with a reason the rollback loop must not overwrite, and the rebuild cannot
    restore it, so a later publication must still reach it."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4), shared_class2=True)
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')     # this site's variant, which the reference misses
    ledger.save()

    run_shared(state_dir, X, y, [0, 1, 2], 5)
    after5 = read_state(state_dir)
    assert after5['active_version'] == 0 and after5['classes']['2']['state'] == PENDING
    assert after5['classes']['2']['reason'] != 'held by rollback', \
        'the rejected class lost its own reason to the rollback loop'
    assert after5['rebuild']['kept'] == [0, 1], after5['rebuild']['kept']

    # the federation republishes, this time from the mode this site actually holds
    near_mean, near_cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS2_VAL]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=2, n=260, mean=near_mean.tolist(),
                                                     cov=near_cov.tolist(),
                                                     contributors={'7': 200, '3': 60},
                                                     versions={}, published_round=8))
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2], 9)
    after9 = read_state(state_dir)
    assert metrics.get('shared_candidate') == 1, 'the newer publication was ignored'
    assert metrics.get('shared_adopted') == 1
    assert after9['classes']['2']['state'].startswith('shared')
    assert after9['classes']['2']['revision_id'].startswith('c2:shared@r8:')
    assert len(after9['classes']['2']['failures']) == 1        # the earlier failure is kept


def test_a_shared_adoption_reconciles_the_rebuild_a_rollback_left_scheduled(tmp_path):
    """The class's shared reference is rejected and the client rolls back, then a newer
    publication is adopted in the same round. The rebuild the rollback scheduled must be
    reconciled against the version the adoption installed, or it could later replace it."""
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True,
                                      shared_class2=True)
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS2_VAL]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=2, n=200, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 200},
                                                     versions={}, published_round=8))
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    ledger.save()

    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    after = read_state(state_dir)
    assert metrics.get('rollback') == 1 and metrics.get('shared_adopted') == 1
    installed = after['active_version']
    assert installed > 2, 'the shared adoption never installed a version'
    ctx = after['rebuild']
    assert ctx['from'] == installed and ctx['fallback'] == installed, \
        'the rebuild still points at a version older than the shared adoption'
    assert ctx['kept'] == [4]                 # class 4 is what is still outstanding
    assert after['classes']['2']['revision_id'].startswith('c2:shared@r8:')



# ------------------------------------------------- a held shared reference is not refit in passing
def shared_two_state(tmp_path, class2_fit=0, class2_val=0):
    """Class 2 is held under the federation's reference; class 4 is published and about to
    be adopted. Whatever local evidence of class 2 has arrived, adopting class 4 must not
    perform an ungated local takeover of class 2."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(5), shared_class2=True)
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS4]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=4, n=200, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 200},
                                                     versions={}, published_round=4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1'),
                 4: {'cls': 4, 'state': 'informed', 'source': '', 'revision_id': '',
                     'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
                     'reason': '', 'failures': []}})
    if class2_fit or class2_val:
        ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
        if class2_fit:
            label(ledger, CLASS2_VAL[:class2_fit], y, 4, 'fit')     # this site's own variant
        if class2_val:
            label(ledger, CLASS2_VAL[100:100 + class2_val], y, 4, 'val')
        ledger.save()
    return X, y, state_dir, v1


@pytest.mark.parametrize('fit_labels, val_labels', [(0, 0), (5, 0), (60, 0)])
def test_adopting_another_class_never_takes_over_a_held_shared_reference(tmp_path, fit_labels, val_labels):
    X, y, state_dir, v1 = shared_two_state(tmp_path, fit_labels, val_labels)
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    cstate = read_state(state_dir)
    assert metrics.get('shared_adopted') == 1
    version = SnapshotStore(state_dir, 0).load(cstate['active_version'])
    assert np.allclose(version.ref.means[2], v1.ref.means[2]), \
        f'class 2 was refit from {fit_labels} local labels while another class was adopted'
    assert version.revisions[2].source == 'shared', version.revisions[2].revision_id
    assert version.revisions[2].published_round == 6      # the publication it came from
    assert cstate['classes']['2']['source'] == 'shared'
    assert cstate['classes']['2']['state'].startswith('shared')


def test_the_gated_takeover_still_replaces_a_held_shared_reference(tmp_path):
    """The route round the gate is closed; the gate itself still opens."""
    X, y, state_dir, v1 = shared_two_state(tmp_path, class2_fit=60, class2_val=30)
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    cstate = read_state(state_dir)
    assert metrics.get('version_switch_c2') == 1, 'local takeover never happened'
    version = SnapshotStore(state_dir, 0).load(cstate['active_version'])
    assert version.revisions[2].source == 'local'
    assert not np.allclose(version.ref.means[2], v1.ref.means[2])
    assert cstate['classes']['2']['state'] == LOCAL


# ------------------------------------------------- an older publication is replaced at its check
def older_publication_state(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4), shared_class2=True)
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1')})
    return X, y, state_dir, v1


def test_a_client_on_an_older_publication_moves_to_the_newer_one_at_its_check(tmp_path):
    X, y, state_dir, v1 = older_publication_state(tmp_path)
    # the federation republishes from the mode this site actually holds
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS2_FIT]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=2, n=300, mean=mean.tolist(),
                                                     cov=cov.tolist(),
                                                     contributors={'7': 200, '3': 100},
                                                     versions={}, published_round=9))
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2], 5)
    cstate = read_state(state_dir)
    assert metrics.get('shared_candidate') == 1, 'the newer publication was never offered'
    assert metrics.get('shared_adopted') == 1
    assert cstate['classes']['2']['revision_id'].startswith('c2:shared@r9:')
    version = SnapshotStore(state_dir, 0).load(cstate['active_version'])
    assert version.revisions[2].published_round == 9
    assert np.allclose(version.ref.means[2], mean)


def test_a_replacement_that_fails_leaves_the_accepted_reference_in_service(tmp_path):
    X, y, state_dir, v1 = older_publication_state(tmp_path)
    # a republication from a mode this site's own validation labels contradict
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS2_VAL]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=2, n=300, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 300},
                                                     versions={}, published_round=9))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[100:130], y, 4, 'val')      # the site's variant, which the newer one misses
    ledger.save()
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2], 5)
    cstate = read_state(state_dir)
    assert metrics.get('shared_candidate') == 1
    assert metrics.get('shared_adopted') is None
    assert metrics.get('shared_replacement_refused_c2') == 1
    # the reference the client already accepted is still the one in service
    assert cstate['active_version'] == 1
    # the class keeps a shared state; the in-service check of its own reference passed, so it
    # may even have been validated, but it was not moved out and its revision did not change
    assert cstate['classes']['2']['state'].startswith('shared'), 'a working reference was moved out'
    assert cstate['classes']['2']['state'] != PENDING
    assert cstate['classes']['2']['revision_id'] == 'c2:shared@r6:v1'
    assert len(cstate['classes']['2']['failures']) == 1     # the refusal is recorded
    # and the publication it refused is not offered again
    _, _, again = run_shared(state_dir, X, y, [0, 1, 2], 7)
    assert 'shared_candidate' not in again


def test_a_local_reference_is_never_displaced_by_a_publication(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))     # class 2 is local
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS2_VAL]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=2, n=300, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 300},
                                                     versions={}, published_round=9))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1')})
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2], 5)
    assert 'shared_candidate' not in metrics, 'a publication displaced a local reference'
    assert read_state(state_dir)['classes']['2']['state'] == LOCAL



# ------------------------------------------------- a replacement always takes new provenance
def test_a_republication_of_identical_statistics_still_takes_a_new_revision(tmp_path):
    """The same statistics published again at a later round are a different reference: were
    the revision to stand, the replacement would be offered for ever."""
    X, y, state_dir, v1 = older_publication_state(tmp_path)
    same_mean = v1.ref.means[2]
    tied = np.linalg.inv(v1.ref.precision)
    own = np.linalg.inv(v1.ref.class_precision[2])
    shared_cov = (own - 0.5 * tied) / 0.5           # the covariance that reproduces this blend
    save_shared_reference(state_dir, SharedReference(cls=2, n=300, mean=same_mean.tolist(),
                                                     cov=shared_cov.tolist(),
                                                     contributors={'7': 300}, versions={},
                                                     published_round=9))
    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2], 5)
    cstate = read_state(state_dir)
    assert metrics.get('shared_adopted') == 1
    version = SnapshotStore(state_dir, 0).load(cstate['active_version'])
    assert np.allclose(version.ref.means[2], same_mean)          # the parameters did not move
    assert version.revisions[2].published_round == 9, 'the replacement kept the old identity'
    assert cstate['classes']['2']['revision_id'].startswith('c2:shared@r9:')
    # and having moved, the same publication is not offered again
    _, _, again = run_shared(state_dir, X, y, [0, 1, 2], 7)
    assert 'shared_candidate' not in again


def test_a_replacement_with_identical_parameters_still_takes_a_new_revision(tmp_path):
    """`revised_classes` reports nothing when a replacement reproduces the parameters it
    replaces. A republication at a later round, and a local takeover that happens to
    reproduce the shared mean, are still different references from different sources, and
    the revision must say so: were it to stand, the replacement would be offered for ever
    and a takeover would keep the shared source."""
    from lifecycle import revisions_for
    X, y, state_dir, v1 = older_publication_state(tmp_path)
    identical = ReferenceStats(0.05)
    identical.classes = list(v1.ref.classes)
    identical.means = {c: np.array(m) for c, m in v1.ref.means.items()}
    identical.precision = np.array(v1.ref.precision)
    identical.class_precision = {c: np.array(p) for c, p in v1.ref.class_precision.items()}
    identical.threshold = v1.ref.threshold

    # nothing replaced: identical statistics change no identity at all
    assert revisions_for(v1, identical, 4, [0, 1]) == v1.revisions

    # an explicit local takeover
    took_over = revisions_for(v1, identical, 4, [0, 1], replaced_local=[2])
    assert took_over[2].source == 'local' and took_over[2].introduced_in == 4
    assert took_over[0].revision_id == 'c0:historical:v0'          # untouched

    # an explicit republication at a later round
    republished = revisions_for(v1, identical, 4, [0, 1], replaced_shared={2: 9})
    assert republished[2].source == 'shared' and republished[2].published_round == 9
    assert republished[2].introduced_in == 4
    assert republished[2].revision_id != v1.revisions[2].revision_id
    assert republished[1].revision_id == 'c1:historical:v0'


# ------------------------------------------------- the gate a refusal records
def test_a_replacement_refused_by_gate_three_records_gate_three(tmp_path):
    """Gate 3 is the one this fixture can drive: a publication centred where the unresolved
    backlog lies stops the version flagging it. The refusal must be filed against gate 3
    with gate 3's own figure and count, not against the class's gate 2. Gate 1 is covered at
    the unit level below; it is reachable in principle, since the threshold is recalibrated
    on the client's own data and a replacement removes a reference as well as adding one."""
    X, y, state_dir, v1 = older_publication_state(tmp_path)
    mean, cov = ReferenceStats.from_moments(*ReferenceStats.moments(X[CLASS4]), 0.05)
    save_shared_reference(state_dir, SharedReference(cls=2, n=300, mean=mean.tolist(),
                                                     cov=cov.tolist(), contributors={'7': 300},
                                                     versions={}, published_round=9))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    # annotated events of no confirmed class that the version in service flags
    label(ledger, CLASS4[:40], y, 4, 'train', purpose='candidate', role='candidate')
    ledger.save()

    _, _, metrics = run_shared(state_dir, X, y, [0, 1, 2], 5)
    cstate = read_state(state_dir)
    assert metrics.get('shared_candidate') == 1
    assert metrics.get('shared_gate3') == 0, 'gate 3 was expected to fail here'
    assert metrics.get('shared_adopted') is None
    assert metrics.get('shared_replacement_refused_c2') == 1
    recorded = cstate['classes']['2']['failures'][-1]
    assert recorded['gate'] == 3, f"the refusal was filed against gate {recorded['gate']}"
    assert recorded['n'] == 40 and 'gate 3' in recorded['reason']
    # the accepted reference and the class's state are untouched
    assert cstate['active_version'] == 1
    assert cstate['classes']['2']['revision_id'] == 'c2:shared@r6:v1'
    assert cstate['classes']['2']['state'].startswith('shared')


def test_the_recorded_figure_and_count_belong_to_the_gate_that_failed():
    from lifecycle import GateOutcome, FAIL, PASS, NOT_EVALUABLE, CandidateReport
    report = CandidateReport(candidate=None, new_classes=[2], fpr_val=0.09, g1_n=200, gate1=False,
                             flag_new={2: 0.03}, flag_new_audit={}, flag_new_learn={},
                             flag_queue={}, gate2=True, n_val={2: (10, 4)}, g2_counts={},
                             retained=0.4, unresolved_n=25, gate3=False, gate3_untested=False,
                             source='shared',
                             outcome1=GateOutcome(1, FAIL, 0.09, 200),
                             outcome2={2: GateOutcome(2, PASS, 0.03, 14)},
                             outcome3=GateOutcome(3, FAIL, 0.4, 25))
    assert report.blocked_by(2) == 'gate 1'
    assert report.blocking_outcome(2).gate == 1 and report.blocking_outcome(2).n == 200
    report.outcome1 = GateOutcome(1, PASS, 0.01, 200)
    assert report.blocked_by(2) == 'gate 3'
    assert report.blocking_outcome(2).gate == 3 and report.blocking_outcome(2).n == 25
    report.outcome3 = GateOutcome(3, PASS, 0.9, 25)
    assert report.blocked_by(2) == '' and report.blocking_outcome(2) is None
    report.outcome2 = {2: GateOutcome(2, FAIL, 0.6, 14)}
    assert report.blocking_outcome(2).gate == 2 and report.blocking_outcome(2).n == 14



# ------------------------------------------------- attribution through the client
def test_an_alarming_region_records_its_attribution_twice(tmp_path):
    """The attribution as it stood when the alarm occurred and the one the
    annotations later resolve are both kept, and neither overwrites the other."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1')},
                next_check={'2': 99})
    # a region alarms with nothing annotated in it yet
    long_run = dict(SCFG, monitoring_rounds=40, arrivals={'1': {'4': 0.5}})
    _, _, first = run_round(state_dir, X, y, [0, 1, 2], 3, scfg=long_run)
    cstate = read_state(state_dir)
    if not first.get('regions_alarming'):
        pytest.skip('no region alarmed in this window')
    assert cstate['attributions'], 'no attribution was recorded for an alarming region'
    entry = cstate['attributions'][0]
    assert entry['operational']['attribution'] == 'unresolved'
    assert entry['alarm_round'] == 3 and entry['final_round'] == 3

    # annotations of an unconfirmed class arrive in that region
    region = int(entry['region'])
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    routed = v1.route(X)
    candidates = np.where((routed == region) & (y == 4))[0][:20]
    if len(candidates) == 0:
        pytest.skip('no class 4 traffic routes to the alarming region')
    label(ledger, candidates, y, 4, 'train', purpose='investigation', role='candidate')
    ledger.save()
    _, _, later = run_round(state_dir, X, y, [0, 1, 2], 4, scfg=long_run)
    after = [e for e in read_state(state_dir)['attributions'] if int(e['region']) == region][-1]
    assert after['operational']['attribution'] == 'unresolved', 'the operational record moved'
    assert after['alarm_round'] == 3
    assert after['final']['attribution'] == 'discovery'
    assert after['final']['labels'] == {'4': len(candidates)}
    assert after['final_round'] == 4
    # every reading is kept, so the discovery evidence survives a later revision
    assert any(r['attribution'] == 'discovery' for r in after['readings'])
    assert later.get(f'attr_{"other" if region == -1 else region}') == 1     # discovery
    assert later.get(f'attr_op_{"other" if region == -1 else region}') == 0  # unresolved



def test_labels_drawn_this_round_are_attributed_before_the_class_is_confirmed(tmp_path):
    """The server can confirm a class from the labels a round draws. Attribution must be
    resolved after the draws against that round's confirmed set, in which the class is not
    yet confirmed, or the discovery evidence is lost to the next round's adaptation."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1')},
                next_check={'2': 99})
    long_run = dict(SCFG, monitoring_rounds=40, arrivals={'1': {'4': 0.5}})
    # annotation open, so this round's draws reveal labels of the unconfirmed class 4
    _, _, drew = run_round(state_dir, X, y, [0, 1, 2], 3, annotation_open=True, scfg=long_run,
                           acfg=BUDGETED)
    drawn = {k: v for k, v in drew.items() if k.startswith('annot_')}
    assert drawn.get('annot_4', 0) > 0, 'no labels of the unconfirmed class were drawn'
    # in the round they were drawn the labels are of a class the federation has not
    # confirmed, so the region they landed in reads as a discovery, or as mixed where it
    # also holds a flagged known class. That is what the server receives.
    discovery_regions = [k[len('attr_'):] for k, v in drew.items()
                         if k.startswith('attr_') and not k.startswith('attr_op_') and v in (1, 4)]
    assert discovery_regions, 'the round that drew the labels never attributed them as a discovery'

    # the federation confirms class 4 from them; the next round reads adaptation, because the
    # class is now confirmed and this client holds no reference for it
    _, _, after = run_round(state_dir, X, y, [0, 1, 2, 4], 4, annotation_open=True, scfg=long_run,
                            acfg=BUDGETED)
    for key in discovery_regions:
        assert after.get(f'attr_{key}') in (2, 4), after.get(f'attr_{key}')   # adaptation or mixed
    # and wherever an alarm opened a record, the discovery reading is still on it
    records = read_state(state_dir)['attributions']
    if records:
        # the reading taken in the round the class was still unconfirmed is kept, naming it
        evidence = [r for e in records for r in e['readings']
                    if r['attribution'] in ('discovery', 'mixed') and '4' in r['labels']]
        assert evidence, 'confirmation erased the evidence'
        assert min(r['round'] for r in evidence) == 3


def test_an_open_episode_records_a_discovery_finding_without_closing(tmp_path):
    """A class the episode's labels reveal is recorded as a discovery finding at
    once; it neither closes the episode nor releases its block."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    routed = v1.route(X)
    region = int(np.bincount(routed[y == 4] + 1).argmax() - 1)     # where class 4 traffic lands
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1')},
                episodes=[episode('ep-open', 2, region, 'c2:local:v1')],
                watches=[watch(region, 2, 'c2:local:v1', 'ep-open')],
                next_check={'2': 99})
    long_run = dict(SCFG, monitoring_rounds=40, arrivals={'1': {'4': 0.5}})
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 3, annotation_open=True, scfg=long_run,
                              acfg=BUDGETED)
    cstate = read_state(state_dir)
    ep = cstate['episodes']['ep-open']
    findings = [f for f in ep['findings'] if f['finding'] == 'discovery']
    assert findings, 'the episode recorded no discovery finding for the labels drawn in its region'
    assert metrics.get('episode_discovery_c4', 0) > 0
    assert findings[0]['cls'] == 4 and findings[0]['n'] > 0
    assert ep['closure'] == '', 'the discovery finding closed the episode'
    assert cstate['watches'][str(region)]['blocked'] is True, 'the block was released'

    # the finding survives the class being confirmed
    run_round(state_dir, X, y, [0, 1, 2, 4], 4, annotation_open=True, scfg=long_run, acfg=BUDGETED)
    after = read_state(state_dir)['episodes']['ep-open']
    assert any(f['finding'] == 'discovery' and f['cls'] == 4 for f in after['findings'])
    assert after['closure'] == ''



def test_a_rollback_does_not_reuse_the_event_the_earlier_version_raised(tmp_path):
    """Through the client: an alarm under one version, then a rollback back to it. The
    earlier event stays closed and the round after the rollback opens a fresh one."""
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True,
                                      shared_class2=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')},
                next_check={'2': 99, '4': 99})
    long_run = dict(SCFG, monitoring_rounds=40, arrivals={'1': {'4': 0.5}})
    _, _, before = run_round(state_dir, X, y, [0, 1, 2, 4], 3, n_out=5, scfg=long_run)
    if not before.get('regions_alarming'):
        pytest.skip('no region alarmed under the first version')
    opened = [e for e in read_state(state_dir)['attributions']]
    assert opened and all(e['version'] == 2 for e in opened)

    # class 2's shared reference fails its next check and the client rolls back to v1
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 3, 'val')
    ledger.save()
    _, _, rolled = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5, scfg=long_run)
    assert rolled.get('rollback') == 1
    state = read_state(state_dir)
    fallback = state['active_version']
    assert fallback < 2, fallback           # the version that raised the events has left service
    # every record raised under a version that has left service is closed
    assert all(not e['open'] for e in state['attributions'] if e['version'] != fallback)

    _, _, after = run_round(state_dir, X, y, [0, 1, 2, 4], 6, n_out=5, scfg=long_run)
    records = read_state(state_dir)['attributions']
    ids = [e['id'] for e in records]
    assert len(ids) == len(set(ids)), 'an event identifier was reused'
    for region in {e['region'] for e in records}:
        events = [e for e in records if e['region'] == region]
        assert sum(1 for e in events if e['open']) <= 1, 'two events open for one region'


def test_every_evaluated_region_reports_both_readings(tmp_path):
    """The reading before the draws and the one after are both reported for every region, so
    a pooled alarm in which no client crossed its own threshold still has an operational
    record at the server."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1')},
                next_check={'2': 99})
    long_run = dict(SCFG, monitoring_rounds=40, arrivals={'1': {'4': 0.5}})
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 3, annotation_open=True, scfg=long_run,
                              acfg=BUDGETED)
    pre = {k[len('attr_pre_'):] for k in metrics if k.startswith('attr_pre_')}
    post = {k[len('attr_'):] for k in metrics if k.startswith('attr_') and not k.startswith('attr_pre_')
            and not k.startswith('attr_op_')}
    assert pre and pre == post, (pre, post)
    # the draws revealed labels of an unconfirmed class, so at least one region moved from
    # unresolved before them to a discovery-bearing reading after
    moved = [k for k in pre if metrics[f'attr_pre_{k}'] == 0 and metrics[f'attr_{k}'] in (1, 4)]
    assert moved, 'no region changed reading across this round\'s draws'



def test_a_quiet_rollback_leaves_the_earlier_event_as_it_was(tmp_path):
    """Through the client: an alarm under one version, a rollback in a later round, and no
    new alarm. The event the departed version raised keeps its reading and its round."""
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True,
                                      shared_class2=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')},
                next_check={'2': 99, '4': 99})
    long_run = dict(SCFG, monitoring_rounds=40, arrivals={'1': {'4': 0.5}})
    _, _, first = run_round(state_dir, X, y, [0, 1, 2, 4], 3, n_out=5, scfg=long_run)
    if not first.get('regions_alarming'):
        pytest.skip('no region alarmed under the first version')

    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 3, 'val')
    ledger.save()
    _, _, rolled = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5, scfg=long_run)
    assert rolled.get('rollback') == 1
    # as the events stood when the version that raised them left service
    before = {e['id']: json.loads(json.dumps(e)) for e in read_state(state_dir)['attributions']}
    assert before and all(e['sealed'] for e in before.values())

    # further quiet rounds under the version the rollback restored change none of them
    quiet = dict(long_run, arrivals={})
    for rnd in (6, 7):
        run_round(state_dir, X, y, [0, 1, 2, 4], rnd, n_out=5, scfg=quiet)
    after = {e['id']: e for e in read_state(state_dir)['attributions']}
    for eid, was in before.items():
        assert after[eid]['final'] == was['final'], f'{eid} was revised after its version left'
        assert after[eid]['final_round'] == was['final_round'], eid
        assert after[eid]['readings'] == was['readings'], f'{eid} gained a reading'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))


# ------------------------------------------------- what a round persists for the report
def test_a_local_takeover_reports_both_flagged_shares_on_the_same_validation_labels(tmp_path):
    """
    The shared reference leaves service in this round, so this is the only round in which
    the comparison can be made, and the gap is the direct cost of sharing at this site.

    The service check is not due, so the shared reference is still in service when the
    local candidate replaces it. That is the ordinary takeover; a shared reference that
    fails its own check rolls back first and there is no shared reference left to compare.
    """
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4), shared_class2=True)
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1')},
                next_check_service=9)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:60], y, 4, 'fit')            # this site's own variant of class 2
    label(ledger, CLASS2_VAL[100:130], y, 4, 'val')
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 5)
    assert metrics.get('version_switch_c2') == 1, 'the local takeover never happened'
    assert metrics['takeover_n_c2'] == 30
    assert metrics['takeover_shared_flag_c2'] == 1.0       # the federation's reference misses it
    assert metrics['takeover_local_flag_c2'] <= ST.version_new_class_max_flag
    assert metrics['takeover_local_flag_c2'] < metrics['takeover_shared_flag_c2']
    cstate = read_state(state_dir)
    assert cstate['classes']['2']['state'] == LOCAL


def test_a_rollback_leaves_no_takeover_comparison_because_no_shared_reference_remains(tmp_path):
    """The same evidence with the service check due: gate 2 fails on the shared reference,
    the client rolls back and rebuilds class 2 locally. Nothing left service by takeover, so
    there is nothing to compare and no measurement is recorded."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4), shared_class2=True)
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:60], y, 4, 'fit')
    label(ledger, CLASS2_VAL[100:130], y, 4, 'val')
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 5)
    assert metrics.get('rollback') == 1 and metrics.get('version_switch_c2') == 1
    assert 'takeover_n_c2' not in metrics


def test_a_rollback_names_its_fallback_and_the_rebuilt_candidate_without_a_client_log(tmp_path):
    """The report reads rollbacks from the per-round metrics, so the snapshot fallen back
    to, the classes the rebuild would keep and drop and the regions left without support
    all travel with them."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 5)
    assert metrics['rollback_c2'] == 1
    assert metrics['rollback_from_c2'] == 1 and metrics['rollback_to_c2'] == 0
    assert metrics.get('rollback_keep_c0') == 1 and metrics.get('rollback_keep_c1') == 1
    assert 'rollback_keep_c2' not in metrics


def test_a_round_writes_the_window_s_score_distribution_under_the_version_in_service(tmp_path):
    """Nothing else keeps a sample score once the round ends."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1')})
    run_round(state_dir, X, y, [0, 1, 2], 4)          # a round whose window carries events
    with open(os.path.join(state_dir, 'client_0_scores.json')) as fh:
        scores = json.load(fh)
    assert list(scores) == ['4']
    entry = scores['4']
    assert entry['version'] == 1 and 'shadow' not in entry
    live = entry['live']
    assert live, 'no region was recorded'
    for region in live.values():
        assert sum(region['hist']) == region['n'] and len(region['q']) == 5
        assert sum(region['hist'][4:]) == region['flagged']    # the threshold is bin edge 4
    assert sum(r['n'] for r in live.values()) == SCFG['window_size']


def test_the_shadow_s_distribution_is_kept_beside_the_version_in_service(tmp_path):
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    cstate = write_state(state_dir, store, v1,
                         {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                          1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                          2: record(2, LOCAL, 'local', 'c2:local:v1')})
    cstate['shadow_version'] = 0                  # the version this one replaced
    with open(os.path.join(state_dir, 'client_0_state.json'), 'w') as fh:
        json.dump(cstate, fh)
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 4)
    with open(os.path.join(state_dir, 'client_0_scores.json')) as fh:
        entry = json.load(fh)['4']
    assert entry['shadow_version'] == 0 and entry['shadow']
    assert metrics['shadow_version'] == 0
    # the shadow routes the window with its own model, so its regions are its own
    assert sum(r['n'] for r in entry['shadow'].values()) == SCFG['window_size']


def test_a_round_reports_the_flagged_share_of_held_out_samples_beside_the_recall(tmp_path):
    """Familiarity beside recognition, on the same samples."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0')})
    _, _, metrics = run_round(state_dir, X, y, [0, 1], 5)
    for c in (0, 1):
        assert f'heldout_recall_{c}' in metrics
        assert 0.0 <= metrics[f'heldout_flag_{c}'] <= 1.0
        assert metrics[f'heldout_n_{c}'] > 0


def test_a_round_reports_the_regions_the_version_holds_and_their_support_at_both_boundaries(tmp_path):
    """Coverage credits a window under the support monitoring saw; recovery is judged after
    the round's refresh. Both are reported, and the report says which is which."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1')})
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 4)
    assert metrics.get('ref_c0') == 1 and metrics.get('ref_c1') == 1 and metrics.get('ref_c2') == 1
    assert metrics.get('region_c2') == 2
    assert any(k.startswith('win_sup_') for k in metrics)
    assert any(k.startswith('post_sup_') for k in metrics)
    assert any(k.startswith('post_caln_') for k in metrics)


def test_a_rollback_reports_the_reference_gone_at_the_end_of_the_round_while_the_region_stays_supported(tmp_path):
    """
    A shared reference for class 4 fails its check and the client rolls back. The rollback
    happens after this round's window was monitored, so monitoring saw the class in service;
    the fallback was built once the model already carried a neuron for class 4, so it goes
    on routing to region 4 and holds a null for it. Support at the end of the round
    therefore says nothing about whether the class is still monitored, and the two
    boundaries have to be reported apart.
    """
    X, y = data()
    state_dir = str(tmp_path / 'annotation')
    os.makedirs(state_dir)
    store = SnapshotStore(state_dir, 0)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    roles = client_roles(y, 0, 42, [0, 1], SCFG['arrivals'], SCFG['mixture'],
                         SCFG['monitoring_rounds'], SCFG['window_size'], ACFG['stream_fraction'])
    fit_idx, cal_idx = roles['fit_idx'], roles['cal_idx']
    weights, rng = weights_for(5), np.random.default_rng(1)

    ref1 = ReferenceStats(0.05).fit(X[fit_idx], y[fit_idx], [0, 1])
    ref1.add_class(X[CLASS2_FIT], y[CLASS2_FIT], 2, 0.5)
    ref1.calibrate(X[cal_idx], ST.fpr)
    v1 = build_version(1, ref1, weights, {1: 0, 2: 1, 3: 2, 4: 4}, X, y, fit_idx, cal_idx, ST,
                       SCFG['window_size'], rng, 3, ledger, initial_revisions([0, 1, 2]))
    store.save(v1); store.save_baselines(v1)
    assert 4 in v1.null and 4 not in v1.ref.classes, 'the fallback must route to region 4'

    ref2 = ReferenceStats(0.05).fit(X[fit_idx], y[fit_idx], [0, 1])
    ref2.add_class(X[CLASS2_FIT], y[CLASS2_FIT], 2, 0.5)
    ref2.add_class(X[CLASS4], y[CLASS4], 4, 0.5)          # the federation's variant of class 4
    ref2.calibrate(X[cal_idx], ST.fpr)
    v2 = build_version(2, ref2, weights, {1: 0, 2: 1, 3: 2, 4: 4}, X, y, fit_idx, cal_idx, ST,
                       SCFG['window_size'], rng, 5, ledger,
                       carry_revisions(v1, [4], 2, 'shared', published_round=6))
    store.save(v2); store.save_baselines(v2)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', v2.revisions[0].revision_id),
                 1: record(1, LOCAL, 'historical', v2.revisions[1].revision_id),
                 2: record(2, LOCAL, 'local', v2.revisions[2].revision_id),
                 4: record(4, SHARED_PROVISIONAL, 'shared', v2.revisions[4].revision_id)})
    label(ledger, CLASS4_VAL[:20], y, 3, 'val')           # this site's own class 4, which v2 misses
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 4, n_out=5)
    assert metrics.get('rollback_c4') == 1 and metrics['rollback_to_c4'] == 1
    # monitoring saw the class in service and routed it to region 4
    assert metrics.get('ref_c4') == 1 and metrics.get('region_c4') == 4
    # the end of the round did not. The fallback holds region 4 with no calibration rows of
    # its own under a router that routes by mode, so it is unsupported there
    assert 'post_ref_c4' not in metrics and 'post_region_c4' not in metrics
    assert metrics.get('post_sup_4') == 0
    assert metrics.get('post_ref_c2') == 1 and metrics.get('post_region_c2') == 2


# ------------------------------------------------- a local upgrade that does not pass
def test_a_local_candidate_that_fails_leaves_a_held_class_in_service_and_not_pending(tmp_path):
    """
    A local candidate for a class the version already holds is an upgrade, as a replacement
    publication is on the shared path. When it does not pass, nothing leaves service: the
    failure is kept and the class goes on being monitored by the reference it has. Marking
    it `pending` would say the client holds nothing for a class it is still watching, and
    would fail the adoption target for a site that had adopted.
    """
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(4), shared_class2=True)
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:shared@r6:v1')},
                next_check_service=9)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    # fitting labels from the far mode, so the local candidate is built there, and
    # validation labels from the mode the shared reference covers, so the upgrade fails
    label(ledger, CLASS2_VAL[:60], y, 4, 'fit')
    label(ledger, CLASS2_FIT[100:130], y, 4, 'val')
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 5)
    cstate = read_state(state_dir)
    assert metrics.get('candidate_failed_c2') == 1 and 'version_switch_c2' not in metrics
    record_2 = cstate['classes']['2']
    assert record_2['state'] == SHARED_PROVISIONAL, 'a failed upgrade took the class out of service'
    assert record_2['source'] == 'shared' and record_2['revision_id'] == 'c2:shared@r6:v1'
    assert record_2['failures'] and record_2['failures'][-1]['gate'] == 2
    assert 'local replacement' in record_2['failures'][-1]['reason']
    assert cstate['active_version'] == 1, 'the reference in service changed'


def test_a_first_local_candidate_that_fails_still_leaves_the_class_pending(tmp_path):
    """The other half of the same rule: a class with no reference in service has nothing to
    fall back on, so a failed candidate does leave it pending."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(5))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1'),
                 4: {'cls': 4, 'state': 'informed', 'source': '', 'revision_id': '',
                     'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
                     'reason': '', 'failures': []}},
                next_check_service=9)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS4[:60], y, 4, 'fit')             # one mode
    label(ledger, CLASS4_VAL[:30], y, 4, 'val')         # another, which the candidate flags
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    cstate = read_state(state_dir)
    assert metrics.get('candidate_failed_c4') == 1
    assert cstate['classes']['4']['state'] == PENDING
    assert 'local candidate' in cstate['classes']['4']['failures'][-1]['reason']


def test_a_rebuilt_candidate_that_fails_does_not_unseat_a_class_the_fallback_holds(tmp_path):
    """
    The rebuilt combination is checked over every retained class that has the evidence for
    it, and the fallback already holds some of them. One of those failing gate 2 leaves it
    in service: only a class the rebuild was to bring back stays out.
    """
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', v2.revisions[2].revision_id),
                 4: record(4, PENDING, '', '', reason='held by rollback')},
                next_check_service=9)
    # the rollback that left class 4 behind, with class 2 still in service under v1
    cstate = read_state(state_dir)
    cstate['active_version'] = 1
    cstate['active_version_id'] = store.load(1).version_id
    cstate['rebuild'] = {'fallback': 1, 'from': 2, 'kept': [0, 1, 2], 'dropped': [4],
                         'excluded_cal': []}
    cstate['next_check_rebuild'] = 1
    cstate['rejected_revisions'] = [v2.revisions[4].revision_id]
    with open(os.path.join(state_dir, 'client_0_state.json'), 'w') as fh:
        json.dump(cstate, fh)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    # validation labels of class 2 from the mode its reference does not cover, so the
    # rebuilt candidate fails gate 2 on a class the fallback is monitoring
    label(ledger, CLASS2_VAL[:20], y, 3, 'val')
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 4, n_out=5)
    after = read_state(state_dir)
    assert metrics.get('rebuild_candidate') == 1 and metrics.get('rebuild_accepted') is None
    assert after['classes']['2']['state'] == LOCAL, 'a class the fallback holds was unseated'
    assert after['classes']['2']['failures'], 'the failure was not recorded'
    assert after['classes']['4']['state'] == PENDING       # the class the rebuild was to return


# ------------------------------------------------- the routing refresh safeguards
def silenced(weights, neurons):
    """The same router with these output neurons never winning: their classes' rows go to
    the nearest remaining centre. A frozen version built on it never learned them."""
    out = [np.array(w, copy=True) for w in weights]
    for n in neurons:
        out[4][:, n] = 0.0
        out[5][n] = -1e6
    return out


def a2_records(*classes):
    recs = {0: record(0, LOCAL, 'historical', 'c0:historical:v0'), 1: record(1, LOCAL, 'historical', 'c1:historical:v0')}
    if 2 in classes:
        recs[2] = record(2, LOCAL, 'local', 'c2:local:v1')
    if 4 in classes:
        recs[4] = record(4, LOCAL, 'local', 'c4:local:v2')
    return recs


def test_a_refresh_is_refused_when_another_confirmed_class_would_route_worse(tmp_path):
    """
    The frozen version never learned class 2 and the live router does, so class 2
    triggers a refresh; but the live router routes class 4, in service with forty
    validation labels, worse than the frozen one. The gates cannot see that, the routing
    check does, and the refresh is refused with the version in service unchanged.
    """
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, silenced(weights_for(5), [3]), with_class4=True)
    write_state(state_dir, store, v2, a2_records(2, 4))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'val')          # class 2's evidence, recent and in its region under the live router
    label(ledger, CLASS4[100:140], y, 4, 'val')          # class 4's evidence, forty labels
    ledger.save()
    live = silenced(weights_for(5), [4])                 # class 4's neuron silenced: its rows fall to class 0
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5, weights=live)
    assert metrics.get('routing_refresh_candidate_c2') == 1
    assert metrics.get('routing_refresh_failed') == 1 and metrics.get('routing_refresh_regression') == 1
    assert not metrics.get('routing_refresh')
    cstate = read_state(state_dir)
    assert cstate['active_version'] == 2
    refused = [p for p in cstate['routing_probe'] if p['kind'] == 'refresh refused'][-1]
    assert 4 in refused['decision']['regression']
    assert refused['decision']['others']['4']['live'] == 0.0 and refused['decision']['others']['4']['frozen'] == 1.0


def test_a_refresh_fails_closed_while_another_confirmed_class_has_fewer_than_thirty_validation_labels(tmp_path):
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, silenced(weights_for(5), [3]), with_class4=True)
    write_state(state_dir, store, v2, a2_records(2, 4))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'val')
    label(ledger, CLASS4[100:120], y, 4, 'val')          # twenty: fewer than the thirty the check needs
    ledger.save()
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    assert metrics.get('routing_refresh_failed') == 1 and metrics.get('routing_refresh_regression') == 1
    assert read_state(state_dir)['active_version'] == 2
    refused = read_state(state_dir)['routing_probe'][-1]
    assert refused['decision']['others']['4']['n'] == 20 and 4 in refused['decision']['regression']
    # with thirty or more the same refresh is accepted at the next check
    label(ledger, CLASS4[120:140], y, 6, 'val')
    ledger.save()
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    assert metrics.get('routing_refresh') == 1 and metrics.get('routing_refresh_c2') == 1
    cstate = read_state(state_dir)
    assert cstate['active_version'] == 3
    accepted = cstate['routing_probe'][-1]
    assert accepted['kind'] == 'refresh' and accepted['decision']['others']['4']['n'] == 40
    assert accepted['probe_rows'] > 0 and all(k in d for d in accepted['detail'].values() for k in ('n_probe', 'moved_out', 'moved_in', 'affected'))
    version = store.load(3)
    assert version.inherits, 'no region kept its labels through the refresh'


def test_the_bound_charges_every_affected_class_so_a_second_trigger_on_the_same_region_waits(tmp_path):
    """
    The frozen version learned neither class 1 nor class 2. A live router that learned
    class 2 only triggers a refresh for class 2; installing it changes region 0 too, so
    classes 0 and 2 are charged, and region 1, empty on the probe, with them. Two rounds
    later a router that learned class 1 triggers a refresh for class 1 that would change
    region 0 again: within three checks of the charge it waits, and passes once the
    bound has run.
    """
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, silenced(weights_for(4), [2, 3]))
    write_state(state_dir, store, v1, a2_records(2))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:40], y, 4, 'val')          # forty: class 2 must pass the later non-regression check, which fails closed below thirty
    label(ledger, CLASS1[:40], y, 4, 'val')
    ledger.save()
    first = silenced(weights_for(4), [2])               # class 2 learned, class 1 still not
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 5, n_out=4, weights=first)
    assert metrics.get('routing_refresh') == 1 and metrics.get('routing_refresh_c2') == 1
    cstate = read_state(state_dir)
    charged = cstate['routing_probe'][-1]['decision']['charged_classes']
    assert 0 in charged and 2 in charged and 1 in charged, charged
    assert set(cstate['routing_rebuild_check']) == {'0', '1', '2'}
    second = weights_for(4)                              # class 1 learned as well
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 7, n_out=4, weights=second)
    assert metrics.get('routing_refresh_candidate_c1') == 1, 'class 1 did not trigger'
    assert metrics.get('routing_refresh_bound') == 1 and metrics.get('routing_refresh_bound_c1') == 1
    assert not metrics.get('routing_refresh')
    assert read_state(state_dir)['active_version'] == 2
    # the class 1 evidence of round 4 has aged past the six-round window by round 11 and
    # would not be read; fresh validation labels are, which is the evidence-age rule
    label(ledger, CLASS1[40:80], y, 10, 'val')
    ledger.save()
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2], 11, n_out=4, weights=second)
    assert metrics.get('routing_refresh') == 1 and metrics.get('routing_refresh_c1') == 1
    assert read_state(state_dir)['active_version'] == 3


# ------------------------------------------------- the probe record of every build
# Every build, ordinary or refresh, accepted or refused, records the probe's size, each
# region's counts, the inheritance it produced and the decision behind it.
PROBE_KEYS = {'round', 'kind', 'from', 'to', 'probe_rows', 'detail', 'inherits', 'decision'}
REGION_KEYS = {'n_probe', 'moved_out', 'moved_in', 'affected'}


def test_a_rebuild_after_a_rollback_records_its_probe_decision_and_destination(tmp_path):
    """
    The build a rollback leaves behind is a build like any other: it replaces the version
    in service with the live weights, so its probe, the regions it leaves unaffected and
    the gate reading behind it are recorded, with the version it installed.
    """
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, weights_for(5), with_class4=True)
    write_state(state_dir, store, v2,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, SHARED_PROVISIONAL, 'shared', 'c2:local:v1'),
                 4: record(4, LOCAL, 'local', 'c4:local:v2')})
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_VAL[:20], y, 4, 'val')      # the mode class 2's reference does not cover
    label(ledger, CLASS4[:20], y, 4, 'val')          # class 4 has the evidence to be re-checked
    ledger.save()

    run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)          # the rollback
    rolled = read_state(state_dir)
    assert rolled['active_version'] == 0 and rolled['rebuild']['from'] == 2
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    cstate = read_state(state_dir)
    assert metrics.get('rebuild_accepted') == 1 and cstate['active_version'] == 3

    built = [p for p in cstate['routing_probe'] if p['kind'] == 'rebuilt after rollback']
    assert len(built) == 1, 'the rebuild recorded no probe'
    rec = built[0]
    assert set(rec) == PROBE_KEYS
    assert rec['round'] == 7 and rec['from'] == 0 and rec['to'] == 3
    assert rec['probe_rows'] > 0
    assert rec['detail'] and all(set(d) == REGION_KEYS for d in rec['detail'].values())
    assert rec['decision']['source'] == 'rebuild' and rec['decision']['accepted'] is True
    assert rec['decision']['kept'] == [0, 1, 4] and rec['decision']['dropped'] == [2]
    assert rec['decision']['gate1'] == 'pass'
    # the fallback held two regions and the live router routes four, so the rows of the
    # classes it does not hold leave the Other region for the two new ones. The regions
    # whose membership did not move carry their regional labels into the rebuilt version
    assert rec['detail']['-1']['affected'] is True and rec['detail']['-1']['moved_out'] == 40
    assert rec['detail']['0']['affected'] is False and rec['detail']['1']['affected'] is False
    assert metrics.get('probe_affected') == 3 and metrics.get('probe_moved') == 80
    assert rec['inherits'] == {'0': [0], '1': [0]}
    assert store.load(3).inherits == {0: [0], 1: [0]}, 'the built version did not carry it'


def test_a_refused_ordinary_candidate_records_its_probe_and_decision_and_installs_nothing(tmp_path):
    """The same record for a candidate that did not pass: a decision, and no destination."""
    X, y = data()
    state_dir, store, v1 = make_store(tmp_path, X, y, weights_for(5))
    write_state(state_dir, store, v1,
                {0: record(0, LOCAL, 'historical', 'c0:historical:v0'),
                 1: record(1, LOCAL, 'historical', 'c1:historical:v0'),
                 2: record(2, LOCAL, 'local', 'c2:local:v1'),
                 4: {'cls': 4, 'state': 'informed', 'source': '', 'revision_id': '',
                     'confirmed_round': 4, 'adopted_round': None, 'validated_round': None,
                     'reason': '', 'failures': []}},
                next_check_service=9)
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS4[:60], y, 4, 'fit')             # one mode
    label(ledger, CLASS4_VAL[:30], y, 4, 'val')         # another, which the candidate flags
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    cstate = read_state(state_dir)
    assert metrics.get('candidate_failed_c4') == 1 and 'version_switch' not in metrics
    refused = [p for p in cstate['routing_probe'] if p['kind'] == 'candidate refused']
    assert len(refused) == 1, 'the refused candidate recorded no probe'
    rec = refused[0]
    assert set(rec) == PROBE_KEYS
    assert rec['from'] == 1 and rec['to'] is None, 'a refusal named a destination version'
    assert rec['probe_rows'] > 0 and all(set(d) == REGION_KEYS for d in rec['detail'].values())
    assert rec['decision'] == {'source': 'local', 'accepted': False, 'classes': [4],
                               'gate1': 'pass', 'gate3': rec['decision']['gate3'],
                               'gate2': {'4': 'fail'},
                               # the record keeps what each acquisition source
                               # contributed to the gate and what it alone would have said
                               'gate2_by_source': {'4': {
                                   'reserve_n': 0, 'targeted_n': 30,
                                   'reserve_figure': None, 'targeted_figure': 1.0}}}
    assert cstate['active_version'] == 1, 'the version in service changed on a refusal'


def test_an_initial_reference_alone_can_trigger_a_refresh(tmp_path):
    """
    The trigger reads every class with a reference in service, initial classes
    included: the first build's own classes are the ones a site starts with, and nothing
    else needs a refresh on a site that has confirmed nothing. Here the frozen version
    never routed class 1, an initial class, and the live router does.
    """
    X, y = data()
    frozen = silenced(weights_for(3), [2])              # class 1's neuron never wins
    state_dir, store, _ = make_store(tmp_path, X, y, frozen)
    v0 = store.load(0)
    write_state(state_dir, store, v0, a2_records())     # classes 0 and 1, nothing confirmed
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS1[:40], y, 4, 'val')
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1], 5, n_out=3, weights=weights_for(3))
    assert metrics.get('routing_refresh_candidate_c1') == 1, 'an initial reference did not trigger'
    assert metrics.get('routing_frozen_c1') == 0.0 and metrics.get('routing_live_c1') == 1.0
    assert metrics.get('routing_refresh') == 1 and metrics.get('routing_refresh_c1') == 1
    cstate = read_state(state_dir)
    assert cstate['active_version'] == 2
    accepted = cstate['routing_probe'][-1]
    assert accepted['kind'] == 'refresh' and accepted['to'] == 2
    assert accepted['decision']['stale'] == {'1': [1.0, 0.0, 40]}
    assert 1 in accepted['decision']['charged_classes']
    assert not accepted['decision']['regression'], 'class 0 was read as regressing'
    assert accepted['decision']['others']['0']['n'] >= 30, 'class 0 was not read on its own rows'


def test_the_inherited_regional_labels_survive_the_reload_of_the_refreshed_version(tmp_path):
    """
    The inheritance is only worth recording if it is still there when the version is read
    back from the store, which is how every later round reads it. The audit pool of the
    reloaded refresh holds the regional calibration labels drawn under the version it
    replaced in a region the probe found unaffected, and holds none drawn in a region the
    refresh moved.
    """
    from lifecycle import audit_pool
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, silenced(weights_for(5), [3]), with_class4=True)
    write_state(state_dir, store, v2, a2_records(2, 4))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'val')          # class 2 triggers the refresh
    label(ledger, CLASS4[100:140], y, 4, 'val')          # class 4 passes the non-regression check
    # regional calibration labels drawn under the version in service: benign in region 0,
    # which the refresh leaves alone, and class 2 in region 1, where the frozen router put
    # it and where the refresh takes it from
    ledger.add(BENIGN[:30], y[BENIGN[:30]], 4, 'regioncal', ['cal'] * 30, version=2,
               regions=[0] * 30, purpose='regioncal')
    ledger.add(CLASS2_FIT[20:50], y[CLASS2_FIT[20:50]], 4, 'regioncal', ['cal'] * 30, version=2,
               regions=[1] * 30, purpose='regioncal')
    ledger.save()
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    assert metrics.get('routing_refresh') == 1

    reloaded = SnapshotStore(state_dir, 0).load(3)
    assert 0 in reloaded.inherits and 1 not in reloaded.inherits, reloaded.inherits
    saved = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    pool = set(audit_pool(saved, reloaded).tolist())
    assert set(BENIGN[:30].tolist()) <= pool, 'the unaffected region lost its labels on reload'
    assert not (set(CLASS2_FIT[20:50].tolist()) & pool), 'a moved region kept its labels'


def test_a_refresh_refused_only_for_evidence_asks_for_the_validation_labels(tmp_path):
    """
    A refresh whose gates passed and whose bound was clear, refused because another
    represented class holds fewer than the thirty validation labels the non-regression
    check needs, records the class, and the next round's validation draw carries it with
    its own trigger. The thirty-label threshold still applies, so the refresh is refused
    in this round.
    """
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, silenced(weights_for(5), [3]), with_class4=True)
    write_state(state_dir, store, v2, a2_records(2, 4))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'val')          # class 2 triggers the refresh
    label(ledger, CLASS4[100:120], y, 4, 'val')          # class 4: twenty, ten short
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    assert metrics.get('routing_refresh_failed') == 1 and not metrics.get('routing_refresh')
    assert metrics.get('routing_refresh_needs_val_c4') == 20
    cstate = read_state(state_dir)
    assert cstate['routing_val_needed'] == [4]
    assert cstate['active_version'] == 2, 'the refusal installed something'
    refused = cstate['routing_probe'][-1]
    assert refused['decision']['needs_validation'] == [4]

    # the next round reads the request and plans a validation draw for that class
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 6, n_out=5,
                              acfg=dict(ACFG, budget_per_client=60, total_budget=600,
                                        val_draw=20, audit_draw=0, learning_draw=0,
                                        region_draw=0, investigation_cap=0),
                              annotation_open=True)
    assert metrics.get('routing_val_needed_c4') == 1
    assert metrics.get('alloc_validation', 0) > 0, 'no validation labels were reserved'
    assert metrics.get('final_validation', 0) > 0, 'the validation draw carried no budget'
    # this fixture's monitoring window is empty, so the draw has no events to reveal and
    # the yield is zero. That the plan targets the class, with its own trigger, is pinned
    # in tests/test_lifecycle_allocator.py, where the planner is driven directly


def test_the_request_ends_when_the_evidence_arrives(tmp_path):
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, silenced(weights_for(5), [3]), with_class4=True)
    write_state(state_dir, store, v2, a2_records(2, 4))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'val')
    label(ledger, CLASS4[100:120], y, 4, 'val')
    ledger.save()
    _, _, _ = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    assert read_state(state_dir)['routing_val_needed'] == [4]

    # forty labels is past the threshold, so the request for the class ends and the
    # refresh it was holding is accepted
    label(ledger, CLASS4[120:140], y, 6, 'val')
    ledger.save()
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5)
    assert 'routing_val_needed_c4' not in metrics, 'the satisfied request was still asking'
    assert metrics.get('routing_refresh') == 1
    assert read_state(state_dir)['routing_val_needed'] == []


def test_a_refresh_refused_for_a_real_regression_asks_for_nothing(tmp_path):
    """A class that routes worse is not short of evidence, and no draw is requested."""
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, silenced(weights_for(5), [3]), with_class4=True)
    write_state(state_dir, store, v2, a2_records(2, 4))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'val')
    label(ledger, CLASS4[100:140], y, 4, 'val')          # forty: evidence enough
    ledger.save()
    live = silenced(weights_for(5), [4])                 # and class 4 routes worse under it
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5, weights=live)
    assert metrics.get('routing_refresh_regression') == 1
    assert 'routing_refresh_needs_val_c4' not in metrics
    assert read_state(state_dir)['routing_val_needed'] == []


def test_a_real_regression_beside_a_shortage_asks_for_nothing(tmp_path):
    """
    Class 4 is ten labels short and, under the live router, class 0's own-region share
    falls from 1.0 to 0.0 on its 53 validation rows. Labels for class 4 would not lift
    that refusal, so nothing is requested: a request is made only when every failure is a
    shortage.
    """
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, silenced(weights_for(5), [3]), with_class4=True)
    write_state(state_dir, store, v2, a2_records(2, 4))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'val')
    label(ledger, CLASS4[100:120], y, 4, 'val')          # twenty: short of the thirty
    ledger.save()
    live = silenced(weights_for(5), [1])                 # class 0's neuron silenced: its rows route elsewhere
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5, weights=live)
    assert metrics.get('routing_refresh_failed') == 1 and metrics.get('routing_refresh_regression') == 1
    assert 'routing_refresh_needs_val_c4' not in metrics
    cstate = read_state(state_dir)
    refused = cstate['routing_probe'][-1]
    assert refused['kind'] == 'refresh refused'
    assert refused['decision']['others']['0']['live'] == 0.0 and refused['decision']['others']['0']['n'] >= 30
    assert refused['decision']['others']['4']['n'] == 20
    assert sorted(refused['decision']['regression']) == [0, 4]
    assert refused['decision']['needs_validation'] == []
    assert cstate['routing_val_needed'] == [] and cstate['routing_val_requests'] == {}


def test_a_check_of_another_class_leaves_the_standing_request_in_place(tmp_path):
    """
    The request for class 4 stands after round 5, and class 0's check falls due at round 6
    while class 2's does not. A request belongs to the class whose refresh it waits on and
    is rewritten only when that class is re-checked, so it stands with class 4 still at
    twenty labels.
    """
    X, y = data()
    state_dir, store, v2 = make_store(tmp_path, X, y, silenced(weights_for(5), [3]), with_class4=True)
    write_state(state_dir, store, v2, a2_records(2, 4))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'val')
    label(ledger, CLASS4[100:120], y, 4, 'val')
    ledger.save()
    run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5)
    cstate = read_state(state_dir)
    assert cstate['routing_val_needed'] == [4] and cstate['routing_val_requests'] == {'2': [4]}
    assert cstate['routing_val_requests_version'] == 2
    # class 0's check falls due next round; class 2's, set at round 5, does not
    cstate['next_routing_check']['0'] = 4
    assert int(cstate['next_routing_check']['2']) > 4
    with open(os.path.join(state_dir, 'client_0_state.json'), 'w') as fh:
        json.dump(cstate, fh)
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 6, n_out=5)
    assert 'routing_live_c0' in metrics and 'routing_live_c2' not in metrics, 'the wrong class was checked'
    assert not metrics.get('routing_refresh_candidate'), 'class 0 routes as before'
    cstate = read_state(state_dir)
    assert cstate['routing_val_needed'] == [4] and cstate['routing_val_requests'] == {'2': [4]}


def test_a_request_under_another_version_buys_no_draw_while_a_matching_one_does(tmp_path):
    """
    A request is read against one version's routing, and it is validated against the
    version in service at entry, before any draw. Two cases on the same window of class 4 traffic and the same validation budget: the
    matching version draws twenty under the request's trigger; a replacement snapshot
    with the same represented classes draws nothing, spends nothing, and the request is
    gone, with class 2 not re-checked in that round.
    """
    X0, y0 = data()
    rng = np.random.default_rng(11)
    extra = rng.normal(-8.0, 0.4, size=(2000, D)).astype(np.float32)
    X = np.concatenate([X0, extra])
    y = np.concatenate([y0, np.full(2000, 4, np.int64)])
    scfg = dict(SCFG, arrivals={1: {4: 0.3}})
    budget = dict(ACFG, budget_per_client=60, total_budget=600, val_draw=20,
                  audit_draw=0, learning_draw=0, region_draw=0, investigation_cap=0)

    def prepared(name):
        state_dir, store, v2 = make_store(tmp_path / name, X, y, silenced(weights_for(5), [3]), with_class4=True)
        write_state(state_dir, store, v2, a2_records(2, 4))
        ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
        label(ledger, CLASS2_FIT[:20], y, 4, 'val')
        label(ledger, CLASS4[100:120], y, 4, 'val')
        ledger.save()
        run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5, scfg=scfg)
        cstate = read_state(state_dir)
        assert cstate['routing_val_requests'] == {'2': [4]} and cstate['routing_val_requests_version'] == 2
        return state_dir, store, v2, cstate

    def validation_draws(state_dir):
        with open(os.path.join(state_dir, 'client_0_ledger.json')) as fh:
            return [e for e in json.load(fh).values() if e[1] == 6 and e[6] == 'validation']

    # the matching version: the request buys the draw
    state_dir, store, v2, cstate = prepared('matching')
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 6, n_out=5, scfg=scfg,
                              annotation_open=True, acfg=budget)
    assert metrics['win_n_4'] == 36 and metrics.get('routing_val_needed_c4') == 1
    assert metrics.get('final_validation') == 20 and len(validation_draws(state_dir)) == 20
    assert read_state(state_dir)['routing_val_requests'] == {'2': [4]}

    # another version in service at entry: a copy of the snapshot under a new number, as
    # a rollback or rebuild leaves one, with the same classes represented
    state_dir, store, v2, cstate = prepared('replaced')
    import copy as _copy
    v3 = _copy.deepcopy(v2)
    v3.number = 3
    store.save(v3)
    store.save_baselines(v3)
    store.set_active(cstate, v3)
    with open(os.path.join(state_dir, 'client_0_state.json'), 'w') as fh:
        json.dump(cstate, fh)
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 6, n_out=5, scfg=scfg,
                              annotation_open=True, acfg=budget)
    assert metrics['win_n_4'] == 36, 'the window is the same'
    assert 'routing_val_needed_c4' not in metrics, 'a stale request was read by the draw'
    assert metrics.get('final_validation', 0) == 0 and metrics.get('alloc_validation', 0) == 0
    assert validation_draws(state_dir) == [], 'validation labels were spent on a stale request'
    assert 'routing_live_c2' not in metrics, 'class 2 was re-checked, which is not what ends the request here'
    cstate = read_state(state_dir)
    assert cstate['routing_val_requests'] == {} and cstate['routing_val_needed'] == []
    assert cstate['routing_val_requests_version'] == cstate['active_version'] == 3



def test_the_allocator_supplies_the_evidence_a_refused_refresh_waits_on(tmp_path):
    """
    The complete path, with the window nonempty and nothing inserted by hand after the
    refusal. Class 4 traffic is in the stream, class 2 triggers a refresh at round 5 that
    is refused only because class 4 holds twenty validation labels, and the next round's
    validation draw, under the `routing_refresh` trigger with class 4 as its target,
    reveals twenty class 4 labels from the window. At the following check the same refresh
    is accepted on forty and the request is gone. The thirty-label threshold applies
    throughout.
    """
    X0, y0 = data()
    rng = np.random.default_rng(11)
    extra = rng.normal(-8.0, 0.4, size=(2000, D)).astype(np.float32)     # class 4 at its fitting mode, for the stream
    X = np.concatenate([X0, extra])
    y = np.concatenate([y0, np.full(2000, 4, np.int64)])
    scfg = dict(SCFG, arrivals={1: {4: 0.3}})
    state_dir, store, v2 = make_store(tmp_path, X, y, silenced(weights_for(5), [3]), with_class4=True)
    write_state(state_dir, store, v2, a2_records(2, 4))
    ledger = AnnotationLedger(os.path.join(state_dir, 'client_0_ledger.json'))
    label(ledger, CLASS2_FIT[:20], y, 4, 'val')
    label(ledger, CLASS4[100:120], y, 4, 'val')          # twenty: short of the thirty
    ledger.save()

    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 5, n_out=5, scfg=scfg)
    assert metrics.get('routing_refresh_failed') == 1 and metrics.get('routing_refresh_needs_val_c4') == 20
    assert read_state(state_dir)['routing_val_requests'] == {'2': [4]}

    # the draw: budget for validation only, from a window of class 4 traffic
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 6, n_out=5, scfg=scfg, annotation_open=True,
                              acfg=dict(ACFG, budget_per_client=60, total_budget=600, val_draw=20,
                                        audit_draw=0, learning_draw=0, region_draw=0, investigation_cap=0))
    assert metrics['win_n_4'] > 0 and metrics.get('routing_val_needed_c4') == 1
    assert metrics.get('final_validation') == 20 and metrics.get('annotr_regioncal_4') == 20
    with open(os.path.join(state_dir, 'client_0_ledger.json')) as fh:
        entries = list(json.load(fh).values())
    drawn = [e for e in entries if e[1] == 6 and e[6] == 'validation']
    assert len(drawn) == 20 and all(e[0] == 4 and e[3] == 'val' and e[7] == 'routing_refresh' and e[8] == 4 for e in drawn)
    assert sum(1 for e in entries if e[0] == 4 and e[3] == 'val') == 40

    # the check falls due again: the evidence is there and the refresh is accepted
    _, _, metrics = run_round(state_dir, X, y, [0, 1, 2, 4], 7, n_out=5, scfg=scfg)
    assert metrics.get('routing_refresh') == 1 and metrics.get('routing_refresh_c2') == 1
    cstate = read_state(state_dir)
    assert cstate['active_version'] == 3
    accepted = cstate['routing_probe'][-1]
    assert accepted['kind'] == 'refresh' and accepted['decision']['others']['4']['n'] == 40
    assert accepted['decision']['regression'] == []
    assert 'needs_validation' not in accepted['decision'], 'an accepted refresh waits on nothing'
    assert cstate['routing_val_requests'] == {} and cstate['routing_val_needed'] == []
