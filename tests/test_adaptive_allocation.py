"""Adaptive annotation allocation.

Grouped by the property each test checks:
  1. unrevealed labels cannot affect selection;
  2. protected allocations survive tapering, dropped candidates are not replaced, and the
     ceiling and the run cap both hold;
  3. taper evidence excludes targeted labels, respects round boundaries and clears;
  4. ranked acquisitions are training-only, and replay respects release and aggregation;
  5. the disabled path matches its recorded digests, and calibration sharing stays
     observational-only.
Five further tests are named after what they catch: a dropped candidate bought by a later
draw of the round, an exploratory draw that is not uniform over the lookback, replay
accepted outside the session policy, a comparison missing declared outputs, and counters
the server does not sum.
The end-to-end tests run the fixture through the real runner in their own process, as the
ceiling test does, because TensorFlow's log handler here is bound to a closed stream.
"""
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import adaptive_allocation as aa
import observation_design as od
import observation_protocol as op
from acquisition_sessions import ContractError, SessionSettings
from calibration_compat import ceiling_permitted
from lifecycle import GROUP_OF_PURPOSE, NO_REDISTRIBUTION, ROLE_OF_PURPOSE, USE_MODE_OF_PURPOSE, group_cap
from observation_design import DesignError

pytestmark = pytest.mark.usefixtures('fixture_configuration')

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ 1. unrevealed labels
def test_no_rule_takes_the_client_label_array():
    """Every rule takes features, the model, detector scores and ledger contents; none takes
    the client's labels. `class_bounds` takes revealed evidence labels only."""
    for name, fn in inspect.getmembers(aa, inspect.isfunction):
        params = set(inspect.signature(fn).parameters)
        assert not params & {'y', 'y_all', 'hidden_labels'}, (name, params)


def test_the_client_s_adaptive_code_reads_no_stream_label():
    """In the client, a stream label is read in `reveal` alone. The adaptive blocks -- the
    taper decision, the same-round exclusion of dropped candidates, the scarce-class draw
    and the taper filter -- must not index `y`."""
    src = (ROOT/'client.py').read_text()
    blocks = [src[src.index('# ---- adaptive allocation'):src.index('# ---- the session portion of the inclusive')],
              src[src.index("if adaptive_holder['dropped']:"):src.index('return sample_plan(plan, win, win_regions')],
              src[src.index('def sample_scarce(plan):'):src.index('if session_alloc is not None:\n                # Sampling order')],
              src[src.index("if adaptive and plan.trigger == 'alarm_session_discretionary'"):
                  src.index('for presented, n in by_round.items():', src.index("if adaptive and plan.trigger"))]]
    for block in blocks:
        assert not re.search(r'\by\[|self\.y_all|y_all\[', block), block[:200]


def test_the_ranked_pick_and_filter_depend_only_on_what_they_are_given():
    rng = np.random.default_rng(0)
    pool = np.arange(100, 200)
    p = rng.random(100)
    a, b = aa.ranked_pick(pool, p, 10), aa.ranked_pick(pool.copy(), p.copy(), 10)
    assert np.array_equal(a, b) and len(a) == 10 and set(a) <= set(pool)
    assert np.array_equal(aa.ranked_pick(np.array([5, 3, 9]), np.array([0.5, 0.5, 0.1]), 2), [3, 5]), 'ties by row'


# ------------------------------------------------------------------ 2. allocation
@pytest.mark.parametrize('room', [0, 1, 7, 100, 719, 720])
def test_the_portion_splits_into_protected_scarce_and_discretionary(room):
    b, c, d = aa.split_portion(room, True)
    assert b + c + d == room and b == int(np.floor(aa.RHO*room)) and c == int(np.floor(aa.SIGMA*room))
    b0, c0, d0 = aa.split_portion(room, False)
    assert (b0, c0) == (b, 0) and d0 == room - b, 'with nothing eligible, (c) is zero and (d) takes it'


def test_the_taper_drops_only_confident_unflagged_candidates_of_a_tapered_class():
    # a two-output model whose second output wins for feature 0 > 0 and is confident far out
    W1 = np.eye(2, dtype=np.float32); b1 = np.zeros(2, np.float32)
    W2 = np.eye(2, dtype=np.float32); b2 = np.zeros(2, np.float32)
    W3 = np.array([[-10, 10], [0, 0]], np.float32); b3 = np.zeros(2, np.float32)
    feats = np.array([[5, 0], [5, 0], [0.01, 0], [5, 0]], np.float32)
    class_of_neuron = {0: 0, 1: 7}
    scores = np.array([0.1, 0.9, 0.1, 0.1])                     # row 1 is flagged at threshold 0.5
    kept, dropped = aa.taper_filter(np.array([10, 11, 12, 13]), np.concatenate([np.zeros((10, 2)), feats]),
                                    [W1, b1, W2, b2, W3, b3], class_of_neuron, [7], scores, 0.5, kappa=0.9)
    assert list(kept) == [11, 12] and dropped == {7: 2}, 'flagged row 11 and uncertain row 12 stay'
    kept2, dropped2 = aa.taper_filter(np.array([10, 11]), np.concatenate([np.zeros((10, 2)), feats]),
                                      [W1, b1, W2, b2, W3, b3], class_of_neuron, [0], scores[:2], 0.5)
    assert list(kept2) == [10, 11] and not dropped2, 'an untapered class loses nothing'


def test_shares_rotate_and_odd_shares_favour_the_ranked_half():
    assert aa.class_shares(7, [4, 5, 6], 0) == {4: 3, 5: 2, 6: 2}
    assert aa.class_shares(7, [4, 5, 6], 1) == {5: 3, 6: 2, 4: 2}
    assert aa.halves(7) == (3, 4) and aa.halves(6) == (3, 3) and aa.halves(1) == (0, 1)
    assert aa.scarce_classes([0, 1, 7, 2, 4], [0, 1, 7], {2: True}, {4: 10, 2: 5}) == [4]
    assert aa.scarce_classes([0, 1, 7, 4], [0, 1, 7], {}, {4: 1000}) == [], 'at S_ACQ a class is not scarce'


def test_the_scarce_group_takes_no_spare_and_gives_none():
    assert GROUP_OF_PURPOSE['scarce_explore'] == GROUP_OF_PURPOSE['ranked'] == 'scarce'
    from types import SimpleNamespace
    st = SimpleNamespace(val_draw=5, region_draw=5, investigation_cap=5)
    assert 'scarce' in NO_REDISTRIBUTION and group_cap('scarce', st) == 0


def test_the_exclusion_keeps_backlog_scores_and_window_regions_aligned():
    """The rows the taper dropped come out of the backlog with their scores, and
    out of the window with their regions, in step; nothing to exclude changes nothing."""
    idx, scores = np.array([9, 3, 5, 7]), np.array([.9, .3, .5, .7])
    kept, kept_scores = aa.excluding([5, 9], idx, scores)
    assert list(kept) == [3, 7] and list(kept_scores) == [.3, .7]
    kept, none = aa.excluding([5], idx, None)
    assert list(kept) == [9, 3, 7] and none is None
    same, same_scores = aa.excluding([], idx, scores)
    assert np.array_equal(same, idx) and np.array_equal(same_scores, scores)


def test_the_exploratory_draw_is_uniform_over_the_lookback_not_newest_first():
    """Three current rows and thirty retained. The session
    contract's `draw` takes the current window first; `draw_uniform` takes each row at its
    share of the whole pool, keeps to the requested regions, and removes what it takes."""
    from acquisition_sessions import EligiblePool
    windows = [(20, np.arange(3)), (19, np.arange(100, 130)), (18, np.arange(200, 210))]
    region = lambda idx: np.where(np.asarray(idx) >= 200, 2, 1)
    none = np.empty(0, dtype=np.int64)
    newest = EligiblePool(windows, none, region).draw([1], 2, np.random.default_rng(0))[0]
    assert set(newest.tolist()) <= {0, 1, 2}, 'the contract order takes the current window first'
    retained = 0
    for seed in range(2000):
        got, regions, by_round = EligiblePool(windows, none, region).draw_uniform([1], 2, np.random.default_rng(seed))
        assert len(got) == 2 and set(regions.tolist()) == {1} and sum(by_round.values()) == 2
        assert set(by_round) <= {19, 20} and by_round.get(19, 0) == int((got >= 100).sum())
        retained += int((got >= 100).sum())
    assert 0.85 < retained/4000 < 0.95, retained/4000          # 30 of 33 rows, about 0.91
    pool, taken = EligiblePool(windows, np.array([1]), region), []
    for seed in range(20):
        taken.extend(pool.draw_uniform([1], 3, np.random.default_rng(seed))[0].tolist())
    assert len(taken) == len(set(taken)) == 32 and 1 not in taken, 'every eligible row once, none twice'
    assert pool.total() == 10 and pool.draw_uniform([1], 5, np.random.default_rng(0))[0].size == 0
    pool = EligiblePool(windows, none, region)
    pool.discard(np.array([0, 100, 200]))
    left = pool.draw_uniform([], 50, np.random.default_rng(0))[0]
    assert len(left) == 40 and not set(left.tolist()) & {0, 100, 200}, 'a discarded row is not drawn'


# ------------------------------------------------------------------ 3. taper evidence
def test_the_wilson_bound_needs_52_flawless_labels():
    assert aa.wilson_lower(0, 0) is None
    assert round(aa.wilson_lower(30, 30), 4) == 0.9173
    assert aa.wilson_lower(51, 51) < 0.95 <= aa.wilson_lower(52, 52)
    assert aa.wilson_lower(85, 86) < 0.95 <= aa.wilson_lower(86, 87)


def test_evidence_is_uniform_validation_within_the_window_only():
    idx = np.arange(12)
    purposes = np.array(['reserve', 'audit', 'audit', 'investigation', 'learning', 'validation',
                         'reserve', 'reserve', 'reserve', 'session', 'candidate', 'reserve'], dtype=object)
    uses = np.array(['val', 'val', 'fit', 'val', 'val', 'val', 'val', 'val', 'val', 'fit', 'train', 'val'], dtype=object)
    presented = np.array([19, 19, 19, 19, 19, 19, 10, 9, 20, 19, 19, 11])
    got = set(aa.evidence_rows(idx, purposes, uses, presented, server_round=20).tolist())
    assert got == {0, 1, 6, 11}, got   # r-10 = 10 in, 9 out, r = 20 out; targeted and non-val out


def test_entry_hysteresis_empty_evidence_and_head_changes():
    good = np.array([7]*60 + [0]*60)
    state, _ = aa.update_tapers({}, [0, 1, 7], [0, 1, 7], good, good)
    assert state[7] and state[0] and not state[1], 'no DDoS evidence, no taper'
    # one error each way: 87 needed at entry, but an existing taper stays at tau - delta
    lab = np.array([7]*60 + [0]*60); pred = lab.copy(); pred[0] = 0
    stay, _ = aa.update_tapers({7: True, 0: True}, [0, 1, 7], [0, 1, 7], lab, pred)
    fresh, _ = aa.update_tapers({}, [0, 1, 7], [0, 1, 7], lab, pred)
    assert stay[7] and not fresh[7]
    # an empty denominator clears an existing taper at once
    cleared, ev = aa.update_tapers({7: True}, [0, 1, 7], [0, 1, 7], np.array([0]*60), np.array([0]*60))
    assert not cleared[7] and ev[7]['lb_recall'] is None
    # a head change clears every taper; entry is judged afresh and per class
    after, ev2 = aa.update_tapers({7: True, 0: True}, [0, 1, 7], [0, 1, 7, 4], good, good)
    assert all(e['head_changed'] for e in ev2.values()) and after[7] and not after[4]


def test_precision_counts_rows_of_unconfirmed_classes():
    lab = np.array([7]*60 + [5]*10)             # Web, unconfirmed, predicted as DoS
    pred = np.array([7]*70)
    state, ev = aa.update_tapers({}, [0, 1, 7], [0, 1, 7], lab, pred)
    assert ev[7]['n_precision'] == 70 and not state[7]


# ------------------------------------------------------------------ 4. uses and replay
def test_scarce_labels_are_classifier_training_only():
    for purpose in ('scarce_explore', 'ranked'):
        assert USE_MODE_OF_PURPOSE[purpose] == 'train' and ROLE_OF_PURPOSE[purpose] == 'learning'


def test_replay_draws_only_released_rows_of_arriving_classes():
    labels = np.array([0]*500 + [2]*3 + [4]*40)
    pos, by = aa.replay_positions(labels, [2, 4], np.random.default_rng(1))
    assert by == {2: aa.extras_for(3), 4: aa.extras_for(40)} == {2: 57, 4: 760}
    assert set(labels[pos].tolist()) <= {2, 4} and pos.max() < len(labels)
    assert aa.extras_for(0) == 0 and aa.extras_for(50) == 950 and aa.extras_for(1000) == 0


# ------------------------------------------------------------------ 5. configuration
def _corpus(tmp_path, design):
    d = od.validate(design)
    manifest = {**od.flat_fields(d), 'design': d, 'clients': [{} for _ in range(d['clients'])]}
    od.check_manifest_agrees(manifest)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    return tmp_path


def test_the_factors_reach_the_configuration_and_default_off(tmp_path):
    off = op.configuration(_corpus(tmp_path/'a', od.REPRODUCTION), tmp_path/'u', procedure_identity='x',
                           acquisition='session', role='arrival')
    assert off['annotation']['sessions']['allocation'] == 'current' and off['annotation']['replay'] is False
    on = op.configuration(_corpus(tmp_path/'b', {**od.REPRODUCTION, 'adaptive_allocation': True, 'replay': True}),
                          tmp_path/'u', procedure_identity='x', acquisition='session', role='arrival')
    assert on['annotation']['sessions']['allocation'] == 'adaptive' and on['annotation']['replay'] is True
    SessionSettings.from_config(on['annotation'])


@pytest.mark.parametrize('policy', ['periodic', 'drain'])
def test_adaptive_allocation_is_refused_outside_the_session_policy(tmp_path, policy):
    data = _corpus(tmp_path, {**od.REPRODUCTION, 'adaptive_allocation': True})
    with pytest.raises(ValueError, match='session policy only'):
        op.configuration(data, tmp_path/'u', procedure_identity='x', acquisition=policy, role='arrival')
    with pytest.raises(ContractError):
        SessionSettings.from_config({'sessions': {'enabled': True, 'trigger': 'schedule', 'allocation': 'adaptive'}})


@pytest.mark.parametrize('policy', ['periodic', 'drain'])
def test_replay_alone_is_refused_outside_the_session_policy(tmp_path, policy):
    """Replay declared without adaptive allocation, so the allocation guard cannot be what
    refuses it. The session policy accepts it."""
    data = _corpus(tmp_path, {**od.REPRODUCTION, 'replay': True})
    with pytest.raises(ValueError, match='replay applies to the session policy only'):
        op.configuration(data, tmp_path/'u', procedure_identity='x', acquisition=policy, role='arrival')
    with pytest.raises(ValueError, match='replay applies to the session policy only'):
        op.acquisition_block(policy, replay=True)
    cfg = op.configuration(data, tmp_path/'s', procedure_identity='x', acquisition='session', role='arrival')
    assert cfg['annotation']['replay'] is True and cfg['annotation']['sessions']['allocation'] == 'current'


def test_malformed_or_undeclared_flags_are_refused():
    with pytest.raises(DesignError, match='adaptive_allocation'):
        od.validate({**od.REPRODUCTION, 'adaptive_allocation': 'yes'})
    d = od.validate(od.REPRODUCTION)
    manifest = {**od.flat_fields(d), 'design': d, 'clients': [{} for _ in range(10)], 'replay': True}
    with pytest.raises(DesignError, match='replay'):
        od.check_manifest_agrees(manifest)


def test_calibration_sharing_stays_observational_only():
    obs, inter = {'feedback': 'observational'}, {'feedback': 'intervening'}
    for key, a, b in (('annotation.sessions.allocation', 'current', 'adaptive'), ('annotation.replay', False, True),
                      ('annotation.sessions.ceiling', 800, 400)):
        assert ceiling_permitted(obs, key, a, b)
        assert not ceiling_permitted(inter, key, a, b) and not ceiling_permitted({}, key, a, b)
    assert not ceiling_permitted(obs, 'annotation.replay', 0, 1), 'a type change is not the permitted difference'
    assert not ceiling_permitted(obs, 'annotation.total_budget', 18850, 9425)


# ------------------------------------------------------------------ accounting
def test_the_server_sums_the_adaptive_counters(monkeypatch):
    """The counters sum across clients with the other annotation counters. The
    observation runner discards this sum; its per-client reports keep the counters."""
    import improved_server as server
    monkeypatch.setattr(server, '_annotation_enabled', False)
    monkeypatch.setattr(server, '_pending_fit_reports', [])
    summed = server.aggregate_fit_metrics([
        (10, {'taper_on_c2': 1, 'taper_dropped_c2': 5, 'scarce_classes': 2, 'annot_0': 3, 'version_id': 'v'}),
        (10, {'taper_on_c2': 1, 'taper_on_c3': 0, 'taper_dropped_c2': 4, 'scarce_classes': 1, 'annot_0': 1})])
    assert summed == {'taper_on_c2': 2, 'taper_on_c3': 0, 'taper_dropped_c2': 9, 'scarce_classes': 3, 'annot_0': 4}


# ------------------------------------------------------------------ end to end
SCRIPT = r"""
import json, sys
from pathlib import Path
import observation_fixture as of, run_observation_annotated as annotated, set_alarm_k as sk
import adaptive_allocation as aa
tmp, force = Path(sys.argv[1]), sys.argv[2] == 'force'
if force:                       # every class with evidence tapers, every candidate is confident
    aa.TAU, aa.DELTA, aa.KAPPA = 0.0, 0.0, 0.0
    # and unflagged, so a dropped candidate can also be in the backlog, flagged when it was
    # presented: a case the fixture's single detector version never produces on its own,
    # and in which the backlog's draw could buy the row
    _taper_filter = aa.taper_filter
    aa.taper_filter = lambda *a, **k: _taper_filter(*a[:6], float('inf'), **k)
base = json.loads(json.dumps(of.FIXTURE_DESIGN))
cal = of.build_fixture(tmp, seed=42, design=base, name='data42')
arr = of.build_fixture(tmp, seed=43, design={**base, 'name': 'fixture-adaptive', 'adaptive_allocation': True,
                                            'replay': True}, export=cal.export, name='data43')
with of.fixture_source(cal.export):
    annotated.run(cal.data, tmp/'calibration', seed=42, role='calibration', reserved_seeds='45,46,47', acquisition='session')
    st = json.loads((tmp/'calibration'/'started.json').read_text())
    sys.argv = ['set_alarm_k.py', str(tmp/'calibration'), '--write', '--output', str(tmp/'alarm.txt'),
                '--base', st['base'], '--code', st['code_identity'], '--seeds', '42', '--reserved-seeds', '45,46,47',
                '--alpha', '0.5']
    sk.main()
    annotated.run(arr.data, tmp/'arrival', calibration=tmp/'alarm.txt', seed=43, role='arrival', acquisition='session')
print('DONE')
"""


def _run(tmp_path, mode):
    done = subprocess.run([sys.executable, '-c', SCRIPT, str(tmp_path), mode], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]
    ann = tmp_path/'arrival'/'annotation'
    ledgers = {int(p.stem.split('_')[1]): json.loads(p.read_text()) for p in ann.glob('client_*_ledger.json')}
    records = {int(p.stem.split('_')[1]): [json.loads(l) for l in p.read_text().splitlines()]
               for p in ann.glob('client_*_adaptive.jsonl')}
    return ledgers, records


@pytest.fixture(scope='module')
def natural(tmp_path_factory):
    t = tmp_path_factory.mktemp('adaptive-natural')
    return (t, *_run(t, 'natural'))


@pytest.fixture(scope='module')
def forced(tmp_path_factory):
    t = tmp_path_factory.mktemp('adaptive-forced')
    return (t, *_run(t, 'force'))


def _per_round(entries):
    out = {}
    for e in entries.values():
        out[e[1]] = out.get(e[1], 0) + 1
    return out


def test_end_to_end_the_caps_hold_and_scarce_labels_train_only(natural):
    tmp, ledgers, records = natural
    started = json.loads((tmp/'arrival'/'started.json').read_text())
    assert records and ledgers
    purposes = {e[6] for led in ledgers.values() for e in led.values()}
    assert {'scarce_explore', 'ranked'} <= purposes, purposes
    for led in ledgers.values():
        assert max(_per_round(led).values()) <= 800 and len(led) <= 14500
        for e in led.values():
            if e[6] in ('scarce_explore', 'ranked'):
                assert e[3] == 'train' and e[8] >= 0, e     # training only; field 8 is the requested class
    for recs in records.values():
        for r in recs:
            assert sum(r['parts']) == r['room'] and (r['parts'][1] == 0) == (not r['scarce'])


def test_end_to_end_replay_is_recorded_and_aggregation_counts_real_rows(natural):
    tmp, _, _ = natural
    reps = [json.loads(p.read_text()) for p in (tmp/'arrival').glob('r??-c?.json')]
    with_replay = [r for r in reps if r.get('replay')]
    assert with_replay, 'replay never fired'
    for r in with_replay:
        extras = sum(r['replay']['extras_by_class'].values())
        assert r['replay']['real_rows'] == r['distinct_fitted']
        assert r['replay']['presentations'] == r['distinct_fitted'] + extras


def test_end_to_end_dropped_candidates_are_not_replaced_and_protection_survives(forced):
    tmp, ledgers, records = forced
    dropped = sum(r['dropped'] for recs in records.values() for r in recs)
    assert dropped > 0, 'the forced taper dropped nothing, so the test says nothing'
    protected_of_tapered = 0
    for cid, recs in records.items():
        led = ledgers[cid]
        for r in recs:
            protected, _, discretionary = r['parts']
            session = r['revealed'].get('session', 0)
            assert session + r['dropped'] <= protected + discretionary, r     # not replaced
            for e in led.values():
                if e[1] == r['round'] and e[7] == 'alarm_session' and e[0] in r['tapered']:
                    protected_of_tapered += 1
    assert protected_of_tapered > 0, 'the protected draw lost the tapered classes as well'
    for led in ledgers.values():
        assert max(_per_round(led).values()) <= 800 and len(led) <= 14500


def test_end_to_end_no_later_draw_buys_a_dropped_candidate(forced):
    """By row identity: no row the taper dropped in a round is labelled in that round, by the
    backlog's draw or any other, and the exclusion lasts that round only."""
    tmp, ledgers, records = forced
    dropped_total, later = 0, 0
    for cid, recs in records.items():
        led = ledgers[cid]
        for r in recs:
            rows = r['dropped_rows']
            assert len(rows) == r['dropped'] == sum(r['dropped_by_class'].values())
            dropped_total += len(rows)
            bought = [i for i in rows if str(i) in led and led[str(i)][1] == r['round']]
            assert not bought, (cid, r['round'], bought[:10])
            later += sum(1 for i in rows if str(i) in led and led[str(i)][1] > r['round'])
    assert dropped_total > 0, 'the forced taper dropped nothing, so the test says nothing'
    assert later > 0, 'no dropped candidate was labelled in a later round, so eligibility is untested'


def test_end_to_end_exploratory_labels_come_from_the_whole_lookback(natural):
    """End to end: the presentation rounds the exploratory draw records lie within
    the lookback and account for every exploratory label of the round."""
    tmp, ledgers, records = natural
    L = int(yaml.safe_load((tmp/'arrival'/'config.yaml').read_text())['annotation']['sessions']['lookback'])
    total, retained = 0, 0
    for cid, recs in records.items():
        for r in recs:
            got = {int(k): v for k, v in r['explore_from_round'].items()}
            n = sum(1 for e in ledgers[cid].values() if e[1] == r['round'] and e[6] == 'scarce_explore')
            assert sum(got.values()) == n, (cid, r['round'], got, n)
            assert all(r['round'] - L <= p <= r['round'] for p in got), (r['round'], got)
            total += n
            retained += sum(v for p, v in got.items() if p < r['round'])
    assert total > 0 and retained > 0, (total, retained)


