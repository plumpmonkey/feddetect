"""The chronological full-label reference, matched to the method arm.

Each test pins one requirement: the same initial outputs and learner state,
expansion through the method's implementation before a class's first eligible fit with
existing weights preserved, next-round release of exactly the presented traffic, and
labels recorded apart from training presentations. The fixture run takes about a minute.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import observation_fixture as of
import run_observation_chronological as chronological

FINAL = of.FIXTURE_DESIGN['final_round']
T0 = of.FIXTURE_DESIGN['initial_training_rounds']
LAG = of.FIXTURE_DESIGN['label_release_lag']
M = of.FIXTURE_DESIGN['observation_intervals']
W = of.FIXTURE_DESIGN['window_size']
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope='module')
def fx(tmp_path_factory):
    return of.build_fixture(tmp_path_factory.mktemp('chrono'), seed=42)


@pytest.fixture(scope='module')
def run(fx, tmp_path_factory):
    """The whole reference on the fixture, in its own process. TensorFlow's log handler in
    this one is bound at collection to a pytest capture stream, and the expanding head's
    retracing warning would be written to it after pytest has closed it; a real run has
    no such stream, and the preflight enters the runner in-process separately."""
    out = tmp_path_factory.mktemp('chrono-run')/'run'
    script = (
        'import sys; from pathlib import Path\n'
        f'sys.path.insert(0, {str(ROOT)!r})\n'
        'import observation_fixture as of, run_observation_chronological as ch\n'
        f'with of.fixture_source(Path({str(fx.export)!r})):\n'
        f'    ch.run(Path({str(fx.data)!r}), Path({str(out)!r}), seed=42, workers=1)\n')
    done = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]
    return out


def _roles(fx, cid):
    with np.load(fx.data/f'roles{cid}.npz') as r:
        return {k: r[k].copy() for k in ('fit', 'cal', 'val', 'windows')}


# ------------------------------------------------------------------ release
def test_release_is_next_round_and_only_the_presented_traffic(fx):
    for cid in range(len(fx.manifest['clients'])):
        roles = _roles(fx, cid)
        y = np.load(fx.data/f'y{cid}.npy', mmap_mode='r')
        presented = roles['windows'].ravel()
        unpresented = np.setdiff1d(np.arange(len(y)), np.concatenate(
            (roles['fit'], roles['cal'], roles['val'], presented)))
        assert unpresented.size, 'the fixture must own rows no window presents, or this test says nothing'
        for rd in range(0, FINAL+2):
            rows, n, stream = chronological.client_rows(roles['fit'], roles['windows'], rd, T0, LAG)
            assert n == max(0, min(M, rd-T0-LAG))
            # window m is presented in round m+T0 and fittable from m+T0+LAG
            assert set(rows.tolist()) == set(roles['fit'].tolist()) | set(roles['windows'][:n].ravel().tolist())
            assert np.array_equal(stream, roles['windows'][:n].ravel())
            assert not np.isin(rows, roles['windows'][n:].ravel()).any(), 'a future window was fitted'
            assert not np.isin(rows, unpresented).any(), 'an owned but unpresented row was fitted'
            assert not np.isin(rows, np.concatenate((roles['cal'], roles['val']))).any()


def test_a_window_is_not_fittable_in_the_round_it_is_presented(fx):
    roles = _roles(fx, 0)
    for m in range(1, M+1):
        presented_round = m+T0
        _, n_then, _ = chronological.client_rows(roles['fit'], roles['windows'], presented_round, T0, LAG)
        _, n_next, _ = chronological.client_rows(roles['fit'], roles['windows'], presented_round+LAG, T0, LAG)
        assert n_then == m-1 and n_next == m


def test_the_first_eligible_round_of_each_class(fx):
    first = chronological.first_eligible_rounds(fx.data, len(fx.manifest['clients']), T0, LAG, FINAL)
    onsets = {a['class']: a['onset'] for a in of.FIXTURE_DESIGN['arrivals']}
    want = {c: 1 for c in of.FIXTURE_DESIGN['initial_classes']}
    want.update({c: m+T0+LAG for c, m in onsets.items()})
    assert first == dict(sorted(want.items()))


# ------------------------------------------------------------------ the head
def test_the_initial_learner_is_the_method_arm_s(fx):
    from model import load_model
    from seeding import seed_everything
    ours = chronological.initial_model(42, [0, 1, 7]).get_weights()
    seed_everything(42)       # run_observation_annotated._run, verbatim
    theirs = load_model(46, 3, .001, has_other_class=False).get_weights()
    assert len(ours) == len(theirs) and all(np.array_equal(a, b) for a, b in zip(ours, theirs))
    assert ours[-1].shape == (3,)
    other = chronological.initial_model(43, [0, 1, 7]).get_weights()
    assert not np.array_equal(ours[0], other[0]), 'the seed does not reach the initial learner'


def _manager():
    import logging
    from model_expansion import ModelExpansionManager
    return ModelExpansionManager(logging.getLogger('test-expansion'))


def test_expansion_preserves_every_weight_and_appends_in_learning_order():
    from knowledge import ClientKnowledgeState
    model = chronological.initial_model(42, [0, 1, 7])
    before = [np.array(w) for w in model.get_weights()]
    knowledge = ClientKnowledgeState([0, 1, 7], 8, has_other_class=False)
    model, events = chronological.expand_head(model, knowledge, [4, 2], 42, _manager())
    after = model.get_weights()
    assert events == [{'class': 4, 'neuron': 3}, {'class': 2, 'neuron': 4}]
    assert {c: knowledge.get_model_class(c) for c in (0, 1, 7, 4, 2)} == {0: 0, 1: 1, 7: 2, 4: 3, 2: 4}
    for a, b in zip(before[:-2], after[:-2]):
        assert np.array_equal(a, b)
    assert np.array_equal(after[-2][:, :3], before[-2]) and np.array_equal(after[-1][:3], before[-1])
    assert after[-2].shape == (25, 5) and np.abs(after[-2][:, 3:]).sum() > 0


def test_expansion_is_the_method_s_confirmation_sequence():
    """`run_observation_annotated.confirm_classes`: seed once, then expand per class."""
    from knowledge import ClientKnowledgeState
    from seeding import seed_everything
    ours, _ = chronological.expand_head(chronological.initial_model(42, [0, 1, 7]),
                                        ClientKnowledgeState([0, 1, 7], 8, has_other_class=False),
                                        [2, 4], 42, _manager())
    model = chronological.initial_model(42, [0, 1, 7])
    manager = _manager()
    seed_everything(42)
    for _ in (2, 4):
        model, result = manager.expand_model_for_new_threat(
            current_model=model, new_threat_class=model.output_shape[-1], num_features=46,
            learning_rate=.001, strategy='glorot_uniform')
        assert result.success
    assert all(np.array_equal(a, b) for a, b in zip(ours.get_weights(), model.get_weights()))


# ------------------------------------------------------------------ the run
def test_the_run_starts_at_the_initial_head_and_expands_before_each_first_fit(fx, run):
    started = json.loads((run/'started.json').read_text())
    complete = json.loads((run/'complete.json').read_text())
    assert started['initial_classes'] == [0, 1, 7] and started['head'].startswith('expanding')
    onsets = {a['class']: a['onset'] for a in of.FIXTURE_DESIGN['arrivals']}
    first = {c: m+T0+LAG for c, m in onsets.items()}
    assert complete['expansions'] == [{'round': first[2], 'class': 2, 'neuron': 3},
                                      {'round': first[4], 'class': 4, 'neuron': 4}]
    for rd in range(1, FINAL+1):
        width = 3 + sum(r <= rd for r in first.values())
        with np.load(run/f'r{rd:02d}-aggregate.npz') as z:
            assert z[z.files[-1]].shape == (width,)
        agg = json.loads((run/f'r{rd:02d}-aggregate.json').read_text())
        assert agg['head_width'] == width
        # a class with no output has an all-zero prediction column and keeps its row
        cm = np.asarray(agg['confusion'])
        assert cm.shape == (8, 8) and agg['confusion_columns'] == [f'class{i}' for i in range(8)]
        for cls, r in first.items():
            if rd < r:
                assert cm[:, cls].sum() == 0
        for cid in range(len(fx.manifest['clients'])):
            rep = json.loads((run/f'r{rd:02d}-c{cid}.json').read_text())
            assert rep['head_width'] == width
            for cls, r in first.items():
                # nothing of the class is fitted before its output exists, and it is
                # fitted in the very round the output appears where the client holds it
                if rd < r:
                    assert rep['fitted_by_class'][cls] == 0


def test_labels_are_recorded_apart_from_training_presentations(fx, run):
    K = len(fx.manifest['clients'])
    complete = json.loads((run/'complete.json').read_text())
    presentations = 0
    for cid in range(K):
        roles = _roles(fx, cid)
        previous = shown_before = 0
        for rd in range(1, FINAL+1):
            rep = json.loads((run/f'r{rd:02d}-c{cid}.json').read_text())
            rows, n, stream = chronological.client_rows(roles['fit'], roles['windows'], rd, T0, LAG)
            shown = max(0, min(M, rd-T0))          # window m is presented in round m + T0
            assert rep['fitted_rows_sha256'] == chronological.rows_digest(rows)
            assert rep['historical_rows'] == len(roles['fit'])
            # supplied when presented; released for fitting one lag later
            assert rep['stream_labels_supplied'] == shown*W
            assert rep['stream_labels_supplied_new'] == (shown-shown_before)*W
            assert rep['stream_labels_released'] == n*W == stream.size
            assert rep['stream_labels_released_new'] == (n-previous)*W
            assert rep['stream_labels_supplied'] - rep['stream_labels_released'] == (shown-n)*W
            assert rep['distinct_fitted'] == rep['historical_rows'] + rep['stream_labels_released']
            assert rep['training_presentations'] == rep['distinct_fitted']
            presentations += rep['training_presentations']
            previous, shown_before = n, shown
        # the last presentation round: every label is supplied, one window not yet released
        last = json.loads((run/f'r{T0+M:02d}-c{cid}.json').read_text())
        assert last['stream_labels_supplied'] == M*W and last['stream_labels_released'] == (M-LAG)*W
    labels = complete['labels']
    assert labels['stream_labels_supplied'] == K*M*W
    assert labels['stream_labels_supplied_by_client'] == [M*W]*K
    # a label is supplied once; its row is presented again in every later round
    assert labels['training_presentations'] == presentations > labels['stream_labels_supplied']


def test_the_round_order_is_the_corpus_s_not_the_production_default(fx):
    """`stream_design` takes the initial-training length and the release lag from the
    manifest rather than the production design, so the fixture's windows (1 initial round)
    are released on the fixture's own schedule."""
    design = chronological.stream_design(fx.manifest)
    assert (design['initial_training_rounds'], design['label_release_lag']) == (T0, LAG)
    assert (T0, LAG) != (3, 1), 'the fixture must differ from production for this to test anything'


def test_labels_are_counted_when_supplied_on_the_production_schedule():
    """Labels are counted when supplied, not when they become fittable: at round 29 of the
    26-window schedule a client has been supplied 468,000, where counting at release would
    give 450,000."""
    t0, lag, M, W = 3, 1, 26, 18000
    assert chronological.presented_windows(29, t0, M)*W == 468000
    assert max(0, min(M, 29-t0-lag))*W == 450000
    assert [chronological.presented_windows(r, t0, M) for r in (3, 4, 28, 29, 30, 57)] == [0, 1, 25, 26, 26, 26]
