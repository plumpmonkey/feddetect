"""
The lifecycle functions client._annotation_round calls. These cover the parts of the round that are decided without a model: settings
parsing, the budget allocation and its redistribution, the use assigned at reveal, the
four draws and what they exclude, the eligibility of a class for a candidate version,
and the training set.

    python -m pytest tests/test_lifecycle_module.py
"""
import numpy as np
import pytest

from annotation import AnnotationLedger, DetectorVersion, ReferenceStats, route_numpy
from lifecycle import (LifecycleSettings, StreamSettings, assign_uses, audit_draw, audit_pool,
                       candidate_draw, eligible_new_classes, learning_draw,
                       refresh_provisional_baselines, regional_draw, training_indices)


def ledger_at(tmp_path, name='l.json'):
    return AnnotationLedger(str(tmp_path / name))


def weights(rng, n_out):
    return [rng.normal(size=(46, 50)).astype(np.float32), np.zeros(50, np.float32),
            rng.normal(size=(50, 25)).astype(np.float32), np.zeros(25, np.float32),
            rng.normal(size=(25, n_out)).astype(np.float32), np.zeros(n_out, np.float32)]


# ----------------------------------------------------------------------------- settings
def test_settings_read_the_configured_values_and_fall_back_otherwise():
    st = LifecycleSettings.from_config({'budget_per_client': 40, 'fpr': 0.05,
                                        'val_draw': 6, 'investigation_cap': 30})
    assert st.budget_per_client == 40 and st.fpr == 0.05
    assert st.val_draw == 6 and st.investigation_cap == 30
    assert st.total_budget == 1000 and st.min_region == 25          # untouched defaults
    assert st.audit_draw == 20 and st.min_local_val == 10


def test_the_two_allocator_configurations_read_from_the_annotation_block():
    measurement = LifecycleSettings.from_config({})
    assert measurement.validation_trigger == 'routine' and measurement.evidence_mode is True
    operating = LifecycleSettings.from_config({'validation_trigger': 'exception', 'evidence_mode': 'off'})
    assert operating.validation_trigger == 'exception' and operating.evidence_mode is False


def test_new_class_repeat_never_drops_below_one():
    assert LifecycleSettings.from_config({'new_class_repeat': 0}).new_class_repeat == 1


def test_monitoring_clock_starts_after_the_initial_training_rounds():
    stream = StreamSettings.from_config({'initial_training_rounds': 3,
                                         'arrivals': {'5': {'2': 0.057}}})
    assert stream.monitoring_round(3) == 0 and stream.monitoring_round(4) == 1
    assert stream.arrivals == {5: {2: 0.057}}


# ----------------------------------------------------------------------------- uses
def test_candidate_and_regional_labels_have_a_fixed_use():
    rng = np.random.default_rng(0)
    assert assign_uses('train', 3, rng, 0.2, 0.2) == ['train'] * 3
    assert assign_uses('cal', 3, rng, 0.2, 0.2) == ['cal'] * 3
    assert assign_uses('val', 3, rng, 0.2, 0.2) == ['val'] * 3
    assert assign_uses('split', 0, rng, 0.2, 0.2) == []


def test_audit_and_learning_labels_split_into_validation_calibration_and_fitting():
    uses = assign_uses('split', 4000, np.random.default_rng(1), 0.2, 0.2)
    share = {u: uses.count(u) / len(uses) for u in ('val', 'cal', 'fit')}
    assert abs(share['val'] - 0.2) < 0.02 and abs(share['cal'] - 0.2) < 0.02
    assert abs(share['fit'] - 0.6) < 0.02


# ----------------------------------------------------------------------------- draws
def test_the_audit_draw_is_from_the_window_and_never_repeats_a_label(tmp_path):
    ledger = ledger_at(tmp_path)
    window = np.arange(100, 200)
    ledger.add(np.arange(100, 190), np.zeros(90, dtype=np.int64), 1, 'audit', ['fit'] * 90)
    chosen = audit_draw(window, ledger, 20, np.random.default_rng(0))
    assert len(chosen) == 10 and set(chosen.tolist()) == set(range(190, 200))
    assert len(audit_draw(np.empty(0, dtype=np.int64), ledger, 20, np.random.default_rng(0))) == 0
    assert len(audit_draw(window, ledger, 0, np.random.default_rng(0))) == 0


def test_the_regional_draw_stays_inside_the_regions_that_need_calibration(tmp_path):
    ledger = ledger_at(tmp_path)
    window = np.array([7, 3, 11, 5, 9, 1])                 # deliberately unsorted
    region = np.array([0, 1, 2, 1, 0, 2])
    chosen, regions_of = regional_draw(window, region, [1, 2], ledger, 10, np.random.default_rng(0))
    assert set(chosen.tolist()) == {3, 11, 5, 1}
    for i, r in zip(chosen.tolist(), regions_of.tolist()):
        assert r == region[window.tolist().index(i)]


def test_the_regional_draw_reports_nothing_when_no_region_needs_calibration(tmp_path):
    ledger = ledger_at(tmp_path)
    chosen, regions_of = regional_draw(np.array([1, 2]), np.array([0, 0]), [3], ledger, 5,
                                       np.random.default_rng(0))
    assert len(chosen) == 0 and regions_of is None


def test_the_candidate_draw_returns_backlog_indices():
    idx = np.array([4, 5, 6, 7, 8])
    scores = np.array([9.0, 1.0, 8.0, 0.5, 7.0])
    chosen = candidate_draw(idx, scores, 2, np.random.default_rng(0), pool_factor=1)
    assert len(chosen) == 2 and set(chosen.tolist()) <= {4, 6}     # the top pool_factor * budget
    assert len(candidate_draw(np.empty(0, dtype=np.int64), np.empty(0), 5,
                              np.random.default_rng(0), 3)) == 0


def test_the_learning_draw_takes_only_events_the_classifier_predicts_as_a_learning_class(tmp_path):
    rng = np.random.default_rng(3)
    feats = rng.normal(size=(400, 46)).astype(np.float32)
    w = weights(rng, 4)
    class_of_neuron = {1: 0, 2: 1, 3: 2}
    window = np.arange(0, 300)
    pred = route_numpy(w, feats[window], class_of_neuron)
    ledger = ledger_at(tmp_path)
    chosen, predicted = learning_draw(window, np.empty(0, dtype=np.int64), ledger, feats, w,
                                      class_of_neuron, [2], 15, np.random.default_rng(0))
    assert len(chosen) > 0
    assert set(route_numpy(w, feats[chosen], class_of_neuron).tolist()) == {2}
    assert set(chosen.tolist()) <= set(window[pred == 2].tolist())
    assert predicted.tolist() == [2] * len(chosen)          # the target recorded at selection
    empty, empty_pred = learning_draw(window, np.empty(0, dtype=np.int64), ledger, feats, w,
                                      class_of_neuron, [], 15, np.random.default_rng(0))
    assert len(empty) == 0 and len(empty_pred) == 0


def test_the_learning_draw_records_the_predicted_class_of_each_event(tmp_path):
    rng = np.random.default_rng(3)
    feats = rng.normal(size=(400, 46)).astype(np.float32)
    w = weights(rng, 4)
    class_of_neuron = {1: 0, 2: 1, 3: 2}
    window = np.arange(0, 300)
    ledger = ledger_at(tmp_path)
    chosen, predicted = learning_draw(window, np.empty(0, dtype=np.int64), ledger, feats, w,
                                      class_of_neuron, [1, 2], 40, np.random.default_rng(0))
    # two classes in their learning window at once: one target for the whole draw would
    # lose which class each label was sought for
    assert set(predicted.tolist()) == {1, 2}
    assert predicted.tolist() == route_numpy(w, feats[chosen], class_of_neuron).tolist()


# ----------------------------------------------------------------------------- baselines
def small_version(feats, y, classes, weights_, neuron_class, null):
    ref = ReferenceStats(0.05).fit(feats, y, classes)
    ref.calibrate(feats, 0.01)
    return DetectorVersion(0, ref, weights_, 1.0, null, 1, ref.classes, neuron_class)


def test_only_unsupported_regions_gain_a_provisional_baseline(tmp_path):
    rng = np.random.default_rng(5)
    feats = np.concatenate([rng.normal(0.0, 1.0, size=(300, 46)),
                            rng.normal(6.0, 1.0, size=(300, 46))]).astype(np.float32)
    y = np.array([0] * 300 + [1] * 300, dtype=np.int64)
    w = weights(rng, 3)
    neuron_class = {1: 0, 2: 1}
    null = {0: {'n': 30, 'mu_rate': 0.01, 'sd_rate': 0.002, 'mu_mmd': 0.1, 'sd_mmd': 0.01},
            1: {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan'),
                'mu_mmd': float('nan'), 'sd_mmd': float('nan')},
            -1: {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan'),
                 'mu_mmd': float('nan'), 'sd_mmd': float('nan')}}
    version = small_version(feats, y, [0, 1], w, neuron_class, null)
    ledger = ledger_at(tmp_path)
    idx = np.arange(0, 600)
    ledger.add(idx, y[idx], 1, 'audit', ['cal'] * len(idx))
    changed = refresh_provisional_baselines(version, feats, ledger, min_region_audit=15)
    assert 0 not in changed                                   # already supported
    for r in changed:
        assert version.null[r]['provisional'] is True and version.null[r]['cal_n'] >= 15
    assert set(changed) <= {1, -1}


def test_the_audit_pool_excludes_labels_of_classes_the_version_does_not_know(tmp_path):
    rng = np.random.default_rng(6)
    feats = rng.normal(size=(60, 46)).astype(np.float32)
    y = np.array([0] * 20 + [1] * 20 + [4] * 20, dtype=np.int64)
    version = small_version(feats[:40], y[:40], [0, 1], weights(rng, 3), {1: 0, 2: 1}, {})
    ledger = ledger_at(tmp_path)
    ledger.add(np.arange(60), y, 1, 'audit', ['cal'] * 60)
    pool = audit_pool(ledger, version)
    assert set(y[pool].tolist()) == {0, 1}                    # class 4 is not confirmed


# ----------------------------------------------------------------------------- gates
def test_a_class_is_eligible_only_on_enough_reference_fitting_labels(tmp_path):
    version = DetectorVersion.__new__(DetectorVersion)
    version.known = [0, 1]
    version.revisions = {}
    ledger = ledger_at(tmp_path)
    ledger.add(np.arange(0, 12), np.full(12, 2), 5, 'candidate', ['fit'] * 12)
    ledger.add(np.arange(20, 40), np.full(20, 4), 5, 'audit', ['fit'] * 20)
    ledger.add(np.arange(40, 60), np.full(20, 4), 5, 'audit', ['val'] * 20)   # validation does not count
    ledger.add(np.arange(60, 100), np.full(40, 1), 5, 'audit', ['fit'] * 40)  # already in the version
    assert eligible_new_classes(ledger, version, [0, 1, 2, 4], 12) == [2, 4]
    assert eligible_new_classes(ledger, version, [0, 1, 2, 4], 20) == [4]
    assert eligible_new_classes(ledger, version, [0, 1, 2, 4], 30) == []


def test_a_shared_reference_with_enough_local_evidence_is_eligible_for_local_takeover(tmp_path):
    from annotation import ReferenceRevision
    version = DetectorVersion.__new__(DetectorVersion)
    version.known = [0, 1, 2, 4]
    version.revisions = {0: ReferenceRevision(0, 'historical', 0),
                         2: ReferenceRevision(2, 'shared', 1, published_round=6),
                         4: ReferenceRevision(4, 'local', 2)}
    ledger = ledger_at(tmp_path)
    ledger.add(np.arange(0, 40), np.full(40, 2), 8, 'audit', ['fit'] * 40)   # shared, enough own evidence
    ledger.add(np.arange(40, 80), np.full(40, 4), 8, 'audit', ['fit'] * 40)  # already local
    ledger.add(np.arange(80, 120), np.full(40, 0), 8, 'audit', ['fit'] * 40)  # historical
    # only the shared class is offered for takeover; a local or historical reference is not
    assert eligible_new_classes(ledger, version, [0, 1, 2, 4], 30) == [2]
    assert eligible_new_classes(ledger, version, [0, 1, 2, 4], 60) == []


# ----------------------------------------------------------------------------- training
def test_the_training_set_takes_only_uses_that_allow_training(tmp_path):
    y = np.zeros(200, dtype=np.int64)
    y[50:100] = 2
    y[100:150] = 4          # confirmed nowhere: never trainable
    ledger = ledger_at(tmp_path)
    ledger.add(np.arange(0, 20), y[0:20], 4, 'audit', ['fit'] * 20)
    ledger.add(np.arange(20, 30), y[20:30], 4, 'audit', ['val'] * 10)
    ledger.add(np.arange(30, 40), y[30:40], 4, 'audit', ['cal'] * 10)
    ledger.add(np.arange(50, 70), y[50:70], 4, 'candidate', ['train'] * 20)
    ledger.add(np.arange(100, 120), y[100:120], 4, 'candidate', ['train'] * 20)
    fit_idx = np.arange(180, 200)
    train_idx, usable = training_indices(ledger, fit_idx, y, known=[0, 2], in_learning=[2],
                                         new_class_repeat=1)
    assert set(usable.tolist()) == set(range(0, 20)) | set(range(50, 70))
    assert len(train_idx) == len(fit_idx) + len(usable)
    assert 100 not in train_idx.tolist()


def test_the_learning_repeat_duplicates_only_the_classes_in_their_learning_window(tmp_path):
    y = np.zeros(100, dtype=np.int64)
    y[10:30] = 2
    ledger = ledger_at(tmp_path)
    ledger.add(np.arange(0, 30), y[0:30], 4, 'audit', ['fit'] * 30)
    fit_idx = np.arange(50, 60)
    once, _ = training_indices(ledger, fit_idx, y, [0, 2], [2], 1)
    twice, _ = training_indices(ledger, fit_idx, y, [0, 2], [2], 3)
    assert len(twice) - len(once) == 2 * 20
    assert int((y[twice] == 2).sum()) == 3 * 20 and int((y[twice] == 0).sum()) == int((y[once] == 0).sum())


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
