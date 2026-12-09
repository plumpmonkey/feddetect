"""
The snapshot store and fallback selection: accepted
versions kept immutably under their own identifier, the version in service named by a
pointer, reference revisions identified by class, source and the version that introduced
them, and the fallback chosen by revision with version 0 exempt.

    python -m pytest tests/test_lifecycle_snapshots.py
"""
import json
import os

import numpy as np
import pytest

from annotation import (DetectorVersion, ReferenceRevision, ReferenceStats, SnapshotConflict,
                        SnapshotPointerError, SnapshotStore)
from lifecycle import (Fallback, carry_revisions, initial_revisions, revised_classes,
                       rollback_target, select_fallback)


def reference(seed=0, classes=(0, 1)):
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.normal(3.0 * c, 1.0, size=(80, 46)) for c in classes])
    y = np.concatenate([np.full(80, c) for c in classes]).astype(np.int64)
    ref = ReferenceStats(0.05).fit(X, y, list(classes))
    ref.calibrate(X, 0.01)
    return ref


def version(number, seed=0, classes=(0, 1), revisions=None, created_round=1, gamma=1.0):
    rng = np.random.default_rng(seed + 500)
    weights = [rng.normal(size=(46, 50)).astype(np.float32), np.zeros(50, np.float32),
               rng.normal(size=(50, 25)).astype(np.float32), np.zeros(25, np.float32),
               rng.normal(size=(25, 3)).astype(np.float32), np.zeros(3, np.float32)]
    null = {c: {'n': 30, 'mu_rate': 0.01, 'sd_rate': 0.002, 'mu_mmd': 0.1, 'sd_mmd': 0.01}
            for c in classes}
    null[-1] = {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan'),
                'mu_mmd': float('nan'), 'sd_mmd': float('nan')}
    return DetectorVersion(number, reference(seed, classes), weights, gamma, null, created_round,
                           list(classes), {i + 1: c for i, c in enumerate(classes)},
                           revisions=revisions or initial_revisions(classes))


# ----------------------------------------------------------------------------- revisions
def test_a_revision_is_named_by_class_source_and_the_version_that_introduced_it():
    assert ReferenceRevision(2, 'historical', 0).revision_id == 'c2:historical:v0'
    assert ReferenceRevision(2, 'local', 3).revision_id == 'c2:local:v3'
    assert ReferenceRevision(2, 'shared', 3, published_round=7).revision_id == 'c2:shared@r7:v3'


def test_two_publications_of_one_class_are_separate_revisions():
    first = ReferenceRevision(2, 'shared', 3, published_round=7)
    second = ReferenceRevision(2, 'shared', 5, published_round=9)
    assert first.revision_id != second.revision_id
    assert first.as_dict()['published_round'] == 7


def test_carried_references_keep_their_revision_and_added_ones_get_a_new_one():
    v0 = version(0, classes=(0, 1))
    carried = carry_revisions(v0, [2], 1, 'local')
    assert carried[0].revision_id == 'c0:historical:v0'          # unchanged across the version
    assert carried[1].revision_id == 'c1:historical:v0'
    assert carried[2].revision_id == 'c2:local:v1'
    assert v0.revisions == initial_revisions([0, 1])             # the previous version is untouched


def test_a_local_reference_taking_over_from_a_shared_one_is_a_new_revision():
    shared = carry_revisions(version(0, classes=(0, 1)), [2], 1, 'shared', published_round=6)
    assert shared[2].revision_id == 'c2:shared@r6:v1'
    v1 = version(1, classes=(0, 1, 2), revisions=shared)
    local = carry_revisions(v1, [2], 2, 'local')
    assert local[2].revision_id == 'c2:local:v2' and local[0].revision_id == 'c0:historical:v0'


# ----------------------------------------------------------------------------- the store
def test_a_snapshot_survives_later_versions_unchanged(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, seed=1, classes=(0, 1))
    store.save(v0)
    before = open(store.path(0), 'rb').read()
    store.save(version(1, seed=2, classes=(0, 1, 2), created_round=5,
                       revisions=carry_revisions(v0, [2], 1, 'local')))
    assert open(store.path(0), 'rb').read() == before
    assert store.numbers() == [0, 1]
    back = store.load(0)
    assert back.version_id == v0.version_id and back.known == v0.known
    assert np.allclose(back.ref.means[0], v0.ref.means[0])


def test_saving_the_same_version_twice_changes_nothing(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, seed=1)
    assert store.save(v0) == store.save(v0) == v0.version_id
    assert store.numbers() == [0]


def test_a_different_detector_under_the_same_number_is_refused(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    store.save(version(0, seed=1))
    with pytest.raises(SnapshotConflict):
        store.save(version(0, seed=2))


def test_the_baselines_are_kept_beside_the_snapshot_and_never_rewrite_it(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, seed=1)
    store.save(v0)
    frozen = open(store.path(0), 'rb').read()
    v0.null[-1].update({'provisional': True, 'cal_n': 40, 'cal_flags': 3})
    store.save_baselines(v0)
    assert open(store.path(0), 'rb').read() == frozen
    back = store.load(0)
    assert back.null[-1]['cal_n'] == 40 and back.null[-1]['provisional'] is True
    assert back.null[0]['mu_rate'] == 0.01                    # the calibration null is intact


def test_a_snapshot_file_holds_no_baseline_of_its_own(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, seed=1)
    v0.null[-1].update({'provisional': True, 'cal_n': 40, 'cal_flags': 3})
    store.save(v0)
    assert 'provisional' not in DetectorVersion.load(store.path(0)).null[-1]


def test_the_pointer_names_the_version_in_service(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    cstate = {'next_check': {}}
    assert store.active(cstate) is None
    v0 = version(0, seed=1)
    store.save(v0)
    store.set_active(cstate, v0)
    assert cstate['active_version'] == 0 and cstate['active_version_id'] == v0.version_id
    v1 = version(1, seed=2, classes=(0, 1, 2), revisions=carry_revisions(v0, [2], 1, 'local'))
    store.save(v1)
    store.set_active(cstate, v1)
    assert store.active(cstate).number == 1
    store.set_active(cstate, v0)                              # a rollback moves both, never the number alone
    assert store.active(cstate).number == 0
    assert cstate['active_version_id'] == v0.version_id


def test_the_index_records_every_snapshot_with_its_revisions(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, seed=1)
    store.save(v0)
    store.save(version(1, seed=2, classes=(0, 1, 2), revisions=carry_revisions(v0, [2], 1, 'local')))
    idx = json.load(open(os.path.join(store.dir, 'index.json')))
    assert set(idx) == {'0', '1'}
    assert idx['1']['revisions'] == ['c0:historical:v0', 'c1:historical:v0', 'c2:local:v1']
    assert store.revisions_by_version()[0] == ['c0:historical:v0', 'c1:historical:v0']
    detail = {d['cls']: d for d in idx['1']['revision_detail']}
    assert detail[2]['source'] == 'local' and detail[2]['introduced_in'] == 1


# ----------------------------------------------------------------------------- fallback
BY_VERSION = {
    0: ['c0:historical:v0', 'c1:historical:v0'],
    1: ['c0:historical:v0', 'c1:historical:v0', 'c2:shared@r6:v1'],
    2: ['c0:historical:v0', 'c1:historical:v0', 'c2:shared@r6:v1', 'c4:local:v2'],
    3: ['c0:historical:v0', 'c1:historical:v0', 'c2:local:v3', 'c4:local:v2'],
}


def test_the_fallback_is_the_newest_snapshot_without_the_rejected_revision():
    assert select_fallback(BY_VERSION, {'c4:local:v2'}, active=3) == 1
    assert select_fallback(BY_VERSION, {'c2:shared@r6:v1'}, active=2) == 0


def test_a_snapshot_holding_an_earlier_revision_of_the_same_class_is_a_valid_fallback():
    # v3 replaced the shared reference for class 2 with a local one; rejecting the local
    # revision falls back to v2, which still holds the shared revision of the same class
    assert select_fallback(BY_VERSION, {'c2:local:v3'}, active=3) == 2


def test_snapshots_above_the_version_in_service_are_never_chosen():
    assert select_fallback(BY_VERSION, {'c4:local:v2'}, active=1) == 1
    assert select_fallback(BY_VERSION, {'c2:shared@r6:v1'}, active=1) == 0


def test_a_revision_rejected_earlier_keeps_its_snapshots_out_of_reach():
    # class 2's shared reference failed at v1 and class 4's local one fails now: v1 and v2
    # both hold a rejected revision, so the fallback is v0
    assert select_fallback(BY_VERSION, {'c2:shared@r6:v1', 'c4:local:v2'}, active=3) == 0


def test_no_qualifying_snapshot_gives_none():
    assert select_fallback(BY_VERSION, {'c0:historical:v0'}, active=3) is None
    assert select_fallback({}, {'c2:local:v3'}, active=3) is None


def test_version_zero_is_never_rolled_back():
    out = rollback_target(BY_VERSION, ReferenceRevision(0, 'historical', 0), rejected=set(), active=3)
    assert out == Fallback(version=None, rolled_back=False, reason='version_0_exempt', blacklist=False)


def test_a_rejected_revision_rolls_back_to_the_snapshot_that_excludes_it():
    out = rollback_target(BY_VERSION, ReferenceRevision(4, 'local', 2), rejected=set(), active=3)
    assert out.rolled_back is True and out.version == 1 and out.reason == 'snapshot'


def test_rollback_accounts_for_revisions_rejected_before_this_one():
    out = rollback_target(BY_VERSION, ReferenceRevision(4, 'local', 2),
                          rejected={'c2:shared@r6:v1'}, active=3)
    assert out.version == 0 and out.rolled_back is True


def test_no_snapshot_qualifies_and_the_client_does_not_roll_back():
    out = rollback_target({3: BY_VERSION[3]}, ReferenceRevision(2, 'local', 3),
                          rejected=set(), active=3)
    assert out == Fallback(version=None, rolled_back=False, reason='no_snapshot', blacklist=True)



# ----------------------------------------------------------------------------- identity
# Every part of the accepted detector must reach the identifier, or save() accepts a
# different detector under a number it already holds. Each case below changes one part.
def test_the_identifier_covers_every_part_of_the_accepted_detector(tmp_path):
    def altered(change):
        v = version(0, seed=1, classes=(0, 1))
        change(v)
        return v

    def set_weight(v):
        v.weights[0] = v.weights[0] + 1.0

    def set_neurons(v):
        v.neuron_class = {1: 1, 2: 0}

    def set_tied(v):
        v.ref.precision = v.ref.precision * 1.01

    def set_class_precision(v):
        v.ref.class_precision[0] = np.eye(46)

    def set_null(v):
        v.null[0]['mu_rate'] = 0.02

    def set_threshold(v):
        v.ref.threshold = float(v.ref.threshold) + 1e-9      # finer than 12 significant digits

    def set_gamma(v):
        v.gamma = v.gamma * (1 + 1e-12)

    def set_mean(v):
        v.ref.means[0] = v.ref.means[0] + 1e-9

    def set_class_order(v):
        v.ref.classes = list(reversed(v.ref.classes))

    def set_known(v):
        v.known = [0]

    def set_round(v):
        v.created_round = 99

    def set_revision(v):
        v.revisions[0] = ReferenceRevision(0, 'local', 0)

    def set_shrink(v):
        v.ref.shrink = 0.1

    base = version(0, seed=1, classes=(0, 1))
    changes = {'weights': set_weight, 'neuron mapping': set_neurons, 'tied precision': set_tied,
               'class precision': set_class_precision, 'calibration null': set_null,
               'threshold': set_threshold, 'gamma': set_gamma, 'reference mean': set_mean,
               'class order': set_class_order, 'known classes': set_known,
               'created round': set_round, 'revisions': set_revision, 'shrinkage': set_shrink}
    for name, change in changes.items():
        assert altered(change).version_id != base.version_id, f'{name} left the identifier unchanged'


def test_each_altered_component_is_refused_under_the_same_number(tmp_path):
    for i, change in enumerate([lambda v: v.weights.__setitem__(0, v.weights[0] + 1.0),
                                lambda v: setattr(v, 'neuron_class', {1: 1, 2: 0}),
                                lambda v: setattr(v.ref, 'precision', v.ref.precision * 1.01),
                                lambda v: v.ref.class_precision.__setitem__(0, np.eye(46)),
                                lambda v: v.null[0].__setitem__('mu_rate', 0.02),
                                lambda v: setattr(v.ref, 'threshold', float(v.ref.threshold) + 1e-9)]):
        store = SnapshotStore(str(tmp_path / f'c{i}'), 0)
        store.save(version(0, seed=1, classes=(0, 1)))
        other = version(0, seed=1, classes=(0, 1))
        change(other)
        with pytest.raises(SnapshotConflict):
            store.save(other)


def test_the_baseline_overlay_is_the_one_thing_outside_the_identifier():
    v = version(0, seed=1)
    before = v.version_id
    v.null[-1].update({'provisional': True, 'cal_n': 40, 'cal_flags': 3})
    assert v.version_id == before


# ----------------------------------------------------------------------------- a refit reference
def test_a_class_whose_parameters_change_gets_a_new_revision():
    rng = np.random.default_rng(11)
    X = np.concatenate([rng.normal(0.0, 1.0, size=(120, 46)), rng.normal(6.0, 1.0, size=(120, 46))])
    y = np.array([0] * 120 + [1] * 120, dtype=np.int64)
    v1 = version(1, seed=1, classes=(0, 1))
    v1.ref = ReferenceStats(0.05).fit(X, y, [0, 1])
    v1.ref.calibrate(X, 0.01)
    v1.revisions = {0: ReferenceRevision(0, 'historical', 0), 1: ReferenceRevision(1, 'local', 1)}

    same = ReferenceStats(0.05).fit(X, y, [0, 1])              # the same evidence: no revision
    assert revised_classes(v1, same) == []
    carried = carry_revisions(v1, revised_classes(v1, same), 2, 'local')
    assert carried[1].revision_id == 'c1:local:v1'

    # more labels of class 1 arrive and its reference is refit: class 1 is a new revision
    moved = ReferenceStats(0.05).fit(X, y, [0, 1])
    moved.add_class(np.concatenate([X, rng.normal(6.5, 1.0, size=(40, 46))]),
                    np.concatenate([y, np.full(40, 1)]), 1, 0.5)
    assert revised_classes(v1, moved) == [1]
    carried = carry_revisions(v1, revised_classes(v1, moved), 2, 'local')
    assert carried[1].revision_id == 'c1:local:v2'             # not the v1 identity
    assert carried[0].revision_id == 'c0:historical:v0'        # class 0 is untouched


def test_a_changed_tied_precision_revises_every_class():
    v1 = version(1, seed=1, classes=(0, 1))
    candidate = reference(1, (0, 1))
    candidate.precision = candidate.precision * 1.01
    assert revised_classes(v1, candidate) == [0, 1]


def test_a_class_the_candidate_adds_is_always_revised():
    v0 = version(0, seed=1, classes=(0, 1))
    candidate = reference(1, (0, 1))
    candidate.means[2] = np.zeros(46)
    candidate.classes = candidate.classes + [2]
    assert revised_classes(v0, candidate) == [2]


# ----------------------------------------------------------------------------- interrupted write
def test_a_save_interrupted_before_the_index_is_repaired_on_retry(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, seed=1)
    store.save(v0)
    os.remove(store.index_path)                 # the state a run killed between the two writes leaves
    assert store.numbers() == [] and os.path.isfile(store.path(0))
    assert store.save(v0) == v0.version_id      # the retry finds the snapshot and repairs the index
    assert store.numbers() == [0]
    assert store.revisions_by_version()[0] == v0.revision_ids


def test_the_repair_does_not_disturb_the_other_entries(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, seed=1)
    v1 = version(1, seed=2, classes=(0, 1, 2), revisions=carry_revisions(v0, [2], 1, 'local'))
    store.save(v0)
    store.save(v1)
    store.save(v0)
    assert store.numbers() == [0, 1]
    assert store.revisions_by_version()[1] == v1.revision_ids


def test_a_new_version_never_reuses_a_number_after_a_rollback(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    cstate = {}
    v0 = version(0, seed=1)
    store.save(v0)
    store.set_active(cstate, v0)
    assert store.next_number() == 1
    v1 = version(1, seed=2, classes=(0, 1, 2), revisions=carry_revisions(v0, [2], 1, 'local'))
    store.save(v1)
    store.set_active(cstate, v1)
    store.set_active(cstate, v0)                # rolled back: the pointer is 0, the store holds 1
    assert store.active(cstate).number == 0
    assert store.next_number() == 2             # not 1, which already names a different detector


# ----------------------------------------------------------------------------- the pointer
def test_a_pointer_to_a_missing_snapshot_fails_rather_than_starting_again(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, seed=1)
    store.save(v0)
    cstate = {}
    store.set_active(cstate, v0)
    os.remove(store.path(0))
    with pytest.raises(SnapshotPointerError):
        store.active(cstate)


def test_a_pointer_whose_identifier_does_not_match_the_snapshot_fails(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    v0 = version(0, seed=1)
    store.save(v0)
    cstate = {'active_version': 0, 'active_version_id': 'v0-0000000000'}
    with pytest.raises(SnapshotPointerError):
        store.active(cstate)


def test_baselines_of_another_detector_are_refused(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    store.save(version(0, seed=1))
    other = version(0, seed=2)                  # same number, a different detector
    other.null[-1].update({'provisional': True, 'cal_n': 40, 'cal_flags': 3})
    with pytest.raises(SnapshotPointerError):
        store.save_baselines(other)


def test_baselines_of_a_version_the_store_lacks_are_refused(tmp_path):
    store = SnapshotStore(str(tmp_path), 0)
    with pytest.raises(SnapshotPointerError):
        store.save_baselines(version(0, seed=1))


# ----------------------------------------------------------------------------- version 0 and the blacklist
def test_a_version_zero_mismatch_never_joins_the_rejected_set():
    out = rollback_target(BY_VERSION, ReferenceRevision(0, 'historical', 0), rejected=set(), active=3)
    assert out.blacklist is False
    # were it blacklisted, every snapshot would hold it and the client would have no fallback
    assert select_fallback(BY_VERSION, {'c0:historical:v0'}, active=3) is None


def test_a_rejected_revision_joins_the_set_whether_or_not_a_fallback_exists():
    assert rollback_target(BY_VERSION, ReferenceRevision(4, 'local', 2), set(), 3).blacklist is True
    assert rollback_target({3: BY_VERSION[3]}, ReferenceRevision(2, 'local', 3), set(), 3).blacklist is True


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
