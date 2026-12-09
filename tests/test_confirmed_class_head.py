"""The classifier predicts among confirmed classes only.

Without an Other output the head width, the initialisation and the softmax differ, so
these check four properties: the mapping stays correct through discovery
and expansion with a real class at neuron 0, unconfirmed labels never reach fitting,
expansion preserves existing weights, and nothing needs an Other index to work.
"""
import contextlib
import io

import numpy as np
import pytest

from knowledge import ClientKnowledgeState


def state(classes, other=False, n=8):
    with contextlib.redirect_stdout(io.StringIO()):
        return ClientKnowledgeState(list(classes), dataset_num_classes=n, has_other_class=other)


def confirm(s, *classes):
    with contextlib.redirect_stdout(io.StringIO()):
        for c in classes:
            s.add_confirmed_threat(c)
    return s


def test_neuron_zero_is_a_real_class_and_the_head_has_no_spare_output():
    s = state([0, 1, 7])
    assert s.class_mapping == {0: 0, 1: 1, 7: 2}
    assert s.model_architecture_classes == 3, 'no output is reserved for unknowns'
    assert s.get_model_class(0) == 0


def test_discovery_appends_without_disturbing_existing_neurons():
    s = confirm(state([0, 1, 7]), 2, 4)
    assert s.class_mapping == {0: 0, 1: 1, 7: 2, 2: 3, 4: 4}
    assert s.model_architecture_classes == 5


def test_an_unconfirmed_class_has_no_neuron_rather_than_defaulting_to_benign():
    """Neuron 0 is Benign here, so an unknown class raises rather than mapping to it."""
    s = state([0, 1, 7])
    assert not s.is_mapped(2)
    with pytest.raises(KeyError, match='not confirmed'):
        s.get_model_class(2)
    assert s.get_model_class(0) == 0, 'Benign still owns neuron 0'


def test_an_unconfirmed_class_becomes_mapped_only_once_confirmed():
    s = state([0, 1, 7])
    assert not s.is_mapped(4)
    confirm(s, 4)
    assert s.is_mapped(4) and s.get_model_class(4) == 3


def test_asking_for_an_other_index_is_refused_rather_than_answered_with_zero():
    with pytest.raises(ValueError, match='no "other" neuron'):
        state([0, 1, 7]).get_other_class_index()


def test_a_head_over_every_class_maps_each_class_to_its_own_index():
    """A head over every class, as the references use, maps each class to its own index."""
    assert state(range(8)).class_mapping == {i: i for i in range(8)}


def test_the_other_head_keeps_neuron_0_for_unknown_traffic():
    s = state([0], other=True)
    assert s.get_model_class(0) == 1 and s.get_model_class(4) == 0
    confirm(s, 4)
    assert s.get_model_class(4) == 2 and s.get_other_class_index() == 0


def test_only_confirmed_rows_can_be_remapped_for_fitting():
    """Rows whose class has no neuron must be excluded, not relabelled."""
    s = state([0, 1, 7])
    labels = np.array([0, 2, 1, 4, 7, 2])
    keep = np.array([s.is_mapped(int(c)) for c in labels])
    np.testing.assert_array_equal(keep, [True, False, True, False, True, False])
    remapped = np.array([s.get_model_class(int(c)) for c in labels[keep]])
    np.testing.assert_array_equal(remapped, [0, 1, 2])
    assert set(remapped) <= set(range(s.model_architecture_classes))


def test_the_stream_a_run_observes_is_derived_from_its_role():
    from run_observation_annotated import stream_for_role
    assert stream_for_role('calibration') is True
    assert stream_for_role('control') is True
    assert stream_for_role('arrival') is False


@pytest.mark.parametrize('role,flag', [('control', False), ('calibration', False), ('arrival', True)])
def test_a_flag_contradicting_the_role_is_refused_before_fitting(role, flag):
    """Seed membership alone cannot establish that a control saw only known traffic."""
    from run_observation_annotated import stream_for_role
    with pytest.raises(ValueError, match='contradicts it'):
        stream_for_role(role, flag)


def test_acquisition_reaches_fitting_only_for_confirmed_classes():
    """The runner remaps through a mapping built from confirmed classes alone.

    An unconfirmed row has no entry, so it raises rather than training as whichever class
    holds neuron 0. This is the boundary that keeps unconfirmed rows out of fitting.
    """
    s = confirm(state([0, 1, 7]), 2)
    mapping = {c: s.get_model_class(c) for c in s.trained_specific_classes}
    assert mapping == {0: 0, 1: 1, 7: 2, 2: 3}
    acquired = np.array([0, 2, 7, 4, 1])
    with pytest.raises(KeyError):
        [mapping[int(c)] for c in acquired]           # class 4 is not confirmed
    fitted = np.array([mapping[int(c)] for c in acquired if s.is_mapped(int(c))])
    np.testing.assert_array_equal(fitted, [0, 3, 2, 1])


def test_common_test_evaluation_keeps_unknown_classes_as_their_own_labels():
    """Rows stay dataset classes. Nothing is folded into Benign, and the Other column is empty."""
    from training import configure_tf
    configure_tf()
    from model import load_model
    from run_observation_chronological import MemoryWatch

    s = state([0, 1, 7])
    mapping = {c: s.get_model_class(c) for c in s.trained_specific_classes}
    with contextlib.redirect_stdout(io.StringIO()):
        model = load_model(46, 3, .001, has_other_class=False)
    weights = model.get_weights()
    weights[-1] = np.array([50.0, 0.0, 0.0], dtype=weights[-1].dtype)   # always predict neuron 0
    model.set_weights(weights)

    y = np.repeat([0, 1, 2, 3, 4, 7], 5)                # 2, 3 and 4 are unknown here
    x = np.zeros((len(y), 46), dtype=np.float32)
    watch = MemoryWatch()
    try:
        from run_observation_annotated import evaluate
        out = evaluate(model, x, y, mapping, watch, has_other_class=False)
    finally:
        watch.stop.set()

    cm = np.array(out['confusion'])
    names = [f'class{i}' for i in range(8)]
    assert out['confusion_columns'] == names and out['confusion_rows'] == names
    assert cm.shape == (8, 8), 'a head without Other has no Other column'
    assert cm.sum() == len(y), 'every row is counted'
    for cls in (0, 1, 2, 3, 4, 7):
        assert cm[cls].sum() == 5, f'true class {cls} keeps its own row'
    for cls in (2, 3, 4, 5, 6):
        assert cm[:, cls].sum() == 0, f'class {cls} has no output, so nothing is predicted as it'
    # Everything was predicted Benign, so Benign recall is 1 and the unknowns are 0,
    # with their rows intact rather than relabelled.
    assert out['recall'][0] == 1.0
    assert cm[2, 0] == 5 and out['recall'][2] == 0.0


def test_unknown_classes_are_not_scored_correct_when_predicted_benign():
    """Unmapped true labels map to a sentinel, not to neuron 0, which is Benign.

    Under a default of neuron 0, unconfirmed Mirai predicted Benign would score perfect
    accuracy because both sides become neuron 0.
    """
    from sklearn.metrics import accuracy_score, recall_score
    mapping = {0: 0, 1: 1, 7: 2}
    true_dataset = np.full(100, 2)                 # Mirai, unconfirmed
    predicted_neurons = np.zeros(100, dtype=np.int64)   # every row called Benign
    before = np.array([mapping.get(int(c), 0) for c in true_dataset])
    after = np.array([mapping.get(int(c), -1) for c in true_dataset])
    assert accuracy_score(before, predicted_neurons) == 1.0, 'a default of neuron 0 scores the unknowns correct'
    assert accuracy_score(after, predicted_neurons) == 0.0
    assert recall_score(after, predicted_neurons, average='weighted', zero_division=0) == 0.0


def test_the_server_uses_the_sentinel_only_where_there_is_no_other_output():
    """With an Other neuron, unknown rows still belong to it and must keep mapping there."""
    import inspect
    import improved_server
    src = inspect.getsource(improved_server._evaluate_full_dataset)
    assert 'unmapped_target = -1' in src
    assert 'unmapped_target = other_idx' in src
    assert 'class_mapping.get(int(label), unmapped_target)' in src
