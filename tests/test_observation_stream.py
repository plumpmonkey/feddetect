import numpy as np
import pytest

import observation_design as od
from build_observation_data import build_windows
from run_observation_chronological import released_rows


pytestmark = pytest.mark.usefixtures('fixture_configuration')


def test_observation_source_disjointness_and_arrival_counts():
    y = np.repeat(np.arange(8), [200000, 400000, 20000, 0, 2000, 0, 0, 100000])
    reserved = np.arange(10000)
    background = {0: 2, 1: 4, 7: 1}
    design = od.validate(od.REPRODUCTION)
    holdings = np.tile(np.bincount(y, minlength=8)[:, None], (1, 10))
    arrivals = {c: a[:, 0] for c, a in od.arrival_counts(design, holdings).items()}
    for known_only in (False, True):
        windows = build_windows(y, reserved, od.window_plan(design, background, arrivals, known_only), 42, 8)
        assert len(np.unique(windows)) == 360000
        assert np.intersect1d(windows, reserved).size == 0
        assert np.count_nonzero(y[windows] == 4) == (0 if known_only else 1386)
        assert np.count_nonzero(y[windows] == 2) == (0 if known_only else 16416)


def test_release_clock_keeps_future_events_out_and_retains_history():
    fit = np.array([100, 101])
    windows = np.arange(40).reshape(20, 2)
    for rd, expected in ((1, 0), (4, 0), (5, 1), (17, 13), (18, 14), (23, 19), (24, 20), (51, 20)):
        rows, n = released_rows(fit, windows, rd)
        assert n == expected
        np.testing.assert_array_equal(rows, np.concatenate((fit, windows[:expected].ravel())))


def test_batched_reader_matches_same_production_training_order():
    from training import configure_tf, ordinary_order
    tf = configure_tf()
    from model import load_model
    from seeding import seed_everything
    from run_observation_chronological import fit_indexed
    class Watch:
        def check(self):
            pass
    rng = np.random.default_rng(123)
    x = rng.normal(size=(100, 46)).astype(np.float32)
    y = rng.integers(0, 8, size=100, dtype=np.int32)
    rows = np.arange(7, 80)
    seed_everything(42)
    model = load_model(46, 8, .001, has_other_class=False)
    initial = model.get_weights()
    _, steps = fit_indexed(model, x, y, rows, 42, Watch())
    result = model.get_weights()
    tf.keras.backend.clear_session()
    seed_everything(42)
    reference = load_model(46, 8, .001, has_other_class=False)
    reference.set_weights(initial)
    order = rows[ordinary_order(len(rows), 42)]
    ds = tf.data.Dataset.from_tensor_slices((x[order, :, None], y[order])).batch(32)
    reference.fit(ds, epochs=1, steps_per_epoch=steps, verbose=0)
    for a, b in zip(result, reference.get_weights()):
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-6)


def test_annotation_evaluation_does_not_count_other_as_an_attack():
    from training import configure_tf
    tf = configure_tf()
    from run_observation_annotated import evaluate
    class Watch:
        def check(self):
            pass
    model = tf.keras.Sequential([tf.keras.layers.Input((46, 1)), tf.keras.layers.Flatten(),
                                 tf.keras.layers.Dense(4, kernel_initializer='zeros', bias_initializer='zeros')])
    result = evaluate(model, np.zeros((8, 46), np.float32), np.arange(8),
                      {0: 1, 1: 2, 7: 3, 2: 0, 4: 0}, Watch())
    assert np.array(result['confusion'])[:, 0].sum() == 8
    assert result['benign_false_attacks_per_100000'] == 0
    assert result['benign_to_other_per_100000'] == 100000


def test_expanded_scope_binds_data_and_budget_but_allows_arrivals(tmp_path):
    from observation_protocol import configuration
    from set_alarm_k import calibration_scope
    (tmp_path / 'manifest.json').write_text('{}')
    a = configuration(tmp_path, tmp_path/'method', procedure_identity='stub')
    b = configuration(tmp_path, tmp_path/'known', known_only=True, procedure_identity='stub')
    assert calibration_scope(a) == calibration_scope(b)
    b['annotation']['post_discovery_budget_per_client'] -= 1
    assert calibration_scope(a) != calibration_scope(b)


def test_serial_confirmation_uses_returned_labels_and_preserves_old_neurons(tmp_path):
    from training import configure_tf
    configure_tf()
    from observation_protocol import configuration
    from omegaconf import OmegaConf
    from model import load_model
    from run_observation_annotated import confirm_classes
    from seeding import seed_everything
    import improved_server as server
    (tmp_path / 'manifest.json').write_text('{}')
    # an intervening run under the regional tests carries its record's threshold
    cfg = configuration(tmp_path, tmp_path/'run', procedure_identity='stub',
                        thresholds={'recipe': 'conformal', 'alarm_tau': -3.0})
    server._initialize_anomaly_detection(OmegaConf.create(cfg))
    seed_everything(42)
    # Built from the knowledge state, as the runner does, so the head and the mapping
    # cannot disagree. The architecture has no Other output: three initial
    # classes, three neurons.
    state = server._client_knowledge_state
    assert not state.has_other_class and state.model_architecture_classes == 3
    model = load_model(46, state.model_architecture_classes, .001, has_other_class=False)
    before = model.get_weights()
    report = {'cid': 0, 'monitoring_round': 5, 'annot_2': 30,
              'win_n_total': 100, 'win_n_1': 100, 'win_flag_1': 20, 'win_lpr_1': -100.}
    server.aggregate_fit_metrics([(100, report)])
    _, confirmed = server._process_annotation_reports(8)
    assert confirmed == [2]
    model = confirm_classes(server, model, confirmed, 8, 42)
    assert state.trained_specific_classes == [0, 1, 7, 2]
    assert state.get_model_class(2) == 3, 'the confirmed class takes the appended neuron'
    assert not state.is_mapped(4), 'an unconfirmed class still has no neuron'
    assert server._confirmed_round == {2: 8}
    assert model.output_shape[-1] == 4
    after = model.get_weights()
    for a, b in zip(before[:-2], after[:-2]):
        np.testing.assert_array_equal(a, b)
    old_width = before[-2].shape[1]
    np.testing.assert_array_equal(before[-2], after[-2][:, :old_width])
    np.testing.assert_array_equal(before[-1], after[-1][:old_width])


def test_completed_fit_does_not_retain_the_annotated_feature_buffer():
    import gc
    import weakref
    from training import configure_tf
    configure_tf()
    from model import load_model
    from run_observation_chronological import fit_indexed
    class Watch:
        def check(self):
            pass
    model = load_model(46, 8, .001, has_other_class=False)
    def execute():
        x = np.ones((65, 46), dtype=np.float32)
        reference = weakref.ref(x)
        fit_indexed(model, x, np.zeros(65, np.int32), np.arange(65), 42, Watch())
        return reference
    reference = execute()
    gc.collect()
    assert reference() is None
