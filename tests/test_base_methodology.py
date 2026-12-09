"""Supply and release invariants for the optional base-methodology supply and release controls."""
import numpy as np
import pytest

from annotation import AnnotationLedger, client_roles
from lifecycle import LifecycleSettings, StreamSettings, post_discovery_draw, training_indices


def sample_labels():
    return np.repeat([0, 1, 4], [1000, 1000, 400])


def test_explicit_arrival_supply_preserves_historical_roles():
    y = sample_labels()
    args = (y, 0, 42, [0, 1], {3: {4: .1}}, {}, 6, 50, .3)
    old = client_roles(*args)
    repaired = client_roles(*args, arriving_fraction=1., arrival_totals={4: 160})
    for key in ('hist_idx', 'fit_idx', 'cal_idx', 'val_idx'):
        np.testing.assert_array_equal(old[key], repaired[key])
    assert sum(np.count_nonzero(y[w] == 4) for w in old['windows'].values()) == 20
    assert sum(np.count_nonzero(y[w] == 4) for w in repaired['windows'].values()) == 160
    assert 4 not in repaired['heldout']
    flat = np.concatenate(list(repaired['windows'].values()))
    assert len(flat) == len(np.unique(flat)) == 300
    assert not set(flat) & set(repaired['hist_idx'])
    assert all(np.count_nonzero(y[repaired['windows'][r]] == 4) == 0 for r in (1, 2))


def test_total_spreads_remainder_and_refuses_insufficient_supply():
    y = sample_labels()
    args = (y, 0, 42, [0, 1], {3: {4: .1}}, {}, 6, 50, .3)
    roles = client_roles(*args, arriving_fraction=1., arrival_totals={4: 163})
    assert [np.count_nonzero(y[roles['windows'][r]] == 4) for r in range(3,7)] == [41,41,41,40]
    with pytest.raises(ValueError, match='supply exhausted'):
        client_roles(*args, arriving_fraction=.3, arrival_totals={4: 160})
    with pytest.raises(ValueError, match='window capacity'):
        client_roles(*args, arriving_fraction=1., arrival_totals={4: 201})
    with pytest.raises(ValueError, match='declared arriving'):
        client_roles(*args, arriving_fraction=1., arrival_totals={2: 100})


def test_delayed_labels_need_release_and_confirmation_and_preserve_roles(tmp_path):
    ledger = AnnotationLedger(str(tmp_path/'ledger.json'))
    y = np.array([0, 4, 4, 4, 2])
    ledger.add(np.arange(1,5), y[1:], 23, 'learning', ['train','fit','val','train'])
    kwargs = dict(server_round=23, release_lag=1)
    train, used = training_indices(ledger, np.array([0]), y, [0,4], [4], 1, **kwargs)
    assert train.tolist() == [0] and not len(used)
    train, used = training_indices(ledger, np.array([0]), y, [0,4], [4], 1,
                                   server_round=24, release_lag=1)
    assert train.tolist() == [0,1,2] and used.tolist() == [1,2]
    assert ledger.uses().tolist() == ['train','fit','val','train']
    with pytest.raises(ValueError, match='server round'):
        training_indices(ledger, np.array([0]), y, [0,4], [], 1, release_lag=1)


def test_new_controls_are_opt_in_and_reject_negative_clocks():
    st = LifecycleSettings.from_config({})
    assert st.arriving_stream_fraction is None and st.label_release_lag == 0
    assert st.post_discovery_budget_per_client == st.post_discovery_drain_rounds == 0
    assert StreamSettings.from_config({}).post_stream_rounds == 0
    for key in ('post_discovery_budget_per_client', 'post_discovery_drain_rounds', 'label_release_lag'):
        with pytest.raises(ValueError, match=key):
            LifecycleSettings.from_config({key:-1})
    with pytest.raises(ValueError, match='post_stream_rounds'):
        StreamSettings.from_config({'post_stream_rounds':-1})


def test_broad_acquisition_requires_confirmation_observation_and_budget(tmp_path):
    ledger = AnnotationLedger(str(tmp_path/'ledger.json'))
    roles = {'windows': {1: np.arange(5), 2: np.arange(5,10)}}
    stream = StreamSettings(initial_training_rounds=2, monitoring_rounds=2)
    st = LifecycleSettings(post_discovery_budget_per_client=4, total_budget=6,
                           post_discovery_drain_rounds=1)
    rng = np.random.default_rng(4)
    assert not len(post_discovery_draw(roles, ledger, [0], [0], 3, stream, st, 0, rng)[0])
    chosen, allowance, available = post_discovery_draw(roles, ledger, [0,4], [0], 3, stream, st, 1, rng)
    assert len(chosen) == allowance == 3 and available == 5 and set(chosen) <= set(range(5))
    ledger.add(chosen, np.full(3,4), 3, 'learning', ['train']*3)
    chosen, allowance, available = post_discovery_draw(roles, ledger, [0,4], [0], 5, stream, st, 0, rng)
    assert len(chosen) == allowance == 3 and available == 7
    assert not set(chosen) & set(ledger.indices())
    assert not len(post_discovery_draw(roles, ledger, [0,4], [0], 6, stream, st, 0, rng)[0])


def test_live_client_labels_unflagged_rows_and_fits_only_after_release(tmp_path):
    from tests.test_lifecycle_client import ACFG, data, run_round
    X, y = data()
    acfg = dict(ACFG, budget_per_client=0, total_budget=240, arriving_stream_fraction=1.,
                post_discovery_budget_per_client=120, post_discovery_drain_rounds=2,
                label_release_lag=1)
    scfg = {'window_size':120, 'monitoring_rounds':2, 'initial_training_rounds':2,
            'post_stream_rounds':3, 'arrivals':{1:{2:0.,4:0.}},
            'arrival_totals':{2:40,4:40}, 'mixture':{}}
    state = str(tmp_path/'state')
    _, _, m3 = run_round(state, X, y, [0,1,2], 3, annotation_open=True, acfg=acfg, scfg=scfg)
    assert m3['annot_total'] == m3['spent_post_discovery'] == 120
    assert m3['buffer_annotated_used'] == 0
    assert m3['train_unique_n_2'] == 0
    _, _, m4 = run_round(state, X, y, [0,1,2], 4, annotation_open=True, acfg=acfg, scfg=scfg)
    assert m4['annot_total'] == 120 and m4['train_unique_n_2'] == 20
    _, _, m5 = run_round(state, X, y, [0,1,2], 5, annotation_open=True, acfg=acfg, scfg=scfg)
    assert m5['annot_total'] == 0 and m5['train_unique_n_2'] == 40
    _, _, m7 = run_round(state, X, y, [0,1,2], 7, annotation_open=True, acfg=acfg, scfg=scfg)
    assert m7.get('annot_total',0) == 0 and m7['train_unique_n_2'] == 40
    ledger = AnnotationLedger(str(tmp_path/'state/client_0_ledger.json'))
    assert len(ledger.entries) == 240 and np.count_nonzero(ledger.labels() == 4) == 40
    assert set(ledger.uses()) == {'fit'}  # usable by classifier and reference fitting, never calibration
    assert 'train_unique_n_4' not in m7  # unconfirmed labels still cannot train


def test_calibration_scope_keeps_supply_budget_and_horizon_but_excludes_arrivals():
    from set_alarm_k import calibration_scope
    base = {'annotation': {'post_discovery_budget_per_client':4000,
                          'arriving_stream_fraction':1.,
                          'stream':{'arrival_totals':{}, 'post_stream_rounds':28}}}
    import copy
    arrival = copy.deepcopy(base)
    arrival['annotation']['stream']['arrival_totals'] = {4:3000}
    assert calibration_scope(base) == calibration_scope(arrival)
    for key in ('post_discovery_budget_per_client', 'arriving_stream_fraction'):
        changed = copy.deepcopy(base)
        changed['annotation'][key] = 0
        assert calibration_scope(base) != calibration_scope(changed)
