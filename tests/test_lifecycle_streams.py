"""
Per-client streams and subtype-aware partitions: the non-IID cases.

A case is a statement about what each site receives, so each one is checked per client
rather than on an average over clients.

    python -m pytest tests/test_lifecycle_streams.py
"""
import numpy as np
import pandas as pd
import pytest

from annotation import client_roles
from includes.mapping import X_columns as ALL_X_COLUMNS, y_column
from lifecycle import StreamSettings
from partition_data import _partition_subtype


# ------------------------------------------------- per-client streams
def settings(**over):
    return StreamSettings.from_config({'window_size': 100, 'monitoring_rounds': 8,
                                       'initial_training_rounds': 2,
                                       'arrivals': {5: {2: 0.057}}, 'mixture': {},
                                       **over})


def test_a_scenario_that_names_no_client_gives_every_client_the_same_stream():
    st = settings()
    for cid in range(4):
        assert st.for_client(cid, [0, 1, 7]) == ({5: {2: 0.057}}, {}, [0, 1, 7])


def test_a_named_client_takes_its_own_arrivals_and_the_others_keep_the_scenario_s():
    # case C: the class arrives at one site only
    st = settings(arrivals={}, clients={3: {'arrivals': {5: {2: 0.057}}}})
    assert st.for_client(3, [0, 1])[0] == {5: {2: 0.057}}
    assert st.for_client(2, [0, 1])[0] == {}


def test_an_override_replaces_the_scenario_s_setting_rather_than_merging_into_it():
    """A client's arrivals are exactly what its entry says, so a case cannot leave a share
    behind by naming a different round."""
    st = settings(arrivals={5: {2: 0.057}}, clients={0: {'arrivals': {7: {4: 0.02}}}})
    assert st.for_client(0, [0, 1])[0] == {7: {4: 0.02}}


def test_a_client_can_be_given_its_own_share_of_the_same_class():
    # case A: the multiset of shares, one per client
    st = settings(arrivals={}, clients={c: {'arrivals': {5: {2: p}}}
                                        for c, p in enumerate([0.005, 0.15])})
    assert st.for_client(0, [0])[0][5][2] == 0.005
    assert st.for_client(1, [0])[0][5][2] == 0.15


def test_a_client_can_hold_fewer_initial_classes_than_the_scenario():
    # case B: the class is out of this site's initial data and arrives later
    st = settings(arrivals={}, clients={7: {'initial_classes': [0, 1], 'arrivals': {5: {7: 0.057}}}})
    assert st.for_client(7, [0, 1, 7])[2] == [0, 1]
    assert st.for_client(6, [0, 1, 7])[2] == [0, 1, 7]


def test_the_overrides_are_read_whether_the_client_ids_are_written_as_numbers_or_strings():
    st = settings(clients={'3': {'arrivals': {}}})
    assert st.for_client(3, [0])[0] == {}


def test_a_client_that_holds_a_class_only_in_its_stream_keeps_it_out_of_its_historical_rows():
    """
    Case B end to end at the role level. The class the site does not hold initially leaves
    its fitting, calibration and validation rows entirely and appears in its stream from the
    arrival round and in its held-out pool, which is where the recognition measure reads it.
    """
    rng = np.random.default_rng(0)
    y = np.concatenate([np.zeros(3000, np.int64), np.full(3000, 1, np.int64),
                        np.full(3000, 7, np.int64)])
    rng.shuffle(y)
    absent = client_roles(y, 7, 42, [0, 1], {5: {7: 0.057}}, {}, 8, 200, 0.3)
    present = client_roles(y, 6, 42, [0, 1, 7], {}, {}, 8, 200, 0.3)
    assert 7 not in set(y[absent['hist_idx']].tolist())
    assert 7 in absent['heldout'] and len(absent['heldout'][7]) > 0
    assert float(np.mean(y[absent['windows'][5]] == 7)) == pytest.approx(0.057, abs=0.006)
    assert float(np.mean(y[absent['windows'][4]] == 7)) == 0.0
    # the site that does hold it has it in its historical rows and not in its held-out pool
    assert 7 in set(y[present['hist_idx']].tolist()) and 7 not in present['heldout']


# ------------------------------------------------- subtype-aware partitions
COLS = ALL_X_COLUMNS[:3]


def frame(counts, seed=0):
    """A frame of (class, subtype) rows: {(cls, subtype): n}."""
    rng = np.random.default_rng(seed)
    rows = []
    for (cls, sub), n in counts.items():
        for _ in range(n):
            rows.append({y_column: cls, 'subtype': sub,
                         **{c: float(rng.normal()) for c in COLS}})
    return pd.DataFrame(rows)


def holdings(client_y, client_val_y, df):
    """{client: {class: set of subtypes}} from what the partition handed out."""
    out = {}
    for cid, (tr, va) in enumerate(zip(client_y, client_val_y)):
        idx = list(tr.index) + list(va.index)
        per = {}
        for cls, sub in zip(df.loc[idx, y_column], df.loc[idx, 'subtype']):
            per.setdefault(int(cls), set()).add(int(sub))
        out[cid] = per
    return out


def test_a_named_class_is_split_by_subtype_and_the_rest_is_stratified():
    # case D: Mirai's three variants held apart, everything else spread evenly
    df = frame({(2, 17): 120, (2, 18): 120, (2, 19): 120, (0, 0): 300, (7, 13): 120})
    spec = {2: {0: [17], 1: [17], 2: [18], 3: [19]}}
    Xtr, ytr, Xva, yva = _partition_subtype(df, COLS, 4, 0.2, 7, spec)
    held = holdings(ytr, yva, df)
    assert held[0][2] == {17} and held[1][2] == {17}
    assert held[2][2] == {18} and held[3][2] == {19}
    for cid in range(4):
        assert held[cid][0] == {0} and held[cid][7] == {13}      # untouched classes


def test_a_client_the_class_does_not_list_receives_none_of_it():
    df = frame({(2, 17): 80, (0, 0): 200})
    Xtr, ytr, Xva, yva = _partition_subtype(df, COLS, 4, 0.2, 7, {2: {0: [17], 1: [17]}})
    held = holdings(ytr, yva, df)
    assert 2 in held[0] and 2 in held[1]
    assert 2 not in held[2] and 2 not in held[3]
    assert all(0 in held[cid] for cid in range(4))


def test_every_row_of_a_split_class_reaches_exactly_one_client():
    df = frame({(7, 13): 90, (7, 14): 90, (7, 15): 90, (0, 0): 120})
    spec = {7: {0: [13], 1: [14], 2: [15]}}
    Xtr, ytr, Xva, yva = _partition_subtype(df, COLS, 3, 0.2, 5, spec)
    seen = [i for tr, va in zip(ytr, yva) for i in list(tr.index) + list(va.index)]
    assert len(seen) == len(set(seen)) == len(df)


def test_a_subtype_no_client_lists_is_dropped_and_said_so():
    df = frame({(2, 17): 60, (2, 19): 60, (0, 0): 100})
    Xtr, ytr, Xva, yva = _partition_subtype(df, COLS, 2, 0.2, 3, {2: {0: [17], 1: [17]}})
    held = holdings(ytr, yva, df)
    assert held[0][2] == {17} and held[1][2] == {17}
    assert not any(19 in per.get(2, set()) for per in held.values())


def test_a_frame_without_the_subtype_column_is_refused_rather_than_stratified():
    df = frame({(2, 17): 20}).drop(columns=['subtype'])
    with pytest.raises(ValueError, match='subtype'):
        _partition_subtype(df, COLS, 2, 0.2, 1, {2: {0: [17]}})


def test_the_mode_is_refused_without_a_specification():
    with pytest.raises(ValueError, match='subtype_partition'):
        _partition_subtype(frame({(2, 17): 20}), COLS, 2, 0.2, 1, None)


def test_the_partition_is_the_same_for_the_same_seed():
    df = frame({(2, 17): 60, (2, 18): 60, (0, 0): 100})
    spec = {2: {0: [17], 1: [18]}}
    first = holdings(*_partition_subtype(df, COLS, 2, 0.2, 11, spec)[1::2], df)
    second = holdings(*_partition_subtype(df, COLS, 2, 0.2, 11, spec)[1::2], df)
    assert first == second


# ------------------------------------------------- settings that would be ignored are refused
def test_a_misspelt_per_client_key_is_refused_rather_than_dropped():
    with pytest.raises(ValueError, match='arrival'):      # 'arrival', not 'arrivals'
        StreamSettings.from_config({'clients': {0: {'arrival': {5: {2: 0.057}}}}})


def test_a_per_client_entry_for_a_client_this_run_has_not_got_is_refused():
    st = StreamSettings.from_config({'clients': {11: {'arrivals': {}}}})
    with pytest.raises(ValueError, match='11'):
        st.validate(10)
    StreamSettings.from_config({'clients': {9: {'arrivals': {}}}}).validate(10)


def test_a_subtype_split_under_a_stratified_partition_is_refused():
    """The partition the run would use is not the partition the configuration asks for, so
    it fails rather than running the stratified case under the case's name."""
    from partition_data import partition_data
    with pytest.raises(ValueError, match='partition_mode'):
        partition_data(frame({(2, 17): 20}), frame({(2, 17): 4}), 2, 0.2, 1, 8, 8,
                       'STRATIFIED', 'Adaptive_FedAvg', None, subtype_partition={2: {0: [17]}})


# ------------------------------------------------- the partition's subtype record
def test_the_partition_records_what_subtypes_each_client_holds():
    """The record is kept for every mode, so a stratified run can be shown to carry every
    variant."""
    from partition_data import partition_data
    df = frame({(2, 17): 60, (2, 18): 60, (0, 0): 120})
    test = frame({(2, 17): 8, (0, 0): 8}, seed=1)
    *_, meta = partition_data(df, test, 2, 0.2, 3, 8, 8, 'STRATIFIED', 'Adaptive_FedAvg', None)
    assert set(meta.client_subtype_counts) == {0, 1}
    for cid in (0, 1):
        assert set(meta.client_subtype_counts[cid][2]) == {17, 18}
        assert sum(meta.client_subtype_counts[cid][0].values()) > 0


# ------------------------------------------------- the report's arrival inventory
