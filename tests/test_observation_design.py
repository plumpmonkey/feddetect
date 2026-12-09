"""The declared condition: validation, the shares matrix, the streams and the supply check.

The window builder is checked against a reference implementation on synthetic labels, so
its random-number consumption is pinned without the source corpus.
"""
import hashlib
import json

import numpy as np
import pytest

import observation_design as od
from observation_design import DesignError


def _design(**over):
    d = json.loads(json.dumps(od.REPRODUCTION))
    d.update(over)
    return d


# ------------------------------------------------------------------ validation
def test_the_reproduction_declaration_validates_and_is_the_production_design():
    d = od.validate(od.REPRODUCTION)
    assert od.legacy_arrivals(d) == ((2, 5, 1026), (4, 14, 198))
    assert od.reproduces_export_ownership(d) and od.uses_tape_history(d)
    flat = od.flat_fields(d)
    assert flat['window_size'] == 18000 and flat['observation_intervals'] == 20 and flat['final_round'] == 51
    assert flat['arrivals'] == [[2, 5, 1026], [4, 14, 198]]


@pytest.mark.parametrize('over, message', [
    ({'schema': 1}, 'schema'),
    ({'num_classes': 9}, '8 or 34'),
    ({'initial_classes': [0, 1, 1]}, 'distinct'),
    ({'arrivals': [{'class': 1, 'onset': 5, 'per_client_per_window': 10, 'presentation': 'per_holder'}]}, 'initial and cannot arrive'),
    ({'arrivals': [{'class': 2, 'onset': 5, 'federation_per_window': 10, 'presentation': 'per_holder'}]}, 'declares per_client_per_window'),
    ({'arrivals': [{'class': 2, 'onset': 25, 'per_client_per_window': 10, 'presentation': 'per_holder'}]}, 'onset'),
    ({'ownership': {'family': 'ONE_CLASS'}}, 'declares holder'),
    ({'ownership': {'family': 'HALF_BENIGN', 'skewed': {'0': 'even'}, 'heavy': 0.4}}, 'between 0.5 and 1'),
    ({'ownership': {'family': 'LEAVE_ONE_OUT', 'absent': {'0': 2, '1': 2, '2': 2, '3': 2, '4': 2, '5': 2, '6': 2, '7': 2, '8': 2, '9': 2}}}, 'absent from every client'),
    ({'clients': 7}, 'tape history needs ten STRATIFIED clients'),
    ({'initial_classes': [0, 1]}, 'tape history needs'),
    ({'history': {'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.1]}}, 'summing to one'),
    ({'unexpected': 1}, 'does not define'),
])
def test_a_defective_declaration_is_refused_by_name(over, message):
    with pytest.raises(DesignError, match=message):
        od.validate(_design(**over))


def test_tape_history_at_thirty_four_classes_needs_exactly_the_inverse_image():
    subtypes = sorted(od.tape_initial_set(34))
    assert subtypes == [0] + list(range(1, 13)) + list(range(13, 17))
    ok = _design(num_classes=34, initial_classes=subtypes,
                 arrivals=[{'class': 20, 'onset': 5, 'per_client_per_window': 10, 'presentation': 'per_holder'}])
    assert od.uses_tape_history(od.validate(ok))
    with pytest.raises(DesignError, match='tape history needs'):
        od.validate(_design(num_classes=34, initial_classes=subtypes[:-1],
                            arrivals=[{'class': 20, 'onset': 5, 'per_client_per_window': 10, 'presentation': 'per_holder'}]))


def test_the_flat_fields_are_checked_against_the_design_block():
    d = od.validate(od.REPRODUCTION)
    manifest = {**od.flat_fields(d), 'design': d, 'clients': [{} for _ in range(10)]}
    od.check_manifest_agrees(manifest)
    manifest['window_size'] = 17000
    with pytest.raises(DesignError, match='window_size'):
        od.check_manifest_agrees(manifest)
    manifest['window_size'] = 18000
    manifest['clients'] = manifest['clients'][:7]
    with pytest.raises(DesignError, match='clients'):
        od.check_manifest_agrees(manifest)


# ------------------------------------------------------------------ the matrix
def test_the_stratified_matrix_divides_every_class_equally():
    d = od.validate(od.REPRODUCTION)
    w = od.shares_matrix(d)
    assert w.shape == (8, 10) and (w == 1).all()
    assert od.divide_class(103, w[0]) == {k: (11 if k < 3 else 10) for k in range(10)}


def test_half_benign_gives_the_heavy_group_the_declared_share():
    d = od.validate(_design(ownership={'family': 'HALF_BENIGN', 'skewed': {'0': 'even', '2': 'odd'}, 'heavy': 0.9},
                            history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]}))
    w = od.shares_matrix(d)
    benign = od.divide_class(1000, w[0])
    assert sum(benign[k] for k in range(0, 10, 2)) == 900 and sum(benign[k] for k in range(1, 10, 2)) == 100
    mirai = od.divide_class(1000, w[2])
    assert sum(mirai[k] for k in range(1, 10, 2)) == 900
    assert (w[1] == 1).all() and (w[7] == 1).all(), 'unskewed classes stay shared'


def test_leave_one_out_and_one_class_write_absence_and_exclusivity():
    loo = od.validate(_design(clients=7, ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7, '1': 2}},
                              history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]}))
    w = od.shares_matrix(loo)
    assert w[7, 0] == 0 and w[7, 1:].sum() == 6 and w[2, 1] == 0
    one = od.validate(_design(clients=7, ownership={'family': 'ONE_CLASS', 'holder': {'2': 3, '5': 4}},
                              history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]}))
    w = od.shares_matrix(one)
    assert w[2].tolist() == [0, 0, 0, 1, 0, 0, 0] and w[5].tolist() == [0, 0, 0, 0, 1, 0, 0]
    assert (w[0] == 1).all()


def test_ownership_is_a_function_of_the_selection_and_the_seed():
    d = od.validate(_design(clients=7, ownership={'family': 'ONE_CLASS', 'holder': {'2': 3}},
                            history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]}))
    w = od.shares_matrix(d)
    rng = np.random.default_rng(0)
    classes = rng.integers(0, 8, size=5000)
    source_ids = rng.permutation(5000) * 3
    a = od.assign_owners(classes, w, seed=42, order=source_ids)
    b = od.assign_owners(classes, w, seed=42, order=source_ids)
    c = od.assign_owners(classes, w, seed=43, order=source_ids)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert (a >= 0).all()
    assert set(a[classes == 2]) == {3}, 'the holder takes the whole class'
    for cls in (0, 1, 7):
        counts = np.bincount(a[classes == cls], minlength=7)
        assert counts.max() - counts.min() <= 1, 'shared classes divide equally'
    # a permutation of the input rows with the same source ids gives the same ownership per row
    perm = rng.permutation(5000)
    a2 = od.assign_owners(classes[perm], w, seed=42, order=source_ids[perm])
    assert np.array_equal(a2, a[perm])


# ------------------------------------------------------------------ history
def test_draw_history_takes_the_declared_fraction_and_split_within_initial_classes():
    d = od.validate(_design(clients=7, ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7}},
                            history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]}))
    y = np.repeat([0, 1, 7, 2, 4], [1000, 20000, 5000, 300, 100])
    fit, cal, val = od.draw_history(d, y, seed=7)
    hist = np.concatenate((fit, cal, val))
    assert len(np.unique(hist)) == len(hist)
    assert set(y[hist]) <= {0, 1, 7}
    for cls, n in ((0, 1000), (1, 20000), (7, 5000)):
        total = int(np.floor(0.35 * n))
        assert int((y[hist] == cls).sum()) == total
        assert int((y[fit] == cls).sum()) == od.allocate(total, {0: 3, 1: 1, 2: 1})[0]
    assert od.history_counts(d, {0: 0, 1: 10, 7: 0})[0] == (0, 0, 0)


# ------------------------------------------------------------------ streams
def _legacy_windows(y, reserved, initial_counts, seed, arrivals, size, intervals, known_only):
    """A reference window builder that `od.build_windows` must reproduce exactly."""
    rng = np.random.default_rng(seed)
    available = np.ones(len(y), dtype=bool)
    available[reserved] = False
    pools = {c: rng.permutation(np.flatnonzero(available & (y == c))) for c in range(8)}
    cursors = {c: 0 for c in range(8)}
    windows = []
    for m in range(1, intervals + 1):
        arriving = {} if known_only else {c: n for c, onset, n in arrivals if m >= onset}
        demand = od.allocate(size - sum(arriving.values()), initial_counts)
        demand.update(arriving)
        parts = []
        for c, n in demand.items():
            part = pools[c][cursors[c]:cursors[c] + n]
            assert len(part) == n
            parts.append(part)
            cursors[c] += n
        windows.append(rng.permutation(np.concatenate(parts)))
    return np.asarray(windows, dtype=np.int64)


def test_the_window_builder_reproduces_the_production_builder_exactly():
    d = od.validate(_design(window_size=600, observation_intervals=6, final_round=9,
                            arrivals=[{'class': 2, 'onset': 2, 'per_client_per_window': 60, 'presentation': 'per_holder'},
                                      {'class': 4, 'onset': 4, 'per_client_per_window': 20, 'presentation': 'per_holder'}]))
    rng = np.random.default_rng(1)
    y = rng.choice(8, size=12000, p=[.03, .6, .08, .02, .03, .01, .01, .22])
    reserved = np.arange(0, 12000, 7)
    old = y[:4000]
    weights = {c: int(np.count_nonzero(old == c)) for c in d['initial_classes']}
    holdings = np.tile(np.bincount(y, minlength=8)[:, None], (1, 10))
    arrivals = od.arrival_counts(d, holdings)
    for known_only, seed in ((False, 42_000), (True, 142_000)):
        plan = od.window_plan(d, weights, {c: a[:, 0] for c, a in arrivals.items()}, known_only)
        mine = od.build_windows(y, reserved, plan, seed, 8)
        legacy = _legacy_windows(y, reserved, weights, seed, ((2, 2, 60), (4, 4, 20)), 600, 6, known_only)
        assert np.array_equal(mine, legacy)


def test_arrival_presentations_per_holder_federation_total_and_single_source():
    d = od.validate(_design(clients=4, ownership={'family': 'ONE_CLASS', 'holder': {'2': 1}},
                            history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]},
                            window_size=1000, observation_intervals=6, final_round=9,
                            arrivals=[{'class': 2, 'onset': 2, 'per_client_per_window': 50, 'presentation': 'per_holder'},
                                      {'class': 4, 'onset': 3, 'federation_per_window': 90, 'presentation': 'federation_total'},
                                      {'class': 5, 'onset': 2, 'per_client_per_window': 10, 'presentation': 'per_holder',
                                       'source': {'client': 3, 'windows': 2, 'rows_per_window': 40}}]))
    holdings = np.array([[100] * 4, [900] * 4, [0, 400, 0, 0], [50] * 4, [30, 30, 30, 90], [20] * 4, [5] * 4, [300] * 4])
    counts = od.arrival_counts(d, holdings)
    assert counts[2][:, 1].tolist() == [0, 50, 50, 50, 50, 50] and counts[2][:, [0, 2, 3]].sum() == 0
    assert counts[4][2].tolist() == [15, 15, 15, 45], 'federation total apportioned by holdings'
    assert counts[4][1].sum() == 0 and counts[4][2:].sum() == 90 * 4
    assert counts[5][1].tolist() == [0, 0, 0, 40] and counts[5][2].tolist() == [0, 0, 0, 40]
    assert counts[5][3].tolist() == [10, 10, 10, 10], 'after the concentrated windows every holder presents'


def test_the_supply_check_names_the_first_shortfall_and_the_feasible_horizon():
    d = od.validate(_design(clients=2, ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'1': 7}},
                            history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]},
                            window_size=100, observation_intervals=10, final_round=13,
                            arrivals=[{'class': 2, 'onset': 3, 'per_client_per_window': 10, 'presentation': 'per_holder'}]))
    # client 1 holds no DoS and little Benign: its background cannot fill ten windows
    holdings = np.array([[80, 30], [1200, 700], [200, 200], [0, 0], [0, 0], [0, 0], [0, 0], [400, 0]])
    weights = [{0: 80, 1: 1200, 7: 400}, {0: 30, 1: 700, 7: 0}]
    history = [{0: 28, 1: 420, 7: 140}, {0: 10, 1: 245, 7: 0}]
    arrivals = od.arrival_counts(d, holdings)
    report = od.supply_check(d, holdings, weights, history, arrivals)
    assert report['feasible'] is False
    short = report['clients'][1]['shortfalls']
    assert short and short[0]['stream'] == 'arrivals' and short[0]['class'] in (0, 1)
    assert report['clients'][0]['shortfalls'] == []
    assert report['initial_class_holdings_floor'] == int(np.ceil(100 * 10 / 0.65))
    m = od.max_feasible_intervals(d, holdings, weights, history, arrivals)
    assert 0 < m < 10
    trial = dict(d, observation_intervals=m, arrivals=[a for a in d['arrivals'] if a['onset'] <= m])
    assert od.supply_check(trial, holdings, weights, history, {c: a[:m] for c, a in arrivals.items()})['feasible']


def test_allocate_is_the_production_apportionment():
    assert od.allocate(100, {0: 1, 1: 1, 7: 1}) == {0: 34, 1: 33, 7: 33}
    assert od.allocate(0, {0: 1}) == {0: 0}
    with pytest.raises(DesignError, match='every weight is zero'):
        od.allocate(5, {0: 0, 1: 0})


# ------------------------------------------------------------------ re-owned fixtures
def _fixture_design(**over):
    import observation_fixture as of
    d = json.loads(json.dumps(of.FIXTURE_DESIGN))
    d.update(over)
    return d


DRAW = {'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]}


def _entry(fixture, role='calibration', **kw):
    import observation_fixture as of
    import observation_identity as oi
    with of.fixture_source(fixture.export):
        return oi.verify_entry(fixture.data, fixture.manifest, role, fixture.seed,
                               known_only=(role != 'arrival'), reserved_declared='45,46,47', **kw)


def test_a_seven_client_leave_one_out_fixture_builds_and_enters(tmp_path):
    import observation_fixture as of
    design = _fixture_design(name='fixture-loo7', clients=7, history=DRAW,
                             ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7, '1': 2, '2': 4}})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    manifest = fx.manifest
    assert manifest['ownership_path'] == 'reowned' and len(manifest['clients']) == 7
    holdings = np.array(manifest['holdings'])
    assert holdings[0, 7] == 0 and holdings[1, 2] == 0 and holdings[2, 4] == 0, 'the absent classes are absent'
    assert (holdings[:, 1] > 0).all() and (holdings[:, 0] > 0).all(), 'the shared background is everywhere'
    assert holdings[1:, 7].min() > 0
    # every exported training row is owned once; the excluded validation rows nowhere
    m = np.load(fx.data/'old_row_map.npz')
    assert len(np.unique(m['source_id'])) == 10*of.OLD_ROWS
    owned = np.concatenate([np.load(fx.data/f'source_ids{c}.npy') for c in range(7)])
    assert not np.isin(np.load(fx.data/'original_validation_ids.npy'), owned).any()
    assert not np.isin(np.load(fx.data/'additional_validation_ids.npy'), owned).any()
    # client 0's arrival stream never presents DoS, and its background is Benign and DDoS
    with np.load(fx.data/'roles0.npz') as z:
        y0 = np.load(fx.data/'y0.npy')
        counts = np.bincount(y0[z['windows'].ravel()], minlength=8)
    assert counts[7] == 0 and counts[1] > 0
    entry = _entry(fx)
    assert entry['components']['design']['clients'] == 7
    assert entry['components']['design']['ownership']['family'] == 'LEAVE_ONE_OUT'


def test_a_tampered_old_row_map_or_owned_validation_row_is_refused(tmp_path):
    import observation_fixture as of
    import observation_identity as oi
    design = _fixture_design(name='fixture-loo7', clients=7, history=DRAW,
                             ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7}})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    with of.fixture_source(fx.export):
        oi.reconcile_history(fx.data, fx.manifest)
        m = dict(np.load(fx.data/'old_row_map.npz'))
        good = m['export_position'].copy()
        m['export_position'][0], m['export_position'][1] = good[1], good[0]
        np.savez(fx.data/'old_row_map.npz', **m)
        with pytest.raises(oi.IdentityError, match='historical features differ|source ids disagree|cover export client'):
            oi.reconcile_history(fx.data, fx.manifest)
        m['export_position'] = good
        np.savez(fx.data/'old_row_map.npz', **m)
        oi.reconcile_history(fx.data, fx.manifest)
        # an excluded validation row that turns up owned
        ids = np.load(fx.data/'source_ids0.npy')
        ids[-1] = np.load(fx.data/'original_validation_ids.npy')[0]
        np.save(fx.data/'source_ids0.npy', ids)
        with pytest.raises(oi.IdentityError, match='excluded validation row is owned|not the export|not in this seed'):
            oi.reconcile_history(fx.data, fx.manifest)


def test_a_ten_client_half_benign_fixture_reowns_and_keeps_the_validation_exclusions(tmp_path):
    import observation_fixture as of
    # Skewing an arriving class under a per-holder presentation starves the light group's
    # windows and the supply check refuses it, so the skewed attack class here is Recon,
    # which does not arrive in the fixture. The windows are 400 rows because the light
    # group's DDoS holdings barely cover six 600-row windows.
    design = _fixture_design(name='fixture-halfbenign10', history=DRAW, window_size=400,
                             ownership={'family': 'HALF_BENIGN', 'heavy': 0.9, 'skewed': {'0': 'even', '3': 'odd'}})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    assert fx.manifest['ownership_path'] == 'reowned', 'changed ownership at ten clients re-owns the old rows'
    holdings = np.array(fx.manifest['holdings'])
    even, odd = holdings[0::2], holdings[1::2]
    assert even[:, 0].sum() > 8*odd[:, 0].sum() and odd[:, 3].sum() > 8*even[:, 3].sum()
    assert abs(even[:, 1].sum() - odd[:, 1].sum()) < 0.05*holdings[:, 1].sum(), 'DDoS stays shared'
    entry = _entry(fx)
    assert entry['components']['design']['ownership']['heavy'] == 0.9


def test_a_drawn_history_that_is_not_the_declared_draw_is_refused(tmp_path):
    import observation_fixture as of
    import observation_identity as oi
    design = _fixture_design(name='fixture-loo7', clients=7, history=DRAW,
                             ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7}})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    with np.load(fx.data/'roles3.npz') as z:
        roles = {k: z[k] for k in z}
    roles['fit'] = roles['fit'][1:]
    np.savez(fx.data/'roles3.npz', **roles)
    manifest = fx.manifest
    manifest['files']['roles3.npz'] = od.__dict__['__builtins__']['__import__']('build_observation_data').sha(fx.data/'roles3.npz')
    (fx.data/'manifest.json').write_text(json.dumps(manifest))
    with of.fixture_source(fx.export), pytest.raises(oi.IdentityError, match='not the declared draw'):
        oi.verify_design(fx.data, manifest)


# ------------------------------------------------------------------ tampering and declared draws
def _rehash(fx, manifest=None):
    """Rewrite the manifest with the current file hashes, as a tamperer who controls the
    corpus directory would."""
    from build_observation_data import sha
    manifest = fx.manifest if manifest is None else manifest
    manifest['files'] = {p.name: sha(p) for p in sorted(fx.data.iterdir()) if p.name != 'manifest.json'}
    (fx.data/'manifest.json').write_text(json.dumps(manifest))
    return manifest


def test_a_declared_draw_history_draws_under_export_ownership(tmp_path):
    """Eligibility for tape history is not selection of it. A ten-client STRATIFIED
    condition that declares a draw must draw, at its own fraction, and record its seeds."""
    import observation_fixture as of
    import observation_identity as oi
    import build_observation_data as builder
    for fraction in (0.2, 0.35):
        design = _fixture_design(name=f'fixture-draw-{fraction}', history={'source': 'draw', 'fraction': fraction, 'roles': [0.6, 0.2, 0.2]})
        assert od.tape_history_eligible(od.validate(design)) and not od.uses_tape_history(od.validate(design))
        fx = of.build_fixture(tmp_path/f'f{fraction}', seed=42, design=design)
        manifest = fx.manifest
        assert manifest['ownership_path'] == 'export' and manifest['history_seeds'] is not None
        tape = json.loads((fx.export/'inputs/tape.json').read_text())['client'][0]
        with np.load(fx.data/'roles0.npz') as z:
            assert not np.array_equal(z['fit'], np.asarray(tape['fit'])), 'the tape was used for a declared draw'
            y0 = np.load(fx.data/'y0.npy')
            hist = np.concatenate([z['fit'], z['cal'], z['val']])
        for c in (0, 1, 7):
            assert int((y0[hist] == c).sum()) == int(np.floor(fraction*int((y0 == c).sum())))
        # the preflight's history counts are the build's
        export = builder.load_export(fx.export)
        counts = builder.history_by_class(od.validate(design), export, y0, 0)
        assert counts == {c: int((y0[hist] == c).sum()) for c in (0, 1, 7)}
        _entry(fx)


def test_the_arrival_table_is_recomputed_from_the_declaration(tmp_path):
    """A declaration whose flat fields agree with it but whose data and recorded table
    do not is refused; so is a hand-edited window."""
    import observation_fixture as of
    import observation_identity as oi
    fx = of.build_fixture(tmp_path, seed=42)
    base = fx.manifest
    with of.fixture_source(fx.export):
        oi.verify_design(fx.data, base)
        # count, onset, source client and source duration, each with regenerated flat fields
        changes = [
            lambda a: a[0].__setitem__('per_client_per_window', a[0]['per_client_per_window'] + 1),
            lambda a: a[0].__setitem__('onset', a[0]['onset'] + 1),
            lambda a: a[0].__setitem__('source', {'client': 3, 'windows': 1, 'rows_per_window': 60}),
            lambda a: a[1].__setitem__('source', {'client': 4, 'windows': 2, 'rows_per_window': 20}),
        ]
        for change in changes:
            manifest = json.loads(json.dumps(base))
            change(manifest['design']['arrivals'])
            manifest.update(od.flat_fields(od.validate(manifest['design'])))
            manifest['clients'] = base['clients']
            with pytest.raises(oi.IdentityError, match='arrival_presentation|window .* presents'):
                oi.verify_design(fx.data, manifest)
        # a window that swaps one Mirai row for a background row, with the table untouched
        with np.load(fx.data/'roles0.npz') as z:
            roles = {k: z[k] for k in z}
        y0 = np.load(fx.data/'y0.npy')
        w = roles['windows'][1]
        mirai = np.flatnonzero(y0[w] == 2)[0]
        spare = np.setdiff1d(np.flatnonzero(y0 == 1), np.concatenate([roles['windows'].ravel(), roles['fit'], roles['cal'], roles['val']]))[0]
        roles['windows'][1, mirai] = spare
        np.savez(fx.data/'roles0.npz', **roles)
        manifest = _rehash(fx)
        with pytest.raises(oi.IdentityError, match='window 2 presents'):
            oi.verify_design(fx.data, manifest)


def test_holdings_and_ownership_are_held_to_the_declared_rule(tmp_path):
    import observation_fixture as of
    import observation_identity as oi
    design = _fixture_design(name='fixture-loo7', clients=7, history=DRAW,
                             ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7}})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    manifest = fx.manifest
    with of.fixture_source(fx.export):
        oi.verify_design(fx.data, manifest)
        # the same arrays under a declaration whose division they are not
        other = json.loads(json.dumps(manifest))
        other['design']['ownership'] = {'family': 'LEAVE_ONE_OUT', 'absent': {'1': 7}}
        other.update(od.flat_fields(od.validate(other['design'])))
        other['clients'] = manifest['clients']
        with pytest.raises(oi.IdentityError, match='not the declared ownership'):
            oi.verify_design(fx.data, other)


def _fine_fixture(tmp_path):
    """The declared 34-class fixture."""
    import observation_fixture as of
    return of.build_fixture(tmp_path, seed=42, design=of.FINE_DESIGN)


def test_the_fixture_source_is_drawn_at_the_design_s_class_count(tmp_path):
    """A 34-class design draws a source with all thirty-four classes in it: every class is
    held by some client and every declared arrival is presented to every client.

    The second half checks the eight-class draw: each coarse class written as its group's
    first subtype, with the labels and features row for row as the source seed gives them."""
    from includes.mapping import class_mapping_8
    import observation_fixture as of
    fine = of.build_fixture(tmp_path/'fine', seed=42, design=of.FINE_DESIGN)
    labels = np.load(fine.data/'source_labels.npy')
    assert sorted(np.unique(labels).tolist()) == list(range(34)), sorted(np.unique(labels).tolist())
    holdings = np.array(fine.manifest['holdings'])          # (clients, classes)
    assert (holdings > 0).all(), 'some class is held by no client'
    for arrival in of.FINE_DESIGN['arrivals']:
        presented = np.array(fine.manifest['arrival_presentation'][str(arrival['class'])])
        assert presented.sum() > 0, f"declared arrival {arrival['class']} presents nothing"
    # every client's stream really carries the arriving subtypes
    for cid in range(len(fine.manifest['clients'])):
        counts = fine.manifest['clients'][cid]['stream_counts']
        for arrival in of.FINE_DESIGN['arrivals']:
            assert counts[arrival['class']] > 0, (cid, arrival['class'])

    # The eight-class table.
    coarse_labels, coarse_features = of.source_table(8)
    rng = np.random.default_rng(of.SOURCE_SEED)
    classes = rng.choice(8, size=of.SOURCE_ROWS, p=of.CLASS_MIX)
    centres = rng.normal(scale=3.0, size=(8, of.FEATURES))
    expected = (centres[classes] + rng.normal(scale=0.4, size=(of.SOURCE_ROWS, of.FEATURES))
                ).astype(np.float32)
    subtype_of = np.array([min(c for c in range(34) if class_mapping_8[c] == g) for g in range(8)])
    assert np.array_equal(coarse_labels, subtype_of[classes])
    assert np.array_equal(coarse_features, expected)


def test_an_export_drawn_at_another_class_count_is_refused(tmp_path):
    """Sharing one export between two class counts gives a corpus whose historical rows
    come from one source table and whose added rows come from another. The export
    reconciliation would find it, several arrays later and with nothing in the message
    about the class count; this refuses it where the mismatch is."""
    import observation_fixture as of
    eight = of.build_fixture(tmp_path/'eight', seed=42)
    with pytest.raises(od.DesignError, match='drawn from the 8-class source table'):
        of.build_fixture(tmp_path/'mixed', seed=42, design=of.FINE_DESIGN, export=eight.export)
    # and the other way round
    fine = of.build_fixture(tmp_path/'fine', seed=42, design=of.FINE_DESIGN)
    with pytest.raises(od.DesignError, match='drawn from the 34-class source table'):
        of.build_fixture(tmp_path/'mixed2', seed=42, export=fine.export)


def test_a_history_role_with_no_row_is_refused_at_the_declaration_and_at_the_draw():
    """A client with no calibration rows never gets detector version 0: `client.py` skips
    creating it and every monitoring report the client writes carries the default
    `win_cov_rate` of 1.0, full coverage from a detector that does not exist.

    Two ways in, so two refusals. A declared zero share is refused where it is declared. A
    positive share that rounds to nothing on the holdings is only visible once the holdings
    are known, so it is refused at the draw."""
    zero = _design(clients=7, ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 2}},
                   history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.0, 0.4]})
    with pytest.raises(DesignError, match='each positive'):
        od.validate(zero)

    tiny = od.validate(_design(clients=7, ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 2}},
                               history={'source': 'draw', 'fraction': 0.0001,
                                        'roles': [0.6, 0.2, 0.2]}))
    y = np.repeat(np.array(tiny['initial_classes']), 300)
    with pytest.raises(DesignError, match='a role with no row leaves the client without'):
        od.draw_history(tiny, y, 42)

    # And an ordinary declaration on the same holdings still draws all three.
    ok = od.validate(_design(clients=7, ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 2}},
                             history=DRAW))
    fit, cal, val = od.draw_history(ok, y, 42)
    assert len(fit) and len(cal) and len(val)
    assert not (set(fit.tolist()) & set(cal.tolist()) & set(val.tolist()))


def test_a_history_with_an_empty_role_is_refused_through_the_planner_and_at_entry(tmp_path, monkeypatch):
    """The ways a client can end up with an empty history role, and the places that is
    refused.

    A client with no calibration rows never gets detector version 0: `client.py` skips
    creating it and the client then reports `win_cov_rate: 1.0` every round, full coverage
    from a detector that does not exist.

    The refusal is in `plan_corpus`, which the builder and the supply preflight both run,
    so a certificate and a build agree; and in entry verification, which checks a corpus
    that already exists."""
    import build_observation_data as builder
    import design_base_observation as dbo
    import observation_fixture as of
    import observation_identity as oi

    # 1. The tape, whose roles the planner reads from the export rather than deriving.
    export_root = of.build_export(tmp_path/'tape', 42)
    tape = json.loads((export_root/'inputs/tape.json').read_text())
    tape['client'][3]['fit'] += tape['client'][3]['cal']
    tape['client'][3]['cal'] = []
    (export_root/'inputs/tape.json').write_text(json.dumps(tape))
    manifest = json.loads((export_root/'manifest.json').read_text())
    manifest['files']['inputs/tape.json'] = builder.sha(export_root/'inputs/tape.json')
    manifest['identity'] = hashlib.sha256(json.dumps(
        {k: manifest['files'][k] for k in sorted(manifest['files'])}, sort_keys=True).encode()).hexdigest()
    (export_root/'manifest.json').write_text(json.dumps(manifest))
    labels, _ = of.source_table(8)
    with pytest.raises(DesignError, match="client 3 realises .*'cal': 0"):
        builder.plan_corpus(od.validate(of.FIXTURE_DESIGN), labels, 42,
                            builder.load_export(export_root))

    # 2. A declared split that rounds away on the holdings, through the certificate as
    #    well as the build.
    tiny = od.validate(_fixture_design(name='fixture-tiny-history', clients=7, window_size=100,
                                       history={'source': 'draw', 'fraction': 0.0001,
                                                'roles': [0.6, 0.2, 0.2]},
                                       ownership={'family': 'ONE_CLASS',
                                                  'holder': {'1': 0, '2': 1, '7': 2}}))
    (tmp_path/'labels').mkdir()
    np.save(tmp_path/'labels'/'source_labels.npy', labels.astype(np.uint8))
    plain = of.build_export(tmp_path/'plain', 42)
    with pytest.raises(DesignError, match='a role with no row'):
        builder.plan_corpus(tiny, labels, 42, builder.load_export(plain))
    report = dbo.supply_report(tiny, 42, tmp_path/'labels', source=plain)
    assert report['feasible'] is False and report['builder_refusal']
    assert any('THE BUILDER REFUSES' in line for line in dbo.summary_lines(report)), \
        dbo.summary_lines(report)

    # 3. And an ownership that starves a client of its initial classes altogether reports
    #    rather than raising: `benign_share_of_window` is None there, and the report still
    #    carries the refusal.
    starved = od.validate(_fixture_design(name='fixture-starved', clients=7, window_size=100,
                                          history=DRAW,
                                          ownership={'family': 'ONE_CLASS',
                                                     'holder': {'0': 0, '1': 0, '7': 0}}))
    starved_report = dbo.supply_report(starved, 42, tmp_path/'labels', source=plain)
    assert starved_report['feasible'] is False
    lines = dbo.summary_lines(starved_report)
    assert any('not planned' in line for line in lines), lines

    # 4a. The draw side at entry. `draw_history` raises a DesignError, and entry
    #     verification reports that as an entry failure, an IdentityError, so a corpus
    #     whose declared draw leaves a role empty is refused rather than crashing entry.
    loo = of.build_fixture(tmp_path/'loo', seed=42, design=od.validate(
        _fixture_design(name='fixture-loo-entry', clients=7, history=DRAW,
                        ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 2}})))
    with of.fixture_source(loo.export):
        oi.reconcile_history(loo.data, loo.manifest, loo.export)
        manifest = loo.manifest
        oi.verify_design(loo.data, manifest)                  # the ordinary corpus enters
        vanishing = json.loads(json.dumps(manifest))
        vanishing['history'] = {'source': 'draw', 'fraction': 0.0001, 'roles': [0.6, 0.2, 0.2]}
        vanishing['design'] = {**vanishing['design'], 'history': vanishing['history']}
        with pytest.raises(oi.IdentityError, match='a role with no row'):
            oi.verify_design(loo.data, vanishing)

    # 4b. The tape side at entry, read off the export and checked directly.
    fx = of.build_fixture(tmp_path/'ok', seed=42)
    with of.fixture_source(fx.export):
        oi.reconcile_history(fx.data, fx.manifest, fx.export)      # the ordinary corpus enters
        entry = json.loads((fx.export/'inputs/tape.json').read_text())
        entry['client'][2]['fit'] += entry['client'][2]['val']
        entry['client'][2]['val'] = []
        (fx.export/'inputs/tape.json').write_text(json.dumps(entry))
        with np.load(fx.data/'roles2.npz') as z:
            kept = {k: z[k] for k in z.files}
        np.savez(fx.data/'roles2.npz', **{**kept,
                                          'fit': np.concatenate((kept['fit'], kept['val'])),
                                          'val': np.empty(0, dtype=np.int64)})
        with pytest.raises(oi.IdentityError, match='no historical val rows'):
            oi.reconcile_history(fx.data, _rehash(fx), fx.export)


def test_an_arrival_no_client_holds_is_refused_rather_than_never_arriving(tmp_path, monkeypatch):
    """`arrival_counts` gives the declared rows to the clients that hold the class. A class
    nobody holds gets them to nobody, every window is zero, and the per-client supply
    checks would be satisfied by demanding nothing, so the class would never arrive. At
    eight classes every dataset class has rows; at thirty-four a declared subtype can be
    absent from the rows.

    Class 30 is a Web subtype. The source here carries none of it: a subtype named in a
    declaration that the rows do not contain. Driven
    through `plan_corpus`, which is what both the builder and the supply preflight run
    before any array exists."""
    import build_observation_data as builder
    import observation_fixture as of
    design = od.validate({**json.loads(json.dumps(of.FINE_DESIGN)),
                          'name': 'fixture-fine34-unheld',
                          'arrivals': [{'class': 30, 'onset': 2, 'per_client_per_window': 5,
                                        'presentation': 'per_holder'}]})
    labels, features = of.source_table(34)
    labels = labels.copy()
    labels[labels == 30] = 29                # another Web subtype, so the group is still there
    assert not (labels == 30).any()
    # The export is built from the same table, or its recorded subtypes would not be these.
    monkeypatch.setattr(of, 'source_table', lambda num_classes=8: (labels, features))
    export = builder.load_export(of.build_export(tmp_path/'export', 42, num_classes=34))
    with pytest.raises(od.DesignError, match='no client holds a row of arriving class'):
        builder.plan_corpus(design, labels, 42, export)

    # And the supply preflight, which certifies a condition before it is built, reports the
    # refusal too instead of printing a feasible design.
    import design_base_observation as dbo
    K = design['clients']
    holdings = np.full((34, K), 100, dtype=np.int64)
    holdings[30] = 0                         # the arriving class, held by nobody
    report = od.supply_check(design, holdings,
                             [{c: 10 for c in design['initial_classes']}]*K,
                             [{c: 1 for c in design['initial_classes']}]*K,
                             od.arrival_counts(design, holdings))
    assert report['unheld_arrivals'] == [30] and not report['feasible']
    lines = dbo.summary_lines({**report, 'seed': 42, 'largest_feasible_prefix': 0})
    assert any('NO CLIENT HOLDS' in line and '[30]' in line for line in lines), lines


def test_fine_test_labels_are_bound_from_the_artefact_not_the_manifest(tmp_path):
    """A within-coarse-class subtype change in the corpus's test labels, with the
    manifest's own hash updated, is refused; a changed artefact changes the identity."""
    import observation_fixture as of
    import observation_identity as oi
    import build_observation_data as builder
    fx = _fine_fixture(tmp_path)
    manifest = fx.manifest
    assert manifest['num_classes'] == 34 and manifest['test_labels']['test_y34_sha256']
    with of.fixture_source(fx.export):
        identity, components = oi.procedure_identity(fx.data, manifest, fx.export)
        assert components['test_population']['test_y34_sha256'] == manifest['test_labels']['test_y34_sha256']
        oi.reconcile_history(fx.data, manifest, fx.export)
        # the corpus's test labels altered within DDoS (subtype 1 -> 2), local hash updated
        (fx.data/'test_y.npy').unlink()
        y34 = np.load(builder.subtypes_artefact(fx.export)/'test_y34.npy')
        y34[np.flatnonzero(y34 == 1)[0]] = 2
        np.save(fx.data/'test_y.npy', y34)
        manifest['test_labels']['test_y34_sha256'] = builder.sha(fx.data/'test_y.npy')
        manifest = _rehash(fx, manifest)
        same, _ = oi.procedure_identity(fx.data, manifest, fx.export)
        assert same == identity, 'the identity binds the artefact beside the export, not the corpus copy'
        with pytest.raises(oi.IdentityError, match='names other 34-class test labels|not the recovered artefact'):
            oi.reconcile_history(fx.data, manifest, fx.export)
        # the artefact itself altered within DDoS: the identity moves and its provenance fails
        art = builder.subtypes_artefact(fx.export)
        np.save(art/'test_y34.npy', y34)
        with pytest.raises(oi.IdentityError, match='do not verify'):
            oi.procedure_identity(fx.data, manifest, fx.export)
        prov = json.loads((art/'provenance.json').read_text())
        prov['files']['test_y34.npy'] = builder.sha(art/'test_y34.npy')
        (art/'provenance.json').write_text(json.dumps(prov))
        moved, _ = oi.procedure_identity(fx.data, manifest, fx.export)
        assert moved != identity


def test_an_artefact_without_passing_checks_is_refused(tmp_path):
    import observation_fixture as of
    import build_observation_data as builder
    fx = _fine_fixture(tmp_path)
    art = builder.subtypes_artefact(fx.export)
    prov = json.loads((art/'provenance.json').read_text())
    prov['checks'] = {}
    (art/'provenance.json').write_text(json.dumps(prov))
    with pytest.raises(DesignError, match='lack a passing check'):
        builder.verify_subtypes_artefact(fx.export, json.loads((fx.export/'manifest.json').read_text()))


def test_coordinated_source_id_corruption_is_refused(tmp_path):
    """The map and the client arrays agreeing with each other proves nothing; both are
    anchored to the export's positions in a recomputed selection."""
    import observation_fixture as of
    import observation_identity as oi
    design = _fixture_design(name='fixture-loo7', clients=7, history=DRAW,
                             ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7}})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    manifest = fx.manifest
    with of.fixture_source(fx.export):
        oi.reconcile_history(fx.data, manifest, fx.export)
        m = dict(np.load(fx.data/'old_row_map.npz'))
        m['source_id'] = m['source_id'] + 1_000_000_000
        np.savez(fx.data/'old_row_map.npz', **m)
        for cid in range(7):
            ids = np.load(fx.data/f'source_ids{cid}.npy')
            nold = manifest['clients'][cid]['old_training_rows']
            ids[:nold] += 1_000_000_000
            np.save(fx.data/f'source_ids{cid}.npy', ids)
        manifest = _rehash(fx, manifest)
        with pytest.raises(oi.IdentityError, match="not the export's source rows|outside the source"):
            oi.reconcile_history(fx.data, manifest, fx.export)


def test_map_columns_and_destinations_are_validated(tmp_path):
    import observation_fixture as of
    import observation_identity as oi
    design = _fixture_design(name='fixture-loo7', clients=7, history=DRAW,
                             ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7}})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    manifest = fx.manifest
    good = dict(np.load(fx.data/'old_row_map.npz'))
    with of.fixture_source(fx.export):
        # two exported rows sent to one place
        m = {k: v.copy() for k, v in good.items()}
        m['new_position'][1] = m['new_position'][0]; m['new_cid'][1] = m['new_cid'][0]
        np.savez(fx.data/'old_row_map.npz', **m)
        with pytest.raises(oi.IdentityError):
            oi.reconcile_history(fx.data, _rehash(fx, manifest), fx.export)
        # a float column
        m = {k: v.copy() for k, v in good.items()}
        m['export_position'] = m['export_position'].astype(np.float64)
        np.savez(fx.data/'old_row_map.npz', **m)
        with pytest.raises(oi.IdentityError, match='not one integer per mapped row'):
            oi.reconcile_history(fx.data, _rehash(fx, manifest), fx.export)
        # a recorded old order that is not the labels' selection
        np.savez(fx.data/'old_row_map.npz', **good)
        old = np.load(fx.data/'old_source_order.npy'); old[0], old[1] = old[1], old[0]
        np.save(fx.data/'old_source_order.npy', old)
        with pytest.raises(oi.IdentityError, match='old_source_order.npy is not the historical selection'):
            oi.reconcile_history(fx.data, _rehash(fx, manifest), fx.export)


def test_the_builder_refuses_an_infeasible_design_before_any_client_array(tmp_path, monkeypatch):
    """Through the production build entry point, an infeasible declaration stops at
    the supply check with client, class and stream named, leaving no client arrays."""
    import observation_fixture as of
    import build_observation_data as builder
    labels, _ = of.source_table()
    export = of.build_export(tmp_path, seed=42)
    monkeypatch.setattr(builder, 'read_source_labels', lambda raw, dest: (labels, [], []))
    infeasible = _fixture_design(name='fixture-too-long', observation_intervals=40, final_round=45)
    dest = tmp_path/'corpus'
    with pytest.raises(DesignError, match=r'infeasible: client \d+, (arrivals|known_only) stream, class \d+: demand'):
        builder.build(tmp_path/'raw', dest, seed=42, design=infeasible, source=export)
    assert not list(dest.glob('x*.npy')) and not list(dest.glob('roles*.npz')) and not list(dest.glob('y*.npy'))
    assert (dest/'building.json').exists(), 'the refusal came after the directory was opened, before any array'


def test_the_prefix_search_is_named_for_what_it_is():
    d = od.validate(od.REPRODUCTION)
    holdings = np.tile(np.array([15348, 476433, 36912, 4969, 6805, 351, 181, 113237])[:, None], (1, 10))
    weights = [{0: 5358, 1: 166816, 7: 39585}]*10
    history = [{0: 5358, 1: 166816, 7: 39585}]*10
    arrivals = od.arrival_counts(d, holdings)
    assert od.largest_feasible_prefix(d, holdings, weights, history, arrivals) == 20
    longer = dict(d, observation_intervals=26, final_round=57)
    assert od.largest_feasible_prefix(longer, holdings, weights, history, od.arrival_counts(longer, holdings)) == 21


# ------------------------------------------------------------------ ownership held to the planner's allocation
def _grouped_source_table():
    """The fixture's source with every class spread unevenly over all of its subtypes,
    DDoS over twelve. The builder's fold and validation split stratify by subtype, so the
    rounding of several subtypes accumulates in one coarse class and the additions per
    client differ by more than two."""
    import observation_fixture as of
    from includes.mapping import class_mapping_8
    labels, features = of.source_table()
    coarse = od.coarse_lookup()[labels]
    rng = np.random.default_rng(2)
    grouped = np.empty_like(labels)
    for g in range(8):
        subtypes = [c for c in range(34) if class_mapping_8[c] == g]
        rows = np.flatnonzero(coarse == g)
        weights = 0.7 ** np.arange(len(subtypes))
        grouped[rows] = rng.choice(subtypes, size=len(rows), p=weights/weights.sum())
    return grouped, features


def _coarse_spread_of_additions(data, manifest):
    added = np.stack([np.bincount(np.load(data/f'y{cid}.npy')[int(c['old_training_rows']):], minlength=8)
                      for cid, c in enumerate(manifest['clients'])], axis=1)
    return added.max(axis=1) - added.min(axis=1)


def _swap_two_additions_of_one_subtype(data, manifest, labels, a, b):
    """Exchange one added row between clients a and b, choosing rows of the same subtype,
    so every count, label array, holding, window and coarse spread is unchanged and only
    which client owns which row differs."""
    ids = {cid: np.load(data/f'source_ids{cid}.npy') for cid in (a, b)}
    nold = {cid: int(manifest['clients'][cid]['old_training_rows']) for cid in (a, b)}
    j = nold[b]
    i = nold[a] + int(np.flatnonzero(labels[ids[a][nold[a]:]] == labels[ids[b][j]])[0])
    ids[a][i], ids[b][j] = ids[b][j], ids[a][i]
    for cid in (a, b):
        np.save(data/f'source_ids{cid}.npy', ids[cid])


def test_grouped_subtypes_enter_and_a_changed_allocation_is_refused(tmp_path, monkeypatch):
    """Ownership is held to the planner's allocation, not to a bound on coarse counts.
    A corpus whose additions spread by more than two across clients enters; the same
    corpus with two same-subtype rows exchanged between clients, which no count-based
    check can see, is refused at step 3 while step 4 still accepts it."""
    import observation_fixture as of
    import observation_identity as oi
    table = _grouped_source_table()
    monkeypatch.setattr(of, 'source_table', lambda num_classes=8: table)
    fx = of.build_fixture(tmp_path, seed=42)
    manifest = fx.manifest
    labels = np.load(fx.data/'source_labels.npy')
    assert len(np.unique(labels)) > 8, 'the grouped source did not take'
    spread = _coarse_spread_of_additions(fx.data, manifest)
    assert spread.max() > 2, f'the grouped source does not spread additions by more than two: spread {spread.tolist()}'
    assert manifest['ownership_path'] == 'export'
    _entry(fx)
    with of.fixture_source(fx.export):
        # a validation split that is not the planner's
        kept = np.load(fx.data/'validation_ids0.npy')
        np.save(fx.data/'validation_ids0.npy', kept[:-1])
        with pytest.raises(oi.IdentityError, match='validation rows are not the allocation'):
            oi.reconcile_history(fx.data, _rehash(fx), fx.export)
        np.save(fx.data/'validation_ids0.npy', kept)
        oi.reconcile_history(fx.data, _rehash(fx), fx.export)
        # the same counts under another allocation
        _swap_two_additions_of_one_subtype(fx.data, manifest, labels, 0, 1)
        manifest = _rehash(fx)
        assert np.array_equal(_coarse_spread_of_additions(fx.data, manifest), spread)
        oi.verify_design(fx.data, manifest)
        with pytest.raises(oi.IdentityError, match="owned source rows are not the ownership planner's allocation"):
            oi.reconcile_history(fx.data, manifest, fx.export)


def test_a_reowned_corpus_is_held_to_the_planner_too(tmp_path):
    import observation_fixture as of
    import observation_identity as oi
    design = _fixture_design(name='fixture-loo7', clients=7, history=DRAW,
                             ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7}})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    manifest = fx.manifest
    assert manifest['ownership_path'] == 'reowned'
    _entry(fx)
    labels = np.load(fx.data/'source_labels.npy')
    _swap_two_additions_of_one_subtype(fx.data, manifest, labels, 1, 2)
    manifest = _rehash(fx)
    with of.fixture_source(fx.export):
        oi.verify_design(fx.data, manifest)
        with pytest.raises(oi.IdentityError, match="owned source rows are not the ownership planner's allocation"):
            oi.reconcile_history(fx.data, manifest, fx.export)


@pytest.mark.realdata
@pytest.mark.parametrize('seed', [42, 43, 44])
def test_the_real_reproduction_corpora_enter_the_planner_check_and_a_change_is_refused(seed, tmp_path):
    """Read-only on the real corpora: the reproduction declaration's allocation is what the
    seed 42 to 44 corpora record, their coarse spreads exceed two, and an exchange of two
    same-subtype rows between clients is refused."""
    import build_observation_data as builder
    import observation_identity as oi
    data = builder.DEFAULT.parent/f'stream20-seed{seed}'
    if not (data/'manifest.json').is_file() or not (builder.SOURCE/'manifest.json').is_file():
        pytest.skip('the real corpus and export are not on this machine')
    manifest = json.loads((data/'manifest.json').read_text())
    design = od.validate(od.REPRODUCTION)
    selection = oi.recomputed_selection(data, manifest)
    plan = oi.planned_ownership(design, data, manifest, builder.SOURCE, selection)
    labels = selection[0]
    assert _coarse_spread_of_additions(data, manifest).max() > 2
    oi.verify_planned_ownership(design, data, manifest, plan, labels)
    copy = tmp_path/'corpus'
    copy.mkdir()
    for p in data.iterdir():
        (copy/p.name).symlink_to(p)
    for cid in (3, 4):
        (copy/f'source_ids{cid}.npy').unlink()
        np.save(copy/f'source_ids{cid}.npy', np.load(data/f'source_ids{cid}.npy'))
    _swap_two_additions_of_one_subtype(copy, manifest, labels, 3, 4)
    with pytest.raises(oi.IdentityError, match="owned source rows are not the ownership planner's allocation"):
        oi.verify_planned_ownership(design, copy, manifest, plan, labels)
