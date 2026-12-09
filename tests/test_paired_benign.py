import copy
import json
import numpy as np
import pytest
import observation_design as od
import observation_identity as oi
import observation_protocol as protocol
import observation_fixture as fixture
import paired_benign as paired
import paired_benign_fixture as pf
from build_observation_data import sha


@pytest.fixture(scope='module')
def corpora(tmp_path_factory):
    root = tmp_path_factory.mktemp('paired-benign')
    known, export, first = pf.make(root, 8000, 'known_only')
    arrivals, _, second = pf.make(root, 8001, 'arrival', export)
    with fixture.fixture_source(export):
        yield known, arrivals, export, first, second


def test_paired_roles_and_windows_conserve_ids_and_benign_absence(corpora):
    for plan in corpora[3:]:
        for c in paired.CONDITIONS:
            entries = plan['clients'][c]
            all_ids = np.concatenate([e['source_ids'] for e in entries])
            assert len(np.unique(all_ids)) == len(all_ids)
            assert np.array_equal(np.sort(all_ids), plan['selected_ids'])
            assert not np.intersect1d(all_ids, plan['reserved_ids']).size
            for r in paired.ROLES:
                got = np.concatenate([e['source_ids'][e['roles'][r]] for e in entries])
                assert np.array_equal(np.sort(got), plan['global_roles'][r])
            for m, want in enumerate(plan['global_windows']):
                got = np.concatenate([e['source_ids'][e['windows'][m]] for e in entries])
                assert np.array_equal(np.sort(got), want)
            for cid, e in enumerate(entries):
                hist = np.concatenate(list(e['roles'].values()))
                all_used = np.concatenate([hist, e['windows'].ravel()])
                assert len(np.unique(all_used)) == len(all_used)
                if c == 'halfbenign' and cid % 2 == 0:
                    assert set(e['y']) == {0}
        assert len(np.unique(np.concatenate(plan['global_windows']))) == sum(map(len, plan['global_windows']))
    assert not np.array_equal(corpora[3]['global_roles']['fit'], corpora[4]['global_roles']['fit'])


def test_entry_verification_and_real_budget_configuration(corpora, tmp_path):
    for data, kind, seed in ((corpora[0], True, 8000), (corpora[1], False, 8001)):
        for c in paired.CONDITIONS:
            path = data / c
            manifest = json.loads((path / 'manifest.json').read_text())
            entry = oi.verify_entry(path, manifest, 'reference', seed, known_only=kind)
            assert entry['components']['design']['paired_construction'] == paired.VERSION
            for policy in ('session', 'periodic'):
                cfg = protocol.configuration(path, tmp_path, known_only=kind,
                    seed=seed, acquisition=policy, role='calibration' if kind else 'arrival')
                ann = cfg['annotation']
                assert ann['budget_per_client'] == 11 and ann['total_budget'] == 2094
                assert ann['sessions']['ceiling'] == 89
                assert all(ann[k] == v for k, v in manifest['ordinary_draws'].items())
                assert ann['min_consistent'] == 30 and ann['confirmation_window_rounds'] == 2
                assert ann['evidence']['rate_min_support'] == 25
                assert ann['evidence']['mmd_min_support'] == 50
            with pytest.raises(oi.IdentityError, match='stream kind'):
                oi.verify_entry(path, manifest, 'reference', seed, known_only=not kind)


def test_ownership_tampering_is_rejected_even_after_rehash(corpora):
    data = corpora[1] / 'halfbenign'
    path = data / 'source_ids0.npy'
    original = path.read_bytes()
    manifest = json.loads((data / 'manifest.json').read_text())
    ids = np.load(path); ids[0], ids[1] = ids[1], ids[0]
    try:
        np.save(path, ids)
        manifest['files'][path.name] = sha(path)
        with pytest.raises(oi.IdentityError, match='source_ids differs'):
            oi.reconcile_history(data, manifest)
    finally:
        path.write_bytes(original)


def test_history_and_window_tampering_rejected(corpora):
    data = corpora[1] / 'stratified'
    path = data / 'roles0.npz'
    original = path.read_bytes()
    manifest = json.loads((data / 'manifest.json').read_text())
    with np.load(path) as z:
        base = {k: z[k].copy() for k in z.files}
    try:
        for key in ('fit', 'windows'):
            changed = copy.deepcopy(base); changed[key].flat[0] = -1
            np.savez(path, **changed)
            with pytest.raises(oi.IdentityError, match='differ.* from'):
                oi.reconcile_history(data, manifest)
    finally:
        path.write_bytes(original)


def test_new_calibration_design_is_separate(corpora):
    components = []
    for c in paired.CONDITIONS:
        path = corpora[0] / c
        manifest = json.loads((path / 'manifest.json').read_text())
        components.append(oi.procedure_identity(path, manifest)[1])
    assert any('ownership' in p for p in oi.compatibility_problems(*components))
    changed = copy.deepcopy(components[0]); changed['design']['ordinary_draws']['audit_draw'] += 1
    assert any('ordinary_draws' in p for p in oi.compatibility_problems(components[0], changed))


def test_prior_allocator_keeps_validation_learning_and_candidate_remainder():
    from lifecycle import LifecycleSettings, reserve
    st = LifecycleSettings(budget_per_client=11, **paired.declaration('halfbenign')['ordinary_draws'])
    r = reserve(11, st, False, 0, 0, 1)
    assert (r.audit, r.investigation, r.candidates) == (2, 7, 2)
    r = reserve(11, st, True, 1, 1, 1)
    assert (r.audit, r.learning, r.validation, r.regional, r.investigation, r.candidates) == (2, 2, 1, 2, 4, 0)


def test_invalid_declarations_and_unpaired_changes_refused():
    d = paired.declaration('halfbenign')
    for key, value in [('window_size', 0), ('run_cap', True), ('subset_percent', 30),
                       ('ordinary_draws', {'audit_draw': 2}), ('sampling', {}), ('name', 'none')]:
        changed = copy.deepcopy(d); changed[key] = value
        with pytest.raises(od.DesignError):
            od.validate(changed)
    changed = copy.deepcopy(d); changed['unrecognised'] = 1
    with pytest.raises(od.DesignError):
        od.validate(changed)
    labels, _ = fixture.source_table()
    ds = pf.designs(); ds['stratified']['window_size'] += 1
    with pytest.raises(od.DesignError, match='differ beyond'):
        paired.plan_pair(labels, 8000, ds, 'arrival')


def test_recorded_counts_cannot_disagree_with_materialised_roles(corpora):
    data = corpora[1] / 'halfbenign'
    manifest = json.loads((data / 'manifest.json').read_text())
    manifest['clients'][0]['historical_fit'] += 1
    with pytest.raises(oi.IdentityError, match='historical_fit'):
        oi.reconcile_history(data, manifest)


