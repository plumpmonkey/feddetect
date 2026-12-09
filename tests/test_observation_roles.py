"""The run roles, the feedback policy where the server and the client read it, the
adaptation switch, and the counts the runners read from the manifest.

The server and client checks run on the production functions themselves,
`improved_server._process_annotation_reports` and `client.FlowerClient._annotation_round`,
through the in-process harness, so the guard is exercised where the run reads it. The
runner-level checks, a calibration run under observational feedback on a shifted stream
and a non-adaptive run through `run_observation_annotated.run`, are stages 14 and 15 of
`preflight_observation.py`.
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import harness as H  # noqa: E402
import client as client_module  # noqa: E402
import improved_server as srv  # noqa: E402
import observation_design as od  # noqa: E402
import observation_identity as oi  # noqa: E402
import observation_protocol as op  # noqa: E402
import run_observation_annotated as annotated  # noqa: E402
import set_alarm_k  # noqa: E402
from knowledge import ClientKnowledgeState  # noqa: E402
from lifecycle import AlarmRule  # noqa: E402

pytestmark = pytest.mark.usefixtures('fixture_configuration')

# The lifecycle harness's operating point, with the session contract on and the
# permanent drain off, small enough that a federation runs in seconds.
ACFG = {'budget_per_client': 60, 'total_budget': 1200, 'fpr': 0.02,
        'audit_draw': 10, 'learning_draw': 10, 'val_draw': 10, 'region_draw': 10,
        'investigation_cap': 40, 'min_region_audit': 8, 'region_cal_target': 30,
        'min_region': 10, 'null_windows': 20, 'mmd_subsample': 100,
        'min_version_samples': 30, 'update_check_interval': 2, 'stream_fraction': 0.3,
        'min_local_val': 10, 'alarm_k': 3.0, 'alarm_k_local': None, 'exception_rounds': 2,
        'version_new_class_max_flag': 0.2, 'version_fpr_tolerance': 4.0,
        'min_consistent': 12, 'confirmation_window_rounds': 2, 'learning_rounds': 4,
        'trigger': 'alarm', 'arm': 'local', 'moment_batch': 20, 'benign_class': 0,
        'validation_trigger': 'routine', 'evidence_mode': 'on',
        'post_discovery_budget_per_client': 0, 'post_discovery_drain_rounds': 2,
        'label_release_lag': 1, 'sessions': {'enabled': True, 'trigger': 'alarm'}}
SCFG = {'window_size': 300, 'monitoring_rounds': 18, 'initial_training_rounds': 2,
        'arrivals': {3: {2: 0.10}}, 'mixture': {}}
PER = {0: 13000, 1: 6000, 2: 2200}
RECORD = {'reserved': '45,46,47', 'seeds': '42'}


# ------------------------------------------------------------------ the roles
def test_the_nonadaptive_role_is_an_arrival_consumer():
    assert 'nonadaptive' in oi.ROLES and 'nonadaptive' in oi.CONSUMER_ROLES
    assert annotated.KNOWN_ONLY_BY_ROLE['nonadaptive'] is False
    assert annotated.stream_for_role('nonadaptive') is False
    with pytest.raises(ValueError, match='observes arrivals'):
        annotated.stream_for_role('nonadaptive', known_only=True)
    # the arrival seed rule: never a reserved control seed, any other seed
    with pytest.raises(oi.IdentityError, match='reserved for control'):
        oi.check_seed_role('nonadaptive', 45, RECORD)
    oi.check_seed_role('nonadaptive', 43, RECORD)
    oi.check_seed_role('nonadaptive', 42, RECORD)


def test_configuration_derives_the_policy_keys_from_the_role_alone(tmp_path, monkeypatch):
    def cfg_for(role):
        return op.configuration(Path('/nonexistent'), tmp_path, procedure_identity='fixed', role=role)
    expected = {'calibration': ('observational', 'enabled'), 'control': ('intervening', 'enabled'),
                'arrival': ('intervening', 'enabled'), 'nonadaptive': ('intervening', 'disabled'),
                None: ('intervening', 'enabled')}
    for role, (feedback, adaptation) in expected.items():
        ann = cfg_for(role)['annotation']
        assert (ann['feedback'], ann['adaptation']) == (feedback, adaptation), role
    with pytest.raises(ValueError, match='no feedback policy'):
        cfg_for('reference')
    # a caller without a corpus gets the production counts; a configuration file that
    # carries either key is refused rather than read
    cfg = cfg_for('arrival')
    assert (cfg['num_classes'], cfg['num_clients']) == (8, 10)
    real = op.yaml.safe_load

    def smuggled(text):
        loaded = real(text)
        loaded['annotation']['feedback'] = 'intervening'
        return loaded
    monkeypatch.setattr(op.yaml, 'safe_load', smuggled)
    with pytest.raises(ValueError, match='set by the run role'):
        cfg_for('calibration')


def test_feedback_and_adaptation_are_outside_the_calibration_scope(tmp_path):
    assert {'annotation.feedback', 'annotation.adaptation'} <= set(set_alarm_k.SCOPE_EXCLUDED)
    scopes = {}
    for role, known_only in (('calibration', True), ('control', True), ('arrival', False), ('nonadaptive', False)):
        cfg = op.configuration(Path('/nonexistent'), tmp_path, known_only=known_only,
                               procedure_identity='fixed', acquisition='session', role=role)
        scopes[role] = set_alarm_k.scope_token(set_alarm_k.calibration_scope(cfg))
    assert len(set(scopes.values())) == 1, 'the roles differ in scope by more than the excluded keys'
    # and they really do differ in the keys the scope excludes
    a = op.configuration(Path('/nonexistent'), tmp_path, procedure_identity='fixed', role='calibration')
    b = op.configuration(Path('/nonexistent'), tmp_path, procedure_identity='fixed', role='nonadaptive')
    assert a['annotation']['feedback'] != b['annotation']['feedback']
    assert a['annotation']['adaptation'] != b['annotation']['adaptation']


# ------------------------------------------------------------------ the client's alarm rule
def test_the_alarm_rule_is_inert_under_observational_feedback():
    live = AlarmRule.from_config({'alarm_k': 3.0, 'alarm_k_local': 5.0, 'min_region': 10}, ['1'])
    assert live.alarms('1', 0.0, 0.0) and live.alarms('2', 6.0, 0.0) and not live.alarms('2', 4.0, 0.0)
    inert = AlarmRule.from_config({'alarm_k': 3.0, 'alarm_k_local': 5.0, 'min_region': 10,
                                   'feedback': 'observational'}, ['1'])
    assert inert.pooled_regions == frozenset() and inert.local_k == float('inf')
    assert not inert.alarms('1', 50.0, 50.0) and not inert.alarms('2', 1e6, 1e6)
    assert inert.min_region == 10


# ------------------------------------------------------------------ the server's alarm rule
def _server(tmp_path, feedback, reports, alarm_k=3.0, alarm_k_local=5.0):
    logger = logging.getLogger('roles-test-server')
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    srv._server_logger = logger
    srv._annotation_enabled = True
    srv._annotation_state_dir = str(tmp_path)
    srv._annotation_cfg = {'alarm_k': alarm_k, 'alarm_k_local': alarm_k_local, 'min_region': 10,
                           'feedback': feedback, 'trigger': 'alarm', 'confirmation_window_rounds': 2,
                           'min_consistent': 30, 'arm': 'local', 'stream': {'initial_training_rounds': 1}}
    srv._annotation_stream = {}
    srv._annotation_open = False
    srv._annotation_counts = {}
    srv._annotation_started = False
    srv._eligible_pending = {}
    srv._confirmed_round = {}
    srv._alarm_regions_last = []
    srv._alarm_regions_round = -1
    srv._client_knowledge_state = ClientKnowledgeState([0, 1], dataset_num_classes=8, has_other_class=False)
    srv._pending_fit_reports = [dict(m) for m in reports]
    return srv._process_annotation_reports(5)


def _reports(zs):
    return [{'cid': i, 'win_n_total': 100, 'win_n_1': 100, 'win_flag_1': 20,
             'win_zr_1': z, 'win_zm_1': -99.0} for i, z in enumerate(zs)]


POOLED_ONLY = [4.0, 4.0, 4.0]          # pooled z 6.9 above 3; largest 4.0 below 5
LARGEST_ONLY = [5.5, -1.0, -1.0]       # pooled z 2.0 below 3; largest 5.5 above 5


@pytest.mark.parametrize('zs,rule,code', [(POOLED_ONLY, 'pooled', 1), (LARGEST_ONLY, 'local', 2)])
def test_the_server_records_what_would_have_alarmed_and_raises_nothing(tmp_path, zs, rule, code):
    """Under observational feedback the pooled and largest statistics are written, the
    branch that would have alarmed is recorded per region, the alarm is false, the
    broadcast list is empty and activation does not latch, for both the pooled and the
    largest-client-only branch."""
    metrics, to_confirm = _server(tmp_path/'obs', 'observational', _reports(zs))
    assert metrics['ann_feedback'] == 'observational'
    assert 'ann_z_rate_1' in metrics and 'ann_zmax_rate_1' in metrics
    assert metrics['ann_zmax_rate_1'] == pytest.approx(max(zs))
    assert metrics['ann_alarm'] is False and metrics['ann_alarm_regions'] == ''
    assert metrics['ann_would_alarm'] is True and metrics['ann_would_alarm_regions'] == '1'
    assert metrics['ann_would_alarm_rate_1'] == code
    assert 'ann_rule_rate_1' not in metrics
    assert srv._alarm_regions_last == [] and srv._annotation_started is False and srv._annotation_open is False
    assert to_confirm == []
    # the same reports under intervening feedback alarm by the same branch
    metrics, _ = _server(tmp_path/'live', 'intervening', _reports(zs))
    assert metrics['ann_feedback'] == 'intervening'
    assert metrics['ann_alarm'] is True and metrics['ann_alarm_regions'] == '1'
    assert metrics['ann_rule_rate_1'] == code
    assert 'ann_would_alarm' not in metrics
    assert srv._alarm_regions_last == ['1'] and srv._annotation_started is True


def test_a_quiet_round_records_no_would_alarm_and_a_bad_feedback_value_is_refused(tmp_path):
    metrics, _ = _server(tmp_path/'quiet', 'observational', _reports([0.5, -0.2, 0.1]))
    assert metrics['ann_would_alarm'] is False and metrics['ann_would_alarm_regions'] == ''
    with pytest.raises(ValueError, match='observational'):
        _server(tmp_path/'bad', 'observe', _reports([0.5]))


def test_the_server_reports_the_whole_eligible_set_every_round(tmp_path):
    """Two classes past the confirmation count: the head of the queue is confirmed, and
    `ann_eligible` names both, so a consumer that never expands sees the second."""
    reports = [{'cid': 0, 'win_n_total': 10, 'annot_2': 40, 'annot_3': 35}]
    metrics, to_confirm = _server(tmp_path, 'intervening', reports)
    assert to_confirm == [2]
    assert metrics['ann_eligible'] == '2,3'


# ------------------------------------------------------------------ the client's annotation round
def _federation(root, acfg=None):
    return H.build(root, [{'variant': 'a'}]*3, dict(ACFG, **(acfg or {})), dict(SCFG), per_class=PER)


def _alerted_config(fed, feedback, server_round):
    """Last round's alerts naming every region client 0 reported, annotation open."""
    regions = [k[len('win_n_'):] for k in fed.client(0, server_round-1) if k.startswith('win_n_') and k != 'win_n_total']
    assert regions, 'client 0 reported no region to alert on'
    cfg = fed.fit_config([])
    cfg.update({'annotation_open': 'True', 'annotation_alarm_regions': json.dumps(regions),
                'annotation_alarm_regions_round': int(server_round-1),
                'annotation_cfg': json.dumps(dict(fed.acfg, feedback=feedback))})
    return cfg


def test_a_supplied_alert_reveals_nothing_under_observational_feedback_and_investigates_under_intervening(tmp_path):
    """On `_annotation_round` itself: a supplied alert reveals nothing under observational
    feedback and opens an investigation under intervening feedback. Two identical
    federations run to their first monitoring round, so each site holds a version; the
    next round is then given last round's alerts by hand."""
    quiet = _federation(tmp_path/'observational').run(3)
    live = _federation(tmp_path/'intervening').run(3)
    rd = 4
    for fed in (quiet, live):
        assert fed.client(0, 3).get('version', -1) >= 0, 'no detector version was built'
    site_q, site_l = quiet.sites[0], live.sites[0]
    _, _, m_q = client_module.FlowerClient._annotation_round(site_q, _alerted_config(quiet, 'observational', rd), rd, list(quiet.known))
    _, _, m_l = client_module.FlowerClient._annotation_round(site_l, _alerted_config(live, 'intervening', rd), rd, list(live.known))
    assert m_q['feedback_observational'] == 1 and m_l['feedback_observational'] == 0
    assert m_q['annot_total'] == 0 and m_q['regions_alarming'] == 0 and m_q.get('sessions_opened', 0) == 0
    assert len(quiet.ledger(0).entries) == 0 and not quiet.state(0).get('sessions')
    assert m_l['regions_alarming'] > 0, 'the supplied alert did not fire the intervening rule'
    assert m_l['annot_total'] > 0 and m_l.get('sessions_opened', 0) > 0
    assert len(live.ledger(0).entries) > 0
    # the statistics were computed on both sides, upstream of the gate
    assert {k for k in m_q if k.startswith('win_zr_')} == {k for k in m_l if k.startswith('win_zr_')} != set()
    assert m_q['version_id_monitored'] == m_q['version_id']


def test_an_observational_federation_keeps_its_ledgers_empty_and_its_version_fixed(tmp_path):
    """The whole federation under observational feedback over the arrival: statistics every
    monitoring round, would-alarm recorded at the server, nothing revealed, no session,
    the version number and its persisted identity constant from creation."""
    fed = _federation(tmp_path/'obs', acfg={'feedback': 'observational', 'alarm_k': 1.0, 'alarm_k_local': 1.0}).run(10)
    assert fed.confirmed == {}
    assert all(m.get('ann_feedback') == 'observational' and not m.get('ann_alarm') for m in fed.server.values())
    assert any(m.get('ann_would_alarm') for m in fed.server.values()), 'nothing would have alarmed at threshold 1'
    for cid in range(len(fed.sites)):
        assert len(fed.ledger(cid).entries) == 0
        assert not fed.state(cid).get('sessions')
        rounds = [fed.client(cid, r) for r in range(3, 11)]
        assert all(m['annot_total'] == 0 and m.get('regions_alarming', 0) == 0 for m in rounds)
        assert len({m['version'] for m in rounds}) == 1 and len({m['version_id'] for m in rounds}) == 1
        assert all(m.get('version_id_monitored') == m['version_id'] for m in rounds)
        assert all(any(k.startswith('win_zr_') for k in m) for m in rounds)


# ------------------------------------------------------------------ the adaptation switch
TWO_ARRIVALS = {'arrivals': {3: {2: 0.10}, 6: {3: 0.10}}}
PER_TWO = {0: 13000, 1: 6000, 2: 2200, 3: 2200}


def _two_arrival_federation(root, adaptation):
    acfg = dict(ACFG, trigger='always', adaptation=adaptation, sessions={'enabled': False})
    return H.build(root, [{'variant': 'a'}]*3, acfg, dict(SCFG, **TWO_ARRIVALS), per_class=PER_TWO,
                   has_other_class=False, keep_arrays=True).run(14)


def test_the_nonadaptive_federation_records_the_full_eligible_set_and_never_grows(tmp_path):
    """Two arriving classes under adaptation disabled: the full
    eligible set recorded every round so the first never hides the second, and fitting
    access, the known set and the head held to the initial classes."""
    adaptive = _two_arrival_federation(tmp_path/'adaptive', 'enabled')
    assert 2 in adaptive.confirmed, 'the fixture does not exercise confirmation'
    held = _two_arrival_federation(tmp_path/'held', 'disabled')
    assert held.confirmed == {}
    events = {r: v for r, v in held.would_confirm.items() if v}
    assert events, 'nothing became eligible'
    assert min(events) == adaptive.confirmed[2] and events[min(events)] == [2]
    assert any(set(v) >= {2, 3} for v in events.values()), f'the second arrival never joined the eligible set: {events}'
    later = [v for r, v in sorted(events.items()) if 3 in v]
    assert later and all(2 in v for v in later), 'the head of the queue dropped out of the record'
    initial = list(held.initial)
    for site in held.sites:
        assert list(site.knowledge_state.trained_specific_classes) == initial
        assert site.model.get_weights()[-1].shape[0] == len(initial), 'the head grew'
        xx, yy = held.arrays[site.cid]
        assert set(np.unique(yy)) <= set(range(len(initial))), 'an unconfirmed class reached fitting'
    for cid in range(len(held.sites)):
        labels = held.ledger(cid).labels()
        assert set(labels) & {2, 3}, 'no label of an arriving class was revealed, so fitting access was never tested'
    assert held.known == initial
    for r in held.known_at.values():
        assert r == initial


# ------------------------------------------------------------------ counts from the manifest
def test_the_configuration_and_the_roles_read_the_counts_from_the_manifest(tmp_path):
    import observation_fixture as of
    design = json.loads(json.dumps(of.FIXTURE_DESIGN))
    design.update(name='fixture-loo7', clients=7, history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]},
                  ownership={'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7}})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    with of.fixture_source(fx.export):
        cfg = op.configuration(fx.data, tmp_path/'run', procedure_identity='fixed', role='arrival')
    assert (cfg['num_classes'], cfg['num_clients']) == (8, 7)
    roles = op.roles_for_client(fx.data, 0)
    assert set(roles['heldout']) == {2, 3, 4, 5, 6}


def test_the_shifted_variant_moves_only_the_known_only_windows_from_the_declared_interval(tmp_path):
    import observation_fixture as of
    base = of.build_fixture(tmp_path/'base', seed=42)
    shifted = of.build_fixture(tmp_path/'shifted', seed=42, export=base.export, known_only_shift=(4, 3.0))
    for cid in range(3):
        a, b = np.load(base.data/f'x{cid}.npy'), np.load(shifted.data/f'x{cid}.npy')
        nold = base.manifest['clients'][cid]['old_training_rows']
        with np.load(base.data/f'roles{cid}.npz') as z:
            in_windows = np.unique(z['known_only_windows'][3:].ravel())
            assert np.array_equal(z['known_only_windows'], np.load(shifted.data/f'roles{cid}.npz')['known_only_windows'])
        moved = in_windows[in_windows >= nold]
        assert len(moved) > len(in_windows)//2, 'most rows of a shifted window are additions'
        diff = np.flatnonzero(np.any(a != b, axis=1))
        assert np.array_equal(diff, moved)
        assert np.allclose(b[moved]-a[moved], 3.0)
        assert np.array_equal(a[:nold], b[:nold])
    with of.fixture_source(base.export):
        assert oi.procedure_identity(shifted.data, shifted.manifest)[0] == oi.procedure_identity(base.data, base.manifest)[0]
        oi.verify_entry(shifted.data, shifted.manifest, 'calibration', 42, known_only=True,
                        reserved_declared='45,46,47',
                        required=('test_x.npy', 'test_y.npy', 'scaler.npz', 'source_files.json'))


# ------------------------------------------------------------------ a heterogeneous presentation
def test_the_chronological_reference_checks_released_rows_against_the_presentation_table(tmp_path):
    """The runners' configuration carries the federation
    schedule (onset per class, and the per-holder count or the ceiling of the per-client
    average), the corpus windows carry the per-client truth, and the reference holds each
    client's released rows to the manifest's presentation table, not to the flat
    triple. A federation total of 601 rows over ten stratified clients cannot be uniform,
    so the triple is wrong for some client every window. About a minute."""
    import observation_fixture as of
    import run_observation_chronological as chronological
    design = json.loads(json.dumps(of.FIXTURE_DESIGN))
    design.update(name='fixture-federation-total',
                  arrivals=[{'class': 2, 'onset': 2, 'federation_per_window': 601, 'presentation': 'federation_total'},
                            {'class': 4, 'onset': 4, 'per_client_per_window': 20, 'presentation': 'per_holder'}])
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    manifest = fx.manifest
    table = np.asarray(manifest['arrival_presentation']['2'])
    assert table.sum(axis=1).tolist() == [0] + [601]*5, 'the federation total is not what the declaration says'
    assert (table[1:].max(axis=1) != table[1:].min(axis=1)).all(), 'the presentation is uniform, so the triple is not wrong'
    per = dict((c, p) for c, _, p in manifest['arrivals'])
    assert per[2] == 61, 'the flat triple carries the ceiling of the per-client average'
    stream = chronological.stream_design(manifest)
    for cid in range(10):
        for n in range(0, 7):
            assert chronological.expected_released(stream, 2, cid, n) == int(table[:n, cid].sum())
    assert chronological.expected_released({**stream, 'arrival_presentation': None}, 2, 0, 6) == 61*5
    with of.fixture_source(fx.export):
        chronological.run(fx.data, tmp_path/'run', seed=42, workers=1)
    complete = json.loads((tmp_path/'run'/'complete.json').read_text())
    assert complete['rounds'] == design['final_round'] and complete['client_fits'] == design['final_round']*10


# ------------------------------------------------------------------ the declared initial set
ROLE_KNOWN_ONLY = {'calibration': True, 'control': True, 'arrival': False, 'nonadaptive': False}


def _configurations(fx, root):
    """One configuration per role on this corpus, under the session policy, and their scope tokens."""
    cfgs, tokens = {}, {}
    for role, known_only in ROLE_KNOWN_ONLY.items():
        cfg = op.configuration(fx.data, root/f'{role}-cfg', known_only=known_only,
                               procedure_identity='fixed', acquisition='session', role=role)
        cfgs[role] = cfg
        tokens[role] = set_alarm_k.scope_token(set_alarm_k.calibration_scope(cfg))
    return cfgs, tokens


def _server_from(cfg):
    """The server initialised from a configuration, as the runner initialises it: the
    initial classes it will broadcast, the knowledge state's known set and its head width."""
    from omegaconf import OmegaConf
    srv._initialize_anomaly_detection(OmegaConf.create(cfg))
    state = srv._client_knowledge_state
    return list(srv._initial_classes), list(state.trained_specific_classes), int(state.model_architecture_classes)


def test_every_role_uses_the_declared_initial_set_and_the_producer_builds_its_head(tmp_path):
    """On a [0, 1] declaration with draw history, every role reads the initial set from the
    manifest, not the export's [0, 1, 7]; the four same-policy scopes are one; the server
    builds the declared head;
    the known-only stream holds only the declared classes; and a producer run through the
    runner fits, aggregates and records a two-class head. About two minutes for the run."""
    import observation_fixture as of
    design = json.loads(json.dumps(of.FIXTURE_DESIGN))
    design.update(name='fixture-initial-01', initial_classes=[0, 1], window_size=400,
                  history={'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]})
    fx = of.build_fixture(tmp_path, seed=42, design=design)
    assert fx.manifest['initial_classes'] == [0, 1]
    with of.fixture_source(fx.export):
        cfgs, tokens = _configurations(fx, tmp_path)
        for role, cfg in cfgs.items():
            assert cfg['config_fit']['adaptive_fedavg']['initial_selected_classes'] == [0, 1], role
        assert len(set(tokens.values())) == 1, set_alarm_k.scope_diff(
            json.loads(tokens['calibration']), json.loads(tokens['arrival']))
        for role in ('calibration', 'arrival'):
            assert _server_from(cfgs[role]) == ([0, 1], [0, 1], 2), role
        for cid in range(10):
            roles = op.roles_for_client(fx.data, cid, known_only=True)
            windows = np.concatenate(list(roles['windows'].values()))
            assert set(np.unique(np.load(fx.data/f'y{cid}.npy')[windows])) <= {0, 1}
            assert set(roles['heldout']) == {2, 3, 4, 5, 6, 7}
        out = tmp_path/'calibration'
        annotated.run(fx.data, out, seed=42, role='calibration', reserved_seeds='45,46,47', acquisition='session')
    started = json.loads((out/'started.json').read_text())
    assert started['feedback'] == 'observational' and started['num_classes'] == 8
    config = op.yaml.safe_load((out/'config.yaml').read_text())
    assert config['config_fit']['adaptive_fedavg']['initial_selected_classes'] == [0, 1]
    first = json.loads((out/'r01-aggregate.json').read_text())
    assert first['mapping'] == {'0': 0, '1': 1}
    with np.load(out/'r01-aggregate.npz') as z:
        assert z[z.files[-1]].shape == (2,), 'the producer\'s head is not the declared two classes'
    for cid in range(10):
        report = json.loads((out/f'r01-c{cid}.json').read_text())
        assert report['known_classes'] == [0, 1]
        assert all(report['fitted_by_class'][c] == 0 for c in range(2, 8))
    complete = json.loads((out/'complete.json').read_text())
    # a producer stops after its monitoring horizon and records the design's final round
    horizon = design['initial_training_rounds'] + design['observation_intervals']
    assert complete['rounds'] == horizon and complete['final_round'] == design['final_round']
    assert not complete['confirmations']


def test_the_34_class_inverse_image_initial_set_reaches_the_configuration(tmp_path):
    """Configuration level only, with no 34-class execution. The tape's initial set at 34
    classes is the inverse image of {0, 1, 7}: seventeen subtypes, which every role's
    configuration carries and the server builds as a seventeen-wide head over 34 dataset
    classes."""
    import observation_fixture as of
    subtypes = sorted(od.tape_initial_set(34))
    assert len(subtypes) == 17 and of.FINE_DESIGN['initial_classes'] == subtypes
    fx = of.build_fixture(tmp_path, seed=42, design=of.FINE_DESIGN)
    with of.fixture_source(fx.export):
        cfgs, tokens = _configurations(fx, tmp_path)
        for role, cfg in cfgs.items():
            assert cfg['config_fit']['adaptive_fedavg']['initial_selected_classes'] == subtypes, role
            assert (cfg['num_classes'], cfg['num_clients']) == (34, 10)
        assert len(set(tokens.values())) == 1
        assert _server_from(cfgs['calibration']) == (subtypes, subtypes, 17)
        assert _server_from(cfgs['nonadaptive']) == (subtypes, subtypes, 17)
        assert set(op.roles_for_client(fx.data, 0, known_only=True)['heldout']) == set(range(34)) - set(subtypes)
