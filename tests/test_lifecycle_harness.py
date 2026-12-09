"""
The lifecycle end to end, in process: real clients over real server rounds on synthetic
Gaussian classes.

The helper tests say each piece works; these say the pieces meet. Four federations run
here, and each is read by several tests, so the whole set costs a few seconds:

  stratified   the sequence: alarm, investigation, confirmation, adoption, the regional
               draw's calibration mode, and quiet under a supported baseline
  shared       the federation publishes a reference, the sites adopt it, the evidence draw
               builds a local one beside it and a local candidate takes over
  case C       the class arrives at one site only
  case D       one site receives a different variant, so the shared reference does not fit
               it: `mismatch`, and the rollback that follows

    python -m pytest tests/test_lifecycle_harness.py
"""
import numpy as np
import pytest

import harness as H
from lifecycle import LOCAL, PENDING, SHARED_PROVISIONAL

ACFG = {'budget_per_client': 60, 'total_budget': 1200, 'fpr': 0.02,
        'audit_draw': 10, 'learning_draw': 10, 'val_draw': 10, 'region_draw': 10,
        'investigation_cap': 40, 'min_region_audit': 8, 'region_cal_target': 30,
        'min_region': 10, 'null_windows': 20, 'mmd_subsample': 100,
        'min_version_samples': 30, 'update_check_interval': 2, 'stream_fraction': 0.3,
        'min_local_val': 10, 'alarm_k': 3.0, 'alarm_k_local': None, 'exception_rounds': 2,
        'version_new_class_max_flag': 0.2, 'version_fpr_tolerance': 4.0,
        'min_consistent': 12, 'confirmation_window_rounds': 2, 'learning_rounds': 4,
        'trigger': 'alarm', 'arm': 'local', 'moment_batch': 20, 'benign_class': 0,
        'validation_trigger': 'routine', 'evidence_mode': 'on'}
SCFG = {'window_size': 300, 'monitoring_rounds': 18, 'initial_training_rounds': 2,
        'arrivals': {3: {2: 0.10}}, 'mixture': {}}
PER = {0: 13000, 1: 6000, 2: 2200}
PER_LONG = {0: 16000, 1: 7000, 2: 3200}
ROUNDS = 20
SHARED_ROUNDS = 24
ARRIVAL = 5          # monitoring round 3 plus the two initial training rounds


def run(tmp_path_factory, name, plans, acfg=None, scfg=None, rounds=ROUNDS, per_class=None):
    d = tmp_path_factory.mktemp(name)
    fed = H.build(d, plans, dict(ACFG, **(acfg or {})), dict(SCFG, **(scfg or {})),
                  per_class=per_class or PER)
    return fed.run(rounds)


@pytest.fixture(scope='module')
def stratified(tmp_path_factory):
    return run(tmp_path_factory, 'stratified', [{'variant': 'a'}] * 4)


@pytest.fixture(scope='module')
def shared(tmp_path_factory):
    # three sites see the class from the start; the fourth sees it long after the federation
    # has published a reference, so it adopts one before it holds any evidence of its own,
    # the case the evidence draw serves
    return run(tmp_path_factory, 'shared', [{'variant': 'a'}] * 4, acfg={'arm': 'shared'},
               scfg={'monitoring_rounds': 22, 'arrivals': {3: {2: 0.10}},
                     'clients': {3: {'arrivals': {10: {2: 0.10}}}}},
               rounds=SHARED_ROUNDS, per_class=PER_LONG)


@pytest.fixture(scope='module')
def case_c(tmp_path_factory):
    # the class arrives at one site and nowhere else, and the federation shares
    return run(tmp_path_factory, 'case_c', [{'variant': 'a'}] * 4, acfg={'arm': 'shared'},
               scfg={'arrivals': {}, 'clients': {0: {'arrivals': {3: {2: 0.10}}}}})


@pytest.fixture(scope='module')
def case_d(tmp_path_factory):
    # three sites hold one variant of the class and the fourth another, and the fourth sees
    # it later, so the federation's reference is published from the first three alone
    return run(tmp_path_factory, 'case_d',
               [{'variant': 'a'}, {'variant': 'a'}, {'variant': 'a'}, {'variant': 'b'}],
               acfg={'arm': 'shared'},
               scfg={'arrivals': {3: {2: 0.10}}, 'clients': {3: {'arrivals': {8: {2: 0.10}}}}})


# ------------------------------------------------- the sequence
def test_the_run_gets_through_initial_training_and_freezes_a_version(stratified):
    """Every round before the monitoring clock starts has no version at all, and the first
    monitoring round freezes version 0."""
    for cid in range(4):
        assert stratified.client(cid, 1)['version'] == -1
        assert stratified.client(cid, 2)['version'] == -1
        assert stratified.client(cid, 3)['version'] == 0


def test_the_arrival_raises_an_alarm_and_opens_annotation(stratified):
    assert not stratified.server[ARRIVAL - 1]['ann_alarm']
    assert stratified.server[ARRIVAL]['ann_alarm']
    # the class lands in the region of the nearest known class, which is where it alarms
    assert stratified.client(0, ARRIVAL)['win_zr_1'] > ACFG['alarm_k']
    assert stratified.client(0, ARRIVAL)['annot_total'] == 0        # not yet open
    assert stratified.client(0, ARRIVAL + 1)['annot_total'] > 0     # the round after


def test_the_investigation_draws_from_the_alarming_region_and_confirms_the_class(stratified):
    assert stratified.confirmed.get(2) is not None
    assert stratified.confirmed[2] <= ARRIVAL + 2, 'confirmation took more than two rounds'
    spent = stratified.client(0, ARRIVAL + 1)
    assert spent.get('spent_investigation', 0) > 0
    assert spent.get('annot_2', 0) > 0, 'the investigation drew none of the arriving class'


def test_every_site_adopts_a_local_reference_and_the_region_goes_quiet(stratified):
    for cid in range(4):
        adopted = stratified.first(cid, 'version_switch_c2')
        assert adopted is not None, f'client {cid} never adopted'
        assert stratified.client(cid, adopted)['state_c2'] == 4          # local
        assert stratified.client(cid, ROUNDS)['state_c2'] == 4
        after = stratified.client(cid, adopted + 1)
        assert after['win_zr_1'] < ACFG['alarm_k'], 'the region it arrived in stayed alarming'


def test_a_class_held_back_by_a_gate_is_pending_and_keeps_its_record(stratified):
    """The candidate is gated on evidence that accumulates, so a site can be pending for
    several rounds before it adopts, and the failures are kept."""
    cid = 0
    adopted = stratified.first(cid, 'version_switch_c2')
    pending = [r for r in range(ARRIVAL, adopted)
               if stratified.client(cid, r).get('state_c2') == -1]
    assert pending, 'no round was ever pending, so this run says nothing about the record'
    record = stratified.state(cid)['classes']['2']
    assert record['state'] == LOCAL and record['failures'], 'the failures were forgotten'
    assert all(f['gate'] == 2 for f in record['failures'])


def test_the_regional_draw_calibrates_the_new_region_until_it_is_supported(stratified):
    """Calibration mode runs while the class's own region has no baseline, and stops once
    it holds `region_cal_target` eligible labels."""
    cid = 0
    caln = {r: stratified.client(cid, r).get('win_caln_2', 0) for r in range(1, ROUNDS + 1)}
    assert max(caln.values()) >= ACFG['region_cal_target']
    supported = stratified.first(cid, 'post_sup_2')
    assert supported is not None and supported > stratified.first(cid, 'version_switch_c2')
    assert stratified.client(cid, ROUNDS).get('win_sup_2') == 1


def test_the_alarm_ends_and_the_run_finishes_quiet(stratified):
    assert not stratified.server[ROUNDS]['ann_alarm']
    assert not stratified.server[ROUNDS - 1]['ann_alarm']


# ------------------------------------------------- the shared reference
def test_the_federation_publishes_the_attack_classes_and_never_benign(shared):
    """Attack-only publication: the initial attack class goes out from its
    version-0 moments, the confirmed one once the batch rule allows, and the class that
    describes a site's own normal traffic never does."""
    assert shared.published(0) is None, 'benign was pooled'
    known_attack = shared.published(1)
    assert known_attack and known_attack['n'] > 0
    assert sorted(known_attack['contributors']) == ['0', '1', '2', '3']
    arrived = shared.published(2)
    assert arrived and arrived['n'] >= ACFG['min_version_samples']


def test_every_site_adopts_the_published_reference_and_validates_it(shared):
    for cid in range(4):
        adopted = shared.first(cid, 'shared_adopted')
        assert adopted is not None, f'client {cid} never adopted the published reference'
        record = shared.state(cid)['classes']['2']
        assert record['validated_round'] is not None, f'client {cid} never validated it'


def test_no_site_that_holds_a_reference_ends_pending(shared):
    """`pending` says the client holds nothing for the class. A site that adopted, and
    whose later local upgrade did not pass, still holds what it adopted."""
    for cid in range(4):
        record = shared.state(cid)['classes']['2']
        assert record['state'] in (LOCAL, 'shared_validated', SHARED_PROVISIONAL)
        assert record['state'] != PENDING
        assert shared.client(cid, SHARED_ROUNDS).get('ref_c2') == 1


def test_the_evidence_draw_builds_a_local_reference_beside_the_shared_one(shared):
    """
    Evidence mode runs once the region is supported while the class is shared and the site
    holds fewer than `min_version_samples` local fitting labels. The site the
    class reaches last is the one that needs it: it adopted the federation's reference
    before it had seen a single example of the class.
    """
    late = shared.ledger(3)
    purposes = {p: int((late.purposes() == p).sum()) for p in set(late.purposes().tolist())}
    assert purposes.get('evidence', 0) > 0, f'evidence mode never ran: {purposes}'
    # no label of the class before it reaches this site; investigation of known traffic or of
    # a federation alert before then is legitimate and is not what this test pins
    late_arrival = (min(int(r) for r in shared.scfg['clients'][3]['arrivals'])
                    + int(shared.scfg['initial_training_rounds']))
    assert not ((late.labels() == 2) & (late.rounds() < late_arrival)).any()
    # and the routine validation draw after a shared adoption, which is measurement and is
    # set apart from the operating labels in the analyst-effort accounting
    assert purposes.get('validation', 0) > 0
    fit = int(((late.labels() == 2) & (late.uses() == 'fit')).sum())
    assert fit >= ACFG['min_version_samples'], 'the evidence draw never built a local reference'


def test_local_evidence_takes_over_from_the_shared_reference(shared):
    """A local candidate takes over from the shared reference, and the takeover round
    records the same local validation labels under both references, which can be read only
    in that round."""
    takeovers = [(cid, shared.first(cid, 'version_switch_c2')) for cid in range(4)
                 if shared.first(cid, 'version_switch_c2')]
    assert takeovers, 'no site ever built its own reference'
    for cid, r in takeovers:
        assert r > shared.first(cid, 'shared_adopted'), 'a takeover before the adoption'
    cid, r = takeovers[0]
    m = shared.client(cid, r)
    assert m['takeover_n_c2'] >= ACFG['min_local_val']
    assert 0.0 <= m['takeover_shared_flag_c2'] <= 1.0
    assert 0.0 <= m['takeover_local_flag_c2'] <= 1.0
    assert shared.state(cid)['classes']['2']['state'] == LOCAL


# ------------------------------------------------- case C, concentrated arrival
def test_only_the_site_the_class_arrives_at_sees_it(case_c):
    assert case_c.client(0, ARRIVAL)['win_zr_1'] > ACFG['alarm_k']
    for cid in (1, 2, 3):
        assert case_c.client(cid, ARRIVAL).get('win_zr_1', -99) < ACFG['alarm_k']
        assert case_c.client(cid, ARRIVAL + 1).get('annot_2', 0) == 0


def test_one_site_confirms_the_class_for_the_whole_federation(case_c):
    assert case_c.confirmed.get(2) is not None
    labels_of_2 = {cid: int((case_c.ledger(cid).labels() == 2).sum()) for cid in range(4)}
    assert labels_of_2[0] > 0
    assert all(labels_of_2[cid] == 0 for cid in (1, 2, 3)), 'a site labelled a class it never saw'


def test_the_reference_is_published_from_the_one_site_and_adopted_at_the_others(case_c):
    """The second outcome of case C: publication from a single site, and adoption where
    every other site is in the low-exposure stratum."""
    ref = case_c.published(2)
    assert ref is not None and sorted(ref['contributors']) == ['0']
    for cid in (1, 2, 3):
        assert case_c.first(cid, 'shared_adopted') is not None, f'client {cid} never adopted'
        record = case_c.state(cid)['classes']['2']
        assert record['source'] == 'shared' and record['state'] == SHARED_PROVISIONAL
        # gate 2 is never evaluable at a site with no labels of the class, so a low-exposure
        # site stays in provisional adoption
        assert record['validated_round'] is None and not record['failures']


# ------------------------------------------------- case D, within-class variation
def test_the_reference_is_published_from_the_sites_that_confirmed_it(case_d):
    ref = case_d.published(2)
    assert ref is not None and sorted(ref['contributors']) == ['0', '1', '2']


def test_the_contributing_sites_validate_and_later_failures_are_gated(case_d):
    """Initial validation does not guarantee that later local evidence will pass."""
    from annotation import SnapshotStore

    assert case_d.acfg['alarm_k_local'] is None
    for cid in (0, 1, 2):
        adopted = case_d.first(cid, 'shared_adopted')
        validated = case_d.first(cid, 'validated_c2')
        assert adopted is not None and validated is not None
        assert adopted <= validated
        m = case_d.client(cid, validated)
        assert m['state_c2'] == 3
        assert m['shared_g2_n_c2'] >= case_d.acfg['min_local_val']
        assert (m['shared_g2_flag_c2'] / m['shared_g2_n_c2']
                <= case_d.acfg['version_new_class_max_flag'])

    cid = 2
    rollbacks = case_d.rounds_where(cid, 'rollback_c2')
    assert len(rollbacks) == 2
    first, second = rollbacks
    rebuilt = case_d.first(cid, 'rebuild_accepted')
    assert rebuilt is not None
    assert case_d.first(cid, 'validated_c2') < first < rebuilt < second

    state = case_d.state(cid)
    record = state['classes']['2']
    store = SnapshotStore(case_d.state_dir, cid)
    rejected = set(state['rejected_revisions'])
    rejected_so_far = set()
    for r in rollbacks:
        m = case_d.client(cid, r)
        n = m['shared_g2_n_c2']
        share = m['shared_g2_flag_c2'] / n
        assert n >= case_d.acfg['min_local_val']
        assert share > case_d.acfg['version_new_class_max_flag']
        assert m['mismatch_c2'] == 1
        assert m['version_monitored'] == m['rollback_from_c2']
        assert m['version'] == m['rollback_to_c2'] < m['rollback_from_c2']
        departing = store.load(m['rollback_from_c2'])
        fallback = store.load(m['rollback_to_c2'])
        assert departing.revisions[2].revision_id in rejected
        rejected_so_far.add(departing.revisions[2].revision_id)
        assert rejected_so_far.isdisjoint(fallback.revision_ids)
        assert case_d.client(cid, r + 1)['version_monitored'] == fallback.number
        assert any(
            f['round'] == r and f['gate'] == 2
            and f['reason'] ==
            'gate 2 failed on the local validation labels of a shared reference'
            and f['n'] == n and f['figure'] == pytest.approx(share)
            for f in record['failures']
        )

    m = case_d.client(cid, rebuilt)
    assert m['rebuild_g2_outcome_c2'] == 1
    assert m['state_c2'] == 3
    restored = store.load(m['version'])
    restored_from = store.load(
        case_d.client(cid, first)['rollback_to_c2']
    )
    assert restored.revisions[2].source == 'shared'
    assert (restored.revisions[2].revision_id ==
            restored_from.revisions[2].revision_id)

    m = case_d.client(cid, second)
    assert m['version_candidate'] == 1 and m['version_gate2'] == 0
    assert any(
        f['round'] == second and f['gate'] == 2
        and f['reason'] == 'gate 2 failed on a local candidate'
        and f['figure'] > case_d.acfg['version_new_class_max_flag']
        for f in record['failures']
    )
    assert record['state'] == PENDING
    assert 2 not in store.active(state).known
    assert case_d.client(cid, ROUNDS).get('post_ref_c2', 0) == 0


def test_the_site_with_another_variant_finds_the_reference_does_not_fit_and_rolls_back(case_d):
    """
    The site adopts the federation's reference, its own
    validation labels of the class are flagged under it, and gate 2 fails: `mismatch`, the
    revision rejected and the client back on the snapshot before it.
    """
    adopted = case_d.first(3, 'shared_adopted')
    mismatch = case_d.first(3, 'mismatch_c2')
    assert adopted is not None and mismatch is not None
    assert mismatch > adopted, 'the mismatch came before the adoption it is about'
    assert case_d.first(3, 'rollback_c2') == mismatch
    record = case_d.state(3)['classes']['2']
    assert record['state'] == PENDING
    assert record['failures'] and record['failures'][-1]['gate'] == 2
    assert record['failures'][-1]['figure'] > ACFG['version_new_class_max_flag']
    # the rejected revision cannot be adopted again
    assert case_d.state(3)['rejected_revisions'], 'the revision that did not fit was not rejected'


def test_the_rollback_leaves_the_site_on_the_snapshot_before_it(case_d):
    r = case_d.first(3, 'rollback_c2')
    m = case_d.client(3, r)
    assert m['rollback_to_c2'] < m['rollback_from_c2']
    assert case_d.client(3, r + 1)['version'] == m['rollback_to_c2']
    # and monitoring goes on under it
    assert case_d.client(3, r + 1).get('win_n_total', 0) > 0


# ------------------------------------------------- the alarm rule end to end
@pytest.mark.parametrize('stale', [False, True], ids=['fresh', 'stale'])
def test_a_pooled_alarm_reaches_clients_below_alarm_k(tmp_path, monkeypatch, stale):
    """A real pooled crossing opens eligible investigations only on a fresh receipt."""
    import json

    fed = H.build(
        tmp_path, [{}] * 4,
        dict(ACFG, alarm_k=6.5, alarm_k_local=None),
        dict(SCFG, arrivals={3: {2: 0.02}}),
        per_class=PER,
    )
    fed.run(ARRIVAL)
    assert not any(fed.server[r]['ann_alarm'] for r in range(1, ARRIVAL))
    alarm = fed.server[ARRIVAL]
    assert alarm['ann_alarm'] is True
    assert alarm['ann_rule_rate_1'] == 1
    assert alarm['ann_z_rate_1'] > fed.acfg['alarm_k']
    cfg = fed.fit_config([])
    assert json.loads(cfg['annotation_alarm_regions']) == ['1']
    assert cfg['annotation_alarm_regions_round'] == ARRIVAL

    for cid in range(4):
        m = fed.client(cid, ARRIVAL)
        assert m['win_n_1'] >= fed.acfg['min_region']
        assert all(
            v < fed.acfg['alarm_k'] for k, v in m.items()
            if k.startswith(('win_zr_', 'win_zm_')) and v > -90
        )
        assert m.get('episode_open_c1', 0) == 0
        assert m['annot_total'] == 0

    if stale:
        original = fed.fit_config

        def stale_config(learning):
            cfg = original(learning)
            cfg['annotation_alarm_regions_round'] = ARRIVAL - 1
            return cfg

        monkeypatch.setattr(fed, 'fit_config', stale_config)

    receipt = ARRIVAL + 1
    fed.round(receipt)
    for cid in range(4):
        m = fed.client(cid, receipt)
        assert m['win_n_1'] >= fed.acfg['min_region']
        assert max(m['win_zr_1'], m['win_zm_1']) < fed.acfg['alarm_k']
        assert m['annot_total'] > 0
        opened = [
            e for e in fed.state(cid)['episodes'].values()
            if e['region'] == 1 and e['opener'] == 'alarm'
            and e['opened_round'] == receipt
        ]
        if stale:
            assert opened == []
            assert m.get('spent_investigation', 0) == 0
        else:
            assert len(opened) == 1
            ledger = fed.ledger(cid)
            assert (
                (ledger.episodes() == opened[0]['episode_id'])
                & (ledger.purposes() == 'investigation')
                & (ledger.rounds() == receipt)
            ).any()

    assert fed.server[receipt]['ann_alarm'] is False
    assert fed.server[receipt]['ann_alarm_regions'] == ''
    assert H.srv._alarm_regions_last == []
    assert H.srv._alarm_regions_round == receipt


def test_an_alert_measured_before_rollback_is_used_on_the_fallback(tmp_path):
    """A delayed regional alert authorises a fresh investigation on the current snapshot."""
    import json
    from annotation import SnapshotStore

    fed = H.build(
        tmp_path, [{'variant': 'a'}] * 3 + [{'variant': 'b'}],
        dict(ACFG, arm='shared'),
        dict(SCFG, arrivals={3: {2: 0.10}},
             clients={3: {'arrivals': {8: {2: 0.10}}}}),
        per_class=PER,
    )
    fed.run(10)
    assert fed.acfg['alarm_k_local'] is None
    cid, origin, receipt = 3, 11, 12

    # Ten class-0 outliers per site, confined to the originating stream window.
    # Their labels and all fitting, calibration and validation pools stay intact.
    for site in fed.sites:
        roles = H.windows_of(
            site, fed.scfg, fed.acfg['stream_fraction'], fed.seed, fed.initial
        )
        window = roles['windows'][origin - fed.scfg['initial_training_rounds']]
        rows = window[site.y_all[window] == 0][:10]
        assert len(rows) == 10
        site.X_all[rows] = 1.8

    fed.round(origin)
    m = fed.client(cid, origin)
    assert m['rollback_c2'] == 1
    assert m['version_monitored'] == m['rollback_from_c2']
    assert m['version'] == m['rollback_to_c2'] < m['rollback_from_c2']
    assert m.get('episode_open_c0', 0) == 0
    assert fed.server[origin]['ann_alarm'] is True
    assert fed.server[origin]['ann_rule_rate_0'] == 1
    cfg = fed.fit_config([])
    assert json.loads(cfg['annotation_alarm_regions']) == ['0']
    assert cfg['annotation_alarm_regions_round'] == origin

    store = SnapshotStore(fed.state_dir, cid)
    departing = store.load(m['rollback_from_c2'])
    fallback = store.load(m['rollback_to_c2'])
    old_revision = departing.revisions[2].revision_id
    before = fed.state(cid)
    assert old_revision in before['rejected_revisions']
    closed = [
        e for e in before['episodes'].values()
        if e['revision_id'] == old_revision
    ]
    assert closed
    assert all(e['closure'] == 'mismatch' and e['closed_round'] == origin
               for e in closed)

    fed.round(receipt)
    m = fed.client(cid, receipt)
    assert m['version_id_monitored'] == fallback.version_id
    assert m['win_n_0'] >= fed.acfg['min_region']
    assert max(m['win_zr_0'], m['win_zm_0']) < fed.acfg['alarm_k']
    assert m['episode_open_c0'] == 1
    state = fed.state(cid)
    opened = [
        e for e in state['episodes'].values()
        if e['region'] == 0 and e['opener'] == 'alarm'
        and e['opened_round'] == receipt
    ]
    assert len(opened) == 1
    fresh = opened[0]
    assert fresh['revision_id'] == fallback.revisions[0].revision_id
    ledger = fed.ledger(cid)
    assert (
        (ledger.episodes() == fresh['episode_id'])
        & (ledger.purposes() == 'investigation')
        & (ledger.rounds() == receipt)
    ).any()
    assert old_revision in state['rejected_revisions']
    assert old_revision not in store.active(state).revision_ids
    for e in closed:
        assert state['episodes'][e['episode_id']] == e
        assert not (
            (ledger.episodes() == e['episode_id'])
            & (ledger.rounds() >= receipt)
        ).any()
    assert state['classes']['0']['state'] == LOCAL
    assert fresh['findings'] == []


def test_failed_report_processing_clears_the_previous_alert(tmp_path):
    """An interrupted aggregation cannot leave the preceding alert available."""
    import json

    fed = H.build(tmp_path, [], dict(ACFG), dict(SCFG))
    H.srv._pending_fit_reports = [{'win_n_1': 100, 'win_zr_1': 4.0}]
    metrics, _ = H.srv._process_annotation_reports(3)
    assert metrics['ann_alarm'] is True
    assert H.srv._alarm_regions_last == ['1']
    assert H.srv._alarm_regions_round == 3

    H.srv._pending_fit_reports = [{'win_n_1': 'invalid'}]
    with pytest.raises(ValueError):
        H.srv._process_annotation_reports(4)
    cfg = fed.fit_config([])
    assert json.loads(cfg['annotation_alarm_regions']) == []
    assert cfg['annotation_alarm_regions_round'] == -1
