"""
Routing readiness and refresh, the mismatch attribution, the region a class occupies and
the client's version identities.

No run is needed. A region that no example of the arriving class reaches is reproduced
in the in-process harness on synthetic classes with a router that never learned that
class.

    python -m pytest tests/test_lifecycle_routing.py
"""
import numpy as np
import pytest

import harness as H
from annotation import AnnotationLedger, ReferenceRevision
from lifecycle import (ATTRIBUTION_CODES, FAMILIAR, LOCAL, MISMATCH_ATTR, SHARED_PROVISIONAL,
                       UNRESOLVED_ATTR, UNVERIFIED, LifecycleSettings, attribute_region,
                       eligible_new_classes, gate_reference, region_of_class)
from test_lifecycle_attribution import build as attribution_fixture

ACFG = {'budget_per_client': 60, 'total_budget': 3000, 'fpr': 0.02,
        'audit_draw': 10, 'learning_draw': 10, 'val_draw': 10, 'region_draw': 10,
        'investigation_cap': 40, 'min_region_audit': 8, 'region_cal_target': 30,
        'min_region': 10, 'null_windows': 20, 'mmd_subsample': 100,
        'min_version_samples': 30, 'update_check_interval': 2, 'stream_fraction': 0.3,
        'min_local_val': 10, 'alarm_k': 3.0, 'alarm_k_local': None, 'exception_rounds': 2,
        'version_new_class_max_flag': 0.2, 'version_fpr_tolerance': 4.0,
        'min_consistent': 12, 'confirmation_window_rounds': 2, 'learning_rounds': 4,
        'trigger': 'alarm', 'arm': 'local', 'moment_batch': 20, 'benign_class': 0,
        'validation_trigger': 'routine', 'evidence_mode': 'on'}
SCFG = {'window_size': 300, 'monitoring_rounds': 22, 'initial_training_rounds': 2,
        'arrivals': {3: {2: 0.10}}, 'mixture': {}}
PER = {0: 24000, 1: 10500, 2: 3600}
ROUNDS = 24
SITES = 4
LATE_ARRIVAL = 10 + SCFG['initial_training_rounds']     # the receiving site's class, in server rounds
STATE_CODE = {SHARED_PROVISIONAL: 2, LOCAL: 4}

# A router that never learned class 2: its neuron's centre is below every other, so a
# class 2 sample (at 12) routes to region 1, the nearest class it did learn. Known classes
# route as under the exact router.
POOR = {0: 1.0, 1: 6.0, 2: 0.5}


def good_router(site):
    known = list(site.knowledge_state.trained_specific_classes)
    site.centre = dict(H.CENTRE)
    site.model = H.Model(H.router(known, H.CENTRE))


class Run:
    """A federation run round by round, with the round the routers were repaired."""

    def __init__(self, fed):
        self.fed = fed
        self.improved_at = None
        self.adopted_at = {}

    def client(self, cid, r):
        return self.fed.client(cid, r)

    def rounds_after(self, r):
        return range(r, ROUNDS + 1)


REPAIR = 16                      # the exact router from this round on
PARTIAL2 = 17.97                 # about 60% of the class routed to its region


def rebuild_routers(fed, class2):
    for site in fed.sites:
        site.centre = {**H.CENTRE, 2: float(class2)}
        site.model = H.Model(H.router(list(site.knowledge_state.trained_specific_classes), site.centre))


def run_with_trajectory(fed, rounds, trajectory):
    """Server round -> class 2 centre the routers are rebuilt with before that round."""
    for r in range(1, rounds + 1):
        if r in trajectory:
            rebuild_routers(fed, trajectory[r])
        fed.round(r)
    return fed


@pytest.fixture(scope='module')
def stale_routing(tmp_path_factory):
    """
    Every site starts on the router that never learned class 2 and every router is
    replaced by the exact one at REPAIR, whatever the arm did by then. The replacement
    does not wait for adoption, so the readiness rule cannot deadlock it.
    """
    fed = H.build(tmp_path_factory.mktemp('stale'), [{'variant': 'a'}] * SITES,
                  dict(ACFG), dict(SCFG), per_class=PER, centre=POOR)
    run = Run(fed)
    run_with_trajectory(fed, ROUNDS, {REPAIR: H.CENTRE[2]})
    run.improved_at = REPAIR
    for site in fed.sites:
        run.adopted_at[site.cid] = fed.first(site.cid, 'version_switch_c2')
    return run


@pytest.fixture(scope='module')
def partial_routing(tmp_path_factory):
    """A router that routes about 60% of the class from round 9, the exact one from 18,
    observed through round 29 so the deadlines fit."""
    fed = H.build(tmp_path_factory.mktemp('partial'), [{'variant': 'a'}] * SITES,
                  dict(ACFG), dict(SCFG, monitoring_rounds=27), per_class=PER, centre=POOR)
    return run_with_trajectory(fed, 29, {9: PARTIAL2, 18: H.CENTRE[2]})


@pytest.fixture(scope='module')
def never_repaired(tmp_path_factory):
    fed = H.build(tmp_path_factory.mktemp('never'), [{'variant': 'a'}] * SITES,
                  dict(ACFG), dict(SCFG), per_class=PER, centre=POOR)
    return fed.run(ROUNDS)


def test_no_local_candidate_freezes_on_a_router_that_does_not_route_the_class(stale_routing):
    """Readiness: with enough fitting labels for a candidate but none of the class's
    validation labels routed to its region, every site waits and says so."""
    run = stale_routing
    assert run.fed.confirmed.get(2) is not None
    for cid in range(SITES):
        waited = [r for r in range(1, REPAIR) if run.client(cid, r).get('routing_not_ready_c2')]
        assert waited, f'client {cid} never reported waiting'
        assert all(not run.client(cid, r).get('version_switch_c2') for r in range(1, REPAIR)), f'client {cid} froze early'
        assert run.client(cid, waited[-1])['routing_share_c2'] < 0.5


def test_every_site_adopts_once_the_router_routes_the_class_and_reaches_support_in_the_deadline(stale_routing):
    run = stale_routing
    for cid in range(SITES):
        adopted = run.adopted_at[cid]
        assert adopted is not None and REPAIR <= adopted <= REPAIR + 2, f'client {cid} adopted at {adopted}'
        assert run.client(cid, adopted)['routing_share_c2'] >= 0.5
        supported = [r for r in range(adopted, REPAIR + 7) if run.client(cid, r).get('post_sup_2') == 1]
        assert supported, f'client {cid}: no support within six rounds of the repair'
        after = run.client(cid, supported[0] + 1)
        assert after['win_n_2'] > 0 and after['win_zm_1'] < ACFG['alarm_k']


def test_supported_monitoring_follows_once_the_router_recognises_the_class(stale_routing):
    run = stale_routing
    for cid in range(SITES):
        supported = [r for r in run.rounds_after(run.improved_at) if run.client(cid, r).get('post_sup_2') == 1]
        assert supported, f'client {cid}: never supported after the router improved at round {run.improved_at}'


def test_a_classifier_that_never_learns_the_class_leaves_the_site_waiting_not_monitoring(never_repaired):
    """Under a router that never improves: no reference frozen on
    a router that routes none of the class, and the wait reported every round."""
    fed = never_repaired
    for cid in range(SITES):
        assert fed.first(cid, 'version_switch_c2') is None, f'client {cid} froze a reference'
        assert fed.client(cid, ROUNDS).get('routing_not_ready_c2') == 1
        assert fed.state(cid)['classes']['2']['state'] != LOCAL


def test_a_version_frozen_at_sixty_percent_is_refreshed_when_the_live_router_routes_the_class(partial_routing):
    """Refresh: the versions frozen on the partial router are rebuilt on the exact one
    once the live weights route at least 0.9 and beat the frozen 0.6 by 0.2, with the
    regions the rebuild changed recorded."""
    fed = partial_routing
    refreshed = {cid: fed.first(cid, 'routing_refresh_c2') for cid in range(SITES)}
    assert any(r is not None for r in refreshed.values()), f'no site refreshed: {refreshed}'
    for cid, r in refreshed.items():
        if r is None:
            continue
        assert r >= 18, f'client {cid} refreshed at {r}, before the exact router'   # the router is rebuilt before round 18
        m = fed.client(cid, r)
        assert m['routing_live_c2'] >= 0.9 and m['routing_live_c2'] - max(m['routing_frozen_c2'], 0) >= 0.2
        assert m['routing_refresh_affected'] >= 1
        assert fed.client(cid, r + 1)['win_n_2'] >= 25, 'the refreshed version does not hold the class'


# ------------------------------------------------- a receiving site with no labels
RECEIVER_REPAIR = 15


@pytest.fixture(scope='module')
def receiving_site(tmp_path_factory):
    """
    Three sites see the class from monitoring round 3 and publish; the fourth sees it at
    round 10 and holds a router that never learned it, replaced by the exact one at
    RECEIVER_REPAIR. It must adopt the published reference before it has a label of its
    own: that is the capability under study, and readiness does not apply to it.
    """
    scfg = dict(SCFG, clients={3: {'arrivals': {10: {2: 0.10}}}})
    fed = H.build(tmp_path_factory.mktemp('receiving'), [{'variant': 'a'}] * SITES,
                  dict(ACFG, arm='shared'), scfg, per_class=PER)
    fed.sites[3].centre = dict(POOR)
    for r in range(1, ROUNDS + 1):
        if r == RECEIVER_REPAIR:
            site = fed.sites[3]
            site.centre = dict(H.CENTRE)
            site.model = H.Model(H.router(list(site.knowledge_state.trained_specific_classes), site.centre))
        fed.round(r)
    return fed


def test_the_receiving_site_is_refreshed_once_its_router_routes_the_class(receiving_site):
    """The shared reference adopted on the poor router is re-frozen on the repaired
    one within three checks of the repair, and the region fills."""
    fed = receiving_site
    refreshed = fed.first(3, 'routing_refresh_c2')
    assert refreshed is not None and RECEIVER_REPAIR < refreshed <= RECEIVER_REPAIR + 6, f'refreshed at {refreshed}'
    assert fed.client(3, refreshed - 1).get('win_n_2', 0) == 0
    assert fed.client(3, refreshed + 1)['win_n_2'] > 0


def test_a_site_with_no_labels_of_the_class_adopts_the_shared_reference_provisionally(receiving_site):
    """A site holding no label of the class adopts the shared reference provisionally:
    readiness does not apply to adoption."""
    fed = receiving_site
    adopted = fed.first(3, 'shared_adopted')
    assert adopted is not None, 'the receiving site never adopted'
    assert adopted < LATE_ARRIVAL, 'the class reached the site before the reference did, so this is not the guard case'
    ledger = fed.ledger(3)
    held_then = int(((ledger.labels() == 2) & (ledger.rounds() <= adopted)).sum())
    assert held_then == 0, f'the receiving site held {held_then} labels of the class at adoption'
    assert fed.client(3, adopted)['state_c2'] == STATE_CODE[SHARED_PROVISIONAL]


# ------------------------------------------------- mismatch on one flagged label
def stale_version(tmp_path):
    """A version with a reference that fits class 2 and a router that never learned it:
    class 2's neuron is silenced, so its samples route to region 1."""
    X, y, index, version = attribution_fixture(tmp_path, classes=(0, 1, 2))
    neuron = [k for k, c in version.neuron_class.items() if c == 2][0]
    version.weights[4][:, neuron] = 0.0
    version.weights[5][neuron] = -1e6
    assert set(version.route(X[index[2]]).tolist()) == {1}
    return X, y, index, version


def labels_of(tmp_path, X, y, index, cls, n=100, role='candidate', use='train', purpose='investigation',
              version=-1, ledger=None, start=0):
    ledger = ledger or AnnotationLedger(str(tmp_path / 'l.json'))
    idx = index[cls][start:start + n]
    ledger.add(idx, y[idx], 6, role, [use] * len(idx), version=version, purpose=purpose)
    return ledger, idx


def test_a_reference_that_fits_the_class_is_not_a_mismatch_on_one_flagged_label(tmp_path):
    """One flagged example among a hundred validation labels drawn under the version
    is a familiar class, and a region of familiar classes is unresolved."""
    X, y, index, version = stale_version(tmp_path)
    X[index[2][0]] = 300.0
    ledger, idx = labels_of(tmp_path, X, y, index, 2, use='val', version=version.number)
    out = attribute_region(version, X, ledger, 1, [0, 1, 2])
    assert out.attribution == UNRESOLVED_ATTR
    assert out.readings[2]['reading'] == FAMILIAR and out.readings[2]['n'] == 100
    assert 1 <= out.readings[2]['flagged'] <= 5


def test_a_region_of_its_own_audit_labels_is_not_a_mismatch(tmp_path):
    X, y, index, version = attribution_fixture(tmp_path, classes=(0, 1))
    X[index[1][0]] = 300.0
    ledger, idx = labels_of(tmp_path, X, y, index, 1, n=60, role='audit', use='val', purpose='audit',
                            version=version.number)
    region = int(np.bincount(version.route(X[idx])).argmax())
    out = attribute_region(version, X, ledger, region, [0, 1])
    assert out.attribution == UNRESOLVED_ATTR
    assert out.readings[1]['reading'] == FAMILIAR


def outliers(X, index, cls, k):
    """Make the first k labelled examples of the class flagged under any reference."""
    for i in index[cls][:k]:
        X[i] = 300.0


def test_nine_validation_labels_are_unverified_and_ten_decide(tmp_path):
    """The minimum count is `min_local_val` 10, on validation-use labels drawn under the
    version and routed to the region."""
    X, y, index, version = stale_version(tmp_path)
    outliers(X, index, 2, 9)                                   # every label flagged, so only the count decides
    ledger, _ = labels_of(tmp_path, X, y, index, 2, n=9, use='val', version=version.number)
    out = attribute_region(version, X, ledger, 1, [0, 1, 2], min_val=10, max_flag=0.2)
    assert out.attribution == UNRESOLVED_ATTR
    assert out.readings[2] == {'reading': UNVERIFIED, 'n': 9, 'flagged': 9}
    outliers(X, index, 2, 10)
    ledger, _ = labels_of(tmp_path, X, y, index, 2, n=10, use='val', version=version.number)
    out = attribute_region(version, X, ledger, 1, [0, 1, 2], min_val=10, max_flag=0.2)
    assert out.attribution == MISMATCH_ATTR
    assert out.readings[2] == {'reading': MISMATCH_ATTR, 'n': 10, 'flagged': 10}


def test_two_in_ten_flagged_is_familiar_and_three_in_ten_is_mismatch(tmp_path):
    """The level is gate 2's `version_new_class_max_flag` 0.2, exceeded strictly."""
    X, y, index, version = stale_version(tmp_path)
    outliers(X, index, 2, 2)
    ledger, idx = labels_of(tmp_path, X, y, index, 2, n=10, use='val', version=version.number)
    assert int((version.ref.score(X[idx]) >= version.ref.threshold).sum()) == 2
    out = attribute_region(version, X, ledger, 1, [0, 1, 2], min_val=10, max_flag=0.2)
    assert out.attribution == UNRESOLVED_ATTR
    assert out.readings[2] == {'reading': FAMILIAR, 'n': 10, 'flagged': 2}
    outliers(X, index, 2, 3)
    ledger, _ = labels_of(tmp_path, X, y, index, 2, n=10, use='val', version=version.number)
    out = attribute_region(version, X, ledger, 1, [0, 1, 2], min_val=10, max_flag=0.2)
    assert out.attribution == MISMATCH_ATTR
    assert out.readings[2] == {'reading': MISMATCH_ATTR, 'n': 10, 'flagged': 3}


def test_labels_of_another_use_or_version_do_not_decide_a_mismatch(tmp_path):
    """Training-use labels and labels drawn under another version are counted in the
    region's content and read as unverified evidence, whatever their flags."""
    X, y, index, version = stale_version(tmp_path)
    outliers(X, index, 2, 40)
    ledger, _ = labels_of(tmp_path, X, y, index, 2, n=20, use='train', version=version.number)
    ledger, _ = labels_of(tmp_path, X, y, index, 2, n=20, use='val', version=version.number - 1, ledger=ledger, start=20)
    out = attribute_region(version, X, ledger, 1, [0, 1, 2])
    assert out.labels == {2: 40}
    assert out.attribution == UNRESOLVED_ATTR
    assert out.readings[2] == {'reading': UNVERIFIED, 'n': 0, 'flagged': 0}


def test_attribution_reads_a_region_and_version_scoped_subset_of_gate_2s_population(tmp_path):
    """Gate 2 reads every validation-use label of the class at the site; the attribution
    reads those of them routed to the region and drawn under the version in service."""
    X, y, index, version = stale_version(tmp_path)
    ledger, _ = labels_of(tmp_path, X, y, index, 2, n=60, use='val', version=version.number)
    ledger, _ = labels_of(tmp_path, X, y, index, 2, n=40, use='val', version=version.number - 1, ledger=ledger, start=60)
    out = attribute_region(version, X, ledger, 1, [0, 1, 2])
    assert out.readings[2]['n'] == 60
    report = gate_reference(version.ref, version, [2], X, y, index[0][:40], [0, 1, 2], ledger,
                            LifecycleSettings(), source='local')
    assert sum(report.n_val[2]) == 100


# ------------------------------------------------- the region a class is said to occupy
def test_the_named_region_still_names_a_region_nothing_routes_to(tmp_path):
    """`named_region`, which the reporting metrics use, names the class's own output
    whether or not traffic reaches it, while `region_of_class` reads where the class's
    labelled examples route. For a class whose every labelled example routes elsewhere the
    two differ, and the three facts are asserted together.
    """
    from lifecycle import named_region
    X, y, index, version = stale_version(tmp_path)
    ledger, idx = labels_of(tmp_path, X, y, index, 2, n=40)
    assert named_region(2, version) == 2, 'the class still names its own output'
    assert not (version.route(X[idx]) == 2).any(), 'and nothing routes there'
    assert region_of_class(2, version, X, ledger) != 2, 'and acquisition does not go there'


def test_region_of_class_is_a_region_the_labels_actually_route_to(tmp_path):
    """`region_of_class` reads where the class's own labelled examples route, not merely
    whether the frozen version holds a neuron for the class. Acquisition-level behaviour
    is tested in tests/test_routing_repair.py."""
    X, y, index, version = stale_version(tmp_path)
    ledger, idx = labels_of(tmp_path, X, y, index, 2, n=40)
    region = region_of_class(2, version, X, ledger)
    assert region is None or (version.route(X[idx]) == region).any()


def test_eligible_new_classes_offers_no_rebuild_for_a_local_revision(tmp_path):
    """`eligible_new_classes` offers a candidate for a class with no reference or a shared
    one, and none for a local revision, whose rebuild is left to the refresh path."""
    X, y, index, version = stale_version(tmp_path)
    version.revisions[2] = ReferenceRevision(2, 'local', 1)
    ledger, idx = labels_of(tmp_path, X, y, index, 2, n=60, role='audit', use='fit', purpose='audit')
    assert eligible_new_classes(ledger, version, [0, 1, 2], 30) == []
    version.revisions[2] = ReferenceRevision(2, 'shared', 1, published_round=5)
    assert eligible_new_classes(ledger, version, [0, 1, 2], 30) == [2]


# ------------------------------------------------- the client's version identities
@pytest.fixture(scope='module')
def rollback_run(tmp_path_factory):
    """Three sites hold one variant and publish; the fourth holds another, adopts the
    shared reference before its own arrival, finds the mismatch and rolls back."""
    from annotation import SnapshotStore
    scfg = dict(SCFG, monitoring_rounds=14, arrivals={3: {2: 0.10}}, clients={3: {'arrivals': {8: {2: 0.10}}}})
    fed = H.build(tmp_path_factory.mktemp('rollback'), [{'variant': 'a'}] * 3 + [{'variant': 'b'}],
                  dict(ACFG, arm='shared'), scfg, per_class={0: 13000, 1: 6000, 2: 2200})
    fed.run(16)
    return fed, SnapshotStore(fed.state_dir, 3)


def test_a_rollback_round_reports_the_fallback_as_the_version_at_round_end(rollback_run):
    fed, store = rollback_run
    r = fed.first(3, 'rollback_c2')
    assert r is not None, 'no rollback at the variant site'
    m = fed.client(3, r)
    assert m['version'] == m['rollback_to_c2']
    assert m['version_monitored'] == m['rollback_from_c2']
    assert fed.client(3, r + 1)['version_monitored'] == m['version']


def test_every_round_names_the_detector_that_scored_its_window_and_the_one_persisted(rollback_run):
    fed, store = rollback_run
    for r in range(3, 17):
        m = fed.client(3, r)
        assert m['version_id_monitored'] == store.load(m['version_monitored']).version_id
        assert m['version_id'] == store.load(m['version']).version_id
        if r > 3:
            assert m['version_monitored'] == fed.client(3, r - 1)['version']


def test_the_reports_string_identities_survive_the_client_and_the_server_boundaries(rollback_run):
    """
    The identities are strings. The client's `scalar_report` keeps them as strings, and
    the server's aggregate leaves them out of the sum over keys beginning `version_` while
    still summing the numeric fields. The harness calls `_annotation_round` directly and
    reaches neither boundary, so a real round's report drives both here.
    """
    import client as client_module
    import improved_server
    fed, store = rollback_run
    report = fed.client(3, 8)
    assert isinstance(report['version_id'], str) and isinstance(report['version_id_monitored'], str)

    scalars = client_module.scalar_report(report)
    assert scalars['version_id'] == report['version_id']
    assert scalars['version_id_monitored'] == report['version_id_monitored']
    assert scalars['version'] == int(report['version'])
    assert all(isinstance(v, (int, float, str)) for v in scalars.values())

    summed = improved_server.aggregate_fit_metrics([(1, dict(scalars)), (1, dict(scalars))])
    assert 'version_id' not in summed and 'version_id_monitored' not in summed
    # the numeric sibling under the same prefix still sums, so the exclusion is of the
    # string values and not of the fields the aggregate is for
    assert summed['version_monitored'] == 2 * int(scalars['version_monitored'])
    assert summed['annot_total'] == 2 * int(scalars['annot_total'])

    # coercing every field to a number, or summing every `version_` key, raises on the
    # string identities
    with pytest.raises(ValueError):
        {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in report.items()}
    with pytest.raises(ValueError):
        sum(int(v) for k, v in report.items() if k.startswith('version_'))


# ------------------------------------------------- routing shares and affected regions
from annotation import eligible_audit_mask, route_numpy  # noqa: E402
from lifecycle import affected_regions, known_class_routing, routing_shares  # noqa: E402


def test_routing_shares_read_validation_labels_under_the_version_or_recent_ones(tmp_path):
    X, y, index, version = attribution_fixture(tmp_path, classes=(0, 1, 2))
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    idx = index[2][:12]
    ledger.add(idx, y[idx], 6, 'regioncal', ['val'] * 12, version=version.number, purpose='validation')
    old = index[2][12:20]
    ledger.add(old, y[old], 2, 'regioncal', ['val'] * 8, version=version.number - 1, purpose='validation')
    share, n = routing_shares(2, version.weights, version.neuron_class, X, ledger, version.number, since_round=5, min_n=10)
    assert n == 12 and share == 1.0                        # enough under the version: the old ones do not count
    share, n = routing_shares(2, version.weights, version.neuron_class, X, ledger, version.number, since_round=5, min_n=20)
    assert n == 12                                         # the old ones are before since_round
    share, n = routing_shares(2, version.weights, version.neuron_class, X, ledger, version.number, since_round=1, min_n=20)
    assert n == 20                                         # recent enough, they count
    fit = index[2][20:30]
    ledger.add(fit, y[fit], 6, 'regioncal', ['fit'] * 10, version=version.number, purpose='investigation')
    assert routing_shares(2, version.weights, version.neuron_class, X, ledger, version.number, 5, 10)[1] == 12
    version.weights[4][:, [k for k, c in version.neuron_class.items() if c == 2][0]] = 0.0   # silence the neuron
    share, n = routing_shares(2, version.weights, version.neuron_class, X, ledger, version.number, 5, 10)
    assert share == 0.0 and n == 12


def routing_version():
    """A version whose weights are the harness's nearest-centre router over classes 0, 1
    and 2, with the harness's own samples, so that regions are what the centres say."""
    from annotation import DetectorVersion, ReferenceStats
    rng = np.random.default_rng(3)
    X, y = H.samples(rng, {0: 200, 1: 200, 2: 200})
    version = DetectorVersion(1, ReferenceStats(), H.router([0, 1, 2]), 1.0, {}, 1, [0, 1, 2], {1: 0, 2: 1, 3: 2})
    index = {c: np.flatnonzero(y == c) for c in (0, 1, 2)}
    return X, y, index, version


def test_affected_regions_is_a_probe_of_membership_with_a_minimum():
    X, y, index, version = routing_version()
    probe = np.arange(len(y))
    same = affected_regions(version, version.weights, version.neuron_class, X, probe, min_region=25)
    assert all(not same[r]['affected'] for r in (0, 1, 2)), same
    assert same[-1]['affected'] and same[-1]['n_probe'] == 0      # no probe rows: affected by the minimum
    new = [np.array(w, copy=True) for w in version.weights]
    new[4][:, 3] = 0.0; new[5][3] = -1e6                          # class 2's neuron silenced: its rows route to class 1
    changed = affected_regions(version, new, version.neuron_class, X, probe, min_region=25)
    assert changed[2]['affected'] and changed[2]['moved_out'] == len(index[2])
    assert changed[1]['affected'] and changed[1]['moved_in'] == len(index[2])
    assert not changed[0]['affected']
    small = affected_regions(version, version.weights, version.neuron_class, X, probe[:10], min_region=25)
    assert all(small[r]['affected'] for r in (0, 1, 2))


def test_a_regional_label_survives_a_refresh_only_in_a_region_the_version_inherits():
    roles = np.array(['regioncal', 'regioncal', 'audit'], dtype=object)
    uses = np.array(['cal', 'cal', 'cal'], dtype=object)
    labels = np.array([1, 2, 1]); versions = np.array([1, 1, 1]); regions = np.array([1, 2, -1])
    plain = eligible_audit_mask(roles, uses, labels, [0, 1, 2], versions, current_version=2, regions=regions, inherits={})
    assert plain.tolist() == [False, False, True]              # audit labels count under any routing
    kept = eligible_audit_mask(roles, uses, labels, [0, 1, 2], versions, current_version=2, regions=regions, inherits={2: [1]})
    assert kept.tolist() == [False, True, True]                # region 2 unaffected: its label of version 1 survives


def test_known_class_routing_reads_each_class_s_validation_rows():
    X, y, index, version = routing_version()
    val = np.concatenate([index[0][:30], index[1][:30]])
    out = known_class_routing(version.weights, version.neuron_class, X, y, val, [0, 1])
    assert out == {0: (1.0, 30), 1: (1.0, 30)}
    new = [np.array(w, copy=True) for w in version.weights]
    new[4][:, 2] = 0.0; new[5][2] = -1e6                          # class 1's neuron silenced
    assert known_class_routing(new, version.neuron_class, X, y, val, [0, 1])[1] == (0.0, 30)
