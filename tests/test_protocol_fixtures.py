"""Nine bounded fixtures of the acquisition protocol.

Each is a fixture-scale end-to-end run of the in-process federation: every client round is
`client.FlowerClient._annotation_round` itself and every server round is
`improved_server._process_annotation_reports` itself, so the acquisition sessions, the
uniform exploration share, the confirmation tally and the coordinated expansion are the
deployed ones. What the harness supplies is the data, the model weights and the expansion
the strategy would perform.

Between them the nine check budget conservation, immutable role separation, gate
eligibility, the control's alarm invariance, heterogeneous local support and the actual
fitting supply.

The contract runs here at its own declared operating point: ceiling 800, ordinary ladder
100, uniform exploration share ten per cent, run cap 14,500, lookback L = 10, expiry four
rounds after the last qualifying alarm under a 12-round cap, and a control schedule of
nine rounds in every fifteen. What is scaled down is the population: 3,000-row windows
rather than 18,000, so the ceiling is a larger share of a window than in production and
pools drain faster. Nothing here is a scientific population, and no count produced on it
means anything beyond "the code ran and agreed with itself".

    python -m pytest tests/test_protocol_fixtures.py        # about five minutes
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import harness as H  # noqa: E402
from acquisition_sessions import (BALANCED, CEILING, LOOKBACK, RUN_CAP,  # noqa: E402
                                  SCHEDULED_END)
import acquisition_sessions  # noqa: E402
import lifecycle  # noqa: E402
from lifecycle import (A2_MIN_KNOWN_VAL, A2_NONREGRESSION, MIN_ROUTING_SHARE,  # noqa: E402
                       LifecycleSettings, a2_regressions, acquisition_regions,
                       class_statuses, named_region, observed_routing, training_indices,
                       validation_sources, validation_targets)

LADDER = 100
INITIAL_ROUNDS = 3
MONITORING = 20
DRAIN = 10
ENDPOINT = INITIAL_ROUNDS + MONITORING + DRAIN          # the acquisition endpoint, round 33
LAST_WINDOW = INITIAL_ROUNDS + MONITORING               # the last round that presents a window
ARRIVING = 2

ACFG = {'budget_per_client': LADDER, 'total_budget': RUN_CAP, 'fpr': 0.02,
        'audit_draw': 20, 'learning_draw': 20, 'val_draw': 10, 'region_draw': 20,
        'investigation_cap': 60, 'min_region_audit': 8, 'region_cal_target': 30,
        'min_region': 25, 'null_windows': 20, 'mmd_subsample': 100,
        'min_version_samples': 30, 'update_check_interval': 2, 'stream_fraction': 0.3,
        'min_local_val': 10, 'alarm_k': 3.0, 'alarm_k_local': None, 'exception_rounds': 2,
        'version_new_class_max_flag': 0.2, 'version_fpr_tolerance': 4.0,
        'min_consistent': 12, 'confirmation_window_rounds': 2, 'learning_rounds': 4,
        'trigger': 'alarm', 'arm': 'local', 'moment_batch': 20, 'benign_class': 0,
        'validation_trigger': 'routine', 'evidence_mode': 'on',
        'post_discovery_drain_rounds': DRAIN, 'label_release_lag': 1,
        'sessions': {'enabled': True, 'trigger': 'alarm'}}
SCFG = {'window_size': 3000, 'monitoring_rounds': MONITORING,
        'initial_training_rounds': INITIAL_ROUNDS, 'arrivals': {14: {ARRIVING: 0.066}},
        'mixture': {}}
PER = {0: 120000, 1: 60000, 2: 14000}

CONTROL_SESSIONS = {'enabled': True, 'trigger': 'schedule'}
# The control's fixed schedule on this clock: nine rounds in every fifteen from the first
# monitoring round, so rounds 4 to 12 and 19 to 27.
CONTROL_ROUNDS = set(range(4, 13)) | set(range(19, 28))


def federation(tmp_path_factory, name, plans, acfg=None, scfg=None, per_class=None,
               rounds=ENDPOINT, centre=None, keep_arrays=False):
    fed = H.build(tmp_path_factory.mktemp(name), plans, dict(ACFG, **(acfg or {})),
                  dict(SCFG, **(scfg or {})), per_class=per_class or PER, centre=centre,
                  has_other_class=False, keep_arrays=keep_arrays)
    return fed.run(rounds)


def control_cfg(sessions=None, **over):
    return dict(trigger='schedule', sessions=dict(CONTROL_SESSIONS, **(sessions or {})), **over)


# ------------------------------------------------------------------------ the federations
@pytest.fixture(scope='module')
def method(tmp_path_factory):
    """The method arm on a correctly routed arrival: sessions open on the client alarm."""
    return federation(tmp_path_factory, 'method', [{'variant': 'a'}]*3)


@pytest.fixture(scope='module')
def late(tmp_path_factory):
    """The same traffic with a session that opens three rounds later.

    The opening round cannot be moved through the alarm threshold on this stream. The
    pooled z of the arriving region steps from about 1 to 59 in the round the class
    arrives and back below 2 three rounds later, measured on this fixture's own server
    metrics, so no threshold sits between them and every threshold that fires at all fires
    at the same round. A scheduled arm declares its opening round instead, so the late and
    the on-time session differ in when they open and in nothing else: same traffic, same
    ceiling, same region-balanced selection, sessions at rounds 22 to 30 against 19 to 27.
    """
    return federation(tmp_path_factory, 'late', [{'variant': 'a'}]*3,
                      acfg=control_cfg(sessions={'schedule_period_rounds': 18}))


@pytest.fixture(scope='module')
def misrouted(tmp_path_factory):
    """The arriving class's own output sits far from its rows, so they route elsewhere.

    The router is nearest centroid over the confirmed centres. Putting the arriving class's
    centre at 30 while its rows sit at 12 sends every one of them to the region of class 1,
    which is the populated wrong region of fixture 1.
    """
    return federation(tmp_path_factory, 'misrouted', [{'variant': 'a'}]*3,
                      centre={0: 1.0, 1: 6.0, 2: 30.0}, rounds=28)


@pytest.fixture(scope='module')
def split(tmp_path_factory):
    """The arriving class's rows straddle two regions, most in its own and a minority not.

    The router is nearest centroid on the sum of the features, which concentrates hard, so
    the split is made by moving the decision boundary onto the class. The arriving class's
    output sits at 17.83, putting the boundary with class 1 at 11.915 against rows centred
    on 12.0, and about five per cent of them fall on the far side. At any spread large
    enough to split the class, the detector never builds a version that holds it, so there
    is no routing to observe. The minority is below `MIN_ROUTING_SHARE`, so it is
    recorded and not targeted, which is the case the record has to survive.
    """
    return federation(tmp_path_factory, 'split', [{'variant': 'a'}]*3,
                      centre={0: 1.0, 1: 6.0, 2: 17.83})


@pytest.fixture(scope='module')
def heterogeneous(tmp_path_factory):
    """Three sites, abundant, scarce and absent, with staggered arrivals.

    Site 0 sees the class early and in quantity, site 1 late and barely, and site 2 never
    holds a row of it. Switching between the distributions is a change to the declared data
    distribution and nothing else: the contract, the clocks and the budget are the same.
    """
    plans = [{'variant': 'a', 'per_class': {0: 120000, 1: 60000, 2: 14000}},
             {'variant': 'a', 'per_class': {0: 120000, 1: 60000, 2: 900}},
             {'variant': 'a', 'per_class': {0: 120000, 1: 60000, 2: 0}}]
    return federation(tmp_path_factory, 'hetero', plans,
                      scfg={'arrivals': {}, 'clients': {0: {'arrivals': {10: {ARRIVING: 0.066}}},
                                                        1: {'arrivals': {16: {ARRIVING: 0.004}}}}},
                      keep_arrays=True)


@pytest.fixture(scope='module')
def shared(tmp_path_factory):
    """The same stream with the federation publishing references.

    The shared arm reaches paths a local arm never does: a published reference adopted at a
    site with no evidence of its own, and the recheck of that reference once that site has
    accumulated some. The recheck reports its evidence by source as the candidate gates do.

    The third site sees the class nine monitoring rounds after the other two, so it adopts
    the federation's reference before it holds any evidence and rechecks it afterwards.
    With every site abundant the shared path is never taken at all: under the session
    contract each one builds its own local reference before a shared one is published.
    """
    return federation(tmp_path_factory, 'shared', [{'variant': 'a'}]*3,
                      acfg={'arm': 'shared'},
                      scfg={'arrivals': {5: {ARRIVING: 0.066}},
                            'clients': {2: {'arrivals': {14: {ARRIVING: 0.066}}}}},
                      rounds=28)


@pytest.fixture(scope='module')
def unconfirmed(tmp_path_factory):
    """The class arrives, alarms, and is acquired, and confirmation stays out of reach.

    Confirmation is made unreachable by construction, with a `min_consistent` the run
    cannot reach, so fixture 6 exercises what the rest of the protocol does with an
    unconfirmed class. An arrival thin enough to escape the tally would escape the alarm as
    well and never open annotation.
    """
    return federation(tmp_path_factory, 'unconfirmed', [{'variant': 'a'}]*3,
                      acfg={'min_consistent': 10**6})


@pytest.fixture(scope='module')
def control(tmp_path_factory):
    """The region-balanced periodic control, with the alarm rule at its ordinary setting."""
    return federation(tmp_path_factory, 'control', [{'variant': 'a'}]*3, acfg=control_cfg())


@pytest.fixture(scope='module')
def control_alarmed(tmp_path_factory):
    """The same control with the alarm input changed and everything else held fixed.

    Traffic, scores, flagged shares and the RNG are identical: the seed, the partitions,
    the stream and the window are the same objects the other run builds, and only the two
    alarm thresholds move, which changes what alarms without changing any quantity the
    alarm is computed from.
    """
    return federation(tmp_path_factory, 'control_alarmed', [{'variant': 'a'}]*3,
                      acfg=control_cfg(alarm_k=0.0, alarm_k_local=0.0))


# ----------------------------------------------------------------------------- reading it
def ledger_frame(fed, cid):
    led = fed.ledger(cid)
    return {'idx': led.indices(), 'labels': led.labels(), 'uses': led.uses(),
            'roles': led.roles(), 'rounds': led.rounds(), 'purposes': led.purposes(),
            'regions': led.regions(), 'episodes': led.episodes(), 'n': len(led.entries)}


def class_validation(ledger, cls):
    """One class's validation labels over the whole ledger, split by source.

    The gates split the rows they read; this is the run-level summary a fixture reports,
    and it uses the same production helper so the two cannot drift apart.
    """
    rows = (ledger.indices()[(ledger.labels() == int(cls)) & (ledger.uses() == 'val')]
            if len(ledger.entries) else np.empty(0, dtype=np.int64))
    return validation_sources(ledger, rows)


def roles_of(fed, cid):
    return H.windows_of(fed.sites[cid], fed.scfg, fed.acfg['stream_fraction'], fed.seed,
                        fed.initial)


def rounds_of(fed):
    return sorted({r for r, _ in fed.metrics})


def supply(fed, cid, cls):
    """Distinct fitted rows of one class at one site, the first round one reached fitting,
    and how many rounds it stayed in the fitting set (fixture 7)."""
    led = fed.ledger(cid)
    st = LifecycleSettings.from_config(fed.acfg)
    roles = roles_of(fed, cid)
    y = fed.sites[cid].y_all
    first, opportunities, distinct = None, 0, 0
    for rd in rounds_of(fed):
        # the classes the federation had confirmed when that round ran. Reading the final
        # set instead would backdate first eligibility wherever confirmation was delayed.
        rows, _ = training_indices(led, roles['fit_idx'], y, fed.known_at[rd], [], 1,
                                   server_round=rd, release_lag=st.label_release_lag)
        n = int((y[rows] == int(cls)).sum())
        if n:
            first = rd if first is None else first
            opportunities += 1
            distinct = max(distinct, n)
    return {'distinct_fitted': distinct, 'first_fit_round': first,
            'fitting_rounds': opportunities}


# ================================================================== 1. populated wrong region
def test_1_a_class_that_routes_entirely_elsewhere_is_still_validated_and_repaired(misrouted):
    """All of the class's examples route to another region. Its validation labels must
    still accumulate, the shortage must clear, and the draw must follow the evidence.

    The run also shows what a fully misrouted class does to the detector: no client's
    version ever acquires a reference for it, so it has no named region either, and the
    evidenced set is the only thing directing the draw. That is the outcome, reported, not
    a condition the fixture arranges.
    """
    fed = misrouted
    assert fed.confirmed.get(ARRIVING), 'the misrouted fixture must still confirm the class'
    st = LifecycleSettings.from_config(fed.acfg)
    referenced = 0
    for cid in range(len(fed.sites)):
        version, feats, led = _version(fed, cid), _feats(fed, cid), fed.ledger(cid)
        routing = observed_routing(ARRIVING, version, feats, led)
        assert routing['total'] > 0, 'no evidence of the class at all'
        assert routing['counts'].get(ARRIVING, 0) == 0, 'the class did not route away'
        assert routing['counts'].get(1, 0) > 0, routing
        regions, established = acquisition_regions(ARRIVING, version, feats, led)
        assert established and ARRIVING not in regions and 1 in regions
        counts = class_validation(led, ARRIVING)
        assert counts['total'] >= st.min_local_val, counts
        assert counts['reserve'] and counts['targeted'], (
            'both sources must contribute; they are admitted jointly')
        # the shortage clears, so the validation trigger stops firing for the class
        status = {c.cls: c for c in class_statuses(
            list(fed.known), version, feats, led, [], st)}[ARRIVING]
        assert not status.candidate_pending_validation, status
        assert ARRIVING not in [c for c, _ in validation_targets(
            [status], st.min_local_val, st.validation_trigger)]
        referenced += int(ARRIVING in version.known)
    print(f'fixture 1: {referenced} of {len(fed.sites)} sites hold a detector reference for '
          f'the misrouted class; the named region does not exist at the rest')


def _feats(fed, cid):
    site = fed.sites[cid]
    return np.asarray(site.X_all).reshape(len(site.y_all), -1)


def _version(fed, cid):
    from annotation import SnapshotStore
    cstate = fed.state(cid)
    return SnapshotStore(fed.state_dir, cid).active(cstate)


# ============================================== 2. split routing with an unsupported minority
def test_2_a_dominant_region_does_not_conceal_the_minority_the_evidence_touches(split):
    """The full distribution is retained with counts, so a minority region stays visible in
    reporting whether or not a draw targets it."""
    fed = split
    seen_minority = 0
    for cid in range(len(fed.sites)):
        version, feats, led = _version(fed, cid), _feats(fed, cid), fed.ledger(cid)
        routing = observed_routing(ARRIVING, version, feats, led)
        assert routing['total'] > 0, 'the class has no observed routing at all'
        touched = routing['counts']
        assert sum(touched.values()) == routing['total']
        if len(touched) < 2:
            continue
        seen_minority += 1
        dominant = max(touched, key=touched.get)
        minority = sorted(r for r in touched if r != dominant)
        # the record keeps every region the evidence touches, whatever the draw targets
        assert all(touched[r] > 0 for r in minority)
        targeted, established = acquisition_regions(ARRIVING, version, feats, led)
        assert established and dominant in targeted
        below = [r for r in minority
                 if touched[r] < MIN_ROUTING_SHARE*routing['total']]
        assert below, 'the minority was not below the share threshold; nothing to conceal'
        assert all(r not in targeted for r in below), (
            'a region below the share threshold is recorded, not targeted')
        print(f'fixture 2 client {cid}: routing {touched}, targeted {targeted}')
    assert seen_minority, 'no site produced a split in this fixture; the case was not exercised'


# ======================================================================= 3. noisy correct routing
def test_3_a_correctly_routed_class_does_not_thrash(method):
    """Once the evidence establishes the class's own region, the targeted set stays there."""
    fed = method
    confirmed = fed.confirmed[ARRIVING]
    targets, rounds_read = [], [r for r in rounds_of(fed)
                                if confirmed + 2 < r <= LAST_WINDOW]
    for cid in range(len(fed.sites)):
        for rd in rounds_read:
            m = fed.client(cid, rd)
            touched = {int(k.rsplit('_r', 1)[1]): v for k, v in m.items()
                       if k.startswith(f'obsroute_c{ARRIVING}_r') and v}
            if touched:
                targets.append(max(touched, key=touched.get))
    assert targets, 'the class was never routed anywhere'
    assert len(set(targets)) == 1 and targets[0] == ARRIVING, (
        f'the dominant region moved between rounds: {sorted(set(targets))}')
    # and the targeted set the draw would use is the same one every round
    for cid in range(len(fed.sites)):
        version, feats, led = _version(fed, cid), _feats(fed, cid), fed.ledger(cid)
        regions, established = acquisition_regions(ARRIVING, version, feats, led)
        assert established and regions == (ARRIVING,), (cid, regions)


# ===================================================================== 4. zero and short evidence
def test_4_a_site_with_no_evidence_uses_the_named_region_and_flags_it(heterogeneous):
    """Routing is marked unestablished, the named region stands in and is flagged, and no
    gate reports success on nothing."""
    fed = heterogeneous
    st = LifecycleSettings.from_config(fed.acfg)
    absent = 2
    led, version, feats = fed.ledger(absent), _version(fed, absent), _feats(fed, absent)
    assert not int((led.labels() == ARRIVING).sum()), 'the absent site invented a positive'
    routing = observed_routing(ARRIVING, version, feats, led)
    assert routing['total'] == 0 and not routing['established'] and not routing['counts']
    regions, established = acquisition_regions(ARRIVING, version, feats, led)
    assert not established, 'no evidence cannot establish routing'
    # the named region is what stands in where the version has one, and nothing else where
    # it has not. Nothing is invented either way.
    named = named_region(ARRIVING, version)
    assert regions == ((named,) if named is not None else ())
    assert class_validation(led, ARRIVING) == {'reserve': 0, 'targeted': 0, 'total': 0}
    # no gate reports success on nothing: the class is not a local candidate and the
    # validation trigger does not fire for it
    status = {c.cls: c for c in class_statuses(list(fed.known), version, feats, led, [], st)}
    assert not status[ARRIVING].candidate_pending_validation
    assert not status[ARRIVING].routing_established
    assert ARRIVING not in [c for c, _ in validation_targets(
        [status[ARRIVING]], st.min_local_val, st.validation_trigger)]
    # and the scarce site reports its own short count rather than the federation's
    scarce = class_validation(fed.ledger(1), ARRIVING)
    abundant = class_validation(fed.ledger(0), ARRIVING)
    print('fixture 4 validation evidence by site and source:',
          {'abundant': abundant, 'scarce': scarce,
           'absent': class_validation(led, ARRIVING)})
    assert abundant['total'] > scarce['total'], (abundant, scarce)


# ============================================================================ 5. worse candidate
def test_5_a_routing_refresh_fails_closed_on_short_or_regressive_evidence(method, misrouted,
                                                                          heterogeneous):
    """Improved acquisition does not pass routing repair when the candidate regresses or the
    evidence is short, and the non-regression check is retained.

    The federations below are read for the property; where a refresh candidate arose, a
    refusal must carry its reason and must not coexist with a success. The non-regression
    clause is then driven directly, because the harness's router is a fixed nearest centroid that
    changes only at an expansion, so a refresh candidate does not arise in it. Which half
    of this fixture did the work is reported, not assumed.

    The direct half calls `lifecycle.a2_regressions`, which is the function the client's
    refresh branch calls, rather than a copy of the predicate.
    """
    arose = refused = 0
    for fed in (method, misrouted, heterogeneous):
        for (rd, cid), m in fed.metrics.items():
            if m.get('routing_refresh_candidate'):
                arose += 1
            if m.get('routing_refresh_failed'):
                refused += 1
                assert not m.get('routing_refresh'), (
                    f'round {rd} client {cid} recorded a refresh and a refusal together')
                assert (m.get('routing_refresh_regression') or m.get('routing_refresh_bound')
                        or any(k.startswith('routing_refresh_needs_val_c') for k in m)), (
                    f'round {rd} client {cid} refused a refresh without recording a reason')
            if m.get('routing_refresh'):
                assert not m.get('routing_refresh_regression')
    print(f'fixture 5: {arose} refresh candidates arose end to end, {refused} refusals')

    # The production decision itself. `a2_regressions` is what `client.py` calls, and an
    # empty list is the only outcome that permits a refresh.
    incumbent = {0: (0.90, 200), 1: (0.99, 200)}
    assert a2_regressions({0: (0.99, A2_MIN_KNOWN_VAL - 1), 1: (0.99, 200)},
                          incumbent) == [0], 'short evidence must fail closed'
    assert a2_regressions({0: (0.50, 200), 1: (0.99, 200)},
                          incumbent) == [0], 'a regressing candidate must be refused'
    assert a2_regressions({0: (float('nan'), 200), 1: (0.99, 200)},
                          incumbent) == [0], 'a non-finite share must fail closed'
    assert a2_regressions(incumbent, incumbent) == [], 'an equal candidate must not be refused'
    assert a2_regressions({0: (0.90 - A2_NONREGRESSION, 200), 1: (0.99, 200)},
                          incumbent) == [], 'the tolerance is inclusive'
    assert a2_regressions({0: (0.90 - A2_NONREGRESSION - 0.01, 200), 1: (0.99, 200)},
                          incumbent) == [0], 'beyond the tolerance is a regression'
    # and the client reaches it through the same name rather than a second copy
    import inspect
    source = inspect.getsource(H.client_module.FlowerClient._annotation_round)
    assert 'a2_regressions(' in source, (
        'the client must call the named predicate, not repeat it inline')


# =================================================================== 6. late or absent confirmation
def test_6_an_unconfirmed_class_is_a_readiness_failure_not_an_extended_endpoint(unconfirmed):
    """A class the federation never confirms is reported as such. The acquisition endpoint
    is not moved to reach it, and no gate reports success for it."""
    fed = unconfirmed
    assert ARRIVING not in fed.confirmed, (
        'the fixture was meant to leave the class unconfirmed; it confirmed at '
        f'{fed.confirmed.get(ARRIVING)}')
    acquired = {}
    for cid in range(len(fed.sites)):
        led = fed.ledger(cid)
        assert len(led.entries), 'the fixture acquired nothing, so it exercises nothing'
        acquired[cid] = int((led.labels() == ARRIVING).sum())
        assert int(led.rounds().max()) <= ENDPOINT, 'a label was revealed past the endpoint'
        for site in fed.sites:
            assert not site.knowledge_state.is_mapped(ARRIVING), (
                'an unconfirmed class must have no neuron')
        for rd in rounds_of(fed):
            assert not fed.client(cid, rd).get(f'ref_c{ARRIVING}'), (
                'no reference may exist for an unconfirmed class')
    print('fixture 6 labels of the unconfirmed class acquired per site:', acquired)
    assert any(acquired.values()), 'the class was never even sampled'
    # the endpoint is not extended to reach the confirmation it did not get
    assert max(rounds_of(fed)) == ENDPOINT
    for cid in range(len(fed.sites)):
        for s in (fed.state(cid).get('sessions') or {}).values():
            assert int(s['expiry_round']) <= ENDPOINT, s


# ================================================================== 7. heterogeneous exposure
def test_7_local_evidence_controls_validation_and_training_at_every_site(heterogeneous):
    fed = heterogeneous
    assert ARRIVING in fed.confirmed, 'the abundant site must still reach confirmation'
    report = {cid: supply(fed, cid, ARRIVING) for cid in range(len(fed.sites))}
    print('fixture 7 supply of the arriving class per site:', report)
    abundant, scarce, absent = report[0], report[1], report[2]
    assert absent['distinct_fitted'] == 0 and absent['first_fit_round'] is None
    assert abundant['distinct_fitted'] > scarce['distinct_fitted'] > 0, report
    assert abundant['first_fit_round'] <= scarce['first_fit_round'], report
    assert abundant['fitting_rounds'] >= scarce['fitting_rounds'] > 0, report


def test_7_global_confirmation_expands_every_head_and_creates_no_local_positives(heterogeneous):
    """Global confirmation gives every site a neuron for the class. It does not give the
    absent site a row of it, and no cross-site top-up invents one."""
    fed = heterogeneous
    for site in fed.sites:
        assert ARRIVING in site.knowledge_state.trained_specific_classes
        assert site.knowledge_state.is_mapped(ARRIVING)
    led = fed.ledger(2)
    assert not int((led.labels() == ARRIVING).sum())
    y = fed.sites[2].y_all
    assert not int((y == ARRIVING).sum()), 'the absent site must hold no row of the class'


def test_7_the_absent_site_stops_sampling_rather_than_waiting_for_evidence(heterogeneous):
    """Bounded sampling: with no local evidence the site opens no session for the class and
    its acquisition stays inside the ordinary ladder."""
    fed = heterogeneous
    confirmed = fed.confirmed[ARRIVING]
    for rd in [r for r in rounds_of(fed) if r > confirmed]:
        m = fed.client(2, rd)
        assert m.get('annot_total', 0) <= CEILING
        sessions = fed.state(2).get('sessions') or {}
        for s in sessions.values():
            assert s['region'] != ARRIVING, (
                'the absent site opened a session on a region it has no evidence for')


def test_7_the_sites_fit_locally_and_the_federation_aggregates_on_their_own_counts(
        heterogeneous):
    """Local fitting and actual aggregation, not a count of prepared rows.

    Each site fits a real model of the expanded head on the rows its own round returned,
    and the federation aggregates the fitted weights with FedAvg. The weight is the count
    of rows the site returned, so the absent site is aggregated on its own supply and no
    status field stands in for it.
    """
    from flwr.server.strategy.aggregate import aggregate
    from training import configure_tf
    configure_tf()
    from model import load_model

    fed = heterogeneous
    st = LifecycleSettings.from_config(fed.acfg)
    after = max(rounds_of(fed))
    known = fed.known_at[after]
    outputs = len(known)
    base = load_model(46, outputs, .001, has_other_class=False).get_weights()

    received, weights = [], {}
    for cid in range(len(fed.sites)):
        x, y = fed.arrays[cid]
        n_x, n_y = fed.fitted[(after, cid)]
        assert len(x) == n_x and len(y) == n_y, cid
        rows, _ = training_indices(fed.ledger(cid), roles_of(fed, cid)['fit_idx'],
                                   fed.sites[cid].y_all, known, [], 1,
                                   server_round=after, release_lag=st.label_release_lag)
        assert n_y == len(rows), (cid, n_y, len(rows))
        assert set(np.unique(y).tolist()) <= set(range(outputs)), (
            'a row of a class with no neuron reached the fit')
        model = load_model(46, outputs, .001, has_other_class=False)
        model.set_weights(base)
        model.fit(np.asarray(x)[:, :, None], np.asarray(y), epochs=1, batch_size=512,
                  verbose=0)
        received.append((model.get_weights(), len(y)))
        weights[cid] = len(y)

    print('fixture 7 aggregation weights per site:', weights)
    assert len(set(weights.values())) > 1, (
        'the sites hold different evidence, so their weights must differ')
    aggregated = aggregate(received)
    total = sum(n for _, n in received)
    for i, layer in enumerate(aggregated):
        expected = sum(w[i].astype(np.float64)*n for w, n in received)/total
        np.testing.assert_allclose(layer, expected, rtol=2e-5, atol=2e-6)
    # the weights FedAvg used are the returned counts and nothing else
    assert [n for _, n in received] == [weights[c] for c in range(len(fed.sites))]
    assert not np.allclose(aggregated[4], base[4]), 'no site moved the head at all'


# ========================================= 8. session expiry, budget conservation, opening time
def test_8_the_inclusive_ceiling_holds_across_the_ladder_and_every_session(method, control,
                                                                          heterogeneous):
    for fed in (method, control, heterogeneous):
        for (rd, cid), m in fed.metrics.items():
            total = int(m.get('annot_total', 0))
            assert total <= CEILING, f'round {rd} client {cid} revealed {total}'
            parts = (int(m.get('spent_session_uniform', 0))
                     + int(m.get('spent_session_targeted', 0)))
            ladder = total - parts
            assert ladder <= LADDER, f'round {rd} client {cid} ladder spent {ladder}'


def test_8_the_run_cap_is_counted_on_reveals_and_is_never_exceeded(method, control):
    for fed in (method, control):
        for cid in range(len(fed.sites)):
            led = fed.ledger(cid)
            assert len(led.entries) <= RUN_CAP, (fed, cid, len(led.entries))
            assert len(np.unique(led.indices())) == len(led.entries), 'a row was drawn twice'


def test_8_a_re_alarm_extends_without_resetting_the_twelve_round_cap(method):
    fed = method
    for cid in range(len(fed.sites)):
        for s in (fed.state(cid).get('sessions') or {}).values():
            if s['trigger'] != 'alarm':
                continue
            assert s['expiry_round'] <= s['opened_round'] + 11, s
            assert s['expiry_round'] == min(s['last_alarm_round'] + 4,
                                            s['opened_round'] + 11), s
            assert s['last_alarm_round'] >= s['opened_round'], s


def test_8_the_first_confirmation_leaves_no_acquisition_beyond_its_session(method):
    """This is what stops a confirmation leaving broad acquisition enabled for the rest of
    the run: the post-confirmation supply is drawn inside the session and expires with it."""
    fed = method
    for cid in range(len(fed.sites)):
        sessions = (fed.state(cid).get('sessions') or {})
        assert sessions, 'the method arm opened no session at all'
        held = [s for s in sessions.values() if ARRIVING in s['confirmed']]
        assert held, 'the confirmed class joined no session'
        last_open = max(int(s['expiry_round']) for s in sessions.values())
        for rd in [r for r in rounds_of(fed) if r > last_open]:
            m = fed.client(cid, rd)
            assert not m.get('spent_session_targeted'), f'round {rd} still acquired'
            assert not m.get('spent_session_uniform')


def test_8_no_draw_reaches_past_the_rolling_lookback(method, control, late):
    """`presentation_round >= current_round - L`, and the cutoff keeps advancing through the
    drain rounds while no window arrives."""
    for fed in (method, control, late):
        for (rd, cid), m in fed.metrics.items():
            reached = [int(k[len('session_from_round_'):]) for k in m
                       if k.startswith('session_from_round_')]
            for presented in reached:
                assert rd - LOOKBACK <= presented <= rd, (fed, rd, cid, presented)


def test_8_the_cutoff_excludes_and_strands_and_both_are_reported(method):
    fed = method
    stranded = {cid: fed.state(cid).get('session_stranded_total', 0)
                for cid in range(len(fed.sites))}
    print('fixture 8 rows stranded by the cutoff, per site:', stranded)
    assert all(v > 0 for v in stranded.values()), (
        'the rolling lookback strands rows by construction; nothing was reported')
    # what a drain round can still reach shrinks a window at a time
    drain = sorted(rd for rd in rounds_of(fed)
                   if rd > INITIAL_ROUNDS + MONITORING
                   and any(k.startswith('session_from_round_') for k in fed.client(0, rd)))
    for rd in drain:
        oldest = min(int(k[len('session_from_round_'):]) for k in fed.client(0, rd)
                     if k.startswith('session_from_round_'))
        assert oldest >= rd - LOOKBACK


def test_8_a_late_session_and_an_on_time_one_on_the_same_traffic(control, late):
    """What each reaches, what the cutoff excludes and what is left stranded, side by side.

    The two arms differ only in when their second session opens, at round 19 against 22.
    The figures are reported rather than asserted in a direction, because nothing here
    establishes which way the difference should go; what is asserted is the structure the
    contract fixes, that the later session opens later and never reaches further back.
    """
    def summary(fed, after=LAST_WINDOW - 5):
        second, reached, drawn = [], [], 0
        for cid in range(len(fed.sites)):
            for s in (fed.state(cid).get('sessions') or {}).values():
                if int(s['opened_round']) > after:
                    second.append(int(s['opened_round']))
                    drawn += int(s['revealed'])
            for rd in rounds_of(fed):
                if rd <= after:
                    continue
                reached += [int(k[len('session_from_round_'):])
                            for k in fed.client(cid, rd)
                            if k.startswith('session_from_round_')]
        return {'opened': sorted(set(second)), 'revealed': drawn,
                'oldest_window_reached': min(reached) if reached else None,
                'stranded': sum(fed.state(c).get('session_stranded_total', 0)
                                for c in range(len(fed.sites)))}
    on_time, delayed = summary(control), summary(late)
    print('fixture 8 opening time:', {'on time': on_time, 'late': delayed})
    assert on_time['opened'] == [19] and delayed['opened'] == [22], (on_time, delayed)
    assert on_time['oldest_window_reached'] is not None
    assert delayed['oldest_window_reached'] is not None, (
        'the late session reached no retained window at all')
    assert delayed['oldest_window_reached'] >= on_time['oldest_window_reached']


def test_8_the_uniform_share_expires_in_a_drain_round_and_buys_nothing(method):
    fed = method
    expired = 0
    for (rd, cid), m in fed.metrics.items():
        if m.get('session_uniform_expired'):
            expired += 1
            assert not m.get('spent_session_uniform'), (rd, cid)
            assert m['session_uniform_expired'] == int(m['session_portion']*0.10)
    assert expired, 'no session outlived the last window, so the expiry was not exercised'


def test_8_the_reserve_is_immutable_validation_and_never_reaches_fitting(method, control):
    """Role separation, read off the ledger the run actually wrote."""
    for fed in (method, control):
        for cid in range(len(fed.sites)):
            f = ledger_frame(fed, cid)
            reserve = f['roles'] == 'reserve'
            assert reserve.sum(), 'no reserve labels were drawn at all'
            assert set(f['uses'][reserve]) == {'val'}
            assert set(f['purposes'][reserve]) == {'reserve'}
            session = f['purposes'] == 'session'
            assert set(f['uses'][session]) == {'fit'}
            assert set(f['roles'][session]) == {'learning'}
            # and every reserve row came from the window of its own round
            roles = roles_of(fed, cid)
            for idx, rd in zip(f['idx'][reserve], f['rounds'][reserve]):
                window = roles['windows'][int(rd) - INITIAL_ROUNDS]
                assert int(idx) in set(window.tolist()), (cid, rd)


def test_8_no_labelled_row_is_historical_or_held_out(method, control, heterogeneous):
    """Holdout disjointness, across every fixture that acquires."""
    for fed in (method, control, heterogeneous):
        for cid in range(len(fed.sites)):
            roles = roles_of(fed, cid)
            drawn = set(fed.ledger(cid).indices().tolist())
            assert not drawn & set(roles['hist_idx'].tolist())
            for cls, rows in roles['heldout'].items():
                assert not drawn & set(rows.tolist()), (cid, cls)


def test_8_release_timing_holds_every_label_back_by_the_declared_lag(method):
    """A returned label is fittable one round later, never in the round it was revealed."""
    fed = method
    st = LifecycleSettings.from_config(fed.acfg)
    assert st.label_release_lag == 1
    for cid in range(len(fed.sites)):
        led = fed.ledger(cid)
        roles = roles_of(fed, cid)
        y = fed.sites[cid].y_all
        for rd in rounds_of(fed)[:-1]:
            rows, used = training_indices(led, roles['fit_idx'], y, list(fed.known), [], 1,
                                          server_round=rd, release_lag=st.label_release_lag)
            if len(used):
                assert int(led.rounds()[np.isin(led.indices(), used)].max()) < rd


def figures_agree(m, prefix, cls, joint_key):
    """A gate's per-source results are reported, and the joint result it decided on lies
    between them.

    A share over two disjoint row sets is their weighted mean, so it cannot fall outside
    the pair. A metric carries no None, so -1 is how it says a source contributed nothing,
    and that has to line up with the count.
    """
    n_res = int(m[f'{prefix}_reserve_n_c{cls}'])
    n_tgt = int(m[f'{prefix}_targeted_n_c{cls}'])
    res = float(m[f'{prefix}_reserve_flag_c{cls}'])
    tgt = float(m[f'{prefix}_targeted_flag_c{cls}'])
    assert (res >= 0) == (n_res > 0), (prefix, cls, n_res, res)
    assert (tgt >= 0) == (n_tgt > 0), (prefix, cls, n_tgt, tgt)
    if joint_key is None or joint_key not in m or float(m[joint_key]) < 0:
        return
    joint, present = float(m[joint_key]), [v for v in (res, tgt) if v >= 0]
    assert present, (prefix, cls, 'a gate decided on no evidence at all')
    assert min(present) - 1e-9 <= joint <= max(present) + 1e-9, (prefix, cls, res, tgt, joint)


def test_8_every_gate_that_reads_validation_evidence_reports_it_by_source(method,
                                                                          heterogeneous,
                                                                          shared):
    """Reserve and targeted evidence are admitted jointly under unchanged thresholds,
    and every gate reports its counts and its result separated by source, over the rows it
    read."""
    seen = {}
    for fed in (method, heterogeneous, shared):
        for (rd, cid), m in fed.metrics.items():
            for key in [k for k in m if k.startswith('version_g2_audit_n_c')]:
                cls = key[len('version_g2_audit_n_c'):]
                by_role = int(m[key]) + int(m[f'version_g2_learn_n_c{cls}'])
                by_source = (int(m[f'version_g2_reserve_n_c{cls}'])
                             + int(m[f'version_g2_targeted_n_c{cls}']))
                assert by_role == by_source, (rd, cid, cls, by_role, by_source)
                figures_agree(m, 'version_g2', cls, f'version_g2_flag_c{cls}')
                seen['candidate'] = seen.get('candidate', 0) + 1
            for key in [k for k in m if k.startswith('shared_g2_reserve_n_c')]:
                cls = key[len('shared_g2_reserve_n_c'):]
                figures_agree(m, 'shared_g2', cls, None)
                seen['shared_candidate'] = seen.get('shared_candidate', 0) + 1
            for key in [k for k in m if k.startswith('episode_g2_reserve_n_c')]:
                cls = key[len('episode_g2_reserve_n_c'):]
                total = (int(m[f'episode_g2_reserve_n_c{cls}'])
                         + int(m[f'episode_g2_targeted_n_c{cls}']))
                assert total == int(m[f'episode_g2_recent_n_c{cls}']), (rd, cid, cls)
                figures_agree(m, 'episode_g2', cls, None)
                seen['episode'] = seen.get('episode', 0) + 1
            for key in [k for k in m if k.startswith('shared_recheck_reserve_n_c')]:
                cls = key[len('shared_recheck_reserve_n_c'):]
                total = (int(m[f'shared_recheck_reserve_n_c{cls}'])
                         + int(m[f'shared_recheck_targeted_n_c{cls}']))
                assert total == int(m[f'shared_g2_n_c{cls}']), (rd, cid, cls, total)
                figures_agree(m, 'shared_recheck', cls, None)
                seen['shared_recheck'] = seen.get('shared_recheck', 0) + 1
            for key in [k for k in m if k.startswith('routing_refresh_val_reserve_c')]:
                cls = key[len('routing_refresh_val_reserve_c'):]
                assert f'routing_refresh_routed_reserve_c{cls}' in m, (rd, cid, cls)
                assert f'routing_refresh_routed_targeted_c{cls}' in m, (rd, cid, cls)
                seen['a2'] = seen.get('a2', 0) + 1
    print('fixture 8 gates reporting by source:', seen)
    assert seen.get('candidate'), 'no candidate gate 2 read validation evidence'
    assert seen.get('shared_recheck'), (
        'the shared reference recheck never ran, so its source split is unestablished there')


def test_8_every_persisted_gate_two_decision_keeps_its_source_split(method, shared,
                                                                    heterogeneous):
    """The probe records are what survives the run, so the split has to be in them and not
    only in the round's metrics.

    Every decision that keeps a gate 2 outcome keeps the same source fields, whatever built
    the candidate. The routing refresh writes one of these too, and it does not arise in any
    of these federations; `gate2_source_record` is the single builder all four use, and it
    is checked directly in `tests/test_acquisition_sessions.py`.
    """
    seen = 0
    for fed in (method, shared, heterogeneous):
        for cid in range(len(fed.sites)):
            for record in (fed.state(cid).get('routing_probe') or []):
                decision = record.get('decision') or {}
                if 'gate2' not in decision:
                    continue
                seen += 1
                by_source = decision.get('gate2_by_source')
                assert by_source is not None, (cid, record['round'], decision.get('source'))
                assert set(by_source) == set(decision['gate2']), (cid, record['round'])
                for cls, part in by_source.items():
                    assert set(part) == {'reserve_n', 'targeted_n',
                                         'reserve_figure', 'targeted_figure'}, (cls, part)
                    assert (part['reserve_figure'] is None) == (part['reserve_n'] == 0)
                    assert (part['targeted_figure'] is None) == (part['targeted_n'] == 0)
    assert seen, 'no gate 2 decision was persisted in any of these federations'
    print(f'fixture 8 persisted gate 2 decisions carrying a source split: {seen}')


def test_8_the_source_split_is_taken_over_the_rows_the_gate_read(method):
    """Not the whole ledger: a gate that filters by age, episode or version decides on a
    different population from the one a whole-ledger count would describe."""
    fed = method
    cid = 0
    led = fed.ledger(cid)
    every = led.indices()[(led.labels() == ARRIVING) & (led.uses() == 'val')]
    assert len(every) > 2
    whole = validation_sources(led, every)
    assert whole['total'] == len(every) and whole['reserve'] + whole['targeted'] == whole['total']
    half = validation_sources(led, every[:len(every)//2])
    assert half['total'] == len(every)//2 < whole['total']
    assert validation_sources(led, np.empty(0, dtype=np.int64)) == {
        'reserve': 0, 'targeted': 0, 'total': 0}


def test_8_the_reserve_is_drawn_on_a_generator_the_ladder_does_not_use(tmp_path_factory,
                                                                      monkeypatch):
    """Checked on the wiring rather than on the seeding arithmetic alone: the
    generator the client hands the reserve is not the one it hands the ladder's draws."""
    # The generators themselves are kept, not their ids: a freed generator's address is
    # reused by the next round's, and comparing ids across rounds then reports a collision
    # that never happened.
    streams = {'reserve': [], 'acquisition': []}
    real_reserve, real_audit = acquisition_sessions.reserve_draw, lifecycle.audit_draw

    def reserve_spy(window_idx, taken, k, rng):
        streams['reserve'].append(rng)
        return real_reserve(window_idx, taken, k, rng)

    def audit_spy(window_idx, ledger, k, rng):
        streams['acquisition'].append(rng)
        return real_audit(window_idx, ledger, k, rng)

    monkeypatch.setattr(acquisition_sessions, 'reserve_draw', reserve_spy)
    monkeypatch.setattr(lifecycle, 'audit_draw', audit_spy)
    # the control opens its first session at the first monitoring round, so six rounds are
    # enough to reach a round that draws both
    federation(tmp_path_factory, 'rng', [{'variant': 'a'}], acfg=control_cfg(),
               scfg={'window_size': 600, 'monitoring_rounds': 3}, rounds=6,
               per_class={0: 6000, 1: 3000, 2: 1500})
    assert streams['reserve'] and streams['acquisition']
    reserve_ids = {id(rng) for rng in streams['reserve']}
    acquisition_ids = {id(rng) for rng in streams['acquisition']}
    assert not (reserve_ids & acquisition_ids), (
        'the reserve and the ladder were handed the same generator')


# ============================================================= 9. alarm invariance of the control
DIAGNOSTIC_PREFIXES = ('attr_', 'ann_attr', 'regions_alarming', 'win_zr_', 'win_zm_',
                       'win_mmd_')


def acquisition_state(fed, cid):
    """What the control acquired and what operational state it carries, with the
    diagnostics that merely report an alarm removed."""
    f = ledger_frame(fed, cid)
    cstate = dict(fed.state(cid))
    cstate.pop('attributions', None)              # an alarm opens an attribution record
    per_round = {}
    for rd in rounds_of(fed):
        m = fed.client(cid, rd)
        per_round[rd] = {k: v for k, v in m.items()
                         if not k.startswith(DIAGNOSTIC_PREFIXES)}
    return {'ledger': {int(i): (int(l), int(r), str(ro), str(u), str(p))
                       for i, l, r, ro, u, p in zip(f['idx'], f['labels'], f['rounds'],
                                                    f['roles'], f['uses'], f['purposes'])},
            'sessions': cstate.get('sessions'), 'episodes': cstate.get('episodes'),
            'watches': cstate.get('watches'), 'records': cstate.get('class_records'),
            'rejected': cstate.get('rejected_revisions'),
            'stranded': cstate.get('session_stranded_total'),
            'rounds': per_round}


def test_9_the_control_acquires_and_operates_identically_under_a_changed_alarm_input(
        control, control_alarmed):
    """Traffic, scores, flagged shares and the RNG held fixed, the alarm input varied.

    Replacing the investigation targets does not establish this property. It covers
    activation, the investigation allocation, baseline blocking and recovery holds
    together.
    """
    assert control.confirmed == control_alarmed.confirmed
    for cid in range(len(control.sites)):
        quiet = acquisition_state(control, cid)
        noisy = acquisition_state(control_alarmed, cid)
        for key in ('ledger', 'sessions', 'episodes', 'watches', 'records', 'rejected',
                    'stranded'):
            assert quiet[key] == noisy[key], f'client {cid}: {key} moved with the alarm'
        import json
        for rd in quiet['rounds']:
            q, n = dict(quiet['rounds'][rd]), dict(noisy['rounds'][rd])
            # The round's record (client.py's fingerprint) carries the alarm input in its
            # incoming configuration, which this test changes by construction. What the
            # round took in otherwise, what it left and every decision it gated must not.
            # The state digest moves too, through `attributions`: the client's readings of
            # what each alarm contained, which this test's alarms change and which decide
            # nothing (the watches, episodes, records and sessions above are equal).
            fq, fn = json.loads(q.pop('fingerprint')), json.loads(n.pop('fingerprint'))
            without = lambda d, drop: {k: v for k, v in d.items() if k not in drop}
            assert without(fq['outgoing'], ('state',)) == without(fn['outgoing'], ('state',)), \
                f'client {cid} round {rd}: the record moved with the alarm'
            assert ([without(c, ('state',)) for c in fq['candidates']]
                    == [without(c, ('state',)) for c in fn['candidates']]), \
                f'client {cid} round {rd}: a decision moved with the alarm'
            assert without(fq['incoming'], ('config', 'state')) == without(fn['incoming'], ('config', 'state')), \
                f'client {cid} round {rd}: the round\'s inputs moved with the alarm beyond the alarm itself'
            differing = {k for k in set(q) | set(n) if q.get(k) != n.get(k)}
            assert not differing, f'client {cid} round {rd}: {sorted(differing)}'


def test_9_the_alarm_input_really_did_change(control, control_alarmed):
    """The invariance above is worth nothing if no alarm fired in either run."""
    quiet = sum(int(m.get('regions_alarming', 0)) for m in control.metrics.values())
    noisy = sum(int(m.get('regions_alarming', 0)) for m in control_alarmed.metrics.values())
    assert noisy > quiet, (quiet, noisy)


def test_9_the_control_activates_on_the_schedule_and_never_on_an_alarm(control_alarmed):
    """`trigger: schedule` opens annotation at the first scheduled session round. The
    `alarm` trigger latches at the first alarm and never clears it, which is an
    alarm-dependent activation the control cannot inherit."""
    fed = control_alarmed
    for cid in range(len(fed.sites)):
        drew = [rd for rd in rounds_of(fed) if fed.client(cid, rd).get('annot_total')]
        assert min(drew) == INITIAL_ROUNDS + 1, drew
        open_rounds = {rd for rd in rounds_of(fed)
                       if fed.client(cid, rd).get('sessions_open')}
        assert open_rounds == {rd for rd in CONTROL_ROUNDS if rd in set(rounds_of(fed))}


def test_9_the_control_opens_no_alarm_episode(control, control_alarmed):
    """An alarm-opened episode blocks a provisional baseline and holds recovery, so an
    alarm would change operational state and not only acquisition."""
    for fed in (control, control_alarmed):
        for cid in range(len(fed.sites)):
            for ep in (fed.state(cid).get('episodes') or {}).values():
                assert ep['opener'] != 'alarm', (cid, ep)


def test_9_the_control_allocates_across_every_region_of_its_own_version(control):
    """Region-balanced selection, not alarm-directed targeting."""
    fed = control
    balanced = 0
    for (rd, cid), m in fed.metrics.items():
        if not m.get('spent_session_targeted'):
            continue
        balanced += 1
        assert m.get('session_balanced_regions', 0) >= 1, (rd, cid)
    assert balanced, 'the control never drew inside a session'
    for cid in range(len(fed.sites)):
        for s in (fed.state(cid).get('sessions') or {}).values():
            assert s['selection'] == BALANCED and s['region'] is None
            assert s['closed'] in ('', SCHEDULED_END), s


def test_9_an_empty_region_does_not_lose_the_control_its_investigation_allowance():
    """The region-balanced rule applies to the investigation draw as well as to the session
    draw.

    Splitting equally in advance, as the alarm-directed path does, sends the Other region
    its full share under a head with no Other output, where it routes nothing, and releases
    the remainder to the candidate backlog, which would change the ladder's shape between
    the arms.
    """
    from lifecycle import RegionStatus, execute_draws, plan_draws
    st = LifecycleSettings.from_config({'budget_per_client': 100, 'audit_draw': 20,
                                        'investigation_cap': 60})
    regions = [RegionStatus(region=r, full_rate_null=True, eligible_cal=100)
               for r in (-1, 0, 1)]
    _, plans = plan_draws(100, st, [], regions, 'routine', False, False,
                          scheduled_investigation=True)
    investigation = [p for p in plans if p.purpose == 'investigation']
    assert len(investigation) == 1 and investigation[0].balanced
    assert sorted(investigation[0].regions) == [-1, 0, 1]
    spent, _ = execute_draws(plans, lambda p: p.allocation if p.region != -1 else 0,
                             lambda p, result: result, st)
    assert spent['investigation'] == 60, spent

    # and the draw itself moves the empty region's share onto the others
    from lifecycle import balanced_regional_draw
    window = np.arange(600, dtype=np.int64)
    region_win = np.where(window % 2 == 0, 0, 1).astype(np.int64)     # nothing in -1
    chosen, came_from = balanced_regional_draw(window, region_win, [-1, 0, 1], Empty(), 60,
                                               np.random.default_rng(0), server_round=4)
    assert len(chosen) == 60 and set(came_from.tolist()) == {0, 1}
    assert sorted(np.bincount(came_from, minlength=2).tolist()) == [30, 30]


class Empty:
    """A ledger with nothing in it, for a draw that only needs `indices`."""

    entries: dict = {}

    def indices(self):
        return np.empty(0, dtype=np.int64)


def test_9_the_control_spends_the_investigation_allowance_it_reserved(control):
    """End to end: with the balanced rule, no region's share is lost to the backlog.

    Windowed rounds only. The investigation draw samples the current window, so in a drain
    round it has no population and its reservation passes on, which is the ladder's
    ordinary behaviour and not the loss this checks for.
    """
    short, seen = [], 0
    for (rd, cid), m in control.metrics.items():
        if rd > LAST_WINDOW or not int(m.get('win_n_total', 0)):
            continue
        allocated, spent = int(m.get('alloc_investigation', 0)), int(m.get('spent_investigation', 0))
        if not allocated:
            continue
        seen += 1
        if spent < allocated:
            short.append((rd, cid, allocated, spent))
    assert seen, 'the control never reserved an investigation draw'
    assert not short, f'the control left investigation allowance unspent: {short[:5]}'


def test_9_the_control_keeps_the_investigation_allocation_under_its_own_trigger(control):
    """Dropping the investigation draw would pass its reservation to the candidate backlog
    and change the ladder's shape between the arms, so the allocation is kept and only its
    region selection changes."""
    fed = control
    seen = 0
    for cid in range(len(fed.sites)):
        f = ledger_frame(fed, cid)
        investigation = f['purposes'] == 'investigation'
        if not investigation.sum():
            continue
        seen += 1
        from annotation import AnnotationLedger
        led = AnnotationLedger(str(Path(fed.state_dir)/f'client_{cid}_ledger.json'))
        assert set(led.triggers()[investigation]) == {'scheduled'}
        assert set(f['roles'][investigation]) == {'regioncal'}
    assert seen, 'the control ran no investigation draw at all'
