"""Acquisition-level tests for routing-aware class targeting.

Acquisition for a class targets the regions its labelled examples actually route to under
the frozen version, not only the region named after it. That reaches `ClassStatus.region`
through `class_statuses`, the validation `DrawPlan` through `plan_draws`, and
`regional_draw` through `sample_plan`. A class whose examples all route elsewhere is sought
where they are, so its validation shortage clears and `validation_targets` stops firing.

The accumulation tests start below `min_local_val`, write every draw back to the ledger and
check clearance; the split fixture produces more than one region; and the absent site holds
no example of the class in its traffic, not merely an empty ledger.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from annotation import AnnotationLedger  # noqa: E402
from lifecycle import (MAX_TARGET_REGIONS, MIN_ROUTING_EVIDENCE, MIN_ROUTING_SHARE,  # noqa: E402
                       LifecycleSettings, ClassRecord, SHARED_PROVISIONAL,
                       acquisition_regions, class_statuses, plan_draws, sample_plan,
                       execute_draws, assign_uses,
                       named_region, observed_routing, regional_draw, region_of_class,
                       validation_targets)
from test_lifecycle_attribution import build as attribution_fixture  # noqa: E402

ST = LifecycleSettings()
CLS = 2


def _silence(version, cls=CLS):
    neuron = [k for k, c in version.neuron_class.items() if c == cls][0]
    version.weights[4][:, neuron] = 0.0
    version.weights[5][neuron] = -1e6
    return neuron


def misrouted(tmp_path):
    """Every example of the class routes to one other region; its own output is silenced."""
    X, y, index, version = attribution_fixture(tmp_path, classes=(0, 1, 2))
    _silence(version)
    routed = set(version.route(X[index[CLS]]).tolist())
    assert CLS not in routed and len(routed) == 1, f'expected one wrong region, got {routed}'
    return X, y, index, version


def split_routed(tmp_path, minority_pct):
    """The class's examples split across two regions, with a minority of about `minority_pct`.

    Built by bumping the runner-up output's bias by the margin at that percentile, so the
    split is a property of the router rather than of hand-picked evidence. The realised
    share can differ from the requested one, so it is returned and every caller asserts
    against it.
    """
    X, y, index, version = attribution_fixture(tmp_path, classes=(0, 1, 2))
    silenced = _silence(version)
    W = version.weights
    h = np.maximum(np.asarray(X[index[CLS]], np.float32) @ W[0] + W[1], 0)
    h = np.maximum(h @ W[2] + W[3], 0)
    logits = h @ W[4] + W[5]
    others = [k for k in version.neuron_class if k != silenced]
    top = logits[:, others]
    winner = others[int(np.bincount(np.argmax(top, axis=1)).argmax())]
    runner_up = [o for o in others if o != winner][0]
    gap = np.sort(top, axis=1)[:, -1] - np.sort(top, axis=1)[:, -2]
    W[5][runner_up] += float(np.percentile(gap, minority_pct)) + 1e-3
    counts = dict(zip(*[a.tolist() for a in np.unique(version.route(X[index[CLS]]),
                                                      return_counts=True)]))
    assert len(counts) >= 2, f'fixture did not split: {counts}'
    return X, y, index, version, counts


def absent_site(tmp_path):
    """A site whose traffic holds no example of the class at all, not merely no labels."""
    X, y, index, version = misrouted(tmp_path)
    keep = np.flatnonzero(y != CLS)
    assert np.count_nonzero(y[keep] == CLS) == 0
    return X[keep], y[keep], version


def ledger_with(tmp_path, X, y, index, n, name='l.json', use='val'):
    ledger = AnnotationLedger(str(tmp_path/name))
    idx = index[CLS] if n is None else index[CLS][:n]
    if len(idx):
        ledger.add(idx, y[idx], 6, 'candidate', [use]*len(idx), version=-1, purpose='investigation')
    return ledger, idx


def n_val(ledger, cls=CLS):
    labels, uses = ledger.labels(), ledger.uses()
    return int(((labels == cls) & (uses == 'val')).sum()) if len(labels) else 0


# ----------------------------------------------- 1. the recovery cycle, start to clearance
def _acquire(X, y, version, ledger, regions_fn, rounds, per_round, seed=0):
    """Run rounds of validation acquisition, writing each draw back to the ledger."""
    window = np.arange(len(y), dtype=np.int64)
    region_win = version.route(X)
    rng = np.random.default_rng(seed)
    trace = []
    for rd in range(rounds):
        regions = regions_fn(ledger)
        chosen, _ = regional_draw(window, region_win, list(regions), ledger, per_round, rng)
        if len(chosen):
            ledger.add(chosen, y[chosen], 7+rd, 'candidate', ['val']*len(chosen),
                       version=-1, purpose='validation')
        trace.append({'round': 7+rd, 'regions': tuple(regions),
                      'drawn': int(len(chosen)), 'n_val': n_val(ledger)})
    return trace


def test_evidence_led_acquisition_clears_a_shortage_the_named_region_cannot(tmp_path):
    """Evidence-led targeting, run as a cycle rather than asserted on a helper.

    Both arms start below `min_local_val` with the same thin evidence, draw the same
    budget for the same number of rounds, and write their draws back. Only the arm that
    reads the evidence accumulates labels of the class.
    """
    seed_n = 6
    assert seed_n < MIN_ROUTING_EVIDENCE, 'the cycle must start on thin evidence'

    X, y, index, version = misrouted(tmp_path)
    evid_ledger, _ = ledger_with(tmp_path, X, y, index, seed_n, name='evidence.json')
    evid = _acquire(X, y, version, evid_ledger,
                    lambda led: acquisition_regions(CLS, version, X, led)[0], 4, 25)

    X2, y2, index2, version2 = misrouted(tmp_path)
    named_ledger, _ = ledger_with(tmp_path, X2, y2, index2, seed_n, name='named.json')
    named = _acquire(X2, y2, version2, named_ledger,
                     lambda led: (named_region(CLS, version2),), 4, 25)

    assert evid[-1]['n_val'] >= ST.min_local_val, (
        f'evidence-led acquisition did not clear the shortage: {evid}')
    assert named[-1]['n_val'] < ST.min_local_val, (
        f'the named region should not have cleared it; fixture may be wrong: {named}')
    assert evid[-1]['n_val'] > named[-1]['n_val']


@pytest.mark.parametrize('named_only', [False, True])
def test_the_validation_trigger_stops_firing_once_the_shortage_clears(tmp_path, named_only):
    """An active request clears through the production allocator, sampler and ledger.

    The named-only counterfactual has the same budget and evidence and stays short.
    Audit is disabled here to isolate validation acquisition from other label sources.
    """
    X, y, index, version = misrouted(tmp_path)
    ledger, _ = ledger_with(tmp_path, X, y, index, 6, name='clearance.json')
    st = LifecycleSettings(audit_draw=0, val_draw=25)
    records = {CLS: ClassRecord(CLS, state=SHARED_PROVISIONAL)}
    window = np.arange(len(y), dtype=np.int64)
    region_win = version.route(X)
    empty = np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(0)
    requested = []

    for rd in range(7, 11):
        statuses = class_statuses([0, 1, CLS], version, X, ledger, [], st, records=records)
        targets = {c for c, _ in validation_targets(statuses, st.min_local_val, 'routine')}
        requested.append(CLS in targets)
        if rd == 7:
            assert CLS in targets, 'fixture must begin with an active validation request'
            assert n_val(ledger) < st.min_local_val
        if named_only:
            status = next(s for s in statuses if s.cls == CLS)
            status.region = named_region(CLS, version)
            status.regions = (status.region,)
        _, plans = plan_draws(25, st, statuses, [], 'routine', False, False)
        validation = [p for p in plans if p.purpose == 'validation' and p.target == CLS]
        assert bool(validation) == (CLS in targets)

        def sample(plan):
            return sample_plan(plan, window, region_win, empty, empty, ledger,
                               X, version.weights, version.neuron_class, [], st, rng)

        def reveal(plan, result):
            chosen = result.indices
            uses = assign_uses(plan.use_mode, len(chosen), rng,
                               st.validation_share, st.calibration_share)
            counts = ledger.add(chosen, y[chosen], rd, plan.role, uses,
                                version=version.number, regions=result.regions,
                                purpose=plan.purpose, trigger=plan.trigger,
                                target=plan.target, episode=plan.episode)
            return sum(counts.values())

        spent, unused = execute_draws(plans, sample, reveal, st)
        assert sum(spent.values()) + unused == 25

    if named_only:
        assert all(requested) and n_val(ledger) == 6
    else:
        assert n_val(ledger) >= st.min_local_val
        assert not requested[-1], 'validation request must stop on a subsequent round'
        added = ledger.rounds() >= 7
        assert added.any()
        assert set(ledger.uses()[added]) == {'val'}
        assert set(ledger.purposes()[added]) == {'validation'}


def test_thin_evidence_is_explored_not_discarded(tmp_path):
    """Below the establishment threshold the evidence is still used.

    With nine examples all routing elsewhere the routing stays unestablished, and the
    regions the evidence points at are sampled alongside the named one.
    """
    X, y, index, version = misrouted(tmp_path)
    ledger, idx = ledger_with(tmp_path, X, y, index, MIN_ROUTING_EVIDENCE-1, name='thin.json')
    truth = set(version.route(X[idx]).tolist())

    regions, established = acquisition_regions(CLS, version, X, ledger)
    assert established is False, 'thin evidence must not be reported as established'
    assert truth & set(regions), f'thin evidence ignored: targeting {regions}, examples in {truth}'

    status = {s.cls: s for s in class_statuses([0, 1, CLS], version, X, ledger, [], ST)}[CLS]
    assert status.routing_established is False
    assert truth & set(status.regions)


# ----------------------------------------------- 2. established, absent, split
def test_established_evidence_directs_acquisition_away_from_the_name(tmp_path):
    X, y, index, version = misrouted(tmp_path)
    ledger, idx = ledger_with(tmp_path, X, y, index, 40, name='rich.json')
    truth = set(version.route(X[idx]).tolist())

    regions, established = acquisition_regions(CLS, version, X, ledger)
    assert established and set(regions) <= truth
    assert named_region(CLS, version) not in regions

    status = {s.cls: s for s in class_statuses([0, 1, CLS], version, X, ledger, [], ST)}[CLS]
    assert status.routing_established and status.region in truth


def test_without_any_evidence_the_name_is_used_and_flagged(tmp_path):
    X, y, index, version = misrouted(tmp_path)
    ledger = AnnotationLedger(str(tmp_path/'empty.json'))
    routing = observed_routing(CLS, version, X, ledger)
    assert routing['total'] == 0 and routing['counts'] == {} and routing['established'] is False
    regions, established = acquisition_regions(CLS, version, X, ledger)
    assert established is False and regions == (named_region(CLS, version),)


def test_a_site_whose_traffic_lacks_the_class_behaves_and_reports_honestly(tmp_path):
    """Absence of traffic, not merely absence of labels.

    The class is globally confirmed, so the site holds an output for it, but no example
    of it exists locally. Acquisition must not claim established routing, and a draw must
    return no examples of the class rather than failing.
    """
    X, y, version = absent_site(tmp_path)
    ledger = AnnotationLedger(str(tmp_path/'absent.json'))
    assert np.count_nonzero(y == CLS) == 0, 'fixture still holds the class'

    routing = observed_routing(CLS, version, X, ledger)
    regions, established = acquisition_regions(CLS, version, X, ledger)
    assert routing['total'] == 0 and established is False
    assert routing['named'] == CLS, 'the site still names the confirmed class'
    assert regions == (CLS,)

    window = np.arange(len(y), dtype=np.int64)
    chosen, _ = regional_draw(window, version.route(X), list(regions), ledger, 30,
                              np.random.default_rng(0))
    assert np.count_nonzero(y[chosen] == CLS) == 0 if len(chosen) else True
    assert n_val(ledger) == 0


@pytest.mark.parametrize('minority_pct', [4, 10, 30])
def test_split_routing_records_every_region_the_evidence_touches(tmp_path, minority_pct):
    """Evidence split across regions is recorded in every region it touches."""
    X, y, index, version, truth = split_routed(tmp_path, minority_pct)
    assert len(truth) >= 2, f'fixture did not split: {truth}'
    ledger, idx = ledger_with(tmp_path, X, y, index, None, name=f'split{minority_pct}.json')

    counts = observed_routing(CLS, version, X, ledger)['counts']
    routed = version.route(X[idx])
    assert set(counts) == {int(r) for r in np.unique(routed)}, (
        'the record must list every region the evidence touched')
    assert sum(counts.values()) == len(idx)


def test_a_dominant_region_does_not_conceal_a_minority_below_the_share_threshold(tmp_path):
    """The minority is omitted from targeting by a declared rule, and stays in the record."""
    X, y, index, version, _ = split_routed(tmp_path, 4)
    ledger, idx = ledger_with(tmp_path, X, y, index, None, name='minority.json')
    counts = observed_routing(CLS, version, X, ledger)['counts']
    total = sum(counts.values())
    minority = {r: n for r, n in counts.items() if n < MIN_ROUTING_SHARE*total}
    targeted, established = acquisition_regions(CLS, version, X, ledger)

    # Preconditions, asserted so the checks below can never pass vacuously.
    assert established, 'the evidence must establish routing for this case to mean anything'
    assert len(counts) >= 2, f'no split in the evidence: {counts}'
    assert minority, (
        f'fixture produced no sub-threshold region: {counts} at share {MIN_ROUTING_SHARE}')

    for region, n in minority.items():
        assert region not in targeted, (
            f'region {region} holds {n} of {total} and should not be targeted')
        assert region in counts, 'but it must remain visible in the record'
    assert set(targeted), 'something must still be targeted'
    assert len(targeted) <= MAX_TARGET_REGIONS


def test_a_split_above_the_threshold_is_targeted_in_full(tmp_path):
    X, y, index, version, _ = split_routed(tmp_path, 30)
    ledger, idx = ledger_with(tmp_path, X, y, index, None, name='both.json')
    counts = observed_routing(CLS, version, X, ledger)['counts']
    total = sum(counts.values())
    expected = {r for r, n in counts.items() if n >= MIN_ROUTING_SHARE*total}
    targeted, established = acquisition_regions(CLS, version, X, ledger)
    assert established
    assert len(expected) >= 2, f'both regions should clear the threshold: {counts}'
    assert set(targeted) == set(sorted(expected, key=lambda r: -counts[r])[:MAX_TARGET_REGIONS])


# ----------------------------------------------- 3. heterogeneous sites, one method
def test_abundant_scarce_and_absent_sites_go_through_the_same_code(tmp_path):
    """Non-IID compatibility.

    Three sites of a federation that has confirmed the class: one with plenty of local
    examples, one with a handful, one with none in its traffic at all. No site reads
    another's evidence and none needs a different method.
    """
    X, y, index, version = misrouted(tmp_path)
    abundant, a_idx = ledger_with(tmp_path, X, y, index, 40, name='site_a.json')
    scarce, s_idx = ledger_with(tmp_path, X, y, index, 4, name='site_b.json')
    Xz, yz, version_z = absent_site(tmp_path)
    absent = AnnotationLedger(str(tmp_path/'site_c.json'))

    a_regions, a_est = acquisition_regions(CLS, version, X, abundant)
    s_regions, s_est = acquisition_regions(CLS, version, X, scarce)
    z_regions, z_est = acquisition_regions(CLS, version_z, Xz, absent)

    assert a_est is True and s_est is False and z_est is False
    truth = set(version.route(X[a_idx]).tolist())
    assert set(a_regions) <= truth, 'the abundant site follows its evidence'
    assert truth & set(s_regions), 'the scarce site explores its evidence rather than ignoring it'
    assert z_regions == (named_region(CLS, version_z),), 'the absent site has only the name'
    assert a_regions != z_regions, 'evidence and no evidence must not reach the same answer'


def test_class_status_reports_local_evidence_counts_at_present_and_absent_sites(tmp_path):
    """Local evidence counts differ; this does not exercise training or aggregation."""
    X, y, index, version = misrouted(tmp_path)
    abundant, _ = ledger_with(tmp_path, X, y, index, 40, name='w_a.json')
    Xz, yz, version_z = absent_site(tmp_path)
    absent = AnnotationLedger(str(tmp_path/'w_c.json'))

    a = {s.cls: s for s in class_statuses([0, 1, CLS], version, X, abundant, [], ST)}[CLS]
    z = {s.cls: s for s in class_statuses([0, 1, CLS], version_z, Xz, absent, [], ST)}[CLS]
    assert a.local_val > 0 and z.local_val == 0
    assert a.local_fit >= 0 and z.local_fit == 0


def test_no_site_reads_another_sites_ledger(tmp_path):
    X, y, index, version = misrouted(tmp_path)
    rich, rich_idx = ledger_with(tmp_path, X, y, index, 40, name='r.json')
    poor = AnnotationLedger(str(tmp_path/'p.json'))
    assert acquisition_regions(CLS, version, X, rich)[1] is True
    assert acquisition_regions(CLS, version, X, poor)[1] is False
    assert region_of_class(CLS, version, X, poor) == named_region(CLS, version)


def test_the_named_region_survives_for_reporting(tmp_path):
    X, y, index, version = misrouted(tmp_path)
    ledger, _ = ledger_with(tmp_path, X, y, index, 40, name='named_report.json')
    routing = observed_routing(CLS, version, X, ledger)
    assert routing['named'] == CLS, 'reporting keeps the named region'
    assert CLS not in routing['counts'], 'and the evidence says nothing routes there'
