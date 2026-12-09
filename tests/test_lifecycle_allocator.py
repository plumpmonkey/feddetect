"""
The label allocator: reservation in priority order under both
caps, sampling order separate from reservation order, the validation draw and its
triggers, the regional draw's calibration and evidence modes and the switch between them,
the investigation draw on an alarming region before any label has been drawn from it, and
the yield each targeted draw records.

    python -m pytest tests/test_lifecycle_allocator.py
"""
import numpy as np
import pytest

from annotation import AnnotationLedger, DetectorVersion, ReferenceStats
from lifecycle import (ClassStatus, DrawPlan, DrawResult, LifecycleSettings, RegionStatus,
                       assign_uses, class_statuses, draw_yield, eligible_calibration_counts,
                       execute_draws, investigation_targets, plan_draws, region_of_class,
                       region_statuses, regional_targets, reserve, sample_plan, share,
                       validation_targets)

ST = LifecycleSettings.from_config({})          # the default draw sizes: 20, 20, 10, 20, cap 60


def ledger_at(tmp_path, name='l.json'):
    return AnnotationLedger(str(tmp_path / name))


def cls(c, **kw):
    return ClassStatus(cls=c, **kw)


def reg(r, **kw):
    return RegionStatus(region=r, **kw)


# ----------------------------------------------------------------------------- reservation
def test_investigation_takes_sixty_fifty_forty_or_thirty_by_what_else_runs():
    # investigation receives 60 with audit and learning alone, 50 when validation runs,
    # 40 when the regional draw runs, and 30 when both do
    assert reserve(100, ST, True, 0, 0, 1).investigation == 60
    assert reserve(100, ST, True, 1, 0, 1).investigation == 50
    assert reserve(100, ST, True, 0, 1, 1).investigation == 40
    assert reserve(100, ST, True, 1, 1, 1).investigation == 30


def test_the_reservation_always_sums_to_the_budget():
    for learning in (False, True):
        for nv in (0, 2):
            for nr in (0, 3):
                for ni in (0, 1):
                    for budget in (0, 7, 35, 100):
                        assert reserve(budget, ST, learning, nv, nr, ni).total == budget


def test_an_inactive_draw_passes_its_reservation_down_to_the_candidates():
    res = reserve(100, ST, False, 0, 0, 0)
    assert res.learning == 0 and res.validation == 0 and res.regional == 0
    assert res.audit == 20 and res.candidates == 80


def test_whatever_investigation_leaves_goes_to_the_candidate_backlog():
    res = reserve(100, ST, False, 0, 0, 1)      # audit 20, investigation capped at 60
    assert res.investigation == 60 and res.candidates == 20


def test_a_budget_near_the_run_cap_is_spent_in_priority_order():
    res = reserve(25, ST, True, 1, 1, 1)
    assert res.audit == 20 and res.learning == 5
    assert res.validation == 0 and res.regional == 0 and res.investigation == 0
    assert res.candidates == 0


def test_the_audit_draw_is_reserved_first_and_never_redistributed():
    assert reserve(15, ST, True, 1, 1, 1).audit == 15


# ----------------------------------------------------------------------------- sampling order
def test_the_uniform_draws_are_sampled_before_the_targeted_ones():
    classes = [cls(2, state='shared_provisional', region=2, local_val=0, in_learning=True)]
    regions = [reg(0, cls=0, eligible_cal=10), reg(2, cls=2, alarming=True, attribution='unresolved')]
    res, plans = plan_draws(100, ST, classes, regions, 'routine', True, True)
    order = [p.purpose for p in plans]
    assert order[0] == 'audit'               # the whole-window draw is taken first
    assert order[-1] == 'candidate'          # the backlog is always last, and absorbs the spare
    for uniform in ('validation', 'calibration', 'investigation'):
        assert order.index(uniform) < order.index('learning')
    assert res.candidates == 0               # investigation takes the remainder, capped at 60


def test_the_candidate_backlog_is_sampled_last_of_all():
    # audit 20 and investigation 60 leave 20 for the backlog, so both appear
    _, plans = plan_draws(100, ST, [], [reg(2, cls=2, alarming=True, full_rate_null=True,
                                            eligible_cal=60)], 'routine', True, False)
    order = [p.purpose for p in plans]
    assert order == ['audit', 'investigation', 'candidate']


def test_a_draw_with_no_reservation_is_not_planned():
    _, plans = plan_draws(100, ST, [], [reg(0, cls=0, full_rate_null=True)], 'routine', True, False)
    assert [p.purpose for p in plans] == ['audit', 'candidate']


def test_the_candidate_plan_is_present_even_at_nothing_so_it_can_take_the_spare():
    classes = [cls(2, state='shared_provisional', region=2, local_val=0, in_learning=True)]
    regions = [reg(0, cls=0, eligible_cal=10), reg(2, cls=2, alarming=True, attribution='unresolved')]
    res, plans = plan_draws(100, ST, classes, regions, 'routine', True, True)
    assert res.candidates == 0
    assert plans[-1].purpose == 'candidate' and plans[-1].allocation == 0


def test_every_plan_carries_its_selection_record():
    classes = [cls(2, state='shared_provisional', region=2, local_fit=40)]
    regions = [reg(2, cls=2, alarming=True, alarm_episode=True, episode_id='ep-1', eligible_cal=60,
                   full_rate_null=True)]
    _, plans = plan_draws(100, ST, classes, regions, 'routine', True, False)
    by_purpose = {p.purpose: p for p in plans}
    assert by_purpose['validation'].trigger == 'routine' and by_purpose['validation'].target == 2
    assert by_purpose['validation'].use_mode == 'val' and by_purpose['validation'].role == 'regioncal'
    assert by_purpose['investigation'].trigger == 'alarm_episode'
    assert by_purpose['investigation'].episode == 'ep-1'
    assert by_purpose['investigation'].use_mode == 'split'
    assert by_purpose['audit'].role == 'audit' and by_purpose['audit'].use_mode == 'split'
    assert by_purpose['candidate'].use_mode == 'train' and by_purpose['candidate'].role == 'candidate'
    assert by_purpose['candidate'].trigger == 'candidate_backlog'


# ----------------------------------------------------------------------------- the validation draw
def test_the_validation_draw_runs_for_a_local_candidate_under_either_configuration():
    c = [cls(2, state='informed', candidate_pending_validation=True)]
    assert validation_targets(c, 10, 'routine') == [(2, 'local_candidate')]
    assert validation_targets(c, 10, 'exception') == [(2, 'local_candidate')]


def test_an_open_exception_keeps_validation_running_under_either_configuration():
    c = [cls(2, state='shared_validated', exception_open=True)]
    assert validation_targets(c, 10, 'exception') == [(2, 'exception')]


def test_a_provisional_shared_class_draws_validation_only_under_the_measurement_configuration():
    c = [cls(2, state='shared_provisional', local_val=4)]
    assert validation_targets(c, 10, 'routine') == [(2, 'routine')]
    assert validation_targets(c, 10, 'exception') == []


def test_validation_stops_at_the_local_validation_minimum():
    assert validation_targets([cls(2, state='shared_provisional', local_val=10)], 10, 'routine') == []
    assert validation_targets([cls(2, state='shared_provisional', local_val=9)], 10, 'routine') == [(2, 'routine')]


def test_a_resolved_local_candidate_does_not_stop_an_independently_open_exception():
    c = [cls(2, state='shared_provisional', local_val=20, exception_open=True)]
    assert validation_targets(c, 10, 'exception') == [(2, 'exception')]


def test_the_odd_validation_label_goes_to_the_class_with_fewer_local_validation_labels():
    classes = [cls(2, state='shared_provisional', region=2, local_val=7),
               cls(4, state='shared_provisional', region=4, local_val=1),
               cls(5, state='shared_provisional', region=5, local_val=3)]
    _, plans = plan_draws(100, ST, classes, [], 'routine', True, False)
    got = {p.target: p.allocation for p in plans if p.purpose == 'validation'}
    assert got == {4: 4, 5: 3, 2: 3} and sum(got.values()) == 10


def test_the_validation_draw_is_split_equally_when_the_counts_are_level():
    assert share(10, [2, 4], [4, 2]) == {2: 5, 4: 5}
    assert share(10, [2, 4, 5], [4, 5, 2]) == {2: 3, 4: 4, 5: 3}
    assert share(0, [2, 4], [2, 4]) == {2: 0, 4: 0}
    assert share(10, [], []) == {}


# ----------------------------------------------------------------------------- the regional draw
def test_calibration_mode_runs_until_the_region_is_supported():
    regions = [reg(2, cls=2, eligible_cal=49, full_rate_null=False)]
    assert regional_targets(regions, {}, 50, 30, True) == [(2, 'calibration', 'routine')]


def test_a_provisional_baseline_below_the_target_does_not_end_calibration_mode():
    # a baseline can be set on 15 labels; the switch is at 50 eligible labels or a full
    # rate null, and never on the presence of a baseline
    regions = [reg(2, cls=2, eligible_cal=20, full_rate_null=False)]
    classes = {2: cls(2, state='shared_provisional', local_fit=0)}
    assert regional_targets(regions, classes, 50, 30, True) == [(2, 'calibration', 'routine')]


def test_the_switch_to_evidence_mode_is_at_the_target_or_a_full_rate_null():
    classes = {2: cls(2, state='shared_provisional', local_fit=0)}
    assert regional_targets([reg(2, cls=2, eligible_cal=50)], classes, 50, 30, True) == \
        [(2, 'evidence', 'routine')]
    assert regional_targets([reg(2, cls=2, eligible_cal=0, full_rate_null=True)], classes, 50, 30, True) == \
        [(2, 'evidence', 'routine')]


def test_evidence_mode_needs_a_shared_class_short_of_local_fitting_evidence():
    supported = [reg(2, cls=2, eligible_cal=60)]
    assert regional_targets(supported, {2: cls(2, state='local', local_fit=0)}, 50, 30, True) == []
    assert regional_targets(supported, {2: cls(2, state='shared_validated', local_fit=30)}, 50, 30, True) == []
    assert regional_targets(supported, {2: cls(2, state='shared_validated', local_fit=29)}, 50, 30, True) == \
        [(2, 'evidence', 'routine')]


def test_the_operating_configuration_runs_no_evidence_draw():
    supported = [reg(2, cls=2, eligible_cal=60)]
    classes = {2: cls(2, state='shared_provisional', local_fit=0)}
    assert regional_targets(supported, classes, 50, 30, False) == []
    unsupported = [reg(2, cls=2, eligible_cal=10)]
    assert regional_targets(unsupported, classes, 50, 30, False) == [(2, 'calibration', 'routine')]


def test_the_other_region_takes_neither_mode():
    assert regional_targets([reg(-1, cls=None, eligible_cal=0)], {}, 50, 30, True) == []


def test_the_two_modes_assign_different_uses():
    classes = [cls(2, state='shared_provisional', region=2, local_fit=0, local_val=20)]
    _, cal_plans = plan_draws(100, ST, classes, [reg(2, cls=2, eligible_cal=10)], 'routine', True, False)
    _, ev_plans = plan_draws(100, ST, classes, [reg(2, cls=2, eligible_cal=60)], 'routine', True, False)
    assert [p.use_mode for p in cal_plans if p.purpose == 'calibration'] == ['cal']
    assert [p.use_mode for p in ev_plans if p.purpose == 'evidence'] == ['split']


def test_the_odd_regional_label_goes_to_the_region_holding_fewer_eligible_labels():
    regions = [reg(2, cls=2, eligible_cal=30), reg(4, cls=4, eligible_cal=5), reg(5, cls=5, eligible_cal=12)]
    _, plans = plan_draws(100, ST, [], regions, 'routine', True, False)
    got = {p.region: p.allocation for p in plans if p.purpose == 'calibration'}
    assert got == {4: 7, 5: 7, 2: 6} and sum(got.values()) == 20


# ----------------------------------------------------------------------------- investigation
def test_investigation_activates_on_an_alarming_region_before_any_label_is_drawn_from_it():
    assert investigation_targets([reg(2, alarming=True, attribution='unresolved')]) == \
        [(2, 'pre_adoption_alarm', '')]
    assert investigation_targets([reg(2, alarming=True, attribution='')]) == \
        [(2, 'pre_adoption_alarm', '')]


def test_an_open_alarm_episode_keeps_investigation_eligible_through_a_quiet_window():
    quiet = reg(2, alarming=False, attribution='annotated', alarm_episode=True, episode_id='ep-7')
    assert investigation_targets([quiet]) == [(2, 'alarm_episode', 'ep-7')]


def test_a_quiet_resolved_region_draws_no_investigation():
    assert investigation_targets([reg(2, alarming=False, attribution='annotated')]) == []
    assert investigation_targets([reg(2, alarming=True, attribution='annotated')]) == []


def test_an_alarming_region_naming_a_class_with_no_reference_stays_under_investigation():
    r = reg(2, alarming=True, attribution='annotated', identified_class_unreferenced=True)
    assert investigation_targets([r]) == [(2, 'pre_adoption_alarm', '')]


# ----------------------------------------------------------------------------- what the allocator reads
def small_version(feats, y, classes, neuron_class, null, number=0):
    rng = np.random.default_rng(0)
    w = [rng.normal(size=(46, 50)).astype(np.float32), np.zeros(50, np.float32),
         rng.normal(size=(50, 25)).astype(np.float32), np.zeros(25, np.float32),
         rng.normal(size=(25, len(neuron_class) + 1)).astype(np.float32),
         np.zeros(len(neuron_class) + 1, np.float32)]
    ref = ReferenceStats(0.05).fit(feats, y, classes)
    ref.calibrate(feats, 0.01)
    return DetectorVersion(number, ref, w, 1.0, null, 1, ref.classes, neuron_class)


def test_the_eligible_calibration_count_is_the_labels_routed_there_not_the_baseline(tmp_path):
    rng = np.random.default_rng(9)
    feats = rng.normal(size=(300, 46)).astype(np.float32)
    y = np.array([0] * 150 + [1] * 150, dtype=np.int64)
    null = {0: {'n': 0, 'mu_rate': float('nan'), 'cal_n': 15, 'provisional': True},
            1: {'n': 0, 'mu_rate': float('nan')},
            -1: {'n': 0, 'mu_rate': float('nan')}}
    version = small_version(feats, y, [0, 1], {1: 0, 2: 1}, null)
    ledger = ledger_at(tmp_path)
    ledger.add(np.arange(300), y, 1, 'audit', ['cal'] * 300)
    counts = eligible_calibration_counts(version, feats, ledger)
    assert sum(counts.values()) == 300                  # every eligible label, not the baseline's 15
    statuses = {r.region: r for r in region_statuses(version, feats, ledger, None, counts, 3.0)}
    assert statuses[0].eligible_cal == counts.get(0, 0)


def test_a_class_with_no_neuron_takes_the_region_its_labels_were_found_in(tmp_path):
    rng = np.random.default_rng(10)
    feats = rng.normal(size=(200, 46)).astype(np.float32)
    y = np.array([0] * 100 + [4] * 100, dtype=np.int64)
    version = small_version(feats[:100], y[:100], [0], {1: 0}, {})
    ledger = ledger_at(tmp_path)
    ledger.add(np.arange(100, 200), y[100:], 5, 'candidate', ['train'] * 100)
    assert region_of_class(0, version, feats, ledger) == 0          # the version has a neuron for it
    found = region_of_class(4, version, feats, ledger)
    assert found in version.regions and found != 0 or found == 0    # whichever region routed them
    values, counts = np.unique(version.route(feats[100:200]), return_counts=True)
    assert found == int(values[counts.argmax()])
    ledger2 = ledger_at(tmp_path, 'l2.json')
    assert region_of_class(4, version, feats, ledger2) is None      # no labels of it anywhere


def test_a_class_with_enough_fitting_labels_and_too_few_validation_labels_is_a_local_candidate(tmp_path):
    rng = np.random.default_rng(11)
    feats = rng.normal(size=(400, 46)).astype(np.float32)
    y = np.array([0] * 200 + [4] * 200, dtype=np.int64)
    version = small_version(feats[:200], y[:200], [0], {1: 0}, {})
    ledger = ledger_at(tmp_path)
    ledger.add(np.arange(200, 240), y[200:240], 5, 'audit', ['fit'] * 40)     # 40 fit, 0 val
    statuses = {c.cls: c for c in class_statuses([0, 4], version, feats, ledger, [], ST)}
    assert statuses[4].candidate_pending_validation is True and statuses[4].state == 'informed'
    assert statuses[0].candidate_pending_validation is False and statuses[0].state == 'local'
    ledger.add(np.arange(240, 260), y[240:260], 5, 'audit', ['val'] * 20)     # now 20 val
    statuses = {c.cls: c for c in class_statuses([0, 4], version, feats, ledger, [], ST)}
    assert statuses[4].candidate_pending_validation is False and statuses[4].local_val == 20


def test_a_region_whose_annotations_name_nothing_stays_under_investigation(tmp_path):
    """A region whose annotations are all of a class its own reference covers has not been
    resolved: none of the attribution readings applies, so the investigation draw stays eligible
    on it. Having any label at all is not resolution."""
    rng = np.random.default_rng(31)
    X = np.concatenate([rng.normal(0.0, 0.3, size=(200, 46)),
                        rng.normal(20.0, 0.3, size=(200, 46))]).astype(np.float32)
    y = np.array([0] * 200 + [1] * 200, dtype=np.int64)
    null = {0: {'n': 30, 'mu_rate': 0.01, 'sd_rate': 0.002, 'mu_mmd': 0.1, 'sd_mmd': 0.01},
            1: {'n': 30, 'mu_rate': 0.01, 'sd_rate': 0.002, 'mu_mmd': 0.1, 'sd_mmd': 0.01},
            -1: {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan')}}
    version = small_version(X, y, [0, 1], {1: 0, 2: 1}, null)
    ledger = ledger_at(tmp_path)
    # labels of class 1, which the version has a reference for and does not flag
    covered = np.arange(200, 260)
    ledger.add(covered, y[covered], 6, 'audit', ['fit'] * len(covered), purpose='audit')
    region = int(np.bincount(version.route(X[covered]) + 1).argmax() - 1)

    class Report:
        regions = [RegionStatus(region=region)]
    report = type('R', (), {'regions': [type('W', (), {'region': region, 'n': 100, 'z_rate': 9.0,
                                                       'z_mmd': float('nan')})()]})()
    statuses = {r.region: r for r in region_statuses(version, X, ledger, report, {}, 3.0,
                                                     confirmed=[0, 1])}
    assert statuses[region].alarming is True
    assert statuses[region].attribution == 'unresolved', statuses[region].attribution
    assert investigation_targets([statuses[region]]) == [(region, 'pre_adoption_alarm', '')]


# ----------------------------------------------------------------------------- yield
def test_the_ledger_records_draws_spent_and_labels_of_the_target_obtained(tmp_path):
    ledger = ledger_at(tmp_path)
    # ten validation draws in the class 4 region yield three labels of class 4
    labels = np.array([0, 0, 4, 0, 4, 0, 0, 4, 0, 0], dtype=np.int64)
    ledger.add(np.arange(10), labels, 7, 'regioncal', ['val'] * 10, version=1,
               regions=np.full(10, 4), purpose='validation', trigger='routine', target=4)
    ledger.add(np.arange(20, 40), np.zeros(20, dtype=np.int64), 7, 'audit', ['fit'] * 20,
               purpose='audit', trigger='routine')
    out = draw_yield(ledger, 7)
    assert out[('validation', 4)] == (10, 3)
    assert out[('audit', -1)] == (20, 0)
    assert draw_yield(ledger, 8) == {}


def test_a_label_keeps_the_record_it_was_drawn_under(tmp_path):
    ledger = ledger_at(tmp_path)
    ledger.add(np.array([5]), np.array([4]), 3, 'regioncal', ['cal'], purpose='calibration',
               trigger='routine', target=2, episode='')
    ledger.add(np.array([5]), np.array([4]), 9, 'audit', ['fit'], purpose='investigation',
               trigger='alarm_episode', target=None, episode='ep-3')
    assert ledger.purposes().tolist() == ['calibration']
    assert ledger.rounds().tolist() == [3] and ledger.targets().tolist() == [2]
    assert ledger.episodes().tolist() == ['']


def test_the_selection_record_survives_a_reload(tmp_path):
    ledger = ledger_at(tmp_path)
    ledger.add(np.arange(3), np.array([4, 0, 4]), 6, 'regioncal', ['val'] * 3, version=2,
               regions=np.full(3, 4), purpose='validation', trigger='exception', target=4,
               episode='ep-2')
    ledger.save()
    back = ledger_at(tmp_path)
    assert back.purposes().tolist() == ['validation'] * 3
    assert back.triggers().tolist() == ['exception'] * 3
    assert back.targets().tolist() == [4, 4, 4] and back.episodes().tolist() == ['ep-2'] * 3
    assert back.versions().tolist() == [2, 2, 2] and back.regions().tolist() == [4, 4, 4]


def test_a_v1_ledger_reads_back_with_a_purpose_and_no_target(tmp_path):
    import json
    path = tmp_path / 'old.json'
    path.write_text(json.dumps({'7': [4, 3, 'audit', 'fit', -1, -1]}))
    back = AnnotationLedger(str(path))
    assert back.purposes().tolist() == ['audit'] and back.triggers().tolist() == ['routine']
    assert back.targets().tolist() == [-1] and back.episodes().tolist() == ['']



# ----------------------------------------------------------------------------- shortfall
class Pools:
    """A stand-in for the round's event pools, so a draw's actual spend can be checked
    against what was available rather than against its reservation."""

    def __init__(self, available):
        self.available = dict(available)          # purpose -> events it could still label
        self.taken = {}

    def sample(self, plan):
        n = min(int(plan.allocation), int(self.available.get(plan.purpose, 0)))
        self.available[plan.purpose] = int(self.available.get(plan.purpose, 0)) - n
        return DrawResult(np.arange(n))

    def reveal(self, plan, result):
        got = int(len(result.indices))
        self.taken[plan.purpose] = self.taken.get(plan.purpose, 0) + got
        return got


def run(plans, available, st=ST):
    pools = Pools(available)
    spent, unused = execute_draws(plans, pools.sample, pools.reveal, st)
    return pools, spent, unused


def test_a_draw_that_cannot_spend_its_reservation_passes_the_remainder_down():
    # an empty validation region under a full budget must not leave ten
    # eligible backlog samples unlabelled
    classes = [cls(2, state='shared_provisional', region=2, local_val=0)]
    res, plans = plan_draws(100, ST, classes, [], 'routine', True, False)
    assert (res.audit, res.validation, res.candidates) == (20, 10, 70)
    pools, spent, unused = run(plans, {'audit': 20, 'validation': 0, 'candidate': 100})
    assert spent['validation'] == 0
    assert spent['candidate'] == 80          # 70 reserved plus the 10 validation could not spend
    assert unused == 0 and sum(spent.values()) == 100


def test_a_partly_filled_draw_passes_only_what_it_could_not_spend():
    classes = [cls(2, state='shared_provisional', region=2, local_val=0)]
    _, plans = plan_draws(100, ST, classes, [], 'routine', True, False)
    _, spent, unused = run(plans, {'audit': 20, 'validation': 4, 'candidate': 100})
    assert spent['validation'] == 4 and spent['candidate'] == 76 and unused == 0


def test_a_region_with_no_routing_leaves_its_whole_reservation_to_the_backlog():
    regions = [reg(2, cls=2, eligible_cal=10)]
    _, plans = plan_draws(100, ST, [], regions, 'routine', True, False)
    _, spent, unused = run(plans, {'audit': 20, 'calibration': 0, 'candidate': 100})
    assert spent['calibration'] == 0 and spent['candidate'] == 80 and unused == 0


def test_the_spare_reaches_the_investigation_draw_first_and_never_past_its_cap():
    classes = [cls(2, state='shared_provisional', region=2, local_val=0)]
    regions = [reg(4, cls=4, eligible_cal=10), reg(2, cls=2, alarming=True, attribution='unresolved')]
    res, plans = plan_draws(100, ST, classes, regions, 'routine', True, False)
    assert (res.validation, res.regional, res.investigation, res.candidates) == (10, 20, 50, 0)
    # validation and the regional draw find nothing: 30 spare, but investigation may only
    # rise to its cap of 60, so 20 goes to it and 10 to the backlog
    _, spent, unused = run(plans, {'audit': 20, 'validation': 0, 'calibration': 0,
                                   'investigation': 100, 'candidate': 100})
    assert spent['investigation'] == 60      # 50 reserved plus 10, its cap
    assert spent['candidate'] == 20          # the 20 investigation could not take
    assert unused == 0 and sum(spent.values()) == 100


def test_investigation_already_at_its_cap_passes_the_spare_straight_to_the_backlog():
    regions = [reg(2, cls=2, alarming=True, attribution='unresolved', full_rate_null=True),
               reg(4, cls=4, eligible_cal=10)]
    res, plans = plan_draws(100, ST, [], regions, 'routine', True, False)
    assert res.regional == 20 and res.investigation == 60 and res.candidates == 0
    _, spent, unused = run(plans, {'audit': 20, 'calibration': 0, 'investigation': 100,
                                   'candidate': 100})
    assert spent['investigation'] == 60      # already at the cap: the regional 20 passes it by
    assert spent['candidate'] == 20 and unused == 0


def test_the_spare_is_shared_across_several_investigated_regions():
    regions = [reg(2, cls=2, alarming=True, attribution='unresolved', full_rate_null=True),
               reg(4, cls=4, alarming=True, attribution='unresolved', full_rate_null=True),
               reg(5, cls=5, eligible_cal=10)]
    _, plans = plan_draws(100, ST, [], regions, 'routine', True, True)
    # audit 20, learning 20, regional 20, investigation 40 across two regions
    inv = [p for p in plans if p.purpose == 'investigation']
    assert sorted(p.allocation for p in inv) == [20, 20]
    _, spent, _ = run(plans, {'audit': 20, 'calibration': 0, 'investigation': 100,
                              'learning': 100, 'candidate': 100})
    assert spent['investigation'] == 60      # 40 reserved plus the regional draw's 20, at the cap
    assert sorted(p.allocation for p in inv) == [30, 30]


def test_the_audit_shortfall_is_never_redistributed():
    _, plans = plan_draws(100, ST, [], [], 'routine', True, False)
    _, spent, unused = run(plans, {'audit': 5, 'candidate': 100})
    assert spent['audit'] == 5 and spent['candidate'] == 80    # not 95
    assert unused == 15                                       # recorded, and buys nothing


def test_budget_the_backlog_cannot_spend_either_is_recorded_unused():
    _, plans = plan_draws(100, ST, [], [], 'routine', True, False)
    _, spent, unused = run(plans, {'audit': 20, 'candidate': 30})
    assert spent['candidate'] == 30 and unused == 50


def test_the_learning_shortfall_reaches_the_backlog():
    _, plans = plan_draws(100, ST, [], [], 'routine', True, True)
    _, spent, unused = run(plans, {'audit': 20, 'learning': 3, 'candidate': 100})
    assert spent['learning'] == 3 and spent['candidate'] == 77 and unused == 0


# ----------------------------------------------------------------------------- selection records
def test_an_exception_validation_draw_carries_its_episode():
    classes = [cls(2, state='shared_validated', region=2, exception_open=True, exception_episode='ep-4')]
    _, plans = plan_draws(100, ST, classes, [], 'exception', False, False)
    val = [p for p in plans if p.purpose == 'validation'][0]
    assert val.trigger == 'exception' and val.target == 2 and val.episode == 'ep-4'


def test_an_alarm_episode_investigation_carries_the_region_class_as_its_target():
    regions = [reg(2, cls=2, alarm_episode=True, episode_id='ep-9', full_rate_null=True)]
    _, plans = plan_draws(100, ST, [], regions, 'routine', True, False)
    inv = [p for p in plans if p.purpose == 'investigation'][0]
    assert inv.target == 2 and inv.episode == 'ep-9' and inv.trigger == 'alarm_episode'


def test_the_other_region_investigates_with_no_target():
    regions = [reg(-1, cls=None, alarming=True, attribution='unresolved')]
    _, plans = plan_draws(100, ST, [], regions, 'routine', True, False)
    inv = [p for p in plans if p.purpose == 'investigation'][0]
    assert inv.target is None and inv.region == -1


def test_refilling_a_region_after_a_reference_change_is_repeat_calibration():
    plain = [reg(2, cls=2, eligible_cal=10)]
    assert regional_targets(plain, {}, 50, 30, True) == [(2, 'calibration', 'routine')]
    again = [reg(2, cls=2, eligible_cal=10, repeat_calibration=True)]
    assert regional_targets(again, {}, 50, 30, True) == [(2, 'calibration', 'repeat_calibration')]
    supported = [reg(2, cls=2, eligible_cal=60, repeat_calibration=True)]
    classes = {2: cls(2, state='shared_provisional', local_fit=0)}
    assert regional_targets(supported, classes, 50, 30, True) == [(2, 'evidence', 'repeat_calibration')]


def test_an_episode_on_a_class_rolled_back_before_is_remediation():
    regions = [reg(2, cls=2, alarm_episode=True, episode_id='ep-2', rolled_back_before=True)]
    assert investigation_targets(regions) == [(2, 'remediation', 'ep-2')]
    classes = [cls(2, state='pending', exception_open=True, rolled_back_before=True)]
    assert validation_targets(classes, 10, 'exception') == [(2, 'remediation')]
    # a local candidate is not repeat work merely because the class was rolled back before
    first = [cls(2, state='pending', candidate_pending_validation=True, rolled_back_before=True)]
    assert validation_targets(first, 10, 'routine') == [(2, 'local_candidate')]


def test_the_status_reaches_the_plan_reaches_the_ledger_reaches_the_yield(tmp_path):
    rng = np.random.default_rng(21)
    feats = rng.normal(size=(600, 46)).astype(np.float32)
    y = np.array(([0] * 200) + ([2] * 200) + ([4] * 200), dtype=np.int64)
    version = small_version(feats[:400], y[:400], [0, 2], {1: 0, 2: 2, 3: 4}, {})
    ledger = ledger_at(tmp_path)
    window = np.arange(600)
    region_win = version.route(feats[window])
    classes = [cls(2, state='shared_provisional', region=2, local_val=0, local_fit=0,
                   exception_open=True, exception_episode='ep-5'),
               cls(4, state='informed', region=None, in_learning=True)]
    regions = [reg(int(r), cls=int(r) if r != -1 else None, alarming=(int(r) == 0),
                   attribution='unresolved') for r in version.regions]
    _, plans = plan_draws(100, ST, classes, regions, 'routine', True, True)

    def sample(plan):
        return sample_plan(plan, window, region_win, np.empty(0, dtype=np.int64), np.empty(0),
                           ledger, feats, version.weights, version.neuron_class, [4], ST,
                           np.random.default_rng(5))

    def reveal(plan, result):
        chosen = np.asarray(result.indices, dtype=np.int64)
        if len(chosen) == 0:
            return 0
        uses = assign_uses(plan.use_mode, len(chosen), np.random.default_rng(6), 0.2, 0.2)
        target = plan.target if result.targets is None else result.targets
        counts = ledger.add(chosen, y[chosen], 9, plan.role, uses, version=version.number,
                            regions=result.regions, purpose=plan.purpose, trigger=plan.trigger,
                            target=target, episode=plan.episode)
        return int(sum(counts.values()))

    execute_draws(plans, sample, reveal, ST)
    ledger.save()
    back = ledger_at(tmp_path)               # every record survives the round trip to disk
    purposes, triggers = back.purposes(), back.triggers()
    targets, episodes = back.targets(), back.episodes()

    val = purposes == 'validation'
    assert val.sum() > 0
    assert set(triggers[val]) == {'exception'} and set(targets[val]) == {2}
    assert set(episodes[val]) == {'ep-5'}

    learn = purposes == 'learning'
    assert learn.sum() > 0
    assert set(targets[learn]) == {4}        # the class predicted at selection, not the label
    assert set(back.uses()[val]) == {'val'}

    yields = draw_yield(back, 9)
    draws, hits = yields[('validation', 2)]
    assert draws == int(val.sum()) and hits == int((back.labels()[val] == 2).sum())
    assert hits <= draws                     # ten draws do not yield ten labels of the class


def test_several_learning_classes_keep_their_own_targets(tmp_path):
    rng = np.random.default_rng(22)
    feats = rng.normal(size=(500, 46)).astype(np.float32)
    y = np.array(([0] * 250) + ([2] * 250), dtype=np.int64)
    version = small_version(feats[:250], y[:250], [0], {1: 0, 2: 2, 3: 4}, {})
    ledger = ledger_at(tmp_path)
    window = np.arange(500)
    plan = DrawPlan('learning', 'routine', 40)
    result = sample_plan(plan, window, None, np.empty(0, dtype=np.int64), np.empty(0), ledger,
                         feats, version.weights, version.neuron_class, [2, 4], ST,
                         np.random.default_rng(7))
    assert len(result.indices) > 0 and result.targets is not None
    ledger.add(result.indices, y[result.indices], 9, 'learning', ['fit'] * len(result.indices),
               purpose='learning', trigger='routine', target=result.targets)
    ledger.save()
    back = ledger_at(tmp_path)
    assert set(back.targets().tolist()) == set(result.targets.tolist())
    assert len(set(back.targets().tolist())) > 1        # not one target for the whole draw
    for i, t in zip(back.indices().tolist(), back.targets().tolist()):
        assert t == int(version.route(feats[[i]])[0])   # each event's own prediction



# --------------------------------------------------------- spare reaching a draw reserved nothing
def test_an_eligible_investigation_reserved_nothing_still_takes_the_spare():
    # near the run-budget limit investigation is reserved nothing, and the
    # ten labels the validation draw could not spend must reach it before the backlog
    classes = [cls(2, state='shared_provisional', region=2, local_val=0, in_learning=True)]
    regions = [reg(4, alarming=True, attribution='unresolved', full_rate_null=True)]
    res, plans = plan_draws(50, ST, classes, regions, 'routine', True, True)
    assert (res.audit, res.learning, res.validation, res.investigation, res.candidates) == (20, 20, 10, 0, 0)
    inv = [p for p in plans if p.purpose == 'investigation']
    assert len(inv) == 1 and inv[0].allocation == 0        # eligible, reserved nothing, still planned
    pools, spent, unused = run(plans, {'audit': 20, 'learning': 20, 'validation': 0,
                                       'investigation': 100, 'candidate': 100})
    assert spent['validation'] == 0
    assert spent['investigation'] == 10                    # not the backlog's 10
    assert spent.get('candidate', 0) == 0
    assert unused == 0 and sum(spent.values()) == 50


def test_a_regional_draw_reserved_nothing_takes_the_spare_before_investigation():
    classes = [cls(2, state='shared_provisional', region=2, local_val=0, in_learning=True)]
    regions = [reg(5, cls=5, eligible_cal=10),
               reg(4, alarming=True, attribution='unresolved', full_rate_null=True)]
    res, plans = plan_draws(50, ST, classes, regions, 'routine', True, True)
    assert res.regional == 0 and res.investigation == 0
    _, spent, unused = run(plans, {'audit': 20, 'learning': 20, 'validation': 0,
                                   'calibration': 100, 'investigation': 100, 'candidate': 100})
    assert spent['calibration'] == 10 and spent.get('investigation', 0) == 0 and unused == 0


def test_several_investigated_regions_some_reserved_nothing_share_the_spare():
    classes = [cls(2, state='shared_provisional', region=2, local_val=0, in_learning=True)]
    # supported regions, so they claim the investigation draw and not the regional one
    regions = [reg(r, alarming=True, attribution='unresolved', full_rate_null=True)
               for r in (7, 4, 5)]
    res, plans = plan_draws(52, ST, classes, regions, 'routine', True, True)
    assert res.investigation == 2                          # two of the three regions get one each
    inv = sorted([p for p in plans if p.purpose == 'investigation'], key=lambda p: p.region)
    assert [(p.region, p.allocation) for p in inv] == [(4, 1), (5, 1), (7, 0)]
    _, spent, unused = run(plans, {'audit': 20, 'learning': 20, 'validation': 0,
                                   'investigation': 100, 'candidate': 100})
    # the ten the validation draw released are shared by the same rank, lower region first
    assert [(p.region, p.allocation) for p in inv] == [(4, 5), (5, 4), (7, 3)]
    assert spent['investigation'] == 12 and unused == 0 and sum(spent.values()) == 52


def test_spend_and_unused_always_account_for_the_whole_budget():
    scenarios = [
        (100, [cls(2, state='shared_provisional', region=2, local_val=0, in_learning=True)],
         [reg(0, cls=0, eligible_cal=10), reg(2, alarming=True, attribution='unresolved')], True),
        (50, [cls(2, state='shared_provisional', region=2, local_val=0)],
         [reg(4, alarming=True, attribution='unresolved')], True),
        (37, [], [reg(r, alarming=True, attribution='unresolved', full_rate_null=True)
                  for r in (1, 3)], False),
        (100, [], [], True),
        (8, [cls(2, state='shared_provisional', region=2, local_val=0)], [], True),
    ]
    for budget, classes, regions, learning in scenarios:
        for pools_available in ({'audit': 3, 'validation': 1, 'calibration': 0, 'evidence': 0,
                                 'investigation': 4, 'learning': 2, 'candidate': 5},
                                {'audit': 999, 'validation': 999, 'calibration': 999, 'evidence': 999,
                                 'investigation': 999, 'learning': 999, 'candidate': 999},
                                {'audit': 20, 'validation': 0, 'calibration': 0, 'evidence': 0,
                                 'investigation': 0, 'learning': 0, 'candidate': 0}):
            _, plans = plan_draws(budget, ST, classes, regions, 'routine', True, learning)
            order = [p.purpose for p in plans]
            if 'learning' in order:                       # uniform draws come before learning
                for uniform in ('validation', 'calibration', 'evidence', 'investigation'):
                    if uniform in order:
                        assert order.index(uniform) < order.index('learning')
            _, spent, unused = run(plans, dict(pools_available))
            assert sum(spent.values()) + unused == budget, (budget, spent, unused)
            inv = sum(p.allocation for p in plans if p.purpose == 'investigation')
            assert inv <= ST.investigation_cap
            assert spent.get('investigation', 0) <= ST.investigation_cap
            regional = sum(p.allocation for p in plans if p.purpose in ('calibration', 'evidence'))
            assert regional <= ST.region_draw
            assert sum(p.allocation for p in plans if p.purpose == 'validation') <= ST.val_draw


def test_a_group_never_rises_above_its_own_size():
    # the regional draw may take spare, but never past region_draw
    classes = [cls(2, state='shared_provisional', region=2, local_val=0)]
    regions = [reg(5, cls=5, eligible_cal=10)]
    _, plans = plan_draws(100, ST, classes, regions, 'routine', True, False)
    cal = [p for p in plans if p.purpose == 'calibration'][0]
    assert cal.allocation == 20
    run(plans, {'audit': 20, 'validation': 0, 'calibration': 999, 'candidate': 999})
    assert cal.allocation == 20                            # the 10 spare went past it


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))


# --------------------------------- the validation evidence a routing refresh waits on
# A refresh whose gates pass and whose bound is clear can still be refused because another
# represented class holds fewer than the 30 validation labels the non-regression check
# needs. The refresh request makes that class a validation target.
def test_a_class_blocking_a_refresh_becomes_a_validation_target(tmp_path):
    classes = [cls(2, state='local', local_val=16), cls(7, state='local', local_val=40)]
    assert validation_targets(classes, 10, 'routine') == []
    assert validation_targets(classes, 10, 'routine', refresh_blocking=[2]) == [(2, 'routing_refresh')]
    # and under the other configuration, where the routine trigger is off
    assert validation_targets(classes, 10, 'exception', refresh_blocking=[2]) == [(2, 'routing_refresh')]


def test_the_existing_triggers_keep_precedence_over_the_refresh_request(tmp_path):
    """The request makes a class eligible; it never renames an existing reason."""
    held = [cls(2, state='local', local_val=16, candidate_pending_validation=True)]
    assert validation_targets(held, 10, 'routine', refresh_blocking=[2]) == [(2, 'local_candidate')]
    open_ep = [cls(2, state='local', local_val=16, exception_open=True, exception_episode='e1')]
    assert validation_targets(open_ep, 10, 'routine', refresh_blocking=[2]) == [(2, 'exception')]


def test_the_request_pays_for_an_ordinary_validation_draw_within_the_same_budget(tmp_path):
    """
    It buys a place in the validation draw, with its own trigger on the record, and no
    change to the reservation the budget allows.
    """
    st = ST
    classes = [cls(2, state='local', local_val=16, region=2), cls(7, state='local', local_val=40, region=7)]
    plain_res, plain = plan_draws(60, st, classes, [], 'routine', True, False)
    res, plans = plan_draws(60, st, classes, [], 'routine', True, False, refresh_blocking=[2])
    val = [p for p in plans if p.purpose == 'validation']
    assert [p.trigger for p in val] == ['routing_refresh'] and val[0].target == 2
    assert val[0].allocation > 0
    assert not [p for p in plain if p.purpose == 'validation']
    assert res.audit == plain_res.audit and res.learning == plain_res.learning
    assert res.validation + res.regional + res.investigation + res.audit + res.learning \
        + res.candidates == plain_res.validation + plain_res.regional + plain_res.investigation \
        + plain_res.audit + plain_res.learning + plain_res.candidates


def test_no_request_leaves_the_allocation_exactly_as_it_was(tmp_path):
    st = ST
    classes = [cls(2, state='local', local_val=16, region=2)]
    a = plan_draws(60, st, classes, [], 'routine', True, False)
    b = plan_draws(60, st, classes, [], 'routine', True, False, refresh_blocking=[])
    assert a[0] == b[0] and [(p.purpose, p.trigger, p.allocation) for p in a[1]] \
        == [(p.purpose, p.trigger, p.allocation) for p in b[1]]


def test_the_routine_trigger_of_a_shared_provisional_class_keeps_precedence_too(tmp_path):
    """
    The request never renames the routine trigger of a shared provisional class short of
    local validation. Under the measurement configuration that
    class is eligible as routine and stays so; under the other configuration, where the
    routine trigger is off, the request is what makes it eligible.
    """
    shared = [cls(4, state='shared_provisional', region=4, local_val=5)]
    assert validation_targets(shared, 10, 'routine') == [(4, 'routine')]
    assert validation_targets(shared, 10, 'routine', refresh_blocking=[4]) == [(4, 'routine')]
    assert validation_targets(shared, 10, 'exception') == []
    assert validation_targets(shared, 10, 'exception', refresh_blocking=[4]) == [(4, 'routing_refresh')]


def test_the_investigation_draw_follows_the_alarm_rule_not_the_pooled_threshold(tmp_path):
    """A client crossing between the thresholds does not trigger investigation by itself. A
    preceding federation alert permits investigation of an eligible local region without
    another individual crossing."""
    from lifecycle import AlarmRule, region_key
    rng = np.random.default_rng(31)
    X = np.concatenate([rng.normal(0.0, 0.3, size=(200, 46)),
                        rng.normal(20.0, 0.3, size=(200, 46))]).astype(np.float32)
    y = np.array([0] * 200 + [1] * 200, dtype=np.int64)
    null = {0: {'n': 30, 'mu_rate': 0.01, 'sd_rate': 0.002, 'mu_mmd': 0.1, 'sd_mmd': 0.01},
            1: {'n': 30, 'mu_rate': 0.01, 'sd_rate': 0.002, 'mu_mmd': 0.1, 'sd_mmd': 0.01},
            -1: {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan')}}
    version = small_version(X, y, [0, 1], {1: 0, 2: 1}, null)
    ledger = ledger_at(tmp_path)
    covered = np.arange(200, 260)
    ledger.add(covered, y[covered], 6, 'audit', ['fit'] * len(covered), purpose='audit')
    region = int(np.bincount(version.route(X[covered]) + 1).argmax() - 1)
    report = type('R', (), {'regions': [type('W', (), {'region': region, 'key': region_key(region), 'n': 100,
                                                       'z_rate': 4.4, 'z_mmd': float('nan')})()]})()
    between = AlarmRule.from_config({'alarm_k': 3.82, 'alarm_k_local': 5.03})
    statuses = {r.region: r for r in region_statuses(version, X, ledger, report, {}, between, confirmed=[0, 1])}
    assert statuses[region].alarming is False
    assert investigation_targets([statuses[region]]) == []
    pooled = AlarmRule.from_config({'alarm_k': 3.82, 'alarm_k_local': 5.03}, pooled_regions=[region_key(region)])
    statuses = {r.region: r for r in region_statuses(version, X, ledger, report, {}, pooled, confirmed=[0, 1])}
    assert statuses[region].alarming is True                 # the federation alarmed here and this site's z is elevated
    assert investigation_targets([statuses[region]]) == [(region, 'pre_adoption_alarm', '')]
    quiet = type('R', (), {'regions': [type('W', (), {'region': region, 'key': region_key(region), 'n': 100,
                                                      'z_rate': 0.4, 'z_mmd': float('nan')})()]})()
    statuses = {r.region: r for r in region_statuses(version, X, ledger, quiet, {}, pooled, confirmed=[0, 1])}
    assert statuses[region].alarming is True                 # the federation alert needs no individual crossing
    assert investigation_targets([statuses[region]]) == [(region, 'pre_adoption_alarm', '')]
    small = type('R', (), {'regions': [type('W', (), {'region': region, 'key': region_key(region), 'n': 3,
                                                      'z_rate': 9.9, 'z_mmd': float('nan')})()]})()
    statuses = {r.region: r for r in region_statuses(version, X, ledger, small, {}, pooled, confirmed=[0, 1])}
    assert statuses[region].alarming is False                # an undersized region is not evaluable
    # a bare float is read as the local threshold
    statuses = {r.region: r for r in region_statuses(version, X, ledger, report, {}, 3.0, confirmed=[0, 1])}
    assert statuses[region].alarming is True
