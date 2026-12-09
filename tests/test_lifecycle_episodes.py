"""
Investigation episodes after adoption: the support minimum,
the strict comparison, the block on the first qualifying window and what clears it, the
exception on the second, the alarm opener on a supported region, the recent-evidence gate
check, the four primary closures, a discovery finding that closes nothing, and what a
version change does to an open episode.

    python -m pytest tests/test_lifecycle_episodes.py
"""
import numpy as np
import pytest

from annotation import AnnotationLedger, DetectorVersion, ReferenceStats
from lifecycle import (ALARM, DISCOVERY, EXCEPTION, Episode, FAIL, LifecycleSettings, MISMATCH,
                       NOT_EVALUABLE, PASS,
                       REPLACED, RegionWatch, RegionWindow, TRANSIENT, UNRESOLVED,
                       blocks_recovery, close_episode, load_episodes, load_watches,
                       recent_validation, region_supported, retire_episodes, save_episodes,
                       save_watches, update_open_episode, update_watch, withdraw_baseline)

ST = LifecycleSettings.from_config({})          # level 0.2, min_region 25, exception_rounds 2
LEVEL, MIN_REGION, ROUNDS = ST.version_new_class_max_flag, ST.min_region, ST.exception_rounds


def watch(region=2, cls=2, revision='c2:local:v1', **kw):
    return RegionWatch(region=region, cls=cls, revision_id=revision, **kw)


def step(w, episodes, flagged, n, alarming=False, supported=False, server_round=5):
    return update_watch(w, episodes, flagged, n, alarming, supported, 0, server_round,
                        LEVEL, MIN_REGION, ROUNDS)


# ----------------------------------------------------------------------------- the exception
def test_a_window_below_the_support_minimum_moves_neither_the_counter_nor_the_block():
    w, eps = watch(), {}
    out = step(w, eps, flagged=24, n=24)          # every event flagged, but 24 < min_region 25
    assert out.evaluated is False
    assert w.qualifying == 0 and w.blocked is False and eps == {}


def test_a_share_exactly_at_the_level_does_not_qualify():
    w, eps = watch(), {}
    out = step(w, eps, flagged=20, n=100)         # 0.2 is not strictly greater than 0.2
    assert out.evaluated is True and out.qualified is False
    assert w.qualifying == 0 and w.blocked is False


def test_the_first_qualifying_window_blocks_the_baseline_without_opening_an_episode():
    w, eps = watch(), {}
    out = step(w, eps, flagged=21, n=100)         # 0.21 > 0.2
    assert out.qualified is True and out.opened is None
    assert w.qualifying == 1 and w.blocked is True and eps == {}


def test_the_block_persists_across_an_unevaluable_window():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    step(w, eps, flagged=10, n=10)                # below the support minimum: no effect
    assert w.blocked is True and w.qualifying == 1 and eps == {}


def test_a_low_rate_evaluated_window_before_opening_resets_the_counter_and_clears_the_block():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    assert w.blocked is True
    step(w, eps, flagged=5, n=100)                # 0.05, at or below the level
    assert w.qualifying == 0 and w.blocked is False and eps == {}


def test_two_consecutive_evaluated_qualifying_windows_open_the_exception():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100, server_round=5)
    out = step(w, eps, flagged=40, n=100, server_round=6)
    assert out.opened is not None and out.withdrew_baseline is True
    episode = out.opened
    assert episode.opener == EXCEPTION and episode.cls == 2 and episode.region == 2
    assert episode.revision_id == 'c2:local:v1' and episode.opened_round == 6
    assert abs(episode.opening_figure - 0.4) < 1e-12
    assert w.episode == episode.episode_id and w.blocked is True
    assert eps[episode.episode_id] is episode


def test_an_unevaluable_window_between_two_qualifying_ones_does_not_break_the_run():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    step(w, eps, flagged=10, n=10)                # unevaluable: the counter stands
    out = step(w, eps, flagged=30, n=100)
    assert out.opened is not None and w.qualifying == 2


def test_the_exception_withdraws_a_baseline_built_earlier():
    version = DetectorVersion.__new__(DetectorVersion)
    version.null = {2: {'n': 0, 'mu_rate': float('nan'), 'provisional': True, 'cal_n': 40, 'cal_flags': 2}}
    assert withdraw_baseline(version, 2) is True
    assert 'provisional' not in version.null[2] and 'cal_n' not in version.null[2]
    assert withdraw_baseline(version, 2) is False          # nothing left to withdraw
    assert withdraw_baseline(version, 9) is False          # a region with no baseline


# ----------------------------------------------------------------------------- the alarm
def test_an_alarm_on_a_supported_region_opens_an_episode_at_once():
    w, eps = watch(), {}
    out = step(w, eps, flagged=5, n=100, alarming=True, supported=True, server_round=7)
    assert out.opened is not None and out.opened.opener == ALARM
    assert w.episode == out.opened.episode_id and w.blocked is True
    assert out.opened.opened_round == 7


def test_a_supported_region_that_does_not_alarm_opens_nothing():
    w, eps = watch(), {}
    out = step(w, eps, flagged=90, n=100, alarming=False, supported=True)
    assert out.opened is None and eps == {} and w.blocked is False


def test_the_opener_is_decided_by_whether_the_region_has_a_supported_baseline():
    supported = RegionWindow(2, '2', 100, 5, 0.1, 1.0, 1.0, rate_ok=True, mmd_ok=True,
                             provisional=False, cal_n=0, tag='')
    provisional_short = RegionWindow(2, '2', 100, 5, 0.1, 1.0, 1.0, rate_ok=False, mmd_ok=False,
                                     provisional=True, cal_n=20, tag='')
    provisional_full = RegionWindow(2, '2', 100, 5, 0.1, 1.0, 1.0, rate_ok=False, mmd_ok=False,
                                    provisional=True, cal_n=60, tag='')
    bare = RegionWindow(2, '2', 100, 5, 0.1, 1.0, 1.0, rate_ok=False, mmd_ok=False,
                        provisional=False, cal_n=0, tag='')
    assert region_supported(supported, 50) is True
    assert region_supported(provisional_full, 50) is True
    assert region_supported(provisional_short, 50) is False     # a baseline on fewer than 50
    assert region_supported(bare, 50) is False


def test_an_open_episode_takes_no_further_openers():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    step(w, eps, flagged=30, n=100)
    assert len(eps) == 1
    step(w, eps, flagged=90, n=100, alarming=True, supported=True)
    assert len(eps) == 1                          # the open episode stands


# ----------------------------------------------------------------------------- closure
def test_an_exception_closes_transient_after_two_clearing_windows_and_releases_the_block():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    assert update_open_episode(w, episode, 5, 100, False, True, LEVEL, MIN_REGION, ROUNDS) is False
    assert w.clearing == 1
    assert update_open_episode(w, episode, 3, 100, False, True, LEVEL, MIN_REGION, ROUNDS) is True
    close_episode(episode, w, TRANSIENT, 12)
    assert episode.closure == TRANSIENT and episode.closed_round == 12 and episode.open is False
    assert w.blocked is False and w.episode == '' and w.clearing == 0


def test_a_qualifying_window_during_an_episode_restarts_the_clearing_run():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    update_open_episode(w, episode, 5, 100, False, True, LEVEL, MIN_REGION, ROUNDS)
    assert w.clearing == 1
    update_open_episode(w, episode, 50, 100, False, True, LEVEL, MIN_REGION, ROUNDS)
    assert w.clearing == 0


def test_an_unevaluable_window_during_an_exception_leaves_the_clearing_counter_alone():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    update_open_episode(w, episode, 2, 100, False, True, LEVEL, MIN_REGION, ROUNDS)
    assert w.clearing == 1
    assert update_open_episode(w, episode, 1, 10, False, True, LEVEL, MIN_REGION, ROUNDS) is False
    assert w.clearing == 1


def test_an_alarm_episode_closes_transient_on_two_quiet_windows():
    w, eps = watch(), {}
    episode = step(w, eps, flagged=5, n=100, alarming=True, supported=True).opened
    assert update_open_episode(w, episode, 5, 100, True, True, LEVEL, MIN_REGION, ROUNDS) is False
    assert update_open_episode(w, episode, 5, 100, False, True, LEVEL, MIN_REGION, ROUNDS) is False
    assert update_open_episode(w, episode, 5, 100, False, True, LEVEL, MIN_REGION, ROUNDS) is True


def test_mismatch_and_unresolved_keep_the_block_and_replaced_retires_the_revision():
    for closure in (MISMATCH, UNRESOLVED, REPLACED):
        w, eps = watch(), {}
        step(w, eps, flagged=30, n=100)
        episode = step(w, eps, flagged=30, n=100).opened
        close_episode(episode, w, closure, 14)
        assert episode.closure == closure and w.episode == ''
        assert w.blocked is True, f'{closure} released the block'


def test_a_discovery_finding_closes_nothing_and_releases_no_block():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    episode.find(DISCOVERY, 9, cls=7)
    assert episode.open is True and w.blocked is True and w.episode == episode.episode_id
    assert [f['finding'] for f in episode.findings] == [DISCOVERY]


def test_every_finding_is_kept_beside_the_primary_closure():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    episode.find(DISCOVERY, 9, cls=7)
    episode.find('gate2', 10, outcome='fail', figure=0.6, n=12)
    close_episode(episode, w, MISMATCH, 10, gate=2)
    kinds = [f['finding'] for f in episode.findings]
    assert kinds == [DISCOVERY, 'gate2', 'closure']
    assert episode.closure == MISMATCH



def test_a_window_that_produced_no_statistic_is_not_evidence_the_alarm_ended():
    # two empty windows must not advance the clearing counter to a transient closure
    w, eps = watch(), {}
    episode = step(w, eps, flagged=5, n=100, alarming=True, supported=True).opened
    assert update_open_episode(w, episode, 0, 0, False, False, LEVEL, MIN_REGION, ROUNDS) is False
    assert update_open_episode(w, episode, 0, 0, False, False, LEVEL, MIN_REGION, ROUNDS) is False
    assert w.clearing == 0 and episode.open is True
    # two windows that did produce one do close it
    assert update_open_episode(w, episode, 5, 100, False, True, LEVEL, MIN_REGION, ROUNDS) is False
    assert update_open_episode(w, episode, 5, 100, False, True, LEVEL, MIN_REGION, ROUNDS) is True


def test_an_unevaluated_window_leaves_a_clearing_run_where_it_stands():
    w, eps = watch(), {}
    episode = step(w, eps, flagged=5, n=100, alarming=True, supported=True).opened
    update_open_episode(w, episode, 5, 100, False, True, LEVEL, MIN_REGION, ROUNDS)
    assert w.clearing == 1
    assert update_open_episode(w, episode, 0, 0, False, False, LEVEL, MIN_REGION, ROUNDS) is False
    assert w.clearing == 1                      # neither advanced nor reset
    assert update_open_episode(w, episode, 5, 100, False, True, LEVEL, MIN_REGION, ROUNDS) is True


def test_mismatch_takes_precedence_over_a_transient_closure():
    from lifecycle import finish_transient
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    episode.find('gate2', 10, outcome=FAIL, figure=0.61, n=14)
    assert finish_transient(episode, w, 10) is False      # the round's gate check failed it
    assert episode.open is True
    fresh = step(watch(region=4, cls=4), eps, flagged=30, n=100) and None
    w2, eps2 = watch(), {}
    step(w2, eps2, flagged=30, n=100)
    other = step(w2, eps2, flagged=30, n=100).opened
    other.find('gate2', 10, outcome=PASS, figure=0.05, n=14)
    assert finish_transient(other, w2, 10) is True
    assert other.closure == TRANSIENT and w2.blocked is False


def test_a_transient_closure_without_an_evaluable_gate_records_that():
    from lifecycle import finish_transient
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    assert finish_transient(episode, w, 11) is True
    closure = [f for f in episode.findings if f['finding'] == 'closure'][0]
    assert closure['gate2'] == NOT_EVALUABLE and episode.closure == TRANSIENT


def test_an_already_closed_episode_is_not_closed_again():
    from lifecycle import finish_transient
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    close_episode(episode, w, MISMATCH, 9)
    assert finish_transient(episode, w, 11) is False and episode.closure == MISMATCH


# ----------------------------------------------------------------------------- recovery
def test_an_open_or_unresolved_episode_holds_recovery_back():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    assert blocks_recovery(eps, 2) is True and blocks_recovery(eps, 4) is False
    close_episode(episode, w, UNRESOLVED, 20)
    assert blocks_recovery(eps, 2) is True          # terminal, and still against recovery
    episode.closure = TRANSIENT
    assert blocks_recovery(eps, 2) is False


# ----------------------------------------------------------------------------- version change
def test_a_version_change_resets_the_counters_and_keeps_an_episode_whose_revision_survives():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    w.qualifying, w.clearing = 2, 1
    closed = retire_episodes(eps, {2: w}, ['c2:local:v1', 'c0:historical:v0'], 11)
    assert closed == [] and episode.open is True
    assert w.qualifying == 0 and w.clearing == 0 and w.episode == episode.episode_id


def test_an_episode_whose_revision_the_new_version_drops_closes_replaced():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    closed = retire_episodes(eps, {2: w}, ['c2:local:v3'], 11)
    assert closed == [episode.episode_id]
    assert episode.closure == REPLACED and episode.closed_round == 11
    assert w.episode == '' and w.blocked is True


def test_a_closed_episode_is_not_retired_again():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    close_episode(episode, w, TRANSIENT, 10)
    assert retire_episodes(eps, {2: w}, [], 11) == []
    assert episode.closure == TRANSIENT and episode.closed_round == 10


# ----------------------------------------------------------------------------- the gate check
def test_the_recent_evidence_is_the_validation_labels_drawn_since_the_episode_opened(tmp_path):
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    ledger.add(np.arange(0, 20), np.full(20, 2), 4, 'audit', ['val'] * 20)      # before
    ledger.add(np.arange(20, 32), np.full(12, 2), 9, 'regioncal', ['val'] * 12)  # since
    ledger.add(np.arange(40, 50), np.full(10, 2), 9, 'regioncal', ['fit'] * 10)  # not validation
    ledger.add(np.arange(60, 70), np.full(10, 4), 9, 'regioncal', ['val'] * 10)  # another class
    recent = recent_validation(ledger, 2, opened_round=9)
    assert set(recent.tolist()) == set(range(20, 32))
    assert len(recent_validation(ledger, 2, opened_round=4)) == 32
    assert len(recent_validation(ledger, 7, opened_round=4)) == 0


def test_the_recent_evidence_gate_is_not_evaluable_below_the_local_minimum(tmp_path):
    ledger = AnnotationLedger(str(tmp_path / 'l.json'))
    ledger.add(np.arange(0, 9), np.full(9, 2), 9, 'regioncal', ['val'] * 9)
    assert len(recent_validation(ledger, 2, 9)) == 9 < ST.min_local_val
    ledger.add(np.arange(9, 11), np.full(2, 2), 10, 'regioncal', ['val'] * 2)
    assert len(recent_validation(ledger, 2, 9)) == 11 >= ST.min_local_val


# ----------------------------------------------------------------------------- persistence
def test_watches_and_episodes_survive_the_round_trip_through_the_state_file():
    w, eps = watch(), {}
    step(w, eps, flagged=30, n=100)
    episode = step(w, eps, flagged=30, n=100).opened
    episode.find(DISCOVERY, 9, cls=7)
    cstate = {}
    save_watches(cstate, {2: w})
    save_episodes(cstate, eps)
    import json
    cstate = json.loads(json.dumps(cstate))            # exactly what the state file does
    back_w, back_e = load_watches(cstate), load_episodes(cstate)
    assert back_w[2].blocked is True and back_w[2].episode == episode.episode_id
    assert back_w[2].revision_id == 'c2:local:v1' and back_w[2].qualifying == 2
    kept = back_e[episode.episode_id]
    assert kept.opener == EXCEPTION and kept.cls == 2 and kept.open is True
    assert abs(kept.opening_figure - 0.3) < 1e-12
    assert [f['finding'] for f in kept.findings] == [DISCOVERY]


def test_an_episode_identifier_names_the_client_region_revision_and_round():
    w, eps = watch(region=4, cls=4, revision='c4:shared@r6:v2'), {}
    step(w, eps, flagged=30, n=100, server_round=5)
    episode = step(w, eps, flagged=30, n=100, server_round=6).opened
    assert episode.episode_id == 'c0-r4-c4:shared@r6:v2-m6'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))


# ----------------------------------------------------------------------------- the alarm rule
# Federation alerts from either branch reach clients in the next round.
def test_a_crossing_between_the_thresholds_does_not_alarm_at_the_client():
    from lifecycle import AlarmRule
    rule = AlarmRule.from_config({'alarm_k': 3.82, 'alarm_k_local': 5.03})
    assert rule.local_k == 5.03 and rule.pooled_regions == frozenset()
    assert rule.alarms('1', 4.36, float('nan')) is False       # above alarm_k, below alarm_k_local
    assert rule.alarms('1', float('nan'), 4.9) is False
    assert rule.alarms('1', 5.04, float('nan')) is True
    assert rule.alarms('other', float('nan'), 6.6) is True


def test_a_federation_alert_does_not_require_an_individual_crossing():
    from lifecycle import AlarmRule
    rule = AlarmRule.from_config({'alarm_k': 3.82, 'alarm_k_local': 5.03}, pooled_regions=['1'])
    assert rule.alarms('1', 1.3, float('nan')) is True      # ten clients at 1.3 pool to 4.11, above alarm_k
    assert rule.alarms('1', 0.2, 0.1) is True
    assert rule.alarms('0', 4.5, 4.5) is False              # elevated, but the federation did not alarm on this region
    assert rule.alarms('1', float('nan'), float('nan')) is False
    assert '1' in rule.describe()


def test_without_a_local_threshold_only_a_federation_alert_can_trigger():
    from lifecycle import AlarmRule
    rule = AlarmRule.from_config({'alarm_k': 3.0})
    assert rule.local_k == float('inf') and rule.pooled_k == 3.0
    assert rule.alarms('1', 50.0, 50.0) is False            # no federation alarm: nothing, however high the own z
    pooled = AlarmRule.from_config({'alarm_k': 3.0}, ['other'])
    assert pooled.alarms('other', 3.1, float('nan')) is True
    assert pooled.alarms('other', 0.2, float('nan')) is True
    assert pooled.alarms('other', float('nan'), float('nan')) is False


def test_an_undersized_region_is_not_evaluable_whatever_its_z():
    from lifecycle import AlarmRule
    rule = AlarmRule.from_config({'alarm_k': 3.82, 'alarm_k_local': 5.03, 'min_region': 25}, pooled_regions=['1'])
    small = type('W', (), {'region': 1, 'n': 1, 'z_rate': 9.95, 'z_mmd': float('nan')})()
    assert rule.evaluable(small) is False and rule.alarms_window(small) is False
    big = type('W', (), {'region': 1, 'n': 25, 'z_rate': 9.95, 'z_mmd': float('nan')})()
    assert rule.alarms_window(big) is True
    no_z = type('W', (), {'region': 1, 'n': 400, 'z_rate': float('nan'), 'z_mmd': float('nan')})()
    assert rule.evaluable(no_z) is False
    other = type('W', (), {'region': -1, 'n': 100, 'z_rate': 0.1, 'z_mmd': 0.1})()
    assert AlarmRule.from_config({'alarm_k': 3.0, 'min_region': 25}, ['other']).alarms_window(other) is True


def test_a_bare_threshold_is_read_as_both_thresholds():
    from lifecycle import AlarmRule
    rule = AlarmRule.coerce(3.0)
    assert rule.local_k == 3.0 and rule.pooled_k == 3.0 and rule.alarms('1', 3.1, float('nan')) is True
    assert AlarmRule.coerce(rule) is rule
