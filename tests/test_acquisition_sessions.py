"""The acquisition session contract, at its declared operating point.

Every number here is the declared default: an inclusive ceiling of 800 labels per client per
round over an ordinary ladder of 100, a uniform exploration share of ten per cent of the
session portion, a run cap of 14,500 counted on reveals, a rolling lookback of L = 10 on
`presentation_round >= current_round - L`, expiry four rounds after the last qualifying
alarm under a 12-round cap, a cool-down of four rounds without acquisition, and a control
schedule of nine rounds in every fifteen from the first monitoring round.

These establish the arithmetic. What a run acquires, fits and validates under it is
measured by the bounded fixtures in `test_protocol_fixtures.py`, not here.

    python -m pytest tests/test_acquisition_sessions.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acquisition_sessions import (BALANCED, CAPPED, CEILING, ENDPOINT, EXPIRED,  # noqa: E402
                                  LOOKBACK, RUN_CAP, SCHEDULED_END,
                                  ContractError, EligiblePool, Session, SessionSettings,
                                  attribute_confirmation, balanced_allocation,
                                  eligible_windows, expiry_of, load_sessions,
                                  reserve_draw, reserve_generator, rotate, round_allocation,
                                  save_sessions, scheduled_rounds, session_targets,
                                  split_targeted, stranded_this_round, update_sessions)

METHOD = SessionSettings(enabled=True, trigger='alarm')
CONTROL = SessionSettings(enabled=True, trigger='schedule')
LADDER = 100                 # the ordinary ladder, first call on the ceiling
ENDPOINT_ROUND = 33          # observation rounds plus the drain, on the production corpus design


def sessions_of(*sessions):
    return {s.session_id: s for s in sessions}


# ------------------------------------------------------------------ the declared settings
def test_the_defaults_are_the_settled_operating_point():
    assert (CEILING, RUN_CAP, LOOKBACK) == (800, 14500, 10)
    assert METHOD.ceiling == 800 and METHOD.uniform_share == 0.10 and METHOD.lookback == 10
    assert (METHOD.grace_rounds, METHOD.max_open_rounds, METHOD.cooldown_rounds) == (4, 12, 4)
    assert (CONTROL.schedule_open_rounds, CONTROL.schedule_period_rounds) == (9, 15)


def test_a_misspelt_session_key_is_refused_rather_than_ignored():
    """A dropped key would leave the run on the default operating point rather than the
    one the configuration asks for, and nothing downstream would say so."""
    with pytest.raises(ContractError, match='lookbak'):
        SessionSettings.from_config({'sessions': {'enabled': True, 'lookbak': 4}})


@pytest.mark.parametrize('block', [{'trigger': 'whenever'}, {'ceiling': 0},
                                   {'uniform_share': 1.0}, {'lookback': -1},
                                   {'max_open_rounds': 0},
                                   {'schedule_open_rounds': 16, 'schedule_period_rounds': 15}])
def test_an_incoherent_contract_is_refused_at_entry(block):
    with pytest.raises(ContractError):
        SessionSettings.from_config({'sessions': dict({'enabled': True}, **block)})


# ------------------------------------------------------------------------- the ceiling
def test_the_ceiling_covers_the_ladder_the_reserve_and_the_session_together():
    s = Session('a', 18, 18, 27, region=0)
    alloc = round_allocation([s], ceiling=CEILING, ladder_spent=LADDER,
                             run_remaining=RUN_CAP, uniform_share=0.10, has_window=True)
    assert alloc.portion == 700
    assert alloc.uniform == 70             # ten per cent of the session portion
    assert alloc.targeted == 630
    assert LADDER + alloc.authorised == CEILING


def test_two_open_sessions_do_not_authorise_two_ceilings():
    a, b = Session('a', 18, 18, 27, region=0), Session('b', 19, 19, 28, region=7)
    alloc = round_allocation([a, b], ceiling=CEILING, ladder_spent=LADDER,
                             run_remaining=RUN_CAP, uniform_share=0.10, has_window=True)
    assert sum(alloc.by_session.values()) == alloc.targeted == 630
    assert LADDER + alloc.uniform + sum(alloc.by_session.values()) == CEILING
    # the odd label goes to the lower region identifier, the same deterministic rule the
    # investigation draw applies where nothing else orders regions
    assert alloc.by_session['a'] == 315 and alloc.by_session['b'] == 315
    odd = round_allocation([a, b], ceiling=CEILING, ladder_spent=99, run_remaining=RUN_CAP,
                           uniform_share=0.10, has_window=True)
    assert odd.by_session['a'] - odd.by_session['b'] == odd.targeted % 2 == 1


def test_the_targeted_allowance_is_read_on_reveals_and_not_on_the_ladder_reservation():
    """The targeted allowance is `min(ceiling - spent this round, run remaining)`, both on
    reveals, read at the point the session draw is sampled.

    Sizing that draw on the ladder's reservation instead leaves the session nothing once
    the run remaining falls to the reservation, however little the ladder can actually
    spend: a drain round with 100 labels left and a ladder that reveals 24 of them would
    strand the other 76 beside an eligible pool.
    """
    s = Session('a', 18, 18, 27, region=0)
    # a drain round with 100 labels left: the ladder reserves all 100 and the uniform share
    # has no window, so it expires and takes nothing from the run cap
    reserved = round_allocation([s], ceiling=CEILING, ladder_spent=LADDER,
                                run_remaining=0, uniform_share=0.10, has_window=False)
    assert (reserved.uniform, reserved.uniform_expired) == (0, 70)
    assert reserved.targeted == 630, 'the ceiling side does not depend on the run cap'
    # and the draw is given what the run cap still holds once the ladder has revealed 24
    room = max(0, min(reserved.targeted, 100 - 24))
    assert split_targeted(room, [s]) == {'a': 76}


def test_the_reserve_draws_on_a_stream_of_its_own():
    """A generator seeded independently of the acquisition stream, so enabling
    the reserve does not move the subsequent draws along it."""
    for seed in (42, 45):
        for cid in range(4):
            for rd in (4, 18, 33):
                acquisition = np.random.default_rng(seed*1000 + cid + 7919*rd)
                mine = reserve_generator(seed, cid, rd)
                assert not np.array_equal(acquisition.integers(0, 2**31, size=8),
                                          mine.integers(0, 2**31, size=8)), (seed, cid, rd)


def test_the_run_cap_truncates_the_uniform_share_it_cannot_pay_for():
    """The uniform share is claimed at reservation time, so the run cap bounds it there.
    The targeted draw's run-cap side is read when it is sampled instead."""
    alloc = round_allocation([Session('a', 18, 18, 27, region=0)], ceiling=CEILING,
                             ladder_spent=LADDER, run_remaining=20, uniform_share=0.10,
                             has_window=True)
    assert alloc.portion == 700 and alloc.uniform == 20 and alloc.targeted == 630
    assert max(0, min(alloc.targeted, 20 - alloc.uniform)) == 0


def test_the_uniform_share_expires_unspent_in_a_drain_round():
    """No window means no population for a uniform draw. It is not redistributed to the
    targeted draw, because a declared uniform fraction that silently becomes targeted
    acquisition is not a uniform fraction."""
    alloc = round_allocation([Session('a', 18, 18, 27, region=0)], ceiling=CEILING,
                             ladder_spent=LADDER, run_remaining=RUN_CAP,
                             uniform_share=0.10, has_window=False)
    assert alloc.uniform == 0 and alloc.uniform_expired == 70
    assert alloc.targeted == 630           # unchanged by the expiry
    assert alloc.portion - alloc.targeted == 70


def test_no_open_session_authorises_nothing_beyond_the_ladder():
    alloc = round_allocation([], ceiling=CEILING, ladder_spent=LADDER,
                             run_remaining=RUN_CAP, uniform_share=0.10, has_window=True)
    assert alloc.targeted == 0 and alloc.by_session == {}


# --------------------------------------------------------- opening, extension and expiry
def test_expiry_is_the_grace_until_the_twelve_round_cap_overtakes_it():
    assert expiry_of(18, 18, METHOD) == (22, False)      # last alarm 18 plus four
    assert expiry_of(18, 23, METHOD) == (27, False)      # a later alarm extends it
    assert expiry_of(18, 26, METHOD) == (29, True)       # the cap, opening round + 11, binds first
    assert expiry_of(18, 40, METHOD) == (29, True)


def test_a_qualifying_alarm_extends_a_session_without_resetting_the_cap():
    sessions = {}
    update_sessions(sessions, cid=0, server_round=18, endpoint_round=ENDPOINT_ROUND,
                    st=METHOD, alarming=[0])
    sid = next(iter(sessions))
    assert sessions[sid].expiry_round == 22
    for rd in range(19, 30):
        update_sessions(sessions, cid=0, server_round=rd, endpoint_round=ENDPOINT_ROUND,
                        st=METHOD, alarming=[0])
    # eleven further qualifying alarms never push expiry past opening round + 11
    assert sessions[sid].expiry_round == 29
    assert len(sessions) == 1, 'a region with an open session must not open a second'


def test_a_capped_session_closes_capped_and_a_quiet_one_closes_expired():
    capped = {}
    for rd in range(18, 32):
        update_sessions(capped, cid=0, server_round=rd, endpoint_round=ENDPOINT_ROUND,
                        st=METHOD, alarming=[0] if rd <= 29 else [])
    first = capped[f'c0-r0-o18']
    assert (first.closed, first.closed_round) == (CAPPED, 30)

    quiet = {}
    update_sessions(quiet, cid=0, server_round=18, endpoint_round=ENDPOINT_ROUND,
                    st=METHOD, alarming=[0])
    for rd in range(19, 25):
        update_sessions(quiet, cid=0, server_round=rd, endpoint_round=ENDPOINT_ROUND,
                        st=METHOD, alarming=[])
    assert quiet['c0-r0-o18'].closed == EXPIRED


def test_a_capped_region_waits_four_complete_idle_rounds_and_a_fresh_alarm():
    """"After four rounds without acquisition" counts rounds that have completed. With the
    last draw at round 29, rounds 30 to 33 are the four idle ones and the region is
    eligible again at 34."""
    sessions, late = {}, 40
    for rd in range(18, 31):
        out = update_sessions(sessions, cid=0, server_round=rd, endpoint_round=late,
                              st=METHOD, alarming=[0] if rd <= 29 else [])
        for s in out.open_now:                 # the session acquires in every open round
            s.last_acquisition_round = rd
    capped = sessions['c0-r0-o18']
    assert capped.closed == CAPPED and capped.last_acquisition_round == 29
    # a fresh alarm inside the cool-down opens nothing: the cap bounds one investigation
    for rd in (31, 32, 33):
        out = update_sessions(sessions, cid=0, server_round=rd, endpoint_round=late,
                              st=METHOD, alarming=[0])
        assert not out.opened, f'round {rd} reopened after only {rd - 30} idle rounds'
    out = update_sessions(sessions, cid=0, server_round=34, endpoint_round=late,
                          st=METHOD, alarming=[0])
    assert len(out.opened) == 1 and out.opened[0].region == 0


def test_an_alarm_after_expiry_opens_a_new_session_rather_than_reviving_the_old_one():
    """Extending an expired session would carry its opening round forward, and with it the
    12-round cap it had already partly spent and the classes it had already taken."""
    sessions = {}
    for rd in range(18, 24):
        update_sessions(sessions, cid=0, server_round=rd, endpoint_round=ENDPOINT_ROUND,
                        st=METHOD, alarming=[0] if rd in (18, 23) else [])
    first = sessions['c0-r0-o18']
    assert (first.closed, first.closed_round, first.expiry_round) == (EXPIRED, 23, 22)
    fresh = sessions['c0-r0-o23']
    assert fresh.open and fresh.opened_round == 23 and fresh.expiry_round == 27
    assert fresh.confirmed == () and fresh.revealed == 0


def test_a_session_does_not_open_in_a_round_that_cannot_spend():
    """`may_open` is False while acquisition is closed. A session opened in the gap would
    start its 12-round cap against a round that can buy nothing, and under the deployed
    alarm rule the federation's broadcast carries the alarm into the round acquisition
    opens anyway."""
    sessions = {}
    out = update_sessions(sessions, cid=0, server_round=4, endpoint_round=ENDPOINT_ROUND,
                          st=METHOD, alarming=[0], may_open=False)
    assert not out.opened and not sessions
    out = update_sessions(sessions, cid=0, server_round=5, endpoint_round=ENDPOINT_ROUND,
                          st=METHOD, alarming=[0], may_open=True)
    assert len(out.opened) == 1 and out.opened[0].opened_round == 5


def test_expiry_is_settled_even_in_a_round_that_cannot_spend():
    sessions = {}
    update_sessions(sessions, cid=0, server_round=18, endpoint_round=ENDPOINT_ROUND,
                    st=METHOD, alarming=[0])
    update_sessions(sessions, cid=0, server_round=23, endpoint_round=ENDPOINT_ROUND,
                    st=METHOD, alarming=[], may_open=False)
    assert sessions['c0-r0-o18'].closed == EXPIRED


def test_no_session_opens_or_draws_past_the_acquisition_endpoint():
    sessions = {}
    out = update_sessions(sessions, cid=0, server_round=34, endpoint_round=ENDPOINT_ROUND,
                          st=METHOD, alarming=[0])
    assert not out.opened and not out.open_now
    live = {}
    update_sessions(live, cid=0, server_round=33, endpoint_round=ENDPOINT_ROUND,
                    st=METHOD, alarming=[0])
    out = update_sessions(live, cid=0, server_round=34, endpoint_round=ENDPOINT_ROUND,
                          st=METHOD, alarming=[0])
    assert out.closed == [('c0-r0-o33', ENDPOINT)] and not out.open_now


def test_each_alarming_region_opens_its_own_session():
    sessions = {}
    out = update_sessions(sessions, cid=3, server_round=9, endpoint_round=ENDPOINT_ROUND,
                          st=METHOD, alarming=[1, 7])
    assert sorted(s.region for s in out.opened) == [1, 7]
    assert sorted(s.session_id for s in out.open_now) == ['c3-r1-o9', 'c3-r7-o9']


# ------------------------------------------------------------------- the control's clock
def test_the_control_runs_nine_rounds_in_every_fifteen_from_the_first_monitoring_round():
    assert scheduled_rounds(4, ENDPOINT_ROUND, CONTROL) == [4, 19]
    sessions = {}
    open_rounds = []
    for rd in range(4, ENDPOINT_ROUND + 1):
        out = update_sessions(sessions, cid=0, server_round=rd, endpoint_round=ENDPOINT_ROUND,
                              st=CONTROL, alarming=[], first_round=4)
        if out.open_now:
            open_rounds.append(rd)
    assert open_rounds == list(range(4, 13)) + list(range(19, 28))
    assert all(s.selection == BALANCED and s.region is None for s in sessions.values())
    assert [c for _, c in sorted((s.closed_round, s.closed) for s in sessions.values())] == [
        SCHEDULED_END, SCHEDULED_END]


def test_no_alarm_opens_extends_or_closes_a_control_session():
    quiet, noisy = {}, {}
    for rd in range(4, ENDPOINT_ROUND + 1):
        update_sessions(quiet, cid=0, server_round=rd, endpoint_round=ENDPOINT_ROUND,
                        st=CONTROL, alarming=[], first_round=4)
        update_sessions(noisy, cid=0, server_round=rd, endpoint_round=ENDPOINT_ROUND,
                        st=CONTROL, alarming=[0, 1, 7], first_round=4)
    assert {k: v.as_dict() for k, v in quiet.items()} == {k: v.as_dict() for k, v in noisy.items()}


def test_the_control_schedule_authorises_more_than_the_run_cap_and_the_cap_still_binds():
    """The schedule authorises 15,000 over its eighteen open rounds against a cap of
    14,500. Because run remaining counts reveals, the cap truncates the last session only
    if realised spend reaches it."""
    sessions, authorised, open_rounds = {}, 0, 0
    for rd in range(4, 28):                  # the rounds the schedule's own table covers
        out = update_sessions(sessions, cid=0, server_round=rd, endpoint_round=ENDPOINT_ROUND,
                              st=CONTROL, alarming=[], first_round=4)
        authorised += LADDER
        if out.open_now:
            open_rounds += 1
            authorised += round_allocation(out.open_now, ceiling=CEILING, ladder_spent=LADDER,
                                           run_remaining=RUN_CAP, uniform_share=0.10,
                                           has_window=True).portion
    assert open_rounds == 18                 # nine rounds in each of two scheduled sessions
    assert authorised == 18*CEILING + 6*LADDER == 15000
    assert authorised > RUN_CAP


# ------------------------------------------------------- the control's balanced selection
def test_equal_allocation_with_the_remainder_rotated_by_the_round():
    caps = {r: 1000 for r in (0, 1, 2, 7)}
    a, left = balanced_allocation(630, [0, 1, 2, 7], server_round=0, capacity=caps)
    assert left == 0 and sorted(a.values()) == [157, 157, 158, 158]
    assert a[0] == a[1] == 158               # ascending identifier takes the remainder
    b, _ = balanced_allocation(630, [0, 1, 2, 7], server_round=1, capacity=caps)
    assert b[1] == b[2] == 158 and b[0] == 157, 'the rotation must move the remainder on'
    assert rotate([0, 1, 2, 7], 1) == [1, 2, 7, 0]


def test_the_first_division_covers_every_region_including_one_that_can_absorb_nothing():
    """The empty region takes its share of the first division and only then passes it on.

    Dropping it before dividing conserves the same total and selects differently: 630 over
    four regions at round 5, one of them empty, is 211, 210, 209 under the rule and
    210, 210, 210 without it.
    """
    caps = {-1: 0, 0: 10**6, 1: 10**6, 7: 10**6}
    a, left = balanced_allocation(630, [-1, 0, 1, 7], server_round=5, capacity=caps)
    assert left == 0 and sum(a.values()) == 630
    assert a == {-1: 0, 0: 211, 1: 210, 7: 209}, a
    # the rotation still moves the remainder, and the empty region never takes any
    b, _ = balanced_allocation(630, [-1, 0, 1, 7], server_round=6, capacity=caps)
    assert b[-1] == 0 and sum(b.values()) == 630 and b != a


def test_a_pass_that_places_nothing_narrows_the_regions_instead_of_stopping():
    """The remainder can land entirely on regions that can take none of it.

    One label over an empty region and a full one divides to nothing on the first pass,
    because the single remainder label goes to the empty region. Stopping there discards it
    beside ten eligible rows; narrowing to the regions that can still absorb and going round
    again places it.
    """
    a, left = balanced_allocation(1, [-1, 0], server_round=0, capacity={-1: 0, 0: 10})
    assert (a, left) == ({-1: 0, 0: 1}, 0)
    # and with three empty regions the one that can absorb still gets both labels
    a, left = balanced_allocation(2, [-1, 0, 1, 7], server_round=0,
                                  capacity={-1: 0, 0: 0, 1: 0, 7: 9})
    assert (a[7], left) == (2, 0)
    # a total no region can absorb is still recorded as unused rather than looping
    assert balanced_allocation(5, [0, 1], server_round=0,
                               capacity={0: 0, 1: 0}) == ({0: 0, 1: 0}, 5)


def test_a_region_short_of_its_allocation_passes_the_shortfall_to_the_others():
    caps = {0: 10, 1: 1000, 2: 1000, 7: 1000}
    a, left = balanced_allocation(400, [0, 1, 2, 7], server_round=0, capacity=caps)
    assert a[0] == 10 and left == 0 and sum(a.values()) == 400
    assert sorted(a[r] for r in (1, 2, 7)) == [130, 130, 130]


def test_what_no_region_can_absorb_is_recorded_as_unused_and_buys_nothing():
    a, left = balanced_allocation(400, [0, 1], server_round=0, capacity={0: 20, 1: 30})
    assert a == {0: 20, 1: 30} and left == 350


def test_an_empty_region_of_the_frozen_version_absorbs_nothing():
    """The Other region exists in `version.regions` under either head and holds no rows at
    all under the head without Other. The shortfall rule is what keeps its share from being lost."""
    a, left = balanced_allocation(100, [-1, 0, 1], server_round=0,
                                  capacity={-1: 0, 0: 500, 1: 500})
    assert a[-1] == 0 and a[0] + a[1] == 100 and left == 0


# ------------------------------------------------------------------ the rolling lookback
def windows(n=20, size=100, start=0):
    return {m: np.arange(start + (m - 1) * size, start + m * size, dtype=np.int64)
            for m in range(1, n + 1)}


def test_the_cutoff_boundary_keeps_the_window_at_current_round_minus_l():
    """`presentation_round >= current_round - L`. A row presented exactly at the boundary
    is in reach and one presented a round earlier is not."""
    w = windows()
    reach = eligible_windows(w, server_round=23, initial_training_rounds=3, lookback=10)
    presented = [p for p, _ in reach]
    assert presented[0] == 23 and presented[-1] == 13
    assert 13 == 23 - 10 and 12 not in presented


def test_the_cutoff_keeps_advancing_through_the_drain_rounds():
    """A session that outlives the last window loses its reach a round at a time."""
    w = windows()                                    # rounds 4 to 23
    for rd, oldest, count in ((24, 14, 10), (28, 18, 6), (33, 23, 1), (34, None, 0)):
        reach = eligible_windows(w, server_round=rd, initial_training_rounds=3, lookback=10)
        assert len(reach) == count, rd
        if count:
            assert reach[0][0] == 23 and reach[-1][0] == oldest


class Ledger:
    """The two methods the draw reads, without a file."""

    def __init__(self, taken=()):
        self.entries = {int(i): None for i in taken}

    def indices(self):
        return np.fromiter(self.entries, dtype=np.int64, count=len(self.entries))


def test_the_draw_takes_the_current_window_first_then_retained_windows_newest_first():
    """The contract's order, not a pooled one. Pooling the eligible windows lets old
    background rows compete with recent ones inside one draw, which is a different
    selector."""
    w = windows(size=100)
    pool = EligiblePool(eligible_windows(w, server_round=23, initial_training_rounds=3,
                                         lookback=10),
                        Ledger().indices(), lambda idx: np.zeros(len(idx), dtype=np.int64))
    idx, regions, by_round = pool.draw([0], 250, np.random.default_rng(0))
    assert len(idx) == 250
    assert by_round == {23: 100, 22: 100, 21: 50}, by_round
    assert set(regions.tolist()) == {0}


def test_a_row_is_never_drawn_twice_and_a_labelled_row_is_never_eligible():
    w = windows(n=3, size=50)
    taken = Ledger(range(0, 25))                      # half of the oldest window labelled
    pool = EligiblePool(eligible_windows(w, server_round=6, initial_training_rounds=3,
                                         lookback=10),
                        taken.indices(), lambda idx: np.zeros(len(idx), dtype=np.int64))
    assert pool.total() == 125
    first, _, _ = pool.draw([0], 60, np.random.default_rng(1))
    second, _, _ = pool.draw([0], 100, np.random.default_rng(2))
    assert len(first) == 60 and len(second) == 65
    assert not set(first.tolist()) & set(second.tolist())
    assert not set(first.tolist()) & set(range(25))


def test_only_the_targeted_regions_are_drawn_from():
    w = windows(n=2, size=100)
    route = lambda idx: (idx % 4).astype(np.int64)
    pool = EligiblePool(eligible_windows(w, server_round=5, initial_training_rounds=3,
                                         lookback=10), Ledger().indices(), route)
    assert pool.capacity([0, 1, 2, 3]) == {0: 50, 1: 50, 2: 50, 3: 50}
    idx, regions, _ = pool.draw([1, 3], 80, np.random.default_rng(3))
    assert len(idx) == 80 and set(regions.tolist()) == {1, 3}
    assert set((idx % 4).tolist()) == {1, 3}
    # the draw consumes, so what is left is what a later session in the same round sees
    assert pool.capacity([0, 1, 2, 3]) == {0: 50, 1: 11, 2: 50, 3: 9}


def test_rows_that_fall_out_of_reach_are_reported_as_stranded():
    w = windows(n=20, size=100)
    route = lambda idx: np.zeros(len(idx), dtype=np.int64)
    # at round 24 the window presented at round 13 leaves reach; nothing of it was labelled
    assert stranded_this_round(w, server_round=24, initial_training_rounds=3, lookback=10,
                               taken=Ledger().indices(), route=route, targets=[0]) == 100
    # what a draw already took is not stranded
    taken = Ledger(range(900, 1000))                   # the whole of that window
    assert stranded_this_round(w, server_round=24, initial_training_rounds=3, lookback=10,
                               taken=taken.indices(), route=route, targets=[0]) == 0
    # and rows outside the targeted regions were never in the session's reach
    assert stranded_this_round(w, server_round=24, initial_training_rounds=3, lookback=10,
                               taken=Ledger().indices(), route=route, targets=[7]) == 0


def test_the_uniform_share_is_drawn_from_the_complete_current_window():
    window = np.arange(1000, dtype=np.int64)
    chosen = reserve_draw(window, Ledger(range(0, 900)).indices(), 70,
                          np.random.default_rng(4))
    assert len(chosen) == 70 and set(chosen.tolist()) <= set(range(900, 1000))
    assert len(reserve_draw(np.empty(0, dtype=np.int64), Ledger().indices(), 70,
                            np.random.default_rng(5))) == 0


# ------------------------------------------------------- targets, confirmation, provenance
def test_a_confirmation_inside_a_session_joins_its_targets_and_expires_with_it():
    a = Session('a', 18, 18, 27, region=0)
    b = Session('b', 9, 9, 16, region=7)
    sessions = sessions_of(a, b)
    took = attribute_confirmation(sessions, cls=4, regions=[0])
    assert [s.session_id for s in took] == ['a'] and a.confirmed == (4,)
    assert b.confirmed == ()
    # the routing is read again each round, so a version change that moves the class to its
    # own region moves the session's target with it
    assert session_targets(a, lambda c: (0,)) == (0,)
    assert session_targets(a, lambda c: (4,)) == (0, 4)


def test_a_class_confirmed_with_no_session_over_its_regions_joins_none():
    a = Session('a', 18, 18, 27, region=0)
    assert attribute_confirmation(sessions_of(a), cls=4, regions=[7]) == []
    assert a.confirmed == ()


def test_a_closed_session_takes_no_further_confirmation():
    a = Session('a', 18, 18, 22, region=0, closed=EXPIRED, closed_round=23)
    assert attribute_confirmation(sessions_of(a), cls=4, regions=[0]) == []


def test_sessions_survive_a_round_trip_through_the_client_state_file():
    a = Session('a', 18, 20, 27, region=0, confirmed=(4,), revealed=630,
                last_acquisition_round=23)
    cstate = {}
    save_sessions(cstate, sessions_of(a))
    assert load_sessions(cstate)['a'] == a
    import json
    assert load_sessions(json.loads(json.dumps(cstate)))['a'] == a


class RoledLedger(Ledger):
    def __init__(self, rows):
        self.entries = {i: r for i, r in enumerate(rows)}
        self._rows = rows

    def labels(self):
        return np.array([r[0] for r in self._rows], dtype=np.int64)

    def uses(self):
        return np.array([r[1] for r in self._rows], dtype=object)

    def roles(self):
        return np.array([r[2] for r in self._rows], dtype=object)


def test_validation_evidence_is_counted_separately_by_source():
    """The reserve and the targeted draws are admitted jointly under the same thresholds,
    and every gate reading validation evidence reports its counts separated by source."""
    from lifecycle import validation_sources
    ledger = RoledLedger([(4, 'val', 'reserve'), (4, 'val', 'reserve'),
                          (4, 'val', 'regioncal'), (4, 'fit', 'reserve'),
                          (2, 'val', 'reserve')])
    rows = ledger.indices()[(ledger.labels() == 4) & (ledger.uses() == 'val')]
    assert validation_sources(ledger, rows) == {'reserve': 2, 'targeted': 1, 'total': 3}
    # and the result each source alone would have given, beside the joint one
    figures = validation_sources(ledger, rows, figure=lambda r: float(len(r)))
    assert (figures['reserve_figure'], figures['targeted_figure'], figures['figure']) == (2.0, 1.0, 3.0)
    assert validation_sources(ledger, np.empty(0, dtype=np.int64)) == {
        'reserve': 0, 'targeted': 0, 'total': 0}


def test_a_gate_two_record_keeps_both_sources_and_says_where_one_is_absent():
    """The gate 2 source record, from the one builder every decision uses: counts, the share each source
    alone would have given, and None where a source contributed no rows."""
    from lifecycle import CandidateReport, gate2_source_record

    report = CandidateReport(
        candidate=None, new_classes=[4], fpr_val=0.0, g1_n=0, gate1=True,
        flag_new={4: 0.5, 2: 0.0}, flag_new_audit={}, flag_new_learn={}, flag_queue={},
        gate2=True, n_val={}, g2_counts={}, retained=float('nan'), unresolved_n=0,
        gate3=True, gate3_untested=True,
        n_val_source={4: (10, 30), 2: (0, 12)},
        flag_new_reserve={4: 0.4, 2: float('nan')},
        flag_new_targeted={4: 0.8, 2: 0.1})
    record = gate2_source_record(report, [4, 2])
    assert record['4'] == {'reserve_n': 10, 'targeted_n': 30,
                           'reserve_figure': 0.4, 'targeted_figure': 0.8}
    assert record['2'] == {'reserve_n': 0, 'targeted_n': 12,
                           'reserve_figure': None, 'targeted_figure': 0.1}
    # a class the gate did not read at all is reported as empty, not omitted
    assert gate2_source_record(report, [7])['7'] == {
        'reserve_n': 0, 'targeted_n': 0, 'reserve_figure': None, 'targeted_figure': None}


def test_the_reserve_is_immutable_validation_and_is_not_audit():
    """Audit eligibility feeds gate 1 and the normal baselines through
    `eligible_audit_mask`; widening it would change detection behaviour as a side effect of
    validation acquisition. The whole share is validation, so none of it reaches classifier
    fitting, reference fitting or threshold calibration."""
    from lifecycle import ROLE_OF_PURPOSE, USE_MODE_OF_PURPOSE
    from annotation import eligible_audit_mask
    assert ROLE_OF_PURPOSE['reserve'] == 'reserve' != 'audit'
    assert USE_MODE_OF_PURPOSE['reserve'] == 'val'
    roles = np.array(['reserve', 'audit', 'regioncal'], dtype=object)
    uses = np.array(['cal', 'cal', 'cal'], dtype=object)
    mask = eligible_audit_mask(roles, uses, np.array([1, 1, 1]), [1])
    assert mask.tolist() == [False, True, True]


def test_the_session_draw_supplies_fitting_and_never_calibration_or_validation():
    from lifecycle import ROLE_OF_PURPOSE, USE_MODE_OF_PURPOSE, NO_REDISTRIBUTION
    assert ROLE_OF_PURPOSE['session'] == 'learning'
    assert USE_MODE_OF_PURPOSE['session'] == 'fit'
    # 'scarce' is adaptive allocation's scarce-class group, whose shortfall expires too
    assert set(NO_REDISTRIBUTION) == {'audit', 'reserve', 'session', 'scarce'}
