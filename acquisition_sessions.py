"""Acquisition sessions: the per-round label ceiling, the run cap, session opening and
expiry, the rolling lookback and the uniform exploration share.

Acquisition beyond the ordinary ladder happens inside a bounded session, and a session is
opened by an event, targets a set of regions, and expires.

    ceiling      one inclusive 800 labels per client per round, covering the ordinary
                 ladder, the uniform exploration share and every open session together
    run cap      14,500 labels per client, counted on reveals, which is the quantity
                 `LifecycleSettings.total_budget` drives
    opening      the client alarm rule for the method arm, a fixed schedule for the
                 region-balanced periodic control
    expiry       `e = min(last qualifying alarm + grace, opened + max_open - 1)`, and no draw
                 past the acquisition endpoint
    reach        the rolling lookback `presentation_round >= current_round - L`, L = 10,
                 drawing the current window first and retained windows newest first
    reserve      ten per cent of the session portion, drawn uniformly from the complete
                 current window before any targeted draw, immutable validation

The draw order is not a pooled one: the current window first, then retained windows
newest first, each exhausted before the next is reached.
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# The default operating point: values a configuration does not state.
CEILING = 800               # inclusive, per client per round
RUN_CAP = 14500             # per client, both arms. The cap of any condition that declares
                            # none; a condition may declare its own `run_cap`
                            # (observation_design.OPTIONAL), fixed for both arms
UNIFORM_SHARE = 0.10        # of the session portion, the whole validation reserve
LOOKBACK = 10               # the rolling lookback `L`, in rounds
GRACE_ROUNDS = 4            # rounds a session stays open after its last qualifying alarm
MAX_OPEN_ROUNDS = 12        # the cap on one investigation
COOLDOWN_ROUNDS = 4         # rounds without acquisition before a capped region may reopen
SCHEDULE_OPEN = 9           # the control's session length, in rounds
SCHEDULE_PERIOD = 15        # the control's period, in rounds

# How a session closed. `expired` is the ordinary end of a quiet investigation, `capped`
# the 12-round bound, `endpoint` the acquisition endpoint and `schedule` the control's
# fixed length.
EXPIRED, CAPPED, ENDPOINT, SCHEDULED_END = 'expired', 'capped', 'endpoint', 'schedule'

# The two selection rules a session may use. `targeted` samples within the session's own
# regions, `balanced` allocates equally across every region of the arm's frozen version.
TARGETED, BALANCED = 'targeted', 'balanced'

# The purposes the session engine writes to the ledger. Both are declared in
# `lifecycle.ROLE_OF_PURPOSE` and `lifecycle.USE_MODE_OF_PURPOSE` beside the ladder's.
RESERVE_PURPOSE = 'reserve'
SESSION_PURPOSE = 'session'


class ContractError(ValueError):
    """A configuration that does not state the contract it claims to run."""


@dataclass(frozen=True)
class SessionSettings:
    """The `annotation.sessions:` block. Absent, the session engine does not run."""

    enabled: bool = False
    trigger: str = 'alarm'              # 'alarm' opens on the client rule, 'schedule' on the clock
    ceiling: int = CEILING
    uniform_share: float = UNIFORM_SHARE
    lookback: int = LOOKBACK
    grace_rounds: int = GRACE_ROUNDS
    max_open_rounds: int = MAX_OPEN_ROUNDS
    cooldown_rounds: int = COOLDOWN_ROUNDS
    schedule_open_rounds: int = SCHEDULE_OPEN
    schedule_period_rounds: int = SCHEDULE_PERIOD
    # 'current' or 'adaptive' (adaptive_allocation.py). Adaptive divides the alarm
    # session's targeted draw into protected, discretionary and scarce-class parts.
    allocation: str = 'current'

    TRIGGERS = ('alarm', 'schedule')

    @classmethod
    def from_config(cls, acfg: Dict) -> "SessionSettings":
        block = dict((acfg or {}).get('sessions', {}) or {})
        unknown = sorted(set(block) - set(cls.__dataclass_fields__))
        if unknown:
            raise ContractError(
                f"annotation.sessions carries {unknown}, which the session engine does not "
                f"read. A misspelt key would leave the run on the default operating point "
                f"rather than the one the configuration asks for.")
        out = cls(
            enabled=bool(block.get('enabled', False)),
            trigger=str(block.get('trigger', 'alarm')),
            ceiling=int(block.get('ceiling', CEILING)),
            uniform_share=float(block.get('uniform_share', UNIFORM_SHARE)),
            lookback=int(block.get('lookback', LOOKBACK)),
            grace_rounds=int(block.get('grace_rounds', GRACE_ROUNDS)),
            max_open_rounds=int(block.get('max_open_rounds', MAX_OPEN_ROUNDS)),
            cooldown_rounds=int(block.get('cooldown_rounds', COOLDOWN_ROUNDS)),
            schedule_open_rounds=int(block.get('schedule_open_rounds', SCHEDULE_OPEN)),
            schedule_period_rounds=int(block.get('schedule_period_rounds', SCHEDULE_PERIOD)),
            allocation=str(block.get('allocation', 'current')),
        )
        out.validate()
        return out

    def validate(self) -> None:
        if self.trigger not in self.TRIGGERS:
            raise ContractError(f'annotation.sessions.trigger must be one of {self.TRIGGERS}')
        if self.allocation not in ('current', 'adaptive'):
            raise ContractError("annotation.sessions.allocation must be 'current' or 'adaptive'")
        if self.allocation == 'adaptive' and self.trigger != 'alarm':
            raise ContractError('adaptive allocation applies to the alarm-triggered session only')
        if self.ceiling <= 0:
            raise ContractError('annotation.sessions.ceiling must be positive')
        if not 0.0 <= self.uniform_share < 1.0:
            raise ContractError('annotation.sessions.uniform_share must lie in [0, 1)')
        if self.lookback < 0:
            raise ContractError('annotation.sessions.lookback must be nonnegative')
        if self.grace_rounds < 0 or self.max_open_rounds < 1 or self.cooldown_rounds < 0:
            raise ContractError('annotation.sessions expiry parameters must be nonnegative')
        if not 1 <= self.schedule_open_rounds <= self.schedule_period_rounds:
            raise ContractError(
                'annotation.sessions.schedule_open_rounds must fit inside schedule_period_rounds')

    @property
    def selection(self) -> str:
        """A scheduled arm allocates across every region; an alarm arm targets its own."""
        return BALANCED if self.trigger == 'schedule' else TARGETED


@dataclass
class Session:
    """One bounded investigation at one client.

    `region` is the region whose alarm opened it, and None for a scheduled session, which
    has no opening region and allocates across all of them. `confirmed` records the
    classes confirmed while it was open, whose observed routing regions join its targets
    so that the post-confirmation learning supply is drawn inside the session and expires
    with it.
    """

    session_id: str
    opened_round: int
    last_alarm_round: int
    expiry_round: int
    trigger: str = 'alarm'               # 'alarm' or 'scheduled'
    selection: str = TARGETED
    region: Optional[int] = None
    confirmed: Tuple[int, ...] = ()
    revealed: int = 0                    # labels this session has revealed, a diagnostic
    last_acquisition_round: int = -1
    closed: str = ''
    closed_round: int = -1

    @property
    def open(self) -> bool:
        return not self.closed

    def as_dict(self) -> Dict[str, object]:
        return {'session_id': self.session_id, 'opened_round': int(self.opened_round),
                'last_alarm_round': int(self.last_alarm_round),
                'expiry_round': int(self.expiry_round), 'trigger': str(self.trigger),
                'selection': str(self.selection),
                'region': None if self.region is None else int(self.region),
                'confirmed': [int(c) for c in self.confirmed], 'revealed': int(self.revealed),
                'last_acquisition_round': int(self.last_acquisition_round),
                'closed': str(self.closed), 'closed_round': int(self.closed_round)}

    @staticmethod
    def from_dict(d: Dict) -> "Session":
        return Session(session_id=str(d['session_id']), opened_round=int(d['opened_round']),
                       last_alarm_round=int(d['last_alarm_round']),
                       expiry_round=int(d['expiry_round']), trigger=str(d.get('trigger', 'alarm')),
                       selection=str(d.get('selection', TARGETED)),
                       region=None if d.get('region') is None else int(d['region']),
                       confirmed=tuple(int(c) for c in d.get('confirmed', ())),
                       revealed=int(d.get('revealed', 0)),
                       last_acquisition_round=int(d.get('last_acquisition_round', -1)),
                       closed=str(d.get('closed', '')), closed_round=int(d.get('closed_round', -1)))


def load_sessions(cstate: Dict) -> Dict[str, Session]:
    return {str(k): Session.from_dict(v) for k, v in (cstate.get('sessions') or {}).items()}


def save_sessions(cstate: Dict, sessions: Dict[str, Session]) -> None:
    cstate['sessions'] = {k: s.as_dict() for k, s in sessions.items()}


def session_id(cid: int, region: Optional[int], server_round: int) -> str:
    where = 'sched' if region is None else f'r{int(region)}'
    return f'c{int(cid)}-{where}-o{int(server_round)}'


def scheduled_rounds(first_round: int, endpoint_round: int, st: SessionSettings) -> List[int]:
    """The opening rounds of the control's fixed schedule.

    `schedule_open_rounds` in every `schedule_period_rounds`, starting at the first
    monitoring round. The schedule does not depend on the arrival rounds.
    """
    out, r = [], int(first_round)
    while r <= int(endpoint_round):
        out.append(r)
        r += int(st.schedule_period_rounds)
    return out


def expiry_of(opened: int, last_alarm: int, st: SessionSettings) -> Tuple[int, bool]:
    """A session's expiry round, and whether the 12-round cap rather than the grace set it."""
    grace = int(last_alarm) + int(st.grace_rounds)
    cap = int(opened) + int(st.max_open_rounds) - 1
    return (cap, True) if cap <= grace else (grace, False)


@dataclass
class SessionRound:
    """What one round did to this client's sessions."""

    opened: List[Session] = field(default_factory=list)
    extended: List[Session] = field(default_factory=list)
    closed: List[Tuple[str, str]] = field(default_factory=list)   # session id, closure
    open_now: List[Session] = field(default_factory=list)


def update_sessions(sessions: Dict[str, Session], *, cid: int, server_round: int,
                    endpoint_round: int, st: SessionSettings,
                    alarming: Iterable[int] = (), first_round: int = 1,
                    may_open: bool = True) -> SessionRound:
    """Open, extend and close this client's sessions for one round, before any draw.

    A qualifying alarm on the region of an open session extends it and never resets the
    12-round cap. A session that reaches that cap closes `capped`, and its region becomes
    eligible again after `cooldown_rounds` without acquisition and a fresh qualifying
    alarm; the cap bounds one investigation rather than retiring the region. A session
    that expires for want of alarms reopens on the next qualifying alarm, because the
    cool-down is the capped case's and reading it onto an ordinary expiry would hold a
    region closed for four rounds after every quiet investigation.

    The control's sessions are opened and closed by `scheduled_rounds` alone. No alarm
    opens, extends or closes one.

    `may_open` is False in a round where acquisition is not open, so no session begins in a
    round it could not spend in. A session opened in such a round would start its 12-round
    cap against a round that can buy nothing. Under the alarm rule
    nothing is lost by waiting: a local crossing also raises the federation's rule, whose
    broadcast reaches the client in the following round, which is the round acquisition
    opens. Closure and expiry are settled whether or not acquisition is open, so a session
    cannot outlive its expiry by being ignored.
    """
    out = SessionRound()
    alarming = sorted({int(r) for r in alarming})
    # Closure is settled before this round's alarms are read. A session whose expiry has
    # passed is closed and a qualifying alarm now opens a new one on the region; extending
    # the expired session instead would carry its opening round forward, and with it the
    # 12-round cap it had already partly spent and the classes it had already taken.
    for s in sessions.values():
        if not s.open:
            continue
        if server_round > int(endpoint_round):
            s.closed, s.closed_round = ENDPOINT, int(server_round)
            out.closed.append((s.session_id, ENDPOINT))
            continue
        if server_round > int(s.expiry_round):
            _, by_cap = expiry_of(s.opened_round, s.last_alarm_round, st)
            closure = (SCHEDULED_END if s.trigger == 'scheduled'
                       else (CAPPED if by_cap else EXPIRED))
            s.closed, s.closed_round = closure, int(server_round)
            out.closed.append((s.session_id, closure))
            continue
        if s.trigger == 'alarm' and int(s.region) in alarming:
            s.last_alarm_round = int(server_round)
            s.expiry_round, _ = expiry_of(s.opened_round, s.last_alarm_round, st)
            out.extended.append(s)

    if may_open and server_round <= int(endpoint_round):
        if st.trigger == 'schedule':
            if int(server_round) in scheduled_rounds(first_round, endpoint_round, st):
                sid = session_id(cid, None, server_round)
                expiry = min(int(server_round) + int(st.schedule_open_rounds) - 1,
                             int(endpoint_round))
                s = Session(sid, int(server_round), int(server_round), expiry,
                            trigger='scheduled', selection=BALANCED, region=None)
                sessions[sid] = s
                out.opened.append(s)
        else:
            held = {int(s.region) for s in sessions.values() if s.open and s.region is not None}
            for r in alarming:
                if r in held or not _region_eligible(sessions, r, server_round, st):
                    continue
                sid = session_id(cid, r, server_round)
                expiry, _ = expiry_of(server_round, server_round, st)
                s = Session(sid, int(server_round), int(server_round),
                            min(expiry, int(endpoint_round)), trigger='alarm',
                            selection=TARGETED, region=int(r))
                sessions[sid] = s
                out.opened.append(s)

    out.open_now = [s for s in sessions.values() if s.open]
    out.open_now.sort(key=lambda s: (s.opened_round, -1 if s.region is None else int(s.region)))
    return out


def _region_eligible(sessions: Dict[str, Session], region: int, server_round: int,
                     st: SessionSettings) -> bool:
    """Whether a fresh alarm may open a session on this region.

    A region whose last session closed `capped` waits `cooldown_rounds` without
    acquisition. Any other closure leaves it immediately eligible.
    """
    prior = [s for s in sessions.values()
             if not s.open and s.region is not None and int(s.region) == int(region)]
    if not prior:
        return True
    last = max(prior, key=lambda s: s.closed_round)
    if last.closed != CAPPED:
        return True
    # Four rounds without acquisition, counted from the last round the session revealed a
    # label, not from its closure. A session that stopped acquiring before it closed has
    # already served part of the cool-down. The rounds that count are the ones that have
    # completed: with the last draw at round 15, rounds 16 to 19 are the four idle rounds
    # and the region is eligible again at 20, so the test is strict.
    quiet_since = (int(last.last_acquisition_round) if last.last_acquisition_round >= 0
                   else int(last.closed_round))
    return int(server_round) - quiet_since > int(st.cooldown_rounds)


# --------------------------------------------------------------------------- the ceiling
@dataclass
class RoundAllocation:
    """What the ceiling authorises this round, after the ordinary ladder has spent.

    `uniform` is the validation reserve, drawn from the complete current window. In a
    drain round there is no window, so it has no population and `uniform_expired` records
    it. It is never redistributed to the targeted draw, because a declared uniform
    fraction that silently becomes targeted acquisition is not a uniform fraction.
    """

    portion: int = 0
    uniform: int = 0
    uniform_expired: int = 0
    targeted: int = 0
    by_session: Dict[str, int] = field(default_factory=dict)

    @property
    def authorised(self) -> int:
        return int(self.uniform) + int(self.targeted)


def split_targeted(total: int, open_sessions: Sequence[Session]) -> Dict[str, int]:
    """Share one round's targeted allowance among the sessions open at a client.

    Sessions open at the same client share the round's remainder, so two open sessions do
    not authorise two ceilings. The odd labels go to the scheduled session first and then
    by ascending region identifier, the fixed, deterministic rule the investigation draw
    applies where nothing else orders regions.
    """
    keys = [s.session_id for s in open_sessions]
    if not keys or int(total) <= 0:
        return {k: 0 for k in keys}
    order = [s.session_id for s in sorted(
        open_sessions, key=lambda s: (-1 if s.region is None else int(s.region), s.opened_round))]
    base, rem = divmod(int(total), len(keys))
    out = {k: base for k in keys}
    for k in order[:rem]:
        out[k] += 1
    return out


def round_allocation(open_sessions: Sequence[Session], *, ceiling: int, ladder_spent: int,
                     run_remaining: int, uniform_share: float,
                     has_window: bool) -> RoundAllocation:
    """The round's session portion, split into the uniform reserve and the targeted draws.

    This is the round's **reservation**, taken before anything is sampled.

    `ladder_spent` is the ladder's reservation, not its realised spend, and the ceiling side
    of the session portion is `ceiling - that reservation`. The ladder's candidate draw is
    sampled after the session, so the ladder can still reveal after the session has drawn;
    reading its realised spend here would let the round exceed the ceiling by whatever the
    backlog bought afterwards.

    The uniform exploration share is sampled second, before the ladder's targeted draws, so
    its size is settled here and is bounded by `run_remaining`, the run cap less the
    ladder's reservation. A share the window cannot supply, or that the run cap truncates,
    expires; it never passes to the targeted draw.

    `targeted` is the ceiling side of the session's own draw. The run-cap side is read live
    when that draw is sampled, because run remaining is counted on reveals: the caller
    takes `min(targeted, run cap - len(ledger.entries))` at that moment and shares it out
    with `split_targeted`.
    """
    # The ceiling side of the reservation. `run_remaining` bounds the uniform share, which
    # is sampled before the ladder's targeted draws and so has to be claimed now; it does
    # not bound the targeted draw, which is sampled after them and reads the run cap live.
    portion = max(0, int(ceiling) - int(ladder_spent))
    reservation = int(portion*float(uniform_share))
    drawable = min(reservation, max(0, int(run_remaining)))
    out = RoundAllocation(portion=portion,
                          uniform=drawable if has_window else 0,
                          uniform_expired=0 if has_window else reservation,
                          targeted=portion - reservation)
    if not open_sessions:
        out.targeted = 0
        return out
    out.by_session = split_targeted(out.targeted, open_sessions)
    return out


def rotate(values: Sequence[int], by: int) -> List[int]:
    values = list(values)
    if not values:
        return []
    by = int(by) % len(values)
    return values[by:] + values[:by]


def balanced_allocation(total: int, regions: Sequence[int], server_round: int,
                        capacity: Dict[int, int]) -> Tuple[Dict[int, int], int]:
    """The control's region-balanced allocation, and what no region could absorb.

    Equal allocation to each region of this arm's own frozen model version. The allocation
    is `floor(total / regions)`, remainder labels go to regions in ascending identifier
    rotated by the round number so the same region does not always take them, and a region
    whose eligible pool is smaller than its allocation passes the shortfall to the
    remaining regions by the same rotation until no region can absorb more. Whatever
    remains is recorded as unused and buys nothing.

    The first division is over **every** region, including one that can absorb nothing, and
    only then does the shortfall redistribute: 630 over four regions at round 5 with one
    empty gives 211, 210, 209.
    """
    regions = sorted(int(r) for r in regions)
    alloc = {r: 0 for r in regions}
    left = max(0, int(total))
    if not regions:
        return alloc, left
    order = rotate(regions, int(server_round))
    absorbing = list(order)
    while left > 0 and absorbing:
        base, rem = divmod(left, len(absorbing))
        given = 0
        for i, r in enumerate(absorbing):
            want = base + (1 if i < rem else 0)
            room = int(capacity.get(r, 0)) - alloc[r]
            take = max(0, min(want, room))
            alloc[r] += take
            given += take
        left -= given
        # Narrow to the regions that can still absorb, and only then decide whether the
        # pass made no progress, so that a remainder landing on a region that can take none
        # of it passes to a region that can.
        remaining = [r for r in absorbing if int(capacity.get(r, 0)) - alloc[r] > 0]
        if not remaining or (given == 0 and remaining == absorbing):
            break
        absorbing = remaining
    return alloc, left


# ------------------------------------------------------------------------------ the pool
def eligible_windows(windows: Dict[int, np.ndarray], *, server_round: int,
                     initial_training_rounds: int, lookback: int) -> List[Tuple[int, np.ndarray]]:
    """The windows a session may reach this round, current first then newest first.

    The clock is `presentation_round >= current_round - L` on the server round, so the
    cutoff keeps advancing through the drain rounds and a session that outlives the last
    window loses its remaining reach a round at a time. A window presented exactly at
    `current_round - L` is in reach and one presented a round earlier is not.
    """
    out = []
    for m, w in windows.items():
        presented = int(m) + int(initial_training_rounds)
        if presented > int(server_round) or presented < int(server_round) - int(lookback):
            continue
        out.append((presented, np.asarray(w, dtype=np.int64)))
    return sorted(out, key=lambda t: -t[0])


class EligiblePool:
    """The unlabelled rows of the eligible windows, routed once under the version in service.

    Windows are held in the contract's order and consumed in it: the current window is
    exhausted before a retained one is reached, and a retained window before an older one.
    Routing is computed here rather than assumed, so a retained window's region membership
    is the one the frozen version gives it now.
    """

    def __init__(self, windows: Sequence[Tuple[int, np.ndarray]], taken: np.ndarray,
                 route: Callable[[np.ndarray], np.ndarray]):
        taken = np.asarray(taken, dtype=np.int64)
        self.windows: List[Tuple[int, np.ndarray, np.ndarray]] = []
        for presented, w in windows:
            pool = np.setdiff1d(np.asarray(w, dtype=np.int64), taken)
            regions = route(pool) if len(pool) else np.empty(0, dtype=np.int64)
            self.windows.append((int(presented), pool, np.asarray(regions, dtype=np.int64)))
        # what was in reach before this round's draws consumed any of it
        self.opening_total = int(sum(len(pool) for _, pool, _ in self.windows))

    def capacity(self, regions: Optional[Iterable[int]] = None) -> Dict[int, int]:
        """Eligible rows per region, over every window in reach."""
        out: Dict[int, int] = {int(r): 0 for r in (regions or ())}
        for _, pool, reg in self.windows:
            if not len(pool):
                continue
            values, counts = np.unique(reg, return_counts=True)
            for v, c in zip(values.tolist(), counts.tolist()):
                if regions is None or int(v) in out:
                    out[int(v)] = out.get(int(v), 0) + int(c)
        return out

    def total(self) -> int:
        return int(sum(len(pool) for _, pool, _ in self.windows))

    def draw(self, regions: Sequence[int], k: int,
             rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
        """Take up to `k` rows within `regions`, newest window first.

        Returns the chosen rows, the region each came from, and how many came from each
        presentation round, which shows where the cutoff binds.
        """
        left, chosen, from_region, by_round = int(k), [], [], {}
        wanted = [int(r) for r in regions]
        for i, (presented, pool, reg) in enumerate(self.windows):
            if left <= 0:
                break
            if not len(pool):
                continue
            keep = np.isin(reg, wanted) if wanted else np.ones(len(pool), dtype=bool)
            candidates, candidate_regions = pool[keep], reg[keep]
            if not len(candidates):
                continue
            take = min(left, len(candidates))
            pick = rng.choice(len(candidates), size=take, replace=False)
            picked = candidates[pick]
            chosen.append(picked)
            from_region.append(candidate_regions[pick])
            by_round[int(presented)] = by_round.get(int(presented), 0) + int(take)
            left -= take
            remove = np.isin(pool, picked)
            self.windows[i] = (presented, pool[~remove], reg[~remove])
        if not chosen:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), {}
        return (np.concatenate(chosen), np.concatenate(from_region), by_round)

    def draw_uniform(self, regions: Sequence[int], k: int,
                     rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
        """Take up to `k` rows within `regions`, uniformly over every window in reach.

        `draw` takes the current window first, exhausting it before a retained one. This
        draw, used by the adaptive allocator's exploratory share, is uniform over the whole
        lookback, so a retained window is sampled at its share of the pool. Rows taken leave
        the pool, as with `draw`.
        """
        wanted = [int(r) for r in regions]
        rows, from_region, presented_in = [], [], []
        for presented, pool, reg in self.windows:
            if not len(pool):
                continue
            keep = np.isin(reg, wanted) if wanted else np.ones(len(pool), dtype=bool)
            rows.append(pool[keep])
            from_region.append(reg[keep])
            presented_in.append(np.full(int(keep.sum()), int(presented), dtype=np.int64))
        total = int(sum(len(r) for r in rows))
        if int(k) <= 0 or not total:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), {}
        rows, from_region, presented_in = (np.concatenate(rows), np.concatenate(from_region),
                                           np.concatenate(presented_in))
        pick = rng.choice(total, size=min(int(k), total), replace=False)
        self.discard(rows[pick])
        values, counts = np.unique(presented_in[pick], return_counts=True)
        return rows[pick], from_region[pick], {int(v): int(c) for v, c in zip(values.tolist(), counts.tolist())}

    def discard(self, rows: np.ndarray) -> None:
        """Remove rows another draw of the round took, so the pool holds only rows no draw
        of the round has taken."""
        rows = np.asarray(rows, dtype=np.int64)
        if not len(rows):
            return
        for i, (presented, pool, reg) in enumerate(self.windows):
            remove = np.isin(pool, rows)
            if remove.any():
                self.windows[i] = (presented, pool[~remove], reg[~remove])


def stranded_this_round(windows: Dict[int, np.ndarray], *, server_round: int,
                        initial_training_rounds: int, lookback: int, taken: np.ndarray,
                        route: Callable[[np.ndarray], np.ndarray],
                        targets: Sequence[int]) -> int:
    """Rows of the targeted regions that have just fallen out of reach, unlabelled.

    The rolling lookback strands rows rather than delaying them, which is the cost it
    pays for giving both arms identical access in the same round. One window leaves reach
    each round, the one presented at `current_round - L - 1`, and what it still holds of
    the targeted regions is never reachable again through the session draw. Reported per
    round, so the rows the cutoff excluded are recorded.
    """
    presented = int(server_round) - int(lookback) - 1
    m = presented - int(initial_training_rounds)
    w = windows.get(m)
    if w is None or not len(w) or not len(targets):
        return 0
    pool = np.setdiff1d(np.asarray(w, dtype=np.int64), np.asarray(taken, dtype=np.int64))
    if not len(pool):
        return 0
    return int(np.isin(route(pool), [int(r) for r in targets]).sum())


def reserve_generator(random_seed: int, cid: int, server_round: int) -> np.random.Generator:
    """The reserve's own random stream.

    Seeded independently of the acquisition stream, so that enabling the reserve does not
    move the subsequent draws along it and an ablation that turns the reserve off
    reproduces the unreserved trajectory. The reserve still removes the rows it reveals
    from the pool, which changes what the later draws can select and not how they select.
    """
    return np.random.default_rng(int(random_seed)*104729 + int(cid) + 31337*int(server_round))


def reserve_draw(window_idx: np.ndarray, taken: np.ndarray, k: int,
                 rng: np.random.Generator) -> np.ndarray:
    """The uniform exploration share: uniform over the complete current window.

    It is sampled before any targeted draw of the round, as the whole-window audit is. Rows
    already in the ledger are excluded, so a row cannot be selected twice within a round.
    """
    if int(k) <= 0 or window_idx is None or not len(window_idx):
        return np.empty(0, dtype=np.int64)
    pool = np.setdiff1d(np.asarray(window_idx, dtype=np.int64), np.asarray(taken, dtype=np.int64))
    if not len(pool):
        return np.empty(0, dtype=np.int64)
    return rng.choice(pool, size=min(int(k), len(pool)), replace=False)


# --------------------------------------------------------------------- targets and gates
def session_targets(session: Session, routing: Callable[[int], Sequence[int]]) -> Tuple[int, ...]:
    """The regions a session's targeted draw samples.

    The region whose alarm opened it, plus the observed routing regions of every class
    confirmed while it was open. The routing is read again each round, so a version change
    that moves a confirmed class to its own region moves the session's target with it, and
    the post-confirmation learning supply stays inside the session that found the class.
    """
    out: List[int] = [] if session.region is None else [int(session.region)]
    for cls in session.confirmed:
        for r in routing(int(cls)):
            if int(r) not in out:
                out.append(int(r))
    return tuple(out)


def attribute_confirmation(sessions: Dict[str, Session], cls: int,
                           regions: Sequence[int]) -> List[Session]:
    """Record a confirmation against the open sessions that were acquiring its evidence.

    A session takes the class when the class's observed routing regions meet its current
    targets. A class confirmed with no open session over any of its regions was not
    discovered inside one, and no session inherits it.
    """
    wanted = {int(r) for r in regions}
    out = []
    for s in sessions.values():
        if not s.open or int(cls) in s.confirmed:
            continue
        if s.selection == BALANCED or (s.region is not None and int(s.region) in wanted):
            s.confirmed = tuple(sorted(set(s.confirmed) | {int(cls)}))
            out.append(s)
    return out
