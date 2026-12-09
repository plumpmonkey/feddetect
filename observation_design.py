"""The declared condition a corpus is built to, and what follows from it.

One declaration names the subset percentage, the ownership family, the client count, the
class count, the history rule, the arrival schedule and the horizon. The builder and the
supply preflight both compute from this module and from nothing else: the shares matrix of
an ownership family, the division of a class among clients, the history draw, the
per-window demand of both streams and the supply check. Neither carries a second copy.

This file is part of the procedure identity through PROCEDURE_CODE_FILES: a change here
changes what a corpus is, so it moves the digest a calibration record binds to.

Class indices are the design's own: dataset classes 0..7 at eight classes and subtypes
0..33 at thirty-four. `REPRODUCTION` is the production design in the
declared form; a corpus built to it must reproduce the seed-42 arrays byte for byte,
and `tests/test_observation_design.py` holds the builder to that.
"""
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

SCHEMA = 2
FAMILIES = ('STRATIFIED', 'HALF_BENIGN', 'LEAVE_ONE_OUT', 'ONE_CLASS')
PRESENTATIONS = ('per_holder', 'federation_total')
HISTORY_SOURCES = ('tape', 'draw')
# Names a calibration record cannot carry, because it uses them to say a field is absent.
RESERVED_NAMES = ('none', 'undeclared')

REQUIRED = ('schema', 'name', 'subset_percent', 'num_classes', 'clients', 'ownership',
            'initial_classes', 'history', 'window_size', 'observation_intervals', 'arrivals',
            'initial_training_rounds', 'label_release_lag', 'final_round', 'budget_per_client',
            'post_discovery_budget_per_client', 'post_discovery_drain_rounds')
# Fields a declaration may carry and need not. `run_cap` is the per-client label cap of the
# session and periodic arms, fixed for both. A declaration without it runs at
# `acquisition_sessions.RUN_CAP`, 14,500. A 26-window condition declaring 18,850,
# 14,500 x 26/20, keeps the cap at the 20-window condition's 4.03 per cent of presented
# traffic. It is written to the manifest only when declared, so a declaration without it
# produces a manifest without it.
OPTIONAL = ('run_cap', 'session_ceiling', 'adaptive_allocation', 'replay')
# `session_ceiling` is the inclusive per-client, per-round label ceiling of a session, 800
# (acquisition_sessions.CEILING) when undeclared. `adaptive_allocation` selects the
# adaptive allocator for the session draw and `replay` the replay of scarce classes in
# training, both false when undeclared.
# The historical export's initial set, in dataset classes, and the tape's own client count.
TAPE_INITIAL_CLASSES = (0, 1, 7)
TAPE_CLIENTS = 10
# The fractions the reproduction corpus exhibits: history is
# 35 per cent of each initial-class holding, split 60/20/20 into fit, cal and val. A
# draw-mode condition declares its own; these are the defaults the preflight reports against.
DEFAULT_HISTORY_FRACTION = 0.35
DEFAULT_HISTORY_ROLES = (0.6, 0.2, 0.2)

# The production design, declared. Twenty windows of 18,000 rows, Mirai at
# 1,026 rows per client per window from the fifth and Spoofing at 198 from the fourteenth,
# stratified ownership over ten clients, history from the export tape.
REPRODUCTION = {
    'schema': SCHEMA,
    'name': 'stratified10-mirai-spoofing',
    'subset_percent': 20,
    'num_classes': 8,
    'clients': 10,
    'ownership': {'family': 'STRATIFIED'},
    'initial_classes': [0, 1, 7],
    'history': {'source': 'tape'},
    'window_size': 18000,
    'observation_intervals': 20,
    'arrivals': [
        {'class': 2, 'onset': 5, 'per_client_per_window': 1026, 'presentation': 'per_holder'},
        {'class': 4, 'onset': 14, 'per_client_per_window': 198, 'presentation': 'per_holder'},
    ],
    'initial_training_rounds': 3,
    'label_release_lag': 1,
    'final_round': 51,
    'budget_per_client': 100,
    'post_discovery_budget_per_client': 36000,
    'post_discovery_drain_rounds': 10,
}


class DesignError(ValueError):
    """The declaration is not one this module can build or check."""


# ------------------------------------------------------------------ the declaration
def load(path):
    return validate(json.loads(Path(path).read_text()))


def validate(design):
    """A normalised copy of `design`, or DesignError naming the first defect."""
    if isinstance(design, dict) and design.get('schema') == 3:
        from paired_benign import validate as validate_paired
        return validate_paired(design)
    if not isinstance(design, dict):
        raise DesignError('a design is a JSON object')
    missing = [k for k in REQUIRED if k not in design]
    if missing:
        raise DesignError(f'design is missing {missing}')
    unknown = sorted(set(design) - set(REQUIRED) - set(OPTIONAL))
    if unknown:
        raise DesignError(f'design carries fields this schema does not define: {unknown}')
    d = json.loads(json.dumps(design))          # plain types, tuples become lists
    if d['schema'] != SCHEMA:
        raise DesignError(f'design schema {d["schema"]!r} is not {SCHEMA}')
    if not isinstance(d['name'], str) or not d['name']:
        raise DesignError('design needs a name')
    # The name travels into a calibration record, which is one whitespace-delimited line,
    # so a name with a space in it is read back cut in half. Refused where the declaration
    # is written rather than when a record is set.
    if any(ch.isspace() for ch in d['name']) or '=' in d['name']:
        raise DesignError(
            f'design name {d["name"]!r} contains whitespace or an equals sign; it is '
            f'recorded as one key=value token in a calibration record, so use a hyphenated '
            f'name')
    # `none` is how a calibration record writes an absent field and `undeclared` is how the
    # recipe marks a run that named no condition, so a design of either name produces a
    # record whose condition cannot be told from a missing one.
    if d['name'] in RESERVED_NAMES:
        raise DesignError(
            f'design name {d["name"]!r} is reserved: a calibration record uses it to say a '
            f'field is absent, so a condition of that name could not be read back')
    for k in ('subset_percent', 'num_classes', 'clients', 'window_size', 'observation_intervals',
              'initial_training_rounds', 'final_round', 'budget_per_client',
              'post_discovery_budget_per_client', 'post_discovery_drain_rounds'):
        if not isinstance(d[k], int) or isinstance(d[k], bool) or d[k] < 0:
            raise DesignError(f'{k} must be a non-negative integer, not {d[k]!r}')
    if not isinstance(d['label_release_lag'], int) or d['label_release_lag'] < 0:
        raise DesignError('label_release_lag must be a non-negative integer')
    if 'run_cap' in d and (not isinstance(d['run_cap'], int) or isinstance(d['run_cap'], bool)
                           or d['run_cap'] < 1):
        raise DesignError(f'run_cap must be a positive integer, not {d["run_cap"]!r}')
    for flag in ('adaptive_allocation', 'replay'):
        if flag in d and not isinstance(d[flag], bool):
            raise DesignError(f'{flag} must be true or false, not {d[flag]!r}')
    if 'session_ceiling' in d:
        c = d['session_ceiling']
        if not isinstance(c, int) or isinstance(c, bool) or c < d['budget_per_client']:
            raise DesignError(f'session_ceiling must be an integer no smaller than '
                              f'budget_per_client ({d["budget_per_client"]}), not {c!r}: the '
                              f'ceiling is inclusive of the ordinary per-round labels')
    if not 10 <= d['subset_percent'] <= 100:
        raise DesignError('subset_percent lies between the historical 10 and 100')
    if d['num_classes'] not in (8, 34):
        raise DesignError('num_classes is 8 or 34')
    if d['clients'] < 1:
        raise DesignError('clients is at least 1')
    if d['window_size'] < 1 or d['observation_intervals'] < 1:
        raise DesignError('window_size and observation_intervals are positive')
    if d['final_round'] < d['initial_training_rounds'] + d['observation_intervals']:
        raise DesignError('final_round precedes the end of observation')
    n = d['num_classes']
    initial = d['initial_classes']
    if (not isinstance(initial, list) or not initial or len(set(initial)) != len(initial)
            or any(not isinstance(c, int) or not 0 <= c < n for c in initial)):
        raise DesignError(f'initial_classes must be distinct classes in [0, {n})')
    _validate_ownership(d)
    _validate_history(d)
    _validate_arrivals(d)
    return d


def _validate_ownership(d):
    own = d['ownership']
    if not isinstance(own, dict) or own.get('family') not in FAMILIES:
        raise DesignError(f'ownership.family is one of {FAMILIES}')
    n, K = d['num_classes'], d['clients']
    family = own['family']
    keys = set(own) - {'family'}
    if family == 'STRATIFIED':
        if keys:
            raise DesignError('STRATIFIED takes no parameters')
    elif family == 'HALF_BENIGN':
        if keys != {'skewed', 'heavy'}:
            raise DesignError('HALF_BENIGN declares skewed and heavy')
        if K % 2:
            raise DesignError('HALF_BENIGN needs an even client count')
        heavy = own['heavy']
        if not isinstance(heavy, (int, float)) or not 0.5 < heavy < 1:
            raise DesignError('heavy lies strictly between 0.5 and 1')
        if Fraction(str(heavy)).denominator > 1000:
            raise DesignError('heavy is declared to at most three decimal places')
        skewed = own['skewed']
        if (not isinstance(skewed, dict) or not skewed
                or any(g not in ('even', 'odd') for g in skewed.values())):
            raise DesignError("skewed maps class -> 'even' | 'odd', the group that takes the heavy share")
        for c in skewed:
            _class_key(c, n)
    elif family == 'LEAVE_ONE_OUT':
        if keys != {'absent'}:
            raise DesignError('LEAVE_ONE_OUT declares absent')
        absent = own['absent']
        if not isinstance(absent, dict) or not absent:
            raise DesignError('absent maps client -> class')
        for k, c in absent.items():
            if not str(k).isdigit() or not 0 <= int(k) < K:
                raise DesignError(f'absent names client {k!r} outside [0, {K})')
            _class_key(c, n)
        for c in set(absent.values()):
            if sum(1 for v in absent.values() if v == c) >= K:
                raise DesignError(f'class {c} would be absent from every client')
    elif family == 'ONE_CLASS':
        if keys != {'holder'}:
            raise DesignError('ONE_CLASS declares holder')
        holder = own['holder']
        if not isinstance(holder, dict) or not holder:
            raise DesignError('holder maps class -> client')
        for c, k in holder.items():
            _class_key(c, n)
            if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < K:
                raise DesignError(f'holder of class {c} is client {k!r} outside [0, {K})')
    # A family may remove or concentrate an initial class. That is legal here; whether the
    # background still fills the windows is the supply preflight's finding, not a rule.


def _class_key(c, n):
    try:
        value = int(c)
    except (TypeError, ValueError):
        raise DesignError(f'{c!r} is not a class') from None
    if not 0 <= value < n:
        raise DesignError(f'class {value} is outside [0, {n})')
    return value


def _family_classes(own):
    family = own['family']
    if family == 'HALF_BENIGN':
        return [int(c) for c in own['skewed']]
    if family == 'LEAVE_ONE_OUT':
        return [int(c) for c in own['absent'].values()]
    if family == 'ONE_CLASS':
        return [int(c) for c in own['holder']]
    return []


def _validate_history(d):
    h = d['history']
    if not isinstance(h, dict) or h.get('source') not in HISTORY_SOURCES:
        raise DesignError(f'history.source is one of {HISTORY_SOURCES}')
    if h['source'] == 'tape':
        if set(h) != {'source'}:
            raise DesignError('tape history takes no parameters')
        if not tape_history_eligible(d):
            raise DesignError(
                'tape history needs ten STRATIFIED clients and the tape\'s own initial set: '
                f'{list(TAPE_INITIAL_CLASSES)} at eight classes, their subtypes at thirty-four')
    else:
        if set(h) != {'source', 'fraction', 'roles'}:
            raise DesignError('draw history declares fraction and roles')
        f = h['fraction']
        if not isinstance(f, (int, float)) or not 0 < f < 1:
            raise DesignError('history.fraction lies strictly between 0 and 1')
        roles = h['roles']
        if (not isinstance(roles, list) or len(roles) != 3 or any(r <= 0 for r in roles)
                or abs(sum(roles) - 1) > 1e-9):
            # Each role must be positive. A client with no calibration rows gets no
            # detector version 0 (`client.py`), and every monitoring report it writes then
            # carries the default `win_cov_rate` of 1.0 without measuring anything.
            raise DesignError('history.roles is [fit, cal, val], each positive, summing to one')


def _validate_arrivals(d):
    n, K = d['num_classes'], d['clients']
    seen = set()
    for a in d['arrivals']:
        if not isinstance(a, dict):
            raise DesignError('each arrival is an object')
        for k in ('class', 'onset', 'presentation'):
            if k not in a:
                raise DesignError(f'arrival is missing {k}')
        c = a['class']
        if not isinstance(c, int) or not 0 <= c < n:
            raise DesignError(f'arrival class {c!r} is outside [0, {n})')
        if c in d['initial_classes']:
            raise DesignError(f'class {c} is initial and cannot arrive')
        if c in seen:
            raise DesignError(f'class {c} arrives twice')
        seen.add(c)
        if not isinstance(a['onset'], int) or not 1 <= a['onset'] <= d['observation_intervals']:
            raise DesignError(f'arrival onset {a["onset"]!r} is outside [1, {d["observation_intervals"]}]')
        if a['presentation'] not in PRESENTATIONS:
            raise DesignError(f'presentation is one of {PRESENTATIONS}')
        count_key = 'per_client_per_window' if a['presentation'] == 'per_holder' else 'federation_per_window'
        other = 'federation_per_window' if count_key == 'per_client_per_window' else 'per_client_per_window'
        if count_key not in a or other in a:
            raise DesignError(f'a {a["presentation"]} arrival declares {count_key} and not {other}')
        if not isinstance(a[count_key], int) or a[count_key] < 1:
            raise DesignError(f'{count_key} is a positive integer')
        extra = set(a) - {'class', 'onset', 'presentation', count_key, 'source'}
        if extra:
            raise DesignError(f'arrival carries unknown fields {sorted(extra)}')
        src = a.get('source')
        if src is not None:
            if (not isinstance(src, dict) or set(src) != {'client', 'windows', 'rows_per_window'}
                    or not isinstance(src['client'], int) or not 0 <= src['client'] < K
                    or not isinstance(src['windows'], int) or src['windows'] < 1
                    or not isinstance(src['rows_per_window'], int) or src['rows_per_window'] < 1):
                raise DesignError('source declares client, windows and rows_per_window')
            if a['onset'] + src['windows'] - 1 > d['observation_intervals']:
                raise DesignError('the concentrated windows run past the end of observation')


# ------------------------------------------------------------------ derived facts
def reproduces_export_ownership(d):
    """Old rows keep their export client and the additions are folded by the export's
    stratified ten-fold."""
    return d['ownership']['family'] == 'STRATIFIED' and d['clients'] == TAPE_CLIENTS


def tape_initial_set(num_classes):
    """The tape's initial classes in the design's class space."""
    if num_classes == 8:
        return set(TAPE_INITIAL_CLASSES)
    from includes.mapping import class_mapping_8
    return {c for c in range(34) if class_mapping_8[c] in TAPE_INITIAL_CLASSES}


def tape_history_eligible(d):
    """The export tape's roles could apply unchanged: same ownership of the old rows, and
    an initial set that is exactly the tape's, so no role row is of an arriving class and
    no initial class lacks its history. Eligibility, not selection."""
    return reproduces_export_ownership(d) and set(d['initial_classes']) == tape_initial_set(d['num_classes'])


def uses_tape_history(d):
    """Selection: the declaration says `tape`. `validate` refuses `tape` where it is not
    eligible, so a validated design that says `draw` draws, whatever its ownership."""
    return d['history']['source'] == 'tape'


def coarse_lookup():
    """Dataset class of each subtype."""
    from includes.mapping import class_mapping_8
    return np.array([class_mapping_8[c] for c in range(34)], dtype=np.int64)


def design_classes(subtypes, num_classes):
    """Labels in the design's class space from 34-class subtype codes."""
    subtypes = np.asarray(subtypes)
    return subtypes.astype(np.int64) if num_classes == 34 else coarse_lookup()[subtypes]


def legacy_arrivals(d):
    """The (class, onset, rows per client per window) triples the runners read.

    Exact for per_holder arrivals without a source. For the others there is no single
    per-client count, so the triple carries the count the majority of holders present
    after any concentrated windows, and the manifest's `arrival_presentation` carries the
    truth per client and window; a consumer that needs the latter reads it.
    """
    out = []
    for a in d['arrivals']:
        if a['presentation'] == 'per_holder':
            per = a['per_client_per_window']
        else:
            per = int(math.ceil(a['federation_per_window'] / d['clients']))
        out.append((int(a['class']), int(a['onset']), int(per)))
    return tuple(out)


def flat_fields(d):
    """The manifest's flat design fields, generated from the declaration and never typed twice.
    An optional field enters only when declared."""
    extra = {k: d[k] for k in ('sampling', 'ordinary_draws') if k in d}
    return {**extra, **{k: d[k] for k in OPTIONAL if k in d}, 'schema': d['schema'], 'subset_percent': d['subset_percent'], 'num_classes': d['num_classes'],
            'clients': d['clients'], 'ownership': json.loads(json.dumps(d['ownership'])),
            'history': json.loads(json.dumps(d['history'])),
            'initial_classes': list(d['initial_classes']), 'window_size': d['window_size'],
            'observation_intervals': d['observation_intervals'],
            'initial_training_rounds': d['initial_training_rounds'],
            'label_release_lag': d['label_release_lag'], 'final_round': d['final_round'],
            'arrivals': [list(a) for a in legacy_arrivals(d)],
            'budget_per_client': d['budget_per_client'],
            'post_discovery_budget_per_client': d['post_discovery_budget_per_client'],
            'post_discovery_drain_rounds': d['post_discovery_drain_rounds']}


def check_manifest_agrees(manifest):
    """The flat fields of a manifest are the ones its `design` block generates."""
    if 'design' not in manifest:
        raise DesignError('manifest carries no design block')
    d = validate(manifest['design'])
    want = flat_fields(d)
    for k, v in want.items():
        if k == 'clients':
            have = len(manifest['clients'])
        else:
            have = manifest.get(k)
        if json.loads(json.dumps(have)) != json.loads(json.dumps(v)):
            raise DesignError(f'manifest field {k} is {have!r}; its design block generates {v!r}')
    # An optional field is in the manifest exactly when the declaration declares it. The loop
    # above compares only what the declaration generates, so without this a flat `run_cap`
    # its design never declared would pass, and the run would read it instead of the
    # default the declaration promises.
    for k in OPTIONAL:
        if (k in manifest) != (k in d):
            raise DesignError(
                f'manifest field {k} is {manifest.get(k, "absent")!r}; its design block '
                f'{"declares " + repr(d[k]) if k in d else "declares none, so the default applies"}')
    return d


# ------------------------------------------------------------------ apportionment
def allocate(total, weights):
    """Integer apportionment of `total` over `weights` with a fixed class-ID tie break.

    The reproduction corpus depends on this exact rounding.
    """
    denominator = sum(weights.values())
    if total == 0:
        return {c: 0 for c in weights}
    if denominator == 0:
        raise DesignError('nothing to apportion over: every weight is zero')
    counts = {c: total * n // denominator for c, n in weights.items()}
    order = sorted(weights, key=lambda c: (-(total * weights[c] % denominator), c))
    for c in order[:total - sum(counts.values())]:
        counts[c] += 1
    assert sum(counts.values()) == total
    return counts


def shares_matrix(d):
    """Integer weights `w[c, k]`: class c's rows are divided among clients in proportion.

    Every family is a way of writing this matrix. Weights are integers so that the
    division below is exact under `allocate`; a HALF_BENIGN `heavy` of 0.9 becomes 900
    against 100, each spread over its group.
    """
    n, K = d['num_classes'], d['clients']
    own = d['ownership']
    w = np.ones((n, K), dtype=np.int64)
    family = own['family']
    if family == 'STRATIFIED':
        return w
    if family == 'HALF_BENIGN':
        heavy = Fraction(str(own['heavy'])).limit_denominator(1000)
        num, den = heavy.numerator, heavy.denominator
        even = [k for k in range(K) if k % 2 == 0]
        odd = [k for k in range(K) if k % 2 == 1]
        for c, group in own['skewed'].items():
            c = int(c)
            heavy_side, light_side = (even, odd) if group == 'even' else (odd, even)
            # per-client weights: heavy share over the heavy group, the rest over the other
            w[c, :] = 0
            w[c, heavy_side] = num * len(light_side)
            w[c, light_side] = (den - num) * len(heavy_side)
        return w
    if family == 'LEAVE_ONE_OUT':
        for k, c in own['absent'].items():
            w[int(c), int(k)] = 0
        return w
    if family == 'ONE_CLASS':
        for c, k in own['holder'].items():
            w[int(c), :] = 0
            w[int(c), int(k)] = 1
        return w
    raise DesignError(f'unknown family {family}')


def divide_class(count, weights):
    """How many of `count` rows each client takes, from one row of the matrix."""
    return allocate(int(count), {k: int(v) for k, v in enumerate(weights)})


def assign_owners(classes, matrix, seed, order=None):
    """Owner of every row, by one seeded permutation per class in class order.

    `classes` are the rows' design classes; `order`, if given, is the canonical row order
    the permutation is applied to (ascending source id), so the result is a function of
    the selection and the seed alone.
    """
    classes = np.asarray(classes)
    rng = np.random.default_rng(seed)
    owner = np.full(len(classes), -1, dtype=np.int16)
    n, K = matrix.shape
    for c in range(n):
        rows = np.flatnonzero(classes == c)
        if order is not None:
            rows = rows[np.argsort(order[rows], kind='stable')]
        perm = rows[rng.permutation(len(rows))]
        sizes = divide_class(len(rows), matrix[c])
        start = 0
        for k in range(K):
            owner[perm[start:start + sizes[k]]] = k
            start += sizes[k]
        assert start == len(rows)
    return owner


# ------------------------------------------------------------------ history
def history_seed(seed, cid):
    """The draw-mode history permutation of one client. Kept apart from draw_seeds() so the
    reproduction manifest's recorded draws do not include it, and distinct across seeds and
    clients: 1000 clients per seed, as the window seeds are spaced."""
    return 3_000_000 + 1000 * seed + cid


def history_counts(d, holdings_by_class):
    """Draw mode: per initial class, the (fit, cal, val) counts from that class's holding."""
    h = d['history']
    if h['source'] != 'draw':
        raise DesignError('history counts are derived only for draw-mode history')
    fractions = [Fraction(str(r)).limit_denominator(1000) for r in h['roles']]
    common = math.lcm(*[f.denominator for f in fractions])
    role_weights = {i: int(f * common) for i, f in enumerate(fractions)}
    out = {}
    for c in d['initial_classes']:
        n = int(math.floor(h['fraction'] * int(holdings_by_class.get(c, 0))))
        parts = allocate(n, role_weights)
        out[c] = (parts[0], parts[1], parts[2])
    return out


def draw_history(d, y, seed):
    """Draw-mode roles for one client: local indices for fit, cal and val, disjoint, within
    the client's initial-class rows, at the declared fraction and split.

    Raises if the realised split leaves a role with no row. A positive declaration can
    still round to nothing (a fraction of 0.0001 rounds all three to zero on any holding
    below ten thousand rows), and a client with no calibration rows never gets a
    detector version, so its monitoring reports full coverage without measuring any. What
    is wrong there is the realised history, which only the holdings can show, so it is
    refused here rather than in `validate`.
    """
    y = np.asarray(y)
    counts = history_counts(d, {c: int(np.count_nonzero(y == c)) for c in d['initial_classes']})
    totals = [sum(counts[c][i] for c in d['initial_classes']) for i in range(3)]
    if min(totals) < 1:
        raise DesignError(
            f"history {d['history']} realises {dict(zip(('fit', 'cal', 'val'), totals))} on a "
            f"client holding "
            f"{ {int(c): int(np.count_nonzero(y == c)) for c in d['initial_classes']} }; "
            f"a role with no row leaves the client without a detector version")
    rng = np.random.default_rng(seed)
    fit, cal, val = [], [], []
    for c in d['initial_classes']:
        rows = np.flatnonzero(y == c)
        perm = rows[rng.permutation(len(rows))]
        nf, nc, nv = counts[c]
        fit.append(perm[:nf]); cal.append(perm[nf:nf + nc]); val.append(perm[nf + nc:nf + nc + nv])
    return (np.sort(np.concatenate(fit)).astype(np.int64), np.sort(np.concatenate(cal)).astype(np.int64),
            np.sort(np.concatenate(val)).astype(np.int64))


# ------------------------------------------------------------------ streams
def arrival_counts(d, holdings):
    """Rows of each arriving class every client presents in every window: `{class: array
    (intervals, clients)}`, zero before onset, from the declared presentation and the
    realised holdings (`holdings[c, k]`)."""
    K, M = d['clients'], d['observation_intervals']
    out = {}
    for a in d['arrivals']:
        c = int(a['class'])
        counts = np.zeros((M, K), dtype=np.int64)
        holders = {k: int(holdings[c, k]) for k in range(K) if holdings[c, k] > 0}
        if a['presentation'] == 'per_holder':
            steady = {k: a['per_client_per_window'] for k in holders}
        else:
            steady = allocate(a['federation_per_window'], holders) if holders else {}
        src = a.get('source')
        for m in range(a['onset'], M + 1):
            if src and m < a['onset'] + src['windows']:
                counts[m - 1, src['client']] = src['rows_per_window']
            else:
                for k, v in steady.items():
                    counts[m - 1, k] = v
        out[c] = counts
    return out


def window_plan(d, weights, arrivals_for_client, known_only):
    """The per-window demand of one client's stream, in the order the window builder
    consumes it: the initial classes in declared order, then the arriving classes in
    declared order, only those presenting rows this window.

    `weights` are the client's background weights (its initial-class composition of the
    old rows it owns), `arrivals_for_client` is `{class: array (intervals,)}`.
    """
    size, M = d['window_size'], d['observation_intervals']
    plan = []
    for m in range(1, M + 1):
        arriving = {}
        if not known_only:
            for a in d['arrivals']:
                c = int(a['class'])
                n = int(arrivals_for_client[c][m - 1])
                if n > 0:
                    arriving[c] = n
        background = size - sum(arriving.values())
        if background < 0:
            raise DesignError(f'window {m}: arrivals ({sum(arriving.values())}) exceed the window ({size})')
        demand = allocate(background, {c: int(weights[c]) for c in d['initial_classes']})
        demand.update(arriving)
        plan.append(demand)
    return plan


def build_windows(y, reserved, plan, seed, num_classes):
    """Draw the windows of one stream from the rows outside `reserved`, to `plan`.

    The random-number consumption is the production builder's: one
    permutation per class in class order, then one permutation of each assembled window,
    so a reproduction declaration yields the seed-42 windows exactly.
    """
    y = np.asarray(y)
    size = sum(plan[0].values())
    rng = np.random.default_rng(seed)
    available = np.ones(len(y), dtype=bool)
    available[reserved] = False
    pools = {c: rng.permutation(np.flatnonzero(available & (y == c))) for c in range(num_classes)}
    cursors = {c: 0 for c in range(num_classes)}
    windows = []
    for m, demand in enumerate(plan, 1):
        if sum(demand.values()) != size:
            raise DesignError(f'window {m} demands {sum(demand.values())} rows, not {size}')
        parts = []
        for c, n in demand.items():
            part = pools[c][cursors[c]:cursors[c] + n]
            if len(part) != n:
                raise DesignError(f'class {c}: source shortfall at interval {m}: '
                                  f'{len(part)} of {n} rows remain')
            parts.append(part)
            cursors[c] += n
        windows.append(rng.permutation(np.concatenate(parts)))
    windows = np.asarray(windows, dtype=np.int64)
    assert windows.shape == (len(plan), size) and len(np.unique(windows)) == windows.size
    assert not np.intersect1d(windows, reserved).size
    for m, (w, demand) in enumerate(zip(windows, plan), 1):
        got = np.bincount(y[w], minlength=num_classes)
        for c, n in demand.items():
            assert got[c] == n, f'window {m}: class {c} has {got[c]} rows, plan says {n}'
    return windows


def plan_demand(plan, num_classes):
    """Rows of each class a plan draws over the whole stream."""
    out = np.zeros(num_classes, dtype=np.int64)
    for demand in plan:
        for c, n in demand.items():
            out[c] += n
    return out


# ------------------------------------------------------------------ the supply check
def supply_check(d, holdings, old_weights, history, arrivals):
    """Per client and class, can every stream be drawn? Nothing is built.

    `holdings[c, k]` realised rows per class and client; `old_weights[k]` the client's
    background weights `{class: rows}`; `history[k]` `{class: rows}` the roles take;
    `arrivals` from `arrival_counts`. Returns the report the preflight writes.
    """
    n, K = d['num_classes'], d['clients']
    clients, feasible = [], True
    for k in range(K):
        entry = {'cid': k, 'holdings': holdings[:, k].tolist(),
                 'history': [int(history[k].get(c, 0)) for c in range(n)], 'streams': {}, 'shortfalls': []}
        per_client_arrivals = {c: arr[:, k] for c, arr in arrivals.items()}
        for stream, known_only in (('arrivals', False), ('known_only', True)):
            try:
                plan = window_plan(d, old_weights[k], per_client_arrivals, known_only)
            except DesignError as exc:
                entry['streams'][stream] = {'error': str(exc)}
                entry['shortfalls'].append({'stream': stream, 'error': str(exc)})
                feasible = False
                continue
            demand = plan_demand(plan, n)
            slack = holdings[:, k] - entry['history'] - demand
            entry['streams'][stream] = {'demand': demand.tolist(), 'slack': slack.tolist()}
            for c in np.flatnonzero(slack < 0):
                entry['shortfalls'].append({'stream': stream, 'class': int(c), 'demand': int(demand[c]),
                                            'available': int(holdings[c, k] - entry['history'][c])})
                feasible = False
        entry['benign_share_of_window'] = (
            float(entry['streams']['known_only']['demand'][0]) / (d['window_size'] * d['observation_intervals'])
            if 'demand' in entry['streams'].get('known_only', {}) else None)
        clients.append(entry)
    # A declared arrival of a class no client holds presents nothing. `arrival_counts` has
    # no holder to give rows to, so every window is zero, so the per-client checks above are
    # satisfied by demanding nothing, and the corpus builds with the class never arriving.
    # At eight classes this cannot happen, because every dataset class has rows; at
    # thirty-four one mistyped subtype produces it. The declaration is the defect, so it is
    # infeasible here.
    unheld = sorted(int(a['class']) for a in d['arrivals'] if not holdings[int(a['class'])].sum())
    if unheld:
        feasible = False
    # the aggregate bound: a floor on initial-class holdings
    hist_fraction = (d['history']['fraction'] if d['history']['source'] == 'draw'
                     else DEFAULT_HISTORY_FRACTION)
    floor = int(math.ceil(d['window_size'] * d['observation_intervals'] / (1 - hist_fraction)))
    return {'design': d['name'], 'feasible': feasible, 'clients': clients,
            'initial_class_holdings_floor': floor, 'horizon': d['observation_intervals'],
            'unheld_arrivals': unheld,
            'arrival_presentation': {str(c): arr.tolist() for c, arr in arrivals.items()}}


def largest_feasible_prefix(d, holdings, old_weights, history, arrivals):
    """The longest prefix of the declared horizon every client can present, at the
    declared window size. It searches downwards from the declared horizon only, so it is
    not a maximum: a longer horizon is a different declaration with its own certificate,
    and a prefix may end before a later arrival's onset."""
    for m in range(d['observation_intervals'], 0, -1):
        trial = dict(d, observation_intervals=m)
        trial['arrivals'] = [a for a in d['arrivals'] if a['onset'] <= m]
        # the per-window presentation is already computed; a shorter horizon keeps its prefix
        trial_arrivals = {c: arr[:m] for c, arr in arrivals.items()}
        if supply_check(trial, holdings, old_weights, history, trial_arrivals)['feasible']:
            return m
    return 0


# An alias of largest_feasible_prefix.
max_feasible_intervals = largest_feasible_prefix
