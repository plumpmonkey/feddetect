"""
Set the alarm thresholds from the known-only runs.

`alarm_k` comes from the pooled statistic alone: the largest pooled z of any region,
either statistic, in any monitoring round of the given runs, plus 0.5. `alarm_k_local` is
the largest single-client z of the same runs, plus the same margin. Both are set by one
procedure on one set of runs, because the alarm rule is their disjunction and a local
half calibrated separately would not be part of a calibrated rule. Both exceed every
score these runs recorded; that is a floor and not an estimate of the rate the rule
produces, which only the held-out control runs establish.

**One calibration is one record.** The thresholds are written as a single
`calibration ...` line naming its inputs, configuration, recipe and status, and read back
as that one line. Two independent reads of a pooled and a local value could pair a new
pooled threshold with a stale local one. `status` is one of:

    validated    every input check passed; the only kind an arrival or control run may use
    development  pooled-only, with --allow-missing-local; no evaluation may use it
    inspection   --skip-checks; never written, printed only

**The calibration is bound to the experiment that consumes it.** The record carries the
calibration scope: the resolved configuration of the runs less the keys an arrival
scenario is permitted to differ in (`SCOPE_EXCLUDED`: the seed, the arrivals and mixture
of the stream at scenario and client level, the injection schedule that evaluates them,
the two thresholds themselves, the data path and the output directory). Everything else,
the partition, client count, horizon, data fraction, sharing arm, window, stream
fraction, false-positive rate, budget, initial classes, region minimum and the rest, is
part of the population and the procedure the thresholds were set on, and a run that
differs in any of it is another experiment. Base identity alone does not establish
this: it covers the code and the data, not the scenario. The reader refuses a record
missing a required field or carrying a threshold that is not a finite number.

The input checks run before any threshold is computed, and a calibration that fails one
writes nothing and exits non-zero. Base identity alone does not identify a scenario or
its overrides, and the presence of a file does not establish a complete run, so the
checks read the resolved configuration and the recorded rounds:

    declarations   calibration mode requires --base, --seeds and --reserved-seeds;
                   --partition, --rounds and --clients are optional checks against what
                   the runs carry. The reserved seeds are written into the record, because the held-out
                   controls are what turn the calibrated floor into a false-alarm rate,
                   and a rule that is not recorded cannot be enforced against them
    completeness   every run carries timing.txt, machine.txt, config.yaml and history.pkl;
                   machine.txt carries host, seed, base, code, code_at_end and overrides;
                   and annotation/reports_round_<r>.json exists for every server round of
                   the horizon with one report from every declared client, each at that
                   round's monitoring round
    horizon        num_rounds equals initial_training_rounds plus monitoring_rounds, equals
                   the declared horizon, and the rounds recorded in the pooled series and
                   in the single-client series are exactly the monitoring rounds of that
                   horizon: neither truncated nor carrying a score from beyond it
    identity       every run's base equals --base, its code equals its code_at_end, and all
                   runs share one code identity and one override string, which the base
                   alone does not establish
    configuration  every run agrees with every other on the whole calibration scope, and
                   with the declarations on partition, client count and horizon
    eligibility    no arrivals and no mixture change, resolved for every client through
                   StreamSettings.for_client, the same semantics the simulation uses
    seeds          exactly the declared seeds, none repeated, none from --reserved-seeds,
                   each run's config seed equal to the seed recorded in machine.txt, and
                   the calibration and reserved sets provably disjoint
    branches       every run records both statistics with at least one finite value in
                   the horizon; a series that is absent is distinguished from one whose
                   values are all undefined, and neither is concealed by the other runs

    python set_alarm_k.py <runs> --write --base <id> --seeds 42,43,44 \
        --partition STRATIFIED --rounds 23 --clients 10 --reserved-seeds 48,49,50
    python set_alarm_k.py --read alarm_k.txt --base <id>

**Procedure version 2, the conformal recipe.** Runs under the regional tests (their
configuration carries `annotation.evidence`) are calibrated by `conformal` instead of
`max+0.5`. Each run's stream score is the smallest region-window score (`ann_score_min`, log10 p)
over its monitoring rounds, and the record's `alarm_tau` is the floor(alpha (k + 1))-th smallest of
the k runs' stream scores, `--alpha` being required. A new exchangeable known-only run then raises
any alarm (a score strictly below `alarm_tau`) with probability at most rank / (k + 1). The record
carries alpha, the rank, k and every stream score, and the reader recomputes the threshold from
them. Everything else is checked as above, except that reports are required through the
monitoring horizon only, because nothing after it enters a stream score and a producer stops
there.
"""
import argparse
import contextlib
import datetime as _dt
import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

RECIPE = 'max+0.5'
MARGIN = 0.5
# Procedure version 2.
RECIPE_CONFORMAL = 'conformal'
SCORE_SERIES = ('ann_score_min',)
REQUIRED_CONFORMAL = ('status', 'recipe', 'alarm_tau', 'alpha', 'rank', 'k', 'stream_scores',
                      'base', 'partition', 'clients', 'rounds', 'seeds', 'reserved', 'scope')
# The fields of each recipe a consumer takes as its thresholds.
THRESHOLD_FIELDS = {RECIPE: ('alarm_k', 'alarm_k_local'), RECIPE_CONFORMAL: ('alarm_tau',)}


def is_regional(cfg):
    """Whether a run's configuration is procedure version 2's, the regional tests."""
    return isinstance(cfg, dict) and 'evidence' in ((cfg.get('annotation') or {}))
BASE_REQUIRED_FILES = ('timing.txt', 'machine.txt', 'config.yaml', 'history.pkl')
# An observation run's recipe derives the record's fields from what the run recorded for
# itself rather than from what a caller declares, and it stores the identity components the
# run wrote, so both files are required of it. A lifecycle run writes neither and is
# calibrated by the lifecycle recipe.
OBSERVATION_REQUIRED_FILES = ('started.json', 'procedure.json')
REQUIRED_FILES = BASE_REQUIRED_FILES + OBSERVATION_REQUIRED_FILES
REQUIRED_MACHINE = ('host', 'seed', 'base', 'code', 'code_at_end', 'overrides')
REQUIRED_RECORD = ('status', 'recipe', 'alarm_k', 'alarm_k_local', 'base', 'partition',
                   'clients', 'rounds', 'seeds', 'reserved', 'scope')

# What an observation record carries on top: which condition the corpus was built to, how
# many classes it declares, and whether the producing runs intervened. All three are
# derived from the runs, never declared.
#
# They are required of an observation record rather than of every record, because a
# lifecycle record's base is that pipeline's identity and not a digest of observation
# components. An observation
# record is one whose scope carries `observation_procedure_identity`, which
# `observation_protocol.configuration` puts there and nothing else does.
OBSERVATION_RECORD = ('condition', 'num_classes', 'feedback')

# What the record format uses to say a field is absent, and what this recipe uses for a run
# that declared no condition. A condition of either name is indistinguishable from one that
# is missing once it is written down.
RESERVED_CONDITION_NAMES = ('none', 'undeclared', '')


def _components_digest(components):
    from observation_identity import components_digest
    return components_digest(components)

# Derived from the runs rather than declared, and refused if a declaration disagrees. The
# value is the argument that may state it, or None where no argument does.
DERIVED_FIELDS = {'partition': 'partition', 'clients': 'clients', 'rounds': 'rounds',
                  'condition': None, 'num_classes': None, 'feedback': None}
POOLED_PREFIXES = ('ann_z_rate_', 'ann_z_mmd_')
LOCAL_PREFIXES = ('ann_zmax_rate_', 'ann_zmax_mmd_')
VALIDATED, DEVELOPMENT, INSPECTION = 'validated', 'development', 'inspection'

# The keys a run consuming a calibration may differ in from the runs that set it, as
# dotted paths with `*` for any child. An arrival scenario is its calibration's
# configuration plus arrivals, and the injection schedule is how the simulation
# evaluates those arrivals; the thresholds are what the consumer takes from the record;
# the seed, the data path and the output directory identify the run, not the population.
# Anything not listed is part of the scope, so a budget sweep, another sharing arm or
# another initial-class population needs its own calibration or a change here.
SCOPE_EXCLUDED = (
    'random_seed',
    'hydra',
    'data_path',
    'annotation.alarm_k',
    'annotation.alarm_k_local',
    # procedure version 2's threshold, which is what the record sets
    'annotation.alarm_tau',
    'annotation.stream.arrivals',
    'annotation.stream.arrival_totals',
    'annotation.stream.mixture',
    'annotation.stream.clients.*.arrivals',
    'annotation.stream.clients.*.mixture',
    'config_fit.adaptive_fedavg.injection_rounds',
    'config_fit.adaptive_fedavg.injection_specific_classes',
    'config_fit.adaptive_fedavg.num_injections',
    # `annotation.feedback` changes only whether the monitor intervenes. The producer is
    # defined by not intervening (`observational`) and the consumer by intervening, so the
    # two must differ in it; every configuration key that sizes acquisition keeps its
    # consumer value in the producer's configuration, unspent, so the scope otherwise
    # matches exactly.
    'annotation.feedback',
    # `annotation.adaptation`: on a known-only stream no class outside the initial set
    # exists to confirm, and the calibration runner raises on a confirmation, so the key
    # cannot change a producer's behaviour, and a record is valid for both settings.
    'annotation.adaptation',
    # `annotation.gate3_population`: a producer runs under observational feedback and
    # reveals no label, so no candidate reference is ever gated in it and the key cannot
    # change its computation. A record therefore serves both populations, which read the
    # same thresholds. The key does reach a
    # consumer: a known-only control is the same under both values only where every
    # client's history covers every initial class, which the runner records in
    # started.json (`history_covers_initial_classes`) rather than assumes.
    'annotation.gate3_population',
)


# ------------------------------------------------------------------ the calibration scope
def _plain(node):
    """A configuration as plain Python with string keys, whatever loaded it."""
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(node):
            node = OmegaConf.to_container(node, resolve=True)
    except ImportError:                          # a config.yaml read by yaml alone
        pass
    if isinstance(node, dict):
        return {str(k): _plain(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_plain(v) for v in node]
    return node


def _remove(node, path):
    """Remove `path` under `node`, `*` standing for every child. A container the removal
    empties goes with it, so a per-client entry that held only arrivals, and a `clients`
    map that held only such entries, read as no entry: the same as a scenario that never
    had one, which is what the arrival scenarios are relative to their calibration."""
    if not isinstance(node, dict) or not path:
        return
    head, rest = path[0], path[1:]
    for k in (list(node) if head == '*' else [head] if head in node else []):
        if not rest:
            node.pop(k, None)
        else:
            _remove(node[k], rest)
            if isinstance(node[k], dict) and not node[k]:
                node.pop(k)


def calibration_scope(cfg):
    """The resolved configuration less SCOPE_EXCLUDED: what a consumer must share."""
    scope = _plain(cfg)
    for key in SCOPE_EXCLUDED:
        _remove(scope, key.split('.'))
    return scope


def scope_token(scope):
    """The scope as the one whitespace-free token the record line carries."""
    return json.dumps(scope, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def scope_diff(have, want, prefix=''):
    """(dotted key, value in `have`, value in `want`) wherever two scopes differ."""
    out = []
    if isinstance(have, dict) and isinstance(want, dict):
        for k in sorted(set(have) | set(want)):
            if k not in have or k not in want:
                out.append((prefix + k, have.get(k, '<absent>'), want.get(k, '<absent>')))
            else:
                out.extend(scope_diff(have[k], want[k], prefix + k + '.'))
    elif have != want:
        out.append((prefix.rstrip('.'), have, want))
    return out


# ------------------------------------------------------------------ reading one run
def _seed_set(raw):
    return {int(s) for s in str(raw or '').split(',') if s.strip()}


def machine_fields(run):
    """The identity fields a finished run wrote to its machine.txt."""
    out = {}
    path = run / 'machine.txt'
    if path.is_file():
        for line in path.read_text().splitlines():
            if '=' in line:
                k, _, v = line.partition('=')
                out[k.strip()] = v.strip()
    return out


def series(hist, prefixes):
    """The (round, value) pairs of every series with one of these prefixes, and whether
    any such series exists at all. An absent series is a missing record; a series of
    undefined values is a statistic the run could not define."""
    found, pairs = False, []
    for k, v in getattr(hist, 'metrics_centralized', {}).items():
        if k.startswith(prefixes):
            found = True
            pairs.extend((int(r), float(z)) for r, z in v)
    return found, pairs


def stream_is_known_only(cfg, num_clients):
    """
    Whether this run's stream presents an arrival or a mixture change at any client,
    resolved through the simulation's own StreamSettings so that a per-client entry is
    read the way the run read it: an override replaces the scenario's setting for that key
    rather than merging into it.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from lifecycle import StreamSettings
    scfg = ((cfg.get('annotation') or {}).get('stream') or {})
    st = StreamSettings.from_config(scfg)
    st.validate(int(num_clients))
    initial = [int(c) for c in (cfg.get('annotation') or {}).get('initial_classes', []) or []]
    offenders = []
    for cid in range(int(num_clients)):
        arrivals, mixture, _ = st.for_client(cid, initial)
        if arrivals:
            offenders.append(f'client {cid} arrivals {arrivals}')
        if mixture:
            offenders.append(f'client {cid} mixture {mixture}')
    return offenders


def report_problems(run, rounds, t0, clients):
    """
    The per-client reports the complete procedure leaves behind: one
    annotation/reports_round_<r>.json for every server round of the horizon, holding one
    report from each declared client at that round's monitoring round. A round without a
    file, with a client absent or repeated, or with a report at another monitoring round
    is an incomplete run, not a run with an undefined statistic.
    """
    expected = set(range(int(clients)))
    missing, short, shifted = [], {}, []
    for r in range(1, int(rounds) + 1):
        path = run / 'annotation' / f'reports_round_{r}.json'
        if not path.is_file():
            missing.append(r)
            continue
        try:
            rows = json.loads(path.read_text())
        except ValueError:
            rows = None
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            short[r] = 'unreadable'
            continue
        cids = [int(row.get('cid', -1)) for row in rows]
        if sorted(cids) != sorted(expected):
            short[r] = sorted(set(cids))
        if any(int(row.get('monitoring_round', r - t0)) != r - t0 for row in rows):
            shifted.append(r)
    out = []
    if missing:
        out.append(f'no client reports for rounds {missing}')
    if short:
        out.append(f'client reports short of the declared {sorted(expected)} at rounds {short}')
    if shifted:
        out.append(f'client reports at another monitoring round for rounds {shifted}')
    return out


def horizon_problems(pairs, expected_rounds, t0, what):
    """A series truncated before the horizon or reaching past it."""
    out = []
    got = {r for r, _ in pairs}
    short = sorted(expected_rounds - got)
    over = sorted(got - expected_rounds - set(range(1, t0 + 1)))
    if short:
        out.append(f'incomplete horizon, no {what} score for monitoring rounds {short}')
    if over:
        out.append(f'{what} scores outside the declared horizon at rounds {over}')
    return out


# ------------------------------------------------------------------ the input checks
def check_inputs(runs, args):
    """Every reason this set of runs may not set a threshold, as a list of strings.

    Returns `(problems, local_missing, scope, derived)`. `derived` carries the record's
    fields as the runs themselves recorded them, and the identity components they wrote,
    which is what the record stores. A declaration that
    disagrees with the runs is a problem; an absent one is derived rather than unchecked,
    because the runs are the authority for what they were.
    """
    problems, local_missing = [], []
    derived = {}
    if not runs:
        return ['no runs given'], local_missing, None, derived

    missing_decl = [name for name, value in (('--base', args.base), ('--seeds', args.seeds),
                                             ('--reserved-seeds', args.reserved_seeds))
                    if value in (None, '')]
    if missing_decl:
        problems.append('declarations: calibration mode requires ' + ', '.join(missing_decl)
                        + '; an undeclared field is unchecked, not permitted')
        return problems, local_missing, None, derived

    declared = sorted(int(s) for s in args.seeds.split(',') if s.strip())
    reserved = _seed_set(args.reserved_seeds)
    expect = args.expect if args.expect is not None else len(declared)
    if len(runs) != expect:
        problems.append(f'count: {len(runs)} runs given, {expect} expected')

    # Keyed by the resolved path, never by the basename, so runs in different directories
    # that share a name are each checked, and none of them sets the thresholds unchecked.
    seen, codes, overrides, scopes = [], set(), set(), {}
    facts, components, observation, regional = {}, {}, {}, {}
    for run in runs:
        name = str(Path(run).resolve())
        label = run.name
        if name in facts or name in components:
            problems.append(f'{label}: {name} was given twice')
            continue
        # The record's `runs` field is these names, and the record is one line of
        # whitespace-delimited key=value tokens, so a name carrying either writes fields of
        # its own. Refused here, where the run can be named, as well as in `record_line`.
        if any(ch.isspace() for ch in label) or '=' in label or ';' in label:
            problems.append(f'{label!r}: a run directory name cannot contain whitespace, an '
                            f'equals sign or a semicolon, because the record lists it')
            continue
        absent = [f for f in BASE_REQUIRED_FILES if not (run / f).is_file()]
        if absent:
            problems.append(f'{label}: incomplete run, missing {", ".join(absent)}')
            continue
        cfg = yaml.safe_load((run / 'config.yaml').read_text())
        fields = machine_fields(run)
        # An observation run declares its procedure identity in its own configuration, and
        # nothing else does. The observation recipe is that run's; a lifecycle run is
        # calibrated by the lifecycle recipe, because it writes neither
        # started.json nor procedure.json and its base is that pipeline's identity rather
        # than a digest of observation components.
        observation[name] = 'observation_procedure_identity' in (cfg or {})
        # A run cannot be calibrated under a recipe its own evidence contradicts. An
        # observation run whose configuration lacks the marker would otherwise select the
        # lifecycle recipe and skip every observation check, while the run's own metadata
        # still says what it is.
        metadata = [f for f in OBSERVATION_REQUIRED_FILES if (run / f).is_file()]
        if not observation[name] and metadata:
            problems.append(
                f'{label}: its configuration carries no observation procedure identity, so '
                f'the lifecycle recipe would apply, but it wrote {", ".join(metadata)}; a '
                f'run is not calibrated under a recipe its own evidence contradicts')
            continue
        # What the run recorded about itself. The population fields come from the resolved
        # configuration, which is what the checks below read anyway, for either recipe.
        facts[name] = {'partition': str(cfg.get('partition_mode')),
                       'clients': int(cfg.get('num_clients', 0)),
                       'rounds': int(cfg.get('num_rounds', 0))}
        if observation[name]:
            absent = [f for f in OBSERVATION_REQUIRED_FILES if not (run / f).is_file()]
            if absent:
                problems.append(f'{label}: incomplete observation run, missing '
                                f'{", ".join(absent)}')
                continue
            try:
                started = json.loads((run/'started.json').read_text())
                components[name] = json.loads((run/'procedure.json').read_text())
            except ValueError as e:
                problems.append(f'{label}: started.json or procedure.json does not parse, {e}')
                continue
            # The metadata is checked as it was recorded, before anything converts it: a
            # JSON null condition would become the string 'None' and pass every name check,
            # and a class count of 8.0 would compare equal to the design's 8 and be written
            # as `num_classes=8.0`, which the reader refuses. A missing class count is a
            # problem rather than a zero.
            condition = started.get('condition')
            if not isinstance(condition, str) or not condition.strip():
                problems.append(f'{label}: started.json records condition {condition!r}, '
                                f'which is not a name')
                continue
            count = started.get('num_classes')
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                problems.append(f'{label}: started.json records num_classes {count!r}, which '
                                f'is not a positive whole number')
                continue
            facts[name].update(condition=condition, num_classes=count,
                               feedback=str(started.get('feedback', 'unrecorded')))
            # The run's two records of itself have to agree, and its configuration has to
            # name the procedure its machine.txt and its components do. `annotation.feedback`
            # is removed by `calibration_scope`, so a contradiction there would leave no
            # trace in the record.
            # Compared whether or not the configuration carries it. An absent
            # `annotation.feedback` is `intervening` at the client and the server, which is
            # the opposite of what a producer needs, and a null one becomes the string
            # 'None' there and is refused outright.
            annotation = cfg.get('annotation') or {}
            cfg_feedback = annotation.get('feedback')
            if cfg_feedback != facts[name]['feedback']:
                why = ('; the key is absent, which is intervening at the client and the server'
                       if 'feedback' not in annotation else
                       '; a null value is refused at the client and the server'
                       if cfg_feedback is None else '')
                problems.append(
                    f'{label}: its configuration records feedback {cfg_feedback!r} and its '
                    f'started.json {facts[name]["feedback"]!r}{why}')
            cfg_identity = cfg.get('observation_procedure_identity')
            # machine.txt's completeness is checked below, so read it defensively here.
            if 'base' in fields and cfg_identity != fields['base']:
                problems.append(f'{label}: its configuration names procedure {cfg_identity}, '
                                f'and its machine.txt base is {fields["base"]}')
            written = _components_digest(components[name])
            if cfg_identity != written:
                problems.append(f'{label}: its configuration names procedure {cfg_identity}, '
                                f'and the components it wrote digest to {written}')

        lacking = [k for k in REQUIRED_MACHINE if k not in fields]
        if lacking:
            problems.append(f'{name}: machine.txt lacks {", ".join(lacking)}, so its identity is not established')
            continue
        codes.add(fields['code'])
        overrides.add(fields['overrides'])
        if fields['base'] != args.base:
            problems.append(f'{name}: base identity {fields["base"]}, candidate {args.base}')
        if fields['code'] != fields['code_at_end']:
            problems.append(f'{name}: code changed during the run, {fields["code"]} to {fields["code_at_end"]}')
        if args.code and fields['code'] != args.code:
            problems.append(f'{name}: code identity {fields["code"]}, declared {args.code}')

        # configuration, against the declarations and against the other runs
        ann = cfg.get('annotation') or {}
        stream = ann.get('stream') or {}
        t0 = int(stream.get('initial_training_rounds', 0))
        monitoring = int(stream.get('monitoring_rounds', 0))
        rounds = int(cfg.get('num_rounds', 0))
        clients = int(cfg.get('num_clients', 0))
        scope = calibration_scope(cfg)
        scopes.setdefault(scope_token(scope), (name, scope))
        if args.partition not in (None, '') and str(cfg.get('partition_mode')) != args.partition:
            problems.append(f'{name}: partition {cfg.get("partition_mode")}, declared {args.partition}')
        if args.clients is not None and clients != int(args.clients):
            problems.append(f'{name}: {clients} clients, declared {args.clients}')
        if args.rounds is not None and rounds != int(args.rounds):
            problems.append(f'{name}: {rounds} server rounds, declared {args.rounds}')
        tail = int(stream.get('post_stream_rounds', 0))
        if rounds != t0 + monitoring + tail:
            problems.append(f'{name}: horizon inconsistent, {rounds} rounds against '
                            f'{t0} initial plus {monitoring} monitoring plus {tail} post-stream')

        # eligibility, per client, through the simulation's own resolution
        try:
            offenders = stream_is_known_only(cfg, clients)
        except Exception as e:                       # a stream this run could not have built
            problems.append(f'{name}: stream settings unreadable, {e}')
            offenders = []
        if offenders:
            problems.append(f'{name}: not known-only, {"; ".join(offenders)}')

        # seeds, from the config and from the record, which must agree
        seed = int(cfg['random_seed'])
        seen.append(seed)
        if int(fields['seed']) != seed:
            problems.append(f'{name}: seed {seed} in the config, {fields["seed"]} in machine.txt')
        if seed in reserved:
            problems.append(f'{name}: seed {seed} is reserved for control evaluation')
        # A run that declared its own reserved set must be the set this record claims, so
        # a record cannot reserve seeds other than the ones its runs held back.
        if fields.get('reserved') not in (None, '', 'none'):
            if _seed_set(fields['reserved']) != reserved:
                problems.append(
                    f'{name}: the run reserved {fields["reserved"]}, this record declares '
                    f'{args.reserved_seeds or "none"}')

        regional[name] = is_regional(cfg)
        # the complete procedure: every client reported in every round of the horizon. A
        # version-2 producer is complete at the end of its monitoring horizon, which is where
        # it stops: nothing after it enters a stream score.
        for p in report_problems(run, t0 + monitoring if regional[name] else rounds, t0, clients):
            problems.append(f'{name}: {p}')

        # the recorded rounds: neither truncated nor reaching past the declared horizon,
        # for both branches of the rule, and each defined somewhere in the horizon
        with open(run / 'history.pkl', 'rb') as fh:
            hist = pickle.load(fh)
        if regional[name]:
            problems.extend(f'{name}: {p}' for p in
                            regional_run_problems(run, hist, t0, monitoring, rounds))
            continue
        pooled_found, pooled = series(hist, POOLED_PREFIXES)
        local_found, local = series(hist, LOCAL_PREFIXES)
        expected_rounds = set(range(t0 + 1, t0 + monitoring + 1))
        if not pooled_found:
            problems.append(f'{name}: no pooled statistic recorded')
        else:
            problems.extend(f'{name}: {p}' for p in horizon_problems(pooled, expected_rounds, t0, 'pooled'))
            if not any(np.isfinite(z) for r, z in pooled if r in expected_rounds):
                problems.append(f'{name}: pooled statistic recorded but undefined in every monitoring round')
        if not local_found:
            local_missing.append(f'{name}: no single-client statistic recorded')
        else:
            problems.extend(f'{name}: {p}' for p in horizon_problems(local, expected_rounds, t0, 'single-client'))
            if not any(np.isfinite(z) for r, z in local if r in expected_rounds):
                local_missing.append(f'{name}: single-client statistic recorded but undefined in every monitoring round')

    if sorted(seen) != declared:
        problems.append(f'seeds: runs carry {sorted(seen)}, declared {declared}')
    if len(set(seen)) != len(seen):
        problems.append(f'seeds: repeated across runs, {sorted(seen)}')
    if len(codes) > 1:
        problems.append(f'identity: runs come from {len(codes)} code identities, {sorted(codes)}')
    if len(overrides) > 1:
        problems.append(f'identity: runs come from {len(overrides)} override sets, {sorted(overrides)}')
    if len(scopes) > 1:
        first_name, first = next(iter(scopes.values()))
        for other_name, other in list(scopes.values())[1:]:
            for key, a, b in scope_diff(first, other):
                problems.append(f'configuration: {first_name} has {key} {a!r}, {other_name} has {b!r}')
    scope = next(iter(scopes.values()))[1] if scopes else None

    # An observation run set and a lifecycle one cannot set one record between them: the
    # two recipes disagree about what a record carries and about what its base is.
    kinds = set(observation.values())
    if len(kinds) > 1:
        problems.append('identity: the runs are a mixture of observation runs and lifecycle '
                        'runs, which are calibrated by different recipes')
        return problems, local_missing, scope, derived
    derived['observation'] = bool(kinds and kinds.pop())
    procedures = set(regional.values())
    if len(procedures) > 1:
        problems.append('identity: the runs mix procedure version 2 (the regional tests) and '
                        'version 1, which are calibrated by different recipes')
        return problems, local_missing, scope, derived
    derived['regional'] = bool(procedures and procedures.pop())

    # The record's fields, as the runs recorded them. Runs that disagree cannot set one
    # threshold between them, and each disagreement is named. The population fields are
    # derived for either recipe; the three of OBSERVATION_RECORD exist only for an
    # observation run.
    for field in DERIVED_FIELDS:
        values = {name: run_facts[field] for name, run_facts in facts.items()
                  if field in run_facts}
        if not values:
            continue
        distinct = sorted(set(values.values()), key=str)
        if len(distinct) > 1:
            problems.append(f'{field}: the runs disagree, ' +
                            ', '.join(f'{n} has {v!r}' for n, v in sorted(values.items())))
        elif distinct:
            derived[field] = distinct[0]
    if not derived['observation']:
        return problems, local_missing, scope, derived
    if derived.get('feedback') not in (None, 'observational'):
        # The producer is the role that does not intervene.
        problems.append(f'feedback: the runs recorded {derived["feedback"]!r}; a calibration '
                        f'record is set by an observational producer')
    if derived.get('condition') == 'undeclared':
        problems.append('condition: the runs record no declared condition, so the record '
                        'cannot say which corpus design set it')
    # Recorded facts, not tokens: a class count the runs did not record is refused rather
    # than written as zero, and a value the record format cannot carry is refused rather
    # than silently cut in half when it is read back.
    if derived.get('num_classes') in (None, 0):
        problems.append(f'num_classes: the runs recorded {derived.get("num_classes")!r}; a '
                        f'record has to say how many classes the corpus declares')
    for field in ('condition', 'partition', 'feedback'):
        value = derived.get(field)
        if value is None:
            continue
        if any(ch.isspace() for ch in str(value)) or '=' in str(value):
            problems.append(f'{field}: {value!r} contains whitespace or an equals sign, and '
                            f'the record is one line of whitespace-delimited key=value '
                            f'tokens, so it could not be read back')
    # `none` is how the record format writes an absent value and `undeclared` is this
    # recipe's own marker for a run that named no condition, so a condition called either
    # produces a record the reader cannot tell from one that has none.
    # `observation_design.validate` refuses both in a declaration; this refuses a run that
    # reached here carrying one anyway.
    if str(derived.get('condition')) in RESERVED_CONDITION_NAMES:
        problems.append(f'condition: {derived["condition"]!r} is how the record format says '
                        f'a field is absent, so a condition of that name cannot be read back')

    # The identity components the runs wrote, which the record stores and which have to
    # reproduce the base identity every run carried.
    distinct_components = {json.dumps(c, sort_keys=True) for c in components.values()}
    if len(distinct_components) > 1:
        problems.append(f'identity: runs wrote {len(distinct_components)} different sets of '
                        f'identity components, {sorted(components)}')
    elif distinct_components:
        block = next(iter(components.values()))
        digest = _components_digest(block)
        if digest != args.base:
            problems.append(f'identity: the components the runs wrote digest to {digest}, '
                            f'not to the declared base {args.base}')
        else:
            derived['components'] = block
            # The class count the runs recorded is the design's, or the record would
            # describe a corpus its own components contradict.
            declared_classes = (block.get('design') or {}).get('num_classes')
            if declared_classes is not None and derived.get('num_classes') not in (None, declared_classes):
                problems.append(
                    f'num_classes: the runs recorded {derived["num_classes"]}, and the '
                    f'design they wrote declares {declared_classes}')
    return problems, local_missing, scope, derived


def thresholds(runs, within_horizon=True):
    """The two thresholds and the per-run detail, from the declared monitoring rounds."""
    zmax = localmax = -np.inf
    detail = []
    for run in runs:
        cfg = yaml.safe_load((run / 'config.yaml').read_text())
        stream = ((cfg.get('annotation') or {}).get('stream') or {})
        t0 = int(stream.get('initial_training_rounds', 0))
        last = t0 + int(stream.get('monitoring_rounds', 0)) if within_horizon else None
        with open(run / 'history.pkl', 'rb') as fh:
            hist = pickle.load(fh)
        run_max, run_local = -np.inf, -np.inf
        for prefixes, which in ((POOLED_PREFIXES, 'pooled'), (LOCAL_PREFIXES, 'local')):
            _, pairs = series(hist, prefixes)
            for r, z in pairs:
                if r <= t0 or not np.isfinite(z) or (last is not None and r > last):
                    continue
                if which == 'pooled':
                    run_max = max(run_max, z)
                else:
                    run_local = max(run_local, z)
        detail.append((run.name, run_max, run_local))
        zmax, localmax = max(zmax, run_max), max(localmax, run_local)
    return zmax, localmax, detail


def regional_run_problems(run, hist, t0, monitoring, final_round):
    """Why a version-2 producer is not a complete calibration input, or []: a failure record,
    a completion record that does not say it finished its monitoring, or a score series that
    lacks the exact name, a monitoring round, or a value in the score's domain."""
    out = []
    if (run / 'failed.json').is_file():
        out.append('the run recorded a failure (failed.json)')
    out += completion_problems(run, t0 + monitoring, final_round)
    # The score series by its exact name, one value per monitoring round. +inf is a round with
    # no scored region-window; NaN is a value the server never records.
    raw = getattr(hist, 'metrics_centralized', {}).get(SCORE_SERIES[0])
    if not raw:
        return out + ['no region-window score recorded']
    expected_rounds = set(range(t0 + 1, t0 + monitoring + 1))
    per_round, fractional = {}, []
    for r, z in raw:
        if isinstance(r, bool) or float(r) != int(float(r)):
            fractional.append(r)
            continue
        per_round.setdefault(int(r), []).append(float(z))
    if fractional:
        out.append(f'score rounds {fractional[:5]} are not whole rounds')
    repeated = sorted(r for r, v in per_round.items() if len(v) > 1)
    missing = sorted(expected_rounds - set(per_round))
    # a score is log10 of a value in (0, 1], or +inf in a round that scored nothing
    undefined = sorted(r for r in expected_rounds & set(per_round)
                       if any(math.isnan(v) or v == -math.inf or (math.isfinite(v) and v > 0.0)
                              for v in per_round[r]))
    if repeated:
        out.append(f'more than one score for rounds {repeated}')
    if missing:
        out.append(f'incomplete horizon, no region-window score for monitoring rounds {missing}')
    if undefined:
        out.append(f'an undefined region-window score in monitoring rounds {undefined}')
    return out


def quiet_producer(run, reserved=None):
    """Whether `run` is a complete version-2 producer that scored no region-window: every input
    check the record builder applies to a record of this one run passes (`check_inputs`, with the
    run's own base, seed and reserved seeds as the declarations), and its stream score is +inf.
    Such a run is a calibration input with no finite single-run threshold. `reserved` is the
    producer's declared reserved seeds, read from its machine.txt when not given."""
    from types import SimpleNamespace
    run = Path(run)
    fields = machine_fields(run)
    try:
        seed = int(fields['seed'])
        base = fields['base']
    except (KeyError, ValueError):
        return False
    reserved = fields.get('reserved') if reserved is None else str(reserved)
    if reserved in (None, '', 'none'):
        return False
    args = SimpleNamespace(base=base, seeds=str(seed), reserved_seeds=reserved, expect=None,
                           partition=None, clients=None, rounds=None, code=None)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            problems, _, _, derived = check_inputs([run], args)
    except Exception:                          # a run the checks cannot read is not quiet
        return False
    if problems or not derived.get('regional'):
        return False
    return stream_scores([run])[0][1] == math.inf


def completion_problems(run, horizon, final_round):
    """Why a version-2 producer's completion record does not say it finished its monitoring:
    `complete.json` must parse, name the design's final round, and state either that the run
    stopped at its monitoring horizon or that it ran to the final round, with the round count
    that statement implies."""
    try:
        done = json.loads((run / 'complete.json').read_text())
    except (OSError, ValueError):
        return ['no readable complete.json']
    if not isinstance(done, dict):
        return ['complete.json is not a completion record']
    rounds, final, stopped = done.get('rounds'), done.get('final_round'), done.get('stopped_after_monitoring')
    if (isinstance(rounds, bool) or not isinstance(rounds, int) or isinstance(final, bool)
            or not isinstance(final, int) or not isinstance(stopped, bool)):
        return [f'complete.json records rounds={rounds!r}, final_round={final!r}, '
                f'stopped_after_monitoring={stopped!r}, which are not a whole round count, a whole '
                f'final round and a yes or no']
    out = []
    if final != int(final_round):
        out.append(f'complete.json names final round {final}, and the configuration {final_round}')
    want = horizon if stopped else int(final_round)
    if rounds != want:
        out.append(f'complete.json records {rounds} rounds; a run that '
                   f'{"stopped after monitoring" if stopped else "ran to its final round"} '
                   f'completes {want}')
    return out


def stream_scores(runs):
    """Procedure version 2: each run's stream score, the smallest region-window score over its
    monitoring rounds, as (run name, score) pairs in the order given."""
    out = []
    for run in runs:
        cfg = yaml.safe_load((run / 'config.yaml').read_text())
        stream = ((cfg.get('annotation') or {}).get('stream') or {})
        t0 = int(stream.get('initial_training_rounds', 0))
        last = t0 + int(stream.get('monitoring_rounds', 0))
        with open(run / 'history.pkl', 'rb') as fh:
            hist = pickle.load(fh)
        pairs = getattr(hist, 'metrics_centralized', {}).get(SCORE_SERIES[0]) or []
        vals = [float(z) for r, z in pairs if t0 < int(r) <= last]
        if any(math.isnan(v) for v in vals):
            raise ValueError(f'{run.name}: an undefined region-window score; check_inputs refuses it')
        out.append((run.name, float(min(vals)) if vals else math.inf))
    return out


def format_score(value):
    """A stream score as a record token: round-trippable, never rounded."""
    return repr(float(value))


# ------------------------------------------------------------------ the record
class RecordFieldError(ValueError):
    """A value the one-line record format cannot carry without losing or forging a field."""


def record_line(status, k, k_local, args, zmax, localmax, detail, scope, config, derived):
    """One calibration, as one line: the thresholds with the inputs that produced them.

    The population fields come from `derived`, which `check_inputs` read off the runs, so
    the record says what the runs were rather than what a caller declared them to be.

    Every value is checked before it is joined. The line is whitespace-delimited key=value
    tokens and the reader keeps the last value it sees, so a value carrying a space and an
    equals sign writes fields of its own over the ones computed here. `runs` is the
    producing directories' names, which is the value a caller most nearly controls: a
    directory named `producer alarm_k=0.01 alarm_k_local=0.02 condition=forged` would
    otherwise write those values into the record. The refusal is here as well as at the
    runs, so a field added to the record is covered without being checked in two places.
    """
    pairs = [
        ('status', status), ('recipe', RECIPE), ('alarm_k', k),
        ('alarm_k_local', k_local if k_local is not None else 'none'),
        ('base', args.base), ('partition', derived['partition']),
        ('clients', derived['clients']), ('rounds', derived['rounds']),
        *([('condition', derived['condition']), ('num_classes', derived['num_classes']),
           ('feedback', derived['feedback'])] if derived.get('observation') else []),
        ('seeds', args.seeds), ('reserved', args.reserved_seeds or 'none'),
        ('config', config or 'none'), ('pooled_max', f'{zmax:.4f}'),
        ('local_max', f'{localmax:.4f}' if np.isfinite(localmax) else 'none'),
        ('runs', ';'.join(d[0] for d in detail)),
        ('date', _dt.datetime.now().isoformat(timespec='seconds')),
        ('scope', scope_token(scope)),
    ]
    for key, value in pairs:
        if any(ch.isspace() for ch in str(value)) or '=' in str(value):
            raise RecordFieldError(
                f'{key}={value!r} contains whitespace or an equals sign, and the record is '
                f'one line of whitespace-delimited key=value tokens, so writing it would '
                f'forge or lose a field')
    line = 'calibration ' + ' '.join(f'{k}={v}' for k, v in pairs)
    # What the reader gets back has to be what was computed here, field for field.
    read = parse_record(line)
    wrong = [k for k, v in pairs if read.get(k) != str(v)]
    if wrong or len(read) != len(pairs):
        raise RecordFieldError(f'the record would not read back as it was written: {wrong}')
    return line


def conformal_record_line(status, tau, rank, alpha, scored, args, scope, derived):
    """Procedure version 2's record: the conformal threshold with every input that produced
    it, including each run's stream score, so the reader can recompute the threshold."""
    pairs = [
        ('status', status), ('recipe', RECIPE_CONFORMAL), ('alarm_tau', format_score(tau)),
        ('alpha', repr(float(alpha))), ('rank', int(rank)), ('k', len(scored)),
        ('achieved', repr(float(rank) / (len(scored) + 1))),
        ('base', args.base), ('partition', derived['partition']),
        ('clients', derived['clients']), ('rounds', derived['rounds']),
        *([('condition', derived['condition']), ('num_classes', derived['num_classes']),
           ('feedback', derived['feedback'])] if derived.get('observation') else []),
        ('seeds', args.seeds), ('reserved', args.reserved_seeds or 'none'),
        ('config', 'none'),
        ('stream_scores', ','.join(format_score(v) for _, v in scored)),
        ('runs', ';'.join(name for name, _ in scored)),
        ('date', _dt.datetime.now().isoformat(timespec='seconds')),
        ('scope', scope_token(scope)),
    ]
    for key, value in pairs:
        if any(ch.isspace() for ch in str(value)) or '=' in str(value):
            raise RecordFieldError(
                f'{key}={value!r} contains whitespace or an equals sign, and the record is '
                f'one line of whitespace-delimited key=value tokens, so writing it would '
                f'forge or lose a field')
    line = 'calibration ' + ' '.join(f'{k}={v}' for k, v in pairs)
    read = parse_record(line)
    wrong = [k for k, v in pairs if read.get(k) != str(v)]
    if wrong or len(read) != len(pairs):
        raise RecordFieldError(f'the record would not read back as it was written: {wrong}')
    return line


def conformal_problems(fields):
    """Why a conformal record's threshold is not the one its own inputs give, or [].

    The threshold is recomputed from the stream scores the record carries, and the record's
    counts have to agree with each other: k scores, k distinct calibration seeds, k producing
    runs, the rank floor(alpha (k + 1)) and the bound rank / (k + 1) it states. A stream score
    is a number or +inf; the threshold it selects has to be finite, because a threshold of +inf
    would alarm on every scored region-window.
    """
    import regional_evidence
    out = []
    try:
        tau = float(fields['alarm_tau'])
        alpha = float(fields['alpha'])
        rank, k = int(fields['rank']), int(fields['k'])
        scores = [float(v) for v in str(fields['stream_scores']).split(',')]
        seeds = [int(v) for v in str(fields['seeds']).split(',')]
    except (KeyError, ValueError):
        return ['the conformal fields do not parse']
    runs = [r for r in str(fields.get('runs', '')).split(';') if r]
    if not math.isfinite(tau):
        out.append(f'alarm_tau={fields["alarm_tau"]} is not a finite number')
    if len(scores) != k or len(seeds) != k or len(set(seeds)) != k or len(runs) != k:
        out.append(f'the record says k={k} and carries {len(scores)} stream scores, '
                   f'{len(set(seeds))} distinct calibration seeds of {len(seeds)}, and '
                   f'{len(runs)} producing runs')
        return out
    try:
        want_tau, want_rank = regional_evidence.conformal_threshold(scores, alpha)
    except ValueError as exc:
        return out + [str(exc)]
    if want_rank != rank:
        out.append(f'rank={rank}, and floor(alpha (k + 1)) is {want_rank}')
    if format_score(want_tau) != format_score(tau):
        out.append(f'alarm_tau={fields["alarm_tau"]}, and the {want_rank}-th smallest stream score '
                   f'is {format_score(want_tau)}')
    if fields.get('achieved') != repr(float(want_rank) / (k + 1)):
        out.append(f'achieved={fields.get("achieved")}, and rank / (k + 1) is '
                   f'{repr(float(want_rank) / (k + 1))}')
    return out


def threshold_problems(record, regional=None):
    """The consumer's check of a record's thresholds, whichever recipe set them: validated,
    a known recipe, and finite thresholds that its own inputs reproduce. `regional` is whether
    the consumer runs the regional tests of procedure version 2; given, the record's recipe has
    to be that procedure's, so neither kind of threshold can reach the other kind of run."""
    if record.get('status') != VALIDATED or record.get('recipe') not in THRESHOLD_FIELDS:
        return ['unverified local calibration']
    if regional is not None and (record['recipe'] == RECIPE_CONFORMAL) != bool(regional):
        return [f'the record is recipe {record["recipe"]}, and this run '
                f'{"runs" if regional else "does not run"} the regional tests of procedure version 2']
    out = []
    for k in THRESHOLD_FIELDS[record['recipe']]:
        try:
            if not math.isfinite(float(record[k])):
                out.append('non-finite calibration')
        except (KeyError, ValueError):
            out.append('non-finite calibration')
    if record['recipe'] == RECIPE_CONFORMAL:
        out += conformal_problems(record)
    return out


def identity_path(record_path, base):
    """Where one record's identity components live.

    Beside the record, named after both the record and the base the components digest to.
    Named after the record because the preflight writes `alarm.txt` and `alarm-small.txt`
    into one directory, and named after the base because a record file is appended to, so
    a later calibration never overwrites the components of an earlier, still-selectable
    record.
    """
    record_path = Path(record_path)
    return record_path.with_name(f'{record_path.name}.identity-{base}.json')


def record_identity(record_path, base):
    """The stored components and the identity they digest to, or `(None, why)`."""
    path = identity_path(record_path, base)
    if not path.is_file():
        return None, (f'{path.name} is missing, so the record\'s base identity cannot be '
                      f'recomputed from the components that produced it')
    try:
        components = json.loads(path.read_text())
    except ValueError as e:
        return None, f'{path.name} does not parse, {e}'
    if not isinstance(components, dict):
        return None, f'{path.name} does not hold a set of identity components'
    # Emptiness is `observation_record_problems`' to refuse, so the reader and the writer
    # say the same thing about it.
    return (components, _components_digest(components)), ''


def parse_record(line):
    """The fields of one record line.

    A repeated key is refused rather than resolved: keeping the last value would let a
    value carrying a separator overwrite a field the writer had computed.
    """
    fields = {}
    for token in line.split()[1:]:
        k, _, v = token.partition('=')
        if k in fields:
            raise RecordFieldError(f'the record repeats the field {k!r}, so what it says is '
                                   f'ambiguous and it cannot be read')
        fields[k] = v
    return fields


def is_observation_record(fields):
    """Whether this record was set by an observation run, which binds a procedure identity."""
    try:
        scope = json.loads(fields.get('scope') or '{}')
    except ValueError:
        return False
    return isinstance(scope, dict) and 'observation_procedure_identity' in scope


def record_problems(fields):
    """Why a validated record is still not usable: a field missing, a threshold that is
    not a finite number, a count that is not positive, a scope that does not parse."""
    conformal = fields.get('recipe') == RECIPE_CONFORMAL
    required = ((REQUIRED_CONFORMAL if conformal else REQUIRED_RECORD)
                + (OBSERVATION_RECORD if is_observation_record(fields) else ()))
    out = [f'the validated record carries no {k}' for k in required
           if fields.get(k) in (None, '', 'none')]
    # a record carries the thresholds of its own recipe and no other
    foreign = [k for recipe, names in THRESHOLD_FIELDS.items() if recipe != fields.get('recipe')
               for k in names if fields.get(k) not in (None, '', 'none')]
    if foreign:
        out.append(f'the record is recipe {fields.get("recipe")} and also carries {foreign}, '
                   f'the thresholds of another recipe')
    out += seed_separation_problems(fields)
    if conformal and not any(f'carries no' in p for p in out):
        out += conformal_problems(fields)
    for k in THRESHOLD_FIELDS[RECIPE]:
        if fields.get(k) in (None, '', 'none'):
            continue
        try:
            finite = math.isfinite(float(fields[k]))
        except ValueError:
            finite = False
        if not finite:
            out.append(f'{k}={fields[k]} is not a finite number')
    counts = ('clients', 'rounds') + (('num_classes',) if is_observation_record(fields) else ())
    for k in counts:
        try:
            positive = int(fields.get(k, '')) > 0
        except ValueError:
            positive = False
        if not positive:
            out.append(f'{k}={fields.get(k)} is not a positive count')
    # The reader applies the producer rule too. A record describing an intervening run is
    # one the recipe refuses to write, and reading it would accept by another route what
    # writing it refuses.
    if is_observation_record(fields) and fields.get('feedback') not in (None, '', 'none'):
        if fields['feedback'] != 'observational':
            out.append(f'feedback={fields["feedback"]} is not an observational producer, and '
                       f'a calibration record is set by one')
    if fields.get('scope') not in (None, '', 'none'):
        try:
            scope = json.loads(fields['scope'])
        except ValueError:
            scope = None
        if not isinstance(scope, dict) or not scope:
            out.append('the scope does not parse as a configuration')
    return out


def select_validated(path):
    """
    The calibration an evaluation may use: the last `status=validated` record in the file,
    as one record, with every required field and finite thresholds. Returns its fields, or
    None with a reason. Anything else, including the two-line threshold format, a
    development calibration and a record missing either threshold, is not usable.
    """
    p = Path(path)
    if not p.is_file():
        return None, f'{path} does not exist'
    lines = [l.strip() for l in p.read_text().splitlines() if l.strip()]
    records = [l for l in lines if l.startswith('calibration ')]
    if not records:
        if any(l[:1].isdigit() for l in lines):
            return None, (f'{path} holds only the superseded two-line format, which cannot be read '
                          f'as one record; recalibrate with the current set_alarm_k.py')
        return None, f'{path} carries no calibration record'
    # Parsed first, and selected on the parsed status, so a value carrying the text
    # `status=validated` cannot promote a development record.
    usable = []
    for line in records:
        try:
            fields = parse_record(line)
        except RecordFieldError:
            continue
        if fields.get('status') == VALIDATED:
            usable.append(fields)
    if not usable:
        return None, (f'{path} holds {len(records)} calibration record(s) but none that '
                      f'parses with status=validated; a development or pooled-only '
                      f'calibration is not usable, and a record with a repeated field '
                      f'cannot be read')
    fields = usable[-1]
    problems = record_problems(fields)
    if problems:
        return None, '; '.join(problems)
    # The recorded identity is checked against the components rather than taken on trust.
    # A record whose components do not reproduce its base says nothing about which
    # procedure set it. A lifecycle record carries that pipeline's identity instead and is
    # read without this check.
    if not is_observation_record(fields):
        return fields, ''
    stored, why = record_identity(p, fields['base'])
    if stored is None:
        return None, why
    components, digest = stored
    why = observation_record_problems(fields, components, digest)
    if why:
        return None, why
    fields['components'] = components
    return fields, ''


def observation_record_problems(fields, components, digest=None):
    """What the reader requires of an observation record beyond its fields, or ''.

    One function, called by `select_validated` on what it read and by the writer on what it
    is about to append, so the two cannot disagree about what is readable.
    """
    if not isinstance(components, dict) or not components:
        return ('the record stores no identity components, so its base is a string nothing '
                'checked against the runs that set it')
    if digest is None:
        digest = _components_digest(components)
    if digest != fields['base']:
        return (f'the stored identity components digest to {digest}, not to the '
                f'record\'s base {fields["base"]}')
    try:
        scope_identity = json.loads(fields['scope']).get('observation_procedure_identity')
    except ValueError:
        scope_identity = None
    if scope_identity != fields['base']:
        return (f'the record\'s scope names procedure {scope_identity} and its base is '
                f'{fields["base"]}; the two are the same thing')
    design = components.get('design')
    if not isinstance(design, dict) or not design:
        return 'the components the record stores carry no design block'
    declared = design.get('num_classes')
    # As recorded, not as compared: an integer 8 and a float 8.0 are equal in Python and
    # different as text, so comparing values would accept a pair the reader refuses. A design
    # with no class count at all is refused rather than passed over.
    if isinstance(declared, bool) or not isinstance(declared, int) or declared <= 0:
        return (f'the design the record stores declares num_classes={declared!r}, which is '
                f'not a positive whole number')
    if str(declared) != str(fields.get('num_classes')):
        return (f'the record says num_classes={fields.get("num_classes")} and the '
                f'design it stores declares {declared}')
    return ''


def seed_separation_problems(fields):
    """Calibration seeds and reserved control seeds must be provably disjoint.

    Recording the reserved seeds without enforcing the separation changes nothing: the
    held-out controls are what turn the calibrated floor into a false-alarm rate, and a
    seed that did both would not be held out."""
    def parse(name):
        raw = fields.get(name)
        if raw in (None, '', 'none'):
            return None
        try:
            return {int(s) for s in str(raw).split(',') if s.strip()}
        except ValueError:
            return 'unparsed'
    calibration, reserved = parse('seeds'), parse('reserved')
    if calibration == 'unparsed' or reserved == 'unparsed':
        return ['the record carries a seed list that does not parse']
    if calibration is None or reserved is None:
        return []
    overlap = sorted(calibration & reserved)
    return [f'seeds {overlap} are declared both as calibration inputs and as reserved controls'] if overlap else []


def bind_record(fields, args):
    """The declarations a consumer makes against the record: any it gives must match."""
    out = []
    for name, value in (('base', args.base), ('partition', args.partition),
                        ('clients', args.clients), ('rounds', args.rounds), ('seeds', args.seeds)):
        if value not in (None, '') and str(fields.get(name)) != str(value):
            out.append(f'{name}: the calibration was set under {fields.get(name)}, this run declares {value}')
    return out


# ------------------------------------------------------------------ the command
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='*')
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--output', default='alarm_k.txt', metavar='FILE',
                    help='append the complete calibration record here with --write '
                         '(default: alarm_k.txt); use a separate file per comparison scope')
    ap.add_argument('--base', default=os.environ.get('BASE_ID'),
                    help='the candidate base identity every run must carry (default: $BASE_ID)')
    ap.add_argument('--code', help='the candidate code identity, which includes the scenario config')
    ap.add_argument('--seeds', help='the declared calibration seeds, comma separated')
    ap.add_argument('--reserved-seeds', help='seeds held back for control evaluation')
    ap.add_argument('--expect', type=int, help='expected number of runs (default: the declared seed count)')
    # Derived from the runs. Giving one is a declaration checked against them; omitting it
    # is not a waiver, because the runs still set the field.
    ap.add_argument('--partition', help='optional check: the partition mode the runs must carry')
    ap.add_argument('--rounds', type=int, help='optional check: the server-round horizon the runs must carry')
    ap.add_argument('--clients', type=int, help='optional check: the client count the runs must carry')
    ap.add_argument('--allow-missing-local', action='store_true',
                    help='record a pooled-only development calibration, which no evaluation may use')
    ap.add_argument('--read', metavar='FILE',
                    help='print the usable calibration as "alarm_k alarm_k_local base partition '
                         'clients rounds", or exit non-zero with the reason; --base, --partition, '
                         '--clients, --rounds and --seeds given with it are checked against it')
    ap.add_argument('--alpha', type=float,
                    help='procedure version 2: the level of the conformal threshold; required for '
                         'runs under the regional tests, whose record sets alarm_tau')
    ap.add_argument('--skip-checks', action='store_true',
                    help='print the thresholds of any runs without the checks, for inspecting runs; '
                         'cannot be written, because an inspection is not a calibration')
    args = ap.parse_args(argv)
    runs = [Path(a) for a in args.runs]

    if args.read:
        fields, why = select_validated(args.read)
        if fields is None:
            print(why, file=sys.stderr)
            return 4
        problems = bind_record(fields, args)
        for p in problems:
            print(f'  ! {p}', file=sys.stderr)
        if problems:
            print(f'calibration refused for this use: {len(problems)} binding check(s) failed',
                  file=sys.stderr)
            return 4
        names = (('alarm_tau',) if fields.get('recipe') == RECIPE_CONFORMAL
                 else ('alarm_k', 'alarm_k_local'))
        print(' '.join(fields.get(k, 'none') for k in
                       names + ('base', 'partition', 'clients', 'rounds')))
        return 0

    if args.skip_checks:
        if args.write:
            print('inspection refused: --skip-checks cannot write. An unvalidated reading must '
                  'not become a calibration record; drop --write, or run the checks.', file=sys.stderr)
            return 2
        print(f'input checks skipped: this is an {INSPECTION}, not a calibration', file=sys.stderr)
        zmax, localmax, detail = thresholds(runs, within_horizon=False)
        if not np.isfinite(zmax):
            print('no pooled z found', file=sys.stderr)
            return 1
        for name, m, lm in detail:
            print(f'{name}: max pooled z {m:.2f}, max single-client z '
                  + (f'{lm:.2f}' if np.isfinite(lm) else 'none'), file=sys.stderr)
        print(round(zmax + MARGIN, 2))
        print(round(localmax + MARGIN, 2) if np.isfinite(localmax) else 'none')
        return 0

    problems, local_missing, scope, derived = check_inputs(runs, args)
    if derived.get('regional'):
        return _write_conformal(runs, args, problems, scope, derived)
    status = VALIDATED
    if local_missing and not args.allow_missing_local:
        problems.extend(local_missing)
        problems.append('branches: incomplete without the local half of the rule, which the '
                        'arrival runs use. --allow-missing-local records a pooled-only '
                        'development calibration instead.')
    elif local_missing:
        status = DEVELOPMENT
        for p in local_missing:
            print(f'  ~ {p}', file=sys.stderr)
    if scope is not None and any(ch.isspace() for ch in scope_token(scope)):
        problems.append('scope: a configuration value contains whitespace and cannot be recorded '
                        'as one token')
    for p in problems:
        print(f'  ! {p}', file=sys.stderr)
    if problems:
        print(f'calibration refused: {len(problems)} input check(s) failed', file=sys.stderr)
        return 2

    zmax, localmax, detail = thresholds(runs)
    if not np.isfinite(zmax):
        print('no pooled z found in the declared horizon', file=sys.stderr)
        return 1
    k = round(zmax + MARGIN, 2)
    k_local = round(localmax + MARGIN, 2) if np.isfinite(localmax) else None
    if k_local is None:
        status = DEVELOPMENT
    for name, m, lm in detail:
        print(f'{name}: max pooled z {m:.2f}, max single-client z '
              + (f'{lm:.2f}' if np.isfinite(lm) else 'none'), file=sys.stderr)
    print(k)
    print(k_local if k_local is not None else 'none')
    if args.write:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        # The components first: a record whose identity file is missing is refused, so
        # writing the line first would leave an unusable record if this failed. One file per
        # base, so appending a second calibration cannot take the first one's away.
        try:
            line = record_line(status, k, k_local, args, zmax, localmax, detail, scope,
                               None, derived)
        except RecordFieldError as exc:
            print(f'  ! {exc}', file=sys.stderr)
            print('calibration refused: the record it would write cannot be read back',
                  file=sys.stderr)
            return 2
        # The line the reader would get back, before either file is touched. A record the
        # reader refuses is worse than none: appended, it becomes the selected one and
        # hides the usable calibration above it. Only a record claiming to be validated is
        # held to this: a development calibration is written precisely so that the reader
        # refuses it, and `select_validated` passes over it to the last validated line
        # rather than stopping there.
        unreadable = []
        if status == VALIDATED:
            proposed = parse_record(line)
            unreadable = record_problems(proposed)
            if not unreadable and derived.get('observation'):
                why = observation_record_problems(proposed, derived['components'])
                unreadable = [why] if why else []
        if unreadable:
            for p in unreadable:
                print(f'  ! {p}', file=sys.stderr)
            print('calibration refused: the record it would write cannot be read back',
                  file=sys.stderr)
            return 2
        if derived.get('observation'):
            identity_path(output, args.base).write_text(
                json.dumps(derived['components'], indent=2) + '\n')
        # A record file whose last write was truncated does not end in a newline, and
        # appending to it would put two records on one physical line, which the reader
        # refuses as a repeated field, losing both calibrations.
        existing = output.read_text() if output.is_file() else ''
        separator = '\n' if existing and not existing.endswith('\n') else ''
        if separator:
            print(f'{output} did not end in a newline; the new record starts on its own line',
                  file=sys.stderr)
        with output.open('a') as fh:
            fh.write(separator + line + '\n')
        if status == DEVELOPMENT:
            print(f'written with status={DEVELOPMENT}: no arrival or control run may use it',
                  file=sys.stderr)
    return 0


def _write_conformal(runs, args, problems, scope, derived):
    """Procedure version 2: the conformal threshold from the runs' stream scores."""
    import regional_evidence
    if args.alpha is None:
        problems.append('declarations: runs under the regional tests are calibrated by the '
                        'conformal recipe, which requires --alpha')
    if scope is not None and any(ch.isspace() for ch in scope_token(scope)):
        problems.append('scope: a configuration value contains whitespace and cannot be recorded '
                        'as one token')
    scored = [] if problems else stream_scores(runs)
    if not problems:
        try:
            tau, rank = regional_evidence.conformal_threshold([v for _, v in scored], args.alpha)
        except ValueError as exc:
            problems.append(f'level: {exc}')
    for p in problems:
        print(f'  ! {p}', file=sys.stderr)
    if problems:
        print(f'calibration refused: {len(problems)} input check(s) failed', file=sys.stderr)
        return 2
    for name, v in scored:
        print(f'{name}: stream score log10 p {v:.4f}', file=sys.stderr)
    print(f'alarm_tau {format_score(tau)} (rank {rank} of {len(scored)}; bound '
          f'{rank / (len(scored) + 1):.4f} at alpha {args.alpha})')
    if not args.write:
        return 0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        line = conformal_record_line(VALIDATED, tau, rank, args.alpha, scored, args, scope, derived)
    except RecordFieldError as exc:
        print(f'  ! {exc}', file=sys.stderr)
        print('calibration refused: the record it would write cannot be read back', file=sys.stderr)
        return 2
    proposed = parse_record(line)
    unreadable = record_problems(proposed)
    if not unreadable and derived.get('observation'):
        why = observation_record_problems(proposed, derived['components'])
        unreadable = [why] if why else []
    if unreadable:
        for p in unreadable:
            print(f'  ! {p}', file=sys.stderr)
        print('calibration refused: the record it would write cannot be read back', file=sys.stderr)
        return 2
    if derived.get('observation'):
        identity_path(output, args.base).write_text(json.dumps(derived['components'], indent=2) + '\n')
    existing = output.read_text() if output.is_file() else ''
    separator = '\n' if existing and not existing.endswith('\n') else ''
    with output.open('a') as fh:
        fh.write(separator + line + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
