"""Whether a calibration record and a run are compatible.

This module decides what may be compared. It computes nothing a run consumes: no label is
drawn differently, no threshold takes another value and no row changes role because of
anything written here. That is why it sits outside `PROCEDURE_CODE_FILES` and inside
`VERIFICATION_CODE_FILES`, and why editing it moves a run's `verification_identity` and
leaves its `procedure_identity` alone.

A record and a run are compatible when their identity components agree on
`observation_identity.COMPATIBILITY_COMPONENTS`: the anchor, the corpus, the design, the
runtime, the test population and the procedure version. The source code hashes inside the
procedure identity are provenance: both identities are recorded and a difference in the
source alone is never a refusal. The configuration scope is compared key by key.

Every run records the verification identity beside the procedure identity, so a change
to the checker is visible in the provenance without invalidating artefacts it could not
have affected.
"""
import json

import numpy as np

# The one scope difference a consumer may carry: the
# region-balanced periodic control reading a record derived under the method arm.
#
# The control's alarms direct no draw, open no episode and select no investigation region,
# so its thresholds are diagnostic. `tests/test_protocol_fixtures.py` establishes that by
# measurement rather than by reading: vary the alarm input with traffic, scores, flagged
# shares and the RNG held fixed, and the control's ledger, sessions, episodes, watches and
# records do not move. Holding the thresholds at the method's removes one source of
# difference between the arms without changing what the control does.
#
# It does NOT make the two arms' false-alarm rates equal. They acquire different evidence,
# so their monitors see different traffic and their detectors are built from different
# labels; a shared threshold removes a reason for the rates to differ, not the difference.
#
# The permission is one-directional and stays narrow. The method's threshold decides when
# its sessions open, so it has to be derived under the method's own procedure: a record
# from the control is refused by the method arm. Every other field of the scope still has
# to match exactly, so this is a named pair of key and values: it admits `schedule`
# against `alarm` and no other trigger.
PERMITTED_SCOPE_DIFFERENCE = {
    'annotation.trigger': ('alarm', 'schedule'),
    'annotation.sessions.trigger': ('alarm', 'schedule'),
}


# The observational producer's permission. A record
# derived by an observational producer may be read by a run under a different session
# ceiling. The producer reveals no label, so its ledgers stay empty and the ceiling never
# acts on it: the thresholds it sets cannot depend on the ceiling. The permission is keyed
# on the record's own `feedback`, so a record from an intervening run, whose acquisition
# the ceiling did shape, is still refused.
#
# It extends to the allocation and replay settings for the same reason: an observational producer reveals no label, so it has no session draw to
# divide or taper and no scarce-class label to replay.
CEILING_KEY = 'annotation.sessions.ceiling'
OBSERVATIONAL_KEYS = {CEILING_KEY: int, 'annotation.sessions.allocation': str, 'annotation.replay': bool}


def ceiling_permitted(record, key, in_record, in_run):
    """Whether a record may be read across a difference at `key`: only a record from an
    observational producer, only at the keys above, and only between values of the key's
    own type."""
    kind = OBSERVATIONAL_KEYS.get(key)
    return (kind is not None and record.get('feedback') == 'observational'
            and type(in_record) is kind and type(in_run) is kind)


def validate_calibration(record, cfg, components):
    """Steps 6 and 7 of the entry sequence: the record is valid on its own terms, and its
    scope is this run's.

    `components` are this run's identity components. The record's stored components must
    agree with them on `COMPATIBILITY_COMPONENTS`, and the procedure identity inside the
    scope is not compared as a string, since it also digests the source code.

    Returns the permitted scope differences it accepted, empty where the scope matched
    exactly, so a run can record in its own provenance that it read a record derived under
    another arm rather than leaving that to be inferred.
    """
    from observation_identity import compatibility_problems
    from set_alarm_k import calibration_scope, record_problems, scope_diff
    if record_problems(record):
        raise ValueError('incomplete calibration record')
    require_observation_record(record)
    problems = compatibility_problems(record.get('components'), components)
    if problems:
        raise ValueError('the calibration record is not compatible with this run: '
                         + '; '.join(problems))
    permitted = []
    for key, in_record, in_run in scope_diff(json.loads(record['scope']), calibration_scope(cfg)):
        if key == 'observation_procedure_identity':
            continue
        if (PERMITTED_SCOPE_DIFFERENCE.get(key) == (in_record, in_run)
                or ceiling_permitted(record, key, in_record, in_run)):
            permitted.append({'key': key, 'record': in_record, 'run': in_run})
            continue
        raise ValueError(
            f'procedure scope differs at {key}: record {in_record!r}, run {in_run!r}')
    from set_alarm_k import is_regional, threshold_problems
    problems = threshold_problems(record, regional=is_regional(cfg))
    if problems:
        raise ValueError(problems[0])
    return permitted


# ------------------------------------------------------------------ declared transfer
# A consumer may read a record derived
# under another corpus design when it declares, before it runs, exactly which differences
# it is carrying. The declaration is checked at both levels: the identity components that
# make up the procedure identity, and the configuration scope.
#
# This lives here with the rest of what decides comparability, so declaring a transfer
# moves a run's `verification_identity` and leaves its `procedure_identity` alone.
TRANSFER_FIELDS = ('source_record', 'source_record_digest', 'source_base',
                   'source_components', 'target_design', 'permitted_identity',
                   'permitted_scope', 'thresholds', 'seed_roles', 'execution', 'criteria',
                   'declared')

# The fields of a record that identify the calibration itself rather than the procedure it
# was set under. `source_record` is the producing runs' directory names, which is not
# unique: two calibrations of one procedure can carry the same names, the same base and
# the same components and still be different calibrations. The declaration therefore binds to a digest of the
# whole selected record, and `source_record` stays as the readable half.
RECORD_DIGEST_FIELDS = ('status', 'recipe', 'alarm_k', 'alarm_k_local', 'base', 'partition',
                        'clients', 'rounds', 'condition', 'num_classes', 'feedback', 'seeds',
                        'reserved', 'config', 'pooled_max', 'local_max', 'runs', 'date',
                        'scope',
                        # procedure version 2's conformal record
                        'alarm_tau', 'alpha', 'rank', 'k', 'achieved', 'stream_scores')


def record_digest(record):
    """One calibration, as a digest of the record that carries it.

    Every field of the line except the components the reader attaches, so two calibrations
    that differ anywhere, including in their date, are different records.
    """
    import hashlib
    body = {k: record[k] for k in RECORD_DIGEST_FIELDS if k in record}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

# The only identity component a declaration may name. The anchor is the historical export,
# `code` is the pinned implementation, `corpus` is the arrays themselves, `runtime` is the
# library versions and `test_population` is what the common test set means: a difference in
# any of them is a different procedure, not a transferable one, and naming it does not make
# it transferable.
PERMITTED_IDENTITY_COMPONENT = 'design'

# Which configuration keys each design field sets, read off
# `observation_protocol.configuration`. A scope difference may be permitted only where a
# permitted design difference explains it, so this table bounds `permitted_scope` rather
# than leaving it a free list of keys.
#
# `ownership`, `history`, `schema` and `features` set nothing in the configuration: they
# decide which rows a client holds and where its history comes from, so they change the
# corpus and the identity while leaving the scope alone. These are the differences a
# transfer carries, and an empty tuple here records that they set no key.
#
# The keys are exactly the fields of the `design` component, which is
# `observation_identity.DESIGN_KEYS` and the client count. Only those can appear in a
# component difference, so only those can be named in `permitted_identity` and only those
# can license a scope key. `budget_per_client`, the two drain settings and the optional
# `run_cap` size acquisition and are in the configuration, but they are not design identity
# fields, so a corpus that moved one would present a scope difference no identity
# difference explains and the transfer would refuse it.
# `tests/test_observation_transfer.py` derives this table from `configuration` itself
# rather than trusting this reading of it.
SCOPE_KEYS_OF_DESIGN_FIELD = {
    'ownership': (),
    'history': (),
    'schema': (),
    'features': (),
    'subset_percent': ('train_size_pct',),
    'num_classes': ('num_classes',),
    'clients': ('num_clients',),
    'final_round': ('num_rounds', 'annotation.stream.post_stream_rounds'),
    'window_size': ('annotation.stream.window_size', 'annotation.total_budget'),
    'observation_intervals': ('annotation.stream.monitoring_rounds', 'annotation.total_budget',
                              'annotation.stream.post_stream_rounds'),
    'initial_training_rounds': ('annotation.stream.initial_training_rounds',
                                'annotation.stream.post_stream_rounds'),
    'label_release_lag': ('annotation.label_release_lag',),
    'initial_classes': ('config_fit.adaptive_fedavg.initial_selected_classes',),
}

# Named for the refusal message. None of these appears in the table above, so each is
# already unreachable; naming them turns "no design field explains it" into "this can
# never be declared".
NEVER_PERMITTED_SCOPE_KEYS = ('execution_backend', 'concurrent_clients',
                              'annotation.trigger', 'annotation.sessions.trigger',
                              'annotation.arm')


def require_observation_record(record):
    """An observation run consumes an observation calibration, with what one carries.

    `set_alarm_k.is_observation_record` decides strictness from the procedure identity in a
    record's scope, so a record with that key removed would not be checked against its
    stored components. On the exact-match path step 5 compares the base with this run's
    identity; under a transfer the identity is compared component by component, and the
    scope comparison passes over that key. Requiring the record to be an observation one,
    with its fields and with components that reproduce its base, covers both paths.
    """
    from observation_identity import components_digest
    from set_alarm_k import OBSERVATION_RECORD, is_observation_record
    if not is_observation_record(record):
        raise TransferError(
            'the record carries no observation procedure identity in its scope, so it is '
            'not an observation calibration and an observation run may not consume it')
    missing = [k for k in OBSERVATION_RECORD if record.get(k) in (None, '', 'none')]
    if missing:
        raise TransferError('the record carries no ' + ', '.join(missing))
    components = record.get('components')
    if not components:
        raise TransferError(
            'the record stores no identity components, so its base is a string nothing '
            'checked against the runs that set it')
    digest = components_digest(components)
    if digest != record['base']:
        raise TransferError(
            f'the record stores components that digest to {digest}, not to its base '
            f'{record["base"]}')
    try:
        scope_identity = json.loads(record['scope']).get('observation_procedure_identity')
    except ValueError:
        scope_identity = None
    if scope_identity != record['base']:
        raise TransferError(
            f'the record\'s scope names procedure {scope_identity} and its base is '
            f'{record["base"]}; the two are the same thing')


class TransferError(ValueError):
    """A declared transfer that does not hold. Refused like any other scope mismatch."""


def load_transfer(path):
    """Read a declaration, with the shape checked before anything is compared against it."""
    from pathlib import Path
    try:
        declaration = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise TransferError(f'{path}: the transfer declaration does not read, {exc}') from None
    if not isinstance(declaration, dict):
        raise TransferError(f'{path}: the transfer declaration is not an object')
    missing = [k for k in TRANSFER_FIELDS if k not in declaration]
    if missing:
        raise TransferError(f'{path}: the transfer declaration carries no ' + ', '.join(missing))
    for key in ('permitted_identity', 'permitted_scope'):
        if not isinstance(declaration[key], list):
            raise TransferError(f'{path}: {key} is not a list')
    return declaration


def component_diff(source, target):
    """(name, source value, target value) wherever two sets of identity components differ.

    Component by component, and within `design` field by field, so a declaration names the
    one design field that moved rather than the whole design block.
    """
    out = []
    for name in sorted(set(source) | set(target)):
        have, want = source.get(name, '<absent>'), target.get(name, '<absent>')
        if have == want:
            continue
        if name == PERMITTED_IDENTITY_COMPONENT and isinstance(have, dict) and isinstance(want, dict):
            for field in sorted(set(have) | set(want)):
                a, b = have.get(field, '<absent>'), want.get(field, '<absent>')
                if a != b:
                    out.append((f'{name}.{field}', a, b))
        else:
            out.append((name, have, want))
    return out


def _named(entries, *keys):
    """A declaration's permitted list, keyed by (name, source, target) for exact matching."""
    out = {}
    for entry in entries:
        if not isinstance(entry, dict) or any(k not in entry for k in keys):
            raise TransferError(f'a permitted difference must name {", ".join(keys)}: {entry!r}')
        out[(str(entry[keys[0]]), json.dumps(entry['source'], sort_keys=True),
             json.dumps(entry['target'], sort_keys=True))] = entry
    return out


def verify_transfer(declaration, record, cfg, components, identity):
    """Step 5 of the entry sequence under a declaration, and steps 6 and 7 with it.

    Returns what the run records as `transfer.json`: the declaration, both computed
    differences, and the record it read. Raises `TransferError` with the first thing that
    does not hold, so a refusal names the component or key rather than the file.

    `components` and `identity` are this run's, from `procedure_identity`.
    """
    from set_alarm_k import (OBSERVATION_RECORD, calibration_scope, is_observation_record,
                             record_problems, scope_diff)
    from observation_identity import components_digest

    # The record on its own terms, as the exact-match path checks it.
    if record_problems(record):
        raise TransferError('incomplete calibration record')
    from set_alarm_k import is_regional, threshold_problems
    problems = threshold_problems(record, regional=is_regional(cfg))
    if problems:
        raise TransferError(problems[0])

    # An observation run consumes an observation record, with its fields and with the
    # components its producing runs wrote, verified by the reader. The scope comparison
    # below skips the procedure identity key, so this is what ties the record to its
    # components when the identity key is absent from its scope.
    require_observation_record(record)

    # The declaration is about this record, and its stored components are that record's.
    declared_digest = str(declaration['source_record_digest'])
    actual_digest = record_digest(record)
    if declared_digest != actual_digest:
        raise TransferError(
            f'the declaration was made for the calibration {declared_digest}, and the '
            f'record given is {actual_digest}; a base and a set of components identify a '
            f'procedure, not one of the calibrations set under it')
    if str(declaration['source_record']) != str(record.get('runs')):
        raise TransferError(
            f'the declaration transfers from {declaration["source_record"]!r}, and the '
            f'record given was set by {record.get("runs")!r}')
    if str(declaration['source_base']) != str(record['base']):
        raise TransferError(
            f'the declaration names source base {declaration["source_base"]}, the record '
            f'carries {record["base"]}')
    source_digest = components_digest(declaration['source_components'])
    if source_digest != record['base']:
        raise TransferError(
            f'the declared source components digest to {source_digest}, not to the '
            f'record\'s base {record["base"]}')
    if declaration['source_components'] != record.get('components'):
        raise TransferError(
            'the declared source components are not the components the record stores')

    # Every declared permission is bounded before anything is compared, used or not, so an
    # unused permission cannot name a field that does not exist, or a scope key that
    # nothing may transfer.
    permitted_identity = _named(declaration['permitted_identity'], 'component')
    permitted_scope = _named(declaration['permitted_scope'], 'key')
    for name in {key[0] for key in permitted_identity}:
        component, _, field = name.partition('.')
        if component != PERMITTED_IDENTITY_COMPONENT or not field:
            raise TransferError(
                f'{name} cannot be transferred: only {PERMITTED_IDENTITY_COMPONENT} fields '
                f'may be declared, and a difference in the anchor, the corpus, the runtime, '
                f'the test population or the procedure version is another procedure')
        if field not in SCOPE_KEYS_OF_DESIGN_FIELD:
            raise TransferError(
                f'{name} is not a design field; the design carries '
                f'{sorted(SCOPE_KEYS_OF_DESIGN_FIELD)}')
    transferable = {key for keys in SCOPE_KEYS_OF_DESIGN_FIELD.values() for key in keys}
    for key in {k[0] for k in permitted_scope}:
        if key in NEVER_PERMITTED_SCOPE_KEYS:
            raise TransferError(
                f'{key} cannot be transferred by declaring it: the execution settings, the '
                f'acquisition policy and the sharing arm must match the source record')
        if key not in transferable:
            # Checked for every permission, used or not.
            raise TransferError(
                f'{key} is not a configuration key any design field sets, so no declaration '
                f'can permit it; the transferable keys are {sorted(transferable)}')

    # 1. Identity components. Every difference is named, and a named difference that does
    #    not exist is reported rather than refused. The source code is provenance: its
    #    hashes are recorded in both identities and are not compared.
    differences, matched = [], set()
    for name, source, target in component_diff(declaration['source_components'], components):
        if name == 'code':
            continue
        key = (name, json.dumps(source, sort_keys=True), json.dumps(target, sort_keys=True))
        if key not in permitted_identity:
            raise TransferError(
                f'identity differs at {name} and the declaration does not permit it: '
                f'source {source!r}, this run {target!r}')
        matched.add(key)
        differences.append({'component': name, 'source': source, 'target': target})
    unused_identity = [permitted_identity[k] for k in permitted_identity if k not in matched]

    # The target design is this run's, so a declaration cannot describe a corpus it is not
    # being used on.
    if declaration['target_design'] != components.get(PERMITTED_IDENTITY_COMPONENT):
        raise TransferError('the declared target design is not this run\'s design')

    # 2. Configuration scope. The procedure identity is compared through step 1 rather than
    #    as a string, so it is expected to differ and is not named again here.
    # Authority comes from the differences that are actually there, not from the
    # declaration's list, so an unused permission licenses no configuration change.
    licensed = set()
    for name, _, _ in matched:
        licensed.update(SCOPE_KEYS_OF_DESIGN_FIELD[name.split('.', 1)[1]])
    scope_differences, scope_matched, scope_permissions = [], set(), []
    for key, in_record, in_run in scope_diff(json.loads(record['scope']), calibration_scope(cfg)):
        if key == 'observation_procedure_identity':
            continue
        if PERMITTED_SCOPE_DIFFERENCE.get(key) == (in_record, in_run):
            scope_permissions.append({'key': key, 'record': in_record, 'run': in_run})
            continue
        named = (key, json.dumps(in_record, sort_keys=True), json.dumps(in_run, sort_keys=True))
        if named not in permitted_scope:
            raise TransferError(
                f'procedure scope differs at {key} and the declaration does not permit it: '
                f'record {in_record!r}, run {in_run!r}')
        if key not in licensed:
            raise TransferError(
                f'{key} is declared but no design difference this run actually carries '
                f'sets it; the differences here set {sorted(licensed)}')
        scope_matched.add(named)
        scope_differences.append({'key': key, 'source': in_record, 'target': in_run})
    unused_scope = [permitted_scope[k] for k in permitted_scope if k not in scope_matched]

    # 3. The thresholds, the seed roles and the execution settings are the record's.
    from set_alarm_k import THRESHOLD_FIELDS
    for name in THRESHOLD_FIELDS[record['recipe']]:
        if name not in declaration['thresholds']:
            raise TransferError(f'the declaration carries no {name}, which the record sets')
        if float(declaration['thresholds'][name]) != float(record[name]):
            raise TransferError(
                f'the declaration carries {name}={declaration["thresholds"][name]}, the '
                f'record {record[name]}')
    roles = declaration['seed_roles']
    for name, field in (('calibration', 'seeds'), ('reserved', 'reserved')):
        declared = sorted(int(s) for s in roles.get(name, []))
        carried = sorted(int(s) for s in str(record.get(field, '')).split(',') if s.strip())
        if declared != carried:
            raise TransferError(
                f'the declaration gives {name} seeds {declared}, the record {carried}')
    execution = {k: cfg[k] for k in ('execution_backend', 'concurrent_clients') if k in cfg}
    if dict(declaration['execution']) != execution:
        raise TransferError(
            f'the declaration was made for execution {declaration["execution"]}, this run '
            f'is {execution}')

    return {'declaration': declaration, 'source_base': record['base'],
            'target_base': identity, 'identity_differences': differences,
            'scope_differences': scope_differences,
            'scope_permissions': scope_permissions,
            # A permission that was declared and not needed is recorded, not refused: the
            # declaration is made before the run and may name a difference that this
            # target does not in the end have.
            'unused_identity_permissions': unused_identity,
            'unused_scope_permissions': unused_scope,
            'record': {k: v for k, v in record.items() if k != 'components'}}


def main(argv=None):
    """python calibration_compat.py digest RECORD_FILE

    Prints the digest of the calibration a consumer reads from RECORD_FILE, the value a
    consumer run is pinned to.
    """
    import sys
    from set_alarm_k import select_validated
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] != 'digest':
        print('usage: python calibration_compat.py digest RECORD_FILE', file=sys.stderr)
        return 2
    record, why = select_validated(args[1])
    if record is None:
        print(why, file=sys.stderr)
        return 4
    print(record_digest(record))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
