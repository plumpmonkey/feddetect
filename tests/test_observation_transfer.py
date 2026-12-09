"""The declared transfer and its two-level verifier.

A consumer may read a record derived
under another corpus design when it declares, before it runs, exactly which differences it
carries. The verifier checks both levels: the identity components that make up the
procedure identity, component by component and within `design` field by field, and the
configuration scope, key by key. Every difference at either level has to be named with its
exact source and target values, only `design` fields may be named, and a scope key may be
named only where a permitted design difference sets it.

Most of these run on components and records built here, because what is under test is the
verifier's decision and not the corpus that produced them. The last two are whole runs: a
record set on a stratified fixture, consumed by a re-owned one under a declaration, and
refused without it.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import calibration_compat as cc  # noqa: E402
import observation_identity as oi  # noqa: E402
import set_alarm_k as sk  # noqa: E402

pytestmark = pytest.mark.usefixtures('fixture_configuration')

SOURCE_DESIGN = {
    'schema': 2, 'subset_percent': 40, 'features': 46, 'num_classes': 8, 'clients': 10,
    'ownership': {'family': 'STRATIFIED'}, 'history': {'source': 'tape'},
    'initial_classes': [0, 1, 7], 'window_size': 600, 'observation_intervals': 6,
    'initial_training_rounds': 1, 'label_release_lag': 1, 'final_round': 9,
}
REOWNED = {'family': 'HALF_BENIGN', 'heavy': 0.9, 'skewed': {'0': 'even', '3': 'odd'}}
DRAWN = {'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]}


def components(**design_over):
    """One run's identity components, with the design fields a case varies."""
    return {'anchor': 'anchor0001',
            'code': {'client.py': 'c1', 'lifecycle.py': 'c2'},
            'corpus': {'x0.npy': 'h0', 'manifest.json': 'h1'},
            'design': {**SOURCE_DESIGN, **design_over},
            'runtime': {'tensorflow': '2.17.0'},
            'test_population': {'labels': 'export test_y.npy, inside the anchor'},
            'procedure_version': oi.PROCEDURE_VERSION}


def scope(**over):
    """A resolved configuration in the shape `calibration_scope` reduces."""
    cfg = {'random_seed': 42, 'data_path': '/somewhere', 'num_clients': 10, 'num_classes': 8,
           'num_rounds': 9, 'train_size_pct': 40, 'partition_mode': 'STRATIFIED',
           'execution_backend': 'serial_production_annotation_core', 'concurrent_clients': 1,
           'observation_procedure_identity': 'source-identity',
           'annotation': {'trigger': 'alarm', 'arm': 'local', 'total_budget': 3600,
                          'budget_per_client': 200, 'label_release_lag': 1,
                          'post_discovery_budget_per_client': 0,
                          'post_discovery_drain_rounds': 1,
                          'sessions': {'enabled': True, 'trigger': 'alarm'},
                          # procedure version 2's regional tests, which a conformal record calibrates
                          'evidence': {'rate_min_support': 25, 'mmd_min_support': 50,
                                       'mmd_min_window': 25, 'mmd_cap': 250,
                                       'mmd_permutations': 999},
                          'stream': {'window_size': 600, 'monitoring_rounds': 6,
                                     'initial_training_rounds': 1, 'post_stream_rounds': 2}},
           'config_fit': {'adaptive_fedavg': {'initial_selected_classes': [0, 1, 7]}}}
    for dotted, value in over.items():
        parts = dotted.split('__')
        target = cfg
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
    return cfg


def record(source_components, source_scope, runs='r42;r43;r44', **over):
    """A record as `select_validated` returns one: the components its runs wrote attached,
    digesting to its base, and a scope naming the same procedure."""
    base = oi.components_digest(source_components)
    scope = {**source_scope, 'observation_procedure_identity': base}
    # procedure version 2's conformal record of three producers, at the level three support
    return {'status': 'validated', 'recipe': 'conformal', 'alarm_tau': '-3.0', 'alpha': '0.25',
            'rank': '1', 'k': '3', 'achieved': '0.25', 'stream_scores': '-2.0,-2.5,-3.0',
            'base': base, 'partition': 'STRATIFIED',
            'clients': '10', 'rounds': '9', 'seeds': '42,43,44', 'reserved': '45,46,47',
            'runs': runs, 'condition': 'source-condition', 'num_classes': '8',
            'feedback': 'observational', 'components': source_components,
            'scope': sk.scope_token(sk.calibration_scope(scope)), **over}


def declaration(src, tgt, rec, identity=(), permitted_scope=(), **over):
    """A declaration for this record, with any field a case replaces. The parameters are
    named so that `source_components` and the rest stay available as overrides."""
    out = {'source_record': rec['runs'], 'source_record_digest': cc.record_digest(rec),
           'source_base': rec['base'],
           'source_components': src,
           'target_design': tgt['design'],
           'permitted_identity': list(identity), 'permitted_scope': list(permitted_scope),
           'thresholds': {'alarm_tau': -3.0},
           'seed_roles': {'calibration': [42, 43, 44], 'reserved': [45, 46, 47]},
           'execution': {'execution_backend': 'serial_production_annotation_core',
                         'concurrent_clients': 1},
           'criteria': {'declared_before_any_target_outcome': True,
                        'alarm_burden': 'reported per arm', 'coverage': 'reported per region',
                        'detection': 'confirmation round per arriving class'},
           'declared': '2000-01-03T12:00:00Z'}
    out.update(over)
    return out


def ownership_permission():
    return [{'component': 'design.ownership', 'source': SOURCE_DESIGN['ownership'], 'target': REOWNED},
            {'component': 'design.history', 'source': SOURCE_DESIGN['history'], 'target': DRAWN}]


# ------------------------------------------------------------------ the two levels
def test_a_transfer_that_differs_only_in_how_the_rows_are_owned_is_accepted():
    """Ownership and the history rule decide which rows a
    client holds, so they move the identity and leave the configuration alone: the scope
    matches exactly and the declaration carries two identity differences and no scope one."""
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    out = cc.verify_transfer(declaration(source, target, rec, ownership_permission()), rec,
                             scope(observation_procedure_identity='target-identity'),
                             target, 'target-identity')
    assert [d['component'] for d in out['identity_differences']] == ['design.history', 'design.ownership']
    assert out['scope_differences'] == []
    assert out['source_base'] == rec['base'] and out['target_base'] == 'target-identity'
    assert out['unused_identity_permissions'] == [] and out['unused_scope_permissions'] == []


def test_an_undeclared_identity_difference_is_refused():
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    # Only the ownership named, and the history rule moved as well.
    only_ownership = ownership_permission()[:1]
    with pytest.raises(cc.TransferError, match='identity differs at design.history'):
        cc.verify_transfer(declaration(source, target, rec, only_ownership), rec,
                           scope(observation_procedure_identity='t'), target, 't')


@pytest.mark.parametrize('component,over', [
    ('code', {'code': {'client.py': 'edited', 'lifecycle.py': 'c2'}}),
    ('anchor', {'anchor': 'another-export'}),
    ('corpus', {'corpus': {'x0.npy': 'different', 'manifest.json': 'h1'}}),
    ('runtime', {'runtime': {'tensorflow': '2.18.0'}}),
    ('test_population', {'test_population': {'labels': 'recovered subtypes'}}),
])
def test_only_design_fields_may_be_declared(component, over):
    """A difference in the anchor, the code, the corpus, the runtime or what the common
    test population means is another procedure, and naming it does not make it one study.
    The refusal is on the declaration, before any comparison,
    so declaring it is refused whether or not the difference is also present."""
    source = components()
    target = {**components(), **over}
    rec = record(source, scope())
    decl = declaration(source, target, rec,
                       [{'component': component, 'source': source[component],
                         'target': target[component]}])
    with pytest.raises(cc.TransferError, match='only design fields may be declared'):
        cc.verify_transfer(decl, rec, scope(observation_procedure_identity='t'), target, 't')


def test_a_difference_outside_design_is_refused_even_when_nothing_is_declared():
    """Undeclared, the same difference is refused for being undeclared rather than for
    being undeclarable. Both paths refuse; the message says which."""
    source = components()
    target = {**components(), 'corpus': {'x0.npy': 'different', 'manifest.json': 'h1'}}
    rec = record(source, scope())
    with pytest.raises(cc.TransferError, match='identity differs at corpus'):
        cc.verify_transfer(declaration(source, target, rec), rec,
                           scope(observation_procedure_identity='t'), target, 't')


def test_a_source_code_difference_alone_transfers_and_both_identities_are_recorded():
    """The source code hashes are provenance. A target whose code differs and whose
    compatibility components match reads the record, and the result names the record's
    procedure identity and the run's."""
    source = components()
    target = {**components(), 'code': {'client.py': 'edited', 'lifecycle.py': 'c2'}}
    rec = record(source, scope())
    out = cc.verify_transfer(declaration(source, target, rec), rec,
                             scope(observation_procedure_identity='t'), target, 't')
    assert out['identity_differences'] == []
    assert out['source_base'] == rec['base'] and out['target_base'] == 't'


@pytest.mark.parametrize('over', [
    {'procedure_version': oi.PROCEDURE_VERSION + 1},
    {'code': {'client.py': 'edited', 'lifecycle.py': 'c2'},
     'procedure_version': oi.PROCEDURE_VERSION + 1},
])
def test_a_procedure_version_difference_is_refused_with_or_without_a_code_difference(over):
    source = components()
    target = {**components(), **over}
    rec = record(source, scope())
    with pytest.raises(cc.TransferError, match='identity differs at procedure_version'):
        cc.verify_transfer(declaration(source, target, rec), rec,
                           scope(observation_procedure_identity='t'), target, 't')


def test_a_record_that_states_no_procedure_version_does_not_transfer():
    """A record whose components state no procedure version is refused: it has no stated
    compatibility."""
    source = {k: v for k, v in components().items() if k != 'procedure_version'}
    target = components()
    rec = record(source, scope())
    with pytest.raises(cc.TransferError, match='identity differs at procedure_version'):
        cc.verify_transfer(declaration(source, target, rec), rec,
                           scope(observation_procedure_identity='t'), target, 't')


def test_a_declaration_that_names_another_record_is_refused():
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    other = declaration(source, target, rec, ownership_permission(), source_record='r50;r51;r52')
    with pytest.raises(cc.TransferError, match='transfers from'):
        cc.verify_transfer(other, rec, scope(observation_procedure_identity='t'), target, 't')
    wrong_base = declaration(source, target, rec, ownership_permission(), source_base='f'*64)
    with pytest.raises(cc.TransferError, match='names source base'):
        cc.verify_transfer(wrong_base, rec, scope(observation_procedure_identity='t'), target, 't')
    # The stored components have to be the record's own, whatever their form.
    forged = declaration(source, target, rec, ownership_permission(),
                         source_components=components(subset_percent=25))
    with pytest.raises(cc.TransferError, match='declared source components digest to'):
        cc.verify_transfer(forged, rec, scope(observation_procedure_identity='t'), target, 't')


def test_a_declaration_for_another_target_design_is_refused():
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    decl = declaration(source, target, rec, ownership_permission(),
                       target_design=components(ownership=REOWNED)['design'])
    with pytest.raises(cc.TransferError, match='declared target design is not this run'):
        cc.verify_transfer(decl, rec, scope(observation_procedure_identity='t'), target, 't')


# ------------------------------------------------------------------ the scope level
def test_a_scope_difference_a_permitted_design_field_sets_is_accepted_when_declared():
    """A smaller window is a design difference, and it sets two configuration keys. Both
    are named with their exact values, and both are licensed by the design field."""
    source = components()
    target = components(ownership=REOWNED, history=DRAWN, window_size=400)
    rec = record(source, scope())
    run_scope = scope(observation_procedure_identity='t', annotation__stream__window_size=400,
                      annotation__total_budget=2400)
    decl = declaration(source, target, rec,
                       ownership_permission() + [{'component': 'design.window_size',
                                                  'source': 600, 'target': 400}],
                       [{'key': 'annotation.stream.window_size', 'source': 600, 'target': 400},
                        {'key': 'annotation.total_budget', 'source': 3600, 'target': 2400}])
    out = cc.verify_transfer(decl, rec, run_scope, target, 't')
    assert sorted(d['key'] for d in out['scope_differences']) == [
        'annotation.stream.window_size', 'annotation.total_budget']


def test_an_undeclared_scope_difference_is_refused():
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    run_scope = scope(observation_procedure_identity='t',
                      execution_backend='process_pool_production_annotation_core')
    with pytest.raises(cc.TransferError, match='scope differs at execution_backend'):
        cc.verify_transfer(declaration(source, target, rec, ownership_permission()), rec,
                           run_scope, target, 't')


@pytest.mark.parametrize('key,value', [
    ('execution_backend', 'process_pool_production_annotation_core'),
    ('concurrent_clients', 3),
])
def test_a_declared_execution_change_is_still_refused(key, value):
    """The execution settings, the acquisition policy and the sharing arm must match the
    source record and cannot be permitted by naming them."""
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    run_scope = scope(observation_procedure_identity='t', **{key: value})
    decl = declaration(source, target, rec, ownership_permission(),
                       [{'key': key, 'source': scope()[key], 'target': value}],
                       execution={'execution_backend': run_scope['execution_backend'],
                                  'concurrent_clients': run_scope['concurrent_clients']})
    with pytest.raises(cc.TransferError, match='cannot be transferred by declaring it'):
        cc.verify_transfer(decl, rec, run_scope, target, 't')


def test_a_scope_key_no_design_difference_here_sets_is_refused():
    """`permitted_scope` is bounded twice: the key must be one some design field sets, and
    the design difference that sets it must be one this run actually carries. `num_clients`
    is in the table, under `clients`, and this declaration carries only the ownership and
    the history rule, neither of which sets anything."""
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    run_scope = scope(observation_procedure_identity='t', num_clients=7)
    decl = declaration(source, target, rec, ownership_permission(),
                       [{'key': 'num_clients', 'source': 10, 'target': 7}])
    with pytest.raises(cc.TransferError, match='no design difference this run actually carries'):
        cc.verify_transfer(decl, rec, run_scope, target, 't')


def test_an_unused_identity_permission_licenses_nothing(tmp_path):
    """Authority to permit a scope key comes from the differences the run carries, not from
    the declaration's list: declaring a `design.window_size` change that this target does
    not have licenses no change to `annotation.total_budget`."""
    source = components()
    rec = record(source, scope())
    decl = declaration(source, source, rec,
                       [{'component': 'design.window_size', 'source': 600, 'target': 400}],
                       [{'key': 'annotation.total_budget', 'source': 3600, 'target': 9999}])
    run_scope = scope(observation_procedure_identity=rec['base'], annotation__total_budget=9999)
    with pytest.raises(cc.TransferError, match='no design difference this run actually carries'):
        cc.verify_transfer(decl, rec, run_scope, source, rec['base'])


def test_a_permission_naming_something_that_is_not_a_design_field_is_refused():
    """A permission's name is checked whether or not a difference matches it, so an unused
    `design.not_a_design_field` is refused."""
    source = components()
    rec = record(source, scope())
    decl = declaration(source, source, rec,
                       [{'component': 'design.not_a_design_field', 'source': 1, 'target': 2}])
    with pytest.raises(cc.TransferError, match='is not a design field'):
        cc.verify_transfer(decl, rec, scope(observation_procedure_identity=rec['base']),
                           source, rec['base'])


@pytest.mark.parametrize('key', ['not_a_scope_key', 'annotation.budget_per_client',
                                 'observation_procedure_identity'])
def test_an_unused_permission_may_not_name_a_key_outside_the_table(key):
    """The table is consulted for every declared scope permission, used or not, so an unused
    permission may name only a key some design field sets. `annotation.budget_per_client`
    is a real configuration key that no design field sets, and
    `observation_procedure_identity` is the one the transfer compares through the
    components instead."""
    source = components()
    rec = record(source, scope())
    decl = declaration(source, source, rec, (), [{'key': key, 'source': 'a', 'target': 'b'}])
    with pytest.raises(cc.TransferError, match='is not a configuration key any design field sets'):
        cc.verify_transfer(decl, rec, scope(observation_procedure_identity=rec['base']),
                           source, rec['base'])


@pytest.mark.parametrize('key', list(cc.NEVER_PERMITTED_SCOPE_KEYS))
def test_an_unused_permission_may_not_name_an_untransferable_key(key):
    """The forbidden list applies to every declared scope permission, so an unused
    permission naming the execution backend is refused."""
    source = components()
    rec = record(source, scope())
    decl = declaration(source, source, rec, (), [{'key': key, 'source': 'a', 'target': 'b'}])
    with pytest.raises(cc.TransferError, match='cannot be transferred by declaring it'):
        cc.verify_transfer(decl, rec, scope(observation_procedure_identity=rec['base']),
                           source, rec['base'])


def test_the_one_way_periodic_permission_still_applies_under_a_transfer():
    """The region-balanced control reading a record set under the method arm, which the
    exact-match path already allows, is not something the declaration has to name."""
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    run_scope = scope(observation_procedure_identity='t', annotation__trigger='schedule')
    run_scope['annotation']['sessions']['trigger'] = 'schedule'
    out = cc.verify_transfer(declaration(source, target, rec, ownership_permission()), rec,
                             run_scope, target, 't')
    assert sorted(p['key'] for p in out['scope_permissions']) == [
        'annotation.sessions.trigger', 'annotation.trigger']
    assert out['scope_differences'] == []


# ------------------------------------------- the consumer requires an observation record
def _stripped(rec):
    """A record with the marks of an observation calibration taken off it: the procedure
    identity out of its scope, the fields `condition`, `num_classes` and `feedback` gone,
    and no stored components."""
    scope = json.loads(rec['scope'])
    scope.pop('observation_procedure_identity', None)
    out = {k: v for k, v in rec.items() if k not in ('condition', 'num_classes', 'feedback',
                                                     'components')}
    out['scope'] = sk.scope_token(scope)
    return out


def test_a_stripped_record_is_still_read_but_no_observation_run_may_consume_it():
    """Taking the procedure identity out of a record's scope stops `select_validated`
    checking its components, and the scope comparison under a transfer passes over that
    key. The reader still reads such a record, and both consumer doors refuse it because
    it is not an observation record."""
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    stripped = _stripped(rec)
    assert not sk.is_observation_record(stripped)
    assert sk.record_problems(stripped) == [], 'the reader still reads a lifecycle-shaped record'
    with pytest.raises(cc.TransferError, match='not an observation calibration'):
        cc.verify_transfer(declaration(source, target, rec, ownership_permission()), stripped,
                           scope(observation_procedure_identity='t'), target, 't')
    with pytest.raises(cc.TransferError, match='not an observation calibration'):
        cc.validate_calibration(stripped, scope(observation_procedure_identity=rec['base']),
                                source)


@pytest.mark.parametrize('field', ['condition', 'num_classes', 'feedback'])
def test_a_record_missing_one_of_the_recipe_s_fields_is_refused_by_a_consumer(field):
    """An observation record's required fields are required of it wherever it is read, so
    `record_problems` refuses this before the consumer's own check reaches it."""
    source = components()
    rec = record(source, scope())
    rec.pop(field)
    assert [p for p in sk.record_problems(rec) if field in p]
    with pytest.raises(ValueError, match='incomplete calibration record'):
        cc.validate_calibration(rec, scope(observation_procedure_identity=rec['base']),
                                source)
    # And a record that keeps the field but empties it reaches the consumer's own check.
    rec[field] = 'none'
    with pytest.raises(ValueError):
        cc.validate_calibration(rec, scope(observation_procedure_identity=rec['base']),
                                source)


def test_a_record_without_its_stored_components_is_refused_by_a_consumer():
    source = components()
    rec = record(source, scope())
    rec.pop('components')
    with pytest.raises(cc.TransferError, match='stores no identity components'):
        cc.validate_calibration(rec, scope(observation_procedure_identity=rec['base']),
                                source)
    rec['components'] = components(subset_percent=25)
    with pytest.raises(cc.TransferError, match='digest to'):
        cc.validate_calibration(rec, scope(observation_procedure_identity=rec['base']),
                                source)


def test_a_record_whose_scope_names_another_procedure_than_its_base_is_refused():
    """The base and the procedure identity in the scope are the same thing, and a record
    that disagrees with itself is not one an observation run may read."""
    source = components()
    rec = record(source, scope())
    rec['scope'] = sk.scope_token({**json.loads(rec['scope']),
                                   'observation_procedure_identity': 'somewhere-else'})
    with pytest.raises(cc.TransferError, match='the two are the same thing'):
        cc.validate_calibration(rec, scope(observation_procedure_identity=rec['base']),
                                source)


# ------------------------------------------- the declaration binds to one calibration
def test_a_declaration_is_bound_to_one_calibration_and_not_to_its_procedure():
    """`runs` is a list of directory basenames and the base and components identify a
    procedure, which can set many calibrations. Of two records of one procedure with the
    same run names and different provenance, a declaration accepts only the one it was made
    for."""
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    first = record(source, scope(), date='2000-01-03T10:00:00')
    second = record(source, scope(), date='2000-01-04T10:00:00', condition='another-condition')
    assert first['runs'] == second['runs'] and first['base'] == second['base']
    assert cc.record_digest(first) != cc.record_digest(second)
    decl = declaration(source, target, first, ownership_permission())
    run_scope = scope(observation_procedure_identity='t')
    cc.verify_transfer(decl, first, run_scope, target, 't')
    with pytest.raises(cc.TransferError, match='was made for the calibration'):
        cc.verify_transfer(decl, second, run_scope, target, 't')


def test_the_declared_components_must_be_the_ones_the_record_stores():
    """A declaration cannot supply its own components for a record that stores others, even
    when both digest to the same base, because then they are the same components."""
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    decl = declaration(source, target, rec, ownership_permission())
    rec_other = {**rec, 'components': components(subset_percent=25)}
    with pytest.raises(cc.TransferError, match='digest to'):
        cc.verify_transfer(decl, rec_other, scope(observation_procedure_identity='t'), target, 't')


# ------------------------------------------------------------------ the rest of the declaration
def test_a_declaration_against_a_matching_design_is_accepted_and_records_no_difference():
    """A transfer that carries nothing is legal and says so,
    which is what makes an empty `transfer.json` meaningful."""
    source = components()
    rec = record(source, scope())
    out = cc.verify_transfer(declaration(source, source, rec), rec,
                             scope(observation_procedure_identity='source-identity'),
                             source, oi.components_digest(source))
    assert out['identity_differences'] == [] and out['scope_differences'] == []


def test_a_permitted_difference_that_does_not_exist_is_reported_not_refused():
    """The declaration is made before the run, so it may name a difference this target does
    not in the end have. That is recorded, not refused."""
    source = components()
    rec = record(source, scope())
    decl = declaration(source, source, rec, ownership_permission(),
                       [{'key': 'annotation.total_budget', 'source': 3600, 'target': 2400}])
    out = cc.verify_transfer(decl, rec, scope(observation_procedure_identity='s'), source, 's')
    assert out['identity_differences'] == [] and out['scope_differences'] == []
    assert [p['component'] for p in out['unused_identity_permissions']] == [
        'design.ownership', 'design.history']
    assert [p['key'] for p in out['unused_scope_permissions']] == ['annotation.total_budget']


@pytest.mark.parametrize('over,message', [
    ({'thresholds': {'alarm_tau': 9.0}}, 'the declaration carries alarm_tau='),
    ({'seed_roles': {'calibration': [42, 43], 'reserved': [45, 46, 47]}}, 'calibration seeds'),
    ({'seed_roles': {'calibration': [42, 43, 44], 'reserved': [48]}}, 'reserved seeds'),
    ({'execution': {'execution_backend': 'process_pool_production_annotation_core',
                    'concurrent_clients': 3}}, 'was made for execution'),
])
def test_the_thresholds_seed_roles_and_execution_must_be_the_records(over, message):
    source, target = components(), components(ownership=REOWNED, history=DRAWN)
    rec = record(source, scope())
    decl = declaration(source, target, rec, ownership_permission(), **over)
    with pytest.raises(cc.TransferError, match=message):
        cc.verify_transfer(decl, rec, scope(observation_procedure_identity='t'), target, 't')


def test_a_malformed_declaration_is_refused_before_anything_is_compared(tmp_path):
    path = tmp_path/'transfer.json'
    path.write_text('not json')
    with pytest.raises(cc.TransferError, match='does not read'):
        cc.load_transfer(path)
    path.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(cc.TransferError, match='is not an object'):
        cc.load_transfer(path)
    source = components()
    rec = record(source, scope())
    full = declaration(source, source, rec)
    for field in cc.TRANSFER_FIELDS:
        path.write_text(json.dumps({k: v for k, v in full.items() if k != field}))
        with pytest.raises(cc.TransferError, match=f'carries no {field}'):
            cc.load_transfer(path)
    path.write_text(json.dumps({**full, 'permitted_identity': 'design.ownership'}))
    with pytest.raises(cc.TransferError, match='permitted_identity is not a list'):
        cc.load_transfer(path)
    path.write_text(json.dumps({**full, 'permitted_scope': [{'source': 1, 'target': 2}]}))
    with pytest.raises(cc.TransferError, match='must name key'):
        cc.verify_transfer(cc.load_transfer(path), rec,
                           scope(observation_procedure_identity='source-identity'), source, 's')


# One value per design field that `declared_design` reads, different from the production
# one, so varying it moves whatever the configuration derives from it. `schema` and
# `features` are design identity fields the configuration never reads, and the variation
# below shows that rather than assuming it.
DESIGN_VARIATION = {
    'schema': 3, 'features': 40, 'subset_percent': 25, 'num_classes': 34, 'clients': 7,
    'ownership': {'family': 'HALF_BENIGN', 'heavy': 0.9, 'skewed': {'0': 'even'}},
    'history': {'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]},
    'initial_classes': [0, 1], 'window_size': 400, 'observation_intervals': 8,
    'initial_training_rounds': 2, 'label_release_lag': 2, 'final_round': 40,
}


def _manifest_scope(tmp_path, name, acquisition='session', **design_over):
    """The calibration scope of a corpus declaring these design fields.

    `observation_protocol.declared_design` reads the manifest's flat fields and falls back
    to the production design, so a manifest is all this needs: no arrays are built, and the
    configuration is the one a real corpus of that declaration would produce.
    """
    import observation_protocol as op
    data = tmp_path/name
    data.mkdir(parents=True, exist_ok=True)
    manifest = {'clients': [{'cid': c} for c in range(design_over.pop('clients', 10))],
                **design_over}
    (data/'manifest.json').write_text(json.dumps(manifest))
    cfg = op.configuration(data, tmp_path/'unused', known_only=True,
                           procedure_identity='fixed', role='calibration',
                           acquisition=acquisition)
    return sk.calibration_scope(cfg)


@pytest.mark.parametrize('field', sorted(DESIGN_VARIATION))
def test_the_permission_table_is_what_the_configuration_derives(tmp_path, field):
    """The table equals what `observation_protocol.configuration` derives, found by varying
    one design field at a time and diffing the two configurations. A key the table misses
    would leave the transfer refusing a difference it should license.

    Both acquisition policies, because they do not derive the same keys from the same
    fields: the session contract makes `annotation.total_budget` its run cap, where the
    capacity drain makes it the window product, so the window size and the interval count
    reach that key under one policy and not the other.

    Equality, not containment. One value per field cannot establish that it reaches every
    key the field can reach.
    """
    keys = set()
    for policy in ('session', 'drain'):
        base = _manifest_scope(tmp_path, f'{field}-{policy}-base', acquisition=policy)
        moved = _manifest_scope(tmp_path, f'{field}-{policy}-moved', acquisition=policy,
                                **{field: DESIGN_VARIATION[field]})
        keys |= {key for key, _, _ in sk.scope_diff(base, moved)}
    listed = set(cc.SCOPE_KEYS_OF_DESIGN_FIELD[field])
    assert keys == listed, (
        f'{field} sets {sorted(keys)} in the configuration and the table lists '
        f'{sorted(listed)}: a key it sets and the table misses would make a transfer refuse '
        f'a difference it should license, and a key the table lists and it does not set '
        f'would license one nothing explains')


def test_the_permission_table_names_only_keys_the_configuration_sets():
    """The table bounds `permitted_scope`, so a design field it does not list cannot license
    anything, and a field missing from it entirely would refuse every transfer that moved
    it. Every design field the identity carries has an entry, and the four that set nothing
    in the configuration say so with an empty one."""
    # Exactly the fields of the `design` component: only those can appear in a component
    # difference, so only those can license a scope key. A field missing here would refuse
    # every transfer that moved it; a key here that is not a design field would suggest a
    # configuration setting is transferable when no identity difference can explain it.
    assert set(cc.SCOPE_KEYS_OF_DESIGN_FIELD) == set(oi.DESIGN_KEYS) | {'clients'}
    assert set(cc.SCOPE_KEYS_OF_DESIGN_FIELD) == set(DESIGN_VARIATION)
    for field in ('ownership', 'history', 'schema', 'features'):
        assert cc.SCOPE_KEYS_OF_DESIGN_FIELD[field] == ()
    for key in cc.NEVER_PERMITTED_SCOPE_KEYS:
        assert not any(key in keys for keys in cc.SCOPE_KEYS_OF_DESIGN_FIELD.values()), key


# ------------------------------------------------------------------ whole runs
def _record_from(run_dir, out):
    """Derive a calibration record from a producer run, as the preflight does."""
    started = json.loads((run_dir/'started.json').read_text())
    saved = sys.argv
    sys.argv = ['set_alarm_k.py', str(run_dir), '--write', '--output', str(out),
                '--base', started['base'], '--code', started['code_identity'],
                '--seeds', '42', '--reserved-seeds', '45,46,47', '--alpha', '0.5']
    try:
        assert sk.main() == 0
    finally:
        sys.argv = saved
    rec, why = sk.select_validated(str(out))
    assert rec is not None, why
    return rec


def _end_to_end(work):
    """The producer, the record, the declaration and both consuming runs, with what they
    left as a verdict the test asserts on.

    Module level so the subprocess below reaches it by name. It runs there rather than in
    the pytest process because `run_observation_annotated.run` swaps `sys.stdout` and
    `sys.stderr` for the lifetime of a run, through `observation_execution.Tee`, and that
    does not survive pytest's own capture: the same run passes under `--capture=no` and
    takes pytest's reporting down with it otherwise. `tests/test_observation_pool.py` runs
    its whole-run comparison in a subprocess for the same reason.
    """
    import observation_fixture as of
    import observation_protocol as op
    import run_observation_annotated as annotated

    work = Path(work)
    source_fx = of.build_fixture(work, seed=42, name='stratified10')
    target_design = json.loads(json.dumps(of.FIXTURE_DESIGN))
    target_design.update(name='fixture-halfbenign10', history=DRAWN, window_size=400,
                         ownership=REOWNED)
    target_fx = of.build_fixture(work, seed=42, export=source_fx.export,
                                 design=target_design, name='halfbenign10')

    producer = work/'runs/producer'
    out = {}
    with of.fixture_source(source_fx.export):
        annotated.run(source_fx.data, producer, calibration=None, seed=42, role='calibration',
                      reserved_seeds='45,46,47', acquisition='session')
        rec = _record_from(producer, work/'alarm.txt')

        source_identity, source_components = oi.procedure_identity(
            source_fx.data, source_fx.manifest)
        target_identity, target_components = oi.procedure_identity(
            target_fx.data, target_fx.manifest)
        out['identities_differ'] = source_identity != target_identity
        out['record_base_is_source'] = rec['base'] == source_identity
        out['record_stores_the_source_components'] = rec['components'] == source_components

        source_cfg = op.configuration(source_fx.data, work/'unused-a', known_only=True,
                                      procedure_identity=source_identity, role='calibration',
                                      acquisition='session')
        target_cfg = op.configuration(target_fx.data, work/'unused-b', known_only=False,
                                      procedure_identity=target_identity, role='arrival',
                                      acquisition='session')
        moved = {key: (a, b) for key, a, b in
                 sk.scope_diff(sk.calibration_scope(source_cfg), sk.calibration_scope(target_cfg))
                 if key != 'observation_procedure_identity'}
        design_moved = {name: (a, b) for name, a, b in
                        cc.component_diff(source_components, target_components)}
        out['scope_moved'] = sorted(moved)
        out['design_moved'] = sorted(design_moved)

        declared = {
            'source_record': rec['runs'], 'source_record_digest': cc.record_digest(rec),
            'source_base': rec['base'],
            'source_components': source_components,
            'target_design': target_components['design'],
            'permitted_identity': [{'component': name, 'source': a, 'target': b}
                                   for name, (a, b) in sorted(design_moved.items())],
            'permitted_scope': [{'key': key, 'source': a, 'target': b}
                                for key, (a, b) in sorted(moved.items())],
            'thresholds': {'alarm_tau': float(rec['alarm_tau'])},
            'seed_roles': {'calibration': [42], 'reserved': [45, 46, 47]},
            'execution': {'execution_backend': 'serial_production_annotation_core',
                          'concurrent_clients': 1},
            'criteria': {'declared_before_any_target_outcome': True,
                         'alarm_burden': 'alarming rounds per arm',
                         'coverage': 'regions with a null per round',
                         'detection': 'confirmation round per arriving class'},
            'declared': '2000-01-03T12:00:00Z'}
        path = work/'transfer.json'
        path.write_text(json.dumps(declared, indent=2))

        # Without the declaration, the identities differ and step 5 refuses.
        undeclared = work/'runs/undeclared'
        try:
            annotated.run(target_fx.data, undeclared, calibration=work/'alarm.txt', seed=42,
                          role='arrival', acquisition='session')
            out['undeclared'] = None
        except BaseException as exc:
            out['undeclared'] = f'{type(exc).__name__}: {exc}'
        out['undeclared_left_a_directory'] = undeclared.exists()

        # Through the full entry sequence: the marks of an observation calibration taken
        # off the record and its components file removed.
        stripped_path = work/'alarm-stripped.txt'
        line = [l for l in (work/'alarm.txt').read_text().splitlines() if l.startswith('calibration ')][-1]
        tokens = [t for t in line.split()
                  if t.partition('=')[0] not in ('condition', 'num_classes', 'feedback')]
        fields = dict(t.partition('=')[::2] for t in tokens[1:])
        bare = json.loads(fields['scope'])
        bare.pop('observation_procedure_identity', None)
        tokens = [t if not t.startswith('scope=') else 'scope=' + sk.scope_token(bare)
                  for t in tokens]
        stripped_path.write_text(' '.join(tokens) + '\n')
        out['stripped_reads'] = sk.select_validated(str(stripped_path))[0] is not None
        try:
            annotated.run(target_fx.data, work/'runs/stripped', calibration=stripped_path,
                          seed=42, role='arrival', acquisition='session', transfer=path)
            out['stripped'] = None
        except BaseException as exc:
            out['stripped'] = f'{type(exc).__name__}: {exc}'

        consumer = work/'runs/transferred'
        annotated.run(target_fx.data, consumer, calibration=work/'alarm.txt', seed=42,
                      role='arrival', acquisition='session', transfer=path)

    out['source_identity'] = source_identity
    out['target_identity'] = target_identity
    out['complete'] = json.loads((consumer/'complete.json').read_text())
    out['started'] = json.loads((consumer/'started.json').read_text())
    out['transfer'] = json.loads((consumer/'transfer.json').read_text())
    return out


_END_TO_END_DRIVER = '\n'.join([
    'import json, sys',
    "sys.path.insert(0, 'tests')",
    "sys.path.insert(0, '.')",
    'from training import configure_tf',
    'configure_tf()',
    'from test_observation_transfer import _end_to_end',
    "print('RESULT ' + json.dumps(_end_to_end(sys.argv[1])), flush=True)",
])


def test_a_record_set_on_one_ownership_is_consumed_by_another_under_a_declaration(tmp_path):
    """A declared transfer between two ownerships, on real fixture runs, in a subprocess.

    A record set on the stratified fixture is read by a re-owned one, which holds the same
    rows in different hands and draws its history rather than taking the tape's, under a
    declaration naming the three design fields that moved and the one configuration key the
    smaller window sets. The same run without the declaration is refused at step 5. About
    five minutes.
    """
    import subprocess
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c', _END_TO_END_DRIVER, str(tmp_path)],
                            cwd=root, capture_output=True, text=True, timeout=3600)
    assert result.returncode == 0, result.stdout[-3000:] + '\n' + result.stderr[-3000:]
    lines = [line for line in result.stdout.splitlines() if line.startswith('RESULT ')]
    assert lines, result.stdout[-3000:]
    out = json.loads(lines[-1][len('RESULT '):])

    assert out['identities_differ'], 'the two corpora must be different procedures'
    assert out['record_base_is_source'] and out['record_stores_the_source_components']

    # Ownership, the history rule and the window size move the identity; of those only the
    # window size reaches the configuration, and `annotation.total_budget` does not move
    # with it because the session contract's run cap is the budget under this policy.
    assert out['design_moved'] == ['design.history', 'design.ownership', 'design.window_size']
    assert out['scope_moved'] == ['annotation.stream.window_size']

    # Refused without the declaration, and it leaves nothing behind.
    assert out['undeclared'] and 'not compatible with this run' in out['undeclared']
    assert 'design.ownership differs' in out['undeclared']
    assert out['undeclared_left_a_directory'] is False

    # Refused with the declaration but a record stripped of what makes it an observation
    # calibration, which the reader still reads because it looks like a lifecycle one.
    assert out['stripped_reads'] is True
    assert out['stripped'] and 'not an observation calibration' in out['stripped'], out['stripped']

    assert out['complete']['rounds'] == 9
    assert out['started']['transfer'] is True
    assert out['started']['base'] == out['target_identity'], 'the consumer records its own identity'

    written = out['transfer']
    assert written['source_base'] == out['source_identity']
    assert written['target_base'] == out['target_identity']
    assert sorted(d['component'] for d in written['identity_differences']) == [
        'design.history', 'design.ownership', 'design.window_size']
    assert sorted(d['key'] for d in written['scope_differences']) == [
        'annotation.stream.window_size']
    assert written['unused_identity_permissions'] == []
    assert written['unused_scope_permissions'] == []
    assert written['record']['base'] == out['source_identity']
