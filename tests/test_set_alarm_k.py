"""
What a calibration must satisfy before it can set a threshold, and what may read one: an
unvalidated or partial reading never becomes an operational threshold, a pooled value is
never paired with a local one from another record, a record is bound to the experiment
that consumes it, the single-client series and the per-client reports are complete, and
the reader checks its own record.

Each test builds finished run directories on disk and drives `main` itself, so what is
checked is the exit status and the record the script would leave behind.

    python -m pytest tests/test_set_alarm_k.py
"""
import json
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import observation_identity as _oi  # noqa: E402
import set_alarm_k  # noqa: E402

CODE = 'c0de00000001'
# The identity components a run writes, and the base they digest to. A record stores the
# components its runs wrote and its base has to reproduce them, so the fixture's base is
# derived rather than typed.
COMPONENTS = {'anchor': 'anchor0001', 'code': {'set_alarm_k.py': CODE},
              'corpus': {'manifest.json': 'm0'}, 'design': {'num_classes': 8},
              'runtime': {'python': '3.12'}, 'test_population': {'labels': 'fixture'}}
BASE = _oi.components_digest(COMPONENTS)
CONDITION, NUM_CLASSES, FEEDBACK = 'fixture-stratified10', 8, 'observational'
T0, MONITORING, ROUNDS, CLIENTS = 3, 20, 23, 10
DECL = ('--base', BASE, '--seeds', '42,43,44', '--partition', 'STRATIFIED',
        '--rounds', str(ROUNDS), '--clients', str(CLIENTS), '--reserved-seeds', '48,49,50')


def history(pooled, local, rounds=None, local_rounds=None, with_local=True):
    """Centralised metrics with one pooled and one single-client series."""
    rounds = rounds if rounds is not None else list(range(T0 + 1, T0 + MONITORING + 1))
    out = {'ann_z_rate_0': [(r, pooled) for r in rounds],
           'ann_z_mmd_0': [(1, 99.0)] + [(r, pooled - 0.5) for r in rounds]}
    if with_local:
        lr = local_rounds if local_rounds is not None else rounds
        out['ann_zmax_rate_0'] = [(r, local) for r in lr]
    return SimpleNamespace(metrics_centralized=out)


# `run_dir` passes the run's own base as its procedure identity unless a case names
# another: a real observation run's configuration, machine.txt and components all name one
# procedure, and the recipe requires that.
_OWN_BASE = object()


def config_for(seed, arrivals=None, mixture=None, clients_cfg=None, partition='STRATIFIED',
               rounds=ROUNDS, monitoring=MONITORING, clients=CLIENTS, train_pct=10, arm='local',
               min_region=25, alarm_k=3.0, injections=None, procedure_identity=None,
               cfg_feedback=FEEDBACK):
    """The resolved configuration of one run, as config.yaml records it and as a conf file
    in the same shape composes."""
    stream = {'initial_training_rounds': T0, 'monitoring_rounds': monitoring,
              'arrivals': arrivals or {}, 'mixture': mixture or {}, 'window_size': 2000,
              'stream_fraction': 0.3}
    if clients_cfg:
        stream['clients'] = clients_cfg
    # An observation run's configuration carries its procedure identity, and that is how a
    # record set by one is told from a lifecycle record. The default leaves it out, which
    # gives a lifecycle configuration.
    identity = {'observation_procedure_identity': procedure_identity} if procedure_identity else {}
    return {'random_seed': seed, 'partition_mode': partition, 'num_rounds': rounds,
            'num_clients': clients, 'train_size_pct': train_pct,
            'data_path': '/somewhere/on/this/machine', **identity,
            'annotation': {'stream': stream, 'arm': arm, 'fpr': 0.01, 'initial_classes': [0, 1],
                           'min_region': min_region, 'alarm_k': alarm_k, 'alarm_k_local': None,
                           # An observation producer records its feedback in its own
                           # configuration as well as in started.json, and the recipe
                           # requires the two to agree.
                           'feedback': cfg_feedback},
            'config_fit': {'adaptive_fedavg': {'initial_selected_classes': [0, 1],
                                               'injection_rounds': list(injections or []),
                                               'injection_specific_classes': [[0, 1, c] for c in (injections or [])],
                                               'num_injections': len(injections or [])}}}


def write_reports(d, rounds, clients, skip_rounds=(), drop=None, shift=0):
    """annotation/reports_round_<r>.json for every server round, one row per client at that
    round's monitoring round, as improved_server.aggregate_fit_metrics writes them."""
    ann = d / 'annotation'
    ann.mkdir(exist_ok=True)
    for r in range(1, rounds + 1):
        if r in skip_rounds:
            continue
        rows = [{'cid': float(c), 'version': 0.0, 'monitoring_round': float(r - T0 + shift)}
                for c in range(clients) if drop != (r, c)]
        (ann / f'reports_round_{r}.json').write_text(json.dumps(rows))


def run_dir(tmp_path, name, seed, pooled=2.5, local=3.5, base=BASE, code=CODE,
            code_at_end=None, arrivals=None, mixture=None, clients_cfg=None,
            partition='STRATIFIED', complete=True, machine_keys=None, rounds=ROUNDS,
            monitoring=MONITORING, clients=CLIENTS, train_pct=10, arm='local',
            hist_rounds=None, local_rounds=None, with_local=True, seed_recorded=None,
            overrides='', min_region=25, skip_report_rounds=(), drop_report=None,
            report_shift=0, reserved_recorded=None, components=None, condition=CONDITION,
            num_classes=NUM_CLASSES, feedback=FEEDBACK, procedure_identity=_OWN_BASE,
            cfg_feedback=_OWN_BASE):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    # What the recipe reads off an observation run: the identity components it wrote and
    # the population fields it recorded, which the record derives rather than being told.
    # A run with no procedure identity in its configuration is a lifecycle run and writes
    # neither, which is how the two recipes are told apart at both ends.
    if procedure_identity:
        (d / 'procedure.json').write_text(
            json.dumps(COMPONENTS if components is None else components))
        (d / 'started.json').write_text(json.dumps(
            {'condition': condition, 'num_classes': num_classes, 'feedback': feedback}))
    if procedure_identity is _OWN_BASE:
        procedure_identity = base
    if cfg_feedback is _OWN_BASE:
        cfg_feedback = feedback
    cfg = config_for(seed, arrivals, mixture, clients_cfg, partition, rounds, monitoring,
                     clients, train_pct, arm, min_region, procedure_identity=procedure_identity,
                     cfg_feedback=cfg_feedback)
    (d / 'config.yaml').write_text(yaml.safe_dump(cfg))
    with open(d / 'history.pkl', 'wb') as fh:
        pickle.dump(history(pooled, local, hist_rounds, local_rounds, with_local), fh)
    write_reports(d, rounds, clients, skip_report_rounds, drop_report, report_shift)
    if complete:
        (d / 'timing.txt').write_text('Run Duration: 1h 45m 00s\n')
        fields = {'host': 'test', 'seed': str(seed if seed_recorded is None else seed_recorded),
                  'base': base, 'code': code,
                  'code_at_end': code if code_at_end is None else code_at_end,
                  'overrides': overrides}
        if reserved_recorded is not None:
            fields['reserved'] = reserved_recorded
        for k in (machine_keys or ()):
            fields.pop(k, None)
        (d / 'machine.txt').write_text(''.join(f'{k}={v}\n' for k, v in fields.items()))
    return str(d)


def run_script(tmp_path, dirs, *extra, write=True):
    argv = list(dirs) + (['--write'] if write else []) + list(extra)
    cwd = os.getcwd()
    os.makedirs(tmp_path, exist_ok=True)
    os.chdir(tmp_path)
    try:
        return set_alarm_k.main(argv)
    finally:
        os.chdir(cwd)


def three_good(tmp_path, **kw):
    return [run_dir(tmp_path, f'r{s}', s, **kw) for s in (42, 43, 44)]


def written(tmp_path):
    p = Path(tmp_path) / 'alarm_k.txt'
    return p.read_text() if p.is_file() else ''


def test_scoped_output_does_not_append_to_the_default_record(tmp_path):
    dirs = three_good(tmp_path)
    output = tmp_path / 'comparison' / 'w4000-b2000.txt'
    assert run_script(tmp_path, dirs, *DECL, '--output', str(output)) == 0
    assert written(tmp_path) == ''
    fields, why = set_alarm_k.select_validated(output)
    assert why == '' and fields['base'] == BASE
    assert run_script(tmp_path, [], '--read', str(output), '--base', BASE, write=False) == 0


def records(tmp_path):
    return [l for l in written(tmp_path).splitlines() if l.startswith('calibration ')]


# ------------------------------------------------- the calibration that passes
def test_a_valid_calibration_writes_one_validated_record_carrying_both_thresholds(tmp_path):
    assert run_script(tmp_path, three_good(tmp_path), *DECL, '--reserved-seeds', '48,49') == 0
    assert len(records(tmp_path)) == 1
    rec = records(tmp_path)[0]
    for token in ('status=validated', 'alarm_k=3.0', 'alarm_k_local=4.0', f'base={BASE}',
                  'partition=STRATIFIED', 'clients=10', 'rounds=23', 'seeds=42,43,44',
                  'recipe=max+0.5'):
        assert token in rec, (token, rec)
    fields, why = set_alarm_k.select_validated(tmp_path / 'alarm_k.txt')
    assert why == '' and fields['alarm_k'] == '3.0' and fields['alarm_k_local'] == '4.0'


# ------------------------------------------------- an unvalidated reading is not a calibration
def test_an_inspection_cannot_be_written(tmp_path):
    """--skip-checks with --write is refused and appends nothing; without --write it runs."""
    dirs = [run_dir(tmp_path, 'r99', 99, base='other', arrivals={5: {2: 0.1}})]
    assert run_script(tmp_path, dirs, '--skip-checks') == 2
    assert written(tmp_path) == ''
    assert run_script(tmp_path, dirs, '--skip-checks', write=False) == 0
    assert written(tmp_path) == ''


def test_a_development_calibration_cannot_be_paired_with_an_earlier_local_threshold(tmp_path):
    """
    A valid calibration is already on disk; a later pooled-only development write appends
    a higher pooled threshold. The reader returns the validated record whole, so the new
    pooled 9.0 is never paired with the earlier local 4.0.
    """
    assert run_script(tmp_path, three_good(tmp_path), *DECL) == 0
    before, why = set_alarm_k.select_validated(tmp_path / 'alarm_k.txt')
    assert (before['alarm_k'], before['alarm_k_local']) == ('3.0', '4.0')

    later = [run_dir(tmp_path, f'd{s}', s, pooled=8.5, with_local=False) for s in (42, 43, 44)]
    assert run_script(tmp_path, later, *DECL, '--allow-missing-local') == 0
    text = written(tmp_path)
    assert 'status=development' in text and 'alarm_k=9.0' in text
    after, why = set_alarm_k.select_validated(tmp_path / 'alarm_k.txt')
    assert (after['alarm_k'], after['alarm_k_local']) == ('3.0', '4.0'), \
        'a development record was read as the calibration in force'
    assert 'alarm_k=9.0' not in str(after.values())


def test_a_file_of_only_development_records_is_not_usable(tmp_path):
    later = [run_dir(tmp_path, f'd{s}', s, with_local=False) for s in (42, 43, 44)]
    assert run_script(tmp_path, later, *DECL, '--allow-missing-local') == 0
    fields, why = set_alarm_k.select_validated(tmp_path / 'alarm_k.txt')
    assert fields is None and 'status=validated' in why


def test_the_superseded_two_line_format_is_refused_rather_than_parsed(tmp_path):
    (tmp_path / 'alarm_k.txt').write_text(f'3.76  # base={BASE} runs=[] max_z=3.26\n'
                                          f'alarm_k_local=5.72  # base={BASE}\n')
    fields, why = set_alarm_k.select_validated(tmp_path / 'alarm_k.txt')
    assert fields is None and 'superseded two-line format' in why


def test_reading_a_missing_or_empty_file_refuses(tmp_path):
    assert set_alarm_k.select_validated(tmp_path / 'nothing.txt')[0] is None
    (tmp_path / 'alarm_k.txt').write_text('')
    assert set_alarm_k.select_validated(tmp_path / 'alarm_k.txt')[0] is None


def test_the_read_mode_prints_the_validated_record_or_fails(tmp_path):
    assert run_script(tmp_path, three_good(tmp_path), *DECL) == 0
    assert set_alarm_k.main(['--read', str(tmp_path / 'alarm_k.txt')]) == 0
    assert set_alarm_k.main(['--read', str(tmp_path / 'absent.txt')]) == 4


# ------------------------------------------------- the declarations
DECLARATIONS = {'--base': BASE, '--seeds': '42,43,44', '--partition': 'STRATIFIED',
                '--rounds': str(ROUNDS), '--clients': str(CLIENTS), '--reserved-seeds': '48,49,50'}
# What a caller must declare, and what the recipe reads off the runs instead. The
# identity, the seeds and the reserved set say what this calibration is for and cannot be
# recovered from the runs; the population fields are the runs' own and are derived from
# them.
REQUIRED_DECLARATIONS = ('--base', '--seeds', '--reserved-seeds')
DERIVED_DECLARATIONS = ('--partition', '--rounds', '--clients')


@pytest.mark.parametrize('drop', REQUIRED_DECLARATIONS)
def test_omitting_a_required_declaration_is_a_refusal_not_an_unchecked_field(tmp_path, drop):
    """
    An omitted required declaration is a refusal, not a check left off.
    """
    d = tmp_path / drop.strip('-')
    argv = [t for k, v in DECLARATIONS.items() if k != drop for t in (k, v)]
    assert run_script(d, three_good(d), *argv) == 2
    assert written(d) == ''


@pytest.mark.parametrize('drop', DERIVED_DECLARATIONS)
def test_omitting_a_derived_declaration_reads_it_off_the_runs(tmp_path, drop):
    """The population fields are the runs', so the record states what the runs were rather
    than what a caller said they were. Omitting one is not a waiver: the field is still
    set, and set from the runs."""
    d = tmp_path / drop.strip('-')
    argv = [t for k, v in DECLARATIONS.items() if k != drop for t in (k, v)]
    assert run_script(d, three_good(d), *argv) == 0
    fields = set_alarm_k.parse_record(records(d)[0])
    assert fields['partition'] == 'STRATIFIED'
    assert fields['clients'] == str(CLIENTS) and fields['rounds'] == str(ROUNDS)


@pytest.mark.parametrize('flag,wrong', [('--partition', 'ONE_CLASS'), ('--rounds', '41'),
                                        ('--clients', '7')])
def test_a_derived_declaration_that_disagrees_with_the_runs_is_refused(tmp_path, flag, wrong):
    """Giving one is a check, not a substitution: the runs are the authority."""
    d = tmp_path / flag.strip('-')
    argv = [t for k, v in DECLARATIONS.items() for t in (k, wrong if k == flag else v)]
    assert run_script(d, three_good(d), *argv) == 2
    assert written(d) == ''


def test_the_record_carries_the_condition_class_count_and_feedback_of_its_runs(tmp_path):
    """No argument states these; the runs do."""
    d = tmp_path / 'derived'
    assert run_script(d, three_good(d), *DECL) == 0
    fields = set_alarm_k.parse_record(records(d)[0])
    assert fields['condition'] == CONDITION
    assert fields['num_classes'] == str(NUM_CLASSES)
    assert fields['feedback'] == FEEDBACK


def test_runs_that_disagree_about_what_they_were_cannot_calibrate_together(tmp_path, capsys):
    """Each derived field is read from every run, and a disagreement names the runs."""
    for field, kwargs in (('condition', {'condition': 'another-condition'}),
                          ('num_classes', {'num_classes': 34}),
                          ('feedback', {'feedback': 'intervening'})):
        d = tmp_path / field
        dirs = [run_dir(d, 'r42', 42), run_dir(d, 'r43', 43),
                run_dir(d, 'r44', 44, **kwargs)]
        assert run_script(d, dirs, *DECL) == 2, field
        assert f'{field}: the runs disagree' in capsys.readouterr().err, field
        assert written(d) == ''


def test_a_record_is_set_only_by_runs_that_did_not_intervene(tmp_path, capsys):
    """The producer is the role that acquires nothing, so a record set by intervening runs
    is refused rather than recorded with its feedback beside it."""
    d = tmp_path / 'intervening'
    dirs = [run_dir(d, f'r{s}', s, feedback='intervening') for s in (42, 43, 44)]
    assert run_script(d, dirs, *DECL) == 2
    assert 'a calibration record is set by an observational producer' in capsys.readouterr().err
    assert written(d) == ''


def test_the_record_stores_the_identity_components_its_runs_wrote(tmp_path):
    """The base is checked against the components rather than taken on trust, so a reader
    can recompute it."""
    d = tmp_path / 'components'
    assert run_script(d, three_good(d), *DECL) == 0
    stored, why = set_alarm_k.record_identity(Path(d)/'alarm_k.txt', BASE)
    assert stored is not None, why
    components, digest = stored
    assert components == COMPONENTS and digest == BASE
    fields, why = set_alarm_k.select_validated(str(Path(d)/'alarm_k.txt'))
    assert fields is not None, why
    assert fields['components'] == COMPONENTS


def test_a_lifecycle_record_keeps_its_own_shape(tmp_path):
    """The observation fields and the stored components are required of an observation
    record, told apart by the procedure identity in its scope. A lifecycle record, whose
    base is that pipeline's identity, is read without either rather than refused for
    carrying neither."""
    lifecycle = {'status': 'validated', 'recipe': 'max+0.5', 'alarm_k': '3.0',
                 'alarm_k_local': '4.0', 'base': 'ee63f4408535', 'partition': 'STRATIFIED',
                 'clients': '10', 'rounds': '23', 'seeds': '42,43,44', 'reserved': '48,49,50',
                 'scope': json.dumps({'num_clients': 10})}
    assert not set_alarm_k.is_observation_record(lifecycle)
    assert set_alarm_k.record_problems(lifecycle) == []
    observation = {**lifecycle, 'scope': json.dumps({'num_clients': 10,
                                                     'observation_procedure_identity': 'abc'})}
    assert set_alarm_k.is_observation_record(observation)
    assert [p for p in set_alarm_k.record_problems(observation) if 'condition' in p]


def test_a_record_whose_components_do_not_reproduce_its_base_is_refused(tmp_path):
    """The check bites on the file beside the record, which is what a reader recomputes."""
    d = tmp_path / 'tampered'
    assert run_script(d, three_good(d), *DECL) == 0
    path = Path(d)/'alarm_k.txt'
    identity = set_alarm_k.identity_path(path, BASE)
    identity.write_text(json.dumps({**COMPONENTS, 'anchor': 'another-anchor'}))
    fields, why = set_alarm_k.select_validated(str(path))
    assert fields is None and 'digest to' in why
    identity.unlink()
    fields, why = set_alarm_k.select_validated(str(path))
    assert fields is None and 'cannot be recomputed' in why


def test_runs_that_wrote_different_identity_components_cannot_calibrate_together(tmp_path, capsys):
    d = tmp_path / 'mixed'
    dirs = [run_dir(d, 'r42', 42), run_dir(d, 'r43', 43),
            run_dir(d, 'r44', 44, components={**COMPONENTS, 'anchor': 'another-anchor'})]
    assert run_script(d, dirs, *DECL) == 2
    assert 'different sets of identity components' in capsys.readouterr().err
    assert written(d) == ''


def test_a_base_the_components_do_not_digest_to_is_refused(tmp_path, capsys):
    """The declared base and the components the runs wrote have to be the same procedure."""
    d = tmp_path / 'wrongbase'
    argv = [t for k, v in DECLARATIONS.items() for t in (k, 'f' * 64 if k == '--base' else v)]
    assert run_script(d, three_good(d), *argv) == 2
    assert 'not to the declared base' in capsys.readouterr().err
    assert written(d) == ''


def test_one_undeclared_seed_on_another_partition_is_refused(tmp_path):
    dirs = [run_dir(tmp_path, 'r45', 45, partition='ONE_CLASS')]
    assert run_script(tmp_path, dirs, '--base', BASE) == 2
    assert written(tmp_path) == ''


# ------------------------------------------------- completeness and identity
def test_an_unfinished_run_is_not_a_calibration_input(tmp_path):
    dirs = [run_dir(tmp_path, 'r42', 42), run_dir(tmp_path, 'r43', 43),
            run_dir(tmp_path, 'r44', 44, complete=False)]
    assert run_script(tmp_path, dirs, *DECL) == 2 and written(tmp_path) == ''


@pytest.mark.parametrize('absent', ['code_at_end', 'code', 'base', 'seed', 'host', 'overrides'])
def test_identity_evidence_cannot_be_missing(tmp_path, absent):
    dirs = [run_dir(tmp_path, 'r42', 42), run_dir(tmp_path, 'r43', 43),
            run_dir(tmp_path, 'r44', 44, machine_keys=[absent])]
    assert run_script(tmp_path, dirs, *DECL) == 2 and written(tmp_path) == ''


def test_a_run_of_another_identity_or_changed_code_is_refused(tmp_path):
    for kw in ({'base': '999999999999'}, {'code_at_end': 'c0de00000002'}, {'code': 'c0de00000002'}):
        d = tmp_path / ('-'.join(kw))
        dirs = [run_dir(d, 'r42', 42), run_dir(d, 'r43', 43), run_dir(d, 'r44', 44, **kw)]
        assert run_script(d, dirs, *DECL) == 2 and written(d) == ''


def test_the_identity_cannot_be_left_unchecked(tmp_path):
    os.environ.pop('BASE_ID', None)
    argv = [v for v in DECL if v not in ('--base', BASE)]
    assert run_script(tmp_path, three_good(tmp_path), *argv) == 2
    assert written(tmp_path) == ''


# ------------------------------------------------- eligibility, including per client
def test_a_run_with_an_arrival_or_a_mixture_change_is_not_known_only(tmp_path):
    for kw in ({'arrivals': {5: {2: 0.057}}}, {'mixture': {5: {0: 2.5}}}):
        d = tmp_path / ('a' if 'arrivals' in kw else 'm')
        assert run_script(d, three_good(d, **kw), *DECL) == 2 and written(d) == ''


def test_a_per_client_arrival_or_mixture_is_not_known_only(tmp_path):
    """
    The scenario stream is empty and one client's entry is not. A per-client entry
    replaces the scenario's setting for that key, so the check resolves every client
    through StreamSettings rather than reading the scenario alone.
    """
    for over in ({3: {'arrivals': {8: {2: 0.10}}}}, {3: {'mixture': {5: {0: 2.5}}}}):
        d = tmp_path / ('ca' if 'arrivals' in over[3] else 'cm')
        assert run_script(d, three_good(d, clients_cfg=over), *DECL) == 2
        assert written(d) == ''


def test_a_per_client_entry_of_initial_classes_alone_stays_known_only(tmp_path):
    """A per-client `initial_classes` entry moves a class out of one site's history without
    presenting an arrival."""
    d = tmp_path / 'cb'
    assert run_script(d, three_good(d, clients_cfg={3: {'initial_classes': [0]}}), *DECL) == 0


# ------------------------------------------------- the horizon
def test_a_truncated_history_is_an_incomplete_horizon(tmp_path):
    dirs = three_good(tmp_path, hist_rounds=[4, 5])
    assert run_script(tmp_path, dirs, *DECL) == 2 and written(tmp_path) == ''


def test_a_score_from_beyond_the_declared_horizon_cannot_set_the_threshold(tmp_path):
    """A round-41 score in a declared 23-round calibration."""
    rounds = list(range(T0 + 1, T0 + MONITORING + 1))
    d = tmp_path / 'over'
    dirs = [run_dir(d, f'r{s}', s, hist_rounds=rounds + [41]) for s in (42, 43, 44)]
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''


def test_a_configuration_of_another_horizon_is_refused(tmp_path):
    d = tmp_path / 'h41'
    dirs = [run_dir(d, f'r{s}', s, rounds=41, monitoring=38,
                    hist_rounds=list(range(T0 + 1, T0 + 39))) for s in (42, 43, 44)]
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''


def test_an_inconsistent_horizon_inside_one_configuration_is_refused(tmp_path):
    d = tmp_path / 'incons'
    dirs = three_good(d, monitoring=19)          # 3 + 19 is not the 23 rounds it declares
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''


# ------------------------------------------------- the configuration behind the base identity
@pytest.mark.parametrize('kw', [{'clients': 5}, {'train_pct': 5}, {'arm': 'shared'},
                                {'partition': 'ONE_CLASS'}])
def test_runs_of_different_configurations_cannot_calibrate_together(tmp_path, kw):
    d = tmp_path / '-'.join(f'{k}{v}' for k, v in kw.items())
    dirs = [run_dir(d, 'r42', 42), run_dir(d, 'r43', 43), run_dir(d, 'r44', 44, **kw)]
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''


def test_runs_of_different_override_sets_cannot_calibrate_together(tmp_path):
    dirs = [run_dir(tmp_path, 'r42', 42), run_dir(tmp_path, 'r43', 43),
            run_dir(tmp_path, 'r44', 44, overrides='annotation.alarm_k=9.9')]
    assert run_script(tmp_path, dirs, *DECL) == 2 and written(tmp_path) == ''


# ------------------------------------------------- seeds
def test_a_seed_reserved_for_control_evaluation_cannot_calibrate(tmp_path):
    dirs = [run_dir(tmp_path, 'r42', 42), run_dir(tmp_path, 'r43', 43), run_dir(tmp_path, 'r48', 48)]
    assert run_script(tmp_path, dirs, '--base', BASE, '--seeds', '42,43,48',
                      '--partition', 'STRATIFIED', '--rounds', str(ROUNDS),
                      '--clients', str(CLIENTS), '--reserved-seeds', '48,49,50') == 2
    assert written(tmp_path) == ''


def test_undeclared_repeated_or_disagreeing_seeds_are_refused(tmp_path):
    cases = ([run_dir(tmp_path / 'u', 'r42', 42), run_dir(tmp_path / 'u', 'r43', 43),
              run_dir(tmp_path / 'u', 'r45', 45)],
             [run_dir(tmp_path / 'r', 'r42', 42), run_dir(tmp_path / 'r', 'r42b', 42),
              run_dir(tmp_path / 'r', 'r43', 43)],
             [run_dir(tmp_path / 'd', 'r42', 42), run_dir(tmp_path / 'd', 'r43', 43),
              run_dir(tmp_path / 'd', 'r44', 44, seed_recorded=45)])
    for dirs in cases:
        d = os.path.dirname(dirs[0])
        assert run_script(d, dirs, *DECL) == 2
        assert written(d) == ''


def test_fewer_runs_than_the_declaration_expects_is_refused(tmp_path):
    dirs = [run_dir(tmp_path, 'r42', 42), run_dir(tmp_path, 'r43', 43)]
    assert run_script(tmp_path, dirs, *DECL) == 2 and written(tmp_path) == ''


# ------------------------------------------------- both branches of the rule
def test_a_calibration_without_a_single_client_statistic_is_incomplete(tmp_path):
    d = tmp_path / 'nolocal'
    assert run_script(d, three_good(d, with_local=False), *DECL) == 2 and written(d) == ''


def test_one_run_missing_the_local_statistic_is_not_concealed_by_the_others(tmp_path):
    """The other runs' single-client maxima do not stand in for the missing one."""
    d = tmp_path / 'one'
    dirs = [run_dir(d, 'r42', 42), run_dir(d, 'r43', 43),
            run_dir(d, 'r44', 44, with_local=False)]
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''


def test_an_undefined_local_statistic_is_distinguished_from_a_missing_one(tmp_path, capsys):
    d = tmp_path / 'nan'
    dirs = three_good(d, local=float('nan'))
    assert run_script(d, dirs, *DECL) == 2
    assert 'undefined in every monitoring round' in capsys.readouterr().err


def test_the_missing_local_statistic_can_be_recorded_as_a_development_calibration(tmp_path):
    d = tmp_path / 'dev'
    assert run_script(d, three_good(d, with_local=False), *DECL, '--allow-missing-local') == 0
    text = written(d)
    assert 'status=development' in text and 'alarm_k_local=none' in text
    assert set_alarm_k.select_validated(d / 'alarm_k.txt')[0] is None


# ------------------------------------------------- the complete procedure, both branches
# The horizon is checked for the single-client series as well as the pooled one, a run
# whose pooled scores are all undefined is not concealed by the others, and the per-client
# reports are checked.
def test_a_truncated_single_client_series_is_an_incomplete_horizon(tmp_path, capsys):
    d = tmp_path / 'trunc'
    dirs = [run_dir(d, 'r42', 42, local_rounds=[T0 + 1]), run_dir(d, 'r43', 43), run_dir(d, 'r44', 44)]
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''
    assert 'no single-client score for monitoring rounds' in capsys.readouterr().err


def test_a_single_client_score_from_beyond_the_horizon_cannot_set_the_threshold(tmp_path, capsys):
    rounds = list(range(T0 + 1, T0 + MONITORING + 1))
    d = tmp_path / 'over'
    dirs = [run_dir(d, 'r42', 42, local_rounds=rounds + [41], local=999.0),
            run_dir(d, 'r43', 43), run_dir(d, 'r44', 44)]
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''
    assert 'single-client scores outside the declared horizon at rounds [41]' in capsys.readouterr().err


def test_one_run_whose_pooled_statistic_is_undefined_everywhere_is_not_concealed(tmp_path, capsys):
    d = tmp_path / 'nanpooled'
    dirs = [run_dir(d, 'r42', 42, pooled=float('nan')), run_dir(d, 'r43', 43), run_dir(d, 'r44', 44)]
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''
    err = capsys.readouterr().err
    assert 'pooled statistic recorded but undefined in every monitoring round' in err
    assert 'no pooled statistic recorded' not in err, 'undefined was reported as absent'


def test_a_round_without_every_client_s_report_is_an_incomplete_run(tmp_path, capsys):
    """A missing round, a client absent from the final round, and reports that carry
    another round's monitoring clock."""
    cases = {'missing': {'skip_report_rounds': (ROUNDS,)},
             'short': {'drop_report': (ROUNDS, CLIENTS - 1)},
             'shifted': {'report_shift': 1}}
    for name, kw in cases.items():
        d = tmp_path / name
        dirs = [run_dir(d, 'r42', 42, **kw), run_dir(d, 'r43', 43), run_dir(d, 'r44', 44)]
        assert run_script(d, dirs, *DECL) == 2, name
        assert written(d) == '', name
    err = capsys.readouterr().err
    assert f'no client reports for rounds [{ROUNDS}]' in err
    assert f'client reports short of the declared' in err and f'{ROUNDS}: [0, 1, 2, 3, 4, 5, 6, 7, 8]' in err
    assert 'client reports at another monitoring round' in err


def test_a_run_without_any_reports_is_refused_even_with_its_history_complete(tmp_path):
    d = tmp_path / 'noreports'
    dirs = three_good(d)
    import shutil
    shutil.rmtree(Path(dirs[2]) / 'annotation')
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''


# ------------------------------------------------- the calibration scope
def test_runs_that_differ_in_the_initial_class_population_or_the_region_minimum_cannot_calibrate_together(tmp_path, capsys):
    """
    Agreement on partition, clients, horizon, data fraction, arm, window, stream fraction
    and fpr is not enough: a run with another initial-class population at one client, or
    with another min_region, is refused. The whole scope has to agree, and the refusal
    names the key.
    """
    d = tmp_path / 'pop'
    dirs = [run_dir(d, 'r42', 42), run_dir(d, 'r43', 43),
            run_dir(d, 'r44', 44, clients_cfg={0: {'initial_classes': [0]}})]
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''
    assert 'annotation.stream.clients' in capsys.readouterr().err
    d = tmp_path / 'minreg'
    dirs = [run_dir(d, 'r42', 42), run_dir(d, 'r43', 43), run_dir(d, 'r44', 44, min_region=500)]
    assert run_script(d, dirs, *DECL) == 2 and written(d) == ''
    assert 'annotation.min_region' in capsys.readouterr().err


def test_the_record_carries_the_scope_without_the_seed_the_thresholds_or_the_arrivals(tmp_path):
    assert run_script(tmp_path, three_good(tmp_path), *DECL) == 0
    fields, why = set_alarm_k.select_validated(tmp_path / 'alarm_k.txt')
    scope = json.loads(fields['scope'])
    assert 'random_seed' not in scope and 'data_path' not in scope
    assert 'alarm_k' not in scope['annotation'] and 'alarm_k_local' not in scope['annotation']
    assert 'arrivals' not in scope['annotation']['stream'] and 'mixture' not in scope['annotation']['stream']
    assert 'injection_rounds' not in scope['config_fit']['adaptive_fedavg']
    for key, value in (('partition_mode', 'STRATIFIED'), ('num_clients', CLIENTS), ('num_rounds', ROUNDS),
                       ('train_size_pct', 10)):
        assert scope[key] == value
    assert scope['annotation']['arm'] == 'local' and scope['annotation']['min_region'] == 25
    assert scope['annotation']['stream']['window_size'] == 2000
    assert ' ' not in fields['scope']


# ------------------------------------------------- what may read the record
def test_reading_with_declarations_of_another_population_refuses(tmp_path, capsys):
    """The reader compares a complete record with the declared base, partition, client
    count, horizon and seeds, and refuses a mismatch."""
    assert run_script(tmp_path, three_good(tmp_path), *DECL) == 0
    record = str(tmp_path / 'alarm_k.txt')
    assert set_alarm_k.main(['--read', record, '--base', BASE, '--partition', 'STRATIFIED',
                             '--clients', str(CLIENTS), '--rounds', str(ROUNDS)]) == 0
    for decl in (['--base', 'wrong-base'], ['--partition', 'ONE_CLASS'], ['--clients', '4'],
                 ['--rounds', '41'], ['--seeds', '42,43,45']):
        assert set_alarm_k.main(['--read', record, '--base', BASE] + decl) == 4, decl
    assert 'this run declares 41' in capsys.readouterr().err


def test_a_record_that_is_not_whole_or_not_finite_is_not_usable(tmp_path):
    """A non-finite or non-numeric threshold, a missing scope, a zero client count, a
    missing horizon or an unparseable scope makes a record unusable."""
    assert run_script(tmp_path, three_good(tmp_path), *DECL) == 0
    good = (tmp_path / 'alarm_k.txt').read_text()
    assert set_alarm_k.select_validated(tmp_path / 'alarm_k.txt')[0] is not None
    for name, text in (('nan', good.replace('alarm_k_local=4.0', 'alarm_k_local=nan')),
                       ('inf', good.replace('alarm_k_local=4.0', 'alarm_k_local=inf')),
                       ('pooled', good.replace('alarm_k=3.0', 'alarm_k=-inf')),
                       ('word', good.replace('alarm_k=3.0', 'alarm_k=three')),
                       ('noscope', ' '.join(t for t in good.split() if not t.startswith('scope=')) + '\n'),
                       ('noclients', good.replace(f'clients={CLIENTS}', 'clients=0')),
                       ('norounds', good.replace(f'rounds={ROUNDS} ', ' ')),
                       ('badscope', good.replace('scope={', 'scope={{'))):
        p = tmp_path / f'record-{name}.txt'
        p.write_text(text)
        fields, why = set_alarm_k.select_validated(p)
        assert fields is None, (name, fields)
        assert set_alarm_k.main(['--read', str(p)]) == 4, name
    assert 'alarm_k_local=nan is not a finite number' in set_alarm_k.select_validated(tmp_path / 'record-nan.txt')[1]
    assert 'carries no scope' in set_alarm_k.select_validated(tmp_path / 'record-noscope.txt')[1]


def test_a_run_reserving_one_set_cannot_produce_a_record_claiming_another(tmp_path):
    """The reserved set a run recorded is checked when the record is written, not only at
    the run's entry."""
    dirs = [run_dir(tmp_path, f'r{s}', s, reserved_recorded='45,46,47') for s in (42, 43, 44)]
    assert run_script(tmp_path, dirs, '--base', BASE, '--seeds', '42,43,44',
                      '--partition', 'STRATIFIED', '--rounds', str(ROUNDS),
                      '--clients', str(CLIENTS), '--reserved-seeds', '48,49,50') == 2
    assert run_script(tmp_path, dirs, '--base', BASE, '--seeds', '42,43,44',
                      '--partition', 'STRATIFIED', '--rounds', str(ROUNDS),
                      '--clients', str(CLIENTS), '--reserved-seeds', '45,46,47') == 0
    assert 'reserved=45,46,47' in written(tmp_path)


def test_a_run_recording_no_reserved_set_is_unaffected(tmp_path):
    """Calibration runs that record no reserved set still bind."""
    assert run_script(tmp_path, three_good(tmp_path), *DECL) == 0


# ------------------------------------------- run evidence, class counts and the lifecycle recipe
def test_runs_in_directories_of_the_same_name_keep_their_own_evidence(tmp_path, capsys):
    """Evidence is keyed by the full path, not the basename, so `a/run`, `b/run` and `c/run`
    each keep their own, and the first run's intervening feedback, other condition, class
    count and components are all reported."""
    dirs = [run_dir(tmp_path/'a', 'run', 42, feedback='intervening', condition='another',
                    num_classes=34, components={**COMPONENTS, 'anchor': 'other'}),
            run_dir(tmp_path/'b', 'run', 43),
            run_dir(tmp_path/'c', 'run', 44)]
    assert run_script(tmp_path, dirs, *DECL) == 2
    err = capsys.readouterr().err
    for expected in ('feedback: the runs disagree', 'condition: the runs disagree',
                     'num_classes: the runs disagree', 'different sets of identity components'):
        assert expected in err, expected
    assert written(tmp_path) == ''


def test_the_same_directory_given_twice_is_refused(tmp_path, capsys):
    one = run_dir(tmp_path, 'r42', 42)
    assert run_script(tmp_path, [one, one, run_dir(tmp_path, 'r43', 43)], *DECL) == 2
    assert 'was given twice' in capsys.readouterr().err


def test_a_class_count_the_runs_did_not_record_is_refused(tmp_path, capsys):
    """A missing class count is refused, not defaulted to zero."""
    d = tmp_path/'noclasses'
    dirs = []
    for seed in (42, 43, 44):
        run = Path(run_dir(d, f'r{seed}', seed))
        started = json.loads((run/'started.json').read_text())
        started.pop('num_classes')
        (run/'started.json').write_text(json.dumps(started))
        dirs.append(str(run))
    assert run_script(d, dirs, *DECL) == 2
    assert 'a record has to say how many classes the corpus declares' in capsys.readouterr().err
    assert written(d) == ''


def test_a_class_count_that_is_not_the_design_s_is_refused(tmp_path, capsys):
    """The record's own components say how many classes the corpus declares."""
    d = tmp_path/'mismatch'
    dirs = [run_dir(d, f'r{s}', s, num_classes=34) for s in (42, 43, 44)]
    assert run_script(d, dirs, *DECL) == 2
    assert 'the design they wrote declares 8' in capsys.readouterr().err
    assert written(d) == ''


def test_the_reader_applies_the_producer_and_class_count_rules_too(tmp_path):
    """A record describing an intervening producer, no classes or another class count is
    refused on reading, as the recipe refuses to write one."""
    d = tmp_path/'reader'
    assert run_script(d, three_good(d), *DECL) == 0
    path = Path(d)/'alarm_k.txt'
    good = path.read_text()
    for token, replacement, expected in (
            ('feedback=observational', 'feedback=intervening', 'is not an observational producer'),
            ('num_classes=8', 'num_classes=0', 'num_classes=0 is not a positive count'),
            ('num_classes=8', 'num_classes=34', 'the design it stores declares 8')):
        path.write_text(good.replace(token, replacement))
        fields, why = set_alarm_k.select_validated(str(path))
        assert fields is None, (token, replacement)
        assert expected in why, why
    path.write_text(good)
    assert set_alarm_k.select_validated(str(path))[0] is not None


def test_a_condition_the_record_format_cannot_carry_is_refused(tmp_path, capsys):
    """The record is one whitespace-delimited line, so a condition such as `Half Benign`,
    which would read back as `Half`, is refused."""
    d = tmp_path/'spacey'
    dirs = [run_dir(d, f'r{s}', s, condition='Half Benign') for s in (42, 43, 44)]
    assert run_script(d, dirs, *DECL) == 2
    assert 'contains whitespace' in capsys.readouterr().err
    assert written(d) == ''


def test_appending_a_second_calibration_leaves_the_first_readable(tmp_path):
    """Each record keeps its own components sidecar, so appending a second calibration
    selects the later record and leaves the earlier one's identity readable."""
    d = tmp_path/'append'
    assert run_script(d, three_good(d), *DECL) == 0
    path = Path(d)/'alarm_k.txt'
    first, why = set_alarm_k.select_validated(str(path))
    assert first is not None, why

    other = {**COMPONENTS, 'anchor': 'a-later-export'}
    other_base = _oi.components_digest(other)
    later = [run_dir(d, f'later{s}', s, components=other, base=other_base) for s in (42, 43, 44)]
    argv = [t for k, v in DECLARATIONS.items() for t in (k, other_base if k == '--base' else v)]
    assert run_script(d, later, *argv) == 0
    assert len(records(d)) == 2

    # The later line is the one selected, and it reads.
    selected, why = set_alarm_k.select_validated(str(path))
    assert selected is not None, why
    assert selected['base'] == other_base and selected['components'] == other
    # The earlier one still has its own components beside it.
    stored, why = set_alarm_k.record_identity(path, first['base'])
    assert stored is not None, why
    assert stored[0] == COMPONENTS and stored[1] == first['base']


def test_a_lifecycle_run_set_still_calibrates_under_its_own_recipe(tmp_path):
    """Lifecycle runs write no started.json or procedure.json and their base is that
    pipeline's identity. `set_alarm_k.py` calibrates them without the observation files.

    The two recipes are told apart by the procedure identity in the run's own
    configuration, at the producing end as well as at the reading end.
    """
    d = tmp_path/'lifecycle'
    dirs = [run_dir(d, f'r{s}', s, procedure_identity=None) for s in (42, 43, 44)]
    for run in dirs:
        assert not (Path(run)/'procedure.json').exists()
        assert not (Path(run)/'started.json').exists()
    assert run_script(d, dirs, *DECL) == 0
    line = records(d)[0]
    fields = set_alarm_k.parse_record(line)
    assert not set_alarm_k.is_observation_record(fields)
    for absent in set_alarm_k.OBSERVATION_RECORD:
        assert absent not in fields, absent
    # The population fields are still derived from the runs.
    assert fields['partition'] == 'STRATIFIED' and fields['clients'] == str(CLIENTS)
    # No sidecar is written, and the record reads without one.
    assert not list(Path(d).glob('alarm_k.txt.identity-*.json'))
    read, why = set_alarm_k.select_validated(str(Path(d)/'alarm_k.txt'))
    assert read is not None, why
    assert 'components' not in read


def test_observation_runs_and_lifecycle_runs_cannot_calibrate_together(tmp_path, capsys):
    """One record, one recipe."""
    d = tmp_path/'mixed'
    dirs = [run_dir(d, 'r42', 42), run_dir(d, 'r43', 43),
            run_dir(d, 'r44', 44, procedure_identity=None)]
    assert run_script(d, dirs, *DECL) == 2
    assert 'a mixture of observation runs and lifecycle runs' in capsys.readouterr().err
    assert written(d) == ''


# ------------------------------------------- a run's own evidence against its recipe
def test_a_run_whose_marker_is_gone_but_whose_metadata_remains_is_refused(tmp_path, capsys):
    """Taking the procedure identity out of an observation run's configuration does not
    move it to the lifecycle recipe while its own metadata still says what it was: runs
    recording intervening feedback, no classes and components that do not reproduce their
    base are refused."""
    d = tmp_path/'downgraded'
    dirs = []
    for seed in (42, 43, 44):
        run = Path(run_dir(d, f'r{seed}', seed, feedback='intervening', num_classes=0,
                           components={**COMPONENTS, 'anchor': 'unrelated'}))
        cfg = yaml.safe_load((run/'config.yaml').read_text())
        cfg.pop('observation_procedure_identity')
        (run/'config.yaml').write_text(yaml.safe_dump(cfg))
        dirs.append(str(run))
    assert run_script(d, dirs, *DECL) == 2
    assert 'not calibrated under a recipe its own evidence contradicts' in capsys.readouterr().err
    assert written(d) == ''


def test_a_run_whose_two_records_of_itself_disagree_is_refused(tmp_path, capsys):
    """The feedback in started.json is compared with the run's own configuration. Because
    `calibration_scope` removes `annotation.feedback`, the record itself would carry no
    trace of a contradiction."""
    d = tmp_path/'disagree'
    dirs = [run_dir(d, f'r{s}', s, cfg_feedback='intervening') for s in (42, 43, 44)]
    assert run_script(d, dirs, *DECL) == 2
    err = capsys.readouterr().err
    assert "configuration records feedback 'intervening' and its started.json 'observational'" in err
    assert written(d) == ''


def test_a_run_whose_configuration_names_another_procedure_is_refused(tmp_path, capsys):
    """The configuration's procedure identity, the machine.txt base and the components
    the run wrote all name one procedure, or the record says two different things."""
    d = tmp_path/'twoprocedures'
    dirs = [run_dir(d, f'r{s}', s, procedure_identity='another-procedure') for s in (42, 43, 44)]
    assert run_script(d, dirs, *DECL) == 2
    err = capsys.readouterr().err
    assert 'its configuration names procedure another-procedure' in err
    assert 'machine.txt base is' in err and 'components it wrote digest to' in err
    assert written(d) == ''


def test_an_ordinary_record_passes_the_consumer_s_own_checks(tmp_path):
    """What the writer produces is what a consumer accepts, so the two ends cannot drift
    apart."""
    import calibration_compat as cc
    d = tmp_path/'endtoend'
    assert run_script(d, three_good(d), *DECL) == 0
    rec, why = set_alarm_k.select_validated(str(Path(d)/'alarm_k.txt'))
    assert rec is not None, why
    cc.require_observation_record(rec)


@pytest.mark.parametrize('name', ['none', 'undeclared', 'Half Benign', 'a=b'])
def test_a_condition_the_record_cannot_carry_is_refused_at_both_ends(tmp_path, capsys, name):
    """`none` is how the record writes an absent field and `undeclared` is the recipe's
    own marker for a run that named none, so a condition of either name would produce a
    record the reader could not tell from one that has none. The declaration is refused
    where it is written, and a run that reached the recipe carrying one is refused there
    too."""
    import observation_design as od
    design = json.loads(json.dumps(od.REPRODUCTION)) if hasattr(od, 'REPRODUCTION') else None
    if design is None:
        design = json.load(open(Path(__file__).resolve().parents[1]/'conditions'/'stratified10-26w-20pct.json'))
    design['name'] = name
    with pytest.raises(od.DesignError):
        od.validate(design)
    d = tmp_path/name.replace(' ', '_').replace('=', '_')
    dirs = [run_dir(d, f'r{s}', s, condition=name) for s in (42, 43, 44)]
    assert run_script(d, dirs, *DECL) == 2
    assert written(d) == ''


# ------------------------------------------- producer metadata as recorded
@pytest.mark.parametrize('value,why', [
    (None, 'a null value is refused at the client and the server'),
    ('absent', 'the key is absent, which is intervening at the client and the server'),
])
def test_a_producer_whose_configuration_states_no_feedback_is_refused(tmp_path, capsys, value, why):
    """A configuration with no feedback value, absent or null, is refused rather than
    skipping the comparison with started.json. The two are not the same thing at the
    client and the server: an absent key is `intervening`, which is the opposite of what a
    producer needs, and a null one becomes the string 'None' and is refused there."""
    d = tmp_path/f'nofeedback-{value}'
    dirs = []
    for seed in (42, 43, 44):
        run = Path(run_dir(d, f'r{seed}', seed))
        cfg = yaml.safe_load((run/'config.yaml').read_text())
        if value is None:
            cfg['annotation']['feedback'] = None
        else:
            cfg['annotation'].pop('feedback')
        (run/'config.yaml').write_text(yaml.safe_dump(cfg))
        dirs.append(str(run))
    assert run_script(d, dirs, *DECL) == 2
    err = capsys.readouterr().err
    assert 'its configuration records feedback None' in err
    assert why in err
    assert written(d) == ''


@pytest.mark.parametrize('field,value,message', [
    ('condition', None, 'which is not a name'),
    ('condition', '', 'which is not a name'),
    ('condition', 7, 'which is not a name'),
    ('num_classes', 8.0, 'not a positive whole number'),
    ('num_classes', '8', 'not a positive whole number'),
    ('num_classes', True, 'not a positive whole number'),
])
def test_producer_metadata_is_checked_as_recorded_not_after_conversion(tmp_path, capsys,
                                                                      field, value, message):
    """Values are checked as recorded, before any conversion: a JSON null condition would
    become the string 'None', and a class count of 8.0 compares equal to the design's 8
    but would be written as `num_classes=8.0`, which the reader refuses."""
    d = tmp_path/f'{field}-{value}'
    dirs = []
    for seed in (42, 43, 44):
        run = Path(run_dir(d, f'r{seed}', seed))
        started = json.loads((run/'started.json').read_text())
        started[field] = value
        (run/'started.json').write_text(json.dumps(started))
        dirs.append(str(run))
    assert run_script(d, dirs, *DECL) == 2
    assert message in capsys.readouterr().err
    assert written(d) == ''


def test_a_record_the_reader_would_refuse_is_not_appended(tmp_path, capsys):
    """A malformed validated line appended to a file becomes the selected record and
    hides the usable calibration above it. The line is read back before either file is
    touched, so a refused append leaves the earlier record exactly where it was."""
    d = tmp_path/'noappend'
    assert run_script(d, three_good(d), *DECL) == 0
    path = Path(d)/'alarm_k.txt'
    before = path.read_text()
    first, why = set_alarm_k.select_validated(str(path))
    assert first is not None, why

    # A second calibration whose partition the record format cannot carry.
    later = [run_dir(d, f'later{s}', s, partition='ONE CLASS') for s in (42, 43, 44)]
    argv = [t for k, v in DECLARATIONS.items() for t in (k, 'ONE CLASS' if k == '--partition' else v)]
    assert run_script(d, later, *argv) == 2
    assert path.read_text() == before, 'the refused append changed the record file'
    again, why = set_alarm_k.select_validated(str(path))
    assert again is not None, why
    assert again['base'] == first['base']


# ------------------------------------------- forged and repeated fields
def test_a_run_directory_name_cannot_forge_record_fields(tmp_path, capsys):
    """The record lists its producing directories by name in a line of whitespace-delimited
    key=value tokens, so a directory named `producer alarm_k=0.01 ... condition=forged`,
    here a symlink to a real run, is refused rather than writing those fields over the
    computed ones."""
    d = tmp_path/'forge'
    good = run_dir(d, 'r42', 42)
    forged = Path(d)/'producer alarm_k=0.01 alarm_k_local=0.02 condition=forged'
    forged.symlink_to(Path(good), target_is_directory=True)
    dirs = [str(forged), run_dir(d, 'r43', 43), run_dir(d, 'r44', 44)]
    assert run_script(d, dirs, *DECL) == 2
    assert 'a run directory name cannot contain whitespace' in capsys.readouterr().err
    assert written(d) == ''


def test_a_record_line_that_would_not_read_back_is_never_written(tmp_path):
    """`record_line` checks every value it is about to join and
    reads the line back before returning it, so no field is checked in one place only."""
    args = SimpleNamespace(base=BASE, seeds='42,43,44', reserved_seeds='48,49,50')
    derived = {'observation': True, 'partition': 'STRATIFIED', 'clients': 10, 'rounds': 23,
               'condition': CONDITION, 'num_classes': 8, 'feedback': FEEDBACK}
    detail = [('r42', 1.0, 1.0)]
    scope = {'num_clients': 10, 'observation_procedure_identity': BASE}
    line = set_alarm_k.record_line('validated', 3.0, 4.0, args, 2.5, 3.5, detail, scope,
                                   None, derived)
    assert set_alarm_k.parse_record(line)['condition'] == CONDITION
    for field, value in (('partition', 'ONE CLASS'), ('condition', 'a=b'),
                         ('feedback', 'observational plus')):
        with pytest.raises(set_alarm_k.RecordFieldError, match='whitespace or an equals sign'):
            set_alarm_k.record_line('validated', 3.0, 4.0, args, 2.5, 3.5, detail, scope,
                                    None, {**derived, field: value})
    with pytest.raises(set_alarm_k.RecordFieldError, match='whitespace or an equals sign'):
        set_alarm_k.record_line('validated', 3.0, 4.0, args, 2.5, 3.5,
                                [('r42 status=validated', 1.0, 1.0)], scope, None, derived)


def test_a_record_that_repeats_a_field_is_not_read(tmp_path):
    """A repeated field is ambiguous and refused, and the selection reads the parsed status
    rather than searching the line for the text of one."""
    d = tmp_path/'repeat'
    assert run_script(d, three_good(d), *DECL) == 0
    path = Path(d)/'alarm_k.txt'
    good = path.read_text().strip()
    with pytest.raises(set_alarm_k.RecordFieldError, match='repeats the field'):
        set_alarm_k.parse_record(good + ' alarm_k=0.01')
    path.write_text(good + ' alarm_k=0.01\n')
    fields, why = set_alarm_k.select_validated(str(path))
    assert fields is None and 'none that parses with status=validated' in why
    # A development record whose text contains the words does not become the selected one.
    path.write_text(good.replace('status=validated', 'status=development')
                    .replace('runs=', 'config=status=validated_runs=') + '\n')
    fields, why = set_alarm_k.select_validated(str(path))
    assert fields is None, why


def test_the_append_guard_applies_every_reader_requirement(tmp_path, capsys):
    """The append guard applies everything `select_validated` checks, not only
    `record_problems`. Components whose design declares a floating-point class count
    compare equal to the integer the run recorded, and the append is refused so the usable
    calibration above it stays selected."""
    d = tmp_path/'guard'
    assert run_script(d, three_good(d), *DECL) == 0
    path = Path(d)/'alarm_k.txt'
    before = path.read_text()
    first, why = set_alarm_k.select_validated(str(path))
    assert first is not None, why

    floaty = {**COMPONENTS, 'design': {'num_classes': 8.0}}
    base = _oi.components_digest(floaty)
    later = [run_dir(d, f'f{s}', s, components=floaty, base=base) for s in (42, 43, 44)]
    argv = [t for k, v in DECLARATIONS.items() for t in (k, base if k == '--base' else v)]
    assert run_script(d, later, *argv) == 2
    assert 'not a positive whole number' in capsys.readouterr().err
    assert path.read_text() == before, 'the refused append changed the record file'
    again, why = set_alarm_k.select_validated(str(path))
    assert again is not None and again['base'] == first['base'], why


# ------------------------------------------- components the reader would refuse
@pytest.mark.parametrize('components,message', [
    ({}, 'stores no identity components'),
    ({'anchor': 'a'}, 'carry no design block'),
    ({'anchor': 'a', 'design': {}}, 'carry no design block'),
    ({'anchor': 'a', 'design': {'subset_percent': 20}}, 'not a positive whole number'),
    ({'anchor': 'a', 'design': {'num_classes': None}}, 'not a positive whole number'),
])
def test_components_the_reader_would_refuse_are_not_appended(tmp_path, capsys, components, message):
    """The writer applies the reader's non-empty and class-count requirements, including
    when the stored design has no class count, so no validated record the reader would
    refuse is appended to hide the usable calibration above it."""
    d = tmp_path/f'components{abs(hash(message))}'
    assert run_script(d, three_good(d), *DECL) == 0
    path = Path(d)/'alarm_k.txt'
    before, sidecars = path.read_text(), sorted(q.name for q in Path(d).glob('*.identity-*.json'))
    first, why = set_alarm_k.select_validated(str(path))
    assert first is not None, why

    base = _oi.components_digest(components)
    later = [run_dir(d, f'x{s}', s, components=components, base=base) for s in (42, 43, 44)]
    argv = [t for k, v in DECLARATIONS.items() for t in (k, base if k == '--base' else v)]
    assert run_script(d, later, *argv) == 2
    assert message in capsys.readouterr().err
    assert path.read_text() == before, 'the refused append changed the record file'
    assert sorted(q.name for q in Path(d).glob('*.identity-*.json')) == sidecars
    again, why = set_alarm_k.select_validated(str(path))
    assert again is not None and again['base'] == first['base'], why


@pytest.mark.parametrize('local', [True, False])
def test_appending_to_a_file_with_no_final_newline_keeps_both_records(tmp_path, local):
    """A truncated write leaves a record file with no final newline. Appending starts a new
    line, so the two records stay on separate lines and neither is read as a repeated
    field."""
    d = tmp_path/f'newline{local}'
    assert run_script(d, three_good(d), *DECL) == 0
    path = Path(d)/'alarm_k.txt'
    path.write_text(path.read_text().rstrip('\n'))          # as a truncated write leaves it
    first, why = set_alarm_k.select_validated(str(path))
    assert first is not None, why

    other = {**COMPONENTS, 'anchor': 'a-later-export'}
    base = _oi.components_digest(other)
    later = [run_dir(d, f'l{s}', s, components=other, base=base, with_local=local)
             for s in (42, 43, 44)]
    argv = [t for k, v in DECLARATIONS.items() for t in (k, base if k == '--base' else v)]
    if not local:
        argv.append('--allow-missing-local')
    assert run_script(d, later, *argv) == 0
    assert len(records(d)) == 2, 'the two records did not end up on separate lines'
    selected, why = set_alarm_k.select_validated(str(path))
    assert selected is not None, why
    # A validated append becomes the selected record; a development one leaves the earlier
    # validated record selected rather than hiding it.
    assert selected['base'] == (base if local else first['base'])
