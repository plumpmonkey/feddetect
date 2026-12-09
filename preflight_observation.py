"""Drive the observation pipeline end to end at fixture scale, before a real run.

Two parts. Stages 1 to 5 check the shared core through the production components:
discovery from returned labels, expansion, label release, fitting and evaluation. Stages
6 onwards enter each runner's own `run()` against a miniature corpus built by
`observation_fixture`, because a shared-core check never reaches a runner's entry
sequence, its logging, its execution backend, its aggregation or the artefacts it leaves
behind.

    python preflight_observation.py              # everything
    python preflight_observation.py --core-only  # stages 1 to 5, seconds rather than minutes
    python preflight_observation.py --keep DIR   # keep the fixture and its runs for inspection

It writes nothing outside its temporary directory unless --keep is given. Exits non-zero
on the first stage that fails.
"""
import argparse
import contextlib
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

INITIAL = [0, 1, 7]
ARRIVING = 2
UNCONFIRMED = 4


STAGES = 18


def stage(n, what):
    print(f'  [{n}/{STAGES}] {what}', flush=True)


def check(condition, message):
    if not condition:
        raise AssertionError(message)



# ------------------------------------------------------- serial against a worker pool
# The only fields two executions of one run cannot reproduce: the wall-clock timings, the
# process that did the work, and the memory watch's readings, which are properties of the
# machine and of how many processes were alive. Everything else in these files is a
# decision, and any difference in one is reported.
IGNORED_KEYS = ('fit_seconds', 'seconds', 'elapsed_seconds', 'pid',
                'peak_process_rss_bytes', 'peak_process_uss_bytes', 'peak_tree_processes',
                'minimum_system_available_bytes', 'maximum_system_swap_growth_bytes',
                'memory_margin_passed')
# Written by the server in the parent from the clients' reports, so it carries their
# timings and is compared by key rather than by byte, like the reports themselves.
TIMED_ANNOTATION_FILES = 'reports_round_'


def json_diff(first, second, where, diffs, dropped):
    """Compare two decoded JSON values, recording each difference under its own path.

    Key sets are compared at every level rather than at the top only, and they include the
    ignored names, because what the list ignores is a field's value and never its presence.
    """
    if isinstance(first, dict) and isinstance(second, dict):
        dropped.update(k for side in (first, second) for k in side if k in IGNORED_KEYS)
        # The whole key set, ignored names included: what is ignored is a field's value,
        # never its presence, so a run that stopped writing one is still a difference.
        if set(first) != set(second):
            diffs.append(f'{where}: keys {sorted(set(first) ^ set(second))} are in one run only')
        for key in sorted((set(first) & set(second)) - set(IGNORED_KEYS)):
            json_diff(first[key], second[key], f'{where}.{key}', diffs, dropped)
    elif isinstance(first, list) and isinstance(second, list):
        if len(first) != len(second):
            diffs.append(f'{where}: {len(first)} entries against {len(second)}')
        else:
            for i, (one, other) in enumerate(zip(first, second)):
                json_diff(one, other, f'{where}[{i}]', diffs, dropped)
    elif first != second:
        diffs.append(f'{where}: {first!r} against {second!r}')


def compare_runs(first, second):
    """Every artefact the annotated arm leaves, compared file by file.

    Returns `(differences, dropped)`: a list of named differences, each naming the file and
    the array, key or entry that moved, and the set of ignored keys the comparison met. It
    returns rather than raises so that a failure says which artefact went first.
    """
    import json
    import pickle
    first, second = Path(first), Path(second)
    diffs = []
    dropped = set()

    def both(pattern):
        """The file list itself is compared: a run that wrote fewer files differs."""
        names = sorted(p.name for p in first.glob(pattern))
        other = sorted(p.name for p in second.glob(pattern))
        if names != other:
            diffs.append(f'{pattern}: file list differs; '
                         f'{sorted(set(names) ^ set(other))} is in one run only')
        return [n for n in names if n in set(other)]

    for name in both('r??-*.npz'):
        with np.load(first/name) as a, np.load(second/name) as b:
            if a.files != b.files:
                diffs.append(f'{name}: arrays {a.files} against {b.files}')
                continue
            for key in a.files:
                if not np.array_equal(a[key], b[key]):
                    diffs.append(f'{name}: array {key} differs')

    for name in both('r??-c?.json') + both('r??-aggregate.json'):
        json_diff(json.loads((first/name).read_text()),
                  json.loads((second/name).read_text()), name, diffs, dropped)

    # The per-client lifecycle state, byte for byte: the ledgers, the backlogs, the state
    # files, the resolved and score stores, the moments and the snapshot store, which is
    # where a difference in what the core decided would show first.
    names = sorted(str(p.relative_to(first/'annotation'))
                   for p in (first/'annotation').rglob('*') if p.is_file())
    other = sorted(str(p.relative_to(second/'annotation'))
                   for p in (second/'annotation').rglob('*') if p.is_file())
    if names != other:
        diffs.append(f'annotation/: files {sorted(set(names) ^ set(other))} are in one run only')
    for name in [n for n in names if n in set(other)]:
        a, b = (first/'annotation'/name), (second/'annotation'/name)
        if name.startswith(TIMED_ANNOTATION_FILES):
            json_diff(json.loads(a.read_text()), json.loads(b.read_text()),
                      f'annotation/{name}', diffs, dropped)
        elif a.read_bytes() != b.read_bytes():
            diffs.append(f'annotation/{name}: bytes differ ({a.stat().st_size} against {b.stat().st_size})')

    with (first/'history.pkl').open('rb') as fa, (second/'history.pkl').open('rb') as fb:
        a, b = pickle.load(fa).metrics_centralized, pickle.load(fb).metrics_centralized
    if set(a) != set(b):
        diffs.append(f'history.pkl: metrics {sorted(set(a) ^ set(b))} are in one run only')
    for key in sorted(set(a) & set(b)):
        if a[key] != b[key]:
            diffs.append(f'history.pkl: metrics_centralized[{key!r}] differs')

    a = json.loads((first/'complete.json').read_text())
    b = json.loads((second/'complete.json').read_text())
    for key in ('confirmations', 'would_confirm'):
        if a.get(key) != b.get(key):
            diffs.append(f'complete.json: {key} is {a.get(key)!r} against {b.get(key)!r}')
    return diffs, dropped



# ---------------------------------------------------------------- the runner stages
REQUIRED_ARTEFACTS = ('stdout.log', 'started.json', 'complete.json')


def artefacts(run, what, extra=()):
    """A run directory carries its own log, its own metadata and its own code."""
    for name in REQUIRED_ARTEFACTS + tuple(extra):
        path = run/name
        check(path.exists(), f'{what}: {name} is missing from the run directory')
        check(path.stat().st_size > 0 if path.is_file() else any(path.iterdir()),
              f'{what}: {name} is empty')
    log = (run/'stdout.log').read_text()
    check('ROUND 1' in log, f'{what}: stdout.log holds no round output')
    return log


def self_contained(run, what, tmp, test_rows=None):
    """Copy the directory somewhere else and read it there, as an archive would.

    `test_rows`, the common test population's per-class counts, turns the confusion checks
    from shape into conservation: every round's matrix must count exactly those rows.
    """
    import json
    copy = Path(tmp)/f'copied-{run.name}'
    shutil.copytree(run, copy, symlinks=True)
    log = artefacts(copy, f'{what} (copied)')
    started = json.loads((copy/'started.json').read_text())
    complete = json.loads((copy/'complete.json').read_text())
    test_population = sum(test_rows) if test_rows is not None else None
    check('base' in started and 'provenance' in started,
          f'{what}: the copy carries no procedure identity or provenance')
    check(complete.get('rounds'), f'{what}: the copy records no round count')
    check((copy/'source').is_dir() and any((copy/'source').iterdir()),
          f'{what}: the copy carries no source snapshot')
    import observation_identity as oi
    from build_observation_data import sha
    procedure = json.loads((copy/'procedure.json').read_text())
    check(oi._digest(procedure) == started['base'], f'{what}: saved procedure identity differs')
    for name, expected in {**procedure['code'], **started['code']}.items():
        check(sha(copy/'source'/name) == expected, f'{what}: missing or altered source {name}')
    n = int(started.get('num_classes', 8))
    axes = [f'class{i}' for i in range(n)]
    # Every round the run says it completed, so that a missing file is found: a loop over
    # `glob` would check only the files present.
    rounds = int(complete['rounds'])
    found = sorted(int(f.name[1:3]) for f in copy.glob('r??-aggregate.json'))
    check(found == list(range(1, rounds + 1)),
          f'{what}: aggregate records for rounds {found}, not 1 to {rounds}')
    for rd in found:
        record = copy/f'r{rd:02d}-aggregate.json'
        d = json.loads(record.read_text())
        check(d.get('confusion_rows') == axes and d.get('confusion_columns') == axes,
              f'{what}: {record.name} has missing or wrong confusion axes')
        # And the matrix under those names is that shape. Naming the axes says what the
        # rows and columns mean, not how many there are: `len(confusion)` counts rows
        # only, so a 34 by 8 matrix under 34 axis names would pass an axis check alone.
        rows = d.get('confusion') or []
        check(len(rows) == n and all(len(r) == n for r in rows),
              f'{what}: {record.name} confusion is {len(rows)} by '
              f'{sorted(set(len(r) for r in rows))}, not {n} by {n}')
        # And it counts the evaluation population. A correctly shaped matrix of zeros is
        # the right shape and no measurement at all. The row totals are the true-class
        # counts of the common test population, which is a conservation law and not an
        # accuracy target, so it holds on synthetic rows as well as real ones.
        total = sum(sum(r) for r in rows)
        check(test_population is None or total == test_population,
              f'{what}: {record.name} confusion counts {total} observations, not the '
              f'test population of {test_population}')
        if test_rows is not None:
            check([sum(r) for r in rows] == test_rows,
                  f'{what}: {record.name} confusion row totals are not the test '
                  f'population\'s class counts')
    return log, started, complete


def _ledger_entries(run, cid):
    path = run/'annotation'/f'client_{cid}_ledger.json'
    return len(json_load(path)) if path.is_file() else 0


def _client_state(run, cid):
    path = run/'annotation'/f'client_{cid}_state.json'
    return json_load(path) if path.is_file() else {}


def json_load(path):
    import json
    return json.loads(Path(path).read_text())


SMALL_TAU = -8.0


def small_threshold_record(record_path, out_path, tau=SMALL_TAU):
    """The record at `record_path` with its threshold set to `tau`: the same base, scope,
    seeds and reserved set, so it binds to the same procedure and is consumed under the
    same rules, and a threshold a shifted stream crosses. The conformal record is
    rewritten whole, every stream score at `tau`, because the reader recomputes the
    threshold from the scores and refuses a record whose threshold they do not give."""
    lines = [l for l in Path(record_path).read_text().splitlines() if l.strip()]
    validated = [l for l in lines if l.startswith('calibration ') and ' status=validated ' in f' {l} ']
    tokens = validated[-1].split()
    fields = dict(t.partition('=')[::2] for t in tokens[1:])
    value = repr(float(tau))
    rewritten = {'alarm_tau': value, 'stream_scores': ','.join([value] * int(fields['k']))}
    out = [tokens[0]] + [f'{t.partition("=")[0]}={rewritten[t.partition("=")[0]]}' if t.partition('=')[0] in rewritten else t
                         for t in tokens[1:]]
    Path(out_path).write_text(' '.join(out) + '\n')
    # The identity components travel with it: a record whose components do not reproduce
    # its base is refused, and this copy keeps the base it was derived from.
    import shutil
    import set_alarm_k
    base = dict(t.partition('=')[::2] for t in tokens[1:])['base']
    shutil.copyfile(set_alarm_k.identity_path(record_path, base),
                    set_alarm_k.identity_path(out_path, base))
    return out_path


# What the two legs establish is that the counts read from a manifest are the counts the
# runners then use: the arrays, the heads, the confusion axes, the per-client reports and
# the record's own fields. That is a claim about dimensions and not about supply, so the
# legs run the declared fixtures at a shorter horizon and a smaller window than the
# fixtures themselves carry: four 300-row intervals over seven rounds check the same
# things as six 600-row intervals over nine, in about a third of the time.
SHORTER = {'window_size': 300, 'observation_intervals': 4, 'final_round': 7,
           'subset_percent': 40}

DIMENSION_LEGS = (
    ('fine34', 'thirty-four classes', 'FINE_DESIGN',
     {**SHORTER, 'name': 'fixture-fine34-leg'}),
    ('loo7', 'seven clients', 'FIXTURE_DESIGN', {
        **SHORTER, 'name': 'fixture-loo7', 'clients': 7,
        'history': {'source': 'draw', 'fraction': 0.35, 'roles': [0.6, 0.2, 0.2]},
        'ownership': {'family': 'LEAVE_ONE_OUT', 'absent': {'0': 7, '1': 2, '2': 4}}}),
)


def dimension_leg(work, label, what, design, stage_number):
    """Every role, on a corpus of another shape than the production one.

    Stages 6 to 16 all run on one ten-client, eight-class fixture, so what they establish
    about the runners is established at one set of dimensions. The counts are read from
    the manifest everywhere, and the arrays, the heads, the confusion axes and
    the per-client reports all follow from them; whether they really do is a claim no
    eight-class ten-client run can make. These two legs make it, by running every role on
    a fixture that differs in exactly one dimension each.

    `keep` is not honoured here: these legs build into `work` like the rest.
    """
    import json
    import observation_fixture as of
    import observation_identity as oi
    import observation_protocol as op
    import run_observation_annotated as annotated
    import run_observation_chronological as chronological
    import run_observation_supervised as supervised
    import set_alarm_k

    stage(stage_number, f'every role at {what}')
    n, K, final = design['num_classes'], design['clients'], design['final_round']
    initial = sorted(design['initial_classes'])
    root = work/label
    calib = of.build_fixture(root, seed=42, design=design, name='data42')
    control = of.build_fixture(root, seed=45, design=design, export=calib.export, name='data45')
    manifest = calib.manifest
    check(manifest['num_classes'] == n and len(manifest['clients']) == K,
          f'{label}: the corpus declares {manifest["num_classes"]} classes and '
          f'{len(manifest["clients"])} clients')
    # Every declared arrival really presents rows. A class no client holds presents none;
    # the supply check refuses such a corpus at build, and this is the other side of that
    # refusal.
    for arrival in design['arrivals']:
        presented = sum(sum(row) for row in manifest['arrival_presentation'][str(arrival['class'])])
        check(presented > 0, f'{label}: declared arrival {arrival["class"]} presents nothing')
    if n != 8:
        # The common test population is the recovered subtypes beside the export, not the
        # export's own eight-class labels; the corpus link and the identity both say so.
        target = (calib.data/'test_y.npy').resolve()
        check(target.name == 'test_y34.npy' and target.parent.name.endswith('-test-subtypes'),
              f'{label}: the corpus test labels are {target}')
        check(len(np.unique(np.load(calib.data/'test_y.npy'))) > 8,
              f'{label}: the test population carries eight or fewer distinct labels')

    with of.fixture_source(calib.export):
        identity = oi.procedure_identity(calib.data, manifest)[0]
        heldout = set(op.roles_for_client(calib.data, 0, known_only=True)['heldout'])
        check(heldout == set(range(n)) - set(initial),
              f'{label}: client 0 holds out {sorted(heldout)}')
        cfg = op.configuration(calib.data, work/'unused', known_only=True,
                               procedure_identity=identity, role='calibration')
        check((cfg['num_classes'], cfg['num_clients']) == (n, K),
              f'{label}: the configuration says {cfg["num_classes"]} classes, '
              f'{cfg["num_clients"]} clients')
        check(cfg['config_fit']['adaptive_fedavg']['initial_selected_classes'] == initial,
              f'{label}: the configuration\'s initial set is not the declaration\'s')

        # The common test population's per-class counts, which every round's confusion
        # matrix has to account for exactly.
        test_rows = np.bincount(np.load(calib.data/'test_y.npy'), minlength=n).tolist()
        check(sum(test_rows) > 0, f'{label}: the common test population is empty')

        runs = {}
        supervised.run(calib.data, root/'supervised', seed=42, workers=1)
        runs['supervised'] = self_contained(root/'supervised', f'{label} supervised', root, test_rows)
        chronological.run(calib.data, root/'chronological', seed=42, workers=1)
        runs['chronological'] = self_contained(root/'chronological', f'{label} chronological', root, test_rows)
        annotated.run(calib.data, root/'calibration', calibration=None, seed=42,
                      role='calibration', reserved_seeds='45,46,47', acquisition='session')
        runs['calibration'] = self_contained(root/'calibration', f'{label} calibration', root, test_rows)
        cal_started = runs['calibration'][1]

        record_path = root/'alarm.txt'
        argv = ['set_alarm_k.py', str(root/'calibration'), '--write', '--output', str(record_path),
                '--base', cal_started['base'], '--code', cal_started['code_identity'],
                '--seeds', '42', '--reserved-seeds', '45,46,47', '--alpha', '0.5',
                '--partition', 'STRATIFIED', '--rounds', str(final), '--clients', str(K)]
        saved = sys.argv
        sys.argv = argv
        try:
            set_alarm_k.main()
        finally:
            sys.argv = saved
        record, why = set_alarm_k.select_validated(str(record_path))
        check(record is not None, f'{label}: the calibration record did not validate: {why}')
        check(int(record['clients']) == K,
              f'{label}: the record declares {record["clients"]} clients, not {K}')
        check(int(json.loads(record['scope'])['num_classes']) == n,
              f'{label}: the record\'s scope declares {json.loads(record["scope"])["num_classes"]} classes')

        annotated.run(control.data, root/'control', calibration=record_path, seed=45,
                      role='control', acquisition='session')
        runs['control'] = self_contained(root/'control', f'{label} control', root, test_rows)
        annotated.run(calib.data, root/'arrival', calibration=record_path, seed=42,
                      role='arrival', acquisition='session')
        runs['arrival'] = self_contained(root/'arrival', f'{label} arrival', root, test_rows)
        annotated.run(calib.data, root/'nonadaptive', calibration=record_path, seed=42,
                      role='nonadaptive', acquisition='session')
        runs['nonadaptive'] = self_contained(root/'nonadaptive', f'{label} nonadaptive', root, test_rows)

    # `self_contained` has already held every run's confusion axes to its own declared
    # class count. What is left is that the count is this design's, that the federation was
    # this wide, and that the head is the initial set and not the class space.
    # A producer stops after its monitoring horizon; every other role runs to the final round.
    horizon = int(manifest['initial_training_rounds']) + int(manifest['observation_intervals'])
    for name, (_, started, complete) in runs.items():
        run_dir = root/name
        last = horizon if name == 'calibration' else final
        check(started['num_classes'] == n and started['clients'] == K,
              f'{label} {name}: recorded {started["num_classes"]} classes, {started["clients"]} clients')
        check(complete['rounds'] == last,
              f'{label} {name}: completed {complete["rounds"]} rounds, not {last}')
        check(len(list(run_dir.glob('r??-c?.json'))) == last*K,
              f'{label} {name}: {len(list(run_dir.glob("r??-c?.json")))} per-client reports, '
              f'not {last}*{K}')
        # `self_contained` has held every round's confusion to n by n and to the axis
        # names of this run's own declared count; what is left is that the count is the
        # declaration's, which the check above makes.
    for name in ('calibration', 'control', 'arrival', 'nonadaptive'):
        # `mapping`, dataset class to neuron. Round 1 is before any confirmation, so it is
        # the initial set and its neurons are 0..len-1 in the declaration's own order.
        mapping = {int(k): int(v) for k, v in json_load(root/name/'r01-aggregate.json')['mapping'].items()}
        check(sorted(mapping) == initial,
              f'{label} {name}: the round-1 head is {sorted(mapping)}, not the declared {initial}')
        check(sorted(mapping.values()) == list(range(len(initial))),
              f'{label} {name}: the initial neurons are {sorted(mapping.values())}')
    print(f'      {label}: {len(runs)} roles, {n} classes, {K} clients, {final} rounds each')


def dimension_stages(work):
    """Stages 17 and 18: the same runners at other dimensions.

    They cost about as much again as stages 6 to 16 together, and they are the only checks
    in this file that the counts read from a manifest are the counts the runners then use.
    They build their own corpora and share nothing with the earlier stages, so
    `--dimensions-only` runs them alone.
    """
    import json
    import observation_design as od
    import observation_fixture as of
    for number, (label, what, base, over) in enumerate(DIMENSION_LEGS, start=17):
        design = json.loads(json.dumps(getattr(of, base)))
        design.update(over)
        dimension_leg(work, label, what, od.validate(design), number)


def runner_stages(work, keep):
    """Stages 6 to 16: each runner's own entry point, at fixture scale."""
    import json
    import observation_fixture as of
    import run_observation_annotated as annotated
    import run_observation_chronological as chronological
    import run_observation_supervised as supervised
    import set_alarm_k

    stage(6, 'build a fixture corpus two seeds share')
    calib = of.build_fixture(work, seed=42, name='data42')
    control = of.build_fixture(work, seed=45, export=calib.export, name='data45')
    with of.fixture_source(calib.export):
        import observation_identity as oi
        ida = oi.procedure_identity(calib.data, calib.manifest)[0]
        idb = oi.procedure_identity(control.data, control.manifest)[0]
        check(ida == idb, 'two seeds of one design must share a procedure identity')
        check(calib.manifest['files'] != control.manifest['files'],
              'two seeds must not produce identical corpora')
        K = len(calib.manifest['clients'])
        initial = set(calib.design['initial_classes'])

        stage(7, 'the chronological reference, serial')
        serial = work/'runs/chronological-serial'
        chronological.run(calib.data, serial, seed=42, workers=1)
        log, started, complete = self_contained(serial, 'chronological serial', work)
        check(started['execution_backend'] == 'serial_production_annotation_core',
              f'serial run declares backend {started["execution_backend"]!r}')
        check(started['concurrent_clients'] == 1, 'serial run declares more than one client at once')
        final = calib.design['final_round']
        check(complete['rounds'] == final and complete['client_fits'] == final*K,
              f'chronological completed {complete["rounds"]} rounds, {complete["client_fits"]} fits')
        check(len(list(serial.glob('r??-c?.json'))) == final*K, 'a per-client report is missing')
        # The reference is aligned with the method arm: it
        # starts at the declared initial outputs and gains one for each arriving class
        # before the first round a client can fit it, never earlier and never skipped.
        check(started['initial_classes'] == sorted(initial),
              f'the reference starts from {started["initial_classes"]}, not {sorted(initial)}')
        with np.load(serial/'r01-aggregate.npz') as z:
            check(z[z.files[-1]].shape == (len(initial),),
                  f'round 1 head is {z[z.files[-1]].shape}, not the {len(initial)} initial outputs')
        t0 = calib.design['initial_training_rounds']
        lag = calib.design['label_release_lag']
        # the corpus design's arrivals are (class, onset, per client per window) triples
        want = [{'round': onset+t0+lag, 'class': cls, 'neuron': len(initial)+i}
                for i, (cls, onset, _) in enumerate(sorted(calib.design['arrivals'], key=lambda a: (a[1], a[0])))]
        check(complete['expansions'] == want,
              f'the reference expanded {complete["expansions"]}, the schedule gives {want}')
        labels = complete['labels']
        check(labels['stream_labels_supplied']
              == K*calib.design['observation_intervals']*calib.design['window_size'],
              'the reference did not supply a label for every presented observation')
        check(labels['training_presentations'] > labels['stream_labels_supplied'],
              'training presentations are not recorded apart from supplied labels')
        # Labels are counted when supplied, at presentation; the fit sees them one lag later.
        M, W = calib.design['observation_intervals'], calib.design['window_size']
        at_last = json.loads((serial/f'r{t0+M:02d}-aggregate.json').read_text())
        check(at_last['stream_labels_supplied'] == K*M*W
              and at_last['stream_labels_released'] == K*max(0, M-lag)*W,
              f'round {t0+M}: {at_last["stream_labels_supplied"]} labels counted as supplied and '
              f'{at_last["stream_labels_released"]} as released; every window has been presented '
              f'and the last {lag} not yet released')

        stage(8, 'the same reference under worker processes gives the same weights')
        pooled = work/'runs/chronological-pool'
        chronological.run(calib.data, pooled, seed=42, workers=3)
        _, started_pool, complete_pool = self_contained(pooled, 'chronological pool', work)
        check(started_pool['execution_backend'] == 'process_pool_production_annotation_core',
              f'pooled run declares backend {started_pool["execution_backend"]!r}')
        check(started_pool['concurrent_clients'] == 3, 'pooled run declares the wrong worker count')
        pids = {json.loads(f.read_text())['pid'] for f in pooled.glob('r01-c?.json')}
        check(len(pids) > 1, f'the pool ran every client in one process: pids {pids}')
        check(os.getpid() not in pids, 'a pooled client ran in the parent process')
        for rd in (1, final):
            a = np.load(serial/f'r{rd:02d}-aggregate.npz')
            b = np.load(pooled/f'r{rd:02d}-aggregate.npz')
            for k in a.files:
                check(np.array_equal(a[k], b[k]),
                      f'round {rd}: the pooled backend produced different weights in {k}. '
                      'Client seeding or aggregation order is not isolated.')
        check(complete_pool['peak_tree_processes'] >= 2,
              'the memory watch saw no worker processes')

        stage(9, 'the conventional supervised reference')
        sup = work/'runs/supervised'
        supervised.run(calib.data, sup, seed=42, workers=2)
        _, started_sup, complete_sup = self_contained(sup, 'supervised', work)
        check(started_sup['head'].startswith('complete 8-class'),
              f'the reference head is {started_sup["head"]!r}')
        check(started_sup['label_release_lag'] == 0, 'the full-access reference must not delay labels')
        rows = json.loads((sup/'r01-c0.json').read_text())['distinct_fitted']
        check(rows == calib.manifest['clients'][0]['training_rows'],
              f'the reference fitted {rows} rows, not the whole partition')

        stage(10, 'a failing client leaves a diagnosable run directory')
        broken = work/'runs/chronological-broken'
        original = chronological.fit_indexed
        def explode(*a, **k):
            raise RuntimeError('induced fit failure for the preflight')
        chronological.fit_indexed = explode
        try:
            chronological.run(calib.data, broken, seed=42, workers=1)
        except RuntimeError:
            pass
        else:
            raise AssertionError('a failing client must not complete the run')
        finally:
            chronological.fit_indexed = original
        check((broken/'failed.json').exists(), 'a failed run records no failed.json')
        text = (broken/'stdout.log').read_text()
        check('induced fit failure' in text,
              'the traceback of a failed run must reach its own stdout.log')
        for cid in range(K):
            mode = (calib.data/f'x{cid}.npy').stat().st_mode & 0o200
            check(mode, f'client {cid} array left read-only after a failure')
        failed_copy = work/'copied-chronological-broken'
        shutil.copytree(broken, failed_copy)
        check('induced fit failure' in (failed_copy/'stdout.log').read_text(),
              'copied failure lost its traceback')
        check(json.loads((failed_copy/'failed.json').read_text()).get('error'),
              'copied failure lost its error record')

        stage(11, 'observational calibration under the session policy, then a control on a reserved seed')
        cal_run = work/'runs/calibration'
        try:
            annotated.run(calib.data, work/'runs/refused-drain-producer', calibration=None, seed=42,
                          role='calibration', reserved_seeds='45,46,47', acquisition='drain')
        except ValueError as exc:
            check('session policy only' in str(exc), f'unexpected refusal: {exc}')
        else:
            raise AssertionError('a calibration producer ran under a policy other than session')
        annotated.run(calib.data, cal_run, calibration=None, seed=42, role='calibration',
                      reserved_seeds='45,46,47', acquisition='session')
        cal_log, cal_started, cal_complete = self_contained(
            cal_run, 'calibration', work, )
        check(cal_started['role'] == 'calibration', 'the producer did not record its role')
        check(cal_started['feedback'] == 'observational' and cal_started['adaptation'] == 'enabled',
              'the producer did not record observational feedback')
        check(cal_started['execution_backend'] == 'serial_production_annotation_core',
              'the annotated arm must declare the serial backend')
        check(not cal_complete['confirmations'],
              f'a known-only stream confirmed {cal_complete["confirmations"]}')
        # Observational: the statistics are recorded and nothing is acquired on them.
        check(all(_ledger_entries(cal_run, cid) == 0 for cid in range(K)),
              'an observational calibration revealed a label')
        check(all(not _client_state(cal_run, cid).get('sessions') for cid in range(K)),
              'an observational calibration opened a session')
        # A version-2 producer stops after its last monitoring round.
        last_cal = int(calib.manifest['initial_training_rounds']) + int(calib.manifest['observation_intervals'])
        check(int(cal_complete['rounds']) == last_cal and cal_complete.get('final_round') == final,
              f'the producer ran {cal_complete["rounds"]} rounds, not its monitoring horizon {last_cal}')
        cal_ann = [json.loads((cal_run/f'r{rd:02d}-aggregate.json').read_text())['annotation']
                   for rd in range(1, last_cal+1)]
        check(all(a.get('ann_feedback') == 'observational' and not a.get('ann_alarm')
                  and not a.get('ann_alarm_regions') for a in cal_ann),
              'an observational calibration raised or broadcast an alarm')
        check(any(k.startswith('ann_score_') and k != 'ann_score_min' for a in cal_ann for k in a),
              'the observational calibration recorded no region-window score')
        # Stopping after the monitoring horizon changes nothing the record reads: the same
        # producer run to the design's final round has the same monitoring prefix, every
        # server decision and every client statistic.
        full_run = work/'runs/calibration-full'
        annotated.run(calib.data, full_run, calibration=None, seed=42, role='calibration',
                      reserved_seeds='45,46,47', acquisition='session', stop_after_monitoring=False)
        full_complete = json.loads((full_run/'complete.json').read_text())
        check(int(full_complete['rounds']) == final and not full_complete['stopped_after_monitoring'],
              f'the full-length producer ran {full_complete["rounds"]} rounds, not {final}')
        for rd in range(1, last_cal+1):
            a = json.loads((cal_run/f'r{rd:02d}-aggregate.json').read_text())['annotation']
            b = json.loads((full_run/f'r{rd:02d}-aggregate.json').read_text())['annotation']
            check(a == b, f'round {rd}: the stopped and the full producer decided differently')
            for cid in range(K):
                ra = json.loads((cal_run/f'r{rd:02d}-c{cid}.json').read_text())
                rb = json.loads((full_run/f'r{rd:02d}-c{cid}.json').read_text())
                keys = sorted(k for k in set(ra) | set(rb) if k.startswith(('win_', 'version')))
                check(all(ra.get(k) == rb.get(k) for k in keys),
                      f'round {rd} client {cid}: the stopped and the full producer monitored differently')
        record_path = work/'alarm.txt'
        argv = ['set_alarm_k.py', str(cal_run), '--write', '--output', str(record_path),
                '--base', cal_started['base'], '--code', cal_started['code_identity'],
                '--seeds', '42', '--reserved-seeds', '45,46,47', '--alpha', '0.5',
                '--partition', 'STRATIFIED', '--rounds', str(final), '--clients', str(K)]
        saved = sys.argv
        sys.argv = argv
        try:
            set_alarm_k.main()
        finally:
            sys.argv = saved
        record, why = set_alarm_k.select_validated(str(record_path))
        check(record is not None, f'the calibration record did not validate: {why}')

        control_run = work/'runs/control'
        annotated.run(control.data, control_run, calibration=record_path, seed=45, role='control',
                      acquisition='session')
        _, ctrl_started, ctrl_complete = self_contained(control_run, 'control', work)
        check(ctrl_started['feedback'] == 'intervening', 'a consumer did not record intervening feedback')
        check(not ctrl_complete['confirmations'],
              f'the reserved control confirmed {ctrl_complete["confirmations"]}')
        check(ctrl_started['base'] == cal_started['base'],
              'the control did not recompute the calibration procedure identity')
        source = ctrl_started.get('calibration_source') or {}
        check(source.get('record_procedure_identity') == record['base']
              and source.get('run_procedure_identity') == ctrl_started['base']
              and source.get('same_source') is True,
              f'the control did not record the record\'s procedure identity beside its own: {source}')

        stage(12, 'a record from another execution backend is refused')
        import calibration_compat as cc
        import observation_protocol as op
        run_components = oi.procedure_identity(calib.data, calib.manifest)[1]
        cfg = op.configuration(calib.data, work/'unused', known_only=True,
                               procedure_identity=ida, workers=4)
        try:
            cc.validate_calibration(record, cfg, run_components)
        except ValueError:
            pass
        else:
            raise AssertionError(
                'a serial calibration record was accepted by a run declaring a worker pool')
        # The same refusal through the runner's own entry sequence. The arm accepts a
        # worker pool; what it refuses is reading a serial record under one.
        try:
            annotated.run(calib.data, work/'runs/refused', calibration=record_path, seed=42,
                          role='arrival', workers=4)
        except ValueError as exc:
            check('scope differs at' in str(exc)
                  and any(k in str(exc) for k in ('execution_backend', 'concurrent_clients')),
                  f'unexpected refusal: {exc}')
        else:
            raise AssertionError('a pooled run read a calibration record produced serially')
        check(not (work/'runs/refused').exists(), 'the refused run left a directory behind')

        stage(13, 'the acquisition session contract, both arms, through the runner')
        # The two acquisition policies, entered through the runner rather than the in-process federation, so the entry sequence,
        # the logging and the run artefacts are covered for each. What the contract does
        # once inside is established by tests/test_protocol_fixtures.py, not here.
        import acquisition_sessions as sessions
        for policy, trigger in (('session', 'alarm'), ('periodic', 'schedule')):
            cfg = op.configuration(calib.data, work/'unused', known_only=False,
                                   procedure_identity=ida, acquisition=policy)
            check(cfg['annotation']['trigger'] == trigger,
                  f'{policy}: the server activation trigger is {cfg["annotation"]["trigger"]!r}')
            declared_cap = op.declared_design(calib.data)['run_cap']
            check(cfg['annotation']['total_budget'] == declared_cap,
                  f'{policy}: the run cap is not the declared {declared_cap}')
            check(cfg['annotation']['post_discovery_budget_per_client'] == 0,
                  f'{policy}: the permanent broad drain is configured')
            block = cfg['annotation']['sessions']
            check(block['enabled'] and block['ceiling'] == sessions.CEILING
                  and block['lookback'] == sessions.LOOKBACK
                  and block['uniform_share'] == sessions.UNIFORM_SHARE,
                  f'{policy}: the session block is not the declared operating point')

        def session_run(run_dir, what, policy, role, calibration, data, seed,
                        gate3_population='unconfirmed'):
            annotated.run(data, run_dir, calibration=calibration, seed=seed, role=role,
                          acquisition=policy, gate3_population=gate3_population)
            _, started, complete = self_contained(run_dir, what, work)
            check(started['acquisition'] == policy,
                  f'{what}: the run did not record its acquisition policy')
            check(started.get('gate3_population') == gate3_population,
                  f'{what}: the run did not record its gate-3 population')
            check(complete['rounds'] == final, f'{what}: completed {complete["rounds"]} rounds')
            ledger = json.loads((run_dir/'annotation'/'client_0_ledger.json').read_text())
            check(len(ledger) <= op.declared_design(data)['run_cap'],
                  f'{what}: client 0 revealed {len(ledger)} labels against the run cap')
            state = json.loads((run_dir/'annotation'/'client_0_state.json').read_text())
            return started, complete, ledger, state

        # No periodic producer exists: the region-balanced control reads the session
        # record under the one permitted scope difference, needs no alarm to acquire, and
        # opens scheduled sessions and draws the uniform exploration share on its own.
        periodic_dir = work/'runs/periodic-control'
        p_started, _, ledger, state = session_run(periodic_dir, 'periodic control', 'periodic',
                                                  'control', record_path, control.data, 45)
        check(p_started['scope_permissions'], 'the periodic control recorded no permitted scope difference')
        check(state.get('sessions'), 'periodic: client 0 opened no scheduled session')
        triggers = {s['trigger'] for s in state['sessions'].values()}
        check(triggers == {'scheduled'}, f'periodic: sessions opened under {sorted(triggers)}')
        check({s['selection'] for s in state['sessions'].values()} == {'balanced'},
              'periodic: a scheduled session did not use the region-balanced selection')
        purposes = {row[6] for row in ledger.values()}
        check('reserve' in purposes,
              f'periodic: no uniform exploration share was drawn; purposes {sorted(purposes)}')
        check({row[3] for row in ledger.values() if row[6] == 'reserve'} == {'val'},
              'periodic: the reserve is not immutable validation')

        # The method arm consumes the same record directly.
        arrival_dir = work/'runs/session-arrival'
        # gate 3's `unrepresented` population, entered explicitly because the default is
        # `unconfirmed`
        _, arrival_complete, ledger, state = session_run(arrival_dir, 'session arrival', 'session',
                                                         'arrival', record_path, calib.data, 42,
                                                         gate3_population='unrepresented')
        purposes = {row[6] for row in ledger.values()}
        check('reserve' in purposes,
              f'session: no uniform exploration share was drawn; purposes {sorted(purposes)}')
        check({row[3] for row in ledger.values() if row[6] == 'reserve'} == {'val'},
              'session: the reserve is not immutable validation')
        check({row[3] for row in ledger.values() if row[6] == 'session'} <= {'fit'},
              'session: the targeted draw assigned a use other than fitting')

        # The same arrival under the default gate-3 population, `unconfirmed`, on the same
        # record: the population is declared when the run starts, recorded, and outside the
        # scope, so the session record serves it without a permission.
        unconfirmed_dir = work/'runs/session-arrival-unconfirmed'
        b_started, _, _, _ = session_run(unconfirmed_dir, 'unconfirmed-population arrival', 'session', 'arrival',
                                         record_path, calib.data, 42, gate3_population='unconfirmed')
        a_started = json.loads((arrival_dir/'started.json').read_text())
        check(a_started['gate3_population'] == 'unrepresented',
              'the session arrival did not record the unrepresented gate-3 population')
        check(not b_started['scope_permissions'],
              'the unconfirmed-population arrival needed a scope permission to read the session record')
        check(a_started['base'] == b_started['base'], 'the two runs differ in procedure identity')
        check(isinstance(a_started.get('history_covers_initial_classes'), bool),
              'the run did not record whether history covers the initial classes')
        check('gate3_population=unconfirmed' in (unconfirmed_dir/'machine.txt').read_text(),
              'machine.txt does not name the gate-3 population')

        # A record produced under the session policy is refused by a run under the drain,
        # accepted by a session run, and accepted by a periodic run through the permission.
        drain_cfg = op.configuration(calib.data, work/'unused', known_only=True,
                                     procedure_identity=ida, acquisition='drain')
        try:
            cc.validate_calibration(record, drain_cfg, run_components)
        except ValueError:
            pass
        else:
            raise AssertionError('a session record was accepted by a run under the capacity drain')
        session_cfg = op.configuration(calib.data, work/'unused', known_only=True,
                                       procedure_identity=ida, acquisition='session', role='control')
        check(cc.validate_calibration(record, session_cfg, run_components) == [],
              'a session record and a session control differ in scope')
        periodic_cfg = op.configuration(calib.data, work/'unused', known_only=True,
                                        procedure_identity=ida, acquisition='periodic', role='control')
        check([p['key'] for p in cc.validate_calibration(record, periodic_cfg, run_components)]
              == ['annotation.sessions.trigger', 'annotation.trigger'],
              'the periodic control was not admitted through exactly the two trigger keys')

        stage(14, 'observational calibration on a shifted known-only stream, and a control that intervenes on it')
        # The known-only windows shift every feature of the added rows by three units from
        # the fourth interval, so the statistics are genuinely large without any class
        # arriving. Only feature bytes move, so the variant shares the procedure identity
        # and the quiet record above binds to it. The control runs under a copy of that
        # record with both thresholds at 1.
        shift = (4, 3.0)
        small_record = small_threshold_record(record_path, work/'alarm-small.txt')
        small, why = set_alarm_k.select_validated(str(small_record))
        check(small is not None and float(small['alarm_tau']) == SMALL_TAU and small['base'] == record['base']
              and small['scope'] == record['scope'], f'the small-threshold record did not validate: {why}')
        shifted42 = of.build_fixture(work, seed=42, export=calib.export, name='data42-shifted',
                                     known_only_shift=shift)
        shifted45 = of.build_fixture(work, seed=45, export=calib.export, name='data45-shifted',
                                     known_only_shift=shift)
        check(oi.procedure_identity(shifted42.data, shifted42.manifest)[0] == ida,
              'the shifted variant must share the procedure identity: only feature bytes moved')
        obs_run = work/'runs/observational-shifted'
        annotated.run(shifted42.data, obs_run, calibration=None, seed=42, role='calibration',
                      reserved_seeds='45,46,47', acquisition='session')
        _, obs_started, obs_complete = self_contained(obs_run, 'observational calibration', work)
        check(obs_started['feedback'] == 'observational', 'the producer did not record observational feedback')
        check(not obs_complete['confirmations'], 'the observational calibration confirmed a class')
        t0 = calib.design['initial_training_rounds']
        for cid in range(K):
            check(_ledger_entries(obs_run, cid) == 0, f'observational: client {cid} revealed a label')
            check(not _client_state(obs_run, cid).get('sessions'), f'observational: client {cid} opened a session')
            reports = [json.loads((obs_run/f'r{rd:02d}-c{cid}.json').read_text()) for rd in range(t0+1, last_cal+1)]
            check(all(r.get('feedback_observational') == 1 for r in reports),
                  f'observational: client {cid} did not run under observational feedback')
            check(all(r.get('annot_total', 0) == 0 and r.get('sessions_opened', 0) == 0
                      and r.get('regions_alarming', 0) == 0 for r in reports),
                  f'observational: client {cid} revealed, opened or alarmed')
            versions = {r.get('version') for r in reports}
            identities = {r.get('version_id') for r in reports}
            monitored = {r.get('version_id_monitored') for r in reports if 'version_id_monitored' in r}
            check(len(versions) == 1 and len(identities) == 1 and None not in identities,
                  f'observational: client {cid} changed its monitor version: numbers {versions}, identities {identities}')
            check(monitored and monitored <= identities,
                  f'observational: client {cid} monitored under another identity than it persisted')
        obs_ann = [json.loads((obs_run/f'r{rd:02d}-aggregate.json').read_text())['annotation']
                   for rd in range(1, last_cal+1)]
        check(all(a.get('ann_feedback') == 'observational' and not a.get('ann_alarm')
                  and not a.get('ann_alarm_regions') for a in obs_ann),
              'observational: the server raised or broadcast an alarm')
        # A producer carries no threshold, so it records its scores and nothing would alarm.
        check(not any(a.get('ann_would_alarm') for a in obs_ann),
              'observational: a producer without a threshold recorded a would-alarm')
        smallest = min(float(a['ann_score_min']) for a in obs_ann if 'ann_score_min' in a)
        check(smallest < float(small['alarm_tau']),
              f'observational: the smallest score {smallest:.1f} is not below the small threshold; '
              f'the shifted variant exercises nothing')
        ctrl_shift = work/'runs/control-shifted'
        annotated.run(shifted45.data, ctrl_shift, calibration=small_record, seed=45, role='control',
                      acquisition='session')
        _, cs_started, _ = self_contained(ctrl_shift, 'intervening control on the shifted stream', work)
        check(cs_started['feedback'] == 'intervening', 'the control did not record intervening feedback')
        cs_ann = [json.loads((ctrl_shift/f'r{rd:02d}-aggregate.json').read_text())['annotation']
                  for rd in range(1, final+1)]
        check(any(a.get('ann_alarm') for a in cs_ann), 'the intervening control did not alarm on the shifted stream')
        check(sum(_ledger_entries(ctrl_shift, cid) for cid in range(K)) > 0,
              'the intervening control revealed no label on the shifted stream')
        check(any(_client_state(ctrl_shift, cid).get('sessions') for cid in range(K)),
              'the intervening control opened no session on the shifted stream')

        # The calibration's premise, on one corpus and one seed: an intervening run computes
        # exactly what the observational producer computes, up to and including its first
        # alarm. The shift starts at the fourth interval, so the first alarm comes after
        # rounds of ordinary monitoring. The producer declares 46 and 47 reserved, so that 45
        # may produce here.
        obs45 = work/'runs/observational-shifted-45'
        annotated.run(shifted45.data, obs45, calibration=None, seed=45, role='calibration',
                      reserved_seeds='46,47', acquisition='session')
        first = next(rd for rd, a in enumerate(cs_ann, start=1) if a.get('ann_alarm'))
        check(first > t0 + 1, f'the control alarmed at round {first}, before any ordinary monitoring')
        score_keys = ('ann_score_', 'ann_pooled_', 'ann_local_', 'ann_terms_', 'ann_n_', 'ann_flag_')
        for rd in range(1, first + 1):
            a = json.loads((obs45/f'r{rd:02d}-aggregate.json').read_text())['annotation']
            b = cs_ann[rd - 1]
            keys = sorted(k for k in set(a) | set(b) if k.startswith(score_keys))
            check(keys and all(a.get(k) == b.get(k) for k in keys),
                  f'round {rd}: the producer and the intervening control scored differently before '
                  f'the first alarm: {[k for k in keys if a.get(k) != b.get(k)][:5]}')
            for cid in range(K):
                ra = json.loads((obs45/f'r{rd:02d}-c{cid}.json').read_text())
                rb = json.loads((ctrl_shift/f'r{rd:02d}-c{cid}.json').read_text())
                keys = sorted(k for k in set(ra) | set(rb)
                              if k.startswith('win_') or k in ('version', 'version_id', 'version_id_monitored'))
                check(all(ra.get(k) == rb.get(k) for k in keys),
                      f'round {rd} client {cid}: the producer and the control monitored differently '
                      f'before the first alarm: {[k for k in keys if ra.get(k) != rb.get(k)][:5]}')
        def ledger_rounds(run, cid):
            path = run/'annotation'/f'client_{cid}_ledger.json'
            return [int(v[1]) for v in json.loads(path.read_text()).values()] if path.is_file() else []

        for cid in range(K):
            check(not ledger_rounds(obs45, cid), f'the producer\'s client {cid} revealed a label')
            check(all(r > first for r in ledger_rounds(ctrl_shift, cid)),
                  f'client {cid} revealed a label at or before the first alarm, round {first}')

        def recipients_opened(run, rd, cids):
            """Every recipient opened a session on the round after the broadcast: each client's
            version holds the fixture's regions, so every client is a recipient."""
            opened = {cid: json.loads((run/f'r{rd:02d}-c{cid}.json').read_text()).get('sessions_opened', 0)
                      for cid in cids}
            check(all(n >= 1 for n in opened.values()),
                  f'round {rd}: recipients without a session after the broadcast: '
                  f'{[c for c, n in opened.items() if n < 1]}')

        recipients_opened(ctrl_shift, first + 1, range(K))

        # An alarm in the last monitoring window is broadcast into a drain round, whose window
        # is empty, and still opens the investigations it names.
        last_window = calib.design['observation_intervals']
        late45 = of.build_fixture(work, seed=45, export=calib.export, name='data45-late',
                                  known_only_shift=(last_window, 3.0))
        late_run = work/'runs/control-late-alarm'
        annotated.run(late45.data, late_run, calibration=small_record, seed=45, role='control',
                      acquisition='session')
        late_ann = [json.loads((late_run/f'r{rd:02d}-aggregate.json').read_text())['annotation']
                    for rd in range(1, final+1)]
        late_first = next((rd for rd, a in enumerate(late_ann, start=1) if a.get('ann_alarm')), None)
        check(late_first == t0 + last_window,
              f'the late shift first alarmed at round {late_first}, not in the last monitoring window '
              f'{t0 + last_window}')
        drain = late_first + 1
        check(all(json.loads((late_run/f'r{drain:02d}-c{cid}.json').read_text()).get('win_n_total', 0) == 0
                  for cid in range(K)), f'round {drain} is not a round without a window')
        recipients_opened(late_run, drain, range(K))

        stage(15, 'the non-adaptive reference: confirmations recorded, the head never grows')
        na_run = work/'runs/nonadaptive'
        annotated.run(calib.data, na_run, calibration=record_path, seed=42, role='nonadaptive',
                      acquisition='session')
        _, na_started, na_complete = self_contained(na_run, 'nonadaptive', work)
        check(na_started['role'] == 'nonadaptive' and na_started['adaptation'] == 'disabled'
              and na_started['feedback'] == 'intervening', 'the non-adaptive reference did not record its policy')
        check(not na_complete['confirmations'], f'the non-adaptive reference confirmed {na_complete["confirmations"]}')
        check(na_complete['would_confirm'],
              'the non-adaptive reference recorded no eligible class; the fixture does not exercise confirmation')
        check(arrival_complete['confirmations'],
              'the adaptive arrival on the same stream and record confirmed nothing, so the comparison shows nothing')
        # The two runs share seed, corpus and record, so they are identical up to the adaptive
        # arrival's first confirmation: the non-adaptive reference's first would-confirm event
        # names that class in that round.
        first_confirmed = arrival_complete['confirmations'][0]
        first_would = na_complete['would_confirm'][0]
        check(first_would['round'] == first_confirmed['round'] and first_confirmed['class'] in first_would['classes'],
              f'the first would-confirm event {first_would} is not the adaptive arrival\'s first confirmation {first_confirmed}')
        heads = set()
        for rd in range(1, final+1):
            agg = json.loads((na_run/f'r{rd:02d}-aggregate.json').read_text())
            check(set(int(c) for c in agg['mapping']) == initial, f'nonadaptive round {rd}: the known set moved')
            with np.load(na_run/f'r{rd:02d}-aggregate.npz') as z:
                heads.add(z[z.files[-1]].shape)
            for cid in range(K):
                report = json.loads((na_run/f'r{rd:02d}-c{cid}.json').read_text())
                check(set(report['known_classes']) == initial, f'nonadaptive round {rd} client {cid}: the known set moved')
                check(all(report['fitted_by_class'][c] == 0 for c in range(len(report['fitted_by_class'])) if c not in initial),
                      f'nonadaptive round {rd} client {cid}: an unconfirmed class reached fitting')
        check(len(heads) == 1, f'the non-adaptive head changed width: {sorted(heads)}')

        stage(16, 'the same arm under worker processes leaves the same artefacts')
        # The clients of a round are independent, each with its own knowledge-state copy,
        # seed offset, round generator and state files, and the server step runs after every
        # client has reported. This stage checks that the annotation core also decides the
        # same way in worker processes. The backend is in the calibration scope, so a pooled
        # run cannot read stage 11's serial record: it produces its own, and the two records
        # must agree on every field but the date and the two backend keys, since the
        # thresholds are read off the calibration's own statistics.
        pooled_cal = work/'runs/calibration-pooled'
        annotated.run(calib.data, pooled_cal, calibration=None, seed=42, role='calibration',
                      reserved_seeds='45,46,47', acquisition='session', workers=3)
        _, pc_started, pc_complete = self_contained(pooled_cal, 'pooled calibration', work)
        pooled_record_path = work/'alarm-pooled.txt'
        argv = ['set_alarm_k.py', str(pooled_cal), '--write', '--output', str(pooled_record_path),
                '--base', pc_started['base'], '--code', pc_started['code_identity'],
                '--seeds', '42', '--reserved-seeds', '45,46,47', '--alpha', '0.5',
                '--partition', 'STRATIFIED', '--rounds', str(final), '--clients', str(K)]
        saved = sys.argv
        sys.argv = argv
        try:
            set_alarm_k.main()
        finally:
            sys.argv = saved
        pooled_record, why = set_alarm_k.select_validated(str(pooled_record_path))
        check(pooled_record is not None, f'the pooled calibration record did not validate: {why}')
        # `date` and `runs` name the run the record was derived from, not the
        # calibration, and `scope` carries the two backend keys. Every field that is a
        # property of the statistics, the two thresholds and the two maxima included,
        # has to be identical.
        moved = [k for k in sorted(set(record) | set(pooled_record))
                 if record.get(k) != pooled_record.get(k)]
        # `date` may or may not move, two records written in one second sharing it.
        check(set(moved) - {'date', 'runs'} == {'scope'},
              f'the pooled calibration record differs from the serial one at {moved}')
        check(record['alarm_tau'] == pooled_record['alarm_tau']
              and record['stream_scores'] == pooled_record['stream_scores'],
              'the two backends produced different calibration thresholds')
        scope_moved = sorted(k for k, _, _ in set_alarm_k.scope_diff(
            json.loads(record['scope']), json.loads(pooled_record['scope'])))
        check(scope_moved == ['concurrent_clients', 'execution_backend'],
              f'the two records\' scopes differ at {scope_moved}, not at the backend alone')

        pooled_arrival = work/'runs/session-arrival-pooled'
        annotated.run(calib.data, pooled_arrival, calibration=pooled_record_path, seed=42,
                      role='arrival', acquisition='session', workers=3)
        _, pa_started, pa_complete = self_contained(pooled_arrival, 'pooled session arrival', work)

        # Both pooled runs really ran in worker processes. A silent fall back to one
        # process would leave the comparison below passing and establishing nothing.
        for run_dir, started, complete, what in (
                (pooled_cal, pc_started, pc_complete, 'pooled calibration'),
                (pooled_arrival, pa_started, pa_complete, 'pooled session arrival')):
            check(started['execution_backend'] == 'process_pool_production_annotation_core',
                  f'{what} declares backend {started["execution_backend"]!r}')
            check(started['concurrent_clients'] == 3, f'{what} declares the wrong worker count')
            check(complete['peak_tree_processes'] >= 2,
                  f'{what}: the memory watch saw no worker processes')
            pids = {json.loads(f.read_text())['pid'] for f in run_dir.glob('r01-c?.json')}
            check(len(pids) > 1, f'{what}: the pool ran every client in one process: pids {pids}')
            check(os.getpid() not in pids, f'{what}: a client ran in the parent process')

        # The provenance label names the backend each run used.
        for run_dir, expected in ((cal_run, 'serial_observation20'),
                                  (arrival_dir, 'serial_observation20'),
                                  (unconfirmed_dir, 'serial_observation20'),
                                  (pooled_cal, 'pool3_observation20'),
                                  (pooled_arrival, 'pool3_observation20')):
            check(f'overrides={expected}\n' in (run_dir/'machine.txt').read_text(),
                  f'{run_dir.name}: machine.txt does not record overrides={expected}')
        # The runtime premise the comparison rests on, recorded by each run for itself.
        for started, what in ((cal_started, 'serial calibration'), (pc_started, 'pooled calibration'),
                              (pa_started, 'pooled session arrival')):
            check(started.get('tensorflow') == annotated.EXPECTED_TF,
                  f'{what}: recorded TensorFlow settings {started.get("tensorflow")}')

        # Every artefact, named where it moved rather than merely counted. The pooled arrival
        # runs under the default gate-3 population, `unconfirmed`, so its serial counterpart
        # is stage 13's `unconfirmed` arrival: the two sides of a backend comparison must
        # declare the same rule.
        for serial_run, parallel_run, what in ((cal_run, pooled_cal, 'calibration'),
                                               (unconfirmed_dir, pooled_arrival, 'session arrival')):
            diffs, dropped = compare_runs(serial_run, parallel_run)
            check(not diffs, f'{what}: the pooled run differs from the serial one at '
                             + '; '.join(diffs[:5]) + f' ({len(diffs)} differences)')
            check(set(dropped) == set(IGNORED_KEYS),
                  f'{what}: the comparison dropped {sorted(dropped)}, not the declared '
                  f'{sorted(IGNORED_KEYS)}; the ignore list is stale or a file is missing')

    dimension_stages(work)

    if keep:
        shutil.copytree(work, keep, symlinks=True, dirs_exist_ok=True)
        print(f'  fixture and runs kept at {keep}')


def main(core_only=False, keep=None, dimensions_only=False):
    from training import configure_tf
    tf = configure_tf()
    from omegaconf import OmegaConf

    import improved_server as server
    from annotation import AnnotationLedger
    from lifecycle import training_indices
    from model import load_model
    from observation_protocol import configuration
    from run_observation_annotated import confirm_classes, evaluate
    from run_observation_chronological import MemoryWatch, fit_indexed
    from seeding import seed_everything

    work = Path(tempfile.mkdtemp(prefix='preflight-observation-'))
    watch = MemoryWatch()
    watch.thread.start()
    try:
        (work/'manifest.json').write_text('{}')
        cfg = configuration(work, work/'run', procedure_identity='preflight',
                            thresholds={'recipe': 'conformal', 'alarm_tau': SMALL_TAU})
        check(cfg['model']['has_other_class'] is False,
              'the observation configuration must declare a head with no Other output')
        with contextlib.redirect_stdout(io.StringIO()):
            server._initialize_anomaly_detection(OmegaConf.create(cfg))
        state = server._client_knowledge_state
        check(state.trained_specific_classes == INITIAL, f'initial classes are {state.trained_specific_classes}')
        check(state.class_mapping == {0: 0, 1: 1, 7: 2}, f'initial mapping is {state.class_mapping}')
        check(state.model_architecture_classes == 3, 'the head reserves no output for unknowns')

        stage(1, 'discovery from returned labels')
        seed_everything(42)
        with contextlib.redirect_stdout(io.StringIO()):
            model = load_model(46, state.model_architecture_classes, .001, has_other_class=False)
        before = model.get_weights()
        report = {'cid': 0, 'monitoring_round': 5, f'annot_{ARRIVING}': 30,
                  'win_n_total': 100, 'win_n_1': 100, 'win_flag_1': 20, 'win_lpr_1': -100.}
        with contextlib.redirect_stdout(io.StringIO()):
            server.aggregate_fit_metrics([(100, report)])
            _, confirmed = server._process_annotation_reports(8)
        check(confirmed == [ARRIVING], f'expected class {ARRIVING} confirmed, got {confirmed}')

        stage(2, 'expansion preserves every existing neuron')
        with contextlib.redirect_stdout(io.StringIO()):
            model = confirm_classes(server, model, confirmed, 8, 42)
        after = model.get_weights()
        check(model.output_shape[-1] == 4, f'head is {model.output_shape[-1]} wide, expected 4')
        check(state.class_mapping == {0: 0, 1: 1, 7: 2, ARRIVING: 3},
              f'mapping after confirmation is {state.class_mapping}')
        for i, (a, b) in enumerate(zip(before[:-2], after[:-2])):
            check(np.array_equal(a, b), f'hidden layer {i} moved during expansion')
        width = before[-2].shape[1]
        check(np.array_equal(before[-2], after[-2][:, :width]), 'existing output weights moved')
        check(np.array_equal(before[-1], after[-1][:width]), 'existing output biases moved')
        check(not state.is_mapped(UNCONFIRMED), f'class {UNCONFIRMED} must still have no neuron')

        stage(3, 'label release holds a label back one round')
        rows = 400
        rng = np.random.default_rng(0)
        y = rng.choice(INITIAL + [ARRIVING, UNCONFIRMED], size=rows)
        x = rng.normal(size=(rows, 46)).astype(np.float32)
        fit_idx = np.flatnonzero(np.isin(y, INITIAL))[:50]
        ledger = AnnotationLedger(str(work/'ledger.json'))
        fresh = np.setdiff1d(np.flatnonzero(y == ARRIVING), fit_idx)[:20]
        with contextlib.redirect_stdout(io.StringIO()):
            ledger.add(fresh, y[fresh], 9, 'learning', uses=np.array(['fit']*len(fresh)))
        known = list(state.trained_specific_classes)
        held, _ = training_indices(ledger, fit_idx, y, known, [], 1, server_round=9, release_lag=1)
        released, _ = training_indices(ledger, fit_idx, y, known, [], 1, server_round=10, release_lag=1)
        check(len(held) == len(fit_idx), f'labels returned at 9 must not be fittable at 9, got {len(held)}')
        check(len(released) == len(fit_idx) + len(fresh),
              f'labels returned at 9 must be fittable at 10, got {len(released)}')

        stage(4, 'only confirmed classes reach the fit')
        mapping = {int(c): int(state.get_model_class(c)) for c in known}
        check(set(np.unique(y[released])) <= set(mapping), 'an unconfirmed class reached the fitting rows')
        targets = np.array([mapping[int(c)] for c in y[released]], dtype=np.int32)
        check(targets.max() < model.output_shape[-1], 'a target exceeds the head width')
        try:
            mapping[UNCONFIRMED]
        except KeyError:
            pass
        else:
            raise AssertionError(f'class {UNCONFIRMED} must have no training target')
        loss, steps = fit_indexed(model, x[released], targets, np.arange(len(released)), 42, watch)
        check(np.isfinite(loss), 'the fit produced a non-finite loss')
        check(steps == (len(released)+31)//32, f'unexpected optimizer step count {steps}')

        stage(5, 'evaluation keeps unknown true classes as their own labels')
        ty = np.repeat(np.arange(8), 4)
        tx = rng.normal(size=(len(ty), 46)).astype(np.float32)
        out = evaluate(model, tx, ty, mapping, watch, has_other_class=False)
        cm = np.array(out['confusion'])
        names = [f'class{i}' for i in range(8)]
        check(out['confusion_columns'] == names, f'columns are {out["confusion_columns"]}, expected dataset classes')
        check(out['confusion_rows'] == names, f'rows are {out["confusion_rows"]}, expected dataset classes')
        check(cm.shape == (8, 8), f'confusion is {cm.shape}, expected (8, 8) with no Other column')
        check(cm.sum() == len(ty), 'rows were dropped from the confusion matrix')
        for cls in range(8):
            check(cm[cls].sum() == 4, f'true class {cls} did not keep its own row')
        for cls in (UNCONFIRMED, 3, 5, 6):
            check(cm[:, cls].sum() == 0, f'class {cls} has no output yet, so its column must be zero')
        check(np.isfinite(out['recall']).all(), 'a recall is not finite')
        check(out['recall'][UNCONFIRMED] == 0.0, 'an unconfirmed class reported non-zero recall')

        if core_only:
            print('\nPREFLIGHT PASSED (core only): discovery, expansion, release, fitting '
                  'and evaluation agree. The runners were not entered.')
            return 0
        if dimensions_only:
            # Stages 17 and 18 build their own corpora and share nothing with 6 to 16, so
            # they can be run on their own without the cost of the other stages.
            dimension_stages(work)
            print('\nPREFLIGHT PASSED (dimensions only): every role at thirty-four classes '
                  'and at seven clients. Stages 1 to 16 were not run.')
            return 0
        runner_stages(work, keep)
        print('\nPREFLIGHT PASSED: the shared core agrees, every runner completes, its run '
              'directory is self-contained, both arms agree between the two backends, and '
              'the scope binding holds.')
        return 0
    finally:
        watch.stop.set()
        watch.thread.join(timeout=2)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--core-only', action='store_true',
                    help='stages 1 to 5 only; do not enter the runners')
    ap.add_argument('--dimensions-only', action='store_true',
                    help='stages 17 and 18 only: every role at thirty-four classes and at '
                         'seven clients. They build their own corpora')
    ap.add_argument('--keep', type=Path, help='copy the fixture and its runs here before cleanup')
    a = ap.parse_args()
    if a.core_only and a.dimensions_only:
        ap.error('--core-only and --dimensions-only select different halves')
    try:
        sys.exit(main(a.core_only, a.keep, a.dimensions_only))
    except AssertionError as exc:
        print(f'\nPREFLIGHT FAILED: {exc}', file=sys.stderr)
        sys.exit(1)
