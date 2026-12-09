"""The runs behind the paper, and the commands that produce them.

Every run has an id of the form `<condition>-seed<n>-<role>`, with `-periodic` appended for
the periodic-annotation arm. The ids are the ones the results archive uses. A run needs a
corpus built for its condition and seed, and every run of FedDetect except a calibration
producer also needs its condition's calibration record, which is pooled from the
condition's nineteen producers.

    python run_experiments.py list [--condition NAME] [--study main|halfbenign]
    python run_experiments.py corpus CONDITION SEED
    python run_experiments.py record CONDITION
    python run_experiments.py run RUN_ID [--workers N]
    python run_experiments.py commands [--condition NAME] [--study main|halfbenign]

`commands` prints the shell commands for the selected runs, and for the calibration
producers of any record they read, in stages: the seed-42 reference corpus where paired
corpora need it, the corpora, the calibration producers, the records, and everything that
reads a record. The commands of one stage are independent of each other, so a stage can be
spread over several machines. Runs write to `runs/<run_id>/`, corpora to `data/corpora/`
and records to `data/records/<condition>/alarm.txt`. The runners make their input files
read-only while they run and restore them afterwards, so two runs that share a corpus or
the export should not run at the same time on one machine.
"""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPORA = ROOT / 'data' / 'corpora'
RECORDS = ROOT / 'data' / 'records'
RUNS = ROOT / 'runs'
RAW = ROOT / 'data' / 'CICIoT2023'

CALIBRATION_SEEDS = {'main': list(range(60, 79)), 'skewed': list(range(160, 179)),
                     'halfbenign': list(range(260, 279))}
ALPHA = 0.05

# Each condition: its declaration, its calibration seeds and reserved control seeds, the
# condition whose record its runs read, its control and arrival seeds, and the approaches
# run at the arrival seeds. An approach is (role, acquisition policy). The base and 34-class
# records also reserve seed 90, which no run here uses, so that the records are rebuilt with
# the reserved seeds they hold.
SESSION, PERIODIC = 'session', 'periodic'
CONDITIONS = {
    'stratified10-five-abundant-first': dict(
        study='main', calibration=CALIBRATION_SEEDS['main'], reserved=[90, 100, 101, 102],
        controls={SESSION: [100, 101, 102]}, arrivals=[110, 111, 112],
        approaches=[('arrival', SESSION), ('arrival', PERIODIC), ('nonadaptive', SESSION),
                    ('chronological', None), ('supervised', None)]),
    'stratified10-five-rare-first': dict(
        study='main', record_of='stratified10-five-abundant-first', arrivals=[110, 111, 112],
        approaches=[('arrival', SESSION), ('chronological', None)]),
    'stratified10-five-spoofing-half': dict(
        study='main', record_of='stratified10-five-abundant-first', arrivals=[110, 111, 112],
        approaches=[('arrival', SESSION), ('chronological', None)]),
    'stratified10-five-spoofing-double': dict(
        study='main', record_of='stratified10-five-abundant-first', arrivals=[110, 111, 112],
        approaches=[('arrival', SESSION), ('chronological', None)]),
    'halfbenign10-skew-five-30pct': dict(
        study='main', calibration=CALIBRATION_SEEDS['skewed'], reserved=[200, 201, 202],
        controls={SESSION: [200, 201, 202]}, arrivals=[110, 111, 112],
        approaches=[('arrival', SESSION), ('chronological', None), ('supervised', None)]),
    'oneclass7-shared-background-five': dict(
        study='main', calibration=CALIBRATION_SEEDS['skewed'], reserved=[200, 201, 202],
        controls={SESSION: [200, 201, 202]}, arrivals=[110, 111, 112],
        approaches=[('arrival', SESSION), ('chronological', None), ('supervised', None)]),
    'fine34-five-families': dict(
        study='main', calibration=CALIBRATION_SEEDS['main'], reserved=[90, 100, 101, 102],
        controls={SESSION: [100, 101, 102]}, arrivals=[110, 111, 112],
        approaches=[('arrival', SESSION), ('chronological', None), ('supervised', None)]),
    'halfbenign10-paired-benign-2000': dict(
        study='halfbenign', paired='halfbenign', calibration=CALIBRATION_SEEDS['halfbenign'],
        reserved=[300, 301, 302, 303, 304],
        controls={SESSION: [300, 301, 302, 303, 304], PERIODIC: [300, 301, 302, 303, 304]},
        arrivals=[310, 311, 312, 313, 314],
        approaches=[('arrival', SESSION), ('arrival', PERIODIC), ('chronological', None)]),
    'stratified10-paired-benign-2000': dict(
        study='halfbenign', paired='stratified', calibration=CALIBRATION_SEEDS['halfbenign'],
        reserved=[300, 301, 302, 303, 304],
        controls={SESSION: [300, 301, 302, 303, 304], PERIODIC: [300, 301, 302, 303, 304]},
        arrivals=[310, 311, 312, 313, 314],
        approaches=[('arrival', SESSION), ('arrival', PERIODIC), ('chronological', None)]),
}
# The paired corpora's historical rows are drawn from the same source selection as the
# seed-42 reference corpus, which is built first.
SOURCE_CACHE = CORPORA / 'stream20-seed42'


def run_id(condition, seed, role, policy):
    return f'{condition}-seed{seed}-{role}' + ('-periodic' if policy == PERIODIC else '')


def plan():
    """Every run of the paper, in dependency order."""
    out = []
    for name, c in CONDITIONS.items():
        for seed in c.get('calibration', []):
            out.append(dict(run_id=run_id(name, seed, 'calibration', SESSION), condition=name,
                            seed=seed, role='calibration', policy=SESSION, study=c['study']))
    for name, c in CONDITIONS.items():
        for policy, seeds in c.get('controls', {}).items():
            for seed in seeds:
                out.append(dict(run_id=run_id(name, seed, 'control', policy), condition=name,
                                seed=seed, role='control', policy=policy, study=c['study']))
        for seed in c['arrivals']:
            for role, policy in c['approaches']:
                out.append(dict(run_id=run_id(name, seed, role, policy), condition=name, seed=seed,
                                role=role, policy=policy, study=c['study']))
    return out


def find(rid):
    for r in plan():
        if r['run_id'] == rid:
            return r
    raise SystemExit(f'{rid} is not a run of the paper; see `python run_experiments.py list`')


def corpus_dir(condition, seed):
    return CORPORA / f'{condition}-seed{seed}'


def record_condition(condition):
    return CONDITIONS[condition].get('record_of', condition)


def record_path(condition):
    return RECORDS / record_condition(condition) / 'alarm.txt'


def rel(arg):
    """Paths inside the repository relative to it, so the printed commands run from its root."""
    if isinstance(arg, Path):
        try:
            return str(arg.relative_to(ROOT))
        except ValueError:
            return str(arg)
    return str(arg)


def py(*args):
    return ['python', *map(rel, args)]


def corpus_command(condition, seed):
    c = CONDITIONS[condition]
    if 'paired' in c:
        stream = 'arrival' if seed in c['arrivals'] else 'known_only'
        return py(ROOT / 'paired_benign.py', '--raw', RAW, '--source-cache', SOURCE_CACHE,
                  '--output', CORPORA / f'paired-{stream}-seed{seed}', '--seed', seed, '--stream', stream)
    return py(ROOT / 'build_observation_data.py', '--design', ROOT / 'conditions' / f'{condition}.json',
              '--seed', seed, '--raw', RAW, '--output', corpus_dir(condition, seed))


def pair_dir(condition, seed):
    c = CONDITIONS[condition]
    stream = 'arrival' if seed in c['arrivals'] else 'known_only'
    return CORPORA / f'paired-{stream}-seed{seed}'


def link_pair(seed, pair):
    """The paired builder writes both allocations of a seed into one directory, and marks it
    complete last. Each allocation's corpus is a link to its half, made for both conditions."""
    if not (pair / 'complete.json').is_file():
        raise SystemExit(f'{pair} is not a completed paired build; remove it and build it again')
    for name, c in CONDITIONS.items():
        if 'paired' in c:
            link, target = corpus_dir(name, seed), pair / c['paired']
            if link.is_symlink() and link.resolve() != target.resolve():
                link.unlink()
            if not link.exists():
                link.symlink_to(target.relative_to(link.parent), target_is_directory=True)


def build_corpus(condition, seed):
    CORPORA.mkdir(parents=True, exist_ok=True)
    if 'paired' not in CONDITIONS[condition] and corpus_dir(condition, seed).exists():
        return
    if 'paired' in CONDITIONS[condition]:
        pair = pair_dir(condition, seed)
        if not pair.exists():
            if not SOURCE_CACHE.exists():
                subprocess.run(py(ROOT / 'build_observation_data.py', '--seed', 42, '--raw', RAW,
                                  '--output', SOURCE_CACHE), check=True, cwd=ROOT)
            subprocess.run(corpus_command(condition, seed), check=True, cwd=ROOT)
        link_pair(seed, pair)
    else:
        subprocess.run(corpus_command(condition, seed), check=True, cwd=ROOT)


def record_command(condition):
    c = CONDITIONS[condition]
    producers = [RUNS / run_id(condition, s, 'calibration', SESSION) for s in c['calibration']]
    started = json.loads((producers[0] / 'started.json').read_text())
    out = record_path(condition)
    return py(ROOT / 'set_alarm_k.py', *producers, '--write', '--output', out,
              '--base', started['base'], '--code', started['code_identity'],
              '--seeds', ','.join(map(str, c['calibration'])),
              '--reserved-seeds', ','.join(map(str, c['reserved'])),
              '--expect', len(producers), '--alpha', ALPHA)


def build_record(condition):
    if 'record_of' in CONDITIONS[condition]:
        raise SystemExit(f'{condition} reads the record of {record_condition(condition)}')
    record_path(condition).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(record_command(condition), check=True, cwd=ROOT)
    import set_alarm_k
    ok, why = set_alarm_k.select_validated(str(record_path(condition)))
    if not ok:
        raise SystemExit(f'the record did not validate: {why}')


# Worker processes of the two reference runners in each study, as its runs recorded them.
# The annotated runner runs serially.
REFERENCE_WORKERS = {'main': 4, 'halfbenign': 1}


def run_command(r, workers=None):
    """The command of one run. A reference runs with its study's recorded worker count
    unless `workers` is given."""
    data, out = corpus_dir(r['condition'], r['seed']), RUNS / r['run_id']
    if workers is None:
        workers = REFERENCE_WORKERS[r['study']]
    role, seed = r['role'], r['seed']
    if role == 'supervised':
        return py(ROOT / 'run_observation_supervised.py', '--data', data, '--output', out,
                  '--seed', seed, '--scaler', 'historical', '--workers', workers)
    if role == 'chronological':
        return py(ROOT / 'run_observation_chronological.py', '--data', data, '--output', out,
                  '--seed', seed, '--workers', workers)
    common = ['--data', data, '--output', out, '--role', role, '--acquisition', r['policy'],
              '--seed', seed, '--gate3-population', 'unconfirmed', '--workers', 1]
    if role == 'calibration':
        reserved = CONDITIONS[r['condition']]['reserved']
        return py(ROOT / 'run_observation_annotated.py', *common,
                  '--reserved-seeds', ','.join(map(str, reserved)))
    rec = record_path(r['condition'])
    digest = '$(' + shlex.join(py(ROOT / 'calibration_compat.py', 'digest', rec)) + ')'
    return py(ROOT / 'run_observation_annotated.py', *common, '--calibration', rec,
              '--record-digest', digest)


def execute(r, workers=None):
    build_corpus(r['condition'], r['seed'])
    if r['role'] not in ('calibration', 'chronological', 'supervised') and not record_path(r['condition']).exists():
        raise SystemExit(f'{r["run_id"]} reads {record_path(r["condition"])}; run its calibration '
                         f'producers and `python run_experiments.py record {record_condition(r["condition"])}` first')
    RUNS.mkdir(exist_ok=True)
    subprocess.run(['bash', '-c', shell(run_command(r, workers))], check=True, cwd=ROOT)


def shell(cmd):
    return ' '.join(c if c.startswith('$(') else shlex.quote(str(c)) for c in map(str, cmd))


def with_prerequisites(selected):
    """The selected runs and the calibration producers of every record they read."""
    ids = {r['run_id'] for r in selected}
    needed = {record_condition(r['condition']) for r in selected
              if r['role'] not in ('calibration', 'chronological', 'supervised')}
    extra = [r for r in plan() if r['role'] == 'calibration' and r['condition'] in needed
             and r['run_id'] not in ids]
    return extra + selected


def commands(selected):
    """Shell commands for the selected runs and their prerequisites, in five stages. The
    commands of one stage are independent of each other."""
    selected = with_prerequisites(selected)
    lines, seen, pairs = [], set(), []
    corpora = []
    for r in selected:
        c = CONDITIONS[r['condition']]
        key = pair_dir(r['condition'], r['seed']) if 'paired' in c else corpus_dir(r['condition'], r['seed'])
        if key in seen:
            continue
        seen.add(key)
        if 'paired' in c:
            pairs.append(r)
            corpora.append(shell(py(ROOT / 'run_experiments.py', 'corpus', r['condition'], r['seed'])))
        else:
            corpora.append(shell(corpus_command(r['condition'], r['seed'])))
    if pairs:
        lines += ['# 1. the seed-42 reference corpus, whose source selection the paired corpora share',
                  shell(py(ROOT / 'build_observation_data.py', '--seed', 42, '--raw', RAW,
                           '--output', SOURCE_CACHE))]
    lines.append('# 2. corpora')
    lines += corpora
    lines.append('# 3. calibration producers')
    lines += [shell(run_command(r)) for r in selected if r['role'] == 'calibration']
    lines.append('# 4. calibration records')
    lines += [shell(py(ROOT / 'run_experiments.py', 'record', name))
              for name in dict.fromkeys(r['condition'] for r in selected if r['role'] == 'calibration')]
    lines.append('# 5. controls, arrivals and references')
    lines += [shell(run_command(r)) for r in selected if r['role'] != 'calibration']
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('list', 'commands'):
        p = sub.add_parser(name)
        p.add_argument('--condition', choices=list(CONDITIONS))
        p.add_argument('--study', choices=('main', 'halfbenign'))
    p = sub.add_parser('corpus')
    p.add_argument('condition', choices=list(CONDITIONS))
    p.add_argument('seed', type=int)
    p = sub.add_parser('record')
    p.add_argument('condition', choices=[c for c in CONDITIONS if 'calibration' in CONDITIONS[c]])
    p = sub.add_parser('run')
    p.add_argument('run_id')
    p.add_argument('--workers', type=int, default=None,
                   help='worker processes for the two reference runners, by default the count '
                        'their runs recorded; the annotated runner runs serially')
    a = ap.parse_args()

    if a.command in ('list', 'commands'):
        selected = [r for r in plan() if (a.condition in (None, r['condition'])) and (a.study in (None, r['study']))]
        if a.command == 'list':
            for r in selected:
                print(r['run_id'])
            print(f'{len(selected)} runs', file=sys.stderr)
        else:
            print('\n'.join(commands(selected)))
    elif a.command == 'corpus':
        build_corpus(a.condition, a.seed)
    elif a.command == 'record':
        build_record(a.condition)
    elif a.command == 'run':
        execute(find(a.run_id), a.workers)


if __name__ == '__main__':
    main()
