"""The held-out runs of the base condition and the locations of the derived tables.

The base condition, `stratified10-five-abundant-first`, is evaluated on seeds 110 to 112 in five
arms (the alarm-triggered method, the periodic control, the non-adaptive reference, and the
chronological and supervised full-label references) and on the known-only controls at seeds
100 to 102. Every derived table names a run by a label: `C-<seed>-<role>` for the method, the
non-adaptive reference, the full-label references and the controls, and `D-<seed>-arrival` for
the periodic control.
"""
import json

from analysis import results

COND = 'stratified10-five-abundant-first'
CONTROLS = (100, 101, 102)
SEEDS = (110, 111, 112)
ARMS = {'method': ('arrival', 'session'), 'periodic': ('arrival', 'periodic'),
        'non-adaptive': ('nonadaptive', 'session'), 'chronological': ('chronological', ''),
        'supervised': ('supervised', ''), 'control': ('control', 'session')}


def run_id(arm, seed):
    """The archive identifier of the run of an arm at a seed."""
    role, policy = ARMS[arm]
    found = [r for r in results.select(condition=COND, seed=seed, role=role, policy=policy)]
    if len(found) != 1:
        raise LookupError(f'{COND} {arm} seed {seed}: {len(found)} runs in the archive')
    return found[0]['run_id']


def run_dir(arm, seed):
    return results.run_dir(run_id(arm, seed))


def label(arm, seed):
    role = ARMS[arm][0]
    return f"{'D' if arm == 'periodic' else 'C'}-{seed}-{role}"


def declaration():
    """The condition's declaration: arrival rounds are the onset window plus the initial training rounds."""
    return json.loads((results.REPO / 'conditions' / f'{COND}.json').read_text())


def data_dir():
    return results.output_dir('derived', 'base', 'data')


def figures_dir():
    return results.output_dir('derived', 'base', 'figures')
