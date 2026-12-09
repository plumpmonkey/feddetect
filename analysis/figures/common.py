"""Input and output locations, input tracking and the shared plotting style of the paper displays.

The displays read the intermediate tables of the other analysis packages under
`$FEDDETECT_OUTPUT/derived/<package>/` and, for a few figures, run records from the results
archive. Figures are written to `$FEDDETECT_OUTPUT/paper/figures/` and tables to
`$FEDDETECT_OUTPUT/paper/tables/`, under the file names the manuscript inputs.
"""
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis.results import REPO, output_dir, output_root, results_root

PRIMARY = 'stratified10-five-abundant-first'
CORPUS_NAME = 'stratified10-five-abundant-first-seed110'

SEEDS = [110, 111, 112]
NAMES = {0: 'Benign', 1: 'DDoS', 7: 'DoS', 2: 'Mirai', 4: 'Spoofing', 3: 'Reconnaissance', 5: 'Web', 6: 'BruteForce'}
ARRIVING = [2, 4, 3, 5, 6]
ORDER = [0, 1, 7] + ARRIVING
ARRIVALS = {2: 8, 4: 12, 3: 16, 5: 20, 6: 24}
ARMS = {'method': ('FedDetect', '#166b91', '-'), 'periodic': ('Periodic annotation', '#b85a27', '--'),
        'chronological': ('Chronological reference', '#267d5b', '--'), 'supervised': ('Full-access reference', '#69549c', ':'),
        'non-adaptive': ('No expansion', '#666666', ':')}
CLASS_COLOURS = dict(zip(ARRIVING, ['#166b91', '#b85a27', '#267d5b', '#69549c', '#a13d63']))
STYLE = {'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
         'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
         'axes.spines.top': False, 'axes.spines.right': False,
         'pdf.fonttype': 42, 'ps.fonttype': 42}
plt.rcParams.update(STYLE)


def derived(*parts):
    """A file written by another analysis package under $FEDDETECT_OUTPUT/derived/."""
    return output_root().joinpath('derived', *parts)


def base_data(name):
    return derived('base', 'data', name)


def figures_dir():
    return output_dir('paper', 'figures')


def tables_dir():
    return output_dir('paper', 'tables')


def records_dir():
    """Where this package keeps the digests of its inputs and the values its displays rest on."""
    return output_dir('derived', 'figures')


def corpus_dir(path=None):
    """The base condition's seed-110 corpus: the given path, FEDDETECT_CORPUS, or data/corpora/ in the repository."""
    chosen = path or os.environ.get('FEDDETECT_CORPUS') or REPO / 'data' / 'corpora' / CORPUS_NAME
    return Path(chosen).resolve()


INPUTS, OUTPUTS = {}, {}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def label(path):
    """A path relative to the results archive or the output root, for the source records."""
    path = Path(path).resolve()
    for name, root in (('results', results_root()), ('output', output_root())):
        if path.is_relative_to(root):
            return f'{name}:{path.relative_to(root)}'
    return f'corpus:{path.name}'


def track(path):
    INPUTS[label(path)] = sha(Path(path).read_bytes())
    return path


def output(path, sources):
    OUTPUTS[label(path)] = sources


def check_inputs():
    """Every tracked input of the results archive or the output root still has its first digest."""
    for name, digest in INPUTS.items():
        kind, _, rel = name.partition(':')
        if kind == 'corpus':
            continue        # corpus files are checked against the run's provenance when read
        root = results_root() if kind == 'results' else output_root()
        assert sha((root / rel).read_bytes()) == digest, name


def write_sources():
    path = records_dir() / 'sources.json'
    path.write_text(json.dumps({'inputs_sha256': INPUTS, 'outputs': OUTPUTS}, indent=1) + '\n')
    return path
