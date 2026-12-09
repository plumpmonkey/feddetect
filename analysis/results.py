"""Locations of the results archive and of the analysis outputs.

The results archive holds a reduced copy of every run the paper reports: the per-round
records, the annotation ledgers and states, the run metadata and the calibration
records. Its root is taken from the environment variable FEDDETECT_RESULTS, or is
`results/` at the top of the repository. Derived tables and figures are written under
FEDDETECT_OUTPUT, or `output/`.

    results/
      runs.csv                  one row per run: run_id, study, condition, seed, role, policy
      runs/<run_id>/            the run's own files, in the layout the runner wrote them
      records/<name>/alarm.txt  calibration records
      corpora/<corpus>/manifest.json
"""
import csv
import os
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def results_root():
    return Path(os.environ.get('FEDDETECT_RESULTS', REPO / 'results')).resolve()


def output_root():
    return Path(os.environ.get('FEDDETECT_OUTPUT', REPO / 'output')).resolve()


def output_dir(*parts):
    path = output_root().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=None)
def runs():
    """Every run in the archive, as dictionaries in file order."""
    with (results_root() / 'runs.csv').open(newline='') as fh:
        return tuple(csv.DictReader(fh))


def run_dir(run_id):
    path = results_root() / 'runs' / run_id
    if not path.is_dir():
        raise FileNotFoundError(f'{run_id}: no run directory under {path.parent}')
    return path


def select(**fields):
    """The runs whose columns equal every given value, for example select(condition=..., role='arrival')."""
    return [r for r in runs() if all(r[k] == str(v) for k, v in fields.items())]


def record(name):
    return results_root() / 'records' / name / 'alarm.txt'


def corpus_manifest(corpus):
    return results_root() / 'corpora' / corpus / 'manifest.json'
