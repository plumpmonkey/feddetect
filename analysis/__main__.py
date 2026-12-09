"""Regenerate every table and figure of the paper from the results archive.

    python -m analysis [--export DIR] [--corpus DIR]

Runs the packages in dependency order: the base condition, the flagging extracts, the
overall table, the other traffic conditions, the HalfBenign study, the 34-class condition and
finally the figures, which read the intermediate tables the others write.

--export is the prepared export (`data/export` by default), whose common test population
the conditions package uses to evaluate saved client models. --corpus is the base condition's
seed-110 corpus (`data/corpora/stratified10-five-abundant-first-seed110` by default), from
which the class-overlap and t-SNE figures sample. Build it with
`python run_experiments.py corpus stratified10-five-abundant-first 110`.
"""
import argparse
import os
import subprocess
import sys

from analysis import results

PACKAGES = (('base', 'base condition'), ('flagging', 'flagging'), ('overall', 'overall'),
            ('conditions', 'traffic conditions'), ('halfbenign', 'HalfBenign study'),
            ('finer_labels', '34-class condition'), ('figures', 'figures'))


def main():
    ap = argparse.ArgumentParser(prog='python -m analysis', description=__doc__.split('\n')[0])
    ap.add_argument('--export', help='the prepared export directory')
    ap.add_argument('--corpus', help='the base condition seed-110 corpus')
    a = ap.parse_args()
    env = dict(os.environ)
    if a.export:
        env['FEDDETECT_EXPORT'] = a.export
    # Each package runs in its own process, so that plotting settings one package makes
    # cannot reach another's figures.
    for package, name in PACKAGES:
        print(f'== {name}', flush=True)
        extra = ['--corpus', a.corpus] if package == 'figures' and a.corpus else []
        subprocess.run([sys.executable, '-m', f'analysis.{package}', *extra], env=env, check=True,
                       cwd=results.REPO)
    print(f'Tables and figures written to {results.output_dir("paper")}')


if __name__ == '__main__':
    main()
