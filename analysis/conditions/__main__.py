"""Regenerate every output of the package from the results archive.

    python -m analysis.conditions [--export DIR]

Writes data/*.csv and tables/*.csv under $FEDDETECT_OUTPUT/derived/conditions/ and
paper/tables/allocation_controls.tex under $FEDDETECT_OUTPUT. --export (or FEDDETECT_EXPORT)
names the prepared export whose common test arrays the local models are scored on.
"""
import argparse
import sys

from analysis.conditions import allocation_controls, extract, local_models, outcome_tables, support_tables


def main():
    ap = argparse.ArgumentParser(prog='python -m analysis.conditions', description=__doc__.split('\n')[0])
    ap.add_argument('--export', help='the prepared export holding inputs/test_x.npy and inputs/test_y.npy')
    a = ap.parse_args()
    extract.main()
    local_models.main(export=a.export)
    outcome_tables.main()
    problems = support_tables.main()
    allocation_controls.main()
    if problems:
        sys.exit(f'{len(problems)} consistency checks failed')


if __name__ == '__main__':
    main()
