"""Regenerate the 34-class condition's measures, tables, figure and initial-class retention at
expansions from the results archive.

    python -m analysis.finer_labels
"""
from analysis.finer_labels import figure, measures, retention_at_expansions, tables


def main():
    D = measures.main()
    tables.tables(D, measures.ARRIVAL_SEEDS)
    figure.figure(D, measures.ARRIVAL_SEEDS)
    retention_at_expansions.main()
    print('written derived/finer_labels/data/fine34.json, its tables and figure, '
          'paper/tables/fine34_types_body.tex and paper/figures/fine34_type_recall.pdf')


if __name__ == '__main__':
    main()
