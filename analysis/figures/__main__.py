"""Regenerate every paper figure and figure-side table of this package.

    python -m analysis.figures [--corpus DIR]

Run from the repository root. Reads the intermediate tables under $FEDDETECT_OUTPUT/derived/,
which the other analysis packages write, run records from $FEDDETECT_RESULTS, and the base
condition's seed-110 corpus for the class-overlap and t-SNE figures: --corpus, else
FEDDETECT_CORPUS, else data/corpora/stratified10-five-abundant-first-seed110. Writes the
displays under $FEDDETECT_OUTPUT/paper/{figures,tables}/ and the digests of every input with
the values the overlap and t-SNE figures rest on under $FEDDETECT_OUTPUT/derived/figures/.
"""
import argparse

from analysis.figures import base_condition, class_tsne, common, conditions, evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m analysis.figures', description=__doc__.split('\n')[0])
    parser.add_argument('--corpus', help='directory of the base condition seed-110 corpus')
    args = parser.parse_args(argv)
    base_condition.main()
    evaluation.main()
    conditions.main(args.corpus)
    class_tsne.main(args.corpus)
    common.check_inputs()
    path = common.write_sources()
    print(f'Wrote {len(common.OUTPUTS)} files from {len(common.INPUTS)} inputs; digests in {common.label(path)}.')


if __name__ == '__main__':
    main()
