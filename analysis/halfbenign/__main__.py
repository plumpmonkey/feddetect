"""Regenerate the HalfBenign study's derived tables from the results archive.

    python -m analysis.halfbenign

extract.py writes derived/halfbenign/data/ from the runs and corpus manifests, and tables.py
writes derived/halfbenign/tables/ from those files.
"""
from analysis.halfbenign import extract


def main():
    extract.main()
    from analysis.halfbenign import tables     # reads the files extract.py has just written
    tables.main()


if __name__ == '__main__':
    main()
