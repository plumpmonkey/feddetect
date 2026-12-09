"""Writing the outcome tables: each table is written at full precision to tables/<name>.csv."""
import csv
import math

from analysis.conditions import common as C


def tables():
    return C.derived('tables')


def isnan(x):
    return x is None or x == '' or (isinstance(x, float) and math.isnan(x))


def write(name, rows):
    """rows: dicts with the same keys; an undefined value is written as an empty cell."""
    if rows:
        keys = list(rows[0].keys())
        with open(tables() / f'{name}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: ('' if isnan(v) else v) for k, v in r.items()})
    print(f'{name}: {len(rows)} rows')
