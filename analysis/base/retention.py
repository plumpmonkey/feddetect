"""Common-test recall of every class at each round and at F = 29 and E = 57, held-out seeds.

Writes derived/base/data/a5_trajectory.csv, one row per arm, seed, round and class for the
alarm-triggered method, the periodic control and the chronological and supervised references
(analysis.base.class_metrics), and a5_endpoints.csv, one row per arm, seed and class for the
method and the periodic control at F and E, with the full-label references' values at the same
rounds of the same seed beside them.
"""
import numpy as np
import pandas as pd

from analysis.base.class_metrics import E, F, NAMES, ORDER, load, value
from analysis.base.common import SEEDS, data_dir


def endpoints(T, arm, seeds=SEEDS, E=E, F=F, order=ORDER, ref_value=value, names=NAMES):
    rows = []
    for seed in seeds:
        for j in order:
            row = dict(arm=arm, seed=seed, cls=j, name=names[j])
            for tag, r in (('F', F), ('E', E)):
                row[f'has_output_{tag}'] = value(T, arm, seed, r, j, 'has_output')
                for col in ('recall', 'precision', 'to_benign', 'benign_false_attacks_per_100000'):
                    row[f'{col}_{tag}'] = value(T, arm, seed, r, j, col)
                for ref in ('chronological', 'supervised'):
                    row[f'{ref}_recall_{tag}'] = ref_value(T, ref, seed, r, j, 'recall')
                    row[f'{ref}_has_output_{tag}'] = ref_value(T, ref, seed, r, j, 'has_output')
                    row[f'{ref}_benign_false_attacks_per_100000_{tag}'] = ref_value(T, ref, seed, r, j, 'benign_false_attacks_per_100000')
            row['change_E_minus_F_pp'] = 100 * (row['recall_E'] - row['recall_F']) if row['has_output_F'] else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    out = data_dir()
    T, conf = load()
    T.to_csv(out / 'a5_trajectory.csv', index=False)
    P = pd.concat([endpoints(T, 'method'), endpoints(T, 'periodic')], ignore_index=True)
    P.to_csv(out / 'a5_endpoints.csv', index=False)
    print('wrote a5_trajectory.csv and a5_endpoints.csv')


if __name__ == '__main__':
    main()
