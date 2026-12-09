"""Labels spent before the first arrival and labels of each arriving class by its a + 5.

Per policy (alarm-triggered method and periodic control) and held-out seed: the labels revealed
before the first arrival (rounds 1 to 7; Mirai's first window is presented in round 8), and the
labels of each arriving class revealed through its arrival round plus five, beside every label
revealed by then. Labels revealed in a round become fittable one round later.

Reads data/a2_federation_rounds.csv and data/a2_classes.csv, which analysis.base.labels writes;
writes data/a4_targeting.csv.
"""
import pandas as pd

from analysis.base.common import COND, SEEDS, data_dir

ARRIVING = (2, 4, 3, 5, 6)


def main():
    out = data_dir()
    FR = pd.read_csv(out / 'a2_federation_rounds.csv', low_memory=False)
    K = pd.read_csv(out / 'a2_classes.csv', keep_default_na=False)
    FR = FR[(FR.set == 'held-out') & (FR.condition == COND)]
    K = K[(K.set == 'held-out') & (K.condition == COND)]
    first = int(K.arrival.min())
    rows = []
    for arm in ('method', 'periodic'):
        for seed in SEEDS:
            before = int(FR[(FR.arm == arm) & (FR.seed == seed) & (FR['round'] < first)].labels.sum())
            rec = dict(arm=arm, seed=seed, labels_before_first_arrival=before)
            for c in ARRIVING:
                k = K[(K.arm == arm) & (K.seed == seed) & (K.cls == c)].iloc[0]
                rec[f'own_by_a5_{c}'] = int(k.own_by_a5); rec[f'all_by_a5_{c}'] = int(k.labels_by_a5)
            rows.append(rec)
    pd.DataFrame(rows).to_csv(out / 'a4_targeting.csv', index=False)
    print('wrote a4_targeting.csv')


if __name__ == '__main__':
    main()
