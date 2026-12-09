"""Outcome tables from data/*.csv: T1 discovery, T2 recall and precision, T7 the arrival-schedule
contrast and T8 the Spoofing prevalence contrast.

Conventions used throughout:
  a        arrival round, onset window plus the initial training rounds, per condition
  c        confirmation round from the run's final aggregate; the output exists from c + 1
  a + 5, F = 29, E = 57   measurement rounds
  labels   distinct acquired observations from the reconciled client ledgers. "By round r"
           counts every label revealed in rounds 1 to r inclusive; "before round r" counts
           rounds 1 to r - 1
  recall   recomputed from the common-test confusion counts; zero by construction when the
           class has no output that round, which is reported apart as "no output"
  precision  undefined when no test row was predicted as the class
"""
import pandas as pd

from analysis.conditions import common as C
from analysis.conditions import tablefmt as fmt

ARMS = ('arrival', 'chronological', 'supervised')
ARM_NAME = {'arrival': 'method', 'chronological': 'chronological', 'supervised': 'supervised'}

runs = decl = R = CF = conf = labels = pres = RUN = None


def load():
    global runs, decl, R, CF, conf, labels, pres, RUN
    D = C.derived('data')
    runs = pd.read_csv(D / 'runs.csv')
    decl = pd.read_csv(D / 'declarations.csv')
    R = pd.read_csv(D / 'rounds.csv')
    CF = pd.read_csv(D / 'confusion.csv')
    conf = pd.read_csv(D / 'confirmations.csv')
    labels = pd.read_csv(D / 'client_labels.csv')
    pres = pd.read_csv(D / 'presented.csv')
    RUN = {(r.condition, r.seed, r.role): r.run for r in runs.itertuples()}
    for cond in C.CONDITIONS:      # the declaration is the same at every seed of a condition
        ref = dec(cond)
        for s in C.SEEDS:
            assert dec(cond, s) == ref, (cond, s)


def dec(cond, seed=110):
    d = decl[(decl.condition == cond) & (decl.seed == seed)]
    return dict(arrival={int(r.cls): int(r.a) for r in d.itertuples()}, F=int(d.F.iloc[0]), E=int(d.E.iloc[0]),
                cap=int(d.cap.iloc[0]), clients=int(d.clients.iloc[0]),
                per_window={int(r.cls): int(r.declared_per_window) for r in d.itertuples()},
                window=int(d.window.iloc[0]))


def arriving(cond):
    """Arriving classes in the condition's own arrival order."""
    a = dec(cond)['arrival']
    return sorted(a, key=a.get)


def row(run, rnd, cls):
    x = R[(R.run == run) & (R['round'] == rnd) & (R.cls == cls)]
    assert len(x) == 1, (run, rnd, cls)
    return x.iloc[0]


def confirmation(run, cls):
    x = conf[(conf.run == run) & (conf.cls == cls)]
    assert len(x) <= 1
    return int(x['round'].iloc[0]) if len(x) else None


def labels_by(run, upto, cls=None, before=False):
    x = labels[labels.run == run]
    x = x[x['round'] < upto] if before else x[x['round'] <= upto]
    if cls is not None:
        x = x[x.cls == cls]
    return int(x.n.sum())


def presented_by(cond, seed, cls, upto):
    x = pres[(pres.condition == cond) & (pres.seed == seed) & (pres.cls == cls) & (pres['round'] <= upto)]
    return int(x.n.sum())


# ---------------------------------------------------------------- T1 discovery
def t1():
    full = []
    for cond in C.CONDITIONS:
        d = dec(cond)
        for cls in arriving(cond):
            a = d['arrival'][cls]
            for s in C.SEEDS:
                run = RUN[(cond, s, 'arrival')]
                c = confirmation(run, cls)
                own = labels_by(run, c, cls) if c is not None else labels_by(run, d['E'], cls)
                tot = labels_by(run, c) if c is not None else labels_by(run, d['E'])
                full.append(dict(condition=cond, seed=s, cls=cls, name=C.NAMES[cls], a=a, c=c if c else '',
                                 delay=(c - a) if c else '', confirmed_after_F=bool(c and c > d['F']),
                                 own_labels_by_c=own, total_labels_by_c=tot,
                                 status='confirmed' if c else 'unconfirmed at E'))
    fmt.write('T1_discovery', full)


# ---------------------------------------------------------------- T2 recall and precision
def times(cond, cls):
    d = dec(cond)
    out = []
    if cls in d['arrival']:
        out.append(('a + 5', d['arrival'][cls] + 5))
    return out + [('F', d['F']), ('E', d['E'])]


def t2():
    for cond in C.CONDITIONS:
        full = []
        for cls in C.ORDER:
            for label, rnd in times(cond, cls):
                for arm in ARMS:
                    rs = [RUN[(cond, s, arm)] for s in C.SEEDS]
                    xs = [row(r, rnd, cls) for r in rs]
                    for s, x in zip(C.SEEDS, xs):
                        full.append(dict(condition=cond, cls=cls, name=C.NAMES[cls], time=label, round=rnd,
                                         arm=ARM_NAME[arm], seed=s, has_output=bool(x.has_output),
                                         recall=x.recall, precision=x.precision, test_rows=int(x.test_rows),
                                         head_width=int(x.head_width)))
        fmt.write(f'T2_recall_{C.SHORT[cond]}', full)


# ---------------------------------------------------------------- T7 arrival schedule
def remaining_at(run, rnd, clients, cap):
    L = labels[(labels.run == run) & (labels['round'] < rnd)]
    per_client = L.groupby('client').n.sum().reindex(range(clients), fill_value=0)
    rem = cap - per_client
    return int(rem.min()), float(rem.mean()), int(rem.sum())


def at(run, rnd, cls):
    """Recall and precision at one round, with whether the class had an output then."""
    x = row(run, rnd, cls)
    return dict(out=bool(x.has_output), recall=float(x.recall), precision=float(x.precision))


def rdiff(A, B):
    """A minus B in points; None when neither has an output."""
    if not A['out'] and not B['out']:
        return None
    return A['recall'] - B['recall']


def contrast(cond_a, cond_b, name, classes):
    """Paired by seed: cond_a minus cond_b for each class at each condition's own times."""
    full = []
    da, db = dec(cond_a), dec(cond_b)
    names = (C.SHORT[cond_a], C.SHORT[cond_b])
    for cls in classes:
        for s in C.SEEDS:
            ra, rb = RUN[(cond_a, s, 'arrival')], RUN[(cond_b, s, 'arrival')]
            rec = {}
            for tag, cond, run, d in (('a', cond_a, ra, da), ('b', cond_b, rb, db)):
                a = d['arrival'][cls]
                c = confirmation(run, cls)
                rmin, rmean, rsum = remaining_at(run, a, d['clients'], d['cap'])
                rec[tag] = dict(a=a, c=c, delay=(c - a) if c else None,
                                x5=at(run, a + 5, cls), xF=at(run, d['F'], cls), xE=at(run, d['E'], cls),
                                pres5=presented_by(cond, s, cls, a + 5), acq5=labels_by(run, a + 5, cls),
                                acqF=labels_by(run, d['F'], cls), rem_min=rmin, rem_mean=rmean, rem_fed=rsum)
            A, B = rec['a'], rec['b']
            dd = (A['delay'] - B['delay']) if (A['delay'] is not None and B['delay'] is not None) else None
            v5 = rdiff(A['x5'], B['x5'])
            vF = rdiff(A['xF'], B['xF'])
            vE = rdiff(A['xE'], B['xE'])
            both = lambda k: A[k]['out'] and B[k]['out']
            flat = {}
            for tag, X in ((names[0], A), (names[1], B)):
                for k, v in X.items():
                    if k in ('x5', 'xF', 'xE'):
                        t = {'x5': 'a5', 'xF': 'F', 'xE': 'E'}[k]
                        flat.update({f'{tag}_output_{t}': v['out'], f'{tag}_recall_{t}': v['recall'],
                                     f'{tag}_precision_{t}': v['precision']})
                    else:
                        flat[f'{tag}_{k}'] = v
            full.append(dict(cls=cls, name=C.NAMES[cls], seed=s, **flat, delay_difference=dd,
                             recall_a5_difference=v5, recall_F_difference=vF, recall_E_difference=vE,
                             recall_differences_both_have_output=f"a5 {both('x5')}, F {both('xF')}, E {both('xE')}"))
    fmt.write(name, full)


def t7():
    contrast(C.VARIANTS[0], C.BASE, 'T7_schedule', arriving(C.BASE))


# ---------------------------------------------------------------- T8 Spoofing prevalence
def t8():
    full = []
    cls = 4
    conds = (C.VARIANTS[1], C.BASE, C.VARIANTS[2])
    assert len({dec(c)['arrival'][cls] for c in conds}) == 1, 'Spoofing arrives at different rounds'
    by = {}
    for s in C.SEEDS:
        for cond in conds:
            d = dec(cond)
            run = RUN[(cond, s, 'arrival')]
            a = d['arrival'][cls]
            c = confirmation(run, cls)
            x5, xF, xE = at(run, a + 5, cls), at(run, d['F'], cls), at(run, d['E'], cls)
            cm5 = CF[(CF.run == run) & (CF['round'] == a + 5) & (CF.true == 0)].iloc[0]
            benign_rows = sum(int(cm5[f'pred_{j}']) for j in range(8))
            rmin, rmean, rsum = remaining_at(run, a, d['clients'], d['cap'])
            by[(cond, s)] = dict(condition=cond, seed=s, a=a, c=c, delay=(c - a) if c else None,
                                 per_client_window=d['per_window'][cls], window_share=d['per_window'][cls] / d['window'],
                                 presented_a5=presented_by(cond, s, cls, a + 5), presented_F=presented_by(cond, s, cls, d['F']),
                                 acquired_a5=labels_by(run, a + 5, cls), acquired_F=labels_by(run, d['F'], cls),
                                 remaining_min=rmin, remaining_mean=rmean, remaining_federation=rsum,
                                 x5=x5, xF=xF, xE=xE,
                                 benign_false_attacks_a5=float(row(run, a + 5, 0).benign_false_attacks_per_100000),
                                 benign_as_spoofing_per_100000_a5=int(cm5['pred_4']) * 100000 / benign_rows)
    for s in C.SEEDS:
        base = by[(C.BASE, s)]
        for cond in conds:
            rec = by[(cond, s)]
            cells = {}
            if cond != C.BASE:
                dd = (rec['delay'] - base['delay']) if (rec['delay'] is not None and base['delay'] is not None) else None
                for k in ('x5', 'xF', 'xE'):
                    cells[k] = rdiff(rec[k], base[k])
            else:
                dd = None
            flat = {k: v for k, v in rec.items() if k not in ('x5', 'xF', 'xE')}
            for k, t in (('x5', 'a5'), ('xF', 'F'), ('xE', 'E')):
                flat.update({f'output_{t}': rec[k]['out'], f'recall_{t}': rec[k]['recall'], f'precision_{t}': rec[k]['precision']})
                flat[f'recall_{t}_minus_primary'] = cells[k] if k in cells else None
            flat['delay_minus_primary'] = dd
            full.append(flat)
    fmt.write('T8_prevalence', full)


def main():
    load()
    t1(); t2(); t7(); t8()


if __name__ == '__main__':
    main()
