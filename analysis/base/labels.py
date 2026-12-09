"""Annotation volume and effort of the base condition's annotated runs, from the client ledgers.

Every count is of distinct stream observations whose label was revealed, once within each
client (the ledger key). Every run's ledgers are first reconciled with every client-round
record (analysis.ledgers.reconcile) and the script stops on any mismatch, so the federation
totals below are sums of client counts that each agree with what the client reported.
Historical supervision and repeated training presentations are not acquired labels and are not
counted.

Writes, under derived/base/data/:
  a2_federation_rounds.csv  run and round: the federation's labels, cumulative, the peak client,
                            clients at the ceiling, by purpose and class, and common-test recall
  a2_run_totals.csv         one row per run: totals, per-client distribution, peaks, cap use,
                            ceiling rounds, labels after F, by purpose and use
  a2_classes.csv            run and arriving class: arrival, confirmation, labels by c, own-class
                            labels by c and by E, by purpose, remaining allowance at arrival
  a2_purpose_class.csv      run, purpose and class: labels
  a2_targeted_yield.csv     run, purpose and target class: labels drawn for the target and hits
Reads data/rounds.csv, which analysis.base.rounds writes.
"""
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import ledgers
from analysis.base import rounds
from analysis.base.common import data_dir

F, E = 29, 57
PURPOSES = ('audit', 'calibration', 'validation', 'investigation', 'learning', 'candidate', 'reserve', 'session')
USES = ('train', 'fit', 'cal', 'val')


def arrivals(cfg):
    """{class: arrival round}: the onset window plus the initial training rounds."""
    st = cfg['annotation']['stream']
    out = {}
    for w, classes in (st.get('arrivals') or {}).items():
        for c in classes:
            out[int(c)] = int(w) + int(st['initial_training_rounds'])
    return out


def load(run):
    d = Path(run['dir'])
    L, R = ledgers.ledgers(d), ledgers.client_records(d)
    rec, problems = ledgers.reconcile(d, L, R)
    if problems:
        raise SystemExit(f"{run['run']}: reconciliation failed: {problems[:5]}")
    cfg = ledgers.run_config(d)
    clients = sorted({c for _, c in R})
    rounds_ = sorted({r for r, _ in R})
    for c in clients:
        L.setdefault(c, ledgers.empty_ledger())
    return dict(L=L, R=R, rec=rec, cfg=cfg, clients=clients, rounds=rounds_,
                cap=int(cfg['annotation']['total_budget']), ceiling=int(cfg['annotation']['sessions']['ceiling']),
                arrivals=arrivals(cfg), confirmations=confirmations(d))


def confirmations(d):
    aggs = sorted(glob.glob(str(d / 'r*-aggregate.json')))
    last = json.load(open(aggs[-1]))
    return {int(x['class']): int(x['round']) for x in (last.get('confirmations') or [])}


def client_round_rows(run, x):
    out = []
    for c in x['clients']:
        led = x['L'][c]
        rnd, lab, pur = led['round'], led['label'], led['purpose']
        by_r = Counter(rnd.tolist()); by_rp = Counter(zip(rnd.tolist(), pur.tolist()))
        by_rc = Counter(zip(rnd.tolist(), lab.tolist()))
        cum = 0
        for r in x['rounds']:
            n = by_r.get(r, 0); cum += n
            row = dict(run=run['run'], set=run['set'], condition=run['condition'], seed=run['seed'], arm=run['arm'],
                       client=c, round=r, labels=n, cumulative=cum, remaining=x['cap'] - cum,
                       at_ceiling=int(n >= x['ceiling']))
            for p in PURPOSES:
                row[f'purpose_{p}'] = by_rp.get((r, p), 0)
            for k in sorted({int(v) for v in lab.tolist()}):
                row[f'class_{k}'] = by_rc.get((r, k), 0)
            out.append(row)
    return out


def main():
    out = data_dir()
    R_all = [r for r in rounds.runs() if r['role'] in ('arrival', 'control', 'nonadaptive') and r['present']]
    rounds_csv = pd.read_csv(out / 'rounds.csv', low_memory=False)
    fed_rows, totals, class_rows, pc_rows, yield_rows = [], [], [], [], []
    checked = 0
    for run in R_all:
        x = load(run)
        checked += sum(r['client_rounds_checked'] for r in x['rec'])
        cr = pd.DataFrame(client_round_rows(run, x)).fillna(0)
        # federation per round
        g = cr.groupby('round')
        fed = pd.DataFrame({'labels': g.labels.sum(), 'cumulative': g.cumulative.sum(),
                            'peak_client_labels': g.labels.max(), 'clients_at_ceiling': g.at_ceiling.sum()})
        for col in [c for c in cr.columns if c.startswith('purpose_') or c.startswith('class_')]:
            fed[col] = g[col].sum()
        fed = fed.reset_index()
        rr = rounds_csv[rounds_csv.run == run['run']].set_index('round')
        for col in [c for c in rr.columns if c.startswith('recall_')]:
            fed[col] = fed['round'].map(rr[col])
        for i, k in enumerate(('run', 'set', 'condition', 'seed', 'arm')):
            fed.insert(i, k, run[k])
        fed_rows.append(fed)
        # run totals
        per_client = cr.groupby('client').labels.sum()
        acquiring = cr[cr.labels > 0]
        all_led = {k: np.concatenate([x['L'][c][k] for c in x['clients']]) for k in ('round', 'label', 'purpose', 'use', 'target')}
        t = dict(run=run['run'], set=run['set'], condition=run['condition'], seed=run['seed'], arm=run['arm'],
                 clients=len(x['clients']), run_cap_per_client=x['cap'], ceiling_per_client_round=x['ceiling'],
                 federation_labels=int(cr.labels.sum()),
                 client_total_min=int(per_client.min()), client_total_median=float(per_client.median()),
                 client_total_max=int(per_client.max()),
                 clients_at_run_cap=int((per_client >= x['cap']).sum()),
                 cap_use=float(cr.labels.sum() / (len(x['clients']) * x['cap'])),
                 peak_client_round=int(cr.labels.max()), peak_federation_round=int(fed.labels.max()),
                 client_rounds_with_labels=int(len(acquiring)),
                 client_rounds_at_ceiling=int(cr.at_ceiling.sum()),
                 first_labelled_round=int(acquiring['round'].min()) if len(acquiring) else '',
                 last_labelled_round=int(acquiring['round'].max()) if len(acquiring) else '',
                 labels_through_F=int(cr[cr['round'] <= F].labels.sum()),
                 labels_after_F=int(cr[cr['round'] > F].labels.sum()))
        for p in PURPOSES:
            t[f'purpose_{p}'] = int((all_led['purpose'] == p).sum())
        # lifecycle.assign_uses: train is classifier fitting only (candidate draws), fit is
        # classifier and reference fitting, cal calibration and val validation
        for u in USES:
            t[f'use_{u}'] = int((all_led['use'] == u).sum())
        other_uses = sorted(set(all_led['use'].tolist()) - set(USES))
        if other_uses:
            raise SystemExit(f"{run['run']}: unexpected uses {other_uses}")
        other_p = sorted(set(all_led['purpose'].tolist()) - set(PURPOSES))
        if other_p:
            raise SystemExit(f"{run['run']}: unexpected purposes {other_p}")
        totals.append(t)
        # purpose x class
        for (p, k), n in Counter(zip(all_led['purpose'].tolist(), all_led['label'].tolist())).items():
            pc_rows.append(dict(run=run['run'], set=run['set'], condition=run['condition'], seed=run['seed'], arm=run['arm'],
                                purpose=p, cls=int(k), labels=int(n)))
        # targeted draws: labels drawn for a target class and how many were of that class (lifecycle.draw_yield)
        tg = all_led['target'] >= 0
        for (p, tc), n in Counter(zip(all_led['purpose'][tg].tolist(), all_led['target'][tg].tolist())).items():
            sel = tg & (all_led['purpose'] == p) & (all_led['target'] == tc)
            yield_rows.append(dict(run=run['run'], set=run['set'], condition=run['condition'], seed=run['seed'], arm=run['arm'],
                                   purpose=p, target=int(tc), drawn=int(n), hits=int((all_led['label'][sel] == tc).sum())))
        # arriving classes
        for k, a in sorted(x['arrivals'].items(), key=lambda kv: kv[1]):
            c = x['confirmations'].get(k)
            remaining = [x['cap'] - int((x['L'][cl]['round'] <= a - 1).sum()) for cl in x['clients']]
            own = all_led['label'] == k
            row = dict(run=run['run'], set=run['set'], condition=run['condition'], seed=run['seed'], arm=run['arm'], cls=k,
                       arrival=a, confirmed=c is not None, confirmation=c if c is not None else '',
                       delay=(c - a) if c is not None else '',
                       after_F=(c > F) if c is not None else '',
                       labels_by_c=int((all_led['round'] <= c).sum()) if c is not None else '',
                       own_by_c=int((own & (all_led['round'] <= c)).sum()) if c is not None else '',
                       own_by_a5=int((own & (all_led['round'] <= a + 5)).sum()),
                       labels_by_a5=int((all_led['round'] <= a + 5).sum()),
                       own_by_F=int((own & (all_led['round'] <= F)).sum()),
                       own_by_E=int((own & (all_led['round'] <= E)).sum()),
                       own_clients_by_E=int(sum(1 for cl in x['clients'] if (x['L'][cl]['label'] == k).any())),
                       remaining_at_a_federation=int(sum(remaining)), remaining_at_a_client_min=int(min(remaining)),
                       remaining_at_a_client_max=int(max(remaining)), federation_allowance=len(x['clients']) * x['cap'])
            for p in PURPOSES:
                row[f'own_{p}_by_E'] = int((own & (all_led['purpose'] == p)).sum())
            class_rows.append(row)
    fed = pd.concat(fed_rows)
    # class columns in class order, whichever run first reports each class
    other = [c for c in fed.columns if not c.startswith('class_')]
    fed = fed[other + sorted((c for c in fed.columns if c.startswith('class_')), key=lambda c: int(c[6:]))]
    fed.to_csv(out / 'a2_federation_rounds.csv', index=False)
    pd.DataFrame(totals).to_csv(out / 'a2_run_totals.csv', index=False)
    pd.DataFrame(class_rows).to_csv(out / 'a2_classes.csv', index=False)
    pd.DataFrame(pc_rows).sort_values(['run', 'purpose', 'cls']).to_csv(out / 'a2_purpose_class.csv', index=False)
    pd.DataFrame(yield_rows).sort_values(['run', 'purpose', 'target']).to_csv(out / 'a2_targeted_yield.csv', index=False)
    print(f'{len(R_all)} annotated runs; every client ledger reconciles with its {checked} client-round records')


if __name__ == '__main__':
    main()
