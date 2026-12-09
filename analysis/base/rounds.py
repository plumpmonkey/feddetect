"""Per-round tables of the base condition's held-out runs, read from the runs' own files.

Writes, under derived/base/data/:
  runs.csv           one row per run: label, set, condition, seed, arm, policy, role and the run's
                     directory relative to the results archive
  rounds.csv         one row per run and round: per-class common-test recall and precision, Benign
                     false attacks per 100,000, the round's minimum monitoring score and alarm flag,
                     federation coverage, labels revealed that round (ledger and annot_total, which
                     must agree), labels by purpose, and per class the clients with a reference in
                     service (state shared or local) and with a validated one (shared validated or
                     local). Before any total is summed, every client's ledger is reconciled with
                     every one of its client-round records (analysis.ledgers): the round's count, by
                     class and by role and class, the cumulative ledger size, and the final ledger
  confirmations.csv  run, class, round
  producers.csv      the nineteen calibration producers' stream scores, and the pooled record's
                     threshold
"""
import csv
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from analysis import ledgers, results
from analysis.base.common import COND, CONTROLS, SEEDS, data_dir, label, run_dir, run_id

STATE_IN_SERVICE = {2, 3, 4}      # shared provisional, shared validated, local (client.py state codes)
STATE_VALIDATED = {3, 4}
PRODUCER_SEEDS = range(60, 79)
POOLED_RECORD = f'cal-v2-{COND}-6078'
RUN_FIELDS = ['run', 'set', 'condition', 'seed', 'arm', 'policy', 'role', 'path', 'present']


def runs():
    spec = [(s, 'control') for s in CONTROLS]
    for s in SEEDS:
        spec += [(s, arm) for arm in ('method', 'non-adaptive', 'chronological', 'supervised', 'periodic')]
    out = []
    for seed, arm in spec:
        role = {'method': 'arrival', 'periodic': 'arrival', 'non-adaptive': 'nonadaptive'}.get(arm, arm)
        policy = 'session' if role in ('arrival', 'control', 'nonadaptive') else '-'
        if arm == 'periodic':
            policy = 'periodic'
        rid = run_id(arm, seed)
        d = run_dir(arm, seed)
        out.append(dict(run=label(arm, seed), set='held-out', condition=COND, seed=seed, arm=arm, policy=policy,
                        role=role, path=f'runs/{rid}', present=d.is_dir(), dir=d))
    return out


def confusion_cells(agg):
    rows, cols, cm = agg['confusion_rows'], agg['confusion_columns'], agg['confusion']
    out = {}
    for k in rows:
        c = int(k.replace('class', ''))
        i = rows.index(k); tot = sum(cm[i])
        out[f'recall_{c}'] = (cm[i][cols.index(k)] / tot) if (k in cols and tot) else 0.0
    for k in cols:
        c = int(k.replace('class', ''))
        j = cols.index(k); col = sum(cm[i][j] for i in range(len(rows)))
        out[f'precision_{c}'] = (cm[rows.index(k)][j] / col) if (k in rows and col) else ''
    return out


def ledger_counts(d):
    """Labels revealed per round, overall and by purpose, from every client's ledger."""
    per_round = defaultdict(int); per_purpose = defaultdict(lambda: defaultdict(int)); per_class = defaultdict(lambda: defaultdict(int))
    for p in glob.glob(str(d / 'annotation' / 'client_*_ledger.json')):
        for v in json.load(open(p)).values():
            r = int(v[1]); purpose = str(v[6]) if len(v) > 6 else str(v[2])
            per_round[r] += 1; per_purpose[r][purpose] += 1; per_class[r][int(v[0])] += 1
    return per_round, per_purpose, per_class


def stream_score(path):
    txt = path.read_text() if path.is_file() else ''
    m = re.findall(r'alarm_tau\s*[=:]?\s*(-?[0-9.]+)', txt)
    return m[-1] if m else ''


def main():
    R = runs()
    out = data_dir()
    with open(out / 'runs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS, extrasaction='ignore'); w.writeheader(); w.writerows(R)
    rows, confs, purposes_seen, problems = [], [], set(), []
    client_rounds_checked = 0
    for run in R:
        if not run['present']:
            continue
        d = Path(run['dir'])
        aggs = {json.load(open(p))['round']: json.load(open(p)) for p in glob.glob(str(d / 'r*-aggregate.json'))}
        if not aggs:
            continue
        last = aggs[max(aggs)]
        for x in last.get('confirmations') or []:
            confs.append(dict(run=run['run'], cls=x['class'], round=x['round']))
        annotated = run['role'] in ('arrival', 'control', 'nonadaptive')
        if annotated:
            checked, client_problems = ledgers.reconcile(d)
            problems += [f"{run['run']} {p}" for p in client_problems]
            client_rounds_checked += sum(c['client_rounds_checked'] for c in checked)
        per_round, per_purpose, per_class = ledger_counts(d) if annotated else ({}, {}, {})
        clients = defaultdict(dict)
        if annotated:
            for p in glob.glob(str(d / 'r*-c*.json')):
                rr, cc = os.path.basename(p)[1:-5].split('-c')
                clients[int(rr)][int(cc)] = json.load(open(p))
        for r in sorted(aggs):
            a = aggs[r]; ann = a.get('annotation') or {}
            row = dict(run=run['run'], set=run['set'], condition=run['condition'], seed=run['seed'], arm=run['arm'], round=r)
            row.update(confusion_cells(a))
            row['benign_false_attacks_per_100000'] = a.get('benign_false_attacks_per_100000', '')
            row['score_min'] = ann.get('ann_score_min', '')
            row['alarm'] = ann.get('ann_alarm', '')
            row['coverage_rate'] = ann.get('ann_coverage_rate', '')
            if annotated:
                cr = clients.get(r, {})
                at = sum((m.get('annot_total', 0) or 0) for m in cr.values())
                row['labels'] = per_round.get(r, 0)
                row['labels_annot_total'] = at
                if at != per_round.get(r, 0):        # the federation sum, after the per-client check
                    problems.append(f"{run['run']} round {r}: federation ledger {per_round.get(r, 0)} against annot_total {at}")
                for purpose, n in per_purpose.get(r, {}).items():
                    row[f'labels_{purpose}'] = n; purposes_seen.add(purpose)
                for cls, n in per_class.get(r, {}).items():
                    row[f'labels_class_{cls}'] = n
                classes = sorted({int(k[7:]) for m in cr.values() for k in m if k.startswith('state_c')})
                for c in classes:
                    states = [m.get(f'state_c{c}') for m in cr.values()]
                    row[f'clients_ref_in_service_{c}'] = sum(1 for s in states if s in STATE_IN_SERVICE)
                    row[f'clients_ref_validated_{c}'] = sum(1 for s in states if s in STATE_VALIDATED)
                row['clients'] = len(cr)
            rows.append(row)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (not k in ('run', 'set', 'condition', 'seed', 'arm', 'round'), k))
    with open(out / 'rounds.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    with open(out / 'confirmations.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['run', 'cls', 'round']); w.writeheader(); w.writerows(confs)
    # the calibration producers and the pooled record
    prod = [dict(kind='producer', seed=s, stream_score=stream_score(results.record(f'{COND}-seed{s}-producer')))
            for s in PRODUCER_SEEDS]
    prod.append(dict(kind='pooled', seed='60-78', stream_score=stream_score(results.record(POOLED_RECORD))))
    with open(out / 'producers.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['kind', 'seed', 'stream_score']); w.writeheader(); w.writerows(prod)
    present = sum(1 for r in R if r['present'])
    print(f'runs {present} of {len(R)} present; rounds rows {len(rows)}; confirmations {len(confs)}; purposes {sorted(purposes_seen)}')
    print(f'every client ledger reconciles with its {client_rounds_checked} client-round records and its final count'
          if not problems else f'RECONCILIATION PROBLEMS {len(problems)}: {problems[:3]}')
    if problems:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
