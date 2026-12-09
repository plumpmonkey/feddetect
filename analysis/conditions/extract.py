"""Extract the conditions' runs into tidy tables. Reads only the runs' own files and the
corpus manifests; computes no outcome comparison. Writes, under data/:

  runs.csv            one row per run: condition, seed, role, arm, reuse, path (relative to the
                      results archive), attempt
  rounds.csv          per run, round and class: head membership, test rows, hits, predicted,
                      recall, precision (empty when no row was predicted as the class), the
                      share of the class's rows predicted Benign, Benign false attacks per
                      100,000, acquired labels to date (federation, after reconciliation) and
                      fitted rows that round
  confusion.csv       per run, round and true class: the confusion row, predicted class 0 to 7
  confirmations.csv   per method or control run: class and confirmation round
  declarations.csv    per condition and seed: clients, each class's arrival round, F, E, cap
  presented.csv       per condition, seed, client and arriving class: rows presented by round,
                      from the manifest's arrival_presentation (window m is presented at T0 + m)
  stream_counts.csv   per condition, seed and client: historical fit, calibration and validation
                      role sizes, and the whole stream's rows by class
  client_labels.csv   per method or control run, client, reveal round, class, purpose and use:
                      distinct acquired observations
  client_rounds.csv   per method or control run, client and round: the client-round fields the
                      tables read (labels, held-out telemetry, reference states, coverage)
  monitor.csv         per method or control run and round: every scalar `ann_` field of the
                      aggregate's annotation record
  reason_codes.csv    `regional_evidence.REASONS`, decoding `win_rsr_*` (rate) and
                      `win_rsm_*` (MMD): why a region-window statistic has no usable evidence;
                      a missing field means the statistic was not recorded for that region
  reconciliation.csv  per method or control run and client: the ledger reconciliation of
                      `analysis.ledgers`. Any mismatch stops the extraction
"""
import csv
import math
import sys
from collections import Counter

import regional_evidence
from analysis.conditions import common as C

CLIENT_FIELDS = ('annot_total', 'ledger_entries', 'monitoring_round', 'version', 'version_monitored',
                 'sessions_open', 'regions_alarming', 'regions_blocked', 'win_flag_total', 'win_n_total',
                 'win_cov_rate', 'win_cov_mmd', 'win_cov_prov', 'backlog', 'buffer_historical',
                 'buffer_annotated_total', 'buffer_annotated_used', 'distinct_fitted', 'version_id',
                 'version_id_monitored')
CLIENT_PREFIXES = ('heldout_recall_', 'heldout_n_', 'heldout_flag_', 'state_c', 'spent_', 'final_', 'win_sup_',
                   'win_n_', 'win_flag_', 'ref_c', 'region_c', 'win_rsr_', 'win_rsm_')


def write(name, rows, header=None):
    header = header or list(rows[0].keys())
    with open(C.derived('data') / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction='raise')
        w.writeheader()
        for row in rows:
            w.writerow({k: ('' if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()})
    print(f'{name}: {len(rows)} rows')


def main():
    runs = C.inventory()
    write('runs.csv', runs)

    decl_rows, presented, stream = [], [], []
    for cond in C.CONDITIONS:
        for seed in sorted(set(C.SEEDS) | set(C.CONTROL_SEEDS.get(cond, ()))):
            dec = C.declaration(cond, seed)
            for cls, a in dec['arrival'].items():
                decl_rows.append(dict(condition=cond, seed=seed, clients=dec['clients'], cls=cls, name=C.NAMES[cls],
                                      a=a, declared_per_window=dec['declared_per_window'][cls],
                                      T0=dec['T0'], F=dec['F'], E=dec['E'], cap=dec['cap'], window=dec['window']))
            m = C.manifest(cond, seed)
            for cid, client in enumerate(m['clients']):
                assert int(client['cid']) == cid
                stream.append(dict(condition=cond, seed=seed, client=cid, stream_rows=int(client['stream_rows']),
                                   historical_fit=int(client['historical_fit']), historical_cal=int(client['historical_cal']),
                                   historical_val=int(client['historical_val']),
                                   **{f'stream_{c}': int(n) for c, n in enumerate(client['stream_counts'])}))
            for cls, windows in m['arrival_presentation'].items():
                assert len(windows) == dec['F'] - dec['T0'], (cond, seed, cls, len(windows))
                for w, per_client in enumerate(windows):
                    assert len(per_client) == dec['clients']
                    for cid, n in enumerate(per_client):
                        if n:
                            presented.append(dict(condition=cond, seed=seed, client=cid, cls=int(cls),
                                                  window=w + 1, round=dec['T0'] + w + 1, n=int(n)))
    write('declarations.csv', decl_rows)
    write('presented.csv', presented)
    write('stream_counts.csv', stream)

    rounds, confusion, confirmations, labels, crounds, monitor, recon = [], [], [], [], [], [], []
    for run in runs:
        d = C.absolute(run['path'])
        dec = C.declaration(run['condition'], run['seed'])
        K, E = dec['clients'], dec['E']
        if run['role'] in ('arrival', 'control'):
            L = C.ledgers.ledgers(d)
            recs = C.ledgers.client_records(d)
            rows, problems = C.ledgers.reconcile(d, L, recs)
            if problems:
                sys.exit(f"{run['run']}: {len(problems)} reconciliation problems, first {problems[:3]}")
            assert len(rows) == K, (run['run'], len(rows))
            assert all(r['run_cap'] == dec['cap'] for r in rows)
            recon += [dict(run=run['run'], **r) for r in rows]
            for cid, led in L.items():
                key = Counter(zip(led['round'].tolist(), led['label'].tolist(), led['purpose'].tolist(),
                                  led['use'].tolist(), led['role'].tolist()))
                for (r, cls, purpose, use, role), n in sorted(key.items()):
                    labels.append(dict(run=run['run'], client=cid, round=r, cls=cls, purpose=purpose, use=use,
                                       role=role, n=n))
            for (r, cid), rec in sorted(recs.items()):
                row = dict(run=run['run'], client=cid, round=r)
                for k in CLIENT_FIELDS:
                    if k in rec:
                        row[k] = rec[k]
                for k, v in rec.items():
                    if k.startswith(CLIENT_PREFIXES) and isinstance(v, (int, float)):
                        row[k] = v
                crounds.append(row)
        per_round, confirmed = C.read_rounds(d, run['role'], K, E)
        for c, r in confirmed:
            confirmations.append(dict(run=run['run'], cls=c, name=C.NAMES[c], round=r))
        for x in per_round:
            r, cm = x['round'], x['cm']
            for c in range(8):
                rounds.append(dict(run=run['run'], round=r, cls=c, name=C.NAMES[c], has_output=c in x['heads'],
                                   head_width=len(x['heads']), test_rows=int(cm[c].sum()), hits=int(cm[c, c]),
                                   predicted=int(cm[:, c].sum()), recall=float(x['recall'][c]),
                                   precision=float(x['precision'][c]),
                                   to_benign=float(cm[c, 0] / cm[c].sum()) if c else float('nan'),
                                   benign_false_attacks_per_100000=x['bfa'],
                                   acquired=int(x['acquired'][c]) if x['acquired'] is not None else '',
                                   fitted=int(x['fitted'][c])))
                confusion.append(dict(run=run['run'], round=r, true=c, **{f'pred_{j}': int(cm[c, j]) for j in range(8)}))
            if run['role'] in ('arrival', 'control'):
                row = dict(run=run['run'], round=r)
                for k, v in x['annotation'].items():
                    if isinstance(v, (int, float, bool)) and (not isinstance(v, float) or math.isfinite(v)):
                        row[k] = v
                    elif isinstance(v, str):
                        row[k] = v
                monitor.append(row)
        print(f"{run['run']}: {len(per_round)} rounds, {len(confirmed)} confirmations")

    def header(rows):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        return keys

    write('rounds.csv', rounds)
    write('confusion.csv', confusion)
    write('confirmations.csv', confirmations, ['run', 'cls', 'name', 'round'])
    write('client_labels.csv', labels)
    write('client_rounds.csv', crounds, header(crounds))
    write('monitor.csv', monitor, header(monitor))
    write('reconciliation.csv', recon)
    write('reason_codes.csv', [dict(code=regional_evidence.reason_code(r), reason=r) for r in regional_evidence.REASONS])


if __name__ == '__main__':
    main()
