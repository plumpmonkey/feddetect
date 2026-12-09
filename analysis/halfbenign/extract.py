"""Extract the HalfBenign study's runs into tidy tables. Reads only the runs' own files, the
corpus manifests and the two pooled calibration records; computes no comparison. Writes,
under derived/halfbenign/data/:

  runs.csv            the study's runs: set, condition, seed, arm, run kind, stream, final round
  declarations.csv    per condition, seed and stream: T0, F, E, allowances, window, benign-only clients
  arrivals.csv        per condition, seed and arriving class: a and the declared count per window
  presented.csv       per condition, seed, client and arriving class: observations presented by
                      window, from the manifest's arrival_presentation (window m at round T0 + m)
  stream_counts.csv   per condition, seed and client: group, historical role sizes, holdings and the
                      stream's observations by class
  rounds.csv          per run, round and class: output, test rows, hits, predictions, recall,
                      precision (empty when nothing was predicted as the class), share predicted
                      Benign, Benign false attacks per 100,000, acquired labels to date (federation,
                      reconciled; supplied labels for the chronological reference), rows fitted
  confusion.csv       per run, round and true class: the confusion row, predicted class 0 to 7
  confirmations.csv   per run and class: confirmation round (complete.json and the last aggregate),
                      first round the class is in the aggregate mapping, first eligible round and
                      the two-round tally then; for the chronological reference its expansions
  client_labels.csv   per limited-label run, client, reveal round, class, purpose, use, role and
                      trigger: distinct acquired observations
  monitor.csv         per run and round: every scalar `ann_` field of the aggregate's annotation record
  adoption.csv        per limited-label run, client and class: informed round, reference service
                      spells, first adoption, rollbacks, fresh windows scored with the reference
  reconciliation.csv  per limited-label or producer run and client: the ledger reconciliation
  producers.csv       per calibration producer: its stream score, recomputed from its round scores,
                      and the pooled record's threshold

    python -m analysis.halfbenign.extract
"""
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from analysis import results
from analysis.halfbenign import common as C


def write(name, rows, header=None):
    if not rows:
        print(f'{name}: 0 rows')
        return
    if header is None:
        header = []
        for r in rows:
            for k in r:
                if k not in header:
                    header.append(k)
    with open(C.data_dir() / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction='raise')
        w.writeheader()
        for row in rows:
            w.writerow({k: ('' if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()})
    print(f'{name}: {len(rows)} rows')


def spells(series, E):
    out, start = [], None
    for r in range(1, E + 1):
        on = series.get(r, 0) == 1
        if on and start is None:
            start = r
        if not on and start is not None:
            out.append((start, r - 1)); start = None
    if start is not None:
        out.append((start, None))
    return out


def main():
    inv = C.inventory()
    runs = []
    for r in inv:
        comp = json.loads((Path(r['path']) / 'complete.json').read_text())
        runs.append(dict(job=r['job'], run_id=r['run_id'], set=r['set'], condition=r['condition'], short=r['short'],
                         seed=r['seed'], arm=r['arm'], kind=r['kind'], stream_kind=r['stream_kind'],
                         accepted=r['accepted'], local_eval=bool(r['local_eval']), final_round=comp.get('rounds', '')))
    write('runs.csv', runs)

    # declarations, from every corpus a run used
    decl_rows, arr_rows, presented, stream = [], [], [], []
    for cond, seed, kind in sorted({(r['condition'], r['seed'], r['stream_kind']) for r in inv}):
        dec = C.declaration(cond, seed)
        assert dec['stream_kind'] == kind, (cond, seed, dec['stream_kind'], kind)
        if cond == C.HB:
            assert dec['benign_only'] == C.EVEN, (cond, seed, dec['benign_only'])
        else:
            assert dec['benign_only'] == (), (cond, seed, dec['benign_only'])
        decl_rows.append(dict(condition=cond, seed=seed, stream_kind=kind, clients=dec['clients'], T0=dec['T0'],
                              F=dec['F'], E=dec['E'], cap=dec['cap'], ceiling=dec['ceiling'], budget=dec['budget'],
                              window=dec['window'], benign_only=' '.join(map(str, dec['benign_only']))))
        for cls, a in dec['arrival'].items():
            arr_rows.append(dict(condition=cond, seed=seed, stream_kind=kind, cls=cls, name=C.NAMES[cls], a=a,
                                 declared_per_window=dec['declared_per_window'][cls], F=dec['F'], E=dec['E']))
        m = C.manifest(cond, seed)
        for cid, client in enumerate(m['clients']):
            assert int(client['cid']) == cid
            stream.append(dict(condition=cond, seed=seed, stream_kind=kind, client=cid, group=C.group_of(cond, cid),
                               stream_rows=int(client['stream_rows']), historical_fit=int(client['historical_fit']),
                               historical_cal=int(client['historical_cal']), historical_val=int(client['historical_val']),
                               **{f'stream_{c}': int(n) for c, n in enumerate(client['stream_counts'])},
                               **{f'holding_{c}': int(n) for c, n in enumerate(client['partition_counts'])}))
        for cls, windows in (m.get('arrival_presentation') or {}).items():
            assert len(windows) == dec['F'] - dec['T0'], (cond, seed, cls, len(windows))
            for w, per_client in enumerate(windows):
                assert len(per_client) == dec['clients']
                for cid, n in enumerate(per_client):
                    if n:
                        presented.append(dict(condition=cond, seed=seed, stream_kind=kind, client=cid,
                                              group=C.group_of(cond, cid), cls=int(cls), window=w + 1,
                                              round=dec['T0'] + w + 1, n=int(n)))
    write('declarations.csv', decl_rows)
    write('arrivals.csv', arr_rows)
    write('presented.csv', presented)
    write('stream_counts.csv', stream)

    rounds, confusion, confirmations, labels, monitor, recon = [], [], [], [], [], []
    adoption, producers = [], []
    record_tau = {}
    for cond in C.CONDITIONS:
        line = results.record(f'pooled-{cond}').read_text()
        record_tau[cond] = dict(tau=float(re.search(r'alarm_tau=(\S+)', line).group(1)),
                                seeds=[int(s) for s in re.search(r'seeds=(\S+)', line).group(1).split(',')],
                                scores=[float(s) for s in re.search(r'stream_scores=(\S+)', line).group(1).split(',')])
    for run in inv:
        d = Path(run['path'])
        job, kind, cond = run['job'], run['kind'], run['condition']
        dec = C.declaration(cond, run['seed'])
        started = json.loads((d / 'started.json').read_text())
        manifest_sha = started.get('provenance', {}).get('manifest_sha256') or started.get('data_manifest_sha256')
        assert manifest_sha == C.sha(C.manifest_path(cond, run['seed'])), job
        complete = json.loads((d / 'complete.json').read_text())
        K, E = dec['clients'], int(complete['rounds'])
        limited = kind in ('arrival', 'control')
        if kind != 'chronological':
            L = C.ledgers.ledgers(d)
            recs = C.ledgers.client_records(d)
            rows, problems = C.ledgers.reconcile(d, L, recs)
            if problems:
                sys.exit(f'{job}: {len(problems)} reconciliation problems, first {problems[:3]}')
            assert len(rows) == K, (job, len(rows))
            assert all(x['run_cap'] == dec['cap'] for x in rows), job
            recon += [dict(job=job, **x) for x in rows]
            for cid, led in L.items():
                key = Counter(zip(led['round'].tolist(), led['label'].tolist(), led['purpose'].tolist(),
                                  led['use'].tolist(), led['role'].tolist(), led['trigger'].tolist()))
                for (r, cls, purpose, use, role, trigger), n in sorted(key.items()):
                    labels.append(dict(job=job, client=cid, group=C.group_of(cond, cid), round=r, cls=cls,
                                       purpose=purpose, use=use, role=role, trigger=trigger, n=n))
        per_round, confirmed, _ = C.read_rounds(d, kind, K, E)
        # confirmations, eligibility and expansions
        first_in_map = {}
        for x in per_round:
            for c in x['heads']:
                first_in_map.setdefault(c, x['round'])
        if kind == 'chronological':
            for e in complete.get('expansions') or []:
                c = int(e['class'])
                confirmations.append(dict(job=job, kind='expansion', cls=c, name=C.NAMES[c], round=int(e['round']),
                                          round_last_aggregate='', first_in_mapping=first_in_map.get(c, ''),
                                          first_eligible='', tally_at_eligible=''))
        else:
            comp = {int(x['class']): int(x['round']) for x in complete.get('confirmations') or []}
            assert comp == dict(confirmed), (job, comp, confirmed)
            eligible = {}
            for x in per_round:
                ann = x['annotation']
                for c in filter(None, str(ann.get('ann_eligible', '')).split(',')):
                    if int(c) not in eligible:
                        eligible[int(c)] = (x['round'], ann.get(f'ann_tally_{int(c)}', ''))
            for c, r in sorted(comp.items(), key=lambda t: t[1]):
                confirmations.append(dict(job=job, kind='confirmation', cls=c, name=C.NAMES[c], round=r,
                                          round_last_aggregate=dict(confirmed)[c],
                                          first_in_mapping=first_in_map.get(c, ''),
                                          first_eligible=eligible.get(c, ('', ''))[0],
                                          tally_at_eligible=eligible.get(c, ('', ''))[1]))
        for x in per_round:
            r, cm = x['round'], x['cm']
            for c in range(8):
                rounds.append(dict(job=job, round=r, cls=c, name=C.NAMES[c], has_output=c in x['heads'],
                                   head_width=len(x['heads']), test_rows=int(cm[c].sum()), hits=int(cm[c, c]),
                                   predicted=int(cm[:, c].sum()), recall=float(x['recall'][c]),
                                   precision=float(x['precision'][c]),
                                   to_benign=float(cm[c, 0] / cm[c].sum()) if c else float('nan'),
                                   benign_false_attacks_per_100000=x['bfa'], acquired=int(x['acquired'][c]),
                                   fitted=int(x['fitted'][c])))
                confusion.append(dict(job=job, round=r, true=c, **{f'pred_{j}': int(cm[c, j]) for j in range(8)}))
            row = dict(job=job, round=r)
            for k, v in x['annotation'].items():
                if isinstance(v, bool) or (isinstance(v, (int, float)) and math.isfinite(v)) or isinstance(v, str):
                    row[k] = v
                elif isinstance(v, float):
                    row[k] = 'inf' if v > 0 else '-inf'
            monitor.append(row)
        # producers: the stream score is the smallest finite round score over the monitored rounds
        if kind == 'calibration':
            scored = [(float(x['annotation']['ann_score_min']), x['round']) for x in per_round
                      if math.isfinite(float(x['annotation'].get('ann_score_min', math.inf)))]
            s, r = min(scored)
            ann = per_round[r - 1]['annotation']
            region = min((k for k in ann if re.fullmatch(r'ann_score_\d+', k)), key=lambda k: float(ann[k]))
            rec = record_tau[cond]
            idx = rec['seeds'].index(run['seed']) if run['set'] == 'calibration' else None
            producers.append(dict(job=job, set=run['set'], condition=cond, seed=run['seed'], stream_score=s,
                                  round=r, region=int(region.split('_')[-1]), monitored_rounds=len(scored),
                                  first_scored=min(t for _, t in scored), last_scored=max(t for _, t in scored),
                                  record_score=rec['scores'][idx] if idx is not None else '',
                                  record_tau=rec['tau'] if run['set'] == 'calibration' else ''))
        # detector references, limited-label runs
        if limited:
            recs = C.ledgers.client_records(d)
            window_rounds = sorted({r for (r, c), m in recs.items() if int(m.get('win_n_total', 0)) > 0})
            assert window_rounds == list(range(dec['T0'] + 1, dec['F'] + 1)), (job, window_rounds[:2], window_rounds[-2:])
            for cid in range(K):
                state = json.loads((d / 'annotation' / f'client_{cid}_state.json').read_text())
                for k in sorted(set(dec['arrival']) | set(C.INITIAL)):
                    informed = next((r for r in range(1, E + 1) if f'state_c{k}' in recs[(r, cid)]), None)
                    post = {r: recs[(r, cid)].get(f'post_ref_c{k}', 0) for r in range(1, E + 1)}
                    sp = spells(post, E)
                    rollbacks = [r for r in range(1, E + 1) if recs[(r, cid)].get(f'rollback_c{k}')]
                    scored = [r for r in window_rounds if recs[(r, cid)].get(f'ref_c{k}') == 1]
                    rec_k = (state.get('classes') or {}).get(str(k)) or {}
                    adoption.append(dict(job=job, client=cid, group=C.group_of(cond, cid), cls=k, name=C.NAMES[k],
                                         informed=informed or '', first_adoption=sp[0][0] if sp else '',
                                         spells=' '.join(f'{s}-{e if e is not None else "E"}' for s, e in sp),
                                         rollbacks=' '.join(map(str, rollbacks)), windows_scored=len(scored),
                                         final_state=rec_k.get('state', ''), record_adopted=rec_k.get('adopted_round') or '',
                                         record_reason=rec_k.get('reason', '')))
        print(f"{job}: {len(per_round)} rounds, {len(confirmed)} confirmations", flush=True)

    write('rounds.csv', rounds)
    write('confusion.csv', confusion)
    write('confirmations.csv', confirmations)
    write('client_labels.csv', labels)
    write('monitor.csv', monitor)
    write('adoption.csv', adoption)
    write('reconciliation.csv', recon)
    write('producers.csv', producers)


if __name__ == '__main__':
    main()
