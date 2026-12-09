"""The tables of the 34-class condition, from the measures in fine34.json.

fine34.md holds every table for reading, and fine34_types.tex the per-type appendix tabular: one
row per arriving type, grouped by family, with its count per client window, its confirmation
round by seed, its largest two-round label tally (range over seeds) and its round-57 recall
under the three approaches. The tabular is written under derived/finer_labels/tables/ and, as
fine34_types_body.tex, under paper/tables/.
"""
from analysis import results
from analysis.finer_labels.measures import APPROACHES, DESIGN, LABEL


def pct(v, nd=1):
    return '--' if v is None else f'{100 * v:.{nd}f}'


def rng(vals, nd=1, k=100):
    v = [x for x in vals if x is not None]
    if not v:
        return '--'
    lo, hi = f'{min(v) * k:.{nd}f}', f'{max(v) * k:.{nd}f}'
    return lo if lo == hi else f'{lo} to {hi}'


def entry(D, s, role):
    return (D['arrivals'] if role == 'arrival' else D['references']).get(s, {}).get(role)


def tables(D, seeds):
    out = results.output_dir('derived', 'finer_labels')
    L = ['# The 34-class condition: tables from data/fine34.json', '']
    L += ['## Calibration and controls', '', f"Threshold (log10) {D['calibration']['alarm_tau']}; producers' stream scores {D['calibration']['stream_scores']}", '',
          '| control seed | first alarm | alarmed rounds | false investigation | labels |', '|---|---|---|---|---|']
    for s, c in sorted(D['controls'].items()):
        L.append(f"| {s} | {c['first_alarm_round']} | {len(c['alarm_rounds'] or [])} | {c['false_investigation']} | {c['labels']} |")
    L += ['', '## Discovery by type (FedDetect)', '', '| type | family | onset | ' + ' | '.join(f'confirmed, seed {s}' for s in seeds) +
          ' | ' + ' | '.join(f'labels / largest two-round tally, seed {s}' for s in seeds) + ' |', '|' + '---|' * (3 + 2 * len(seeds))]
    for c in D['arriving']:
        conf = [str((entry(D, s, 'arrival') or {}).get('types', {}).get(c, {}).get('confirmed_round') or 'no') for s in seeds]
        sup = [f"{(entry(D, s, 'arrival') or {}).get('types', {}).get(c, {}).get('labels')} / {(entry(D, s, 'arrival') or {}).get('types', {}).get(c, {}).get('largest_tally')}" for s in seeds]
        L.append(f"| {D['names'][c]} | {D['family'][c]} | {D['onset'][c]} | " + ' | '.join(conf) + ' | ' + ' | '.join(sup) + ' |')
    L += ['', '| seed | first alarm | types confirmed of 17 | labels |', '|---|---|---|---|']
    for s in seeds:
        e = entry(D, s, 'arrival') or {}
        L.append(f"| {s} | {e.get('first_alarm_round')} | {len(e.get('confirmed', []))} | {e.get('labels')} |")
    L += ['', '## Recognition at round 57 (range over seeds, per cent)', '', '| type | family | FedDetect at onset + 5 | FedDetect at 57 | chronological at 57 | full access at 57 |', '|---|---|---|---|---|---|']
    for c in D['arriving']:
        cells = [rng([(entry(D, s, 'arrival') or {}).get('recall_a5', {}).get(c) for s in seeds])]
        cells += [rng([(entry(D, s, r) or {}).get('recall_57', {}).get(c) for s in seeds]) for r in APPROACHES]
        L.append(f"| {D['names'][c]} | {D['family'][c]} | " + ' | '.join(cells) + ' |')
    L += ['', '## Family-level recognition (derived: rows predicted as any type of the family; range over seeds, per cent)', '',
          '| family | FedDetect at onset + 5 | FedDetect at 57 | chronological at 57 | full access at 57 |', '|---|---|---|---|---|']
    fams = list(dict.fromkeys(D['family'][c] for c in D['arriving']))
    for f in fams:
        cells = [rng([(entry(D, s, 'arrival') or {}).get('family_recall_a5', {}).get(f) for s in seeds])]
        cells += [rng([(entry(D, s, r) or {}).get('family_recall_57', {}).get(f) for s in seeds]) for r in APPROACHES]
        L.append(f'| {f} | ' + ' | '.join(cells) + ' |')
    L += ['', '## Family labels against the confirmation rule (FedDetect: largest two-round tally summed over the family\'s types, round; largest single type)', '',
          '| family | ' + ' | '.join(f'seed {s}' for s in seeds) + ' |', '|' + '---|' * (1 + len(seeds))]
    for f in fams:
        cells = []
        for s in seeds:
            e = entry(D, s, 'arrival') or {}
            ft = (e.get('family_tally') or {}).get(f) or (None, None)
            single = max([(e.get('types', {}).get(c, {}).get('largest_tally') or 0) for c in D['arriving'] if D['family'][c] == f] or [0])
            cells.append(f'{ft[0]} (r{ft[1]}); single {single}')
        L.append(f'| {f} | ' + ' | '.join(cells) + ' |')
    if D.get('base'):
        L += ['', '## Eight-class base condition at the same seeds (descriptive; different observations)', '',
              '| family | base confirmed, by seed | base labels, by seed | base recall a+5 FedDetect | base recall 57 FedDetect | base chron. 57 | base full access 57 | 34-class family-level 57 FedDetect |', '|---|---|---|---|---|---|---|---|']
        B = D['base']
        for f in fams:
            bf = lambda s, r: ((B.get(s, {}).get(r) or {}).get('families') or {}).get(f) or {}
            cells = [', '.join(str(bf(s, 'arrival').get('confirmed_round')) for s in seeds),
                     ', '.join(str(bf(s, 'arrival').get('labels')) for s in seeds),
                     rng([bf(s, 'arrival').get('recall_a5') for s in seeds]), rng([bf(s, 'arrival').get('recall_57') for s in seeds]),
                     rng([bf(s, 'chronological').get('recall_57') for s in seeds]), rng([bf(s, 'supervised').get('recall_57') for s in seeds]),
                     rng([(entry(D, s, 'arrival') or {}).get('family_recall_57', {}).get(f) for s in seeds])]
            L.append(f'| {f} | ' + ' | '.join(cells) + ' |')
        L += ['', '| approach | base FPR at 57, by seed | base accuracy at 57, by seed |', '|---|---|---|']
        for r in APPROACHES:
            L.append(f'| {LABEL[r]} | ' + ', '.join(f"{(B.get(s, {}).get(r) or {}).get('fpr_pct_57', float('nan')):.3g}" for s in seeds) + ' | ' +
                     ', '.join(f"{(B.get(s, {}).get(r) or {}).get('accuracy_pct_57', float('nan')):.2f}" for s in seeds) + ' |')
        L.append(f"\nBase first alarm by seed: {', '.join(str((B.get(s, {}).get('arrival') or {}).get('first_alarm_round')) for s in seeds)}")
    L += ['', '## Destinations of each arriving type at round 57 (FedDetect; correct / same family / Benign / initial attack / other family; per cent, by seed)', '',
          '| type | ' + ' | '.join(f'seed {s}' for s in seeds) + ' |', '|' + '---|' * (1 + len(seeds))]
    for c in D['arriving']:
        cells = []
        for s in seeds:
            x = (entry(D, s, 'arrival') or {}).get('destinations_57', {}).get(c)
            cells.append('--' if not x else ' / '.join(f'{100 * v:.1f}' for v in x.values()))
        L.append(f"| {D['names'][c]} | " + ' | '.join(cells) + ' |')
    for r in ('chronological', 'supervised'):
        L += ['', f'Destinations under the {LABEL[r].lower()}, same order:', '', '| type | ' + ' | '.join(f'seed {s}' for s in seeds) + ' |', '|' + '---|' * (1 + len(seeds))]
        for c in D['arriving']:
            cells = []
            for s in seeds:
                x = (entry(D, s, r) or {}).get('destinations_57', {}).get(c)
                cells.append('--' if not x else ' / '.join(f'{100 * v:.1f}' for v in x.values()))
            L.append(f"| {D['names'][c]} | " + ' | '.join(cells) + ' |')
    L += ['', '## Initial classes (FedDetect retention from the run report; recall at 57 under each approach, range over seeds, per cent)', '',
          '| class | before first confirmation | lowest after | FedDetect at 57 | chronological at 57 | full access at 57 |', '|---|---|---|---|---|---|']
    for c in D['initial']:
        ret = [(entry(D, s, 'arrival') or {}).get('retention', {}).get(c) or {} for s in seeds]
        cells = [rng([r.get('last_before_first_confirmation') for r in ret]), rng([r.get('lowest_after') for r in ret])]
        cells += [rng([(entry(D, s, r) or {}).get('recall_57', {}).get(c) for s in seeds]) for r in APPROACHES]
        L.append(f"| {D['names'][c]} | " + ' | '.join(cells) + ' |')
    L += ['', '## False-positive rate and operational accuracy at round 57 (per cent, by seed)', '', '| approach | ' + ' | '.join(f'FPR seed {s}' for s in seeds) + ' | ' + ' | '.join(f'accuracy seed {s}' for s in seeds) + ' |', '|' + '---|' * (1 + 2 * len(seeds))]
    for r in APPROACHES:
        L.append(f'| {LABEL[r]} | ' + ' | '.join(f"{(entry(D, s, r) or {}).get('fpr_pct_57', float('nan')):.3g}" for s in seeds) + ' | ' +
                 ' | '.join(f"{(entry(D, s, r) or {}).get('accuracy_pct_57', float('nan')):.2f}" for s in seeds) + ' |')
    L += ['', '## Monitoring after learning (FedDetect, confirmed types: at round 57, clients holding a reference / clients whose region is supported for the rate statistic / both; and the rate-testable client-windows, from arrival to round 29)', '',
          '| type | ' + ' | '.join(f'seed {s}' for s in seeds) + ' |', '|' + '---|' * (1 + len(seeds))]
    for c in D['arriving']:
        cells = []
        for s in seeds:
            t = (entry(D, s, 'arrival') or {}).get('types', {}).get(c, {})
            rt = t.get('rate_testable_client_windows')
            cells.append('--' if t.get('confirmed_round') is None else
                         f"{t.get('reference_holders_57')} / {t.get('region_supported_57')} / {t.get('holders_with_support_57')}; rate-testable {rt[0]} of {rt[1]}")
        L.append(f"| {D['names'][c]} | " + ' | '.join(cells) + ' |')
    (out / 'tables').mkdir(parents=True, exist_ok=True)
    (out / 'tables' / 'fine34.md').write_text('\n'.join(L) + '\n')
    # the appendix table: one row per arriving type, grouped by family: its count per client window,
    # confirmation round by seed, largest two-round label tally (range over seeds) and round-57 recall
    per = {x['class']: x['per_client_per_window'] for x in DESIGN['arrivals']}
    n = 6 + len(seeds)
    T = ['\\begin{tabular}{@{}lr' + 'r' * len(seeds) + 'rrrr@{}}', '\\toprule',
         'Type & Per client & \\multicolumn{' + str(len(seeds)) + '}{c}{Confirmed, seed} & Largest & \\multicolumn{3}{c}{Recall at round 57 (\\%)} \\\\',
         '\\cmidrule(lr){3-' + str(2 + len(seeds)) + '}\\cmidrule(l){' + str(4 + len(seeds)) + '-' + str(6 + len(seeds)) + '}',
         ' & and window & ' + ' & '.join(str(s) for s in seeds) + ' & tally & FedDetect & Chron. & Full access \\\\', '\\midrule']
    prev = None
    for c in D['arriving']:
        if D['family'][c] != prev:
            if prev is not None:
                T.append('\\addlinespace')
            T.append('\\multicolumn{' + str(n) + '}{@{}l}{\\textit{' + D['family'][c] + ', arriving in round ' + str(D['onset'][c]) + '}} \\\\')
        prev = D['family'][c]
        conf = [str((entry(D, s, 'arrival') or {}).get('types', {}).get(c, {}).get('confirmed_round') or '--') for s in seeds]
        tal = [(entry(D, s, 'arrival') or {}).get('types', {}).get(c, {}).get('largest_tally') for s in seeds]
        tal = [t for t in tal if t is not None]
        tcell = '--' if not tal else (f'{min(tal)}' if min(tal) == max(tal) else f'{min(tal)}--{max(tal)}')
        rec = [rng([(entry(D, s, r) or {}).get('recall_57', {}).get(c) for s in seeds]).replace(' to ', '--') for r in APPROACHES]
        T.append(' & '.join(['\\quad ' + D['names'][c].replace('_', '\\_'), str(per[c])] + conf + [tcell] + rec) + ' \\\\')
    T += ['\\bottomrule', '\\end{tabular}']
    text = '\n'.join(T) + '\n'
    (out / 'tables' / 'fine34_types.tex').write_text(text)
    (results.output_dir('paper', 'tables') / 'fine34_types_body.tex').write_text(text)

