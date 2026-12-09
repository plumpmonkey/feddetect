"""The measures of the 34-class condition (fine34-five-families), read from its runs in the
results archive: the calibration record, the known-only controls (seeds 100 to 102), and at
seeds 110 to 112 the FedDetect arrival run, the chronological full-label reference and the
full-access reference. The eight-class base condition's runs at the same seeds are read for a
family-level comparison. Writes derived/finer_labels/data/fine34.json, the source of every
number in the tables and the figure.

    python -m analysis.finer_labels.measures
"""
import glob
import json
import re
from pathlib import Path

import regional_evidence
from analysis import results
from includes import mapping as M

NAME = {v: k for k, v in M.class_mapping_34.items()}
FAMILY = M.class_mapping_8
FAM = {0: 'Benign', 1: 'DDoS', 2: 'Mirai', 3: 'Reconnaissance', 4: 'Spoofing', 5: 'Web', 6: 'BruteForce', 7: 'DoS'}
COND = 'fine34-five-families'
RECORD = 'cal-v3-fine34-five-families-6078'
LAG, F, E = 3, 29, 57
DESIGN = json.loads((results.REPO / 'conditions' / f'{COND}.json').read_text())
INITIAL = DESIGN['initial_classes']
ARRIVING = [x['class'] for x in DESIGN['arrivals']]
ONSET = {x['class']: x['onset'] + LAG for x in DESIGN['arrivals']}
APPROACHES = ('arrival', 'chronological', 'supervised')
LABEL = {'arrival': 'FedDetect', 'chronological': 'Chronological reference', 'supervised': 'Full-access reference'}
ARRIVAL_SEEDS = [110, 111, 112]
CONTROL_SEEDS = [100, 101, 102]
BASE_COND = 'stratified10-five-abundant-first'
POLICY = {'arrival': 'session', 'control': 'session', 'chronological': '', 'supervised': ''}


def data_dir():
    return results.output_dir('derived', 'finer_labels', 'data')


def find_run(cond, role, seed):
    """The archive directory of a condition's run of a role at a seed, or None."""
    rows = results.select(condition=cond, role=role, seed=seed, policy=POLICY[role])
    assert len(rows) <= 1, (cond, role, seed)
    return results.run_dir(rows[0]['run_id']) if rows else None


def run_dir(role, seed):
    return find_run(COND, role, seed)


def aggregates(d):
    return {json.load(open(p))['round']: json.load(open(p)) for p in glob.glob(str(d / 'r*-aggregate.json'))}


def row_of(agg, c):
    rows, cols, cm = agg['confusion_rows'], agg['confusion_columns'], agg['confusion']
    k = f'class{c}'
    if k not in rows:
        return None
    i = rows.index(k)
    return {int(col.replace('class', '')): cm[i][j] for j, col in enumerate(cols)}


def recall(agg, c):
    r = row_of(agg, c)
    if not r or not sum(r.values()):
        return None
    return r.get(c, 0) / sum(r.values())


def family_recall(agg, fam):
    """Derived: the share of a family's test rows predicted as any type of that family."""
    tot = hit = 0
    for c in ARRIVING + INITIAL:
        if FAMILY[c] != fam:
            continue
        r = row_of(agg, c)
        if not r:
            continue
        tot += sum(r.values()); hit += sum(n for p, n in r.items() if FAMILY[p] == fam)
    return hit / tot if tot else None


def destinations(agg, c):
    """Where a type's common-test rows are predicted: the type itself, another type of its
    family, Benign, an initial attack class, or an arriving class of another family."""
    r = row_of(agg, c)
    if not r or not sum(r.values()):
        return None
    tot = sum(r.values()); out = {'correct': 0, 'same family': 0, 'Benign': 0, 'initial attack': 0, 'other family': 0}
    for p, n in r.items():
        k = ('correct' if p == c else 'same family' if FAMILY[p] == FAMILY[c] else 'Benign' if p == 0
             else 'initial attack' if p in INITIAL else 'other family')
        out[k] += n / tot
    return out


def fpr_pct(agg):
    r = row_of(agg, 0); tot = sum(r.values())
    return 100 * (tot - r.get(0, 0)) / tot


def accuracy_pct(agg):
    cm = agg['confusion']; rows, cols = agg['confusion_rows'], agg['confusion_columns']
    tot = sum(sum(x) for x in cm)
    hit = sum(cm[i][cols.index(r)] for i, r in enumerate(rows) if r in cols)
    return 100 * hit / tot


def report(d):
    p = d / 'observation_report.json'
    return json.load(open(p)) if p.is_file() else None


def rate_testable(d, classes, onset=None):
    """Of the K(30 - a) client-windows from the class's arrival round a to round 29, those in
    which a reference for the class scored the window (`ref_c<k>` = 1) and the class's region
    was supported for the rate statistic (`win_rsr_<k>` decodes to OK under
    regional_evidence.REASONS). Returns {class: (count, possible)}."""
    reasons, ok = tuple(regional_evidence.REASONS), regional_evidence.OK
    clients = sorted({int(re.search(r'-c(\d+)\.json$', p).group(1)) for p in glob.glob(str(d / f'r{F:02d}-c*.json'))})
    out = {}
    for k in classes:
        a = (onset or ONSET)[k]; n = 0
        for r in range(a, F + 1):
            for c in clients:
                m = json.load(open(d / f'r{r:02d}-c{c}.json'))
                if m.get(f'ref_c{k}') == 1 and f'win_rsr_{k}' in m and reasons[int(m[f'win_rsr_{k}'])] == ok:
                    n += 1
        out[k] = (n, len(clients) * (F + 1 - a))
    return out


def family_tally(aggs, fam):
    """The server's confirmation tally summed over a family's arriving types: each type's tally is
    its labels over the two-round window, so the sum is the family's labels over the same window.
    Returns the largest and its round."""
    best, at = 0, None
    for rd in sorted(aggs):
        t = (aggs[rd].get('annotation') or {})
        v = sum(int(t.get(f'ann_tally_{c}', 0) or 0) for c in ARRIVING if FAMILY[c] == fam)
        if v > best:
            best, at = v, rd
    return best, at


def base_comparison(seeds):
    """The eight-class base condition at the same arrival seeds, family by family (descriptive: the
    two conditions draw different observations)."""
    out = {}
    for s in seeds:
        for role in APPROACHES:
            d = find_run(BASE_COND, role, s)
            if d is None:
                continue
            aggs = aggregates(d); last = aggs[max(aggs)]
            e = {'fpr_pct_57': fpr_pct(last), 'accuracy_pct_57': accuracy_pct(last), 'families': {}}
            rep = report(d) if role == 'arrival' else None
            for f in sorted({FAMILY[c] for c in ARRIVING}):
                onset = min(ONSET[c] for c in ARRIVING if FAMILY[c] == f)
                x = {'recall_57': recall(last, f), 'recall_a5': recall(aggs[min(onset + 5, max(aggs))], f)}
                if rep:
                    cl = rep['classes'].get(str(f), {})
                    x.update({k: cl.get(k) for k in ('confirmed_round', 'labels', 'largest_tally', 'largest_tally_round', 'first_eligible_round')})
                e['families'][FAM[f]] = x
            if rep:
                e['first_alarm_round'] = rep['monitoring'].get('first_alarm_round')
            out.setdefault(s, {})[role] = e
    return out


def stream_scores(record=None):
    record = results.record(RECORD) if record is None else record
    if not record.is_file():
        return None, None
    text = record.read_text()
    tau = re.findall(r'alarm_tau\s*[=:]?\s*(-?[0-9.]+)', text)
    scores = re.findall(r'stream_scores\s*[=:]\s*([-0-9.,eE]+)', text)
    return (float(tau[-1]) if tau else None), (scores[-1].strip() if scores else None)


def measures():
    """Every measure of the condition, as the dictionary written to fine34.json."""
    arrival_seeds, control_seeds = ARRIVAL_SEEDS, CONTROL_SEEDS
    D = {'condition': COND, 'initial': INITIAL, 'arriving': ARRIVING, 'onset': ONSET,
         'names': {c: NAME[c] for c in INITIAL + ARRIVING}, 'family': {c: FAM[FAMILY[c]] for c in INITIAL + ARRIVING},
         'controls': {}, 'arrivals': {}, 'references': {}}
    tau, scores = stream_scores(); D['calibration'] = {'alarm_tau': tau, 'stream_scores': scores}
    for s in control_seeds:
        d = run_dir('control', s)
        if d is None:
            continue
        rep = report(d); m = rep['monitoring']
        D['controls'][s] = {'first_alarm_round': m.get('first_alarm_round'), 'alarm_rounds': m.get('alarm_rounds'),
                            'false_investigation': m.get('false_investigation'),
                            'labels_after_first_false_alarm': m.get('labels_after_first_false_alarm'),
                            'labels': rep['annotation'].get('total')}
    for s in arrival_seeds:
        for role in APPROACHES:
            d = run_dir(role, s)
            if d is None:
                continue
            aggs = aggregates(d); last = aggs[max(aggs)]
            entry = {'rounds': max(aggs), 'fpr_pct_57': fpr_pct(last), 'accuracy_pct_57': accuracy_pct(last),
                     'recall_57': {c: recall(last, c) for c in INITIAL + ARRIVING},
                     'recall_a5': {c: recall(aggs[min(ONSET[c] + 5, max(aggs))], c) for c in ARRIVING},
                     'destinations_57': {c: destinations(last, c) for c in ARRIVING},
                     'recall_29': {c: recall(aggs[min(F, max(aggs))], c) for c in ARRIVING},
                     'family_recall_57': {FAM[f]: family_recall(last, f) for f in sorted({FAMILY[c] for c in ARRIVING})},
                     'family_recall_a5': {FAM[f]: family_recall(aggs[min(min(ONSET[c] for c in ARRIVING if FAMILY[c] == f) + 5, max(aggs))], f)
                                          for f in sorted({FAMILY[c] for c in ARRIVING})}}
            if role == 'arrival':
                rep = report(d); cl = rep['classes']; m = rep['monitoring']
                entry['first_alarm_round'] = m.get('first_alarm_round')
                entry['labels'] = rep['annotation'].get('total'); entry['labels_by_purpose'] = rep['annotation'].get('by_purpose')
                entry['types'] = {c: {k: cl[str(c)].get(k) for k in ('onset_round', 'confirmed_round', 'labels', 'largest_tally', 'largest_tally_round',
                                                                     'first_eligible_round', 'first_label_round', 'final_recall')}
                                  for c in ARRIVING if str(c) in cl}
                rt = rate_testable(d, ARRIVING)
                for c in entry['types']:
                    ref = cl[str(c)].get('reference_at_end') or {}
                    rac = cl[str(c)].get('region_after_confirmation') or {}
                    holders = set(ref.get('clients_holding') or []); supported = set(rac.get('supported_at_end_at') or [])
                    entry['types'][c]['reference_holders_57'] = len(holders)
                    entry['types'][c]['region_supported_57'] = len(supported)
                    entry['types'][c]['holders_with_support_57'] = len(holders & supported)
                    entry['types'][c]['rate_testable_client_windows'] = rt.get(c)
                    entry['types'][c]['rounds_from_eligible_to_confirmed'] = cl[str(c)].get('rounds_from_eligible_to_confirmed')
                entry['retention'] = {c: rep['retention'].get(str(c)) for c in INITIAL}
                entry['confirmed'] = sorted(c for c in ARRIVING if entry['types'].get(c, {}).get('confirmed_round') is not None)
                entry['family_tally'] = {FAM[f]: family_tally(aggs, f) for f in sorted({FAMILY[c] for c in ARRIVING})}
            D['arrivals' if role == 'arrival' else 'references'].setdefault(s, {})[role] = entry
    D['base'] = base_comparison(arrival_seeds)
    return D


def main():
    D = measures()
    (data_dir() / 'fine34.json').write_text(json.dumps(D, indent=1, default=str))
    return D


if __name__ == '__main__':
    main()
