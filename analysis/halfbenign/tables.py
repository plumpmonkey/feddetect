"""The HalfBenign study's tables, from derived/halfbenign/data/ (extract.py). Each table is in
derived/halfbenign/tables/ as Markdown with its note, as a booktabs LaTeX tabular and as CSV at
full precision. Every table is per condition, arm and seed, with the two conditions paired by
seed: the same seed draws the same observations for both.

  T1_discovery       first alarm, confirmation, delay and labels by confirmation, per arriving class
  T2_recall          common-test recall of each arriving class at a, a + 5, F and E
  T3_benign          Benign test observations predicted as an attack, per 100,000, aggregated model
  T4_controls        known-only controls: alarms, labels, confirmations, Benign errors, with exact
                     binomial intervals over seeds
  T4_calibration     the two pooled records and their nineteen producers, recomputed
  T7_adoption        detector references adopted for each confirmed arriving class

    python -m analysis.halfbenign.tables
"""
import numpy as np
import pandas as pd

from analysis.halfbenign import common as C
from analysis.halfbenign import fmt

DATA = C.data_dir()
HB, ST = C.HB, C.ST
SEEDS = C.ARRIVAL_SEEDS
LIMITED = ('alarm', 'periodic')
ARMS = ('alarm', 'periodic', 'chronological')
CHECKS = []


def load():
    g = {}
    g['runs'] = pd.read_csv(DATA / 'runs.csv', float_precision='round_trip')
    g['rounds'] = pd.read_csv(DATA / 'rounds.csv', float_precision='round_trip')
    g['rounds']['has_output'] = g['rounds'].has_output.astype(str) == 'True'
    g['conf'] = pd.read_csv(DATA / 'confirmations.csv', float_precision='round_trip')
    g['labels'] = pd.read_csv(DATA / 'client_labels.csv', float_precision='round_trip')
    g['monitor'] = pd.read_csv(DATA / 'monitor.csv', low_memory=False, float_precision='round_trip')
    g['arrivals'] = pd.read_csv(DATA / 'arrivals.csv', float_precision='round_trip')
    g['decl'] = pd.read_csv(DATA / 'declarations.csv', float_precision='round_trip')
    g['presented'] = pd.read_csv(DATA / 'presented.csv', float_precision='round_trip')
    g['producers'] = pd.read_csv(DATA / 'producers.csv', float_precision='round_trip')
    g['adoption'] = pd.read_csv(DATA / 'adoption.csv', float_precision='round_trip')
    return g


G = load()
RUNS = G['runs']
HELD = RUNS[(RUNS.set == 'held-out') & RUNS.accepted]
R = G['rounds'].set_index(['job', 'round', 'cls']).sort_index()
MON = G['monitor'].set_index(['job', 'round']).sort_index()
D = G['decl']
assert D.T0.nunique() == 1 and D.F.nunique() == 1 and D.E.nunique() == 1
T0, F, E = int(D.T0.iloc[0]), int(D.F.iloc[0]), int(D.E.iloc[0])
AR = G['arrivals'][G['arrivals'].seed.isin(SEEDS)]
A = {}
for x in AR.itertuples():
    assert A.setdefault(int(x.cls), int(x.a)) == int(x.a), x     # one schedule for both conditions and every seed
assert tuple(sorted(A, key=A.get)) == C.ARRIVING
assert (G['rounds'].groupby('cls').test_rows.nunique() == 1).all()
TEST = {int(c): int(n) for c, n in G['rounds'].groupby('cls').test_rows.first().items()}   # common-test rows by class
TEST_ALL = sum(TEST.values())
_p = G['producers'][G['producers'].set == 'calibration']
TAU = {c: float(_p[_p.condition == c].record_tau.iloc[0]) for c in C.CONDITIONS}
K = int(D.clients.iloc[0])


def job_of(cond, arm, seed, stream='arrival'):
    x = HELD[(HELD.condition == cond) & (HELD.arm == arm) & (HELD.seed == seed) & (HELD.stream_kind == stream)]
    assert len(x) <= 1
    return x.job.iloc[0] if len(x) else None


def val(job, r, c, col):
    return R.loc[(job, r, c), col]


def recall_cell(job, r, c):
    return fmt.NO_OUTPUT if not val(job, r, c, 'has_output') else fmt.pct(val(job, r, c, 'recall'))


def alarm(job, r):
    return str(MON.loc[(job, r), 'ann_alarm']) == 'True'


def job_labels(job):
    return G['labels'][G['labels'].job == job]


def confirmations(job):
    x = G['conf'][(G['conf'].job == job)]
    return {int(r.cls): int(r['round']) for _, r in x.iterrows()}


def times(c):
    a = A[c]
    return [('a', a), ('a + 5', a + 5), ('F', F), ('E', E)]


# ------------------------------------------------------------------ T1
def discovery_cells(job, cond, seed, c):
    a = A[c]
    conf = confirmations(job)
    L = job_labels(job)
    first_alarm = next((r for r in range(a, F + 1) if alarm(job, r)), None)
    P = G['presented']
    pres = P[(P.condition == cond) & (P.seed == seed) & (P.stream_kind == 'arrival') & (P.cls == c)]
    tally = pd.to_numeric(MON.loc[job].get(f'ann_tally_{c}'), errors='coerce') if f'ann_tally_{c}' in MON.columns else None
    max_tally = int(np.nanmax(tally.to_numpy())) if tally is not None and np.isfinite(tally).any() else 0
    row = dict(job=job, first_alarm=first_alarm, max_tally=max_tally)
    if c in conf:
        cr = conf[c]
        x = G['conf'][(G['conf'].job == job) & (G['conf'].cls == c)].iloc[0]
        row.update(c=cr, delay=cr - a, first_output=int(x.first_in_mapping), first_eligible=x.first_eligible,
                   tally_at_eligible=x.tally_at_eligible, own_by_c=int(L[(L['round'] <= cr) & (L.cls == c)].n.sum()),
                   all_by_c=int(L[L['round'] <= cr].n.sum()), presented_by_c=int(pres[pres['round'] <= cr].n.sum()))
    else:
        row.update(c=None, delay=None, own_through_E=int(L[L.cls == c].n.sum()), all_through_E=int(L.n.sum()),
                   presented_through_F=int(pres.n.sum()))
    return row


def t1():
    rows, full, summary, sfull = [], [], [], []
    for arm in LIMITED:
        for c in C.ARRIVING:
            per = {cond: [] for cond in C.CONDITIONS}
            for seed in SEEDS:
                cells, rec = [], dict(arm=arm, cls=c, name=C.NAMES[c], a=A[c], seed=seed)
                for cond in C.CONDITIONS:
                    x = discovery_cells(job_of(cond, arm, seed), cond, seed, c)
                    per[cond].append(x)
                    rec.update({f'{C.SHORT[cond]}_{k}': v for k, v in x.items()})
                    fa = '---' if x['first_alarm'] is None else str(x['first_alarm'])
                    if x['c'] is not None:
                        cells += [fa, f"{x['c']} ({fmt.signed(x['delay'], 0)})", f"{x['own_by_c']:,} / {x['all_by_c']:,}"]
                    else:
                        cells += [fa, 'not by E', f"own {x['own_through_E']:,} through E; tally ≤ {x['max_tally']}"]
                h, s = per[HB][-1]['c'], per[ST][-1]['c']
                diff = fmt.signed(h - s, 0) if h is not None and s is not None else '---'
                rows.append([C.ARM_LABEL[arm] if (c == C.ARRIVING[0] and seed == SEEDS[0]) else '',
                             C.NAMES[c] if seed == SEEDS[0] else '', A[c] if seed == SEEDS[0] else '', seed] + cells + [diff])
                full.append(rec)
            srow, srec = [C.ARM_LABEL[arm] if c == C.ARRIVING[0] else '', C.NAMES[c], A[c]], dict(arm=arm, cls=c)
            for cond in C.CONDITIONS:
                done = [x for x in per[cond] if x['c'] is not None]
                srow += [f'{len(done)} of {len(SEEDS)}', fmt.mean_range([x['delay'] for x in done]),
                         fmt.mean_range([x['own_by_c'] for x in done], nd=0)]
                srec.update({f'{C.SHORT[cond]}_confirmed': len(done)})
            summary.append(srow); sfull.append(srec)
    # the chronological reference: its outputs and the labels it holds when each output is added
    for c in C.ARRIVING:
        srow = ['Chronological' if c == C.ARRIVING[0] else '', C.NAMES[c], A[c]]
        for cond in C.CONDITIONS:
            outs, own = [], []
            for seed in SEEDS:
                j = job_of(cond, 'chronological', seed)
                x = G['conf'][(G['conf'].job == j) & (G['conf'].cls == c)]
                r = int(x['round'].iloc[0]); outs.append(r)
                assert int(x.first_in_mapping.iloc[0]) == r
                own.append(int(val(j, r - 1, c, 'acquired')))
            srow += [f'output from round {outs[0]}' if len(set(outs)) == 1 else f'output from {min(outs)} to {max(outs)}',
                     fmt.signed(outs[0] - A[c], 0) if len(set(outs)) == 1 else '---', fmt.mean_range(own, nd=0)]
        summary.append(srow)
    head = ['arm', 'class', 'a', 'seed']
    for cond in C.CONDITIONS:
        head += [f'{C.LABEL[cond]}: first alarm ≥ a', f'{C.LABEL[cond]}: c (c − a)', f'{C.LABEL[cond]}: own / all labels by c']
    fmt.write('T1_discovery', head + ['c, HalfBenign − Stratified'], rows, csv_rows=full, align='llrr' + 'r' * 7,
              note=('Discovery of each arriving class by the two limited-label arms, the two conditions paired by seed. '
                    'a is the round in which the class is first presented (onset window plus T0 = 3); c is the '
                    'confirmation round in the run\'s round-57 aggregate record and `complete.json`, which agree; the '
                    'class has an output from c + 1. First alarm ≥ a is the first round from a to F = 29 whose monitoring '
                    'score fell below the condition\'s threshold; the periodic arm records this alarm but opens its '
                    'sessions on the schedule without reading it. Labels by c are distinct acquired observations '
                    'revealed in rounds 1 to c, summed over the ten clients after every client-round record was '
                    'reconciled with the client ledgers: those of the class itself, then all labels. For a class not '
                    'confirmed by E = 57 the cell gives the class\'s own labels through E and the largest two-round '
                    'tally of them, against the confirmation requirement of 30 within two rounds. Every confirmation '
                    'occurred in the first round its tally reached 30. The CSV adds the presented observations by c, '
                    'the first eligible round and its tally.'))
    head = ['arm', 'class', 'a']
    for cond in C.CONDITIONS:
        head += [f'{C.LABEL[cond]}: confirmed', f'{C.LABEL[cond]}: c − a, mean (range)',
                 f'{C.LABEL[cond]}: own labels by c, mean (range)']
    fmt.write('T1_summary', head, summary, csv_rows=sfull, align='llr' + 'r' * 6,
              note=('T1_discovery over seeds 310 to 314. The mean and range are over the confirmed seeds. For the '
                    'chronological reference, which receives every presented label one round after presentation, the '
                    'second column gives the round the class gains its output, the third that round minus a, and the '
                    'fourth the labels of the class it holds by the round before, every observation of the class '
                    'presented in rounds a to that round. Its outputs are added at the same round at every seed in both '
                    'conditions.'))


# ------------------------------------------------------------------ T2
def t2():
    rows, full = [], []
    for c in C.ARRIVING:
        for tname, r in times(c):
            for arm in ARMS:
                cells, diffs, both_out = {}, [], 0
                for cond in C.CONDITIONS:
                    cells[cond] = [recall_cell(job_of(cond, arm, s), r, c) for s in SEEDS]
                for s in SEEDS:
                    h, t = job_of(HB, arm, s), job_of(ST, arm, s)
                    # recall is defined, as zero, for a run without an output, so every pair is differenced
                    d = 100 * (val(h, r, c, 'recall') - val(t, r, c, 'recall'))
                    diffs.append(d)
                    both_out += bool(val(h, r, c, 'has_output') and val(t, r, c, 'has_output'))
                    full.append(dict(cls=c, name=C.NAMES[c], time=tname, round=r, arm=arm, seed=s,
                                     halfbenign_output=val(h, r, c, 'has_output'), halfbenign_recall=val(h, r, c, 'recall'),
                                     stratified_output=val(t, r, c, 'has_output'), stratified_recall=val(t, r, c, 'recall'),
                                     difference_pp=d))
                rows.append([C.NAMES[c] if (tname == 'a' and arm == ARMS[0]) else '',
                             f'{tname} ({r})' if arm == ARMS[0] else '', C.ARM_LABEL[arm], fmt.seeds(cells[HB]),
                             fmt.seeds(cells[ST]), fmt.seeds(fmt.signed(d) for d in diffs),
                             fmt.mean_range(diffs, sign=True), f'{both_out} of {len(SEEDS)}'])
    fmt.write('T2_recall', ['class', 'time (round)', 'arm', 'HalfBenign recall %, seeds 310 / 311 / 312 / 313 / 314',
                            'Stratified recall %', 'difference (pp), per seed', 'difference (pp), mean (range)',
                            'pairs with an output in both runs'],
              rows, csv_rows=full, align='lll' + 'r' * 5,
              note=(f'Recall of each arriving class on the common test of {TEST_ALL:,} observations, by the aggregated model '
                    'after the round\'s aggregation: the share of the class\'s test observations predicted as the class. '
                    f'The test holds {TEST[2]:,} Mirai, {TEST[4]:,} Spoofing, {TEST[3]:,} Reconnaissance, {TEST[5]:,} Web '
                    f'and {TEST[6]:,} BruteForce observations. n.o. marks a round in which the run '
                    'had no output for the class, so its recall is zero by construction; at a no arm has one, because '
                    'the earliest output is added at a + 1. The difference is HalfBenign minus stratified at the same '
                    'seed, in percentage points, over all five seeds, with recall taken as zero in a run without an '
                    'output; the last column counts the seeds at which both runs had an output, and the CSV keeps '
                    'each run\'s output indicator.'))


# ------------------------------------------------------------------ T3
def bfa(job, r):
    return float(val(job, r, 0, 'benign_false_attacks_per_100000'))


def t3():
    rounds = [('before the first arrival', A[C.ARRIVING[0]] - 1), ('F', F), ('E', E)]
    rows, full = [], []
    for arm in ARMS:
        for tname, r in rounds:
            cells, diffs = {c: [] for c in C.CONDITIONS}, []
            for s in SEEDS:
                for cond in C.CONDITIONS:
                    cells[cond].append(bfa(job_of(cond, arm, s), r))
                diffs.append(cells[HB][-1] - cells[ST][-1])
                full.append(dict(arm=arm, time=tname, round=r, seed=s, halfbenign=cells[HB][-1],
                                 stratified=cells[ST][-1], difference=diffs[-1]))
            rows.append([C.ARM_LABEL[arm] if tname == rounds[0][0] else '', f'{tname} ({r})',
                         fmt.seeds(f'{v:.0f}' for v in cells[HB]), fmt.seeds(f'{v:.0f}' for v in cells[ST]),
                         fmt.seeds(fmt.signed(v, 0) for v in diffs), fmt.mean_range(diffs, nd=0, sign=True)])
    fmt.write('T3_benign', ['arm', 'time (round)', 'HalfBenign, seeds 310 / 311 / 312 / 313 / 314', 'Stratified',
                            'difference, per seed', 'difference, mean (range)'], rows, csv_rows=full, align='ll' + 'r' * 4,
              note=('Benign test observations the aggregated model predicted as any attack class, per 100,000 of the '
                    f'{TEST[0]:,} Benign observations in the common test, after the round\'s aggregation; the difference is '
                    'HalfBenign minus stratified at the same seed. Round 7 is the last round before Mirai is first '
                    'presented, F = 29 the last fresh window and E = 57 the end. In the limited-label arms the '
                    'HalfBenign model also has outputs for classes that only HalfBenign confirmed; in the chronological '
                    'reference both conditions have every output from the same rounds (T1_summary).'))


# ------------------------------------------------------------------ T4
def lowest_score(job):
    m = MON.loc[job]
    m = m[(m.index >= T0 + 1) & (m.index <= F)]
    s = pd.to_numeric(m.ann_score_min, errors='coerce')
    r = int(s.idxmin())
    cols = [k for k in m.columns if k.startswith('ann_score_') and k[10:].isdigit()]
    row = pd.to_numeric(m.loc[r, cols], errors='coerce')
    return float(s.min()), r, int(row.idxmin()[10:]), float(m.loc[r, 'ann_alarm_tau'])


def t4():
    rows, full, summary = [], [], []
    for cond in C.CONDITIONS:
        for arm in LIMITED:
            alarmed_runs = confirmed_runs = labelled_runs = n = 0
            for s in C.CONTROL_SEEDS:
                j = job_of(cond, arm, s, 'known_only')
                assert j is not None, (cond, arm, s)
                n += 1
                mon = [r for r in range(T0 + 1, F + 1)]
                al = [r for r in mon if alarm(j, r)]
                low, lr, lreg, tau = lowest_score(j)
                L = job_labels(j)
                conf = confirmations(j)
                even = int(L[L.client.isin(C.EVEN)].n.sum())
                inv = int(L[L.purpose == 'investigation'].n.sum())
                cov = pd.to_numeric(MON.loc[j].loc[T0 + 1:F, 'ann_coverage_rate'])
                alarmed_runs += bool(al); confirmed_runs += bool(conf); labelled_runs += bool(len(L))
                rows.append([C.LABEL[cond], C.ARM_LABEL[arm], s, f'{len(al)} of {len(mon)}',
                             f'{low:.3f} (r{lr}, {C.NAMES[lreg]})', f'{low - tau:+.3f}', f'{int(L.n.sum()):,}', f'{even:,}',
                             f'{inv:,}', len(conf), f'{bfa(j, F):.0f} / {bfa(j, E):.0f}', f'{cov.mean():.4f} ({cov.min():.4f})'])
                full.append(dict(condition=cond, arm=arm, seed=s, accepted=True, job=j, alarmed_rounds=' '.join(map(str, al)),
                                 lowest_score=low, lowest_round=lr, lowest_region=lreg, threshold=tau, margin=low - tau,
                                 labels=int(L.n.sum()), labels_clients_0_2_4_6_8=even, investigation_labels=inv,
                                 confirmations=len(conf), benign_errors_F=bfa(j, F), benign_errors_E=bfa(j, E),
                                 rate_coverage_mean=cov.mean(), rate_coverage_min=cov.min(),
                                 **{f'purpose_{p}': int(v) for p, v in L.groupby('purpose').n.sum().items()}))
            for what, k in (('runs with an alarm', alarmed_runs), ('runs with a confirmation', confirmed_runs)):
                lo, hi = C.clopper_pearson(k, n)
                summary.append([C.LABEL[cond], C.ARM_LABEL[arm], what, f'{k} of {n}', f'{lo:.3f} to {hi:.3f}'])
            if arm == 'alarm':
                lo, hi = C.clopper_pearson(labelled_runs, n)
                summary.append([C.LABEL[cond], C.ARM_LABEL[arm], 'runs acquiring any label', f'{labelled_runs} of {n}',
                                f'{lo:.3f} to {hi:.3f}'])
    runs_per_cell = sorted({int(r[3].split(' of ')[1]) for r in summary})
    alarmed_cells = sum(int(r[3].split(' of ')[0]) for r in summary if r[2] == 'runs with an alarm')
    if alarmed_cells == 0:
        interval_text = ('No completed control alarmed, so each interval runs from 0 to '
                         + ' or '.join(f'{C.clopper_pearson(0, k)[1]:.3f} ({k} runs)' for k in runs_per_cell) + '.')
    else:
        interval_text = 'At least one control alarmed, and the table gives each interval.'
    fmt.write('T4_controls', ['condition', 'arm', 'seed', 'alarmed rounds', 'lowest round score (round, region)',
                              'margin to threshold', 'labels', 'labels at clients 0, 2, 4, 6, 8', 'investigation labels',
                              'confirmations', 'Benign errors per 100,000, F / E', 'rate coverage, mean (min)'],
              rows, csv_rows=full, align='llr' + 'r' * 9,
              note=('Known-only controls, seeds 300 to 304: no unfamiliar class is presented, so every alarm, '
                    'investigation and confirmation would be false. Monitored rounds are the 26 rounds with a fresh '
                    'window, rounds 4 to 29. The round score is the smallest regional monitoring score of the round on a '
                    'log10 scale, smaller meaning stronger evidence of change; a round alarms when it is strictly below '
                    f'the condition\'s threshold, {TAU[HB]:.3f} for HalfBenign and {TAU[ST]:.3f} for stratified (T4_calibration). It is '
                    'not a valid combined p-value under the dependencies between clients and windows. The margin is the '
                    'lowest round score minus the threshold, so a positive margin means no alarm. Labels are distinct '
                    'acquired observations over the run; under HalfBenign clients 0, 2, 4, 6 and 8 are the benign-only '
                    'clients. The periodic arm opens sessions on its fixed schedule, so it acquires labels without an '
                    'alarm. Benign errors are those of T3_benign. Rate coverage is the server\'s share of window events '
                    'in regions with usable rate evidence, over rounds 4 to 29.'))
    fmt.write('T4_controls_summary', ['condition', 'arm', 'outcome', 'runs', 'exact 95% interval for the per-run probability'],
              summary, align='lllrr',
              note=('Clopper-Pearson intervals over the completed controls of each condition and arm, treating seeds as '
                    f'independent draws from one dataset. {interval_text} Such an interval is consistent with a five per '
                    'cent false-alarm probability per run and with much larger ones, so the controls do not estimate it. '
                    'The thresholds differ by condition, so the conditions are not pooled.'))
    # calibration
    P = G['producers']
    rows, full = [], []
    for cond in C.CONDITIONS:
        p = P[(P.condition == cond) & (P.set == 'calibration')].sort_values('stream_score')
        assert len(p) == 19 and sorted(p.seed) == list(C.CALIBRATION_SEEDS)
        same = int((p.stream_score == p.record_score).sum())
        tau = float(p.record_tau.iloc[0])
        first, second = p.iloc[0], p.iloc[1]
        rows.append([C.LABEL[cond], len(p), f'{tau:.3f}', f'{first.stream_score:.3f} (seed {int(first.seed)})',
                     f'{second.stream_score:.3f} (seed {int(second.seed)})', f'{p.stream_score.median():.3f}',
                     f'{p.stream_score.max():.3f}', f'{same} of {len(p)}', 'yes' if first.stream_score == tau else 'no'])
        full += [dict(condition=cond, seed=int(x['seed']), stream_score=x['stream_score'], record_score=x['record_score'],
                      round=int(x['round']), region=int(x['region']), threshold=tau) for _, x in p.iterrows()]
    fmt.write('T4_calibration', ['condition', 'producers', 'threshold', 'lowest producer score', 'second lowest', 'median',
                                 'highest', 'recomputed equal to the record', 'threshold is the lowest'],
              rows, csv_rows=full, align='lr' + 'r' * 7,
              note=('Each condition\'s calibration record pools nineteen known-only producers, seeds 260 to 278, at alpha '
                    '0.05; under the strict rank rule floor(alpha (n + 1)) = 1, so the threshold is the lowest of the '
                    'nineteen producer scores. A producer\'s score is the smallest round score '
                    'over its 26 monitored rounds, recomputed here from its aggregate records and compared with the '
                    'scores the record lists. The CSV lists every producer with the round and region of its score.'))


# ------------------------------------------------------------------ T7
def t7():
    ad = G['adoption']
    rows, full = [], []
    for cond in C.CONDITIONS:
        for arm in LIMITED:
            for s in SEEDS:
                j = job_of(cond, arm, s)
                conf = confirmations(j)
                for k in C.ARRIVING:
                    if k not in conf:
                        continue
                    z = ad[(ad.job == j) & (ad.cls == k)]
                    assert len(z) == K
                    fa = pd.to_numeric(z.first_adoption, errors='coerce')
                    grp = {g: z[z.client.isin(ids)] for g, ids in (('even', C.EVEN), ('odd', C.ODD))}
                    def n_before(y):
                        return int((pd.to_numeric(y.first_adoption, errors='coerce') < F).sum())
                    def n_after(y):
                        return int((pd.to_numeric(y.first_adoption, errors='coerce') >= F).sum())
                    never = z[fa.isna() & z.informed.notna()]
                    rb = z[z.rollbacks.astype(str).replace('nan', '') != '']
                    scored = z[pd.to_numeric(z.first_adoption, errors='coerce') < F].windows_scored
                    rows.append([C.LABEL[cond], C.ARM_LABEL[arm], s, C.NAMES[k], conf[k],
                                 f'{n_before(grp["even"])} + {n_before(grp["odd"])}', f'{n_after(grp["even"])} + {n_after(grp["odd"])}',
                                 len(never), (f'{int(fa.min())} to {int(fa.max())}' if fa.notna().any() else '---'), len(rb),
                                 (f'{int(scored.sum())} ({int(scored.min())} to {int(scored.max())})' if len(scored) else '---')])
                    full.append(dict(condition=cond, arm=arm, seed=s, cls=k, c=conf[k], before_F_even=n_before(grp['even']),
                                     before_F_odd=n_before(grp['odd']), after_F=n_after(z), never=len(never),
                                     first=fa.min(), last=fa.max(), rollbacks=len(rb), windows_scored=int(scored.sum())))
    # the initially known classes at the benign-only clients
    init = ad[ad.cls.isin(C.INITIAL)].merge(RUNS[['job', 'condition', 'set', 'arm', 'stream_kind']], on='job')
    init = init[(init.set == 'held-out') & init.arm.isin(LIMITED)]
    hb_even = init[(init.condition == HB) & init.client.isin(C.EVEN)]
    held_ref = hb_even.groupby('name').first_adoption.apply(lambda v: int(pd.to_numeric(v, errors='coerce').notna().sum()))
    n_client_runs = hb_even.groupby('name').size()
    CHECKS.append(('benign-only references', dict(held_ref), dict(n_client_runs)))
    fmt.write('T7_adoption', ['condition', 'arm', 'seed', 'class', 'c', 'adopted before F, clients 0,2,4,6,8 + 1,3,5,7,9',
                              'adopted at or after F', 'never adopted', 'first adoption, rounds', 'clients with a rollback',
                              'fresh windows scored with the reference (per client)'], rows, csv_rows=full, align='llrlr' + 'r' * 6,
              note=('Detector references for each confirmed arriving class, per client. A reference is adopted in round r when the client\'s detector version in '
                    'service at the end of round r holds it, and it is first used on the window of round r + 1, so only '
                    'an adoption before F = 29 can score a fresh window. Never adopted: informed of the confirmation but '
                    'holding no reference by E. Fresh windows scored counts rounds 4 to 29 scored by a version holding the '
                    'reference, summed over the clients adopted before F. No class without a confirmation appears. '
                    f'Of the {int(n_client_runs.get("Benign", 0))} benign-only client-runs in the HalfBenign limited-label '
                    f'arms (controls and arrivals), {int(held_ref.get("Benign", 0))} hold a Benign reference, '
                    f'{int(held_ref.get("DDoS", 0))} a DDoS reference and {int(held_ref.get("DoS", 0))} a DoS reference, '
                    'because the reference statistics omit classes absent from local fitting data. '
                    'The CSV adds per-client detail; '
                    'data/adoption.csv has every client, class and spell.'))


def main():
    t1(); t2(); t3(); t4(); t7()
    for c in CHECKS:
        print('check', *c)


if __name__ == '__main__':
    main()
