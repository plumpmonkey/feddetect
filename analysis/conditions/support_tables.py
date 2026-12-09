"""Support and monitoring tables: T4 (presented and acquired support, historical role sizes),
T6 (local against aggregated recognition), T9 (known-only controls) and T10 (monitor adoption).

T4 and T6 read the tidy tables that `extract` and `local_models` wrote under data/. T9 and T10
also read the runs' own client-round records, version indexes and final state files, because
the per-region evidence reasons (`win_rsr_<region>`, `win_rsm_<region>`), reference flags
(`ref_c<class>`, `post_ref_c<class>`) and rollback flags are not in the tidy tables. The
reason codes are decoded with `regional_evidence.REASONS`. Every consistency check that fails
is listed at the end.
"""
import glob
import json
import math
import re
from collections import defaultdict

import numpy as np
import pandas as pd

import regional_evidence
from analysis.conditions import common as C
from analysis.conditions import tablefmt as fmt

TIMES = ('a+5', 'F', 'E')
PROBLEMS = []


def data():
    return C.derived('data')


def load():
    D = data()
    runs = pd.read_csv(D / 'runs.csv')
    decl = pd.read_csv(D / 'declarations.csv')
    presented = pd.read_csv(D / 'presented.csv')
    stream = pd.read_csv(D / 'stream_counts.csv')
    labels = pd.read_csv(D / 'client_labels.csv')
    rounds = pd.read_csv(D / 'rounds.csv')
    confirmations = pd.read_csv(D / 'confirmations.csv')
    return runs, decl, presented, stream, labels, rounds, confirmations


def arriving(decl, cond, seed):
    """{class: a} in arrival order, from the condition's own declaration."""
    d = decl[(decl.condition == cond) & (decl.seed == seed)].sort_values('a')
    return {int(r.cls): int(r.a) for r in d.itertuples()}


def horizon(decl, cond, seed):
    d = decl[(decl.condition == cond) & (decl.seed == seed)].iloc[0]
    return int(d.T0), int(d.F), int(d.E), int(d.clients), int(d.cap), int(d.window)


def time_round(t, a, F, E):
    return {'a+5': a + 5, 'F': F, 'E': E}[t]


class Support:
    """Per-client presented rows and acquired labels of a class through a round."""

    def __init__(self, presented, labels):
        self.p = presented.groupby(['condition', 'seed', 'client', 'cls', 'round']).n.sum()
        self.l = labels.groupby(['run', 'client', 'cls', 'round']).n.sum()

    def presented(self, cond, seed, client, cls, r):
        try:
            s = self.p.loc[(cond, seed, client, cls)]
        except KeyError:
            return 0
        return int(s[s.index <= r].sum())

    def acquired(self, run, client, cls, r):
        try:
            s = self.l.loc[(run, client, cls)]
        except KeyError:
            return 0
        return int(s[s.index <= r].sum())


def span(vals):
    vals = [v for v in vals if not fmt.isnan(v)]
    if not vals:
        return '---'
    lo, hi = min(vals), max(vals)
    return f'{lo:,}' if lo == hi else f'{lo:,} to {hi:,}'


# ---------------------------------------------------------------- T4

def t4(runs, decl, presented, stream, labels, sup):
    full = []
    arrivals = runs[runs.role == 'arrival']
    for cond in C.CONDITIONS:
        for seed in C.SEEDS:
            run = arrivals[(arrivals.condition == cond) & (arrivals.seed == seed)].run.item()
            T0, F, E, K, cap, window = horizon(decl, cond, seed)
            for k, a in arriving(decl, cond, seed).items():
                for client in range(K):
                    h = stream[(stream.condition == cond) & (stream.seed == seed) & (stream.client == client)].iloc[0]
                    row = dict(condition=cond, seed=seed, run=run, client=client, cls=k, name=C.NAMES[k], a=a,
                               historical_fit=int(h.historical_fit), historical_cal=int(h.historical_cal),
                               historical_val=int(h.historical_val),
                               stream_rows_of_class=int(h[f'stream_{k}']))
                    for t in TIMES:
                        r = time_round(t, a, F, E)
                        row[f'presented_{t}'] = sup.presented(cond, seed, client, k, r)
                        row[f'acquired_{t}'] = sup.acquired(run, client, k, r)
                    # every arriving row the client is presented is in its stream
                    if row['presented_E'] != row['stream_rows_of_class']:
                        PROBLEMS.append(f'T4 {run} c{client} class {k}: presented {row["presented_E"]} '
                                        f'against stream_counts {row["stream_rows_of_class"]}')
                    if row['presented_E'] != row['presented_F']:
                        PROBLEMS.append(f'T4 {run} c{client} class {k}: rows presented after F')
                    full.append(row)
    fmt.write('T4_support', full)
    # historical role sizes: per condition, the range over clients and seeds, and the federation total per seed
    header = ['condition', 'clients', 'fit, per client', 'calibration, per client', 'validation, per client',
              'fit, federation', 'calibration, federation', 'validation, federation']
    hist = []
    for cond in C.CONDITIONS:
        s = stream[(stream.condition == cond) & (stream.seed.isin(C.SEEDS))]
        K = int(s.client.nunique())
        fed = s.groupby('seed')[['historical_fit', 'historical_cal', 'historical_val']].sum()
        hist.append([C.SHORT[cond], K] +
                    [span([int(v) for v in s[col]]) for col in ('historical_fit', 'historical_cal', 'historical_val')] +
                    [span([int(v) for v in fed[col]]) for col in ('historical_fit', 'historical_cal', 'historical_val')])
    fmt.write('T4_history', [dict(zip(header, r)) for r in hist])


# ---------------------------------------------------------------- T6

def t6(runs, decl, rounds, sup):
    local = pd.read_csv(data() / 'local.csv')
    local['model'] = local['model'].astype(str)
    preds = [f'pred_{j}' for j in range(8)]
    head = rounds.set_index(['run', 'round', 'cls'])
    full = []
    for cond in (C.BASE,) + C.ALLOCATIONS:
        for seed in C.SEEDS:
            run = f'{C.SHORT[cond]}-{seed}-arrival'
            T0, F, E, K, cap, window = horizon(decl, cond, seed)
            sub = local[local.run == run]
            for k, a in arriving(decl, cond, seed).items():
                for t in TIMES:
                    r = time_round(t, a, F, E)
                    rr = sub[(sub['round'] == r) & (sub['true'] == k)]
                    has_output = bool(head.loc[(run, r, k), 'has_output'])
                    agg_rec = head.loc[(run, r, k)]
                    models = {}
                    for x in rr.itertuples():
                        n = int(sum(getattr(x, p) for p in preds))
                        hits = int(getattr(x, f'pred_{k}'))
                        models[x.model] = (hits, n)
                    assert set(models) == {'aggregate'} | {str(c) for c in range(K)}, (run, r, sorted(models))
                    hits, n = models['aggregate']
                    # the offline aggregate must give the recorded common-test result
                    if hits != int(agg_rec.hits) or n != int(agg_rec.test_rows):
                        PROBLEMS.append(f'T6 {run} r{r} class {k}: offline aggregate {hits}/{n} against recorded '
                                        f'{agg_rec.hits}/{agg_rec.test_rows}')
                    if not has_output and any(models[m][0] for m in models):
                        PROBLEMS.append(f'T6 {run} r{r} class {k}: hits recorded for a class without an output')
                    for m, (h, nn) in models.items():
                        client = None if m == 'aggregate' else int(m)
                        full.append(dict(condition=cond, seed=seed, run=run, cls=k, name=C.NAMES[k], a=a, time=t, round=r,
                                         model=m, has_output=has_output, test_rows=nn, hits=h,
                                         recall=(h / nn) if has_output else float('nan'),
                                         presented_through_round=(sup.presented(cond, seed, client, k, r) if client is not None
                                                                  else sum(sup.presented(cond, seed, c, k, r) for c in range(K))),
                                         acquired_through_round=(sup.acquired(run, client, k, r) if client is not None
                                                                 else sum(sup.acquired(run, c, k, r) for c in range(K)))))
    fmt.write('T6_local', full)


# ---------------------------------------------------------------- shared raw readers (T9, T10)

def reasons():
    """The evidence reason codes and the code of usable evidence."""
    return tuple(regional_evidence.REASONS), regional_evidence.OK


def raw(d, E):
    clients = sorted({int(re.search(r'-c(\d+)\.json$', p).group(1)) for p in glob.glob(str(d / 'r01-c*.json'))})
    rec = {(r, c): json.loads((d / f'r{r:02d}-c{c}.json').read_text()) for r in range(1, E + 1) for c in clients}
    agg = {r: json.loads((d / f'r{r:02d}-aggregate.json').read_text()) for r in range(1, E + 1)}
    return clients, rec, agg


def region_keys(m):
    return sorted({k[len('win_n_'):] for k in m if k.startswith('win_n_') and k != 'win_n_total'},
                  key=lambda g: (g == 'other', int(g) if g != 'other' else 0))


def region_name(g):
    return 'unrouted' if g == 'other' else C.NAMES[int(g)]


def window_evidence(rec, clients, rounds, REASONS, OK, run):
    """Per monitored round: the window events, the server-style coverage recomputed from the
    clients, and the events of regions without usable rate or MMD evidence, by region and reason."""
    out = {}
    for r in rounds:
        reps = [rec[(r, c)] for c in clients if int(rec[(r, c)].get('win_n_total', 0)) > 0]
        if not reps:
            continue
        tot = sum(int(m['win_n_total']) for m in reps)
        unsup_rate, unsup_mmd = defaultdict(int), defaultdict(int)
        for m in reps:
            ok_rate = ok_mmd = 0
            for g in region_keys(m):
                n = int(m[f'win_n_{g}'])
                rate = REASONS[int(m[f'win_rsr_{g}'])] if f'win_rsr_{g}' in m else 'not_reported'
                mmd = REASONS[int(m[f'win_rsm_{g}'])] if f'win_rsm_{g}' in m else 'not_reported'
                if rate == OK:
                    ok_rate += n
                elif n:
                    unsup_rate[(g, rate)] += n
                if mmd == OK:
                    ok_mmd += n
                elif n:
                    unsup_mmd[(g, mmd)] += n
            for stat, ok in (('rate', ok_rate), ('mmd', ok_mmd)):
                if abs(ok / int(m['win_n_total']) - float(m[f'win_cov_{stat}'])) > 1e-9:
                    PROBLEMS.append(f'{run} r{r}: client win_cov_{stat} {m[f"win_cov_{stat}"]} against its regions')
        cov = {stat: sum(float(m[f'win_cov_{stat}']) * int(m['win_n_total']) for m in reps) / tot
               for stat in ('rate', 'mmd', 'prov')}
        out[r] = dict(events=tot, clients=len(reps), cov=cov, unsup_rate=unsup_rate, unsup_mmd=unsup_mmd, reps=reps)
    return out


def unsupported_text(acc, total):
    if not acc:
        return 'none'
    parts = []
    for (g, why), n in sorted(acc.items(), key=lambda t: -t[1]):
        share = 100 * n / total
        parts.append(f'{region_name(g)} {n:,} ({share:.2f}%, {why})' if share >= 0.01 else
                     f'{region_name(g)} {n:,} (<0.01%, {why})')
    return '; '.join(parts)


# ---------------------------------------------------------------- T9

def t9(runs, decl, labels, confirmations):
    controls = runs[runs.role == 'control']
    full = []
    for x in controls.itertuples():
        T0, F, E, K, cap, window = horizon(decl, x.condition, x.seed)
        d = C.absolute(x.path)
        REASONS, OK = reasons()
        clients, rec, agg = raw(d, E)
        assert len(clients) == K
        monitored = sorted({r for (r, c), m in rec.items() if int(m.get('win_n_total', 0)) > 0})
        if monitored != list(range(T0 + 1, F + 1)):
            PROBLEMS.append(f'T9 {x.run}: monitored rounds {monitored[:2]}..{monitored[-2:]}, not {T0 + 1} to {F}')
        ev = window_evidence(rec, clients, monitored, REASONS, OK, x.run)
        ann = {r: agg[r].get('annotation') or {} for r in range(1, E + 1)}
        for r in monitored:
            s = ann[r].get('ann_coverage_rate')
            if s is None or abs(float(s) - ev[r]['cov']['rate']) > 1e-9:
                PROBLEMS.append(f'T9 {x.run} r{r}: server rate coverage {s} against the clients\' {ev[r]["cov"]["rate"]}')
        alarmed = [r for r in range(1, E + 1) if ann[r].get('ann_alarm')]
        if any(r not in monitored for r in alarmed):
            PROBLEMS.append(f'T9 {x.run}: alarm outside a monitored round {alarmed}')
        tau = float(ann[monitored[0]]['ann_alarm_tau'])
        scores = [(float(ann[r]['ann_score_min']), r) for r in monitored
                  if ann[r].get('ann_score_min') is not None and math.isfinite(float(ann[r]['ann_score_min']))]
        lowest, low_round = min(scores)
        closest, close_round = min(scores, key=lambda sr: (abs(sr[0] - tau), sr[1]))
        close_region = min((float(v), k[len('ann_score_'):]) for k, v in ann[close_round].items()
                           if re.fullmatch(r'ann_score_[0-9a-z]+', k) and k != 'ann_score_min')[1]
        # the region holding the round's lowest score, and its two components
        region = min((float(v), k[len('ann_score_'):]) for k, v in ann[low_round].items()
                     if re.fullmatch(r'ann_score_[0-9a-z]+', k) and k != 'ann_score_min')[1]
        assert abs(float(ann[low_round][f'ann_score_{region}']) - lowest) < 1e-12
        # the most extreme single-client component and pooled component over all regions and monitored rounds
        local_min = min((float(v), r, k[len('ann_local_'):]) for r in monitored for k, v in ann[r].items()
                        if re.fullmatch(r'ann_local_[0-9a-z]+', k))
        pooled_min = min((float(v), r, k[len('ann_pooled_'):]) for r in monitored for k, v in ann[r].items()
                         if re.fullmatch(r'ann_pooled_[0-9a-z]+', k))
        flag_share = [(int(m['win_flag_total']) / int(m['win_n_total']), r, c) for (r, c), m in rec.items()
                      if int(m.get('win_n_total', 0)) > 0]
        top_share = max(flag_share)
        med_share = float(np.median([s for s, _, _ in flag_share]))
        lab = labels[labels.run == x.run]
        by_purpose = lab.groupby('purpose').n.sum().to_dict()
        inv_rounds = sorted(lab[lab.purpose == 'investigation']['round'].unique().tolist())
        conf = confirmations[confirmations.run == x.run]
        unsup_rate, unsup_mmd = defaultdict(int), defaultdict(int)
        for r in monitored:
            for key, n in ev[r]['unsup_rate'].items():
                unsup_rate[key] += n
            for key, n in ev[r]['unsup_mmd'].items():
                unsup_mmd[key] += n
        events = sum(ev[r]['events'] for r in monitored)
        if events != len(monitored) * window * K:
            PROBLEMS.append(f'T9 {x.run}: {events} window events, not {len(monitored)} x {window} x {K}')
        rate = [ev[r]['cov']['rate'] for r in monitored]
        mmd = [ev[r]['cov']['mmd'] for r in monitored]
        full.append(dict(run=x.run, condition=x.condition, seed=x.seed, clients=K, monitored_rounds=len(monitored),
                         alarmed_rounds=len(alarmed), alarmed_round_list=' '.join(map(str, alarmed)),
                         alarmed_per_monitored=len(alarmed) / len(monitored),
                         alarm_regions=' | '.join(f'{r}: {ann[r].get("ann_alarm_regions", "")}' for r in alarmed),
                         tau=tau, lowest_round_score=lowest, lowest_score_round=low_round, lowest_score_region=region_name(region),
                         lowest_score_pooled=float(ann[low_round].get(f'ann_pooled_{region}', float('nan'))),
                         lowest_score_single_client=float(ann[low_round].get(f'ann_local_{region}', float('nan'))),
                         margin_to_tau=lowest - tau,
                         closest_round_score=closest, closest_score_round=close_round,
                         closest_score_region=region_name(close_region), closest_margin_to_tau=closest - tau,
                         lowest_single_client_component=local_min[0], single_client_round=local_min[1],
                         single_client_region=region_name(local_min[2]),
                         lowest_pooled_component=pooled_min[0], pooled_round=pooled_min[1], pooled_region=region_name(pooled_min[2]),
                         max_client_window_flagged_share=top_share[0], max_flagged_round=top_share[1], max_flagged_client=top_share[2],
                         median_client_window_flagged_share=med_share,
                         labels_total=int(lab.n.sum()), labels_through_F=int(lab[lab['round'] <= F].n.sum()),
                         labels_after_F=int(lab[lab['round'] > F].n.sum()),
                         labels_by_purpose=', '.join(f'{p} {n:,}' for p, n in sorted(by_purpose.items())),
                         investigation_labels=int(by_purpose.get('investigation', 0)),
                         investigation_rounds=' '.join(map(str, inv_rounds)),
                         confirmations=len(conf), confirmed_classes=' '.join(conf.name.tolist()),
                         rate_coverage_mean=float(np.mean(rate)), rate_coverage_min=float(np.min(rate)),
                         mmd_coverage_mean=float(np.mean(mmd)), mmd_coverage_min=float(np.min(mmd)),
                         window_events=events, unsupported_rate=unsupported_text(unsup_rate, events),
                         unsupported_mmd=unsupported_text(unsup_mmd, events)))
    fmt.write('T9_controls', full)


# ---------------------------------------------------------------- T10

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


def t10(runs, decl):
    client_class = []
    arrivals = runs[runs.role == 'arrival']
    for x in arrivals.itertuples():
        T0, F, E, K, cap, window = horizon(decl, x.condition, x.seed)
        arr = arriving(decl, x.condition, x.seed)
        d = C.absolute(x.path)
        REASONS, OK = reasons()
        clients, rec, agg = raw(d, E)
        assert len(clients) == K
        confirmed = {int(c['class']): int(c['round']) for c in agg[E].get('confirmations') or []}
        window_rounds = sorted({r for (r, c), m in rec.items() if int(m.get('win_n_total', 0)) > 0})
        if window_rounds != list(range(T0 + 1, F + 1)):
            PROBLEMS.append(f'T10 {x.run}: fresh windows {window_rounds[:2]}..{window_rounds[-2:]}, not {T0 + 1} to {F}')
        indexes = {c: json.loads((d / 'annotation' / f'client_{c}_versions' / 'index.json').read_text()) for c in clients}
        for (r, c), m in rec.items():
            if int(m.get('win_n_total', 0)) == 0:
                continue
            saved = indexes[c].get(str(m.get('version_monitored')))
            held = sorted(int(k[5:]) for k in m if re.fullmatch(r'ref_c\d+', k))
            if saved is None or saved['version_id'] != m.get('version_id_monitored') or sorted(saved['classes']) != held:
                PROBLEMS.append(f'T10 {x.run} r{r} c{c}: scoring version {m.get("version_monitored")} '
                                f'{m.get("version_id_monitored")} against the saved index')
        ev = window_evidence(rec, clients, window_rounds, REASONS, OK, x.run)
        alarm_regions = {r: set(filter(None, str((agg[r].get('annotation') or {}).get('ann_alarm_regions', '')).split(',')))
                         for r in range(1, E + 1)}
        for r in window_rounds:
            s = (agg[r].get('annotation') or {}).get('ann_coverage_rate')
            if s is None or abs(float(s) - ev[r]['cov']['rate']) > 1e-9:
                PROBLEMS.append(f'T10 {x.run} r{r}: server rate coverage against the clients\'')
        for c in clients:
            state = json.loads((d / 'annotation' / f'client_{c}_state.json').read_text())
            for k, a in arr.items():
                informed = next((r for r in range(1, E + 1) if f'state_c{k}' in rec[(r, c)]), None)
                post = {r: rec[(r, c)].get(f'post_ref_c{k}', 0) for r in range(1, E + 1)}
                sp = spells(post, E)
                rollbacks = [r for r in range(1, E + 1) if rec[(r, c)].get(f'rollback_c{k}')]
                exits = [f'{e + 1}:' + ('rollback' if rec[(e + 1, c)].get('rollback') else 'other') for s, e in sp if e is not None]
                scored = [r for r in window_rounds if rec[(r, c)].get(f'ref_c{k}') == 1]
                expected = [r for r in window_rounds if r > 1 and post.get(r - 1) == 1]
                if scored != expected:
                    PROBLEMS.append(f'T10 {x.run} c{c} class {k}: scored {scored} against end-of-round service {expected}')
                first = sp[0][0] if sp else None
                rec_k = (state.get('classes') or {}).get(str(k)) or {}
                adopted = rec_k.get('adopted_round') or None
                if (adopted is None) != (not sp) or (adopted is not None and not (
                        post.get(adopted) == 1 and (adopted in [s for s, _ in sp] or adopted in rollbacks
                                                    or rec[(adopted, c)].get('rollback')))):
                    PROBLEMS.append(f'T10 {x.run} c{c} class {k}: record adopted_round {adopted} against spells {sp}')
                cls_n = rate_ok = mmd_ok = with_events = alarmed = 0
                cov_r, cov_m, vids = [], [], []
                unsup_rate, unsup_mmd = defaultdict(int), defaultdict(int)
                for r in scored:
                    m = rec[(r, c)]
                    cov_r.append(float(m['win_cov_rate'])); cov_m.append(float(m['win_cov_mmd']))
                    vids.append(m.get('version_id_monitored'))
                    n = int(m.get(f'win_n_{k}', 0)); cls_n += n; with_events += int(n > 0)
                    rate_ok += int(f'win_rsr_{k}' in m and REASONS[int(m[f'win_rsr_{k}'])] == OK)
                    mmd_ok += int(f'win_rsm_{k}' in m and REASONS[int(m[f'win_rsm_{k}'])] == OK)
                    alarmed += int(str(k) in alarm_regions[r])
                    for g in region_keys(m):
                        nn = int(m[f'win_n_{g}'])
                        rr_ = REASONS[int(m[f'win_rsr_{g}'])] if f'win_rsr_{g}' in m else 'not_reported'
                        mm_ = REASONS[int(m[f'win_rsm_{g}'])] if f'win_rsm_{g}' in m else 'not_reported'
                        if rr_ != OK and nn:
                            unsup_rate[(g, rr_)] += nn
                        if mm_ != OK and nn:
                            unsup_mmd[(g, mm_)] += nn
                if informed is None:
                    status = 'not confirmed by E'
                elif first is None:
                    status = 'confirmed, no reference by E'
                elif first >= F:
                    status = 'adopted at or after F, no fresh window to score'
                else:
                    status = 'adopted before F'
                scored_events = sum(int(rec[(r, c)]['win_n_total']) for r in scored)
                client_class.append(dict(
                    run=x.run, condition=x.condition, seed=x.seed, client=c, cls=k, name=C.NAMES[k], a=a,
                    confirmed_server=confirmed.get(k, ''), informed_client=informed or '', first_adoption=first or '',
                    service_spells=' '.join(f'{s}-{e if e is not None else "E"}' for s, e in sp),
                    exits=' '.join(exits), rollback_rounds=' '.join(map(str, rollbacks)),
                    final_state=rec_k.get('state', ''), record_adopted_round=rec_k.get('adopted_round') or '',
                    status=status,
                    windows_possible_after_first=(F - first if first is not None and first < F else ''),
                    windows_scored_with_ref=len(scored) if (first is not None and first < F) else '',
                    distinct_versions_scoring=len(set(vids)) if scored else '',
                    windows_class_region_events=with_events if scored else '', class_region_events=cls_n if scored else '',
                    windows_class_region_rate_ok=rate_ok if scored else '', windows_class_region_mmd_ok=mmd_ok if scored else '',
                    windows_federation_alarm_on_class_region=alarmed if scored else '',
                    cov_rate_mean=float(np.mean(cov_r)) if scored else '', cov_rate_min=min(cov_r) if scored else '',
                    cov_mmd_mean=float(np.mean(cov_m)) if scored else '', cov_mmd_min=min(cov_m) if scored else '',
                    unsupported_rate_scored=unsupported_text(unsup_rate, scored_events) if scored else '',
                    unsupported_mmd_scored=unsupported_text(unsup_mmd, scored_events) if scored else ''))
        events = sum(ev[r]['events'] for r in window_rounds)
        if events != len(window_rounds) * window * K:
            PROBLEMS.append(f'T10 {x.run}: {events} window events, not {len(window_rounds)} x {window} x {K}')
    fmt.write('T10_adoption', client_class)


def check_extracted_reasons(runs):
    """The reason codes extract carried into data/client_rounds.csv, and their decoding in
    data/reason_codes.csv, must agree with what T9 and T10 read from the raw records and with
    `regional_evidence.REASONS`. A field absent from a record stays absent in both."""
    codes = pd.read_csv(data() / 'reason_codes.csv')
    decoded = dict(zip(codes.code.astype(int), codes.reason))
    cr = pd.read_csv(data() / 'client_rounds.csv', low_memory=False)
    cols = [c for c in cr.columns if re.fullmatch(r'win_rs[rm]_[0-9a-z]+', c)]
    for x in runs[runs.role.isin(['arrival', 'control'])].itertuples():
        REASONS, OK = reasons()
        if dict(enumerate(REASONS)) != decoded:
            PROBLEMS.append(f'{x.run}: data/reason_codes.csv differs from REASONS')
        sub = cr[cr.run == x.run].set_index(['round', 'client'])
        for (r, c), row in sub.iterrows():
            m = json.loads((C.absolute(x.path) / f'r{r:02d}-c{c}.json').read_text())
            for col in cols:
                here, there = row[col], m.get(col)
                if (there is None) != fmt.isnan(here) or (there is not None and int(there) != int(here)):
                    PROBLEMS.append(f'{x.run} r{r} c{c}: {col} extracted {here} against raw {there}')
                    break


def main():
    runs, decl, presented, stream, labels, rounds, confirmations = load()
    check_extracted_reasons(runs)
    sup = Support(presented, labels)
    t4(runs, decl, presented, stream, labels, sup)
    t6(runs, decl, rounds, sup)
    t9(runs, decl, labels, confirmations)
    t10(runs, decl)
    print('checks pass' if not PROBLEMS else f'PROBLEMS {len(PROBLEMS)}:\n  ' + '\n  '.join(PROBLEMS[:60]))
    return PROBLEMS


if __name__ == '__main__':
    main()
