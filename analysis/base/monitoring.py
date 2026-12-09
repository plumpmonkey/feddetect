"""Continued monitoring of the method on the held-out arrival seeds 110 to 112.

For every client and arriving class: the rounds a reference for the class entered and left
the detector version in service, any rollback, and the fresh windows that a version holding
the class's reference scored. For every scored window: the rate and MMD coverage, and the
regions whose events had no usable rate or MMD evidence.

Reads the runs' own files: the per-client round records `rNN-cK.json`, the aggregates
`rNN-aggregate.json`, the clients' final state files and version indexes under `annotation/`,
and the run's `config.yaml`. The reason codes are indexes into `regional_evidence.REASONS`.

What the client records, and how it is read (client.py, lifecycle.py):
  - The version that scores a round's window is the one in service when the round starts. Its
    number is `version_monitored`, and `ref_c{k}` is 1 when it holds a reference for class k.
    `post_ref_c{k}` is 1 when the version in service at the end of the round holds one. A
    reference adopted in round r is therefore first used on the window of round r + 1.
  - Coverage is the share of the window's events routed to regions with usable evidence:
    `win_cov_rate` for the rate test and `win_cov_mmd` for the MMD test. `win_rsr_{g}` and
    `win_rsm_{g}` give each region's reason, as an index into `regional_evidence.REASONS`.
  - The server's `ann_coverage_rate` and `ann_coverage_mmd` are the clients' coverages
    weighted by window size. In a round with no window the server writes 1.0 (rate, MMD) and
    0.0 (provisional) by default. Those rounds are not monitoring evidence and are left out.

Writes derived/base/data/a8_windows.csv, a8_client_class.csv and a8_federation.csv, and the
figure derived/base/figures/a8_reference_service.pdf and .png.
"""
import csv
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import yaml

import regional_evidence
from analysis.base.common import SEEDS, data_dir, figures_dir, label, run_dir

RUNS = [('held-out', s) for s in SEEDS]
HELD = SEEDS
NAMES = {0: 'Benign', 1: 'DDoS', 7: 'DoS', 2: 'Mirai', 4: 'Spoofing', 3: 'Reconnaissance', 5: 'Web', 6: 'BruteForce'}
CLASS_COLOURS = {2: '#166b91', 4: '#b85a27', 3: '#267d5b', 5: '#69549c', 6: '#a13d63'}
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False})


def schedule(d):
    """Arrival rounds, the last fresh-window round F and the last round E, from the run's configuration."""
    cfg = yaml.safe_load((d / 'config.yaml').read_text())
    stream = cfg['annotation']['stream']
    first = int(stream['initial_training_rounds'])
    arrivals = {int(c): first + int(m) for m, classes in stream['arrivals'].items() for c in classes}
    F = first + int(stream['monitoring_rounds'])
    E = max(int(os.path.basename(p)[1:3]) for p in glob.glob(str(d / 'r*-aggregate.json')))
    return arrivals, F, E


def load(d, E):
    clients = sorted({int(m.group(1)) for p in glob.glob(str(d / 'r01-c*.json'))
                      for m in [re.search(r'-c(\d+)\.json$', p)]})
    rec = {(r, c): json.load(open(d / f'r{r:02d}-c{c}.json')) for r in range(1, E + 1) for c in clients}
    agg = {r: json.load(open(d / f'r{r:02d}-aggregate.json')) for r in range(1, E + 1)}
    return clients, rec, agg


def region_keys(m):
    return sorted({k[len('win_n_'):] for k in m if k.startswith('win_n_') and k != 'win_n_total'},
                  key=lambda g: (g == 'other', int(g) if g != 'other' else 0))


def spells(series, E):
    """(start, end) runs of rounds whose value is 1; end is the last round in service, or None if still at E."""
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


def extract():
    windows, client_class, federation, problems = [], [], [], []
    meta = {}
    REASONS, OK = tuple(regional_evidence.REASONS), regional_evidence.OK
    for which, seed in RUNS:
        d = run_dir('method', seed)
        arrivals, F, E = schedule(d)
        clients, rec, agg = load(d, E)
        confirmed = {int(x['class']): int(x['round']) for x in agg[E].get('confirmations') or []}
        meta[seed] = dict(set=which, F=F, E=E, arrivals=arrivals, confirmed=confirmed, clients=clients)
        run = label('method', seed)
        window_rounds = sorted({r for (r, c), m in rec.items() if int(m.get('win_n_total', 0)) > 0})
        if window_rounds != list(range(window_rounds[0], F + 1)):
            problems.append(f'{run}: fresh windows in rounds {window_rounds}, not ending at F = {F}')
        # ---- per client-window
        indexes = {c: json.load(open(d / 'annotation' / f'client_{c}_versions' / 'index.json')) for c in clients}
        for (r, c), m in sorted(rec.items()):
            n_total = int(m.get('win_n_total', 0))
            if n_total == 0:
                continue
            # the scoring version, by number and identity, against the client's saved version index:
            # the identity must match and the classes it holds must be the classes `ref_c` reports
            saved = indexes[c].get(str(m.get('version_monitored')))
            held = sorted(int(x[5:]) for x in m if re.fullmatch(r'ref_c\d+', x))
            if saved is None or saved['version_id'] != m.get('version_id_monitored') or sorted(saved['classes']) != held:
                problems.append(f'{run} r{r} c{c}: scoring version {m.get("version_monitored")} {m.get("version_id_monitored")} '
                                f'holding {held} against the saved index {saved and (saved["version_id"], saved["classes"])}')
            keys = region_keys(m)
            unsup_rate, unsup_mmd, n_rate_ok, n_mmd_ok = {}, {}, 0, 0
            row = dict(run=run, set=which, seed=seed, round=r, client=c, monitoring_round=m['monitoring_round'],
                       version_monitored=m.get('version_monitored'), version_id_monitored=m.get('version_id_monitored'),
                       win_n_total=n_total, win_cov_rate=m['win_cov_rate'], win_cov_mmd=m['win_cov_mmd'],
                       win_cov_prov=m['win_cov_prov'], regions_alarming=m.get('regions_alarming', 0),
                       refs_held=' '.join(str(k) for k in sorted(int(x[5:]) for x in m if re.fullmatch(r'ref_c\d+', x))))
            for g in keys:
                n = int(m[f'win_n_{g}'])
                rate = REASONS[int(m[f'win_rsr_{g}'])] if f'win_rsr_{g}' in m else 'not_reported'
                mmd = REASONS[int(m[f'win_rsm_{g}'])] if f'win_rsm_{g}' in m else 'not_reported'
                row[f'n_{g}'] = n; row[f'rate_reason_{g}'] = rate; row[f'mmd_reason_{g}'] = mmd
                row[f'provisional_{g}'] = int(m.get(f'win_prov_{g}', 0))
                if rate == OK:
                    n_rate_ok += n
                elif n > 0:
                    unsup_rate[g] = n
                if mmd == OK:
                    n_mmd_ok += n
                elif n > 0:
                    unsup_mmd[g] = n
            # the coverage the client wrote must be the coverage its own region reasons give
            for stat, ok in (('rate', n_rate_ok), ('mmd', n_mmd_ok)):
                if abs(ok / n_total - float(m[f'win_cov_{stat}'])) > 1e-9:
                    problems.append(f'{run} r{r} c{c}: win_cov_{stat} {m[f"win_cov_{stat}"]} against regions {ok / n_total}')
            row['unsupported_rate'] = ' '.join(f'{g}:{n}' for g, n in unsup_rate.items())
            row['unsupported_mmd'] = ' '.join(f'{g}:{n}' for g, n in unsup_mmd.items())
            windows.append(row)
        # ---- federation per round, from the aggregate and recomputed from the clients
        for r in range(1, E + 1):
            ann = agg[r].get('annotation') or {}
            reps = [rec[(r, c)] for c in clients if int(rec[(r, c)].get('win_n_total', 0)) > 0]
            row = dict(run=run, set=which, seed=seed, round=r, clients_with_window=len(reps),
                       alarm=ann.get('ann_alarm'), alarm_regions=ann.get('ann_alarm_regions', ''))
            tot = sum(int(m['win_n_total']) for m in reps)
            for stat in ('rate', 'mmd', 'prov'):
                server = ann.get(f'ann_coverage_{stat}')
                if reps:
                    mine = sum(float(m[f'win_cov_{stat}']) * int(m['win_n_total']) for m in reps) / tot
                    if server is None or abs(mine - float(server)) > 1e-9:
                        problems.append(f'{run} r{r}: ann_coverage_{stat} {server} against clients {mine}')
                    row[f'coverage_{stat}'] = mine
                else:
                    row[f'coverage_{stat}'] = ''          # no window: the server's default is not evidence
                    row[f'server_default_{stat}'] = server
            if reps:
                unsup = defaultdict(int); unsup_m = defaultdict(int)
                for m in reps:
                    for g in region_keys(m):
                        n = int(m[f'win_n_{g}'])
                        if f'win_rsr_{g}' not in m or REASONS[int(m[f'win_rsr_{g}'])] != OK:
                            unsup[g] += n
                        if f'win_rsm_{g}' not in m or REASONS[int(m[f'win_rsm_{g}'])] != OK:
                            unsup_m[g] += n
                row['window_events'] = tot
                row['unsupported_rate'] = ' '.join(f'{g}:{n}' for g, n in sorted(unsup.items()) if n)
                row['unsupported_mmd'] = ' '.join(f'{g}:{n}' for g, n in sorted(unsup_m.items()) if n)
            for k in arrivals:
                row[f'clients_scoring_with_ref_{k}'] = sum(1 for m in reps if m.get(f'ref_c{k}') == 1)
                row[f'clients_ref_at_end_{k}'] = sum(1 for c in clients if rec[(r, c)].get(f'post_ref_c{k}') == 1)
                row[f'clients_class_region_rate_ok_{k}'] = sum(
                    1 for m in reps if m.get(f'ref_c{k}') == 1 and f'win_rsr_{k}' in m and REASONS[int(m[f'win_rsr_{k}'])] == OK)
            federation.append(row)
        # ---- per client and arriving class
        alarm_regions = {r: set(filter(None, str((agg[r].get('annotation') or {}).get('ann_alarm_regions', '')).split(',')))
                         for r in range(1, E + 1)}
        for c in clients:
            state_file = json.load(open(d / 'annotation' / f'client_{c}_state.json'))
            index = json.load(open(d / 'annotation' / f'client_{c}_versions' / 'index.json'))
            for k in sorted(arrivals, key=arrivals.get):
                informed = next((r for r in range(1, E + 1) if f'state_c{k}' in rec[(r, c)]), None)
                post = {r: rec[(r, c)].get(f'post_ref_c{k}', 0) for r in range(1, E + 1)}
                sp = spells(post, E)
                rollbacks = [r for r in range(1, E + 1) if rec[(r, c)].get(f'rollback_c{k}')]
                exits = []
                for start, end in sp:
                    if end is not None:
                        r_exit = end + 1
                        exits.append(f'{r_exit}:' + ('rollback' if rec[(r_exit, c)].get('rollback') else 'other'))
                scored = [r for r in window_rounds if rec[(r, c)].get(f'ref_c{k}') == 1]
                # the version that scored round r is the one in service at the end of r - 1
                expected = [r for r in window_rounds if r > 1 and post.get(r - 1) == 1]
                if scored != expected:
                    problems.append(f'{run} c{c} class {k}: scored {scored} against end-of-round service {expected}')
                first = sp[0][0] if sp else None
                rec_k = (state_file.get('classes') or {}).get(str(k)) or {}
                # The record's adopted_round is the round its current revision was installed. That is
                # a spell start, or a rollback round in which a replacement entered within the same
                # round, so service at the end of the round never lapsed. A rebuild that reinstalls an
                # existing revision starts a spell without a new adoption, so the record can name an
                # earlier spell's start.
                adopted = rec_k.get('adopted_round') or None
                if (adopted is None) != (not sp) or (adopted is not None and not (
                        post.get(adopted) == 1 and (adopted in [s for s, _ in sp] or adopted in rollbacks
                                                    or rec[(adopted, c)].get('rollback')))):
                    problems.append(f'{run} c{c} class {k}: record adopted_round {adopted} against service spells {sp}')
                versions_in_index = sorted(int(v) for v, x in index.items() if k in x.get('classes', []))
                # windows scored with the reference: the class's own region and the window's coverage
                cls_n = rate_ok = mmd_ok = prov = with_events = alarmed = 0
                cov_r, cov_m, vids = [], [], []
                for r in scored:
                    m = rec[(r, c)]
                    cov_r.append(float(m['win_cov_rate'])); cov_m.append(float(m['win_cov_mmd']))
                    vids.append(m.get('version_id_monitored'))
                    n = int(m.get(f'win_n_{k}', 0)); cls_n += n; with_events += int(n > 0)
                    rate_ok += int(f'win_rsr_{k}' in m and REASONS[int(m[f'win_rsr_{k}'])] == OK)
                    mmd_ok += int(f'win_rsm_{k}' in m and REASONS[int(m[f'win_rsm_{k}'])] == OK)
                    prov += int(m.get(f'win_prov_{k}', 0))
                    alarmed += int(str(k) in alarm_regions[r])
                rate_reasons = sorted({REASONS[int(rec[(r, c)][f'win_rsr_{k}'])] for r in scored if f'win_rsr_{k}' in rec[(r, c)]})
                if informed is None:
                    status = 'not confirmed by E'
                elif first is None:
                    status = 'confirmed, no reference by E'
                elif first >= F:
                    status = 'adopted at or after F, no fresh window to score'
                else:
                    status = 'adopted before F'
                client_class.append(dict(
                    run=run, set=which, seed=seed, client=c, cls=k, name=NAMES[k], arrival=arrivals[k],
                    confirmed_server=confirmed.get(k, ''), informed_client=informed or '',
                    first_adoption=first or '', service_spells=' '.join(f'{s}-{e if e is not None else "E"}' for s, e in sp),
                    exits=' '.join(exits), rollback_rounds=' '.join(map(str, rollbacks)),
                    final_state=rec_k.get('state', ''), final_source=rec_k.get('source', ''),
                    record_adopted_round=rec_k.get('adopted_round') or '', record_validated_round=rec_k.get('validated_round') or '',
                    versions_holding=' '.join(map(str, versions_in_index)), status=status,
                    windows_possible_after_first=(F - first if first is not None and first < F else ''),
                    windows_scored_with_ref=len(scored) if (first is not None and first < F) else '',
                    first_window_scored=scored[0] if scored else '', last_window_scored=scored[-1] if scored else '',
                    distinct_versions_scoring=len(set(vids)) if scored else '',
                    windows_class_region_events=with_events if scored else '', class_region_events=cls_n if scored else '',
                    windows_class_region_rate_ok=rate_ok if scored else '', windows_class_region_mmd_ok=mmd_ok if scored else '',
                    windows_class_region_provisional=prov if scored else '',
                    class_region_rate_reasons=' '.join(rate_reasons),
                    windows_federation_alarm_on_class_region=alarmed if scored else '',
                    cov_rate_mean=float(np.mean(cov_r)) if scored else '', cov_rate_min=min(cov_r) if scored else '',
                    cov_mmd_mean=float(np.mean(cov_m)) if scored else '', cov_mmd_min=min(cov_m) if scored else ''))
    return windows, client_class, federation, problems, meta


def save_csv(name, rows):
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(data_dir() / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print('wrote', name, len(rows), 'rows')


def reference_service_figure(client_class, meta):
    """Per arriving class and held-out seed, each client's reference service over the rounds."""
    order = sorted(meta[110]['arrivals'], key=meta[110]['arrivals'].get)
    fig, axes = plt.subplots(len(order), len(HELD), figsize=(6.8, 7.2), sharex=True, sharey=True, constrained_layout=True)
    for i, k in enumerate(order):
        for j, seed in enumerate(HELD):
            ax = axes[i, j]
            F, E = meta[seed]['F'], meta[seed]['E']
            clients = meta[seed]['clients']
            grid = np.zeros((len(clients), E))
            for x in [x for x in client_class if x['seed'] == seed and x['cls'] == k]:
                ci = clients.index(x['client'])
                if x['informed_client']:
                    grid[ci, int(x['informed_client']) - 1:] = 1
                for part in filter(None, x['service_spells'].split(' ')):
                    s, e = part.split('-')
                    e = E if e == 'E' else int(e)
                    grid[ci, int(s) - 1:e] = 2
                for part in filter(None, x['exits'].split(' ')):
                    r_exit, why = part.split(':')
                    if why == 'rollback':
                        ax.plot(int(r_exit), ci, marker='x', color='black', markersize=4, linestyle='none')
            cmap = ListedColormap(['#ffffff', '#d9d9d9', CLASS_COLOURS[k]])
            ax.imshow(grid, aspect='auto', cmap=cmap, vmin=0, vmax=2, interpolation='nearest',
                      extent=(0.5, E + 0.5, len(clients) - 0.5, -0.5))
            ax.axvline(meta[seed]['arrivals'][k], color='#555555', linestyle=':', linewidth=.8)
            ax.axvline(F + 0.5, color='black', linestyle='--', linewidth=.7)
            if k in meta[seed]['confirmed']:
                ax.plot(meta[seed]['confirmed'][k], -1.1, marker='v', color='black', markersize=3.5, clip_on=False)
            if i == 0:
                ax.set_title(f'seed {seed}', pad=8)
            if j == 0:
                ax.set_ylabel(f'{NAMES[k]}\nclient')
                ax.set_yticks(range(len(clients))); ax.set_yticklabels([str(c) for c in clients], fontsize=5.5)
            if i == len(order) - 1:
                ax.set_xlabel('Round')
            ax.set_xlim(0.5, E + 0.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color='#d9d9d9'), plt.Rectangle((0, 0), 1, 1, color='#555555'),
               plt.Line2D([], [], marker='x', color='black', linestyle='none'),
               plt.Line2D([], [], color='black', linestyle='--', linewidth=.7)]
    fig.legend(handles, ['confirmed, no reference in service', 'reference in service (class colour)',
                         'reference left service by rollback', 'last fresh window (F = 29)'],
               loc='lower center', bbox_to_anchor=(.5, -0.035), ncol=4, frameon=False, fontsize=6.5)
    # no creation date or software tag, so the files are the same on every run
    for ext, metadata in (('pdf', {'CreationDate': None}), ('png', {'Software': None})):
        fig.savefig(figures_dir() / f'a8_reference_service.{ext}', dpi=200, bbox_inches='tight', metadata=metadata)
    plt.close(fig); print('wrote a8_reference_service')


def main():
    windows, client_class, federation, problems, meta = extract()
    save_csv('a8_windows.csv', windows)
    save_csv('a8_client_class.csv', client_class)
    save_csv('a8_federation.csv', federation)
    reference_service_figure(client_class, meta)
    print('checks pass: every scoring version matches the saved version index by identity and classes, coverage equals '
          'the region reasons on every client-window, the server coverage equals the clients\' on every round with a '
          'window, scored windows follow end-of-round service, records agree'
          if not problems else f'PROBLEMS {len(problems)}:\n  ' + '\n  '.join(problems[:40]))


if __name__ == '__main__':
    main()
