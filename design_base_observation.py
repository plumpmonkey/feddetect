"""The supply preflight: can a declared condition be drawn from the source at a seed?

    python design_base_observation.py --design conditions/<name>.json --seed 42 \
        [--labels data/corpora/stream20-seed42] [--output <dir>]

It reads the source labels an existing corpus recorded, then runs exactly the builder's
`plan_corpus`: the historical 10 per cent selection, the additions for the declared
percentage and seed, ownership, every client's holdings, background weights and history
counts, the arrival presentation and the supply check of both streams. It reports per
client, class and stream: holdings, history demand, stream demand, slack and feasibility;
the longest feasible prefix of the declared horizon at its window size; each client's
Benign share; the per-client arrival presentation. It draws no feature and fits nothing.
The builder runs the same `plan_corpus`
before creating any client array, so a declaration this certifies is the declaration it
builds, for that seed.

Each report carries the exact declaration and the digests of the source labels, the
export manifest and the code that computed it, so a later change cannot leave a stale
certificate looking current.

`allocate` is defined in observation_design and re-exported here.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import observation_design as od
from observation_design import allocate  # noqa: F401

ROOT = Path(__file__).resolve().parent
DEFAULT_LABELS = ROOT / 'data/corpora/stream20-seed42'
COMPUTING_CODE = ('observation_design.py', 'build_observation_data.py', 'design_base_observation.py')


def supply_report(design, seed, labels_dir=DEFAULT_LABELS, source=None):
    import build_observation_data as builder
    design = od.validate(design)
    t0 = time.time()
    labels_path = Path(labels_dir) / 'source_labels.npy'
    labels = np.load(labels_path)
    export = builder.load_export(builder.SOURCE if source is None else source)
    recorded = Path(labels_dir) / 'old_source_order.npy'
    try:
        plan, old, extra, draws, supply = builder.plan_corpus(design, labels, seed, export)
        report, feasible_error = supply['report'], None
    except od.DesignError as exc:
        # The builder stops at the first shortfall; the preflight reports every one, so
        # recompute the report without the refusal.
        old, extra, draws = builder.select_source(labels, seed, design['subset_percent'])
        plan = builder.plan_ownership(design, labels, old, extra, export['identities'], draws)
        n, K = design['num_classes'], design['clients']
        holdings = np.zeros((n, K), dtype=np.int64)
        weights, history = [], []
        for cid, entry in enumerate(plan['clients']):
            y = od.design_classes(labels[entry['source_ids']], n)
            holdings[:, cid] = np.bincount(y, minlength=n)
            weights.append({c: int(np.count_nonzero(y[:entry['nold']] == c)) for c in design['initial_classes']})
            history.append(builder.history_by_class(design, export, y, cid))
        arrivals = od.arrival_counts(design, holdings)
        supply = {'holdings': holdings, 'weights': weights, 'history': history, 'arrivals': arrivals}
        report, feasible_error = od.supply_check(design, holdings, weights, history, arrivals), str(exc)
    if recorded.exists() and not np.array_equal(np.load(recorded, mmap_mode='r'), old):
        raise od.DesignError('the historical selection does not reproduce the recorded old_source_order')
    holdings, weights, history, arrivals = (supply[k] for k in ('holdings', 'weights', 'history', 'arrivals'))
    # A refusal the builder makes is a refusal of this declaration at this seed, whatever
    # the per-client streams then say, so it makes the report infeasible. The whole report
    # is still produced, so that every shortfall is named.
    if feasible_error:
        report['feasible'] = False
    report.update({
        'declaration': design, 'seed': seed, 'subset_percent': design['subset_percent'],
        'ownership_path': plan['path'], 'builder_refusal': feasible_error,
        'selected_source_rows': int(len(old) + len(extra)),
        'excluded_validation_rows': int(len(plan['original_validation_ids']) + len(plan['additional_validation_ids'])),
        'largest_feasible_prefix': od.largest_feasible_prefix(design, holdings, weights, history, arrivals),
        'arrival_rows_over_horizon': {str(c): arr.sum(axis=0).tolist() for c, arr in arrivals.items()},
        'history_source': design['history']['source'],
        'inputs': {'labels_from': str(labels_dir), 'source_labels_sha256': builder.sha(labels_path),
                   'export': str(export['root']), 'export_identity': export['manifest']['identity'],
                   'code': {name: builder.sha(ROOT / name) for name in COMPUTING_CODE}},
        'seconds': round(time.time() - t0, 1),
    })
    for cid, entry in enumerate(report['clients']):
        entry['background_weights'] = {str(c): v for c, v in weights[cid].items()}
        entry['old_training_rows'] = int(plan['clients'][cid]['nold'])
    return report


def summary_lines(report):
    lines = [f"design {report['design']} seed {report['seed']}: "
             f"{'FEASIBLE' if report['feasible'] else 'INFEASIBLE'} at the declared horizon of {report['horizon']} windows; "
             f"longest feasible prefix {report['largest_feasible_prefix']} windows; "
             f"initial-class holdings floor {report['initial_class_holdings_floor']:,}"]
    if report.get('builder_refusal'):
        lines.append(f"  THE BUILDER REFUSES THIS DECLARATION: {report['builder_refusal']}")
    if report.get('unheld_arrivals'):
        lines.append(f"  NO CLIENT HOLDS arriving class(es) {report['unheld_arrivals']}: "
                     f"declared, and would never arrive")
    for c in report['clients']:
        short = '; '.join(f"{s['stream']} class {s.get('class')}: needs {s.get('demand')}, has {s.get('available')}"
                          if 'class' in s else f"{s['stream']}: {s['error']}" for s in c['shortfalls'])
        # `None` when the known-only stream could not be planned at all, which is an
        # ordinary outcome for an ownership that starves a client.
        benign = c['benign_share_of_window']
        share = 'not planned' if benign is None else f'{benign*100:.2f}%'
        lines.append(f"  client {c['cid']}: holdings {sum(c['holdings']):,}, history {sum(c['history']):,}, "
                     f"Benign share {share}" + (f"; SHORT {short}" if short else ''))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--design', type=Path, required=True)
    ap.add_argument('--seed', type=int, nargs='+', default=[42])
    ap.add_argument('--labels', type=Path, default=DEFAULT_LABELS,
                    help='a corpus directory holding source_labels.npy (labels do not vary with the seed)')
    ap.add_argument('--output', type=Path, default=None, help='directory for <design>-seed<n>.supply.json')
    a = ap.parse_args(argv)
    design = od.load(a.design)
    status = 0
    for seed in a.seed:
        report = supply_report(design, seed, a.labels)
        print('\n'.join(summary_lines(report)), flush=True)
        if a.output:
            a.output.mkdir(parents=True, exist_ok=True)
            (a.output / f"{design['name']}-seed{seed}.supply.json").write_text(json.dumps(report, indent=2) + '\n')
        status |= 0 if report['feasible'] else 1
    return status


if __name__ == '__main__':
    sys.exit(main())
