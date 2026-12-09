"""Client annotation ledgers and their reconciliation with the client-round records.

A client's ledger, `annotation/client_<id>_ledger.json`, maps each stream observation whose
label was revealed to its selection record (annotation.AnnotationLedger):
label, reveal round, role, use, version, region, purpose, trigger, target class, episode.
The key is the observation's index within the client, and `AnnotationLedger.add` never
re-adds an index, so every entry is one distinct acquired observation of that client.

Each client-round record `r<round>-c<client>.json` carries what the client reported that
round: `annot_total` (labels revealed in the round, client.py), `annot_<class>` (by class),
`annotr_<role>_<class>` (by role and class) and `ledger_entries` (the ledger's size after the
round, run_observation_annotated.py). `reconcile` checks all four against the ledger for
every client and round, and the final ledger against the last record and the run cap.
"""
import glob, json, os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

FIELDS = ('label', 'round', 'role', 'use', 'version', 'region', 'purpose', 'trigger', 'target', 'episode')


def load_ledger(path):
    """One client's ledger as a dict of numpy arrays, one entry per distinct observation."""
    raw = json.load(open(path))
    cols = {f: [] for f in FIELDS}
    cols['index'] = []
    for k, v in raw.items():
        cols['index'].append(int(k))
        # the loader's defaults for short entries (annotation.AnnotationLedger.__init__)
        role = str(v[2]) if len(v) > 2 else 'candidate'
        vals = (int(v[0]), int(v[1]), role, str(v[3]) if len(v) > 3 else 'train',
                int(v[4]) if len(v) > 4 else -1, int(v[5]) if len(v) > 5 else -1,
                str(v[6]) if len(v) > 6 else role, str(v[7]) if len(v) > 7 else 'routine',
                int(v[8]) if len(v) > 8 else -1, str(v[9]) if len(v) > 9 else '')
        for f, x in zip(FIELDS, vals):
            cols[f].append(x)
    out = {f: np.array(cols[f], dtype=object if f in ('role', 'use', 'purpose', 'trigger', 'episode') else np.int64)
           for f in cols}
    if len(set(out['index'].tolist())) != len(out['index']):
        raise RuntimeError(f'{path}: repeated observation index')
    return out


def empty_ledger():
    return {f: np.array([], dtype=object if f in ('role', 'use', 'purpose', 'trigger', 'episode') else np.int64)
            for f in FIELDS + ('index',)}


def ledgers(run_dir):
    """{client id: ledger arrays} for every client ledger of a run. A client that never
    revealed a label has no ledger file: `client.py` saves the ledger only inside an
    acquiring round, so `reconcile` treats a missing file as an empty ledger and records
    that the file was absent."""
    out = {}
    for p in glob.glob(str(Path(run_dir) / 'annotation' / 'client_*_ledger.json')):
        cid = int(os.path.basename(p).split('_')[1])
        out[cid] = load_ledger(p)
    return out


def client_records(run_dir):
    """{(round, client): record} for every client-round record of a run."""
    out = {}
    for p in glob.glob(str(Path(run_dir) / 'r*-c*.json')):
        rr, cc = os.path.basename(p)[1:-5].split('-c')
        out[(int(rr), int(cc))] = json.load(open(p))
    return out


def run_config(run_dir):
    return yaml.safe_load(open(Path(run_dir) / 'config.yaml'))


def reconcile(run_dir, L=None, recs=None):
    """Every client-round and final-ledger check. Returns (rows, problems): one row per client
    with its counts, and a list of human-readable mismatches with their location."""
    L = ledgers(run_dir) if L is None else L
    recs = client_records(run_dir) if recs is None else recs
    cfg = run_config(run_dir)
    cap = int(cfg['annotation']['total_budget'])
    clients = sorted({c for _, c in recs})
    rounds = sorted({r for r, _ in recs})
    rows, problems = [], []
    for cid in clients:
        led = L.get(cid)
        present = led is not None
        led = empty_ledger() if led is None else led
        by_round = Counter(led['round'].tolist())
        by_round_class = Counter(zip(led['round'].tolist(), led['label'].tolist()))
        by_round_role_class = Counter(zip(led['round'].tolist(), led['role'].tolist(), led['label'].tolist()))
        stray = sorted(set(by_round) - set(rounds))
        if stray:
            problems.append(f'client {cid}: ledger rounds without a client record {stray}')
        checked, cum, total_reported, last_entries = 0, 0, 0, None
        for r in rounds:
            m = recs.get((r, cid))
            if m is None:
                problems.append(f'client {cid} round {r}: no client record'); continue
            checked += 1
            n = by_round.get(r, 0); at = int(m.get('annot_total', 0) or 0)
            total_reported += at; cum += n
            if n != at:
                problems.append(f'client {cid} round {r}: ledger {n} against annot_total {at}')
            for k, v in m.items():
                if k.startswith('annot_') and k[6:].isdigit():
                    if by_round_class.get((r, int(k[6:])), 0) != int(v):
                        problems.append(f'client {cid} round {r}: {k} {v} against ledger {by_round_class.get((r, int(k[6:])), 0)}')
                elif k.startswith('annotr_'):
                    role, c = k[7:].rsplit('_', 1)
                    if by_round_role_class.get((r, role, int(c)), 0) != int(v):
                        problems.append(f'client {cid} round {r}: {k} {v} against ledger {by_round_role_class.get((r, role, int(c)), 0)}')
            # every class and role-class the ledger holds this round must be reported
            for (rr, c), v in by_round_class.items():
                if rr == r and int(m.get(f'annot_{c}', 0)) != v:
                    problems.append(f'client {cid} round {r}: ledger class {c} {v} unreported')
            for (rr, role, c), v in by_round_role_class.items():
                if rr == r and int(m.get(f'annotr_{role}_{c}', 0)) != v:
                    problems.append(f'client {cid} round {r}: ledger role {role} class {c} {v} unreported')
            if 'ledger_entries' in m:
                last_entries = int(m['ledger_entries'])
                if last_entries != cum:
                    problems.append(f'client {cid} round {r}: ledger_entries {last_entries} against cumulative ledger {cum}')
        final = len(led['index'])
        if final != total_reported:
            problems.append(f'client {cid}: final ledger {final} against summed annot_total {total_reported}')
        if last_entries is not None and final != last_entries:
            problems.append(f'client {cid}: final ledger {final} against last ledger_entries {last_entries}')
        if final > cap:
            problems.append(f'client {cid}: final ledger {final} exceeds the run cap {cap}')
        rows.append(dict(client=cid, ledger_file=present, client_rounds_checked=checked, final_ledger=final,
                         summed_annot_total=total_reported, last_ledger_entries=last_entries, run_cap=cap))
    return rows, problems
