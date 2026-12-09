"""
An in-process federation: several real clients over rounds against the real server round,
on synthetic Gaussian classes.

Nothing here is a stand-in for the code under test. Each client round is
`client.FlowerClient._annotation_round` itself, and each server round is
`improved_server._process_annotation_reports` itself, so the pooling, the combined alarm
rule, the confirmation tally and the publication of a shared reference are the deployed
ones. What the harness supplies is the data, the model weights and the expansion the
strategy would perform, which is the least that lets the two halves meet.

It runs in seconds and checks the lifecycle sequence end to end without a simulation.
"""
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import client as client_module
import improved_server as srv
from annotation import client_roles
from knowledge import ClientKnowledgeState
from lifecycle import StreamSettings

D = 46

# Each class sits at a single value repeated across every feature, so one hidden unit that
# sums the features separates them and the router below is exact nearest centroid. Values
# are positive because the model's hidden layers are rectified and a negative centre would
# be clipped to the same zero as every other.
CENTRE = {0: 1.0, 1: 6.0, 2: 12.0, 3: 30.0}   # class 3 is a second arriving class, past both variants of 2
VARIANT = {'a': 12.0, 'b': 20.0}      # two variants of class 2, for the within-class case


def router(known, centre=None, has_other_class=True):
    """
    Weights of the shape `model.py` builds (Flatten, Dense relu, Dense relu, Dense softmax)
    that classify by nearest centroid: neuron 0 is Other and neuron k carries the k-th
    known class. The first hidden unit sums the features, so a sample of class c reaches
    D * CENTRE[c]; the output layer scores each class by D * mu_c * (h - mu_c / 2), whose
    largest value over the known classes is the nearest centre.

    `has_other_class` False is the head without an Other output: every
    neuron carries a class in learning order, so routing
    never returns -1 and the region set is the confirmed classes alone.
    """
    centre = centre or CENTRE
    known = list(known)
    offset = 1 if has_other_class else 0
    W1 = np.zeros((D, 50), np.float32); W1[:, 0] = 1.0
    W2 = np.eye(50, 25, dtype=np.float32)
    W3 = np.zeros((25, len(known) + offset), np.float32)
    b3 = np.zeros(len(known) + offset, np.float32)
    for i, c in enumerate(known):
        mu = float(centre[c])
        W3[0, i + offset] = mu
        b3[i + offset] = -0.5 * D * mu * mu
    return [W1, np.zeros(50, np.float32), W2, np.zeros(25, np.float32), W3, b3]


def samples(rng, per_class, spread=0.35, variant='a'):
    """One client's pool: `per_class` samples of each class, class 2 at its site's variant.

    `spread` is one standard deviation for every class, or a mapping from class to its own.
    A per-class spread is what a split-routing case needs: the arriving class straddles a
    decision boundary while the background classes stay where they were.
    """
    parts, labels = [], []
    for c, n in sorted(per_class.items()):
        mu = VARIANT[variant] if c == 2 else CENTRE[c]
        sd = float(spread[c]) if isinstance(spread, dict) else float(spread)
        parts.append(rng.normal(mu, sd, size=(n, D)))
        labels.append(np.full(n, c, dtype=np.int64))
    X = np.concatenate(parts).astype(np.float32)
    y = np.concatenate(labels)
    order = rng.permutation(len(y))
    return X[order], y[order]


class Model:
    def __init__(self, weights):
        self._w = weights

    def get_weights(self):
        return [w.copy() for w in self._w]


class Site:
    """One client: its data, its knowledge state and the stub `_annotation_round` runs on."""

    def __init__(self, cid, X, y, known, seed, centre=None, has_other_class=True):
        self.cid = cid
        self.X_all = X
        self.y_all = y
        self.random_seed = seed
        self.has_other_class = bool(has_other_class)
        self.knowledge_state = ClientKnowledgeState(list(known), dataset_num_classes=8,
                                                    has_other_class=self.has_other_class)
        self.model = Model(router(known, centre, self.has_other_class))
        self.client_logger = logging.getLogger('harness-client')
        self.client_logger.addHandler(logging.NullHandler())
        self.client_logger.propagate = False
        self.centre = centre

    def expand(self, cls):
        """What the strategy does at a confirmation: a neuron for the class, at every site."""
        self.knowledge_state.add_confirmed_threat(int(cls))
        known = list(self.knowledge_state.trained_specific_classes)
        self.model = Model(router(known, self.centre, self.has_other_class))


class Federation:
    """
    The rounds. Every client reports, the server pools and decides, and what the server
    confirms is expanded at every site before the next round, as the strategy would.
    """

    def __init__(self, state_dir, sites, acfg, scfg, initial, seed=42, keep_arrays=False):
        self.state_dir = str(state_dir)
        os.makedirs(self.state_dir, exist_ok=True)
        self.sites = sites
        self.acfg = dict(acfg)
        self.scfg = dict(scfg)
        self.initial = [int(c) for c in initial]
        self.seed = seed
        self.known = list(initial)
        self.metrics = {}            # (server_round, cid) -> the client's metrics
        self.fitted = {}             # (server_round, cid) -> rows the client returned for fitting
        self.known_at = {}           # server_round -> the classes confirmed when it ran
        # The last round's fitting arrays, for a test that has to fit and aggregate them
        # rather than count them. Off by default: they are the size of the partition.
        self.keep_arrays = bool(keep_arrays)
        self.arrays = {}             # cid -> (x, y) of the most recent round
        self.server = {}             # server_round -> the server's metrics
        self.confirmed = {}          # class -> the round the federation confirmed it
        # server_round -> the classes eligible for confirmation that round, recorded and
        # not expanded when `annotation.adaptation` is `disabled` (the non-adaptive
        # reference)
        self.would_confirm = {}
        self._reset_server()

    def _reset_server(self):
        srv._server_logger = logging.getLogger('harness-server')
        srv._server_logger.addHandler(logging.NullHandler())
        srv._server_logger.propagate = False
        srv._annotation_enabled = True
        srv._annotation_state_dir = self.state_dir
        srv._annotation_cfg = dict(self.acfg)
        srv._annotation_stream = dict(self.scfg)
        srv._annotation_open = False
        srv._annotation_counts = {}
        srv._annotation_started = False
        srv._eligible_pending = {}
        srv._confirmed_round = {}
        srv._pending_fit_reports = []
        srv._alarm_regions_last = []
        srv._alarm_regions_round = -1
        srv._client_knowledge_state = ClientKnowledgeState(
            list(self.initial), dataset_num_classes=8,
            has_other_class=all(getattr(s, 'has_other_class', True) for s in self.sites))

    def fit_config(self, learning):
        return {'annotation_cfg': json.dumps(self.acfg), 'annotation_stream': json.dumps(self.scfg),
                'initial_classes': json.dumps(self.initial),
                'annotation_learning_classes': json.dumps(sorted(learning)),
                'annotation_open': 'True' if srv._annotation_open else 'False',
                # Federation alerts from either branch reach clients in the next round.
                'annotation_alarm_regions': json.dumps(list(getattr(srv, '_alarm_regions_last', []))),
                'annotation_alarm_regions_round': int(getattr(srv, '_alarm_regions_round', -1)),
                'annotation_state_dir': self.state_dir}

    def round(self, server_round):
        learning = srv._learning_classes(server_round)
        cfg = self.fit_config(learning)
        reports = []
        # the classes confirmed when this round ran, so a later reading of its fitting set
        # is not backdated by classes the federation confirmed afterwards
        self.known_at[server_round] = list(self.known)
        for site in self.sites:
            xx, yy, m = client_module.FlowerClient._annotation_round(
                site, cfg, server_round, list(self.known))
            # what the client would return to the strategy: the aggregation weight is this
            # count and not a status field, which is what a heterogeneous case has to check
            self.fitted[(server_round, site.cid)] = (len(xx), len(yy))
            if self.keep_arrays:
                self.arrays[site.cid] = (np.asarray(xx), np.asarray(yy))
            self.metrics[(server_round, site.cid)] = m
            reports.append(m)
        srv._pending_fit_reports = [dict(m) for m in reports]
        metrics, to_confirm = srv._process_annotation_reports(server_round)
        self.server[server_round] = metrics
        if str(self.acfg.get('adaptation', 'enabled')) == 'disabled':
            # what the runner does for the non-adaptive reference: the full eligible set
            # is a diagnostic record, and no neuron is appended anywhere
            self.would_confirm[server_round] = [int(c) for c in str(metrics.get('ann_eligible', '')).split(',') if c]
            to_confirm = []
        for cls in to_confirm:
            # the coordinated expansion: a neuron at every site and the class in the
            # federation's knowledge, which is what makes it a confirmed class
            self.confirmed[int(cls)] = int(server_round)
            srv._confirmed_round[int(cls)] = int(server_round)
            srv._client_knowledge_state.add_confirmed_threat(int(cls))
            for site in self.sites:
                site.expand(int(cls))
            self.known = list(srv._client_knowledge_state.trained_specific_classes)
        return metrics, to_confirm

    def run(self, rounds):
        for r in range(1, rounds + 1):
            self.round(r)
        return self

    # ---- reading the run back
    def client(self, cid, server_round):
        return self.metrics.get((server_round, cid), {})

    def rounds_where(self, cid, key, value=1):
        return [r for (r, c) in sorted(self.metrics) if c == cid
                and self.metrics[(r, c)].get(key) == value]

    def first(self, cid, key, value=1):
        got = self.rounds_where(cid, key, value)
        return got[0] if got else None

    def state(self, cid):
        with open(os.path.join(self.state_dir, f'client_{cid}_state.json')) as fh:
            return json.load(fh)

    def ledger(self, cid):
        from annotation import AnnotationLedger
        return AnnotationLedger(os.path.join(self.state_dir, f'client_{cid}_ledger.json'))

    def published(self, cls):
        path = os.path.join(self.state_dir, f'shared_reference_{int(cls)}.json')
        if not os.path.isfile(path):
            return None
        with open(path) as fh:
            return json.load(fh)


def build(tmp_path, plans, acfg, scfg, initial=(0, 1), seed=42, per_class=None, centre=None,
          has_other_class=True, keep_arrays=False):
    """
    A federation from one plan per site: `{'variant': 'a'|'b'}` for which variant of the
    arriving class the site receives. The stream itself is `client_roles`, the same
    function the run uses, resolved per client through `StreamSettings.for_client`, so a
    concentrated arrival is built here exactly as a case configuration builds it.
    """
    per_class = per_class or {0: 6000, 1: 3000, 2: 3000}
    stream = StreamSettings.from_config(scfg)
    sites = []
    for cid, plan in enumerate(plans):
        rng = np.random.default_rng(1000 + cid)
        # `per_class` may be one pool for the federation or one per site, which is what a
        # heterogeneous case needs: abundant, scarce and absent sites differ in how much of
        # the arriving class their partition holds, not only in what their stream presents.
        pool = plan.get('per_class', per_class[cid] if isinstance(per_class, list) else per_class)
        X, y = samples(rng, pool, spread=plan.get('spread', 0.35),
                       variant=plan.get('variant', 'a'))
        _, _, initial_c = stream.for_client(cid, list(initial))
        sites.append(Site(cid, X, y, initial_c, seed, centre=centre,
                          has_other_class=has_other_class))
    return Federation(tmp_path, sites, acfg, scfg, initial, seed, keep_arrays=keep_arrays)


def windows_of(site, scfg, stream_fraction, seed, initial):
    """The stream one site will see, for a test that wants to know what arrives when."""
    stream = StreamSettings.from_config(scfg)
    arrivals, mixture, initial_c = stream.for_client(site.cid, list(initial))
    return client_roles(site.y_all, site.cid, seed, initial_c, arrivals, mixture,
                        int(scfg['monitoring_rounds']), int(scfg['window_size']), stream_fraction)
