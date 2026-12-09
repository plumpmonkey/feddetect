"""
The per-round discovery lifecycle of one client, separated from the Flower client so it
can be exercised without Flower or Ray.

What stays in client.py: loading and saving the ledger, the backlog, the detector
version and the client state; the metrics dictionary the server reads; the log lines.
Everything here takes arrays, a ledger and a state dictionary and returns results, so a
test can drive it directly.

The run persists the measurements at the end of this file because nothing can recover
them once the round ends.

The reads of a stream label are the ledger's `add` calls in client.py and the scores
on held-out data, which train nothing: `recognition_recall` reads them through the
classifier and `heldout_flagged` through the detector, and neither result reaches anything
the system decides. A draw's target class is recorded at selection, from the classifier's
prediction or the region it was drawn from, never from the label the draw goes on to
reveal.
"""

import copy
import json

from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple, Union

import numpy as np

from annotation import (AnnotationLedger, DetectorVersion, ReferenceRevision, ReferenceStats,
                        SharedReference,
                        eligible_audit_mask, median_gamma, null_statistics,
                        provisional_baseline, rate_supported, region_statistics, region_z,
                        regions_needing_refresh, route_numpy, select_for_annotation,
                        two_proportion_z)
import regional_evidence as rev


# ----------------------------------------------------------------------------- settings
# Gate 3's population: the annotated events a candidate reference is required to keep
# flagging. `unconfirmed`, the default, leaves out the federation's confirmed classes, so a
# candidate is not refused for recognising a confirmed family it holds no reference for,
# while a labelled class that is still unconfirmed stays in the population.
# `unrepresented` includes every labelled class the candidate does not represent,
# confirmed or not.
GATE3_POPULATIONS = ('unrepresented', 'unconfirmed')


@dataclass
class LifecycleSettings:
    """The `annotation:` block of the configuration, less the stream."""

    budget_per_client: int = 100
    total_budget: int = 1000
    fpr: float = 0.01
    shrink: float = 0.05
    pool_factor: int = 3
    stream_fraction: float = 0.3
    audit_draw: int = 20              # the draw sizes of the allocator
    learning_draw: int = 20
    val_draw: int = 10
    region_draw: int = 20
    investigation_cap: int = 60
    min_local_val: int = 10           # local validation labels gate 2 needs to be evaluable
    exception_rounds: int = 2         # consecutive qualifying windows that open an exception
    moment_batch: int = 30            # samples a moment report must add before release
    arm: str = 'local'                # 'local' builds only from own labels; 'shared' also adopts published references
    benign_class: int = 0             # never pooled: it describes a site's own normal traffic
    validation_trigger: str = 'routine'   # 'routine' measures, 'exception' is what a deployment runs
    evidence_mode: bool = True
    validation_share: float = 0.2
    calibration_share: float = 0.2
    min_region_audit: int = 15
    region_cal_target: int = 50
    mmd_subsample: int = 2500
    min_region: int = 25
    null_windows: int = 30
    mixture_alpha: float = 50.0
    min_version_samples: int = 30
    version_new_class_max_flag: float = 0.2
    version_retain_min: float = 0.8
    version_fpr_tolerance: float = 2.0
    update_check_interval: int = 2
    class_cov_lambda: float = 0.5
    new_class_repeat: int = 1
    arriving_stream_fraction: Optional[float] = None
    post_discovery_budget_per_client: int = 0
    post_discovery_drain_rounds: int = 0
    label_release_lag: int = 0
    # Procedure version 2, the regional tests: present when the configuration carries an
    # `annotation.evidence` block, None for version 1's bootstrap nulls.
    evidence: Optional[rev.EvidenceSettings] = None
    gate3_population: str = 'unconfirmed'       # one of GATE3_POPULATIONS

    @property
    def regional_tests(self) -> bool:
        return self.evidence is not None

    @classmethod
    def from_config(cls, acfg: Dict) -> "LifecycleSettings":
        acfg = dict(acfg or {})
        for key in ('post_discovery_budget_per_client', 'post_discovery_drain_rounds', 'label_release_lag'):
            value = acfg.get(key, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f'annotation.{key} must be a nonnegative integer')
        if 'budget_split' in acfg:
            raise ValueError(
                "annotation.budget_split is not supported: the allocator is set by "
                "audit_draw, learning_draw, val_draw, region_draw and investigation_cap. "
                "It is not ignored, because the allocation the run would use is not the "
                "allocation the configuration asks for.")
        gate3_population = str(acfg.get('gate3_population', 'unconfirmed'))
        if gate3_population not in GATE3_POPULATIONS:
            raise ValueError(f'annotation.gate3_population must be one of {GATE3_POPULATIONS}, '
                             f'not {gate3_population!r}')
        return cls(
            budget_per_client=int(acfg.get('budget_per_client', 100)),
            total_budget=int(acfg.get('total_budget', 1000)),
            fpr=float(acfg.get('fpr', 0.01)),
            shrink=float(acfg.get('shrink', 0.05)),
            pool_factor=int(acfg.get('pool_factor', 3)),
            stream_fraction=float(acfg.get('stream_fraction', 0.3)),
            audit_draw=int(acfg.get('audit_draw', 20)),
            learning_draw=int(acfg.get('learning_draw', 20)),
            val_draw=int(acfg.get('val_draw', 10)),
            region_draw=int(acfg.get('region_draw', 20)),
            investigation_cap=int(acfg.get('investigation_cap', 60)),
            min_local_val=int(acfg.get('min_local_val', 10)),
            exception_rounds=int(acfg.get('exception_rounds', 2)),
            moment_batch=int(acfg.get('moment_batch', 30)),
            arm=str(acfg.get('arm', 'local')),
            benign_class=int(acfg.get('benign_class', 0)),
            validation_trigger=str(acfg.get('validation_trigger', 'routine')),
            evidence_mode=str(acfg.get('evidence_mode', 'on')).lower() in ('on', 'true', '1', 'yes'),
            validation_share=float(acfg.get('validation_share', 0.2)),
            calibration_share=float(acfg.get('calibration_share', 0.2)),
            min_region_audit=int(acfg.get('min_region_audit', 15)),
            region_cal_target=int(acfg.get('region_cal_target', 50)),
            mmd_subsample=int(acfg.get('mmd_subsample', 2500)),
            min_region=int(acfg.get('min_region', 25)),
            null_windows=int(acfg.get('null_windows', 30)),
            mixture_alpha=float(acfg.get('mixture_alpha', 50.0)),
            min_version_samples=int(acfg.get('min_version_samples', 30)),
            version_new_class_max_flag=float(acfg.get('version_new_class_max_flag', 0.2)),
            version_retain_min=float(acfg.get('version_retain_min', 0.8)),
            version_fpr_tolerance=float(acfg.get('version_fpr_tolerance', 2.0)),
            update_check_interval=int(acfg.get('update_check_interval', 2)),
            class_cov_lambda=float(acfg.get('class_cov_lambda', 0.5)),
            new_class_repeat=max(1, int(acfg.get('new_class_repeat', 1))),
            arriving_stream_fraction=acfg.get('arriving_stream_fraction'),
            post_discovery_budget_per_client=acfg.get('post_discovery_budget_per_client', 0),
            post_discovery_drain_rounds=acfg.get('post_discovery_drain_rounds', 0),
            label_release_lag=acfg.get('label_release_lag', 0),
            evidence=rev.EvidenceSettings.from_config(acfg) if 'evidence' in acfg else None,
            gate3_population=gate3_population,
        )


@dataclass
class StreamSettings:
    """The `annotation.stream:` block: the monitoring stream this client will see."""

    window_size: int = 2000
    monitoring_rounds: int = 20
    initial_training_rounds: int = 3
    arrivals: Dict[int, Dict[int, float]] = field(default_factory=dict)
    mixture: Dict[int, Dict[int, float]] = field(default_factory=dict)
    clients: Dict[int, Dict] = field(default_factory=dict)   # per-client overrides
    arrival_totals: Dict[int, int] = field(default_factory=dict)
    post_stream_rounds: int = 0

    @classmethod
    def from_config(cls, scfg: Dict) -> "StreamSettings":
        scfg = dict(scfg or {})
        tail = scfg.get('post_stream_rounds', 0)
        if type(tail) is not int or tail < 0:
            raise ValueError('stream.post_stream_rounds must be a nonnegative integer')
        return cls(
            window_size=int(scfg.get('window_size', 2000)),
            monitoring_rounds=int(scfg.get('monitoring_rounds', 20)),
            initial_training_rounds=int(scfg.get('initial_training_rounds', 3)),
            arrivals={int(m): {int(c): float(p) for c, p in d.items()}
                      for m, d in scfg.get('arrivals', {}).items()},
            mixture={int(m): {int(c): float(p) for c, p in d.items()}
                     for m, d in scfg.get('mixture', {}).items()},
            clients=cls._client_overrides(scfg.get('clients', {}) or {}),
            arrival_totals={int(c): n for c, n in (scfg.get('arrival_totals') or {}).items()},
            post_stream_rounds=tail,
        )

    def role_options(self, arriving_fraction=None):
        return {'arriving_fraction': arriving_fraction, 'arrival_totals': self.arrival_totals}

    # what a per-client entry may carry. A misspelt key would otherwise be dropped in
    # silence and the client would run the scenario's own stream, which is a different case
    CLIENT_KEYS = ('arrivals', 'mixture', 'initial_classes')

    @staticmethod
    def _client_overrides(raw: Dict) -> Dict[int, Dict]:
        out = {}
        for cid, d in raw.items():
            entry = dict(d or {})
            unknown = sorted(set(entry) - set(StreamSettings.CLIENT_KEYS))
            if unknown:
                raise ValueError(
                    f"annotation.stream.clients[{cid}] carries {unknown}, which the stream "
                    f"builder does not read. A per-client entry may set "
                    f"{list(StreamSettings.CLIENT_KEYS)}; anything else would be ignored and "
                    f"the client would run the scenario's own stream instead of the case's.")
            out[int(cid)] = entry
        return out

    def validate(self, num_clients: int) -> None:
        """Every per-client entry names a client this run has. An entry for a client that
        does not exist is a case that will not run as written."""
        stray = sorted(cid for cid in self.clients if not 0 <= int(cid) < int(num_clients))
        if stray:
            raise ValueError(
                f"annotation.stream.clients names {stray}, and this run has {num_clients} "
                f"clients (0 to {int(num_clients) - 1}); those entries would never be read.")

    def for_client(self, cid: int, initial_classes: List[int]) -> Tuple[Dict, Dict, List[int]]:
        """
        The stream one client sees: its arrivals, its mixture and the classes it holds
        historically. A scenario that names no client gives every client the same stream,
        which is what the stratified scenarios do.

        An override can give a class to one client and not the others, give each client its
        own share, or take a class out of a site's initial data and let it arrive later,
        which moves that class out of the site's fitting, calibration and validation
        rows and into its stream and held-out pool. An override replaces the scenario's
        setting for that key rather than merging into it, so a client's arrivals are exactly
        what its entry says.
        """
        over = self.clients.get(int(cid), {}) or {}
        arrivals = ({int(m): {int(c): float(p) for c, p in d.items()}
                     for m, d in (over['arrivals'] or {}).items()}
                    if 'arrivals' in over else {m: dict(d) for m, d in self.arrivals.items()})
        mixture = ({int(m): {int(c): float(p) for c, p in d.items()}
                    for m, d in (over['mixture'] or {}).items()}
                   if 'mixture' in over else {m: dict(d) for m, d in self.mixture.items()})
        initial = ([int(c) for c in over['initial_classes']] if 'initial_classes' in over
                   else [int(c) for c in initial_classes])
        return arrivals, mixture, initial

    def monitoring_round(self, server_round: int) -> int:
        """The monitoring clock. Below 1 during initial training."""
        return int(server_round) - int(self.initial_training_rounds)


def roles_config(cfg) -> Optional[Dict]:
    """
    The role parameters `prepare_dataset` needs to build every client's stream the way the
    client will, or None when the lifecycle is off.

    One builder, used for the run and by `prepare_data.py`, so both build the same
    streams. Accepts a plain mapping or an OmegaConf node, such as a run's saved
    `config.yaml`.
    """
    ann = cfg.get('annotation', {}) or {}
    ref = cfg.get('reference', {}) or {}
    # the aligned supervised reference runs with the lifecycle off and the roles on: its
    # scaler and its training pool are built from the same roles the method's clients
    # build, from the same `annotation.stream` block
    if not ann.get('enabled', False) and not ref.get('enabled', False):
        return None
    st = ann.get('stream', {}) or {}
    return {
        'seed': int(cfg['random_seed']),
        'initial': [int(c) for c in cfg['config_fit']['adaptive_fedavg']['initial_selected_classes']],
        'arrivals': {int(m): {int(c): float(p) for c, p in d.items()}
                     for m, d in (st.get('arrivals', {}) or {}).items()},
        'mixture': {int(m): {int(c): float(p) for c, p in d.items()}
                    for m, d in (st.get('mixture', {}) or {}).items()},
        'monitoring_rounds': int(st.get('monitoring_rounds', 20)),
        'window_size': int(st.get('window_size', 2000)),
        'fraction': float(ann.get('stream_fraction', 0.3)),
        **({'arriving_fraction': ann['arriving_stream_fraction']}
           if ann.get('arriving_stream_fraction') is not None else {}),
        **({'arrival_totals': dict(st['arrival_totals'])} if st.get('arrival_totals') else {}),
        # per-client streams: a site can take its own share, or hold one
        # class fewer, and both change which rows are its historical rows
        'clients': StreamSettings._client_overrides(st.get('clients', {}) or {}),
    }


REFERENCE_POOLS = ('fitting_and_stream', 'partition_minus_evaluation', 'partition_minus_calval', 'partition',
                   'stream_released')
REFERENCE_SCALERS = ('historical_fitting', 'training_rows')


def released_windows(windows: Dict[int, object], server_round: int, initial_training_rounds: int = 3,
                     release_lag: int = 1) -> List[int]:
    """
    The monitoring windows whose labels the chronological stream control may train on at
    `server_round`. Window m is
    presented in server round m + initial_training_rounds, the method's clock
    (StreamSettings.monitoring_round); its rows become trainable `release_lag` rounds
    later, the hand-off by which a label revealed in round r enables training from r + 1.
    With lag 0 the window presented this round is trainable this round, which is what the
    method does with a known class's labels and never with a new class's.
    """
    if int(release_lag) < 0:
        raise ValueError(f'release_lag must be 0 or more, got {release_lag}')
    latest = int(server_round) - int(initial_training_rounds) - int(release_lag)
    return sorted(int(m) for m in windows if int(m) <= latest)


def reference_training_pool(roles: Dict, pool: str = 'partition_minus_evaluation', server_round: Optional[int] = None,
                            initial_training_rounds: int = 3, release_lag: int = 1):
    """
    The rows the aligned supervised reference trains on at one client, every one labelled
    from round 1 unless the pool is chronological. Five declared pools:

    `partition_minus_evaluation`, the declared reference: every row of the partition
    except the ones both arms keep out of training, the calibration and validation rows of
    the initial classes and the held-out rows of the arriving classes. Every class of the
    partition is in it, which is what a fully supervised reference needs.

    `partition_minus_calval`: `partition_minus_evaluation` plus the held-out rows of the
    arriving classes, so the difference between the two is exactly the held-out
    reservation. The calibration and validation rows stay out.

    `partition`: every row of the client's training partition, the conventional FedAvg
    pool. Nothing is excluded by role; the client's validation split and the federation
    test set are not in the partition.

    `fitting_and_stream`: the historical fitting rows of the initial classes plus every
    stream window row, all labelled from round 1: supervision on the complete stream with
    labels available in advance. It holds only the classes that arrive, so it is a
    bounded-access comparator and not the supervised reference, and it is a diagnostic,
    not a bound on the chronological control.

    `stream_released`: the chronological stream control. At
    `server_round` the pool is the historical fitting rows plus the rows of every window
    the method has been presented `release_lag` or more rounds earlier
    (`released_windows`), every one of them labelled. No future window row enters it. It
    needs `server_round`; the window clock is `initial_training_rounds`, the method's.

    Returns the sorted indices and the counts excluded by role (zero where the pool keeps
    that role); raises if a pool overlaps a role it excludes.
    """
    if pool not in REFERENCE_POOLS:
        raise ValueError(f"reference.training_pool must be one of {REFERENCE_POOLS}, got {pool!r}")
    cal = np.asarray(roles['cal_idx'], dtype=np.int64)
    val = np.asarray(roles['val_idx'], dtype=np.int64)
    held = [np.asarray(v, dtype=np.int64) for v in (roles.get('heldout') or {}).values()]
    keeps_heldout = pool in ('partition_minus_calval', 'partition')
    keeps_calval = pool == 'partition'
    parts = ([] if keeps_calval else [cal, val]) + ([] if keeps_heldout else held)
    excluded_idx = np.concatenate(parts) if parts else np.empty(0, np.int64)
    if pool in ('fitting_and_stream', 'stream_released'):
        if pool == 'stream_released':
            if server_round is None:
                raise ValueError("pool 'stream_released' is chronological and needs server_round")
            released = released_windows(roles['windows'], int(server_round), int(initial_training_rounds), int(release_lag))
            windows = [np.asarray(roles['windows'][m], dtype=np.int64) for m in released]
        else:
            windows = [np.asarray(idx, dtype=np.int64) for _, idx in sorted(roles['windows'].items())]
        parts = [np.asarray(roles['fit_idx'], dtype=np.int64)] + windows
        idx = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
    else:
        if 'n' not in roles:
            raise ValueError(f"pool {pool!r} needs roles['n'], the partition's row count")
        idx = np.setdiff1d(np.arange(int(roles['n']), dtype=np.int64), excluded_idx)
    overlap = np.intersect1d(idx, excluded_idx)
    if overlap.size:
        raise ValueError(f"reference pool {pool!r} overlaps an excluded role on {overlap.size} rows")
    excluded = {'calibration': 0 if keeps_calval else int(len(cal)),
                'validation': 0 if keeps_calval else int(len(val)),
                'heldout': 0 if keeps_heldout else int(sum(len(h) for h in held))}
    return idx, excluded


def validate_reference(cfg) -> Optional[Dict]:
    """
    The settings an aligned supervised reference run must carry, checked at the start of
    the run: FedAvg mode, the lifecycle off, a
    declared scaler, a declared training pool, the stream block the roles are built from,
    and rounds equal to the stream's horizon unless `reference.training_rounds` declares
    the duration. Returns the reference settings, or None where the run is not a reference.
    """
    ref = cfg.get('reference', {}) or {}
    if not ref.get('enabled', False):
        return None
    ann = cfg.get('annotation', {}) or {}
    pre = cfg.get('preprocessing', {}) or {}
    problems = []
    if str(cfg.get('simulation_mode', '')) != 'FedAvg':
        problems.append("simulation_mode must be 'FedAvg'")
    if ann.get('enabled', False):
        problems.append('annotation.enabled must be false: the reference has no detector')
    scaler = str(pre.get('scaler_fit', 'all'))
    if scaler not in REFERENCE_SCALERS:
        problems.append(f"preprocessing.scaler_fit must be one of {REFERENCE_SCALERS}")
    pool = str(ref.get('training_pool', 'partition_minus_evaluation'))
    if pool not in REFERENCE_POOLS:
        problems.append(f'reference.training_pool must be one of {REFERENCE_POOLS}')
    st = ann.get('stream', {}) or {}
    training_rounds = ref.get('training_rounds', None)
    release_lag = ref.get('release_lag', 1)
    release_lag = 1 if release_lag is None else int(release_lag)
    if release_lag < 0:
        problems.append(f'reference.release_lag {release_lag} must be 0 or more')
    if not st:
        problems.append('annotation.stream must be present: the roles are built from it')
    else:
        # the roles are a function of the stream's horizon, whatever the run's duration; the
        # duration is the horizon unless `reference.training_rounds` declares a shorter one
        t0 = int(st.get('initial_training_rounds', 3))
        m = int(st.get('monitoring_rounds', 20))
        horizon = t0 + m + StreamSettings.from_config(st).post_stream_rounds
        if training_rounds is None:
            if int(cfg.get('num_rounds', 0)) != horizon:
                problems.append(f'num_rounds {cfg.get("num_rounds")} must equal initial_training_rounds {t0} + monitoring_rounds {m}')
        else:
            training_rounds = int(training_rounds)
            if not 0 < training_rounds <= horizon:
                problems.append(f'reference.training_rounds {training_rounds} must lie in 1..{horizon}, the stream horizon')
            if int(cfg.get('num_rounds', 0)) != training_rounds:
                problems.append(f'num_rounds {cfg.get("num_rounds")} must equal reference.training_rounds {training_rounds}')
    if problems:
        raise ValueError('reference run refused: ' + '; '.join(problems))
    return {'enabled': True, 'training_pool': pool, 'scaler_fit': scaler,
            'training_rounds': training_rounds, 'release_lag': release_lag,
            'initial_classes': [int(c) for c in cfg['config_fit']['adaptive_fedavg']['initial_selected_classes']],
            'stream_fraction': float(ann.get('stream_fraction', 0.3)),
            **({'arriving_stream_fraction': ann['arriving_stream_fraction']}
               if ann.get('arriving_stream_fraction') is not None else {})}


def stream_of(roles: Dict) -> "StreamSettings":
    """The stream settings a roles configuration describes, for resolving one client."""
    return StreamSettings(monitoring_rounds=int(roles['monitoring_rounds']),
                          window_size=int(roles['window_size']),
                          arrivals=roles['arrivals'], mixture=roles['mixture'],
                          clients=roles.get('clients') or {},
                          arrival_totals=roles.get('arrival_totals') or {})


# ----------------------------------------------------------------------------- baselines
def audit_pool(ledger: AnnotationLedger, version: DetectorVersion) -> np.ndarray:
    """
    Audit-role labels not reserved for validation whose label is a class the version
    already knows: uniform draws from past windows, eligible to define normal behaviour,
    misrouted known-class samples included, unconfirmed novelty excluded.
    Routing and scoring of these samples never read the label.
    """
    idx, lab, roles, uses = ledger.indices(), ledger.labels(), ledger.roles(), ledger.uses()
    if len(idx) == 0:
        return np.empty(0, dtype=np.int64)
    return idx[eligible_audit_mask(roles, uses, lab, list(version.known),
                                   ledger.versions(), int(version.number),
                                   ledger.regions(), getattr(version, 'inherits', {}))]


def refresh_provisional_baselines(version: DetectorVersion, feats: np.ndarray,
                                  ledger: AnnotationLedger, min_region_audit: int,
                                  blocked: Optional[Iterable[int]] = None) -> List[int]:
    """
    Give every region without rate support a provisional baseline from the audit labels
    the version's frozen model routes there, where enough exist. Updates the version's
    null in place and returns the regions changed.

    A region whose watch is blocked builds none: the first qualifying window of an
    exception blocks both the creation of a baseline and the promotion of an existing one,
    because a baseline built while the region is flagging at that rate would
    record the wrong behaviour as normal.
    """
    stop = {int(r) for r in (blocked or [])}
    pool = audit_pool(ledger, version)
    if len(pool) == 0:
        return []
    if version.regional_tests:
        return _refresh_support_v2(version, feats, pool, stop)
    reg = version.route(feats[pool])
    flg = version.ref.score(feats[pool]) >= version.ref.threshold
    counts = {int(r): int((reg == r).sum()) for r in np.unique(reg)}
    changed = []
    for r in [r for r in regions_needing_refresh(version.null, counts, min_region_audit)
              if int(r) not in stop]:
        pb = provisional_baseline(flg[reg == r], min_region_audit)
        if pb is not None:
            version.null.setdefault(r, {'n': 0, 'mu_rate': float('nan'), 'sd_rate': float('nan'),
                                        'mu_mmd': float('nan'), 'sd_mmd': float('nan')}).update(pb)
            changed.append(r)
    return changed


def _refresh_support_v2(version: DetectorVersion, feats: np.ndarray, pool: np.ndarray,
                        stop: set) -> List[int]:
    """
    Procedure version 2. A region whose historical rows of half B do not support both
    statistics takes the eligible acquired calibration labels of half B that the version
    routes there, flagged at the version's threshold, as added calibration rows. The set
    is recomputed from the whole eligible pool, so it only grows within a version, and a
    blocked region takes none. Before any label exists, which is the whole of a known-only
    run and of a method run before its first alarm, this changes nothing.
    """
    pool_b = pool[rev.in_half_b(pool)]
    if not len(pool_b):
        return []
    reg = version.route(feats[pool_b])
    flg = version.ref.score(feats[pool_b]) >= version.ref.threshold
    changed = []
    for r, entry in version.null.items():
        if int(r) in stop or 'N' not in entry:
            continue
        if int(entry['N']) >= int(entry['rate_min']) and int(entry['M']) >= int(entry['mmd_min']):
            continue                                # the history supports both statistics
        here = reg == int(r)
        count = int(here.sum())
        if count == 0 or count <= int(entry.get('cal_n', 0)):
            continue
        entry.update({'provisional': True, 'cal_n': count, 'cal_flags': int(flg[here].sum()),
                      'aug_rows': [int(i) for i in pool_b[here]]})
        changed.append(int(r))
    return changed


def fully_supported(entry: Dict[str, object]) -> bool:
    """Whether a region's calibration supports every statistic the version monitors it
    with: the rate null under version 1, the rate and MMD evidence under version 2. The
    regional calibration draw serves a region until it does."""
    if 'N' in entry:
        support = rev.effective_support(entry)
        return bool(support[3] and support[4])
    return rate_supported(entry)


# ----------------------------------------------------------------------------- versions
def initial_revisions(classes: List[int]) -> Dict[int, ReferenceRevision]:
    """Version 0's references: the initial classes from this client's own historical rows."""
    return {int(c): ReferenceRevision(int(c), 'historical', 0) for c in classes}


def _same_array(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.array_equal(a, b))


def revised_classes(previous: Optional[DetectorVersion], candidate: ReferenceStats) -> List[int]:
    """
    The classes whose reference the candidate changes. A candidate is built by refitting,
    so a class the version already held can come back with a different mean or covariance
    once more of its labels have arrived; that is a new reference for the class and must
    be a new revision, or a rollback cannot tell the accepted reference from the one that
    replaced it.

    A change to the tied precision changes every class's distance, so every class the
    candidate holds is revised.
    """
    if previous is None:
        return [int(c) for c in candidate.classes]
    prev = previous.ref
    tied_changed = not _same_array(prev.precision, candidate.precision)
    out = []
    for c in candidate.classes:
        c = int(c)
        if tied_changed or c not in prev.means:
            out.append(c)
        elif not _same_array(prev.means[c], candidate.means[c]):
            out.append(c)
        elif not _same_array(prev.class_precision.get(c), candidate.class_precision.get(c)):
            out.append(c)
    return out


def carry_revisions(previous: Optional[DetectorVersion], revised: List[int], number: int,
                    source: str = 'local', published_round: Optional[int] = None,
                    sources: Optional[Dict[int, str]] = None) -> Dict[int, ReferenceRevision]:
    """
    The revisions of a candidate version. A reference the candidate leaves alone keeps the
    revision it had, so a class carried unchanged keeps one identity across versions. Every
    class in `revised` gets a new revision introduced at this version number, taking its
    source from `sources` where the caller names one and from `source` otherwise.
    """
    out = dict(previous.revisions) if previous is not None else {}
    for c in revised:
        c = int(c)
        out[c] = ReferenceRevision(c, (sources or {}).get(c, source), int(number), published_round)
    return out


def revisions_for(version: Optional[DetectorVersion], candidate: ReferenceStats, number: int,
                  initial_classes: List[int], replaced_local: Iterable[int] = (),
                  replaced_shared: Optional[Dict[int, int]] = None) -> Dict[int, ReferenceRevision]:
    """
    The revisions of an accepted version.

    Every class whose reference parameters moved takes a new revision at this number. A
    class the candidate carries keeps the source, and for a shared reference the
    publication round, of the revision it already had: a new revision of a carried
    reference is a consequence of the version around it changing, the tied covariance
    among it, and not a change of where the reference came from. Only the classes
    explicitly replaced this round take a new source, local for a candidate built from this
    client's own labels and shared for one adopted from a publication.
    """
    replaced_shared = {int(c): int(r) for c, r in (replaced_shared or {}).items()}
    local = {int(c) for c in replaced_local}
    # a class replaced this round takes a new revision whether or not its parameters moved:
    # the same statistics republished at a later round, or a local candidate that happens to
    # reproduce the shared mean, are still a different reference from a different source,
    # and leaving the old identity would let the replacement be offered again for ever
    revised = sorted(set(int(c) for c in revised_classes(version, candidate))
                     | local | set(replaced_shared))
    out = dict(version.revisions) if version is not None else {}
    for c in revised:
        c = int(c)
        if c in replaced_shared:
            out[c] = ReferenceRevision(c, 'shared', int(number), replaced_shared[c])
            continue
        if c in local:
            out[c] = ReferenceRevision(c, 'local', int(number))
            continue
        held = version.revisions.get(c) if version is not None else None
        if held is not None:
            out[c] = ReferenceRevision(c, held.source, int(number), held.published_round)
        else:
            out[c] = ReferenceRevision(c, 'historical' if c in initial_classes else 'local',
                                       int(number))
    return out


@dataclass
class Fallback:
    """
    Where a client goes when a reference revision in service is rejected.

    `blacklist` says whether the revision joins the client's rejected set, which every
    later fallback must avoid. A version-0 reference that fails a later check is recorded
    as a mismatch and stays in service, so it never joins that set: blacklisting it would
    disqualify version 0 and with it every fallback the client has.
    """

    version: Optional[int]
    rolled_back: bool
    reason: str          # 'version_0_exempt', 'snapshot' or 'no_snapshot'
    blacklist: bool


def select_fallback(revisions_by_version: Dict[int, List[str]], rejected: Iterable[str],
                    active: int) -> Optional[int]:
    """
    The newest accepted snapshot at or below the version in service that holds none of the
    rejected revisions. An earlier accepted revision of the same class may remain in it,
    and that snapshot is the right fallback. None when no snapshot qualifies.
    """
    bad = set(rejected)
    for k in sorted((k for k in revisions_by_version if int(k) <= int(active)), reverse=True):
        if not (set(revisions_by_version[k]) & bad):
            return int(k)
    return None


def rollback_target(revisions_by_version: Dict[int, List[str]], revision: ReferenceRevision,
                    rejected: Iterable[str], active: int) -> Fallback:
    """
    Version 0 is never rolled back: a historical reference that fails a later check is
    recorded as a mismatch and the version in service is kept. Otherwise the
    fallback is the newest accepted snapshot free of every revision rejected so far, the
    one now being rejected included.
    """
    if int(revision.introduced_in) == 0:
        return Fallback(version=None, rolled_back=False, reason='version_0_exempt', blacklist=False)
    bad = set(rejected) | {revision.revision_id}
    target = select_fallback(revisions_by_version, bad, active)
    if target is None:
        return Fallback(version=None, rolled_back=False, reason='no_snapshot', blacklist=True)
    return Fallback(version=target, rolled_back=True, reason='snapshot', blacklist=True)


def build_version(number: int, ref: ReferenceStats, weights: List[np.ndarray],
                  neuron_class: Dict[int, int], feats: np.ndarray, y: np.ndarray,
                  fit_idx: np.ndarray, cal_idx: np.ndarray, st: LifecycleSettings,
                  window_size: int, rng: np.random.Generator, created_round: int,
                  ledger: AnnotationLedger,
                  revisions: Optional[Dict[int, ReferenceRevision]] = None,
                  gamma: Optional[float] = None,
                  inherits: Optional[Dict[int, List[int]]] = None,
                  blocked: Optional[Iterable[int]] = None) -> DetectorVersion:
    """
    A frozen monitoring version from a reference and the current routing weights: the
    kernel bandwidth, the per-region null of the flagged rate and the within-region MMD
    from bootstrap windows of the calibration data, and the provisional baselines the
    audit labels support. The caller saves it and logs it. A2's routing refresh passes
    the bandwidth of the version it replaces, so that the statistic is unchanged, and the
    regions whose regional labels survive.
    """
    if st.regional_tests:
        return _build_version_v2(number, ref, weights, neuron_class, feats, cal_idx, st, rng,
                                 created_round, ledger, revisions, gamma, inherits, blocked)
    gamma = median_gamma(feats[cal_idx], rng) if gamma is None else float(gamma)
    region_fit = route_numpy(weights, feats[fit_idx], neuron_class)
    region_cal = route_numpy(weights, feats[cal_idx], neuron_class)
    flagged_cal = ref.score(feats[cal_idx]) >= ref.threshold
    regions = sorted(set(neuron_class.values())) + [-1]
    null = null_statistics(feats[cal_idx], y[cal_idx], region_cal, feats[fit_idx], region_fit,
                           flagged_cal, regions, window_size, gamma, rng,
                           n_windows=st.null_windows, mixture_alpha=st.mixture_alpha,
                           n_mmd=st.mmd_subsample, min_region=st.min_region)
    version = DetectorVersion(number, ref, weights, gamma, null, created_round, ref.classes,
                              neuron_class, revisions=revisions, inherits=inherits)
    refresh_provisional_baselines(version, feats, ledger, st.min_region_audit)
    return version


def _build_version_v2(number, ref, weights, neuron_class, feats, cal_idx, st, rng, created_round,
                      ledger, revisions, gamma, inherits, blocked=None) -> DetectorVersion:
    """
    Procedure version 2. The calibration rows are split by row (`regional_evidence.
    split_calibration`): half A has set the flag threshold and sets the kernel bandwidth,
    half B gives each region's calibration counts and its MMD reference rows, so the counts
    do not depend on the threshold they are read against. A routing refresh passes the
    bandwidth of the version it replaces. No bootstrap null is built.

    `blocked` names the regions whose watch holds a block, which take no acquired support here
    either: a new version must not restore support that the running exception withheld.
    """
    cal_a, cal_b = rev.split_calibration(cal_idx)
    gamma = median_gamma(feats[cal_a], rng) if gamma is None else float(gamma)
    region_b = route_numpy(weights, feats[cal_b], neuron_class)
    flag_b = ref.score(feats[cal_b]) >= ref.threshold
    regions = sorted(set(neuron_class.values())) + [-1]
    counts, rows = rev.regional_calibration(regions, region_b, flag_b, cal_b, st.evidence)
    version = DetectorVersion(number, ref, weights, gamma, counts, created_round, ref.classes,
                              neuron_class, revisions=revisions, inherits=inherits,
                              reference_rows=rows, evidence=st.evidence.as_dict())
    refresh_provisional_baselines(version, feats, ledger, st.min_region_audit, blocked=blocked)
    return version


def threshold_rows(cal_set: np.ndarray, st: LifecycleSettings) -> np.ndarray:
    """The rows a reference's flag threshold is calibrated on: all of `cal_set` under version
    1, its half A under version 2, whose half B is kept for the regional counts."""
    cal_set = np.asarray(cal_set, dtype=np.int64)
    if not st.regional_tests:
        return cal_set
    return cal_set[~rev.in_half_b(cal_set)]


def initial_reference(feats: np.ndarray, y: np.ndarray, fit_idx: np.ndarray,
                      cal_idx: np.ndarray, initial_classes: List[int],
                      st: LifecycleSettings) -> ReferenceStats:
    """Version 0's reference: the initial classes from the fitting rows, calibrated on the
    historical calibration rows (their half A under version 2)."""
    ref = ReferenceStats(st.shrink).fit(feats[fit_idx], y[fit_idx], sorted(initial_classes))
    ref.calibrate(feats[threshold_rows(cal_idx, st)], st.fpr)
    return ref


# ----------------------------------------------------------------------------- monitoring
@dataclass
class RegionWindow:
    """One region's window statistics and its comparison with the region's baseline."""

    region: int
    key: str
    n: int
    flagged: int
    mmd: float
    z_rate: float
    z_mmd: float
    rate_ok: bool
    mmd_ok: bool
    provisional: bool          # scored against a provisional baseline rather than a null
    cal_n: int
    tag: str
    # Procedure version 2: natural-log p-values of the rate and MMD evidence, NaN where the
    # statistic has no usable evidence, with the reason, and the region's calibration counts.
    lp_rate: float = float('nan')
    lp_mmd: float = float('nan')
    rate_reason: str = ''
    mmd_reason: str = ''
    N: int = 0
    F: int = 0
    M: int = 0

    @property
    def has_evidence(self) -> bool:
        return bool(np.isfinite(self.lp_rate) or np.isfinite(self.lp_mmd))

    def line(self) -> str:
        if self.rate_reason:
            def p(lp, reason):
                return f"{lp / rev.LOG10:.2f}" if np.isfinite(lp) else reason
            return (f"{self.key}: n={self.n} flag={self.flagged} cal={self.F}/{self.N} "
                    f"log10p=(rate {p(self.lp_rate, self.rate_reason)}, mmd {p(self.lp_mmd, self.mmd_reason)}){self.tag}")
        return (f"{self.key}: n={self.n} flag={self.flagged} mmd={self.mmd:.5f} "
                f"z=({self.z_rate:.1f},{self.z_mmd:.1f}){self.tag}")


@dataclass
class WindowReport:
    """This round's window under the version in service."""

    scores: np.ndarray
    flagged: np.ndarray
    region_win: np.ndarray
    regions: List[RegionWindow]
    cov_rate: float
    cov_mmd: float
    cov_prov: float


def monitor_window(version: DetectorVersion, feats: np.ndarray, window_idx: np.ndarray,
                   fit_idx: np.ndarray, st: LifecycleSettings,
                   rng: np.random.Generator, *, seed: int = 0, cid: int = 0,
                   server_round: int = 0, with_mmd: bool = True) -> WindowReport:
    """
    Score one window against the version in service and compare each region with its
    null, or with its provisional baseline where the null has no support.
    Coverage is the share of the window's events in regions with a supported statistic.

    A version-2 detector is scored by the regional tests instead (`_monitor_window_v2`).
    """
    if version.regional_tests:
        return _monitor_window_v2(version, feats, window_idx, st, seed, cid, server_round, with_mmd)
    scores = version.ref.score(feats[window_idx])
    flagged = scores >= version.ref.threshold
    region_win = version.route(feats[window_idx])
    region_fit = version.route(feats[fit_idx])
    stats = region_statistics(feats[fit_idx], region_fit, feats[window_idx], region_win, flagged,
                              version.regions, version.gamma, rng,
                              n_mmd=st.mmd_subsample, min_region=st.min_region)
    out: List[RegionWindow] = []
    cov_rate = cov_mmd = cov_prov = 0
    for r, sta in stats.items():
        nul = version.null.get(r) or {}
        rate_ok = (int(nul.get('n', 0)) >= 2 and np.isfinite(nul.get('mu_rate', np.nan))
                   and np.isfinite(nul.get('sd_rate', np.nan)))
        mmd_ok = (int(nul.get('n', 0)) >= 2 and np.isfinite(nul.get('mu_mmd', np.nan))
                  and np.isfinite(nul.get('sd_mmd', np.nan)))
        zr, zm = region_z(sta, nul) if (rate_ok or mmd_ok) else (float('nan'), float('nan'))
        if not rate_ok:
            zr = float('nan')
        if not mmd_ok:
            zm = float('nan')
        tag, provisional, cal_n = '', False, 0
        if rate_ok and sta['n'] >= st.min_region:
            cov_rate += sta['n']
        elif nul.get('provisional') and sta['n'] > 0:
            # provisional baseline (an experimental heuristic): the window's flagged
            # rate in this region against the flagged rate of audit labels the frozen model
            # routed here, pooled two-proportion z with Jeffreys smoothing
            zr = two_proportion_z(int(sta['flagged']), int(sta['n']), int(nul['cal_flags']), int(nul['cal_n']))
            if sta['n'] >= st.min_region:
                cov_prov += sta['n']
            provisional, cal_n = True, int(nul['cal_n'])
            tag = ' [provisional baseline]'
        elif sta['n'] > 0:
            tag = ' [unmonitored]'
        if mmd_ok and np.isfinite(sta['mmd']):
            cov_mmd += sta['n']
        out.append(RegionWindow(region=int(r), key=('other' if r == -1 else str(r)), n=int(sta['n']),
                                flagged=int(sta['flagged']), mmd=float(sta['mmd']), z_rate=float(zr),
                                z_mmd=float(zm), rate_ok=bool(rate_ok), mmd_ok=bool(mmd_ok),
                                provisional=provisional, cal_n=cal_n, tag=tag))
    n_win = max(1, len(window_idx))
    return WindowReport(scores=scores, flagged=flagged, region_win=region_win, regions=out,
                        cov_rate=float(cov_rate / n_win), cov_mmd=float(cov_mmd / n_win),
                        cov_prov=float(cov_prov / n_win))


def _monitor_window_v2(version: DetectorVersion, feats: np.ndarray, window_idx: np.ndarray,
                       st: LifecycleSettings, seed: int, cid: int, server_round: int,
                       with_mmd: bool = True) -> WindowReport:
    """
    Procedure version 2. Each region of the version, empty or not, gets the rate evidence
    (the beta-binomial predictive tail of its flagged count against half B's counts) and the
    MMD evidence (its rows against half B's reference rows, by permutation), each as a
    natural-log p-value with the reason it is or is not usable. The server combines them.

    Acquired calibration labels of half B add to a region's counts and reference rows where its
    history lacks support (`regional_evidence.effective_support`). Before any label exists,
    which covers everything before a method run's first alarm, there are none. Version 1's
    provisional two-proportion z is not computed. Coverage is the share of the window's events
    in regions with usable evidence of each kind, and `cov_prov` the part of the rate coverage
    that rests on acquired support.
    """
    es = rev.EvidenceSettings(**version.evidence) if version.evidence else st.evidence
    X = feats[window_idx]
    scores = version.ref.score(X)
    flagged = scores >= version.ref.threshold
    region_win = version.route(X)
    out: List[RegionWindow] = []
    cov_rate = cov_mmd = cov_prov = 0
    for r in version.regions:
        cal = version.null.get(int(r)) or {}
        here = region_win == int(r)
        n, f = int(here.sum()), int(flagged[here].sum())
        N, F, M, rate_ok, mmd_ok = rev.effective_support(cal)
        lp_rate, rate_reason = rev.rate_evidence(n, f, N, F, es)
        mmd2, lp_mmd, mmd_reason = float('nan'), float('nan'), rev.NO_ROWS if n == 0 else ''
        if with_mmd:
            ref_rows = version.reference_rows.get(int(r), np.empty(0, dtype=np.int64))
            if cal.get('provisional') and cal.get('aug_rows'):
                ref_rows = np.concatenate([ref_rows, np.asarray(cal['aug_rows'], dtype=np.int64)])
            mmd2, lp_mmd, mmd_reason = rev.mmd_evidence(
                np.asarray(X[here], dtype=np.float64), np.asarray(feats[ref_rows], dtype=np.float64),
                float(version.gamma), es, rev.evidence_rng(seed, cid, int(r), server_round))
        elif n:
            mmd_reason = 'not_computed'
        provisional = bool(cal.get('provisional'))
        tag = ' [support from acquired labels]' if provisional else ''
        if rate_reason == rev.OK:
            cov_rate += n
            if provisional:
                cov_prov += n
        elif n > 0:
            tag = ' [unmonitored]'
        if mmd_reason == rev.OK:
            cov_mmd += n
        out.append(RegionWindow(region=int(r), key=('other' if r == -1 else str(r)), n=n, flagged=f,
                                mmd=float(mmd2), z_rate=float('nan'), z_mmd=float('nan'),
                                rate_ok=bool(rate_ok), mmd_ok=bool(mmd_ok),
                                provisional=provisional, cal_n=int(cal.get('cal_n', 0)) if provisional else 0,
                                tag=tag, lp_rate=float(lp_rate), lp_mmd=float(lp_mmd),
                                rate_reason=rate_reason, mmd_reason=mmd_reason, N=N, F=F, M=M))
    n_win = max(1, len(window_idx))
    return WindowReport(scores=scores, flagged=flagged, region_win=region_win, regions=out,
                        cov_rate=float(cov_rate / n_win), cov_mmd=float(cov_mmd / n_win),
                        cov_prov=float(cov_prov / n_win))


# ----------------------------------------------------------------------------- states
# One operational state per confirmed class per client.
# It is derived only from what the client receives, confirmations and published
# references, and what it has acquired, labels and gate outcomes. It never reads the
# stream's labels, and it says nothing about whether the class occurs in this client's
# traffic, which is an evaluation stratum decided after the run.
UNAWARE = 'unaware'
INFORMED = 'informed'
SHARED_PROVISIONAL = 'shared_provisional'
SHARED_VALIDATED = 'shared_validated'
LOCAL = 'local'
PENDING = 'pending'
STATES = (UNAWARE, INFORMED, SHARED_PROVISIONAL, SHARED_VALIDATED, LOCAL, PENDING)

# The three outcomes of every gate.
PASS = 'pass'
FAIL = 'fail'
NOT_EVALUABLE = 'not_evaluable'


@dataclass
class GateOutcome:
    """One gate's verdict, its figure and the evidence behind it."""

    gate: int
    outcome: str
    figure: float = float('nan')
    n: int = 0
    detail: str = ''

    @property
    def evaluable(self) -> bool:
        return self.outcome != NOT_EVALUABLE

    def as_dict(self) -> Dict[str, object]:
        return {'gate': int(self.gate), 'outcome': str(self.outcome),
                'figure': None if not np.isfinite(self.figure) else float(self.figure),
                'n': int(self.n), 'detail': str(self.detail)}


@dataclass
class ClassRecord:
    """
    What one client holds for one confirmed class: its operational state, where the
    reference in service came from, and every gate failure it has seen. The failures are
    kept across retries, so a class that fails, is retried and fails again
    carries both, and `pending` never returns to `informed`.
    """

    cls: int
    state: str = UNAWARE
    source: str = ''                     # 'historical', 'shared' or 'local' once it has a reference
    revision_id: str = ''
    confirmed_round: Optional[int] = None
    adopted_round: Optional[int] = None
    validated_round: Optional[int] = None
    reason: str = ''                     # why it is pending, in words
    failures: List[Dict[str, object]] = field(default_factory=list)

    def note_failure(self, gate: GateOutcome, server_round: int, reason: str) -> None:
        """
        Record a failed candidate that never entered service, a replacement for a reference
        the client already holds. The failure is kept, and the state is not: nothing left
        service, so the class is not pending and goes on being monitored by what it has.
        """
        self.failures.append({'gate': int(gate.gate), 'figure': gate.as_dict()['figure'],
                              'n': int(gate.n), 'round': int(server_round), 'reason': str(reason)})

    def record_failure(self, gate: GateOutcome, server_round: int, reason: str) -> None:
        self.failures.append({'gate': int(gate.gate), 'figure': gate.as_dict()['figure'],
                              'n': int(gate.n), 'round': int(server_round), 'reason': str(reason)})
        self.state = PENDING
        self.reason = str(reason)

    def as_dict(self) -> Dict[str, object]:
        return {'cls': int(self.cls), 'state': self.state, 'source': self.source,
                'revision_id': self.revision_id, 'confirmed_round': self.confirmed_round,
                'adopted_round': self.adopted_round, 'validated_round': self.validated_round,
                'reason': self.reason, 'failures': list(self.failures)}

    @staticmethod
    def from_dict(d: Dict) -> "ClassRecord":
        return ClassRecord(cls=int(d['cls']), state=str(d.get('state', UNAWARE)),
                           source=str(d.get('source', '')), revision_id=str(d.get('revision_id', '')),
                           confirmed_round=d.get('confirmed_round'),
                           adopted_round=d.get('adopted_round'),
                           validated_round=d.get('validated_round'),
                           reason=str(d.get('reason', '')), failures=list(d.get('failures', [])))


def load_class_records(cstate: Dict) -> Dict[int, ClassRecord]:
    return {int(k): ClassRecord.from_dict(v) for k, v in (cstate.get('classes') or {}).items()}


def save_class_records(cstate: Dict, records: Dict[int, ClassRecord]) -> None:
    cstate['classes'] = {str(c): r.as_dict() for c, r in sorted(records.items())}


def confirm(records: Dict[int, ClassRecord], known: List[int], server_round: int) -> Dict[int, ClassRecord]:
    """
    The federation has confirmed these classes. A class the client has not met becomes
    `informed`; one it already holds keeps its state, because confirmation is not a reset
    and a class that failed a gate never returns to `informed`.
    """
    for c in sorted(int(c) for c in known):
        if c not in records:
            records[c] = ClassRecord(cls=c, state=INFORMED, confirmed_round=int(server_round))
        elif records[c].state == UNAWARE:
            records[c].state = INFORMED
            records[c].confirmed_round = int(server_round)
    return records


def sync_records(records: Dict[int, ClassRecord], version: Optional[DetectorVersion],
                 server_round: int) -> Dict[int, ClassRecord]:
    """
    Bring the class records into line with the version in service.

    A class the version holds a reference for that no record has adopted is version 0's
    own: its reference comes from this client's historical fitting rows, so the class is
    not `informed`, which means the client has no reference for it. It is `local` with a
    historical source.

    A class whose revision changed under a new version takes the new identifier, so that
    an episode's scope and a rollback's target both name the reference actually in
    service; a stale identifier would leave a rollback unable to find what it must
    reject. Where the new revision is local and the class was shared, local has taken
    over and the state follows.
    """
    if version is None:
        return records
    for c, revision in version.revisions.items():
        record = records.get(int(c))
        if record is None:
            continue
        if record.revision_id != revision.revision_id:
            record.revision_id = revision.revision_id
            if revision.source == 'local' and record.state in (SHARED_PROVISIONAL, SHARED_VALIDATED):
                record.state = LOCAL
            record.source = revision.source
        if record.state in (UNAWARE, INFORMED):
            record.state = LOCAL
            record.source = revision.source
            if record.adopted_round is None:
                record.adopted_round = int(version.created_round)
    return records


def adopt(record: ClassRecord, source: str, revision_id: str, gate2: GateOutcome,
          server_round: int) -> ClassRecord:
    """
    A candidate for this class passed. A local reference makes the class `local`, which
    supersedes either shared state. A shared reference makes it `shared, validated`
    where gate 2 passed on enough local validation labels and `shared, provisional` where
    the gate was not evaluable.
    """
    record.source = str(source)
    record.revision_id = str(revision_id)
    record.adopted_round = int(server_round)
    record.reason = ''
    if source == 'local':
        record.state = LOCAL
        if gate2.outcome == PASS:
            record.validated_round = int(server_round)
    elif gate2.outcome == PASS:
        record.state = SHARED_VALIDATED
        record.validated_round = int(server_round)
    else:
        record.state = SHARED_PROVISIONAL
    return record


def validate(record: ClassRecord, gate2: GateOutcome, server_round: int) -> ClassRecord:
    """
    A later check of gate 2 on a class already in service. A pass on a shared reference
    promotes it to `shared, validated`; a failure is the direct measure that the shared
    reference did not fit this site, and sends the class to `pending`.
    A gate that is not evaluable changes nothing.
    """
    if gate2.outcome == NOT_EVALUABLE:
        return record
    if gate2.outcome == FAIL:
        record.record_failure(gate2, server_round, 'gate 2 failed on local validation labels')
        return record
    if record.state == SHARED_PROVISIONAL:
        record.state = SHARED_VALIDATED
    if record.validated_round is None:
        record.validated_round = int(server_round)
    return record


def restore_records(records: Dict[int, ClassRecord], version: DetectorVersion,
                    gate2: Optional[Dict[int, GateOutcome]], server_round: int) -> List[int]:
    """
    Put the classes a rebuilt version brings back into the state its installed revision
    warrants. The state follows the source of the reference actually in service and
    whether gate 2 has passed on it, never the words in the pending reason, which a
    failure between the rollback and the rebuild may have rewritten. A retained shared
    reference comes back shared, not local. Every failure the class has seen is kept:
    returning to service is not a reason to forget that it once did not fit.

    Returns the classes restored.
    """
    gate2 = gate2 or {}
    restored = []
    for c, revision in version.revisions.items():
        record = records.get(int(c))
        if record is None:
            continue
        was = record.state
        record.revision_id = revision.revision_id
        record.source = revision.source
        record.reason = ''
        outcome = gate2.get(int(c))
        passed = outcome is not None and outcome.outcome == PASS
        if revision.source == 'shared':
            validated = passed or record.validated_round is not None
            record.state = SHARED_VALIDATED if validated else SHARED_PROVISIONAL
        else:
            record.state = LOCAL
        if passed and record.validated_round is None:
            record.validated_round = int(server_round)
        if was != record.state:
            restored.append(int(c))
    return restored


def adoption_allowed(source: str, gate1: GateOutcome, gate2: GateOutcome,
                     gate3: GateOutcome) -> Tuple[bool, str]:
    """
    Whether a candidate may enter service, and why not where it may not.

    Gate 1 must pass for any adoption. An evaluable failure of any gate blocks, gate 3
    included, whatever gate 1 says. A shared candidate whose gate 2 is not evaluable is
    adopted provisionally and the gate is evaluated at every later check. A local
    candidate waits until gate 2 is evaluable: that outcome is insufficient validation,
    not a failure, and it is common, since 30 fitting labels do not imply ten validation
    labels.
    """
    if gate1.outcome != PASS:
        return False, 'gate 1'
    for gate in (gate2, gate3):
        if gate.outcome == FAIL:
            return False, f'gate {gate.gate}'
    if source == 'local' and gate2.outcome == NOT_EVALUABLE:
        return False, 'insufficient validation'
    return True, ''


# ----------------------------------------------------------------------------- episodes
# Investigation episodes after adoption. Once a class has a
# reference in service at a client, two label-free events open an episode for its region:
# an exception, on a region without a supported baseline, and an alarm, on a region with
# one. An episode belongs to one client, one region and one reference revision.
EXCEPTION = 'exception'
ALARM = 'alarm'
MISMATCH = 'mismatch'
TRANSIENT = 'transient'
REPLACED = 'replaced'
UNRESOLVED = 'unresolved'
DISCOVERY = 'discovery'
CLOSURES = (MISMATCH, TRANSIENT, REPLACED, UNRESOLVED)


@dataclass
class RegionWatch:
    """
    The consecutive-window counters and the baseline block of one region under one
    reference revision. The counters live here rather than on the episode because the
    first qualifying window blocks baseline construction before any episode exists, and
    the second opens the episode.
    """

    region: int
    cls: int
    revision_id: str
    qualifying: int = 0          # consecutive evaluated windows above the level
    clearing: int = 0            # consecutive evaluated windows that have ended the opener
    blocked: bool = False        # no provisional baseline may be built or promoted here
    episode: str = ''            # the open episode's identifier, '' when none

    def as_dict(self) -> Dict[str, object]:
        return {'region': int(self.region), 'cls': int(self.cls), 'revision_id': self.revision_id,
                'qualifying': int(self.qualifying), 'clearing': int(self.clearing),
                'blocked': bool(self.blocked), 'episode': str(self.episode)}

    @staticmethod
    def from_dict(d: Dict) -> "RegionWatch":
        return RegionWatch(region=int(d['region']), cls=int(d['cls']),
                           revision_id=str(d.get('revision_id', '')),
                           qualifying=int(d.get('qualifying', 0)), clearing=int(d.get('clearing', 0)),
                           blocked=bool(d.get('blocked', False)), episode=str(d.get('episode', '')))


@dataclass
class Episode:
    """One investigation episode, with every finding made during it and its one primary closure."""

    episode_id: str
    cls: int
    region: int
    revision_id: str
    opener: str                  # 'exception' or 'alarm'
    opened_round: int
    opening_figure: float = float('nan')
    findings: List[Dict[str, object]] = field(default_factory=list)
    closure: str = ''
    closed_round: Optional[int] = None

    @property
    def open(self) -> bool:
        return self.closure == ''

    @property
    def holds_back_recovery(self) -> bool:
        """An episode open, or closed unresolved, means the client is not recovered for the
        class, in the delay figure and in the per-round status for coverage."""
        return self.open or self.closure == UNRESOLVED

    def find(self, kind: str, server_round: int, **detail) -> None:
        self.findings.append({'finding': str(kind), 'round': int(server_round), **detail})

    def as_dict(self) -> Dict[str, object]:
        return {'episode_id': self.episode_id, 'cls': int(self.cls), 'region': int(self.region),
                'revision_id': self.revision_id, 'opener': self.opener,
                'opened_round': int(self.opened_round),
                'opening_figure': None if not np.isfinite(self.opening_figure) else float(self.opening_figure),
                'findings': list(self.findings), 'closure': self.closure,
                'closed_round': self.closed_round}

    @staticmethod
    def from_dict(d: Dict) -> "Episode":
        fig = d.get('opening_figure')
        return Episode(episode_id=str(d['episode_id']), cls=int(d['cls']), region=int(d['region']),
                       revision_id=str(d.get('revision_id', '')), opener=str(d.get('opener', EXCEPTION)),
                       opened_round=int(d['opened_round']),
                       opening_figure=float('nan') if fig is None else float(fig),
                       findings=list(d.get('findings', [])), closure=str(d.get('closure', '')),
                       closed_round=d.get('closed_round'))


def load_episodes(cstate: Dict) -> Dict[str, Episode]:
    return {str(k): Episode.from_dict(v) for k, v in (cstate.get('episodes') or {}).items()}


def save_episodes(cstate: Dict, episodes: Dict[str, Episode]) -> None:
    cstate['episodes'] = {k: e.as_dict() for k, e in sorted(episodes.items())}


def load_watches(cstate: Dict) -> Dict[int, RegionWatch]:
    return {int(k): RegionWatch.from_dict(v) for k, v in (cstate.get('watches') or {}).items()}


def save_watches(cstate: Dict, watches: Dict[int, RegionWatch]) -> None:
    cstate['watches'] = {str(r): w.as_dict() for r, w in sorted(watches.items())}


def episode_id(cid: int, region: int, revision_id: str, server_round: int) -> str:
    return f'c{int(cid)}-r{int(region)}-{revision_id}-m{int(server_round)}'


@dataclass
class WatchUpdate:
    """What one window did to a region's watch."""

    opened: Optional[Episode] = None
    withdrew_baseline: bool = False
    evaluated: bool = False
    qualified: bool = False
    closed: str = ''


def update_watch(watch: RegionWatch, episodes: Dict[str, Episode], flagged: int, n_events: int,
                 alarming: bool, supported: bool, cid: int, server_round: int,
                 level: float, min_region: int, exception_rounds: int,
                 alarm_opens_episodes: bool = True) -> WatchUpdate:
    """
    One window's effect on a region's watch.

    The watched quantity for the exception is the flagged share of the events the version
    in service routes to the region, which is not gate 2's quantity: gate 2 is over
    labelled examples of the class, the region's share is over whatever the classifier
    routes there. A window is evaluated only if the region holds at least `min_region` of
    its events, and an unevaluable window changes neither the counter nor the block. A
    window qualifies when its share is strictly greater than the level.

    The first qualifying evaluated window blocks both the creation of a provisional
    baseline for the region and the promotion of an existing one, and the block persists
    across unevaluable windows. Two consecutive evaluated qualifying windows open the
    exception, and a provisional baseline built earlier is withdrawn. Before the
    exception opens, an evaluated window at or below the level resets the counter and
    clears the block. While an episode is open the block stays until closure.

    On a region that is supported, an alarm opens an episode at once; the two-window rule
    belongs to the exception, which is the opener for a region that has no baseline to
    alarm against.

    `alarm_opens_episodes` is False in the region-balanced periodic control. An
    alarm-opened episode blocks the creation and promotion of a provisional baseline and
    holds recovery through `blocks_recovery`, so an alarm changes operational state and
    not only acquisition. On a supported region the control therefore opens no episode at
    all: the two-window exception rule applies only to unsupported regions.
    """
    out = WatchUpdate()
    if watch.episode:
        # an open episode keeps its block; the closure conditions are handled by close_episode
        return out
    if supported:
        if alarming and alarm_opens_episodes:
            ep = Episode(episode_id(cid, watch.region, watch.revision_id, server_round), watch.cls,
                         watch.region, watch.revision_id, ALARM, int(server_round),
                         float(flagged / n_events) if n_events else float('nan'))
            episodes[ep.episode_id] = ep
            watch.episode = ep.episode_id
            watch.blocked = True
            watch.qualifying = watch.clearing = 0
            out.opened = ep
        return out
    if int(n_events) < int(min_region):
        return out                                  # unevaluable: neither counter nor block moves
    out.evaluated = True
    share_flagged = float(flagged) / float(n_events)
    out.qualified = share_flagged > float(level)    # strictly greater
    if out.qualified:
        watch.qualifying += 1
        watch.clearing = 0
        watch.blocked = True                        # the first qualifying window already blocks
        if watch.qualifying >= int(exception_rounds):
            ep = Episode(episode_id(cid, watch.region, watch.revision_id, server_round), watch.cls,
                         watch.region, watch.revision_id, EXCEPTION, int(server_round), share_flagged)
            episodes[ep.episode_id] = ep
            watch.episode = ep.episode_id
            out.opened = ep
            out.withdrew_baseline = True            # a baseline built earlier is withdrawn
    else:
        watch.qualifying = 0
        watch.blocked = False                       # cleared before the exception opens
    return out


def update_open_episode(watch: RegionWatch, episode: Episode, flagged: int, n_events: int,
                        alarming: bool, evaluated: bool, level: float, min_region: int,
                        exception_rounds: int) -> bool:
    """
    Whether the condition that opened an episode has ended for `exception_rounds`
    consecutive evaluated windows: the share at or below the level for an exception, the
    region below threshold for an alarm. Returns True on the round the run of clearing
    windows completes.

    `evaluated` says whether this window produced the statistic the opener is watched by.
    A region that held too few of the window's events, or whose z is undefined because it
    has no baseline to compare against, produced none, and silence with no statistic
    behind it is not evidence that the alarm has ended. Such a window leaves the counter
    where it stands, as it does for the exception.
    """
    if not evaluated:
        return False
    if episode.opener == ALARM:
        ended = not alarming
    else:
        if int(n_events) < int(min_region):
            return False
        ended = (float(flagged) / float(n_events)) <= float(level)
    if ended:
        watch.clearing += 1
        return watch.clearing >= int(exception_rounds)
    watch.clearing = 0
    return False


def recent_validation(ledger: AnnotationLedger, cls: int, opened_round: int) -> np.ndarray:
    """
    The validation labels of a class drawn since an episode opened: the evidence the
    episode's gate 2 check reads. Repeated checks within an episode use the cumulative set
    since opening, not a sequence of independent tests.
    """
    idx, labels = ledger.indices(), ledger.labels()
    if len(idx) == 0:
        return np.empty(0, dtype=np.int64)
    keep = (labels == int(cls)) & (ledger.uses() == 'val') & (ledger.rounds() >= int(opened_round))
    return idx[keep]


def close_episode(episode: Episode, watch: RegionWatch, closure: str, server_round: int,
                  **detail) -> None:
    """
    Close an episode in exactly one primary way, keeping every finding made during it.
    `transient` releases the block and lets baseline construction resume; `mismatch`,
    `replaced` and `unresolved` leave it, since `unresolved` keeps the block and
    the other two retire the revision the watch belongs to.
    """
    episode.closure = str(closure)
    episode.closed_round = int(server_round)
    if detail:
        episode.findings.append({'finding': 'closure', 'round': int(server_round),
                                 'closure': str(closure), **detail})
    watch.episode = ''
    watch.qualifying = watch.clearing = 0
    if closure == TRANSIENT:
        watch.blocked = False


def finish_transient(episode: Episode, watch: RegionWatch, server_round: int) -> bool:
    """
    Close an episode whose opener ended, once the round's gate check has had its say.
    Mismatch takes precedence: an episode whose gate 2 failed this round is already closed
    and never becomes transient. The gate's own outcome is recorded, or "not evaluable"
    where it never had the labels; a transient closure without an evaluable gate confers
    no validated familiarity and leaves the class's operational state unchanged.
    """
    if not episode.open or any(f.get('finding') == MISMATCH for f in episode.findings):
        return False
    checks = [f for f in episode.findings if f.get('finding') == 'gate2']
    if checks and checks[-1].get('outcome') == FAIL:
        return False
    close_episode(episode, watch, TRANSIENT, server_round,
                  gate2=checks[-1].get('outcome') if checks else NOT_EVALUABLE)
    return True


def episodes_for(episodes: Dict[str, Episode], cls: int) -> List[Episode]:
    return [e for e in episodes.values() if int(e.cls) == int(cls)]


def region_supported(rw: "RegionWindow", region_cal_target: int) -> bool:
    """
    Whether a region has a baseline the monitoring can stand on: a rate null from the
    calibration data, or a provisional baseline on at least `region_cal_target` eligible
    labels. This is what decides whether a region's opener is the exception or the alarm.
    """
    if getattr(rw, 'rate_reason', ''):
        # version 2: the region's calibration, historical and acquired, supports the rate test
        return bool(rw.rate_ok)
    return bool(rw.rate_ok or (rw.provisional and int(rw.cal_n) >= int(region_cal_target)))


def withdraw_baseline(version: DetectorVersion, region: int) -> bool:
    """Remove a region's provisional baseline. An exception withdraws one built earlier,
    because the window that opened it says the baseline does not describe the region."""
    st = version.null.get(int(region))
    if not st or not st.get('provisional'):
        return False
    for k in DetectorVersion.BASELINE_KEYS:
        st.pop(k, None)
    return True


@dataclass
class EpisodeRound:
    """What one window did to this client's episodes."""

    opened: List[Episode] = field(default_factory=list)
    closed: List[Tuple[str, str]] = field(default_factory=list)   # episode id, closure
    withdrawn: List[int] = field(default_factory=list)            # regions whose baseline was withdrawn
    blocked: List[int] = field(default_factory=list)              # regions that may build none
    transient_ready: List[str] = field(default_factory=list)      # eligible to close once this round's gate check has run


@dataclass(frozen=True)
class AlarmRule:
    """
    Client investigation triggers from local crossings and federation alerts. The
    federation's rule (improved_server.py) is the pooled z above
    `alarm_k` or any single client's z above `alarm_k_local`. A client sees only its own z.
    An eligible region (at least `min_region` rows and a finite statistic) triggers
    investigation when its own z exceeds `alarm_k_local` or the federation alarmed on the
    region in the preceding round. `pooled_regions` contains the regions alarmed by either
    federation branch in that round; its name does not identify the branch. Runtime
    callers use `alarms_window` to enforce regional eligibility. `local_k` is infinite when
    the local branch is off, as at the server.
    """
    pooled_k: float = 3.0
    local_k: float = float('inf')
    pooled_regions: FrozenSet[str] = frozenset()
    min_region: int = 50
    # Procedure version 2: the federation's decision on the calibrated region-window score
    # is the only trigger. A client has no threshold of its own, and a broadcast opens an
    # investigation at every recipient, whatever its own evidence for the region, because
    # acquisition is how a region gains support.
    regional_tests: bool = False

    @classmethod
    def from_config(cls, acfg: Dict, pooled_regions: Iterable[str] = ()) -> "AlarmRule":
        """The rule a client runs under. Under `annotation.feedback: observational`, the
        calibration producer's setting, both thresholds are infinite and no federation
        alert is read, so no region alarms at the client whatever its statistics say; the
        statistics themselves are computed and reported upstream of this rule."""
        min_region = int(acfg.get('min_region', 50))
        regional = 'evidence' in (acfg or {})
        if str(acfg.get('feedback', 'intervening')) == 'observational':
            return cls(float('inf'), float('inf'), frozenset(), min_region, regional)
        if regional:
            return cls(float('inf'), float('inf'), frozenset(str(r) for r in pooled_regions),
                       min_region, True)
        k = acfg.get('alarm_k_local', None)
        return cls(float(acfg.get('alarm_k', 3.0)), float(k) if k is not None else float('inf'),
                   frozenset(str(r) for r in pooled_regions), min_region)

    @classmethod
    def coerce(cls, rule) -> "AlarmRule":
        """The unit-test shorthand enables both thresholds at the given value."""
        return rule if isinstance(rule, cls) else cls(float(rule), float(rule))

    @staticmethod
    def _above(k: float, z_rate: float, z_mmd: float) -> bool:
        return bool((np.isfinite(z_rate) and z_rate > k) or (np.isfinite(z_mmd) and z_mmd > k))

    def alarms(self, key: str, z_rate: float, z_mmd: float) -> bool:
        has_z = bool(np.isfinite(z_rate) or np.isfinite(z_mmd))
        return has_z and (self._above(self.local_k, z_rate, z_mmd) or str(key) in self.pooled_regions)

    def evaluable(self, rw) -> bool:
        if self.regional_tests:
            # whether this window produced the evidence an alarm episode is watched by
            return bool(getattr(rw, 'has_evidence', False))
        return bool(int(rw.n) >= self.min_region and (np.isfinite(rw.z_rate) or np.isfinite(rw.z_mmd)))

    def alarms_window(self, rw) -> bool:
        if self.regional_tests:
            return region_key(rw.region) in self.pooled_regions
        return self.evaluable(rw) and self.alarms(region_key(rw.region), rw.z_rate, rw.z_mmd)

    def describe(self) -> str:
        regions = ','.join(sorted(self.pooled_regions)) or 'none'
        if self.regional_tests:
            return (f"the federation's calibrated region-window decision only, at every recipient; "
                    f"alarmed last round ({regions})")
        return (f"at least {self.min_region} regional rows and a finite z; own z above {self.local_k:.2f}, "
                f"or federation alarm on the region last round ({regions})")


def update_episodes(watches: Dict[int, RegionWatch], episodes: Dict[str, Episode],
                    records: Dict[int, ClassRecord], version: DetectorVersion,
                    report: Optional["WindowReport"], st: LifecycleSettings, cid: int,
                    server_round: int, rule,
                    alarm_opens_episodes: bool = True) -> EpisodeRound:
    """
    Walk the regions of the version in service whose class the federation has confirmed
    and this client holds a reference for, and move each region's watch by this window
    Regions without a reference in service are not in scope: they use the ordinary
    investigation path and their attribution stays unresolved until
    annotations distinguish adaptation, discovery or mixed content.

    `alarm_opens_episodes` is False in the region-balanced periodic control, which opens
    no alarm episode and so takes neither the baseline block nor the recovery hold an
    alarm would have caused.
    """
    out = EpisodeRound()
    rule = AlarmRule.coerce(rule)
    if report is None:
        out.blocked = sorted(w.region for w in watches.values() if w.blocked)
        return out
    for rw in report.regions:
        cls = rw.region
        if cls < 0 or cls not in version.known:
            continue
        record = records.get(int(cls))
        if record is None or record.state in (UNAWARE, INFORMED):
            continue
        watch = watches.get(int(rw.region))
        if watch is None or watch.revision_id != record.revision_id:
            watch = RegionWatch(int(rw.region), int(cls), record.revision_id)
            watches[int(rw.region)] = watch
        supported = region_supported(rw, st.region_cal_target)
        alarming = rule.alarms_window(rw)
        if watch.episode and watch.episode in episodes:
            episode = episodes[watch.episode]
            # an alarm is watched by the region's z, which an empty or unsupported region
            # does not produce; the exception is watched by the flagged share, which needs
            # only the support minimum
            evaluated = (rule.evaluable(rw) if episode.opener == ALARM
                         else bool(rw.n >= st.min_region))
            if update_open_episode(watch, episode, rw.flagged, rw.n, alarming, evaluated,
                                   st.version_new_class_max_flag, st.min_region,
                                   st.exception_rounds):
                # eligible only: the round's gate check has yet to run, and an episode must
                # not close transient on the round its accumulated evidence would fail it
                out.transient_ready.append(episode.episode_id)
            continue
        update = update_watch(watch, episodes, rw.flagged, rw.n, alarming, supported, cid,
                              server_round, st.version_new_class_max_flag, st.min_region,
                              st.exception_rounds, alarm_opens_episodes)
        if update.opened is not None:
            out.opened.append(update.opened)
        if update.withdrew_baseline and withdraw_baseline(version, rw.region):
            out.withdrawn.append(int(rw.region))
    out.blocked = sorted(w.region for w in watches.values() if w.blocked)
    return out


def blocks_recovery(episodes: Dict[str, Episode], cls: int) -> bool:
    """An episode for the class's region that is open, or closed unresolved, holds recovery
    back."""
    return any(e.holds_back_recovery for e in episodes_for(episodes, cls))


def retire_episodes(episodes: Dict[str, Episode], watches: Dict[int, RegionWatch],
                    retained: Iterable[str], server_round: int) -> List[str]:
    """
    A version change. An open episode whose reference revision the new version retains
    stays open with its labels; one whose revision is not retained closes as `replaced`.
    The consecutive-window counters reset either way.

    A watch belongs to the revision it names, and its block protects that revision's
    baseline. A watch of a revision the new version does not retain is removed here,
    whether or not its episode is still open. The monitoring loop replaces such a watch on
    the next window it evaluates, but a version adopted after the last monitored window
    gets no such window, and the retired revision's block would otherwise stand against
    the new revision's support for the rest of the run.
    """
    kept = set(str(r) for r in retained)
    closed = []
    for watch in watches.values():
        watch.qualifying = watch.clearing = 0
    for ep in list(episodes.values()):
        if not ep.open:
            continue
        if ep.revision_id in kept:
            continue
        watch = watches.get(int(ep.region))
        if watch is None:
            watch = RegionWatch(ep.region, ep.cls, ep.revision_id)
        close_episode(ep, watch, REPLACED, server_round, revision=ep.revision_id)
        closed.append(ep.episode_id)
    drop_retired_watches(watches, kept)
    return closed


def drop_retired_watches(watches: Dict[int, RegionWatch], retained: Iterable[str]) -> List[int]:
    """Remove every watch whose revision is not in `retained`, and name the regions."""
    kept = set(str(r) for r in retained)
    gone = sorted(int(r) for r, w in watches.items() if str(w.revision_id) not in kept)
    for region in gone:
        del watches[region]
    return gone


def blocked_regions(watches: Dict[int, RegionWatch], retained: Iterable[str]) -> List[int]:
    """
    The regions whose watch holds a block under a revision in `retained`: what baseline
    construction and promotion must leave alone. A block under any other revision is not
    read, since it protected a baseline the version does not hold.
    """
    kept = set(str(r) for r in retained)
    return sorted(int(w.region) for w in watches.values()
                  if w.blocked and str(w.revision_id) in kept)


# ----------------------------------------------------------------------------- fingerprints
# What a round leaves that a matched comparison between two runs reads: digests of the
# state a client carries, of the labels it holds, of the weights it received and of each
# candidate reference it gated. Recorded, never read by a decision.
def reference_digest(ref: ReferenceStats) -> str:
    """The parameters that make a reference score as it does: its classes, its threshold,
    every mean, the tied precision and each class's own, at full precision."""
    import hashlib
    h = hashlib.sha256()

    def array(a):
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
        h.update(str(a.shape).encode()); h.update(a.tobytes()); h.update(b'|')
    h.update(repr([int(c) for c in ref.classes]).encode()); h.update(b'|')
    h.update(repr(None if ref.threshold is None else float(ref.threshold)).encode()); h.update(b'|')
    h.update(repr(float(getattr(ref, 'shrink', float('nan')))).encode()); h.update(b'|')
    for c in sorted(ref.means):
        h.update(str(int(c)).encode()); array(ref.means[c])
    if ref.precision is not None:
        array(ref.precision)
    for c in sorted(ref.class_precision):
        h.update(str(int(c)).encode()); array(ref.class_precision[c])
    return h.hexdigest()


def ledger_digest(ledger: AnnotationLedger) -> str:
    """The revealed labels and their provenance in the order they were revealed, which
    is the order fitting and the MMD reference consume them."""
    import hashlib
    body = json.dumps([[str(k), list(v)] for k, v in ledger.entries.items()],
                      separators=(',', ':'), default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def client_artefacts_digest(state_dir: str, cid: int) -> str:
    """
    Every file this client owns in the annotation state directory, and the shared
    references the server published there: the ledger, the backlog, the resolved and
    adaptive records, the moments and scores, and every snapshot with its baselines.
    Names and contents, in path order. Files of other clients are left out, since under a
    pool they are written at the same time. The state file is left out too: `state_digest`
    reads it, less the gate-3 readings, which depend on the declared gate-3 population.
    """
    import hashlib
    import os
    h = hashlib.sha256()
    root = str(state_dir)
    paths = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        top = rel.split(os.sep)[0] if rel != '.' else ''
        if top and not (top == f'client_{int(cid)}_versions'):
            dirnames[:] = []
            continue
        for name in filenames:
            if name == f'client_{int(cid)}_state.json':
                continue
            if top or name.startswith(f'client_{int(cid)}_') or name.startswith('shared_reference_'):
                paths.append(os.path.join(dirpath, name))
    for path in sorted(paths):
        h.update(os.path.relpath(path, root).encode()); h.update(b'|')
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        h.update(b'|')
    return h.hexdigest()


def round_config_digest(config: Dict) -> str:
    """
    What the server sent the client for this round, less the state directory, which names
    the run, and less the gate-3 population inside `annotation_cfg`: the alarm regions and
    their round, the learning classes, whether annotation is open, the stream, the
    reference settings and the training settings.
    """
    import hashlib
    body = {str(k): v for k, v in config.items() if str(k) != 'annotation_state_dir'}
    if isinstance(body.get('annotation_cfg'), str):
        try:
            acfg = json.loads(body['annotation_cfg'])
        except ValueError:
            acfg = None
        if isinstance(acfg, dict):
            acfg.pop('gate3_population', None)
            body['annotation_cfg'] = json.dumps(acfg, sort_keys=True)
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def roles_digest(fit_idx: np.ndarray, cal_idx: np.ndarray, val_idx: np.ndarray) -> str:
    """The historical rows in their three roles, as the gates and the builds read them:
    gate 1 reads the validation rows, a candidate is calibrated on the calibration rows
    and fitted with the fitting rows."""
    import hashlib
    h = hashlib.sha256()
    for name, rows in (('fit', fit_idx), ('cal', cal_idx), ('val', val_idx)):
        a = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        h.update(name.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes()); h.update(b'|')
    return h.hexdigest()


def offers_digest(offers: Dict[int, object]) -> str:
    """The shared references a decision read, as they are live: their parameters and their
    provenance, the publication round included, which names the revision an adoption
    installs. The digest of no offers is a digest too, so every decision carries one."""
    import dataclasses
    import hashlib
    body = []
    for c in sorted(offers or {}):
        offer = offers[c]
        fields = dataclasses.asdict(offer) if dataclasses.is_dataclass(offer) else dict(vars(offer))
        body.append([int(c), fields])
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def revisions_digest(revisions: Dict[int, ReferenceRevision]) -> str:
    """The reference revisions a decision would install or keeps in service, by class:
    their ids and every field, as they are live."""
    import dataclasses
    import hashlib
    body = []
    for c in sorted(revisions or {}):
        rev_ = revisions[c]
        fields = dataclasses.asdict(rev_) if dataclasses.is_dataclass(rev_) else dict(vars(rev_))
        body.append([int(c), getattr(rev_, 'revision_id', None), fields])
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def backlog_digest(backlog) -> str:
    """The unresolved backlog as it is live: every entry's score, round and region, in
    the order held. An adoption resolves entries against the new reference."""
    import hashlib
    body = [[str(k), list(v)] for k, v in getattr(backlog, 'entries', {}).items()]
    return hashlib.sha256(json.dumps(body, default=str).encode()).hexdigest()


def generator_digest(*generators: np.random.Generator) -> str:
    """The states of the round's generators, read without drawing from them."""
    import hashlib
    body = [g.bit_generator.state for g in generators]
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def settings_digest(st: "LifecycleSettings") -> str:
    """The annotation settings as the gates read them, less the gate-3 population."""
    import dataclasses
    import hashlib
    body = dataclasses.asdict(st)
    body.pop('gate3_population', None)
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def weights_digest(weights: Iterable[np.ndarray]) -> str:
    import hashlib
    h = hashlib.sha256()
    for w in weights:
        a = np.ascontiguousarray(np.asarray(w, dtype=np.float64))
        h.update(str(a.shape).encode()); h.update(a.tobytes()); h.update(b'|')
    return h.hexdigest()


def state_digest(cstate: Dict) -> str:
    """
    The client state, less gate 3's readings: the outcome in each probe record's decision,
    and the figure and the count of each gate-3 failure in a class record. Two runs that
    declare different gate-3 populations read gate 3 differently, so a reading that decided
    nothing would otherwise tell two identical rounds apart. The decision itself stays in:
    acceptance, what held each class back, and that a gate-3 failure was recorded.
    """
    import hashlib
    body = copy.deepcopy(cstate)
    for probe in body.get('routing_probe') or []:
        decision = probe.get('decision') if isinstance(probe, dict) else None
        if isinstance(decision, dict):
            decision.pop('gate3', None)
    for record in (body.get('classes') or {}).values():
        for failure in (record.get('failures') or []) if isinstance(record, dict) else []:
            if isinstance(failure, dict) and failure.get('gate') == 3:
                failure.pop('figure', None)
                failure.pop('n', None)
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


# ----------------------------------------------------------------------------- allocation
# The purposes and triggers of the immutable selection record. Every revealed label
# carries one of each, and the analyst-effort accounting reads them.
PURPOSES = ('audit', 'validation', 'calibration', 'evidence', 'investigation', 'learning',
            'candidate', 'reserve', 'session')
TRIGGERS = ('routine', 'exception', 'alarm_episode', 'local_candidate', 'pre_adoption_alarm',
            'candidate_backlog', 'repeat_calibration', 'remediation', 'exploration',
            'alarm_session', 'scheduled')

# Which budget allocation a purpose belongs to, and so what annotation.eligible_audit_mask
# may count towards a provisional baseline: 'audit' is uniform over the whole window and
# valid under any routing, 'regioncal' is uniform only within a region of one routing model.
#
# The acquisition sessions add two. `reserve` is the uniform exploration share, and it
# carries its own role rather than 'audit': audit eligibility feeds gate 1 and the normal
# baselines through `eligible_audit_mask`, and widening it would change detection
# behaviour. `session` is the session's targeted draw, which is acquisition for learning
# and carries the learning role.
ROLE_OF_PURPOSE = {'audit': 'audit', 'validation': 'regioncal', 'calibration': 'regioncal',
                   'evidence': 'regioncal', 'investigation': 'regioncal',
                   'learning': 'learning', 'candidate': 'candidate', 'post_discovery': 'learning',
                   'reserve': 'reserve', 'session': 'learning',
                   # the scarce-class draw of adaptive allocation, exploratory and ranked
                   'scarce_explore': 'learning', 'ranked': 'learning'}

# The role the uniform exploration share carries. It is admitted to gate 2 and to the A2
# routing refresh jointly with targeted evidence, under the same thresholds, and every
# gate that reads validation evidence reports its counts and its result separated by
# source. `validation_sources` does the separation over the exact rows a gate read.
RESERVE_ROLE = 'reserve'

# The use a draw assigns at reveal. 'split' is the 60/20/20 of fitting, calibration and
# validation; the regional draw's calibration mode is all `cal`, the validation draw all
# `val`, and candidate labels train the classifier only.
# Broad post-discovery draws use `fit`: classifier and reference fitting, with
# calibration and validation still supplied by their separate ordinary draws.
# The uniform exploration share becomes immutable validation in whole, so it carries one
# role under one admissibility rule.
USE_MODE_OF_PURPOSE = {'audit': 'split', 'validation': 'val', 'calibration': 'cal',
                       'evidence': 'split', 'investigation': 'split',
                       'learning': 'split', 'candidate': 'train', 'post_discovery': 'fit',
                       'reserve': 'val', 'session': 'fit',
                       # classifier training only: the ranked half samples the rows the model
                       # thinks most likely to be the class, which is no reference, calibration
                       # or validation population
                       'scarce_explore': 'train', 'ranked': 'train'}


# The budget group a purpose spends from. The regional draw's two modes share one size,
# and the investigated regions share one cap.
GROUP_OF_PURPOSE = {'audit': 'audit', 'validation': 'validation', 'calibration': 'regional',
                    'evidence': 'regional', 'investigation': 'investigation',
                    'learning': 'learning', 'candidate': 'candidates',
                    'reserve': 'reserve', 'session': 'session',
                    'scarce_explore': 'scarce', 'ranked': 'scarce'}

# Groups whose unspent reservation is recorded and never passed to another draw: the
# whole-window audit; the uniform exploration share, which expires unspent in a drain
# round rather than becoming targeted acquisition; the session allowance, which expires
# with its round and with its session; and the scarce-class draw. `group_cap` returns 0
# for each, so none takes a share of the ladder's spare either.
NO_REDISTRIBUTION = ('audit', 'reserve', 'session', 'scarce')


def group_cap(group: str, st: "LifecycleSettings") -> Optional[int]:
    """
    The ceiling on a group's total after it takes budget an earlier draw could not spend.
    None is no ceiling. The audit never takes any and never gives any up; learning sits
    above every draw that can release spare in the reservation order, so
    nothing flows back up to it. Both are absent here.
    """
    return {'validation': st.val_draw, 'regional': st.region_draw,
            'investigation': st.investigation_cap, 'candidates': None}.get(group, 0)


@dataclass
class ClassStatus:
    """What the allocator needs to know about one confirmed class at this client."""

    cls: int
    state: str = 'informed'          # the operational state
    region: Optional[int] = None     # first region a draw should sample; None with no reference
    regions: Tuple[int, ...] = ()    # every evidenced region, most populated first
    routing_established: bool = False  # False means `regions` is the named region, uncorroborated
    local_val: int = 0               # this client's `val` labels of the class
    local_fit: int = 0               # this client's `fit` labels of the class
    in_learning: bool = False
    candidate_pending_validation: bool = False   # a local candidate held in insufficient validation
    exception_open: bool = False                 # an exception episode is open for its region
    exception_episode: str = ''                  # that episode's identifier, carried onto its draws
    rolled_back_before: bool = False             # this client has rejected a reference for the class


@dataclass
class RegionStatus:
    """What the allocator needs to know about one predicted region of the version in service."""

    region: int
    cls: Optional[int] = None        # the class the version routes here; None for the Other region
    eligible_cal: int = 0            # eligible calibration labels the region holds
    full_rate_null: bool = False     # a rate null from the calibration data, with support
    alarming: bool = False
    attribution: str = ''            # '', 'unresolved', 'discovery', 'adaptation', 'mismatch', 'mixed'
    alarm_episode: bool = False      # an alarm episode is open for the region
    episode_id: str = ''
    identified_class_unreferenced: bool = False  # its annotations name a class with no reference here
    repeat_calibration: bool = False  # refilling the region after a rollback or a reference change
    rolled_back_before: bool = False  # this client has rejected a reference for the region's class


@dataclass
class Reservation:
    """The round's budget, reserved in priority order."""

    audit: int = 0
    learning: int = 0
    validation: int = 0
    regional: int = 0
    investigation: int = 0
    candidates: int = 0

    @property
    def total(self) -> int:
        return (self.audit + self.learning + self.validation + self.regional
                + self.investigation + self.candidates)

    def as_dict(self) -> Dict[str, int]:
        return {'audit': self.audit, 'learning': self.learning, 'validation': self.validation,
                'regional': self.regional, 'investigation': self.investigation,
                'candidates': self.candidates}


@dataclass
class DrawPlan:
    """One draw: what it is for, how much of the budget it may spend, and where from.

    `region` is one region or several. Several is the ordinary case for a validation draw
    whose class routes to more than one, and the regions come from that class's own
    labelled evidence rather than from its name.
    """

    @property
    def regions(self) -> Tuple[int, ...]:
        if self.region is None:
            return ()
        return (int(self.region),) if isinstance(self.region, (int, np.integer)) else tuple(
            int(r) for r in self.region)

    purpose: str
    trigger: str
    allocation: int
    region: Union[int, Tuple[int, ...], None] = None   # one region, or every evidenced one
    target: Optional[int] = None
    episode: str = ''
    rank: int = 0            # position in the order that receives the odd labels of its group
    # The region-balanced selection of the periodic control: one plan covering every region
    # of the frozen version, allocated inside the draw by `balanced_allocation` rather than
    # split equally in advance, so the remainder rotates with the round and a region short
    # of its allocation passes the shortfall to the others instead of releasing it to the
    # backlog.
    balanced: bool = False

    @property
    def role(self) -> str:
        return ROLE_OF_PURPOSE[self.purpose]

    @property
    def use_mode(self) -> str:
        return USE_MODE_OF_PURPOSE[self.purpose]


def share(total: int, keys: List, order: Optional[List] = None) -> Dict:
    """
    Split a draw equally among its targets. The odd labels go to the first keys of
    `order`, which the caller sorts by the rule for that draw: the class with
    fewer local `val` labels for the validation draw, the region holding fewer eligible
    calibration labels for the regional draw.
    """
    keys = list(keys)
    if not keys or total <= 0:
        return {k: 0 for k in keys}
    base, rem = divmod(int(total), len(keys))
    out = {k: base for k in keys}
    for k in (order or keys)[:rem]:
        out[k] += 1
    return out


def validation_targets(classes: List[ClassStatus], min_local_val: int,
                       validation_trigger: str,
                       refresh_blocking: Optional[Iterable[int]] = None,
                       exception_spends: bool = True) -> List[Tuple[int, str]]:
    """
    The classes eligible for the regional validation draw (priority 3), each
    with the trigger that made it eligible. A local candidate held in insufficient
    validation, or an open exception episode for the class's region, makes a class
    eligible under either configuration; a `shared, provisional` class short of
    `min_local_val` local validation labels does so only under `validation_trigger:
    routine`, the measurement configuration. Allocation for a class stops when none of
    these holds for it.

    `refresh_blocking` is a fourth trigger: the classes whose validation evidence is the
    only thing refusing a routing refresh whose other gates passed. A2 reads the other
    represented classes on their validation labels and fails closed below
    `A2_MIN_KNOWN_VAL` 30 of them, and no other draw asks for those labels. This only
    makes the class eligible for the ordinary validation draw, with its own trigger name
    in the record. It comes last: a class the three other triggers already make eligible
    keeps their reason, the routine trigger of a shared provisional class included. The
    client supplies the set and keeps it until the evidence suffices or the refresh is
    not pending.

    `exception_spends` is False under procedure version 2: an exception is opened by a region
    with no calibrated evidence, and unsupported evidence may not initiate annotation. The
    episode is still recorded; it just buys no validation draw.
    """
    blocking = {int(c) for c in (refresh_blocking or ())}
    out = []
    for c in classes:
        if c.candidate_pending_validation:
            out.append((int(c.cls), 'local_candidate'))
        elif c.exception_open and exception_spends:
            # an episode on a class this client has rolled back before is repeat work, which
            # the analyst-effort precedence charges above propagation
            out.append((int(c.cls), 'remediation' if c.rolled_back_before else 'exception'))
        elif (str(validation_trigger) == 'routine' and c.state == 'shared_provisional'
              and int(c.local_val) < int(min_local_val)):
            out.append((int(c.cls), 'routine'))
        elif int(c.cls) in blocking:
            out.append((int(c.cls), 'routing_refresh'))
    return out


def regional_targets(regions: List[RegionStatus], classes: Dict[int, ClassStatus],
                     region_cal_target: int, min_version_samples: int,
                     evidence_mode: bool) -> List[Tuple[int, str, str]]:
    """
    The regions eligible for the regional draw (priority 4), each with its mode and
    trigger. Calibration mode runs while a region of the version in service has no full
    rate null and holds fewer than `region_cal_target` eligible calibration labels; a
    provisional baseline built on fewer than that does not end it, which is why the test
    is on the eligible labels the region holds and never on the presence of a baseline.
    Evidence mode runs once the region is supported, while the class is shared at this
    client and fewer than `min_version_samples` local `fit` labels of it exist, so that a
    shared site can build a local reference and the two can be compared. The Other region
    has no class and takes neither mode.
    """
    out = []
    for r in regions:
        if int(r.region) == -1:
            continue
        supported = bool(r.full_rate_null) or int(r.eligible_cal) >= int(region_cal_target)
        if not supported:
            # refilling a region whose routing changed under a rollback or a new reference is
            # repeat work, not the first calibration of a new region
            out.append((int(r.region), 'calibration',
                        'repeat_calibration' if r.repeat_calibration else 'routine'))
            continue
        if not evidence_mode or r.cls is None:
            continue
        status = classes.get(int(r.cls))
        if status is None or not str(status.state).startswith('shared'):
            continue
        if int(status.local_fit) < int(min_version_samples):
            out.append((int(r.region), 'evidence',
                        'repeat_calibration' if r.repeat_calibration else 'routine'))
    return out


def investigation_targets(regions: List[RegionStatus]) -> List[Tuple[int, str, str]]:
    """
    The regions eligible for the investigation draw (priority 5), each with its trigger
    and episode. An open alarm episode keeps a region eligible through a quiet window.
    Otherwise an alarming region qualifies while its attribution is
    unresolved, which is its state before any label has been drawn from it, or while its
    annotations name a class with no reference in service at this client.
    """
    out = []
    for r in regions:
        if r.alarm_episode:
            out.append((int(r.region), 'remediation' if r.rolled_back_before else 'alarm_episode',
                        str(r.episode_id)))
        elif r.alarming and (str(r.attribution) in ('', 'unresolved') or r.identified_class_unreferenced):
            out.append((int(r.region), 'pre_adoption_alarm', ''))
    return out


def scheduled_investigation_targets(regions: List[RegionStatus],
                                    trigger: str = 'scheduled') -> List[Tuple[int, str, str]]:
    """
    The investigation draw's regions in the region-balanced periodic control.

    `investigation_targets` selects regions that are alarming or carry an alarm-opened
    episode, which makes the ordinary ladder alarm-directed in its own right. The control
    keeps the same allocation, the same `investigation` purpose and the same `split` use
    mode, and chooses every region of its own frozen version instead. The allocation is
    kept because an inactive investigation draw passes its reservation to the candidate
    backlog, which would change the ladder's shape between the arms.

    No episode identifier is carried, because this arm opens no alarm episode.
    """
    return [(int(r.region), str(trigger), '') for r in regions]


def reserve(budget: int, st: "LifecycleSettings", learning_active: bool, n_validation: int,
            n_regional: int, n_investigation: int) -> Reservation:
    """
    Reserve the round's budget in priority order, under the per-round
    cap the caller has already applied. A draw that is inactive, or that cannot spend its
    reservation, passes the remainder down; the whole-window audit is never redistributed
    and the investigation draw takes what is left after priorities 1 to 4, at most
    `investigation_cap`. Whatever remains goes to the candidate backlog.

    With the default settings and a full budget of 100 that gives investigation 60 with
    audit and learning alone, 50 when validation runs, 40 when the regional draw runs and
    30 when both do.
    """
    left = max(0, int(budget))
    res = Reservation()
    res.audit = min(st.audit_draw, left); left -= res.audit
    if learning_active:
        res.learning = min(st.learning_draw, left); left -= res.learning
    if n_validation > 0:
        res.validation = min(st.val_draw, left); left -= res.validation
    if n_regional > 0:
        res.regional = min(st.region_draw, left); left -= res.regional
    if n_investigation > 0:
        res.investigation = min(left, st.investigation_cap); left -= res.investigation
    res.candidates = left
    return res


def plan_draws(budget: int, st: "LifecycleSettings", classes: List[ClassStatus],
               regions: List[RegionStatus], validation_trigger: str, evidence_mode: bool,
               learning_active: bool,
               refresh_blocking: Optional[Iterable[int]] = None,
               scheduled_investigation: bool = False) -> Tuple[Reservation, List[DrawPlan]]:
    """
    The round's allocation and the draws it pays for, in sampling order: the whole-window
    audit first, then the uniform regional draws (validation, the regional draw and
    investigation), then the classifier-selected learning draw, then candidates from the
    backlog, so that targeted selection never removes events before a uniform draw is
    taken. Reservation order and sampling order are separate and both are
    fixed here.

    `scheduled_investigation` replaces the investigation draw's alarm-directed region
    selection with the control's region-balanced one. Nothing else about the
    ladder differs between the arms.
    """
    by_class = {int(c.cls): c for c in classes}
    val_targets = validation_targets(classes, st.min_local_val, validation_trigger,
                                     refresh_blocking, exception_spends=not st.regional_tests)
    reg_targets = regional_targets(regions, by_class, st.region_cal_target,
                                   st.min_version_samples, evidence_mode)
    inv_targets = (scheduled_investigation_targets(regions) if scheduled_investigation
                   else investigation_targets(regions))
    res = reserve(budget, st, learning_active, len(val_targets), len(reg_targets), len(inv_targets))

    plans: List[DrawPlan] = [DrawPlan('audit', 'routine', res.audit)]

    # the odd validation label goes to the class with fewer local `val` labels
    val_order = [c for c, _ in sorted(val_targets, key=lambda t: (by_class[t[0]].local_val, t[0]))]
    val_share = share(res.validation, [c for c, _ in val_targets], val_order)
    for c, trigger in val_targets:
        # Every evidenced region, not only the most populated one.
        plans.append(DrawPlan('validation', trigger, val_share[c],
                              region=by_class[c].regions or by_class[c].region,
                              target=c, episode=by_class[c].exception_episode,
                              rank=val_order.index(c)))

    # the odd regional label goes to the region holding fewer eligible calibration labels
    by_region = {int(r.region): r for r in regions}
    reg_order = [r for r, _, _ in sorted(reg_targets, key=lambda t: (by_region[t[0]].eligible_cal, t[0]))]
    reg_share = share(res.regional, [r for r, _, _ in reg_targets], reg_order)
    for r, mode, trigger in reg_targets:
        plans.append(DrawPlan('calibration' if mode == 'calibration' else 'evidence', trigger,
                              reg_share[r], region=r, target=by_region[r].cls,
                              rank=reg_order.index(r)))

    if scheduled_investigation and inv_targets:
        # One plan over every region of this arm's own frozen version, allocated by the
        # region-balanced rule inside the draw. Splitting equally in advance, as the
        # alarm-directed path does, sends a region that can spend nothing its full share
        # and releases the remainder to the candidate backlog, which would change the
        # ladder's shape between the arms.
        plans.append(DrawPlan('investigation', inv_targets[0][1], res.investigation,
                              region=tuple(sorted(r for r, _, _ in inv_targets)),
                              target=None, episode='', rank=0, balanced=True))
    else:
        # the odd investigation label goes to the region with the lower identifier: a fixed,
        # deterministic rule, since nothing else orders these regions
        inv_order = sorted(r for r, _, _ in inv_targets)
        inv_share = share(res.investigation, inv_order, inv_order)
        for r, trigger, episode in inv_targets:
            plans.append(DrawPlan('investigation', trigger, inv_share[r], region=r,
                                  target=by_region[r].cls, episode=episode,
                                  rank=inv_order.index(r)))

    plans.append(DrawPlan('learning', 'routine', res.learning))
    # Every eligible draw stays in the list even when the budget ran out before reaching it,
    # because budget an earlier draw could not spend passes down to it. Only
    # the two that can never take a share of the spare, the audit and learning, are dropped
    # when they have nothing; a draw that is not eligible was never planned at all.
    keep = {'validation', 'calibration', 'evidence', 'investigation'}
    return res, ([p for p in plans if p.allocation > 0 or p.purpose in keep]
                 + [DrawPlan('candidate', 'candidate_backlog', res.candidates)])


def assign_uses(use_mode: str, n: int, rng: np.random.Generator, val_share: float,
                cal_share: float) -> List[str]:
    """
    The use a revealed label is put to, assigned at reveal and never reshuffled.
    Candidate labels train the classifier only, the regional draw's calibration mode is
    all calibration, the validation draw is all validation, and every other draw splits
    into validation, calibration and reference fitting.
    The explicit broad post-discovery fitting mode supplies both the classifier and
    reference fit; it never turns those labels into calibration or validation data.
    """
    if n <= 0:
        return []
    if use_mode == 'train':
        return ['train'] * n
    if use_mode == 'fit':
        return ['fit'] * n
    if use_mode == 'cal':
        return ['cal'] * n
    if use_mode == 'val':
        return ['val'] * n
    u = rng.random(n)
    return np.where(u < val_share, 'val', np.where(u < val_share + cal_share, 'cal', 'fit')).tolist()


def _regions_of(window_idx: np.ndarray, region_win: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    if np.array_equal(np.sort(window_idx), window_idx):
        return region_win[np.searchsorted(window_idx, chosen)]
    return np.array([region_win[np.where(window_idx == i)[0][0]] for i in chosen])


def audit_draw(window_idx: np.ndarray, ledger: AnnotationLedger, k: int,
               rng: np.random.Generator) -> np.ndarray:
    """The whole window less anything already labelled: the representative sample."""
    if k <= 0 or len(window_idx) == 0:
        return np.empty(0, dtype=np.int64)
    pool = np.setdiff1d(window_idx, ledger.indices())
    if len(pool) == 0:
        return np.empty(0, dtype=np.int64)
    return rng.choice(pool, size=min(k, len(pool)), replace=False)


def regional_draw(window_idx: np.ndarray, region_win: np.ndarray, regions: List[int],
                  ledger: AnnotationLedger, k: int,
                  rng: np.random.Generator) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Uniform within the given regions, by the frozen routing and independent of score.
    Serves the regional draw in both modes, the validation draw and the investigation
    draw, which differ in what they are for and in the use they assign, not in how they
    select. Returns the chosen indices and the region each came from, which the ledger
    records as provenance.
    """
    if k <= 0 or len(window_idx) == 0 or region_win is None or not regions:
        return np.empty(0, dtype=np.int64), None
    in_region = window_idx[np.isin(region_win, list(regions))]
    pool = np.setdiff1d(in_region, ledger.indices())
    if len(pool) == 0:
        return np.empty(0, dtype=np.int64), None
    chosen = rng.choice(pool, size=min(k, len(pool)), replace=False)
    return chosen, _regions_of(window_idx, region_win, chosen)


def balanced_regional_draw(window_idx: np.ndarray, region_win: np.ndarray, regions: List[int],
                           ledger: AnnotationLedger, k: int, rng: np.random.Generator,
                           server_round: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Equal allocation across the given regions of one window, the region-balanced selection
    of the periodic control: `floor(k / regions)` each, the remainder to regions in ascending
    identifier rotated by the round, and a region whose eligible rows are fewer than its
    allocation passing the shortfall to the remaining regions by the same rotation until
    none can absorb more. What no region can absorb is left unspent and buys nothing.

    Uniform within each region, by the frozen routing and independent of score, as
    `regional_draw` is. The difference is how the labels are shared out, not how one is
    chosen.
    """
    from acquisition_sessions import balanced_allocation
    empty = (np.empty(0, dtype=np.int64), None)
    if k <= 0 or len(window_idx) == 0 or region_win is None or not regions:
        return empty
    free = np.isin(window_idx, ledger.indices(), invert=True)
    capacity = {int(r): int(((region_win == int(r)) & free).sum()) for r in regions}
    allocation, _ = balanced_allocation(int(k), list(regions), int(server_round), capacity)
    chosen, came_from = [], []
    for r in sorted(allocation):
        if allocation[r] <= 0:
            continue
        pool = window_idx[(region_win == int(r)) & free]
        pool = np.setdiff1d(pool, ledger.indices())
        if not len(pool):
            continue
        take = rng.choice(pool, size=min(allocation[r], len(pool)), replace=False)
        chosen.append(take)
        came_from.append(np.full(len(take), int(r), dtype=np.int64))
    if not chosen:
        return empty
    return np.concatenate(chosen), np.concatenate(came_from)


def candidate_draw(backlog_idx: np.ndarray, backlog_scores: np.ndarray, k: int,
                   rng: np.random.Generator, pool_factor: int) -> np.ndarray:
    """The unresolved backlog by score, drawn uniformly from the top of the ranking."""
    if k <= 0 or len(backlog_idx) == 0:
        return np.empty(0, dtype=np.int64)
    return backlog_idx[select_for_annotation(backlog_scores, k, rng, pool_factor)]


def learning_draw(window_idx: np.ndarray, backlog_idx: np.ndarray, ledger: AnnotationLedger,
                  feats: np.ndarray, weights: List[np.ndarray], class_of_neuron: Dict[int, int],
                  in_learning: List[int], k: int,
                  rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Events the current classifier predicts as a class inside its learning window, with the
    class it predicted for each. That prediction is the event's target in the selection
    record: it is what the draw was aiming at, it is known before any label is revealed,
    and with several classes in their learning window at once one target for the whole
    draw would lose which class each label was sought for.
    """
    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    if k <= 0 or not in_learning:
        return empty
    pool = np.setdiff1d(np.union1d(window_idx, backlog_idx), ledger.indices())
    if len(pool) == 0:
        return empty
    pred = route_numpy(weights, feats[pool], class_of_neuron)
    keep = np.isin(pred, in_learning)
    cand, cand_pred = pool[keep], pred[keep]
    if len(cand) == 0:
        return empty
    take = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
    return cand[take], cand_pred[take]


def post_discovery_draw(roles: Dict, ledger: AnnotationLedger, known: List[int],
                        initial: List[int], server_round: int, stream: StreamSettings,
                        st: LifecycleSettings, regular_spent: int,
                        rng: np.random.Generator) -> Tuple[np.ndarray, int, int]:
    """Uniform acquisition from all observed, unlabelled rows after a class is confirmed.

    The pool uses presentation clocks and identities only, never hidden labels or
    classifier predictions. Unflagged events remain eligible. The explicit
    post-discovery limit includes the ordinary draws already paid for this round.
    Returns chosen rows, the remaining allocation, and the eligible pool size.
    """
    m = stream.monitoring_round(server_round)
    if (st.post_discovery_budget_per_client == 0 or not set(known) - set(initial)
            or not 1 <= m <= stream.monitoring_rounds + st.post_discovery_drain_rounds):
        return np.empty(0, dtype=np.int64), 0, 0
    windows = [np.asarray(w, dtype=np.int64) for r, w in roles['windows'].items() if int(r) <= m]
    observed = np.concatenate(windows) if windows else np.empty(0, dtype=np.int64)
    pool = np.setdiff1d(observed, ledger.indices())
    budget = max(0, min(st.post_discovery_budget_per_client - regular_spent,
                        st.total_budget - len(ledger.entries)))
    chosen = rng.choice(pool, size=min(budget, len(pool)), replace=False)
    return chosen, budget, len(pool)


@dataclass
class DrawResult:
    """What one planned draw selected: the events, the region each came from where the draw
    was regional, and the target recorded per event where the draw picked each for its own
    class. `targets` is None when the plan's single target stands for every event."""

    indices: np.ndarray
    regions: Optional[np.ndarray] = None
    targets: Optional[np.ndarray] = None


def sample_plan(plan: DrawPlan, window_idx: np.ndarray, region_win: Optional[np.ndarray],
                backlog_idx: np.ndarray, backlog_scores: np.ndarray, ledger: AnnotationLedger,
                feats: np.ndarray, weights: List[np.ndarray], class_of_neuron: Dict[int, int],
                in_learning: List[int], st: "LifecycleSettings",
                rng: np.random.Generator, server_round: int = 0) -> DrawResult:
    """The events one planned draw reveals, with their provenance and their targets."""
    if plan.purpose == 'audit':
        return DrawResult(audit_draw(window_idx, ledger, plan.allocation, rng))
    if plan.purpose in ('validation', 'calibration', 'evidence', 'investigation'):
        if not plan.regions:
            return DrawResult(np.empty(0, dtype=np.int64))
        if plan.balanced:
            chosen, regions_of = balanced_regional_draw(
                window_idx, region_win, list(plan.regions), ledger, plan.allocation, rng,
                server_round)
            return DrawResult(chosen, regions_of)
        chosen, regions_of = regional_draw(window_idx, region_win, list(plan.regions), ledger,
                                           plan.allocation, rng)
        return DrawResult(chosen, regions_of)
    if plan.purpose == 'learning':
        chosen, predicted = learning_draw(window_idx, backlog_idx, ledger, feats, weights,
                                          class_of_neuron, in_learning, plan.allocation, rng)
        return DrawResult(chosen, None, predicted)
    if plan.purpose == 'candidate':
        return DrawResult(candidate_draw(backlog_idx, backlog_scores, plan.allocation, rng,
                                         st.pool_factor))
    raise ValueError(f'unknown draw purpose {plan.purpose!r}')


def execute_draws(plans: List[DrawPlan], sample, reveal,
                  st: "LifecycleSettings") -> Tuple[Dict[str, int], int]:
    """
    Run the planned draws in sampling order, passing down what a draw cannot spend.
    Unspent budget is recorded and creates no labels elsewhere.

    A draw that finds a smaller pool than its reservation, or no routing to select
    within, leaves the difference spare. Before each budget group is sampled it takes
    what it can of the spare, up to the ceiling of `group_cap`, shared among its plans by
    the same rank the reservation used; a group reserved nothing because the budget ran
    out before reaching it is still there to take its share. Whatever the candidate
    backlog cannot spend either is returned as unused and buys nothing.

    The whole-window audit is an exception: its reservation is never redistributed, so a
    window too small to fill it leaves the rest unspent. The groups in `NO_REDISTRIBUTION`
    are treated the same way. The returned unused count covers both, what no draw could
    take and what those groups withheld, since unspent budget is recorded and buys nothing.
    Because sampling order is fixed, the learning draw runs after investigation, and it
    sits above every source of spare in the reservation order, so it neither takes a share
    nor gives one to anything but the backlog.
    """
    spare, withheld, spent = 0, 0, {}
    order: List[str] = []
    groups: Dict[str, List[DrawPlan]] = {}
    for p in plans:
        g = GROUP_OF_PURPOSE[p.purpose]
        if g not in groups:
            order.append(g)
            groups[g] = []
        groups[g].append(p)
    for g in order:
        members = groups[g]
        cap = group_cap(g, st)
        if spare > 0 and cap != 0:
            held = sum(int(p.allocation) for p in members)
            take = spare if cap is None else max(0, min(spare, int(cap) - held))
            if take > 0:
                keys = list(range(len(members)))
                extra = share(take, keys, sorted(keys, key=lambda i: (members[i].rank, i)))
                for i, p in enumerate(members):
                    p.allocation += extra[i]
                spare -= take
        for plan in members:
            got = reveal(plan, sample(plan))
            spent[plan.purpose] = spent.get(plan.purpose, 0) + int(got)
            short = max(0, int(plan.allocation) - int(got))
            if g in NO_REDISTRIBUTION:
                withheld += short            # recorded, but never redistributed
            else:
                spare += short
    return spent, spare + withheld


def draw_yield(ledger: AnnotationLedger, server_round: int) -> Dict[Tuple[str, int], Tuple[int, int]]:
    """
    Per purpose and target class in one round, the labels the draw revealed and how many
    of them were of the target class (ten draws do not yield ten labels of the class).
    The report gives the yield beside every gate 2 figure.
    """
    rounds, purposes = ledger.rounds(), ledger.purposes()
    targets, labels = ledger.targets(), ledger.labels()
    out: Dict[Tuple[str, int], Tuple[int, int]] = {}
    for r, p, t, lab in zip(rounds.tolist(), purposes.tolist(), targets.tolist(), labels.tolist()):
        if int(r) != int(server_round):
            continue
        key = (str(p), int(t))
        spent, got = out.get(key, (0, 0))
        out[key] = (spent + 1, got + (1 if int(t) >= 0 and int(lab) == int(t) else 0))
    return out


# --------------------------------------------------------------------- what the allocator reads
def validation_sources(ledger: AnnotationLedger, rows: np.ndarray,
                       figure: Optional[Callable[[np.ndarray], float]] = None) -> Dict[str, object]:
    """Split the rows one gate evaluated into reserve and targeted evidence.

    `rows` are ledger indices, and they are the rows the decision actually read, after its
    own age, episode and version filtering. Counting the whole ledger instead would
    describe a different population from the one the gate decided on.

    `figure` is the gate's own quantity over a set of rows, the flagged share or the routed
    share. Given one, the result each source alone would have produced is returned beside
    the counts, so a decision taken on the joint evidence can be read against either half.
    The decision itself is taken on the joint evidence under the same threshold.
    """
    rows = np.asarray(rows, dtype=np.int64)
    out: Dict[str, object] = {'reserve': 0, 'targeted': 0, 'total': 0}
    if not len(rows) or not len(ledger.entries):
        if figure is not None:
            out.update(reserve_figure=float('nan'), targeted_figure=float('nan'),
                       figure=float('nan'))
        return out
    index, roles = ledger.indices(), ledger.roles()
    keep = np.isin(index, rows)
    kept, is_reserve = index[keep], roles[keep] == RESERVE_ROLE
    out['reserve'] = int(is_reserve.sum())
    out['total'] = int(keep.sum())
    out['targeted'] = out['total'] - out['reserve']
    if figure is not None:
        reserve_rows, targeted_rows = kept[is_reserve], kept[~is_reserve]
        out['reserve_figure'] = float(figure(reserve_rows)) if len(reserve_rows) else float('nan')
        out['targeted_figure'] = float(figure(targeted_rows)) if len(targeted_rows) else float('nan')
        out['figure'] = float(figure(kept)) if len(kept) else float('nan')
    return out


def known_class_routing_by_source(weights: List[np.ndarray], neuron_class: Dict[int, int],
                                  feats: np.ndarray, ledger: AnnotationLedger,
                                  classes: List[int]) -> Dict[int, Dict[str, object]]:
    """A2's routed share and count per class, separated by acquisition source.

    Only a confirmed class has validation rows in the ledger. An initial class is read on
    the site's historical validation rows, which carry no acquisition source at all, and is
    absent here; the caller reports it as historical.
    """
    def routed(rows):
        return float((route_numpy(weights, feats[rows], neuron_class) == cls).mean())

    out: Dict[int, Dict[str, object]] = {}
    for c in classes:
        cls = int(c)
        rows = (ledger.indices()[(ledger.labels() == cls) & (ledger.uses() == 'val')]
                if len(ledger.entries) else np.empty(0, dtype=np.int64))
        out[cls] = validation_sources(ledger, rows, figure=routed)
    return out


def eligible_calibration_counts(version: DetectorVersion, feats: np.ndarray,
                                ledger: AnnotationLedger) -> Dict[int, int]:
    """
    Eligible calibration labels per region of the version in service: how far each region
    is from `region_cal_target`. This is the quantity the regional draw's mode switch
    reads, not the count behind a provisional baseline, which can be set on fewer.
    """
    pool = audit_pool(ledger, version)
    if len(pool) == 0:
        return {}
    reg = version.route(feats[pool])
    return {int(r): int((reg == r).sum()) for r in np.unique(reg)}


# These three values control acquisition: a draw targets what they say it targets.
#
# Two sets of regions have to be kept apart and are easy to confuse. The *evidenced* set
# is every region the class's labelled examples reach, and `observed_routing` always
# returns all of it. The *targeted* set is what a draw samples, and the share threshold
# and the cap narrow it. Reporting carries the evidenced set so an omitted region stays
# visible; acquisition uses the targeted set.
MIN_ROUTING_EVIDENCE = 10       # labelled examples before observed routing counts as established
MIN_ROUTING_SHARE = 0.10        # below this share of the evidence a region is recorded, not targeted
MAX_TARGET_REGIONS = 3          # a sampling-budget ceiling on the targeted set, never on the record


def named_region(cls: int, version: DetectorVersion) -> Optional[int]:
    """The region named after the class: the output the frozen version assigns it.

    This is what "correct classification" means, and it is the semantics of the
    `region_c{cls}` and `post_region_c{cls}` metrics. It is not evidence that the class's
    examples route there, and it must not direct acquisition on its own.
    """
    return int(cls) if int(cls) in version.neuron_class.values() else None


def observed_routing(cls: int, version: DetectorVersion, feats: np.ndarray,
                     ledger: AnnotationLedger) -> Dict[str, object]:
    """Where this class's labelled examples actually route under the version in service.

    The full distribution is retained, with counts, the version it was measured under and
    an explicit sufficiency flag. A dominant region never conceals a minority one: every
    region the evidence touches appears in `counts`, whether or not it is targeted.

    The evidence comes from labels drawn by several mechanisms, so the distribution
    describes those labels rather than the class. `purposes` records which, so a
    distribution resting only on classifier-selected or region-targeted labels can be
    read as such.
    """
    labels = ledger.labels()
    idx = ledger.indices()[labels == int(cls)] if len(labels) else np.empty(0, dtype=np.int64)
    out = {'cls': int(cls), 'named': named_region(cls, version),
           'version': int(getattr(version, 'number', -1)),
           'counts': {}, 'total': int(len(idx)), 'established': False, 'purposes': {}}
    if len(idx) == 0:
        return out
    routed = version.route(feats[idx])
    values, counts = np.unique(routed, return_counts=True)
    out['counts'] = {int(v): int(c) for v, c in zip(values, counts)}
    out['established'] = bool(len(idx) >= MIN_ROUTING_EVIDENCE)
    try:
        purposes = ledger.purposes()[labels == int(cls)]
        kinds, n = np.unique(purposes, return_counts=True)
        out['purposes'] = {str(k): int(c) for k, c in zip(kinds, n)}
    except (AttributeError, TypeError, ValueError):
        pass
    return out


def acquisition_regions(cls: int, version: DetectorVersion, feats: np.ndarray,
                        ledger: AnnotationLedger) -> Tuple[Tuple[int, ...], bool]:
    """The regions a draw for this class should sample, and whether evidence established them.

    Three cases, because "not enough evidence to establish routing" must not be read as
    "ignore the evidence".

    Established, at least `MIN_ROUTING_EVIDENCE` labelled examples: sample the regions
    those examples route to, most populated first, narrowed by the share threshold and
    the cap.

    Thin, some evidence but less than that: sample the regions the evidence points at
    *and* the named region, and report the routing as unestablished. A scarce site
    under heterogeneous exposure is exactly the case that stays thin for a long time, and
    sending its draws to a region its few examples demonstrably avoid leaves its
    validation shortage unable to clear.

    None at all: the named region, flagged unestablished. Nothing else is known.

    The second element of the return is whether evidence *established* the routing, not
    whether the regions came from evidence. Callers that need the distinction between the
    evidenced and the targeted set read `observed_routing`.
    """
    routing = observed_routing(cls, version, feats, ledger)
    named = routing['named']
    counts = routing['counts']
    if not counts:
        return ((int(named),) if named is not None else ()), False
    total = routing['total']
    ranked = [int(r) for r, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    if routing['established']:
        kept = [r for r in ranked if counts[r] >= MIN_ROUTING_SHARE*total][:MAX_TARGET_REGIONS]
        if kept:
            return tuple(kept), True
    # Thin: explore what the evidence points at, keeping the named region in the set so a
    # class that does route to its own region is not abandoned on a few stray examples.
    explore = ranked[:MAX_TARGET_REGIONS]
    if named is not None and named not in explore:
        explore = explore[:max(1, MAX_TARGET_REGIONS-1)] + [int(named)]
    return tuple(explore), False


def region_of_class(cls: int, version: DetectorVersion, feats: np.ndarray,
                    ledger: AnnotationLedger) -> Optional[int]:
    """The single region a draw for this class should sample first.

    Kept for callers that need one region. It is the most populated region the class's
    own labels route to where evidence establishes that, and the named region otherwise.
    It is not the named region merely because the frozen model holds a neuron for the
    class, since the class's examples may never reach that region. Use `named_region`
    where the named region is what is wanted, and `acquisition_regions` where a draw needs
    the whole evidenced set.
    """
    regions, _ = acquisition_regions(cls, version, feats, ledger)
    return int(regions[0]) if regions else None


def _routing_fields(cls, version, feats, ledger):
    """The routing a ClassStatus carries: the evidenced set, its first member, and whether
    evidence established it rather than the named region standing in."""
    regions, established = acquisition_regions(cls, version, feats, ledger)
    return {'region': int(regions[0]) if regions else None,
            'regions': tuple(int(r) for r in regions),
            'routing_established': bool(established)}


def class_statuses(known: List[int], version: DetectorVersion, feats: np.ndarray,
                   ledger: AnnotationLedger, in_learning: List[int], st: LifecycleSettings,
                   records: Optional[Dict[int, "ClassRecord"]] = None,
                   episodes: Optional[Dict[str, "Episode"]] = None) -> List[ClassStatus]:
    """
    One status per class the federation has confirmed, from what this client holds: its
    operational state, the labels it has of the class, and whether an exception episode is
    open for its region. A class with enough `fit` labels for a candidate but fewer than
    `min_local_val` validation labels is a local candidate in insufficient validation.
    """
    labels, uses = ledger.labels(), ledger.uses()
    records = records or {}
    episodes = episodes or {}
    out = []
    for c in sorted(int(c) for c in known):
        record = records.get(c)
        has_ref = c in version.known
        state = record.state if record is not None else (LOCAL if has_ref else INFORMED)
        n_val = int(((labels == c) & (uses == 'val')).sum()) if len(labels) else 0
        n_fit = int(((labels == c) & (uses == 'fit')).sum()) if len(labels) else 0
        open_exception = [e for e in episodes.values()
                          if e.open and e.opener == EXCEPTION and int(e.cls) == c]
        out.append(ClassStatus(
            cls=c,
            state=state,
            **_routing_fields(c, version, feats, ledger),
            local_val=n_val,
            local_fit=n_fit,
            in_learning=c in in_learning,
            candidate_pending_validation=(not has_ref and n_fit >= st.min_version_samples
                                          and n_val < st.min_local_val),
            exception_open=bool(open_exception),
            exception_episode=open_exception[0].episode_id if open_exception else '',
            rolled_back_before=bool(record is not None and record.failures),
        ))
    return out


def region_statuses(version: DetectorVersion, feats: np.ndarray, ledger: AnnotationLedger,
                    report: Optional["WindowReport"], eligible_cal: Dict[int, int],
                    rule, records: Optional[Dict[int, "ClassRecord"]] = None,
                    episodes: Optional[Dict[str, "Episode"]] = None,
                    repeat: Optional[Iterable[int]] = None,
                    confirmed: Optional[List[int]] = None,
                    min_val: int = 10, max_flag: float = 0.2) -> List[RegionStatus]:
    """
    Return allocator statuses for the regions of the version in service.

    AlarmRule requires a current window with at least min_region rows and
    a finite statistic. An eligible region alarms on a local crossing or
    a federation alert from either branch in the preceding round. A bare
    float enables both thresholds at that value.

    The statuses also describe regional evidence, open alarm episodes and
    eligibility for calibration and evidence draws.
    """
    records = records or {}
    episodes = episodes or {}
    rule = AlarmRule.coerce(rule)
    refill = {int(r) for r in (repeat or [])}
    open_alarms = {int(e.region): e for e in episodes.values() if e.open and e.opener == ALARM}
    windows = ({int(rw.region): rw for rw in report.regions} if report is not None else {})
    labels = ledger.labels()
    routed = version.route(feats[ledger.indices()]) if len(labels) else np.empty(0, dtype=np.int64)
    out = []
    for r in version.regions:
        rw = windows.get(int(r))
        alarming = rw is not None and rule.alarms_window(rw)
        seen = labels[routed == int(r)] if len(labels) else np.empty(0, dtype=np.int64)
        nul = version.null.get(r) or {}
        episode = open_alarms.get(int(r))
        record = records.get(int(r))
        # The attribution decides whether the region is resolved, whatever has been labelled
        # there: a region whose annotations are all of a class its own reference covers has
        # not been resolved, and the investigation draw stays eligible on it
        attribution = attribute_region(version, feats, ledger, int(r), confirmed or list(version.known),
                                       min_val, max_flag)
        out.append(RegionStatus(
            region=int(r),
            cls=None if int(r) == -1 else int(r),
            eligible_cal=int(eligible_cal.get(int(r), 0)),
            full_rate_null=fully_supported(nul),
            alarming=alarming,
            attribution=attribution.attribution,
            alarm_episode=episode is not None,
            episode_id=episode.episode_id if episode is not None else '',
            identified_class_unreferenced=bool(len(seen) and not np.isin(seen, list(version.known)).all()),
            repeat_calibration=int(r) in refill,
            rolled_back_before=bool(record is not None and record.failures),
        ))
    return out

# ----------------------------------------------------------------------------- rollback
@dataclass
class Rebuild:
    """The candidate a rollback builds, and what it cost."""

    reference: Optional[ReferenceStats]
    fallback: Optional[int]                       # the snapshot in service until it passes
    kept: List[int] = field(default_factory=list)       # classes the rebuilt candidate holds
    dropped: List[int] = field(default_factory=list)    # classes it does not: `pending`, held by rollback
    revisions: Dict[int, ReferenceRevision] = field(default_factory=dict)
    unsupported: List[int] = field(default_factory=list)   # regions left without a baseline
    excluded_cal: List[int] = field(default_factory=list)  # classes whose calibration labels were dropped


def revision_in_service(store, active: int, cls: int, rejected: Iterable[str]) -> Optional[Tuple[int, ReferenceRevision]]:
    """
    The newest accepted snapshot at or below `active` that holds a reference for the class
    under a revision this client has not rejected, and that revision. None where the class
    has no surviving reference.
    """
    bad = set(str(r) for r in rejected)
    index = store.index()
    for k in sorted((k for k in index if int(k) <= int(active)), reverse=True):
        for detail in index[k].get('revision_detail', []):
            if int(detail['cls']) != int(cls) or str(detail['revision_id']) in bad:
                continue
            return int(k), ReferenceRevision(int(detail['cls']), str(detail['source']),
                                             int(detail['introduced_in']),
                                             detail.get('published_round'))
    return None


def rebuild_after_rollback(store, active: int, fallback: Optional[int], rejected: Iterable[str],
                           feats: np.ndarray, y: np.ndarray, fit_idx: np.ndarray,
                           cal_idx: np.ndarray, ledger: AnnotationLedger,
                           initial_classes: List[int], st: LifecycleSettings) -> Rebuild:
    """
    Rebuild the version a rollback leaves behind. The candidate takes the fallback
    snapshot's references plus every reference accepted after it except the rejected ones,
    each class from the newest snapshot that introduced a revision still standing.

    The threshold is recalibrated on this client's own calibration data with the
    calibration labels of any class the candidate holds no reference for excluded from the
    population: a class the version cannot represent must not set the threshold that
    decides whether its traffic is flagged. Routing is refrozen by the caller, which
    builds the version.

    The rebuilt candidate is a new combination and the caller re-gates it on every gate.
    Regional labels drawn under the replaced version do not count for it, so
    the regions whose routing changed are unsupported until the regional draw refills
    them, and that cost is reported here.
    """
    bad = set(str(r) for r in rejected)
    if fallback is None:
        return Rebuild(reference=None, fallback=None)
    base = store.load(int(fallback))
    if base is None or base.ref is None:
        return Rebuild(reference=None, fallback=int(fallback))
    ref = copy.deepcopy(base.ref)
    kept, dropped, revisions = [], [], {}
    classes = sorted({int(c) for c in base.known}
                     | {int(d['cls']) for k, e in store.index().items() if int(k) <= int(active)
                        for d in e.get('revision_detail', [])})
    for c in classes:
        found = revision_in_service(store, int(active), c, bad)
        if found is None:
            ref.drop_class(c)
            dropped.append(c)
            continue
        number, revision = found
        holder = store.load(number)
        if holder is None or c not in holder.ref.means:
            ref.drop_class(c)
            dropped.append(c)
            continue
        ref.copy_class_from(holder.ref, c)
        revisions[c] = revision
        kept.append(c)
    # a class the candidate cannot represent must not set the threshold for its own traffic
    labels, uses = ledger.labels(), ledger.uses()
    excluded = sorted(set(int(c) for c in np.unique(labels)) - set(kept)) if len(labels) else []
    cal_extra = np.empty(0, dtype=np.int64)
    if len(labels):
        eligible = (ledger.roles() == 'audit') & (uses == 'cal') & np.isin(labels, kept)
        cal_extra = ledger.indices()[eligible]
    cal_set = np.concatenate([np.asarray(cal_idx, dtype=np.int64), cal_extra]).astype(np.int64)
    keep_hist = np.isin(y[cal_set], kept) if len(cal_set) else np.zeros(0, dtype=bool)
    if keep_hist.any():
        cal_set = cal_set[keep_hist]
    ref.calibrate(feats[threshold_rows(cal_set, st)], st.fpr)
    return Rebuild(reference=ref, fallback=int(fallback), kept=sorted(kept), dropped=sorted(dropped),
                   revisions=revisions, unsupported=sorted(kept), excluded_cal=excluded)


def reconcile_rebuild(store, ctx: Optional[Dict], version: DetectorVersion,
                      rejected: Iterable[str]) -> Optional[Dict]:
    """
    A version accepted by the ordinary path supersedes the starting point a pending
    rebuild recorded. The rebuild is there to bring back classes a rollback left behind;
    those the new version already holds need nothing, and any still missing must be sought
    from the version now in service rather than from the older one the rollback recorded.
    Without this an accepted rebuild would install a combination older than the references
    in service and drop what the ordinary adoption had just added.

    Returns the updated context, or None where nothing is left to restore.
    """
    if not ctx:
        return None
    outstanding = []
    for c in ctx.get('kept', []):
        if int(c) in version.known:
            continue
        if revision_in_service(store, int(version.number), int(c), rejected) is not None:
            outstanding.append(int(c))
    if not outstanding:
        return None
    return {**ctx, 'from': int(version.number), 'fallback': int(version.number),
            'kept': sorted(outstanding)}


# ----------------------------------------------------------------------------- shadow
@dataclass
class ShadowComparison:
    """What adoption changed, measured directly rather than inferred from before and after:
    the same window scored under the version in service and under the one it
    replaced, region by region."""

    version: int
    shadow: int
    regions: List[RegionWindow] = field(default_factory=list)
    flagged: int = 0
    n: int = 0
    threshold: float = float('nan')
    report: Optional[WindowReport] = None      # the window under the shadow, for the score distribution

    def as_metrics(self) -> Dict[str, float]:
        out = {'shadow_version': int(self.shadow), 'shadow_win_flag_total': int(self.flagged),
               'shadow_win_n_total': int(self.n)}
        for rw in self.regions:
            out[f'shadow_win_n_{rw.key}'] = int(rw.n)
            out[f'shadow_win_flag_{rw.key}'] = int(rw.flagged)
            if rw.rate_reason:
                out[f'shadow_win_lpr_{rw.key}'] = float(rw.lp_rate) if np.isfinite(rw.lp_rate) else 1.0
            else:
                out[f'shadow_win_zr_{rw.key}'] = float(rw.z_rate) if np.isfinite(rw.z_rate) else -99.0
                out[f'shadow_win_zm_{rw.key}'] = float(rw.z_mmd) if np.isfinite(rw.z_mmd) else -99.0
        return out


def shadow_scores(shadow: Optional[DetectorVersion], feats: np.ndarray, window_idx: np.ndarray,
                  fit_idx: np.ndarray, st: LifecycleSettings, seed: int,
                  version_number: int) -> Optional[ShadowComparison]:
    """
    Score this round's window under the version adoption replaced. The shadow is a
    measurement device and never the fallback of a rollback, because the shadow of the
    latest adoption may itself hold the rejected revision.

    It draws on its own generator, seeded from the round and the client, so that adding or
    removing the shadow cannot move the live monitoring or annotation draws by one step.
    """
    if shadow is None or len(window_idx) == 0:
        return None
    rng = np.random.default_rng(int(seed))
    # under version 2 the shadow carries the rate evidence only: it is a measurement, and
    # the permutation MMD would double the monitor's cost for it
    report = monitor_window(shadow, feats, window_idx, fit_idx, st, rng, with_mmd=False)
    return ShadowComparison(version=int(version_number), shadow=int(shadow.number),
                            regions=report.regions, flagged=int(report.flagged.sum()),
                            n=int(len(window_idx)), threshold=float(shadow.ref.threshold),
                            report=report)


# ----------------------------------------------------------------------------- gates
@dataclass
class CandidateReport:
    """A candidate version and its three gates, with their evidence."""

    candidate: ReferenceStats
    new_classes: List[int]
    fpr_val: float
    g1_n: int
    gate1: bool
    flag_new: Dict[int, float]
    flag_new_audit: Dict[int, float]
    flag_new_learn: Dict[int, float]
    flag_queue: Dict[int, float]
    gate2: bool
    n_val: Dict[int, Tuple[int, int]]
    g2_counts: Dict[int, Tuple[int, int, int, int]]     # audit flagged, audit n, learning flagged, learning n
    retained: float
    unresolved_n: int
    gate3: bool
    gate3_untested: bool
    source: str = 'local'                                # what the candidate's new references are
    outcome1: Optional[GateOutcome] = None
    outcome2: Dict[int, GateOutcome] = field(default_factory=dict)
    outcome3: Optional[GateOutcome] = None
    # Gate 2 reads reserve and targeted validation evidence jointly under the same
    # thresholds, and reports its counts and its result separated by source. These are
    # over exactly the rows gate 2 evaluated, per class: (reserve n, targeted n) and the
    # flagged share each source alone would have given.
    n_val_source: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    flag_new_reserve: Dict[int, float] = field(default_factory=dict)
    flag_new_targeted: Dict[int, float] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        """
        Whether the candidate may enter service. Gate 1 must pass, no evaluable gate may
        fail, and a local candidate additionally needs gate 2 evaluable; a shared
        candidate whose gate 2 is not evaluable is adopted provisionally.
        """
        if self.outcome1.outcome != PASS or self.outcome3.outcome == FAIL:
            return False
        for c in self.new_classes:
            ok, _ = adoption_allowed(self.source, self.outcome1, self.outcome2[c], self.outcome3)
            if not ok:
                return False
        return True

    def blocked_by(self, cls: int) -> str:
        """The gate that held this class back, empty where nothing did."""
        _, why = adoption_allowed(self.source, self.outcome1, self.outcome2[int(cls)], self.outcome3)
        return why

    def blocking_outcome(self, cls: int) -> Optional[GateOutcome]:
        """
        The outcome behind `blocked_by`, so a recorded failure carries the gate that failed
        with its own figure and evidence count. Gate 1 and gate 3 are version-wide and gate
        2 is the class's own; recording the class's gate 2 for a gate 1 or gate 3 refusal
        would file the wrong number against it.
        """
        why = self.blocked_by(cls)
        if not why:
            return None
        if why == 'gate 1':
            return self.outcome1
        if why == 'gate 3':
            return self.outcome3
        return self.outcome2[int(cls)]


# ----------------------------------------------------------------- A2, readiness and routing refresh
# The levels of the A2 readiness check and routing refresh.
A2_READY_SHARE = 0.5            # a local candidate waits below this share of its validation labels in its region
A2_REFRESH_SHARE = 0.9          # a refresh needs the live weights to route at least this share
A2_REFRESH_GAIN = 0.2           # and to beat the frozen weights by at least this much
A2_REBUILD_EVERY_CHECKS = 3     # at most one routing rebuild per class in this many checks
A2_NONREGRESSION = 0.0          # the other classes' own-region share may not fall at all
A2_MIN_KNOWN_VAL = 30           # a class with fewer validation rows fails the check closed


def a2_regressions(candidate: Dict[int, Tuple[float, int]],
                   incumbent: Dict[int, Tuple[float, int]],
                   min_known_val: int = A2_MIN_KNOWN_VAL,
                   tolerance: float = A2_NONREGRESSION) -> List[int]:
    """
    A2's non-regression check: the classes that refuse a routing refresh.

    Each entry is `(share routed to the class's own region, rows the share was read on)`
    from `known_class_routing`. A class fails closed below `min_known_val` rows, fails on a
    non-finite share on either side, and fails when the candidate routes worse than the
    incumbent by more than `tolerance`. An empty list is the only outcome that permits the
    refresh.

    The client and the tests call this one function, so the decision under test is the
    decision the client makes.
    """
    out = []
    for c in sorted(candidate):
        new_share, n = candidate[c]
        old_share = incumbent.get(int(c), (float('nan'), 0))[0]
        if (int(n) < int(min_known_val) or not np.isfinite(new_share)
                or not np.isfinite(old_share)
                or not (new_share >= old_share - float(tolerance))):
            out.append(int(c))
    return out


def routing_shares(cls: int, weights: List[np.ndarray], neuron_class: Dict[int, int],
                   feats: np.ndarray, ledger: AnnotationLedger, version_number: int,
                   since_round: int, min_n: int) -> Tuple[float, int]:
    """
    A2: the share of the class's validation-use labels that the given weights route to the
    class's region. The labels are those drawn under the version in service; where those
    are fewer than `min_n`, the validation labels of the last rounds from `since_round`
    are added. Returns the share, nan with no labels, and the count.
    """
    idx = ledger.indices()
    if len(idx) == 0:
        return float('nan'), 0
    lab, uses, vers, rounds = ledger.labels(), ledger.uses(), ledger.versions(), ledger.rounds()
    base = (lab == int(cls)) & (uses == 'val')
    sel = base & (vers == int(version_number))
    if int(sel.sum()) < int(min_n):
        sel = base & ((vers == int(version_number)) | (rounds >= int(since_round)))
    n = int(sel.sum())
    if n == 0:
        return float('nan'), 0
    routed = route_numpy(weights, feats[idx[sel]], neuron_class)
    return float((routed == int(cls)).mean()), n


def known_class_routing(weights: List[np.ndarray], neuron_class: Dict[int, int], feats: np.ndarray,
                        y: np.ndarray, val_idx: np.ndarray, classes: List[int],
                        ledger: Optional[AnnotationLedger] = None,
                        initial_classes: Optional[List[int]] = None) -> Dict[int, Tuple[float, int]]:
    """
    A2: per class, the share of its permitted validation evidence routed to its own region,
    and the count. An initial class is read on the site's historical validation rows;
    a confirmed class, which has none, on its validation-use labels in the ledger. The
    non-regression check of a routing refresh reads this for every class with a
    reference in service other than the ones the refresh is for, and fails closed below
    `A2_MIN_KNOWN_VAL` rows.
    """
    out: Dict[int, Tuple[float, int]] = {}
    initial = set(int(c) for c in (initial_classes if initial_classes is not None else classes))
    pred = route_numpy(weights, feats[val_idx], neuron_class) if len(val_idx) else np.empty(0, dtype=np.int64)
    lab = ledger.labels() if ledger is not None and len(ledger.entries) else np.empty(0, dtype=np.int64)
    uses = ledger.uses() if ledger is not None and len(ledger.entries) else np.empty(0, dtype=object)
    idx = ledger.indices() if ledger is not None and len(ledger.entries) else np.empty(0, dtype=np.int64)
    for c in classes:
        if int(c) in initial:
            mk = y[val_idx] == int(c) if len(val_idx) else np.zeros(0, dtype=bool)
            out[int(c)] = ((float((pred[mk] == int(c)).mean()) if mk.sum() else float('nan')), int(mk.sum()))
        else:
            sel = (lab == int(c)) & (uses == 'val') if len(idx) else np.zeros(0, dtype=bool)
            rows = idx[sel] if len(idx) else np.empty(0, dtype=np.int64)
            routed = route_numpy(weights, feats[rows], neuron_class) if len(rows) else np.empty(0, dtype=np.int64)
            out[int(c)] = ((float((routed == int(c)).mean()) if len(rows) else float('nan')), int(len(rows)))
    return out


def affected_regions(version: DetectorVersion, new_weights: List[np.ndarray], neuron_class: Dict[int, int],
                     feats: np.ndarray, probe_idx: np.ndarray, min_region: int) -> Dict[int, Dict[str, object]]:
    """
    A2: which regions a rebuild with `new_weights` changes, on a fixed probe of the site's
    own rows. A region is unaffected only if the probe rows routed to it are the same set
    under both routings and at least `min_region` of them; a region with fewer probe rows
    is affected. This is a finite probe and not a proof that the mapping is unchanged;
    the counts moved out and in are recorded with the rebuild.
    """
    old = version.route(feats[probe_idx])
    new = route_numpy(new_weights, feats[probe_idx], neuron_class)
    regions = sorted(set(int(r) for r in version.regions) | set(int(v) for v in neuron_class.values()) | {-1})
    out: Dict[int, Dict[str, object]] = {}
    for r in regions:
        was, now = old == r, new == r
        n, moved_out, moved_in = int(was.sum()), int((was & ~now).sum()), int((~was & now).sum())
        out[int(r)] = {'n_probe': n, 'moved_out': moved_out, 'moved_in': moved_in,
                       'affected': bool(n < int(min_region) or moved_out or moved_in)}
    return out


def eligible_new_classes(ledger: AnnotationLedger, version: DetectorVersion, known: List[int],
                         min_version_samples: int) -> List[int]:
    """
    Confirmed classes that hold enough reference-fitting labels for a local candidate: one
    the version has no reference for, or one it holds the federation's reference for.

    The second is local takeover. A client that adopted a shared reference and has since
    accumulated its own fitting evidence builds a local candidate for the class, and local
    supersedes either shared state when it passes; without it the shared arm could never
    build a local reference to compare with the shared one.
    """
    lab, uses = ledger.labels(), ledger.uses()
    if len(lab) == 0:
        return []
    fit_use = uses == 'fit'
    out = []
    for c in known:
        if int(((lab == c) & fit_use).sum()) < min_version_samples:
            continue
        if c not in version.known:
            out.append(c)
            continue
        revision = version.revisions.get(int(c))
        if revision is not None and revision.source == 'shared':
            out.append(c)
    return out


def gate_reference(cand: ReferenceStats, version: DetectorVersion, classes: List[int],
                   feats: np.ndarray, y: np.ndarray, val_idx: np.ndarray, known: List[int],
                   ledger: AnnotationLedger, st: LifecycleSettings,
                   source: str = 'local') -> CandidateReport:
    """
    Put a candidate reference through the three gates, whatever built it:
    a local candidate, a shared one, or the combination a rollback rebuilds. `classes` are
    the classes whose gate 2 decides adoption.

    Gate 1, known-traffic false alarms on validation data independent of the threshold.
    Gate 2, the class is familiar on its validation labels, with the audit (representative)
    and learning (classifier-selected) evidence reported separately and the gate on both
    together. The same rows are reported a second time split by source, reserve against
    targeted, as for every gate that reads validation evidence; the threshold and the
    decision are on the joint evidence. Gate 3, retained sensitivity on labelled events of
    no known class that the version in service flagged.
    """
    ann_idx, ann_lab = ledger.indices(), ledger.labels()
    ann_roles, ann_uses = ledger.roles(), ledger.uses()
    val_use = ann_uses == 'val'
    is_audit = ann_roles == 'audit'
    is_reserve = ann_roles == RESERVE_ROLE      # the uniform exploration share

    def flag_share(idx):
        return float((cand.score(feats[idx]) >= cand.threshold).mean()) if len(idx) else float('nan')

    def flag_counts(idx):
        return (int((cand.score(feats[idx]) >= cand.threshold).sum()), int(len(idx))) if len(idx) else (0, 0)

    val_audit_known = ann_idx[is_audit & val_use & np.isin(ann_lab, known)] if len(ann_idx) else np.empty(0, dtype=np.int64)
    g1_set = np.concatenate([val_idx, val_audit_known]).astype(np.int64)
    fpr_val = flag_share(g1_set)
    ok1 = bool(np.isfinite(fpr_val) and fpr_val <= st.version_fpr_tolerance * st.fpr)

    flag_new = {c: flag_share(ann_idx[(ann_lab == c) & val_use]) for c in classes}
    flag_new_audit = {c: flag_share(ann_idx[(ann_lab == c) & val_use & is_audit]) for c in classes}
    flag_new_learn = {c: flag_share(ann_idx[(ann_lab == c) & val_use & ~is_audit]) for c in classes}
    flag_queue = {c: flag_share(ann_idx[(ann_lab == c) & (ann_roles == 'candidate')]) for c in classes}
    ok2 = all(np.isfinite(v) and v <= st.version_new_class_max_flag for v in flag_new.values())

    # what the candidate represents, which is not the list of classes gate 2 checks: a
    # rebuilt combination is gated only on the retained classes that have the validation
    # evidence, and counting the rest as events of no known class would have the candidate
    # penalised by gate 3 for recognising references it holds
    covered = set(int(c) for c in cand.classes) | set(int(c) for c in classes)
    if st.gate3_population == 'unconfirmed':
        # a class the federation has confirmed is not unresolved
        # traffic, whether or not this candidate holds a reference for it. A labelled class
        # that is still unconfirmed stays in the population
        covered |= set(int(c) for c in known)
    covered = sorted(covered)
    unresolved = ann_idx[~np.isin(ann_lab, covered)] if len(ann_idx) else np.empty(0, dtype=np.int64)
    retained = float('nan')
    if len(unresolved):
        old_f = version.ref.score(feats[unresolved]) >= version.ref.threshold
        if old_f.sum():
            retained = float((cand.score(feats[unresolved][old_f]) >= cand.threshold).mean())
    ok3 = bool((not np.isfinite(retained)) or retained >= st.version_retain_min)

    n_val = {c: (int(((ann_lab == c) & val_use & is_audit).sum()),
                 int(((ann_lab == c) & val_use & ~is_audit).sum())) for c in classes}
    # the same rows again, split the other way: what the reserve contributed and what the
    # targeted draws did. The gate decides on the two together and reports them apart.
    n_val_source = {c: (int(((ann_lab == c) & val_use & is_reserve).sum()),
                        int(((ann_lab == c) & val_use & ~is_reserve).sum())) for c in classes}
    flag_new_reserve = {c: flag_share(ann_idx[(ann_lab == c) & val_use & is_reserve])
                        for c in classes}
    flag_new_targeted = {c: flag_share(ann_idx[(ann_lab == c) & val_use & ~is_reserve])
                         for c in classes}
    g2_counts = {}
    for c in classes:
        fa, na = flag_counts(ann_idx[(ann_lab == c) & val_use & is_audit])
        fl, nl = flag_counts(ann_idx[(ann_lab == c) & val_use & ~is_audit])
        g2_counts[c] = (fa, na, fl, nl)

    # the three outcomes, per gate and, for gate 2, per class
    outcome1 = GateOutcome(1, PASS if ok1 else FAIL, fpr_val, int(len(g1_set)),
                           'known-traffic false alarms on validation data')
    outcome2 = {}
    for c in classes:
        n_c = int(n_val[c][0] + n_val[c][1])
        if n_c < st.min_local_val:
            outcome2[c] = GateOutcome(2, NOT_EVALUABLE, flag_new[c], n_c,
                                      f'fewer than {st.min_local_val} local validation labels')
        else:
            passed = bool(np.isfinite(flag_new[c]) and flag_new[c] <= st.version_new_class_max_flag)
            outcome2[c] = GateOutcome(2, PASS if passed else FAIL, flag_new[c], n_c,
                                      'flagged share of the class on its local validation labels')
    outcome3 = GateOutcome(3, NOT_EVALUABLE if not np.isfinite(retained) else (PASS if ok3 else FAIL),
                           retained, int(len(unresolved)),
                           'retained sensitivity on annotated events of no known class')
    return CandidateReport(candidate=cand, new_classes=list(classes), fpr_val=fpr_val,
                           g1_n=int(len(g1_set)), gate1=ok1, flag_new=flag_new,
                           flag_new_audit=flag_new_audit, flag_new_learn=flag_new_learn,
                           flag_queue=flag_queue, gate2=ok2, n_val=n_val, g2_counts=g2_counts,
                           retained=retained, unresolved_n=int(len(unresolved)), gate3=ok3,
                           gate3_untested=bool(not np.isfinite(retained)), source=str(source),
                           outcome1=outcome1, outcome2=outcome2, outcome3=outcome3,
                           n_val_source=n_val_source, flag_new_reserve=flag_new_reserve,
                           flag_new_targeted=flag_new_targeted)


def gate2_source_record(report: "CandidateReport",
                        classes: Iterable[int]) -> Dict[str, Dict[str, object]]:
    """What each acquisition source contributed to a gate 2 evaluation, for the record that
    keeps the decision.

    Per class, the reserve and targeted counts and the flagged share each source alone
    would have given, `None` where a source contributed no rows. The decision itself is on
    the joint evidence and against the same threshold; this is what makes the two
    populations legible afterwards. Named once so every record that keeps a gate 2 outcome
    keeps the same fields, whether it came from an ordinary build, a rebuild or a routing
    refresh.
    """
    def figure(value):
        return float(value) if np.isfinite(value) else None

    out = {}
    for c in classes:
        reserve_n, targeted_n = report.n_val_source.get(int(c), (0, 0))
        out[str(int(c))] = {
            'reserve_n': int(reserve_n), 'targeted_n': int(targeted_n),
            'reserve_figure': figure(report.flag_new_reserve.get(int(c), float('nan'))),
            'targeted_figure': figure(report.flag_new_targeted.get(int(c), float('nan')))}
    return out


def evaluate_candidate(version: DetectorVersion, new_classes: List[int], feats: np.ndarray,
                       y: np.ndarray, fit_idx: np.ndarray, cal_idx: np.ndarray,
                       val_idx: np.ndarray, initial_classes: List[int], known: List[int],
                       ledger: AnnotationLedger, st: LifecycleSettings,
                       source: str = 'local',
                       shared: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None) -> CandidateReport:
    """
    Build the candidate that adds `new_classes`, then gate it.

    `source` says what the candidate's new references are: 'local', built from this
    client's own fitting labels, or 'shared', built from the published mean in `shared`
    with this client's own tied covariance. The two differ in how the reference is
    built and in what gate 2 not being evaluable means, never in the gates themselves.
    """
    ann_idx, ann_lab = ledger.indices(), ledger.labels()
    fit_use = ledger.uses() == 'fit'
    is_audit = ledger.roles() == 'audit'
    cal_use = ledger.uses() == 'cal'

    cand = ReferenceStats(st.shrink).fit(feats[fit_idx], y[fit_idx], sorted(initial_classes))
    for c in [c for c in version.known if c not in initial_classes] + list(new_classes):
        if shared is not None and int(c) in shared and c in new_classes:
            # the federation's mean with this client's own tied covariance; the
            # threshold below is still calibrated on this client's own data
            mean, cov = shared[int(c)]
            cand.add_shared_class(mean, cov, c, st.class_cov_lambda)
            continue
        held = version.revisions.get(int(c))
        if c not in new_classes and held is not None and held.source == 'shared':
            # the federation's reference for a class this candidate is not replacing. It is
            # carried unchanged whatever local labels have arrived: replacing it is local
            # takeover, which is a gated candidate of its own, and a candidate for
            # another class must not perform one on the way past
            cand.copy_class_from(version.ref, c)
            continue
        idx_c = ann_idx[(ann_lab == c) & fit_use]
        if len(idx_c):
            cand.add_class(feats[idx_c], y[idx_c], c, st.class_cov_lambda)
        elif int(c) in version.ref.means:
            # a class the version holds a reference for that this client has no fitting
            # labels of: carry it forward rather than let another class's candidate drop it
            cand.copy_class_from(version.ref, c)
    cand_classes = sorted(set(version.known) | set(new_classes))
    cal_set = np.concatenate([cal_idx, ann_idx[is_audit & cal_use & np.isin(ann_lab, cand_classes)]]).astype(np.int64)
    cand.calibrate(feats[threshold_rows(cal_set, st)], st.fpr)   # historical calibration rows plus audit calibration labels of the candidate's own classes (half A under version 2)
    return gate_reference(cand, version, list(new_classes), feats, y, val_idx, known, ledger, st, source)


# ----------------------------------------------------------------------------- shared references
def moment_samples(ledger: AnnotationLedger, cls: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    The `fit`-use labels of one class and the detector version each was drawn under. These
    are the samples a client's reference for the class is built from, and the ones whose
    sufficient statistics it releases.
    """
    idx = ledger.indices()
    if len(idx) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    keep = (ledger.labels() == int(cls)) & (ledger.uses() == 'fit')
    return idx[keep], ledger.versions()[keep]


def moment_report(feats: np.ndarray, ledger: AnnotationLedger, classes: List[int],
                  benign_class: int, moment_batch: int, previous: Dict[int, Dict],
                  server_round: int, historical: Optional[Dict[int, np.ndarray]] = None) -> Dict[int, Dict]:
    """
    This client's cumulative moment reports, for the classes the batch rule permits it to
    release.

    A report covers every eligible sample the client holds, replacing its predecessor and
    carrying the per-version counts as provenance, so the server never adds a sample twice.
    The rule: the first report needs `moment_batch` samples, and each later one at least
    that many more than the last. A residual batch below the threshold stays unpublished.
    Because the report is recomputed from the ledger and compared with what was last
    released, a version change, a retry or a restart neither resets the requirement nor
    duplicates a contribution.

    Attack classes only. Benign describes a site's normal traffic and is never pooled, and
    every site holds it, which is an assumption of the specified partitions.

    `historical` carries the initial attack classes' own fitting rows, which are reported
    at version 0 under the same rule; they are the source of a shared reference for a class
    known from the start.
    """
    out = dict(previous)
    changed = {}
    for c in sorted(int(c) for c in classes):
        if c == int(benign_class):
            continue
        idx, versions = moment_samples(ledger, c)
        counts = {str(int(v)): int((versions == v).sum()) for v in np.unique(versions)} if len(idx) else {}
        rows = [feats[idx]] if len(idx) else []
        if historical and c in historical and len(historical[c]):
            rows.append(feats[historical[c]])
            counts['0'] = counts.get('0', 0) + int(len(historical[c]))
        if not rows:
            continue
        X = np.concatenate(rows)
        n, total, second = ReferenceStats.moments(X)
        before = int((previous.get(c) or {}).get('n', 0))
        if n - before < int(moment_batch):
            continue                          # a residual batch stays unpublished
        entry = {'cls': c, 'n': int(n), 'sum': total.tolist(), 'second': second.tolist(),
                 'versions': counts, 'round': int(server_round)}
        out[c] = entry
        changed[c] = entry
    return out if changed else {}


def pool_moments(reports: Dict[str, Dict[int, Dict]], shrink: float) -> Dict[int, Dict]:
    """
    The server's pooling: per class the pooled count, the mean from the
    weighted sums and the covariance from the pooled second moment about the pooled mean,
    with the same shrinkage `add_class` applies. Weights are counts, so a site that
    contributed more weighs more, and the contributors and the versions they drew under are
    kept for the experiment's attribution.
    """
    totals: Dict[int, Dict] = {}
    for cid, per_class in sorted(reports.items()):
        for c, entry in sorted(per_class.items()):
            n = int(entry['n'])
            if n <= 0:
                continue
            acc = totals.setdefault(int(c), {'n': 0, 'sum': None, 'second': None,
                                             'contributors': {}, 'versions': {}})
            acc['n'] += n
            total = np.asarray(entry['sum'], dtype=np.float64)
            second = np.asarray(entry['second'], dtype=np.float64)
            acc['sum'] = total if acc['sum'] is None else acc['sum'] + total
            acc['second'] = second if acc['second'] is None else acc['second'] + second
            acc['contributors'][str(cid)] = n
            acc['versions'][str(cid)] = dict(entry.get('versions', {}))
    out = {}
    for c, acc in totals.items():
        mean, cov = ReferenceStats.from_moments(acc['n'], acc['sum'], acc['second'], shrink)
        out[c] = {'n': int(acc['n']), 'mean': mean, 'cov': cov,
                  'contributors': acc['contributors'], 'versions': acc['versions']}
    return out


def should_publish(pooled: Dict, published: Optional[SharedReference], min_samples: int,
                   batch: int) -> bool:
    """
    Whether a pooled class is published now. A first publication needs
    `min_samples` pooled from one or more contributing clients; a republication needs the
    pooled count to have grown by a batch or a new site to have contributed. A client on an
    older publication is not moved until its next check, which is the client's own affair.
    """
    if int(pooled['n']) < int(min_samples):
        return False
    if published is None:
        return True
    if int(pooled['n']) - int(published.n) >= int(batch):
        return True
    return bool(set(pooled['contributors']) - set(published.contributors))


def publish_shared(pooled: Dict[int, Dict], state_dir: str, min_samples: int, batch: int,
                   server_round: int, load, save) -> List[SharedReference]:
    """Publish the classes whose pooled statistics have moved enough, and return them."""
    out = []
    for c, acc in sorted(pooled.items()):
        published = load(state_dir, int(c))
        if not should_publish(acc, published, min_samples, batch):
            continue
        ref = SharedReference(cls=int(c), n=int(acc['n']), mean=acc['mean'].tolist(),
                              cov=acc['cov'].tolist(), contributors=acc['contributors'],
                              versions=acc['versions'], published_round=int(server_round))
        save(state_dir, ref)
        out.append(ref)
    return out


def shared_candidates(records: Dict[int, ClassRecord], version: DetectorVersion,
                      known: List[int], state_dir: str, rejected: Iterable[str],
                      load, rebuild_kept: Iterable[int] = ()) -> Dict[int, SharedReference]:
    """
    The published references this client may adopt: a confirmed class the version in
    service holds no reference for, or one it holds an *older* publication for, whose
    latest publication this client has not already rejected. A client on an older shared
    reference is not moved until its next check; a local or historical reference is never
    displaced by a publication, since local supersedes shared. A class that rejected an
    earlier publication may adopt a later one, because two publications are separate
    revisions, so a class is retried at every check against the latest published shared
    reference.
    """
    bad = set(str(r) for r in rejected)
    owned = set(int(c) for c in rebuild_kept)
    out = {}
    for c in sorted(int(c) for c in known):
        if int(c) in owned:
            continue                       # a pending rebuild will bring this one back
        held = version.revisions.get(int(c))
        in_service = c in version.known
        if in_service and (held is None or held.source != 'shared'):
            continue                       # a local or historical reference is not displaced
        ref = load(state_dir, c)
        if ref is None:
            continue
        if in_service and int(held.published_round or -1) == int(ref.published_round):
            continue                       # already on this publication
        if any(r.startswith(f'c{c}:shared@r{ref.published_round}:') for r in bad):
            continue                       # this publication has already failed here
        out[c] = ref
    return out



# ----------------------------------------------------------------------------- attribution
# What an alarming region's annotations say raised it.
# Reported per alarming region per client each round, alongside the pooled z, and never used
# to change the alarm rule.
DISCOVERY_ATTR = 'discovery'
ADAPTATION = 'adaptation'
MISMATCH_ATTR = 'mismatch'
MIXED = 'mixed'
UNRESOLVED_ATTR = 'unresolved'
# Flower's metrics are scalars, so the attribution travels as a code; the report reads it back
ATTRIBUTION_CODES = {UNRESOLVED_ATTR: 0, DISCOVERY_ATTR: 1, ADAPTATION: 2, MISMATCH_ATTR: 3, MIXED: 4}
ATTRIBUTION_NAMES = {v: k for k, v in ATTRIBUTION_CODES.items()}


@dataclass
class Attribution:
    """One region's annotated content and what it attributes the alarm to."""

    region: int
    attribution: str
    labels: Dict[int, int] = field(default_factory=dict)      # annotated content so far, by class
    confirmed: List[int] = field(default_factory=list)        # the federation's classes this round
    composition: Dict[int, str] = field(default_factory=dict)  # class -> 'historical', 'shared', 'local'
    kinds: List[str] = field(default_factory=list)            # every reading the annotations support
    by_class: Dict[int, str] = field(default_factory=dict)    # the reading each annotated class supports
    # every class's reading with the evidence behind it, including the two that contribute
    # nothing to the region's word: 'familiar' and 'unverified'
    readings: Dict[int, Dict[str, object]] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {'region': int(self.region), 'attribution': self.attribution,
                'labels': {str(k): int(v) for k, v in sorted(self.labels.items())},
                'confirmed': sorted(int(c) for c in self.confirmed),
                'composition': {str(k): v for k, v in sorted(self.composition.items())},
                'kinds': sorted(set(self.kinds)),
                'by_class': {str(k): v for k, v in sorted(self.by_class.items())},
                'readings': {str(k): dict(v) for k, v in sorted(self.readings.items())}}


def detector_composition(version: DetectorVersion) -> Dict[int, str]:
    """The classes the version in service holds a reference for, and where each came from."""
    out = {}
    for c in sorted(int(c) for c in version.known):
        revision = version.revisions.get(int(c))
        out[int(c)] = revision.source if revision is not None else 'unknown'
    return out


FAMILIAR = 'familiar'          # per-class readings that contribute nothing to the region's word
UNVERIFIED = 'unverified'


def attribute_regions(version: DetectorVersion, feats: np.ndarray, ledger: AnnotationLedger,
                      regions: Iterable[int], confirmed: List[int],
                      min_val: int = 10, max_flag: float = 0.2) -> Dict[int, Attribution]:
    """Every region's attribution, routing the ledger once."""
    return {int(r): attribute_region(version, feats, ledger, int(r), confirmed, min_val, max_flag)
            for r in regions}


def attribute_region(version: DetectorVersion, feats: np.ndarray, ledger: AnnotationLedger,
                     region: int, confirmed: List[int],
                     min_val: int = 10, max_flag: float = 0.2) -> Attribution:
    """
    Attribute one alarming region from its annotations, never from reference membership
    alone: an alarm can arise inside a region that holds a confirmed class, and a region is
    not a discovery merely because no confirmed class is in it.

    `discovery` when the annotations are of no confirmed class; `adaptation` when they are
    of a confirmed class the client's version holds no reference for; `mismatch` when they
    are of a confirmed class the version does hold a reference for and that reference flags
    them at more than `max_flag` of a region- and version-scoped validation population;
    `mixed` when more than one applies; `unresolved` when the region's annotations have not
    identified what raised the alarm, which covers a region with no annotations yet and one
    whose annotated classes all read familiar or unverified.

    The mismatch reading is decided on the population gate 2 reads, narrowed to this region
    and this version: the annotated events of the class routed to the region under the
    version in service, with validation use, drawn under that version. With at least
    `min_val` of them the class reads mismatch above `max_flag` and familiar otherwise;
    with fewer it reads unverified. Gate 2 itself reads every validation-use label of the
    class at the site, whatever region or version drew it, so its population is the
    broader one.
    """
    known = set(int(c) for c in confirmed)
    composition = detector_composition(version)
    idx = ledger.indices()
    if len(idx) == 0:
        return Attribution(int(region), UNRESOLVED_ATTR, {}, sorted(known), composition)
    routed = version.route(feats[idx])
    here = routed == int(region)
    if not here.any():
        return Attribution(int(region), UNRESOLVED_ATTR, {}, sorted(known), composition)
    seen, labels = idx[here], ledger.labels()[here]
    validation = (ledger.uses()[here] == 'val') & (ledger.versions()[here] == int(version.number))
    counts = {int(c): int((labels == c).sum()) for c in np.unique(labels)}
    flagged = version.ref.score(feats[seen]) >= version.ref.threshold
    # the reading each annotated class supports, kept beside the region's one attribution.
    # A `mixed` region is a mixture of these, and recovery asks whether the class being
    # accommodated is one of the classes that raised it, which the
    # region's single word cannot answer.
    by_class, readings = {}, {}
    for c in sorted(counts):
        of_class = labels == c
        if c not in known:
            by_class[int(c)] = DISCOVERY_ATTR
            readings[int(c)] = {'reading': DISCOVERY_ATTR, 'n': int(of_class.sum())}
            continue
        if c not in version.known:
            by_class[int(c)] = ADAPTATION
            readings[int(c)] = {'reading': ADAPTATION, 'n': int(of_class.sum())}
            continue
        pop = of_class & validation
        n_val, n_flag = int(pop.sum()), int(flagged[pop].sum())
        if n_val < int(min_val):
            readings[int(c)] = {'reading': UNVERIFIED, 'n': n_val, 'flagged': n_flag}
            continue
        share = n_flag / n_val
        if share > float(max_flag):
            by_class[int(c)] = MISMATCH_ATTR
            readings[int(c)] = {'reading': MISMATCH_ATTR, 'n': n_val, 'flagged': n_flag}
        else:
            readings[int(c)] = {'reading': FAMILIAR, 'n': n_val, 'flagged': n_flag}
    kinds = sorted(set(by_class.values()))
    if not kinds:
        attribution = UNRESOLVED_ATTR
    elif len(kinds) > 1:
        attribution = MIXED
    else:
        attribution = kinds[0]
    return Attribution(int(region), attribution, counts, sorted(known), composition,
                       kinds, by_class, readings)


def attribution_records(cstate: Dict) -> List[Dict]:
    return cstate.setdefault('attributions', [])


def service_period(cstate: Dict, version_number: int) -> int:
    """
    Which stretch of service the client is in. A version that leaves and later returns
    through a rollback begins a new period, so the events of its earlier stretch are never
    matched again: region and version together do not identify the current event, because a
    rollback restores the version but not the alarm that was up under it.
    """
    state = cstate.setdefault('service', {'version': None, 'period': 0})
    if state.get('version') != int(version_number):
        state['version'] = int(version_number)
        state['period'] = int(state.get('period', 0)) + 1
    return int(state['period'])


def open_attribution(cstate: Dict, region: int, server_round: int, attribution: Attribution,
                     version_number: int) -> Dict:
    """
    Open a record for an alarm, keeping the attribution as it stood when the alarm occurred.
    That is the operational history and nothing later overwrites it.

    A record belongs to one alarm at one region under one detector version. A region that
    goes quiet and alarms again, and a region whose version has changed under it through
    adoption or rollback, each open a new record: two alarms separated by a new reference
    are two events, and the second must not inherit the first's operational reading.
    """
    records = attribution_records(cstate)
    period = service_period(cstate, version_number)
    for entry in reversed(records):
        if (int(entry['region']) == int(region) and entry.get('open')
                and int(entry.get('period', -1)) == period):
            return entry
    entry = {'id': f'r{int(region)}-v{int(version_number)}-m{int(server_round)}',
             'region': int(region), 'version': int(version_number), 'period': period,
             'alarm_round': int(server_round), 'open': True, 'sealed': False,
             'operational': attribution.as_dict(),
             'final': attribution.as_dict(), 'final_round': int(server_round),
             'readings': [{'round': int(server_round), 'attribution': attribution.attribution,
                           'labels': attribution.as_dict()['labels']}]}
    records.append(entry)
    return entry


def close_stale_attributions(cstate: Dict, version_number: int) -> List[str]:
    """
    Every record of an earlier service period is sealed. An alarm belongs to the detector
    that raised it and to the stretch in which it raised it: adoption or rollback puts a
    different version under the region, and the event that follows is a new one. Sealing
    is what stops a rollback back to an earlier version finding that version's old event
    and attaching this round's evidence to it.
    """
    period = service_period(cstate, version_number)
    closed = []
    for entry in attribution_records(cstate):
        if entry.get('sealed') or int(entry.get('period', -1)) == period:
            continue
        entry['sealed'] = True          # no later evidence reaches it
        entry['open'] = False
        closed.append(entry['id'])
    return closed


def resolve_attribution(cstate: Dict, region: int, server_round: int, attribution: Attribution,
                        version_number: int) -> Optional[Dict]:
    """
    Revise the record of this region's alarm under the version in service as its
    annotations arrive. Every distinct reading
    is kept in `readings` with the round it was made: a class annotated before the
    federation confirms it reads as a discovery in that round and as an adaptation in the
    next, and the discovery evidence must survive the revision.
    """
    records = attribution_records(cstate)
    period = service_period(cstate, version_number)
    for entry in reversed(records):
        # by the event's own identity: its region and the stretch of service it belongs to.
        # A sealed record takes no further evidence, so a rollback that restores a version
        # without a new alarm revises nothing. A record whose alarm has ended within the
        # same stretch is not sealed and still takes what its annotations later say.
        if int(entry['region']) != int(region) or int(entry.get('period', -1)) != period:
            continue
        if entry.get('sealed'):
            continue
        current = attribution.as_dict()
        if (entry['final']['attribution'] != attribution.attribution
                or entry['final']['labels'] != current['labels']):
            entry['readings'].append({'round': int(server_round),
                                      'attribution': attribution.attribution,
                                      'labels': current['labels']})
        entry['final'] = current
        entry['final_round'] = int(server_round)
        return entry
    return None


def close_attributions(cstate: Dict, alarming: Iterable[int]) -> List[str]:
    """A region that did not alarm this round ends its open record, so the next alarm there
    opens a new one."""
    still = set(int(r) for r in alarming)
    closed = []
    for entry in attribution_records(cstate):
        if entry.get('open') and int(entry['region']) not in still:
            entry['open'] = False
            closed.append(entry['id'])
    return closed


def discovery_findings(episodes: Dict[str, "Episode"], version: DetectorVersion,
                       feats: np.ndarray, ledger: AnnotationLedger, known: List[int],
                       server_round: int) -> List[Tuple[str, int, int]]:
    """
    Record a `discovery` finding on every open episode whose region this round's draws
    labelled with a class the federation has not confirmed. The finding is
    made when the evidence is revealed and survives the class's later confirmation; it
    neither closes the episode nor releases its block, which persist while mismatch or
    mixed content remains unresolved.
    """
    idx = ledger.indices()
    if len(idx) == 0:
        return []
    this_round = ledger.rounds() == int(server_round)
    if not this_round.any():
        return []
    fresh = idx[this_round]
    labels = ledger.labels()[this_round]
    routed = version.route(feats[fresh])
    confirmed = set(int(c) for c in known)
    out = []
    for episode in episodes.values():
        if not episode.open:
            continue
        here = routed == int(episode.region)
        if not here.any():
            continue
        for c in sorted(set(int(v) for v in labels[here]) - confirmed):
            n = int((labels[here] == c).sum())
            already = [f for f in episode.findings
                       if f.get('finding') == DISCOVERY and int(f.get('cls', -1)) == c]
            if already:
                already[-1]['n'] = int(already[-1].get('n', 0)) + n
                continue
            episode.find(DISCOVERY, server_round, cls=c, n=n)
            out.append((episode.episode_id, c, n))
    return out



# ----------------------------------------------------------------------------- training
def training_indices(ledger: AnnotationLedger, fit_idx: np.ndarray, y: np.ndarray,
                     known: List[int], in_learning: List[int],
                     new_class_repeat: int, *, server_round: Optional[int] = None,
                     release_lag: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    The fitting rows plus annotated labels of known classes whose use allows training.
    Returns the training indices and the annotated part of them, which the client counts.
    """
    ann_idx, ann_lab, ann_uses = ledger.indices(), ledger.labels(), ledger.uses()
    trainable = np.isin(ann_uses, ['train', 'fit']) if len(ann_idx) else np.zeros(0, dtype=bool)
    if release_lag < 0 or (release_lag and server_round is None):
        raise ValueError('delayed training requires a server round and nonnegative release lag')
    if server_round is not None:
        trainable &= ledger.rounds() + release_lag <= server_round
    usable = ann_idx[np.isin(ann_lab, known) & trainable] if len(ann_idx) else np.empty(0, dtype=np.int64)
    parts = [fit_idx, usable]
    if new_class_repeat > 1 and in_learning and len(usable):
        extra = usable[np.isin(y[usable], in_learning)]
        parts += [extra] * (new_class_repeat - 1)
    return np.concatenate(parts).astype(np.int64), usable


def recognition_recall(weights: List[np.ndarray], feats: np.ndarray, y: np.ndarray,
                       class_of_neuron: Dict[int, int], heldout: Dict[int, np.ndarray],
                       val_idx: np.ndarray, known: List[int],
                       initial_classes: List[int]) -> Dict[int, float]:
    """
    Layer 1 recall per class through this client's own routing, on the held-out part of
    each arriving class and on the historical validation rows of the initial classes.
    Read on the received global model before local training; it trains nothing.
    """
    out: Dict[int, float] = {}
    for c, idx in heldout.items():
        # A client that holds no row of a class has no recall for it, and the router is
        # not called on an empty row set; a partition that removes a class from a client
        # makes that an ordinary case. Absent, not zero and not NaN: an undefined recall is
        # not a measured one.
        if c in known and len(idx):
            pred = route_numpy(weights, feats[idx], class_of_neuron)
            out[int(c)] = float((pred == c).mean())
    if len(val_idx):
        pred = route_numpy(weights, feats[val_idx], class_of_neuron)
        for c in initial_classes:
            mk = y[val_idx] == c
            if mk.sum():
                out[int(c)] = float((pred[mk] == c).mean())
    return out


# ------------------------------------------------------- measurements the figures need
# Three quantities the run must persist because they cannot be recovered afterwards.
# Nothing here changes what the
# client does; each is read from state the round has already computed.

# The score histogram's bin edges, in multiples of the version's own threshold, so that
# the bins of two versions with different thresholds can be drawn on one axis and the
# threshold always falls on an edge, at index 4. The last bin is open above; the first
# starts at zero because the score is a distance and cannot be negative.
SCORE_BIN_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
SCORE_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def region_key(region: int) -> str:
    """The name a region goes by in the metrics, matching RegionWindow.key."""
    return 'other' if int(region) == -1 else str(int(region))


def score_distribution(scores: np.ndarray, region_win: np.ndarray, threshold: float,
                       regions: Optional[Iterable[int]] = None) -> Dict[str, Dict[str, object]]:
    """
    The window's score distribution per region under one version:
    counts in fixed bins of the threshold, and quantiles of the raw scores. The run
    persists this because nothing else keeps a sample score once the round ends, and a
    figure compares the distribution under the version in service with the same window's
    distribution under the shadow.
    """
    scores = np.asarray(scores, dtype=float)
    region_win = np.asarray(region_win)
    th = float(threshold)
    keys = sorted(set(int(r) for r in region_win.tolist())) if regions is None else \
        sorted(set(int(r) for r in regions))
    edges = np.array(SCORE_BIN_EDGES, dtype=float) * (th if np.isfinite(th) and th > 0 else 1.0)
    out: Dict[str, Dict[str, object]] = {}
    for r in keys:
        mask = region_win == int(r)
        s = scores[mask]
        if len(s) == 0:
            continue
        counts = np.histogram(s, bins=np.concatenate([edges, [np.inf]]))[0]
        out[region_key(r)] = {
            'n': int(len(s)), 'flagged': int((s >= th).sum()), 'threshold': th,
            'hist': [int(c) for c in counts],
            'q': [float(v) for v in np.quantile(s, SCORE_QUANTILES)],
        }
    return out


def round_score_distributions(report: "WindowReport", threshold: float,
                              shadow: Optional["ShadowComparison"] = None,
                              version: int = -1) -> Dict[str, object]:
    """
    One round's entry for `annotation/client_<cid>_scores.json`: the same window under the
    version in service and, where one exists, under the version adoption replaced. The
    shadow routes the window with its own model, so its regions are its own.
    """
    entry: Dict[str, object] = {'version': int(version),
                                'live': score_distribution(report.scores, report.region_win, threshold)}
    if shadow is not None and shadow.report is not None:
        entry['shadow_version'] = int(shadow.shadow)
        entry['shadow'] = score_distribution(shadow.report.scores, shadow.report.region_win,
                                             float(shadow.threshold))
    return entry


def heldout_flagged(version: DetectorVersion, feats: np.ndarray, y: np.ndarray,
                    heldout: Dict[int, np.ndarray], val_idx: np.ndarray,
                    known: List[int], initial_classes: List[int]) -> Dict[int, Tuple[float, int]]:
    """
    The flagged share of each known class's held-out samples under the version in service,
    with the count. It sits beside `recognition_recall`, which
    reads the same samples through the classifier: familiarity against recognition, the
    two questions the lifecycle keeps apart.

    These are labelled samples the client never trains or calibrates on. They are a
    measurement of the detector, not evidence it may use.
    """
    out: Dict[int, Tuple[float, int]] = {}
    if version is None:
        return out
    for c, idx in sorted(heldout.items()):
        if int(c) in known and len(idx):
            flag = version.ref.score(feats[idx]) >= version.ref.threshold
            out[int(c)] = (float(flag.mean()), int(len(idx)))
    if len(val_idx):
        for c in initial_classes:
            mk = y[val_idx] == int(c)
            if mk.sum():
                flag = version.ref.score(feats[val_idx[mk]]) >= version.ref.threshold
                out[int(c)] = (float(flag.mean()), int(mk.sum()))
    return out


def takeover_comparison(cls: int, shared: ReferenceStats, local: ReferenceStats,
                        feats: np.ndarray, ledger: AnnotationLedger) -> Optional[Dict[str, float]]:
    """
    Taken at a local takeover: the flagged share of the same
    local `val` labels of the class under the shared reference that was in service and
    under the local one replacing it. The gap is the direct cost of sharing at this site.
    None where the client holds no validation labels of the
    class, which is the case a local takeover cannot reach but a caller may.
    """
    idx = ledger.indices()[(ledger.labels() == int(cls)) & (ledger.uses() == 'val')]
    if len(idx) == 0:
        return None
    return {'cls': int(cls), 'n': int(len(idx)),
            'shared': float((shared.score(feats[idx]) >= shared.threshold).mean()),
            'local': float((local.score(feats[idx]) >= local.threshold).mean())}


def support_state(version: Optional[DetectorVersion], region_cal_target: int) -> Dict[int, Dict[str, object]]:
    """
    Which regions of the version in service have a baseline to stand on, and on what.
    Read at the end of the round, after the refresh and after any rollback or adoption,
    which is the boundary at which recovery and monitoring recovery are measured.
    Monitoring reports the same quantities as they stood before the
    round's refresh; the report carries both and says which is which.
    """
    out: Dict[int, Dict[str, object]] = {}
    if version is None:
        return out
    for r, sta in (version.null or {}).items():
        rate_ok = rate_supported(sta)
        prov = bool(sta.get('provisional'))
        cal_n = int(sta.get('cal_n', 0))
        supported = rate_ok if 'N' in sta else (rate_ok or (prov and cal_n >= int(region_cal_target)))
        out[int(r)] = {'rate_null': bool(rate_ok), 'provisional': prov, 'cal_n': cal_n,
                       'supported': bool(supported)}
    return out
