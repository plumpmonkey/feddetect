"""
Improved Server Module

Implements an enhanced Flower federated learning server with:
- Client/Server knowledge state tracking for realistic threat discovery
- AdaptiveFedAvg scheduling with progressive class injection  
- Multi-layer evaluation (trained classes vs injected classes vs all classes)
- Concept drift detection (confidence/entropy/accuracy signals)
- Dynamic model expansion and threat confirmation workflow

System Architecture:
1) Initialisation
   - Create ClientKnowledgeState and ServerEvaluationState from config
   - Log initial known classes and model architecture size
2) Training configuration (per round)
   - Send knowledge state and active class masks to clients
   - Respect AdaptiveFedAvg injection schedule
3) Evaluation (per round)
   - Layer 1: Evaluate on trained/known classes
   - Layer 2: Evaluate threat detection on all injected classes
   - Run anomaly detection and optionally trigger expansion workflow
"""

import json
import logging
import numpy as np
import tensorflow as tf
from typing import Dict, List, Tuple, Optional
import pickle
import os
import time
from datetime import datetime

from flwr.common import NDArrays, Scalar
from includes.colours import Colours
from model import load_model
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score
from anomaly_detection import ConceptDriftDetector, AnomalyMetrics
from knowledge import ClientKnowledgeState, ServerEvaluationState, create_initial_knowledge_states
from logs_utils import server_log_and_print, simple_colored_print, print_and_log
from model_expansion import ModelExpansionManager, ExpansionResult
from threat_confirmation import ThreatConfirmationWorkflow, ConfirmationConfig, PendingThreat
from threat_discovery import ThreatDiscoveryMapper
from drift_stats import (route_predictions, rejection_sweep, rejection_sweep_by_class,
                         prediction_entropy, DistributionShiftMonitor, penultimate_activations,
                         DEFAULT_SWEEP)

# Global variables to maintain state across function calls
_anomaly_detector = None  # ConceptDriftDetector instance for monitoring model performance
_round_metrics_history = []
_server_logger = None
_output_dir = None

# Global knowledge state management
_client_knowledge_state = None  # ClientKnowledgeState for realistic threat discovery
_server_evaluation_state = None  # ServerEvaluationState for tracking injections/confirmations

# Partition metadata for non-IID support
_partition_metadata = None  # PartitionMetadata tracking per-client class distribution
_injection_mode = 'all_clients'  # 'all_clients' or 'partition_aware'

# Model expansion and threat confirmation
_expansion_manager = None  # ModelExpansionManager for dynamic architecture expansion
_threat_workflow = None  # ThreatConfirmationWorkflow for detection→confirmation timeline
_threat_mapper = None  # ThreatDiscoveryMapper for mapping threats to dataset classes (evaluation only)
_server_model = None  # Global reference to server model (needed for expansion persistence)

# Track newly discovered classes per round for CL notification
_newly_discovered_classes_history = {} 

# SMOTE balance flag - becomes True once ANY class is discovered, stays True
# Clients balance their data every round after the first discovery, because clients are stateless
_class_balancing_active = False 

# Cumulative set of ALL classes discovered after initial training
# Used for SMOTE targeting - upsample these classes in EVERY future round
_all_discovered_classes = set()

# Oracle-free settings.
# _unlabelled_policy: 'other_label' trains unconfirmed classes as neuron 0 using their
#   dataset labels, which supervises novelty; 'exclude' keeps unlabelled traffic out of
#   supervised training altogether.
# _rejection_*: route a sample to "other" when its top probability falls below the
#   threshold, so the neuron can be reached without ever being trained on unknowns.
_unlabelled_policy = 'other_label'
_rejection_enabled = False
_rejection_threshold = 0.9
_shift_monitor = None  # DistributionShiftMonitor, diagnostic only

# Annotation protocol
_annotation_cfg = {}
_annotation_enabled = False
_reference_cfg = {}                 # the aligned supervised reference's settings, or empty
_alarm_regions_last = []            # region keys the combined rule alarmed on in the last evaluated round, sent to the clients (lifecycle.AlarmRule)
_alarm_regions_round = -1           # the server round those keys were computed on; the client uses them only in the next round
_annotation_open = False          # whether the NEXT fit round may reveal labels
_annotation_state_dir = None
_initial_classes = []
_pending_fit_reports = []         # per-client fit metrics of the round being evaluated
_annotation_counts = {}           # server_round -> {dataset class: annotations}
_confirmed_round = {}             # dataset class -> round it was confirmed by annotation
_annotation_arrivals = {}         # dataset class -> server round its stream windows begin (the schedule)
_annotation_stream = {}           # stream settings: window_size, monitoring_rounds, initial_training_rounds, arrivals, mixture
_annotation_started = False       # annotation may begin no earlier than the round after the first alarm
_eligible_pending = {}            # dataset class -> (round it became eligible, tally then); survives the sliding window
_num_rounds = 0

def _initialize_anomaly_detection(main_cfg: DictConfig):
    """Initialise anomaly detection components and knowledge states for monitoring"""
    global _anomaly_detector, _round_metrics_history, _server_logger, _output_dir
    global _client_knowledge_state, _server_evaluation_state
    global _expansion_manager, _threat_workflow
    global _newly_discovered_classes_history, _class_balancing_active, _all_discovered_classes
    global _unlabelled_policy, _rejection_enabled, _rejection_threshold, _shift_monitor
    global _annotation_cfg, _annotation_enabled, _annotation_open, _annotation_state_dir, _initial_classes
    global _pending_fit_reports, _annotation_counts, _confirmed_round, _annotation_arrivals, _num_rounds
    global _annotation_stream, _annotation_started, _reference_cfg, _alarm_regions_last, _alarm_regions_round
    
    # Reset state from previous runs
    _pending_fit_reports = []
    _annotation_counts = {}
    _confirmed_round = {}
    _annotation_arrivals = {}
    _annotation_stream = {}
    _annotation_started = False
    _eligible_pending.clear()
    _newly_discovered_classes_history = {}
    _class_balancing_active = False
    _all_discovered_classes = set()
    
    # Get anomaly detection configuration from main_cfg with fallback defaults
    anomaly_cfg = main_cfg.get("anomaly_detection", {})
    
    _anomaly_detector = ConceptDriftDetector(
        baseline_rounds=anomaly_cfg.get("baseline_rounds", 2),
        confidence_threshold=anomaly_cfg.get("confidence_threshold", 0.15),
        accuracy_threshold=anomaly_cfg.get("accuracy_threshold", 0.1),
        entropy_threshold=anomaly_cfg.get("entropy_threshold", 1.5),
        anomaly_threshold=anomaly_cfg.get("anomaly_threshold", 0.6),
        # Rise in "other" volume that counts as a full signal. Defaults to
        # confidence_threshold (0.15); configurable because a rejection rate cannot
        # rise by more than the share of the arriving class.
        other_volume_threshold=anomaly_cfg.get("other_volume_threshold", anomaly_cfg.get("confidence_threshold", 0.15)),
        other_confidence_drop_threshold=anomaly_cfg.get("confidence_threshold", 0.15),  # Use same as confidence_threshold
        min_other_volume_threshold=anomaly_cfg.get("min_other_volume_threshold", 0.001),  # Default 0.1%, configurable for rare threats
        unknown_confidence_weight=anomaly_cfg.get("unknown_confidence_weight", 0.0)  # 0.0: the label-reading component stays out unless a config asks for it
    )
    _round_metrics_history = []
    _server_logger = logging.getLogger('server')

    training_cfg = main_cfg.get("training", {}) or {}
    rejection_cfg = main_cfg.get("rejection", {}) or {}
    _unlabelled_policy = str(training_cfg.get("unlabelled_policy", "other_label"))
    _rejection_enabled = bool(rejection_cfg.get("enabled", False))
    _rejection_threshold = float(rejection_cfg.get("threshold", 0.9))
    _shift_monitor = DistributionShiftMonitor(
        baseline_rounds=anomaly_cfg.get("baseline_rounds", 2),
        sample_size=int(rejection_cfg.get("shift_sample_size", 100_000)),
    )
    _server_logger.info(f"Oracle-free settings: unlabelled_policy={_unlabelled_policy}, "
                        f"rejection_enabled={_rejection_enabled}, rejection_threshold={_rejection_threshold}")

    _annotation_cfg = dict(main_cfg.get("annotation", {}) or {})
    _annotation_enabled = bool(_annotation_cfg.get("enabled", False))
    # the aligned supervised reference: FedAvg clients build the method's roles from
    # the same stream block and train on a declared pool
    from lifecycle import validate_reference
    _reference_cfg = {}
    _alarm_regions_last = []
    _alarm_regions_round = -1
    ref = validate_reference(main_cfg)
    if ref is not None:
        stream_block = (main_cfg.get("annotation", {}) or {}).get("stream", {}) or {}
        try:
            stream_block = OmegaConf.to_container(stream_block, resolve=True)
        except Exception:
            stream_block = dict(stream_block)
        _reference_cfg = dict(ref, stream=dict(stream_block))
        _server_logger.info(f"Aligned supervised reference: {json.dumps(_reference_cfg, default=str)}")
    # 'always' opens annotation from round 1, 'alarm' latches it at the first alarm, and
    # 'schedule' opens it at the first scheduled session round of the region-balanced
    # periodic control. The `alarm` trigger latches `_annotation_started` and
    # never clears it, which is an alarm-dependent activation the control cannot inherit.
    _annotation_open = str(_annotation_cfg.get("trigger", "alarm")) == "always"
    try:
        _annotation_state_dir = os.path.join(str(main_cfg.hydra.runtime.output_dir), "annotation")
    except Exception:
        _annotation_state_dir = os.path.join(os.getcwd(), "annotation_state")
    if main_cfg.get('simulation_mode', 'Adaptive_FedAvg') == 'Adaptive_FedAvg':
        _initial_classes = [int(c) for c in main_cfg.config_fit.adaptive_fedavg.initial_selected_classes]
    else:
        _initial_classes = list(range(main_cfg.num_classes))
    # The arrival schedule: ground truth may construct it.
    # Initial classes stream from round 1; an injected class streams from its injection round.
    _num_rounds = int(main_cfg.get('num_rounds', 0))
    _annotation_arrivals = {int(c): 1 for c in _initial_classes}
    if main_cfg.get('simulation_mode', 'Adaptive_FedAvg') == 'Adaptive_FedAvg':
        af = main_cfg.config_fit.adaptive_fedavg
        for inj_round, classes in zip(af.get('injection_rounds', []) or [], af.get('injection_specific_classes', []) or []):
            for c in classes:
                _annotation_arrivals.setdefault(int(c), int(inj_round))
    if _annotation_enabled:
        _annotation_cfg = OmegaConf.to_container(main_cfg.annotation, resolve=True) if hasattr(main_cfg, 'annotation') else dict(_annotation_cfg)
        _annotation_stream = dict(_annotation_cfg.get('stream', {}) or {})
        t0 = int(_annotation_stream.get('initial_training_rounds', 3))
        m_rounds = int(_annotation_stream.get('monitoring_rounds', 20))
        from lifecycle import LifecycleSettings, StreamSettings
        stream_settings = StreamSettings.from_config(_annotation_stream)
        lifecycle_settings = LifecycleSettings.from_config(_annotation_cfg)
        tail = stream_settings.post_stream_rounds
        if _num_rounds != t0 + m_rounds + tail:
            raise ValueError(f"num_rounds {_num_rounds} must equal initial_training_rounds {t0} + monitoring_rounds {m_rounds} + post_stream_rounds {tail}")
        # The acquisition session contract, validated at entry so a run cannot
        # start under a configuration the clients would refuse mid-round.
        from acquisition_sessions import SessionSettings
        session_settings = SessionSettings.from_config(_annotation_cfg)
        if session_settings.enabled:
            if lifecycle_settings.post_discovery_budget_per_client:
                raise ValueError(
                    'annotation.sessions and annotation.post_discovery_budget_per_client are '
                    'alternatives: the session contract replaces the permanent broad drain '
                    'of the capacity configuration.')
            if session_settings.ceiling < lifecycle_settings.budget_per_client:
                raise ValueError(
                    'the inclusive ceiling cannot be smaller than the ordinary ladder it covers')
            if tail < lifecycle_settings.post_discovery_drain_rounds + lifecycle_settings.label_release_lag:
                raise ValueError('post-stream horizon must allow final acquired labels to reach fitting')
            _server_logger.info(
                f"Acquisition sessions ON: {session_settings}; run cap "
                f"{lifecycle_settings.total_budget} labels per client counted on reveals")
        if lifecycle_settings.post_discovery_budget_per_client:
            if lifecycle_settings.post_discovery_budget_per_client < lifecycle_settings.budget_per_client:
                raise ValueError('post-discovery round budget cannot be less than the ordinary round budget')
            if tail < lifecycle_settings.post_discovery_drain_rounds + lifecycle_settings.label_release_lag:
                raise ValueError('post-stream horizon must allow final acquired labels to reach fitting')
        # the stream's arrivals (monitoring rounds) must match the evaluation schedule (server rounds)
        stream_arrivals = {int(c): int(m) + t0 for m, d in (_annotation_stream.get('arrivals', {}) or {}).items() for c in d}
        for c, r in stream_arrivals.items():
            if _annotation_arrivals.get(c) != r:
                raise ValueError(f"class {c} arrives in the stream at server round {r} but the injection schedule says {_annotation_arrivals.get(c)}")
        _server_logger.info(f"Annotation protocol ON: {_annotation_cfg}; state dir {_annotation_state_dir}; "
                            f"initial classes {_initial_classes}; stream {_annotation_stream}; arrivals (server rounds) {_annotation_arrivals}; rounds {_num_rounds}")
    
    # Initialise knowledge states
    # Determine initial known classes based on simulation mode
    # FedAvg mode: All classes known from start, no "other" neuron
    # Adaptive_FedAvg mode: Start with subset, expand as threats discovered
    is_fedavg_mode = main_cfg.get('simulation_mode', 'Adaptive_FedAvg') == 'FedAvg'
    
    if is_fedavg_mode:
        # Standard FedAvg: All classes known from start, no "other" neuron
        initial_known_classes = list(range(main_cfg.num_classes))
        has_other_class = False
        _server_logger.info(f"FedAvg mode: All {len(initial_known_classes)} classes known")
    else:
        # Adaptive_FedAvg: Use initial_selected_classes from config. Whether the head
        # carries an "other" neuron is a declared architecture choice, not implied by the
        # mode: the head without one predicts among confirmed classes only and leaves
        # unconfirmed examples outside fitting.
        initial_known_classes = [0]  # Default to just benign class
        model_cfg = main_cfg.get('model', {}) or {}
        has_other_class = bool(model_cfg.get('has_other_class', True))
        if hasattr(main_cfg, 'config_fit') and main_cfg.config_fit and \
           hasattr(main_cfg.config_fit, 'adaptive_fedavg') and main_cfg.config_fit.adaptive_fedavg:
            adaptive_settings = main_cfg.config_fit.adaptive_fedavg
            if hasattr(adaptive_settings, 'initial_selected_classes'):
                initial_known_classes = list(adaptive_settings.initial_selected_classes)
    
    # Create knowledge states with appropriate "other" class setting
    _client_knowledge_state, _server_evaluation_state = create_initial_knowledge_states(
        initial_known_classes=initial_known_classes,
        dataset_num_classes=main_cfg.num_classes,
        has_other_class=has_other_class
    )
    
    # Initialise model expansion and threat confirmation workflow
    threat_cfg = main_cfg.get("threat_confirmation", {})
    expansion_cfg = main_cfg.get("model_expansion", {})
    
    _expansion_manager = ModelExpansionManager(logger=_server_logger)
    
    confirmation_config = ConfirmationConfig(
        confirmation_delay_rounds=threat_cfg.get("confirmation_delay_rounds", 2),
        auto_confirm=threat_cfg.get("auto_confirm", True),
        min_confidence_for_confirmation=threat_cfg.get("min_confidence_for_confirmation", 0.5),
        max_pending_threats=threat_cfg.get("max_pending_threats", 10)
    )
    _threat_workflow = ThreatConfirmationWorkflow(config=confirmation_config, logger=_server_logger)
    
    # Initialise threat discovery mapper for evaluation
    # Maps detected threats to actual dataset class IDs (evaluation only - no information leak to training)
    global _threat_mapper
    _threat_mapper = ThreatDiscoveryMapper(logger=_server_logger)
    
    # Log and print threat discovery initialisation
    simple_colored_print("=" * 80, Colours.CYAN.value, timestamp=False)
    simple_colored_print("Realistic Threat Discovery Initialized", Colours.GREEN.value)
    simple_colored_print(f"  - Initial known threats: {initial_known_classes}", Colours.CYAN.value)
    simple_colored_print(f"  - Dataset total classes: {main_cfg.num_classes}", Colours.CYAN.value)
    simple_colored_print(f"  - Initial model architecture: {_client_knowledge_state.model_architecture_classes} classes", Colours.CYAN.value)
    simple_colored_print("=" * 80, Colours.CYAN.value, timestamp=False)
    
    # Log expansion and confirmation initialisation
    simple_colored_print("=" * 80, Colours.MAGENTA.value, timestamp=False)
    simple_colored_print("Dynamic Model Expansion Initialized", Colours.GREEN.value)
    simple_colored_print(f"  - Confirmation delay: {confirmation_config.confirmation_delay_rounds} rounds", Colours.MAGENTA.value)
    simple_colored_print(f"  - Auto-confirmation: {confirmation_config.auto_confirm}", Colours.MAGENTA.value)
    simple_colored_print(f"  - Expansion strategy: {expansion_cfg.get('strategy', 'glorot_uniform')}", Colours.MAGENTA.value)
    simple_colored_print("=" * 80, Colours.MAGENTA.value, timestamp=False)
    
    _server_logger.info("=" * 80)
    _server_logger.info("Realistic Threat Discovery Initialized")
    _server_logger.info(f"  - Initial known threats: {initial_known_classes}")
    _server_logger.info(f"  - Dataset total classes: {main_cfg.num_classes}")
    _server_logger.info(f"  - Initial model architecture: {_client_knowledge_state.model_architecture_classes} classes")
    _server_logger.info("=" * 80)
    _server_logger.info("Dynamic Model Expansion Initialized")
    _server_logger.info(f"  - Confirmation delay: {confirmation_config.confirmation_delay_rounds} rounds")
    _server_logger.info(f"  - Auto-confirmation: {confirmation_config.auto_confirm}")
    _server_logger.info(f"  - Expansion strategy: {expansion_cfg.get('strategy', 'glorot_uniform')}")
    _server_logger.info("=" * 80)
    
    # Get output directory from main config
    if hasattr(main_cfg, 'hydra') and hasattr(main_cfg.hydra, 'runtime') and hasattr(main_cfg.hydra.runtime, 'output_dir'):
        _output_dir = main_cfg.hydra.runtime.output_dir
    else:
        # Output directory is required for saving experiment results
        raise RuntimeError("Output directory not set in configuration (hydra.runtime.output_dir missing). Aborting.")


def set_partition_metadata(partition_metadata, injection_mode: str = 'all_clients'):
    """
    Set partition metadata for non-IID support.
    
    Called after data partitioning to enable:
    - Realistic injection mode (only inject to clients with the class)
    - Per-client class tracking for visualisation
    
    Args:
        partition_metadata: PartitionMetadata from partition_data()
        injection_mode: 'all_clients' (default) or 'realistic'
    """
    global _partition_metadata, _injection_mode
    _partition_metadata = partition_metadata
    _injection_mode = injection_mode
    
    if _server_logger:
        _server_logger.info(f"Partition metadata set: mode={partition_metadata.partition_mode}, "
                          f"injection_mode={injection_mode}, "
                          f"heterogeneity={partition_metadata.get_heterogeneity_score():.4f}")
        for cid, classes in partition_metadata.client_class_distribution.items():
            _server_logger.info(f"  Client {cid}: classes {sorted(classes)}")


def aggregate_fit_metrics(metrics):
    """
    Flower fit_metrics_aggregation_fn. Keeps every client's report for the evaluate
    step of the same round (local results are retained alongside the aggregate, so an
    arrival concentrated on one client is not averaged away) and returns summed counts.
    """
    global _pending_fit_reports
    _pending_fit_reports = [dict(m) for _, m in metrics]
    # persist the per-client reports so the recovery criterion can be judged per client;
    # the round is read from the reports' monitoring_round plus the clock
    try:
        if _annotation_enabled and _annotation_state_dir:
            os.makedirs(_annotation_state_dir, exist_ok=True)
            t0 = int((_annotation_stream or {}).get('initial_training_rounds', 3))
            rnd = int(_pending_fit_reports[0].get('monitoring_round', 0)) + t0 if _pending_fit_reports else 0
            with open(os.path.join(_annotation_state_dir, f'reports_round_{rnd}.json'), 'w') as fh:
                json.dump([{k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) else v)
                            for k, v in m.items()} for m in _pending_fit_reports], fh)
    except Exception as e:
        _server_logger.warning(f"could not persist per-client reports: {e}")
    summed = {}
    for _, m in metrics:
        for k, v in m.items():
            # the report carries string metadata as well as counts: `version_id` and
            # `version_id_monitored` name the detectors of the round, and an identity
            # does not sum. The per-client reports keep them; the aggregate does not
            if isinstance(v, str):
                continue
            # `taper_` and `scarce_` are adaptive allocation's counters: clients tapering
            # a class, candidates dropped, and eligible scarce classes, summed per round
            if k.startswith(('annot_', 'annotr_', 'alloc_', 'spent_', 'yield_', 'win_n_', 'win_flag_', 'buffer_', 'backlog', 'version_', 'episode_', 'rollback', 'moments_', 'shared_',
                             'taper_', 'scarce_')):
                summed[k] = summed.get(k, 0) + int(v)
    return summed


def _learning_classes(server_round: int):
    """Classes confirmed recently enough to receive the learning allocation."""
    horizon = int(_annotation_cfg.get('learning_rounds', 4))
    return sorted(c for c, r in _confirmed_round.items() if 0 <= server_round - r < horizon)


def _pool_shared_references(server_round: int):
    """
    Pool the moments the clients released this round and publish a shared reference per
    class where the publication rule (lifecycle.publish_shared) allows it. The transport is files
    under the annotation directory, as the per-client reports are; Flower's metrics stay
    scalars. Returns the classes published, for the round's log.
    """
    from annotation import load_moments, load_shared_reference, save_shared_reference
    from lifecycle import pool_moments, publish_shared
    cfg = _annotation_cfg or {}
    if not _annotation_state_dir or str(cfg.get('arm', 'local')) != 'shared':
        return []
    reports = {}
    for name in sorted(os.listdir(_annotation_state_dir)):
        if not (name.startswith('client_') and name.endswith('_moments.json')):
            continue
        cid = name[len('client_'):-len('_moments.json')]
        held = load_moments(_annotation_state_dir, cid)
        if held:
            reports[cid] = held
    if not reports:
        return []
    pooled = pool_moments(reports, float(cfg.get('shrink', 0.05)))
    published = publish_shared(pooled, _annotation_state_dir,
                               int(cfg.get('min_version_samples', 30)),
                               int(cfg.get('moment_batch', 30)), server_round,
                               load_shared_reference, save_shared_reference)
    for ref in published:
        _server_logger.info(
            f"Round {server_round}: shared reference for class {ref.cls} published from "
            f"{len(ref.contributors)} client(s), {ref.n} samples: contributors {ref.contributors}, "
            f"versions {ref.versions}")
    return published


def _attribution_breakdown(reports, region_key: str, prefix: str = 'attr_'):
    """
    How the clients that hold this region attribute it, by name and count. The alarm is
    reported split by attribution so that one sustained only by `adaptation` or
    `mismatch` regions is visible as such; the split never changes the alarm rule.

    `prefix` selects the reading: `attr_pre_` is what each client knew before this round's
    draws, which is the operational record of an alarm the pooled statistic raised without
    any client crossing its own threshold, and `attr_` is what its annotations then made of
    it. Both are kept, and neither stands for the other.
    """
    from lifecycle import ATTRIBUTION_NAMES
    out = {}
    for m in reports:
        code = m.get(f'{prefix}{region_key}')
        if code is None:
            continue
        name = ATTRIBUTION_NAMES.get(int(code))
        if name is None:
            continue
        out[name] = out.get(name, 0) + 1
    return dict(sorted(out.items()))


def _regional_decisions(cfg, reports, regions, observational, metrics, lines, alarm_regions,
                        alarmed_keys, would_alarm_keys):
    """
    Procedure version 2. Per region, every client's usable evidence, the natural-log p-values
    of its rate test (`win_lpr_`) and its MMD test (`win_lpm_`), is combined into one
    region-window score (`regional_evidence.region_score`, log10 p): the smaller of Fisher's
    pooled statistic and the Sidak-adjusted smallest p-value. The region alarms when its score
    is strictly below `annotation.alarm_tau`, the threshold a conformal calibration record sets
    from known-only runs. `ann_score_min` is the round's smallest score, from which a producer's
    stream score is read; it is +inf in a round with no scored region.

    Under observational feedback a crossing is recorded as `ann_would_alarm_<region>` and no
    alarm is raised. A run that intervenes without a threshold is refused rather than left
    unable to alarm.
    """
    import math
    import regional_evidence as rev
    tau = cfg.get('alarm_tau')
    tau = None if tau is None else float(tau)
    if tau is None and not observational:
        raise ValueError('a run under the regional tests that intervenes needs annotation.alarm_tau, '
                         'the threshold of its calibration record')
    if tau is not None and not math.isfinite(tau):
        raise ValueError(f'annotation.alarm_tau={tau} is not a finite threshold')
    alarm = False
    round_min, total_terms = math.inf, 0
    for r in sorted(regions):
        n = sum(int(m.get(f'win_n_{r}', 0)) for m in reports)
        f = sum(int(m.get(f'win_flag_{r}', 0)) for m in reports)
        metrics[f'ann_n_{r}'] = int(n); metrics[f'ann_flag_{r}'] = int(f)
        metrics[f'ann_rate_{r}'] = float(f / n) if n else -1.0
        rate = [float(m[f'win_lpr_{r}']) for m in reports if f'win_lpr_{r}' in m]
        mmd = [float(m[f'win_lpm_{r}']) for m in reports if f'win_lpm_{r}' in m]
        metrics[f'ann_terms_rate_{r}'] = len(rate)
        metrics[f'ann_terms_mmd_{r}'] = len(mmd)
        total_terms += len(rate) + len(mmd)
        score = rev.region_score(rate + mmd)
        if score['m'] == 0:
            continue
        metrics[f'ann_score_{r}'] = float(score['score'])
        metrics[f'ann_pooled_{r}'] = float(score['pooled'])
        metrics[f'ann_local_{r}'] = float(score['local'])
        round_min = min(round_min, float(score['score']))
        lines.append(f"{r}: log10p {score['score']:.2f} (pooled {score['pooled']:.2f}, single-client "
                     f"{score['local']:.2f}; {len(rate)} rate and {len(mmd)} MMD terms)")
        if tau is None or not score['score'] < tau:
            continue
        if observational:
            would_alarm_keys.add(str(r))
            metrics[f'ann_would_alarm_{r}'] = 1
            lines.append(f'{r} would alarm, below {tau:.3f}; feedback is observational, no alarm raised')
            continue
        alarm = True
        alarmed_keys.add(str(r))
        breakdown = _attribution_breakdown(reports, r)
        before = _attribution_breakdown(reports, r, prefix='attr_pre_')
        for name, count in breakdown.items():
            metrics[f'ann_attr_{name}_{r}'] = int(count)
        for name, count in before.items():
            metrics[f'ann_attr_pre_{name}_{r}'] = int(count)
        alarm_regions.append(f"{r}: log10p {score['score']:.2f} below {tau:.3f} (pooled {score['pooled']:.2f}, "
                             f"single-client {score['local']:.2f}, {score['m']} terms); "
                             f'attribution at the alarm {before or "none reported"}, '
                             f'after this round\'s annotations {breakdown or "none reported"}')
    metrics['ann_score_min'] = float(round_min)
    metrics['ann_terms_total'] = int(total_terms)
    if tau is not None:
        metrics['ann_alarm_tau'] = float(tau)
    return alarm


def _process_annotation_reports(server_round: int):
    """
    Pool the clients' window statistics and annotation counts for this round, apply
    the window alarm, decide confirmations, and set whether the next fit round may
    reveal labels. Returns (metrics_for_history, classes_to_confirm).

    Alarm: each client reports, per predicted-class region of its frozen detector
    version, the z of its window's flagged rate and MMD against that version's null
    (bootstrap windows of the client's designated calibration set with mixture
    variation). The server combines the clients' z per region with Stouffer's method
    weighted by window size, and also keeps the largest single-client z, so an arrival
    concentrated on one client is not averaged away. Any region above alarm_k alarms.

    Confirmation: annotations of an unknown class over the window reach min_consistent.
    Expansions are serialised: one class per round, the rest keep their evidence.
    Annotation stays open while the alarm holds or a class is in its learning window.
    """
    global _annotation_open, _annotation_counts, _annotation_started, _alarm_regions_last, _alarm_regions_round
    _alarm_regions_last = []
    _alarm_regions_round = -1
    reports = _pending_fit_reports
    cfg = _annotation_cfg
    try:
        _shared_published = _pool_shared_references(server_round)
    except Exception as e:                      # pooling must never take a round down
        _server_logger.warning(f"could not pool shared references: {e}")
        _shared_published = []
    alarm_k = float(cfg.get('alarm_k', 3.0))
    # the combined rule: the pooled statistic, or any single client's z above its own
    # threshold. A bare "any client above alarm_k" raises the false-alarm rate with the
    # number of clients, so the local threshold is calibrated as part of the one rule that
    # is deployed. Absent, the local half is off and only the pooled statistic alarms.
    _k_local = cfg.get('alarm_k_local', None)
    alarm_k_local = float(_k_local) if _k_local is not None else float('inf')
    min_region = int(cfg.get('min_region', 50))
    # Observational feedback: the calibration producer computes and records every
    # statistic, records what would have alarmed under the run's thresholds as
    # `ann_would_alarm_*`, raises no alarm and broadcasts no region, so nothing
    # downstream of the statistics acts on them.
    feedback = str(cfg.get('feedback', 'intervening'))
    if feedback not in ('observational', 'intervening'):
        raise ValueError(f"annotation.feedback must be 'observational' or 'intervening', not {feedback!r}")
    observational = feedback == 'observational'
    would_alarm_keys = set()

    regions = set()
    for m in reports:
        for k in m:
            if k.startswith('win_n_') and k != 'win_n_total':
                regions.add(k[len('win_n_'):])
    metrics = {}
    alarm = False
    alarm_regions = []
    alarmed_keys = set()
    lines = []
    if 'evidence' in cfg:
        # Procedure version 2: the calibrated region-window score. It replaces the pooled and
        # single-client z below, and nothing else in this function differs.
        alarm = _regional_decisions(cfg, reports, regions, observational, metrics, lines,
                                    alarm_regions, alarmed_keys, would_alarm_keys)
        regions = set()
    for r in sorted(regions):
        n = sum(int(m.get(f'win_n_{r}', 0)) for m in reports)
        f = sum(int(m.get(f'win_flag_{r}', 0)) for m in reports)
        metrics[f'ann_n_{r}'] = int(n); metrics[f'ann_flag_{r}'] = int(f)
        metrics[f'ann_rate_{r}'] = float(f / n) if n else -1.0
        for stat, key in (('zr', 'rate'), ('zm', 'mmd')):
            zs = [(float(m[f'win_{stat}_{r}']), int(m.get(f'win_n_{r}', 0))) for m in reports
                  if f'win_{stat}_{r}' in m and float(m[f'win_{stat}_{r}']) > -90 and int(m.get(f'win_n_{r}', 0)) >= min_region]
            if not zs:
                continue
            w = np.array([n_i for _, n_i in zs], dtype=float)
            z = np.array([z_i for z_i, _ in zs])
            pooled = float((w * z).sum() / np.sqrt((w * w).sum()))
            largest = float(z.max())
            metrics[f'ann_z_{key}_{r}'] = pooled
            metrics[f'ann_zmax_{key}_{r}'] = largest
            lines.append(f'{r}:{key} pooled z={pooled:.1f} max={largest:.1f} ({len(zs)} clients)')
            by_pooled, by_local = pooled > alarm_k, largest > alarm_k_local
            if by_pooled or by_local:
                rule = 'pooled' if not by_local else ('local' if not by_pooled else 'both')
                code = {'pooled': 1, 'local': 2, 'both': 3}[rule]
                if observational:
                    would_alarm_keys.add(str(r))
                    metrics[f'ann_would_alarm_{key}_{r}'] = code
                    lines.append(f'{r}:{key} would alarm by {rule}; feedback is observational, no alarm raised')
                    continue
                alarm = True
                alarmed_keys.add(str(r))
                metrics[f'ann_rule_{key}_{r}'] = code
                # what the contributing clients' annotations say raised it.
                # Every client reports an attribution for every region, so a pooled alarm in
                # which no single client crossed its own threshold still has one.
                breakdown = _attribution_breakdown(reports, r)
                before = _attribution_breakdown(reports, r, prefix='attr_pre_')
                for name, count in breakdown.items():
                    metrics[f'ann_attr_{name}_{r}'] = int(count)
                for name, count in before.items():
                    metrics[f'ann_attr_pre_{name}_{r}'] = int(count)
                alarm_regions.append(f'{r}:{key} z={pooled:.1f} max={largest:.1f} by {rule}; '
                                     f'attribution at the alarm {before or "none reported"}, '
                                     f'after this round\'s annotations {breakdown or "none reported"}')
    metrics['ann_alarm'] = bool(alarm)
    metrics['ann_feedback'] = feedback
    if observational:
        metrics['ann_would_alarm'] = bool(would_alarm_keys)
        metrics['ann_would_alarm_regions'] = ','.join(sorted(would_alarm_keys))
    # Federation alerts from either branch reach clients in the next round. Under
    # observational feedback the list is empty by construction.
    _alarm_regions_last = sorted(alarmed_keys)
    _alarm_regions_round = int(server_round)
    metrics['ann_alarm_regions'] = ','.join(_alarm_regions_last)
    metrics['ann_shared_published'] = int(len(_shared_published))
    for ref in _shared_published:
        metrics[f'ann_shared_n_c{ref.cls}'] = int(ref.n)
        metrics[f'ann_shared_sites_c{ref.cls}'] = int(len(ref.contributors))
    for k in ('backlog', 'version_switch', 'version_pending', 'version_candidate', 'version_gate1', 'version_gate2', 'version_gate3', 'version_refresh'):
        metrics[f'ann_{k}'] = int(sum(int(m.get(k, 0)) for m in reports))
    for m in reports:                                   # per-class switches and monitoring coverage
        for k, v in m.items():
            if k.startswith('version_switch_c'):
                metrics[f'ann_{k}'] = metrics.get(f'ann_{k}', 0) + int(v)
    for stat in ('rate', 'mmd', 'prov'):
        cov = [(float(m.get(f'win_cov_{stat}', 1.0 if stat != 'prov' else 0.0)), int(m.get('win_n_total', 0))) for m in reports if int(m.get('win_n_total', 0)) > 0]
        metrics[f'ann_coverage_{stat}'] = float(sum(c * n for c, n in cov) / sum(n for _, n in cov)) if cov else (1.0 if stat != 'prov' else 0.0)
    metrics['ann_coverage'] = metrics['ann_coverage_rate']
    # recognition and familiarity on the same held-out samples, averaged over the clients
    # that reported them: the per-client series the figure needs is in their own reports
    recalls = {}
    for m in reports:
        for k, v in m.items():
            if k.startswith('heldout_recall_') or k.startswith('heldout_flag_'):
                recalls.setdefault(k, []).append(float(v))
    for k, v in recalls.items():
        metrics[f'ann_{k}'] = float(np.mean(v))

    # annotation counts this round, and confirmation over the window
    counts = {}
    roles = {}
    for m in reports:
        for k, v in m.items():
            if k.startswith('annotr_'):
                role, cls = k[len('annotr_'):].rsplit('_', 1)
                bucket = roles.setdefault(role, {})
                bucket[int(cls)] = bucket.get(int(cls), 0) + int(v)
            elif k.startswith('annot_') and k[len('annot_'):].lstrip('-').isdigit():
                c = int(k[len('annot_'):]); counts[c] = counts.get(c, 0) + int(v)
    _annotation_counts[server_round] = counts
    window = int(cfg.get('confirmation_window_rounds', 2))
    min_consistent = int(cfg.get('min_consistent', 30))
    known = set(int(c) for c in _client_knowledge_state.trained_specific_classes)
    tally = {}
    for rnd in range(server_round - window + 1, server_round + 1):
        for c, v in _annotation_counts.get(rnd, {}).items():
            tally[c] = tally.get(c, 0) + v
    for c, v in tally.items():
        if c not in known and v >= min_consistent and c not in _eligible_pending:
            _eligible_pending[c] = (int(server_round), int(v))
    for c in [c for c in _eligible_pending if c in known]:
        _eligible_pending.pop(c)
    # once the evidence has met the confirmation count a class stays eligible until it is
    # expanded, whatever the sliding tally does meanwhile
    eligible = sorted(_eligible_pending, key=lambda c: (_eligible_pending[c][0], -_eligible_pending[c][1]))
    to_confirm = eligible[:1]          # one coordinated expansion per update boundary
    waiting = eligible[1:]
    # The whole eligible set, every round, so a consumer that never expands (the
    # non-adaptive reference) records every class that
    # would have been confirmed and not only the first, which stays at the head of the
    # queue for ever when nothing confirms it.
    metrics['ann_eligible'] = ','.join(str(int(c)) for c in eligible)
    for c, v in tally.items():
        metrics[f'ann_tally_{c}'] = int(v)

    learning = _learning_classes(server_round + 1)
    trigger = str(cfg.get('trigger', 'alarm'))
    if alarm:
        _annotation_started = True
    # Annotation begins no earlier than the round after an alarm and then continues
    # within the total budget, whether or not the first alarm is still active.
    # Under `schedule` it begins at the first scheduled session round instead and reads no
    # alarm at all, so the control's activation is independent of the alarm.
    if trigger == 'always':
        _annotation_open = True
    elif trigger == 'schedule':
        first_session = int((cfg.get('stream', {}) or {}).get('initial_training_rounds', 3)) + 1
        _annotation_open = (server_round + 1) >= first_session
    else:
        _annotation_open = bool(_annotation_started)
    metrics['ann_unused'] = int(sum(int(m.get('annot_unused', 0)) for m in reports))
    metrics['ann_started'] = bool(_annotation_started)

    _server_logger.info(f"Round {server_round}: ANNOTATION - regions " + "; ".join(lines))
    _server_logger.info(f"Round {server_round}: ANNOTATION - alarm={alarm} {alarm_regions}; revealed this round {counts} by role {roles}; "
                        f"window tally {tally}; to confirm {to_confirm}; waiting {waiting}; learning {learning}; "
                        f"backlog {metrics['ann_backlog']}; versions switched {metrics['ann_version_switch']} pending {metrics['ann_version_pending']} "
                        f"(gates {metrics['ann_version_gate1']}/{metrics['ann_version_gate2']}/{metrics['ann_version_gate3']} of {metrics['ann_version_candidate']} candidates); unused budget {metrics['ann_unused']}; monitoring coverage rate {metrics['ann_coverage_rate']:.3f} mmd {metrics['ann_coverage_mmd']:.3f} provisional {metrics['ann_coverage_prov']:.3f}; "
                        f"held-out recall {{{', '.join(f'{k[len("ann_heldout_recall_"):]}: {v:.3f}' for k, v in metrics.items() if k.startswith('ann_heldout_recall_'))}}}; "
                        f"next round annotation {'OPEN' if _annotation_open else 'closed'}")
    print_and_log(f"ANNOTATION round {server_round}: alarm={alarm} {alarm_regions} revealed={counts} tally={tally} confirm={to_confirm} "
                  f"waiting={waiting} learning={learning} backlog={metrics['ann_backlog']} switched={metrics['ann_version_switch']} coverage={metrics['ann_coverage_rate']:.2f}/{metrics['ann_coverage_mmd']:.2f}/{metrics['ann_coverage_prov']:.2f}",
                  _server_logger, Colours.MAGENTA.value)
    return metrics, to_confirm


def get_on_fit_config(config: DictConfig):
    """
    Enhanced fit configuration that handles adaptive federated averaging
    and sends client knowledge state for realistic threat discovery
    """
    def fit_config_fn(server_round: int):
        
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f'{now} {Colours.YELLOW.value}Round {Colours.BLUE.value}{server_round}{Colours.YELLOW.value}: Server - Returning fit configuration to clients{Colours.NORMAL.value}')
        _server_logger.info(f'Round {server_round}: Server - Returning fit configuration to clients')
        
        fit_config = {
            'lr': config.lr, 
            'momentum': config.momentum,
            'local_epochs': config.local_epochs,
            'server_round': server_round,
            'unlabelled_policy': _unlabelled_policy,
            'annotation_enabled': str(_annotation_enabled),
            'annotation_open': str(bool(_annotation_open)),
            'annotation_budget': int(_annotation_cfg.get('budget_per_client', 100)),
            'annotation_fpr': float(_annotation_cfg.get('fpr', 0.01)),
            'annotation_shrink': float(_annotation_cfg.get('shrink', 0.05)),
            'annotation_pool_factor': int(_annotation_cfg.get('pool_factor', 3)),
            'annotation_state_dir': str(_annotation_state_dir),
            'annotation_arriving_fraction': float(_annotation_cfg.get('arriving_fraction', 0.3)),
            'initial_classes': json.dumps(list(_initial_classes)),
            'annotation_cfg': json.dumps(dict(_annotation_cfg), default=str),
            'annotation_alarm_regions': json.dumps(list(_alarm_regions_last)),
            'annotation_alarm_regions_round': int(_alarm_regions_round),
            'annotation_arrivals': json.dumps({int(k): int(v) for k, v in _annotation_arrivals.items()}),
            'annotation_learning_classes': json.dumps(_learning_classes(server_round)),
            'annotation_stream': json.dumps(dict(_annotation_stream), default=str),
            'num_rounds': int(_num_rounds),
            'reference_cfg': json.dumps(_reference_cfg, default=str),
        }
        if _annotation_enabled:
            _server_logger.info(f"Round {server_round}: annotation {'OPEN' if _annotation_open else 'closed'} for this fit round")

        # Send client knowledge state to clients for training
        # This enables realistic label remapping based on known threats
        global _client_knowledge_state
        if _client_knowledge_state is not None:
            # Serialise knowledge state for transmission
            fit_config['client_known_threats'] = json.dumps(_client_knowledge_state.trained_specific_classes)
            fit_config['class_mapping'] = json.dumps({int(k): int(v) for k, v in _client_knowledge_state.class_mapping.items()})
            fit_config['model_architecture_classes'] = _client_knowledge_state.model_architecture_classes
            
            server_log_and_print(
                f"Sending client knowledge state - Known threats: {_client_knowledge_state.trained_specific_classes}, Model classes: {_client_knowledge_state.model_architecture_classes}",
                _server_logger,
                server_round,
                "Server",
                Colours.CYAN.value
            )

        # Handle adaptive FedAvg configuration
        if "adaptive_fedavg" in config and config.adaptive_fedavg:
            af = config.adaptive_fedavg
            fit_config['adaptive_fedavg'] = 'True'
            fit_config['num_injections'] = int(af.num_injections)
            fit_config['initial_selected_classes'] = json.dumps(list(af.initial_selected_classes))
            fit_config['injection_rounds'] = json.dumps(list(af.injection_rounds))
            fit_config['injection_specific_classes'] = json.dumps([list(x) for x in af.injection_specific_classes])
            fit_config['all_classes'] = json.dumps(list(af.all_classes))
            
            # Partition-aware injection: send injection_mode and per-client class distribution
            # so clients can compute their effective active_classes
            global _injection_mode, _partition_metadata
            fit_config['injection_mode'] = _injection_mode
            
            if _injection_mode == 'partition_aware' and _partition_metadata is not None:
                # Serialise per-client class distribution: {cid: [class_list]}
                client_classes = {
                    str(cid): list(classes) 
                    for cid, classes in _partition_metadata.client_class_distribution.items()
                }
                fit_config['client_class_distribution'] = json.dumps(client_classes)
                if _server_logger:
                    _server_logger.info(f"Round {server_round}: Partition-aware mode - sending client class distribution")
            
            # Check for newly discovered classes from previous round (for Continual Learning)
            # round - 1 because confirmation happens in the evaluation of the previous round
            previous_round = server_round - 1
            global _newly_discovered_classes_history
            if previous_round in _newly_discovered_classes_history:
                new_classes = _newly_discovered_classes_history[previous_round]
                fit_config['new_classes'] = json.dumps(new_classes)
                if _server_logger:
                    _server_logger.info(f"Round {server_round}: Notifying clients of new classes for CL: {new_classes}")
            
            # Send class balancing flag - once active, clients should apply balancing EVERY round
            # This enables SMOTE and/or class weighting after threat discovery
            # Necessary because clients are stateless and get fresh (unbalanced) data each round
            global _class_balancing_active
            fit_config['class_balancing_active'] = str(_class_balancing_active)
            
            # Send cumulative list of discovered classes for SMOTE targeting
            # All classes discovered after initial training, including earlier rounds
            global _all_discovered_classes
            if _all_discovered_classes:
                fit_config['smote_target_classes'] = json.dumps(list(_all_discovered_classes))
                if _server_logger:
                    _server_logger.info(f"Round {server_round}: Discovered classes for balancing (cumulative): {list(_all_discovered_classes)}")
            
            if _class_balancing_active and _server_logger:
                _server_logger.debug(f"Round {server_round}: Class balancing active - clients will apply SMOTE/weighting")
            
            if _server_logger:
                _server_logger.info(f"Round {server_round}: Adaptive FedAvg enabled with {af.num_injections} injections")
        else:
            fit_config['adaptive_fedavg'] = 'False'
        
        return fit_config

    return fit_config_fn


def get_on_evaluate_config(server_round: int) -> Dict[str, int]:
    """
    Send knowledge state and model architecture info to clients for evaluation.
    
    Clients need to know:
    - Which classes are "known" to remap validation labels correctly
    - Current model architecture to detect if expansion occurred
    """
    config = {"server_round": server_round}
    
    # Include client knowledge state for label remapping during evaluation
    if _client_knowledge_state is not None:
        # Serialise to JSON string (Flower only accepts scalar types in config)
        config["client_known_threats"] = json.dumps(_client_knowledge_state.to_dict())
        
        # Include model architecture classes for expansion detection in evaluate()
        config["model_architecture_classes"] = _client_knowledge_state.model_architecture_classes
        
        _server_logger.info(f"Round {server_round}: Server - Sending evaluation config with knowledge state")
        _server_logger.info(f"  model_architecture_classes: {_client_knowledge_state.model_architecture_classes}")
    
    return config


def get_enhanced_evaluate_fn(server_model, cached_test_set, main_cfg: DictConfig, fedavg_strategy=None):
    """
    Enhanced evaluation function with multi-layer evaluation and anomaly detection.
    
    Supports dynamic model expansion during evaluation when threats are confirmed.
    
    Args:
        server_model: Initial server model
        cached_test_set: Cached test dataset
        main_cfg: Configuration
        fedavg_strategy: FedAvg strategy (for updating parameters after expansion)
    """
    # Store initial server model globally for expansion persistence
    global _server_model
    _server_model = server_model
    
    # Initialise drift detection on first call
    if _anomaly_detector is None:
        _initialize_anomaly_detection(main_cfg)
    else:
        # Always update output directory for new runs
        global _output_dir
        if hasattr(main_cfg, 'hydra') and hasattr(main_cfg.hydra, 'runtime') and hasattr(main_cfg.hydra.runtime, 'output_dir'):
            _output_dir = main_cfg.hydra.runtime.output_dir
    
    def evaluate_fn(server_round: int, parameters: NDArrays, config: Dict[str, Scalar]):
        # Access global variables for model expansion and knowledge state management
        global _server_model
        global _client_knowledge_state
        
        _server_logger.info(f'Round {server_round}: Enhanced server evaluation starting')
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f'{now} {Colours.YELLOW.value}Round {Colours.BLUE.value}{server_round}{Colours.YELLOW.value}: Enhanced Server - Evaluating with anomaly detection{Colours.NORMAL.value}')

        # DEBUG: Check weights received for evaluation
        weights_checksum = sum([np.sum(w) for w in parameters])
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f'{now} {Colours.CYAN.value}[Enhanced Server] Round {server_round}: Evaluating with weights checksum: {weights_checksum:.6f}{Colours.NORMAL.value}')
        _server_logger.info(f'Round {server_round}: Evaluating with weights checksum: {weights_checksum:.6f}')
        
        # Update global model weights (handle architecture changes from expansion)
        # Check if model architecture changed due to expansion in previous round
        try:
            current_model_output = _server_model.output_shape[-1]
            # Check output layer shape from parameters (last weight matrix)
            parameters_output = parameters[-2].shape[-1]  # -2 is output layer weights, -1 is output dim
            
            if current_model_output != parameters_output:
                _server_logger.warning(f"Round {server_round}: Model architecture mismatch detected!")
                _server_logger.warning(f"  Server model: {current_model_output} neurons")
                _server_logger.warning(f"  Aggregated weights: {parameters_output} neurons")
                _server_logger.warning(f"  Keeping expanded model weights, skipping aggregated weight update")
                simple_colored_print(f"⚠️  Architecture mismatch: Server has {current_model_output} neurons, clients trained with {parameters_output} neurons", Colours.YELLOW.value)
                simple_colored_print(f"   Keeping expanded server model. Clients will expand in next round.", Colours.CYAN.value)
            else:
                # Architecture matches, safe to update weights
                _server_model.set_weights(parameters)
        except Exception as e:
            _server_logger.error(f"Round {server_round}: Error checking/setting weights: {e}")
            _server_logger.error(f"  Keeping current server model weights")
        
        # Get current active classes based on adaptive settings 
        current_known_classes, unknown_classes = _get_current_class_split(server_round, main_cfg)
        
        # Multi-layered evaluation approach
        # Get trained vs injected classes from knowledge states
        trained_classes = _client_knowledge_state.trained_specific_classes if _client_knowledge_state else current_known_classes
        injected_classes = _server_evaluation_state.injected_classes if _server_evaluation_state else current_known_classes
        
        _server_logger.info(f"Round {server_round}: Multi-layer evaluation")
        _server_logger.info(f"  Layer 1 (Client Task): trained_classes={trained_classes}")
        _server_logger.info(f"  Layer 2 (Threat Detection): injected_classes={injected_classes}")
        _server_logger.info(f"  Layer 3 (Research): all_classes={list(range(main_cfg.num_classes))}")
        
        # LAYER 1: Client task performance (PRIMARY for Flower)
        client_task_metrics = _evaluate_client_task(_server_model, cached_test_set, trained_classes, server_round, main_cfg)
        
        # LAYER 2: Threat detection capability (for anomaly detection)
        threat_detection_metrics = _evaluate_threat_detection(_server_model, cached_test_set, injected_classes, server_round, main_cfg)
        
        # LAYER 3: Full dataset research analysis (for logging/papers)
        full_metrics = _evaluate_full_dataset(_server_model, cached_test_set, server_round, main_cfg)
        
        # Unknown-class metrics are not computed; the record holds zeros
        unknown_metrics = {"accuracy": 0.0, "avg_confidence": 0.0, "sample_count": 0}
        
        # Annotation protocol: aggregate the clients' window statistics and annotation
        # counts for this round; decide the alarm and the confirmations from them.
        annotation_metrics, annotation_confirm = ({}, [])
        if _annotation_enabled:
            try:
                annotation_metrics, annotation_confirm = _process_annotation_reports(server_round)
            except Exception as e:
                _server_logger.error(f"Round {server_round}: annotation processing failed: {e}")
                import traceback; _server_logger.error(traceback.format_exc())
                print_and_log(f"ANNOTATION ERROR in round {server_round}: {e!r} (see server.log)", _server_logger, Colours.RED.value)

        # Perform anomaly detection using ConceptDriftDetector to monitor performance
        try:
            # Known classes are the CONFIRMED classes (with neurons), not the INJECTED classes (from schedule)
            # Injected classes (in training data) are not known until confirmed via threat detection
            confirmed_classes = _client_knowledge_state.trained_specific_classes if _client_knowledge_state else current_known_classes
            _anomaly_detector.update_known_classes(confirmed_classes)
            _server_logger.info(f"Round {server_round}: Anomaly detection using confirmed classes: {confirmed_classes}")
            
            # Get all classes from config
            all_classes = list(range(main_cfg.num_classes))
            
            # Use Layer 2 metrics (threat detection) for anomaly detection
            # These metrics show the true "other" volume including newly injected classes
            other_class_metrics = {
                'confidence': threat_detection_metrics.get('other_confidence', 0.0),
                'volume': threat_detection_metrics.get('other_volume', 0.0)
            }
            
            # Use Layer 1 metrics for known classes (avoids re-evaluation and mapping issues)
            known_class_metrics = {
                'accuracy': client_task_metrics['accuracy'],
                'confidence': client_task_metrics['avg_confidence']
            }
            
            # Use the ConceptDriftDetector for comprehensive anomaly detection
            _server_logger.info(f"Round {server_round}: Using ConceptDriftDetector for anomaly detection")
            _server_logger.info(f"Round {server_round}: Layer 2 metrics for anomaly detection: {other_class_metrics}")
            anomaly_metrics = _anomaly_detector.detect_anomaly(
                model=_server_model,
                test_dataset=cached_test_set,
                server_round=server_round,
                all_classes=all_classes,
                other_class_metrics=other_class_metrics,
                known_class_metrics=known_class_metrics,
                prediction_entropy=threat_detection_metrics.get('prediction_entropy', None)
            )
            _server_logger.info(f"Round {server_round}: ConceptDriftDetector completed successfully")
            
            # Log results with coloured output
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if anomaly_metrics.is_anomaly:
                print(f"{now} {Colours.RED.value}🚨 PERFORMANCE ANOMALY DETECTED in Round {server_round}! 🚨{Colours.NORMAL.value}")
                _server_logger.warning(f"PERFORMANCE ANOMALY DETECTED in Round {server_round}")
            else:
                print(f"{now} {Colours.GREEN.value}✅ No anomaly detected in Round {server_round}{Colours.NORMAL.value}")
                _server_logger.info(f"No anomaly detected in Round {server_round}")
            
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"{now} {Colours.CYAN.value}Anomaly Score: {anomaly_metrics.anomaly_score:.4f}{Colours.NORMAL.value}")
            _server_logger.info(f"Anomaly Score: {anomaly_metrics.anomaly_score:.4f}")
            
            # Threat confirmation and model expansion workflow
            # Step 1: Check for confirmed threats (from previous rounds)
            class_for_threat = {}
            if _annotation_enabled:
                confirmed_threat_ids = []
                for cls in annotation_confirm:
                    tid = _threat_mapper.register_new_threat(discovered_round=server_round)
                    class_for_threat[tid] = int(cls)
                    _confirmed_round[int(cls)] = int(server_round)
                    confirmed_threat_ids.append(tid)
                    _server_logger.info(f"Round {server_round}: class {cls} confirmed by annotation as {tid}")
            else:
                confirmed_threat_ids = _threat_workflow.check_confirmations(server_round)
            
            if confirmed_threat_ids:
                simple_colored_print(f"\n{'='*80}", Colours.MAGENTA.value, timestamp=False)
                simple_colored_print(f"  THREATS CONFIRMED at Round {server_round}", Colours.GREEN.value)
                simple_colored_print(f"   Confirmed threats: {confirmed_threat_ids}", Colours.MAGENTA.value)
                simple_colored_print(f"{'='*80}\n", Colours.MAGENTA.value, timestamp=False)
                
                # Log important console messages to server log
                _server_logger.info("="*80)
                _server_logger.info(f"  THREATS CONFIRMED at Round {server_round}")
                _server_logger.info(f"   Confirmed threats: {confirmed_threat_ids}")
                _server_logger.info("="*80)
                _server_logger.info(f"Round {server_round}: Threats confirmed: {confirmed_threat_ids}")
                
                # Step 2: Expand model for each confirmed threat
                for threat_id in confirmed_threat_ids:
                    try:
                        # Get expansion configuration
                        expansion_cfg = main_cfg.get("model_expansion", {})
                        strategy = expansion_cfg.get("strategy", "glorot_uniform")
                        
                        # Get current model architecture
                        current_num_neurons = _server_model.output_shape[-1]
                        new_neuron_index = current_num_neurons  # New neuron will be at this index
                        
                        simple_colored_print(f"\n  Starting model expansion for {threat_id}", Colours.YELLOW.value)
                        _server_logger.info(f"  Starting model expansion for {threat_id}")
                        _server_logger.info(f"Round {server_round}: Expanding model for {threat_id}")
                        _server_logger.info(f"   Current architecture: {current_num_neurons} neurons")
                        _server_logger.info(f"   Strategy: {strategy}")
                        
                        # Perform expansion (no dataset class needed!)
                        expanded_model, expansion_result = _expansion_manager.expand_model_for_new_threat(
                            current_model=_server_model,
                            new_threat_class=new_neuron_index,  # Just use the neuron index
                            num_features=main_cfg.num_features,
                            learning_rate=main_cfg.config_fit.lr,
                            strategy=strategy
                        )
                        
                        if expansion_result.success:
                            # Update global server model with expanded architecture
                            _server_model = expanded_model
                            
                            # Update FedAvg strategy to use expanded weights for next round
                            # so that clients receive the expanded model weights
                            if fedavg_strategy is not None:
                                from flwr.common import ndarrays_to_parameters
                                expanded_weights = _server_model.get_weights()
                                expanded_parameters = ndarrays_to_parameters(expanded_weights)
                                fedavg_strategy.set_parameters(expanded_parameters)
                                _server_logger.info(f"Round {server_round}: FedAvg strategy updated with expanded model weights")
                                simple_colored_print(f"  ✓ FedAvg strategy configured to send expanded weights to clients in next round", Colours.GREEN.value)
                            else:
                                _server_logger.warning(f"Round {server_round}: FedAvg strategy not available - clients may receive wrong weights!")
                            
                            # Discover which dataset class this threat represents
                            # Look at current injection schedule to find newly injected classes
                            newly_discovered_class = class_for_threat.get(threat_id)
                            if newly_discovered_class is not None:
                                _server_logger.info(f"Round {server_round}: {threat_id} named from annotations: class {newly_discovered_class}")
                            elif "adaptive_fedavg" in main_cfg.config_fit and main_cfg.config_fit.adaptive_fedavg:
                                af_cfg = main_cfg.config_fit.adaptive_fedavg
                                
                                # Get all classes that have been injected so far
                                injected_classes_set = set(af_cfg.initial_selected_classes)
                                for i, inj_round in enumerate(af_cfg.injection_rounds):
                                    if server_round >= inj_round:
                                        injected_classes_set = set(af_cfg.injection_specific_classes[i])
                                
                                # Find classes that are injected but not yet in trained_specific_classes
                                known_classes_set = set(_client_knowledge_state.trained_specific_classes)
                                unknown_injected = injected_classes_set - known_classes_set
                                
                                if len(unknown_injected) > 0:
                                    # Take the first unknown class (should be only one per expansion)
                                    newly_discovered_class = sorted(list(unknown_injected))[0]
                                    
                                    _server_logger.info(f"Round {server_round}: Discovered dataset class for {threat_id}: {newly_discovered_class}")
                                    _server_logger.info(f"   Injected classes: {sorted(injected_classes_set)}")
                                    _server_logger.info(f"   Previously known: {sorted(known_classes_set)}")
                                    _server_logger.info(f"   Newly discovered: {newly_discovered_class}")
                            
                            # Add the discovered class through the knowledge state
                            # so that neuron mappings are stable: the new class gets the next neuron and existing ones keep theirs
                            if newly_discovered_class is not None:
                                # Use add_confirmed_threat to properly update knowledge state
                                # This appends WITHOUT sorting and updates only the new class mapping
                                _client_knowledge_state.add_confirmed_threat(newly_discovered_class)
                                
                                # Track for CL notification in next round
                                global _newly_discovered_classes_history
                                if server_round not in _newly_discovered_classes_history:
                                    _newly_discovered_classes_history[server_round] = []
                                _newly_discovered_classes_history[server_round].append(newly_discovered_class)
                                
                                # Add to cumulative discovered classes for SMOTE targeting
                                # These classes will be upsampled in ALL future rounds
                                global _all_discovered_classes
                                _all_discovered_classes.add(newly_discovered_class)
                                _server_logger.info(f"Round {server_round}: Added class {newly_discovered_class} to balancing target list: {list(_all_discovered_classes)}")
                                
                                # Activate class balancing for all future rounds
                                # This enables SMOTE and/or class weighting for discovered threats
                                # Since clients are stateless, balancing applies EVERY round after discovery
                                global _class_balancing_active
                                _class_balancing_active = True
                                _server_logger.info(f"Round {server_round}: Class balancing activated (SMOTE/weighting will persist for all future rounds)")
                                
                                _server_logger.info(f"Round {server_round}: Updated trained_specific_classes: {_client_knowledge_state.trained_specific_classes}")
                            
                            # Update model architecture classes count from expansion result
                            # add_confirmed_threat already updates this; set it from the expansion result as well
                            _client_knowledge_state.model_architecture_classes = expansion_result.new_num_classes
                            
                            _server_logger.info(f"Round {server_round}: Updated class mapping: {_client_knowledge_state.class_mapping}")
                            
                            # Confirm threat in mapper and assign neuron
                            _threat_mapper.confirm_threat(threat_id, server_round, new_neuron_index)
                            
                            # Without annotation, the class named above comes from the injection
                            # schedule, not from the anomaly evidence. No confusion-matrix
                            # attribution runs here or in any later round; threat_discovery.py
                            # holds unused helpers that would perform it.
                            
                            simple_colored_print(f"  Model expansion successful!", Colours.GREEN.value)
                            simple_colored_print(f"   Old architecture: {expansion_result.old_num_classes} neurons", Colours.CYAN.value)
                            simple_colored_print(f"   New architecture: {expansion_result.new_num_classes} neurons", Colours.CYAN.value)
                            simple_colored_print(f"   {threat_id} assigned to neuron {new_neuron_index}", Colours.CYAN.value)
                            if newly_discovered_class is not None:
                                simple_colored_print(f"   Dataset class {newly_discovered_class} → neuron {new_neuron_index}", Colours.GREEN.value)
                                simple_colored_print(f"   Trained classes now: {_client_knowledge_state.trained_specific_classes}", Colours.GREEN.value)
                            simple_colored_print(f"   Client knowledge state updated - clients will expand to {expansion_result.new_num_classes} neurons", Colours.YELLOW.value)
                            
                            _server_logger.info(f"  Model expansion successful!")
                            _server_logger.info(f"   Old architecture: {expansion_result.old_num_classes} neurons")
                            _server_logger.info(f"   New architecture: {expansion_result.new_num_classes} neurons")
                            _server_logger.info(f"   {threat_id} assigned to neuron {new_neuron_index}")
                            if newly_discovered_class is not None:
                                _server_logger.info(f"   Dataset class {newly_discovered_class} → neuron {new_neuron_index}")
                                _server_logger.info(f"   Trained classes now: {_client_knowledge_state.trained_specific_classes}")
                            _server_logger.info(f"   Client knowledge state updated - clients will expand to {expansion_result.new_num_classes} neurons")
                            _server_logger.info(f"Round {server_round}: Model expansion successful")
                            _server_logger.info(f"   Expanded from {expansion_result.old_num_classes} → {expansion_result.new_num_classes} neurons")
                            _server_logger.info(f"   {threat_id} → neuron {new_neuron_index}")
                            _server_logger.info(f"   Client knowledge state updated: model_architecture_classes = {expansion_result.new_num_classes}")
                        else:
                            simple_colored_print(f"❌ Model expansion failed: {expansion_result.error_message}", Colours.RED.value)
                            _server_logger.error(f"Round {server_round}: Model expansion failed: {expansion_result.error_message}")
                            
                    except Exception as e:
                        simple_colored_print(f"❌ Error during model expansion: {str(e)}", Colours.RED.value)
                        _server_logger.error(f"Round {server_round}: Error during model expansion: {str(e)}")
                        import traceback
                        _server_logger.error(traceback.format_exc())
            
            # Step 3: Register new anomalies for confirmation
            if anomaly_metrics.is_anomaly and not _annotation_enabled:
                # No knowledge of dataset classes is assumed. Known: (1) anomaly detected,
                # (2) "other" predictions spiking. Not known: which dataset class it is
                
                # Register only if no pending/confirmed threat already covers the current anomaly
                current_pending = _threat_workflow.get_pending_threats()
                current_confirmed_ids = _threat_workflow.get_confirmed_threats()
                
                # Get actual threat objects to check confirmed_round attribute
                current_confirmed = []
                for threat_id in current_confirmed_ids:
                    if threat_id in _threat_mapper.discovered_threats:
                        current_confirmed.append(_threat_mapper.discovered_threats[threat_id])
                
                # Don't register a new threat if:
                # 1. A pending threat was detected within the last 3 rounds, OR
                # 2. A threat was confirmed THIS round, OR
                # 3. A threat was confirmed recently (expansion grace period)
                has_recent_pending = False
                for pending in current_pending:
                    if server_round - pending.detection_round < 3:
                        has_recent_pending = True
                        break
                
                # Check whether a threat was confirmed this round
                just_confirmed_threat = False
                for confirmed in current_confirmed:
                    # confirmed_round equal to the current round means it was confirmed this round
                    if hasattr(confirmed, 'confirmed_round') and confirmed.confirmed_round == server_round:
                        just_confirmed_threat = True
                        break
                
                # Whether the model expanded in the last round
                # This gives the newly expanded neuron minimal time to initialise
                # The grace period starts AFTER the expansion round, not AT it
                # - Round N (expansion): Can still register (anomaly is from new class injection)
                # - Round N+1: Blocked (newly expanded neuron untrained, might cause false anomaly)
                # - Round N+2+: Allowed (neuron has trained once)
                # 
                # Grace period bypass for paired/concurrent threats
                # - If other_volume remains HIGH (>15%) AND other_confidence HIGH (>75%) in round N+1,
                #   this indicates a REAL unmapped threat (not post-expansion instability)
                # - Bypass grace period and allow registration (faster discovery)
                # - Configurable via grace_period_bypass_volume_threshold and grace_period_bypass_confidence_threshold
                recent_expansion = False
                grace_period_bypassed = False
                for confirmed in current_confirmed:
                    if hasattr(confirmed, 'confirmed_round') and (server_round - confirmed.confirmed_round) > 0 and (server_round - confirmed.confirmed_round) <= 1:
                        # Grace period normally active, check for bypass conditions
                        bypass_volume_threshold = main_cfg.get('grace_period_bypass_volume_threshold', 0.15)
                        bypass_confidence_threshold = main_cfg.get('grace_period_bypass_confidence_threshold', 0.75)
                        
                        current_other_volume = threat_detection_metrics.get('other_volume', 0.0)
                        current_other_confidence = threat_detection_metrics.get('other_confidence', 0.0)
                        
                        if current_other_volume > bypass_volume_threshold and current_other_confidence > bypass_confidence_threshold:
                            grace_period_bypassed = True
                            _server_logger.info(f"Round {server_round}: Grace period BYPASSED - persistent high 'other' signal")
                            _server_logger.info(f"   Recent expansion at round {confirmed.confirmed_round}")
                            _server_logger.info(f"   Other volume: {current_other_volume:.1%} > {bypass_volume_threshold:.1%}")
                            _server_logger.info(f"   Other confidence: {current_other_confidence:.1%} > {bypass_confidence_threshold:.1%}")
                            _server_logger.info(f"   → Likely concurrent threat, allowing registration")
                        else:
                            recent_expansion = True
                            _server_logger.info(f"Round {server_round}: Skipping threat registration - recent expansion at round {confirmed.confirmed_round} (grace period)")
                        break
                
                # Realistic threat registration logic: Register a new threat if:
                # 1. Strong anomaly signal detected, AND
                # 2. No recent pending threats (within 3 rounds), AND
                # 3. No threat was confirmed this round, AND
                # 4. No recent expansion (within 1 round - minimal grace period)
                # 
                # The strong anomaly signal uses the configured threshold
                # - High volume (>5%) catches common/moderate threats with clear 'other' activation
                # - High anomaly score (above threshold) catches all threats including rare ones
                # - Using configured threshold ensures consistency with is_anomaly detection
                # 
                # Dataset knowledge is not checked: a deployment does not know how many
                # threats exist in advance
                anomaly_threshold = main_cfg.anomaly_detection.get('anomaly_threshold', 0.20)
                has_strong_anomaly_signal = (
                    threat_detection_metrics.get('other_volume', 0.0) > 0.05 or
                    anomaly_metrics.anomaly_score > anomaly_threshold  # Use configured threshold
                )
                should_register = (
                    has_strong_anomaly_signal and
                    not has_recent_pending and  # Don't register if recent pending threat exists
                    not just_confirmed_threat and  # Don't register immediately after confirming a threat
                    not recent_expansion  # Don't register during expansion grace period
                )
                
                if should_register:
                    # Register new threat with sequential ID (no dataset class assumption)
                    threat_id = _threat_mapper.register_new_threat(discovered_round=server_round)
                    
                    simple_colored_print(f"\nAnomaly detected - Registering new unknown threat", Colours.RED.value)
                    simple_colored_print(f"   Threat ID: {threat_id}", Colours.RED.value)
                    simple_colored_print(f"   Confirmation target round: {server_round + _threat_workflow.config.confirmation_delay_rounds}", Colours.RED.value)
                    
                    _server_logger.info(f"Anomaly detected - Registering new unknown threat")
                    _server_logger.info(f"   Threat ID: {threat_id}")
                    _server_logger.info(f"   Confirmation target round: {server_round + _threat_workflow.config.confirmation_delay_rounds}")
                    _server_logger.info(f"Round {server_round}: Registering new threat: {threat_id}")
                    _server_logger.info(f"   'Other' volume: {threat_detection_metrics.get('other_volume', 0.0):.1%}")
                    _server_logger.info(f"   'Other' confidence: {threat_detection_metrics.get('other_confidence', 0.0):.3f}")
                    _server_logger.info(f"   Anomaly score: {anomaly_metrics.anomaly_score:.3f}")
                    
                    detection_metrics = {
                        'other_volume': threat_detection_metrics.get('other_volume', 0.0),
                        'other_confidence': threat_detection_metrics.get('other_confidence', 0.0),
                        'anomaly_score': anomaly_metrics.anomaly_score
                    }
                    _server_logger.info(f"   Detection metrics: {detection_metrics}")
                    
                    pending_threat = _threat_workflow.detect_anomaly(
                        current_round=server_round,
                        threat_id=threat_id,
                        detection_metrics=detection_metrics
                    )
                    
                    if pending_threat:
                        simple_colored_print(f"Threat registered for confirmation", Colours.YELLOW.value)
                        _server_logger.info(f"Threat registered for confirmation")
                        _server_logger.info(f"   Status: {pending_threat.status}")
                        _server_logger.info(f"   Target round: {pending_threat.confirmation_target_round}")
                    else:
                        _server_logger.warning(f"   Threat already pending or max pending threats reached")
            
        except Exception as e:
            _server_logger.error(f"Error in ConceptDriftDetector.detect_anomaly: {e}")
            # Create minimal fallback metrics
            anomaly_metrics = AnomalyMetrics(
                round_number=server_round,
                unknown_class_confidence=0.0,
                known_class_confidence=client_task_metrics.get('avg_confidence', 0.0),
                confidence_drop=0.0,
                accuracy_drop=0.0,
                prediction_entropy=0.0,
                anomaly_score=0.0,
                is_anomaly=False
            )
        
        # Store round metrics in history for tracking
        round_metrics = {
            'server_round': server_round,
            'client_task_metrics': client_task_metrics,  # LAYER 1
            'threat_detection_metrics': threat_detection_metrics,  # LAYER 2
            'full_dataset_metrics': full_metrics,  # LAYER 3
            'unknown_metrics': unknown_metrics,  # zeros, not computed
            'full_metrics': full_metrics,
            'anomaly_metrics': anomaly_metrics
        }
        _round_metrics_history.append(round_metrics)
        
        # Save anomaly metrics for analysis
        _save_anomaly_metrics(anomaly_metrics, server_round)
        
        # Return metrics from all evaluation layers
        # PRIMARY: Layer 1 (client task) - this is what Flower convergence is based on
        # DETECTION: Layer 2 (threat detection) - for anomaly detection signals
        # RESEARCH: Layer 3 (full dataset) - for comprehensive analysis
        # Build per-class confidence metrics for alternative anomaly detection
        # These track confidence per predicted class - useful for detecting when
        # novel threats dilute confidence on existing classes
        per_class_metrics = {}
        per_class_conf = threat_detection_metrics.get('per_class_confidence', {})
        per_class_vol = threat_detection_metrics.get('per_class_volume', {})
        per_class_var = threat_detection_metrics.get('per_class_confidence_variance', {})
        for cls_idx in per_class_conf.keys():
            per_class_metrics[f"class_{cls_idx}_confidence"] = float(per_class_conf.get(cls_idx, 0.0))
            per_class_metrics[f"class_{cls_idx}_volume"] = float(per_class_vol.get(cls_idx, 0.0))
            per_class_metrics[f"class_{cls_idx}_conf_variance"] = float(per_class_var.get(cls_idx, 0.0))
        
        return client_task_metrics['loss'], {
            # LAYER 1: Primary client task metrics (for Flower convergence)
            "active_class_accuracy": float(client_task_metrics['accuracy']),
            "avg_prediction_confidence": float(client_task_metrics['avg_confidence']),
            
            # LAYER 2: Threat detection capability metrics (for anomaly detection)
            "threat_detection_accuracy": float(threat_detection_metrics['accuracy']),
            "other_class_confidence": float(threat_detection_metrics.get('other_confidence', 0.0)),
            "other_class_volume": float(threat_detection_metrics.get('other_volume', 0.0)),
            "layer2_prediction_entropy": float(threat_detection_metrics.get('prediction_entropy', 0.0)),
            **{f"rejection_rate_below_{t}": float(v)
               for t, v in threat_detection_metrics.get('rejection_sweep', {}).items()},
            **{f"drift_{k}": float(v) for k, v in threat_detection_metrics.get('drift', {}).items()},
            **{k: (float(v) if not isinstance(v, bool) else bool(v)) for k, v in annotation_metrics.items()},
            
            # LAYER 2b: Per-class confidence metrics (for alternative anomaly detection)
            **per_class_metrics,
            
            # LAYER 3: Global research metrics (for analysis/papers)
            "global_testset_accuracy": float(full_metrics['accuracy']),
            "global_testset_recall": float(full_metrics['recall']),
            "global_testset_precision": float(full_metrics['precision']),
            "global_testset_f1": float(full_metrics['f1']),
            "global_avg_confidence": float(full_metrics['avg_confidence']),
            
            # Enhanced anomaly detection metrics (from ConceptDriftDetector)
            **_anomaly_detector.get_server_metrics(anomaly_metrics)
        }
    
    return evaluate_fn

def _get_current_class_split(server_round: int, main_cfg: DictConfig) -> Tuple[List[int], List[int]]:
    """
    Determine current known and unknown classes based on adaptive settings.
    
    Also updates ServerEvaluationState to track injected classes.
    """
    global _server_evaluation_state
    
    adaptive_settings = None
    current_known_classes = set()
    
    # Get adaptive settings 
    if hasattr(main_cfg, 'config_fit') and main_cfg.config_fit and \
       hasattr(main_cfg.config_fit, 'adaptive_fedavg') and main_cfg.config_fit.adaptive_fedavg:
        adaptive_settings = main_cfg.config_fit.adaptive_fedavg
        
        # Start with initial classes
        if hasattr(adaptive_settings, 'initial_selected_classes'):
            current_known_classes = set(adaptive_settings.initial_selected_classes)
        
        # Update based on injection rounds
        if hasattr(adaptive_settings, 'injection_rounds') and \
           hasattr(adaptive_settings, 'injection_specific_classes'):
            
            for i, injection_round in enumerate(adaptive_settings.injection_rounds):
                if server_round >= injection_round:
                    new_classes = set(adaptive_settings.injection_specific_classes[i])
                    
                    # Track newly injected classes in ServerEvaluationState
                    if _server_evaluation_state is not None:
                        for cls in new_classes:
                            if cls not in _server_evaluation_state.injected_classes:
                                _server_evaluation_state.add_injected_class(cls)
                    
                    # Update known classes with newly injected classes (additive, not replacement)
                    current_known_classes.update(new_classes)
                    _server_logger.info(f"Round {server_round}: Class injection at round {injection_round}, new known classes: {current_known_classes}")
    else:
        # No adaptive mode - all classes are known
        current_known_classes = set(range(main_cfg.num_classes))
    
    known_classes = sorted(list(current_known_classes))
    all_classes = set(range(main_cfg.num_classes))
    unknown_classes = sorted(list(all_classes - current_known_classes))
    
    # Log threat detection capability status
    if _server_evaluation_state is not None:
        capability = _server_evaluation_state.evaluate_threat_detection_capability(_client_knowledge_state)
        _server_logger.info(f"Round {server_round}: Threat Detection Capability")
        _server_logger.info(f"  - Injected classes: {_server_evaluation_state.injected_classes}")
        _server_logger.info(f"  - Confirmed threats: {_server_evaluation_state.confirmed_threats}")
        _server_logger.info(f"  - Injected but unconfirmed: {capability['injected_but_unconfirmed']}")
        _server_logger.info(f"  - Not yet injected: {capability['not_yet_injected']}")
    
    _server_logger.info(f'Round {server_round}: Known classes: {known_classes}, Unknown classes: {unknown_classes}')
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f'{now} {Colours.CYAN.value}Round {server_round}: Known: {known_classes}, Unknown: {unknown_classes}{Colours.NORMAL.value}')
    
    return known_classes, unknown_classes


def _evaluate_client_task(model, dataset, trained_specific_classes: List[int], server_round: int, main_cfg: DictConfig) -> Dict[str, float]:
    """
    LAYER 1: Evaluate client performance on its intended task
    
    This evaluates ONLY on the classes the client has been explicitly trained on.
    This is the PRIMARY metric for Flower - "Is the client learning its assigned task?"
    
    Args:
        trained_specific_classes: Classes client has trained on (e.g., [0] initially)
    
    Returns:
        Primary task performance metrics for Flower
    """
    if not trained_specific_classes:
        return {"loss": 0.0, "accuracy": 0.0, "avg_confidence": 0.0}
    
    _server_logger.info(f"Round {server_round}: LAYER 1 - Client Task Evaluation on trained classes: {trained_specific_classes}")
    
    # Filter dataset to trained classes only
    filtered_images = []
    filtered_labels = []
    
    for images_batch, labels_batch in dataset:
        labels_batch_int = tf.cast(labels_batch, tf.int64)
        trained_classes_tensor = tf.constant(trained_specific_classes, dtype=tf.int64)
        
        comparison_matrix = tf.equal(
            tf.expand_dims(labels_batch_int, axis=1),
            tf.expand_dims(trained_classes_tensor, axis=0)
        )
        in_trained_mask = tf.reduce_any(comparison_matrix, axis=1)
        
        images_in_batch = tf.boolean_mask(images_batch, in_trained_mask)
        labels_in_batch = tf.boolean_mask(labels_batch_int, in_trained_mask)
        
        if tf.size(images_in_batch) > 0:
            filtered_images.append(images_in_batch)
            filtered_labels.append(labels_in_batch)
    
    if not filtered_images:
        _server_logger.warning(f"Round {server_round}: LAYER 1 - No samples found for trained classes")
        return {"loss": 0.0, "accuracy": 0.0, "avg_confidence": 0.0}
    
    all_images = tf.concat(filtered_images, axis=0)
    all_labels = tf.concat(filtered_labels, axis=0)
    
    # Remap labels to model architecture
    labels_numpy = all_labels.numpy()
    if hasattr(_client_knowledge_state, 'class_mapping'):
        class_mapping = _client_knowledge_state.class_mapping
    else:
        num_model_classes = model.output_shape[-1]
        class_mapping = {cls: i for i, cls in enumerate(trained_specific_classes)}
    
    labels_remapped = np.array([class_mapping.get(int(label), 0) for label in labels_numpy], dtype=np.int32)
    
    eval_dataset = tf.data.Dataset.from_tensor_slices((all_images, labels_remapped))
    eval_batch_size = main_cfg.test_loader_batch_size
    eval_dataset = eval_dataset.batch(eval_batch_size).prefetch(tf.data.AUTOTUNE)
    
    loss, accuracy = model.evaluate(eval_dataset, verbose=1)
    predictions = model.predict(eval_dataset, verbose=0)
    avg_confidence = np.mean(np.max(predictions, axis=1))
    
    # Compute confusion matrix for trained classes
    y_pred_classes = route_predictions(predictions, 0, _rejection_enabled, _rejection_threshold)
    if _rejection_enabled:
        # Under rejection the decision rule is not argmax, so score the rule the
        # system actually applies. A known sample rejected to "other" is an error here.
        keras_accuracy = accuracy
        accuracy = float(np.mean(y_pred_classes == labels_remapped))
        _server_logger.info(f"Round {server_round}: LAYER 1 - argmax accuracy {keras_accuracy:.4f}, "
                            f"accuracy under rejection at {_rejection_threshold}: {accuracy:.4f}")
    y_true_remapped = labels_remapped
    # every neuron, present in this evaluation or not, so that row i is neuron i. Without
    # `labels` sklearn drops the rows and columns of absent neurons and the printed "Class i"
    # names a position rather than a neuron.
    cm_labels = list(range(int(model.output_shape[-1])))
    cm_layer1 = confusion_matrix(y_true_remapped, y_pred_classes, labels=cm_labels)
    
    _server_logger.info(f"Round {server_round}: LAYER 1 - Loss: {loss:.4f}, Accuracy: {accuracy:.4f}, Confidence: {avg_confidence:.4f}")
    _server_logger.info(f"Round {server_round}: LAYER 1 - Confusion Matrix (trained classes, neurons {cm_labels}):\n{cm_layer1}")
    
    # Console and log output with clear layer identification
    print_and_log("┌─ LAYER 1: CLIENT TASK ─────────────────────────────────────┐", _server_logger, Colours.GREEN.value)
    print_and_log(f"│ Evaluating: trained_classes={trained_specific_classes}", _server_logger, Colours.GREEN.value)
    print_and_log(f"│ Loss: {loss:.4f} │ Accuracy: {accuracy:.4f} │ Confidence: {avg_confidence:.4f}", _server_logger, Colours.GREEN.value)
    print_and_log("│ Confusion Matrix (rows=true, cols=predicted):", _server_logger, Colours.GREEN.value)
    
    # Print compact confusion matrix with row-wise percentages
    for i, row in enumerate(cm_layer1):
        row_sum = np.sum(row)
        if row_sum > 0:
            row_pcts = [(val, 100.0 * val / row_sum) for val in row]
            row_str = "  ".join([f"{val:5d}({pct:5.1f}%)" for val, pct in row_pcts])
            print_and_log(f"│   Class {i}: {row_str}", _server_logger, Colours.GREEN.value)
        else:
            print_and_log(f"│   Class {i}: (no samples)", _server_logger, Colours.GREEN.value)
    
    print_and_log("└─────────────────────────────────────────────────────────────┘", _server_logger, Colours.GREEN.value)
    
    del eval_dataset, all_images, all_labels, predictions
    
    return {
        "loss": loss,
        "accuracy": accuracy,
        "avg_confidence": avg_confidence
    }


def _evaluate_threat_detection(model, dataset, injected_classes: List[int], server_round: int, main_cfg: DictConfig) -> Dict[str, float]:
    """
    LAYER 2: Evaluate threat detection capability
    
    This evaluates on ALL injected classes (data that has been introduced to the system),
    with label remapping applied. This is CRITICAL for anomaly detection because:
    - It shows the true "other" volume when new threats are injected
    - It provides signals for concept drift detection
    - It enables the system to detect when to expand the model
    
    Args:
        injected_classes: All classes injected into system (e.g., [0,4] after round 3)
    
    Returns:
        Threat detection metrics including "other" volume and confidence
    """
    global _anomaly_detector
    global _client_knowledge_state
    global _server_logger
    
    if not injected_classes:
        return {"loss": 0.0, "accuracy": 0.0, "avg_confidence": 0.0, "other_confidence": 0.0, "other_volume": 0.0}
    
    _server_logger.info(f"Round {server_round}: LAYER 2 - Threat Detection Evaluation on injected classes: {injected_classes}")
    
    # Without an Other output there is no neuron that means "unknown", so this layer's
    # volume and confidence figures have no referent. They are reported as absent rather
    # than measured against whichever confirmed class happens to hold neuron 0.
    _has_other = _client_knowledge_state.has_other_class if _client_knowledge_state else True
    if not _has_other:
        _server_logger.info(
            f"Round {server_round}: LAYER 2 - no Other output; reporting other_volume and "
            f"other_confidence as absent")
        return {"loss": 0.0, "accuracy": 0.0, "avg_confidence": 0.0,
                "other_confidence": 0.0, "other_volume": 0.0, "other_absent": True}
    other_class_idx = _client_knowledge_state.get_other_class_index() if _client_knowledge_state else 0
    
    # Filter dataset to injected classes
    filtered_images = []
    filtered_labels = []
    
    for images_batch, labels_batch in dataset:
        labels_batch_int = tf.cast(labels_batch, tf.int64)
        injected_classes_tensor = tf.constant(injected_classes, dtype=tf.int64)
        
        comparison_matrix = tf.equal(
            tf.expand_dims(labels_batch_int, axis=1),
            tf.expand_dims(injected_classes_tensor, axis=0)
        )
        in_injected_mask = tf.reduce_any(comparison_matrix, axis=1)
        
        images_in_batch = tf.boolean_mask(images_batch, in_injected_mask)
        labels_in_batch = tf.boolean_mask(labels_batch_int, in_injected_mask)
        
        if tf.size(images_in_batch) > 0:
            filtered_images.append(images_in_batch)
            filtered_labels.append(labels_in_batch)
    
    if not filtered_images:
        _server_logger.warning(f"Round {server_round}: LAYER 2 - No samples found for injected classes")
        return {"loss": 0.0, "accuracy": 0.0, "avg_confidence": 0.0, "other_confidence": 0.0, "other_volume": 0.0}
    
    all_images = tf.concat(filtered_images, axis=0)
    all_labels = tf.concat(filtered_labels, axis=0)
    
    # Remap labels using the knowledge state's mapping
    labels_numpy = all_labels.numpy()
    if hasattr(_client_knowledge_state, 'class_mapping'):
        class_mapping = _client_knowledge_state.class_mapping
    else:
        num_model_classes = model.output_shape[-1]
        class_mapping = {}
        for i, cls in enumerate(injected_classes):
            class_mapping[cls] = min(i, num_model_classes - 1)
    
    # Unmapped labels go to the Other neuron, which is the only destination that does not
    # assert a class the model has not learned. This line is reachable only where an Other
    # output exists; the no-Other path returns above.
    labels_remapped = np.array([class_mapping.get(int(label), other_class_idx) for label in labels_numpy], dtype=np.int32)
    
    eval_dataset = tf.data.Dataset.from_tensor_slices((all_images, labels_remapped))
    eval_batch_size = main_cfg.test_loader_batch_size
    eval_dataset = eval_dataset.batch(eval_batch_size).prefetch(tf.data.AUTOTUNE)
    
    loss, accuracy = model.evaluate(eval_dataset, verbose=1)
    predictions = model.predict(eval_dataset, verbose=0)
    max_probs = np.max(predictions, axis=1)
    avg_confidence = np.mean(max_probs)
    
    # Track the Other class metrics for anomaly detection
    predicted_classes = route_predictions(predictions, other_class_idx, _rejection_enabled, _rejection_threshold)
    other_mask = predicted_classes == other_class_idx
    other_volume = np.mean(other_mask)  # Percentage predicted as "other"
    if _rejection_enabled:
        accuracy = float(np.mean(predicted_classes == labels_remapped))
    
    # Calculate "other" confidence: When model predicts "other", how confident is it?
    # High confidence + high volume = genuine unknown threat (should trigger detection)
    # Low confidence = model is confused/uncertain (noise, don't trigger)
    if np.any(other_mask):
        if _rejection_enabled:
            # The neuron is untrained, so its own softmax mass is meaningless. Read
            # instead the probability mass the model withheld from its top known class.
            other_confidences = 1.0 - max_probs[other_mask]
        else:
            other_confidences = predictions[other_mask, other_class_idx]
        other_confidence = np.mean(other_confidences)
    else:
        other_confidence = 0.0

    # Label-free entropy over the traffic present this round (the injection window),
    # passed to the detector in place of its own sample of the whole test set, which
    # includes classes that have not yet arrived.
    layer2_entropy = prediction_entropy(predictions)

    # Rejection-rate sweep: what fraction of this round's traffic each threshold
    # would route to "other". Per-true-class rows read labels and are research logging.
    sweep_all = rejection_sweep(predictions)
    sweep_by_class = rejection_sweep_by_class(predictions, labels_remapped)
    _server_logger.info(f"Round {server_round}: LAYER 2 - Entropy over injected traffic: {layer2_entropy:.4f}")
    _server_logger.info(f"Round {server_round}: LAYER 2 - Rejection sweep (all traffic): "
                        + ", ".join(f"tau<{t}: {v:.3%}" for t, v in sweep_all.items()))
    for cls, row in sweep_by_class.items():
        name = "other(unmapped)" if cls == other_class_idx else f"neuron{cls}"
        _server_logger.info(f"Round {server_round}: LAYER 2 - Rejection sweep [{name}]: "
                            + ", ".join(f"{v:.3%}" for v in row.values()))

    # Distribution-shift diagnostic on features and penultimate activations. Logged only.
    drift = {}
    if _shift_monitor is not None:
        try:
            idx = _shift_monitor.subsample(int(all_images.shape[0]))
            X_sub = all_images.numpy()[idx]
            feat = _shift_monitor.observe("features", X_sub, server_round)
            acts = penultimate_activations(model, X_sub)
            act = _shift_monitor.observe("activations", acts, server_round) if acts is not None else None
            if feat:
                drift["feature_mean_shift"], drift["feature_max_shift"] = feat["mean_shift"], feat["max_shift"]
                drift["feature_n_over_3"] = feat["n_over_3"]
            if act:
                drift["activation_mean_shift"], drift["activation_max_shift"] = act["mean_shift"], act["max_shift"]
                drift["activation_n_over_3"] = act["n_over_3"]
            if drift:
                _server_logger.info(f"Round {server_round}: LAYER 2 - Distribution shift vs baseline: "
                                    + ", ".join(f"{k}={v:.4f}" for k, v in drift.items()))
            else:
                _server_logger.info(f"Round {server_round}: LAYER 2 - Distribution shift: accumulating baseline")
        except Exception as e:
            _server_logger.warning(f"Round {server_round}: LAYER 2 - Distribution shift diagnostic failed: {e}")
    
    # Per-class confidence tracking for alternative anomaly detection
    # Track confidence and volume for EACH predicted class
    # Novel threats classified as known classes will dilute confidence
    num_model_classes = model.output_shape[-1]
    per_class_confidence = {}
    per_class_volume = {}
    per_class_confidence_variance = {}
    
    for cls_idx in range(num_model_classes):
        cls_mask = predicted_classes == cls_idx
        cls_volume = np.mean(cls_mask)
        per_class_volume[cls_idx] = cls_volume
        
        if np.any(cls_mask):
            cls_confidences = predictions[cls_mask, cls_idx]
            per_class_confidence[cls_idx] = np.mean(cls_confidences)
            per_class_confidence_variance[cls_idx] = np.var(cls_confidences)
        else:
            per_class_confidence[cls_idx] = 0.0
            per_class_confidence_variance[cls_idx] = 0.0
    
    # Log per-class metrics for monitoring
    _server_logger.info(f"Round {server_round}: LAYER 2 - Per-Class Confidence Analysis:")
    for cls_idx in range(num_model_classes):
        cls_name = "Other" if cls_idx == other_class_idx else f"Class{cls_idx}"
        vol = per_class_volume[cls_idx]
        conf = per_class_confidence[cls_idx]
        var = per_class_confidence_variance[cls_idx]
        _server_logger.info(f"  - {cls_name}: Volume={vol:.3%}, Confidence={conf:.3f}, Variance={var:.4f}")
    
    # Compute confusion matrix for threat detection (injected classes)
    cm_layer2 = confusion_matrix(labels_remapped, predicted_classes,
                                 labels=list(range(num_model_classes)))
    
    _server_logger.info(f"Round {server_round}: LAYER 2 - Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
    _server_logger.info(f"Round {server_round}: LAYER 2 - 'Other' volume: {other_volume:.4f} ({other_volume*100:.1f}%), confidence: {other_confidence:.4f}")
    _server_logger.info(f"Round {server_round}: LAYER 2 - Confusion Matrix (injected classes, neurons {list(range(num_model_classes))}):\n{cm_layer2}")
    
    # Console and log output with clear layer identification and alert coloring
    baseline_rounds = _anomaly_detector.baseline_rounds if _anomaly_detector else 2
    
    if server_round < baseline_rounds:
        # Baseline period - use neutral colours, no alerts
        color = Colours.CYAN.value
        alert = " (baseline)"
    elif other_volume > 0.5:  # More than 50% to "other" is anomalous
        color = Colours.RED.value
        alert = " ⚠️ ANOMALY SIGNAL"
    elif other_volume > 0.3:  # 30-50% is warning
        color = Colours.YELLOW.value
        alert = " ⚡ WARNING"
    else:
        color = Colours.CYAN.value
        alert = ""
    
    print_and_log("┌─ LAYER 2: THREAT DETECTION ────────────────────────────────┐", _server_logger, color)
    print_and_log(f"│ Evaluating: injected_classes={injected_classes}", _server_logger, color)
    print_and_log(f"│ Loss: {loss:.4f} │ Accuracy: {accuracy:.4f}", _server_logger, color)
    print_and_log(f"│ 'Other' Volume: {other_volume*100:.1f}% │ 'Other' Confidence: {other_confidence:.3f}{alert}", _server_logger, color)
    print_and_log("│ Confusion Matrix (rows=true injected, cols=predicted):", _server_logger, color)
    
    # Print Layer 2 confusion matrix with emphasis on "other" column
    num_model_classes = model.output_shape[-1]
    for i, row in enumerate(cm_layer2):
        row_sum = np.sum(row)
        if row_sum > 0:
            # Build display showing each model class and highlight "other" column
            parts = []
            for j, val in enumerate(row):
                pct = 100.0 * val / row_sum
                if j == other_class_idx:
                    # Highlight the "other" column
                    parts.append(f"→other:{val:5d}({pct:5.1f}%)")
                else:
                    parts.append(f"cls{j}:{val:5d}({pct:4.1f}%)")
            row_str = " ".join(parts)
            print_and_log(f"│   MappedClass {i}: {row_str}", _server_logger, color)
        else:
            print_and_log(f"│   MappedClass {i}: (no samples)", _server_logger, color)
    
    print_and_log("└─────────────────────────────────────────────────────────────┘", _server_logger, color)
    
    del eval_dataset, all_images, all_labels, predictions
    
    return {
        "loss": loss,
        "accuracy": accuracy,
        "avg_confidence": avg_confidence,
        "other_confidence": other_confidence,
        "other_volume": other_volume,
        "prediction_entropy": layer2_entropy,
        "rejection_sweep": sweep_all,
        "drift": drift,
        # Per-class metrics for alternative anomaly detection
        "per_class_confidence": per_class_confidence,
        "per_class_volume": per_class_volume,
        "per_class_confidence_variance": per_class_confidence_variance
    }


def _evaluate_known_classes(model, dataset, known_classes: List[int], server_round: int, main_cfg: DictConfig) -> Dict[str, float]:
    """
    Evaluate known classes through Layer 1 (_evaluate_client_task). Not called by the
    server, which uses _evaluate_client_task() and _evaluate_threat_detection().
    """
    if not known_classes:
        return {"loss": 0.0, "accuracy": 0.0, "avg_confidence": 0.0, "other_confidence": 0.0, "other_volume": 0.0}
    
    # Route to the Layer 1 evaluation
    return _evaluate_client_task(model, dataset, known_classes, server_round)
    # Layer 1 (client task) result with "other" metrics added for anomaly detection
    result = _evaluate_client_task(model, dataset, known_classes, server_round, main_cfg)
    # Add empty "other" metrics
    result["other_confidence"] = 0.0
    result["other_volume"] = 0.0
    return result




def _evaluate_full_dataset(model, dataset, server_round: int, main_cfg: DictConfig) -> Dict[str, float]:
    """
    LAYER 3: Evaluate model on full dataset for research analysis
    
    This provides comprehensive performance metrics across ALL classes in the dataset.
    Used for research analysis and paper/report generation.
    These metrics are logged separately and NOT returned as primary Flower metrics.
    """
    evaluation_time_start = time.time()

    # Get predictions on full dataset
    y_pred_probs = model.predict(dataset, verbose=0)
    _l3_other_idx = (_client_knowledge_state.get_other_class_index()
                     if _client_knowledge_state is not None and _client_knowledge_state.has_other_class else 0)
    y_pred_classes = route_predictions(y_pred_probs, _l3_other_idx, _rejection_enabled, _rejection_threshold)
    y_true_dataset = np.concatenate([y.numpy() for _, y in dataset], axis=0)

    # Remap ground-truth labels from DATASET-CLASS space into MODEL-NEURON
    # space before scoring. y_pred_classes are neuron indices; comparing them against
    # raw dataset labels scores nearly every correct prediction as an error whenever
    # the two spaces differ (i.e. always in Adaptive_FedAvg, where neuron 0 is "other").
    # Classes with no dedicated neuron map to the "other" neuron, so a prediction of
    # "other" for an unlearned class is scored as a correct rejection.
    # Layers 1 and 2 apply the same remap.
    if _client_knowledge_state is not None and hasattr(_client_knowledge_state, 'class_mapping'):
        class_mapping = _client_knowledge_state.class_mapping
        other_idx = _client_knowledge_state.get_other_class_index() if _client_knowledge_state.has_other_class else 0
    else:
        # No knowledge state (e.g. plain FedAvg): dataset class index == neuron index
        class_mapping = {c: c for c in range(main_cfg.num_classes)}
        other_idx = 0

    # Without an Other output there is no neuron meaning "unknown", so a row whose class
    # is unconfirmed has no correct answer. Mapping it to neuron 0 would score it correct
    # whenever the model predicted the class that holds that neuron. A sentinel no
    # prediction can equal counts those rows as errors, so traffic the classifier cannot
    # yet represent stays in the score.
    if _client_knowledge_state is not None and not getattr(_client_knowledge_state, 'has_other_class', True):
        unmapped_target = -1
        unmapped_n = sum(1 for label in y_true_dataset if int(label) not in class_mapping)
        if unmapped_n:
            _server_logger.info(
                f"Round {server_round}: LAYER 3 - {unmapped_n} rows of unconfirmed classes scored "
                f"as errors; this head has no output that could be correct for them")
    else:
        unmapped_target = other_idx
    y_true = np.array([class_mapping.get(int(label), unmapped_target) for label in y_true_dataset], dtype=np.int64)

    # Calculate metrics (both arrays now in model-neuron space)
    accuracy = accuracy_score(y_true, y_pred_classes)
    recall = recall_score(y_true, y_pred_classes, average='weighted', zero_division=0)
    precision = precision_score(y_true, y_pred_classes, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred_classes, average='weighted', zero_division=0)

    # Calculate confidence
    max_probs = np.max(y_pred_probs, axis=1)
    avg_confidence = np.mean(max_probs)

    evaluation_duration = time.time() - evaluation_time_start
    _server_logger.info(f"Round {server_round}: LAYER 3 - Full dataset evaluation took {evaluation_duration:.2f} seconds")

    # Confusion matrix is kept in DATASET-CLASS rows x NEURON columns so that per-class
    # routing of unlearned traffic stays visible (and log parsers read this layout).
    cm = confusion_matrix(y_true_dataset, y_pred_classes,
                          labels=list(range(max(main_cfg.num_classes, int(y_pred_probs.shape[1])))))

    # Log class-to-neuron mapping for interpretation (console + log)
    print_and_log(f"Round {server_round}: LAYER 3 - Dataset Class → Model Neuron Mapping:", _server_logger, Colours.CYAN.value)
    mapping_summary = []
    trained_classes = _client_knowledge_state.trained_specific_classes if _client_knowledge_state else []
    class_mapping = _client_knowledge_state.class_mapping if _client_knowledge_state else {}
    has_other_class = _client_knowledge_state.has_other_class if _client_knowledge_state else True
    
    for dataset_class in range(main_cfg.num_classes):
        neuron = class_mapping.get(dataset_class, -1)
        is_trained = dataset_class in trained_classes
        if has_other_class:
            status = "✓ TRAINED" if is_trained else "✗ UNMAPPED (→other)"
        else:
            status = "✓ MAPPED" if is_trained else "✗ NOT IN MODEL"
        mapping_summary.append(f"  Dataset Class {dataset_class} → Neuron {neuron} ({status})")
        print_and_log(f"  Dataset Class {dataset_class} → Neuron {neuron} ({status})", _server_logger, Colours.CYAN.value)
    
    # Display architecture based on mode
    if has_other_class:
        print_and_log(f"Round {server_round}: Model Architecture: {len(trained_classes)} trained neurons + 1 'other' neuron = {len(trained_classes)+1} total", _server_logger, Colours.CYAN.value)
        print_and_log(f"Round {server_round}: IMPORTANT: Unmapped classes will be forced to predict as trained classes (argmax)", _server_logger, Colours.YELLOW.value)
        
        # The bias this line reports is the one on the 'other' neuron, set at model
        # construction (model.py) from model.other_neuron_bias. It is not
        # model_expansion.bias_init_value: that key is unused, since expansion
        # initialises a new class neuron at bias 0.0 (model_expansion.py).
        bias_value = main_cfg.get('model', {}).get('other_neuron_bias', -10.0)
        print_and_log(f"Round {server_round}:            'Other' neuron (bias={bias_value}) rarely activates due to large negative bias", _server_logger, Colours.YELLOW.value)
    else:
        # Keyed on the head: an adaptive head without an 'other' neuron also takes this
        # branch, and grows while every neuron stays a real class.
        print_and_log(f"Round {server_round}: Model Architecture: {len(trained_classes)} confirmed-class neurons", _server_logger, Colours.CYAN.value)
    
    
    # Compute normalised confusion matrix (row-wise percentages)
    cm_normalized = np.zeros_like(cm, dtype=float)
    for i, row in enumerate(cm):
        row_sum = np.sum(row)
        if row_sum > 0:
            cm_normalized[i] = 100.0 * row / row_sum
        
    # Console and log output with clear layer identification
    print_and_log("┌─ LAYER 3: RESEARCH ANALYSIS ───────────────────────────────┐", _server_logger, Colours.MAGENTA.value)
    if has_other_class:
        print_and_log(f"│ Model: {len(trained_classes)} trained + 1 'other' = {len(trained_classes)+1} neurons", _server_logger, Colours.MAGENTA.value)
    else:
        print_and_log(f"│ Model: {len(trained_classes)} neurons (FedAvg - all classes trained)", _server_logger, Colours.MAGENTA.value)
    print_and_log(f"│ Trained classes: {trained_classes}", _server_logger, Colours.MAGENTA.value)
    if has_other_class:
        print_and_log(f"│ Note: Unmapped classes forced to predict from trained neurons", _server_logger, Colours.MAGENTA.value)
    print_and_log("│ Evaluating: all_classes (full dataset)", _server_logger, Colours.MAGENTA.value)
    print_and_log(f"│ Accuracy: {accuracy:.4f} │ Recall: {recall:.4f} │ Precision: {precision:.4f}", _server_logger, Colours.MAGENTA.value)
    print_and_log(f"│ F1: {f1:.4f} │ Confidence: {avg_confidence:.4f}", _server_logger, Colours.MAGENTA.value)
    print_and_log("│ Confusion Matrix (counts):", _server_logger, Colours.MAGENTA.value)
    
    # Print confusion matrix with indentation
    # Prevent numpy truncation for large matrices (34+ classes)
    old_printoptions = np.get_printoptions()
    np.set_printoptions(threshold=np.inf, linewidth=200)
    cm_str = str(cm)
    np.set_printoptions(**old_printoptions)  # Restore previous settings
    for cm_line in cm_str.split('\n'):
        if cm_line.strip():
            print_and_log(f"│   {cm_line}", _server_logger, Colours.MAGENTA.value)
    
    # Print normalised version for easier interpretation
    print_and_log("│ Normalized Confusion Matrix (row %):", _server_logger, Colours.MAGENTA.value)
    
    unmapped_classes = [cls for cls in range(main_cfg.num_classes) if cls not in trained_classes]
    
    for i, row in enumerate(cm_normalized):
        # Only show non-zero predictions
        nonzero_cols = np.where(row > 0.5)[0]  # Show columns with >0.5%
        if len(nonzero_cols) > 0:
            parts = [f"→{j}:{row[j]:5.1f}%" for j in nonzero_cols]
            row_str = " ".join(parts)
            is_unmapped = i in unmapped_classes
            marker = " ⚠ UNMAPPED" if is_unmapped else ""
            print_and_log(f"│   Class {i}: {row_str}{marker}", _server_logger, Colours.MAGENTA.value)
    
    # Add interpretation help
    if unmapped_classes:
        # Unmapped traffic is only scored correct when routed to the "other" neuron;
        # report that rejection rate explicitly, since a strongly negative other-neuron
        # bias can suppress it to zero and silently absorb novel traffic into known classes.
        unmapped_mask = np.isin(y_true_dataset, unmapped_classes)
        unmapped_total = int(np.sum(unmapped_mask))
        if unmapped_total > 0:
            rejected = int(np.sum(y_pred_classes[unmapped_mask] == other_idx))
            print_and_log("│", _server_logger, Colours.MAGENTA.value)
            print_and_log(f"│ ⚠ Unmapped classes {unmapped_classes}: No dedicated neuron", _server_logger, Colours.MAGENTA.value)
            print_and_log(f"│   Unmapped traffic: {unmapped_total} samples ({100.0*unmapped_total/len(y_true_dataset):.2f}% of test set)", _server_logger, Colours.MAGENTA.value)
            print_and_log(f"│   Correctly rejected to 'other' (neuron {other_idx}): {rejected} ({100.0*rejected/unmapped_total:.2f}%)", _server_logger, Colours.MAGENTA.value)
            print_and_log(f"│   Absorbed into known classes (scored wrong): {unmapped_total-rejected} ({100.0*(unmapped_total-rejected)/unmapped_total:.2f}%)", _server_logger, Colours.MAGENTA.value)

    print_and_log("└─────────────────────────────────────────────────────────────┘", _server_logger, Colours.MAGENTA.value)

    # Clean up
    del y_pred_probs, y_pred_classes, y_true, y_true_dataset, max_probs, cm

    _server_logger.info(f"Round {server_round}: Full Dataset - Acc: {accuracy:.4f}, Recall: {recall:.4f}, Precision: {precision:.4f}, F1: {f1:.4f}, Conf: {avg_confidence:.4f}")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{now} {Colours.CYAN.value}Full Dataset - Acc: {accuracy:.4f}, Recall: {recall:.4f}, Precision: {precision:.4f}, F1: {f1:.4f}, Conf: {avg_confidence:.4f}{Colours.NORMAL.value}")
    
    return {
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "avg_confidence": avg_confidence
    }


def _save_anomaly_metrics(anomaly_metrics: AnomalyMetrics, server_round: int):
    """
    Save anomaly metrics for post-analysis
    """
    try:
        metrics_file = os.path.join(_output_dir, f"anomaly_metrics_round_{server_round}.pkl")
        with open(metrics_file, 'wb') as f:
            pickle.dump(anomaly_metrics, f)
        _server_logger.info(f"Saved anomaly metrics for round {server_round}")
    except Exception as e:
        _server_logger.error(f"Failed to save anomaly metrics: {e}")


def average_metrics(metrics):
    """Aggregate metrics from multiple clients by calculating mean averages."""
    accuracies_tf = np.mean([metric["accuracy"] for _, metric in metrics])
    accuracies = np.mean([metric["acc"] for _, metric in metrics])
    recalls = np.mean([metric["recall"] for _, metric in metrics])
    precisions = np.mean([metric["precision"] for _, metric in metrics])
    f1s = np.mean([metric["f1"] for _, metric in metrics])

    return {
        "accuracy": accuracies_tf,
        "acc": accuracies,
        "recall": recalls,
        "precision": precisions,
        "f1": f1s,
    }
