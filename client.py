import json
import logging
import numpy as np
import tensorflow as tf
import signal
import os
import time
import threading
import sys  # for stdout flushing
from datetime import datetime

from flwr.common import Scalar, NDArrays, Context
from flwr.client import NumPyClient
from includes.colours import Colours
from model import load_model
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from typing import Dict, List, Optional, Tuple
from memory_utils import efficient_dataset_count, memory_efficient_cleanup, log_memory_usage
from system_monitor import SystemMonitor
from logs_utils import ray_aware_print, log_and_print, CLIENT_COLORS, SUCCESS_COLORS, ERROR_COLORS, WARNING_COLORS
from knowledge import ClientKnowledgeState
from model_expansion import ModelExpansionManager
from continual_learning import ContinualLearningManager, ContinualLearningConfig
from smote_utils import SMOTEConfig, ClassWeightingConfig, apply_smote_to_numpy, log_smote_decision, compute_class_weights
from seeding import seed_everything

def eval_learning(y_pred, client_val_dataset):
    # Extract the true labels from the dataset more efficiently
    y_true_list = []
    for _, y in client_val_dataset:
        y_true_list.append(y.numpy())
    
    y_true = np.concatenate(y_true_list, axis=0)
    
    # Clean up intermediate list
    del y_true_list

    acc = accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    # Clean up y_true
    del y_true

    return acc, rec, prec, f1

def scalar_report(report: Optional[Dict]) -> Dict[str, Scalar]:
    """
    An annotation round's report as Flower scalars. Counts go through `int` and figures
    through `float`, and a string stays a string: the report names the detector that
    scored the window and the one persisted at round end by identity as well as by
    number, and `float` on a version identifier raises. Flower's Scalar covers `str`, and
    `improved_server.aggregate_fit_metrics` sums the numeric fields only.
    """
    out: Dict[str, Scalar] = {}
    for k, v in (report or {}).items():
        if isinstance(v, str):
            out[str(k)] = v
        elif isinstance(v, (int, np.integer)):      # bool included
            out[str(k)] = int(v)
        else:
            out[str(k)] = float(v)
    return out


class FlowerClient(NumPyClient):

    def __init__(self,
                 cid,
                 client_train_dataset, 
                 train_size,
                 client_val_dataset, 
                 val_size,
                 num_features,
                 num_classes, 
                 learning_rate,
                 dataset_num_classes,
                 cl_config: Optional[ContinualLearningConfig] = None,
                 smote_config: Optional[SMOTEConfig] = None,
                 class_weighting_config: Optional[ClassWeightingConfig] = None,
                 enable_resource_logging=True,
                 monitor_interval=15.0,
                 other_neuron_bias: float = -10.0,
                 has_other_class: bool = True,
                 X_train=None,
                 y_train=None,
                 random_seed: int = 42) -> None:

        super().__init__()

        # Raw partition arrays, needed by the annotation path (label availability is
        # decided per sample there, which a pre-built tf.data pipeline cannot express).
        self.X_all = np.asarray(X_train, dtype=np.float32) if X_train is not None else None   # partitions arrive as DataFrames
        self.y_all = np.asarray(y_train).astype(np.int64).reshape(-1) if y_train is not None else None
        self.random_seed = random_seed
        self._annotation_metrics = {}

        self.train_tf_dataset = client_train_dataset
        self.train_size = train_size
        self.val_tf_dataset = client_val_dataset
        self.val_size = val_size
        self.cid = cid
        self.dataset_num_classes = dataset_num_classes
        self.other_neuron_bias = other_neuron_bias  # Store for model expansion
        self.has_other_class = has_other_class  # Store for model expansion/knowledge state
        self.smote_config = smote_config if smote_config else SMOTEConfig()
        self.class_weighting_config = class_weighting_config if class_weighting_config else ClassWeightingConfig()
        # The SMOTE post-discovery trigger is controlled by the server-provided flag; a new
        # client instance is created each round, so no client-side state is kept

        self.model = load_model(num_features, num_classes, learning_rate, other_neuron_bias, has_other_class)
        
        # Initialise client knowledge state
        # Tracks which threats client has been trained on (updated from server)
        self.knowledge_state = None
        
        # Initialise model expansion manager for dynamic architecture changes
        self.client_logger = logging.getLogger(f'client-{self.cid}')
        self.expansion_manager = ModelExpansionManager(logger=self.client_logger)
        
        # Initialise Continual Learning Manager
        self.cl_manager = ContinualLearningManager(cl_config) if cl_config else None
        if self.cl_manager:
            self.client_logger.info(f"Client {self.cid} initialized with Continual Learning strategy: {cl_config.strategy}")
        
        # Initialise system monitor
        self.system_monitor = SystemMonitor(self.client_logger, monitor_interval=monitor_interval, enable_resource_logging=enable_resource_logging)
        self._setup_signal_handlers()
        
        # Log initial system resources (environment info is logged once in main)
        self.system_monitor.log_system_resources(f"Client {self.cid} initialized: ")
    
    def _setup_signal_handlers(self):
        """Setup signal handlers to catch SIGTERM and other signals."""
        def signal_handler(signum, frame):
            self.client_logger.critical(f"CLIENT {self.cid} RECEIVED SIGNAL {signum} ({signal.Signals(signum).name})")
            self.client_logger.critical(f"CLIENT {self.cid} Process PID: {os.getpid()}, Frame: {frame}")
            
            # Log system resources when signal received
            self.system_monitor.log_system_resources(f"Client {self.cid} SIGNAL {signum}: ")
            
            # Check memory pressure
            pressure = self.system_monitor.check_memory_pressure()
            if pressure.get('critical') or pressure.get('warnings'):
                self.client_logger.critical(f"CLIENT {self.cid} Memory pressure at signal: {pressure}")
            
            # Stop monitoring
            self.system_monitor.stop_monitoring()
            
            # Don't re-raise signals in Ray context - just log and cleanup
            self.client_logger.info(f"CLIENT {self.cid} signal {signum} handled, exiting gracefully")
            # Let Ray handle the shutdown
        
        # Handle common termination signals
        for sig in [signal.SIGTERM, signal.SIGINT, signal.SIGKILL if hasattr(signal, 'SIGKILL') else None]:
            if sig:
                try:
                    signal.signal(sig, signal_handler)
                    self.client_logger.info(f"Client {self.cid} registered handler for signal {sig}")
                except (OSError, ValueError) as e:
                    self.client_logger.warning(f"Client {self.cid} could not register handler for signal {sig}: {e}")
    
    def _start_monitoring(self):
        """Start system monitoring."""
        try:
            self.system_monitor.start_monitoring()
        except Exception as e:
            self.client_logger.warning(f"Client {self.cid} failed to start monitoring: {e}")

    def _reference_pool_dataset(self, config, server_round):
        """
        The aligned supervised reference. With `reference.enabled` a FedAvg client trains
        on a declared pool of its rows, every one labelled from round 1, built from the
        same roles the lifecycle client builds. The pools are declared in
        lifecycle.reference_training_pool: the reference excludes the calibration,
        validation and held-out rows, as the method's training does, and the diagnostic
        pools keep some or all of them. Without `reference.enabled`, the client trains on
        its whole partition. A fixed pool is built at the first fit and logged once. The
        chronological pool `stream_released` is rebuilt every round from the same roles:
        the fitting rows plus the windows presented `release_lag` or more rounds ago, and
        the round logs the windows newly released with their clocks.
        """
        ref = json.loads(str(config.get('reference_cfg', '{}')) or '{}')
        if not ref.get('enabled', False):
            return self.train_tf_dataset.unbatch()
        pool_name = str(ref.get('training_pool', 'partition_minus_evaluation'))
        chronological = pool_name == 'stream_released'
        if getattr(self, '_reference_roles', None) is None:
            from annotation import client_roles
            from lifecycle import StreamSettings
            stream = StreamSettings.from_config(ref.get('stream', {}) or {})
            initial = [int(c) for c in ref.get('initial_classes', [])]
            arrivals_c, mixture_c, initial_c = stream.for_client(int(self.cid), initial)
            roles = client_roles(self.y_all, int(self.cid), int(self.random_seed), initial_c, arrivals_c,
                                 mixture_c, stream.monitoring_rounds, stream.window_size,
                                 float(ref.get('stream_fraction', 0.3)),
                                 **stream.role_options(ref.get('arriving_stream_fraction')))
            roles['n'] = int(len(self.y_all))
            self._reference_roles = roles
            self._reference_t0 = int(stream.initial_training_rounds)
            self._reference_released = []
        if chronological or getattr(self, '_reference_pool', None) is None:
            from lifecycle import reference_training_pool, released_windows
            roles = self._reference_roles
            lag = int(ref.get('release_lag', 1))
            pool, excluded = reference_training_pool(roles, pool_name, server_round=int(server_round),
                                                     initial_training_rounds=self._reference_t0, release_lag=lag)
            self._reference_pool = pool
            self._reference_excluded = excluded
            self.train_size = int(len(pool))
            u, c = np.unique(self.y_all[pool], return_counts=True)
            counts = {int(k): int(v) for k, v in zip(u, c)}
            log_and_print(f"reference training pool '{pool_name}': {len(pool)} of {len(self.y_all)} rows, "
                          f"by class {counts}; excluded by role {excluded}",
                          self.client_logger, self.cid, server_round, CLIENT_COLORS)
            if chronological:
                released = released_windows(roles['windows'], int(server_round), self._reference_t0, lag)
                new = [m for m in released if m not in self._reference_released]
                self._reference_released = released
                presented = [m for m in sorted(roles['windows']) if m + self._reference_t0 <= int(server_round)]
                enc = np.concatenate([np.asarray(roles['windows'][m], dtype=np.int64) for m in presented]) if presented else np.empty(0, np.int64)
                ue, ce = np.unique(self.y_all[enc], return_counts=True)
                encountered = {int(k): int(v) for k, v in zip(ue, ce)}
                for m in new:
                    w = np.asarray(roles['windows'][m], dtype=np.int64)
                    uw, cw = np.unique(self.y_all[w], return_counts=True)
                    log_and_print(f"stream control: window {m} released; presented round {m + self._reference_t0}, "
                                  f"first fit round {server_round}, first aggregate round {server_round}; "
                                  f"{len(w)} rows by class {dict((int(k), int(v)) for k, v in zip(uw, cw))}",
                                  self.client_logger, self.cid, server_round, CLIENT_COLORS)
                log_and_print(f"stream control: released windows {released[:1]}..{released[-1:]} ({len(released)} of "
                              f"{len(presented)} presented, lag {lag}); encountered by class {encountered}; "
                              f"trainable by class {counts}",
                              self.client_logger, self.cid, server_round, CLIENT_COLORS)
        pool = self._reference_pool
        return tf.data.Dataset.from_tensor_slices((self.X_all[pool], self.y_all[pool].astype(np.int64)))

    def _process_training_data_realistically(self, dataset, server_round: int) -> tf.data.Dataset:
        """
        PERFORMANCE Optimised: Process training data using TensorFlow operations.
        
        This function remaps dataset labels to model labels based on current knowledge state.
        Uses TensorFlow lookup tables for GPU/CPU efficiency, avoiding Python loops.
        
        Args:
            dataset: TensorFlow dataset to process
            server_round: Current server round (for logging)
            
        Returns:
            Processed TensorFlow dataset with remapped labels
        """
        if self.knowledge_state is None:
            self.client_logger.warning(f"Round {server_round}: No knowledge state, skipping label remapping")
            return dataset
        
        # Create TensorFlow lookup table from class mapping
        mapping_keys = tf.constant(
            list(self.knowledge_state.class_mapping.keys()), 
            dtype=tf.int64
        )
        mapping_values = tf.constant(
            list(self.knowledge_state.class_mapping.values()), 
            dtype=tf.int64
        )
        
        # Create static lookup table for efficient remapping
        # ARCHITECTURE (N0 = Other): default_value=0 maps unknown classes to Other (neuron 0)
        lookup_table = tf.lookup.StaticHashTable(
            tf.lookup.KeyValueTensorInitializer(mapping_keys, mapping_values),
            default_value=0  # Unknown classes → Other (neuron 0) in N0=Other architecture
        )
        
        def remap_labels(x, y):
            """Efficiently remap dataset labels to model labels"""
            # Cast original label to int64, lookup, then cast result back to int32 for model
            original_label = tf.cast(y, dtype=tf.int64)
            remapped_label = lookup_table.lookup(original_label)
            return x, tf.cast(remapped_label, dtype=tf.int32)
        
        # Log class mapping for debugging (only log to file, not print to avoid clutter)
        self.client_logger.info(f"Round {server_round}: Applying class remapping:")
        self.client_logger.info(f"  - Known threats: {self.knowledge_state.trained_specific_classes}")
        self.client_logger.info(f"  - Model classes: {self.knowledge_state.model_architecture_classes}")
        self.client_logger.info(f"  - Class mapping: {self.knowledge_state.class_mapping}")
        
        # Apply remapping using tf.data.Dataset.map() for performance
        processed_dataset = dataset.map(
            remap_labels, 
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        return processed_dataset

    def _apply_smote_to_dataset(self, dataset: tf.data.Dataset, confirmed_classes: List[int], 
                                 server_round: int, 
                                 smote_target_classes: Optional[List[int]] = None,
                                 class_balancing_active: bool = False) -> Tuple[tf.data.Dataset, int]:
        """
        Apply SMOTE to balance classes in the dataset.
        
        SMOTE is only applied POST-DISCOVERY (when mode='post_discovery'):
        - When class_balancing_active is True (set by server after first class discovery)
        - Clients are stateless, so balancing is applied EVERY round after first discovery
        - Cannot help with detection of unknown threats
        
        For mode='preprocess', SMOTE is applied to the entire dataset before
        training begins (in dataset.py), so it is skipped here.
        
        Args:
            dataset: Unbatched TensorFlow dataset to balance
            confirmed_classes: List of confirmed (trained) class IDs (MODEL NEURONS, not dataset classes!)
            server_round: Current round number for logging
            smote_target_classes: Cumulative list of discovered classes from server (dataset classes)
                                     Used for targeted SMOTE - only these classes are upsampled
            class_balancing_active: Server flag indicating SMOTE should be applied (persistent after first discovery)
            
        Returns:
            Tuple of (balanced_dataset, num_samples)
            num_samples is -1 if SMOTE was skipped (but enabled), positive if applied, 
            or the original count if SMOTE is disabled/preprocessed
        """
        # Skip if SMOTE disabled OR if preprocessing mode (already balanced at dataset level)
        if not self.smote_config.enabled or self.smote_config.mode == 'preprocess':
            # SMOTE disabled or already preprocessed - return -2 to indicate "disabled" (not applicable)
            # This is different from -1 (skipped in post_discovery) and >0 (actually applied)
            return dataset, -2
        
        # Use server-provided class_balancing_active flag for post_discovery mode
        # The server sets this to True after first class discovery and keeps it True
        # Clients balance every round after discovery, because clients are stateless
        current_confirmed = set(confirmed_classes) if confirmed_classes else set()
        
        # For post_discovery mode, apply SMOTE when server indicates balancing is active
        # This happens after any class has been discovered and confirmed
        if not class_balancing_active:
            # Server hasn't activated balancing yet - skip SMOTE in post_discovery mode
            # Return -1 to indicate SMOTE was skipped (not applied)
            log_smote_decision(server_round, self.cid, list(current_confirmed), 
                              smote_target_classes if smote_target_classes else [], False, 
                              "SMOTE balance not yet active - no classes discovered yet",
                              client_logger=self.client_logger)
            return dataset, -1  # -1 indicates SMOTE skipped
        
        if len(current_confirmed) < 2:
            # Need at least 2 classes for SMOTE - skip
            log_smote_decision(server_round, self.cid, list(current_confirmed), 
                              smote_target_classes if smote_target_classes else [], False, 
                              "Need at least 2 confirmed classes",
                              client_logger=self.client_logger)
            return dataset, -1  # -1 indicates SMOTE skipped
        
        # SMOTE is applicable - extract numpy arrays
        try:
            log_and_print(f'Applying SMOTE to balance {len(current_confirmed)} confirmed classes...', 
                         self.client_logger, self.cid, server_round, WARNING_COLORS)
            
            # Materialise the dataset as numpy arrays immediately
            # TensorFlow lazy datasets (with filter/map operations) can become stale in Ray
            # so the dataset is converted to concrete numpy arrays before any further processing
            
            # First, try to use TensorFlow's batch-based extraction (more efficient)
            try:
                # Batch the entire dataset into one batch, then extract
                # This is more reliable than iterating sample-by-sample
                full_batch = list(dataset.batch(100000).take(1))[0]
                X = full_batch[0].numpy()
                y = full_batch[1].numpy()
                self.client_logger.debug(f"SMOTE: Extracted {len(y)} samples via batch method")
            except Exception as batch_error:
                log_and_print(f"SMOTE batch extraction failed: {batch_error}, trying iteration", self.client_logger, self.cid, server_round, WARNING_COLORS)
                # Fallback: iterate sample-by-sample (slower but more compatible)
                X_list = []
                y_list = []
                try:
                    for features, labels in dataset:
                        X_list.append(features.numpy())
                        y_list.append(labels.numpy())
                    X = np.array(X_list)
                    y = np.array(y_list)
                    del X_list, y_list  # Free memory
                except Exception as iter_error:
                    # TF dataset iteration failed - this can happen in Ray environments
                    log_and_print(f"Failed to iterate dataset for SMOTE: {iter_error}", self.client_logger, self.cid, server_round, ERROR_COLORS)
                    log_smote_decision(server_round, self.cid, list(current_confirmed),
                                      smote_target_classes if smote_target_classes else [], False, 
                                      f"Dataset extraction failed: {iter_error}",
                                      client_logger=self.client_logger)
                    return dataset, self.train_size
            
            # Check that data was extracted
            if len(X) == 0:
                log_smote_decision(server_round, self.cid, list(current_confirmed),
                                  smote_target_classes if smote_target_classes else [], False, "Empty dataset",
                                  client_logger=self.client_logger)
                return dataset, 0
            
            original_count = len(y)
            
            # Apply SMOTE - TARGETED to discovered classes with median cap
            # smote_target_classes are dataset class IDs from server (cumulative discovered classes)
            # Convert to neuron indices for SMOTE targeting
            if smote_target_classes and self.knowledge_state:
                target_neurons = [
                    self.knowledge_state.get_model_class(dc) 
                    for dc in smote_target_classes
                ]
                self.client_logger.info(f"Round {server_round}: SMOTE targeting discovered classes (dataset IDs): {smote_target_classes} -> neurons: {target_neurons}")
            else:
                target_neurons = None  # No discovered classes to target
            
            X_resampled, y_resampled = apply_smote_to_numpy(
                X, y, self.smote_config, 
                confirmed_classes=list(current_confirmed),
                target_classes=target_neurons,
                client_logger=self.client_logger
            )
            
            new_count = len(y_resampled)
            samples_added = new_count - original_count
            
            if samples_added > 0:
                log_and_print(f'SMOTE added {samples_added} synthetic samples ({original_count} → {new_count})', 
                             self.client_logger, self.cid, server_round, SUCCESS_COLORS)
                log_smote_decision(server_round, self.cid, list(current_confirmed),
                                  smote_target_classes if smote_target_classes else [], True, 
                                  f"Added {samples_added} samples",
                                  client_logger=self.client_logger)
            else:
                log_smote_decision(server_round, self.cid, list(current_confirmed),
                                  smote_target_classes if smote_target_classes else [], False, 
                                  "No samples added (already balanced or insufficient data)",
                                  client_logger=self.client_logger)
            
            # Convert back to TF dataset
            balanced_dataset = tf.data.Dataset.from_tensor_slices(
                (X_resampled.astype(np.float32), y_resampled.astype(np.int64))
            )
            
            # Clean up (only delete what exists)
            del X, y
            
            return balanced_dataset, new_count
            
        except Exception as e:
            self.client_logger.error(f"SMOTE application failed: {e}")
            log_smote_decision(server_round, self.cid, list(current_confirmed),
                              smote_target_classes if smote_target_classes else [], False, f"Error: {e}",
                              client_logger=self.client_logger)
            try:
                count = efficient_dataset_count(dataset)
            except:
                count = self.train_size
            return dataset, count


    def _annotation_round(self, config: Dict[str, Scalar], server_round: int, active_classes, *, roles_override=None):
        """
        One round of the discovery lifecycle at this client. The logic is in lifecycle.py so that it can be exercised without Flower or
        Ray; what stays here is loading and saving the ledger, the backlog, the detector
        version and the client state, the metrics dictionary the server reads, and the log.

        Roles come from annotation.client_roles, shared with the scaler fit. Server
        rounds up to `initial_training_rounds` train the classifier on the fitting rows
        only; the monitoring clock then starts. Each
        monitoring round scores one disjoint window against the frozen detector version,
        adds flagged events to the backlog, and, when annotation is open, reveals a budget
        of labels: the uniform audit draw first, from the whole window, then the regional
        calibration draw, then candidates from the backlog, then learning examples. A
        candidate version is checked on the fixed schedule against the three gates; gate 2
        evidence is reported separately for audit and learning validation labels. Regions
        without an MMD null are monitored by a binomial fallback on the flagged rate and
        counted against coverage. Backlog entries that a newly accepted version does not
        flag move to a resolved store, not to deletion. The only reads of a stream label are the ledger's
        `add` calls and the recognition scores on held-out data, which train nothing.
        """
        import json
        from annotation import (AnnotationLedger, Backlog, ReferenceRevision, SnapshotStore,
                                append_scores, client_roles, load_moments,
                                load_shared_reference, save_moments)
        from lifecycle import (A2_MIN_KNOWN_VAL, A2_NONREGRESSION, A2_READY_SHARE, A2_REBUILD_EVERY_CHECKS,
                               A2_REFRESH_GAIN, A2_REFRESH_SHARE, FAIL, PASS, RegionWatch, REPLACED,
                               affected_regions, close_episode, gate_reference, known_class_routing,
                               routing_shares)
        import copy as _copy
        from lifecycle import (backlog_digest, client_artefacts_digest, drop_retired_watches,
                               generator_digest, ledger_digest, offers_digest, reference_digest,
                               revisions_digest, roles_digest, round_config_digest, settings_digest,
                               state_digest, weights_digest)
        from lifecycle import (LifecycleSettings, StreamSettings, assign_uses, blocked_regions, build_version,
                               carry_revisions, class_statuses, draw_yield,
                               eligible_calibration_counts, eligible_new_classes,
                               evaluate_candidate, initial_reference, initial_revisions,
                               adopt, blocks_recovery, close_episode,
                               confirm, execute_draws, load_class_records, load_episodes,
                               load_watches, monitor_window, plan_draws, recent_validation,
                               recognition_recall, retire_episodes, save_class_records,
                               finish_transient, gate_reference, reconcile_rebuild, restore_records,
                               save_episodes, save_watches,
                               shadow_scores, sync_records, update_episodes,
                               rebuild_after_rollback, rollback_target, validate,
                               refresh_provisional_baselines, region_statuses, revised_classes,
                               ATTRIBUTION_CODES, attribute_regions,
                               close_attributions, close_stale_attributions,
                               discovery_findings, moment_report, open_attribution,
                               resolve_attribution, revisions_for, shared_candidates,
                               sample_plan, training_indices, post_discovery_draw, DrawPlan, DrawResult,
                               acquisition_regions, a2_regressions, validation_sources,
                               known_class_routing_by_source, gate2_source_record,
                               GateOutcome, RegionWatch, MISMATCH,
                               NOT_EVALUABLE, PASS, FAIL, PENDING, UNRESOLVED,
                               heldout_flagged, named_region, observed_routing, region_supported,
                               round_score_distributions, support_state, takeover_comparison)

        from acquisition_sessions import (BALANCED, EligiblePool, SessionSettings,
                                          attribute_confirmation, balanced_allocation,
                                          eligible_windows, load_sessions, reserve_draw,
                                          reserve_generator, round_allocation, save_sessions,
                                          session_targets, split_targeted,
                                          stranded_this_round, update_sessions)

        import regional_evidence as rev
        acfg = json.loads(str(config.get('annotation_cfg', '{}')))
        stream_cfg = json.loads(str(config.get('annotation_stream', '{}')))
        initial_classes = [int(c) for c in json.loads(config['initial_classes'])]
        learning_classes = [int(c) for c in json.loads(str(config.get('annotation_learning_classes', '[]')))]
        annotation_open = str(config.get('annotation_open', 'False')) == 'True'
        state_dir = str(config.get('annotation_state_dir', 'annotation_state'))

        st = LifecycleSettings.from_config(acfg)
        # Observational feedback, the calibration producer's setting: the window is scored, the region statistics, the
        # episode bookkeeping and the version-in-service reporting all run, and nothing acts
        # on them. No incoming alert is read (below), the alarm rule is inert
        # (AlarmRule.from_config) and no label is revealed (the `acquiring` gate).
        feedback = str(acfg.get('feedback', 'intervening'))
        if feedback not in ('observational', 'intervening'):
            raise ValueError(f"annotation.feedback must be 'observational' or 'intervening', not {feedback!r}")
        observational = feedback == 'observational'
        # The acquisition session contract. It and the permanent broad drain are
        # alternatives, so the two cannot both be configured: a run carrying both would
        # spend the drain's budget and report the session's.
        sessions_st = SessionSettings.from_config(acfg)
        if sessions_st.enabled and st.post_discovery_budget_per_client:
            raise ValueError(
                'annotation.sessions and annotation.post_discovery_budget_per_client are '
                'alternatives: the session contract replaces the '
                'permanent broad drain of the capacity configuration, and a run carrying '
                'both would acquire under one policy and report under the other.')
        # The control is alarm-independent in activation, investigation allocation and
        # alarm-opened episodes. It is not monitor-free: exception episodes,
        # version updates and gate outcomes read the flagged share in both arms.
        scheduled_arm = bool(sessions_st.enabled and sessions_st.trigger == 'schedule')
        stream = StreamSettings.from_config(stream_cfg)
        m_round = stream.monitoring_round(server_round)      # monitoring round; < 1 during initial training

        X = self.X_all
        y = self.y_all
        n = len(y)
        feats = np.asarray(X).reshape(n, -1)
        known = [int(c) for c in self.knowledge_state.trained_specific_classes]
        neuron_of = {int(c): int(self.knowledge_state.get_model_class(c)) for c in known}
        class_of_neuron = {v: k for k, v in neuron_of.items()}
        current_weights = self.model.get_weights()
        rng_round = np.random.default_rng(int(self.random_seed) * 1000 + int(self.cid) + 7919 * int(server_round))
        # The validation reserve's own stream, seeded independently of the acquisition
        # stream. `acquisition_sessions.reserve_generator` owns the seeding.
        rng_reserve = reserve_generator(self.random_seed, self.cid, server_round)
        # What this round takes in, for the round's fingerprint: the server's configuration
        # for the round, the received weights, the confirmed set and its neuron map, and this
        # client's files as they stand before anything is read or written. Recorded only.
        incoming = {'config': round_config_digest(config), 'weights': weights_digest(current_weights),
                    'known': sorted(known),
                    'class_of_neuron': {str(int(k)): int(v) for k, v in sorted(class_of_neuron.items())},
                    'artefacts': client_artefacts_digest(state_dir, self.cid)}

        # A gate's result is reported on each source beside the joint decision, and a source
        # that contributed no rows has no result. These say so in the two places a figure
        # goes: a JSON record carries None, a Flower metric carries -1 because it has no None.
        def _finite(value):
            return float(value) if np.isfinite(value) else None

        def _metric(value):
            return float(value) if np.isfinite(value) else -1.0

        # ---- roles, fixed per client before any use, shared with the scaler fit.
        # The stream is per client: a class can arrive at some sites and not others, and a
        # class can be absent from a site's initial data
        arrivals_c, mixture_c, initial_classes = stream.for_client(int(self.cid), initial_classes)
        roles = roles_override if roles_override is not None else client_roles(
            y, int(self.cid), int(self.random_seed), initial_classes, arrivals_c,
            mixture_c, stream.monitoring_rounds, stream.window_size, st.stream_fraction,
            **stream.role_options(st.arriving_stream_fraction))
        hist_idx, fit_idx, cal_idx, val_idx = roles['hist_idx'], roles['fit_idx'], roles['cal_idx'], roles['val_idx']
        incoming['roles'] = roles_digest(fit_idx, cal_idx, val_idx)     # the historical rows as the round took them
        heldout = roles['heldout']
        window_idx = roles['windows'].get(m_round, np.empty(0, dtype=np.int64)) if m_round >= 1 else np.empty(0, dtype=np.int64)
        if m_round == 1 and roles['shortfall']:
            log_and_print(f"stream shortfall over the run {roles['shortfall']}: reduce window_size before this run counts",
                          self.client_logger, self.cid, server_round, ERROR_COLORS)

        os.makedirs(state_dir, exist_ok=True)
        ledger = AnnotationLedger(os.path.join(state_dir, f'client_{self.cid}_ledger.json'))
        backlog = Backlog(os.path.join(state_dir, f'client_{self.cid}_backlog.json'))
        resolved_path = os.path.join(state_dir, f'client_{self.cid}_resolved.json')
        spath = os.path.join(state_dir, f'client_{self.cid}_state.json')
        cstate = json.load(open(spath)) if os.path.isfile(spath) else {'next_check': {}, 'rejected_revisions': []}
        incoming['state'] = state_digest(cstate)        # the state as loaded, before anything moves it
        # accepted versions are immutable snapshots; the state file names the one in service
        store = SnapshotStore(state_dir, self.cid)
        version = store.active(cstate)
        entry_version = int(version.number) if version is not None else None
        # The standing requests for validation evidence: one per class whose refresh was
        # refused only for want of it, naming the classes it waited on, and valid for the
        # version in service when it was written. A request ends when its own class's
        # check re-evaluates it, when the refresh it belongs to is accepted, when its class
        # leaves service, or when the version in service changes, which invalidates the
        # routing it was read against. A check of another class between those events
        # leaves it standing. Validated here, before the draws read it, so that no
        # validation label is spent on a request the refresh section would discard.
        val_requests: Dict[int, List[int]] = {}
        if version is not None and cstate.get('routing_val_requests_version') == entry_version:
            in_service = {int(c) for c in version.known}
            val_requests = {int(k): sorted(set(int(c) for c in v))
                            for k, v in (cstate.get('routing_val_requests') or {}).items()
                            if int(k) in in_service}
        refresh_version = entry_version            # the version the refresh section read
        shadow = store.load(cstate.get('shadow_version'))     # the version adoption replaced
        records = confirm(load_class_records(cstate), known, server_round)
        watches, episodes = load_watches(cstate), load_episodes(cstate)
        rejected = list(cstate.get('rejected_revisions', []))
        repeat_regions = set(int(r) for r in cstate.get('repeat_calibration', []))

        region_win = None            # this window's routing under the version, kept for the regional draws
        report_this_round = None     # this window's region statistics, read by the allocator
        transient_ready = []         # episodes whose opener ended, closed after this round's gate check
        alarming_now = []            # regions that alarmed under the rule, for the log after the draws
        # "the region alarms" at this client (lifecycle.AlarmRule): an eligible region whose
        # own z is above the calibrated local threshold, or one the server's combined rule
        # alarmed on in the previous round. The pooled threshold `alarm_k` is the server's to
        # apply to the pooled z, and is not compared with a single client's z
        from lifecycle import AlarmRule, region_key
        # the broadcast is used only when it is last round's: a failed aggregation leaves no
        # stale list in force
        alarm_source_round = int(config.get('annotation_alarm_regions_round', -1))
        # an alert that reached an observational client by any path is not read
        pooled_last = (json.loads(str(config.get('annotation_alarm_regions', '[]')) or '[]')
                       if alarm_source_round == int(server_round) - 1 and not observational else [])
        alarm_rule = AlarmRule.from_config(acfg, pooled_last)
        if m_round >= 1:
            self.client_logger.info(f"Round {server_round} (m={m_round}): alarm rule at this client: {alarm_rule.describe()}")
        metrics = {'cid': int(self.cid), 'win_n_total': int(len(window_idx)), 'win_flag_total': 0, 'annot_total': 0,
                   'annot_unused': 0, 'backlog': 0, 'version': -1, 'monitoring_round': int(m_round),
                   'win_cov_rate': 1.0, 'win_cov_mmd': 1.0, 'win_cov_prov': 0.0}

        def make_version(number, ref, weights, neuron_class, revisions, note, gamma=None, inherits=None):
            # a region whose watch holds a block under a revision the new version keeps takes
            # no acquired support in it; a block under a revision it retires is not read
            v = build_version(number, ref, weights, neuron_class, feats, y, fit_idx, cal_idx,
                              st, stream.window_size, rng_round, server_round, ledger, revisions,
                              gamma=gamma, inherits=inherits,
                              blocked=blocked_regions(watches, [r.revision_id for r in revisions.values()]))
            vid = store.save(v)               # immutable; never rewritten once accepted
            store.save_baselines(v)
            store.set_active(cstate, v)
            null = v.null
            if v.regional_tests:
                from annotation import rate_supported
                unsup = [r for r, sta in null.items() if not rate_supported(sta)]
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): detector version {number} {note} as {vid}: classes {ref.classes}, "
                    f"threshold {ref.threshold:.1f} (half A), bandwidth {float(v.gamma):.6g}, revisions {v.revision_ids}; "
                    f"regional tests {v.evidence}; regions without rate support {unsup}; calibration of half B per region " +
                    "; ".join(f"{r}: {sta['F']}/{sta['N']} flagged, {sta['M']} reference rows" for r, sta in sorted(null.items())))
                return v
            unmon = [r for r, sta in null.items() if sta['n'] < 2 and not sta.get('provisional')]
            prov = {r: (sta['cal_n'], sta['cal_flags']) for r, sta in null.items() if sta.get('provisional')}
            self.client_logger.info(
                f"Round {server_round} (m={m_round}): detector version {number} {note} as {vid}: classes {ref.classes}, threshold {ref.threshold:.1f}, "
                f"revisions {v.revision_ids}; regions unmonitored {unmon}; provisional baselines (audit labels routed there, flagged) {prov}; null per region " +
                "; ".join(f"{r}: rate {sta['mu_rate']:.4f}+-{sta['sd_rate']:.4f} mmd {sta['mu_mmd']:.5f}+-{sta['sd_mmd']:.5f} ({sta['n']} windows)"
                          for r, sta in null.items()))
            return v

        def probe_record(kind, previous, to, probe, detail, inherits, decision):
            """
            One record for every build the round considered, ordinary or refresh, accepted
            or refused: the probe's size, each region's counts, the inheritance the probe
            produced and the decision behind it. `to` is the version
            installed, or None where nothing was, and a refused candidate's `inherits` is
            the map that would have followed, never installed. The probe is finite and
            recorded as such, not a proof that a region's membership is unchanged.
            """
            cstate.setdefault('routing_probe', []).append(
                {'round': int(server_round), 'kind': kind, 'from': int(previous.number),
                 'to': None if to is None else int(to), 'probe_rows': int(len(probe)),
                 'detail': {str(r): d for r, d in detail.items()},
                 'inherits': {str(r): v for r, v in (inherits or {}).items()},
                 'decision': decision or {}})
            metrics['probe_affected'] = int(sum(1 for d in detail.values() if d['affected']))
            metrics['probe_moved'] = int(sum(d['moved_out'] + d['moved_in'] for d in detail.values()))

        def candidate_decision(cand, classes, source):
            """The gate reading behind an ordinary build, for its probe record."""
            return {'source': source, 'accepted': bool(cand.accepted),
                    'classes': [int(c) for c in classes],
                    'gate1': cand.outcome1.outcome, 'gate3': cand.outcome3.outcome,
                    'gate2': {str(int(c)): cand.outcome2[c].outcome for c in classes},
                    'gate2_by_source': gate2_source_record(cand, classes)}

        gated = []     # every candidate this round put through the gates, for the fingerprint

        def live_state_digest():
            """
            The state as the round would save it at this moment: the live records,
            watches, episodes, sessions, rejections and repeat regions written into a copy
            of the state dict, which the round itself writes only at its end.
            """
            snapshot = _copy.deepcopy(cstate)
            save_class_records(snapshot, records)
            save_watches(snapshot, watches)
            save_episodes(snapshot, episodes)
            save_sessions(snapshot, sessions)
            snapshot['rejected_revisions'] = sorted(set(rejected))
            snapshot['repeat_calibration'] = sorted(repeat_regions)
            snapshot['routing_val_requests'] = {str(c): sorted(int(x) for x in need)
                                                for c, need in sorted(val_requests.items())}
            return state_digest(snapshot)

        def gated_decision(cand, classes, source, offers=None, revisions=None):
            """
            The same reading for the round's fingerprint, with the candidate's parameters
            and the evidence it was read against as digests, so a matched comparison can
            tell the same candidate decided differently from a different candidate, and
            with what held each class back. `offers` are the shared references a shared
            candidate was built from, as they are live.
            """
            why = {int(c): cand.blocked_by(c) for c in classes}
            # refused on gate 3 alone: gate 1 and every gate 2 passed, gate 3 failed, and the
            # candidate was not accepted. Read off the outcomes rather than off the per-class
            # reasons, since a rebuild with no checkable class has no per-class reason
            gate3_alone = bool(not cand.accepted and cand.outcome1.outcome == PASS
                               and all(cand.outcome2[c].outcome == PASS for c in classes)
                               and cand.outcome3.outcome == FAIL)
            return {**candidate_decision(cand, classes, source),
                    'candidate': reference_digest(cand.candidate),
                    'evidence': ledger_digest(ledger),
                    # this client's files and state as they stand at the decision, so a
                    # comparison can tell a change the decision caused from one before it
                    'artefacts': client_artefacts_digest(state_dir, self.cid),
                    'state': live_state_digest(),
                    # the detector in service as the gates read it, by content: gate 3
                    # reads its reference, and the snapshot on disk is not what is live
                    # if anything moved it inside the round
                    'incumbent': version.version_id,
                    # the settings the gates read and the weights the candidate would be
                    # installed with, as they are live at the decision rather than as the
                    # round received them
                    'settings': settings_digest(st),
                    'weights': weights_digest(current_weights),
                    # the confirmed set and the neuron map as they are live at the decision
                    'known': sorted(int(c) for c in known),
                    'class_of_neuron': {str(int(k)): int(v) for k, v in sorted(class_of_neuron.items())},
                    # the historical rows in their roles, as they are live at the decision
                    'roles': roles_digest(fit_idx, cal_idx, val_idx),
                    # the round's generators as they stand: the build that follows an
                    # acceptance draws its bandwidth from the first. Reading a state draws
                    # nothing
                    'rng': generator_digest(rng_round, rng_reserve),
                    # the shared references read, with their publication rounds, which name
                    # the revision an adoption installs; a digest of none for the rest
                    'offers': offers_digest(offers),
                    # the revisions an acceptance would install, where they are known
                    # before it (a rebuild's), and otherwise those in service
                    'revisions': revisions_digest(version.revisions if revisions is None else revisions),
                    # the unresolved backlog as it is live, which an adoption resolves
                    'backlog': backlog_digest(backlog),
                    'blocked_by': {str(c): w for c, w in why.items()},
                    'blocked_by_gate3': gate3_alone}

        def routing_probe_rows():
            return np.unique(np.concatenate([np.asarray(cal_idx), np.asarray(fit_idx),
                                             ledger.indices()]).astype(np.int64))

        def inherits_from(previous, kind='build', to=None, decision=None):
            """
            A2: which regions of the version being replaced keep their
            regional calibration labels. Every version build is a trigger, ordinary
            adoption and rebuild included: a label uniform within a region whose
            membership the new weights leave unchanged on the site's own probe is still
            uniform within it. Baselines are never carried; they are re-counted from the
            surviving labels under the new reference and threshold.

            A refused candidate passes `to` None: its probe and decision are recorded and
            the map is returned to no one, because no version was built.
            """
            if previous is None:
                return None
            probe = routing_probe_rows()
            detail = affected_regions(previous, current_weights, class_of_neuron, feats, probe, st.min_region)
            out = {}
            for r in previous.regions:
                if not detail.get(int(r), {}).get('affected', True):
                    out[int(r)] = sorted(set([int(previous.number)] + list(getattr(previous, 'inherits', {}).get(int(r), []))))
            probe_record(kind, previous, to, probe, detail, out, decision)
            return out

        # ---- version 0 at the end of initial training
        if version is None and m_round >= 1 and len(fit_idx) and len(cal_idx):
            ref = initial_reference(feats, y, fit_idx, cal_idx, initial_classes, st)
            version = make_version(store.next_number(), ref, current_weights, dict(class_of_neuron),
                                   initial_revisions(ref.classes), 'frozen')
        sync_records(records, version, server_round)   # version 0's references are this client's own
        if version is not None:
            # a version change ends the events the departing version raised. During initial
            # training there is no version yet, and so no event either
            close_stale_attributions(cstate, int(version.number))

        # ---- monitor this round's window; coverage = share of events in regions with an MMD null
        if version is not None and len(window_idx):
            metrics['version'] = int(version.number)
            # the detector that scored this window, by number and by identity, apart from
            # the version persisted at the end of the round
            metrics['version_monitored'] = int(version.number)
            metrics['version_id_monitored'] = version.version_id
            metrics['ref_threshold'] = float(version.ref.threshold)
            report = monitor_window(version, feats, window_idx, fit_idx, st, rng_round,
                                    seed=int(self.random_seed), cid=int(self.cid),
                                    server_round=int(server_round))
            report_this_round = report
            region_win = report.region_win
            metrics['win_flag_total'] = int(report.flagged.sum())
            parts = []
            for rw in report.regions:
                if rw.provisional:
                    metrics[f'win_caln_{rw.key}'] = int(rw.cal_n)
                    metrics[f'win_prov_{rw.key}'] = 1
                    # the whole provisional baseline as it stood when the window was scored
                    metrics[f'win_calflags_{rw.key}'] = int((version.null.get(int(rw.region)) or {}).get('cal_flags', 0))
                metrics[f'win_n_{rw.key}'] = int(rw.n)
                metrics[f'win_flag_{rw.key}'] = int(rw.flagged)
                metrics[f'win_mmd_{rw.key}'] = float(rw.mmd) if np.isfinite(rw.mmd) else -1.0
                if version.regional_tests:
                    # the evidence the server combines: natural-log p-values, present only
                    # where usable, and every reason, so a missing p-value is never silent
                    if np.isfinite(rw.lp_rate):
                        metrics[f'win_lpr_{rw.key}'] = float(rw.lp_rate)
                    if np.isfinite(rw.lp_mmd):
                        metrics[f'win_lpm_{rw.key}'] = float(rw.lp_mmd)
                    metrics[f'win_rsr_{rw.key}'] = rev.reason_code(rw.rate_reason)
                    if rw.mmd_reason in rev.REASONS:
                        metrics[f'win_rsm_{rw.key}'] = rev.reason_code(rw.mmd_reason)
                    # half B's counts for the region, apart from `win_caln_`, the audit
                    # labels under a provisional baseline
                    metrics[f'win_halfb_n_{rw.key}'] = int(rw.N)
                    metrics[f'win_halfb_f_{rw.key}'] = int(rw.F)
                else:
                    metrics[f'win_zr_{rw.key}'] = float(rw.z_rate) if np.isfinite(rw.z_rate) else -99.0
                    metrics[f'win_zm_{rw.key}'] = float(rw.z_mmd) if np.isfinite(rw.z_mmd) else -99.0
                # supportedness as it stood when the window was monitored, before this round's
                # refresh: the boundary traffic coverage credits events at
                metrics[f'win_sup_{rw.key}'] = int(region_supported(rw, st.region_cal_target))
                parts.append(rw.line())
            for c in version.ref.classes:
                # which classes the version in service actually holds a reference for, which
                # the operational state does not say: a client held by a rollback can be
                # pending on a class its fallback snapshot still monitors
                metrics[f'ref_c{int(c)}'] = 1
                # and which region is the class's own, so that the report can read the
                # region's support without rebuilding the routing model. This is the NAMED
                # region, which selects the support flag. Where the
                # class's labels actually route is reported beside it under its own keys,
                # versioned and never pooled with this one.
                reg_c = named_region(int(c), version)
                if reg_c is not None:
                    metrics[f'region_c{int(c)}'] = int(reg_c)
                # `obsroute_`, not `routing_`: `routing_n_c{c}` carries the routing-refresh
                # validation count from `routing_shares` later in the round, a different
                # population, so the two are kept under separate keys.
                routing = observed_routing(int(c), version, feats, ledger)
                metrics[f'obsroute_n_c{int(c)}'] = int(routing['total'])
                metrics[f'obsroute_est_c{int(c)}'] = int(routing['established'])
                for reg, n in routing['counts'].items():
                    metrics[f'obsroute_c{int(c)}_r{int(reg)}'] = int(n)
            metrics['win_cov_rate'] = float(report.cov_rate)
            metrics['win_cov_mmd'] = float(report.cov_mmd)
            metrics['win_cov_prov'] = float(report.cov_prov)
            backlog.add(window_idx[report.flagged], report.scores[report.flagged], server_round, region_win[report.flagged])
            # investigation episodes: the exception counters, the baseline block,
            # the alarm opener and the transient closure, all label-free
            ep_round = update_episodes(watches, episodes, records, version, report, st,
                                       int(self.cid), server_round, alarm_rule,
                                       alarm_opens_episodes=not scheduled_arm)
            for ep in ep_round.opened:
                metrics[f'episode_open_c{ep.cls}'] = 1
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): {ep.opener} episode {ep.episode_id} opened for "
                    f"class {ep.cls} in region {ep.region} under {ep.revision_id} at "
                    f"{ep.opening_figure:.3f}; baseline construction blocked")
            for eid, closure in ep_round.closed:
                metrics[f'episode_closed_{closure}'] = metrics.get(f'episode_closed_{closure}', 0) + 1
                self.client_logger.info(f"Round {server_round} (m={m_round}): episode {eid} closed {closure}")
            if ep_round.withdrawn:
                store.save_baselines(version)
                self.client_logger.info(f"Round {server_round} (m={m_round}): provisional baselines withdrawn "
                                        f"for regions {ep_round.withdrawn}: the exception says they do not describe the region")
            transient_ready = list(ep_round.transient_ready)
            # attribution per region. The reading taken here is the
            # operational one, before this round's draws: it is what was known when the alarm
            # occurred. It is reported for every evaluated region, not only the ones whose own
            # z crossed the threshold, because the combined rule can alarm on the pooled
            # statistic with no client crossing its own, and the server cannot recover after
            # the draws what was known before them.
            close_stale_attributions(cstate, int(version.number))
            pre_draw = attribute_regions(version, feats, ledger,
                                         [rw.region for rw in report.regions], known,
                                         st.min_local_val, st.version_new_class_max_flag)
            alarming_now = []
            for rw in report.regions:
                metrics[f'attr_pre_{rw.key}'] = ATTRIBUTION_CODES[pre_draw[rw.region].attribution]
                if not alarm_rule.alarms_window(rw):
                    continue
                alarming_now.append(int(rw.region))
                open_attribution(cstate, rw.region, server_round, pre_draw[rw.region],
                                 int(version.number))
            close_attributions(cstate, alarming_now)
            metrics['regions_alarming'] = len(alarming_now)
            metrics['episodes_open'] = int(sum(1 for e in episodes.values() if e.open))
            metrics['regions_blocked'] = int(len(ep_round.blocked))
            # the same window under the version adoption replaced, on its own generator so that
            # measuring cannot move the live draws
            comparison = shadow_scores(shadow, feats, window_idx, fit_idx, st,
                                       int(self.random_seed) * 7919 + int(self.cid) + 31 * int(server_round),
                                       int(version.number))
            if comparison is not None:
                metrics.update(comparison.as_metrics())
            # the window's score distribution under the version in service and under the
            # shadow, per region. Nothing else keeps a sample score once the round ends,
            # and the file is read by the report alone.
            append_scores(state_dir, self.cid, server_round,
                          round_score_distributions(report, float(version.ref.threshold),
                                                    comparison, int(version.number)))
            self.client_logger.info(
                f"Round {server_round} (m={m_round}): monitor v{version.number} - window {len(window_idx)}, flagged {int(report.flagged.sum())} "
                f"({report.flagged.mean():.3%}) at threshold {version.ref.threshold:.1f}; coverage rate {metrics['win_cov_rate']:.3f} mmd {metrics['win_cov_mmd']:.3f} provisional {metrics['win_cov_prov']:.3f}; per region " + ", ".join(parts))
        elif m_round < 1:
            self.client_logger.info(f"Round {server_round}: initial training round {server_round} of {stream.initial_training_rounds}; no monitoring")
        if alarm_rule.regional_tests and version is not None and not len(window_idx):
            # A broadcast reaches a round with no window to score, a drain round after the last
            # monitoring window. It still opens the investigation it names, so an alarm in the
            # final window is acted on. The recipient investigates the regions its own version
            # holds; a broadcast region it does not hold is recorded.
            regions_here = {region_key(int(r)): int(r) for r in version.regions}
            alarming_now = [regions_here[k] for k in sorted(alarm_rule.pooled_regions) if k in regions_here]
            if alarming_now:
                metrics['regions_alarming'] = len(alarming_now)
        if alarm_rule.regional_tests and version is not None:
            held = {region_key(int(r)) for r in version.regions}
            unmatched = sorted(k for k in alarm_rule.pooled_regions if k not in held)
            if unmatched:
                metrics['broadcast_unmatched'] = len(unmatched)
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): the federation alarmed on regions {unmatched}, "
                    f"which detector version {version.number} here does not hold; nothing to investigate")

        # ---- acquisition sessions, opened, extended and closed before any draw.
        # The acquisition endpoint is the observation rounds plus the drain; a session's own
        # expiry binds first.
        acquisition_end = stream.monitoring_rounds + st.post_discovery_drain_rounds
        endpoint_round = acquisition_end + stream.initial_training_rounds
        # Whether this round can reveal a label at all. A session is not opened in a round
        # that cannot spend, because its 12-round cap would start against it; closure and
        # expiry are settled either way.
        # under observational feedback no round can reveal, so no session opens, no
        # draw is planned and the run cap is never touched
        acquiring = bool(annotation_open and 1 <= m_round <= acquisition_end
                         and version is not None and not observational)
        metrics['feedback_observational'] = int(observational)
        if observational and annotation_open and m_round >= 1:
            self.client_logger.info(f"Round {server_round} (m={m_round}): feedback is observational; "
                                    f"statistics recorded, no label revealed")
        sessions = load_sessions(cstate)
        session_round = None
        if sessions_st.enabled and m_round >= 1:
            # A class the federation confirmed since the last round joins the sessions that
            # were acquiring its evidence, so its post-confirmation learning supply is drawn
            # inside the session and expires with it.
            seen = set(int(c) for c in cstate.get('session_confirmed_seen', []))
            for cls in sorted(set(int(c) for c in known) - set(int(c) for c in initial_classes) - seen):
                regions_of_cls = (acquisition_regions(int(cls), version, feats, ledger)[0]
                                  if version is not None else ())
                for taken_by in attribute_confirmation(sessions, int(cls), regions_of_cls):
                    self.client_logger.info(
                        f"Round {server_round} (m={m_round}): class {cls} joins session "
                        f"{taken_by.session_id}; its acquisition regions {list(regions_of_cls)} "
                        f"become session targets and expire with it")
                seen.add(int(cls))
            cstate['session_confirmed_seen'] = sorted(seen)
            session_round = update_sessions(
                sessions, cid=int(self.cid), server_round=int(server_round),
                endpoint_round=int(endpoint_round), st=sessions_st, alarming=alarming_now,
                first_round=int(stream.initial_training_rounds) + 1, may_open=acquiring)
            for opened in session_round.opened:
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): acquisition session {opened.session_id} "
                    f"opened on {'the schedule' if opened.region is None else f'region {opened.region}'}, "
                    f"expiring at round {opened.expiry_round}")
            for sid, closure in session_round.closed:
                metrics[f'session_closed_{closure}'] = metrics.get(f'session_closed_{closure}', 0) + 1
                self.client_logger.info(f"Round {server_round} (m={m_round}): session {sid} closed {closure}")
            metrics['sessions_open'] = len(session_round.open_now)
            metrics['sessions_opened'] = len(session_round.opened)
            metrics['sessions_extended'] = len(session_round.extended)

        # ---- annotation: one allocator, reserved in priority order, sampled with
        # the uniform draws before the targeted ones
        if acquiring:
            remaining = max(0, st.total_budget - len(ledger.entries))
            budget_now = min(st.budget_per_client, remaining)
            in_learning = [c for c in learning_classes if c in known]
            eligible_cal = eligible_calibration_counts(version, feats, ledger)
            lab_all, use_all = ledger.labels(), ledger.uses()
            by_class_val = {int(c): int(((lab_all == int(c)) & (use_all == 'val')).sum())
                            for c in known} if len(ledger.entries) else {}
            classes_now = class_statuses(known, version, feats, ledger, in_learning, st, records, episodes)
            regions_now = region_statuses(version, feats, ledger, report_this_round, eligible_cal,
                                          alarm_rule, records, episodes, repeat_regions, known,
                                          st.min_local_val, st.version_new_class_max_flag)
            # the classes a routing refresh is waiting on for validation evidence, from the
            # requests validated at entry against the version in service and still short
            # of it. The refresh check runs after the
            # draws, so a request is always read a round after it was written, and one
            # written under another version was dropped at entry and buys nothing here.
            blocking = [c for c in sorted(set(c for need in val_requests.values() for c in need))
                        if int(by_class_val.get(int(c), 0)) < A2_MIN_KNOWN_VAL]
            for c in blocking:
                metrics[f'routing_val_needed_c{c}'] = 1
            res, plans = plan_draws(budget_now, st, classes_now, regions_now,
                                    st.validation_trigger, st.evidence_mode, bool(in_learning),
                                    refresh_blocking=blocking,
                                    scheduled_investigation=scheduled_arm)
            revealed = {}
            # ---- adaptive allocation.
            # Decided here, at reservation and before any draw, from labels already revealed
            # and the model this client has just received. Nothing below reads a label that
            # has not been revealed: `adaptive_allocation` takes no label array.
            adaptive = bool(sessions_st.enabled and sessions_st.allocation == 'adaptive')
            tapered, scarce, adaptive_holder = {}, [], {'dropped': [], 'dropped_by_class': {},
                                                        'explore_from_round': {}}
            if adaptive:
                import adaptive_allocation as aa
                from annotation import route_numpy
                presented_at = aa.presentation_rounds(roles['windows'], len(y), stream.initial_training_rounds)
                led_idx, led_lab = ledger.indices(), ledger.labels()
                ev = aa.evidence_rows(led_idx, ledger.purposes(), ledger.uses(), presented_at, int(server_round))
                ev_idx, ev_lab = led_idx[ev], led_lab[ev]
                ev_pred = (route_numpy(current_weights, feats[ev_idx], class_of_neuron) if len(ev_idx)
                           else np.empty(0, dtype=np.int64))
                previous = {int(k): bool(v) for k, v in (cstate.get('taper') or {}).items()}
                tapered, taper_evidence = aa.update_tapers(previous, cstate.get('taper_known'), known,
                                                           ev_lab, ev_pred, tau=aa.TAU, delta=aa.DELTA)
                cstate['taper'] = {str(c): bool(v) for c, v in tapered.items()}
                cstate['taper_known'] = sorted(int(c) for c in known)
                uses_now = ledger.uses()
                trainable = {int(c): int(((led_lab == int(c)) & np.isin(uses_now, ('fit', 'train'))).sum())
                             for c in known} if len(led_idx) else {}
                scarce = aa.scarce_classes(known, initial_classes, tapered, trainable, s_acq=aa.S_ACQ)
                adaptive_holder['evidence'] = {int(c): e for c, e in taper_evidence.items()}
                adaptive_holder['trainable'] = trainable
                for c, on in tapered.items():
                    metrics[f'taper_on_c{c}'] = int(on)
                metrics['scarce_classes'] = len(scarce)
            # ---- the session portion of the inclusive ceiling.
            #
            # The ordinary ladder is reserved first at `budget_per_client`, and the round's
            # reservation below sizes the uniform exploration share, which is sampled
            # second and so cannot wait on what the ladder turns out to spend.
            #
            # The session's targeted draw is sampled after the ladder, so `session_allowance`
            # is `min(ceiling - spent this round, run remaining)`, both on reveals. The
            # session therefore keeps an allowance when the run remaining falls to the
            # ladder's reservation and the ladder spends less than it reserved.
            session_alloc, session_plans, balanced_split = None, [], {}
            pool_holder, allowance_holder = {}, {}
            if sessions_st.enabled and session_round is not None and session_round.open_now:
                session_alloc = round_allocation(
                    session_round.open_now, ceiling=sessions_st.ceiling, ladder_spent=budget_now,
                    run_remaining=max(0, remaining - budget_now),
                    uniform_share=sessions_st.uniform_share, has_window=len(window_idx) > 0)

            def routing_of(cls):
                return acquisition_regions(int(cls), version, feats, ledger)[0]

            def session_allowance():
                """What the open sessions may draw this round.

                The ceiling side comes from the reservation, because the ladder's candidate
                draw is sampled after this one and can still reveal. The run-cap side is
                read here, at the moment the draw is sampled, because the run remaining is
                counted on reveals.

                Computed once, so the open sessions share one remainder by the rank rule
                rather than the first one taking it all.
                """
                if 'split' not in allowance_holder:
                    room = max(0, min(int(session_alloc.targeted),
                                      int(st.total_budget) - len(ledger.entries)))
                    allowance_holder['total'] = int(room)
                    if adaptive:
                        # (b) protected and (d) discretionary are shared among the open
                        # sessions by the existing rule; (c) is once per client, and zero
                        # when no class was eligible at reservation
                        protected, scarce_total, discretionary = aa.split_portion(
                            room, bool(scarce), rho=aa.RHO, sigma=aa.SIGMA)
                        split = {('alarm_session', k): v
                                 for k, v in split_targeted(protected, session_round.open_now).items()}
                        split.update({('alarm_session_discretionary', k): v
                                      for k, v in split_targeted(discretionary, session_round.open_now).items()})
                        allowance_holder['split'] = split
                        allowance_holder['scarce'] = int(scarce_total)
                        allowance_holder['parts'] = (int(protected), int(scarce_total), int(discretionary))
                    else:
                        allowance_holder['split'] = split_targeted(room, session_round.open_now)
                return allowance_holder['split']

            def eligible_pool():
                """The rows in reach this round, built after the ladder has drawn.

                `execute_draws` samples the session group after the ladder's targeted
                draws, so the pool excludes everything the ladder has already revealed.
                """
                if 'pool' not in pool_holder:
                    pool_holder['pool'] = EligiblePool(
                        eligible_windows(roles['windows'], server_round=int(server_round),
                                         initial_training_rounds=int(stream.initial_training_rounds),
                                         lookback=int(sessions_st.lookback)),
                        ledger.indices(), lambda idx: version.route(feats[idx]))
                return pool_holder['pool']

            def reveal(plan, result):
                chosen = np.asarray(result.indices, dtype=np.int64)
                if len(chosen) == 0:
                    return 0
                uses = assign_uses(plan.use_mode, len(chosen), rng_round, st.validation_share, st.calibration_share)
                target = plan.target if result.targets is None else result.targets
                counts = ledger.add(chosen, y[chosen], server_round, plan.role, uses,   # the only place a stream label is read
                                    version=int(version.number), regions=result.regions,
                                    purpose=plan.purpose, trigger=plan.trigger,
                                    target=target, episode=plan.episode)
                backlog.remove(chosen)
                for lab, c in counts.items():
                    revealed[int(lab)] = revealed.get(int(lab), 0) + int(c)
                    metrics[f'annotr_{plan.role}_{int(lab)}'] = metrics.get(f'annotr_{plan.role}_{int(lab)}', 0) + int(c)
                got = int(sum(counts.values()))
                # the cool-down counts rounds without acquisition, so the clock is moved by
                # a reveal and not by an allowance
                if plan.purpose == 'session' and got and plan.episode in sessions:
                    sessions[plan.episode].revealed += got
                    sessions[plan.episode].last_acquisition_round = int(server_round)
                return got

            def sample(plan):
                if plan.purpose == 'reserve':
                    # the uniform exploration share: uniform over the complete current
                    # window, sampled before every targeted draw of the round
                    return DrawResult(reserve_draw(window_idx, ledger.indices(),
                                                   plan.allocation, rng_reserve))
                if plan.purpose == 'session':
                    return sample_session(plan)
                if plan.purpose in ('scarce_explore', 'ranked'):
                    return sample_scarce(plan)
                if plan.purpose == 'candidate' and session_alloc is not None:
                    # the backlog draw is sampled after the session, so it is the one that
                    # could take the round past the run cap once the session has spent
                    plan.allocation = min(int(plan.allocation),
                                          max(0, int(st.total_budget) - len(ledger.entries)))
                win, win_regions, b_idx, b_scores = window_idx, region_win, backlog.indices(), backlog.scores()
                if adaptive_holder['dropped']:
                    # A candidate the taper dropped is bought by no later draw of the round,
                    # the backlog's included: a row flagged under an earlier version can be
                    # unflagged under this one. It stays in the backlog and in reach, so it
                    # is eligible again from the next round.
                    win, win_regions = aa.excluding(adaptive_holder['dropped'], win, win_regions)
                    b_idx, b_scores = aa.excluding(adaptive_holder['dropped'], b_idx, b_scores)
                return sample_plan(plan, win, win_regions, b_idx, b_scores,
                                   ledger, feats, current_weights, class_of_neuron, in_learning,
                                   st, rng_round, server_round=int(server_round))

            def sample_session(plan):
                # the allocation this draw may spend, read at the moment it is sampled;
                # `execute_draws` reads `plan.allocation` again afterwards for the shortfall
                key = (plan.trigger, plan.episode) if adaptive else plan.episode
                plan.allocation = int(session_allowance().get(key, 0))
                if int(plan.allocation) <= 0:
                    return DrawResult(np.empty(0, dtype=np.int64))
                pool = eligible_pool()
                if plan.trigger == 'scheduled':
                    # the control's region-balanced selection: equal allocation to each
                    # region of this arm's own frozen version, the remainder rotated by the
                    # round, a region short of its allocation passing the shortfall on
                    regions = [int(r) for r in version.regions]
                    per_region, unabsorbed = balanced_allocation(
                        plan.allocation, regions, int(server_round), pool.capacity(regions))
                    balanced_split[plan.episode] = (dict(per_region), int(unabsorbed))
                    idx_parts, region_parts = [], []
                    for r in sorted(per_region):
                        if per_region[r] <= 0:
                            continue
                        got_idx, got_regions, by_round = pool.draw([r], per_region[r], rng_round)
                        if len(got_idx):
                            idx_parts.append(got_idx)
                            region_parts.append(got_regions)
                            for presented, n in by_round.items():
                                metrics[f'session_from_round_{presented}'] = (
                                    metrics.get(f'session_from_round_{presented}', 0) + int(n))
                    if not idx_parts:
                        return DrawResult(np.empty(0, dtype=np.int64))
                    return DrawResult(np.concatenate(idx_parts), np.concatenate(region_parts))
                targets = list(plan.regions)
                if not targets:
                    return DrawResult(np.empty(0, dtype=np.int64))
                got_idx, got_regions, by_round = pool.draw(targets, plan.allocation, rng_round)
                if adaptive and plan.trigger == 'alarm_session_discretionary' and len(got_idx):
                    # the ordinary candidates, then the taper before any label is revealed:
                    # a dropped candidate is not replaced, and its allowance expires
                    on = [c for c, t in tapered.items() if t]
                    kept, dropped = aa.taper_filter(got_idx, feats, current_weights, class_of_neuron, on,
                                                    version.ref.score(feats[got_idx]), version.ref.threshold,
                                                    kappa=aa.KAPPA)
                    mask = np.isin(got_idx, kept)
                    adaptive_holder['dropped'].extend(int(i) for i in got_idx[~mask])
                    for c, k in dropped.items():
                        adaptive_holder['dropped_by_class'][c] = adaptive_holder['dropped_by_class'].get(c, 0) + int(k)
                        metrics[f'taper_dropped_c{c}'] = metrics.get(f'taper_dropped_c{c}', 0) + int(k)
                    got_idx, got_regions = got_idx[mask], got_regions[mask]
                    presented_kept = presented_at[got_idx]
                    by_round = {int(r): int((presented_kept == r).sum()) for r in np.unique(presented_kept)}
                for presented, n in by_round.items():
                    metrics[f'session_from_round_{presented}'] = (
                        metrics.get(f'session_from_round_{presented}', 0) + int(n))
                return DrawResult(got_idx, got_regions if len(got_idx) else None)

            def sample_scarce(plan):
                """(c): equal shares among the eligible classes, the remainder rotated by the
                round; each share half exploratory, drawn first and uniform over the open
                sessions' targets throughout the lookback, and half ranked by the global
                model's probability for the class. A class short of its share passes the
                shortfall to the next class in the same order; what none can spend expires.
                Neither half can take a row the taper dropped: the
                exploratory half draws from the pool, which lost those rows when the
                discretionary draw took them, and the ranked half excludes them."""
                session_allowance()
                total = int(allowance_holder.get('scarce', 0))
                order = aa.rotated(scarce, int(server_round))
                shares = aa.class_shares(total, scarce, int(server_round))
                part = 0 if plan.purpose == 'scarce_explore' else 1
                want = {c: aa.halves(shares[c])[part] for c in order}
                plan.allocation = int(sum(want.values()))
                if plan.allocation <= 0:
                    return DrawResult(np.empty(0, dtype=np.int64))
                chosen, targets_out, regions_out, carry = [], [], [], 0
                if plan.purpose == 'scarce_explore':
                    pool = eligible_pool()
                    union = []
                    for sess in session_round.open_now:
                        for r in session_targets(sess, routing_of):
                            if int(r) not in union:
                                union.append(int(r))
                    for c in order:
                        k = int(want[c]) + carry
                        if k <= 0 or not union:
                            carry = k
                            continue
                        got_idx, got_regions, by_round = pool.draw_uniform(union, k, rng_round)
                        carry = k - len(got_idx)
                        chosen.append(got_idx)
                        regions_out.append(got_regions)
                        targets_out.append(np.full(len(got_idx), int(c), dtype=np.int64))
                        for presented, n in by_round.items():
                            explore_from = adaptive_holder['explore_from_round']
                            explore_from[int(presented)] = explore_from.get(int(presented), 0) + int(n)
                else:
                    reach = [w for _, w in eligible_windows(
                        roles['windows'], server_round=int(server_round),
                        initial_training_rounds=int(stream.initial_training_rounds),
                        lookback=int(sessions_st.lookback))]
                    cand = (np.setdiff1d(np.concatenate(reach), np.union1d(
                        ledger.indices(), np.asarray(adaptive_holder['dropped'], dtype=np.int64)))
                            if reach else np.empty(0, dtype=np.int64))
                    for c in order:
                        k = int(want[c]) + carry
                        pick = aa.ranked_pick(cand, aa.class_probability(current_weights, feats[cand], neuron_of, c), k)
                        carry = k - len(pick)
                        cand = np.setdiff1d(cand, pick)
                        chosen.append(pick)
                        targets_out.append(np.full(len(pick), int(c), dtype=np.int64))
                    if 'pool' in pool_holder:
                        pool_holder['pool'].discard(np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64))
                idx = np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)
                if not len(idx):
                    return DrawResult(idx)
                regions = np.concatenate(regions_out) if regions_out else None
                return DrawResult(idx, regions if regions is not None and len(regions) == len(idx) else None,
                                  np.concatenate(targets_out))

            if session_alloc is not None:
                # Sampling order: the ladder's whole-window audit, the session's uniform
                # exploration share, the ladder's targeted draws, the session's targeted
                # draw, then the candidate backlog. Both uniform draws precede every
                # targeted one.
                for sess in session_round.open_now:
                    targets = () if sess.selection == BALANCED else session_targets(sess, routing_of)
                    session_plans.append(DrawPlan(
                        'session', 'scheduled' if sess.selection == BALANCED else 'alarm_session',
                        int(session_alloc.by_session.get(sess.session_id, 0)),
                        region=(tuple(targets) if targets else None), episode=sess.session_id))
                    metrics[f'session_targets_{sess.session_id}'] = len(targets)
                scarce_plans = []
                if adaptive:
                    # (d) after every (b), then (c): uniform draws before targeted ones
                    for sess in session_round.open_now:
                        targets = session_targets(sess, routing_of)
                        session_plans.append(DrawPlan(
                            'session', 'alarm_session_discretionary', 0,
                            region=(tuple(targets) if targets else None), episode=sess.session_id))
                    if scarce:
                        scarce_plans = [DrawPlan('scarce_explore', 'scarce', 0), DrawPlan('ranked', 'scarce', 0)]
                head = [p for p in plans if p.purpose == 'audit']
                tail = [p for p in plans if p.purpose == 'candidate']
                middle = [p for p in plans if p.purpose not in ('audit', 'candidate')]
                plans = (head + [DrawPlan('reserve', 'exploration', int(session_alloc.uniform))]
                         + middle + session_plans + scarce_plans + tail)

            drawn, unused = execute_draws(plans, sample, reveal, st)
            if adaptive:
                record = {'round': int(server_round), 'known': sorted(int(c) for c in known),
                          'tapered': sorted(int(c) for c, t in tapered.items() if t),
                          'evidence': {str(c): e for c, e in adaptive_holder.get('evidence', {}).items()},
                          'trainable': {str(c): v for c, v in adaptive_holder.get('trainable', {}).items()},
                          'scarce': [int(c) for c in scarce],
                          'room': int(allowance_holder.get('total', 0)),
                          'parts': list(allowance_holder.get('parts', (0, 0, 0))),
                          'dropped_by_class': {str(c): v for c, v in adaptive_holder['dropped_by_class'].items()},
                          'dropped': len(adaptive_holder['dropped']),
                          'dropped_rows': sorted(int(i) for i in adaptive_holder['dropped']),
                          'explore_from_round': {str(r): int(n) for r, n in
                                                 sorted(adaptive_holder['explore_from_round'].items())},
                          'revealed': {k: int(v) for k, v in drawn.items()}}
                with open(os.path.join(state_dir, f'client_{self.cid}_adaptive.jsonl'), 'a') as fh:
                    fh.write(json.dumps(record) + '\n')
            if session_alloc is not None:
                metrics['alloc_session_uniform'] = int(session_alloc.uniform)
                metrics['spent_session_uniform'] = int(drawn.get('reserve', 0))
                metrics['session_uniform_expired'] = int(session_alloc.uniform_expired)
                # the reservation, and the allowance the targeted draw actually received
                metrics['reserved_session_targeted'] = int(session_alloc.targeted)
                metrics['alloc_session_targeted'] = int(allowance_holder.get('total', 0))
                metrics['spent_session_targeted'] = int(drawn.get('session', 0))
                metrics['session_portion'] = int(session_alloc.portion)
                metrics['session_pool'] = (int(pool_holder['pool'].opening_total)
                                           if 'pool' in pool_holder else 0)
                metrics['session_pool_left'] = (int(pool_holder['pool'].total())
                                                if 'pool' in pool_holder else 0)
                for sid, (per_region, unabsorbed) in balanced_split.items():
                    metrics['session_balanced_unabsorbed'] = (
                        metrics.get('session_balanced_unabsorbed', 0) + int(unabsorbed))
                    metrics['session_balanced_regions'] = len([r for r, k in per_region.items() if k > 0])
                # what the cutoff put out of reach this round, unlabelled and in the
                # targeted regions: the rolling lookback strands rows rather than delaying
                # them, and this reports what it excluded
                reachable = set()
                for sess in session_round.open_now:
                    reachable |= (set(int(r) for r in version.regions) if sess.selection == BALANCED
                                  else set(session_targets(sess, routing_of)))
                lost = stranded_this_round(
                    roles['windows'], server_round=int(server_round),
                    initial_training_rounds=int(stream.initial_training_rounds),
                    lookback=int(sessions_st.lookback), taken=ledger.indices(),
                    route=lambda idx: version.route(feats[idx]), targets=sorted(reachable))
                metrics['session_stranded'] = int(lost)
                cstate['session_stranded_total'] = int(cstate.get('session_stranded_total', 0)) + int(lost)
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): sessions "
                    f"{[s.session_id for s in session_round.open_now]} - portion "
                    f"{session_alloc.portion} of ceiling {sessions_st.ceiling} after a ladder "
                    f"reservation of {budget_now}; uniform {session_alloc.uniform} "
                    f"(expired {session_alloc.uniform_expired}) revealed {drawn.get('reserve', 0)}; "
                    f"targeted {allowance_holder.get('total', 0)} of a reserved "
                    f"{session_alloc.targeted} revealed {drawn.get('session', 0)}; "
                    f"stranded this round {lost}; run cap {st.total_budget}, used "
                    f"{len(ledger.entries)}")
            chosen, allocation, available = post_discovery_draw(
                roles, ledger, known, initial_classes, server_round, stream, st, sum(drawn.values()), rng_round)
            if st.post_discovery_budget_per_client:
                extra_plan = DrawPlan('post_discovery', 'confirmed_class_present', allocation)
                drawn['post_discovery'] = reveal(extra_plan, DrawResult(chosen))
                plans.append(extra_plan)
                metrics['alloc_post_discovery'] = int(allocation)
                metrics['spent_post_discovery'] = int(drawn['post_discovery'])
                metrics['post_discovery_pool'] = int(available)
                metrics['post_discovery_unlabelled_remaining'] = int(available - len(chosen))
                # Unused capacity of the combined round, not a second additive budget.
                if set(known) - set(initial_classes):
                    unused = max(0, min(st.post_discovery_budget_per_client, remaining) - sum(drawn.values()))
            spent = sum(drawn.values())
            lines = [f"{p.purpose}/{p.trigger}"
                     + (f" region {p.region}" if p.region is not None else '')
                     + (f" class {p.target}" if p.target is not None else '')
                     + (f" episode {p.episode}" if p.episode else '')
                     + f": {p.allocation}" for p in plans]
            ledger.save()
            for lab, c in revealed.items():
                metrics[f'annot_{int(lab)}'] = int(c)
            for name, size in res.as_dict().items():
                metrics[f'alloc_{name}'] = int(size)
                metrics[f'spent_{name}'] = int(drawn.get(name if name != 'candidates' else 'candidate', 0))
            metrics['spent_regional'] = int(drawn.get('calibration', 0) + drawn.get('evidence', 0))
            for p in plans:                  # what each draw could spend after redistribution
                metrics[f'final_{p.purpose}'] = metrics.get(f'final_{p.purpose}', 0) + int(p.allocation)
            for (purpose, target), (dr, got) in draw_yield(ledger, server_round).items():
                if target >= 0:                      # yield of a targeted draw, beside every gate 2 figure
                    metrics[f'yield_{purpose}_c{target}_draws'] = int(dr)
                    metrics[f'yield_{purpose}_c{target}_hits'] = int(got)
            metrics['annot_total'] = int(spent)
            metrics['annot_unused'] = int(unused)
            self.client_logger.info(
                f"Round {server_round} (m={m_round}): annotation - reservation {res.as_dict()} of {budget_now} "
                f"(cap {st.total_budget}, used {len(ledger.entries)}), learning {in_learning}; "
                f"final allocations " + "; ".join(lines)
                + f"; spent {drawn}, unspent {unused}; revealed {spent}: {revealed}")
        backlog.save()
        metrics['backlog'] = int(len(backlog.entries))

        # ---- attribution resolved against this round's confirmed set, after the draws, and
        # reported for every region so the server has it whichever half of the rule alarmed
        if version is not None and report_this_round is not None:
            post_draw = attribute_regions(version, feats, ledger,
                                          [rw.region for rw in report_this_round.regions], known,
                                          st.min_local_val, st.version_new_class_max_flag)
            for rw in report_this_round.regions:
                attribution = post_draw[rw.region]
                metrics[f'attr_{rw.key}'] = ATTRIBUTION_CODES[attribution.attribution]
                entry = resolve_attribution(cstate, rw.region, server_round, attribution,
                                            int(version.number))
                if entry is None:
                    continue
                metrics[f'attr_op_{rw.key}'] = ATTRIBUTION_CODES[entry['operational']['attribution']]
                if int(rw.region) in alarming_now:
                    self.client_logger.info(
                        f"Round {server_round} (m={m_round}): region {rw.key} alarms "
                        + (f"(federation decision of round {alarm_source_round}; own evidence {rw.line()}); "
                           if version.regional_tests else f"(z rate {rw.z_rate:.1f}, mmd {rw.z_mmd:.1f}); ")
                        + f"attribution "
                        f"{attribution.attribution} from annotations {attribution.labels}; "
                        f"confirmed {attribution.confirmed}; detector holds {attribution.composition}; "
                        f"as it stood at the alarm in round {entry['alarm_round']}: "
                        f"{entry['operational']['attribution']}")
            # a class this round's draws revealed that the federation has not confirmed is a
            # discovery finding on the episode whose region it came from
            for eid, cls_found, n in discovery_findings(episodes, version, feats, ledger, known,
                                                        server_round):
                metrics[f'episode_discovery_c{cls_found}'] = n
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): episode {eid} records a discovery "
                    f"finding, {n} labels of unconfirmed class {cls_found}; the episode stays "
                    f"open and its block stands")

        # ---- the sufficient statistics this client releases for the federation to pool
        # cumulative, attack classes only, and only when the batch rule permits
        if st.arm == 'shared' and m_round >= 1:
            historical = {int(c): fit_idx[y[fit_idx] == int(c)] for c in initial_classes
                          if int(c) != st.benign_class}
            previous = load_moments(state_dir, self.cid)
            report = moment_report(feats, ledger, known, st.benign_class, st.moment_batch,
                                   previous, server_round, historical)
            if report:
                save_moments(state_dir, self.cid, report)
                released = {c: e['n'] for c, e in report.items()
                            if int(e['n']) != int((previous.get(c) or {}).get('n', 0))}
                for c, n in released.items():
                    metrics[f'moments_n_c{c}'] = int(n)
                metrics['moments_released'] = len(released)
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): moment report released for {sorted(released)} "
                    f"(cumulative counts {released}); the report replaces its predecessor, so the "
                    f"server never adds a sample twice")

        # ---- scheduled refresh of provisional baselines for regions without support
        if version is not None and m_round >= int(cstate.get('next_refresh', 1)):
            blocked = blocked_regions(watches, version.revision_ids)
            changed = refresh_provisional_baselines(version, feats, ledger, st.min_region_audit, blocked)
            cstate['next_refresh'] = m_round + st.update_check_interval
            if changed:
                store.save_baselines(version)     # monitoring state of this version, not the snapshot
                metrics['version_refresh'] = 1
                self.client_logger.info(f"Round {server_round} (m={m_round}): provisional baselines refreshed for regions {changed}: "
                                        + ", ".join(f"{r}: {version.null[r]['cal_flags']}/{version.null[r]['cal_n']} audit labels flagged" for r in changed))

        # ---- a reference in service that fails: the fallback, the classes it leaves behind,
        # and the rebuilt combination that must pass before it returns
        def reject_revision(cls, outcome, reason, episode=None):
            nonlocal version
            record = records[int(cls)]
            revision = version.revisions.get(int(cls))
            record.record_failure(outcome, server_round, reason)
            metrics[f'mismatch_c{cls}'] = 1
            watch = watches.get(int(episode.region)) if episode is not None else None
            if revision is None:
                return
            fallback = rollback_target(store.revisions_by_version(), revision, rejected, int(version.number))
            if fallback.blacklist:
                rejected.append(revision.revision_id)
            if not fallback.rolled_back:
                # a version-0 historical reference: the mismatch is recorded and nothing rolls back
                if episode is not None and episode.open:
                    close_episode(episode, watch or RegionWatch(int(episode.region), int(cls),
                                                                episode.revision_id),
                                  MISMATCH, server_round, rollback=fallback.reason)
                self.client_logger.info(f"Round {server_round} (m={m_round}): mismatch on "
                                        f"{revision.revision_id} recorded, no rollback ({fallback.reason})")
                return
            # the triggering episode closes mismatch first, so that its primary outcome is not
            # overwritten by the `replaced` the revision change would otherwise give it
            if episode is not None and episode.open:
                close_episode(episode, watch or RegionWatch(int(episode.region), int(cls),
                                                            episode.revision_id),
                              MISMATCH, server_round, rollback=f'to v{fallback.version}')
            previous_known = list(version.known)
            from_version = int(version.number)      # the rebuild reaches every reference accepted
            version = store.load(int(fallback.version))   # up to here, not only to the fallback
            store.set_active(cstate, version)
            # every class the snapshot in service does not hold is pending, held by rollback,
            # whatever the proposed rebuild would keep: the rebuild is not in service yet
            for gone in sorted(set(previous_known) - set(version.known)):
                if gone in records and gone != int(cls):     # the rejected class keeps its own reason
                    records[gone].state = PENDING
                    records[gone].reason = 'held by rollback'
            sync_records(records, version, server_round)
            close_stale_attributions(cstate, int(version.number))
            for eid in retire_episodes(episodes, watches,
                                       [r.revision_id for r in version.revisions.values()], server_round):
                metrics['episode_closed_replaced'] = metrics.get('episode_closed_replaced', 0) + 1
                self.client_logger.info(f"Round {server_round} (m={m_round}): episode {eid} closed replaced")
            rebuild = rebuild_after_rollback(store, from_version, int(fallback.version),
                                             rejected, feats, y, fit_idx, cal_idx, ledger,
                                             initial_classes, st)
            repeat_regions.update(rebuild.unsupported)
            cstate['rebuild'] = {'fallback': int(fallback.version), 'from': from_version,
                                 'kept': list(rebuild.kept), 'dropped': list(rebuild.dropped),
                                 'excluded_cal': list(rebuild.excluded_cal)}
            cstate['next_check_rebuild'] = m_round + st.update_check_interval
            metrics['rollback'] = metrics.get('rollback', 0) + 1
            metrics[f'rollback_c{cls}'] = 1
            # what the report needs to name a rollback without reading a client log: the
            # snapshot fallen back to, the classes the rebuilt candidate would keep and
            # drop, and the regions the fallback leaves without support
            metrics[f'rollback_to_c{cls}'] = int(fallback.version)
            metrics[f'rollback_from_c{cls}'] = int(from_version)
            for k in rebuild.kept:
                metrics[f'rollback_keep_c{int(k)}'] = 1
            for k in rebuild.dropped:
                metrics[f'rollback_drop_c{int(k)}'] = 1
            for r in rebuild.unsupported:
                metrics[f'rollback_refill_{"other" if int(r) == -1 else int(r)}'] = 1
            self.client_logger.info(
                f"Round {server_round} (m={m_round}): rolled back {revision.revision_id} to snapshot "
                f"v{fallback.version}; held by rollback {sorted(set(previous_known) - set(version.known))}; "
                f"rebuilt candidate would keep {rebuild.kept} without {rebuild.dropped}; calibration labels "
                f"of {rebuild.excluded_cal} excluded; regions to refill {rebuild.unsupported}")

        # ---- checks of the references in service, on the schedule
        if version is not None and m_round >= int(cstate.get('next_check_service', 1)):
            cstate['next_check_service'] = m_round + st.update_check_interval

            def flagged_share(rows):
                """The quantity every gate below decides on, over one set of rows: the share
                the reference in service flags. It is read once on the joint evidence, for
                the decision, and once on each source, for the record."""
                rows = np.asarray(rows, dtype=np.int64)
                if not len(rows):
                    return float('nan')
                return float((version.ref.score(feats[rows]) >= version.ref.threshold).mean())


            # the episode's gate 2, on the validation labels of its class drawn since it opened,
            # against the reference revision in service
            for episode in [e for e in list(episodes.values()) if e.open]:
                if not episode.open or episode.episode_id not in episodes:
                    continue                       # a rollback in this loop may have closed it
                cls = int(episode.cls)
                if cls not in version.known:
                    continue
                recent = recent_validation(ledger, cls, int(episode.opened_round))
                flagged = int((version.ref.score(feats[recent]) >= version.ref.threshold).sum()) if len(recent) else 0
                all_val = ledger.indices()[(ledger.labels() == cls) & (ledger.uses() == 'val')]
                all_flag = int((version.ref.score(feats[all_val]) >= version.ref.threshold).sum()) if len(all_val) else 0
                all_share = (float(all_flag) / len(all_val)) if len(all_val) else None
                if len(recent) < st.min_local_val:
                    outcome = GateOutcome(2, NOT_EVALUABLE, float('nan'), int(len(recent)),
                                          'fewer than the minimum drawn since the episode opened')
                else:
                    share_recent = float(flagged) / float(len(recent))
                    outcome = GateOutcome(2, PASS if share_recent <= st.version_new_class_max_flag else FAIL,
                                          share_recent, int(len(recent)), 'recent evidence')
                # the episode's gate 2 reads the reserve and the targeted draws
                # together, on the rows drawn since the episode opened, and records the two
                # apart with the flagged share each would have given on its own. The
                # threshold and the decision above are on the joint evidence.
                by_source = validation_sources(ledger, recent, figure=flagged_share)
                episode.find('gate2', server_round, outcome=outcome.outcome,
                             figure=outcome.as_dict()['figure'], n=int(len(recent)),
                             reserve_n=int(by_source['reserve']),
                             targeted_n=int(by_source['targeted']),
                             reserve_figure=_finite(by_source['reserve_figure']),
                             targeted_figure=_finite(by_source['targeted_figure']),
                             all_labels_figure=all_share, all_labels_n=int(len(all_val)))
                metrics[f'episode_g2_reserve_n_c{cls}'] = int(by_source['reserve'])
                metrics[f'episode_g2_targeted_n_c{cls}'] = int(by_source['targeted'])
                metrics[f'episode_g2_reserve_flag_c{cls}'] = _metric(by_source['reserve_figure'])
                metrics[f'episode_g2_targeted_flag_c{cls}'] = _metric(by_source['targeted_figure'])
                metrics[f'episode_g2_recent_flag_c{cls}'] = flagged
                metrics[f'episode_g2_recent_n_c{cls}'] = int(len(recent))
                metrics[f'episode_g2_all_flag_c{cls}'] = all_flag
                metrics[f'episode_g2_all_n_c{cls}'] = int(len(all_val))
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): episode {episode.episode_id} gate 2 on recent "
                    f"evidence {outcome.outcome} ({outcome.figure:.3f} on {len(recent)}); all labels "
                    f"{all_share if all_share is not None else float('nan'):.3f} on {len(all_val)}")
                if outcome.outcome == FAIL:
                    episode.find(MISMATCH, server_round, gate=2, figure=outcome.as_dict()['figure'], n=outcome.n)
                    reject_revision(cls, outcome, 'gate 2 failed on the recent evidence of an episode', episode)
            # a shared reference in service, on all its local validation labels
            for cls in sorted(records):
                record = records[cls]
                if record.state not in ('shared_provisional', 'shared_validated') or cls not in version.known:
                    continue
                local_val = ledger.indices()[(ledger.labels() == cls) & (ledger.uses() == 'val')]
                if len(local_val) < st.min_local_val:
                    continue
                share_c = float((version.ref.score(feats[local_val]) >= version.ref.threshold).mean())
                outcome = GateOutcome(2, PASS if share_c <= st.version_new_class_max_flag else FAIL,
                                      share_c, int(len(local_val)), 'local validation labels')
                metrics[f'shared_g2_flag_c{cls}'] = int(round(share_c * len(local_val)))
                metrics[f'shared_g2_n_c{cls}'] = int(len(local_val))
                # the recheck decides on every local validation label together and
                # reports what each source contributed and what it alone would have said
                recheck = validation_sources(ledger, local_val, figure=flagged_share)
                metrics[f'shared_recheck_reserve_n_c{cls}'] = int(recheck['reserve'])
                metrics[f'shared_recheck_targeted_n_c{cls}'] = int(recheck['targeted'])
                metrics[f'shared_recheck_reserve_flag_c{cls}'] = _metric(recheck['reserve_figure'])
                metrics[f'shared_recheck_targeted_flag_c{cls}'] = _metric(recheck['targeted_figure'])
                record.reason = (f'{record.reason}; ' if record.reason else '') + (
                    f"gate 2 on {recheck['total']} local validation labels "
                    f"({recheck['reserve']} reserve, {recheck['targeted']} targeted) at "
                    f"{share_c:.3f}, reserve {recheck['reserve_figure']:.3f}, targeted "
                    f"{recheck['targeted_figure']:.3f}")
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): shared reference for class {cls} "
                    f"rechecked {outcome.outcome} at {share_c:.3f} on {recheck['total']} local "
                    f"validation labels, {recheck['reserve']} reserve at "
                    f"{recheck['reserve_figure']:.3f} and {recheck['targeted']} targeted at "
                    f"{recheck['targeted_figure']:.3f}")
                if outcome.outcome == FAIL:
                    # the shared reference did not fit this site's variant: the same rejection,
                    # fallback and rebuild as an episode mismatch, not a pending record alone
                    reject_revision(cls, outcome, 'gate 2 failed on the local validation labels of a shared reference')
                else:
                    validate(record, outcome, server_round)
                    metrics[f'validated_c{cls}'] = 1

        # ---- the transient closures this round's monitoring made eligible, finalised after the
        # gate check so that mismatch takes precedence
        for eid in transient_ready:
            episode = episodes.get(eid)
            if episode is None or not episode.open:
                continue
            watch = watches.get(int(episode.region)) or RegionWatch(int(episode.region), int(episode.cls),
                                                                    episode.revision_id)
            if finish_transient(episode, watch, server_round):
                metrics['episode_closed_transient'] = metrics.get('episode_closed_transient', 0) + 1
                self.client_logger.info(f"Round {server_round} (m={m_round}): episode {eid} closed transient")

        # ---- the rebuilt combination a rollback left behind, re-gated on the schedule
        if version is not None and cstate.get('rebuild') and m_round >= int(cstate.get('next_check_rebuild', m_round)):
            ctx = cstate['rebuild']
            cstate['next_check_rebuild'] = m_round + st.update_check_interval
            rebuild = rebuild_after_rollback(store, int(ctx['from']), int(ctx['fallback']), rejected,
                                             feats, y, fit_idx, cal_idx, ledger, initial_classes, st)
            if rebuild.reference is None:
                cstate.pop('rebuild', None)
            else:
                labels_all, uses_all = ledger.labels(), ledger.uses()
                # every retained class that has the evidence to be checked, not only the ones
                # a fresh candidate would add
                checkable = [c for c in rebuild.kept
                             if int(((labels_all == c) & (uses_all == 'val')).sum()) >= st.min_local_val]
                report = gate_reference(rebuild.reference, version, checkable, feats, y, val_idx,
                                        known, ledger, st, source='rebuild')
                gated.append(gated_decision(report, checkable, 'rebuild', revisions=rebuild.revisions))
                metrics['rebuild_candidate'] = 1
                metrics['rebuild_gate1'] = int(report.gate1); metrics['rebuild_gate3'] = int(report.gate3)
                for c in checkable:
                    metrics[f'rebuild_g2_outcome_c{c}'] = {PASS: 1, FAIL: -1, NOT_EVALUABLE: 0}[report.outcome2[c].outcome]
                    n_res, n_tgt = report.n_val_source.get(c, (0, 0))
                    metrics[f'rebuild_g2_reserve_n_c{c}'] = int(n_res)
                    metrics[f'rebuild_g2_targeted_n_c{c}'] = int(n_tgt)
                    metrics[f'rebuild_g2_reserve_flag_c{c}'] = _metric(report.flag_new_reserve.get(c, float('nan')))
                    metrics[f'rebuild_g2_targeted_flag_c{c}'] = _metric(report.flag_new_targeted.get(c, float('nan')))
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): rebuilt candidate over {rebuild.kept} without "
                    f"{rebuild.dropped}: gate1 {report.outcome1.outcome} ({report.fpr_val:.4f} on {report.g1_n}); "
                    f"gate2 {[f'{c}: {report.outcome2[c].outcome} {report.outcome2[c].figure:.3f}' for c in checkable]} "
                    f"on (reserve, targeted) counts {report.n_val_source}; "
                    f"gate3 {report.outcome3.outcome} ({report.retained:.3f} on {report.unresolved_n})")
                rebuild_decision = {'source': 'rebuild', 'accepted': bool(report.accepted),
                                    'kept': [int(c) for c in rebuild.kept],
                                    'dropped': [int(c) for c in rebuild.dropped],
                                    'gate1': report.outcome1.outcome, 'gate3': report.outcome3.outcome,
                                    'gate2': {str(int(c)): report.outcome2[c].outcome for c in checkable},
                    'gate2_by_source': gate2_source_record(report, checkable)}
                if report.accepted:
                    previous = version
                    number = store.next_number()
                    version = make_version(number, rebuild.reference, current_weights, dict(class_of_neuron),
                                           dict(rebuild.revisions), 'rebuilt after rollback',
                                           inherits=inherits_from(previous, 'rebuilt after rollback',
                                                                  number, rebuild_decision))
                    cstate['shadow_version'] = int(previous.number)
                    for eid in retire_episodes(episodes, watches,
                                               [r.revision_id for r in rebuild.revisions.values()], server_round):
                        metrics['episode_closed_replaced'] = metrics.get('episode_closed_replaced', 0) + 1
                    restored = restore_records(records, version, report.outcome2, server_round)
                    sync_records(records, version, server_round)
                    close_stale_attributions(cstate, int(version.number))
                    remaining = reconcile_rebuild(store, ctx, version, rejected)
                    if remaining is None:
                        cstate.pop('rebuild', None)
                        cstate.pop('next_check_rebuild', None)
                    else:
                        cstate['rebuild'] = remaining
                    metrics['rebuild_accepted'] = 1
                    metrics['rebuild_restored'] = len(restored)
                    metrics['version'] = int(version.number)
                    self.client_logger.info(f"Round {server_round} (m={m_round}): rebuilt candidate accepted as "
                                            f"v{version.number}; {rebuild.dropped} stay pending, held by rollback")
                else:
                    metrics['rebuild_pending'] = 1
                    inherits_from(version, 'rebuild refused', None, rebuild_decision)
                    for c in checkable:
                        if report.outcome2[c].outcome != FAIL or c not in records:
                            continue
                        if int(c) in version.known:
                            # the rebuilt combination is checked over every retained class
                            # that has the evidence for it, and the fallback already holds
                            # some of them. One of those failing does not take it out of
                            # service; only a class the rebuild was to bring back stays out
                            records[c].note_failure(report.outcome2[c], server_round,
                                                    'gate 2 failed on the rebuilt candidate')
                        else:
                            records[c].record_failure(report.outcome2[c], server_round,
                                                      'gate 2 failed on the rebuilt candidate')

        # ---- candidate version on the fixed check schedule
        if version is not None and len(ledger.entries):
            eligible = eligible_new_classes(ledger, version, known, st.min_version_samples)
            due = [c for c in eligible if m_round >= int(cstate['next_check'].get(str(c), m_round))]
            for c in eligible:
                cstate['next_check'].setdefault(str(c), m_round)
            # A2 readiness: a local candidate freezes the weights it is built
            # with, so it waits until at least A2_READY_SHARE of the class's own validation
            # labels route to the class's region under those weights, on at least
            # min_local_val of them. Shared adoption is exempt and is on its own path.
            ready = []
            for c in due:
                share, n_share = routing_shares(int(c), current_weights, class_of_neuron, feats, ledger,
                                                int(version.number), server_round - st.update_check_interval * 3,
                                                st.min_local_val)
                metrics[f'routing_share_c{c}'] = float(share) if np.isfinite(share) else -1.0
                metrics[f'routing_share_n_c{c}'] = int(n_share)
                if n_share < st.min_local_val or not (np.isfinite(share) and share >= A2_READY_SHARE):
                    metrics[f'routing_not_ready_c{c}'] = 1
                    if int(c) in records:
                        records[int(c)].reason = 'routing not ready'
                    self.client_logger.info(f"Round {server_round} (m={m_round}): local candidate for class {c} waits, "
                                            f"routing not ready: {share:.2f} of {n_share} validation labels in its region")
                    continue
                ready.append(c)
            due = ready
            if due:
                cand = evaluate_candidate(version, due, feats, y, fit_idx, cal_idx, val_idx,
                                          initial_classes, known, ledger, st, source='local')
                gated.append(gated_decision(cand, due, 'local'))
                if cand.gate3_untested:
                    metrics['version_gate3_untested'] = 1     # nothing the version in service flagged is unresolved: the gate has no evidence
                metrics['version_candidate'] = 1
                metrics['version_gate1'] = int(cand.gate1); metrics['version_gate2'] = int(cand.gate2); metrics['version_gate3'] = int(cand.gate3)
                for c in due:            # evidence as counts, so the server can sum them
                    fa, na, fl, nl = cand.g2_counts[c]
                    metrics[f'version_g2_audit_flag_c{c}'] = fa; metrics[f'version_g2_audit_n_c{c}'] = na
                    metrics[f'version_g2_learn_flag_c{c}'] = fl; metrics[f'version_g2_learn_n_c{c}'] = nl
                    metrics[f'version_g2_outcome_c{c}'] = {PASS: 1, FAIL: -1, NOT_EVALUABLE: 0}[cand.outcome2[c].outcome]
                    # the gate decides on reserve and targeted evidence together under one
                    # threshold, and reports the two apart
                    n_res, n_tgt = cand.n_val_source.get(c, (0, 0))
                    metrics[f'version_g2_reserve_n_c{c}'] = int(n_res)
                    metrics[f'version_g2_targeted_n_c{c}'] = int(n_tgt)
                    metrics[f'version_g2_flag_c{c}'] = _metric(cand.flag_new.get(c, float('nan')))
                    metrics[f'version_g2_reserve_flag_c{c}'] = _metric(cand.flag_new_reserve.get(c, float('nan')))
                    metrics[f'version_g2_targeted_flag_c{c}'] = _metric(cand.flag_new_targeted.get(c, float('nan')))
                next_number = store.next_number()      # never active + 1: a rollback would reuse a number
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): candidate version {next_number} for {due} ({cand.source}): "
                    f"gate1 validation fpr {cand.fpr_val:.4f} on {cand.g1_n} ({cand.outcome1.outcome}); "
                    f"gate2 {[f'{c}: {cand.outcome2[c].outcome}' for c in due]} flag {cand.flag_new} = audit {cand.flag_new_audit} + learning {cand.flag_new_learn} "
                    f"on (audit, learning) counts {cand.n_val}; by source (reserve, targeted) "
                    f"counts {cand.n_val_source} flag reserve {cand.flag_new_reserve} targeted {cand.flag_new_targeted}; "
                    f"queue-label flag {cand.flag_queue} (reported only); "
                    f"gate3 retained {cand.retained:.3f} on {cand.unresolved_n} unresolved ({cand.outcome3.outcome})")
                for c in due:
                    cstate['next_check'][str(c)] = m_round + st.update_check_interval
                for c in due:            # every class that did not get in, and what held it
                    why = cand.blocked_by(c)
                    if not why:
                        continue
                    if cand.outcome2[c].outcome == NOT_EVALUABLE and why == 'insufficient validation':
                        records[c].reason = 'insufficient validation'    # waits, not a failure
                        metrics[f'insufficient_validation_c{c}'] = 1
                    elif int(c) in version.known:
                        # a local candidate for a class the version already holds is an
                        # upgrade, as a replacement publication is on the shared path. It did
                        # not pass, so nothing left service: the failure is kept and the class
                        # is not pending, because it goes on being monitored by what it has
                        records[c].note_failure(cand.blocking_outcome(c), server_round,
                                                f'{why} failed on a local replacement')
                        metrics[f'candidate_failed_c{c}'] = 1
                    else:
                        records[c].record_failure(cand.blocking_outcome(c), server_round,
                                                  f'{why} failed on a local candidate')
                        metrics[f'candidate_failed_c{c}'] = 1
                if cand.accepted:
                    # a candidate is refit, so a class the version already held can come back with
                    # different parameters; every class whose reference changed gets a new revision,
                    # and a carried one keeps the source and provenance it had
                    # a takeover is decided by the reference actually leaving service, not by
                    # the operational state: a class recorded shared whose version holds a local
                    # revision after a rebuild has no shared reference to compare against
                    taking_over = [c for c in due if (version.revisions.get(int(c)) is not None
                                                      and version.revisions[int(c)].source == 'shared')]
                    previous = version
                    new_revisions = revisions_for(version, cand.candidate, next_number,
                                                  initial_classes, replaced_local=due)
                    version = make_version(next_number, cand.candidate, current_weights,
                                           dict(class_of_neuron), new_revisions, 'accepted',
                                           inherits=inherits_from(previous, 'accepted', next_number,
                                                                  candidate_decision(cand, due, 'local')))
                    cstate['shadow_version'] = int(previous.number)      # kept for the rest of the run
                    sync_records(records, version, server_round)
                    close_stale_attributions(cstate, int(version.number))
                    # this version supersedes the starting point a pending rebuild recorded, so
                    # an accepted rebuild cannot later install references older than these
                    superseded = reconcile_rebuild(store, cstate.get('rebuild'), version, rejected)
                    if superseded is None:
                        cstate.pop('rebuild', None)
                        cstate.pop('next_check_rebuild', None)
                    else:
                        cstate['rebuild'] = superseded
                    for eid in retire_episodes(episodes, watches,
                                               [r.revision_id for r in new_revisions.values()], server_round):
                        metrics['episode_closed_replaced'] = metrics.get('episode_closed_replaced', 0) + 1
                        self.client_logger.info(f"Round {server_round} (m={m_round}): episode {eid} closed replaced")
                    # where a local reference replaces a shared one: the same local
                    # validation labels under both, side by side. It can be taken only here,
                    # because the shared reference leaves service in this round
                    for c in taking_over:
                        gap = takeover_comparison(c, previous.ref, version.ref, feats, ledger)
                        if gap is None:
                            continue
                        metrics[f'takeover_shared_flag_c{c}'] = float(gap['shared'])
                        metrics[f'takeover_local_flag_c{c}'] = float(gap['local'])
                        metrics[f'takeover_n_c{c}'] = int(gap['n'])
                        self.client_logger.info(
                            f"Round {server_round} (m={m_round}): local takeover for class {c}: "
                            f"{gap['n']} local validation labels flagged {gap['shared']:.3f} under the "
                            f"shared reference and {gap['local']:.3f} under the local one")
                    for c in due:
                        adopt(records[c], 'local', new_revisions[c].revision_id, cand.outcome2[c], server_round)
                    b_idx = backlog.indices()
                    if len(b_idx):
                        b_sc = version.ref.score(feats[b_idx])
                        keep = b_sc >= version.ref.threshold
                        moved = backlog.resolve(b_idx[~keep], b_sc[~keep], server_round, version.number, resolved_path)
                        for i, sc in zip(b_idx[keep].tolist(), b_sc[keep].tolist()):
                            backlog.entries[i] = (float(sc), backlog.entries[i][1], backlog.entries[i][2])
                        backlog.save()
                        metrics['backlog_resolved'] = int(moved)
                    metrics['version_switch'] = 1
                    for c in due:
                        metrics[f'version_switch_c{c}'] = 1
                    metrics['version'] = int(version.number)
                    metrics['backlog'] = int(len(backlog.entries))
                else:
                    metrics['version_pending'] = 1
                    inherits_from(version, 'candidate refused', None,
                                  candidate_decision(cand, due, 'local'))
            elif eligible:
                metrics['version_pending'] = 1

        # ---- A2 gated routing refresh: a class whose reference is in service
        # and whose validation labels the live weights route to its region far better than
        # the frozen weights do gets a candidate with the same references and the live
        # weights. The gates are re-read as a reference consistency check; the routing
        # check they cannot supply is the known classes' own validation rows.
        if version is not None and len(ledger.entries) and version.number >= 0:
            interval = max(1, int(st.update_check_interval))
            check_index = int(m_round) // interval
            last_rebuild = cstate.setdefault('routing_rebuild_check', {})
            next_routing = cstate.setdefault('next_routing_check', {})
            since = server_round - interval * 3
            refresh_version = int(version.number)
            if refresh_version != entry_version:   # a rollback, rebuild or acceptance above
                val_requests = {}                  # changed the routing the requests were read against
            stale = {}
            for c in [int(c) for c in version.known]:          # every class with a reference in service
                if m_round < int(next_routing.get(str(c), m_round)):
                    continue
                next_routing[str(c)] = m_round + interval
                val_requests.pop(int(c), None)     # re-evaluated now; rewritten below if still waiting
                rec = records.get(c)
                if rec is None or rec.state == PENDING:
                    continue
                live, n_live = routing_shares(c, current_weights, class_of_neuron, feats, ledger, int(version.number), since, st.min_local_val)
                frozen, _ = routing_shares(c, version.weights, version.neuron_class, feats, ledger, int(version.number), since, st.min_local_val)
                metrics[f'routing_live_c{c}'] = float(live) if np.isfinite(live) else -1.0
                metrics[f'routing_frozen_c{c}'] = float(frozen) if np.isfinite(frozen) else -1.0
                metrics[f'routing_n_c{c}'] = int(n_live)
                if (n_live >= st.min_local_val and np.isfinite(live) and live >= A2_REFRESH_SHARE
                        and (not np.isfinite(frozen) or live - frozen >= A2_REFRESH_GAIN)):
                    stale[c] = (float(live), float(frozen) if np.isfinite(frozen) else float('nan'), int(n_live))
            if stale:
                metrics['routing_refresh_candidate'] = 1
                for c in stale:
                    metrics[f'routing_refresh_candidate_c{c}'] = 1
                # the affected set first: the bound covers every class whose region the
                # rebuild would change, not only the classes that triggered it
                probe = np.unique(np.concatenate([np.asarray(cal_idx), np.asarray(fit_idx), ledger.indices()]).astype(np.int64))
                detail = affected_regions(version, current_weights, class_of_neuron, feats, probe, st.min_region)
                affected = sorted(int(r) for r, d in detail.items() if d['affected'])
                charged = sorted(set(int(c) for c in version.known if int(c) in affected) | set(stale))
                bound = [c for c in charged if check_index - int(last_rebuild.get(str(c), -10**6)) < A2_REBUILD_EVERY_CHECKS]
                cand = _copy.deepcopy(version.ref)
                report = gate_reference(cand, version, sorted(stale), feats, y, val_idx, known, ledger, st, source='local')
                # the routing check the gates cannot supply: every other class with a
                # reference in service, on its permitted validation evidence, no worse than
                # under the frozen weights, and failing closed below A2_MIN_KNOWN_VAL rows
                others = [int(c) for c in version.known if int(c) not in stale]
                kr_new = known_class_routing(current_weights, class_of_neuron, feats, y, val_idx, others, ledger, initial_classes)
                kr_old = known_class_routing(version.weights, version.neuron_class, feats, y, val_idx, others, ledger, initial_classes)
                regress = a2_regressions(kr_new, kr_old, A2_MIN_KNOWN_VAL, A2_NONREGRESSION)
                # A2 reads reserve and targeted validation evidence jointly, under
                # A2_MIN_KNOWN_VAL, and reports the two apart over the rows it
                # read. An initial class is read on historical validation rows, which carry
                # no acquisition source at all, and is reported as such.
                confirmed_others = [int(c) for c in others
                                    if int(c) not in set(int(k) for k in initial_classes)]
                split = known_class_routing_by_source(current_weights, class_of_neuron, feats,
                                                      ledger, confirmed_others)
                a2_sources = {}
                for c in others:
                    if int(c) not in split:
                        # an initial class is read on historical validation rows, which
                        # carry no acquisition source at all
                        a2_sources[int(c)] = {'historical': int(kr_new[c][1])}
                        continue
                    part = split[int(c)]
                    a2_sources[int(c)] = {
                        'reserve': int(part['reserve']), 'targeted': int(part['targeted']),
                        'reserve_routed': _finite(part['reserve_figure']),
                        'targeted_routed': _finite(part['targeted_figure'])}
                    metrics[f'routing_refresh_val_reserve_c{c}'] = int(part['reserve'])
                    metrics[f'routing_refresh_val_targeted_c{c}'] = int(part['targeted'])
                    metrics[f'routing_refresh_routed_reserve_c{c}'] = _metric(part['reserve_figure'])
                    metrics[f'routing_refresh_routed_targeted_c{c}'] = _metric(part['targeted_figure'])
                gates_ok = (report.outcome1.outcome == PASS and report.outcome3.outcome != FAIL
                            and all(report.outcome2[c].outcome != FAIL for c in stale))
                # `gates_ok` reads gate 2 on the stale classes and the non-regression
                # check reads A2 on the others. They are different evaluations on different
                # rows, so the record keeps a source split for each.
                stale_sources = gate2_source_record(report, sorted(stale))
                for c in sorted(stale):
                    part = stale_sources[str(int(c))]
                    metrics[f'routing_refresh_g2_reserve_n_c{c}'] = int(part['reserve_n'])
                    metrics[f'routing_refresh_g2_targeted_n_c{c}'] = int(part['targeted_n'])
                    metrics[f'routing_refresh_g2_reserve_flag_c{c}'] = _metric(
                        float('nan') if part['reserve_figure'] is None else part['reserve_figure'])
                    metrics[f'routing_refresh_g2_targeted_flag_c{c}'] = _metric(
                        float('nan') if part['targeted_figure'] is None else part['targeted_figure'])
                decision = {'round': int(server_round), 'stale': {str(c): list(v) for c, v in stale.items()},
                            'affected_regions': affected, 'charged_classes': charged, 'bound_holds': bound,
                            'gates_ok': bool(gates_ok), 'regression': regress,
                            'gate2': {str(int(c)): report.outcome2[c].outcome for c in sorted(stale)},
                            'gate2_by_source': stale_sources,
                            'others': {str(c): {'live': kr_new[c][0], 'frozen': kr_old[c][0],
                                                'n': kr_new[c][1], 'by_source': a2_sources[int(c)]}
                                       for c in others}}
                # the refresh's record for the fingerprint: whether the refresh was installed,
                # which the gates alone do not decide, with the regression or the bound as
                # the reason where the gates passed and it was not
                refresh_record = gated_decision(report, sorted(stale), 'refresh')
                installed = bool(gates_ok and not regress and not bound)
                if gates_ok and not installed:
                    refresh_record['blocked_by'] = {str(c): ('routing regression' if regress else 'bound')
                                                    for c in sorted(stale)}
                refresh_record['accepted'] = installed
                if installed:
                    refresh_record['blocked_by'] = {str(c): '' for c in sorted(stale)}
                gated.append(refresh_record)
                if gates_ok and not regress and not bound:
                    inherits = {}
                    for r in version.regions:
                        if int(r) not in affected:
                            inherits[int(r)] = sorted(set([int(version.number)] + list(getattr(version, 'inherits', {}).get(int(r), []))))
                    previous = version
                    version = make_version(store.next_number(), cand, current_weights, dict(class_of_neuron),
                                           dict(previous.revisions), 'accepted as a routing refresh',
                                           gamma=previous.gamma, inherits=inherits)
                    probe_record('refresh', previous, int(version.number), probe, detail, inherits, decision)
                    # the refresh keeps every revision, so no watch is retired by it; a watch
                    # that had already outlived its revision goes here, as at a version change
                    drop_retired_watches(watches, version.revision_ids)
                    val_requests = {}                          # the refresh these waited on is resolved
                    cstate['shadow_version'] = int(previous.number)
                    sync_records(records, version, server_round)
                    close_stale_attributions(cstate, int(version.number))
                    repeat_regions.update(int(r) for r in affected if int(r) != -1)
                    for ep in list(episodes.values()):
                        if ep.open and int(ep.region) in affected:
                            watch = watches.get(int(ep.region)) or RegionWatch(int(ep.region), int(ep.cls), ep.revision_id)
                            close_episode(ep, watch, REPLACED, server_round, reason='routing refresh', revision=ep.revision_id)
                            metrics['episode_closed_replaced'] = metrics.get('episode_closed_replaced', 0) + 1
                    for r in affected:
                        w = watches.get(int(r))
                        if w is not None:
                            w.qualifying = w.clearing = 0
                    for c in charged:                          # every class whose region changed
                        last_rebuild[str(c)] = check_index
                    for c in stale:
                        metrics[f'routing_refresh_c{c}'] = 1
                    metrics['routing_refresh'] = 1
                    metrics['routing_refresh_affected'] = len(affected)
                    metrics['routing_refresh_unaffected'] = len(inherits)
                    metrics['routing_refresh_charged'] = len(charged)
                    metrics['routing_refresh_moved'] = int(sum(d['moved_out'] + d['moved_in'] for d in detail.values()))
                    self.client_logger.info(
                        f"Round {server_round} (m={m_round}): routing refresh for {sorted(stale)} "
                        f"(live, frozen, n) {stale}: affected regions {affected}, unaffected {sorted(inherits)}, "
                        f"charged {charged}, probe {len(probe)} rows, moved {metrics['routing_refresh_moved']}; version {version.number}")
                else:
                    metrics['routing_refresh_failed'] = 1
                    if bound:
                        metrics['routing_refresh_bound'] = 1
                        for c in bound:
                            metrics[f'routing_refresh_bound_c{c}'] = 1
                    if regress:
                        metrics['routing_refresh_regression'] = 1
                    # the classes whose validation evidence is the only thing refusing this
                    # refresh: the gates passed, the bound is clear, every failing class is
                    # short of A2_MIN_KNOWN_VAL rather than routing worse, and none routes
                    # worse. Next round's validation draw asks for them. A measured
                    # regression beside a shortage asks for nothing, because labels would
                    # not lift that refusal. Nothing here accepts a refresh.
                    short = [c for c in regress
                             if kr_new[c][1] < A2_MIN_KNOWN_VAL
                             and (not np.isfinite(kr_new[c][0]) or not np.isfinite(kr_old[c][0])
                                  or kr_new[c][0] >= kr_old[c][0] - A2_NONREGRESSION)]
                    measured = [c for c in regress if c not in short]
                    evidence_only = bool(gates_ok and not bound and short and not measured)
                    if evidence_only:
                        for c in short:
                            metrics[f'routing_refresh_needs_val_c{c}'] = int(kr_new[c][1])
                        for c in stale:
                            val_requests[int(c)] = sorted(int(x) for x in short)
                        self.client_logger.info(
                            f"Round {server_round} (m={m_round}): routing refresh for {sorted(stale)} "
                            f"waits on validation evidence for {short}: "
                            f"{ {c: kr_new[c][1] for c in short} } labels against the {A2_MIN_KNOWN_VAL} "
                            f"the non-regression check needs")
                    decision['needs_validation'] = sorted(short) if evidence_only else []
                    # the map the probe produced, which no version carries: the refusal left
                    # the version in service, and its own inheritance, untouched
                    would_inherit = {int(r): sorted(set([int(version.number)]
                                                        + list(getattr(version, 'inherits', {}).get(int(r), []))))
                                     for r in version.regions if int(r) not in affected}
                    probe_record('refresh refused', version, None, probe, detail, would_inherit, decision)
                    self.client_logger.info(
                        f"Round {server_round} (m={m_round}): routing refresh for {sorted(stale)} not accepted: "
                        f"gate1 {report.outcome1.outcome}, gate3 {report.outcome3.outcome}, "
                        f"gate2 {[report.outcome2[c].outcome for c in sorted(stale)]} on stale "
                        f"evidence by source {stale_sources}, regression {regress} on A2 evidence "
                        f"by source {a2_sources}, bound {bound}")

        # ---- the federation's published references, for classes this client has none for:
        # the shared mean with this client's own tied covariance, the threshold calibrated on
        # this client's own data, and the three gates
        if version is not None and st.arm == 'shared':
            # the shared path keeps its own schedule: a local candidate held for insufficient
            # validation moves the local one, and sharing that key would let it postpone the
            # provisional adoption, which is offered when validation is short
            shared_check = cstate.setdefault('next_check_shared', {})
            offers = shared_candidates(records, version, known, state_dir, rejected,
                                       load_shared_reference,
                                       (cstate.get('rebuild') or {}).get('kept', ()))
            due_shared = [c for c in offers if m_round >= int(shared_check.get(str(c), m_round))]
            for c in offers:
                shared_check.setdefault(str(c), m_round)
            if due_shared:
                mats = {c: offers[c].arrays() for c in due_shared}
                cand = evaluate_candidate(version, due_shared, feats, y, fit_idx, cal_idx, val_idx,
                                          initial_classes, known, ledger, st, source='shared',
                                          shared=mats)
                gated.append(gated_decision(cand, due_shared, 'shared', offers={c: offers[c] for c in due_shared}))
                metrics['shared_candidate'] = 1
                metrics['shared_gate1'] = int(cand.gate1); metrics['shared_gate3'] = int(cand.gate3)
                for c in due_shared:
                    shared_check[str(c)] = m_round + st.update_check_interval
                    metrics[f'shared_g2_outcome_c{c}'] = {PASS: 1, FAIL: -1, NOT_EVALUABLE: 0}[cand.outcome2[c].outcome]
                    n_res, n_tgt = cand.n_val_source.get(c, (0, 0))
                    metrics[f'shared_g2_reserve_n_c{c}'] = int(n_res)
                    metrics[f'shared_g2_targeted_n_c{c}'] = int(n_tgt)
                    metrics[f'shared_g2_reserve_flag_c{c}'] = _metric(cand.flag_new_reserve.get(c, float('nan')))
                    metrics[f'shared_g2_targeted_flag_c{c}'] = _metric(cand.flag_new_targeted.get(c, float('nan')))
                self.client_logger.info(
                    f"Round {server_round} (m={m_round}): shared candidate for {due_shared} from "
                    f"{ {c: (offers[c].n, sorted(offers[c].contributors)) for c in due_shared} }: "
                    f"gate1 {cand.outcome1.outcome} ({cand.fpr_val:.4f} on {cand.g1_n}); "
                    f"gate2 {[f'{c}: {cand.outcome2[c].outcome}' for c in due_shared]} on "
                    f"(reserve, targeted) counts {cand.n_val_source}; "
                    f"gate3 {cand.outcome3.outcome} ({cand.retained:.3f} on {cand.unresolved_n})")
                if cand.accepted:
                    previous = version
                    number = store.next_number()
                    # a candidate refits what it carries, so every class whose parameters moved
                    # takes a new revision, the adopted ones under their publication round and
                    # the carried ones under the source and provenance they already had
                    revisions = revisions_for(version, cand.candidate, number, initial_classes,
                                              replaced_shared={c: offers[c].published_round
                                                               for c in due_shared})
                    version = make_version(number, cand.candidate, current_weights,
                                           dict(class_of_neuron), revisions, 'shared adoption',
                                           inherits=inherits_from(previous, 'shared adoption', number,
                                                                  candidate_decision(cand, due_shared, 'shared')))
                    cstate['shadow_version'] = int(previous.number)
                    for eid in retire_episodes(episodes, watches,
                                               [r.revision_id for r in revisions.values()], server_round):
                        metrics['episode_closed_replaced'] = metrics.get('episode_closed_replaced', 0) + 1
                    for c in due_shared:
                        adopt(records[c], 'shared', revisions[c].revision_id, cand.outcome2[c], server_round)
                    sync_records(records, version, server_round)
                    close_stale_attributions(cstate, int(version.number))
                    superseded = reconcile_rebuild(store, cstate.get('rebuild'), version, rejected)
                    if superseded is None:
                        cstate.pop('rebuild', None)
                        cstate.pop('next_check_rebuild', None)
                    else:
                        cstate['rebuild'] = superseded
                    metrics['shared_adopted'] = len(due_shared)
                    metrics['version'] = int(version.number)
                else:
                    inherits_from(version, 'shared adoption refused', None,
                                  candidate_decision(cand, due_shared, 'shared'))
                    for c in due_shared:
                        why = cand.blocked_by(c)
                        if not why:
                            continue
                        replacement = c in version.known
                        if replacement:
                            # a newer publication that did not pass: the reference the client
                            # already holds stays in service and the class stays as it was
                            records[c].note_failure(cand.blocking_outcome(c), server_round,
                                                    f'{why} on a replacement publication')
                            rejected.append(ReferenceRevision(
                                int(c), 'shared', -1, int(offers[c].published_round)).revision_id)
                            metrics[f'shared_replacement_refused_c{c}'] = 1
                        elif why != 'insufficient validation':
                            records[c].record_failure(cand.blocking_outcome(c), server_round,
                                                      f'{why} failed on a shared candidate')
                        else:
                            records[c].reason = f'{why} on the shared candidate'
                    metrics['shared_pending'] = 1

        # ---- the run ends: an episode still open is unresolved, a terminal outcome that
        # counts against recovery and keeps the block
        if m_round >= stream.monitoring_rounds:
            for episode in [e for e in episodes.values() if e.open]:
                close_episode(episode, watches.get(int(episode.region), None) or
                              RegionWatch(int(episode.region), int(episode.cls), episode.revision_id),
                              UNRESOLVED, server_round, reason='open at the end of the run')
                metrics['episode_closed_unresolved'] = metrics.get('episode_closed_unresolved', 0) + 1

        for cls, record in records.items():
            metrics[f'state_c{cls}'] = {'unaware': 0, 'informed': 1, 'shared_provisional': 2,
                                        'shared_validated': 3, 'local': 4, 'pending': -1}[record.state]
            if blocks_recovery(episodes, cls):
                metrics[f'episode_holds_recovery_c{cls}'] = 1
        # the version in service at the end of the round, after the refresh and after any
        # rollback or adoption: the boundary both recovery figures are measured at.
        # Monitoring reported the same quantities as they stood before
        # the refresh, one round earlier in effect, and the report carries both.
        #
        # The classes and their regions are reported at this boundary as well as at the
        # monitoring one. A rollback later in the round takes a class out of service while
        # monitoring still saw it there, and the fallback can go on supporting the region,
        # so support at this boundary says nothing on its own about whether the class is
        # still monitored.
        if version is not None:
            for c in version.ref.classes:
                metrics[f'post_ref_c{int(c)}'] = 1
                reg_c = named_region(int(c), version)
                if reg_c is not None:
                    metrics[f'post_region_c{int(c)}'] = int(reg_c)
                routing = observed_routing(int(c), version, feats, ledger)
                metrics[f'post_obsroute_n_c{int(c)}'] = int(routing['total'])
                metrics[f'post_obsroute_est_c{int(c)}'] = int(routing['established'])
                for reg, n in routing['counts'].items():
                    metrics[f'post_obsroute_c{int(c)}_r{int(reg)}'] = int(n)
        for region, sup in support_state(version, st.region_cal_target).items():
            key = 'other' if int(region) == -1 else str(int(region))
            metrics[f'post_sup_{key}'] = int(sup['supported'])
            metrics[f'post_prov_{key}'] = int(sup['provisional'])
            metrics[f'post_caln_{key}'] = int(sup['cal_n'])
            metrics[f'post_calflags_{key}'] = int((version.null.get(int(region)) or {}).get('cal_flags', 0))
        # the version persisted at the end of the round, after any rollback, acceptance or
        # adoption, by number and by identity.
        if version is not None:
            metrics['version'] = int(version.number)
            metrics['version_id'] = version.version_id
        # The standing requests, persisted with the version they were read against. A
        # version installed after the refresh section, a shared adoption, invalidates
        # them, and so does the class leaving service. `routing_val_needed` is their
        # union, which the draw side reads; it drops a class that has since reached the
        # evidence, so a satisfied request ends without waiting for the next check.
        if version is None or int(version.number) != refresh_version:
            val_requests = {}
        else:
            in_service = {int(c) for c in version.known}
            val_requests = {c: need for c, need in val_requests.items() if c in in_service}
        cstate['routing_val_requests'] = {str(c): need for c, need in sorted(val_requests.items())}
        cstate['routing_val_requests_version'] = int(version.number) if version is not None else None
        cstate['routing_val_needed'] = sorted(set(c for need in val_requests.values() for c in need))
        cstate['rejected_revisions'] = sorted(set(rejected))
        cstate['repeat_calibration'] = sorted(repeat_regions)
        save_class_records(cstate, records)
        save_watches(cstate, watches)
        save_episodes(cstate, episodes)
        save_sessions(cstate, sessions)
        with open(spath + '.tmp', 'w') as fh:
            json.dump(cstate, fh)
        os.replace(spath + '.tmp', spath)
        # The round's fingerprint, for comparing two runs round by round:
        # what this client took into the round, what it leaves, every file it owns as it
        # stands after the round's last write, and every candidate it gated. Recorded only.
        metrics['fingerprint'] = json.dumps({
            'round': int(server_round), 'm_round': int(m_round), 'incoming': incoming,
            'outgoing': {'artefacts': client_artefacts_digest(state_dir, self.cid),
                         'state': state_digest(cstate),
                         'ledger': ledger_digest(ledger), 'ledger_n': int(len(ledger.entries)),
                         'version': None if version is None else int(version.number),
                         'version_id': None if version is None else version.version_id},
            'candidates': gated}, sort_keys=True)

        # ---- recognition on held-out and validation data, on the received global model before local training
        for c, recall in recognition_recall(current_weights, feats, y, class_of_neuron, heldout,
                                            val_idx, known, initial_classes).items():
            metrics[f'heldout_recall_{c}'] = recall
        # kept for the same reading on the model this client trains this round, taken in
        # `fit` after training and before aggregation
        self._recognition_eval = {'heldout': heldout, 'val_idx': val_idx, 'known': list(known),
                                  'initial': list(initial_classes), 'class_of_neuron': dict(class_of_neuron)}
        # familiarity beside recognition: the same samples through
        # the detector in service rather than through the classifier
        for c, (flag, n) in heldout_flagged(version, feats, y, heldout, val_idx, known,
                                            initial_classes).items():
            metrics[f'heldout_flag_{c}'] = float(flag)
            metrics[f'heldout_n_{c}'] = int(n)

        # ---- training set: the fitting rows plus annotated labels of known classes whose use allows training
        in_learning = [c for c in learning_classes if c in known]
        train_idx, usable = training_indices(ledger, fit_idx, y, known, in_learning, st.new_class_repeat,
                                             server_round=server_round if st.label_release_lag else None,
                                             release_lag=st.label_release_lag)
        if st.label_release_lag or st.post_discovery_budget_per_client:
            trainable = np.isin(ledger.uses(), ['train', 'fit']) & np.isin(ledger.labels(), known)
            metrics['buffer_pending_release'] = int(np.count_nonzero(
                trainable & (ledger.rounds() + st.label_release_lag > server_round)))
            for cls in known:
                metrics[f'train_unique_n_{cls}'] = int(np.count_nonzero(y[np.unique(train_idx)] == cls))
        for c_tr, n_tr in zip(*np.unique(y[train_idx], return_counts=True)):
            metrics[f'train_n_{int(c_tr)}'] = int(n_tr)          # this round's training exposure per class
        y_neurons = np.array([neuron_of[int(c)] for c in y[train_idx]], dtype=np.int64)
        metrics['buffer_historical'] = int(len(fit_idx))
        metrics['buffer_annotated_total'] = int(len(ledger.entries))
        metrics['buffer_annotated_used'] = int(len(usable))
        log_and_print(f"labelled buffer: {len(fit_idx)} historical fitting rows (of {len(hist_idx)}) + {len(usable)} annotated of {len(ledger.entries)} "
                      f"(known classes {known}; repeat {st.new_class_repeat} for {in_learning}); m={m_round} window {len(window_idx)}; "
                      f"backlog {len(backlog.entries)}; version {metrics['version']}; annotation "
                      f"{'open' if annotation_open else 'closed'}",
                      self.client_logger, self.cid, server_round, CLIENT_COLORS)
        return np.asarray(X)[train_idx], y_neurons, metrics

    def get_parameters(self, config: Dict[str, Scalar]):
        """
        Retrieves the parameters of the model.

        Args:
            config (Dict[str, Scalar]): A dictionary containing the configuration parameters.

        """
        return self.model.get_weights()


    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]):
        try:
            server_round = config["server_round"]
            self._annotation_metrics = {}
            
            # Start monitoring at the beginning of fit
            self._start_monitoring()
            
            # Log comprehensive system state at start
            self.client_logger.info(f"=== CLIENT {self.cid} ROUND {server_round} FIT START ===")
            self.system_monitor.log_system_resources(f"Client {self.cid} Round {server_round} fit start: ")
            
            # Check memory pressure before training
            pressure = self.system_monitor.check_memory_pressure()
            if pressure.get('critical'):
                self.client_logger.critical(f"CRITICAL memory pressure detected before training: {pressure['critical']}")
                for msg in pressure['critical']:
                    print(f'{Colours.RED.value}CRITICAL: {msg}{Colours.NORMAL.value}')
            elif pressure.get('warnings'):
                log_and_print(f"Memory pressure warnings before training: {pressure['warnings']}", self.client_logger, self.cid, server_round, WARNING_COLORS)
            
            adaptive_fedavg = config.get("adaptive_fedavg", "False") == "True"
            
            # Update client knowledge state from server configuration
            client_known_threats = config.get("client_known_threats", None)
            server_class_mapping = config.get("class_mapping", None)  # Server sends correct mapping
            
            if client_known_threats is not None:
                # Deserialize knowledge state from server
                if isinstance(client_known_threats, str):
                    client_known_threats = json.loads(client_known_threats)
                
                # Deserialize class_mapping if provided
                if server_class_mapping is not None and isinstance(server_class_mapping, str):
                    server_class_mapping = json.loads(server_class_mapping)
                    # Convert string keys to int (JSON serializes dict keys as strings)
                    server_class_mapping = {int(k): int(v) for k, v in server_class_mapping.items()}
                
                # Reconstruct or update knowledge state
                if self.knowledge_state is None:
                    self.knowledge_state = ClientKnowledgeState(
                        initial_known_classes=client_known_threats,
                        dataset_num_classes=self.dataset_num_classes
                    )
                    # Override with server's mapping if provided
                    if server_class_mapping is not None:
                        self.knowledge_state.class_mapping = server_class_mapping
                else:
                    # Update existing state
                    self.knowledge_state.trained_specific_classes = list(client_known_threats)
                    self.knowledge_state.model_architecture_classes = len(client_known_threats) + 1
                    
                    # Use the server's class_mapping directly rather than recreating it
                    # Recreating via _create_class_mapping() would sort the classes and
                    # assign wrong neuron indices after model expansion.
                    if server_class_mapping is not None:
                        self.knowledge_state.class_mapping = server_class_mapping
                    else:
                        # Fallback when the server sends no mapping
                        self.knowledge_state.class_mapping = self.knowledge_state._create_class_mapping()
                
                log_and_print(f"Updated knowledge state - Known: {self.knowledge_state.trained_specific_classes}, Model classes: {self.knowledge_state.model_architecture_classes}",
                             self.client_logger, self.cid, server_round, SUCCESS_COLORS)

            # Check for model architecture expansion (server may have expanded model)
            model_architecture_classes = config.get("model_architecture_classes", None)
            current_model_classes = self.model.output_shape[-1]
            
            if model_architecture_classes is not None and model_architecture_classes != current_model_classes:
                # Model expansion detected!
                ray_aware_print(f'\n{Colours.MAGENTA.value}{"="*80}{Colours.NORMAL.value}', self.client_logger)
                ray_aware_print(f'{Colours.MAGENTA.value}CLIENT {self.cid}: Receiving expanded model architecture{Colours.NORMAL.value}', self.client_logger)
                ray_aware_print(f'{Colours.CYAN.value}   Old architecture: {current_model_classes} neurons{Colours.NORMAL.value}', self.client_logger)
                ray_aware_print(f'{Colours.CYAN.value}   New architecture: {model_architecture_classes} neurons{Colours.NORMAL.value}', self.client_logger)
                ray_aware_print(f'{Colours.MAGENTA.value}{"="*80}\n{Colours.NORMAL.value}', self.client_logger)
                
                self.client_logger.info(f"Round {server_round}: Client {self.cid} - Model expansion detected")
                self.client_logger.info(f"   Current model: {current_model_classes} neurons")
                self.client_logger.info(f"   Server model: {model_architecture_classes} neurons")
                
                try:
                    # Expand client model to match server architecture
                    num_expansions_needed = model_architecture_classes - current_model_classes
                    
                    for expansion_idx in range(num_expansions_needed):
                        ray_aware_print(f'{Colours.YELLOW.value}Expanding client model ({current_model_classes + expansion_idx} → {current_model_classes + expansion_idx + 1} neurons)...{Colours.NORMAL.value}', self.client_logger)
                        
                        # Use a dummy threat class for expansion (actual class doesn't matter for client)
                        # The server weights will overwrite these anyway
                        dummy_threat_class = 999
                        
                        expanded_model, expansion_result = self.expansion_manager.expand_model_for_new_threat(
                            current_model=self.model,
                            new_threat_class=dummy_threat_class,
                            num_features=self.model.input_shape[1],  # Get from current model
                            learning_rate=config.get('lr', 0.001),
                            strategy="glorot_uniform"
                        )
                        
                        if expansion_result.success:
                            self.model = expanded_model
                            ray_aware_print(f'{Colours.GREEN.value}Client model expanded successfully{Colours.NORMAL.value}', self.client_logger)
                        else:
                            error_msg = f"Client model expansion failed: {expansion_result.error_message}"
                            ray_aware_print(f'{Colours.RED.value}❌ {error_msg}{Colours.NORMAL.value}', self.client_logger)
                            self.client_logger.error(error_msg)
                            raise RuntimeError(error_msg)
                    
                    # Flag that the model was just expanded - the next weight update may have an expected mismatch
                    self.just_expanded_this_round = True
                    
                    self.client_logger.info(f"Round {server_round}: Client {self.cid} - Model expansion complete")
                    self.client_logger.info(f"   Final architecture: {self.model.output_shape[-1]} neurons")
                    
                except Exception as e:
                    error_msg = f"Error during client model expansion: {str(e)}"
                    ray_aware_print(f'{Colours.RED.value}❌ {error_msg}{Colours.NORMAL.value}', self.client_logger)
                    self.client_logger.error(error_msg)
                    import traceback
                    self.client_logger.error(traceback.format_exc())
                    raise

            log_and_print('training model', self.client_logger, self.cid, server_round, CLIENT_COLORS)

            # DEBUG: Check incoming weights
            old_checksum = sum([np.sum(w) for w in parameters])
            old_weight_shapes = [w.shape for w in parameters]
            ray_aware_print(f'{Colours.CYAN.value}[Client {self.cid}] Round {server_round}: Received weights checksum: {old_checksum:.6f}, shapes: {len(old_weight_shapes)}{Colours.NORMAL.value}', self.client_logger)
            
            # Verify weight dimensions match model architecture before setting
            model_weight_shapes = [w.shape for w in self.model.get_weights()]
            weights_compatible = True
            mismatch_details = []

            if len(parameters) != len(model_weight_shapes):
                weights_compatible = False
                mismatch_details.append(f"Layer count - Model has {len(model_weight_shapes)}, received {len(parameters)}")
            else:
                for i, (recv_shape, model_shape) in enumerate(zip(old_weight_shapes, model_weight_shapes)):
                    if recv_shape != model_shape:
                        weights_compatible = False
                        mismatch_details.append(f"Layer {i} shape - Model expects {model_shape}, received {recv_shape}")

            if weights_compatible:
                self.model.set_weights(parameters)
                ray_aware_print(f'{Colours.GREEN.value}Client model weights updated successfully{Colours.NORMAL.value}', self.client_logger)
            else:
                # Check if this is an EXPECTED mismatch due to recent expansion
                # just_expanded_this_round records whether the model was expanded this round
                if hasattr(self, 'just_expanded_this_round') and self.just_expanded_this_round:
                    # EXPECTED: First round after expansion
                    # Client expanded locally, now try to load server's expanded weights
                    ray_aware_print(f'{Colours.CYAN.value}ℹExpected weight mismatch after expansion - retrying{Colours.NORMAL.value}', self.client_logger)
                    
                    # Check if weights NOW match after both expanded
                    model_weight_shapes_after = [w.shape for w in self.model.get_weights()]
                    received_weight_shapes = [w.shape for w in parameters]
                    
                    if len(parameters) == len(model_weight_shapes_after) and \
                       all(r.shape == m.shape for r, m in zip(parameters, self.model.get_weights())):
                        # Weights match now! Use server's expanded weights
                        self.model.set_weights(parameters)
                        ray_aware_print(f'{Colours.GREEN.value}   ✓ Loaded server\'s expanded weights successfully{Colours.NORMAL.value}', self.client_logger)
                        self.client_logger.info(f"Round {server_round}: Loaded server's expanded weights after local expansion")
                    else:
                        # Still don't match - use local weights for this round
                        ray_aware_print(f'{Colours.YELLOW.value}   ⚠ Shapes still don\'t match - using local expanded weights for this round{Colours.NORMAL.value}', self.client_logger)
                        self.client_logger.info(f"Round {server_round}: Weight shapes still mismatched - using local weights")
                        for detail in mismatch_details:
                            self.client_logger.info(f"   {detail}")
                    
                    # Clear flag so future rounds raise errors
                    self.just_expanded_this_round = False
                else:
                    # UNEXPECTED: This should not happen - raise error for debugging
                    error_msg = f"UNEXPECTED weight shape mismatch at round {server_round}"
                    ray_aware_print(f'{Colours.RED.value}❌ {error_msg}{Colours.NORMAL.value}', self.client_logger)
                    for detail in mismatch_details:
                        ray_aware_print(f'   {detail}', self.client_logger)
                        self.client_logger.error(f"   {detail}")
                    self.client_logger.error(f"Round {server_round}: Unexpected architecture mismatch - this indicates a bug")
                    raise ValueError(f"{error_msg}. Details: {'; '.join(mismatch_details)}")
            # Initialise variables to ensure they're always defined
            num_examples_trained_on = 0
            steps_per_epoch = None
            final_training_pipeline = None
            training_dataset_for_round = None
            unbatched_source_dataset = None
            
            # CL variables
            new_classes_for_cl = []
            old_classes_for_cl = []
            should_trigger_cl = False
            class_balancing_active = False  # Server flag for class balancing (SMOTE/weighting) after discovery
            
            # Check whether the server announced new classes (the CL trigger)
            if "new_classes" in config:
                try:
                    new_classes_for_cl = json.loads(config["new_classes"])
                    if new_classes_for_cl:
                        should_trigger_cl = True
                        # Calculate old classes: Current known - New classes
                        if self.knowledge_state:
                            current_known = set(self.knowledge_state.trained_specific_classes)
                            old_classes_for_cl = list(current_known - set(new_classes_for_cl))
                            self.client_logger.info(f"Round {server_round}: CL Triggered by Server - New: {new_classes_for_cl}, Old: {old_classes_for_cl}")
                except Exception as e:
                    self.client_logger.error(f"Round {server_round}: Failed to parse new_classes from config: {e}")

            # Check if server indicates class balancing should be active
            # This flag becomes True after first threat discovery and stays True
            # Enables both SMOTE and class weighting (if configured)
            if "class_balancing_active" in config:
                class_balancing_active = config["class_balancing_active"] == "True"
                if class_balancing_active:
                    self.client_logger.debug(f"Round {server_round}: Class balancing active from server")
            
            # Parse cumulative list of discovered classes for SMOTE targeting
            # All classes discovered after initial training, including earlier rounds
            smote_target_classes = []
            if "smote_target_classes" in config:
                try:
                    smote_target_classes = json.loads(config["smote_target_classes"])
                    self.client_logger.info(f"Round {server_round}: SMOTE target classes from server (cumulative): {smote_target_classes}")
                except Exception as e:
                    self.client_logger.error(f"Round {server_round}: Failed to parse smote_target_classes: {e}")

            # Determine training dataset based on adaptive FedAvg settings
            if adaptive_fedavg:
                # Use adaptive filtering for concept drift scenarios
                def _load_list(key: str) -> Optional[List[int]]:
                    value = config.get(key, None)
                    return json.loads(value) if value else None

                initial_selected_classes = _load_list('initial_selected_classes')
                injection_rounds = _load_list('injection_rounds')
                injection_specific_classes = _load_list('injection_specific_classes')
                all_classes = _load_list('all_classes')

                # Compute global active_classes based on current round
                global_active_classes = set(initial_selected_classes)
                for i in range(len(injection_rounds)):
                    if server_round >= injection_rounds[i]:
                        global_active_classes = set(injection_specific_classes[i])

                    # Log the round in which the active dataset changes.
                    if server_round == injection_rounds[i]:
                        log_and_print(f'GLOBAL INJECTION: {global_active_classes}', self.client_logger, self.cid, server_round, CLIENT_COLORS)

                # The aligned supervised reference knows every label from the outset: its
                # schedule is every class from round 1, whatever the initial classes its
                # roles are built from, so it trains on every class and not only the initial
                # ones
                if json.loads(str(config.get('reference_cfg', '{}')) or '{}').get('enabled', False):
                    global_active_classes = set(int(c) for c in (all_classes or []))
                    if server_round == 1:
                        log_and_print(f'aligned supervised reference: every class active from round 1 {sorted(global_active_classes)}',
                                      self.client_logger, self.cid, server_round, CLIENT_COLORS)

                # Partition-aware injection: intersect with client's local classes
                injection_mode = config.get('injection_mode', 'all_clients')
                if injection_mode == 'partition_aware':
                    # Get this client's available classes from server-sent distribution
                    client_class_dist_json = config.get('client_class_distribution', None)
                    if client_class_dist_json:
                        client_class_dist = json.loads(client_class_dist_json)
                        my_classes = set(client_class_dist.get(str(self.cid), []))
                        
                        # Effective active_classes = what's globally available ∩ what I have
                        active_classes = global_active_classes & my_classes
                        
                        # Always log in partition_aware mode to confirm it's working
                        if active_classes != global_active_classes:
                            log_and_print(f'PARTITION-AWARE: global={sorted(global_active_classes)} ∩ local={sorted(my_classes)} → effective={sorted(active_classes)}', 
                                        self.client_logger, self.cid, server_round, WARNING_COLORS)
                        else:
                            log_and_print(f'PARTITION-AWARE: global={sorted(global_active_classes)} ∩ local={sorted(my_classes)} → no reduction', 
                                        self.client_logger, self.cid, server_round, SUCCESS_COLORS)
                    else:
                        # Fallback if distribution not sent
                        active_classes = global_active_classes
                        log_and_print(f'partition_aware mode but no client_class_distribution - using global', 
                                    self.client_logger, self.cid, server_round, WARNING_COLORS)
                else:
                    # all_clients mode: use global active_classes as-is
                    active_classes = global_active_classes
                
                log_and_print(f'training with active classes: {active_classes}', self.client_logger, self.cid, server_round, CLIENT_COLORS)

                # Oracle-free training. Under 'exclude', traffic of classes that have
                # arrived but have not been confirmed is kept out of supervised training:
                # it has no labels, so nothing can be learned from it. The 'other_label'
                # policy trains those samples as neuron 0 using their dataset labels, which
                # tells the model which traffic is unknown before the detector notices it.
                schedule_active_classes = set(int(c) for c in active_classes)   # as injected, before any exclusion
                unlabelled_policy = str(config.get('unlabelled_policy', 'other_label'))
                if unlabelled_policy == 'exclude' and self.knowledge_state is not None:
                    known_now = set(self.knowledge_state.trained_specific_classes)
                    excluded = sorted(set(active_classes) - known_now)
                    active_classes = set(active_classes) & known_now
                    if excluded:
                        log_and_print(f'unlabelled_policy=exclude: withholding unconfirmed classes {excluded} from training; training on {sorted(active_classes)}',
                                      self.client_logger, self.cid, server_round, WARNING_COLORS)
                    else:
                        self.client_logger.info(f"Round {server_round}: unlabelled_policy=exclude: no unconfirmed classes present")
                
                annotation_enabled = str(config.get('annotation_enabled', 'False')) == 'True'
                if annotation_enabled:
                    # Label-availability path: train on historical labels plus annotated samples only; score arriving
                    # traffic; return window statistics and annotation counts to the server.
                    X_tr, y_tr, self._annotation_metrics = self._annotation_round(config, server_round, schedule_active_classes)
                    if len(y_tr) == 0:
                        log_and_print('labelled buffer is empty. Skipping training.', self.client_logger, self.cid, server_round, ERROR_COLORS)
                        return self.get_parameters({}), 0, dict(self._annotation_metrics)
                    training_dataset_for_round = tf.data.Dataset.from_tensor_slices((X_tr, y_tr.astype(np.int32)))
                    num_examples_trained_on = int(len(y_tr))
                    steps_per_epoch = max(1, (num_examples_trained_on + 32 - 1) // 32)
                    final_training_pipeline = (training_dataset_for_round
                                               .shuffle(min(num_examples_trained_on, 100_000), seed=int(self.random_seed) + int(self.cid))
                                               .batch(32, drop_remainder=False)
                                               .prefetch(tf.data.AUTOTUNE)
                                               .repeat(int(config.get('local_epochs', 1))))
                # Optimisation: when all classes are active, skip expensive filtering
                elif all_classes is not None and set(active_classes) == set(all_classes):
                    log_and_print('all classes active - applying label remapping', self.client_logger, self.cid, server_round, SUCCESS_COLORS)
                    
                    # Label remapping is necessary because:
                    # 1. Model has N+1 neurons (known_classes + "other") e.g., [class_0, class_1, other]
                    # 2. Dataset may have more classes active than model can represent
                    # 3. Unknown classes (not yet discovered) must be mapped to "other" neuron
                    # 
                    # Example: Model has 3 neurons [threat_1, threat_2, other]
                    #          Dataset has classes [0, 1, 2, 3, 4, 5, 6, 7] active
                    #          Known mapping: threat_1→4, threat_2→5
                    #          Classes 0,1,2,3,6,7 → "other" neuron (index 2)
                    #          Classes 4,5 → threat_1, threat_2 (indices 0,1)
                    
                    # Unbatch, remap, rebatch. An aligned supervised reference run trains on
                    # its declared pool of rows instead of the whole partition
                    unbatched_dataset = self._reference_pool_dataset(config, server_round)
                    
                    # Apply realistic label remapping based on known threats
                    if self.knowledge_state is not None:
                        remapped_dataset = self._process_training_data_realistically(
                            unbatched_dataset, server_round
                        )
                    else:
                        remapped_dataset = unbatched_dataset
                    
                    # Apply SMOTE if enabled (post-discovery balancing)
                    # After remapping, labels are model neurons (1,2,3,4...), not dataset classes (0,1,2,7...)
                    # Convert trained_specific_classes (dataset) to model neurons for SMOTE filtering
                    if self.knowledge_state:
                        model_neurons_for_smote = [
                            self.knowledge_state.get_model_class(dc) 
                            for dc in self.knowledge_state.trained_specific_classes
                        ]
                    else:
                        model_neurons_for_smote = []
                    training_dataset_for_round, smote_result = self._apply_smote_to_dataset(
                        remapped_dataset, model_neurons_for_smote, server_round, smote_target_classes,
                        class_balancing_active=class_balancing_active
                    )

                    # smote_result: -1 = SMOTE skipped, 0 = empty, >0 = SMOTE applied with this many samples
                    if smote_result == 0:
                        log_and_print('No data available after SMOTE processing. Skipping training.', self.client_logger, self.cid, server_round, ERROR_COLORS)
                        return self.get_parameters({}), 0, {}
                    
                    # If SMOTE was skipped (-1), the dataset size is estimated
                    if smote_result < 0:
                        # SMOTE skipped - estimate dataset size
                        num_examples_trained_on = self.train_size
                    else:
                        # SMOTE applied - use the returned count
                        num_examples_trained_on = smote_result

                    # Create training pipeline
                    final_training_pipeline = (training_dataset_for_round
                                             .batch(32, drop_remainder=False)
                                             .prefetch(tf.data.AUTOTUNE)
                                             .repeat(int(config.get('local_epochs', 1))))
                    
                    steps_per_epoch = max(1, (num_examples_trained_on + 32 - 1) // 32)
                    
                else:
                    # Filtering for partial class sets
                    unbatched_source_dataset = self.train_tf_dataset.unbatch()
                    active_classes_tensor = tf.constant(list(active_classes), dtype=tf.int64)
                    
                    log_and_print(f'filtering dataset for active classes: {active_classes_tensor.numpy()}', self.client_logger, self.cid, server_round, CLIENT_COLORS)
                    
                    # Apply filtering
                    filtered_dataset = unbatched_source_dataset.filter(
                        lambda x, y: tf.reduce_any(tf.equal(y, active_classes_tensor))
                    )
                    
                    # Apply realistic label remapping if knowledge state is available
                    if self.knowledge_state is not None:
                        filtered_dataset = self._process_training_data_realistically(
                            filtered_dataset, server_round
                        )
                    
                    # Apply SMOTE if enabled (post-discovery balancing)
                    # After remapping, labels are model neurons (1,2,3,4...), not dataset classes (0,1,2,7...)
                    # Convert trained_specific_classes (dataset) to model neurons for SMOTE filtering
                    if self.knowledge_state:
                        model_neurons_for_smote = [
                            self.knowledge_state.get_model_class(dc) 
                            for dc in self.knowledge_state.trained_specific_classes
                        ]
                    else:
                        model_neurons_for_smote = []
                    training_dataset_for_round, smote_count = self._apply_smote_to_dataset(
                        filtered_dataset, model_neurons_for_smote, server_round, smote_target_classes,
                        class_balancing_active=class_balancing_active
                    )
                    
                    # smote_count: -2 = SMOTE disabled, -1 = SMOTE skipped (post_discovery), 0 = empty, >0 = SMOTE applied
                    if smote_count == 0:
                        log_and_print('SMOTE returned 0 samples - dataset may be empty. Skipping training.', self.client_logger, self.cid, server_round, ERROR_COLORS)
                        return self.get_parameters({}), 0, {}
                    
                    # If SMOTE was actually applied (count > 0), use it; otherwise estimate
                    if smote_count > 0:
                        estimated_examples = smote_count
                        log_and_print(f'SMOTE applied - using balanced count: {estimated_examples}', self.client_logger, self.cid, server_round, SUCCESS_COLORS)
                    else:
                        # SMOTE disabled (smote_count == -2) or skipped in post_discovery mode (smote_count == -1)
                        # Estimate the count instead of counting exactly, for speed
                        # Exact counting on filtered datasets is O(n) and very slow (35+ min for 600k samples)
                        # Use actual CICIoT2023 class distribution for accurate estimation
                        
                        # CICIoT2023 class distribution, measured on training_data_10_pct.pkl
                        # (proportions are identical in the 5% pickle).
                        
                        # Detect which class mapping variant is being used based on all_classes length
                        num_total_classes = len(all_classes) if all_classes else 8
                    
                        if num_total_classes == 2:
                            # Binary classification: class_mapping_2
                            #   0: Benign, 1: All attacks (DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce)
                            CLASS_DISTRIBUTION = {
                                0: 0.023520,   # Benign: 2.352%
                                1: 0.976480    # All attacks: 97.648%
                            }
                        elif num_total_classes == 8:
                            # 8-class mapping: class_mapping_8
                            #   0: Benign, 1: DDoS, 2: Mirai, 3: Recon, 4: Spoofing, 5: Web, 6: BruteForce, 7: DoS
                            CLASS_DISTRIBUTION = {
                                0: 0.023520,   # Benign: 2.352%
                                1: 0.727951,   # DDoS: 72.795%
                                2: 0.056414,   # Mirai: 5.641%
                                3: 0.007591,   # Recon: 0.759%
                                4: 0.010419,   # Spoofing: 1.042%
                                5: 0.000534,   # Web-based: 0.053%
                                6: 0.000277,   # BruteForce: 0.028%
                                7: 0.173293    # DoS: 17.329%
                            }
                        elif num_total_classes == 34:
                            # 34-class mapping: class_mapping_34 (33 attacks + benign)
                            # Per-variant shares, not an even split of the group total.
                            CLASS_DISTRIBUTION = {
                                # Benign (0): 2.352% of traffic
                                0: 0.023520,   # BenignTraffic: 2.352%
                                # DDoS (1-12): 72.795% of traffic
                                1: 0.086643,   # DDoS-RSTFINFlood: 8.664%
                                2: 0.087680,   # DDoS-PSHACK_Flood: 8.768%
                                3: 0.086896,   # DDoS-SYN_Flood: 8.690%
                                4: 0.115991,   # DDoS-UDP_Flood: 11.599%
                                5: 0.096336,   # DDoS-TCP_Flood: 9.634%
                                6: 0.154231,   # DDoS-ICMP_Flood: 15.423%
                                7: 0.077106,   # DDoS-SynonymousIP_Flood: 7.711%
                                8: 0.006118,   # DDoS-ACK_Fragmentation: 0.612%
                                9: 0.006158,   # DDoS-UDP_Fragmentation: 0.616%
                                10: 0.009678,   # DDoS-ICMP_Fragmentation: 0.968%
                                11: 0.000499,   # DDoS-SlowLoris: 0.050%
                                12: 0.000615,   # DDoS-HTTP_Flood: 0.061%
                                # DoS (13-16): 17.329% of traffic
                                13: 0.071095,   # DoS-UDP_Flood: 7.109%
                                14: 0.043442,   # DoS-SYN_Flood: 4.344%
                                15: 0.057213,   # DoS-TCP_Flood: 5.721%
                                16: 0.001544,   # DoS-HTTP_Flood: 0.154%
                                # Mirai (17-19): 5.641% of traffic
                                17: 0.021233,   # Mirai-greeth_flood: 2.123%
                                18: 0.016109,   # Mirai-greip_flood: 1.611%
                                19: 0.019072,   # Mirai-udpplain: 1.907%
                                # Recon (20-24): 0.759% of traffic
                                20: 0.000048,   # Recon-PingSweep: 0.005%
                                21: 0.002106,   # Recon-OSScan: 0.211%
                                22: 0.001757,   # Recon-PortScan: 0.176%
                                23: 0.000802,   # VulnerabilityScan: 0.080%
                                24: 0.002878,   # Recon-HostDiscovery: 0.288%
                                # Spoofing (25-26): 1.042% of traffic
                                25: 0.003827,   # DNS_Spoofing: 0.383%
                                26: 0.006592,   # MITM-ArpSpoofing: 0.659%
                                # Web (27-32): 0.053% of traffic
                                27: 0.000127,   # BrowserHijacking: 0.013%
                                28: 0.000069,   # Backdoor_Malware: 0.007%
                                29: 0.000082,   # XSS: 0.008%
                                30: 0.000027,   # Uploading_Attack: 0.003%
                                31: 0.000113,   # SqlInjection: 0.011%
                                32: 0.000117,   # CommandInjection: 0.012%
                                # BruteForce (33): 0.028% of traffic
                                33: 0.000277   # DictionaryBruteForce: 0.028%
                            }
                        else:
                            # Unknown variant - fall back to uniform distribution
                            CLASS_DISTRIBUTION = {cls: 1.0 / num_total_classes for cls in range(num_total_classes)}
                        
                        if all_classes is not None and len(all_classes) > 0:
                            # Calculate proportion based on actual class distribution
                            proportion = sum(CLASS_DISTRIBUTION.get(cls, 0) for cls in active_classes)
                            
                            # Apply 90% conservative factor to avoid overestimation
                            conservative_proportion = proportion * 0.90
                            estimated_examples = int(self.train_size * conservative_proportion)
                            
                            log_and_print(f'estimated {estimated_examples} examples (actual: {proportion:.2%}, conservative: {conservative_proportion:.2%})', self.client_logger, self.cid, server_round, CLIENT_COLORS)
                        else:
                            # Fallback to train_size
                            estimated_examples = self.train_size
                            log_and_print(f'using train_size estimate: {estimated_examples}', self.client_logger, self.cid, server_round, CLIENT_COLORS)
                    
                    if estimated_examples == 0:
                        log_and_print('has no data to train on after filtering. Skipping training.', self.client_logger, self.cid, server_round, ERROR_COLORS)
                        return self.get_parameters({}), 0, {}
                    
                    # Create training pipeline - batching must happen BEFORE repeat to avoid issues
                    batched_dataset = training_dataset_for_round.batch(32, drop_remainder=False)
                    
                    # Count the actual batched dataset to get accurate step count
                    # This is much faster than counting unbatched (counts batches, not samples)
                    try:
                        actual_batches = sum(1 for _ in batched_dataset)
                        if actual_batches == 0:
                            log_and_print('Dataset is empty (0 batches). Skipping training.', self.client_logger, self.cid, server_round, ERROR_COLORS)
                            return self.get_parameters({}), 0, {}
                        num_examples_trained_on = estimated_examples  # For logging
                        log_and_print(f'found {actual_batches} batches in filtered dataset', self.client_logger, self.cid, server_round, CLIENT_COLORS)
                        steps_per_epoch = max(1, actual_batches)
                    except Exception as e:
                        # Fallback: use conservative estimate (80% of estimated to avoid overrun)
                        log_and_print(f'Could not count batches: {e}, using conservative estimate', self.client_logger, self.cid, server_round, WARNING_COLORS)
                        num_examples_trained_on = estimated_examples
                        conservative_estimate = int(estimated_examples * 0.8)
                        steps_per_epoch = max(1, (conservative_estimate + 32 - 1) // 32)
                        log_and_print(f'using conservative steps_per_epoch: {steps_per_epoch}', self.client_logger, self.cid, server_round, CLIENT_COLORS)
                    
                    # Now apply repeat and prefetch
                    final_training_pipeline = (batched_dataset
                                             .prefetch(tf.data.AUTOTUNE)
                                             .repeat(int(config.get('local_epochs', 1))))
                
            else:
                # Standard FedAvg path - no filtering
                log_and_print('FedAvg training with all classes', self.client_logger, self.cid, server_round, CLIENT_COLORS)
                
                # Use existing batched dataset directly
                final_training_pipeline = self.train_tf_dataset.repeat(int(config.get('local_epochs', 1)))
                num_examples_trained_on = self.train_size
                steps_per_epoch = None  # Let TensorFlow calculate
            
            log_and_print(f'found {num_examples_trained_on} examples for training.', self.client_logger, self.cid, server_round, CLIENT_COLORS)
            
            # Log system resources before training
            self.system_monitor.log_system_resources(f"Client {self.cid} Round {server_round} pre-training: ")
            
            # Train the model - log and print
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f'{now} {Colours.YELLOW.value}Round {Colours.BLUE.value}{server_round}{Colours.YELLOW.value}: Client {Colours.BLUE.value}{self.cid}{Colours.YELLOW.value} Performing model fit. {Colours.NORMAL.value}')
            self.client_logger.info(f"Round {server_round}: Client {self.cid} Performing model fit")
            sys.stdout.flush()  # Force output to terminal
            
            self.client_logger.info(f"Round {server_round}: Client {self.cid} starting model.fit() with {num_examples_trained_on} examples")
            fit_start_time = time.time()
            fit_success = False  # Track if fit completed successfully
            
            try:             
                # Force garbage collection before training
                self.system_monitor.force_garbage_collection()
                
                # CONTINUAL LEARNING LOGIC
                cl_executed = False
                if adaptive_fedavg and should_trigger_cl and self.cl_manager and new_classes_for_cl:
                    try:
                        self.client_logger.info(f"Round {server_round}: Triggering Continual Learning for new classes {new_classes_for_cl}")
                        
                        # Prepare datasets for CL - use numpy materialisation to avoid Ray/TF issues
                        # so that the data is concrete before the continual-learning loop
                        
                        # Extract old class data from numpy arrays (more reliable in Ray)
                        old_X_list = []
                        old_y_list = []
                        new_X_list = []
                        new_y_list = []
                        
                        # Use the raw training data - create fresh copy to avoid TF state issues in Ray
                        # Use numpy arrays directly instead of TF dataset iteration
                        try:
                            # Get raw numpy data from the original dataset
                            # Dataset is already batched, so unbatch first then rebatch into one chunk
                            self.client_logger.debug(f"Round {server_round}: Extracting CL data from TF dataset")
                            unbatched_for_cl = self.train_tf_dataset.unbatch()
                            full_batch = list(unbatched_for_cl.batch(100000).take(1))[0]
                            X_train = full_batch[0].numpy()
                            y_train = full_batch[1].numpy()
                        except Exception as batch_error:
                            self.client_logger.warning(f"Round {server_round}: CL batch extraction failed: {batch_error}, skipping CL")
                            raise batch_error
                        
                        # Filter by class using numpy (no TF iteration needed)
                        old_classes_set = set(old_classes_for_cl)
                        # Use the server-provided new_classes_for_cl directly
                        # This is the authoritative list of newly discovered classes for CL
                        new_classes_set = set(new_classes_for_cl)
                        
                        self.client_logger.info(f"Round {server_round}: CL filtering - old_classes={old_classes_set}, new_classes={new_classes_set}")
                        
                        sample_limit = 10000  # Limit samples for CL to avoid memory issues
                        
                        # Use numpy boolean indexing instead of TF iteration
                        try:
                            # Filter for old classes
                            old_mask = np.isin(y_train, list(old_classes_set))
                            old_indices = np.where(old_mask)[0][:sample_limit]
                            old_X_list = X_train[old_indices].tolist() if len(old_indices) > 0 else []
                            old_y_list = y_train[old_indices].tolist() if len(old_indices) > 0 else []
                            old_count = len(old_indices)
                            
                            # Filter for new classes  
                            new_mask = np.isin(y_train, list(new_classes_set))
                            new_indices = np.where(new_mask)[0][:sample_limit]
                            new_X_list = X_train[new_indices].tolist() if len(new_indices) > 0 else []
                            new_y_list = y_train[new_indices].tolist() if len(new_indices) > 0 else []
                            new_count = len(new_indices)
                        except Exception as extract_error:
                            log_and_print(f"CL data extraction failed: {extract_error}", self.client_logger, self.cid, server_round, ERROR_COLORS)
                            raise extract_error
                        
                        self.client_logger.info(f"Round {server_round}: CL data extracted - Old: {old_count}, New: {new_count}")
                        
                        if old_count > 0 and new_count > 0:
                            # Convert to numpy arrays
                            old_X = np.array(old_X_list)
                            old_y = np.array(old_y_list)
                            new_X = np.array(new_X_list)
                            new_y = np.array(new_y_list)
                            
                            # Apply label remapping if needed
                            if self.knowledge_state is not None:
                                mapping = self.knowledge_state.class_mapping
                                old_y = np.array([mapping.get(int(y), 0) for y in old_y])
                                new_y = np.array([mapping.get(int(y), 0) for y in new_y])
                            
                            # Create TF datasets from numpy (materialised data)
                            old_data_batched = tf.data.Dataset.from_tensor_slices(
                                (old_X.astype(np.float32), old_y.astype(np.int32))
                            ).batch(32).prefetch(tf.data.AUTOTUNE)
                            
                            new_data_batched = tf.data.Dataset.from_tensor_slices(
                                (new_X.astype(np.float32), new_y.astype(np.int32))
                            ).batch(32).prefetch(tf.data.AUTOTUNE)
                            
                            # Execute CL
                            adaptation_result = self.cl_manager.handle_concept_drift(
                                self.model, 
                                old_data_batched, 
                                new_data_batched, 
                                new_classes_for_cl
                            )
                            
                            cl_executed = True
                            log_and_print(f'Continual Learning adaptation complete.', self.client_logger, self.cid, server_round, SUCCESS_COLORS)
                        else:
                            log_and_print(f'Insufficient data for CL (Old: {old_count}, New: {new_count}) - skipping CL', self.client_logger, self.cid, server_round, WARNING_COLORS)
                        
                    except Exception as cl_error:
                        self.client_logger.error(f"Continual Learning failed: {cl_error}")
                        log_and_print(f'Continual Learning failed, falling back to standard fit: {cl_error}', self.client_logger, self.cid, server_round, ERROR_COLORS)
                        import traceback
                        self.client_logger.error(traceback.format_exc())
                        # Fallback to standard fit
                
                if not cl_executed:
                    # Compute class weights if enabled and post-discovery. Classes not yet
                    # discovered have no labels to balance, so class weighting only applies
                    # after threat discovery (same as SMOTE)
                    class_weight_dict = None
                    if self.class_weighting_config.enabled and class_balancing_active:
                        # class_balancing_active = True means server has discovered new threats
                        # so labels for the new class exist and weighting can be applied
                        if self.knowledge_state and self.knowledge_state.trained_specific_classes:
                            # Get model neuron classes (the actual output labels)
                            model_classes = [
                                self.knowledge_state.get_model_class(dc)
                                for dc in self.knowledge_state.trained_specific_classes
                            ]
                            # Use CICIoT2023 class distribution for weighting
                            # This avoids expensive iteration over the dataset.
                            # 8-class indices, scaled to ~817,794 training samples per
                            # client. Only the ratios matter to the weight formula below.
                            # Shares as in CLASS_DISTRIBUTION above.
                            # NOTE: 34-class datasets are not covered here; every index
                            # above 7 falls through to the 1000 default.
                            CLASS_SAMPLE_COUNTS = {
                                0: 19235,   # Benign ~2.352%
                                1: 595312,  # DDoS ~72.795%
                                2: 46135,   # Mirai ~5.641%
                                3: 6208,    # Recon ~0.759%
                                4: 8521,    # Spoofing ~1.042%
                                5: 437,     # Web ~0.053%
                                6: 227,     # BruteForce ~0.028%
                                7: 141721   # DoS ~17.329%
                            }
                            total_samples = sum(CLASS_SAMPLE_COUNTS.get(dc, 1000) for dc in self.knowledge_state.trained_specific_classes)
                            n_classes = len(model_classes)
                            
                            class_weight_dict = {}
                            for dc in self.knowledge_state.trained_specific_classes:
                                model_neuron = self.knowledge_state.get_model_class(dc)
                                count = CLASS_SAMPLE_COUNTS.get(dc, 1000)
                                if self.class_weighting_config.strategy == 'balanced':
                                    weight = total_samples / (n_classes * count)
                                else:  # sqrt_balanced
                                    weight = np.sqrt(total_samples / (n_classes * count))
                                class_weight_dict[model_neuron] = weight
                            
                            log_and_print(f'Class weights computed ({self.class_weighting_config.strategy}): {class_weight_dict}', self.client_logger, self.cid, server_round, CLIENT_COLORS)
                    
                    # Retry logic for transient TensorFlow/Ray errors (SystemError, internal function errors)
                    max_fit_retries = 2
                    fit_success = False
                    last_fit_error = None
                    
                    for fit_attempt in range(max_fit_retries + 1):
                        try:
                            if fit_attempt > 0:
                                log_and_print(f'model.fit() retry attempt {fit_attempt}/{max_fit_retries}...', self.client_logger, self.cid, server_round, WARNING_COLORS)
                                # Force garbage collection before retry
                                import gc
                                gc.collect()
                                # Small delay to let resources settle
                                time.sleep(0.5)
                                # Reload server weights to ensure clean state
                                self.model.set_weights(parameters)
                            
                            if steps_per_epoch:
                                self.client_logger.info(f"Round {server_round}: Client {self.cid} calling model.fit() with steps_per_epoch={steps_per_epoch}")
                                self.model.fit(final_training_pipeline, epochs=config.get('local_epochs'), steps_per_epoch=steps_per_epoch, verbose=2, class_weight=class_weight_dict)
                            else:
                                self.client_logger.info(f"Round {server_round}: Client {self.cid} calling model.fit() with auto steps")
                                self.model.fit(final_training_pipeline, epochs=config.get('local_epochs'), verbose=2, class_weight=class_weight_dict)
                            
                            fit_success = True
                            if fit_attempt > 0:
                                log_and_print(f'model.fit() succeeded on retry attempt {fit_attempt}', self.client_logger, self.cid, server_round, SUCCESS_COLORS)
                            break  # Success, exit retry loop
                            
                        except SystemError as se:
                            # This is a known transient error in TensorFlow/Ray: "bad argument to internal function"
                            last_fit_error = se
                            self.client_logger.warning(f"Round {server_round}: Client {self.cid} model.fit() SystemError (attempt {fit_attempt + 1}/{max_fit_retries + 1}): {se}")
                            if fit_attempt < max_fit_retries:
                                continue  # Retry
                            else:
                                raise  # Re-raise on final attempt to be caught by outer handler
                else:
                    # CL was executed successfully
                    fit_success = True
                    
                if fit_success:
                    fit_duration = time.time() - fit_start_time
                    log_and_print(f'model.fit() completed successfully in {fit_duration:.2f}s', self.client_logger, self.cid, server_round, SUCCESS_COLORS)
                
            except Exception as fit_error:
                fit_duration = time.time() - fit_start_time
                log_and_print(f'model.fit() FAILED after {fit_duration:.2f}s: {fit_error}', self.client_logger, self.cid, server_round, ERROR_COLORS)
                
                # Log system resources at failure
                self.system_monitor.log_system_resources(f"Client {self.cid} Round {server_round} FIT FAILED: ")
                
                import traceback
                traceback.print_exc()
                # Do not re-raise: one client losing a round must not end the run.
                #
                # The weights in this client are UNCHANGED, and num_examples is the weight
                # FedAvg averages by. Zero examples are reported, so Flower's weighted mean
                # gives this client no influence over a round it did not train in.
                num_examples_trained_on = 0

            # Log system resources after training
            self.system_monitor.log_system_resources(f"Client {self.cid} Round {server_round} post-training: ")

            if fit_success:
                log_and_print(f'training complete. Trained on {num_examples_trained_on} examples.', self.client_logger, self.cid, server_round, CLIENT_COLORS)
            else:
                log_and_print(f'training FAILED; reporting 0 examples so this round aggregates without this client', self.client_logger, self.cid, server_round, ERROR_COLORS)

            # Memory cleanup
            try:
                if adaptive_fedavg and 'training_dataset_for_round' in locals() and training_dataset_for_round is not None:
                    del training_dataset_for_round
                if 'unbatched_source_dataset' in locals() and unbatched_source_dataset is not None:
                    del unbatched_source_dataset
                if final_training_pipeline is not None:
                    del final_training_pipeline
                
                # Force garbage collection
                gc_result = self.system_monitor.force_garbage_collection()                
            except Exception as cleanup_error:
                self.client_logger.warning(f'Round {server_round}: Client {self.cid} memory cleanup failed: {cleanup_error}')
                # Don't fail the whole method due to cleanup issues
            
            # Log final system resources
            self.system_monitor.log_system_resources(f"Client {self.cid} Round {server_round} fit end: ")

            # Prepare return values with strict type checking
            try:
                params = self.get_parameters({})
                                
                # Validate params (should be NDArrays - list of numpy arrays)
                if not isinstance(params, list):
                    self.client_logger.error(f'Round {server_round}: Client {self.cid} params is not a list: {type(params)}')
                    params = []
                
                # Validate num_examples_trained_on (should be int)
                if not isinstance(num_examples_trained_on, int):
                    self.client_logger.warning(f'Round {server_round}: Client {self.cid} converting num_examples from {type(num_examples_trained_on)} to int')
                    try:
                        num_examples_trained_on = int(num_examples_trained_on)
                    except (ValueError, TypeError):
                        self.client_logger.error(f'Round {server_round}: Client {self.cid} could not convert num_examples to int, using 0')
                        num_examples_trained_on = 0
                
                # Ensure num_examples is non-negative
                if num_examples_trained_on < 0:
                    self.client_logger.warning(f'Round {server_round}: Client {self.cid} num_examples was negative ({num_examples_trained_on}), setting to 0')
                    num_examples_trained_on = 0
                
                # the held-out recognition read again on the model this client has just
                # trained, before aggregation: with the reading on the received model
                # (`heldout_recall_<c>`, before local fitting) and next round's received
                # model (after aggregation) this gives recognition before fitting, after
                # fitting and after aggregation
                ev = getattr(self, '_recognition_eval', None)
                if ev is not None and num_examples_trained_on > 0:
                    try:
                        from lifecycle import recognition_recall
                        feats_all = np.asarray(self.X_all).reshape(len(self.y_all), -1)
                        for c_ev, recall in recognition_recall(self.model.get_weights(), feats_all, self.y_all,
                                                               ev['class_of_neuron'], ev['heldout'], ev['val_idx'],
                                                               ev['known'], ev['initial']).items():
                            self._annotation_metrics[f'heldout_recall_fit_{c_ev}'] = float(recall)
                    except Exception as ev_error:
                        self.client_logger.warning(f'Round {server_round}: after-fit recognition not measured: {ev_error}')
                # Create a valid metrics dictionary (must contain only Scalar types)
                # Scalar types in Flower are: int, float, str, bool
                metrics = scalar_report(self._annotation_metrics)
                
                # If you want to add metrics later, ensure they're valid Scalar types:
                # metrics = {
                #     "training_accuracy": float(training_accuracy),  # Must be float, not numpy.float64
                #     "training_loss": float(training_loss),          # Must be float, not numpy.float32
                #     "examples_processed": int(num_examples_trained_on),  # Must be int
                #     "client_id": str(self.cid),                     # Must be str
                #     "adaptive_mode": bool(adaptive_fedavg)          # Must be bool
                # }
                
                # Final type validation
                def validate_scalar_dict(d):
                    """Validate that dictionary contains only Scalar types."""
                    valid_scalar_types = (int, float, str, bool)
                    for key, value in d.items():
                        if not isinstance(key, str):
                            self.client_logger.error(f'Round {server_round}: Client {self.cid} invalid key type in metrics: {key} ({type(key)})')
                            return False
                        if not isinstance(value, valid_scalar_types):
                            self.client_logger.error(f'Round {server_round}: Client {self.cid} invalid value type in metrics: {key}={value} ({type(value)})')
                            return False
                        # Check for numpy types that look like scalars but aren't
                        if hasattr(value, 'dtype'):
                            self.client_logger.error(f'Round {server_round}: Client {self.cid} numpy type detected in metrics: {key}={value} ({type(value)})')
                            return False
                    return True
                
                if not validate_scalar_dict(metrics):
                    self.client_logger.warning(f'Round {server_round}: Client {self.cid} metrics validation failed, using empty dict')
                    metrics = {}
                
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f'{now} {Colours.CYAN.value}Round {Colours.BLUE.value}{server_round}{Colours.CYAN.value}: Client {Colours.BLUE.value}{self.cid}{Colours.CYAN.value} preparing to return tuple{Colours.NORMAL.value}')
                self.client_logger.info(f'Round {server_round}: Client {self.cid} preparing to return tuple')
                
                # DEBUG: Check outgoing weights
                new_parameters = self.get_parameters({})
                new_checksum = sum([np.sum(w) for w in new_parameters])
                weight_change = new_checksum - old_checksum
                ray_aware_print(f'{Colours.MAGENTA.value}[Client {self.cid}] Round {server_round}: Returning weights checksum: {new_checksum:.6f}, change: {weight_change:.6f}{Colours.NORMAL.value}', self.client_logger)
                
                result_tuple = (params, num_examples_trained_on, metrics)
                
                # Final validation of the complete tuple
                if not isinstance(result_tuple, tuple) or len(result_tuple) != 3:
                    self.client_logger.error(f'Round {server_round}: Client {self.cid} result is not a 3-element tuple: {type(result_tuple)}, length: {len(result_tuple) if hasattr(result_tuple, "__len__") else "N/A"}')
                    return self.get_parameters({}), 0, {}
                          
                return result_tuple
                
            except Exception as return_error:
                self.client_logger.error(f'Round {server_round}: Client {self.cid} failed to prepare return values: {return_error}')
                print(f'{Colours.RED.value}ERROR Client {self.cid}: Failed to prepare return values: {return_error}{Colours.NORMAL.value}')
                import traceback
                traceback.print_exc()
                # Re-raise instead of masking
                raise
        
        except Exception as e:
            server_round = config.get("server_round", "unknown")
            self.client_logger.error(f'Round {server_round}: Client {self.cid} fit method failed with error: {e}')
            print(f'{Colours.RED.value}ERROR in Client {self.cid} fit: {str(e)}{Colours.NORMAL.value}')
            
            # Log system resources at failure
            self.system_monitor.log_system_resources(f"Client {self.cid} FIT EXCEPTION: ")
            
            import traceback
            traceback.print_exc()
            
            # Re-raise the exception instead of masking it
            raise
        
        finally:
            # Stop monitoring
            try:
                self.system_monitor.stop_monitoring()
            except Exception as e:
                self.client_logger.warning(f"Client {self.cid} failed to stop monitoring: {e}")
    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]):
        """
        Evaluate the Client model on the validation dataset.
        Args:
            parameters (NDArray): The parameters sent by the server.
            config (Dict[str, Scalar]): The configuration for training the model.
        Returns:
            Tuple: A tuple containing the loss, the number of samples, and the accuracy of the model.
        """
        try:
            server_round = config.get("server_round", "unknown")
            log_and_print('evaluating model on validation dataset', self.client_logger, self.cid, server_round, CLIENT_COLORS)
            
            # Log system resources before evaluation
            self.system_monitor.log_system_resources(f"Client {self.cid} Round {server_round} evaluate start: ")
            
            # Check for model architecture expansion
            # (Expansion may be detected during evaluation if client hasn't yet called fit)
            model_architecture_classes = config.get("model_architecture_classes", None)
            current_model_classes = self.model.output_shape[-1]
            
            if model_architecture_classes is not None and model_architecture_classes != current_model_classes:
                # Model expansion detected during evaluation!
                ray_aware_print(f'\n{Colours.MAGENTA.value}CLIENT {self.cid} (EVALUATE): Receiving expanded model architecture{Colours.NORMAL.value}', self.client_logger)
                ray_aware_print(f'{Colours.CYAN.value}   Old: {current_model_classes} neurons → New: {model_architecture_classes} neurons{Colours.NORMAL.value}', self.client_logger)
                
                try:
                    # Expand client model to match server architecture
                    num_expansions_needed = model_architecture_classes - current_model_classes
                    
                    for expansion_idx in range(num_expansions_needed):
                        dummy_threat_class = 999
                        expanded_model, expansion_result = self.expansion_manager.expand_model_for_new_threat(
                            current_model=self.model,
                            new_threat_class=dummy_threat_class,
                            num_features=self.model.input_shape[1],
                            learning_rate=config.get('lr', 0.001),
                            strategy="glorot_uniform"
                        )
                        
                        if expansion_result.success:
                            self.model = expanded_model
                        else:
                            raise RuntimeError(f"Evaluation expansion failed: {expansion_result.error_message}")
                    
                    # Set flag for expected weight mismatch
                    self.just_expanded_this_round = True
                    self.client_logger.info(f"Round {server_round}: Client {self.cid} expanded during evaluation to {self.model.output_shape[-1]} neurons")
                    
                except Exception as e:
                    error_msg = f"Error during evaluation model expansion: {str(e)}"
                    ray_aware_print(f'{Colours.RED.value}❌ {error_msg}{Colours.NORMAL.value}', self.client_logger)
                    self.client_logger.error(error_msg)
                    raise
            
            # Verify weight dimensions match model architecture before setting
            model_weight_shapes = [w.shape for w in self.model.get_weights()]
            weights_compatible = True
            mismatch_details = []

            if len(parameters) != len(model_weight_shapes):
                weights_compatible = False
                mismatch_details.append(f"Layer count - Model has {len(model_weight_shapes)}, received {len(parameters)}")
            else:
                param_shapes = [w.shape for w in parameters]
                for i, (recv_shape, model_shape) in enumerate(zip(param_shapes, model_weight_shapes)):
                    if recv_shape != model_shape:
                        weights_compatible = False
                        mismatch_details.append(f"Layer {i} shape - Model expects {model_shape}, received {recv_shape}")

            if weights_compatible:
                self.model.set_weights(parameters)
                self.client_logger.debug(f"Round {server_round}: Evaluation weights updated successfully")
            else:
                # Check if this is an EXPECTED mismatch due to recent expansion
                if hasattr(self, 'just_expanded_this_round') and self.just_expanded_this_round:
                    # EXPECTED: First evaluation after expansion
                    ray_aware_print(f'{Colours.CYAN.value}Expected weight mismatch in evaluation after expansion{Colours.NORMAL.value}', self.client_logger)
                    ray_aware_print(f'   Using current expanded model weights for evaluation', self.client_logger)
                    for detail in mismatch_details:
                        self.client_logger.info(f"   {detail}")
                    self.client_logger.info(f"Round {server_round}: Post-expansion evaluation - keeping expanded model weights")
                else:
                    # UNEXPECTED: This should not happen - raise error for debugging
                    error_msg = f"UNEXPECTED weight shape mismatch in evaluate at round {server_round}"
                    ray_aware_print(f'{Colours.RED.value}❌ {error_msg}{Colours.NORMAL.value}', self.client_logger)
                    for detail in mismatch_details:
                        ray_aware_print(f'   {detail}', self.client_logger)
                        self.client_logger.error(f"   {detail}")
                    self.client_logger.error(f"Round {server_round}: Unexpected architecture mismatch in evaluation - this indicates a bug")
                    raise ValueError(f"{error_msg}. Details: {'; '.join(mismatch_details)}")
            
            # Reconstruct knowledge state from config for evaluation
            if "client_known_threats" in config:
                # Deserialize the JSON string (Flower sends it as JSON)
                knowledge_state_dict = json.loads(config["client_known_threats"]) if isinstance(config["client_known_threats"], str) else config["client_known_threats"]
                self.knowledge_state = ClientKnowledgeState.from_dict(knowledge_state_dict)
                self.client_logger.info(f"Round {server_round}: Client {self.cid} Reconstructed knowledge state for evaluation - Known: {self.knowledge_state.trained_specific_classes}, Model classes: {self.knowledge_state.model_architecture_classes}")
            
            # Apply label remapping to validation dataset based on knowledge state
            if self.knowledge_state is not None:
                try:
                    # Convert to numpy for remapping (TensorFlow lookup tables don't work reliably in distributed Ray context)
                    self.client_logger.info(f"Round {server_round}: Starting validation dataset remapping")
                    
                    # Unbatch and convert to list
                    val_data_list = list(self.val_tf_dataset.unbatch().as_numpy_iterator())
                    self.client_logger.info(f"Round {server_round}: Converted {len(val_data_list)} validation samples to numpy")
                    
                    # Extract X and y
                    X_val = np.array([item[0] for item in val_data_list])
                    y_val = np.array([item[1] for item in val_data_list])
                    self.client_logger.info(f"Round {server_round}: Original validation labels - unique: {np.unique(y_val)}")
                    
                    # Filter validation dataset to only known classes (realistic evaluation)
                    # In real deployment, clients only evaluate on data from threats they've encountered
                    known_classes = set(self.knowledge_state.trained_specific_classes)
                    known_mask = np.array([int(label) in known_classes for label in y_val])
                    X_val_filtered = X_val[known_mask]
                    y_val_filtered = y_val[known_mask]
                    
                    self.client_logger.info(f"Round {server_round}: Filtered validation to known classes {sorted(known_classes)}")
                    self.client_logger.info(f"Round {server_round}: Samples: {len(y_val)} -> {len(y_val_filtered)} ({100*len(y_val_filtered)/len(y_val):.1f}%)")
                    
                    # Apply class mapping using numpy vectorized operation
                    # Maps dataset labels to model neuron indices
                    class_mapping = self.knowledge_state.class_mapping
                    y_val_remapped = np.array([class_mapping[int(label)] for label in y_val_filtered], dtype=np.int32)
                    self.client_logger.info(f"Round {server_round}: Remapped validation labels - unique: {np.unique(y_val_remapped)}")
                    
                    # Clean up intermediate data
                    del val_data_list
                    
                    # Create new TensorFlow dataset from remapped data
                    eval_dataset = tf.data.Dataset.from_tensor_slices((X_val_filtered, y_val_remapped))
                    eval_dataset = eval_dataset.batch(32, drop_remainder=False).prefetch(tf.data.AUTOTUNE)
                    
                    log_and_print(f'filtered & remapped validation: {len(y_val)} -> {len(y_val_filtered)} samples, {len(np.unique(y_val))} classes -> {len(np.unique(y_val_remapped))} classes', 
                                 self.client_logger, self.cid, server_round, SUCCESS_COLORS)
                    
                    # Clean up numpy arrays
                    del X_val, y_val, y_val_filtered, y_val_remapped, X_val_filtered
                    
                except Exception as e:
                    self.client_logger.error(f"Round {server_round}: Failed to remap validation labels: {e}")
                    raise
            else:
                eval_dataset = self.val_tf_dataset
            
            eval_start_time = time.time()
            
            loss, accuracy = self.model.evaluate(eval_dataset, verbose=2)
            y_pred = np.argmax(self.model.predict(eval_dataset, verbose=2), axis=1)
            
            eval_duration = time.time() - eval_start_time
            log_and_print(f'model evaluation completed in {eval_duration:.2f} seconds', self.client_logger, self.cid, server_round, SUCCESS_COLORS)

            acc, rec, prec, f1 = eval_learning(y_pred, eval_dataset)

            # Clean up predictions from memory
            del y_pred

            # Create output dictionary with strict type validation
            # Ensure all values are proper Python scalars, not numpy types
            output_dict = {
                "accuracy": float(accuracy),    # Convert from numpy.float to Python float
                "acc": float(acc),              # Convert from numpy.float to Python float
                "recall": float(rec),           # Convert from numpy.float to Python float
                "precision": float(prec),       # Convert from numpy.float to Python float
                "f1": float(f1)                 # Convert from numpy.float to Python float
            }
            
            # Validate the output dictionary
            def validate_scalar_dict(d):
                """Validate that dictionary contains only Scalar types."""
                valid_scalar_types = (int, float, str, bool)
                for key, value in d.items():
                    if not isinstance(key, str):
                        self.client_logger.error(f'Round {server_round}: Client {self.cid} invalid key type in evaluate metrics: {key} ({type(key)})')
                        return False
                    if not isinstance(value, valid_scalar_types):
                        self.client_logger.error(f'Round {server_round}: Client {self.cid} invalid value type in evaluate metrics: {key}={value} ({type(value)})')
                        return False
                    # Check for numpy types that look like scalars but aren't
                    if hasattr(value, 'dtype'):
                        self.client_logger.error(f'Round {server_round}: Client {self.cid} numpy type detected in evaluate metrics: {key}={value} ({type(value)})')
                        return False
                return True
            
            if not validate_scalar_dict(output_dict):
                self.client_logger.warning(f'Round {server_round}: Client {self.cid} evaluate metrics validation failed, using basic metrics')
                output_dict = {
                    "accuracy": float(accuracy),
                    "loss": float(loss)
                }

            log_and_print(f'evaluation complete - Accuracy {accuracy} - Loss {loss} - Recall {rec} - Precision {prec} - F1 {f1}', self.client_logger, self.cid, server_round, CLIENT_COLORS)
            
            # Log system resources after evaluation
            self.system_monitor.log_system_resources(f"Client {self.cid} Round {server_round} evaluate end: ")
            
            # Ensure return types are correct: (float, int, Dict[str, Scalar])
            return float(loss), int(self.val_size), output_dict
        
        except Exception as e:
            server_round = config.get("server_round", "unknown")
            self.client_logger.error(f'Round {server_round}: Client {self.cid} evaluate method failed: {e}')
            print(f'{Colours.RED.value}ERROR in Client {self.cid} evaluate: {str(e)}{Colours.NORMAL.value}')
            
            # Log system resources at failure
            self.system_monitor.log_system_resources(f"Client {self.cid} EVALUATE EXCEPTION: ")
            
            import traceback
            traceback.print_exc()
            
            # Re-raise the exception instead of masking it
            raise
    

def generate_client_fn(client_X_train, client_y_train, client_X_val, client_y_val, num_features, num_classes, learning_rate, dataset_num_classes, cl_config=None, smote_config=None, class_weighting_config=None, enable_resource_logging=True, monitor_interval=15.0, other_neuron_bias=-10.0, has_other_class=True, random_seed=42, deterministic_ops=False):
    """
    Generate a client function for the Flower client.
    Args:
        client_X_train: Training data arrays for each client
        client_y_train: Training label arrays for each client
        client_X_val: Validation data arrays for each client
        client_y_val: Validation label arrays for each client
        num_features (int): Number of features in the dataset
        num_classes (int): The number of classes in the dataset (model classes, not dataset classes)
        learning_rate (float): Learning rate for the model
        dataset_num_classes (int): Total number of classes in the dataset (for class remapping)
        cl_config (ContinualLearningConfig): Configuration for continual learning
        smote_config (SMOTEConfig): Configuration for SMOTE class balancing (post-discovery)
        class_weighting_config (ClassWeightingConfig): Configuration for class weighting (alternative to SMOTE)
        enable_resource_logging (bool): Whether to enable detailed system resource logging
        monitor_interval (float): Interval in seconds for system monitoring
        other_neuron_bias (float): Bias for "Other" neuron (-10.0 default, less negative = more sensitive)
        has_other_class (bool): Whether model has "other" neuron (False for FedAvg mode)
        random_seed (int): Base RNG seed; each client seeds itself with random_seed + cid
        deterministic_ops (bool): Enable TensorFlow op determinism (slower)
    Returns:
        Callable: A function that generates a Flower client.
    """
    def client_fn(context: Context) -> FlowerClient:

        cid = context.node_config["partition-id"]

        # Ray runs each client in its own process, which does not inherit the driver's
        # RNG state, so each client seeds itself here. Offset by cid so clients are
        # reproducible without every client drawing the identical stream.
        seed_everything(random_seed, offset=int(cid), deterministic_ops=deterministic_ops)

        try:
            client_logger = logging.getLogger(f'client-{cid}')
            client_logger.info(f'Creating Client {cid} (seed={random_seed}+{cid})')
            # Also print to terminal with colours
            print(f'{Colours.YELLOW.value}Creating Client {cid}{Colours.NORMAL.value}')

            # Log environment info for this client creation
            client_logger.info(f"Client {cid} creation - Process PID: {os.getpid()}")
            client_logger.info(f"Client {cid} creation - Thread ID: {threading.current_thread().ident}")
            
            # Create TensorFlow datasets more efficiently with error handling
            try:
                client_train_tf_dataset = tf.data.Dataset.from_tensor_slices((client_X_train[int(cid)], client_y_train[int(cid)]))
                client_val_tf_dataset = tf.data.Dataset.from_tensor_slices((client_X_val[int(cid)], client_y_val[int(cid)]))

                # Use more efficient batching and prefetching
                client_train_tf_dataset = client_train_tf_dataset.batch(32, drop_remainder=False).prefetch(tf.data.AUTOTUNE)
                client_val_tf_dataset = client_val_tf_dataset.batch(32, drop_remainder=False).prefetch(tf.data.AUTOTUNE)
                
                client_train_size = len(client_X_train[int(cid)])
                client_val_size = len(client_X_val[int(cid)])
                
                client_logger.info(f"Client {cid} dataset creation successful - Train: {client_train_size}, Val: {client_val_size}")

                return FlowerClient(cid,
                                    client_train_tf_dataset,
                                    client_train_size,
                                    client_val_tf_dataset,
                                    client_val_size,
                                    num_features=num_features,
                                    num_classes=num_classes,
                                    learning_rate=learning_rate,
                                    dataset_num_classes=dataset_num_classes,
                                    cl_config=cl_config,
                                    smote_config=smote_config,
                                    class_weighting_config=class_weighting_config,
                                    enable_resource_logging=enable_resource_logging,
                                    monitor_interval=monitor_interval,
                                    other_neuron_bias=other_neuron_bias,
                                    has_other_class=has_other_class,
                                    X_train=client_X_train[int(cid)],
                                    y_train=client_y_train[int(cid)],
                                    random_seed=random_seed).to_client()
            
            except Exception as dataset_error:
                client_logger.error(f"Client {cid} dataset creation failed: {dataset_error}")
                raise dataset_error

        except Exception as e:
            print(f'{Colours.RED.value}[ERROR]Error creating client {cid}: {e}{Colours.NORMAL.value}')
            client_logger.error(f"Client {cid} creation failed: {e}")
            import traceback
            traceback.print_exc()
            raise e
        
    return client_fn
