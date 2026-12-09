"""Shared, manifest-bound configuration and roles for the expanded stream."""
import copy
import json
from pathlib import Path

import numpy as np
import yaml

import acquisition_sessions
import regional_evidence
from build_observation_data import SOURCE, sha
from observation_execution import execution_settings


# The production design. A corpus declares its own; these are the values
# a caller without one falls back to, and the only place they are written down here.
PRODUCTION_DESIGN = {'subset_percent': 20, 'final_round': 51, 'window_size': 18000,
                     'observation_intervals': 20, 'initial_training_rounds': 3,
                     'label_release_lag': 1, 'initial_classes': [0, 1, 7],
                     'arrivals': [[2, 5, 1026], [4, 14, 198]],
                     'budget_per_client': 100,
                     'post_discovery_budget_per_client': 36000, 'post_discovery_drain_rounds': 10,
                     'num_classes': 8, 'clients': 10,
                     # Optional in a declaration (observation_design.OPTIONAL); a corpus
                     # that declares none runs at the production cap.
                     'run_cap': acquisition_sessions.RUN_CAP,
                     'session_ceiling': acquisition_sessions.CEILING,
                     'adaptive_allocation': False, 'replay': False}


def declared_design(data):
    """The design fields of the corpus at `data`, falling back to the production values.
    The client count is the manifest's client list, never a stated number."""
    try:
        manifest = json.loads((Path(data) / 'manifest.json').read_text())
    except (OSError, ValueError):
        manifest = {}
    if not isinstance(manifest, dict):
        manifest = {}
    design = {k: manifest.get(k, v) for k, v in PRODUCTION_DESIGN.items() if k != 'clients'}
    # The cap is read from the declaration itself where the corpus carries one, with its
    # default, so a flat field the declaration never declared cannot set it. The entry
    # sequence refuses such a manifest outright (observation_design.check_manifest_agrees);
    # this keeps the configuration right even for a caller that never reaches it.
    block = manifest.get('design')
    if isinstance(block, dict):
        if block.get('schema') == 3:
            design['ordinary_draws'] = dict(block['ordinary_draws'])
        design['run_cap'] = block.get('run_cap', PRODUCTION_DESIGN['run_cap'])
        design['session_ceiling'] = block.get('session_ceiling', PRODUCTION_DESIGN['session_ceiling'])
        for flag in ('adaptive_allocation', 'replay'):
            design[flag] = bool(block.get(flag, PRODUCTION_DESIGN[flag]))
    clients = manifest.get('clients')
    design['clients'] = len(clients) if isinstance(clients, list) else PRODUCTION_DESIGN['clients']
    return design


# The two policy keys a run's role sets. They are derived from the role here and nowhere else: a configuration file that
# carries either is refused, and a caller cannot pass them.
#
#   feedback     `observational` for the calibration producer: the monitor's statistics are
#                computed and recorded, and nothing acts on them. No alarm is raised at the
#                server or the client, no incoming alert is read, and no label is revealed,
#                so both ledgers stay empty and the detector version stays the one built
#                from history. `intervening` for every consumer.
#   adaptation   `disabled` for the non-adaptive reference: confirmations are recorded as
#                `would_confirm` and no neuron is appended, so the head never grows while
#                every other mechanism runs. `enabled` otherwise.
#
# Both are outside the calibration scope (set_alarm_k.SCOPE_EXCLUDED), with the reasons
# given there. A caller with no run role, such as a scope computation, gets the consumer
# values.
FEEDBACK_BY_ROLE = {'calibration': 'observational', 'control': 'intervening',
                    'arrival': 'intervening', 'nonadaptive': 'intervening'}
ADAPTATION_BY_ROLE = {'calibration': 'enabled', 'control': 'enabled',
                      'arrival': 'enabled', 'nonadaptive': 'disabled'}
ROLE_POLICY_KEYS = ('feedback', 'adaptation')


def role_policy(role):
    """The `annotation.feedback` and `annotation.adaptation` a role runs under."""
    if role is None:
        return {'feedback': 'intervening', 'adaptation': 'enabled'}
    if role not in FEEDBACK_BY_ROLE:
        raise ValueError(f'no feedback policy for role {role!r}; the annotated runner\'s roles are '
                         f'{tuple(FEEDBACK_BY_ROLE)}')
    return {'feedback': FEEDBACK_BY_ROLE[role], 'adaptation': ADAPTATION_BY_ROLE[role]}


# The acquisition policies a run may declare.
#
#   drain      the capacity configuration: a permanent broad post-discovery draw. It
#              labels the entire stream and establishes no limited-label adaptation.
#   session    the method arm. Sessions open on the client alarm rule, target the
#              alarming region and the routing of any class confirmed inside them.
#   periodic   the region-balanced periodic control. Sessions open on a fixed schedule,
#              allocate equally across every region, and read no alarm.
#
# The session block and the run cap enter the calibration scope, so a record produced
# under one policy is refused by a run under another.
ACQUISITION_POLICIES = ('drain', 'session', 'periodic')

# Gate 3's population, declared for each run like the acquisition policy and recorded in
# `started.json`. `unconfirmed`, the default, leaves the federation's confirmed classes out
# of it; `unrepresented` includes every labelled class the candidate does not represent,
# confirmed or not (lifecycle.GATE3_POPULATIONS). The key is outside the calibration scope
# (set_alarm_k.SCOPE_EXCLUDED): a producer reveals no label and gates no candidate, so its
# record serves either population. A configuration file may not set it.
from lifecycle import GATE3_POPULATIONS   # noqa: E402  one definition, where the gate reads it
RUN_DECLARED_KEYS = ('gate3_population',)


def initial_history_coverage(data, clients, known_only=False):
    """
    Per client, the initial classes its historical fitting rows do not contain. A
    reference is fitted only on classes present in the fitting rows (annotation
    `ReferenceStats.fit`), so an initial class absent from a client's history has no
    reference there, and a known-only consumer at that client can gate candidates whose
    gate-3 population is not empty. Where every list is empty, the gate-3 population
    selector cannot change a known-only run; the runner records the result so the premise
    is read off the corpus rather than assumed.
    """
    data = Path(data)
    manifest = json.loads((data / 'manifest.json').read_text())
    initial = [int(c) for c in manifest.get('initial_classes', [0, 1, 7])]
    out = {}
    for cid in clients:
        y = np.load(data / f'y{cid}.npy', mmap_mode='r')
        with np.load(data / f'roles{cid}.npz') as z:
            fit = z['fit']
        present = set(int(c) for c in np.unique(np.asarray(y[fit])))
        out[int(cid)] = sorted(c for c in initial if c not in present)
    return out


def acquisition_block(policy, run_cap=acquisition_sessions.RUN_CAP, ceiling=acquisition_sessions.CEILING,
                      allocation='current', replay=False):
    """The `annotation` keys one acquisition policy sets, over the capacity defaults.
    `run_cap` is the corpus's declared cap, the same for both arms."""
    if allocation != 'current' and policy != 'session':
        # The adaptive allocator divides an alarm session's targeted draw. The drain has no
        # session, and the control's region-balanced selection has no alarm region to
        # protect or taper within, so a declaration asking for it there is refused.
        raise ValueError(f'{allocation} allocation applies to the session policy only, not {policy!r}')
    if replay and policy != 'session':
        # Replay is defined for the session policy only, so a declaration asking for it
        # under another policy is refused.
        raise ValueError(f'replay applies to the session policy only, not {policy!r}')
    if policy == 'drain':
        return {}
    if policy not in ACQUISITION_POLICIES:
        raise ValueError(f'acquisition policy must be one of {ACQUISITION_POLICIES}')
    trigger = 'alarm' if policy == 'session' else 'schedule'
    return {
        'trigger': trigger,
        # Counted on reveals: `run cap - len(ledger.entries)`, which is the quantity
        # `total_budget` already drives. Allowance that expires unused is not charged.
        'total_budget': int(run_cap),
        # No broad post-discovery draw under a session policy. The drain rounds stay,
        # because they set the acquisition endpoint and a session may still draw retained
        # rows inside them.
        'post_discovery_budget_per_client': 0,
        'sessions': {
            'enabled': True,
            'trigger': trigger,
            'ceiling': int(ceiling),
            'allocation': str(allocation),
            'uniform_share': acquisition_sessions.UNIFORM_SHARE,
            'lookback': acquisition_sessions.LOOKBACK,
            'grace_rounds': acquisition_sessions.GRACE_ROUNDS,
            'max_open_rounds': acquisition_sessions.MAX_OPEN_ROUNDS,
            'cooldown_rounds': acquisition_sessions.COOLDOWN_ROUNDS,
            'schedule_open_rounds': acquisition_sessions.SCHEDULE_OPEN,
            'schedule_period_rounds': acquisition_sessions.SCHEDULE_PERIOD,
        },
    }


def configuration(data, output, known_only=False, thresholds=None, seed=42, procedure_identity=None,
                  other_neuron=False, workers=1, acquisition='drain', role=None,
                  gate3_population='unconfirmed'):
    cfg = yaml.safe_load((SOURCE / 'inputs/source/config.yaml').read_text())
    for key in ROLE_POLICY_KEYS:
        if key in (cfg.get('annotation') or {}):
            raise ValueError(f'annotation.{key} is set by the run role, not by a configuration file')
    for key in RUN_DECLARED_KEYS:
        if key in (cfg.get('annotation') or {}):
            raise ValueError(f'annotation.{key} is declared at launch, not by a configuration file')
    if gate3_population not in GATE3_POPULATIONS:
        raise ValueError(f'gate3_population must be one of {GATE3_POPULATIONS}, not {gate3_population!r}')
    # The declared design, read from the corpus the run consumes. Falling back to the
    # production values keeps a caller that has no corpus, such as the preflight, on the
    # production design; a corpus built to a smaller one configures itself.
    design = declared_design(data)
    cfg['random_seed'] = seed
    cfg['train_size_pct'] = design['subset_percent']
    cfg['num_rounds'] = design['final_round']
    # The class and client counts are the corpus's, read from its manifest, so the server's
    # knowledge state, the runners' loops and the evaluation axes size themselves to the
    # declaration rather than to the eight classes and ten clients written into the export.
    cfg['num_classes'] = int(design['num_classes'])
    cfg['num_clients'] = int(design['clients'])
    # The procedure identity, not the manifest hash. The manifest varies with the seed;
    # the procedure a calibration record is bound to does not. The caller supplies it so
    # the scope can be built without a corpus; verify_entry recomputes and checks it.
    if procedure_identity is None:
        import observation_identity
        manifest = json.loads((Path(data) / 'manifest.json').read_text())
        procedure_identity = observation_identity.procedure_identity(data, manifest)[0]
    cfg['observation_procedure_identity'] = procedure_identity
    # Without `other_neuron` the head has no Other output. This is part of the calibration scope,
    # so a record set under one head is not readable by a run under the other.
    cfg.setdefault('model', {})['has_other_class'] = bool(other_neuron)
    # How the clients were executed. Both keys stay in the calibration
    # scope, so a record produced serially is refused by a run under a worker pool: client
    # order, memory pressure and the interleaving of TensorFlow's thread pools all differ,
    # and the thresholds were set under one of them.
    cfg.update(execution_settings(workers))
    cfg['hydra'] = {'runtime': {'output_dir': str(Path(output).resolve())}}
    cfg['data_path'] = str(Path(data).resolve())
    # The whole observed pool is the budget by construction, so it follows from the
    # window count rather than being stated twice and allowed to drift.
    total_budget = design['observation_intervals']*design['window_size']
    cfg['annotation'].update(arriving_stream_fraction=1.,
        budget_per_client=design['budget_per_client'],
        post_discovery_budget_per_client=design['post_discovery_budget_per_client'],
        total_budget=total_budget, post_discovery_drain_rounds=design['post_discovery_drain_rounds'],
        label_release_lag=design['label_release_lag'],
        new_class_repeat=1)
    # Procedure version 2: the regional tests, whose supports and resolution are part of the
    # calibration scope, and no version-1 thresholds. The alarm threshold is the calibration
    # record's `alarm_tau`; a producer runs without one.
    for key in ('alarm_k', 'alarm_k_local'):
        cfg['annotation'].pop(key, None)
    # The source configuration declares no evidence block and runs at the EvidenceSettings
    # defaults; a fixture's configuration scales them to its corpus, as it does the
    # detector's other floors.
    evidence = regional_evidence.EvidenceSettings.from_config(cfg['annotation'])
    cfg['annotation']['evidence'] = evidence.as_dict()
    # A region without historical support draws calibration labels until, in expectation, half
    # B holds enough of them for both statistics, not only the rate test: the split sends about
    # half of every acquired calibration label to the threshold.
    cfg['annotation']['region_cal_target'] = 2 * evidence.mmd_min_support
    # Observation ends at initial_training_rounds + observation_intervals; the remaining
    # rounds to the endpoint are the drain and the continued fitting.
    observation_ends = design['initial_training_rounds']+design['observation_intervals']
    cfg['annotation']['stream'].update(window_size=design['window_size'],
                                       post_stream_rounds=design['final_round']-observation_ends)
    cfg['annotation']['stream'].pop('arrival_totals', None)
    cfg['system_monitoring']['enable_resource_logging'] = False
    # The arrival schedule, derived from the same declaration the corpus was built to.
    cfg['annotation']['stream'].update(
        monitoring_rounds=design['observation_intervals'],
        initial_training_rounds=design['initial_training_rounds'])
    schedule = {}
    injection_rounds, injection_classes = [], []
    seen = list(design['initial_classes'])
    for cls, onset, per in sorted(design['arrivals'], key=lambda a: (a[1], a[0])):
        schedule.setdefault(onset, {})[int(cls)] = per/design['window_size']
        seen = seen + [int(cls)]
        injection_rounds.append(onset+design['initial_training_rounds'])
        injection_classes.append(list(seen))
    # The initial set is the corpus's declaration for every role, known-only included.
    cfg['config_fit']['adaptive_fedavg']['initial_selected_classes'] = [int(c) for c in design['initial_classes']]
    if known_only:
        cfg['annotation']['stream']['arrivals'] = {}
        cfg['annotation']['stream']['mixture'] = {}
        cfg['config_fit']['adaptive_fedavg'].update(injection_rounds=[], injection_specific_classes=[], num_injections=0)
    else:
        cfg['annotation']['stream']['arrivals'] = schedule
        cfg['annotation']['stream']['mixture'] = {}
        cfg['config_fit']['adaptive_fedavg'].update(
            injection_rounds=injection_rounds, injection_specific_classes=injection_classes,
            num_injections=len(injection_rounds))
    # The acquisition policy, applied last so it overrides the capacity defaults above
    # rather than being overwritten by them.
    allocation = 'adaptive' if design['adaptive_allocation'] else 'current'
    cfg['annotation'].update(acquisition_block(acquisition, design['run_cap'], design['session_ceiling'],
                                               allocation, bool(design['replay'])))
    if 'ordinary_draws' in design:
        # Preserve the existing priority allocator, including its residual candidate draw.
        cfg['annotation'].update(design['ordinary_draws'])
    # Replay of scarce classes in training, a separate experimental factor.
    cfg['annotation']['replay'] = bool(design['replay'])
    if thresholds:
        # Only a conformal record calibrates the regional tests. A version-1 record, or one
        # that carries an alarm_tau under another recipe, is refused here as well as by the
        # entry sequence, so no unchecked threshold reaches the configuration.
        if thresholds.get('recipe') != 'conformal' or 'alarm_tau' not in thresholds:
            raise ValueError(f'the calibration record is recipe {thresholds.get("recipe")!r}, and '
                             f'only a conformal record (alarm_tau) calibrates the regional tests')
        cfg['annotation']['alarm_tau'] = float(thresholds['alarm_tau'])
    # The gate-3 population the run declared; nothing above may have set it.
    cfg['annotation']['gate3_population'] = str(gate3_population)
    # Last, from the role alone: nothing above may have set either key.
    cfg['annotation'].update(role_policy(role))
    return cfg


def roles_for_client(data, cid, known_only=False):
    data = Path(data)
    y = np.load(data / f'y{cid}.npy', mmap_mode='r')
    with np.load(data / f'roles{cid}.npz') as z:
        fit, cal, val = [z[k].copy() for k in ('fit', 'cal', 'val')]
        windows = z['known_only_windows' if known_only else 'windows'].copy()
    hist = np.concatenate((fit, cal, val))
    forbidden = np.zeros(len(y), dtype=bool)
    forbidden[hist] = True
    assert not forbidden[windows].any()
    # The declared event count, read from the corpus rather than repeated as a literal, so
    # a stream built to a different window size is checked against its own design.
    manifest = json.loads((data / 'manifest.json').read_text())
    declared_events = int(manifest['observation_intervals'])*int(manifest['window_size'])
    assert len(np.unique(windows)) == declared_events, (
        f'client {cid}: {len(np.unique(windows))} distinct observations, '
        f'design declares {declared_events}')
    forbidden[windows] = True
    # Held-out monitoring covers the classes outside the initial set, in the design's own
    # class space: at eight classes with the production initial set that is 2 to 6.
    initial = [int(c) for c in manifest.get('initial_classes', [0, 1, 7])]
    num_classes = int(manifest.get('num_classes', 8))
    heldout = {c: np.flatnonzero((y == c) & ~forbidden)[:20000]
               for c in range(num_classes) if c not in initial}
    if known_only:
        assert np.isin(y[windows], initial).all(), (
            f'client {cid}: the known-only stream holds a class outside {initial}')
    return {'fit_idx': fit, 'cal_idx': cal, 'val_idx': val, 'hist_idx': hist,
            'windows': {i+1: w for i, w in enumerate(windows)}, 'heldout': heldout,
            'shortfall': {}, 'n': len(y)}
