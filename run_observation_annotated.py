"""Production acquisition, detector, confirmation and learning, one round at a time.

Decisions use the production client annotation round and server report processor;
common-test labels are used only after aggregation for reporting. Every client of the
corpus participates each round.

The per-client step is `client_step`, run by `observation_execution.ClientExecutor` either
in this process in cid order or in a bounded pool of worker processes. Serial is the
default; the backend and the worker count are declared in `started.json` and are part of
the calibration scope.

Five roles. `calibration` produces a record
under observational feedback: statistics recorded, nothing acted on, no label revealed.
`control` and `arrival` consume one and intervene. `nonadaptive` consumes one, intervenes,
and never grows its head: what would have been confirmed is recorded as `would_confirm`.
The reference is `run_observation_supervised.py`.
"""
import argparse
import copy
import gc
import hashlib
import json
import logging
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from build_observation_data import DEFAULT, sha, write
import observation_identity
from observation_execution import ClientExecutor, Tee, execution_settings
from calibration_compat import validate_calibration
from observation_protocol import (ACQUISITION_POLICIES, GATE3_POPULATIONS, configuration,
                                  initial_history_coverage)
from run_observation_chronological import MemoryWatch, fit_indexed

ROOT = Path(__file__).resolve().parent
CODE_FILES = ['run_observation_annotated.py', 'run_observation_chronological.py',
              'observation_protocol.py', 'observation_execution.py', 'annotation.py',
              'lifecycle.py', 'client.py', 'acquisition_sessions.py',
              # the regional tests of procedure version 2, and adaptive allocation, which the
              # client imports only when a session's draw is divided
              'regional_evidence.py', 'adaptive_allocation.py',
              'improved_server.py', 'model.py', 'knowledge.py', 'model_expansion.py',
              'seeding.py', 'set_alarm_k.py', 'training.py']


def code_identity():
    """The runtime code alone. The population is bound by the procedure identity."""
    code = {p: sha(ROOT / p) for p in CODE_FILES}
    return hashlib.sha256(json.dumps({'code': code}, sort_keys=True).encode()).hexdigest(), code


def evaluate(model, x, y, mapping, watch, has_other_class=True, num_classes=8):
    """Layer 3 on the common test population.

    Rows are true dataset classes and stay dataset classes: an unknown true class is
    counted under its own label, never folded into Benign. Columns are dataset classes
    too, so the head without an Other neuron produces a square matrix over the design's
    classes with no Other column. A class that is not yet confirmed keeps its row and has
    an all-zero column, because no output predicts it. The head with an Other neuron has an
    extra leading Other column.
    """
    import tensorflow as tf
    n = int(num_classes)
    width = n+1 if has_other_class else n
    offset = 1 if has_other_class else 0
    reverse = np.zeros(model.output_shape[-1], dtype=np.int64)
    for cls, neuron in mapping.items():
        if int(neuron) > 0 or not has_other_class:
            reverse[int(neuron)] = int(cls)+offset
    predict = tf.function(lambda v: tf.argmax(model(v, training=False), axis=1),
                          input_signature=[tf.TensorSpec([None, 46, 1], tf.float32)])
    result = np.zeros((n, width), dtype=np.int64)
    for start in range(0, len(y), 4096):
        watch.check()
        pred = reverse[predict(np.asarray(x[start:start+4096])[:, :, None]).numpy()]
        result += np.bincount(np.asarray(y[start:start+4096])*width+pred,
                              minlength=n*width).reshape(n, width)
    assert result.sum() == len(y)
    hits = result[np.arange(n), np.arange(n)+offset]
    support = result.sum(axis=1)
    # A class absent from the test population has no recall rather than a NaN one.
    recall = np.divide(hits, support, out=np.zeros(n, dtype=float), where=support != 0)
    pred_count = result[:, offset:].sum(axis=0)
    precision = np.divide(hits, pred_count, out=np.zeros(n), where=pred_count != 0)
    return {'confusion': result.tolist(),
            'confusion_columns': (['other'] if has_other_class else []) + [f'class{i}' for i in range(n)],
            'confusion_rows': [f'class{i}' for i in range(n)],
            'recall': recall.tolist(), 'precision': precision.tolist(),
            'f1': np.divide(2*recall*precision, recall+precision, out=np.zeros(n), where=recall+precision != 0).tolist(),
            # Benign rows predicted as any attack. The columns are offset by the Other
            # column only where one exists, so the attack columns start at offset+1.
            'benign_false_attacks_per_100000': float(result[0, offset+1:].sum()*100000/result[0].sum()),
            'benign_to_other_per_100000': float(result[0, 0]*100000/result[0].sum()) if has_other_class else 0.0}


def confirm_classes(server, model, classes, rd, seed):
    """Apply the production expansion/knowledge operations to annotation-named classes."""
    from seeding import seed_everything
    seed_everything(seed)  # Server and clients have separate RNG seeds in production.
    for cls in classes:
        tid = server._threat_mapper.register_new_threat(discovered_round=rd)
        server._confirmed_round[int(cls)] = rd
        old = model.output_shape[-1]
        expanded, result = server._expansion_manager.expand_model_for_new_threat(
            current_model=model, new_threat_class=old, num_features=46, learning_rate=.001,
            strategy='glorot_uniform')
        if not result.success:
            raise RuntimeError(f'expansion failed: {result.error_message}')
        server._client_knowledge_state.add_confirmed_threat(int(cls))
        server._client_knowledge_state.model_architecture_classes = result.new_num_classes
        server._newly_discovered_classes_history.setdefault(rd, []).append(int(cls))
        server._all_discovered_classes.add(int(cls))
        server._class_balancing_active = True
        server._threat_mapper.confirm_threat(tid, rd, old)
        model = expanded
        server._server_model = model
    return model


# A control and a calibration producer observe known traffic only; an arrival run does
# not, and neither does the non-adaptive reference, which streams the same arrivals with
# its head held. The role fixes the stream, so a run cannot declare itself a control while
# streaming arrivals, which seed membership alone cannot detect.
KNOWN_ONLY_BY_ROLE = {'calibration': True, 'control': True, 'arrival': False, 'nonadaptive': False}


def stream_for_role(role, known_only=None):
    """The stream a role requires, refusing a flag that contradicts it."""
    if role not in KNOWN_ONLY_BY_ROLE:
        raise ValueError(f'every run declares its role, one of {tuple(KNOWN_ONLY_BY_ROLE)}')
    required = KNOWN_ONLY_BY_ROLE[role]
    if known_only is not None and bool(known_only) != required:
        raise ValueError(
            f'a {role} run observes {"known traffic only" if required else "arrivals"}; '
            f'--known-only={bool(known_only)} contradicts it')
    return required


# ------------------------------------------------------------------ the runtime premise
# The two backends agree only when the parent and every worker compute the same way: on the
# CPU, and with TensorFlow's two thread pools at the size `configure_tf` sets. `configure_tf`
# cannot enforce that: its `set_visible_devices` and `set_*_op_parallelism_threads` calls
# raise once TensorFlow has been initialised, and it catches the refusal and continues. A
# process initialised elsewhere would fit on another device or with another reduction order
# while declaring the same backend and calibration scope. Every process that does model
# work therefore checks the settings it ended up with and refuses to run under any others.
TF_THREADS = 2
EXPECTED_TF = {'intra_op_threads': TF_THREADS, 'inter_op_threads': TF_THREADS, 'visible_gpus': 0}


def tf_settings():
    """The settings this process ended up with, whatever set them."""
    import tensorflow as tf
    return {'intra_op_threads': int(tf.config.threading.get_intra_op_parallelism_threads()),
            'inter_op_threads': int(tf.config.threading.get_inter_op_parallelism_threads()),
            'visible_gpus': len(tf.config.get_visible_devices('GPU'))}


def require_configured_tf(where):
    """Refuse a process TensorFlow was initialised in before `configure_tf` could reach it.

    Returns the settings, which the caller records as provenance. Recording alone would not
    do: the run would still declare a calibration scope established under other settings.
    """
    settings = tf_settings()
    wrong = {k: (v, EXPECTED_TF[k]) for k, v in settings.items() if v != EXPECTED_TF[k]}
    if wrong:
        raise RuntimeError(
            f'{where}: TensorFlow is configured as {settings}. '
            + '; '.join(f'{k} is {got} and this arm requires {want}'
                        for k, (got, want) in sorted(wrong.items()))
            + '. configure_tf() cannot change these once TensorFlow has been initialised, and '
              'a run under other settings computes different weights while declaring the same '
              'execution backend and the same calibration scope. Start the run in a fresh '
              'interpreter, or call training.configure_tf() before anything '
              'else in the process imports and uses TensorFlow.')
    return settings


# ------------------------------------------------------------------ the client body
# Module level and free of run() state, so a spawned worker reaches it by name. The serial
# path calls exactly these functions in cid order, so the two backends differ in where the
# work happens and in nothing else.
#
# The per-client step reads the round payload and the client's own arrays, ledger, backlog,
# state file and snapshot store, and writes nothing that is not keyed by its own cid. The
# server step runs after every client has reported, so the clients of a round are
# independent. Stage 16 of `preflight_observation.py` checks that the annotation core
# decides the same way in worker processes as in sequence in one: it runs the fixture
# calibration and session arrival serially and under three workers and compares every
# ledger, state file, snapshot, per-client report, weight array and confirmation.
def client_setup(payload):
    """Once per worker process, and once in this process when serial.

    A worker starts from a bare interpreter, so the four things `_run` does for the serial
    path are done again here: configure TensorFlow, hold the BLAS threads to two,
    attach the per-client log handlers at the level the parent's root logger gave them,
    and start a memory watch that runs for the life of the process, so the guard holds
    inside the process doing the fitting. Serial has all four already and passes the run's
    own watch in the round payload, so there is one watch object rather than two.

    Every process checks the runtime premise, worker or parent, and hands what it found
    back through the state so the round can compare the two.
    """
    from training import configure_tf
    configure_tf()
    state = dict(payload)
    worker = bool(state.pop('worker_process', False))
    state['tensorflow'] = require_configured_tf(
        'an annotated client worker' if worker else 'the annotated arm')
    if worker:
        from threadpoolctl import threadpool_limits
        state['thread_limit'] = threadpool_limits(limits=2)
        output = Path(state['output'])
        logging.basicConfig(level=logging.INFO,
                            handlers=[logging.FileHandler(output / 'server.log')], force=True)
        for cid in range(int(state['clients'])):
            logger = logging.getLogger(f'client-{cid}')
            logger.setLevel(logging.INFO)
            logger.addHandler(logging.FileHandler(output / f'client-{cid}.log'))
            logger.propagate = False
        watch = MemoryWatch()
        watch.thread.start()
        state['watch'] = watch
    return state


def client_step(state, cid, payload):
    """One client's annotation round: monitor the window, acquire, fit, hand back weights.

    The knowledge state is deep-copied per client: a worker unpickles its own object and
    the serial path would otherwise share one across the clients of a round. The two
    re-derivations after the round, of the fitting rows and of the presentation clock, are
    assertions made where the evidence is, inside the client step.
    """
    import tensorflow as tf
    from annotation import AnnotationLedger
    from client import FlowerClient
    from lifecycle import training_indices
    from model import load_model
    from observation_protocol import roles_for_client
    from seeding import seed_everything

    data, output = Path(state['data']), Path(state['output'])
    seed, num_classes = int(state['seed']), int(state['num_classes'])
    watch = payload.get('watch') or state['watch']
    rd, known = int(payload['round']), list(payload['known'])
    mapping = {int(k): int(v) for k, v in payload['mapping'].items()}
    knowledge = copy.deepcopy(payload['knowledge'])
    other = bool(knowledge.has_other_class)

    watch.check()
    tf.keras.backend.clear_session()
    gc.collect()
    seed_everything(seed, offset=cid)
    model = load_model(46, len(known)+(1 if other else 0), .001, has_other_class=other)
    model.set_weights([np.asarray(w) for w in payload['weights']])
    x = np.load(data / f'x{cid}.npy', mmap_mode='r')
    y = np.load(data / f'y{cid}.npy', mmap_mode='r')
    roles = roles_for_client(data, cid, state['known_only'])
    # _annotation_round needs only these fields. Avoid creating a second
    # model, a full-partition tf.data copy or process signal handlers.
    client = FlowerClient.__new__(FlowerClient)
    client.X_all, client.y_all = x, y
    client.cid, client.random_seed = cid, seed
    client.model = model
    client.client_logger = logging.getLogger(f'client-{cid}')
    client.knowledge_state = knowledge
    before = time.time()
    xx, yy, report = client._annotation_round(payload['fit_config'], rd, known, roles_override=roles)
    ledger = AnnotationLedger(str(output / 'annotation' / f'client_{cid}_ledger.json'))
    rows, _ = training_indices(ledger, roles['fit_idx'], y, known, [], 1,
                               server_round=rd, release_lag=int(state['release_lag']))
    assert np.array_equal(yy, np.array([mapping[int(c)] for c in y[rows]]))
    assert np.array_equal(xx, x[rows])
    seen = np.full(len(y), 1000000, dtype=np.int32)
    for m, w in roles['windows'].items():
        seen[w] = m+int(state['initial_rounds'])
    if len(ledger.entries):
        assert np.all(seen[ledger.indices()] <= ledger.rounds())
        assert np.all(ledger.rounds() <= rd)
        assert np.array_equal(ledger.labels(), y[ledger.indices()])
    assert len(ledger.entries) <= int(state['total_budget'])
    counts = np.bincount(y[rows], minlength=num_classes)
    positions, replay = np.arange(len(yy)), None
    if state.get('replay'):
        # Replay of scarce classes: extra presentations of each arriving class drawn with
        # replacement from its own released
        # rows. The rows are the ones `training_indices` released, so replay cannot present
        # a label before its release round. Aggregation stays weighted by the real rows.
        import adaptive_allocation as aa
        arriving = [int(c) for c in known if int(c) not in set(int(i) for i in state['initial_classes'])]
        extra, by_class = aa.replay_positions(y[rows], arriving,
                                              np.random.default_rng((int(seed), int(cid), int(rd), 7)))
        positions = np.concatenate((positions, extra))
        replay = {'extras_by_class': {str(c): v for c, v in by_class.items()},
                  'real_rows': int(len(yy)), 'presentations': int(len(positions))}
    loss, steps = fit_indexed(model, xx, yy, positions, seed+cid, watch)
    # The report is what the server reads, so it carries the annotation round's fields and
    # the fit summary only. The process identity goes into the artefact beside it, not
    # into the report, which aggregate_fit_metrics sums key by key.
    report.update(cid=cid, distinct_fitted=len(rows), optimizer_steps=steps,
                  fit_seconds=time.time()-before, loss=loss)
    return {'weights': model.get_weights(), 'examples': int(len(yy)), 'report': report,
            'fitted_by_class': counts.tolist(), 'known_classes': known, 'replay': replay,
            'distinct_fitted': int(len(rows)), 'ledger_entries': int(len(ledger.entries)),
            'pid': os.getpid(), 'tensorflow': state['tensorflow'], 'memory': watch.report()}


# Serial by default. Stage 16 of the preflight checks that a pooled run leaves the same
# artefacts as a serial one on the fixture. The backend and the worker count are in the
# calibration scope, so a record made under one is refused by a run under the other and
# each has to be calibrated for itself.
ANNOTATED_WORKERS = 1


def run(data, output, known_only=None, calibration=None, seed=42, role=None, reserved_seeds=None,
        workers=ANNOTATED_WORKERS, acquisition='session', transfer=None, record_digest=None,
        stop_after_monitoring=None, gate3_population='unconfirmed'):
    from set_alarm_k import select_validated
    # Validated before anything is read, so a worker count outside the executor's bound is
    # refused rather than found after the whole entry sequence has run.
    execution = execution_settings(workers)
    if stop_after_monitoring and role != 'calibration':
        raise ValueError('only an observational producer may stop after its monitoring horizon')
    manifest = json.loads((data / 'manifest.json').read_text())
    known_only = stream_for_role(role, known_only)
    if role == 'calibration' and acquisition != 'session':
        # The calibration producer runs the session policy only. Under observational feedback it acquires nothing whatever the policy says,
        # and its record serves the session arm directly and the periodic control through
        # the one permitted scope difference, so no drain or periodic producer exists.
        raise ValueError(f'a calibration producer runs the session policy only, not {acquisition!r}')
    identity, code = code_identity()
    record, declaration = None, None
    if transfer is not None:
        # Read before the run so a malformed declaration is refused before any output
        # directory exists.
        from calibration_compat import load_transfer
        declaration = load_transfer(transfer)
    if role != 'calibration':
        if calibration is None:
            raise ValueError(f'a {role} run requires a bound calibration record')
        record, why = select_validated(str(calibration))
        if record is None:
            raise ValueError(why)
    procedure_id = observation_identity.procedure_identity(data, manifest)[0]
    cfg = configuration(data, output, known_only, record, seed, procedure_id, workers=workers,
                        acquisition=acquisition, role=role, gate3_population=gate3_population)
    # The eight-step entry sequence, before any model exists. A producer skips the
    # record-dependent steps and still receives its own procedure identity.
    entry = observation_identity.verify_entry(
        data, manifest, role, seed, cfg=cfg, record=record, known_only=known_only,
        required=('test_x.npy', 'test_y.npy', 'scaler.npz', 'source_files.json'),
        reserved_declared=reserved_seeds, transfer=declaration, record_digest=record_digest)
    if output.exists():
        raise FileExistsError(f'{output}: preserve existing attempt')
    output.mkdir(parents=True)
    with Tee(output / 'stdout.log'):
        try:
            return _run(data, output, known_only, seed, role, reserved_seeds, manifest, cfg,
                        entry, identity, code, execution, acquisition, stop_after_monitoring)
        except BaseException as exc:
            if not (output/'failed.json').exists():
                write(output/'failed.json', {'error': repr(exc)})
            raise


def _run(data, output, known_only, seed, role, reserved_seeds, manifest, cfg, entry,
         identity, code, execution, acquisition='drain', stop_after_monitoring=None):
    from training import configure_tf
    configure_tf()
    # Before any model work, and before the inputs are frozen, so a process that cannot
    # produce a comparable run leaves nothing but its own refusal.
    tensorflow = require_configured_tf('the annotated arm')
    from threadpoolctl import threadpool_limits
    thread_limit = None
    from flwr.server.history import History
    from flwr.server.strategy.aggregate import aggregate
    from omegaconf import OmegaConf
    import improved_server as server
    from model import load_model
    from seeding import seed_everything
    final = int(manifest['final_round'])
    release_lag = int(manifest['label_release_lag'])
    initial_rounds = int(manifest['initial_training_rounds'])
    total_budget = int(cfg['annotation']['total_budget'])
    # The client and class counts are the corpus's declaration, never a literal.
    K = len(manifest['clients'])
    num_classes = int(manifest.get('num_classes', 8))
    arriving = [int(a[0]) for a in sorted(manifest.get('arrivals', []), key=lambda a: (a[1], a[0]))]
    feedback, adaptation = cfg['annotation']['feedback'], cfg['annotation']['adaptation']
    adaptive = adaptation == 'enabled'
    observation_identity.snapshot_procedure(output, entry)
    if entry.get('transfer') is not None:
        # The declaration, both computed differences and the record it read, beside
        # started.json, so what this run carried is on its own record.
        write(output / 'transfer.json', entry['transfer'])
    source = entry.get('calibration_source')
    if source is not None and not source['same_source']:
        print(f'calibration record from other source: record procedure '
              f'{str(source["record_procedure_identity"])[:16]}, this run '
              f'{str(source["run_procedure_identity"])[:16]}; differing files '
              f'{", ".join(source["differing_source_files"])}', flush=True)
    (output / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(output / 'server.log')], force=True)
    for cid in range(K):
        logger = logging.getLogger(f'client-{cid}')
        logger.addHandler(logging.FileHandler(output / f'client-{cid}.log'))
        logger.propagate = False
    start = time.time()
    # Held read-only for the run: entry and exit hashes cannot see an edit that is undone
    # in between. Modes are recorded so a killed run can be restored by hand.
    frozen = observation_identity.freeze_inputs(data, entry['inventory'])
    # Everything after the freeze is inside the guard, so a failure while writing
    # metadata, initialising the server or opening the test arrays restores the inputs'
    # modes before it propagates.
    try:
        thread_limit = threadpool_limits(limits=2)
        write(output / 'input_modes.json', frozen)
        watch = MemoryWatch()
        watch.thread.start()
        # Which initial classes each client's history lacks: where every list is empty,
        # the gate-3 population selector cannot change a known-only run at any client.
        without_history = initial_history_coverage(data, range(K), known_only)
        write(output / 'started.json', {'host': os.uname().nodename, 'started_unix': start,
              'history_covers_initial_classes': not any(without_history.values()),
              'initial_classes_without_history': {str(c): v for c, v in without_history.items()},
              'base': entry['procedure_identity'], 'code': code, 'code_identity': identity,
              'seed': seed, 'role': role, 'acquisition': acquisition,
              # the gate-3 population as the configuration carries it, which is what the
              # clients read, rather than the argument it came from
              'gate3_population': cfg['annotation']['gate3_population'],
              'feedback': feedback, 'adaptation': adaptation, 'clients': K, 'num_classes': num_classes,
              'condition': observation_identity.condition_name(manifest),
              'scope_permissions': entry.get('scope_permissions') or [],
              'transfer': bool(entry.get('transfer')),
              # the record's procedure identity beside this run's, and the source files
              # whose hashes differ; None for a producer
              'calibration_source': entry.get('calibration_source'),
              'calibration_record_digest': entry.get('calibration_record_digest'),
              # recorded, never compared: which checks read this run
              'verification_identity': entry.get('verification_identity'),
              'arm': 'known_only_calibration' if known_only else 'annotated',
              'reserved_seeds': reserved_seeds,
              'procedure_identity': entry['procedure_identity'], 'provenance': entry['provenance'],
              'procedure_version': entry['components']['procedure_version'],
              'runtime': entry['components']['runtime'], 'tensorflow': tensorflow,
              **execution, 'final_round': final,
              'scope': 'production annotation core'})
        ocfg = OmegaConf.create(cfg)
        server._initialize_anomaly_detection(ocfg)
        config_fn = server.get_on_fit_config(ocfg.config_fit)
        seed_everything(seed)
        other = server._client_knowledge_state.has_other_class
        model = load_model(46, server._client_knowledge_state.model_architecture_classes, .001,
                           has_other_class=other)
        weights = model.get_weights()
        server._server_model = model
        tx = np.load(data / 'test_x.npy', mmap_mode='r')
        ty = np.load(data / 'test_y.npy', mmap_mode='r')
        history = History()
        confirmations = []
        would_confirm_events = []
        # One pool for the whole run, so the interpreter and TensorFlow start-up costs are
        # paid once per worker rather than once per client-round. At one worker this
        # creates no pool and calls the same body in this process, in cid order.
        executor = ClientExecutor(
            execution['concurrent_clients'], setup=client_setup, log_path=output/'stdout.log',
            setup_payload={'data': str(data), 'output': str(output), 'seed': seed,
                           'known_only': bool(known_only), 'release_lag': release_lag,
                           'initial_rounds': initial_rounds, 'total_budget': total_budget,
                           'num_classes': num_classes, 'clients': K,
                           'replay': bool(cfg['annotation'].get('replay', False)),
                           'initial_classes': [int(c) for c in manifest['initial_classes']],
                           'worker_process': execution['concurrent_clients'] > 1})
    except BaseException:
        observation_identity.thaw_inputs(frozen)
        if 'watch' in locals():
            watch.stop.set()
            if watch.thread.ident is not None:
                watch.thread.join(timeout=2)
        if thread_limit is not None:
            thread_limit.restore_original_limits()
        raise
    # A version-2 calibration producer stops after its last monitoring round: it is
    # observational, so nothing after the monitoring horizon enters its stream score, and the
    # record requires its reports through that horizon only. Its configuration keeps the
    # declared design's final round, so its calibration scope is the consumers'.
    # `stop_after_monitoring=False` runs a producer to the design's final round, which only
    # the check that the two give the same monitoring prefix needs.
    last = final
    if stop_after_monitoring is None:
        stop_after_monitoring = role == 'calibration' and 'evidence' in cfg['annotation']
    if stop_after_monitoring:
        last = initial_rounds + int(cfg['annotation']['stream']['monitoring_rounds'])
    try:
        for rd in range(1, last+1):
            tick = time.time()
            fit_config = config_fn(rd)
            known = list(server._client_knowledge_state.trained_specific_classes)
            mapping = {int(c): int(server._client_knowledge_state.get_model_class(c)) for c in known}
            received, reports = [], []
            # Serial passes the run's own watch, so the guard and the peak are one object;
            # workers each keep their own and report it back to be folded in.
            serial = executor.workers == 1
            payload = {'round': rd, 'weights': weights, 'fit_config': fit_config,
                       'known': known, 'mapping': mapping,
                       'knowledge': copy.deepcopy(server._client_knowledge_state)}
            results = executor.map(client_step, range(K),
                                   [{**payload, 'watch': watch if serial else None}]*K)
            for cid, result in enumerate(results):
                post = [np.asarray(w) for w in result['weights']]
                received.append((post, result['examples']))
                reports.append(result['report'])
                np.savez(output / f'r{rd:02d}-c{cid}.npz', *post)
                counts = result['fitted_by_class']
                write(output / f'r{rd:02d}-c{cid}.json', {**result['report'], 'fitted_by_class': counts,
                    'known_classes': result['known_classes'], 'ledger_entries': result['ledger_entries'],
                    'pid': result['pid'], **({'replay': result['replay']} if result.get('replay') else {})})
                print(f'ROUND {rd}/{final} client {cid}: fitted={result["distinct_fitted"]:,}; arrivals={ {c: int(counts[c]) for c in arriving} }; labels={result["ledger_entries"]:,}; seconds={result["report"]["fit_seconds"]:.1f}', flush=True)
                if result['tensorflow'] != tensorflow:
                    raise RuntimeError(
                        f'client {cid} computed under TensorFlow settings '
                        f'{result["tensorflow"]} and the parent under {tensorflow}')
                if not serial:
                    watch.fold(result['memory'])
            watch.check()
            weights = aggregate(received)
            total = sum(n for _, n in received)
            for i, w in enumerate(weights):
                np.testing.assert_allclose(w, sum(v[i].astype(np.float64)*n for v, n in received)/total, rtol=2e-5, atol=2e-6)
            # Rebuilt each round rather than carried out of the client loop. The serial
            # backend runs the client body in this process, and its `clear_session()` calls
            # reset the global state a model built earlier would be evaluated against; under
            # a pool there is no client model in this process at all. The random
            # initialisation is discarded by `set_weights`, and expansion draws the new
            # neuron from its own seeded generator, so the round's artefacts do not depend
            # on the RNG state this rebuild leaves behind.
            model = load_model(46, len(known)+(1 if other else 0), .001, has_other_class=other)
            model.set_weights(weights)
            np.savez(output / f'r{rd:02d}-aggregate.npz', *weights)
            server.aggregate_fit_metrics([(n, report) for (_, n), report in zip(received, reports)])
            ann, confirmed = server._process_annotation_reports(rd)
            if known_only and confirmed:
                raise AssertionError('unknown confirmation in known-only calibration')
            history.add_metrics_centralized(rd, ann)
            # Ground-truth evaluation is downstream of the annotation-only decisions.
            evaluated = evaluate(model, tx, ty, mapping, watch, other, num_classes)
            would_confirm = []
            if not adaptive:
                # The non-adaptive reference: the server's decision runs as in every other
                # role; what it would have confirmed, the whole
                # eligible set and not only the head of the queue, is recorded as a
                # diagnostic event, and no neuron is appended. The known set and the head
                # stay the initial ones, and unconfirmed labels stay outside fitting.
                would_confirm = [int(c) for c in str(ann.get('ann_eligible', '')).split(',') if c]
                confirmed = []
                if would_confirm:
                    would_confirm_events.append({'round': rd, 'classes': would_confirm})
            model = confirm_classes(server, model, confirmed, rd, seed)
            weights = model.get_weights()
            np.savez(output / f'r{rd:02d}-next.npz', *weights)
            confirmations.extend({'round': rd, 'class': int(c)} for c in confirmed)
            record = {'round': rd, 'seconds': time.time()-tick, 'elapsed_seconds': time.time()-start,
                      'mapping': mapping, 'annotation': ann, 'confirmations': confirmations,
                      **({'would_confirm': would_confirm} if not adaptive else {}),
                      **evaluated, **watch.report()}
            write(output / f'r{rd:02d}-aggregate.json', record)
            write(output / 'progress.json', {**record, 'final_round': final, 'last_round': last,
                  'estimated_remaining_seconds_at_latest_rate': record['seconds']*(last-rd)})
            with (output / 'history.pkl').open('wb') as f:
                pickle.dump(history, f)
            print(f'ROUND {rd} COMPLETE: {record["seconds"]:.1f}s; arrival recall={ {c: round(record["recall"][c], 4) for c in arriving} }; '
                  f'confirmations={confirmations}' + (f'; would confirm={would_confirm}' if not adaptive else ''), flush=True)
        current_identity, _ = code_identity()
        # The inputs are rehashed file by file against the entry inventory.
        observation_identity.verify_unchanged(data, entry['inventory'])
        # `overrides` is this run's provenance label, naming the execution backend.
        overrides = ('serial_observation20' if execution['concurrent_clients'] == 1
                     else f'pool{execution["concurrent_clients"]}_observation20')
        (output / 'machine.txt').write_text(
            f'host={os.uname().nodename}\nseed={seed}\nrole={role}\nacquisition={acquisition}\n'
            f'gate3_population={cfg["annotation"]["gate3_population"]}\n'
            f'feedback={feedback}\nadaptation={adaptation}\n'
            f'base={entry["procedure_identity"]}\ncode={identity}\ncode_at_end={current_identity}\n'
            f'manifest_sha256={entry["provenance"]["manifest_sha256"]}\n'
            f'reserved={reserved_seeds or "none"}\noverrides={overrides}\n')
        if current_identity != identity:
            raise RuntimeError('code changed during run')
        (output / 'timing.txt').write_text(f'{time.time()-start:.3f} seconds\n')
        write(output / 'complete.json', {'rounds': last, 'client_fits': last*K, 'seconds': time.time()-start,
              'final_round': final, 'stopped_after_monitoring': bool(last < final),
              'base': entry['procedure_identity'], 'code_identity': identity,
              'role': role, 'feedback': feedback, 'adaptation': adaptation,
              'confirmations': confirmations, 'would_confirm': would_confirm_events,
              'final_metrics': record, **watch.report()})
    except BaseException as exc:
        write(output / 'failed.json', {'error': repr(exc), 'seconds': time.time()-start, **watch.report()})
        raise
    finally:
        executor.close()
        observation_identity.thaw_inputs(frozen)
        watch.stop.set()
        watch.thread.join(timeout=2)
        thread_limit.restore_original_limits()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DEFAULT)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--known-only', action='store_true', default=None,
                    help='optional; derived from --role, and refused if it contradicts it')
    ap.add_argument('--calibration', type=Path)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--role', choices=[r for r in observation_identity.ROLES if r != 'reference'], required=True,
                    help='calibration produces a record under observational feedback; control, arrival '
                         'and nonadaptive consume one; nonadaptive never grows its head')
    ap.add_argument('--workers', type=int, default=ANNOTATED_WORKERS,
                    help='client processes run at once; 1 is serial and is the default. The '
                         'backend is in the calibration scope, so a pooled run needs a record '
                         'calibrated under a pool of the same size')
    ap.add_argument('--acquisition', choices=ACQUISITION_POLICIES, default='session',
                    help='session is the method arm and the only producer policy; periodic is '
                         'the region-balanced control; drain is the capacity configuration')
    ap.add_argument('--gate3-population', choices=GATE3_POPULATIONS, default='unconfirmed',
                    help='gate 3\'s population: unconfirmed, the default, leaves '
                         'the federation\'s confirmed classes out; unrepresented includes '
                         'every labelled class the candidate '
                         'does not represent. '
                         'Recorded in started.json; outside the '
                         'calibration scope, since it is inert on a known-only stream')
    ap.add_argument('--reserved-seeds',
                    help='required for --role calibration: the seeds held back for control '
                         'evaluation, which the record it produces must carry')
    ap.add_argument('--transfer', type=Path,
                    help='a consumer reading a record derived under another corpus design: '
                         'the declaration naming every difference it carries, at the '
                         'identity and at the configuration level')
    ap.add_argument('--record-digest',
                    help='a consumer: the digest of the calibration it must read '
                         '(python calibration_compat.py digest RECORD_FILE); any other record '
                         'is refused before it is used')
    a = ap.parse_args()
    run(a.data.resolve(), a.output.resolve(), a.known_only, a.calibration, a.seed, a.role,
        a.reserved_seeds, a.workers, a.acquisition, a.transfer, record_digest=a.record_digest,
        gate3_population=a.gate3_population)
