"""The chronological full-label reference.

Supervised FedAvg on the traffic the method is presented, with every presented
observation's label supplied. It shares with the method arm the historical fitting rows,
the arrival stream's exact observations and rounds, the learner (`fit_indexed`: the
production architecture, Adam, one local epoch, 32-row batches), Flower's weighted
aggregation, the evaluation function and the common test population.

- **Initial outputs.** The head starts at the declared initial classes, built the way
  the method builds it: `seed_everything(seed)` then `load_model` at that width.
- **Release.** A window presented in round r is fittable from round r + label_release_lag,
  the method's round order. Rows of later windows, owned rows no window presents, and the
  calibration and validation roles are never fitted.
- **Expansion.** A class gets an output before the first round in which any client can fit
  a labelled row of it, through the method's own `ModelExpansionManager` with its
  glorot-uniform rule, re-seeded as the method's confirmation is, and the class takes the
  next neuron in learning order through the method's `ClientKnowledgeState`. Existing
  weights are preserved exactly, and checked. The method's confirmation threshold is not
  applied, because the reference receives correct labels directly; that difference is part
  of the combined workflow comparison.
- **Records.** Historical supervision, distinct stream labels supplied, labels newly
  supplied in the round, fitted rows and training presentations are recorded separately.

No detector, alarm or annotation selection runs. The comparison with the method measures
their combined consequences, not the isolated effect of annotation count.
"""
import argparse
import gc
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import psutil

import observation_identity
from build_observation_data import DEFAULT, STREAM_DESIGN, arriving_rows, sha, write
from observation_execution import ClientExecutor, Tee, execution_settings


# TensorFlow can retain Python generator factories after a fit. Factories must
# capture only a token, never an entire client array or annotated fitting buffer.
_BATCH_INPUTS = {}


def _gather_batch(token, start):
    x, y, selected, watch = _BATCH_INPUTS[token]
    watch.check()
    idx = selected[start:start+8192]
    return np.asarray(x[idx], np.float32)[:, :, None], np.asarray(y[idx], np.int32)


class MemoryWatch:
    """Poll this process and every descendant, and stop the run if the margin is lost.

    The tree, not this process alone: with a worker pool the fitting happens in children,
    and a parent-only figure would report a run using almost nothing.

    RSS can count shared or multiply mapped pages more than once. USS counts unique
    pages, including private file-backed pages. Both are recorded beside available
    memory and swap; none alone establishes a full-run memory bound.
    """

    MARGIN = 8*1024**3

    def __init__(self):
        self.stop = threading.Event()
        self.breached = threading.Event()
        self.peak_rss = 0
        self.peak_uss = 0
        self.peak_processes = 0
        self.min_available = float('inf')
        self.swap_start = psutil.swap_memory().used
        self.max_swap_growth = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _tree(self):
        me = psutil.Process()
        rss = uss = alive = 0
        for proc in [me] + me.children(recursive=True):
            try:
                info = proc.memory_full_info()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            alive += 1
            rss += info.rss
            uss += getattr(info, 'uss', 0)
        return rss, uss, alive

    def _run(self):
        while not self.stop.is_set():
            available = psutil.virtual_memory().available
            self.min_available = min(self.min_available, available)
            rss, uss, alive = self._tree()
            self.peak_rss = max(self.peak_rss, rss)
            self.peak_uss = max(self.peak_uss, uss)
            self.peak_processes = max(self.peak_processes, alive)
            self.max_swap_growth = max(self.max_swap_growth, psutil.swap_memory().used-self.swap_start)
            if available < self.MARGIN:
                self.breached.set()
            self.stop.wait(1)

    def check(self):
        if self.breached.is_set():
            raise MemoryError('8 GiB available-memory margin breached')

    def fold(self, report):
        """Merge a worker's own report, so a peak inside a child is not lost.

        The parent and child samplers can both miss spikes between samples. A breach
        reported by either stops the run
        here too, since the margin is a property of the machine, not of one process.
        """
        if not report:
            return
        self.peak_rss = max(self.peak_rss, report.get('peak_process_rss_bytes', 0))
        self.peak_uss = max(self.peak_uss, report.get('peak_process_uss_bytes', 0))
        available = report.get('minimum_system_available_bytes')
        if available is not None:
            self.min_available = min(self.min_available, available)
        self.max_swap_growth = max(self.max_swap_growth, report.get('maximum_system_swap_growth_bytes', 0))
        if not report.get('memory_margin_passed', True):
            self.breached.set()

    def report(self):
        return {'peak_process_rss_bytes': self.peak_rss,
                'peak_process_uss_bytes': self.peak_uss,
                'peak_tree_processes': self.peak_processes,
                'minimum_system_available_bytes': self.min_available,
                'maximum_system_swap_growth_bytes': self.max_swap_growth,
                'memory_margin_passed': not self.breached.is_set()}


def stream_design(manifest):
    """The stream declaration this corpus was built to.

    A manifest that carries no `arrivals` falls back to the production schedule. The window
    size and interval count come
    from the manifest either way, so a fixture corpus is checked against its own design.
    """
    return {**STREAM_DESIGN,
            'window_size': manifest['window_size'],
            'observation_intervals': manifest['observation_intervals'],
            'initial_classes': tuple(manifest['initial_classes']),
            # The round order is the corpus's too, so a corpus declaring another
            # initial-training length or lag is released on its own clock, in step with the
            # method arm. The production values apply only where the manifest declares none.
            'initial_training_rounds': int(manifest.get('initial_training_rounds',
                                                        STREAM_DESIGN['initial_training_rounds'])),
            'label_release_lag': int(manifest.get('label_release_lag', STREAM_DESIGN['label_release_lag'])),
            'arrivals': tuple(tuple(a) for a in manifest.get('arrivals', STREAM_DESIGN['arrivals'])),
            # the per-client, per-window truth of a schema-2 corpus; the flat triples above
            # are exact only for a per-holder presentation without a source
            'arrival_presentation': manifest.get('arrival_presentation')}


def expected_released(design, cls, cid, intervals_released):
    """Rows of `cls` this client has been shown in its first `intervals_released` windows:
    the manifest's presentation table where the corpus records one, the per-holder triple
    otherwise."""
    table = design.get('arrival_presentation') or {}
    if str(int(cls)) in table:
        return int(np.asarray(table[str(int(cls))], dtype=np.int64)[:intervals_released, cid].sum())
    return arriving_rows(design, cls, intervals_released)


def released_rows(fit, windows, rd, t0=3, lag=1):
    n = max(0, min(len(windows), rd-t0-lag))
    return np.concatenate((fit, windows[:n].ravel())), n


def fit_indexed(model, x, y, rows, seed, watch):
    import tensorflow as tf
    from training import ordinary_order
    order = ordinary_order(len(rows), seed)
    selected = rows[order]
    count = len(selected)
    token = uuid.uuid4().hex
    _BATCH_INPUTS[token] = (x, y, selected, watch)
    def chunks():
        for start in range(0, count, 8192):
            yield _gather_batch(token, start)
    ds = tf.data.Dataset.from_generator(chunks, output_signature=(
        tf.TensorSpec((None, 46, 1), tf.float32), tf.TensorSpec((None,), tf.int32)))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    ds = ds.unbatch().batch(32).prefetch(2).with_options(options)
    steps = (len(rows)+31)//32
    assert int(model.optimizer.iterations.numpy()) == 0
    try:
        h = model.fit(ds, epochs=1, steps_per_epoch=steps, verbose=0)
    finally:
        _BATCH_INPUTS.pop(token, None)
    assert int(model.optimizer.iterations.numpy()) == steps
    loss = float(h.history['loss'][-1])
    assert np.isfinite(loss) and all(np.isfinite(w).all() for w in model.get_weights())
    return loss, steps


def confusion(model, x, y, watch, num_classes=8):
    """The square confusion over the design's classes, true class by row."""
    import tensorflow as tf
    n = int(num_classes)
    predict = tf.function(lambda v: tf.argmax(model(v, training=False), axis=1),
                          input_signature=[tf.TensorSpec([None, 46, 1], tf.float32)])
    result = np.zeros((n, n), dtype=np.int64)
    for start in range(0, len(y), 4096):
        watch.check()
        pred = predict(np.asarray(x[start:start+4096], np.float32)[:, :, None]).numpy()
        result += np.bincount(np.asarray(y[start:start+4096])*n+pred, minlength=n*n).reshape(n, n)
    assert result.sum() == len(y)
    return result


def metrics(cm):
    n = cm.shape[0]
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    recall = np.divide(cm.diagonal(), support, out=np.zeros(n), where=support != 0)
    precision = np.divide(cm.diagonal(), predicted, out=np.zeros(n), where=predicted != 0)
    return {'confusion_columns': [f'class{i}' for i in range(n)],
            'confusion_rows': [f'class{i}' for i in range(n)],
            'recall': recall.tolist(), 'precision': precision.tolist(),
            'f1': np.divide(2*recall*precision, recall+precision, out=np.zeros(n), where=recall+precision != 0).tolist(),
            'benign_false_attacks_per_100000': float((support[0]-cm[0, 0])*100000/support[0])}


def arriving_classes(manifest):
    """The classes the corpus's declared schedule brings, in onset order, for the round log."""
    return [int(a[0]) for a in sorted(manifest.get('arrivals', STREAM_DESIGN['arrivals']), key=lambda a: (a[1], a[0]))]


# ------------------------------------------------------------------ release and the head
def client_rows(fit, windows, rd, t0, lag):
    """What one client may fit at round `rd`: its historical fitting rows and every window
    whose presentation round plus the release lag has been reached. Returns the rows, the
    number of released windows and the released stream rows alone.

    Window m (1-based) is presented in round m + t0 and fittable from m + t0 + lag, so
    exactly the first max(0, min(M, rd - t0 - lag)) windows are released."""
    rows, n = released_rows(fit, windows, rd, t0=t0, lag=lag)
    assert n == max(0, min(len(windows), rd-t0-lag))
    stream = np.asarray(windows[:n]).ravel()
    # The clock, stated independently of the slice: no released window is presented later
    # than rd - lag, and nothing from a later window is in the fit.
    assert all(m+t0+lag <= rd for m in range(1, n+1))
    if n < len(windows):
        assert not np.isin(rows, np.asarray(windows[n:]).ravel()).any(), 'a future window reached the fit'
    return rows, n, stream


def presented_windows(rd, t0, M):
    """Windows presented by the end of round `rd`: window m is presented in round m + t0.

    Every presented observation's label is supplied when it is presented, so this is what
    the reference's label expenditure counts. The fit sees the same labels one release lag
    later (`client_rows`), so counting labels there would understate expenditure by one
    window a client for as long as windows are still being presented."""
    return max(0, min(M, rd-t0))


def first_eligible_rounds(data, K, t0, lag, final):
    """The first round in which any client can fit a labelled row of each class.

    Historical classes are fittable from round 1. A stream class is fittable from the
    earliest presentation of it at any client plus the release lag. Read from the corpus's
    own arrays, so a heterogeneous presentation is handled as it was built."""
    first = {}
    for cid in range(K):
        y = np.load(Path(data)/f'y{cid}.npy', mmap_mode='r')
        with np.load(Path(data)/f'roles{cid}.npz') as roles:
            fit, windows = roles['fit'], roles['windows']
            for c in np.unique(np.asarray(y[fit])):
                first[int(c)] = 1
            for m, w in enumerate(windows, 1):
                eligible = m+t0+lag
                if eligible > final:
                    break
                for c in np.unique(np.asarray(y[w])):
                    first[int(c)] = min(first.get(int(c), eligible), eligible)
    return dict(sorted(first.items()))


def initial_model(seed, initial):
    """The method arm's initial learner: `seed_everything(seed)`, then `load_model` at the
    declared initial width with no Other output, as `run_observation_annotated._run` does."""
    from model import load_model
    from seeding import seed_everything
    seed_everything(seed)
    return load_model(46, len(initial), .001, has_other_class=False)


def expand_head(model, knowledge, classes, seed, expander):
    """Append one output per class in `classes`, in the order given, by the method's
    expansion (`run_observation_annotated.confirm_classes`): re-seed once, then
    `expand_model_for_new_threat` with glorot-uniform, and register each class in the
    knowledge state so it takes the next neuron. Every existing weight is checked to survive
    exactly. Returns the model and one record per class."""
    from seeding import seed_everything
    seed_everything(seed)
    events = []
    for cls in classes:
        old = model.output_shape[-1]
        before = [np.array(w) for w in model.get_weights()]
        model, result = expander.expand_model_for_new_threat(
            current_model=model, new_threat_class=old, num_features=46, learning_rate=.001,
            strategy='glorot_uniform')
        if not result.success:
            raise RuntimeError(f'expansion for class {cls} failed: {result.error_message}')
        after = model.get_weights()
        assert after[-2].shape == (before[-2].shape[0], old+1) and after[-1].shape == (old+1,)
        for a, b in zip(before[:-2], after[:-2]):
            assert np.array_equal(a, b), 'expansion changed a hidden layer'
        assert np.array_equal(after[-2][:, :old], before[-2]), 'expansion changed an existing output weight'
        assert np.array_equal(after[-1][:old], before[-1]), 'expansion changed an existing output bias'
        knowledge.add_confirmed_threat(int(cls))
        assert knowledge.get_model_class(int(cls)) == old, 'the class did not take the appended neuron'
        events.append({'class': int(cls), 'neuron': int(old)})
    return model, events


def rows_digest(rows):
    return hashlib.sha256(np.sort(np.asarray(rows, dtype=np.int64)).tobytes()).hexdigest()


# ------------------------------------------------------------------ the client body
# Module level and free of run() state, so a spawned worker reaches it by name. The
# serial path calls exactly these functions in cid order, so the two backends differ in
# where the work happens and in nothing else.
def client_setup(payload):
    """Once per worker process, and once in this process when serial.

    A worker gets its own memory watch, started here and running for the life of the
    process, so the guard holds inside the process doing the fitting and a spike between
    the parent's one-second samples is still seen. Serial passes the run's own watch in
    the payload instead, so there is one object rather than two.
    """
    from training import configure_tf
    configure_tf()
    state = dict(payload)
    if state.pop('worker_watch', False):
        watch = MemoryWatch()
        watch.thread.start()
        state['watch'] = watch
    return state


def fit_client(state, cid, payload):
    """One client's chronological round: release the prefix, fit it under the round's head,
    hand back weights and the separated counts."""
    import tensorflow as tf
    from model import load_model
    from seeding import seed_everything

    data, seed, rd = Path(state['data']), state['seed'], payload['round']
    watch = payload.get('watch') or state['watch']
    model = None
    try:
        watch.check()
        tf.keras.backend.clear_session()
        gc.collect()
        seed_everything(seed, offset=cid)
        num_classes = int(state.get('num_classes', 8))
        mapping = {int(k): int(v) for k, v in payload['mapping'].items()}
        width = int(payload['width'])
        assert sorted(mapping.values()) == list(range(width)), 'the mapping does not cover the head'
        model = load_model(46, width, .001, has_other_class=False)
        model.set_weights([np.asarray(w) for w in payload['weights']])
        design = state.get('design') or STREAM_DESIGN
        t0, lag = design['initial_training_rounds'], design['label_release_lag']
        x = np.load(data/f'x{cid}.npy', mmap_mode='r')
        y = np.load(data/f'y{cid}.npy', mmap_mode='r')
        with np.load(data/f'roles{cid}.npz') as roles:
            fit, windows = roles['fit'], roles['windows']
            rows, n, stream = client_rows(fit, windows, rd, t0, lag)
            _, previous, _ = client_rows(fit, windows, rd-1, t0, lag)
            released_new = np.asarray(windows[previous:n]).ravel()
            shown = presented_windows(rd, t0, len(windows))
            supplied = np.asarray(windows[:shown]).ravel()
            supplied_new = np.asarray(windows[presented_windows(rd-1, t0, len(windows)):shown]).ravel()
            assert not np.intersect1d(rows, np.concatenate((roles['cal'], roles['val']))).size
        assert len(rows) == len(np.unique(rows))
        # Owned rows that no window presents are never fitted: every fitted row is either
        # historical fitting or a released stream row.
        allowed = np.zeros(len(y), dtype=bool)
        allowed[fit] = True
        allowed[stream] = True
        assert allowed[rows].all(), 'a row outside history and the released stream reached the fit'
        labels = np.asarray(y)
        counts = np.bincount(labels[rows], minlength=num_classes)
        # Derived from the declared arrival schedule rather than repeated as literals, so
        # a stream built to a different design is checked against its own prevalence, per
        # client where the presentation differs between clients.
        for cls, _, _ in design['arrivals']:
            expected = expected_released(design, cls, cid, n)
            assert counts[cls] == expected, (
                f'client {cid} round {rd}: {counts[cls]} rows of class {cls} released, '
                f'design declares {expected} after {n} intervals')
        # Dataset classes to neurons. A released row of a class with no output would be a
        # fit before expansion, which the server's order is meant to make impossible.
        lookup = np.full(num_classes, -1, dtype=np.int32)
        for cls, neuron in mapping.items():
            lookup[cls] = neuron
        targets = lookup[labels]
        unmapped = sorted({int(c) for c in labels[rows][targets[rows] < 0]})
        assert not unmapped, f'client {cid} round {rd}: released rows of {unmapped} have no output'
        before = time.time()
        loss, steps = fit_indexed(model, x, targets, rows, seed+cid, watch)
        report = {'cid': cid, 'round': rd, 'released_windows': int(n), 'head_width': width,
                  # Historical supervision, kept apart from stream labels.
                  'historical_rows': int(len(fit)),
                  'historical_by_class': np.bincount(labels[fit], minlength=num_classes).tolist(),
                  # Labels supplied: every observation presented so far, counted in the
                  # round it is presented, which is the expenditure. A label is supplied
                  # once; refitting it in a later round is a presentation, not a label.
                  'stream_labels_supplied': int(supplied.size),
                  'stream_labels_supplied_new': int(supplied_new.size),
                  'stream_labels_supplied_by_class': np.bincount(labels[supplied], minlength=num_classes).tolist(),
                  # Labels released: the same labels once the release lag lets them be fitted.
                  'stream_labels_released': int(stream.size),
                  'stream_labels_released_new': int(released_new.size),
                  'distinct_fitted': int(len(rows)), 'fitted_by_class': counts.tolist(),
                  'fitted_rows_sha256': rows_digest(rows),
                  # One local epoch: each fitted row is presented to the optimiser once this
                  # round, and again in every later round it stays released.
                  'training_presentations': int(len(rows)),
                  'optimizer_steps': int(steps), 'loss': loss, 'seconds': time.time()-before,
                  'pid': os.getpid()}
        return {'weights': model.get_weights(), 'examples': int(len(rows)), 'report': report,
                'memory': watch.report()}
    finally:
        del model


def run(data, output, seed=42, final=None, workers=1):
    manifest = json.loads((data / 'manifest.json').read_text())
    # The endpoint is the corpus's declared one, which verify_design and the procedure
    # identity both bind. Passing a different one is refused rather than silently run.
    declared = int(manifest['final_round'])
    final = declared if final is None else int(final)
    if final != declared:
        raise ValueError(f'the corpus declares final_round {declared}, not {final}')
    entry = observation_identity.verify_entry(
        data, manifest, 'reference', seed,
        required=('test_x.npy', 'test_y.npy', 'scaler.npz', 'source_files.json'))
    execution = execution_settings(workers)
    if output.exists():
        raise FileExistsError(f'{output}: preserve existing attempt')
    output.mkdir(parents=True)
    with Tee(output/'stdout.log'):
        try:
            return _run(data, output, seed, final, manifest, entry, execution)
        except BaseException as exc:
            if not (output/'failed.json').exists():
                write(output/'failed.json', {'error': repr(exc)})
            raise


def _run(data, output, seed, final, manifest, entry, execution):
    # The client and class counts are the corpus's declaration, never a literal.
    K = len(manifest['clients'])
    num_classes = int(manifest.get('num_classes', 8))
    arriving = arriving_classes(manifest)
    design = stream_design(manifest)
    initial = [int(c) for c in manifest['initial_classes']]
    t0, lag = int(manifest['initial_training_rounds']), int(manifest['label_release_lag'])
    # Held read-only for the run, as the method arm's inputs are. A reference that
    # left them writable would be measured on a population nothing protected.
    frozen = observation_identity.freeze_inputs(data, entry['inventory'])
    # Everything after the freeze is inside the guard, as in the annotated runner, so a
    # failure while initialising TensorFlow, copying source, writing metadata or opening
    # the test arrays restores the inputs' modes before it propagates.
    try:
        write(output/'input_modes.json', frozen)
        watch = MemoryWatch()
        watch.thread.start()
        start = time.time()
        from training import configure_tf
        tf = configure_tf()
        from knowledge import ClientKnowledgeState
        from model import load_model
        from model_expansion import ModelExpansionManager
        from flwr.server.strategy.aggregate import aggregate
        # The method arm's own evaluation, so the two arms' metrics are one computation.
        from run_observation_annotated import evaluate
        first_eligible = first_eligible_rounds(data, K, t0, lag, final)
        missing = sorted(set(initial) - set(first_eligible))
        if missing:
            raise ValueError(f'initial classes {missing} have no historical fitting row at any client')
        code = observation_identity.snapshot_procedure(output, entry)
        write(output / 'started.json', {'started_unix': start, 'host': os.uname().nodename,
            'data_manifest_sha256': sha(data / 'manifest.json'), 'seed': seed, 'arm': 'chronological',
            'base': entry['procedure_identity'], 'provenance': entry['provenance'],
            'runtime': entry['components']['runtime'],
            'final_round': final, 'clients': K, 'num_classes': num_classes, **execution, 'batch_size': 32,
            'local_epochs': 1, 'scaler': 'frozen historical fitting',
            'head': f'expanding from the {len(initial)} declared initial classes',
            'initial_classes': initial,
            'expansion': 'ModelExpansionManager glorot_uniform, seed_everything(seed) before each '
                         'round\'s expansions, learning order by ClientKnowledgeState; a class gains '
                         'its output before the first round any client can fit a labelled row of it',
            'first_eligible_round': {str(c): r for c, r in first_eligible.items()},
            'label_release_lag': lag,
            'release': f'window m, presented in round m+{t0}, is fittable from round m+{t0}+{lag}',
            'code': code,
            'scope': 'chronological full-label reference: every presented observation\'s label, '
                     'released one round after presentation; no discovery or annotation selection'})
        knowledge = ClientKnowledgeState(initial, num_classes, has_other_class=False)
        expander = ModelExpansionManager(logging.getLogger('chronological-expansion'))
        model = initial_model(seed, initial)
        weights = model.get_weights()
        test_x = np.load(data / 'test_x.npy', mmap_mode='r')
        test_y = np.load(data / 'test_y.npy', mmap_mode='r')
        expected_test_counts = np.bincount(test_y, minlength=num_classes)
        rounds, expansions = [], []
        totals = {'training_presentations': 0, 'optimizer_steps': 0}
        # One pool for the whole run, so the interpreter and TensorFlow start-up costs
        # are paid once per worker rather than once per client-round.
        executor = ClientExecutor(execution['concurrent_clients'], setup=client_setup,
                                  log_path=output/'stdout.log',
                                  setup_payload={'data': str(data), 'seed': seed,
                                                 'design': design, 'num_classes': num_classes,
                                                 'worker_watch': execution['concurrent_clients'] > 1})
    except BaseException:
        observation_identity.thaw_inputs(frozen)
        if 'watch' in locals():
            watch.stop.set()
            if watch.thread.ident is not None:
                watch.thread.join(timeout=2)
        raise
    try:
        for rd in range(1, final+1):
            tick = time.time()
            # Before the round's fit: an output for every class a client can first fit now,
            # in class order among those arriving together.
            due = [c for c, r in first_eligible.items() if r <= rd and not knowledge.is_mapped(c)]
            if due:
                width = len(knowledge.trained_specific_classes)
                model = load_model(46, width, .001, has_other_class=False)
                model.set_weights(weights)
                model, events = expand_head(model, knowledge, due, seed, expander)
                weights = model.get_weights()
                expansions.extend({'round': rd, **e} for e in events)
                print(f'ROUND {rd}: head expanded for {[e["class"] for e in events]}', flush=True)
            mapping = {int(c): int(knowledge.get_model_class(c)) for c in knowledge.trained_specific_classes}
            width = len(mapping)
            assert weights[-1].shape == (width,)
            payload = {'round': rd, 'weights': weights, 'mapping': mapping, 'width': width}
            # Serial passes the run's own watch, so the guard and the peak are one
            # object; workers each keep their own and report it back to be folded in.
            serial = executor.workers == 1
            results = executor.map(fit_client, range(K),
                                   [{**payload, 'watch': watch if serial else None}]*K)
            received, reports = [], []
            for cid, result in enumerate(results):
                post = [np.asarray(w) for w in result['weights']]
                received.append((post, result['examples']))
                reports.append(result['report'])
                np.savez(output / f'r{rd:02d}-c{cid}.npz', *post)
                write(output / f'r{rd:02d}-c{cid}.json', reports[-1])
                counts = reports[-1]['fitted_by_class']
                totals['training_presentations'] += reports[-1]['training_presentations']
                totals['optimizer_steps'] += reports[-1]['optimizer_steps']
                print(f'ROUND {rd}/{final} client {cid}: rows={reports[-1]["distinct_fitted"]:,}, '
                      f'arrivals={ {c: counts[c] for c in arriving} }, seconds={reports[-1]["seconds"]:.1f}', flush=True)
                if not serial:
                    watch.fold(result['memory'])
            weights = aggregate(received)
            assert all(np.isfinite(w).all() for w in weights)
            # Independent float64 weighted-mean check of Flower's result.
            total = sum(n for _, n in received)
            for i, w in enumerate(weights):
                expected = sum(v[i].astype(np.float64)*n for v, n in received)/total
                np.testing.assert_allclose(w, expected, rtol=2e-5, atol=2e-6)
            # Rebuilt each round rather than carried across the loop. When serial, the
            # client body calls `clear_session()` in this process once per client, and a
            # model object created before the loop would be evaluated against a global
            # state that has been reset under it.
            model = load_model(46, width, .001, has_other_class=False)
            model.set_weights(weights)
            evaluated = evaluate(model, test_x, test_y, mapping, watch, False, num_classes)
            assert np.array_equal(np.asarray(evaluated['confusion']).sum(axis=1), expected_test_counts)
            record = {'round': rd, 'seconds': time.time()-tick, 'elapsed_seconds': time.time()-start,
                      'mapping': mapping, 'head_width': width,
                      'expanded': [e['class'] for e in expansions if e['round'] == rd],
                      'stream_labels_supplied': sum(r['stream_labels_supplied'] for r in reports),
                      'stream_labels_supplied_new': sum(r['stream_labels_supplied_new'] for r in reports),
                      'stream_labels_released': sum(r['stream_labels_released'] for r in reports),
                      'training_presentations': sum(r['training_presentations'] for r in reports),
                      **evaluated, **watch.report()}
            np.savez(output / f'r{rd:02d}-aggregate.npz', *weights)
            write(output / f'r{rd:02d}-aggregate.json', record)
            rounds.append(record)
            write(output / 'progress.json', {**record, 'final_round': final,
                  'estimated_remaining_seconds_at_latest_rate': record['seconds']*(final-rd)})
            print(f'ROUND {rd} COMPLETE: {record["seconds"]:.1f}s; head={width}; arrival recall={ {c: round(record["recall"][c], 4) for c in arriving} }; benign false attacks/100k={record["benign_false_attacks_per_100000"]:.1f}', flush=True)
        observation_identity.verify_unchanged(data, entry['inventory'])
        last = {r['cid']: r for r in reports}
        write(output / 'complete.json', {'rounds': final, 'client_fits': final*K,
              'seconds': time.time()-start, 'final_metrics': rounds[-1],
              'base': entry['procedure_identity'], 'expansions': expansions,
              'labels': {
                  # A label is supplied once per presented observation; history is apart.
                  'stream_labels_supplied': sum(r['stream_labels_supplied'] for r in reports),
                  'stream_labels_supplied_by_client': [last[c]['stream_labels_supplied'] for c in range(K)],
                  'historical_rows_by_client': [last[c]['historical_rows'] for c in range(K)],
                  'training_presentations': totals['training_presentations'],
                  'optimizer_steps': totals['optimizer_steps']},
              **watch.report(),
              'checks': 'release clock and counts, no future, unpresented, calibration or validation '
                        'row fitted, every fitted class mapped before its first fit, existing '
                        'weights preserved by each expansion, unique fitting rows, finite fits, '
                        'aggregation and test support verified'})
    except BaseException as exc:
        write(output / 'failed.json', {'error': repr(exc), 'seconds': time.time()-start, **watch.report()})
        raise
    finally:
        executor.close()
        observation_identity.thaw_inputs(frozen)
        watch.stop.set()
        watch.thread.join(timeout=2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DEFAULT)
    ap.add_argument('--output', type=Path, default=DEFAULT.parent / 'chronological20-seed42')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=1,
                    help='client processes run at once; 1 is serial and is the default')
    args = ap.parse_args()
    run(args.data.resolve(), args.output.resolve(), args.seed, workers=args.workers)
