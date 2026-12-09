"""One serial, disk-backed conventional FedAvg reference on the expanded observation data.

Every training-partition row is labelled and available from round 1, with a scaler fit on
those rows rather than on the historical fitting set alone. The head is complete over
the corpus's declared classes. There is no stream, no release schedule, no detector and no annotation.
This is the full-access reference, not a count-matched comparison to the observed stream.
"""
import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

import observation_identity
from build_observation_data import DEFAULT, sha, write
from observation_execution import ClientExecutor, Tee, execution_settings
from run_observation_chronological import MemoryWatch, arriving_classes, confusion, fit_indexed, metrics

ROOT = Path(__file__).resolve().parent


def partition_moments(data, clients, watch, scope):
    """Mean and standard deviation of the training rows, in the stored representation.

    The stored features are already standardised by the frozen historical scaler. A
    second standardisation by the mean and variance of these rows is the exact affine
    map onto a scaler fit on the same rows in raw units, because both scalers are
    affine and the historical one cancels.
    """
    n = 0
    total = np.zeros(46, dtype=np.float64)
    square = np.zeros(46, dtype=np.float64)
    for cid in clients:
        x = np.load(data / f'x{cid}.npy', mmap_mode='r')
        for start in range(0, len(x), 65536):
            watch.check()
            block = np.asarray(x[start:start+65536], dtype=np.float64)
            n += len(block)
            total += block.sum(axis=0)
            square += np.square(block).sum(axis=0)
        del x
    mean = total/n
    variance = np.maximum(square/n - np.square(mean), 0.0)
    scale = np.sqrt(variance)
    scale[scale == 0] = 1.0
    return {'rows': n, 'mean': mean, 'scale': scale, 'scope': scope,
            'degenerate_features': int(np.count_nonzero(variance == 0))}


# ------------------------------------------------------------------ the client body
# Module level, so a spawned worker reaches it by name. The serial path calls it in cid
# order in this process, so the two backends differ in where the work happens only.
def client_setup(payload):
    from training import configure_tf
    configure_tf()
    state = dict(payload)
    state['moments'] = {int(cid): {k: np.asarray(v) if k in ('mean', 'scale') else v
                                   for k, v in m.items()}
                        for cid, m in state['moments'].items()}
    if state.pop('worker_watch', False):
        watch = MemoryWatch()
        watch.thread.start()
        state['watch'] = watch
    return state


def fit_client(state, cid, payload):
    """One client's supervised round: every partition row, every round."""
    import tensorflow as tf
    from model import load_model
    from seeding import seed_everything

    data, seed, rd = Path(state['data']), state['seed'], payload['round']
    watch = payload.get('watch') or state['watch']
    watch.check()
    tf.keras.backend.clear_session()
    gc.collect()
    seed_everything(seed, offset=cid)
    num_classes = int(state.get('num_classes', 8))
    model = load_model(46, num_classes, .001, has_other_class=False)
    model.set_weights([np.asarray(w) for w in payload['weights']])
    m = state['moments'][cid]
    x = ScaledView(data/f'x{cid}.npy', m['mean'], m['scale'])
    y = np.load(data/f'y{cid}.npy', mmap_mode='r')
    rows = np.arange(len(y), dtype=np.int64)
    counts = np.bincount(np.asarray(y), minlength=num_classes)
    before = time.time()
    loss, steps = fit_indexed(model, x, y, rows, seed+cid, watch)
    report = {'cid': cid, 'round': rd, 'distinct_fitted': int(len(rows)),
              'fitted_by_class': counts.tolist(), 'optimizer_steps': int(steps),
              'loss': loss, 'seconds': time.time()-before, 'pid': os.getpid()}
    return {'weights': model.get_weights(), 'examples': int(len(rows)), 'report': report,
            'memory': watch.report()}


def run(data, output, seed=None, final=None, scaler='federation', workers=1):
    if scaler not in ('federation', 'client', 'historical'):
        raise ValueError(f'unknown scaler scope: {scaler}')
    manifest = json.loads((data / 'manifest.json').read_text())
    declared = int(manifest['final_round'])
    final = declared if final is None else int(final)
    if final != declared:
        raise ValueError(f'the corpus declares final_round {declared}, not {final}')
    seed = manifest['seed'] if seed is None else seed
    entry = observation_identity.verify_entry(
        data, manifest, 'reference', seed,
        required=('test_x.npy', 'test_y.npy', 'scaler.npz', 'source_files.json'))
    execution = execution_settings(workers)
    if output.exists():
        raise FileExistsError(f'{output}: preserve existing attempt')
    output.mkdir(parents=True)
    with Tee(output/'stdout.log'):
        try:
            return _run(data, output, seed, final, scaler, manifest, entry, execution)
        except BaseException as exc:
            if not (output/'failed.json').exists():
                write(output/'failed.json', {'error': repr(exc)})
            raise


def _run(data, output, seed, final, scaler, manifest, entry, execution):
    # The client and class counts are the corpus's declaration, never a literal.
    K = len(manifest['clients'])
    num_classes = int(manifest.get('num_classes', 8))
    arriving = arriving_classes(manifest)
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
        from model import load_model
        from seeding import seed_everything
        from flwr.server.strategy.aggregate import aggregate

        code = observation_identity.snapshot_procedure(
            output, entry, extra=('run_observation_supervised.py',))

        # Every partition row is a training row; the validation split is already excluded
        # from the stored client arrays. Fixed for every round, so it is resolved once.
        rows, counts = {}, {}
        for cid in range(K):
            y = np.asarray(np.load(data/f'y{cid}.npy', mmap_mode='r'))
            rows[cid] = np.arange(len(y), dtype=np.int64)
            counts[cid] = np.bincount(y, minlength=num_classes)
            declared = manifest['clients'][cid]
            if len(y) != declared['training_rows'] or counts[cid].tolist() != declared['partition_counts']:
                raise ValueError(f'client {cid}: partition size or class counts disagree with the manifest')
            del y

        if scaler == 'historical':
            moments = {'rows': 0, 'mean': np.zeros(46), 'scale': np.ones(46),
                       'scope': 'historical', 'degenerate_features': 0}
        else:
            moments = partition_moments(data, range(K), watch, scaler) if scaler == 'federation' else {
                'rows': 0, 'mean': np.zeros(46), 'scale': np.ones(46), 'scope': scaler, 'degenerate_features': 0}
        per_client = {cid: partition_moments(data, [cid], watch, 'client') for cid in range(K)} if scaler == 'client' else {}
        write(output/'scaler.json', {'scope': scaler, 'rows': moments['rows'] if scaler == 'federation' else
              {cid: per_client[cid]['rows'] for cid in per_client},
              'degenerate_features': moments['degenerate_features'] if scaler == 'federation' else
              {cid: per_client[cid]['degenerate_features'] for cid in per_client}})

        write(output/'started.json', {'started_unix': start, 'host': os.uname().nodename,
            'data_manifest_sha256': sha(data/'manifest.json'), 'seed': seed, 'arm': 'supervised_fedavg',
            'base': entry['procedure_identity'], 'provenance': entry['provenance'],
            'runtime': entry['components']['runtime'],
            'final_round': final, 'clients': K, 'num_classes': num_classes, **execution, 'batch_size': 32,
            'local_epochs': 1, 'head': f'complete {num_classes}-class',
            'scaler': f'refit on training rows, {scaler} scope', 'label_release_lag': 0,
            'training_rows': {cid: int(len(rows[cid])) for cid in rows},
            'arrival_rows': {int(c): {cid: int(counts[cid][c]) for cid in counts} for c in arriving}, 'code': code,
            'scope': 'conventional full-access FedAvg reference; all partition labels from round 1; '
                     'no stream, detector or annotation; not count-matched to the observed stream'})

        seed_everything(seed)
        model = load_model(46, num_classes, .001, has_other_class=False)
        weights = model.get_weights()
        test_x = np.load(data/'test_x.npy', mmap_mode='r')
        test_y = np.load(data/'test_y.npy', mmap_mode='r')
        expected_test_counts = np.bincount(test_y, minlength=num_classes)
        rounds = []
        # One pool for the whole run. Each client's scaler moments travel once, in the
        # setup payload, rather than with every round's weights.
        worker_moments = {cid: (per_client[cid] if scaler == 'client' else moments) for cid in range(K)}
        executor = ClientExecutor(execution['concurrent_clients'], setup=client_setup,
                                  log_path=output/'stdout.log',
                                  setup_payload={'data': str(data), 'seed': seed,
                                                 'moments': worker_moments, 'num_classes': num_classes,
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
            serial = executor.workers == 1
            results = executor.map(fit_client, range(K),
                                   [{'round': rd, 'weights': weights,
                                     'watch': watch if serial else None}]*K)
            received, reports = [], []
            for cid, result in enumerate(results):
                post = [np.asarray(w) for w in result['weights']]
                if result['report']['fitted_by_class'] != counts[cid].tolist():
                    raise ValueError(f'client {cid}: fitted class counts moved during the run')
                received.append((post, result['examples']))
                reports.append(result['report'])
                np.savez(output/f'r{rd:02d}-c{cid}.npz', *post)
                write(output/f'r{rd:02d}-c{cid}.json', reports[-1])
                print(f'ROUND {rd}/{final} client {cid}: rows={result["examples"]:,}, '
                      f'arrivals={ {c: int(counts[cid][c]) for c in arriving} }, seconds={reports[-1]["seconds"]:.1f}', flush=True)
                if not serial:
                    watch.fold(result['memory'])
            weights = aggregate(received)
            assert all(np.isfinite(w).all() for w in weights)
            total = sum(n for _, n in received)
            for i, w in enumerate(weights):
                expected = sum(v[i].astype(np.float64)*n for v, n in received)/total
                np.testing.assert_allclose(w, expected, rtol=2e-5, atol=2e-6)
            # Rebuilt each round, for the reason given in the chronological runner: the
            # serial client body resets the global Keras state in this process.
            model = load_model(46, num_classes, .001, has_other_class=False)
            model.set_weights(weights)
            # Only client scaling has per-client moments; federation and historical both
            # evaluate under the single shared transform.
            m = per_client[0] if scaler == 'client' else moments
            cm = confusion(model, ScaledView(data/'test_x.npy', m['mean'], m['scale']), test_y, watch, num_classes)
            assert np.array_equal(cm.sum(axis=1), expected_test_counts)
            record = {'round': rd, 'seconds': time.time()-tick, 'elapsed_seconds': time.time()-start,
                      'confusion': cm.tolist(), **metrics(cm), **watch.report()}
            np.savez(output/f'r{rd:02d}-aggregate.npz', *weights)
            write(output/f'r{rd:02d}-aggregate.json', record)
            rounds.append(record)
            write(output/'progress.json', {**record, 'final_round': final,
                  'estimated_remaining_seconds_at_latest_rate': record['seconds']*(final-rd)})
            print(f'ROUND {rd} COMPLETE: {record["seconds"]:.1f}s; arrival recall='
                  f'{ {c: round(record["recall"][c], 4) for c in arriving} }; benign false attacks/100k='
                  f'{record["benign_false_attacks_per_100000"]:.1f}', flush=True)
        observation_identity.verify_unchanged(data, entry['inventory'])
        write(output/'complete.json', {'rounds': final, 'client_fits': final*K,
              'seconds': time.time()-start, 'final_metrics': rounds[-1],
              'base': entry['procedure_identity'], **watch.report(),
              'checks': 'partition sizes and class counts agree with the manifest, fixed row set '
                        'every round, finite fits, aggregation and test support verified'})
    except BaseException as exc:
        write(output/'failed.json', {'error': repr(exc), 'seconds': time.time()-start, **watch.report()})
        raise
    finally:
        executor.close()
        observation_identity.thaw_inputs(frozen)
        watch.stop.set()
        watch.thread.join(timeout=2)


class ScaledView:
    """Read-only fancy-indexable view applying the refit scaler to stored rows."""
    def __init__(self, path, mean, scale):
        self.x = np.load(path, mmap_mode='r')
        self.mean = mean.astype(np.float32)
        self.scale = scale.astype(np.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return (np.asarray(self.x[idx], np.float32)-self.mean)/self.scale


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DEFAULT)
    ap.add_argument('--output', type=Path, default=DEFAULT.parent/'supervised20-seed42')
    ap.add_argument('--seed', type=int, default=None, help='declared run seed; must equal the manifest seed')
    ap.add_argument('--scaler', choices=('federation', 'client', 'historical'), default='federation',
                    help='rows the reference scaler is fit on')
    ap.add_argument('--workers', type=int, default=1,
                    help='client processes run at once; 1 is serial and is the default')
    args = ap.parse_args()
    run(args.data.resolve(), args.output.resolve(), seed=args.seed, scaler=args.scaler,
        workers=args.workers)
