"""Run-directory logging and the client execution backend for the observation runners.

Two concerns, both of which decide what a run is rather than how fast it goes, so both
are declared and both are bound into the calibration scope.

`Tee` makes a run directory self-contained, so a directory copied or archived on its
own carries its output. The tee writes into the run directory and leaves the original
stream alone, so the driver log stays a complete superset.

`ClientExecutor` chooses between serial execution and a bounded pool of worker processes.
Threads are not used: each client calls `seed_everything(seed, offset=cid)` and
`ordinary_order` calls `tf.random.set_seed`, both of which write global state that
threads share and separate processes reproduce. The pool is created once and reused for
every round, so the interpreter and TensorFlow start-up costs are paid once per worker.

Serial is the default, and the serial path runs the client body in this process in cid
order.
"""
import faulthandler
import io
import os
import sys
import traceback
from pathlib import Path

SERIAL = 'serial_production_annotation_core'
PROCESS_POOL = 'process_pool_production_annotation_core'

# One worker is serial and creates no pool. The ceiling is a guard against a typo
# turning into ten TensorFlow processes on a ten-client federation.
MAX_WORKERS = 10


def backend_name(workers):
    return SERIAL if int(workers) <= 1 else PROCESS_POOL


def execution_settings(workers):
    """What the run declares about how it executed.

    Both keys go into the calibration scope. A record calibrated serially is not
    readable by a run under a pool, because client order, memory pressure and the
    interleaving of TensorFlow's own thread pools all differ.
    """
    workers = int(workers)
    if workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f'concurrent clients must be between 1 and {MAX_WORKERS}, not {workers}')
    return {'execution_backend': backend_name(workers), 'concurrent_clients': workers}


class Tee:
    """Duplicate stdout and stderr into `path` for the lifetime of the context.

    Failures are included. An exception leaving the body is written to the file before
    it propagates, so a run directory holds the traceback that ended its run rather than
    only the output that preceded it.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.file = None
        self._saved = None

    def __enter__(self):
        # Never truncate. The runners create the directory themselves and refuse an
        # existing one, so this is a new file, and append keeps a re-entry additive.
        self.file = self.path.open('a', buffering=1, encoding='utf-8', errors='replace')
        self._saved = (sys.stdout, sys.stderr)
        sys.stdout = _Fan(sys.stdout, self.file)
        sys.stderr = _Fan(sys.stderr, self.file)
        # A worker killed by the OOM killer or a segfault leaves no Python traceback.
        faulthandler.enable(file=self.file)
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None:
            try:
                self.file.write('\n' + ''.join(traceback.format_exception(exc_type, exc, tb)))
            except Exception:                      # a closed or full file must not mask exc
                pass
        try:
            faulthandler.disable()
        except Exception:
            pass
        sys.stdout, sys.stderr = self._saved
        try:
            self.file.flush()
            self.file.close()
        except Exception:
            pass
        return False


class _Fan(io.TextIOBase):
    """Write to both streams. Reads and the fileno belong to the original."""

    def __init__(self, original, copy):
        self.original, self.copy = original, copy

    def write(self, text):
        n = self.original.write(text)
        try:
            self.copy.write(text)
        except Exception:
            pass
        return n

    def flush(self):
        self.original.flush()
        try:
            self.copy.flush()
        except Exception:
            pass

    def isatty(self):
        return self.original.isatty()

    def fileno(self):
        return self.original.fileno()

    @property
    def encoding(self):
        return getattr(self.original, 'encoding', 'utf-8')


_WORKER = {}


def _init_worker(setup, payload, log_path=None):
    """Run once per worker process. Imports TensorFlow and builds whatever the runner needs."""
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    if log_path is not None:
        # A spawned interpreter does not inherit the parent's Python stream wrappers.
        # Each worker appends its own diagnostics to the run's log.
        _WORKER['tee'] = Tee(log_path)
        _WORKER['tee'].__enter__()
    _WORKER['state'] = setup(payload) if setup is not None else payload


def _call_worker(args):
    body, cid, payload = args
    try:
        return cid, body(_WORKER.get('state'), cid, payload)
    except Exception as exc:
        exc.add_note(f'observation client {cid}')
        raise


class ClientExecutor:
    """Run a client body for each cid, serially or in a bounded pool of processes.

    `body(state, cid, payload)` must be importable by name in a fresh interpreter and
    must return picklable results. `state` is whatever `setup(setup_payload)` returned in
    that worker, or `setup_payload` itself when serial and no setup is given.

    Results come back in cid order whatever the backend, so aggregation order and the
    weighted mean do not depend on which worker finished first. A worker that raises
    propagates here with its cid attached, and the pool is torn down, so a failed client
    is accounted for rather than silently dropped from the round.
    """

    def __init__(self, workers=1, setup=None, setup_payload=None, log_path=None):
        self.settings = execution_settings(workers)
        self.workers = self.settings['concurrent_clients']
        self.setup, self.setup_payload = setup, setup_payload
        self.pool = None
        self._closed = False
        if self.workers > 1:
            import multiprocessing
            ctx = multiprocessing.get_context('spawn')
            self.pool = ctx.Pool(self.workers, initializer=_init_worker,
                                 initargs=(setup, setup_payload, log_path))
            # Pool replaces crashed processes and loses their pending results. Keep the
            # original handles so an initializer failure or hard exit aborts the round.
            self._processes = tuple(self.pool._pool)
        else:
            self.state = setup(setup_payload) if setup is not None else setup_payload

    def map(self, body, cids, payloads):
        """Results in cid order. `payloads[i]` is passed to the body for `cids[i]`."""
        cids = list(cids)
        payloads = list(payloads)
        if self._closed:
            raise RuntimeError('client executor is closed')
        if len(cids) != len(payloads) or len(set(cids)) != len(cids):
            raise ValueError('each distinct client must have exactly one payload')
        work = [(body, cid, payload) for cid, payload in zip(cids, payloads)]
        if self.pool is None:
            return [body(self.state, cid, payload) for _, cid, payload in work]
        out = {}
        try:
            import multiprocessing
            pending = self.pool.imap_unordered(_call_worker, work)
            while len(out) < len(work):
                dead = [(p.pid, p.exitcode) for p in self._processes if p.exitcode is not None]
                if dead:
                    raise RuntimeError(f'client worker exited before the round completed: {dead}')
                try:
                    cid, result = pending.next(timeout=0.2)
                except multiprocessing.TimeoutError:
                    continue
                out[cid] = result
        except BaseException:
            self.close()
            raise
        missing = [cid for cid in cids if cid not in out]
        if missing:
            raise RuntimeError(f'clients returned no result: {missing}')
        return [out[cid] for cid in cids]

    def close(self):
        self._closed = True
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
