"""Per-pixel non-negative least squares for many right-hand sides that share
one design matrix (the XRF line fit), optionally on worker processes.

Why processes: scipy's NNLS holds the GIL, so threads do not scale, and it is
~0.4 ms/pixel on the beamline's 43-line models (a 150k-pixel HR map is ~1 min
per detector on one core). Faster algorithms were measured and rejected: block
principal pivoting on the normal equations is ill-conditioned here (the
pile-up/elastic/background columns are near-collinear, cond(A^T A) ~ 1e10 even
after column scaling) and a QR-reduced problem is not exact.

Why not ``multiprocessing``/``ProcessPoolExecutor``: forking from a threaded
web server deadlocks the children at bootstrap (they inherit locks held by
other threads; see sgmviewer PACKAGING.md). The workers here are started
with ``subprocess`` (fork + immediate exec, nothing inherited) and talk over
plain pipes; every wait has a timeout, and any worker failure falls back to
solving that chunk in-process, so a fit can be slower but never hangs or
returns a wrong answer.

One shared pool serves every caller: ``nnls_parallel`` cuts a problem into
chunks and queues them, so one huge raster fans out across all workers and
many small rasters (a stack's per-energy fits, solved from several threads)
do too. Workers start lazily and exit after ``_IDLE_REAP`` idle seconds.
"""
from __future__ import annotations

import atexit
import os
import pickle
import queue
import select
import subprocess
import sys
import threading
import time

import numpy as np

_CHUNK = 512             # pixels per task
_MAX_WORKERS = 16
_START_TIMEOUT = 30.0    # python + numpy + scipy import in a worker
_TASK_TIMEOUT = 300.0    # one 512-pixel chunk is ~0.2 s; this only catches hangs
_IDLE_REAP = 300.0       # idle workers exit after this many seconds
_MAX_RESPAWN_FAILS = 3   # consecutive start/solve failures before going inline


def nnls_rows(A: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Row-wise NNLS in this process: ``A`` is (m, k), ``Y`` is (n, m);
    returns (n, k)."""
    from scipy.optimize import nnls
    return np.array([nnls(A, y)[0] for y in Y]).reshape(len(Y), A.shape[1])


# ---------------------------------------------------------------- worker side
def _read_exact(fd: int, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def _write_all(fd: int, data: bytes, deadline: float | None = None) -> None:
    view = memoryview(data)
    while len(view):
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([], [fd], [], left)[1]:
                raise TimeoutError("worker not accepting data")
        n = os.write(fd, view)
        view = view[n:]


def _frame(obj) -> bytes:
    body = pickle.dumps(obj, protocol=5)
    return len(body).to_bytes(8, "big") + body


def _worker_main() -> None:
    rfd, wfd = sys.stdin.fileno(), sys.stdout.fileno()
    out = os.dup(wfd)
    os.dup2(2, 1)                    # stray prints must not corrupt the pipe
    _write_all(out, _frame("ready"))
    while True:
        hdr = _read_exact(rfd, 8)
        if hdr is None:
            return                   # parent closed the pipe: exit
        body = _read_exact(rfd, int.from_bytes(hdr, "big"))
        if body is None:
            return
        A, Y = pickle.loads(body)
        _write_all(out, _frame(nnls_rows(A, Y)))


# ---------------------------------------------------------------- parent side
class _Worker:
    def __init__(self) -> None:
        env = dict(os.environ)
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = os.pathsep.join(
            [root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "sgmcore.nnls"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
            close_fds=True)
        self.rfd = self.proc.stdout.fileno()
        self.wfd = self.proc.stdin.fileno()
        try:
            if self._recv(_START_TIMEOUT) != "ready":
                raise RuntimeError("nnls worker did not start")
        except BaseException:
            self.close()
            raise

    def _recv(self, timeout: float):
        deadline = time.monotonic() + timeout
        hdr = self._read(8, deadline)
        return pickle.loads(self._read(int.from_bytes(hdr, "big"), deadline))

    def _read(self, n: int, deadline: float) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.rfd], [], [], left)[0]:
                raise TimeoutError("nnls worker timed out")
            chunk = os.read(self.rfd, n - len(buf))
            if not chunk:
                raise EOFError("nnls worker died")
            buf += chunk
        return bytes(buf)

    def solve(self, A, Y) -> np.ndarray:
        deadline = time.monotonic() + _TASK_TIMEOUT
        _write_all(self.wfd, _frame((A, Y)), deadline)
        return self._recv(max(deadline - time.monotonic(), 1.0))

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        try:
            self.proc.stdout.close()
        except OSError:
            pass


class _Call:
    """One ``nnls_parallel`` request: its chunks, output, and completion."""

    def __init__(self, A, make_rows, out, nchunks: int) -> None:
        self.A, self.make_rows, self.out = A, make_rows, out
        self.left = nchunks
        self.err: BaseException | None = None
        self.lock = threading.Lock()
        self.done = threading.Event()
        if nchunks == 0:
            self.done.set()

    def finish_one(self, exc: BaseException | None = None) -> None:
        with self.lock:
            if exc is not None and self.err is None:
                self.err = exc
            self.left -= 1
            if self.left <= 0:
                self.done.set()


class _Pool:
    def __init__(self, n: int) -> None:
        self.n = n
        self.q: queue.Queue = queue.Queue()
        self.threads = [threading.Thread(target=self._loop, daemon=True,
                                         name=f"nnls-pool-{i}")
                        for i in range(n)]
        for t in self.threads:
            t.start()

    def submit(self, call: _Call, s: int, e: int) -> None:
        self.q.put((call, s, e))

    def stop(self) -> None:
        for _ in self.threads:
            self.q.put(None)
        for t in self.threads:
            t.join(timeout=5)

    def _loop(self) -> None:
        w: _Worker | None = None
        fails = 0
        while True:
            try:
                job = self.q.get(timeout=_IDLE_REAP)
            except queue.Empty:
                if w is not None:        # idle: release the worker process
                    w.close()
                    w = None
                continue
            if job is None:
                break
            call, s, e = job
            try:
                Y = np.asarray(call.make_rows(s, e), dtype=np.float64)
                res = None
                if fails < _MAX_RESPAWN_FAILS:
                    try:
                        if w is None:
                            w = _Worker()
                        res = w.solve(call.A, Y)
                        fails = 0
                    except Exception:        # cannot start / dead / hung
                        fails += 1
                        if w is not None:
                            w.close()
                            w = None
                if res is None:
                    res = nnls_rows(call.A, Y)
                call.out[s:s + len(Y)] = res
                call.finish_one()
            except BaseException as exc:     # noqa: BLE001 - re-raised to caller
                call.finish_one(exc)
        if w is not None:
            w.close()


_POOL: _Pool | None = None
_POOL_LOCK = threading.Lock()


def shutdown_workers() -> None:
    """Stop the shared pool and its worker processes (next call restarts it)."""
    global _POOL
    with _POOL_LOCK:
        pool, _POOL = _POOL, None
    if pool is not None:
        pool.stop()


atexit.register(shutdown_workers)


def default_workers() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    env = os.environ.get("SGM_FIT_WORKERS")
    if env and env.strip().isdigit():
        n = int(env)
    return max(1, min(n, _MAX_WORKERS))


def _pool() -> _Pool:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = _Pool(default_workers())
        return _POOL


def nnls_parallel(A, make_rows, n: int, chunk: int = _CHUNK,
                  workers: int | None = None) -> np.ndarray:
    """NNLS of ``n`` pixels against the shared design ``A`` (m, k).
    ``make_rows(i0, i1)`` returns the (i1-i0, m) weighted targets for pixels
    i0:i1; it runs in the pool threads, so only a few chunks are in memory at
    once. Returns (n, k). Safe to call from many threads at once: all calls
    share one pool of ``default_workers()`` worker processes. ``workers=1``
    (or ``SGM_FIT_WORKERS=1``) solves in this process; a failing worker
    falls back to in-process solving."""
    A = np.ascontiguousarray(A, dtype=np.float64)
    out = np.zeros((n, A.shape[1]))
    starts = list(range(0, n, chunk))
    if not starts:
        return out
    if workers == 1 or default_workers() == 1:
        for s in starts:
            e = min(s + chunk, n)
            Y = np.asarray(make_rows(s, e), dtype=np.float64)
            out[s:e] = nnls_rows(A, Y)
        return out
    call = _Call(A, make_rows, out, len(starts))
    pool = _pool()
    for s in starts:
        pool.submit(call, s, min(s + chunk, n))
    call.done.wait()
    if call.err is not None:
        raise call.err
    return out


if __name__ == "__main__":
    _worker_main()
