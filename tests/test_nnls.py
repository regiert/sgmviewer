import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from scipy.optimize import nnls

from sgmcore import nnls as nn


def _problem(seed, m=120, k=30, n=6000, active=6, noise=0.3):
    rng = np.random.default_rng(seed)
    A = np.abs(rng.normal(size=(m, k))) * rng.uniform(0.1, 5, size=k)
    X = np.zeros((n, k))
    for i in range(n):
        j = rng.choice(k, size=rng.integers(0, active + 1), replace=False)
        X[i, j] = rng.uniform(0.5, 20, size=len(j))
    Y = X @ A.T + rng.normal(scale=noise, size=(n, m))
    return A, Y


@pytest.fixture(autouse=True)
def _fresh_pool(monkeypatch):
    monkeypatch.setenv("SGM_FIT_WORKERS", "3")
    nn.shutdown_workers()
    yield
    nn.shutdown_workers()


def _children():
    r = subprocess.run(["pgrep", "-P", str(os.getpid())],
                       capture_output=True, text=True)
    kids = [int(x) for x in r.stdout.split()]
    if not kids:
        return []
    # the multiprocessing resource tracker is a runtime helper, not a
    # pool worker: any earlier test that touched a ProcessPoolExecutor
    # (e.g. a scanner pass) spawned it once for this interpreter and it
    # lives for the session. It must not mask - or fail - the "no
    # leftover workers" assertions below; real strays still show up.
    ps = subprocess.run(["ps", "-o", "pid=,command=", "-p",
                         ",".join(map(str, kids))],
                        capture_output=True, text=True)
    keep = []
    for line in ps.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if not parts:
            continue
        pid = int(parts[0])
        cmd = parts[1] if len(parts) > 1 else ""
        if "resource_tracker" not in cmd:
            keep.append(pid)
    return keep


def _run(A, Y, **kw):
    return nn.nnls_parallel(A, lambda a, b: Y[a:b], len(Y), **kw)


def test_nnls_rows_matches_scipy():
    A, Y = _problem(0, n=200)
    ref = np.array([nnls(A, y)[0] for y in Y])
    np.testing.assert_array_equal(nn.nnls_rows(A, Y), ref)


def test_parallel_workers_are_bit_identical_to_inline():
    A, Y = _problem(1)
    got = _run(A, Y, chunk=300)
    np.testing.assert_array_equal(got, nn.nnls_rows(A, Y))
    kids = _children()
    assert 1 <= len(kids) <= 3            # out of process, bounded by the pool
    np.testing.assert_array_equal(_run(A, Y, chunk=300), got)
    assert sorted(_children()) == sorted(kids)      # workers are reused


def test_small_problems_also_use_the_pool():
    # a stack's per-energy fit is a few hundred pixels: it must still fan out
    A, Y = _problem(2, n=256)
    got = _run(A, Y)
    np.testing.assert_array_equal(got, nn.nnls_rows(A, Y))
    assert _children()


def test_many_threads_share_one_bounded_pool():
    problems = [_problem(10 + i, n=256) for i in range(12)]
    results = [None] * len(problems)

    def work(i):
        A, Y = problems[i]
        results[i] = _run(A, Y)

    threads = [threading.Thread(target=work, args=(i,))
               for i in range(len(problems))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for (A, Y), got in zip(problems, results):
        np.testing.assert_array_equal(got, nn.nnls_rows(A, Y))
    assert len(_children()) <= 3          # 12 concurrent callers, 3 workers


def test_single_worker_mode_stays_in_process(monkeypatch):
    monkeypatch.setenv("SGM_FIT_WORKERS", "1")
    A, Y = _problem(3, n=1000)
    np.testing.assert_array_equal(_run(A, Y), nn.nnls_rows(A, Y))
    assert _children() == []


def test_worker_that_cannot_start_falls_back_inline(monkeypatch):
    A, Y = _problem(4)
    monkeypatch.setattr(sys, "executable", "/nonexistent/python")
    np.testing.assert_array_equal(_run(A, Y), nn.nnls_rows(A, Y))


def test_killed_workers_fall_back_and_are_respawned():
    A, Y = _problem(5)
    _run(A, Y)                                       # warm pool
    for pid in _children():
        os.kill(pid, 9)
    np.testing.assert_array_equal(_run(A, Y), nn.nnls_rows(A, Y))
    np.testing.assert_array_equal(_run(A, Y), nn.nnls_rows(A, Y))


def test_hung_worker_times_out_and_falls_back(monkeypatch):
    A, Y = _problem(6)
    _run(A, Y)                                       # warm pool
    kids = _children()
    for pid in kids:
        os.kill(pid, 19)                             # SIGSTOP
    monkeypatch.setattr(nn, "_TASK_TIMEOUT", 1.0)
    try:
        np.testing.assert_array_equal(_run(A, Y), nn.nnls_rows(A, Y))
    finally:
        for pid in kids:
            try:
                os.kill(pid, 9)
            except OSError:
                pass


def test_make_rows_error_propagates():
    A, Y = _problem(7)

    def boom(a, b):
        if a >= 1000:
            raise ValueError("bad chunk")
        return Y[a:b]

    with pytest.raises(ValueError, match="bad chunk"):
        nn.nnls_parallel(A, boom, len(Y), chunk=300)
    np.testing.assert_array_equal(_run(A, Y), nn.nnls_rows(A, Y))  # pool ok


def test_empty_and_default_workers(monkeypatch):
    A, _ = _problem(8)
    assert nn.nnls_parallel(A, lambda a, b: None, 0).shape == (0, A.shape[1])
    monkeypatch.setenv("SGM_FIT_WORKERS", "5")
    assert nn.default_workers() == 5
