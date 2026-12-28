"""Parallel detector-file fetch in the XAS read pass.

A stack is hundreds of ~1 MB detector files and a single-stream read is
latency-bound on GPFS round-trips, so _xas_pass fetches files through a
small thread pool with a bounded lookahead. These tests pin that the
parallel fetch is transparent:

* the base product is bit-identical across pool widths (1 vs 12) and
  lookahead settings (1, 4, 8) - the reduction stays in energy order and
  only the fetch is parallelised;
* every detector file is still read exactly once - the read-ahead window
  never double-fetches;
* the degenerate configs (single worker, single-energy window) are safe.
"""
import os

import numpy as np

from sgmviewer import viewer
from test_streamshift import _stack

ROI = (100.0, 110.0)
ENERGIES = (500.0, 500.5, 501.0, 501.5, 502.0, 502.5)
DETS = ("sdd3", "sdd4")


def _scan(tmp_path, monkeypatch):
    """A fresh stack (eV dirs stamped "now", so nothing is persisted and
    every run goes through the read pass). Each eV dir carries a
    deterministic MCC frame with content that varies per energy, so the
    prefetched-MCC path is exercised and a mis-wired future (energy i's
    frame consumed at energy j) would show up as reordered mcc columns."""
    scan = tmp_path / "SGM" / "raw" / "2026-01-01" / "100000_stack"
    scan.mkdir(parents=True)
    info = _stack(scan, monkeypatch, nr=10, nc=12, energies=ENERGIES, det=DETS)
    for i, d in enumerate(sorted(p for p in scan.iterdir() if p.is_dir())):
        with open(d / "mcc_flyer_0.csv", "w") as fh:
            fh.write("# deterministic mcc frame\n")
            for r in range(20):
                fh.write(",".join(f"{(i + 1) * (r + 1) * (c + 1) * 0.5:.3f}"
                                  for c in range(8)) + "\n")
    return info


def _run(info, monkeypatch, workers, look=4):
    """One _xas_pass with the read pool forced to ``workers`` threads and a
    ``look``-energy read-ahead window, from empty caches."""
    monkeypatch.setattr(viewer, "_READ_POOL", None)
    monkeypatch.setattr(viewer, "_READ_WORKERS", workers)
    monkeypatch.setattr(viewer, "_READ_LOOKAHEAD", look)
    viewer._SPEC_TABLES.clear()
    viewer._bin_cache.clear()
    viewer._bin_cache_bytes = 0
    ev_dirs = viewer._ev_dirs(info.path)
    x, y = viewer.get_xy(info)
    cal = viewer.calibration_for(info)
    per_det_ch = {d: viewer.ev_roi_channels(cal[d]["profile"], *ROI)
                  for d in info.detectors}
    return viewer._xas_pass(info, ev_dirs, x, y, len(x), per_det_ch,
                            0, None, None)


def _assert_same(got, ref):
    assert got["energies"] == ref["energies"]
    assert got["intensities"] == ref["intensities"]
    assert got["mcc_cols"] == ref["mcc_cols"]
    assert got["has_summary"] == ref["has_summary"]
    assert got["mcc_has_ch"] == ref["mcc_has_ch"]
    for d in ref["summaries"]:
        np.testing.assert_array_equal(got["summaries"][d], ref["summaries"][d])
    assert len(got["mcc_sums"]) == len(ref["mcc_sums"])
    for a, b in zip(got["mcc_sums"], ref["mcc_sums"]):
        np.testing.assert_array_equal(a, b)


def test_parallel_matches_single_stream(tmp_path, monkeypatch):
    info = _scan(tmp_path, monkeypatch)
    ref = _run(info, monkeypatch, workers=1)
    assert ref["energies"] == list(ENERGIES)
    for workers, look in ((12, 4), (1, 1), (12, 1), (12, 8), (3, 2)):
        _assert_same(_run(info, monkeypatch, workers, look), ref)


def test_each_file_read_exactly_once(tmp_path, monkeypatch):
    log = []
    real = viewer.read_bin

    def spy(path, pixels=viewer.SDD_PIXELS):
        log.append(path)            # full path: basenames repeat per eV dir
        return real(path, pixels)

    monkeypatch.setattr(viewer, "read_bin", spy)
    info = _scan(tmp_path, monkeypatch)
    out = _run(info, monkeypatch, workers=12)
    assert len(out["energies"]) == len(ENERGIES)
    assert len(log) == len(ENERGIES) * len(DETS)   # every file, once
    assert len(set(log)) == len(log)               # no double fetches
