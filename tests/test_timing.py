"""Measured acquisition timing (dead time) from filesystem mtimes.

The map footer's acquisition estimate used to be purely nominal
(maps x time_per_map, which excludes stage travel and readout). The
stack's eV dirs are written when each map completes, so consecutive
dir mtimes give the true map period including that dead time, and a
flat map's dir mtime minus its HHMMSS name prefix gives the measured
wall time. These tests pin both measurements, the pause-robustness of
the median period, and the graceful None fallback when no timing
signal exists (the UI then shows the nominal estimate).
"""
import os
from datetime import datetime

import pytest

from sgmviewer import viewer


def _utime(path, t):
    os.utime(path, (t, t))


def test_stack_period_and_total_from_dir_mtimes(tmp_path):
    day = tmp_path / "2026-03-05"
    day.mkdir()
    root = day / "214036_YAG_test_stack"
    root.mkdir()
    # the h5 only has to exist for the stack classification; the viewer
    # tolerates unreadable h5 metadata
    (root / "data_stack_data.h5").write_bytes(b"not really h5")
    base = 1_700_000_000.0
    t = base
    for i, gap in enumerate([0, 100, 110, 90, 120]):   # gaps median 105
        t += gap
        d = root / f"{500 + i}_00eV"
        d.mkdir()
        _utime(d, t)
    info = viewer.get_info(str(root))
    assert info.kind == "stack"
    tm = info.timing
    assert tm is not None
    assert tm["n_maps"] == 5
    assert tm["period_s"] == pytest.approx(105.0)
    # total = first..last completion span + one period (start -> last write)
    assert tm["total_s"] == pytest.approx((base + 420) - base + 105)
    assert info.to_dict()["timing"]["period_s"] == pytest.approx(105.0)


def test_stack_period_robust_to_pauses(tmp_path):
    day = tmp_path / "2026-03-05"
    day.mkdir()
    root = day / "214036_paused_stack"
    root.mkdir()
    (root / "data_stack_data.h5").write_bytes(b"x")
    base = 1_700_000_000.0
    t = base
    for i, gap in enumerate([0, 100, 100, 5000, 100]):  # operator pause
        t += gap
        d = root / f"{500 + i}_00eV"
        d.mkdir()
        _utime(d, t)
    tm = viewer.get_info(str(root)).timing
    assert tm["period_s"] == pytest.approx(100.0)       # median ignores pause
    # the wall time does include the pause: span (5300) + one period
    assert tm["total_s"] == pytest.approx(5400.0)


def test_flat_map_total_from_name_prefix(tmp_path):
    day = tmp_path / "2026-11-29"
    day.mkdir()
    d = day / "000107_hestia_map"
    d.mkdir()
    start = datetime(2026, 11, 29, 0, 1, 7).timestamp()
    _utime(d, start + 3638)          # last write 3638 s after the prefix
    info = viewer.get_info(str(d))
    assert info.kind == "map"
    tm = info.timing
    assert tm is not None
    assert tm["n_maps"] == 1
    assert tm["period_s"] is None
    assert tm["total_s"] == pytest.approx(3638, abs=1)


def test_flat_map_without_timing_signal_is_none(tmp_path):
    d = tmp_path / "raw" / "2026-01-01" / "no_prefix_map"
    d.mkdir(parents=True)
    # no HHMMSS prefix, no h5: nothing to anchor the start -> None, and
    # the UI falls back to the nominal estimate
    assert viewer.get_info(str(d)).timing is None


def test_flat_map_sanity_rejects_inverted_span(tmp_path):
    day = tmp_path / "2026-01-01"
    day.mkdir()
    d = day / "235959_late_map"
    d.mkdir()
    start = datetime(2026, 1, 1, 23, 59, 59).timestamp()
    _utime(d, start - 100)           # dir mtime before the prefix start
    assert viewer.get_info(str(d)).timing is None


def test_single_eV_dir_stack_uses_flat_timing(tmp_path):
    day = tmp_path / "2026-03-05"
    day.mkdir()
    root = day / "214036_one_map_stack"
    root.mkdir()
    (root / "500_00eV").mkdir()
    (root / "data_stack_data.h5").write_bytes(b"x")
    start = datetime(2026, 3, 5, 21, 40, 36).timestamp()
    _utime(root, start + 3600)
    info = viewer.get_info(str(root))
    assert info.kind == "map"        # < 2 completed energies
    tm = info.timing
    assert tm is not None
    assert tm["n_maps"] == 1
    assert tm["period_s"] is None
    assert tm["total_s"] == pytest.approx(3600, abs=1)
