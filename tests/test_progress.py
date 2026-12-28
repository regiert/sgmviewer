"""Load-progress feedback for the long stack passes.

The viewer ticks a per-scan registry inside _xas_pass (the XAS/summary
read) and the RGB energy-window loop; /api/dataset/{id}/progress exposes
it - energies done/total, bytes read, the catalogue's total dataset size -
so the page can report progress while a large dataset loads. These tests
pin the registry lifecycle (empty before, active-during, final counts
after) and the endpoint's shape. The synthetic stack builder comes from
test_streamshift (same directory, plain pytest import).
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import viewer
from test_streamshift import _stack

ENERGIES = (500.0, 500.5, 501.0)


@pytest.fixture
def stack(tmp_path, monkeypatch):
    return _stack(tmp_path, monkeypatch, nr=8, nc=10, energies=ENERGIES)


def test_xas_pass_ticks_registry(stack):
    # nothing recorded before the first pass
    assert viewer.progress_snapshot(stack.path) is None
    viewer.get_xas(stack, xrf_roi=(100.0, 110.0), bins=64)
    snap = viewer.progress_snapshot(stack.path)
    assert snap is not None
    assert snap["active"] is False          # finished
    assert snap["total"] == len(ENERGIES)
    assert snap["done"] == len(ENERGIES)
    assert snap["bytes"] > 0                # detector file sizes counted
    assert "t0" not in snap                 # internal clock stays private
    assert snap["age_s"] >= 0


def test_registry_active_during_the_pass(stack, monkeypatch):
    # mid-pass the entry is active and behind: the first read_bin fires
    # before the first energy has been ticked
    seen = {}
    real_read = viewer.read_bin

    def spy(*a, **kw):
        if "first" not in seen:
            seen["first"] = viewer.progress_snapshot(stack.path)
        return real_read(*a, **kw)

    monkeypatch.setattr(viewer, "read_bin", spy)
    viewer.get_xas(stack, xrf_roi=(100.0, 110.0), bins=64)
    mid = seen["first"]
    assert mid is not None
    assert mid["active"] is True
    assert mid["done"] == 0 and mid["total"] == len(ENERGIES)
    # ...and the finished entry replaced it
    assert viewer.progress_snapshot(stack.path)["active"] is False


def test_rgb_window_ticks_registry(stack):
    ch = [{"line": "Fe_La", "roi": (100.0, 110.0)} for _ in range(3)]
    viewer.get_rgb_map(stack, "sdd3", ch, bins=64)
    snap = viewer.progress_snapshot(stack.path)
    assert snap["active"] is False
    assert snap["total"] == len(ENERGIES)
    assert snap["done"] == len(ENERGIES)
    assert snap["bytes"] > 0


def test_progress_endpoint_shape(monkeypatch):
    from sgmviewer import web
    # the endpoint only needs the catalogue row (total bytes) + registry
    monkeypatch.setattr(web, "_scan_path",
                        lambda scan_id: ({"bytes": 12345}, "/fake/scan"))
    client = TestClient(web.app)
    d = client.get("/api/dataset/1/progress").json()
    assert d == {"active": False, "done": 0, "total": 0, "bytes": 0,
                 "bytes_total": 12345}
    try:
        viewer._progress["/fake/scan"] = {
            "done": 7, "total": 9, "bytes": 4096, "t0": 0.0,
            "active": False}
        d = client.get("/api/dataset/1/progress").json()
        assert d["active"] is False and d["done"] == 7 and d["total"] == 9
        assert d["bytes"] == 4096 and d["bytes_total"] == 12345
        assert "t0" not in d
        viewer._progress["/fake/scan"]["active"] = True
        assert client.get("/api/dataset/1/progress").json()["active"] is True
    finally:
        viewer._progress.pop("/fake/scan", None)
