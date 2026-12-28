"""Phase 4 incomplete-transfer tests (UI_PLAN.md): scans with missing or
still-arriving files are reported as incomplete, never as errors.

Covers: GET /api/project/{name}/incomplete - baseline clean, partial
transfer (fewer eV dirs than recorded), vanished scan directory, and the
rescan-status poll.
"""

import os
import sqlite3

import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, scanner, web


def _make_stack(project_dir: str, name: str, n_ev: int = 8,
                day: str = "2026-01-01") -> str:
    d = os.path.join(project_dir, "raw", day, name)
    for i in range(n_ev):
        os.makedirs(os.path.join(d, f"{700 + i:03d}_00eV"), exist_ok=True)
    return d


@pytest.fixture
def env(tmp_path):
    """User-layout catalogue with one project: one intact stack, one stack
    we will break."""
    root = tmp_path / "data"
    root.mkdir()
    proj = root / "prjTEST00001"
    _make_stack(str(proj), "120000_ok_stack")
    _make_stack(str(proj), "120100_doomed_stack")
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    yield TestClient(web.app), str(root), db
    web.STATE.clear()
    web.STATE.update(saved)


def test_baseline_no_incomplete(env):
    c, _, _ = env
    r = c.get("/api/project/prjTEST00001/incomplete")
    assert r.status_code == 200
    j = r.json()
    assert j["checked"] == 2
    assert j["incomplete"] == []


def test_partial_transfer_and_missing_dir(env):
    c, root, db = env
    # partial: remove one energy directory (transfer still arriving)
    d = os.path.join(root, "prjTEST00001", "raw", "2026-01-01",
                     "120100_doomed_stack", "703_00eV")
    os.rmdir(d)
    # missing: the whole scan directory
    import shutil
    shutil.rmtree(os.path.join(root, "prjTEST00001", "raw", "2026-01-01",
                               "120000_ok_stack"))
    j = c.get("/api/project/prjTEST00001/incomplete").json()
    by_name = {x["name"]: x for x in j["incomplete"]}
    assert set(by_name) == {"120000_ok_stack", "120100_doomed_stack"}
    assert by_name["120100_doomed_stack"]["reason"] == "partial"
    assert "7 of 8" in by_name["120100_doomed_stack"]["detail"]
    assert by_name["120000_ok_stack"]["reason"] == "missing"


def test_incomplete_is_scoped(env):
    c, _, _ = env
    # out-of-scope / unknown projects stay 404, like every other route
    assert c.get("/api/project/prjNOPE00001/incomplete").status_code == 404


def test_rescan_status_endpoint(env):
    c, _, _ = env
    r = c.get("/api/rescan/status")
    assert r.status_code == 200
    j = r.json()
    assert "running" in j and "started" in j and "finished" in j