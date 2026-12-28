"""Phase G4: the project calibration job, its status/cancel semantics and
the project timeline payload.

Synthesises flat-map scans (two in prjTEST00005) and checks: the job
determines every scan once and is idempotent on re-run; a cancelled job
stops between scans and still finalises; one unreadable scan is recorded
and never sinks the project; ``GET /api/project/{name}/calibration``
pools the project's evidence into epochs + points + badge counts and 404s
for unknown projects.
"""
import shutil
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, energy_calib, scanner, viewer, web


def _write_bin(path, spectrum):
    np.asarray(spectrum, dtype=np.uint32).tofile(path)


@pytest.fixture
def env(tmp_path):
    """Two scans in prjTEST00005 (different days -> ordered ts)."""
    root = tmp_path / "data"
    root.mkdir()
    dirs = {}
    for proj, day, name in (
            ("prjTEST00005", "2026-01-01", "120000_ev_map_1300eV"),
            ("prjTEST00005", "2026-01-02", "130000_ev_map_1300eV")):
        d = root / proj / "raw" / day / name
        d.mkdir(parents=True)
        for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
            _write_bin(str(d / f"{det}_0.bin"),
                       np.zeros(256, dtype=np.uint32))
        dirs[(proj, day)] = d
    # a XEOL-only scan: still kind "map" (flat dir), so the job sees it, but
    # it has no SDD detectors - it must count as not calibratable, never a
    # failure (the determination store only accepts sdd labels)
    d = root / "prjTEST00006" / "raw" / "2026-01-01" / "120000_ev_map_1300eV"
    d.mkdir(parents=True)
    _write_bin(str(d / "xeol_0.bin"), np.zeros(256, dtype=np.uint32))
    dirs[("prjTEST00006", "2026-01-01")] = d
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    jobs = dict(web._PROJ_CAL)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    web._PROJ_CAL.clear()
    yield TestClient(web.app), dirs
    web.STATE.clear()
    web.STATE.update(saved)
    web._PROJ_CAL.clear()
    web._PROJ_CAL.update(jobs)


CLEAN_LINES = ((277.0, 4e5), (525.0, 6e5), (1254.0, 5e5))


def _fill(scan_dir, lines=CLEAN_LINES):
    """Every detector shows the given (energy, amplitude) lines, built with
    its own stored line shape (a clean fixture is exactly on calibration)."""
    info = viewer.get_info_cached(str(scan_dir))
    cal = viewer.calibration_for(info)
    rng = np.random.default_rng(7)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        prof = cal[det]["profile"]
        y = np.full(256, 40.0)
        for ev, amp in lines:
            y += amp * prof.line_shape(ev)
        y += rng.poisson(np.clip(y * 0.02, 0, None))
        _write_bin(scan_dir / f"{det}_0.bin", np.clip(y, 0, 2**32 - 1))


def _find_scan_id(db, name, project):
    import sqlite3
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT id FROM scans WHERE name=? AND project=?",
                           (name, project)).fetchone()[0]
    finally:
        con.close()


def _wait_job(c, project, timeout=60):
    """Poll the status endpoint until the job is no longer running."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = c.get(f"/api/project/{project}/calibration/status").json()
        if not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError("calibration job did not finish in time")


PRJ = "prjTEST00005"


# ---------------------------------------------------------------------------
# the job: determines everything once, idempotent, cancelable, fault-tolerant
# ---------------------------------------------------------------------------

def test_project_cal_job_determines_and_is_idempotent(env):
    c, dirs = env
    db = web.STATE["db"]
    _fill(dirs[(PRJ, "2026-01-01")])
    r = c.post(f"/api/project/{PRJ}/calibration/run")
    assert r.status_code == 200 and r.json()["started"] is True
    st = _wait_job(c, PRJ)
    assert st["error"] is None
    assert st["errors"] == []
    assert st["determined"] == 2 and st["skipped"] == 0
    assert st["total"] == 2 and st["done"] == 2
    # a second run skips everything that is already fresh
    r = c.post(f"/api/project/{PRJ}/calibration/run")
    assert r.status_code == 200
    st = _wait_job(c, PRJ)
    assert st["determined"] == 0 and st["skipped"] == 2
    assert st["done"] == 2               # done counts every scan looked at
    # the featureless scan (determination without evidence rows) is stamped
    # too: its next access is cached, not re-determined (the G4 staleness
    # fix - the report's algo is the marker, not the evidence's)
    sid2 = _find_scan_id(db, "130000_ev_map_1300eV", PRJ)
    assert energy_calib.report_algo(db, sid2) == energy_calib.ALGO_VERSION
    assert energy_calib.get_evidence(db, sid2) == {}
    j = c.get(f"/api/dataset/{sid2}/calibration/auto").json()
    assert j["determined_now"] is False
    # the job persisted the project's epochs and the resolution columns
    eps = energy_calib.get_project_epochs(db, PRJ)
    assert eps and all(len(el) >= 1 for el in eps.values())
    sid1 = _find_scan_id(db, "120000_ev_map_1300eV", PRJ)
    dec = energy_calib.get_decisions(db, sid1)
    assert dec and all(d["resolved_source"] in ("own", "epoch")
                       for d in dec.values())


def test_project_cal_job_cancel(env, monkeypatch):
    c, dirs = env
    _fill(dirs[(PRJ, "2026-01-01")])
    started = threading.Event()
    release = threading.Event()
    calls = []

    def slow(scan_id, ev=None):
        calls.append(scan_id)
        if len(calls) == 1:
            started.set()
            assert release.wait(30)
        return {}

    monkeypatch.setattr(web, "_determine_scan", slow)
    r = c.post(f"/api/project/{PRJ}/calibration/run")
    assert r.status_code == 200
    assert started.wait(30)
    # while it runs: a second job for the same project is refused ...
    r2 = c.post(f"/api/project/{PRJ}/calibration/run")
    assert r2.status_code == 409
    # ... and cancelling is accepted
    r = c.delete(f"/api/project/{PRJ}/calibration/run")
    assert r.status_code == 200 and r.json()["cancelling"] is True
    release.set()
    st = _wait_job(c, PRJ)
    # the scan in flight finished; the job stopped at the next one and
    # still finalised (no error, not "running" anymore)
    assert st["cancelled"] is True
    assert st["determined"] == 1
    assert st["errors"] == []
    assert st["running"] is False
    # with no job running, cancelling 404s
    r = c.delete(f"/api/project/{PRJ}/calibration/run")
    assert r.status_code == 404


def test_project_cal_job_records_unreadable_scan(env):
    c, dirs = env
    import sqlite3
    con = sqlite3.connect(web.STATE["db"])
    try:
        missing_id = con.execute(
            "SELECT id FROM scans WHERE project=? AND name LIKE '120000%'",
            (PRJ,)).fetchone()[0]
    finally:
        con.close()
    # scan 1's directory vanishes (incomplete transfer / removed data): the
    # job records the error and carries on with the rest of the project
    shutil.rmtree(str(dirs[(PRJ, "2026-01-01")]))
    r = c.post(f"/api/project/{PRJ}/calibration/run")
    assert r.status_code == 200
    st = _wait_job(c, PRJ)
    assert st["error"] is None
    assert len(st["errors"]) == 1
    assert st["errors"][0]["scan_id"] == missing_id
    assert st["determined"] == 1          # the intact scan was determined


def test_project_cal_job_counts_non_sdd_scans_as_unsupported(env):
    # a XEOL-only scan has no SDD detectors: the job counts it as not
    # calibratable (a structural property), never as a failure - and the
    # timeline endpoint agrees (no evidence, no points)
    c, _ = env
    r = c.post("/api/project/prjTEST00006/calibration/run")
    assert r.status_code == 200
    st = _wait_job(c, "prjTEST00006")
    assert st["error"] is None
    assert st["total"] == 1 and st["done"] == 1
    assert st["unsupported"] == 1
    assert st["determined"] == 0 and st["skipped"] == 0
    assert st["errors"] == []
    j = c.get("/api/project/prjTEST00006/calibration").json()
    assert j["n_scans"] == 1 and j["n_determined"] == 0
    assert j["points"] == []


# ---------------------------------------------------------------------------
# the timeline payload
# ---------------------------------------------------------------------------

def test_project_calibration_endpoint_payload(env):
    c, dirs = env
    _fill(dirs[(PRJ, "2026-01-01")])
    _fill(dirs[(PRJ, "2026-01-02")])
    c.post(f"/api/project/{PRJ}/calibration/run")
    _wait_job(c, PRJ)
    j = c.get(f"/api/project/{PRJ}/calibration").json()
    assert j["project"] == PRJ
    # one epoch per detector pooling both scans
    eps = j["epochs"]
    assert eps
    for det, elist in eps.items():
        assert len(elist) >= 1, (det, elist)
        assert sum(e["n_scans"] for e in elist) == 2, (det, elist)
    # one point per (scan, detector) with evidence, each resolved
    assert j["n_scans"] == 2 and j["n_determined"] == 2
    assert j["points"], j
    for p in j["points"]:
        assert p["det"].startswith("sdd")
        assert p["source"] in ("own", "epoch", "stored")
        assert p["state"] in ("ok", "inferred", "unverified", "suspect")
        assert p["deviates"] in (True, False)
        assert p["name"] and p["ts"]
    # the badge counts add up over the points
    assert sum(j["states"].values()) == len(j["points"])
    # the job state rides along (the page resumes polling with it)
    assert j["job"]["running"] is False
    # unknown projects are 404, never a leak
    assert c.get("/api/project/prjNOPE99/calibration").status_code == 404
    assert c.get("/api/project/prjNOPE99/calibration/status").status_code == 404


def test_project_calibration_endpoint_empty_project(env):
    c, _ = env
    j = c.get(f"/api/project/{PRJ}/calibration").json()
    assert j["epochs"] == {} and j["points"] == []
    assert j["states"] == {"ok": 0, "inferred": 0, "unverified": 0,
                           "suspect": 0}
    assert j["n_scans"] == 2 and j["n_determined"] == 0


def test_auto_endpoint_carries_the_project(env):
    # the calibration tab fetches the timeline by the project name the
    # /calibration/auto response now carries
    c, dirs = env
    _fill(dirs[(PRJ, "2026-01-01")])
    sid1 = _find_scan_id(web.STATE["db"], "120000_ev_map_1300eV", PRJ)
    j = c.get(f"/api/dataset/{sid1}/calibration/auto").json()
    assert j["project"] == PRJ