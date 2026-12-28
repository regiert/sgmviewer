"""Phase G2: evidence-pooled per-scan calibration over the HTTP API.

Synthesises flat-map scans with four SDDs and checks the evidence gate:
a trusted consensus estimate is applied (source "own", with sigmas and
persisted evidence); a scan without enough anchors keeps its stored
calibration and is labelled unverified - never applied, never "ok".
Also covers the algorithm-version invalidation and the store's migration
of a pre-existing database.
"""
import os
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, energy_calib, scanner, viewer, web


def _write_bin(path, spectrum):
    np.asarray(spectrum, dtype=np.uint32).tofile(path)


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    scan_dir = root / "prjTEST00005" / "raw" / "2026-01-01" / "120000_ev_map_1300eV"
    scan_dir.mkdir(parents=True)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        _write_bin(str(scan_dir / f"{det}_0.bin"), np.zeros(256, dtype=np.uint32))
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    yield TestClient(web.app), str(scan_dir)
    web.STATE.clear()
    web.STATE.update(saved)


def _fill(scan_dir, lines):
    """Every detector shows the given (energy, amplitude) lines, built with
    its own stored line shape (so a clean fixture is exactly on calibration)."""
    info = viewer.get_info_cached(scan_dir)
    cal = viewer.calibration_for(info)
    rng = np.random.default_rng(7)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        prof = cal[det]["profile"]
        y = np.full(256, 40.0)
        for ev, amp in lines:
            y += amp * prof.line_shape(ev)
        y += rng.poisson(np.clip(y * 0.02, 0, None))
        _write_bin(os.path.join(scan_dir, f"{det}_0.bin"),
                   np.clip(y, 0, 2**32 - 1))


def _fill_offset_err(scan_dir, det="sdd2", err_ev=30.0):
    import dataclasses
    info = viewer.get_info_cached(scan_dir)
    cal = viewer.calibration_for(info)
    rng = np.random.default_rng(2)
    lines = ((277.0, 4e5), (525.0, 6e5), (1254.0, 5e5))
    for d in ("sdd1", "sdd2", "sdd3", "sdd4"):
        prof = cal[d]["profile"]
        if d == det:
            prof = dataclasses.replace(prof, offset_ev=prof.offset_ev + err_ev)
        y = np.full(256, 40.0)
        for ev, amp in lines:
            y += amp * prof.line_shape(ev)
        y += rng.poisson(np.clip(y * 0.02, 0, None))
        _write_bin(os.path.join(scan_dir, f"{d}_0.bin"),
                   np.clip(y, 0, 2**32 - 1))


def _find_scan_id(db, name):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT id FROM scans WHERE name=?", (name,)).fetchone()[0]
    finally:
        con.close()


CLEAN_LINES = ((277.0, 4e5), (525.0, 6e5), (1254.0, 5e5))


def test_evidence_applied_and_persisted(env):
    # the drifted detector's estimate must be evidence-backed, persisted
    # with sigmas, and the corrected lines must agree across detectors
    c, scan_dir = env
    _fill_offset_err(scan_dir, det="sdd2", err_ev=30.0)
    sid = _find_scan_id(web.STATE["db"], "120000_ev_map_1300eV")
    j = c.get(f"/api/dataset/{sid}/calibration/auto").json()
    dec, ev = j["decisions"], j["evidence"]
    assert set(ev) == {"sdd1", "sdd2", "sdd3", "sdd4"}
    for d in ev:
        assert ev[d]["trusted"] is True, (d, ev[d])
        assert ev[d]["algo"] == energy_calib.ALGO_VERSION
        assert ev[d]["n_anchors"] >= 2
        assert "consensus" in ev[d]["methods"]
        assert ev[d]["sigma500"] and ev[d]["sigma500"] > 0
        assert dec[d]["source"] == "own" and dec[d]["applied"] is True
    # sdd2's correction recovers the injected 30 eV error
    d2 = dec["sdd2"]
    assert abs(d2["offset"] - d2["stored_offset"]) > 10.0
    # the evidence is readable straight from the store
    store = energy_calib.get_evidence(web.STATE["db"], sid)
    assert store["sdd2"]["trusted"] is True
    assert abs(store["sdd2"]["gain"] - ev["sdd2"]["gain"]) < 1e-9
    # after the determination every detector's O_Ka agrees within 5 eV
    pk = {}
    for d in ("sdd1", "sdd2", "sdd3", "sdd4"):
        p = c.get(f"/api/dataset/{sid}/peaks",
                  params={"det": d, "ev": 1300}).json()
        o = [x for x in p["peaks"] if x["assigned"] == "O_Ka"]
        assert o, d
        pk[d] = o[0]["energy"]
    assert max(pk.values()) - min(pk.values()) < 5.0


def test_single_line_scan_keeps_stored_unverified(env):
    # one shared line cannot fix gain and offset: below the two-anchor
    # minimum the estimate must not be applied - stored kept, unverified
    c, scan_dir = env
    _fill(scan_dir, ((277.0, 8e5),))
    sid = _find_scan_id(web.STATE["db"], "120000_ev_map_1300eV")
    j = c.get(f"/api/dataset/{sid}/calibration/auto").json()
    dec, ev = j["decisions"], j["evidence"]
    for d in ev:
        assert ev[d]["trusted"] is False, (d, ev[d])
        assert dec[d]["applied"] is False
        assert dec[d]["source"] == "stored"
        assert dec[d]["gain"] == dec[d]["stored_gain"]
    assert j["applied"] == {}


def test_no_evidence_scan_keeps_stored(env):
    # a featureless spectrum: no peaks, no evidence, stored kept, and the
    # endpoint still answers 200 with the unverified decisions
    c, scan_dir = env
    sid = _find_scan_id(web.STATE["db"], "120000_ev_map_1300eV")
    r = c.get(f"/api/dataset/{sid}/calibration/auto")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["applied"] == {}
    for d, dec in j["decisions"].items():
        assert dec["applied"] is False
        assert dec["source"] == "stored"
    for d, e in j["evidence"].items():
        assert e["trusted"] is False
        assert e["n_anchors"] == 0


def test_stale_algorithm_version_is_redetermined(env):
    # a determination stamped with an older algorithm version is invalid:
    # the next access recomputes it (determined_now) instead of serving the
    # stale one. The report's algo stamp is the marker (the evidence rows
    # follow it in the same transaction); it also covers featureless scans,
    # whose determination has no evidence rows at all (phase G4).
    c, scan_dir = env
    _fill(scan_dir, CLEAN_LINES)
    sid = _find_scan_id(web.STATE["db"], "120000_ev_map_1300eV")
    j1 = c.get(f"/api/dataset/{sid}/calibration/auto").json()
    assert j1["determined_now"] is True
    con = sqlite3.connect(web.STATE["db"])
    try:
        con.execute("UPDATE energy_calibration_report SET algo = 'g0-0'")
        con.execute("UPDATE calibration_evidence SET algo = 'g0-0'")
        con.commit()
    finally:
        con.close()
    j2 = c.get(f"/api/dataset/{sid}/calibration/auto").json()
    assert j2["determined_now"] is True
    assert all(e["algo"] == energy_calib.ALGO_VERSION
               for e in j2["evidence"].values())
    # now current: a plain re-ask is cached again
    j3 = c.get(f"/api/dataset/{sid}/calibration/auto").json()
    assert j3["determined_now"] is False


def test_evidence_unknown_and_out_of_scope_404(env):
    c, scan_dir = env
    _fill(scan_dir, CLEAN_LINES)
    sid = _find_scan_id(web.STATE["db"], "120000_ev_map_1300eV")
    assert c.get("/api/dataset/999999/calibration/auto").status_code == 404
    saved = web.STATE["scope"]
    web.STATE["scope"] = access.Scope("user", "/nonexistent")
    try:
        assert c.get(f"/api/dataset/{sid}/calibration/auto").status_code == 404
    finally:
        web.STATE["scope"] = saved


# ---------------------------------------------------------------------------
# store-level: evidence round-trip and migration of a pre-existing DB
# ---------------------------------------------------------------------------

def test_store_evidence_roundtrip_and_clear(tmp_path):
    db = str(tmp_path / "cal.db")
    ev = {"sdd1": {"det": "sdd1", "gain": 10.4, "offset": -3.0,
                   "sigma_gain": 0.05, "sigma_offset": 2.0,
                   "sigma500": 2.1, "sigma1000": 3.4, "n_anchors": 3,
                   "methods": ["prior", "consensus"], "margin": 0.2,
                   "quality": 0.5, "trusted": True, "notes": []}}
    decisions = {"sdd1": {"gain": 10.4, "offset": -3.0, "applied": True,
                          "reason": "r", "state": "ok", "stored_gain": 10.0,
                          "stored_offset": 0.0, "n_agree": 3, "n_lines": 3,
                          "tol_ev": 6.0, "outliers": [],
                          "source": "own", "sigma500": 2.1,
                          "sigma1000": 3.4}}
    energy_calib.replace_decisions(db, 1, decisions, ev=1300.0,
                                   report={"detectors": []},
                                   evidence=ev, algo="test-1")
    got = energy_calib.get_evidence(db, 1)
    assert got["sdd1"]["trusted"] is True
    assert got["sdd1"]["methods"] == ["prior", "consensus"]
    assert got["sdd1"]["sigma500"] == 2.1
    assert got["sdd1"]["algo"] == "test-1"
    dec = energy_calib.get_decisions(db, 1)
    assert dec["sdd1"]["source"] == "own" and dec["sdd1"]["sigma1000"] == 3.4
    assert energy_calib.evidence_algo(db, 1) == "test-1"
    # replacing without evidence clears the evidence rows (fresh run wins)
    energy_calib.replace_decisions(db, 1, decisions, ev=1300.0)
    assert energy_calib.get_evidence(db, 1) == {}
    assert energy_calib.evidence_algo(db, 1) is None
    # clear removes everything
    energy_calib.replace_decisions(db, 1, decisions, evidence=ev, algo="t")
    energy_calib.clear(db, 1)
    assert energy_calib.get_evidence(db, 1) == {}
    assert energy_calib.get_decisions(db, 1) == {}
    assert energy_calib.has_report(db, 1) is False


def test_store_migrates_pre_existing_db(tmp_path):
    # a database written before phase G (no source/sigma columns, no
    # evidence table) must pick everything up idempotently
    db = str(tmp_path / "old.db")
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE energy_calibration (
            scan_id INTEGER NOT NULL, det TEXT NOT NULL,
            gain REAL NOT NULL, offset REAL NOT NULL,
            stored_gain REAL, stored_offset REAL,
            applied INTEGER NOT NULL, reason TEXT, state TEXT,
            n_agree INTEGER, n_lines INTEGER, tol_ev REAL, outliers TEXT,
            created_at TEXT, PRIMARY KEY (scan_id, det));
        CREATE TABLE energy_calibration_report (
            scan_id INTEGER PRIMARY KEY, ev REAL, report TEXT NOT NULL,
            created_at TEXT);
        INSERT INTO energy_calibration
            (scan_id, det, gain, offset, applied, created_at)
            VALUES (9, 'sdd1', 10.0, 0.0, 1, 'x');
    """)
    con.commit()
    con.close()
    dec = energy_calib.get_decisions(db, 9)
    assert dec["sdd1"]["gain"] == 10.0
    assert dec["sdd1"]["source"] is None       # column added, value absent
    ev = {"sdd2": {"gain": 10.2, "offset": 1.0, "trusted": False,
                   "n_anchors": 0, "methods": ["prior"], "notes": ["n"]}}
    decisions = {"sdd2": {"gain": 10.0, "offset": 0.0, "applied": False,
                          "reason": "r", "state": "ok"}}
    energy_calib.replace_decisions(db, 9, decisions, evidence=ev, algo="m-1")
    got = energy_calib.get_evidence(db, 9)
    assert got["sdd2"]["trusted"] is False
    assert got["sdd2"]["notes"] == ["n"]
    assert energy_calib.get_decisions(db, 9)["sdd2"]["gain"] == 10.0