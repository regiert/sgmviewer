"""Phase G3: project epochs and per-scan resolution over the HTTP API.

Synthesises flat-map scans (two in one project, one in another) and checks
the epoch layer: evidence of a project's scans pools into epochs
(n_scans), every decision carries its resolution (resolved_source /
deviates / epoch_seq), the resolution is persisted, and one project's
evidence never reaches another (packaged-app parity). Also covers the
store-level round-trips and the migration of a pre-existing database.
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
    """Two scans in prjTEST00005 (different days -> different ts) and one
    in prjTEST00006."""
    root = tmp_path / "data"
    root.mkdir()
    dirs = {}
    for proj, day, name in (
            ("prjTEST00005", "2026-01-01", "120000_ev_map_1300eV"),
            ("prjTEST00005", "2026-01-02", "130000_ev_map_1300eV"),
            ("prjTEST00006", "2026-01-01", "120000_ev_map_1300eV")):
        d = root / proj / "raw" / day / name
        d.mkdir(parents=True)
        for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
            _write_bin(str(d / f"{det}_0.bin"),
                       np.zeros(256, dtype=np.uint32))
        dirs[(proj, day)] = d
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    yield TestClient(web.app), dirs
    web.STATE.clear()
    web.STATE.update(saved)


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
        _write_bin(os.path.join(str(scan_dir), f"{det}_0.bin"),
                   np.clip(y, 0, 2**32 - 1))


def _find_scan_id(db, name, project=None):
    con = sqlite3.connect(db)
    try:
        q, args = "SELECT id FROM scans WHERE name=?", [name]
        if project:
            q += " AND project=?"
            args.append(project)
        q += " ORDER BY id LIMIT 1"
        return con.execute(q, args).fetchone()[0]
    finally:
        con.close()


# ---------------------------------------------------------------------------
# endpoint: epochs pool the project's evidence; resolution rides the decisions
# ---------------------------------------------------------------------------

def test_epochs_pool_project_evidence_and_resolve(env):
    c, dirs = env
    a1 = dirs[("prjTEST00005", "2026-01-01")]
    a2 = dirs[("prjTEST00005", "2026-01-02")]
    db = web.STATE["db"]
    sid1 = _find_scan_id(db, "120000_ev_map_1300eV", "prjTEST00005")
    _fill(a1)
    j1 = c.get(f"/api/dataset/{sid1}/calibration/auto").json()
    assert j1["determined_now"] is True
    # first scan of the project: its own evidence is the whole epoch
    eps = j1.get("epochs") or {}
    assert eps, j1.keys()
    for det, elist in eps.items():
        assert len(elist) == 1
        assert elist[0]["n_scans"] == 1
        assert sid1 in elist[0]["scan_ids"]
    for det, d in j1["decisions"].items():
        assert d["resolved_source"] in ("own", "epoch")
        assert d["deviates"] is False
    # second scan: the epoch now pools both scans
    sid2 = _find_scan_id(db, "130000_ev_map_1300eV")
    _fill(a2)
    j2 = c.get(f"/api/dataset/{sid2}/calibration/auto").json()
    assert j2["determined_now"] is True
    eps = j2.get("epochs") or {}
    assert eps
    for det, elist in eps.items():
        assert len(elist) == 1, (det, elist)   # stable calibration: one epoch
        assert elist[0]["n_scans"] == 2, (det, elist[0])
        assert set(elist[0]["scan_ids"]) == {sid1, sid2}
    # the resolution is persisted on the decisions
    stored = energy_calib.get_decisions(db, sid2)
    for det, d in stored.items():
        assert d["resolved_source"] in ("own", "epoch"), (det, d)
        assert d["deviates"] in (False, None)
        assert d["epoch_seq"] == 0
    # the response carries the fresh resolution too
    for det, d in j2["decisions"].items():
        assert d.get("resolved_source") in ("own", "epoch")
        assert d.get("deviates") is False


def test_epoch_resolution_falls_back_for_a_featureless_scan(env):
    # a scan with no usable peaks gets no evidence; its project epoch (from
    # the other scan) still resolves the decisions - labelled, never "ok"
    c, dirs = env
    a1 = dirs[("prjTEST00005", "2026-01-01")]
    a2 = dirs[("prjTEST00005", "2026-01-02")]
    db = web.STATE["db"]
    sid1 = _find_scan_id(db, "120000_ev_map_1300eV", "prjTEST00005")
    _fill(a1)
    c.get(f"/api/dataset/{sid1}/calibration/auto")
    sid2 = _find_scan_id(db, "130000_ev_map_1300eV", "prjTEST00005")
    # a2 stays zero-filled: no evidence rows for it
    j2 = c.get(f"/api/dataset/{sid2}/calibration/auto").json()
    assert j2["evidence"] == {}
    assert j2["applied"] == {}
    eps = j2.get("epochs") or {}
    # the epoch of the project pools only scan 1 (scan 2 has no evidence)
    for det, elist in eps.items():
        assert elist[0]["n_scans"] == 1
        assert elist[0]["scan_ids"] == [sid1]
    for det, d in j2["decisions"].items():
        assert d["applied"] is False
        assert d["resolved_source"] in ("epoch", "stored"), (det, d)
        assert d.get("resolution_state") in ("inferred", "unverified")


def test_projects_are_isolated(env):
    # prjTEST00006's scan never sees prjTEST00005's evidence (and the other
    # way round): the packaged app may hold exactly one project
    c, dirs = env
    a1 = dirs[("prjTEST00005", "2026-01-01")]
    b1 = dirs[("prjTEST00006", "2026-01-01")]
    db = web.STATE["db"]
    # both projects share the scan name; disambiguate by project
    sid_a = _find_scan_id(db, "120000_ev_map_1300eV", "prjTEST00005")
    sid_b = _find_scan_id(db, "120000_ev_map_1300eV", "prjTEST00006")
    _fill(a1)
    j = c.get(f"/api/dataset/{sid_a}/calibration/auto").json()
    assert j["epochs"]                       # project A has evidence
    assert all(sid_a in e["scan_ids"]
               for el in j["epochs"].values() for e in el)
    # project B: featureless, never determined with lines
    jb = c.get(f"/api/dataset/{sid_b}/calibration/auto").json()
    assert not jb.get("epochs")              # no pooled epochs at all
    assert not energy_calib.get_project_epochs(db, "prjTEST00006")
    assert energy_calib.get_project_epochs(db, "prjTEST00005")
    # the store-level isolation: A's rows exist only under A
    con = sqlite3.connect(db)
    try:
        rows = con.execute(
            "SELECT DISTINCT project FROM calibration_epoch").fetchall()
    finally:
        con.close()
    assert [r[0] for r in rows] == ["prjTEST00005"]


# ---------------------------------------------------------------------------
# store-level: epoch round-trip, resolution columns, migration
# ---------------------------------------------------------------------------

def test_store_epoch_roundtrip_and_resolution(tmp_path):
    db = str(tmp_path / "cal.db")
    epochs = {"sdd1": [{"seq": 0, "t0": "2026-01-01 00:00:00",
                        "t1": "2026-01-02 00:00:00", "gain": 10.2,
                        "offset": -1.0, "sigma_gain": 0.03,
                        "sigma_offset": 1.5, "sigma500": 1.8,
                        "sigma1000": 3.2, "n_scans": 2, "n_dev": 1,
                        "weak": False, "scan_ids": [7, 8]}]}
    r = energy_calib.replace_project_epochs(db, "prjX1", epochs, algo="t-1")
    assert r["n"] == 1 and r["dets"] == ["sdd1"]
    got = energy_calib.get_project_epochs(db, "prjX1")
    e = got["sdd1"][0]
    assert e["gain"] == 10.2 and e["n_dev"] == 1
    assert e["weak"] is False and e["scan_ids"] == [7, 8]
    assert e["algo"] == "t-1"
    # replacing clears the project's old rows, other projects untouched
    energy_calib.replace_project_epochs(db, "prjX2", epochs, algo="t-1")
    energy_calib.replace_project_epochs(db, "prjX1", {}, algo="t-1")
    assert energy_calib.get_project_epochs(db, "prjX1") == {}
    assert energy_calib.get_project_epochs(db, "prjX2")
    energy_calib.clear_project_epochs(db, "prjX2")
    assert energy_calib.get_project_epochs(db, "prjX2") == {}
    # resolution columns ride the decisions
    decisions = {"sdd1": {"gain": 10.2, "offset": -1.0, "applied": False,
                          "reason": "r", "state": "ok",
                          "resolved_source": "epoch", "deviates": False,
                          "epoch_seq": 0}}
    energy_calib.replace_decisions(db, 7, decisions)
    d = energy_calib.get_decisions(db, 7)["sdd1"]
    assert d["resolved_source"] == "epoch"
    assert d["deviates"] is False and d["epoch_seq"] == 0
    energy_calib.update_resolution(db, 7, {
        "sdd1": {"resolved_source": "own", "deviates": True,
                 "epoch_seq": 0}})
    d = energy_calib.get_decisions(db, 7)["sdd1"]
    assert d["resolved_source"] == "own"
    assert d["deviates"] is True and d["epoch_seq"] == 0


def test_store_migrates_pre_existing_db_with_epochs(tmp_path):
    # a database written before phase G (the phase F schema, no G columns,
    # no evidence/epoch tables) picks everything up idempotently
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
        CREATE TABLE scans (id INTEGER PRIMARY KEY, project TEXT,
                            name TEXT, ts TEXT);
    """)
    con.commit()
    con.close()
    d = energy_calib.get_decisions(db, 1)
    assert d == {}                                   # migration ran, empty
    assert energy_calib.get_decisions(db, 999) == {}  # idempotent
    energy_calib.replace_project_epochs(
        db, "prjM", {"sdd1": [{"seq": 0, "gain": 10.0, "offset": 0.0,
                               "n_scans": 1, "weak": False, "scan_ids": [1]}]},
        algo="m-1")
    assert energy_calib.get_project_epochs(db, "prjM")["sdd1"][0]["gain"] == 10.0
    energy_calib.update_resolution(db, 1, {"sdd1": {"resolved_source": "epoch",
                                                    "deviates": False,
                                                    "epoch_seq": 0}})
    # project_evidence joins the scans table for the timestamp
    con = sqlite3.connect(db)
    con.execute("INSERT INTO scans (id, project, name, ts) VALUES "
                "(1, 'prjM', 's', '2026-01-01 00:00:00')")
    con.execute("INSERT INTO calibration_evidence (scan_id, det, gain, "
                "offset, trusted, quality, algo) VALUES "
                "(1, 'sdd1', 10.0, 0.0, 1, 0.9, 'm-1')")
    con.commit()
    con.close()
    rows = energy_calib.project_evidence(db, "prjM", "m-1")
    assert len(rows) == 1
    assert rows[0]["ts"] == "2026-01-01 00:00:00"
    assert rows[0]["trusted"] is True
    # a different algorithm version sees nothing (invalidated)
    assert energy_calib.project_evidence(db, "prjM", "other") == []