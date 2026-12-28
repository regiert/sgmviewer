"""Phase H1: the health collector (stat-only), the stored-vs-live structure
choice, persistence + freshness, the project/scan queries, and the web
job/endpoints."""
import json
import os
import sqlite3
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, health, scanner, web

ROW_BYTES = 4 * 256          # one pixel row: float32 x 256 px (SDD)


def _mk_scan(root, *, energies=(700.0, 701.0), rows=10,
             dets=("sdd1", "sdd2"), mcc=True, name="093129_t_stack"):
    """A synthetic Gen 3 stack dir with exactly-sized sdd bins."""
    p = root / "raw" / "2026-12-01" / name
    for ev in energies:
        d = p / f"part_{int(ev)}eV"
        d.mkdir(parents=True)
        for det in dets:
            (d / f"{det}_0.bin").write_bytes(b"\0" * (rows * ROW_BYTES))
        if mcc:
            (d / "mcc_flyer_0.csv").write_text("i0\n1\n")
    return p


def _meta(intended, completed, *, rows=10, kind="stack", is_complete=True,
          ring=None, notes=None):
    def fn(path):
        return SimpleNamespace(kind=kind,
                               intended_energies=list(intended),
                               completed_energies=list(completed),
                               is_complete=is_complete, n_points=rows,
                               ring_current=list(ring or []),
                               notes=list(notes or []))
    return fn


def _db(tmp_path):
    db = str(tmp_path / "cat.db")
    con = scanner.open_db(db)
    con.close()
    return db


def _add_scan(db, scan_id=1, *, project="prjX", name="093129_t_stack",
              kind="stack"):
    con = sqlite3.connect(db)
    try:
        con.execute(
            "INSERT INTO scans (id, project, name, kind, ts) VALUES (?,?,?,?,?)",
            (scan_id, project, name, kind, "2026-12-01 09:31:29"))
        con.commit()
    finally:
        con.close()


def _scan_row(scan_id=1, **over):
    row = {"id": scan_id, "name": "093129_t_stack", "ts": "2026-12-01 09:31:29",
           "kind": "stack", "n_ev": 2, "bytes": 0, "n_files": 0,
           "signals": None}
    row.update(over)
    return row


# --- collector ---------------------------------------------------------------

def test_collect_structure_live(tmp_path):
    p = _mk_scan(tmp_path)
    s = health.collect_structure(str(p), None,
                                 metadata_fn=_meta([700.0, 701.0],
                                                   [700.0, 701.0]))
    assert s["kind"] == "stack"
    assert [d["ev"] for d in s["dirs"]] == [700.0, 701.0]
    assert all(d["dets"] == {"sdd1": 10, "sdd2": 10} for d in s["dirs"])
    assert all(d["has_mcc"] for d in s["dirs"])
    assert s["intended"] == [700.0, 701.0]
    assert s["completed"] == [700.0, 701.0]
    assert s["n_points"] == 10


def test_collect_structure_missing_dir(tmp_path):
    assert health.collect_structure(str(tmp_path / "gone")) is None


def test_collect_structure_flat_map(tmp_path):
    p = tmp_path / "raw" / "2026-12-01" / "093129_xeol_map"
    p.mkdir(parents=True)
    (p / "sdd1_0.bin").write_bytes(b"\0" * (256 * ROW_BYTES))
    (p / "mcc_flyer_0.csv").write_text("i0\n1\n")
    s = health.collect_structure(str(p), None,
                                 metadata_fn=_meta([], [], kind="map",
                                                   is_complete=None))
    assert s["kind"] == "map"
    assert len(s["dirs"]) == 1
    assert s["dirs"][0]["ev"] is None
    assert s["dirs"][0]["dets"] == {"sdd1": 256}


def test_collect_structure_prefers_matching_stored(tmp_path):
    """The catalogue's walk captured the sizes for free: when the eV dirs
    still match, the stored structure is used (no per-eV recursion)."""
    p = _mk_scan(tmp_path)
    stored = {"dirs": {f"part_{int(ev)}eV":
                       {"dets": {"sdd1": 7 * ROW_BYTES, "sdd2": 7 * ROW_BYTES},
                        "mcc": True, "n_files": 3, "newest_mtime": 0.0}
                       for ev in (700.0, 701.0)},
              "newest_mtime": 12345.0}
    signals = json.dumps({"day": "2026-12-01", "structure": stored})
    s = health.collect_structure(str(p), signals,
                                 metadata_fn=_meta([700.0, 701.0],
                                                   [700.0, 701.0]))
    assert all(d["dets"] == {"sdd1": 7, "sdd2": 7} for d in s["dirs"])
    assert s["newest_mtime"] == 12345.0


def test_collect_structure_stale_stored_falls_back_to_live(tmp_path):
    p = _mk_scan(tmp_path)
    # stored structure knows only one eV dir; the scan has two on disk
    stored = {"dirs": {"part_700eV":
                       {"dets": {"sdd1": ROW_BYTES}, "mcc": True,
                        "n_files": 2, "newest_mtime": 0.0}},
              "newest_mtime": 0.0}
    signals = json.dumps({"structure": stored})
    s = health.collect_structure(str(p), signals,
                                 metadata_fn=_meta([700.0, 701.0],
                                                   [700.0, 701.0]))
    assert len(s["dirs"]) == 2               # live walk replaced the stale one
    assert all(d["dets"] == {"sdd1": 10, "sdd2": 10} for d in s["dirs"])


# --- Tier 1 collection (phase H2) ----------------------------------------------

def _csv(i0_vals):
    """A realistic mcc_flyer csv: comment header + 8 columns, I0 first."""
    rows = ["# ch1,ch2,ch3,ch4,ch5,ch6,ch7,ch8"]
    rows += [f"{v},0.1,0.2,0.3,0.4,0.5,0.6,0.7" for v in i0_vals]
    return "\n".join(rows) + "\n"


def test_collect_structure_i0_trace(tmp_path):
    p = _mk_scan(tmp_path)
    (p / "part_700eV" / "mcc_flyer_0.csv").write_text(_csv([100.0, 99.5]))
    s = health.collect_structure(str(p), None,
                                 metadata_fn=_meta([700.0, 701.0],
                                                    [700.0, 701.0]))
    by_ev = {d["ev"]: d for d in s["dirs"]}
    assert by_ev[700.0]["i0_trace"] == [100.0, 99.5]
    # the untouched energy keeps the _mk_scan stub csv ("i0" + "1")
    assert by_ev[701.0]["i0_trace"] == [1.0]


def test_collect_structure_flat_i0_from_root(tmp_path):
    p = tmp_path / "raw" / "2026-12-01" / "093129_x_map"
    p.mkdir(parents=True)
    (p / "sdd1_0.bin").write_bytes(b"\0" * (256 * ROW_BYTES))
    (p / "mcc_flyer_0.csv").write_text(_csv([50.0, 49.0, 48.0]))
    s = health.collect_structure(str(p), None,
                                 metadata_fn=_meta([], [], kind="map",
                                                    is_complete=None))
    assert s["dirs"][0]["i0_trace"] == [50.0, 49.0, 48.0]


def test_i0_trace_downsampled_tail_kept(tmp_path):
    cap = health.health_core.I0_MAX_SAMPLES
    p = _mk_scan(tmp_path)
    n = 3 * cap
    (p / "part_700eV" / "mcc_flyer_0.csv").write_text(
        _csv([float(i) for i in range(n)]))
    s = health.collect_structure(str(p), None,
                                 metadata_fn=_meta([700.0, 701.0],
                                                    [700.0, 701.0]))
    tr = {d["ev"]: d["i0_trace"] for d in s["dirs"]}[700.0]
    assert len(tr) <= cap + 1
    assert tr[-1] == float(n - 1)          # the final sample survives
    assert tr[0] == 0.0


def test_newest_mcc_file_wins(tmp_path):
    p = _mk_scan(tmp_path)
    d = p / "part_700eV"
    (d / "mcc_flyer_old.csv").write_text(_csv([1.0, 2.0]))
    (d / "mcc_flyer_new.csv").write_text(_csv([7.0, 8.0]))
    old = time.time() - 3600
    for fn in ("mcc_flyer_0.csv", "mcc_flyer_old.csv"):
        os.utime(d / fn, (old, old))
    s = health.collect_structure(str(p), None,
                                 metadata_fn=_meta([700.0, 701.0],
                                                    [700.0, 701.0]))
    tr = {d2["ev"]: d2["i0_trace"] for d2 in s["dirs"]}[700.0]
    assert tr == [7.0, 8.0]


def test_examine_i0_collapse_end_to_end(tmp_path):
    db = _db(tmp_path)
    _add_scan(db)
    p = _mk_scan(tmp_path)
    # energy 701: normal flux, then a beam dump that stays down
    (p / "part_701eV" / "mcc_flyer_0.csv").write_text(
        _csv([100.0] * 20 + [0.5] * 10))
    r = health.examine(db, _scan_row(), str(p), now=10**9,
                       metadata_fn=_meta([700.0, 701.0], [700.0, 701.0]))
    assert r["status"] == "bad"
    codes = [f["code"] for f in r["findings"]]
    assert "i0_collapse" in codes
    got = health.scan_health(db, 1)
    assert got["usable"]["energies"] == [700.0]
    assert got["tier"] == 1


def test_examine_i0_unreadable_warns(tmp_path):
    db = _db(tmp_path)
    _add_scan(db)
    p = _mk_scan(tmp_path)
    (p / "part_700eV" / "mcc_flyer_0.csv").write_text("garbage\n,1,2\n")
    r = health.examine(db, _scan_row(), str(p), now=10**9,
                       metadata_fn=_meta([700.0, 701.0], [700.0, 701.0]))
    codes = [f["code"] for f in r["findings"]]
    assert "i0_unreadable" in codes
    assert r["status"] == "warn"


def test_examine_ring_dip_end_to_end(tmp_path):
    db = _db(tmp_path)
    _add_scan(db)
    p = _mk_scan(tmp_path)
    r = health.examine(db, _scan_row(), str(p), now=10**9,
                       metadata_fn=_meta([700.0, 701.0], [700.0, 701.0],
                                         ring=[219.0, 100.0]))
    codes = [f["code"] for f in r["findings"]]
    assert "ring_dip" in codes
    f = next(f for f in r["findings"] if f["code"] == "ring_dip")
    assert f["ev"] == 701.0          # ring index 1 -> sorted energy order
    assert r["status"] == "warn"


def test_examine_h5_unreadable_note_end_to_end(tmp_path):
    db = _db(tmp_path)
    _add_scan(db)
    p = _mk_scan(tmp_path)
    r = health.examine(db, _scan_row(), str(p), now=10**9,
                       metadata_fn=_meta(
                           [700.0, 701.0], [700.0, 701.0],
                           notes=["h5 metadata unreadable: unable to open "
                                  "file (NO_FILE)"]))
    codes = [f["code"] for f in r["findings"]]
    assert "h5_unreadable" in codes
    assert r["status"] == "warn"


# --- examine / persistence -----------------------------------------------------

def test_examine_persists_and_is_fresh(tmp_path):
    db = _db(tmp_path)
    _add_scan(db)
    p = _mk_scan(tmp_path)
    row = _scan_row()
    r = health.examine(db, row, str(p), now=10**9,
                       metadata_fn=_meta([700.0, 701.0], [700.0, 701.0]))
    assert r["status"] == "ok"
    sig = health.src_sig(row, str(p))
    assert health.is_fresh(db, 1, sig)
    assert not health.is_fresh(db, 1, sig + "x")
    got = health.scan_health(db, 1)
    assert got["status"] == "ok"
    assert got["findings"] == []
    assert got["usable"]["energies"] == [700.0, 701.0]


def test_examine_missing_dir_is_bad(tmp_path):
    db = _db(tmp_path)
    _add_scan(db)
    r = health.examine(db, _scan_row(), None)
    assert r["status"] == "bad"
    got = health.scan_health(db, 1)
    assert got["status"] == "bad"
    assert [f["code"] for f in got["findings"]] == ["dir_missing"]


def test_examine_truncated_stack_flags_and_masks(tmp_path):
    db = _db(tmp_path)
    _add_scan(db)
    p = _mk_scan(tmp_path)
    # second energy's sdd2 stops early (partial write)
    (p / "part_701eV" / "sdd2_0.bin").write_bytes(b"\0" * (4 * ROW_BYTES))
    r = health.examine(db, _scan_row(), str(p), now=10**9,
                       metadata_fn=_meta([700.0, 701.0], [700.0, 701.0]))
    assert r["status"] == "bad"
    codes = [f["code"] for f in r["findings"]]
    assert "truncated_raster" in codes
    got = health.scan_health(db, 1)
    assert got["usable"]["energies"] == [700.0]      # 701 is not usable
    assert got["valid_fraction"] < 1.0


def test_sig_changes_with_catalogue_row(tmp_path):
    p = _mk_scan(tmp_path)
    row = _scan_row()
    s1 = health.src_sig(row, str(p))
    s2 = health.src_sig(_scan_row(bytes=row["bytes"] + 1), str(p))
    assert s1 != s2
    assert health.src_sig(row, None) != s1           # missing dir differs


def test_store_unreadable(tmp_path):
    db = _db(tmp_path)
    _add_scan(db, 7, name="x")
    health.store_unreadable(db, 7, "h5 unreadable", "{}")
    got = health.scan_health(db, 7)
    assert got["status"] == "unreadable"
    assert got["summary"] == "h5 unreadable"
    assert [f["code"] for f in got["findings"]] == ["examine_failed"]


# --- queries --------------------------------------------------------------------

def test_project_health_groups_and_counts(tmp_path):
    db = _db(tmp_path)
    con = sqlite3.connect(db)
    con.executemany(
        "INSERT INTO scans (id, project, name, kind, ts, n_ev, bytes,"
        " n_files, signals) VALUES (?,?,?,?,?,?,?,?,?)",
        [(1, "prjX", "a", "stack", "2026-12-01 09:00:00", 2, 0, 0, None),
         (2, "prjX", "b", "map", "2026-12-02 09:00:00", 0, 0, 0, None),
         (3, "prjX", "c", "nxs", "2026-12-03 09:00:00", 0, 0, 0, None),
         (4, "prjY", "d", "stack", "2026-12-01 09:00:00", 2, 0, 0, None)])
    con.commit()
    con.close()
    p = _mk_scan(tmp_path)
    health.examine(db, _scan_row(1), str(p), now=10**9,
                   metadata_fn=_meta([700.0, 701.0], [700.0, 701.0]))
    health.examine(db, _scan_row(2, kind="map"), None)   # missing -> bad
    out = health.project_health(db, "prjX")
    assert out["n_scans"] == 2                   # nxs excluded
    assert out["counts"]["ok"] == 1
    assert out["counts"]["bad"] == 1
    assert out["counts"]["unexamined"] == 0
    by_id = {s["scan_id"]: s for s in out["scans"]}
    assert by_id[2]["status"] == "bad"
    assert by_id[2]["findings"][0]["code"] == "dir_missing"
    # other projects untouched
    assert health.project_health(db, "prjY")["n_examined"] == 0
    assert health.project_health(db, "prjY")["counts"]["unexamined"] == 1


def test_scan_health_unexamined(tmp_path):
    db = _db(tmp_path)
    con = sqlite3.connect(db)
    con.execute("INSERT INTO scans (id, project, name, kind) VALUES "
                "(9, 'prjX', 'a', 'stack')")
    con.commit()
    con.close()
    got = health.scan_health(db, 9)
    assert got["status"] == "unexamined"
    assert got["findings"] == []
    assert health.scan_health(db, 999) is None   # unknown scan


# ---------------------------------------------------------------------------
# the web job + endpoints (same fixture pattern as the calibration job)
# ---------------------------------------------------------------------------

@pytest.fixture
def webenv(tmp_path):
    """Two synthetic stacks in one project: one clean, one truncated."""
    root = tmp_path / "data"
    root.mkdir()
    prj = root / "prjTESTH00001"
    d1 = prj / "raw" / "2026-01-01" / "120000_clean_stack"
    for ev in (700, 701):
        d = d1 / f"part_{ev}eV"
        d.mkdir(parents=True)
        for det in ("sdd1", "sdd2"):
            np.zeros(256, dtype=np.uint32).tofile(str(d / f"{det}_0.bin"))
        (d / "mcc_flyer_0.csv").write_text("i0\n1\n")
    d2 = prj / "raw" / "2026-01-02" / "130000_trunc_stack"
    for i, ev in enumerate((700, 701)):
        d = d2 / f"part_{ev}eV"
        d.mkdir(parents=True)
        np.zeros(256, dtype=np.uint32).tofile(str(d / "sdd1_0.bin"))
        # second detector stops early in the second energy
        np.zeros(100 if i else 256, dtype=np.uint32).tofile(
            str(d / "sdd2_0.bin"))
        (d / "mcc_flyer_0.csv").write_text("i0\n1\n")
    # everything settled 2 h ago (a fresh mtime would mean "still arriving")
    old = time.time() - 7200
    for p in sorted(root.rglob("*"), key=lambda p: len(str(p)), reverse=True):
        os.utime(p, (old, old))
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    jobs = dict(web._PROJ_HEALTH)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    web._PROJ_HEALTH.clear()
    yield TestClient(web.app)
    web.STATE.clear()
    web.STATE.update(saved)
    web._PROJ_HEALTH.clear()
    web._PROJ_HEALTH.update(jobs)


def _wait_health(c, project, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = c.get(f"/api/project/{project}/health").json()["job"]
        if not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError("health job did not finish in time")


def test_health_endpoints_and_job(webenv):
    c = webenv
    PRJ = "prjTESTH00001"
    j = c.get(f"/api/project/{PRJ}/health").json()
    assert j["n_scans"] == 2
    assert j["counts"]["unexamined"] == 2

    r = c.post(f"/api/project/{PRJ}/health/run")
    assert r.status_code == 200 and r.json()["started"] is True
    st = _wait_health(c, PRJ)
    assert st["error"] is None and st["cancelled"] is False
    assert st["examined"] == 2

    j = c.get(f"/api/project/{PRJ}/health").json()
    assert j["counts"]["ok"] == 1
    assert j["counts"]["bad"] == 1
    by_name = {s["name"]: s for s in j["scans"]}
    assert by_name["120000_clean_stack"]["status"] == "ok"
    trunc = by_name["130000_trunc_stack"]
    assert trunc["status"] == "bad"
    assert "truncated_raster" in [f["code"] for f in trunc["findings"]]

    # the per-scan endpoint serves the same verdict
    con = sqlite3.connect(web.STATE["db"])
    sid = con.execute("SELECT id FROM scans WHERE name = '130000_trunc_stack'"
                      ).fetchone()[0]
    con.close()
    d = c.get(f"/api/dataset/{sid}/health").json()
    assert d["status"] == "bad"

    # idempotent: a second run skips everything (verdicts still fresh)
    c.post(f"/api/project/{PRJ}/health/run")
    st = _wait_health(c, PRJ)
    assert st["skipped"] == 2 and st["examined"] == 0

    # refresh forces re-examination
    c.post(f"/api/project/{PRJ}/health/run?refresh=1")
    st = _wait_health(c, PRJ)
    assert st["examined"] == 2 and st["skipped"] == 0

    # unknown project: 404, never 403
    assert c.get("/api/project/prjNOPE9/health").status_code == 404
    assert c.get("/api/dataset/999999/health").status_code == 404
