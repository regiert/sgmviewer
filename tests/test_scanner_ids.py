"""Regression tests for scan-id stability across rescans.

2026-12-15 incident: ``store_project`` deleted and reinserted every scan of
a project, so each rescan reassigned all scan ids and orphaned the tables
that reference scans by id (normalization registry, per-scan edge overrides
in scan_class, reference_scan_id in project defaults). Ids must now be
preserved for unchanged ``(name, ts)`` rows; only genuinely new scans may
receive a new id.
"""

import sqlite3

from sgmviewer import scanner


# ---------------- helpers ----------------

def _db(tmp_path):
    con = scanner.open_db(str(tmp_path / "test.db"))
    # Sentinel row from another project: keeps SQLite's auto-rowid allocator
    # away from low numbers so tests observe stable, non-reused ids.
    con.execute("INSERT INTO scans (id, project, name) VALUES (900000, 'other', 'x')")
    con.commit()
    return con


def _scan(name, ts="2026-12-01 10:00:00"):
    return {"name": name, "kind": "stack", "type": "stack", "ts": ts,
            "bytes": 1000, "n_files": 3, "n_ev": 50,
            "ev_min": 270.0, "ev_max": 320.0, "signals": "{}"}


def _result(project, scans):
    return {"name": project, "path": f"/data/{project}", "generation": 3,
            "layout": "gen3", "scans": scans, "exps": [], "reports": [],
            "processed_bytes": 0, "sig": "sig", "error": None}


def _ids(con, project):
    return dict(con.execute(
        "SELECT name, id FROM scans WHERE project=?", (project,)))


# ---------------- tests ----------------

def test_rescan_preserves_ids(tmp_path):
    con = _db(tmp_path)
    scans = [_scan("a_stack"), _scan("b_stack", ts="2026-12-01 11:00:00")]
    scanner.store_project(con, _result("prjX", list(scans)))
    before = _ids(con, "prjX")
    assert set(before) == {"a_stack", "b_stack"}

    # identical rescan: every id must be unchanged
    scanner.store_project(con, _result("prjX", list(scans)))
    assert _ids(con, "prjX") == before


def test_new_scan_gets_new_id_old_untouched(tmp_path):
    con = _db(tmp_path)
    scanner.store_project(con, _result("prjX", [_scan("a_stack")]))
    before = _ids(con, "prjX")

    scanner.store_project(con, _result(
        "prjX", [_scan("a_stack"), _scan("c_stack")]))
    after = _ids(con, "prjX")
    assert after["a_stack"] == before["a_stack"]   # unchanged scan keeps id
    assert "c_stack" in after                      # new scan appended
    assert after["c_stack"] not in before.values()
    assert len(after) == 2


def test_removed_scan_gone_others_kept(tmp_path):
    con = _db(tmp_path)
    scanner.store_project(con, _result(
        "prjX", [_scan("a_stack"), _scan("b_stack")]))
    before = _ids(con, "prjX")

    scanner.store_project(con, _result("prjX", [_scan("a_stack")]))
    after = _ids(con, "prjX")
    assert set(after) == {"a_stack"}
    assert after["a_stack"] == before["a_stack"]


def test_changed_ts_treated_as_different_scan(tmp_path):
    """Same name but a different ts is a different physical scan: the old row
    must not be silently reused for it, and an unchanged sibling keeps its id."""
    con = _db(tmp_path)
    scanner.store_project(con, _result("prjX", [
        _scan("a_stack", ts="2026-12-01 10:00:00"),
        _scan("b_stack", ts="2026-12-01 11:00:00")]))
    before = _ids(con, "prjX")

    scanner.store_project(con, _result("prjX", [
        _scan("a_stack", ts="2026-12-01 10:00:00"),          # unchanged
        _scan("b_stack", ts="2026-12-01 12:00:00")]))        # ts changed
    after = _ids(con, "prjX")
    assert after["a_stack"] == before["a_stack"]
    rows = dict(con.execute(
        "SELECT name, ts FROM scans WHERE project='prjX'"))
    assert rows["b_stack"] == "2026-12-01 12:00:00"  # old row not reused


def test_metadata_fields_still_updated(tmp_path):
    """Preserving ids must not freeze the mutable metadata."""
    con = _db(tmp_path)
    scanner.store_project(con, _result("prjX", [_scan("a_stack")]))
    sid = _ids(con, "prjX")["a_stack"]

    s2 = _scan("a_stack")
    s2["bytes"] = 4242
    scanner.store_project(con, _result("prjX", [s2]))
    row = con.execute("SELECT bytes FROM scans WHERE id=?", (sid,)).fetchone()
    assert row[0] == 4242


def test_other_projects_untouched(tmp_path):
    con = _db(tmp_path)
    scanner.store_project(con, _result("prjX", [_scan("a_stack")]))
    scanner.store_project(con, _result("prjY", [_scan("y_stack")]))
    before = _ids(con, "prjY")

    scanner.store_project(con, _result(
        "prjX", [_scan("a_stack"), _scan("c_stack")]))
    assert _ids(con, "prjY") == before


def test_scan_sorting_before_existing_ones_does_not_collide(tmp_path):
    """No sentinel row: the project owns the table's highest ids. A new scan
    that sorts first used to take MAX(id)+1 of the already-emptied project
    (an id a later row of the same batch then claimed explicitly ->
    IntegrityError), and could re-use the id of a scan that had vanished."""
    con = scanner.open_db(str(tmp_path / "bare.db"))
    scanner.store_project(con, _result("prjX", [
        _scan("b_stack", ts="2026-12-01 11:00:00"),
        _scan("c_stack", ts="2026-12-01 12:00:00")]))
    before = _ids(con, "prjX")

    scanner.store_project(con, _result("prjX", [
        _scan("a_stack", ts="2026-12-01 09:00:00"),     # new, sorts first
        _scan("b_stack", ts="2026-12-01 11:00:00"),
        _scan("c_stack", ts="2026-12-01 12:00:00")]))
    after = _ids(con, "prjX")
    assert after["b_stack"] == before["b_stack"]
    assert after["c_stack"] == before["c_stack"]
    assert after["a_stack"] > max(before.values())


def test_vanished_scan_id_is_not_handed_to_a_new_scan(tmp_path):
    con = scanner.open_db(str(tmp_path / "bare2.db"))
    scanner.store_project(con, _result("prjX", [
        _scan("a_stack"), _scan("b_stack", ts="2026-12-01 11:00:00")]))
    gone = _ids(con, "prjX")["b_stack"]

    scanner.store_project(con, _result("prjX", [
        _scan("a_stack"), _scan("d_stack", ts="2026-12-01 13:00:00")]))
    after = _ids(con, "prjX")
    assert gone not in after.values()