"""Phase F automatic-calibration store (sgmviewer.energy_calib).

Unit-level round-trips over a temporary database: the determination is
stored per scan/detector with its decision basis, replaced atomically on
re-determination, and the applied map carries only the applied rows. Scan
data is never involved - this module only touches the app database.
"""
import pytest

from sgmviewer import energy_calib as ec


def _dec(gain=10.2, offset=-30.0, applied=True, **kw):
    d = {"gain": gain, "offset": offset, "applied": applied,
         "reason": "test", "state": "ok",
         "stored_gain": 10.0, "stored_offset": -31.0,
         "n_agree": 4, "n_lines": 5, "tol_ev": 15.0,
         "outliers": [{"line": "N_Ka", "resid": 45.3}]}
    d.update(kw)
    return d


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "cat.db")


def test_round_trip(db):
    dec = {"sdd1": _dec(gain=10.1, offset=-30.5),
           "sdd2": _dec(gain=10.4, offset=-28.0, applied=False,
                        reason="fit not trustworthy", state="suspect")}
    out = ec.replace_decisions(db, 7, dec, ev=706.6,
                               report={"detectors": [{"det": "sdd1"}]})
    assert out["scan_id"] == 7 and out["n"] == 2
    assert out["applied"] == ["sdd1"] and out["ev"] == 706.6
    got = ec.get_decisions(db, 7)
    assert set(got) == {"sdd1", "sdd2"}
    assert got["sdd1"]["gain"] == 10.1 and got["sdd1"]["applied"] is True
    assert got["sdd1"]["stored_gain"] == 10.0
    assert got["sdd2"]["applied"] is False
    assert got["sdd2"]["reason"] == "fit not trustworthy"
    assert got["sdd2"]["created_at"]
    # the agreement fields round-trip too (the tab shows them)
    assert got["sdd1"]["n_agree"] == 4 and got["sdd1"]["n_lines"] == 5
    assert got["sdd1"]["tol_ev"] == 15.0
    assert got["sdd1"]["outliers"] == [{"line": "N_Ka", "resid": 45.3}]
    # the applied map carries only the applied rows
    assert ec.applied_map(db, 7) == {"sdd1": {"gain": 10.1, "offset": -30.5}}
    # the report round-trips as JSON
    rep = ec.get_report(db, 7)
    assert rep["ev"] == 706.6 and rep["report"] == {"detectors": [{"det": "sdd1"}]}
    assert rep["created_at"]


def test_replace_removes_stale_rows(db):
    ec.replace_decisions(db, 3, {"sdd1": _dec(), "sdd2": _dec()})
    ec.replace_decisions(db, 3, {"sdd1": _dec(gain=11.0)})
    got = ec.get_decisions(db, 3)
    assert set(got) == {"sdd1"}          # sdd2's old row is gone
    assert got["sdd1"]["gain"] == 11.0
    # a scan without a determination reads as empty, not an error
    assert ec.get_decisions(db, 4) == {}
    assert ec.applied_map(db, 4) == {}
    assert ec.has_report(db, 4) is False
    assert ec.get_report(db, 4) is None


def test_validation(db):
    with pytest.raises(ValueError):
        ec.replace_decisions(db, 1, {})                       # nothing to store
    with pytest.raises(ValueError):
        ec.replace_decisions(db, 1, {"xrf1": _dec()})         # not an sdd label
    with pytest.raises(ValueError):
        ec.replace_decisions(db, 1, {"sdd1": _dec(gain=-1.0)})
    with pytest.raises(ValueError):
        ec.replace_decisions(db, 1, {"sdd1": _dec(gain=float("nan"))})
    with pytest.raises(ValueError):
        ec.replace_decisions(db, 1, {"sdd1": _dec(offset=float("inf"))})
    # nothing was stored by the failed calls
    assert ec.get_decisions(db, 1) == {}


def test_clear(db):
    ec.replace_decisions(db, 5, {"sdd1": _dec()}, report={"a": 1})
    assert ec.has_report(db, 5)
    ec.clear(db, 5)
    assert ec.get_decisions(db, 5) == {}
    assert ec.has_report(db, 5) is False


def test_old_schema_migrates(db):
    # a database created before the agreement columns existed must pick them
    # up (the live app DB was created that way): writing a decision and
    # reading it back must work without a manual migration step
    import sqlite3
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE energy_calibration (
            scan_id       INTEGER NOT NULL,
            det           TEXT    NOT NULL,
            gain          REAL    NOT NULL,
            offset        REAL    NOT NULL,
            stored_gain   REAL,
            stored_offset REAL,
            applied       INTEGER NOT NULL,
            reason        TEXT,
            state         TEXT,
            created_at    TEXT,
            PRIMARY KEY (scan_id, det)
        );
        INSERT INTO energy_calibration
            (scan_id, det, gain, offset, applied, reason, state, created_at)
            VALUES (9, 'sdd1', 10.0, -30.0, 1, 'old', 'ok', '2026-01-01');
    """)
    con.commit()
    con.close()
    got = ec.get_decisions(db, 9)          # triggers the migration
    assert got["sdd1"]["gain"] == 10.0
    assert got["sdd1"]["n_agree"] is None  # old row has no agreement info
    assert got["sdd1"]["outliers"] == []
    ec.replace_decisions(db, 9, {"sdd1": _dec(gain=10.5)})
    got = ec.get_decisions(db, 9)
    assert got["sdd1"]["gain"] == 10.5 and got["sdd1"]["n_agree"] == 4


def test_report_algo_backfill_migrates_and_commits(db):
    # a database created before the report algo stamp existed must pick the
    # column up AND backfill it from the stored evidence - and the backfill
    # must survive close/reopen. The stamp is the staleness marker; a
    # rolled-back backfill would leave every stamp NULL and make the project
    # job (and /calibration/auto) re-determine every scan. The ALTER that
    # adds the column auto-commits, but the backfill is DML and needs an
    # explicit commit (a close() without one rolls it back).
    import sqlite3
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE energy_calibration_report (
            scan_id    INTEGER PRIMARY KEY,
            ev         REAL,
            report     TEXT NOT NULL,
            created_at TEXT
        );
        INSERT INTO energy_calibration_report (scan_id, ev, report, created_at)
            VALUES (1, 700.0, '{}', '2026-01-01');
    """)
    # the stored evidence is tagged with the current algorithm version
    con.executescript(ec.SCHEMA)   # creates calibration_evidence (report skipped)
    con.execute(
        "INSERT INTO calibration_evidence (scan_id, det, gain, offset,"
        " trusted, algo) VALUES (1, 'sdd1', 9.0, 1.0, 1, 'g2b-1')")
    con.commit()
    con.close()
    # reading triggers the migration: add the column + backfill from evidence
    assert ec.report_algo(db, 1) == "g2b-1"
    # ... and the backfill persisted across the connection close
    con = sqlite3.connect(db)
    try:
        row = con.execute(
            "SELECT algo FROM energy_calibration_report WHERE scan_id = 1"
        ).fetchone()
    finally:
        con.close()
    assert row[0] == "g2b-1"