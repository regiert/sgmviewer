"""The dataset info's acquisition date - what the top bar's date chip and
the Info tab's "acquired" row ride: path-derived when the layout carries a
date (raw/<day>/<name>), the catalogue's scan timestamp when the scan sits
loose under the data root (user mode, no <day> level). A date-less path
must not mean a date-less page."""
import json
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, scanner, web

ROW_BYTES = 4 * 256          # one pixel row: float32 x 256 px (SDD)


def _flat_map(root, *parts):
    """A loose gen3 flat-map dir: sdd bins + mcc, no h5 - the shape a
    user-mode download has (the path itself carries whatever the caller
    names it)."""
    p = root.joinpath(*parts)
    p.mkdir(parents=True)
    np.zeros(256, dtype=np.uint32).tofile(str(p / "sdd1_0.bin"))
    (p / "mcc_flyer_0.csv").write_text("i0\n1\n")
    return p


@pytest.fixture
def webenv(tmp_path):
    """Three loose scans under one user-mode data root:

    - 20: no date in the path, a catalogue ts -> the ts date is the date
    - 21: a <day> level in the path AND a different ts -> the path wins
    - 22: no date in the path and no ts -> honestly no date
    """
    root = tmp_path / "data"
    root.mkdir()
    _flat_map(root, "002820_loose_stack")
    _flat_map(root, "2026-01-05", "120000_daydir_stack")
    _flat_map(root, "000000_no_ts_stack")
    db = str(tmp_path / "cat.db")
    con = scanner.open_db(db)
    con.close()
    con = sqlite3.connect(db)
    con.execute("INSERT INTO projects (name, path) VALUES ('SGM_Data', ?)",
                (str(root),))
    con.executemany(
        "INSERT INTO scans (id, project, name, kind, ts, signals) "
        "VALUES (?,?,?,?,?,?)", [
            (20, "SGM_Data", "002820_loose_stack", "stack",
             "2026-03-15 00:28:28",
             json.dumps({"relpath": "002820_loose_stack"})),
            (21, "SGM_Data", "120000_daydir_stack", "stack",
             "2026-09-09 10:00:00",
             json.dumps({"relpath": "2026-01-05/120000_daydir_stack"})),
            (22, "SGM_Data", "000000_no_ts_stack", "map", None,
             json.dumps({"relpath": "000000_no_ts_stack"})),
        ])
    con.commit()
    con.close()
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    try:
        yield TestClient(web.app)
    finally:
        web.STATE.clear()
        web.STATE.update(saved)


def test_loose_scan_date_falls_back_to_catalogue_ts(webenv):
    d = webenv.get("/api/dataset/20/info").json()
    assert d["acquired"] == "2026-03-15"


def test_path_date_wins_over_catalogue_ts(webenv):
    # the day-dir derivation is the scan's own record; a ts landing on
    # another day (a copy, a rescan) must not override it
    d = webenv.get("/api/dataset/21/info").json()
    assert d["acquired"] == "2026-01-05"


def test_no_date_anywhere_stays_null(webenv):
    d = webenv.get("/api/dataset/22/info").json()
    assert d["acquired"] is None