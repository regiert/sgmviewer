"""GEN12_PLAN phase G0b: scan groups - which .nxs files belong together.

Covers the pure run construction (split rules, whitespace normalisation,
unreadable singletons, gap statistics), the project pass (storage, type
backfill, idempotent recompute, cancel-stores-nothing) and the web surface
(group job lifecycle, group/member endpoints, gen3 projects carry none).
"""

import json
import os
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, grouping, nxsread, scanner, web
from test_nxsread import make_nxs


# --------------------------------------------------------------------------- #
# build_runs: pure logic
# --------------------------------------------------------------------------- #

def _f(i, cmd, sample="sample", sample_name="", ts=None, unreadable=False):
    return {"id": i, "name": f"f{i}.nxs", "ts": ts or "",
            "command": cmd, "sample": sample, "sample_name": sample_name,
            "unreadable": unreadable}


def test_runs_split_on_command_change():
    runs = grouping.build_runs([
        _f(1, "cscan en 700 720 5"), _f(2, "cscan en 700 720 5"),
        _f(3, "cmesh xp 0 1 2 yp 0 1 2"), _f(4, "cscan en 700 720 5"),
    ])
    assert [r["n_files"] for r in runs] == [2, 1, 1]
    assert runs[0]["lims_type"] == "XAS" and runs[0]["kind"] == "stack"
    assert runs[1]["lims_type"] == "uXRF" and runs[1]["kind"] == "map"


def test_runs_split_on_sample_change():
    runs = grouping.build_runs([
        _f(1, "cscan en 700 720 5", sample="A"),
        _f(2, "cscan en 700 720 5", sample="B"),
        _f(3, "cscan en 700 720 5", sample="B"),
    ])
    assert [r["n_files"] for r in runs] == [1, 2]
    assert runs[1]["sample"] == "B"


def test_sample_name_splits_runs_g4a():
    # G4a: one command block can hold several samples whose descriptions
    # are all the placeholder 'sample' - only the names tell them apart,
    # so the sample label is a split criterion.
    runs = grouping.build_runs([
        _f(1, "cscan en 270 320 60", sample="sample", sample_name="TriMGS1S"),
        _f(2, "cscan en 270 320 60", sample="sample", sample_name="TriMGS1S"),
        _f(3, "cscan en 270 320 60", sample="sample", sample_name="TriSO4"),
    ])
    assert [r["n_files"] for r in runs] == [2, 1]
    assert runs[0]["sample_name"] == "TriMGS1S" and runs[1]["sample_name"] == "TriSO4"


def test_sample_name_part_suffix_is_one_group():
    # the cmesh-en gap scans are one measurement split into parts:
    # 'part NofM' is a series suffix, not a different sample.
    cmd = "cmesh en 250 799 150 und 23.5 25.5 20"
    runs = grouping.build_runs([
        _f(1, cmd, sample="sample", sample_name="PD 1209 part 1of7"),
        _f(2, cmd, sample="sample", sample_name="PD 1209 part 7of7"),
    ])
    assert len(runs) == 1 and runs[0]["n_files"] == 2
    assert runs[0]["kind"] == "stack"                 # cmesh en is a stack


def test_no_sample_name_falls_back_to_description():
    # files with no real name keep the old (command, description) key
    runs = grouping.build_runs([
        _f(1, "cscan en 700 720 5", sample="A", sample_name=""),
        _f(2, "cscan en 700 720 5", sample="A", sample_name=""),
        _f(3, "cscan en 700 720 5", sample="B", sample_name=""),
    ])
    assert [r["n_files"] for r in runs] == [2, 1]


def test_sample_name_case_and_whitespace_do_not_split():
    runs = grouping.build_runs([
        _f(1, "cscan en 700 720 5", sample_name="Tri  MGS1S"),
        _f(2, "cscan en 700 720 5", sample_name="tri mgs1s"),
    ])
    assert len(runs) == 1 and runs[0]["n_files"] == 2


def test_cmesh_en_run_is_a_stack():
    runs = grouping.build_runs([
        _f(1, "cmesh en 250 799 150 und 23.5 25.5 20",
           sample_name="Undulator Gap Scans"),
    ])
    assert runs[0]["kind"] == "stack" and runs[0]["lims_type"] == "EEMs"


def test_runs_whitespace_normalised_but_display_kept():
    runs = grouping.build_runs([
        _f(1, "cscan  en 700 720 5"),
        _f(2, "cscan en 700 720  5"),
    ])
    assert len(runs) == 1 and runs[0]["n_files"] == 2
    assert runs[0]["command"] == "cscan  en 700 720 5"   # first raw string


def test_unreadable_files_are_singletons():
    runs = grouping.build_runs([
        _f(1, "cscan en 700 720 5"),
        _f(2, "", unreadable=True), _f(3, "", unreadable=True),
        _f(4, "cscan en 700 720 5"),
    ])
    assert [r["n_files"] for r in runs] == [1, 1, 1, 1]
    assert runs[1]["lims_type"] == "OTH" and runs[1]["kind"] == "other"
    assert runs[0]["command"] == runs[3]["command"]


def test_gap_statistics():
    runs = grouping.build_runs([
        _f(1, "cscan en 700 720 5", ts="2022-02-03 12:00:00"),
        _f(2, "cscan en 700 720 5", ts="2022-02-03 12:01:00"),
        _f(3, "cscan en 700 720 5", ts="2022-02-03 12:05:00"),
    ])
    r = runs[0]
    assert r["med_gap_s"] == 150.0 and r["max_gap_s"] == 240.0
    assert r["first_ts"] == "2022-02-03 12:00:00"
    assert r["last_ts"] == "2022-02-03 12:05:00"


def test_gap_statistics_single_file_and_missing_ts():
    runs = grouping.build_runs([_f(1, "cscan en 700 720 5", ts="")])
    assert runs[0]["med_gap_s"] is None and runs[0]["max_gap_s"] is None


# --------------------------------------------------------------------------- #
# the project pass (DB)
# --------------------------------------------------------------------------- #

def _make_proj(tmp_path):
    """One gen12 project: two same-command cscans (+2 min apart), one
    different-range cscan, one corrupt file."""
    root = tmp_path / "data"
    raw = root / "prjG00001" / "raw"
    os.makedirs(raw)
    make_nxs(str(raw / "2022-02-03t12-01-51-0600.nxs"), gen=2)
    make_nxs(str(raw / "2022-02-03t12-03-51-0600.nxs"), gen=2)
    make_nxs(str(raw / "2022-02-03t13-00-00-0600.nxs"), gen=2,
             en_lo=840.0, en_hi=890.0)
    (raw / "2022-02-03t14-00-00-0600.nxs").write_bytes(b"broken" * 50)
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    nxsread.clear_cache()
    return root, db, str(root / "prjG00001")


@pytest.fixture
def proj_dir(tmp_path):
    return _make_proj(tmp_path)


def _groups(db, project="prjG00001"):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(
            "SELECT * FROM scan_groups WHERE project=? "
            "ORDER BY first_ts, id", (project,))]
    finally:
        con.close()


def test_compute_groups_stores_runs_and_backfills(proj_dir):
    root, db, base = proj_dir
    summary = grouping.compute_groups(db, "prjG00001", base)
    assert summary["n_files"] == 4 and summary["n_groups"] == 3
    assert summary["n_unreadable"] == 1
    gs = _groups(db)
    # order: 12:01 cscan x2, 13:00 cscan (840-890), 14:00 unreadable
    assert gs[0]["n_files"] == 2 and gs[0]["lims_type"] == "XAS"
    assert gs[0]["med_gap_s"] == 120.0          # 12:01:51 -> 12:03:51
    assert gs[1]["n_files"] == 1 and gs[1]["lims_type"] == "XAS"
    assert gs[1]["kind"] == "stack"
    assert gs[2]["n_files"] == 1 and gs[2]["command"] == ""
    assert gs[2]["lims_type"] == "OTH"
    # the pass backfilled the catalogue types too
    con = sqlite3.connect(db)
    try:
        types = dict(con.execute("SELECT name, type FROM scans").fetchall())
    finally:
        con.close()
    assert types["2022-02-03t12-01-51-0600.nxs"] == "XAS"
    assert types["2022-02-03t14-00-00-0600.nxs"] == "unknown"  # corrupt: honest


def test_compute_groups_carries_sample_name(proj_dir):
    root, db, base = proj_dir
    grouping.compute_groups(db, "prjG00001", base)
    gs = grouping.project_groups(db, "prjG00001")
    assert gs
    for g in gs:
        assert "sample_name" in g          # column served to the web layer
    # gen2 fixture has no sample/name -> the label falls back to description
    labelled = [g for g in gs if g["command"]]
    assert labelled and all(g["sample_name"] == "calibrant" for g in labelled)
    # and it is stored, not just computed on the fly
    con = sqlite3.connect(db)
    try:
        rows = con.execute(
            "SELECT sample_name FROM scan_groups WHERE command != ''").fetchall()
    finally:
        con.close()
    assert rows and all(r[0] == "calibrant" for r in rows)


def test_project_groups_carries_first_id(proj_dir):
    # the Groups tab opens a group's first file in the dataset viewer:
    # each row carries the chronologically first member's scan id, so the
    # page can navigate without fetching the member list first
    root, db, base = proj_dir
    grouping.compute_groups(db, "prjG00001", base)
    gs = grouping.project_groups(db, "prjG00001")
    assert gs
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        for g in gs:
            assert "members" not in g               # lists stay excluded
            assert g["first_id"] is not None
            mem = json.loads(con.execute(
                "SELECT members FROM scan_groups WHERE id=?",
                (g["id"],)).fetchone()["members"])
            assert g["first_id"] == mem[0]["id"]
            s = con.execute("SELECT name FROM scans WHERE id=?",
                            (g["first_id"],)).fetchone()
            assert s["name"] == mem[0]["name"]      # resolves to a real scan
    finally:
        con.close()


def test_project_groups_aggregates_energy_and_size(proj_dir):
    # the project page shows groups and gen3 scans under one column set,
    # so each group row carries the energy range it spans and the members'
    # total size - aggregated server-side from the members' scan rows
    root, db, base = proj_dir
    grouping.compute_groups(db, "prjG00001", base)
    gs = {g["id"]: g for g in grouping.project_groups(db, "prjG00001")}
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        raw = {r["id"]: json.loads(r["members"] or "[]")
               for r in con.execute(
                   "SELECT id, members FROM scan_groups WHERE project=?",
                   ("prjG00001",))}
        scans = {r["id"]: r for r in con.execute("SELECT * FROM scans")}
    finally:
        con.close()
    # the 2-file cscan group spans 520-570 eV; its size is the members' sum
    two = [g for g in gs.values() if g["n_files"] == 2]
    assert len(two) == 1
    g = two[0]
    mem_ids = [m["id"] for m in raw[g["id"]]]
    assert g["ev_min"] == pytest.approx(520.0)
    assert g["ev_max"] == pytest.approx(570.0)
    assert g["bytes"] == sum(scans[i]["bytes"] for i in mem_ids)
    assert g["bytes"] is not None              # the sum is real, not null
    # the 840-890 single-file group carries its own range
    one = [g for g in gs.values()
           if g["n_files"] == 1 and g["ev_min"] is not None]
    assert one and one[0]["ev_min"] == pytest.approx(840.0)
    assert one[0]["ev_max"] == pytest.approx(890.0)
    # the unreadable file was never inspected: no energy range (honest
    # nulls), but the file has a size on disk, so the total is that size
    bad = [g for g in gs.values() if g["command"] == ""]
    assert len(bad) == 1
    assert bad[0]["ev_min"] is None and bad[0]["ev_max"] is None
    bad_ids = [m["id"] for m in raw[bad[0]["id"]]]
    assert bad[0]["bytes"] == scans[bad_ids[0]]["bytes"]


def test_backfill_failure_never_duplicates_membership(proj_dir, monkeypatch):
    # regression: apply_facts used to sit inside the membership try - a
    # backfill exception double-appended the row (readable + "unreadable"),
    # putting one scan into two groups. Backfill is best-effort now.
    root, db, base = proj_dir

    def _boom(con, row, ent):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(grouping, "apply_facts", _boom)
    summary = grouping.compute_groups(db, "prjG00001", base)
    assert summary["n_files"] == 4 and summary["n_groups"] == 3
    assert summary["n_unreadable"] == 1          # only the corrupt file
    seen = {}
    for g in _groups(db):
        for m in json.loads(g["members"] or "[]"):
            seen[m["id"]] = seen.get(m["id"], 0) + 1
    assert len(seen) == 4 and all(v == 1 for v in seen.values())
    # structure identical to the healthy pass: 12:01 x2, 13:00 x1, corrupt
    gs = _groups(db)
    assert [g["n_files"] for g in gs] == [2, 1, 1]
    assert gs[2]["command"] == "" and gs[2]["lims_type"] == "OTH"


def test_schema_migration_adds_sample_name(tmp_path):
    # a database created before sample_name existed must migrate idempotently
    db = str(tmp_path / "old.db")
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE scan_groups (
        id INTEGER PRIMARY KEY, project TEXT, command TEXT, sample TEXT,
        kind TEXT, lims_type TEXT, n_files INTEGER, first_ts TEXT,
        last_ts TEXT, med_gap_s REAL, max_gap_s REAL, members TEXT,
        computed_at TEXT)""")
    con.commit()
    con.close()
    assert grouping.project_groups(db, "prJ") == []      # connects + migrates
    con = sqlite3.connect(db)
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(scan_groups)")}
    finally:
        con.close()
    assert "sample_name" in cols
    grouping.project_groups(db, "prJ")                   # second pass: no-op


def test_compute_groups_idempotent(proj_dir):
    root, db, base = proj_dir
    s1 = grouping.compute_groups(db, "prjG00001", base)
    s2 = grouping.compute_groups(db, "prjG00001", base)
    assert s1["n_groups"] == s2["n_groups"] == 3
    assert len(_groups(db)) == 3                # replaced, not appended


def _ids(db):
    return {g["members"] and json.loads(g["members"])[0]["name"]: g["id"]
            for g in _groups(db)}


def _rescan(root, db):
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    nxsread.clear_cache()


def test_group_ids_survive_a_regroup(proj_dir):
    # a group id is its address (/dataset/-<id>, shared links, cache keys):
    # recomputing must hand every group the id it already had
    root, db, base = proj_dir
    grouping.compute_groups(db, "prjG00001", base)
    first = _ids(db)
    assert len(first) == 3
    grouping.compute_groups(db, "prjG00001", base)
    assert _ids(db) == first


def test_group_keeps_its_id_when_files_are_appended(proj_dir):
    root, db, base = proj_dir
    grouping.compute_groups(db, "prjG00001", base)
    before = _ids(db)
    make_nxs(str(root / "prjG00001" / "raw" / "2022-02-03t12-05-51-0600.nxs"),
             gen=2)
    _rescan(root, db)
    grouping.compute_groups(db, "prjG00001", base)
    after = _ids(db)
    name = "2022-02-03t12-01-51-0600.nxs"
    assert after[name] == before[name]
    grown = [g for g in _groups(db) if g["id"] == before[name]][0]
    assert grown["n_files"] == 3                  # same id, longer group


def test_group_id_is_never_reused_for_another_group(proj_dir):
    # an earlier file changes which file starts the run: that is a different
    # group. It must get a fresh id; the old id stays dead (a stale link
    # 404s, it never opens some other dataset)
    root, db, base = proj_dir
    grouping.compute_groups(db, "prjG00001", base)
    before = _ids(db)
    old = before["2022-02-03t12-01-51-0600.nxs"]
    make_nxs(str(root / "prjG00001" / "raw" / "2022-02-03t11-59-51-0600.nxs"),
             gen=2)
    _rescan(root, db)
    grouping.compute_groups(db, "prjG00001", base)
    after = _ids(db)
    new = after["2022-02-03t11-59-51-0600.nxs"]
    assert new not in before.values() and new > max(before.values())
    assert old not in after.values()
    assert grouping.group_members(db, old) is None


def test_ids_of_groups_stored_before_the_registry_are_kept(proj_dir):
    # databases that predate the registry hold groups already shared under
    # their (small, sequential) ids; seeding must preserve exactly those
    root, db, base = proj_dir
    grouping.compute_groups(db, "prjG00001", base)
    name = "2022-02-03t12-01-51-0600.nxs"
    con = sqlite3.connect(db)
    try:
        con.execute("UPDATE scan_groups SET id=500 WHERE members LIKE ?",
                    (f'%{name}%',))
        con.execute("DROP TABLE scan_group_ids")
        con.commit()
    finally:
        con.close()
    grouping.ensure_schema(db)                     # recreate + seed
    assert _ids(db)[name] == 500
    grouping.compute_groups(db, "prjG00001", base)
    assert _ids(db)[name] == 500
    # ids allocated afterwards continue above the legacy ones
    assert all(v != 500 for k, v in _ids(db).items() if k != name)


def test_legacy_seed_persists_through_a_read_only_connection(proj_dir):
    # production hit this: the first thing to touch grouping after the
    # upgrade was a plain read (the groups list). The seed has to be
    # committed by the migration itself, not by a later writer - or the
    # legacy ids are simply never registered and the next regroup renumbers
    root, db, base = proj_dir
    grouping.compute_groups(db, "prjG00001", base)
    name = "2022-02-03t12-01-51-0600.nxs"
    con = sqlite3.connect(db)
    try:
        con.execute("UPDATE scan_groups SET id=500 WHERE members LIKE ?",
                    (f'%{name}%',))
        con.execute("DROP TABLE scan_group_ids")
        con.commit()
    finally:
        con.close()
    grouping.project_groups(db, "prjG00001")       # a pure read
    con = sqlite3.connect(db)
    try:
        reg = con.execute("SELECT id FROM scan_group_ids WHERE first_name=?",
                          (name,)).fetchall()
    finally:
        con.close()
    assert reg == [(500,)]
    grouping.compute_groups(db, "prjG00001", base)
    assert _ids(db)[name] == 500


def test_compute_groups_cancel_stores_nothing(proj_dir):
    import threading
    root, db, base = proj_dir
    cancel = threading.Event()
    cancel.set()
    summary = grouping.compute_groups(db, "prjG00001", base, cancel=cancel)
    assert summary.get("cancelled") is True
    assert _groups(db) == []                    # partial membership would lie


def test_group_members_join_catalogue(proj_dir):
    root, db, base = proj_dir
    grouping.compute_groups(db, "prjG00001", base)
    con = sqlite3.connect(db)
    try:
        gid = con.execute("SELECT id FROM scan_groups "
                          "WHERE n_files=2").fetchone()[0]
    finally:
        con.close()
    g = grouping.group_members(db, gid)
    assert g is not None and len(g["members"]) == 2
    assert all(m["name"].endswith(".nxs") for m in g["members"])
    assert g["members"][0]["type"] == "XAS"     # joined from scans
    # the Scans-tab columns ride along: the signals facts the grouping
    # pass backfilled, plus the measured energy range (G7: the group
    # box renders the project's dataset columns from this one payload)
    m0 = g["members"][0]
    assert m0["sample_name"] == "calibrant"
    assert m0["sample"] == "calibrant"
    assert m0["command"] == "cscan  en 520 570  60"
    assert m0["nxs_kind"] == "stack" and m0["lims_type"] == "XAS"
    assert m0["ev_min"] == pytest.approx(520.0)
    assert m0["ev_max"] == pytest.approx(570.0)
    # the unreadable file's group: never inspected, so the promoted
    # facts are honest nulls (the Scans tab shows "–", never a guess)
    con = sqlite3.connect(db)
    try:
        bad_gid = con.execute("SELECT id FROM scan_groups "
                              "WHERE command=''").fetchone()[0]
    finally:
        con.close()
    bad = grouping.group_members(db, bad_gid)["members"][0]
    assert bad["name"].endswith("14-00-00-0600.nxs")
    assert bad["command"] is None and bad["sample_name"] is None
    assert bad["nxs_kind"] is None and bad["lims_type"] is None
    assert bad["ev_min"] is None and bad["ev_max"] is None
    # a member whose scan row is gone between grouping and here reads
    # as nulls too - the members list still names the file
    con = sqlite3.connect(db)
    try:
        con.execute("DELETE FROM scans WHERE id=?", (m0["id"],))
        con.commit()
    finally:
        con.close()
    dead = grouping.group_members(db, gid)["members"][0]
    assert dead["name"] == m0["name"] and dead["ts"] == m0["ts"]
    assert dead["bytes"] is None and dead["command"] is None
    assert grouping.group_members(db, 999999) is None


# --------------------------------------------------------------------------- #
# web surface
# --------------------------------------------------------------------------- #

@pytest.fixture
def gen12_web(tmp_path):
    root, db, base = _make_proj(tmp_path)
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    client = TestClient(web.app, raise_server_exceptions=False)
    yield client, db
    web.STATE.clear()
    web.STATE.update(saved)
    nxsread.clear_cache()


def _wait_job(client, project="prjG00001", timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = client.get(f"/api/project/{project}/groups").json()
        if not d["job"]["running"]:
            return d
        time.sleep(0.05)
    raise AssertionError("grouping job did not finish in time")


def test_groups_endpoint_lifecycle(gen12_web):
    client, db = gen12_web
    d = client.get("/api/project/prjG00001/groups").json()
    assert d["groups"] == [] and d["n_files"] == 4
    assert d["job"]["running"] is False

    r = client.post("/api/project/prjG00001/groups/run")
    assert r.status_code == 200 and r.json()["started"] is True
    d = _wait_job(client)
    job = d["job"]
    assert job["error"] is None and job["cancelled"] is False
    assert job["n_groups"] == 3 and job["n_unreadable"] == 1
    assert len(d["groups"]) == 3
    # newest first: the 14:00 unreadable file leads; the x2 group is 12:01
    big = next(g for g in d["groups"] if g["n_files"] == 2)
    assert big["lims_type"] == "XAS"
    # the one-column project table: a group's size rides the same field a
    # scan's does (formatted server-side like every other byte count), and
    # the members' energy range spans the group
    assert big["bytes_h"] and big["ev_min"] == pytest.approx(520.0)

    # members endpoint
    gid = big["id"]
    r = client.get(f"/api/group/{gid}")
    assert r.status_code == 200
    assert len(r.json()["members"]) == 2
    assert client.get("/api/group/999999").status_code == 404

    # the Scans list now shows real types (backfill ran in the job)
    proj = client.get("/api/project/prjG00001").json()
    types = {s["name"]: s["type"] for s in proj["scans"]}
    assert types["2022-02-03t12-01-51-0600.nxs"] == "XAS"

    # ...and the gen1/2 dataset list leads with sample/type/command:
    # the grouping pass' facts are promoted from signals
    by_name = {s["name"]: s for s in proj["scans"]}
    ok = by_name["2022-02-03t12-01-51-0600.nxs"]
    assert ok["command"] == "cscan  en 520 570  60"
    assert ok["sample"] == "calibrant"
    assert ok["sample_name"] == "calibrant"   # gen2: name -> description
    assert ok["nxs_kind"] == "stack" and ok["lims_type"] == "XAS"
    # the unreadable file was never inspected: honest nulls, no crash
    bad = by_name["2022-02-03t14-00-00-0600.nxs"]
    assert bad["command"] is None and bad["sample_name"] is None
    assert bad["nxs_kind"] is None and bad["lims_type"] is None


def test_groups_unknown_project_404(gen12_web):
    client, _ = gen12_web
    assert client.get("/api/project/prjNOPE/groups").status_code == 404
    assert client.post("/api/project/prjNOPE/groups/run").status_code == 404


def test_gen3_project_has_no_groups(tmp_path):
    root = tmp_path / "data"
    d = root / "prjTEST00002" / "raw" / "2026-01-01" / "120000_x_stack"
    for i in range(2):
        os.makedirs(d / f"{700 + i:03d}_00eV", exist_ok=True)
    db = str(tmp_path / "cat.db")
    assert scanner.main(["--data-root", str(root), "--db", db,
                         "--layout", "user", "--workers", "1"]) == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    client = TestClient(web.app, raise_server_exceptions=False)
    try:
        r = client.get("/api/project/prjTEST00002/groups")
        assert r.status_code == 200
        j = r.json()
        assert j["groups"] == [] and j["n_files"] == 0
        assert j["generation"] == 3
    finally:
        web.STATE.clear()
        web.STATE.update(saved)