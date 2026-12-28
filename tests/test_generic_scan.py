"""Structure-free ("generic") discovery and scanning.

Laptop / Globus downloads and ad-hoc folders do not carry the beamline's
rigid ``projects/<prj>/raw/...`` shape. The generic walker must find scan
dirs and loose ``.nxs`` files anywhere under the data root, group them by
their nearest naming ancestor, and never mistake a date dir, a
energy-suffixed scan dir, or a processing-report dir for the wrong thing.
"""

import json
import os
import sqlite3

from sgmviewer import scanner


# ---------------- helpers ----------------

def _mk(p, content: str = "x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return p


def _tree(tmp_path):
    """A tree shaped like a real loose-download folder (~/SGM_Data)."""
    root = tmp_path / "SGM_Data"
    # project -> date dir -> scan dirs (gen3-style downloads)
    _mk(root / "projA" / "2026-11-28" / "094604_Test1_map"
        / "Test1_map_2026-11-28_094604_560.00eV.h5")
    _mk(root / "projA" / "2026-11-28" / "094604_Test1_map" / "sdd1_0.bin")
    _mk(root / "projA" / "2026-11-28" / "102037_Stack_map"
        / "2026-11-28_102037_stack_data.h5")
    _mk(root / "projA" / "2026-11-28" / "102037_Stack_map"
        / "X_700_00eV" / "sdd1_0.bin")
    _mk(root / "projA" / "2026-11-28" / "102037_Stack_map"
        / "X_720_00eV" / "sdd1_0.bin")
    # scan dir whose name ends in an energy: must not make the date dir
    # (or any ancestor) look like an eV-dir container
    _mk(root / "projA" / "2026-11-28" / "143032_PM_GC_map_720eV"
        / "PM_GC_map_720eV_2026-11-28_143032_719.99eV.h5")
    # scan dir without a time prefix whose name ends in an energy (it
    # carries its own h5, so it is a scan, not an eV bin)
    _mk(root / "projA" / "2026-11-28" / "NIST_map_1320eV"
        / "NIST_map_1320eV_2026-11-28_100000_1319.99eV.h5")
    # loose scan dir at the top level: no date ancestor, ts from the h5 name
    _mk(root / "002820_PP3-P_5_43a_stack" / "2026-03-15_002828_stack_data.h5")
    _mk(root / "002820_PP3-P_5_43a_stack" / "PP3-P_5_43a_830_00eV" / "sdd1_0.bin")
    _mk(root / "002820_PP3-P_5_43a_stack" / "PP3-P_5_43a_832_00eV" / "sdd1_0.bin")
    # loose gen2 .nxs with a same-stem companion directory
    _mk(root / "CaCO3" / "2023-10-19t19-46-23-0600.nxs")
    _mk(root / "CaCO3" / "2023-10-19t19-46-23-0600" / "sdd1_0.bin")
    # processing report dir: processed output, never raw scan data
    _mk(root / "analysis" / "EXP521-20230816-mHXpSZ12"
        / "biochar-10-report-9267" / "biochar-10.h5")
    # noise
    _mk(root / "readme.pdf")
    _mk(root / "notes" / "notes.txt")
    return root


# ---------------- discovery ----------------

def test_discover_generic_groups_by_nearest_ancestor(tmp_path):
    root = _tree(tmp_path)
    found = dict(scanner.discover_generic_projects(str(root)))
    assert set(found) == {"SGM_Data", "projA", "CaCO3"}
    rp = os.path.realpath
    assert found["projA"] == rp(str(root / "projA"))
    assert found["CaCO3"] == rp(str(root / "CaCO3"))
    # loose scans with no project folder collect under the data root itself
    assert found["SGM_Data"] == rp(str(root))


def test_discover_generic_skips_reports_hidden_and_symlinks(tmp_path):
    root = _tree(tmp_path)
    (root / ".hidden" / "094604_Secret_map").mkdir(parents=True)
    _mk(root / ".hidden" / "094604_Secret_map" / "s.h5")
    outside = tmp_path / "outside" / "prjOUT00001"
    _mk(outside / "2026-01-01" / "010203_X_stack" / "x.h5")
    os.symlink(str(outside), str(root / "linked"))
    found = dict(scanner.discover_generic_projects(str(root)))
    assert set(found) == {"SGM_Data", "projA", "CaCO3"}
    # the report tree yielded no scans: "analysis" is not a project
    names = {n for n, _ in scanner.discover_generic_projects(str(root))}
    assert "analysis" not in names
    assert "EXP521-20230816-mHXpSZ12" not in names


def test_discover_generic_empty_tree(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    _mk(root / "readme.txt")
    assert scanner.discover_generic_projects(str(root)) == []


def test_discover_generic_name_collision_gets_suffix(tmp_path):
    root = tmp_path / "data"
    _mk(root / "CaCO3" / "2026-01-01" / "010203_A_stack" / "a.h5")
    _mk(root / "deep" / "CaCO3" / "2026-01-01" / "010203_B_stack" / "b.h5")
    found = dict(scanner.discover_generic_projects(str(root)))
    # shallowest keeps the bare name; the deeper one is still catalogued
    rp = os.path.realpath
    assert found["CaCO3"] == rp(str(root / "CaCO3"))
    assert found["CaCO3_2"] == rp(str(root / "deep" / "CaCO3"))


# ---------------- generic project scanning ----------------

def test_scan_generic_project_kinds_and_ts(tmp_path):
    root = _tree(tmp_path)
    r = scanner.scan_generic_project(str(root / "projA"))
    by_name = {s["name"]: s for s in r["scans"]}
    assert set(by_name) == {"094604_Test1_map", "102037_Stack_map",
                            "143032_PM_GC_map_720eV", "NIST_map_1320eV"}
    # date ancestor + HHMMSS prefix -> exact timestamp
    flat = by_name["094604_Test1_map"]
    assert flat["ts"] == "2026-11-28 09:46:04"
    assert flat["kind"] == "map" and flat["n_ev"] == 0
    stack = by_name["102037_Stack_map"]
    assert stack["ts"] == "2026-11-28 10:20:37"
    assert stack["kind"] == "stack" and stack["n_ev"] == 2
    assert stack["ev_min"] == 700.0 and stack["ev_max"] == 720.0
    # energy-suffixed scan dirs are scans, not eV bins of their ancestors
    assert by_name["143032_PM_GC_map_720eV"]["kind"] == "map"
    assert by_name["NIST_map_1320eV"]["kind"] == "map"
    # the date dir itself was never catalogued as a scan
    assert "2026-11-28" not in by_name
    # the exact on-disk location is recorded for the server (no raw/ rule)
    assert json.loads(flat["signals"])["relpath"] == os.path.join(
        "2026-11-28", "094604_Test1_map")


def test_scan_generic_root_project_uses_h5_filename_ts(tmp_path):
    root = _tree(tmp_path)
    r = scanner.scan_generic_project(str(root),
                                     exclude=frozenset(
                                         os.path.realpath(str(p))
                                         for p in (root / "projA",
                                                   root / "CaCO3")))
    assert [s["name"] for s in r["scans"]] == ["002820_PP3-P_5_43a_stack"]
    s = r["scans"][0]
    # no date ancestor: the run stamp comes from the h5 file name
    assert s["ts"] == "2026-03-15 00:28:28"
    assert s["kind"] == "stack" and s["n_ev"] == 2
    assert s["ev_min"] == 830.0 and s["ev_max"] == 832.0


def test_scan_generic_exclude_blocks_subprojects(tmp_path):
    root = _tree(tmp_path)
    # without the exclusion the root project would swallow projA's scans
    r = scanner.scan_generic_project(str(root))
    assert len(r["scans"]) >= 5
    excl = frozenset({os.path.realpath(str(root / "projA")),
                      os.path.realpath(str(root / "CaCO3"))})
    r2 = scanner.scan_generic_project(str(root), exclude=excl)
    assert [s["name"] for s in r2["scans"]] == ["002820_PP3-P_5_43a_stack"]


def test_scan_generic_nxs_companion_and_generation(tmp_path):
    root = _tree(tmp_path)
    r = scanner.scan_project(str(root / "CaCO3"), "CaCO3")
    assert r["layout"] == "generic"
    # gen2-style name (t + dashes) -> generation 2, companion dir counted
    assert r["generation"] == 2
    assert len(r["scans"]) == 1
    s = r["scans"][0]
    assert s["kind"] == "nxs" and s["ts"] == "2023-10-19 19:46:23"
    assert s["n_files"] == 2          # the .nxs + the companion's sdd1_0.bin
    assert s["signals"].count('"companion_dir": true') == 1


def test_scan_project_generic_dispatch(tmp_path):
    root = _tree(tmp_path)
    # no raw/ anywhere in the tree -> generic branch, generation unknown
    r = scanner.scan_project(str(root / "projA"), "projA")
    assert r["layout"] == "generic"
    assert r["generation"] == 0
    assert r["error"] is None


# ---------------- signatures ----------------

def test_generic_signature_tracks_changes(tmp_path):
    root = _tree(tmp_path)
    proj = str(root / "projA")
    sig1 = scanner.generic_signature(proj)
    assert sig1 == scanner.generic_signature(proj)      # stable
    _mk(root / "projA" / "2026-11-28" / "235959_New_map" / "n.h5")
    assert scanner.generic_signature(proj) != sig1      # new scan dir
    _mk(root / "projA" / "2026-11-28" / "094604_Test1_map" / "sdd9_0.bin")
    assert scanner.generic_signature(proj) != sig1      # new file in a scan
    # project_signature dispatches on the missing raw/
    assert scanner.project_signature(proj) == scanner.generic_signature(proj)


def test_generic_signature_skips_excluded_subprojects(tmp_path):
    root = _tree(tmp_path)
    proj = str(root)
    excl = frozenset({os.path.realpath(str(root / "projA"))})
    sig1 = scanner.generic_signature(proj, excl)
    # changes inside the excluded sub-project must not invalidate the parent
    _mk(root / "projA" / "2026-11-28" / "235959_New_map" / "n.h5")
    assert scanner.generic_signature(proj, excl) == sig1
    # ...but without the exclusion it does
    assert scanner.generic_signature(proj) != sig1


# ---------------- CLI end to end ----------------

def test_cli_generic_end_to_end(tmp_path, capsys):
    root = _tree(tmp_path)
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db, "--workers", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "3 projects total" in out
    con = sqlite3.connect(db)
    rows = dict(con.execute("SELECT name, n_scans FROM projects"))
    assert rows == {"SGM_Data": 1, "projA": 4, "CaCO3": 1}
    layouts = dict(con.execute("SELECT name, layout FROM projects"))
    assert set(layouts.values()) == {"generic"}
    # the date dir and the report tree produced no scan rows
    n = con.execute("SELECT COUNT(*) FROM scans WHERE name LIKE '2026-%'").fetchone()[0]
    assert n == 0
    n = con.execute("SELECT COUNT(*) FROM scans WHERE name LIKE '%report%'").fetchone()[0]
    assert n == 0
    con.close()
    # second run: signatures unchanged -> nothing to do
    rc = scanner.main(["--data-root", str(root), "--db", db, "--workers", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "0 to scan" in out


def test_cli_auto_layout_picks_beamline_when_projects_exists(tmp_path):
    # the archive shape: projects/<prj> symlinks into <...>/<prj>/SGM,
    # and the SGM dir carries raw/ (as on the beamline deployment)
    real = tmp_path / "real" / "prjGEN00001" / "SGM"
    _mk(real / "raw" / "2026-05-01" / "010203_X_stack" / "x.h5")
    projects = tmp_path / "data" / "projects"
    projects.mkdir(parents=True)
    os.symlink(str(real), str(projects / "prjGEN00001"))
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(tmp_path / "data"), "--db", db,
                       "--workers", "1"])
    assert rc == 0
    con = sqlite3.connect(db)
    name, layout = con.execute(
        "SELECT name, layout FROM projects").fetchone()
    con.close()
    assert name == "prjGEN00001"
    assert layout == "gen3"


def test_cli_generic_error_when_no_data(tmp_path, capsys):
    root = tmp_path / "nodata"
    root.mkdir()
    _mk(root / "readme.txt")
    rc = scanner.main(["--data-root", str(root), "--db",
                       str(tmp_path / "cat.db"), "--workers", "1"])
    assert rc == 2
    assert "no scan data found" in capsys.readouterr().err


# ---------------- server-side resolution ----------------

def test_scan_path_resolves_generic_scans(tmp_path):
    # generic scans live outside any raw/ tree: _scan_path must follow the
    # relpath the scanner recorded, not the beamline convention
    from sgmviewer import access, web

    root = _tree(tmp_path)
    db = tmp_path / "cat.db"
    rc = scanner.main(["--data-root", str(root), "--db", str(db),
                       "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    try:
        web.STATE["db"] = str(db)
        web.STATE["data_root"] = str(root)
        web.STATE["mode"] = "user"
        web.STATE["scope"] = access.Scope("user", str(root))
        con = sqlite3.connect(db)
        # a scan dir under project/date/
        sid = con.execute("""SELECT id FROM scans WHERE project='projA'
                             AND name='094604_Test1_map'""").fetchone()[0]
        _row, path = web._scan_path(sid)
        assert path == os.path.join(
            os.path.realpath(str(root / "projA")),
            "2026-11-28", "094604_Test1_map")
        # a loose .nxs file (is_nxs branch, relpath points at the file)
        sid = con.execute("""SELECT id FROM scans WHERE project='CaCO3'"""
                       ).fetchone()[0]
        _row, path = web._scan_path(sid)
        assert path == os.path.join(os.path.realpath(str(root / "CaCO3")),
                                    "2023-10-19t19-46-23-0600.nxs")
        con.close()
    finally:
        web.STATE.clear()
        web.STATE.update(saved)
