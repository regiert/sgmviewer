"""Phase H0: the scan-type vocabulary (stack | map; survey/series retired)
and the catalogue migration that brings old rows across."""
import os
import tempfile

from sgmviewer import scanner


def test_classify_two_eV_dirs_is_stack():
    # an interrupted stack is a stack, not a "series"
    assert scanner.classify(2, [525.0, 526.0], "wjm_o_k_edge_stack")[:2] == ("stack", "stack")
    assert scanner.classify(7, [700.0, 700.5, 701.0, 701.5, 702.0, 702.5, 703.0], "x")[:2] == ("stack", "stack")


def test_classify_one_eV_dir_is_map():
    assert scanner.classify(1, [700.0], "x_map")[:2] == ("map", "map")


def test_classify_flat_dir_is_map_even_with_survey_name():
    kind, stype, rationale = scanner.classify(0, [], "035111_HiResSurvey_stack")
    assert (kind, stype) == ("map", "map")
    assert "survey in name" in rationale   # kept as a hint, nothing more


def test_classify_flat_dir_no_hint():
    kind, stype, rationale = scanner.classify(0, [], "xas_edge_test")
    assert (kind, stype) == ("map", "map")
    assert "survey" not in rationale


def _old_rows(con):
    rows = [
        # (id, project, name, kind, type) - pre-H0 vocabulary
        (1, "prjX", "a_survey_scan", "survey", "survey"),
        (2, "prjX", "b_few_eV_stack", "map", "series"),
        (3, "prjX", "c_flat_dir", "map", "unknown"),
        (4, "prjX", "d_full_stack", "stack", "stack"),
        (5, "prjX", "e_old_nxs", "nxs", "unknown"),
        (6, "prjX", "f_survey_stack", "stack", "stack"),
    ]
    con.executemany(
        "INSERT INTO scans (id, project, name, kind, type) VALUES (?,?,?,?,?)",
        rows)
    con.commit()


def test_migration_rewrites_old_vocabulary():
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, "cat.db")
        con = scanner.open_db(db)
        try:
            _old_rows(con)
            n = scanner.migrate_scan_kinds(con)
            got = {r[0]: (r[1], r[2]) for r in
                   con.execute("SELECT id, kind, type FROM scans")}
            # stmt1 touches the survey row, stmt2 the series row, stmt3 then
            # fixes the types of the two rows it just exposed (survey->map row,
            # flat-unknown row): 4 updates in total
            assert n == 4
            assert got[1] == ("map", "map")    # survey -> map
            assert got[2] == ("stack", "stack")  # series -> stack
            assert got[3] == ("map", "map")    # flat unknown -> map
            assert got[4] == ("stack", "stack")   # untouched
            assert got[5] == ("nxs", "unknown")   # legacy nxs untouched
            # idempotent
            assert scanner.migrate_scan_kinds(con) == 0
        finally:
            con.close()


def test_open_db_applies_migration_automatically():
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, "cat.db")
        con = scanner.open_db(db)
        try:
            _old_rows(con)
            con.close()
            con = scanner.open_db(db)   # rescan/startup path self-heals
            got = dict(con.execute(
                "SELECT id, kind || '/' || type FROM scans"))
            assert got[1] == "map/map"
            assert got[2] == "stack/stack"
            assert got[3] == "map/map"
        finally:
            con.close()
