"""Phase 4 data-directory setup tests (UI_PLAN.md): a user-mode instance
with no data directory can be pointed at one at runtime, remembers it
across restarts, and refuses to do so in staff mode.

Covers: POST /api/datadir validation (empty / missing / unreadable path),
scope update, persistence sidecar (data_root + recents), GET /api/datadir,
staff-mode refusal, and the scan trigger.
"""

import json
import os

import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, scanner, web


@pytest.fixture
def env(tmp_path):
    """User-mode instance with no data directory, plus a catalogue db."""
    db = str(tmp_path / "cat.db")
    # seed an empty catalogue so db() works
    seed_root = tmp_path / "seed"
    (seed_root / "projects").mkdir(parents=True)
    rc = scanner.main(["--data-root", str(seed_root), "--db", db,
                       "--layout", "beamline", "--workers", "1"])
    assert rc == 0
    # the "download" the user will point at: one project with raw/
    download = tmp_path / "download"
    d = download / "prjTEST00001" / "raw" / "2026-01-01" / "120000_x_stack" / "700_00eV"
    d.mkdir(parents=True)
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = ""
    web.STATE["mode"] = "user"
    web.STATE["layout"] = "auto"
    web.STATE["scope"] = access.Scope("user", "")
    web.STATE["rescan"] = {"running": False, "started": None, "finished": None,
                           "returncode": None, "log_tail": ""}
    yield TestClient(web.app), str(tmp_path), db, str(download)
    web.STATE.clear()
    web.STATE.update(saved)


def test_needs_data_dir_initially(env):
    c, _, _, _ = env
    j = c.get("/api/config").json()
    assert j["needs_data_dir"] is True
    assert j["recents"] == []


def test_set_datadir_updates_scope_and_config(env):
    c, _, _, download = env
    r = c.post("/api/datadir", json={"path": download, "scan": False})
    assert r.status_code == 200
    j = r.json()
    assert j["data_root"] == os.path.realpath(download)
    assert j["n_projects_hint"] == 1
    assert "scan" not in j
    j = c.get("/api/config").json()
    assert j["needs_data_dir"] is False
    assert j["data_root"] == os.path.realpath(download)
    assert web.STATE["scope"].data_root == os.path.realpath(download)


def test_set_datadir_hint_counts_data_in_the_directory_itself(env, tmp_path):
    # the data dir itself holds scan data (a loose scan dir at the top
    # level, no project folders): structure-free discovery must count it
    # (as the root project), not just raw/-shaped project dirs
    c, _, _, _ = env
    loose = tmp_path / "loose"
    sd = loose / "180910_A3_stack"
    (sd / "800_00eV").mkdir(parents=True)
    (sd / "2026-01-13_181401_stack_data.h5").write_text("x")
    r = c.post("/api/datadir", json={"path": str(loose), "scan": False})
    assert r.status_code == 200
    assert r.json()["n_projects_hint"] == 1


def test_set_datadir_hint_mixed_projects_and_loose(env, tmp_path):
    # raw/-shaped projects, a generic project folder (no raw/) and loose
    # top-level data: all are found, matching what the rescan will catalogue
    c, _, _, download = env
    dl = tmp_path / "download"
    sd = dl / "180910_A3_stack"
    sd.mkdir()
    (sd / "2026-01-13_181401_stack_data.h5").write_text("x")
    gp = dl / "field_notes" / "2026-02-02" / "101010_y_map"
    gp.mkdir(parents=True)
    (gp / "y_map_800_00eV.h5").write_text("x")
    r = c.post("/api/datadir", json={"path": download, "scan": False})
    assert r.status_code == 200
    # prjTEST00001 + field_notes + the data dir itself (loose scan)
    assert r.json()["n_projects_hint"] == 3


def test_set_datadir_hint_beamline_shape(env, tmp_path):
    # <root>/projects/<prj> archive shape: auto switches to beamline
    # discovery and counts the archive's projects
    c, _, _, _ = env
    arch = tmp_path / "archive"
    d = arch / "projects" / "prjGEN00001" / "SGM" / "raw" / "2026-05-01" / "010203_X_stack"
    d.mkdir(parents=True)
    (d / "x.h5").write_text("x")
    r = c.post("/api/datadir", json={"path": str(arch), "scan": False})
    assert r.status_code == 200
    assert r.json()["n_projects_hint"] == 1


def test_set_datadir_validation(env):
    c, _, _, _ = env
    assert c.post("/api/datadir", json={"path": "", "scan": False}).status_code == 422
    r = c.post("/api/datadir", json={"path": "/nonexistent/no/such/dir",
                                     "scan": False})
    assert r.status_code == 422
    assert "not a folder" in r.json()["detail"]
    # the failed attempts must not have changed anything
    assert c.get("/api/config").json()["needs_data_dir"] is True


def test_set_datadir_staff_refuses(env, monkeypatch):
    c, _, _, download = env
    web.STATE["mode"] = "staff"
    web.STATE["scope"] = access.Scope("staff")
    r = c.post("/api/datadir", json={"path": download, "scan": False})
    assert r.status_code == 409
    assert "staff mode" in r.json()["detail"]


def test_set_datadir_persists_and_remembers(env, monkeypatch):
    c, tmp, db, download = env
    monkeypatch.setattr(web, "_start_rescan",
                        lambda force=False: {"status": "started", "pid": 0})
    r = c.post("/api/datadir", json={"path": download})
    assert r.status_code == 200
    assert r.json()["scan"] == {"status": "started", "pid": 0}
    sidecar = os.path.join(os.path.dirname(db), "sgm_datadir.json")
    assert os.path.exists(sidecar)
    st = json.loads(open(sidecar).read())
    assert st["data_root"] == os.path.realpath(download)
    assert st["recents"][0] == os.path.realpath(download)
    # recents accumulate, deduplicated, capped
    other = os.path.join(tmp, "other")
    os.mkdir(other)
    c.post("/api/datadir", json={"path": other, "scan": False})
    c.post("/api/datadir", json={"path": download, "scan": False})
    st = json.loads(open(sidecar).read())
    assert st["recents"] == [os.path.realpath(download), os.path.realpath(other)]
    j = c.get("/api/datadir").json()
    assert j["recents"] == st["recents"]
    assert j["needs_data_dir"] is False


def test_datadir_get_shape(env):
    c, _, _, _ = env
    j = c.get("/api/datadir").json()
    assert j["mode"] == "user"
    assert j["needs_data_dir"] is True
    assert j["recents"] == []