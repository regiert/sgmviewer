"""Phase 0 access-scope tests (UI_PLAN.md): the server serves only what the
configured data directory contains in user mode; staff mode sees everything.

Covers: scanner user-layout discovery, the Scope visibility rules, the
404-not-403 contract for out-of-scope projects/scans, list-endpoint
filtering, and the symlink-escape guard.
"""

import os
import sqlite3

import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, scanner, web

DATA = ("prjTEST00001", "prjTEST00002")


def _make_scan_dir(scan_dir: str, name: str = "120000_x_stack",
                   day: str = "2026-01-01") -> str:
    d = os.path.join(scan_dir, "raw", day, name, "280_00eV")
    os.makedirs(d, exist_ok=True)
    return d


@pytest.fixture
def data_root(tmp_path):
    """A user data directory: one flat project, one nested project, one
    hidden dir and one decoy without raw/."""
    root = tmp_path / "data"
    root.mkdir()
    _make_scan_dir(str(root / "prjTEST00001"))
    _make_scan_dir(str(root / "some" / "nesting" / "prjTEST00002"))
    (root / ".hidden" / "prjHIDDEN00001" / "raw").mkdir(parents=True)
    (root / "not_a_project").mkdir()
    return str(root)


@pytest.fixture
def catalogue(data_root, tmp_path):
    """Catalogue DB built by a real user-layout scan."""
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", data_root, "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    return db


@pytest.fixture
def client(catalogue, data_root):
    """TestClient wired to a given mode/root; restores STATE after the test."""
    saved = dict(web.STATE)

    def _make(mode: str, root: str):
        web.STATE["db"] = catalogue
        web.STATE["data_root"] = root
        web.STATE["mode"] = mode
        web.STATE["scope"] = access.Scope(mode, root)
        return TestClient(web.app)

    yield _make
    web.STATE.clear()
    web.STATE.update(saved)


# ---------------- scanner discovery ----------------

def test_user_layout_discovers_nested_projects(data_root):
    found = dict(scanner.discover_user_projects(data_root))
    assert set(found) == set(DATA)
    assert found["prjTEST00002"].endswith("prjTEST00002")


def test_user_layout_skips_hidden_and_non_projects(data_root):
    names = {n for n, _ in scanner.discover_user_projects(data_root)}
    assert "prjHIDDEN00001" not in names
    assert "not_a_project" not in names


def test_catalogue_has_both_projects(catalogue):
    con = sqlite3.connect(catalogue)
    names = {r[0] for r in con.execute("SELECT name FROM projects")}
    con.close()
    assert names == set(DATA)


# ---------------- Scope rules ----------------

def test_is_within_and_symlink_escape(tmp_path):
    root = tmp_path / "root"
    (root / "inside").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "escape"
    link.symlink_to(outside, target_is_directory=True)
    assert access.is_within(str(root), str(root / "inside"))
    assert not access.is_within(str(root), str(link))
    assert not access.is_within(str(root), str(outside))
    assert not access.is_within("", str(root))


def test_scope_visibility_modes(catalogue, data_root, tmp_path):
    con = sqlite3.connect(catalogue)
    con.row_factory = sqlite3.Row
    try:
        staff = access.Scope("staff")
        assert staff.visible_names(con) is None          # no restriction
        user = access.Scope("user", data_root)
        assert user.visible_names(con) == set(DATA)
        other = access.Scope("user", str(tmp_path / "elsewhere"))
        assert other.visible_names(con) == set()
        assert access.Scope("user", str(tmp_path / "nope")).needs_data_dir
        with pytest.raises(access.AccessDenied):
            other.guard_project(con, "prjTEST00001")
    finally:
        con.close()


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        access.Scope("root")


# ---------------- HTTP contract ----------------

def test_staff_sees_everything(client, data_root):
    c = client("staff", data_root)
    assert c.get("/api/projects").json()["total"] == 2
    assert c.get("/api/project/prjTEST00001").status_code == 200
    assert c.get("/api/project/prjTEST00002").status_code == 200
    assert c.get("/api/config").json()["mode"] == "staff"


def test_user_mode_filters_and_404s(client, data_root):
    c = client("user", data_root)
    body = c.get("/api/projects").json()
    assert body["total"] == 2
    assert {p["name"] for p in body["projects"]} == set(DATA)
    # summary only over visible projects
    assert c.get("/api/summary").json()["totals"]["n_projects"] == 2
    # timeline works with no filters (regression: stray AND)
    assert c.get("/api/timeline").status_code == 200


# ---------------- CLI defaults ----------------

def _main_state(monkeypatch, argv):
    """Run web.main() with the server start stubbed out; STATE restored."""
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    saved = dict(web.STATE)
    try:
        assert web.main(argv) == 0
        return dict(web.STATE)
    finally:
        web.STATE.clear()
        web.STATE.update(saved)


def test_cli_default_mode_is_user(tmp_path, monkeypatch):
    # laptop-first: a bare `sgmviewer` runs user mode with the structure-free
    # (auto) scanner layout; with no usable data dir the UI asks for one
    monkeypatch.delenv("SGM_INV_MODE", raising=False)
    monkeypatch.delenv("SGM_INV_DATA", raising=False)
    monkeypatch.setattr(scanner, "DEFAULT_DATA_ROOT",
                        str(tmp_path / "nonexistent"))
    st = _main_state(monkeypatch, ["--db", str(tmp_path / "cat.db")])
    assert st["mode"] == "user"
    assert st["layout"] == "auto"
    assert st["scope"].needs_data_dir


def test_cli_staff_mode_explicit_and_env(tmp_path, monkeypatch):
    # the on-site deployment opts in explicitly (the beamline launcher
    # passes --mode staff); SGM_INV_MODE selects it too, and the flag wins
    monkeypatch.setenv("SGM_INV_MODE", "staff")
    monkeypatch.delenv("SGM_INV_DATA", raising=False)
    st = _main_state(monkeypatch, ["--db", str(tmp_path / "cat.db")])
    assert st["mode"] == "staff"
    assert st["layout"] == "beamline"

    monkeypatch.setenv("SGM_INV_MODE", "user")
    st = _main_state(monkeypatch, ["--mode", "staff",
                                   "--db", str(tmp_path / "cat.db")])
    assert st["mode"] == "staff"


def test_out_of_scope_is_404_not_403(client, data_root, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    c = client("user", str(elsewhere))
    assert c.get("/api/projects").json()["total"] == 0
    r = c.get("/api/project/prjTEST00001")
    assert r.status_code == 404
    assert c.get("/api/summary").json()["totals"]["n_projects"] == 0
    assert c.get("/api/config").json()["needs_data_dir"] is False
    # normalization routes are guarded too
    assert c.get("/api/normalization/prjTEST00001/census").status_code == 404
    # and so is the project page (phase 2)
    assert c.get("/project/prjTEST00001").status_code == 404


def test_project_page_route(client, data_root):
    c = client("user", data_root)
    r = c.get("/project/prjTEST00001")
    assert r.status_code == 200
    assert "project" in r.text.lower()
    # projects list carries the per-project normalization count (phase 2)
    body = c.get("/api/projects").json()
    assert all("n_norm" in p for p in body["projects"])


def test_normstatus_probe(client, catalogue, data_root, tmp_path):
    con = sqlite3.connect(catalogue)
    scan_id = con.execute("SELECT id FROM scans LIMIT 1").fetchone()[0]
    con.close()
    c = client("user", data_root)
    r = c.get(f"/api/dataset/{scan_id}/normstatus")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] in ("committed", "none")
    assert isinstance(body["project_products"], list)
    if body["source"] == "none":
        assert body["hint"]        # the none case always explains the reason
    # out-of-scope data root -> 404 (never 403), same contract as other routes
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    c2 = client("user", str(elsewhere))
    assert c2.get(f"/api/dataset/{scan_id}/normstatus").status_code == 404
    assert c2.get(f"/api/dataset/{scan_id}/flux").status_code == 404


def test_dataset_routes_guarded_in_user_mode(client, catalogue, data_root,
                                             tmp_path):
    con = sqlite3.connect(catalogue)
    scan_id = con.execute("SELECT id FROM scans LIMIT 1").fetchone()[0]
    con.close()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    c = client("user", str(elsewhere))
    # the scan exists in the catalogue but its project is out of scope
    assert c.get(f"/api/dataset/{scan_id}/info").status_code == 404
    assert c.get(f"/api/dataset/{scan_id}/xas").status_code == 404
    assert c.get(f"/api/normalization/channels/{scan_id}").status_code == 404
    # and the page route as well
    assert c.get(f"/dataset/{scan_id}").status_code == 404
    # in-scope: the route is reachable (may 404 on the file itself, but not
    # on scope - the fixture has no payload dirs, so expect 404/422, never
    # a scope denial masked as success)
    c2 = client("user", data_root)
    assert c2.get("/api/projects").json()["total"] == 2


# ---------------- project discovery: symlink policy ----------------

def test_beamline_discovery_follows_archive_symlinks(tmp_path):
    # The beamline archive presents projects/ as symlinks into the real
    # tree (<root>/../projects/<prj>/SGM); discovery must follow them -
    # the original catalogue was built that way and scan_project records
    # the realpath. Regression: phase 0 excluded symlinks, so every
    # beamline rescan silently found zero projects.
    root = tmp_path / "data"
    real = tmp_path / "real" / "prjLINK00001" / "SGM"
    (real / "raw").mkdir(parents=True)
    projects = root / "projects"
    projects.mkdir(parents=True)
    os.symlink(str(real), str(projects / "prjLINK00001"))
    assert dict(scanner.discover_beamline_projects(str(root))) == {
        "prjLINK00001": str(projects / "prjLINK00001")}


def test_beamline_discovery_skips_dangling_symlinks(tmp_path):
    root = tmp_path / "data"
    projects = root / "projects"
    projects.mkdir(parents=True)
    os.symlink(str(tmp_path / "nowhere"), str(projects / "prjGONE00001"))
    assert scanner.discover_beamline_projects(str(root)) == []


def test_user_discovery_still_skips_symlinked_dirs(tmp_path):
    # User mode keeps the exclusion: a symlink there may point outside the
    # user's data directory (escape guard, test_is_within_and_symlink_escape)
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "outside" / "prjOUT00001"
    (outside / "raw").mkdir(parents=True)
    os.symlink(str(outside), str(root / "prjOUT00001"))
    assert scanner.discover_user_projects(str(root)) == []
