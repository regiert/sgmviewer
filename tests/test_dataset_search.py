"""Landing-page dataset-name search: the cross-project "which project has
this dataset?" question, plus PI-name search over /api/projects.

Covers ``GET /api/search/datasets`` (partial name match, newest first,
capped, scope-filtered), the ``dsq`` union parameter on
``GET /api/projects`` (name matches OR projects containing a matching
dataset) and the PI-name branch of ``q`` (pi_names.json is not a SQL
column). Fixtures follow test_access.py: a real user-layout scan builds
the catalogue, extra datasets are inserted with distinctive names.
"""

import os
import sqlite3

import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, scanner, web

DATA = ("prjTEST00001", "prjTEST00002")

# (project, name, ts) - the scanner-created "120000_x_stack" per project is
# in the catalogue too, so "stack" matches all three projects' worth.
EXTRAS = [
    ("prjTEST00001", "093129_biotite_fe_l3l2_fine_stack", "2026-01-02T09:00:00"),
    ("prjTEST00001", "101112_biotite_o_k_stack",          "2026-01-03T10:00:00"),
    ("prjTEST00002", "111213_citric_acid_c_k_stack",      "2026-01-04T11:00:00"),
]


def _make_scan_dir(scan_dir: str, name: str = "120000_x_stack",
                   day: str = "2026-01-01") -> str:
    d = os.path.join(scan_dir, "raw", day, name, "280_00eV")
    os.makedirs(d, exist_ok=True)
    return d


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    _make_scan_dir(str(root / "prjTEST00001"))
    _make_scan_dir(str(root / "some" / "nesting" / "prjTEST00002"))
    return str(root)


@pytest.fixture
def catalogue(data_root, tmp_path):
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", data_root, "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    con = sqlite3.connect(db)
    con.executemany(
        "INSERT INTO scans (project, name, kind, type, ts, bytes)"
        " VALUES (?, ?, 'stack', 'stack', ?, 2048)", EXTRAS)
    con.commit()
    con.close()
    return db


@pytest.fixture
def client(catalogue):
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


# ---------------- /api/search/datasets ----------------

def test_dataset_search_partial_match(client, data_root):
    c = client("staff", data_root)
    d = c.get("/api/search/datasets?q=biotite").json()
    assert d["total"] == 2
    assert d["n_projects"] == 1
    assert {r["name"] for r in d["results"]} == {
        "093129_biotite_fe_l3l2_fine_stack", "101112_biotite_o_k_stack"}
    # newest first
    assert [r["name"] for r in d["results"]] == [
        "101112_biotite_o_k_stack", "093129_biotite_fe_l3l2_fine_stack"]
    # a part of the name is enough, across projects (scanner scan included)
    d = c.get("/api/search/datasets?q=stack").json()
    assert d["n_projects"] == 2
    # SQLite LIKE is case-insensitive for ASCII
    assert c.get("/api/search/datasets?q=BIOTITE").json()["total"] == 2
    # result rows carry what the landing-page panel renders
    r = d["results"][0]
    assert {"id", "name", "project", "kind", "ts", "bytes_h"} <= set(r)


def test_dataset_search_min_length_and_cap(client, data_root):
    c = client("staff", data_root)
    # one character is too noisy to search for
    assert c.get("/api/search/datasets?q=x").json()["total"] == 0
    d = c.get("/api/search/datasets?q=stack&limit=2").json()
    assert d["truncated"] is True
    assert len(d["results"]) == 2
    assert d["total"] > 2


def test_dataset_search_no_match(client, data_root):
    c = client("staff", data_root)
    d = c.get("/api/search/datasets?q=nothinglikethis").json()
    assert d == {"q": "nothinglikethis", "total": 0, "n_projects": 0,
                 "truncated": False, "sort": "ts", "dir": "desc",
                 "results": []}


def test_dataset_search_size_sort(client, data_root):
    # every EXTRAS row carries 2048 bytes; the scanner-created stack per
    # project carries whatever the fixture wrote. Sort by size server-side:
    # the whole match set is ordered, not just the displayed page.
    c = client("staff", data_root)
    d = c.get("/api/search/datasets?q=stack&sort=bytes&dir=desc").json()
    assert d["sort"] == "bytes" and d["dir"] == "desc"
    sizes = [r["bytes"] or 0 for r in d["results"]]
    assert sizes == sorted(sizes, reverse=True)
    # ascending flips it
    d = c.get("/api/search/datasets?q=stack&sort=bytes&dir=asc").json()
    sizes = [r["bytes"] or 0 for r in d["results"]]
    assert sizes == sorted(sizes)
    # an unknown column falls back to the default (newest first)
    d = c.get("/api/search/datasets?q=stack&sort=DROP").json()
    assert d["sort"] == "ts" and d["dir"] == "desc"
    ts = [r["ts"] for r in d["results"]]
    assert ts == sorted(ts, reverse=True)


def test_dataset_search_scope_filtered(client, data_root, tmp_path):
    # user mode: only datasets whose project lies inside the data directory
    sub = data_root + os.sep + "some"          # contains prjTEST00002 only
    c = client("user", sub)
    d = c.get("/api/search/datasets?q=stack").json()
    assert {r["project"] for r in d["results"]} == {"prjTEST00002"}
    # a data root without the projects: empty result, never an error or 404
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    c2 = client("user", str(elsewhere))
    assert c2.get("/api/search/datasets?q=biotite").json()["total"] == 0


# ---------------- /api/projects?dsq= union ----------------

def test_projects_dsq_union(client, data_root, tmp_path):
    c = client("staff", data_root)
    # dsq alone: the projects that *contain* a matching dataset
    d = c.get("/api/projects?dsq=biotite").json()
    assert [p["name"] for p in d["projects"]] == ["prjTEST00001"]
    # q + dsq = union: name match OR holds a matching dataset
    d = c.get("/api/projects?q=prjTEST00002&dsq=biotite").json()
    assert {p["name"] for p in d["projects"]} == set(DATA)
    # without dsq the old name-only behaviour is unchanged
    assert c.get("/api/projects?q=biotite").json()["total"] == 0
    assert c.get("/api/projects?q=prjTEST").json()["total"] == 2
    # dsq is scope-filtered like everything else
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    c2 = client("user", str(elsewhere))
    assert c2.get("/api/projects?dsq=biotite").json()["total"] == 0


# ---------------- PI-name search ----------------

PI_PROJ = "prj42G12345"          # matches _PI_PRJ_RE (synthetic proposal)


@pytest.fixture
def pi_catalogue(tmp_path):
    """A one-project catalogue under a PI-matching project name."""
    root = tmp_path / "pidata"
    root.mkdir()
    _make_scan_dir(str(root / PI_PROJ))
    db = str(tmp_path / "pi.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    return db, str(root)


def test_projects_pi_name_search(monkeypatch, pi_catalogue, tmp_path):
    db, root = pi_catalogue
    # PI names are not a column (pi_names.json ships the portal crawl):
    # fake it and search the landing box the way the page does
    monkeypatch.setattr(
        web, "_pi_names",
        lambda: {"12345": "Smith, John A", "54321": "Doe, Jane B"})
    saved = dict(web.STATE)
    try:
        web.STATE["db"] = db
        web.STATE["data_root"] = root
        web.STATE["mode"] = "staff"
        web.STATE["scope"] = access.Scope("staff", root)
        c = TestClient(web.app)
        # a PI name (case-insensitive, partial) finds the project
        d = c.get("/api/projects?q=smith").json()
        assert [p["name"] for p in d["projects"]] == [PI_PROJ]
        assert d["projects"][0]["pi"] == "Smith, John A"
        d = c.get("/api/projects?q=JOHN A").json()
        assert [p["name"] for p in d["projects"]] == [PI_PROJ]
        # a PI without a project in the catalogue: no match, no error
        assert c.get("/api/projects?q=doe").json()["total"] == 0
        # PI hits union with the dataset-name branch (q and dsq carry the
        # same text from the landing box)
        d = c.get("/api/projects?q=smith&dsq=x_stack").json()
        assert PI_PROJ in {p["name"] for p in d["projects"]}
        # unrelated text stays empty
        assert c.get("/api/projects?q=nobody").json()["total"] == 0
        # the scope filter still applies on top of PI hits
        empty = tmp_path / "empty"
        empty.mkdir()
        web.STATE["mode"] = "user"
        web.STATE["scope"] = access.Scope("user", str(empty))
        assert c.get("/api/projects?q=smith").json()["total"] == 0
    finally:
        web.STATE.clear()
        web.STATE.update(saved)


def test_project_detail_carries_pi(monkeypatch, pi_catalogue):
    """The project page's header card shows the PI name, so the detail
    endpoint must carry it (the /api/projects list already does)."""
    db, root = pi_catalogue
    saved = dict(web.STATE)
    try:
        web.STATE["db"] = db
        web.STATE["data_root"] = root
        web.STATE["mode"] = "staff"
        web.STATE["scope"] = access.Scope("staff", root)
        c = TestClient(web.app)
        monkeypatch.setattr(web, "_pi_names",
                            lambda: {"12345": "Smith, John A"})
        d = c.get(f"/api/project/{PI_PROJ}").json()
        assert d["pi"] == "Smith, John A"
        # a project outside the portal crawl: empty string, not an error
        monkeypatch.setattr(web, "_pi_names", lambda: {})
        assert c.get(f"/api/project/{PI_PROJ}").json()["pi"] == ""
    finally:
        web.STATE.clear()
        web.STATE.update(saved)
