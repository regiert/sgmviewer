"""The normalization page's boot payload (the "Open normalization ->
loading... for a long time" report):

- the references endpoint trims its pairing matrix server-side (the page
  shows 25 candidates per reference; a 33-ref project once shipped the
  full ~18k-entry matrix, 3 MiB, at page boot),
- text responses (JSON APIs, HTML/JS/CSS) are gzipped on the wire - the
  payloads are verbose and repetitive, and browsers reach the server
  through tunnels or VPN links - while binaries and small responses are
  left alone (GZipText in web.py).
"""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, normalization, web


@pytest.fixture
def catalogue(tmp_path):
    """One BN reference + 40 stack targets in prjA (same shape as the
    function-level trim tests in test_normalization.py)."""
    path = str(tmp_path / "norm.db")
    con = sqlite3.connect(path)
    con.executescript(normalization.SCHEMA)
    con.execute("""CREATE TABLE scans (
                       id INTEGER PRIMARY KEY, project TEXT, name TEXT, kind TEXT,
                       ts TEXT, bytes INTEGER, n_ev INTEGER, ev_min REAL, ev_max REAL)""")
    con.execute("INSERT INTO scans VALUES "
                "(1, 'prjA', '120000_boron_nitride_c_k_stack', 'stack', "
                "'2026-12-01T12:00:00', 2048, 50, 270.0, 320.0)")
    con.executemany("INSERT INTO scans VALUES "
                    "(?, 'prjA', ?, 'stack', ?, 2048, 50, 270.0, 320.0)",
                    [(100 + i, f"sample_{i:02d}_stack",
                      f"2026-12-{1 + i // 24:02d}T{i % 24:02d}:00:00")
                     for i in range(40)])
    con.commit()
    con.close()
    return path


@pytest.fixture
def client(catalogue):
    """TestClient in staff mode (no scope restriction); STATE restored."""
    saved = dict(web.STATE)
    web.STATE["db"] = catalogue
    web.STATE["mode"] = "staff"
    web.STATE["scope"] = access.Scope("staff")
    yield TestClient(web.app)
    web.STATE.clear()
    web.STATE.update(saved)


def test_references_trimmed_and_gzipped(client):
    r = client.get("/api/normalization/prjA/references")
    assert r.status_code == 200
    # TestClient sends Accept-Encoding by default; httpx decodes transparently
    assert r.headers.get("content-encoding") == "gzip"
    d = r.json()
    p = d["pairings"]["1"]
    assert p["total"] == 40
    assert len(p["candidates"]) == 25            # trimmed server-side
    assert p["candidates"][0]["target_id"] == 112


def test_references_pairing_limit_query(client):
    r = client.get("/api/normalization/prjA/references?pairing_limit=3")
    assert len(r.json()["pairings"]["1"]["candidates"]) == 3
    assert (client.get("/api/normalization/prjA/references"
                       "?pairing_limit=0").status_code == 422)
    assert (client.get("/api/normalization/prjA/references"
                       "?pairing_limit=9999").status_code == 422)


def test_small_responses_are_not_gzipped(client):
    # the analysis list of this catalogue is a few dozen bytes - below the
    # middleware's minimum_size, so it goes out untouched
    r = client.get("/api/normalization/prjA/analysis")
    assert r.status_code == 200
    assert r.json() == {"project": "prjA", "analyses": []}
    assert "content-encoding" not in r.headers


def test_no_accept_encoding_no_gzip(client):
    r = client.get("/api/normalization/prjA/references",
                   headers={"Accept-Encoding": "identity"})
    assert r.status_code == 200
    assert "content-encoding" not in r.headers
    assert len(r.json()["pairings"]["1"]["candidates"]) == 25
