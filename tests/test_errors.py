"""Phase 4 error-contract tests (UI_PLAN.md): raw 500s are replaced by
readable 4xx where the problem is the caller's, and by a JSON 500 that
never leaks a stack trace where it is the server's.

Covers: ValueError -> 422 with the message, unhandled exceptions -> 500
JSON without tracebacks, /api/config carrying the sgmcore diagnostics.
"""

import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, scanner, web


@pytest.fixture
def client(tmp_path):
    """Minimal catalogue (no projects) + TestClient; STATE restored after."""
    db = str(tmp_path / "cat.db")
    root = str(tmp_path / "data")
    import os
    os.makedirs(os.path.join(root, "projects"), exist_ok=True)
    rc = scanner.main(["--data-root", root, "--db", db,
                       "--layout", "beamline", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = root
    web.STATE["mode"] = "staff"
    web.STATE["scope"] = access.Scope("staff")
    # raise_server_exceptions=False: the phase-4 global handler answers
    # unhandled exceptions with a JSON 500 (Starlette still re-raises
    # internally for the server log); the test observes the response.
    yield TestClient(web.app, raise_server_exceptions=False)
    web.STATE.clear()
    web.STATE.update(saved)


def test_value_error_becomes_422_with_message(client, monkeypatch):
    def boom(*a, **k):
        raise ValueError("scan 42 is not a stack")
    monkeypatch.setattr(web.normalization, "census", boom)
    r = client.get("/api/normalization/prjTEST00001/census")
    assert r.status_code == 422
    assert r.json()["detail"] == "scan 42 is not a stack"


def test_unhandled_exception_is_json_500_without_traceback(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("internal detail that must not leak")
    monkeypatch.setattr(web.normalization, "census", boom)
    r = client.get("/api/normalization/prjTEST00001/census")
    assert r.status_code == 500
    body = r.json()
    assert "detail" in body
    assert "Traceback" not in body["detail"]
    assert "internal detail that must not leak" not in body["detail"]


def test_config_carries_diagnostics_fields(client):
    r = client.get("/api/config")
    assert r.status_code == 200
    j = r.json()
    for key in ("mode", "layout", "data_root", "needs_data_dir", "version",
                "sgmcore_version", "profiles_latest"):
        assert key in j, f"missing {key} in /api/config"


@pytest.fixture
def client_scan(tmp_path):
    """Catalogue with one stack scan, for routes that need a scan id."""
    import os
    root = tmp_path / "data"
    d = root / "prjTEST00001" / "raw" / "2026-01-01" / "120000_x_stack"
    for i in range(8):
        os.makedirs(d / f"{700 + i:03d}_00eV", exist_ok=True)
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    yield TestClient(web.app, raise_server_exceptions=False)
    web.STATE.clear()
    web.STATE.update(saved)


def test_unsupported_scan_becomes_422(client_scan, monkeypatch):
    """UI_PLAN phase 4 names UnsupportedScan explicitly: a scan-kind
    mismatch is a readable 422, not a 500 with a traceback."""
    from sgmviewer import viewer
    def boom(*a, **k):
        raise viewer.UnsupportedScan("cannot determine excitation energy")
    monkeypatch.setattr(viewer, "guess_elements", boom)
    r = client_scan.get("/api/dataset/1/element_guess")
    assert r.status_code == 422
    assert r.json()["detail"] == "cannot determine excitation energy"