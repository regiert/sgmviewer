"""peak_report (Phase C): per-peak element assignment over the HTTP API.

Synthesises a flat-map scan whose detector file holds a known spectrum (C K-alpha
+ O K-alpha + elastic at the excitation) and checks that every peak comes back
assigned to an element / scatter - never silently dropped.
"""
import os
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, scanner, viewer, web


def _write_bin(path, spectrum_u32):
    spectrum_u32.astype(np.uint32).tofile(path)


@pytest.fixture
def env(tmp_path):
    """One flat-map scan '120000_peak_map_900eV' with a single sdd3 detector
    file. The file is first a placeholder (so the scanner sees the detector),
    then overwritten with the synthetic spectrum once the catalogue knows the
    scan's detector profile."""
    root = tmp_path / "data"
    root.mkdir()
    scan_dir = root / "prjTEST00003" / "raw" / "2026-01-01" / "120000_peak_map_900eV"
    scan_dir.mkdir(parents=True)
    bin_path = scan_dir / "sdd3_0.bin"
    # placeholder: 1 pixel x 256 channels of zeros
    _write_bin(str(bin_path), np.zeros(256, dtype=np.uint32))
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    yield TestClient(web.app), str(scan_dir), bin_path
    web.STATE.clear()
    web.STATE.update(saved)


def _fill_spectrum(bin_path, scan_dir):
    """Overwrite the detector file with C K-alpha + O K-alpha + elastic 900 eV,
    built with the same detector profile the viewer will analyse it with."""
    info = viewer.get_info_cached(scan_dir)
    prof = viewer.calibration_for(info)["sdd3"]["profile"]
    rng = np.random.default_rng(0)
    y = np.zeros(256)
    y += 5e5 * prof.line_shape(277.0)     # C K-alpha
    y += 3e5 * prof.line_shape(524.9)     # O K-alpha
    y += 1e6 * prof.line_shape(900.0)     # elastic at the excitation
    y += 50.0                              # continuum
    y += rng.poisson(np.clip(y * 0.02, 0, None))
    _write_bin(str(bin_path), np.clip(y, 0, 2**32 - 1))


def _find_scan_id(db, name):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT id FROM scans WHERE name=?", (name,)).fetchone()[0]
    finally:
        con.close()


def test_peak_report_assigns_every_peak(env):
    c, scan_dir, bin_path = env
    db = web.STATE["db"]
    _fill_spectrum(bin_path, scan_dir)
    sid = _find_scan_id(db, "120000_peak_map_900eV")
    # ev is passed explicitly: a flat map's excitation energy normally comes
    # from its h5 metadata, which this synthetic scan does not carry
    r = c.get(f"/api/dataset/{sid}/peaks", params={"ev": 900})
    assert r.status_code == 200, r.text
    j = r.json()
    # the two injected element lines must be assigned to C and O
    els = {e["element"] for e in j["elements"]}
    assert {"C", "O"} <= els
    # the elastic peak is scatter, not an element
    assert any(s["name"].startswith("elastic") for s in j["scatter"])
    # every detected peak is accounted for (assigned line / scatter / unassigned)
    n_line = sum(len(e.get("lines", [])) for e in j["elements"])
    assert n_line + len(j["scatter"]) + len(j["unassigned"]) == j["n_peaks"]
    assert j["detector"] == "sdd3"


def test_xrftot_explicit_ev_on_flat_map(env):
    # Regression: the calibration tab's four-detector overlay fetches
    # /xrftot at the determination's canonical energy. A flat map has no
    # eV directories, so the explicit ev must fall back to the root
    # detector file - the very spectrum the determination consumed
    # (_guess_spectrum's fallback) - instead of failing with 409.
    c, scan_dir, bin_path = env
    db = web.STATE["db"]
    _fill_spectrum(bin_path, scan_dir)
    sid = _find_scan_id(db, "120000_peak_map_900eV")
    r = c.get(f"/api/dataset/{sid}/xrftot", params={"det": "sdd3", "ev": 900})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["detector"] == "sdd3"
    assert j["n"] == 1                      # the single root pixel
    assert len(j["energy"]) == len(j["data"]) == 256
    # the explicit-ev spectrum is the root raster: identical to the no-ev
    # fetch, with the excitation parsed from the scan name
    r2 = c.get(f"/api/dataset/{sid}/xrftot", params={"det": "sdd3"})
    assert r2.status_code == 200
    j2 = r2.json()
    assert j["data"] == j2["data"] and j["energy"] == j2["energy"]
    assert j["excitation"] == 900.0


def test_peak_report_unknown_scan_is_404(env):
    c, _, _ = env
    assert c.get("/api/dataset/999999/peaks").status_code == 404


def test_peak_report_out_of_scope_is_404(env):
    c, _, _ = env
    db = web.STATE["db"]
    # swap the scope for an empty one: the scan is now out of scope -> 404
    saved = web.STATE["scope"]
    web.STATE["scope"] = access.Scope("user", "/nonexistent")
    try:
        sid = _find_scan_id(db, "120000_peak_map_900eV")
        assert c.get(f"/api/dataset/{sid}/peaks").status_code == 404
    finally:
        web.STATE["scope"] = saved