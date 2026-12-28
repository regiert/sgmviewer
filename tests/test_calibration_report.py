"""Phase D cross-detector calibration report over the HTTP API.

Synthesises a flat-map scan with four SDD detector files. Three show C/O/Mg;
the fourth is missing Mg (a missing-element case). The report must flag that
detector as suspect while the complete ones are ok, and surface the shared
lines - proposing only, never writing.
"""
import os
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, energy_calib, scanner, viewer, web


def _write_bin(path, spectrum):
    np.asarray(spectrum, dtype=np.uint32).tofile(path)


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    scan_dir = root / "prjTEST00004" / "raw" / "2026-01-01" / "120000_calib_map_1300eV"
    scan_dir.mkdir(parents=True)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        _write_bin(str(scan_dir / f"{det}_0.bin"), np.zeros(256, dtype=np.uint32))
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    yield TestClient(web.app), str(scan_dir)
    web.STATE.clear()
    web.STATE.update(saved)


def _fill(scan_dir):
    """C/O/Mg in sdd1-3; sdd4 missing Mg. Each spectrum is built with that
    detector's own line shape so the peaks land where the viewer expects."""
    info = viewer.get_info_cached(scan_dir)
    cal = viewer.calibration_for(info)
    rng = np.random.default_rng(1)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        prof = cal[det]["profile"]
        y = np.full(256, 40.0)
        for ev, amp in ((277.0, 4e5), (525.0, 6e5), (1254.0, 5e5)):
            if det == "sdd4" and ev == 1254.0:
                continue  # missing-element case
            y += amp * prof.line_shape(ev)
        y += rng.poisson(np.clip(y * 0.02, 0, None))
        _write_bin(os.path.join(scan_dir, f"{det}_0.bin"),
                   np.clip(y, 0, 2**32 - 1))


def _fill_offset_err(scan_dir, det="sdd2", err_ev=30.0):
    """All four detectors show C/O/Mg, but ``det``'s spectrum is built with an
    offset error of ``err_ev``: its lines land err_ev/gain channels away from
    where the stored calibration says they belong. The report measures that
    detector's lines err_ev eV off the others, must flag it suspect, and must
    propose an offset correction of roughly err_ev."""
    import dataclasses
    info = viewer.get_info_cached(scan_dir)
    cal = viewer.calibration_for(info)
    rng = np.random.default_rng(2)
    for d in ("sdd1", "sdd2", "sdd3", "sdd4"):
        prof = cal[d]["profile"]
        if d == det:
            prof = dataclasses.replace(prof, offset_ev=prof.offset_ev + err_ev)
        y = np.full(256, 40.0)
        for ev, amp in ((277.0, 4e5), (525.0, 6e5), (1254.0, 5e5)):
            y += amp * prof.line_shape(ev)
        y += rng.poisson(np.clip(y * 0.02, 0, None))
        _write_bin(os.path.join(scan_dir, f"{d}_0.bin"),
                   np.clip(y, 0, 2**32 - 1))


def _find_scan_id(db, name):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT id FROM scans WHERE name=?", (name,)).fetchone()[0]
    finally:
        con.close()


def test_calibration_report_flags_missing_element(env):
    c, scan_dir = env
    _fill(scan_dir)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    r = c.get(f"/api/dataset/{sid}/calibration", params={"ev": 1300})
    assert r.status_code == 200, r.text
    j = r.json()
    by_det = {d["det"]: d for d in j["detectors"]}
    assert set(by_det) == {"sdd1", "sdd2", "sdd3", "sdd4"}
    # the detector missing Mg is suspect; the complete ones are ok
    assert by_det["sdd4"]["state"] == "suspect"
    assert "Mg_Ka" in by_det["sdd4"]["missing"]
    assert by_det["sdd1"]["state"] == "ok"
    # shared element lines are reported, and the proposal carries a gain/offset
    lines = {s["line"] for s in j["shared_lines"]}
    assert {"O_Ka", "Mg_Ka"} <= lines
    d1 = by_det["sdd1"]
    assert d1["calibration"]["gain"] is not None and d1["calibration"]["n"] >= 2
    # the synthetic spectra were built with the stored profiles, so the
    # proposed gain must land near the stored one and the fit must be trusted
    assert abs(d1["calibration"]["gain"] - d1["current_gain"]) < 0.5
    assert d1["confidence"] in ("medium", "high")
    # every fit residual is labelled with the line it came from, so the UI can
    # show per-line before/after errors instead of an unlabelled rms
    res1 = d1["calibration"]["residuals"]
    assert res1 and all("line" in r for r in res1)
    assert all(r["line"] in {"C_Ka", "O_Ka", "Mg_Ka"} for r in res1)
    # polarization is treated as known; scatter-free set is well-formed
    assert j["polarization_known"] is True
    assert isinstance(j["scatter_free"], list)


def test_calibration_report_flags_injected_offset_error(env):
    # a detector whose calibration has drifted must be caught by the
    # cross-detector energy comparison, and the fit must propose a correction
    c, scan_dir = env
    _fill_offset_err(scan_dir, det="sdd2", err_ev=30.0)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    j = c.get(f"/api/dataset/{sid}/calibration", params={"ev": 1300}).json()
    by_det = {d["det"]: d for d in j["detectors"]}
    # sdd2's lines are measured ~30 eV off the others -> suspect, not ok
    assert by_det["sdd2"]["state"] == "suspect"
    assert "eV" in by_det["sdd2"]["why"]
    # the correctly calibrated detectors are unaffected
    assert by_det["sdd1"]["state"] == "ok"
    assert by_det["sdd3"]["state"] == "ok"
    # the proposed offset must differ from the stored one by roughly the error
    d2 = by_det["sdd2"]
    assert d2["calibration"]["offset"] is not None
    assert abs(d2["calibration"]["offset"] - d2["current_offset"]) > 10.0
    # a well-calibrated detector's proposal stays near its stored calibration
    d1 = by_det["sdd1"]
    assert abs(d1["calibration"]["offset"] - d1["current_offset"]) < 10.0


def test_calibration_report_unknown_scan_is_404(env):
    c, _ = env
    assert c.get("/api/dataset/999999/calibration").status_code == 404


def test_calibration_report_out_of_scope_is_404(env):
    c, scan_dir = env
    _fill(scan_dir)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    saved = web.STATE["scope"]
    web.STATE["scope"] = access.Scope("user", "/nonexistent")
    try:
        assert c.get(f"/api/dataset/{sid}/calibration").status_code == 404
    finally:
        web.STATE["scope"] = saved


def test_calibration_override_accept_get_delete(env):
    # an accepted proposal is stored per scan/detector, upserts on re-accept,
    # and can be removed again; the scan data itself is never touched
    c, scan_dir = env
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    assert c.get(f"/api/dataset/{sid}/calibration/override").json() == {"overrides": {}}
    r = c.post(f"/api/dataset/{sid}/calibration/accept",
               json={"det": "sdd2", "gain": 10.4, "offset": -28.9, "ev": 1300})
    assert r.status_code == 200, r.text
    ov = c.get(f"/api/dataset/{sid}/calibration/override").json()["overrides"]
    assert ov["sdd2"]["gain"] == 10.4 and ov["sdd2"]["offset"] == -28.9
    # accepting again replaces the stored value (upsert)
    c.post(f"/api/dataset/{sid}/calibration/accept",
           json={"det": "sdd2", "gain": 10.5, "offset": -29.0})
    ov = c.get(f"/api/dataset/{sid}/calibration/override").json()["overrides"]
    assert ov["sdd2"]["gain"] == 10.5
    # delete removes it
    assert c.delete(f"/api/dataset/{sid}/calibration/override/sdd2").status_code == 200
    assert c.get(f"/api/dataset/{sid}/calibration/override").json() == {"overrides": {}}


def test_calibration_override_validation(env):
    c, scan_dir = env
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    # a detector the scan does not have -> 422
    assert c.post(f"/api/dataset/{sid}/calibration/accept",
                  json={"det": "sdd9", "gain": 10.0, "offset": 0.0}).status_code == 422
    # non-positive gain -> 422
    assert c.post(f"/api/dataset/{sid}/calibration/accept",
                  json={"det": "sdd1", "gain": -1.0, "offset": 0.0}).status_code == 422
    # missing gain -> 422
    assert c.post(f"/api/dataset/{sid}/calibration/accept",
                  json={"det": "sdd1", "offset": 0.0}).status_code == 422


def test_calibration_override_out_of_scope_is_404(env):
    c, scan_dir = env
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    saved = web.STATE["scope"]
    web.STATE["scope"] = access.Scope("user", "/nonexistent")
    try:
        assert c.get(f"/api/dataset/{sid}/calibration/override").status_code == 404
        r = c.post(f"/api/dataset/{sid}/calibration/accept",
                   json={"det": "sdd1", "gain": 10.0, "offset": 0.0})
        assert r.status_code == 404
    finally:
        web.STATE["scope"] = saved


# ---------------------------------------------------------------------------
# phase F: the automatic determination
# ---------------------------------------------------------------------------

def _bin_hash(scan_dir, det):
    import hashlib
    with open(os.path.join(scan_dir, f"{det}_0.bin"), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_calibration_auto_corrects_drift_without_intervention(env):
    # sdd2 carries a 30 eV offset drift: before any determination its lines
    # sit ~30 eV off the others (suspect). One GET must determine and apply
    # the correction by itself - afterwards every detector shows the same
    # peaks - and the scan data must be untouched.
    c, scan_dir = env
    _fill_offset_err(scan_dir, det="sdd2", err_ev=30.0)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    before = _bin_hash(scan_dir, "sdd2")

    j0 = c.get(f"/api/dataset/{sid}/calibration", params={"ev": 1300}).json()
    by0 = {d["det"]: d for d in j0["detectors"]}
    assert by0["sdd2"]["state"] == "suspect"

    r = c.get(f"/api/dataset/{sid}/calibration/auto")
    assert r.status_code == 200, r.text
    j = r.json()
    dec = j["decisions"]
    assert set(dec) == {"sdd1", "sdd2", "sdd3", "sdd4"}
    # the drifted detector is auto-corrected; the phase G annotation marks
    # the applied value as own-evidence and carries the posterior sigmas
    d2 = dec["sdd2"]
    assert d2["applied"] is True
    assert d2["state"] == "suspect" and "auto-corrected" in d2["reason"]
    assert d2["source"] == "own" and d2["sigma500"] is not None
    # the applied offset moved by roughly the injected error (the fit maps
    # the measured channels back to the true line energies)
    assert abs(d2["offset"] - d2["stored_offset"]) > 10.0
    # the clean detectors get the cross-detector fit too (they agree anyway)
    assert dec["sdd1"]["applied"] is True
    assert abs(dec["sdd1"]["gain"] - dec["sdd1"]["stored_gain"]) < 0.5
    # the report rides along, with the per-detector scatter evidence
    assert j["report"] and j["ev"] is not None and j["created_at"]
    assert "scatter" in j["report"]["detectors"][0]

    # after the determination the ad-hoc report sees the corrected
    # calibration: sdd2 is ok again and its O_Ka lands with the others
    j1 = c.get(f"/api/dataset/{sid}/calibration", params={"ev": 1300}).json()
    by1 = {d["det"]: d for d in j1["detectors"]}
    assert by1["sdd2"]["state"] == "ok"
    o_energies = [s["energies"]["sdd2"] for s in j1["shared_lines"]
                  if "sdd2" in s["energies"] and "sdd1" in s["energies"]]
    o_spread = max(s["energies"]["sdd2"] - s["energies"]["sdd1"]
                   for s in j1["shared_lines"]
                   if {"sdd1", "sdd2"} <= set(s["energies"]))
    assert o_energies and abs(o_spread) < 5.0

    # and the peak engine reports the corrected energy for sdd2's lines
    pk = c.get(f"/api/dataset/{sid}/peaks",
               params={"det": "sdd2", "ev": 1300}).json()
    o_pk = [p for p in pk["peaks"] if p["assigned"] == "O_Ka"]
    assert o_pk and abs(o_pk[0]["energy"] - 525.0) < 5.0

    # the scan data itself was never written
    assert _bin_hash(scan_dir, "sdd2") == before


def test_calibration_auto_caches_and_refreshes(env):
    # the determination is computed once and cached; a changed spectrum is
    # only picked up by an explicit refresh
    c, scan_dir = env
    _fill_offset_err(scan_dir, det="sdd2", err_ev=30.0)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    j1 = c.get(f"/api/dataset/{sid}/calibration/auto").json()
    assert j1["decisions"]["sdd2"]["applied"] is True
    assert j1["determined_now"] is True    # this request ran the determination
    created1 = j1["created_at"]

    # move the drift to sdd1 and re-ask: the cached determination must not
    # change (the check does not re-run on its own)
    _fill_offset_err(scan_dir, det="sdd1", err_ev=30.0)
    j2 = c.get(f"/api/dataset/{sid}/calibration/auto").json()
    assert j2["created_at"] == created1
    assert j2["decisions"] == j1["decisions"]
    assert j2["determined_now"] is False   # cached: spectra need no re-fetch

    # refresh re-determines against the stored profiles: now sdd1 is the
    # corrected one and sdd2 is clean
    j3 = c.get(f"/api/dataset/{sid}/calibration/auto",
               params={"refresh": 1}).json()
    assert j3["created_at"] >= created1
    assert j3["determined_now"] is True
    assert j3["decisions"]["sdd1"]["applied"] is True
    assert j3["decisions"]["sdd1"]["source"] == "own"
    assert j3["decisions"]["sdd2"]["applied"] is True
    assert j3["decisions"]["sdd2"]["source"] == "own"
    # the evidence rode along and is persisted with its algorithm version
    assert j3["evidence"]["sdd1"]["trusted"] is True
    assert j3["evidence"]["sdd1"]["algo"] == energy_calib.ALGO_VERSION


def test_calibration_auto_unknown_and_out_of_scope(env):
    c, scan_dir = env
    _fill(scan_dir)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    assert c.get("/api/dataset/999999/calibration/auto").status_code == 404
    saved = web.STATE["scope"]
    web.STATE["scope"] = access.Scope("user", "/nonexistent")
    try:
        assert c.get(f"/api/dataset/{sid}/calibration/auto").status_code == 404
    finally:
        web.STATE["scope"] = saved


def test_applied_calibration_flows_into_calibration_for(env):
    # the unit-level wiring: with a scan id + registered applied values,
    # calibration_for hands out the applied gain/offset on a copy of the
    # profile (line shape and threshold untouched); without them the stored
    # profile is used
    c, scan_dir = env
    _fill(scan_dir)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    info = viewer.get_info_cached(scan_dir)
    info.scan_id = sid
    try:
        # a previous test's determination may sit in the module cache under
        # this (fixture-reused) scan id: start from a clean slate
        viewer.clear_applied_calibration(sid)
        stored = viewer.calibration_for(info)
        assert not any(v["calib_applied"] for v in stored.values())
        viewer.set_applied_calibration(
            sid, {"sdd2": {"gain": 10.7, "offset": -25.0}})
        cal = viewer.calibration_for(info)
        assert cal["sdd2"]["calib_applied"] is True
        assert cal["sdd2"]["gain"] == 10.7 and cal["sdd2"]["offset"] == -25.0
        # the copy keeps the line shape / threshold and leaves the stored
        # profile object untouched
        assert cal["sdd2"]["profile"].threshold_ch == stored["sdd2"]["profile"].threshold_ch
        assert hasattr(cal["sdd2"]["profile"], "line_shape")
        assert stored["sdd2"]["gain"] != 10.7
        assert cal["sdd1"]["calib_applied"] is False
    finally:
        viewer.clear_applied_calibration(sid)
    cal = viewer.calibration_for(info)
    assert not any(v["calib_applied"] for v in cal.values())