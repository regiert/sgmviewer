"""Phase E fit-configuration API tests.

Covers the persistence store (round-trip, upsert, delete, validation -> 422,
scope -> 404, templates filtered per row), the trial-fit endpoint over a
synthetic four-detector scan (plain fit, the priors identity property at the
plain amplitudes, validation), and the /api/fit_lines excitation info the
fit-window periodic table consumes.

Synthetic data only - the production catalogue and beamline files are never
touched.
"""
import os
import sqlite3
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, scanner, viewer, web

LINES3 = ["C_Ka", "O_Ka", "Mg_Ka"]


def _write_bin(path, spectrum):
    np.asarray(spectrum, dtype=np.uint32).tofile(path)


def _make_scan(root, project, name, day="2026-01-01"):
    scan_dir = root / project / "raw" / day / name
    scan_dir.mkdir(parents=True)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        _write_bin(str(scan_dir / f"{det}_0.bin"), np.zeros(256, dtype=np.uint32))
    return str(scan_dir)


def _run_scanner(root, tmp_path):
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    return db


@pytest.fixture
def env(tmp_path):
    """One flat-map scan with four (empty) SDD files, user scope on its root."""
    root = tmp_path / "data"
    root.mkdir()
    scan_dir = _make_scan(root, "prjTEST00004", "120000_calib_map_1300eV")
    db = _run_scanner(root, tmp_path)
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    yield TestClient(web.app), scan_dir
    web.STATE.clear()
    web.STATE.update(saved)


def _fill(scan_dir):
    """C/O/Mg in all four detectors, each spectrum built with that detector's
    own line shape so the peaks land where the viewer expects (same recipe as
    the Phase D calibration tests)."""
    info = viewer.get_info_cached(scan_dir)
    cal = viewer.calibration_for(info)
    rng = np.random.default_rng(1)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        prof = cal[det]["profile"]
        y = np.full(256, 40.0)
        for ev, amp in ((277.0, 4e5), (525.0, 6e5), (1254.0, 5e5)):
            y += amp * prof.line_shape(ev)
        y += rng.poisson(np.clip(y * 0.02, 0, None))
        _write_bin(os.path.join(scan_dir, f"{det}_0.bin"),
                   np.clip(y, 0, 2**32 - 1))


def _find_scan_id(db, name):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT id FROM scans WHERE name=?",
                           (name,)).fetchone()[0]
    finally:
        con.close()


# ---------------- persistence: round-trip / upsert / delete ----------------

def test_fit_config_round_trip_upsert_delete(env):
    c, _ = env
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    url = f"/api/dataset/{sid}/fitconfig"
    assert c.get(url).json() == {"configs": {}, "latest": None}

    body = {"name": " fe-heavy ", "elements": LINES3,
            "features": ["BACKGROUND", "NOISE"],
            "starts": {"Mg_Ka": 1.5}, "yscale": "log", "note": "first"}
    r = c.post(url, json=body)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["name"] == "fe-heavy"          # trimmed
    assert j["elements"] == LINES3
    assert j["starts"] == {"Mg_Ka": 1.5}
    got = c.get(url).json()
    assert got["configs"]["fe-heavy"]["starts"] == {"Mg_Ka": 1.5}
    assert got["latest"] == "fe-heavy"

    # upsert: same name replaces, never duplicates
    body2 = dict(body, name="fe-heavy", starts={"O_Ka": 2.0},
                 yscale="linear", elements=["O_Ka"])
    assert c.post(url, json=body2).status_code == 200
    got = c.get(url).json()
    assert list(got["configs"]) == ["fe-heavy"]
    assert got["configs"]["fe-heavy"]["starts"] == {"O_Ka": 2.0}
    assert got["configs"]["fe-heavy"]["yscale"] == "linear"

    # delete removes it; deleting an absent name is not an error
    assert c.delete(f"{url}/fe-heavy").json()["removed"] is True
    assert c.get(url).json()["configs"] == {}
    assert c.delete(f"{url}/fe-heavy").json()["removed"] is False


def test_fit_config_validation(env):
    c, _ = env
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    url = f"/api/dataset/{sid}/fitconfig"
    base = {"name": "x", "elements": ["O_Ka"], "features": [],
            "starts": {}, "yscale": "log"}

    def post(**over):
        b = dict(base)
        b.update(over)
        return c.post(url, json=b)

    assert post(name="").status_code == 422            # empty name
    assert post(name="   ").status_code == 422
    assert post(name="n" * 65).status_code == 422      # too long
    assert post(elements=["Not_Line"]).status_code == 422
    assert post(elements="O_Ka").status_code == 422    # string, not list
    assert post(features=["SPIRAL"]).status_code == 422
    assert post(starts={"O_Ka": -1.0}).status_code == 422
    # "Infinity" parses to inf, which the finiteness check must reject
    assert post(starts={"O_Ka": "Infinity"}).status_code == 422
    assert post(starts={"O_Ka": 1e9}).status_code == 422   # absurd multiplier
    assert post(starts={"Mg_Ka": 1.0}).status_code == 422  # not selected
    assert post(starts={"O_Ka": "high"}).status_code == 422
    assert post(yscale="sqrt").status_code == 422
    # a valid one still goes through
    assert post(starts={"O_Ka": 0.0}).status_code == 200


def test_fit_config_out_of_scope_is_404(env):
    c, _ = env
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    url = f"/api/dataset/{sid}/fitconfig"
    saved = web.STATE["scope"]
    web.STATE["scope"] = access.Scope("user", "/nonexistent")
    try:
        assert c.get(url).status_code == 404
        r = c.post(url, json={"name": "x", "elements": [], "features": [],
                              "starts": {}, "yscale": "log"})
        assert r.status_code == 404
        assert c.delete(f"{url}/x").status_code == 404
    finally:
        web.STATE["scope"] = saved


def test_fit_config_templates_are_scope_filtered(tmp_path):
    # two projects; the second sits in a nested directory so a narrower scope
    # root sees only it. Templates are listed per row: out-of-scope configs
    # simply do not exist for the caller (never 403).
    root = tmp_path / "data"
    root.mkdir()
    scan_a = _make_scan(root, "prjTEST00004", "120000_map_a_1300eV")
    scan_b = _make_scan(root / "elsewhere", "prjTEST00005",
                        "120001_map_b_1300eV")
    db = _run_scanner(root, tmp_path)
    saved = dict(web.STATE)
    web.STATE.update(db=db, data_root=str(root), mode="user",
                     scope=access.Scope("user", str(root)))
    try:
        c = TestClient(web.app)
        sid_a = _find_scan_id(db, "120000_map_a_1300eV")
        sid_b = _find_scan_id(db, "120001_map_b_1300eV")
        body = {"name": "tpl", "elements": ["O_Ka"], "features": [],
                "starts": {}, "yscale": "log"}
        assert c.post(f"/api/dataset/{sid_a}/fitconfig", json=body).status_code == 200
        assert c.post(f"/api/dataset/{sid_b}/fitconfig", json=body).status_code == 200

        r = c.get("/api/fitconfig/templates")
        assert r.status_code == 200
        cfgs = r.json()["configs"]
        assert {t["scan_id"] for t in cfgs} == {sid_a, sid_b}
        ta = next(t for t in cfgs if t["scan_id"] == sid_a)
        assert ta["project"] == "prjTEST00004"
        assert ta["scan_name"] == "120000_map_a_1300eV"
        assert ta["name"] == "tpl"

        # narrower scope: only the nested project's config survives
        web.STATE["scope"] = access.Scope("user", str(root / "elsewhere"))
        cfgs = c.get("/api/fitconfig/templates").json()["configs"]
        assert {t["scan_id"] for t in cfgs} == {sid_b}
    finally:
        web.STATE.clear()
        web.STATE.update(saved)


# ---------------- trial fit ----------------

def test_fit_trial_plain_and_priors_identity(env):
    c, scan_dir = env
    _fill(scan_dir)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    url = f"/api/dataset/{sid}/fit_trial"

    r = c.post(url, json={"det": "sdd3", "ev": 1300, "lines": LINES3,
                          "features": ["BACKGROUND", "NOISE"]})
    assert r.status_code == 200, r.text
    j = r.json()
    # spectrum skeleton + fit fields
    for key in ("energy", "data", "model"):
        assert len(j[key]) == 256, key
    assert j["excitation"] == pytest.approx(1300.0, abs=2.0)
    # the injected lines come out with positive amplitudes
    for nm in LINES3:
        assert j["amps"].get(nm, 0.0) > 0.0
    # no priors: the plain amplitudes ARE the fit
    assert j["plain_amps"] == j["amps"]
    assert set(j["components"]) >= set(LINES3)

    # identity property: priors centred on the plain amplitudes reproduce the
    # plain fit exactly (x1.0 on every start slider is a no-op)
    priors = {nm: j["plain_amps"][nm] for nm in LINES3 if nm in j["plain_amps"]}
    r2 = c.post(url, json={"det": "sdd3", "ev": 1300, "lines": LINES3,
                           "features": ["BACKGROUND", "NOISE"],
                           "priors": priors})
    assert r2.status_code == 200, r2.text
    j2 = r2.json()
    assert np.allclose(j2["model"], j["model"], rtol=1e-6, atol=1e-6)
    for nm, a in j["amps"].items():
        assert j2["amps"].get(nm, 0.0) == pytest.approx(a, rel=1e-6, abs=1e-6)
    assert j2["chi2"] == pytest.approx(j["chi2"], rel=1e-9)


def test_fit_trial_validation(env):
    c, scan_dir = env
    _fill(scan_dir)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    url = f"/api/dataset/{sid}/fit_trial"
    base = {"det": "sdd3", "lines": ["O_Ka"], "features": []}
    # unknown line / feature -> 422, never a silent drop
    assert c.post(url, json={**base, "lines": ["Not_Line"]}).status_code == 422
    assert c.post(url, json={**base, "features": ["SPIRAL"]}).status_code == 422
    # prior for a line that is not selected -> 422
    assert c.post(url, json={**base, "priors": {"Fe_La": 10.0}}).status_code == 422
    # prior for a selected line but negative / non-finite -> 422
    sel = {**base, "lines": ["O_Ka", "Fe_La"]}
    assert c.post(url, json={**sel, "priors": {"Fe_La": -1.0}}).status_code == 422
    assert c.post(url, json={**sel, "priors": {"Fe_La": "x"}}).status_code == 422
    # detector the scan does not have -> 422 (UnsupportedScan)
    assert c.post(url, json={**base, "det": "sdd9"}).status_code == 422
    # unknown scan -> 404
    assert c.post("/api/dataset/999999/fit_trial",
                  json=base).status_code == 404


def test_fit_trial_out_of_scope_is_404(env):
    c, scan_dir = env
    _fill(scan_dir)
    sid = _find_scan_id(web.STATE["db"], "120000_calib_map_1300eV")
    saved = web.STATE["scope"]
    web.STATE["scope"] = access.Scope("user", "/nonexistent")
    try:
        r = c.post(f"/api/dataset/{sid}/fit_trial",
                   json={"lines": ["O_Ka"], "features": []})
        assert r.status_code == 404
    finally:
        web.STATE["scope"] = saved


# ---------------- /api/fit_lines excitation info ----------------

def test_fit_lines_excitation_info(env):
    c, _ = env
    # without ev: no excitation block (the catalog alone)
    assert "excitation" not in c.get("/api/fit_lines").json()

    j = c.get("/api/fit_lines", params={"ev": 706.6}).json()
    exc = j["excitation"]
    assert exc["ev"] == 706.6
    assert exc["tolerance_ev"] > 0
    els = exc["elements"]
    # Fe L3 (706.8 eV) sits 0.2 eV above a 706.6 eV excitation: within the
    # documented allowance -> excitable by the fundamental, order 1
    assert els["Fe"]["fundamental"] is True
    assert els["Fe"]["order"] == 1
    assert els["Fe"]["edge"] == pytest.approx(706.8)
    # Na K (1071 eV): beyond the fundamental, reached by the 2nd harmonic
    assert els["Na"]["fundamental"] is False
    assert els["Na"]["order"] == 2
    # every catalogued element carries edge info
    catalog_els = {m["element"] for m in j["lines"].values()}
    assert catalog_els <= set(els)

    # at a very low excitation even the 5th harmonic cannot reach Na K
    j2 = c.get("/api/fit_lines", params={"ev": 100.0}).json()["excitation"]
    assert j2["elements"]["Na"]["order"] is None
    assert j2["elements"]["Na"]["fundamental"] is False
    # ... while carbon (K 284 eV) is reached by the 3rd harmonic
    assert j2["elements"]["C"]["order"] == 3


# ------------- fit execution: no worker processes, solved inline -------------

def test_viewer_fit_never_forks_worker_processes():
    # Regression guard for the 2026-12-16 production hang: a
    # ProcessPoolExecutor forked from this threaded server can deadlock
    # its children at bootstrap - a child inherits locks held by other
    # threads (e.g. the stdio buffer lock, held while uvicorn writes an
    # access-log line) and the locking thread does not exist in the
    # child, so multiprocessing's bootstrap flush never returns and the
    # fit hangs at 0 progress forever. Every fit path must solve inline.
    import inspect
    src = inspect.getsource(viewer)
    assert "ProcessPoolExecutor" not in src
    assert "_line_xas_fit_task" not in src


def test_fit_amplitudes_solves_inline(env):
    # The (det, ev) fit completes inline: finite, non-negative amplitudes,
    # one column per requested line, n rows per pixel.
    _, scan_dir = env
    _fill(scan_dir)
    info = viewer.get_info_cached(scan_dir)
    # production scans carry the scan name in their metadata; _fit_amplitudes
    # on a flat map (ev=None) takes the excitation from it
    info.scan_name = "120000_calib_map_1300eV"
    res = viewer._fit_amplitudes(info, "sdd1", None, LINES3)
    amps = res["amps"]
    assert amps.shape[1] == len(LINES3)
    assert np.all(np.isfinite(amps))
    assert np.all(amps >= 0)
    assert res["n"] == len(amps)


def test_fit_amplitudes_chunked_matches_full_float64(env):
    # The memory-safe pipeline (float64 channel sums straight from the
    # uint32 raster + row-chunked weighted target) must be bit-identical
    # to the old full-float64 construction - same solver, same numbers.
    _, scan_dir = env
    _fill(scan_dir)
    info = viewer.get_info_cached(scan_dir)
    info.scan_name = "120000_calib_map_1300eV"
    res = viewer._fit_amplitudes(info, "sdd1", None, LINES3)

    from sgmcore.xrf import design_matrix
    arr = viewer.read_bin(viewer._detector_files(info.path)["sdd1"],
                          viewer.SDD_PIXELS)
    prof = viewer.calibration_for(info)["sdd1"]["profile"]
    design = design_matrix(prof, 1300.0, res["lines"],
                           orders=(), background=False, noise=False)
    a = np.column_stack([design[nm] for nm in design])
    lo = prof.threshold_ch + 2
    arr64 = arr.astype(np.float64)
    mean = np.clip(arr64.sum(axis=0) / len(arr64), 0.05, None)
    w = 1.0 / mean[lo:]
    aw = np.ascontiguousarray(a[lo:] * w[:, None])
    yw = np.ascontiguousarray(arr64[:, lo:] * w[None, :])
    ref = np.vstack([viewer._nnls_worker((aw, yw[i:i + 512]))
                     for i in range(0, len(arr64), 512)]).astype(np.float32)
    np.testing.assert_array_equal(res["amps"], ref)
    np.testing.assert_array_equal(res["spec"], arr64.sum(axis=0))


def _fake_fit_lock_env(monkeypatch, tmp_path, big):
    import time
    f = tmp_path / "sdd1_0.bin"
    f.write_bytes(b"\0" * 4096)
    monkeypatch.setattr(viewer, "_resolve_probe", lambda i, e: ("p", 700.0))
    monkeypatch.setattr(viewer, "_detector_files", lambda p: {"sdd1": str(f)})
    monkeypatch.setattr(viewer, "_BIG_RASTER", 1024 if big else 10 ** 9)
    state = {"now": 0, "peak": 0}
    guard = threading.Lock()

    def fake(info, det, ev, lines=None):
        with guard:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        with guard:
            state["now"] -= 1
        return det

    monkeypatch.setattr(viewer, "_fit_amplitudes_locked", fake)
    return state


def _run_four_fits():
    ts = [threading.Thread(
        target=lambda: viewer._fit_amplitudes(None, "sdd1", 700.0))
        for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def test_big_raster_fits_run_one_at_a_time(monkeypatch, tmp_path):
    # four HR-map fits at once OOM-killed the 4G web job
    state = _fake_fit_lock_env(monkeypatch, tmp_path, big=True)
    _run_four_fits()
    assert state["peak"] == 1


def test_small_raster_fits_run_concurrently(monkeypatch, tmp_path):
    # a stack's per-energy fits must overlap to keep the worker pool busy
    state = _fake_fit_lock_env(monkeypatch, tmp_path, big=False)
    _run_four_fits()
    assert state["peak"] > 1


def test_fit_cached_computes_once_under_concurrency(monkeypatch):
    import time
    store, calls = {}, []
    monkeypatch.setattr(viewer, "_fit_key", lambda i, d, e, l=None: (d, e))
    monkeypatch.setattr(viewer, "_load_fit_cache",
                        lambda i, d, e, l=None: store.get((d, e)))
    monkeypatch.setattr(viewer, "_save_fit_cache",
                        lambda i, d, e, r: store.__setitem__((d, e), r))

    def slow(info, det, ev, lines=None):
        calls.append((det, ev))
        time.sleep(0.1)
        return {"det": det}

    monkeypatch.setattr(viewer, "_fit_amplitudes", slow)
    out = []
    ts = [threading.Thread(target=lambda: out.append(
        viewer._fit_cached(None, "sdd1", 700.0, None))) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(calls) == 1 and len(out) == 8
    assert viewer._KEY_LOCKS == {}


def _fake_stack(monkeypatch, tmp_path, energies=(700.0, 701.0, 702.0),
                dets=("sdd1", "sdd2"), delay=0.0):
    import time
    from types import SimpleNamespace
    root = tmp_path / "stack"
    for i, ev in enumerate(energies):
        (root / f"e{i}").mkdir(parents=True)
    info = SimpleNamespace(path=str(root), kind="stack",
                           completed_energies=list(energies),
                           detectors=list(dets))
    monkeypatch.setattr(viewer, "save_detector_status", lambda i: None)
    monkeypatch.setattr(viewer, "get_xy",
                        lambda i: (np.zeros(3), np.zeros(3)))
    monkeypatch.setattr(viewer, "_mask_for", lambda *a: None)
    monkeypatch.setattr(viewer, "_ev_dirs",
                        lambda p: {ev: f"e{i}" for i, ev in enumerate(energies)})
    monkeypatch.setattr(viewer, "_detector_files",
                        lambda p: {d: "x" for d in dets})
    calls = []

    def fit(i, det, ev, lines):
        calls.append((det, ev))
        time.sleep(delay)
        amps = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) * (ev - 699.0)
        return {"lines": ["C_Ka", "O_Ka"], "amps": amps, "n": 3}

    monkeypatch.setattr(viewer, "_fit_cached", fit)
    viewer._LINE_XAS.clear()
    return info, calls


def _wait_state(info, line, want=("done", "error", "idle"), t=10.0):
    import time
    end = time.time() + t
    while time.time() < end:
        st = viewer.line_xas_status(info, line)
        if st["state"] in want:
            return st
        time.sleep(0.02)
    return st


def test_one_stack_job_serves_every_line(monkeypatch, tmp_path):
    info, calls = _fake_stack(monkeypatch, tmp_path)
    assert viewer.start_line_xas(info, "O_Ka") == "running"
    assert viewer.start_line_xas(info, "C_Ka") == "running"   # same job
    st = _wait_state(info, "O_Ka", want=("done", "error"))
    assert st["state"] == "done", st
    assert len(calls) == 6                      # 2 dets x 3 energies, once
    o = st["result"]
    assert o["line"] == "O_Ka" and o["energies"] == [700.0, 701.0, 702.0]
    assert o["intensities"]["sdd1"] == [12.0 * 1, 12.0 * 2, 12.0 * 3]
    c = viewer.line_xas_status(info, "C_Ka")["result"]
    assert c["intensities"]["sdd2"] == [9.0 * 1, 9.0 * 2, 9.0 * 3]
    assert len(calls) == 6                      # asking again recomputes nothing
    bad = viewer.line_xas_status(info, "Zn_Ka")
    assert bad["state"] == "error" and "not in fit model" in bad["error"]


def test_component_sums_match_single_component_sum():
    res = {"lines": ["C_Ka", "O_Ka", "elastic1", "bg0"],
           "amps": np.arange(12, dtype=np.float32).reshape(3, 4)}
    mask = np.array([True, False, True])
    s = viewer._fit_component_sums(res, mask)
    for nm in ("C_Ka", "O_Ka"):
        assert s[nm] == viewer._fit_component_sum(res, nm, mask)
    assert s["elastic"] == viewer._fit_component_sum(res, "elastic", mask)
    assert s["background"] == viewer._fit_component_sum(res, "background", mask)
    assert "noise" not in s


def test_abandoned_stack_job_stops_and_can_resume(monkeypatch, tmp_path):
    import time
    import sgmcore.nnls
    monkeypatch.setattr(sgmcore.nnls, "default_workers", lambda: 2)  # 4 threads
    info, calls = _fake_stack(monkeypatch, tmp_path,
                              energies=tuple(700.0 + i for i in range(10)),
                              delay=0.2)
    monkeypatch.setattr(viewer, "_LINE_XAS_ABANDON", 0.1)
    viewer.start_line_xas(info, "O_Ka")          # then nobody polls
    time.sleep(1.5)
    assert viewer.line_xas_status(info, "O_Ka")["state"] == "idle"
    assert len(calls) < 20                       # stopped early, not all 20
    monkeypatch.setattr(viewer, "_LINE_XAS_ABANDON", 60.0)
    viewer.start_line_xas(info, "O_Ka")          # a later request restarts
    assert _wait_state(info, "O_Ka", want=("done", "error"))["state"] == "done"
