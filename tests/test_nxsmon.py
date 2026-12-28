"""gen1/2 in-line normalization (``mon:<name>``): the .nxs file's own
analog monitor channels - i0/pd/tey (gen2), io_r/pd1_r/tey_r (gen1) -
are the scan's in-line F(E) source, served and divided **exactly as
written** (the scientist, 2026-12-27; GEN12_PLAN.md §0.2.2 keeps the
units the archive's own, so no gain and no rescaling here).

Covers /flux serving a monitor on the file's own en axis, /xasnorm
dividing by it (pointwise identity, the edge step, gaps for
non-positive values), /info listing the channels for the In-line
dropdown, the viewer-level curve (short-tail padding, unknown-name
refusal), and the gen3-only flux paths staying refused for gen1/2
scans. Value assertions are independent of the code under test: the
synthetic stacks carry the row+channel detector ramps and the known
monitor ramps of test_nxsstack._build.
"""

import os
import sqlite3

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, nxsread, nxssample, scanner, viewer, web
from test_nxsstack import _build


# --------------------------------------------------------------------------- #
# fixture: one project with a gen2 and a gen1 cscan stack
# --------------------------------------------------------------------------- #

@pytest.fixture
def mon_web(tmp_path):
    root = tmp_path / "data"
    raw = root / "prjTEST00001" / "raw"
    os.makedirs(raw)
    _build(str(raw / "g2.nxs"), gen=2, n=60, nch=16)
    _build(str(raw / "g1.nxs"), gen=1, n=50, nch=16, deep_mons=True)
    # the real gen1/2 en axes carry encoder jitter (inversions are
    # normal - scan 263954 has 42): a third file with the live encoder's
    # wobble guards the index-aligned division against np.interp's
    # sorted-grid assumption
    _build(str(raw / "jit.nxs"), gen=2, n=60, nch=16, jitter_en=True)
    db = str(tmp_path / "cat.db")
    assert scanner.main(["--data-root", str(root), "--db", db,
                         "--layout", "user", "--workers", "1"]) == 0
    nxsread.clear_cache()
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    client = TestClient(web.app, raise_server_exceptions=False)
    con = sqlite3.connect(db)
    try:
        ids = {}
        for sid, name in con.execute(
                "SELECT id, name FROM scans WHERE kind='nxs'"):
            if "g2" in name:
                ids["g2"] = sid
            elif "g1" in name:
                ids["g1"] = sid
            elif "jit" in name:
                ids["jit"] = sid
    finally:
        con.close()
    assert ids.get("g2") and ids.get("g1") and ids.get("jit")
    yield client, ids, raw
    web.STATE.clear()
    web.STATE.update(saved)
    nxsread.clear_cache()


# --------------------------------------------------------------------------- #
# /info lists the file's own monitors (the In-line dropdown's source)
# --------------------------------------------------------------------------- #

def test_info_lists_in_file_monitors(mon_web):
    client, ids, raw = mon_web
    d = client.get(f"/api/dataset/{ids['g2']}/info").json()
    assert {"i0", "pd", "tey"} <= set(d["monitors"])
    d1 = client.get(f"/api/dataset/{ids['g1']}/info").json()
    assert "io_r" in d1["monitors"]
    # the writer variant's deep monitors resolve too (instrument/<grp>/)
    assert {"pd1_r", "tey_r"} <= set(d1["monitors"])


# --------------------------------------------------------------------------- #
# /flux: the monitor as written, on the file's own en axis
# --------------------------------------------------------------------------- #

def test_flux_mon_gen2_as_written(mon_web):
    client, ids, raw = mon_web
    r = client.get(f"/api/dataset/{ids['g2']}/flux",
                   params={"source": "mon:i0"})
    assert r.status_code == 200
    j = r.json()
    assert j["source"] == "mon:i0"
    assert j["method"] == "mon_i0"
    assert j["n_nan"] == 0
    assert len(j["flux"]) == 60
    for i, v in enumerate(j["flux"]):          # the file's own ramp 1e5+i
        assert v == pytest.approx(1e5 + i, rel=1e-6)
    assert j["energies"][0] == pytest.approx(520.0, abs=0.05)
    assert j["energies"][-1] == pytest.approx(570.0, abs=0.05)
    assert j["meta"]["as_written"] is True
    assert j["meta"]["monitor"] == "i0"


def test_flux_mon_gen1_io_r_and_deep(mon_web):
    client, ids, raw = mon_web
    j = client.get(f"/api/dataset/{ids['g1']}/flux",
                   params={"source": "mon:io_r"}).json()
    assert len(j["flux"]) == 50
    for i, v in enumerate(j["flux"]):
        assert v == pytest.approx(1e4 + i, rel=1e-6)
    j2 = client.get(f"/api/dataset/{ids['g1']}/flux",
                    params={"source": "mon:tey_r"}).json()
    for i, v in enumerate(j2["flux"]):
        assert v == pytest.approx(0.25 + i / 100, rel=1e-5)


def test_flux_mon_unknown_name_lists_available(mon_web):
    client, ids, raw = mon_web
    r = client.get(f"/api/dataset/{ids['g2']}/flux",
                   params={"source": "mon:nope"})
    assert r.status_code == 422
    det = r.json()["detail"]
    assert "nope" in det and "i0" in det and "available" in det


def test_flux_mon_empty_name_refused(mon_web):
    client, ids, raw = mon_web
    r = client.get(f"/api/dataset/{ids['g2']}/flux",
                   params={"source": "mon:"})
    assert r.status_code == 422


# --------------------------------------------------------------------------- #
# viewer level: the curve itself (short tails, unknown names)
# --------------------------------------------------------------------------- #

def test_monitor_curve_pads_short_tail(tmp_path):
    p = _build(str(tmp_path / "short.nxs"), gen=2, n=60, mon_short=40)
    info = viewer.get_info(p)
    en, vals = viewer.nxs_monitor_curve(info, "i0")
    assert len(en) == 60 and len(vals) == 60
    assert vals[:40] == pytest.approx(1e5 + np.arange(40), rel=1e-6)
    assert np.isnan(vals[40:]).all()      # a gap, never a zero
    with pytest.raises(ValueError, match="no monitor"):
        viewer.nxs_monitor_curve(info, "nope")


# --------------------------------------------------------------------------- #
# /xasnorm: pointwise division, the edge step, gaps
# --------------------------------------------------------------------------- #

def test_xasnorm_mon_divides_pointwise(mon_web):
    client, ids, raw = mon_web
    sid = ids["g2"]
    q = {"xlo": "50", "xhi": "100"}
    xas = client.get(f"/api/dataset/{sid}/xas", params=q).json()
    r = client.get(f"/api/dataset/{sid}/xasnorm",
                   params=dict(q, source="mon:i0"))
    assert r.status_code == 200
    j = r.json()
    assert j["source"] == "mon:i0"
    # flux on the XAS grid is the file's ramp (the grids coincide)
    for i, v in enumerate(j["flux"]):
        assert v == pytest.approx(1e5 + i, rel=1e-5)
    # every detector: normalized == raw / F(E), pointwise
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        raw_s = xas["intensities"][det]
        div = j["intensity_flux"][det]
        for i in range(len(div)):
            assert div[i] == pytest.approx(raw_s[i] / (1e5 + i), rel=1e-4)


def test_xasnorm_mon_edge_step(mon_web):
    client, ids, raw = mon_web
    p = raw / "g2.nxs"
    # give sdd3 a monotonic edge (a step at mid-span), constant across
    # channels - the ROI sum then carries the step shape
    with h5py.File(str(p), "r+") as f:
        en = f["entry1/data/en"][:]
        mid = 0.5 * (float(en[0]) + float(en[-1]))
        vals = np.where(en < mid, 100.0, 200.0)
        for grp in ("entry1/data/sdd3",
                    "entry1/instrument/fluorescence/sdd3"):
            ds = f[grp]
            ds[...] = np.repeat(vals[:, None], ds.shape[1], axis=1)
    j = client.get(f"/api/dataset/{ids['g2']}/xasnorm",
                   params={"xlo": "50", "xhi": "100",
                           "source": "mon:i0"}).json()
    assert j["coverage_warnings"] == []
    edge = j["intensity_edge"]["sdd3"]
    assert len(edge) == 60
    assert edge[0] == pytest.approx(0.0, abs=0.05)
    assert edge[-1] == pytest.approx(1.0, abs=0.05)
    div = j["intensity_flux"]["sdd3"]
    assert div[0] < div[-1]          # the step survives the division


def test_xasnorm_mon_jittered_en_axis_divides_as_written(mon_web):
    """The real gen1/2 en axes carry encoder jitter - inversions are
    normal (scan 263954 has 42). The monitor curve rides that very axis,
    so it must divide index-aligned and exactly as written: interpolating
    would mis-bracket the jittered grid and invent gaps (the bug that
    file exposed: 326 spurious nulls)."""
    client, ids, raw = mon_web
    jf = client.get(f"/api/dataset/{ids['jit']}/flux",
                    params={"source": "mon:i0"}).json()
    e = jf["energies"]
    assert any(e[i] < e[i - 1] for i in range(1, len(e))), \
        "the fixture's en axis must actually jitter"
    j = client.get(f"/api/dataset/{ids['jit']}/xasnorm",
                   params={"xlo": "50", "xhi": "100",
                           "source": "mon:i0"}).json()
    # no invented gaps, no coverage complaints
    assert all(v is not None for v in j["flux"])
    assert j["coverage_warnings"] == []
    # the normalized flux column is the monitor exactly as written
    assert j["flux"] == jf["flux"]
    div = j["intensity_flux"]["sdd1"]
    assert all(v is not None for v in div)
    xas = client.get(f"/api/dataset/{ids['jit']}/xas",
                     params={"xlo": "50", "xhi": "100"}).json()
    for i in range(len(div)):
        assert div[i] == pytest.approx(
            xas["intensities"]["sdd1"][i] / jf["flux"][i], rel=1e-4)


def test_xasnorm_mon_nonpositive_is_a_gap(mon_web):
    client, ids, raw = mon_web
    p = raw / "g2.nxs"
    with h5py.File(str(p), "r+") as f:
        ds = f["entry1/data/i0"]
        a = ds[...]
        a[:10] = 0.0
        ds[...] = a
    q = {"xlo": "50", "xhi": "100", "source": "mon:i0"}
    # /flux serves them as written: zeros, not gaps
    jf = client.get(f"/api/dataset/{ids['g2']}/flux",
                    params={"source": "mon:i0"}).json()
    assert jf["flux"][:10] == [0.0] * 10
    assert jf["n_nan"] == 0
    # /xasnorm: the flux column keeps the zeros (they are what the file
    # recorded - honest, never a silent gap fill); the division refuses
    # non-positive flux, so the normalized series gap there instead
    j = client.get(f"/api/dataset/{ids['g2']}/xasnorm", params=q).json()
    assert j["flux"][:10] == [0.0] * 10
    assert all(v is not None for v in j["flux"][12:])
    div = j["intensity_flux"]["sdd1"]
    assert all(v is None for v in div[:10])
    assert all(v is not None for v in div[12:])
    assert any("pre-edge" in w for w in j["coverage_warnings"])
    # an all-zero monitor is refused, not divided into nonsense
    with h5py.File(str(p), "r+") as f:
        ds = f["entry1/data/i0"]
        ds[...] = np.zeros_like(ds[...])
    r2 = client.get(f"/api/dataset/{ids['g2']}/xasnorm", params=q)
    assert r2.status_code == 422
    assert "no usable" in r2.json()["detail"]


# --------------------------------------------------------------------------- #
# the gen3-only flux paths stay refused for gen1/2 scans
# --------------------------------------------------------------------------- #

def test_gen3_flux_paths_stay_refused_for_nxs(mon_web):
    client, ids, raw = mon_web
    sid = ids["g2"]
    r = client.get(f"/api/dataset/{sid}/xasnorm",
                   params={"source": "inline:1"})
    assert r.status_code == 422
    assert "monitor" in r.json()["detail"]
    r = client.get(f"/api/dataset/{sid}/flux",
                   params={"method": "i0_inline"})
    assert r.status_code == 422
    r = client.get(f"/api/dataset/{sid}/flux",
                   params={"source": "offline:1"})
    assert r.status_code == 422
    # no source at all: the honest "nothing chosen" response stays
    r = client.get(f"/api/dataset/{sid}/flux")
    assert r.status_code == 200
    assert r.json()["source"] == "none"


def test_xas_mons_is_the_synthesis_line():
    # the normalized view's monitor strip (mon_flux/mon_edge) draws the
    # same six XAS counters synthesis pools and the raw view's strip
    # filters to - engineering telemetry (aux/temp/clock) stays out. The
    # two lists must not drift apart
    assert web._XAS_MONS == nxssample._MONS