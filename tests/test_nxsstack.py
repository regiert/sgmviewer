"""GEN12_PLAN phase G1: viewing Gen 1/2 ``.nxs`` stacks.

Covers the chunked slice reader (:mod:`sgmviewer.nxsstack`), the viewer's
nxs XAS branch (measured energies, per-detector ROI sums, emission-axis
calibration override, monitors passthrough, truncation prefix, honest
refusals) and the web integration (``/xas`` + ``/info`` serve nxs stacks;
gen3-only features answer with honest 422s).

Value assertions are independent of the code under test: the synthetic
stacks carry ``value = row + channel`` ramps, and the expected ROI sums
are computed from the emission axis (10 eV/ch from ch0) by hand.
"""

import json
import os
import sqlite3

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, nxsread, scanner, viewer, web
from sgmviewer.nxsstack import CHUNK, NxsStack, NxsStackError, iter_chunks


# --------------------------------------------------------------------------- #
# builder: cscan-style stack with *known* data (ramps, not zeros)
# --------------------------------------------------------------------------- #

def _build(path, gen=2, n=100, nch=16, en_lo=520.0, en_hi=570.0,
           sdd_short=None, mon_short=None, deep_mons=False,
           sdd_in_data=True, command=None, jitter_en=False, grid=False,
           yjit=False, hexgrid=False):
    """Synthetic gen1/gen2 stack (or, with ``grid``, cmesh raster),
    archive-verified layout (GEN12_PLAN §0).

    gen2: float32 sdd in data/ *and* fluorescence/, i0/pd/tey + a nominal
    10 eV/ch emission axis. gen1: int32 sdd (fluorescence-only when
    ``sdd_in_data=False``), io_r in data/, and - with ``deep_mons`` - the
    writer variant that keeps pd1_r/tey_r two levels down
    (instrument/<group>/<name>). ``command=""`` exercises the inferred
    classification; ``jitter_en`` makes the en axis non-monotonic, as the
    live encoder does. ``grid`` writes a cmesh fly-raster instead: no en
    axis, ``data/xp``/``data/yp`` positioner axes (n a perfect square,
    slight per-row x drift like the real continuous raster); ``yjit``
    makes the pass axis wobble within each pass, as a real encoder does.
    ``hexgrid`` writes a gen1 hexapod cmesh: no ``data/xp``/``data/yp`` at
    all, the scan axes live in ``sample/positioner/hex_xp``/``hex_yp`` (the
    commanded frame), and data/ keeps a constant ``en`` axis as the real
    file does.
    """
    dt = np.float32 if gen >= 2 else np.int32
    cmd = command if command is not None else (
        "cmesh hex_xp -1 1 10 hex_yp -1 1 10 60" if hexgrid else
        ("cmesh xp -1 1 10 yp -1 1 10 60" if grid else
         (f"cscan en {en_lo:.0f} {en_hi:.0f} 60" if gen >= 2
          else f"cscan en {en_lo:.0f} {en_hi:.0f} 30 0")))
    with h5py.File(path, "w", libver="latest") as f:
        f.attrs["NX_class"] = "NXroot"
        e = f.create_group("entry1")
        e.create_dataset("command", data=cmd)
        e.create_dataset("user", data="tester")
        e.create_dataset("start_time",
                         data="2022-02-03T12:01:51-06:00" if gen >= 2
                         else "2017-05-11T21:57:42-06:00")
        smp = e.create_group("sample")
        smp.create_dataset("description", data="calibrant")
        d = e.create_group("data")
        if hexgrid:
            # gen1 hexapod cmesh: data/ has no xp/yp; the scan axes are
            # sample/positioner/hex_xp/hex_yp (the commanded frame).
            nx = int(round(n ** 0.5))
            i = np.arange(n)
            row, col = i // nx, i % nx
            hx = -1.0 + col * (2.0 / (nx - 1)) + row * 0.001
            hy = -1.0 + row * (2.0 / (nx - 1))
            pos = smp.create_group("positioner")
            pos.create_dataset("hex_xp", data=hx.astype(np.float32))
            pos.create_dataset("hex_yp", data=hy.astype(np.float32))
            d.create_dataset("en", data=np.full(n, en_lo,
                                                dtype=np.float32))
        elif grid:
            nx = int(round(n ** 0.5))
            i = np.arange(n)
            row, col = i // nx, i % nx
            xp = -1.0 + col * (2.0 / (nx - 1)) + row * 0.001
            yp = -1.0 + row * (2.0 / (nx - 1))
            if yjit:
                # the pass axis wobbles within each pass (one scan:
                # ~2e-4 mm bulk around each pass value, occasional larger
                # encoder excursions forming a tail past 5x the median,
                # pass jumps ~2700x the bulk) - a spacing estimator that
                # looks at consecutive gaps naively reads the wobble or
                # its tail as the spacing
                rng = np.random.default_rng(11)
                yw = rng.uniform(-2e-4, 2e-4, n)
                k = len(yw[::7])
                yw[::7] += (rng.choice([-1.0, 1.0], k)
                            * rng.uniform(1e-3, 3e-3, k))
                yp = yp + yw
            d.create_dataset("xp", data=xp.astype(np.float32))
            d.create_dataset("yp", data=yp.astype(np.float32))
        else:
            en = np.linspace(en_lo, en_hi, n)
            if jitter_en:
                en = en + np.tile([0.0, 0.9, -0.9, 0.2], n // 4 + 1)[:n]
            d.create_dataset("en", data=en.astype(np.float32))
        inst = e.create_group("instrument")
        flu = inst.create_group("fluorescence")
        ns = n if sdd_short is None else sdd_short
        sdd = (np.arange(n)[:, None] + np.arange(nch)[None, :]).astype(dt)
        for k in ("sdd1", "sdd2", "sdd3", "sdd4"):
            flu.create_dataset(k, data=sdd[:ns])
            if sdd_in_data:
                d.create_dataset(k, data=sdd[:ns])
        # the live writer's short tails: monitors truncated to mon_short
        nm = n if mon_short is None else mon_short
        if gen >= 2:
            d.create_dataset("i0",
                             data=(1e5 + np.arange(nm)).astype(np.float32))
            d.create_dataset("pd",
                             data=(1e3 + np.arange(nm)).astype(np.float32))
            d.create_dataset("tey",
                             data=(0.5 + np.arange(nm) / 100
                                   ).astype(np.float32))
            em = (np.arange(nch) * 10.0).astype(np.float32)
            d.create_dataset("emission", data=em)
            flu.create_dataset("emission", data=em)
        else:
            d.create_dataset("io_r",
                             data=(1e4 + np.arange(nm)).astype(np.float32))
            if deep_mons:
                ab = inst.create_group("absorbed_beam")
                ab.create_dataset("pd1_r",
                                  data=(2e3 + np.arange(nm)).astype(np.float32))
                ab.create_dataset("tey_r",
                                  data=(0.25 + np.arange(nm) / 100
                                        ).astype(np.float32))
    return path


def _roi_expect(n, nch=16, lo=5, hi=11):
    """The ROI sum the viewer must serve: sum of channels [lo, hi) of the
    row+channel ramp - computed here, not with the code under test."""
    ramp = np.arange(n)[:, None] + np.arange(nch)[None, :]
    return ramp[:, lo:hi].sum(axis=1, dtype=np.float64)


# --------------------------------------------------------------------------- #
# nxsstack: chunked reads, anchoring, resolution
# --------------------------------------------------------------------------- #

def test_iter_chunks_covers_range():
    assert list(iter_chunks(0)) == []
    assert list(iter_chunks(5, 2)) == [(0, 2), (2, 4), (4, 5)]
    assert list(iter_chunks(10, 20)) == [(0, 10)]
    assert list(iter_chunks(10, 0)) == [(0, 1), (1, 2), (2, 3), (3, 4),
                                        (4, 5), (5, 6), (6, 7), (7, 8),
                                        (8, 9), (9, 10)]


def test_chunked_reads_equal_whole(tmp_path):
    p = _build(str(tmp_path / "g2.nxs"), gen=2)
    with NxsStack(p) as st:
        assert st.n_points == 100
        got = [st.read_det("sdd3", i0, i1)
               for i0, i1 in iter_chunks(100, 37)]      # 37 < CHUNK
        arr = np.concatenate(got, axis=0)
        with h5py.File(p) as f:
            whole = f["entry1"]["instrument"]["fluorescence"]["sdd3"][:]
        assert arr.shape == whole.shape
        assert np.array_equal(arr, whole)
        # monitors slice the same way
        mon = np.concatenate([st.read_mon("i0", i0, i1)
                              for i0, i1 in iter_chunks(100, 37)])
        assert mon.shape == (100,)
        assert mon[7] == pytest.approx(1e5 + 7)


def test_read_det_resolves_fluorescence_only(tmp_path):
    """gen1: detectors exist only in instrument/fluorescence/."""
    p = _build(str(tmp_path / "g1f.nxs"), gen=1, sdd_in_data=False)
    with NxsStack(p) as st:
        assert "sdd2" in st.detectors
        a = st.read_det("sdd2", 0, 50)
        assert a is not None and a.shape == (50, 16)
        assert a.dtype == np.int32
        assert np.array_equal(a, (np.arange(50)[:, None]
                                  + np.arange(16)[None, :]).astype(np.int32))


def test_truncated_file_serves_real_prefix(tmp_path):
    p = _build(str(tmp_path / "t.nxs"), gen=2, sdd_short=80)
    with NxsStack(p) as st:
        assert st.n_points == 100          # en anchors, not the short sdd
        a = st.read_det("sdd1", 0, 100)
        assert a is not None and a.shape[0] == 80   # clamped to the dataset
        assert st.read_det("sdd1", 80, 100) is None
        assert st.read_det("sdd1", 50, 200).shape[0] == 30
        assert st.read_mon("i0", 0, 100).shape == (100,)  # full-length mon
        assert st.read_mon("nope", 0, 10) is None


def test_en_axis_served_as_measured(tmp_path):
    """eemscan-style encoder jitter: the axis comes back as written,
    non-monotonic and all - callers address points by index."""
    p = _build(str(tmp_path / "e.nxs"), gen=2, jitter_en=True)
    with NxsStack(p) as st:
        en = st.en
        assert en is not None and len(en) == 100
        assert not np.all(np.diff(en) > 0)
        with h5py.File(p) as f:
            assert np.allclose(en, f["entry1"]["data"]["en"][:])


def test_gen1_monitors_two_levels_deep(tmp_path):
    """gen1 writer variant: pd1_r/tey_r live under instrument/<group>/,
    below nxsread's data/-only monitor scan."""
    p = _build(str(tmp_path / "g1.nxs"), gen=1, deep_mons=True)
    with NxsStack(p) as st:
        mons = st.monitors
        assert "io_r" in mons                       # data/
        assert "pd1_r" in mons and "tey_r" in mons  # depth 2
        assert len(mons) == len(set(mons))          # no duplicates
        v = st.read_mon("pd1_r", 0, 100)
        assert v is not None and len(v) == 100
        assert v[5] == pytest.approx(2005.0)


def test_corrupt_file_raises_nxsstackerror(tmp_path):
    p = tmp_path / "bad.nxs"
    p.write_bytes(b"junk" * 100)
    with pytest.raises(NxsStackError):
        NxsStack(str(p))


def test_no_entry_raises_nxsstackerror(tmp_path):
    p = str(tmp_path / "empty.nxs")
    with h5py.File(p, "w") as f:
        f.attrs["NX_class"] = "NXroot"
    with pytest.raises(NxsStackError):
        NxsStack(p)


# --------------------------------------------------------------------------- #
# viewer: the nxs XAS branch
# --------------------------------------------------------------------------- #

def test_get_xas_nxs_roi_sums_and_energies(tmp_path):
    p = _build(str(tmp_path / "x.nxs"), gen=2)
    info = viewer.get_info(p)
    assert info.source == "nxs"
    res = viewer.get_xas(info, xrf_roi=(50.0, 100.0))
    # the file's emission axis (10 eV/ch from ch0) sets the channels
    assert res["calibration"]["sdd3"]["channels"] == (5, 11)
    assert res["has_mcc"] is False
    assert res["source"] == "nxs"
    assert res["n_points"] == 0
    assert res["truncated"] is False
    assert len(res["energies"]) == 100
    assert res["energies"][0] == pytest.approx(520.0)
    assert res["energies"][-1] == pytest.approx(570.0)
    want = _roi_expect(100)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        assert np.allclose(res["intensities"][det], want)
    # monitors ride along as written
    assert res["monitors"]["i0"][3] == pytest.approx(1e5 + 3)
    assert res["monitors"]["pd"][0] == pytest.approx(1e3)


def test_get_xas_nxs_gen1_fallback_profile(tmp_path, monkeypatch):
    """No emission axis (gen1): calibration_for's generic fallback
    (10 eV/ch, 0 eV) - the nominal MCA_EM grid - decides the channels."""
    p = _build(str(tmp_path / "g1.nxs"), gen=1, sdd_in_data=False)
    monkeypatch.setattr(viewer, "_tracking", None)
    monkeypatch.setattr(viewer, "load_calibration", lambda: {})
    info = viewer.get_info(p)
    res = viewer.get_xas(info, xrf_roi=(50.0, 100.0))
    assert res["calibration"]["sdd1"]["gain"] == pytest.approx(10.0)
    assert res["calibration"]["sdd1"]["channels"] == (5, 11)
    assert np.allclose(res["intensities"]["sdd1"], _roi_expect(100))
    assert "io_r" in res["monitors"]


def test_get_xas_nxs_truncated_prefix(tmp_path):
    p = _build(str(tmp_path / "t.nxs"), gen=2, sdd_short=80)
    info = viewer.get_info(p)
    res = viewer.get_xas(info, xrf_roi=(50.0, 100.0))
    assert res["truncated"] is True
    assert len(res["energies"]) == 80
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        assert len(res["intensities"][det]) == 80
    assert any("truncated" in n for n in res.get("notes", []))


def test_get_xas_nxs_monitors_aligned(tmp_path):
    """The live writer's short tails: a truncated monitor counter pads to
    the served energies with nulls - gaps, never zeros, and never a series
    shorter than the plot it rides on (the XAS panel's monitor strip)."""
    p = _build(str(tmp_path / "m.nxs"), gen=2, mon_short=60)
    info = viewer.get_info(p)
    res = viewer.get_xas(info, xrf_roi=(50.0, 100.0))
    for m, first in (("i0", 1e5), ("pd", 1e3), ("tey", 0.5)):
        ser = res["monitors"][m]
        assert len(ser) == len(res["energies"])
        assert ser[0] == pytest.approx(first)
        assert ser[59] is not None
        assert ser[60] is None and ser[-1] is None


def test_get_xas_nxs_refuses_spatial_features(tmp_path):
    """Single-spot scans: no raster to mask, cluster or stream-shift -
    an honest refusal, never a silently-ignored parameter."""
    p = _build(str(tmp_path / "x.nxs"), gen=2)
    info = viewer.get_info(p)
    for kw in ({"map_roi": (0.0, 1.0, 0.0, 1.0)},
               {"map_poly": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]},
               {"energy_roi": (530.0, 540.0)},
               {"shift_dets": ["sdd1"]},
               {"cluster_mask": np.ones((1, 1), dtype=bool)}):
        with pytest.raises(viewer.UnsupportedScan):
            viewer.get_xas(info, **kw)


def test_get_xas_nxs_without_detectors(tmp_path):
    p = str(tmp_path / "nd.nxs")
    with h5py.File(p, "w") as f:
        e = f.create_group("entry1")
        e.create_dataset("command", data="cscan en 520 570 60")
        d = e.create_group("data")
        d.create_dataset("en", data=np.linspace(520, 570, 50))
    info = viewer.get_info(p)
    assert info.detectors == []
    with pytest.raises(viewer.UnsupportedScan):
        viewer.get_xas(info)


def test_get_xas_nxs_cache_keyed_by_roi(tmp_path):
    p = _build(str(tmp_path / "x.nxs"), gen=2)
    info = viewer.get_info(p)
    a = viewer.get_xas(info, xrf_roi=(50.0, 100.0))
    b = viewer.get_xas(info, xrf_roi=(50.0, 100.0))
    assert a is b                       # cached: same object
    c = viewer.get_xas(info, xrf_roi=(60.0, 100.0))
    assert c is not a
    assert c["calibration"]["sdd3"]["channels"] == (6, 11)


def test_xas_payload_nxs_is_json_safe(tmp_path):
    p = _build(str(tmp_path / "x.nxs"), gen=2)
    info = viewer.get_info(p)
    pay = viewer.xas_payload(
        viewer.get_xas(info, xrf_roi=(50.0, 100.0)))
    json.dumps(pay)                     # must not raise
    assert not any(k.startswith("_") for k in pay)
    assert pay["source"] == "nxs"
    assert isinstance(pay["monitors"]["i0"], list)


# --------------------------------------------------------------------------- #
# command-less classification (nxsread fallback)
# --------------------------------------------------------------------------- #

def test_commandless_stack_is_inferred(tmp_path):
    p = _build(str(tmp_path / "nc.nxs"), gen=2, command="")
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["inferred"] is True
    assert ent["kind"] == "stack" and ent["lims_type"] == "XAS"
    info = viewer.get_info(p)
    assert info.kind == "stack"
    assert any("inferred" in n for n in info.notes)


def test_commandless_wide_scan_is_inferred_eems(tmp_path):
    p = _build(str(tmp_path / "nce.nxs"), gen=2, command="",
               en_lo=270.0, en_hi=2000.0)
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["inferred"] is True
    assert ent["lims_type"] == "EEMs"


# --------------------------------------------------------------------------- #
# web integration
# --------------------------------------------------------------------------- #

@pytest.fixture
def g12_client(tmp_path):
    """Catalogue of one gen12 project with a single gen2 cscan."""
    root = tmp_path / "data"
    raw = root / "prjTEST00001" / "raw"
    os.makedirs(raw)
    # 256 channels like the real SDDs: the peak engine's design matrix is
    # sized for them
    _build(str(raw / "2022-02-03t12-01-51-0600.nxs"), gen=2, nch=256)
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    nxsread.clear_cache()
    client = TestClient(web.app, raise_server_exceptions=False)
    yield client, db
    web.STATE.clear()
    web.STATE.update(saved)
    nxsread.clear_cache()


def _sid(db):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT id FROM scans ORDER BY id "
                           "LIMIT 1").fetchone()[0]
    finally:
        con.close()


def test_gen12_xas_endpoint_serves_the_stack(g12_client):
    client, db = g12_client
    r = client.get(f"/api/dataset/{_sid(db)}/xas?xlo=50&xhi=100")
    assert r.status_code == 200
    j = r.json()
    assert j["source"] == "nxs"
    assert j["has_mcc"] is False
    assert len(j["energies"]) == 100
    assert j["energies"][0] == pytest.approx(520.0, abs=0.5)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        assert len(j["intensities"][det]) == 100
    assert {"i0", "pd", "tey"} <= set(j["monitors"])
    assert j["calibration"]["sdd3"]["channels"] == [5, 11]
    assert j["n_points"] == 0
    assert j["truncated"] is False


def test_gen12_info_reports_source(g12_client):
    client, db = g12_client
    r = client.get(f"/api/dataset/{_sid(db)}/info")
    assert r.status_code == 200
    assert r.json()["source"] == "nxs"


def test_gen12_info_carries_the_project(g12_client):
    client, db = g12_client
    r = client.get(f"/api/dataset/{_sid(db)}/info")
    assert r.status_code == 200
    # the header crumb/title, the prev/next nav and the norm/standards
    # links all read this: the gen1/2 archive has no h5 scan_metadata
    # (gen3's source), so the catalogue row is - in the payload's
    # prefix-stripped convention
    assert r.json()["project"] == "TEST00001"


def test_gen12_info_carries_the_catalogue_key_verbatim(g12_client):
    client, db = g12_client
    r = client.get(f"/api/dataset/{_sid(db)}/info")
    assert r.status_code == 200
    # catalog-relative links (project page, normalization, standards,
    # prev/next) address the project by the catalogue key VERBATIM: user-
    # mode folders carry no "prj" prefix and h5 metadata can disagree
    # with the folder name, so the payload carries both spellings
    assert r.json()["catalog_project"] == "prjTEST00001"


@pytest.mark.parametrize("path", [
    "/cluster", "/summary?det=sdd3", "/xasnorm",
    "/element_guess", "/calibration", "/calibration/auto", "/sddgeom",
    "/map?det=sdd3", "/linexas", "/fitspectrum",
])
def test_gen12_gen3_features_answer_honest_422(g12_client, path):
    client, db = g12_client
    r = client.get(f"/api/dataset/{_sid(db)}{path}")
    assert r.status_code == 422, path
    assert "gen1/2" in r.json()["detail"]


def test_gen12_flux_default_ok_source_422(g12_client):
    client, db = g12_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/flux")     # nothing chosen: DB-only
    assert r.status_code == 200
    assert r.json()["source"] == "none"
    r = client.get(f"/api/dataset/{sid}/flux?source=inline:1")
    assert r.status_code == 422
    assert "gen1/2" in r.json()["detail"]


# --------------------------------------------------------------------------- #
# G1b: the XRF spectrum (/xrftot), the peak report and the Σ slider's
# measured energies
# --------------------------------------------------------------------------- #

def _ramp_sum(rows, nch=256):
    """Channel-wise sum of builder ramp rows (value = row + channel),
    computed here - never with the code under test."""
    ramp = np.asarray(rows, dtype=float)[:, None] + np.arange(nch)[None, :]
    return ramp.sum(axis=0, dtype=np.float64)


def _jittered_en(n=100):
    """The builder's en axis, recomputed independently (it jitters)."""
    en = np.linspace(520.0, 570.0, n)
    return (en + np.tile([0.0, 0.9, -0.9, 0.2], n // 4 + 1)[:n]
            ).astype(np.float32)


def test_xrf_sum_nxs_full_window(tmp_path):
    p = _build(str(tmp_path / "xf.nxs"), gen=2, n=100, nch=256)
    info = viewer.get_info(p)
    assert info.source == "nxs" and info.kind == "stack"
    pay = viewer.get_xrf_sum(info, "sdd3")
    assert pay["detector"] == "sdd3"
    assert pay["n"] == 100
    assert np.allclose(pay["data"], _ramp_sum(range(100)))
    # the gen2 emission axis wins over the generic fallback: 10 eV/ch
    # from ch0 - the same scale the XAS curve is calibrated on
    assert np.allclose(pay["energy"], np.arange(256) * 10.0)
    assert pay["ev"] is None and pay["excitation"] is None


def test_xrf_sum_nxs_window_is_a_value_mask(tmp_path):
    # the encoder's jitter makes en non-monotonic: the window must select
    # by *value*, and the selection comes out non-contiguous (rows
    # 49, 51, 52, 54 for this window) - an index-range implementation
    # would serve a different sum
    p = _build(str(tmp_path / "xj.nxs"), gen=2, n=100, nch=256,
               jitter_en=True)
    info = viewer.get_info(p)
    en = _jittered_en(100)
    rows = np.nonzero((en >= 545.0 - 1e-9) & (en <= 547.0 + 1e-9))[0]
    assert rows.tolist() == [49, 51, 52, 54]
    pay = viewer.get_xrf_sum(info, "sdd3", energy_roi=(545.0, 547.0))
    assert pay["n"] == 4
    assert np.allclose(pay["data"], _ramp_sum(rows))


def test_xrf_sum_nxs_empty_window_raises(tmp_path):
    p = _build(str(tmp_path / "xe.nxs"), gen=2, n=100, nch=256)
    info = viewer.get_info(p)
    with pytest.raises(viewer.UnsupportedScan, match="no data"):
        viewer.get_xrf_sum(info, "sdd3", energy_roi=(10.0, 20.0))


def test_xrf_sum_nxs_cache_and_window_keys(tmp_path):
    p = _build(str(tmp_path / "xc.nxs"), gen=2, n=100, nch=256)
    info = viewer.get_info(p)
    a = viewer.get_xrf_sum(info, "sdd3")
    assert viewer.get_xrf_sum(info, "sdd3") is a      # cached payload
    b = viewer.get_xrf_sum(info, "sdd3", energy_roi=(530.0, 540.0))
    assert b is not a
    en = np.linspace(520.0, 570.0, 100)
    rows = np.nonzero((en >= 530.0 - 1e-9) & (en <= 540.0 + 1e-9))[0]
    assert b["n"] == len(rows) == 20
    assert np.allclose(b["data"], _ramp_sum(rows))
    c = viewer.get_xrf_sum(info, "sdd4")              # other detector
    assert c is not a                                 # separate cache key
    assert np.allclose(c["data"], a["data"])          # same ramp shape


def test_xrf_sum_nxs_rejects_spatial_params(tmp_path):
    p = _build(str(tmp_path / "xs.nxs"), gen=2, n=100, nch=256)
    info = viewer.get_info(p)
    # stacks point at the Σ window; the message stays kind-aware (G2)
    with pytest.raises(viewer.UnsupportedScan, match="energy_roi"):
        viewer.get_xrf_sum(info, "sdd3", map_roi=(0.0, 1.0, 0.0, 1.0))
    with pytest.raises(viewer.UnsupportedScan, match="energy_roi"):
        viewer.get_xrf_sum(info, "sdd3", ev=540.0)


# --------------------------------------------------------------------------- #
# the XRF heatmap (/xrfheat): the stack's excitation x emission matrix
# --------------------------------------------------------------------------- #

def test_xrf_heatmap_nxs_full_window(tmp_path):
    # one spectrum per measured row, one column per measured energy: the
    # builder's 100 rows span 520-570 eV
    p = _build(str(tmp_path / "xh.nxs"), gen=2, n=100, nch=256)
    info = viewer.get_info(p)
    out = viewer.get_xrf_heatmap_nxs(info, "sdd3")
    assert out["detector"] == "sdd3" and out["n_rows"] == 100
    z = out["intensity"]
    assert z.shape == (100, 256)
    # the builder's ramp: row i carries value i + channel (hand-checked)
    for i in (0, 37, 99):
        np.testing.assert_allclose(z[i], i + np.arange(256))
    # the columns sit at the measured energies; the emission axis is the
    # file's nominal 10 eV/ch scale, as the spectrum sum's is
    np.testing.assert_allclose(out["excitation"], np.linspace(520.0, 570.0, 100))
    np.testing.assert_allclose(out["energy"], np.arange(256) * 10.0)


def test_xrf_heatmap_nxs_window_is_a_value_mask(tmp_path):
    # the jittered axis: rows select by *value* (non-contiguous: rows
    # 49, 51, 52, 54); each owns a column at its own measured energy
    # (sorted), so the uneven spacing leaves no empty column
    p = _build(str(tmp_path / "xhj.nxs"), gen=2, n=100, nch=256,
               jitter_en=True)
    info = viewer.get_info(p)
    en = _jittered_en(100)
    rows = np.nonzero((en >= 545.0 - 1e-9) & (en <= 547.0 + 1e-9))[0]
    assert rows.tolist() == [49, 51, 52, 54]
    out = viewer.get_xrf_heatmap_nxs(info, "sdd3",
                                     energy_roi=(545.0, 547.0))
    assert out["n_rows"] == 4
    z = out["intensity"]
    assert z.shape == (4, 256)
    order = np.argsort(en[rows])
    np.testing.assert_allclose(out["excitation"], en[rows][order])
    assert np.isfinite(z).all()
    for k, r in enumerate(rows[order]):
        np.testing.assert_allclose(z[k], r + np.arange(256))


def test_xrf_heatmap_nxs_empty_window_raises(tmp_path):
    p = _build(str(tmp_path / "xhe.nxs"), gen=2, n=100, nch=256)
    info = viewer.get_info(p)
    with pytest.raises(viewer.UnsupportedScan, match="no data"):
        viewer.get_xrf_heatmap_nxs(info, "sdd3", energy_roi=(10.0, 20.0))


def test_xrf_heatmap_nxs_rejects_non_stack(tmp_path):
    # a cmesh fly-raster's excitation is fixed: no axis to plot
    p = _build(str(tmp_path / "xhm.nxs"), gen=2, n=100, nch=256,
               grid=True)
    info = viewer.get_info(p)
    assert info.kind == "map"
    with pytest.raises(viewer.UnsupportedScan, match="needs a stack"):
        viewer.get_xrf_heatmap_nxs(info, "sdd3")


def test_xrf_heatmap_nxs_cache_and_keys(tmp_path):
    p = _build(str(tmp_path / "xhc.nxs"), gen=2, n=100, nch=256)
    info = viewer.get_info(p)
    a = viewer.get_xrf_heatmap_nxs(info, "sdd3")
    assert viewer.get_xrf_heatmap_nxs(info, "sdd3") is a   # cached payload
    b = viewer.get_xrf_heatmap_nxs(info, "sdd3",
                                   energy_roi=(530.0, 540.0))
    assert b is not a and b["n_rows"] == 20
    c = viewer.get_xrf_heatmap_nxs(info, "sdd4")           # other detector
    assert c is not a
    np.testing.assert_allclose(c["intensity"], a["intensity"])


def test_gen12_xrfheat_endpoint_serves_matrix(g12_client):
    client, db = g12_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/xrfheat")
    assert r.status_code == 200
    # the wire format: [height, width] float32 rows, then the height
    # excitation column centres as float64, + the axis headers
    assert r.headers["x-heat-width"] == "256"
    assert r.headers["x-heat-height"] == "100"
    assert r.headers["x-heat-rows"] == "100"
    assert len(r.content) == 100 * 256 * 4 + 100 * 8
    exc = np.frombuffer(r.content[100 * 256 * 4:], dtype="<f8")
    np.testing.assert_allclose(exc, np.linspace(520.0, 570.0, 100))
    energy = json.loads(r.headers["x-heat-energy"])
    assert len(energy) == 256 and energy[1] == pytest.approx(10.0)
    z = np.frombuffer(r.content[:100 * 256 * 4],
                      dtype="<f4").reshape(100, 256)
    np.testing.assert_allclose(z[37], 37 + np.arange(256), rtol=1e-6)
    # spatial params are refusals on gen1/2 (the Σ window is the only axis)
    r = client.get(f"/api/dataset/{sid}/xrfheat?mroi=0,1,0,1")
    assert r.status_code == 422
    assert "map region" in r.json()["detail"]


def test_gen12_xrfheat_serves_every_sdd(g12_client):
    # the heatmap view draws one matrix per SDD (the four-detector grid):
    # every detector of the stack serves its own matrix, labelled as such
    client, db = g12_client
    sid = _sid(db)
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        r = client.get(f"/api/dataset/{sid}/xrfheat?det={det}")
        assert r.status_code == 200, det
        assert r.headers["x-heat-detector"] == det
        z = np.frombuffer(r.content[:100 * 256 * 4],
                          dtype="<f4").reshape(100, 256)
        # the builder's ramp, per detector (hand-checked at row 37)
        np.testing.assert_allclose(z[37], 37 + np.arange(256), rtol=1e-6)


def test_guess_spectrum_nxs_nearest_energy(tmp_path):
    p = _build(str(tmp_path / "gs.nxs"), gen=2, n=100, nch=256,
               jitter_en=True)
    info = viewer.get_info(p)
    en = _jittered_en(100)
    spec = viewer._guess_spectrum(info, "sdd2", float(en[30]))
    assert spec is not None
    assert np.allclose(spec, (30 + np.arange(256)).astype(np.float64))
    mid = viewer._guess_spectrum(info, "sdd2", None)   # no ev: the middle
    assert np.allclose(mid, (50 + np.arange(256)).astype(np.float64))


def test_peak_report_nxs(tmp_path):
    p = _build(str(tmp_path / "pk.nxs"), gen=2, n=100, nch=256)
    info = viewer.get_info(p)
    r = viewer.peak_report(info)
    assert r["detector"] in ("sdd1", "sdd2", "sdd3", "sdd4")
    for k in ("peaks", "elements", "unassigned", "n_peaks"):
        assert k in r
    # the assignment rides the file's nominal emission scale (10 eV/ch):
    # every reported peak energy sits on that grid
    for pk in r["peaks"]:
        assert pk["energy"] == pytest.approx(10.0 * pk["channel"], abs=0.05)


def test_info_nxs_completed_energies(tmp_path):
    # the Σ slider rides completed_energies: the *measured* axis, jitter
    # and all - never a nominal grid
    p = _build(str(tmp_path / "ce.nxs"), gen=2, n=100, jitter_en=True)
    info = viewer.get_info(p)
    ce = info.completed_energies
    assert len(ce) == 100
    assert ce == [round(float(v), 3) for v in _jittered_en(100)]
    assert ce != sorted(ce)          # the non-monotonicity stays honest


def test_gen12_xrftot_endpoint_serves_spectrum(g12_client):
    client, db = g12_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/xrftot?det=sdd3")
    assert r.status_code == 200
    j = r.json()
    assert j["detector"] == "sdd3" and j["n"] == 100
    assert len(j["data"]) == 256
    assert np.allclose(j["energy"], np.arange(256) * 10.0)


def test_gen12_xrftot_window_and_refusals(g12_client):
    client, db = g12_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/xrftot?det=sdd3&eroi=535,545")
    assert r.status_code == 200
    assert r.json()["n"] == 20        # fixture en: 20 rows in the window
    for q in ("mroi=0,1,0,1", "ev=540", "cl=1"):
        r = client.get(f"/api/dataset/{sid}/xrftot?det=sdd3&{q}")
        assert r.status_code == 422, q
        assert "gen1/2" in r.json()["detail"]
    r = client.get(f"/api/dataset/{sid}/xrftot?det=nope")
    assert r.status_code == 404


def test_gen12_peaks_endpoint_serves(g12_client):
    client, db = g12_client
    r = client.get(f"/api/dataset/{_sid(db)}/peaks?det=sdd1")
    assert r.status_code == 200
    j = r.json()
    assert j["detector"] == "sdd1"
    assert "peaks" in j and "elements" in j


def test_gen12_info_carries_measured_energies(g12_client):
    client, db = g12_client
    r = client.get(f"/api/dataset/{_sid(db)}/info")
    assert r.status_code == 200
    ce = r.json()["completed_energies"]
    assert len(ce) == 100
    assert ce[0] == pytest.approx(520.0, abs=0.01)


# --------------------------------------------------------------------------- #
# G2: cmesh maps - the binned ROI grid and the per-point spectrum inspector
# --------------------------------------------------------------------------- #

def _map_positions(n):
    """The builder's cmesh positions, recomputed independently here - the
    same float32 round-trip the file stores, so points sitting exactly on
    a bin edge land in the same bin on both sides."""
    nx = int(round(n ** 0.5))
    i = np.arange(n)
    row, col = i // nx, i % nx
    xp = -1.0 + col * (2.0 / (nx - 1)) + row * 0.001
    yp = -1.0 + row * (2.0 / (nx - 1))
    return (xp.astype(np.float32).astype(np.float64),
            yp.astype(np.float32).astype(np.float64))


def _map_roi_channels():
    """The default XRF ROI in channels on the fixture's 10 eV/ch emission
    axis - computed here, not with the code under test."""
    lo = int(np.floor((viewer.O_KA_EV - 50.0) / 10.0))
    hi = int(np.ceil((viewer.O_KA_EV + 50.0) / 10.0)) + 1
    return max(0, lo), max(0, min(hi, 256))


def _map_z(n):
    """Per-point ROI sums of the builder ramp (value = row + channel)."""
    lo, hi = _map_roi_channels()
    i = np.arange(n)
    return (hi - lo) * i + float(np.arange(lo, hi).sum())


def test_nxs_map_grid_values(tmp_path):
    p = _build(str(tmp_path / "m.nxs"), gen=2, n=100, nch=256, grid=True)
    info = viewer.get_info(p)
    assert info.source == "nxs" and info.kind == "map"
    out = viewer.get_nxs_map(info, "sdd3")
    grid, extent = out["grid"], out["extent"]
    ny, nx = grid.shape
    x0, x1, y0, y1 = extent
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    xp, yp = _map_positions(100)
    z = _map_z(100)
    # independent histogram2d: floor into bins, per-bin mean, row 0 = ymax.
    # The edge nudge is part of the binning contract (an edge belongs to the
    # bin that starts there), so it is shared, not reimplemented.
    ix = np.clip(np.floor((xp - x0) / dx + viewer._BIN_EPS).astype(int),
                 0, nx - 1)
    iy = np.clip(np.floor((yp - y0) / dy + viewer._BIN_EPS).astype(int),
                 0, ny - 1)
    flat = (ny - 1 - iy) * nx + ix
    exp = np.bincount(flat, weights=z, minlength=nx * ny).astype(np.float64)
    hits = np.bincount(flat, minlength=nx * ny)
    exp = np.where(hits > 0, exp / np.maximum(hits, 1), np.nan)
    exp = exp.reshape(ny, nx)
    assert np.all(np.isclose(grid.astype(np.float64), exp, rtol=1e-4,
                             equal_nan=True))
    assert np.isfinite(grid).sum() > 0
    assert out["channels"] == _map_roi_channels()
    assert out["energy"] is None          # a cmesh has no excitation axis


def test_nxs_map_cache_and_roi_keys(tmp_path):
    p = _build(str(tmp_path / "mc.nxs"), gen=2, n=100, nch=256, grid=True)
    info = viewer.get_info(p)
    a = viewer.get_nxs_map(info, "sdd3")
    assert viewer.get_nxs_map(info, "sdd3") is a          # cached payload
    b = viewer.get_nxs_map(info, "sdd3", xrf_roi=(530.0, 560.0))
    assert b is not a
    assert b["channels"] == (53, 57)     # 530/10 .. ceil(560/10)+1


def test_nxs_map_grid_fills_raster(tmp_path):
    """The served cmesh grid must read as a solid raster, not a scatter of
    dots: cells are sized at the acquisition-order spacing. The fixture's
    fast axis drifts (100 unique xp for 100 points), which used to read as
    infinite density and oversample the raster into ~256 bins of holes."""
    p = _build(str(tmp_path / "mf.nxs"), gen=2, n=100, nch=256, grid=True)
    info = viewer.get_info(p)
    out = viewer.get_nxs_map(info, "sdd3")
    grid = out["grid"]
    # 10x10 points at ~0.222 mm: near that grid, never the bin oversampling
    assert grid.shape[0] <= 16 and grid.shape[1] <= 16
    assert float(np.isfinite(grid).mean()) > 0.95


def test_nxs_map_grid_jittered_pass_axis(tmp_path):
    """A real wobbly-pass shape: the pass axis wobbles within each pass, so its
    positive consecutive gaps are mostly wobble (~1e-4) with rare pass
    jumps (~0.22). The spacing must come from the jumps, and the served
    grid must stay near the pass count - the wobble read as spacing
    oversampled y into 161 rows of holes on the real scan."""
    p = _build(str(tmp_path / "mj.nxs"), gen=2, n=100, nch=256, grid=True,
               yjit=True)
    info = viewer.get_info(p)
    out = viewer.get_nxs_map(info, "sdd3")
    grid = out["grid"]
    assert grid.shape[0] <= 16 and grid.shape[1] <= 16
    assert float(np.isfinite(grid).mean()) > 0.9


def test_native_steps_geometries():
    """The spacing estimator against the raster shapes the beamline has
    produced: a serpentine scan axis with a jittering pass axis (one
    map reverses every pass, so ~half its gaps are negative - the sign
    fractions cannot tell the axes apart, magnitudes can), exact pass
    repeats with a drifting scan axis (another), column-major order,
    and a single row."""
    rng = np.random.default_rng(7)
    # wobbling-pass case: serpentine scan axis + wobbling pass axis
    nx, ny = 40, 12
    xs, ys = [], []
    for r in range(ny):
        row = np.arange(nx) * (4.0 / nx)
        if r % 2:
            row = row[::-1]
        for c in range(nx):
            xs.append(row[c] + r * 0.001)
            ys.append(r * 0.5 + rng.uniform(-2e-4, 2e-4))
    sx, sy = viewer._native_steps(np.array(xs), np.array(ys))
    assert abs(sx - 0.1) < 0.005 and abs(sy - 0.5) < 0.01
    # drifting-axis case: exact pass repeats, drifting scan axis
    nx, ny = 30, 6
    xs, ys = [], []
    for r in range(ny):
        for c in range(nx):
            xs.append(c * 0.2 + r * 0.001)
            ys.append(r * 0.8)
    sx, sy = viewer._native_steps(np.array(xs), np.array(ys))
    assert abs(sx - 0.2) < 0.005 and abs(sy - 0.8) < 0.01
    # column-major: the pass axis is x, jittering
    xs, ys = [], []
    for c in range(40):
        for r in range(12):
            xs.append(c * 0.1 + rng.uniform(-2e-4, 2e-4))
            ys.append(r * 0.5)
    sx, sy = viewer._native_steps(np.array(xs), np.array(ys))
    assert abs(sx - 0.1) < 0.005 and abs(sy - 0.5) < 0.01
    # single row: no passes to find
    sx, sy = viewer._native_steps(np.arange(50) * 0.2, np.full(50, 0.5))
    assert abs(sx - 0.2) < 0.005 and sy is None


def test_grid_holes():
    """Fully-empty rows interleaved with occupied ones are the stripe
    signature of an oversampled axis; edge sparsity (a small sample in a
    large scan area) is not.  The two fractions localize the striped
    axis: row holes come from the y-binning, column holes from x."""
    g = np.full((10, 10), np.nan)
    g[2:8, 2:8] = 1.0
    assert viewer._grid_holes(g) == (0.0, 0.0)
    g = np.full((20, 20), np.nan)
    g[::2, 3:17] = 1.0                      # striped rows only
    row_h, col_h = viewer._grid_holes(g)
    assert row_h > 0.3 and col_h == 0.0
    g = np.full((20, 20), np.nan)
    g[3:17, ::2] = 1.0                      # striped columns only
    row_h, col_h = viewer._grid_holes(g)
    assert col_h > 0.3 and row_h == 0.0
    g = np.full((20, 20), np.nan)
    g[5:15, 5:15] = 1.0                     # sparse footprint: edges empty
    assert viewer._grid_holes(g) == (0.0, 0.0)


def test_nxs_map_safety_net_coarsens(tmp_path, monkeypatch):
    """Whatever the spacing estimate said, the served grid obeys the
    density contract: about one cell per point and no interleaved empty
    rows or columns.  Occupancy alone is not the signal - a genuinely
    sparse sample stays sparse at any resolution."""
    p = _build(str(tmp_path / "ms.nxs"), gen=2, n=100, nch=256, grid=True)
    real = viewer._native_steps
    monkeypatch.setattr(viewer, "_native_steps",
                        lambda x, y: tuple(s / 4.0 for s in real(x, y)))
    info = viewer.get_info(p)
    out = viewer.get_nxs_map(info, "sdd3")
    grid = out["grid"]
    assert grid.size <= 1.75 * 100 + 64        # 8x8 floor slack
    assert max(viewer._grid_holes(grid)) <= 0.3


def test_nxs_map_rejects_stack(tmp_path):
    p = _build(str(tmp_path / "s.nxs"), gen=2, nch=256)
    info = viewer.get_info(p)
    with pytest.raises(viewer.UnsupportedScan, match="xp/yp"):
        viewer.get_nxs_map(info, "sdd3")


def test_xy_falls_back_to_hexapod_positioner(tmp_path):
    # gen1 hexapod cmesh (2018 prj27G09259 shape): data/ holds no xp/yp,
    # the scan axes are sample/positioner/hex_xp/hex_yp. NxsStack.xy must
    # find them and hand them back as-is - the commanded frame, not
    # sign-flipped.
    p = _build(str(tmp_path / "hx.nxs"), gen=1, n=100, nch=16,
               hexgrid=True)
    with NxsStack(p) as st:
        xy = st.xy
        assert xy is not None
        xp, yp = xy
        assert xp.shape == (100,) and yp.shape == (100,)
        with h5py.File(p) as f:
            pos = f["entry1"]["sample"]["positioner"]
            assert np.allclose(xp, pos["hex_xp"][:])
            assert np.allclose(yp, pos["hex_yp"][:])


def test_xy_prefers_data_axes_over_hexapod(tmp_path):
    # data/xp/yp win over the hexapod positioner axes when both exist:
    # the fallback only fires for files data/ left positionless.
    p = _build(str(tmp_path / "both.nxs"), gen=2, n=100, nch=16,
               hexgrid=True)
    with h5py.File(p, "a") as f:
        d = f["entry1"]["data"]
        d.create_dataset("xp", data=np.full(100, 7.0, dtype=np.float32))
        d.create_dataset("yp", data=np.full(100, 8.0, dtype=np.float32))
    with NxsStack(p) as st:
        xp, yp = st.xy
        assert np.allclose(xp, 7.0)
        assert np.allclose(yp, 8.0)


def test_nxs_map_served_for_hexapod(tmp_path):
    # the hexapod cmesh map must serve identically to a data/xp raster:
    # same binning contract, same ROI channels, positions from the
    # positioner fallback.
    p = _build(str(tmp_path / "hxm.nxs"), gen=2, n=100, nch=256,
               hexgrid=True)
    info = viewer.get_info(p)
    assert info.source == "nxs" and info.kind == "map"
    out = viewer.get_nxs_map(info, "sdd3")
    grid, extent = out["grid"], out["extent"]
    ny, nx = grid.shape
    x0, x1, y0, y1 = extent
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    xp, yp = _map_positions(100)
    z = _map_z(100)
    ix = np.clip(np.floor((xp - x0) / dx + viewer._BIN_EPS).astype(int),
                 0, nx - 1)
    iy = np.clip(np.floor((yp - y0) / dy + viewer._BIN_EPS).astype(int),
                 0, ny - 1)
    flat = (ny - 1 - iy) * nx + ix
    exp = np.bincount(flat, weights=z, minlength=nx * ny).astype(np.float64)
    hits = np.bincount(flat, minlength=nx * ny)
    exp = np.where(hits > 0, exp / np.maximum(hits, 1), np.nan)
    exp = exp.reshape(ny, nx)
    assert np.all(np.isclose(grid.astype(np.float64), exp, rtol=1e-4,
                             equal_nan=True))
    assert out["channels"] == _map_roi_channels()


def test_nxs_point_hexapod(tmp_path):
    # the per-point inspector addresses the hexapod axes the same way
    p = _build(str(tmp_path / "hxp.nxs"), gen=2, n=100, nch=256,
               hexgrid=True)
    info = viewer.get_info(p)
    xp, yp = _map_positions(100)
    j = viewer.get_nxs_point(info, "sdd3", float(xp[42]) + 0.01,
                             float(yp[42]) - 0.02)
    assert j["index"] == 42
    assert j["x"] == pytest.approx(float(xp[42]), abs=1e-3)


def test_nxs_point_nearest_spectrum(tmp_path):
    p = _build(str(tmp_path / "mp.nxs"), gen=2, n=100, nch=256, grid=True)
    info = viewer.get_info(p)
    xp, yp = _map_positions(100)
    j = viewer.get_nxs_point(info, "sdd3", float(xp[42]) + 0.01,
                             float(yp[42]) - 0.02)
    assert j["index"] == 42
    assert j["x"] == pytest.approx(float(xp[42]), abs=1e-3)
    assert j["detector"] == "sdd3"
    ramp = np.arange(256, dtype=np.float64)
    assert np.allclose(j["spectrum"], 42 + ramp)
    assert j["distance_mm"] == pytest.approx(np.hypot(0.01, 0.02),
                                             abs=1e-3)
    lo, hi = _map_roi_channels()
    assert j["roi_sum"] == pytest.approx(float((42 + ramp)[lo:hi].sum()))


@pytest.fixture
def g12_map_client(tmp_path):
    """Catalogue of one gen12 project with a single gen2 cmesh raster."""
    root = tmp_path / "data"
    raw = root / "prjTEST00001" / "raw"
    os.makedirs(raw)
    _build(str(raw / "2023-12-08t12-05-36-0600.nxs"), gen=2, n=100,
           nch=256, grid=True)
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    nxsread.clear_cache()
    client = TestClient(web.app, raise_server_exceptions=False)
    yield client, db
    web.STATE.clear()
    web.STATE.update(saved)
    nxsread.clear_cache()


def test_gen12_map_endpoint_serves_grid(g12_map_client):
    client, db = g12_map_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/map?det=sdd3")
    assert r.status_code == 200
    w = int(r.headers["X-Grid-Width"])
    h = int(r.headers["X-Grid-Height"])
    assert w >= 8 and h >= 8
    assert len(r.content) == w * h * 4
    assert r.headers["X-Channels"] == json.dumps(list(_map_roi_channels()))
    assert r.headers.get("X-Xrf-Roi")        # _binary_grid prefixes X-
    vals = np.frombuffer(r.content, dtype="<f4")
    finite = vals[np.isfinite(vals)]
    assert finite.size and finite.min() > 0     # counts, never negatives


def test_gen12_map_refusals(g12_map_client):
    client, db = g12_map_client
    sid = _sid(db)
    for path in (f"/api/dataset/{sid}/map?det=sdd3&mode=fit",
                 f"/api/dataset/{sid}/map?det=mcc3"):
        r = client.get(path)
        assert r.status_code == 422, path
        assert "gen1/2" in r.json()["detail"]
    # the composite detector defaults to gen3's fluorescence unmix view,
    # which needs the era tables the gen1/2 archive does not carry - an
    # honest refusal naming what would work (the four combination views,
    # tested in test_gen12_map_composite_endpoint)
    r = client.get(f"/api/dataset/{sid}/map?det=composite")
    assert r.status_code == 422
    assert "era tables" in r.json()["detail"]
    r = client.get(f"/api/dataset/{sid}/map?det=nope")
    assert r.status_code == 404


def test_gen12_map_composite_endpoint(g12_map_client):
    """det=composite on a cmesh raster: every SDD's ROI map combined with
    one of the four views. The fixture's four SDDs are identical, so the
    sum view is exactly 4x a single detector's plane."""
    client, db = g12_map_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/map?det=composite&comp=sum")
    assert r.status_code == 200
    w = int(r.headers["X-Grid-Width"])
    h = int(r.headers["X-Grid-Height"])
    assert len(r.content) == w * h * 4
    comp = json.loads(r.headers["X-Composite"])
    assert comp["comp"] == "sum" and comp["n_detectors"] == 4
    assert comp["detectors"] == ["sdd1", "sdd2", "sdd3", "sdd4"]
    single = client.get(f"/api/dataset/{sid}/map?det=sdd3")
    assert single.status_code == 200
    cg = np.frombuffer(r.content, dtype="<f4").reshape(h, w)
    sg = np.frombuffer(single.content, dtype="<f4").reshape(h, w)
    assert np.all(np.isclose(cg, 4.0 * sg, rtol=1e-5, equal_nan=True))
    # an unmix view still refuses (no era tables), whatever the detector
    r = client.get(f"/api/dataset/{sid}/map?det=composite&comp=xrf")
    assert r.status_code == 422
    assert "era tables" in r.json()["detail"]


def _grid_planes_for_windows(w, h, x0, x1, y0, y1, windows):
    """The expected RGB planes: each eV window -> integer channel span on
    the fixture's 10 eV/ch axis (floor(lo), ceil(hi)+1 - the convention
    test_nxs_map_cache_and_roi_keys pins), the per-point ramp sum over that
    span, then the same independent histogram-2d mean-per-bin as
    test_nxs_map_grid_values. Recomputed here, never with the code under
    test."""
    xp, yp = _map_positions(100)
    dx, dy = (x1 - x0) / w, (y1 - y0) / h
    ix = np.clip(np.floor((xp - x0) / dx + viewer._BIN_EPS).astype(int),
                 0, w - 1)
    iy = np.clip(np.floor((yp - y0) / dy + viewer._BIN_EPS).astype(int),
                 0, h - 1)
    flat = (h - 1 - iy) * w + ix
    hits = np.bincount(flat, minlength=w * h)
    i = np.arange(100)
    planes = []
    for lo_ev, hi_ev in windows:
        lo = int(np.floor(lo_ev / 10.0))
        hi = int(np.ceil(hi_ev / 10.0)) + 1
        z = (hi - lo) * i + float(np.arange(lo, hi).sum())
        exp = np.bincount(flat, weights=z, minlength=w * h).astype(np.float64)
        exp = np.where(hits > 0, exp / np.maximum(hits, 1), np.nan)
        planes.append(exp.reshape(h, w))
    return planes


def test_gen12_rgb_endpoint_planes(g12_map_client):
    """The cmesh RGB map: three eV windows on the file's nominal emission
    scale, each plane the detector's window-sum map (the same per-bin-mean
    raster the single-detector /map serves)."""
    client, db = g12_map_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/map/rgb?det=sdd3"
                   "&rroi=100,200&groi=300,400&broi=500,600")
    assert r.status_code == 200
    w = int(r.headers["X-Grid-Width"])
    h = int(r.headers["X-Grid-Height"])
    assert w >= 8 and h >= 8
    assert len(r.content) == 3 * w * h * 4
    assert r.headers["X-Grid-Channels"] == "3"
    assert json.loads(r.headers["X-Rgb-Channels"]) == ["Fe_La", "Ca_La",
                                                       "S_Ka"]
    assert json.loads(r.headers["X-Rgb-Rois"]) == [[100.0, 200.0],
                                                   [300.0, 400.0],
                                                   [500.0, 600.0]]
    grid = np.frombuffer(r.content, dtype="<f4").reshape(3, h, w)
    x0, x1, y0, y1 = json.loads(r.headers["X-Grid-Extent"])
    planes = _grid_planes_for_windows(w, h, x0, x1, y0, y1,
                                      [(100.0, 200.0), (300.0, 400.0),
                                       (500.0, 600.0)])
    for ci, exp in enumerate(planes):
        assert np.all(np.isclose(grid[ci].astype(np.float64), exp,
                                 rtol=1e-4, equal_nan=True)), f"plane {ci}"
    # every finite plane value is a non-negative count sum
    finite = grid[np.isfinite(grid)]
    assert finite.size and finite.min() >= 0.0


def test_gen12_rgb_endpoint_composite(g12_map_client):
    """det=composite RGB: every channel computed on all SDDs and combined
    per channel. Identical fixture SDDs -> the sum view is 4x each plane."""
    client, db = g12_map_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/map/rgb?det=composite&comp=sum"
                   "&rroi=100,200&groi=300,400&broi=500,600")
    assert r.status_code == 200
    w = int(r.headers["X-Grid-Width"])
    h = int(r.headers["X-Grid-Height"])
    assert len(r.content) == 3 * w * h * 4
    comp = json.loads(r.headers["X-Composite"])
    assert comp["comp"] == "sum" and comp["n_detectors"] == 4
    cg = np.frombuffer(r.content, dtype="<f4").reshape(3, h, w)
    single = client.get(f"/api/dataset/{sid}/map/rgb?det=sdd3"
                        "&rroi=100,200&groi=300,400&broi=500,600")
    assert single.status_code == 200
    sg = np.frombuffer(single.content, dtype="<f4").reshape(3, h, w)
    assert np.all(np.isclose(cg, 4.0 * sg, rtol=1e-5, equal_nan=True))


def test_gen12_rgb_refusals(g12_map_client):
    """The gen3-only RGB knobs (fit mode, map regions, stream shifts) have
    nothing to bite on a gen1/2 raster - honest 422 before computing."""
    client, db = g12_map_client
    sid = _sid(db)
    for q in ("mode=fit", "mroi=0,1,0,1", "shift=1", "frac=1", "soff=2",
              "slp=1", "bl=16"):
        r = client.get(f"/api/dataset/{sid}/map/rgb?det=sdd3&{q}")
        assert r.status_code == 422, q
        assert "gen1/2" in r.json()["detail"], q
    # an unknown detector is a 404, before any shape logic
    r = client.get(f"/api/dataset/{sid}/map/rgb?det=nope")
    assert r.status_code == 404


def test_gen12_rgb_refuses_stack(g12_client):
    """A single-spot energy scan has no spatial grid - the RGB refusal says
    so, honestly (not a generic "not available yet")."""
    client, db = g12_client
    r = client.get(f"/api/dataset/{_sid(db)}/map/rgb?det=sdd3")
    assert r.status_code == 422
    assert "spatial grid" in r.json()["detail"]


def test_gen12_point_endpoint(g12_map_client):
    client, db = g12_map_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/point?x=0.0&y=0.0&det=sdd3")
    assert r.status_code == 200
    j = r.json()
    assert j["detector"] == "sdd3"
    assert len(j["spectrum"]) == 256
    assert 0 <= j["index"] < 100
    r = client.get(f"/api/dataset/{sid}/point?x=0&y=0&det=nope")
    assert r.status_code == 404


def test_gen12_point_refuses_stack(g12_client):
    client, db = g12_client
    r = client.get(f"/api/dataset/{_sid(db)}/point?x=0&y=0")
    assert r.status_code == 422
    assert "gen1/2" in r.json()["detail"]


def test_gen12_summary_and_cluster_cmesh_messages(g12_map_client):
    client, db = g12_map_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/summary?det=sdd3")
    assert r.status_code == 422
    assert "cmesh" in r.json()["detail"]
    r = client.get(f"/api/dataset/{sid}/cluster?det=sdd3")
    assert r.status_code == 422
    assert "fly-raster" in r.json()["detail"]


def test_nxs_xrf_sum_on_map(tmp_path):
    """The XRF panel on a cmesh map: the sum covers every fly-raster point
    (a raster has no excitation axis to window)."""
    p = _build(str(tmp_path / "xm.nxs"), gen=2, n=100, nch=256, grid=True)
    info = viewer.get_info(p)
    j = viewer.get_xrf_sum(info, "sdd3")
    assert j["detector"] == "sdd3" and j["n"] == 100
    ramp = np.arange(256, dtype=np.float64)
    # builder spectrum of point i is i + channel index; sum i = 4950
    assert np.allclose(j["data"], 4950.0 + 100.0 * ramp)
    with pytest.raises(viewer.UnsupportedScan, match="excitation axis"):
        viewer.get_xrf_sum(info, "sdd3", energy_roi=(530.0, 560.0))


def test_gen12_xrftot_on_map(g12_map_client):
    client, db = g12_map_client
    sid = _sid(db)
    r = client.get(f"/api/dataset/{sid}/xrftot?det=sdd3")
    assert r.status_code == 200
    j = r.json()
    assert j["detector"] == "sdd3" and j["n"] == 100
    ramp = np.arange(256, dtype=np.float64)
    assert np.allclose(j["data"], 4950.0 + 100.0 * ramp)
    r = client.get(f"/api/dataset/{sid}/xrftot?det=sdd3&eroi=530,560")
    assert r.status_code == 422
    assert "excitation axis" in r.json()["detail"]
    r = client.get(f"/api/dataset/{sid}/xrftot?det=sdd3&mroi=0,1,0,1")
    assert r.status_code == 422
    assert "fly-raster point" in r.json()["detail"]


def test_gen12_peaks_refuses_cmesh(g12_map_client):
    client, db = g12_map_client
    r = client.get(f"/api/dataset/{_sid(db)}/peaks?det=sdd3")
    assert r.status_code == 422
    assert "cmesh fly-raster" in r.json()["detail"]