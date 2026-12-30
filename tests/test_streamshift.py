"""Serpentine stream shift: one measured lag per scan, value-space resample.

The stage rasters a map in serpentine order and acquisition timing makes
the recorded count stream lag the true stage trajectory by a constant
number of samples K per scan (one map: K = +3.75, another: K = -1.125 - even
the sign differs). The correction resamples each detector's per-point value
stream before binning: corr[m] = z[m + K] (integer) or the lerp blend
(fractional, a request-time option). These tests pin the viewer-side
integration against synthetic serpentine stacks whose recordings are the
field sampled K stream samples back: the estimator recovers a known lag,
the summary/single/RGB paths realign the stripe, the cluster overlay
resamples its label stream, the gates (non-serpentine, search-range
saturation) refuse rather than under-correct, and the user's nudge offset
(soff) fine-tunes the resample without touching the estimate. The
resampling/estimation math itself is pinned in sgmcore's
test_streamshift.py.
"""
import base64
import os

import numpy as np
import pytest
from sgmcore import streamshift as ss

from sgmviewer import viewer
from sgmviewer.viewer import ScanInfo, UnsupportedScan

STEP = 0.01          # mm, synthetic point spacing
STRIPE_COL = 6       # stripe column of the field
AMP = 100.0          # stripe intensity (background 1.0)
OLD = 1_700_000_000.0           # eV-dir mtime far in the past: "stable"


# --------------------------------------------------------------------------- #
# synthetic stacks
# --------------------------------------------------------------------------- #

class _FakeProfile:
    """10 eV per channel, zero offset: channel_of(ev) = ev / 10."""

    def channel_of(self, ev):
        return np.asarray(ev, dtype=float) / 10.0

    def energy_of(self, channel):
        return 10.0 * np.asarray(channel, dtype=float)


def _row_order(nr, nc, serpentine):
    """Acquisition order: serpentine alternates the travel direction per
    row, a non-serpentine raster goes left to right everywhere."""
    order = []
    for r in range(nr):
        if not serpentine or r % 2 == 0:
            cols = range(nc)
        else:
            cols = range(nc - 1, -1, -1)
        order.extend((r, c) for c in cols)
    return order


def _serpentine_xy(nr, nc, serpentine=True):
    xs, ys = [], []
    for r, c in _row_order(nr, nc, serpentine):
        xs.append(c * STEP)
        ys.append(r * STEP)
    return np.asarray(xs), np.asarray(ys)


def _lagged_field(nr, nc, order, lag, field="stripe"):
    """Recorded count stream for stream lag ``lag`` (integer samples):
    the recording at stream index j was emitted while the stage sat at
    position p[j - lag], so z[j] = field(position j - lag); recordings
    with no earlier position stay at the background and the correction
    drops them. field: "stripe" = a spike at STRIPE_COL, "step" = a
    half-plane edge at nc // 2 (the SSE landscape is monotone in the
    alignment offset - a clipped edge still reads as misaligned, which
    the saturation gate relies on)."""
    n = len(order)
    k = int(round(lag))
    z = np.full(n, 1.0)
    for j in range(n):
        src = j - k
        if 0 <= src < n:
            _r, c = order[src]
            hit = (c >= nc // 2) if field == "step" else (c == STRIPE_COL)
            z[j] = AMP if hit else 1.0
    return z


def _stack(tmp_path, monkeypatch, nr=10, nc=12, energies=(500.0, 500.5),
           det="sdd3", serpentine=True, lag=0.0, field="stripe",
           lag_by_ev=None):
    """A fake stack directory: one ``<E>_ee eV`` subdir per energy, each
    with a bin file per detector whose per-point counts are the lagged
    field. Geometry comes from a monkeypatched get_xy (the fake bins
    have no h5). ``lag_by_ev`` (a {ev: lag} dict) gives each energy its
    own recording lag - the per-energy-lag-correction case."""
    dets = [det] if isinstance(det, str) else list(det)
    x, y = _serpentine_xy(nr, nc, serpentine)
    monkeypatch.setattr(viewer, "get_xy", lambda info: (x, y))
    monkeypatch.setattr(
        viewer, "calibration_for",
        lambda info: {d: {"profile": _FakeProfile(), "era": "current",
                          "epoch": "test", "gain": 10.0, "offset": 0.0,
                          "position": "test"} for d in dets})
    order = _row_order(nr, nc, serpentine)
    # non-uniform pixel columns: consumers that subtract a flat background
    # from side channels (the RGB path, bg=6) would cancel an all-columns
    # equal raster to exactly zero; channels 10-11 (the fake profile's ROI
    # window for a (100, 110) eV cut) carry double counts so the ROI signal
    # survives any background convention
    pat = np.ones(viewer.SDD_PIXELS)
    pat[10:12] = 2.0
    for ev in energies:
        lag_ev = lag if lag_by_ev is None else lag_by_ev.get(ev, lag)
        vals = np.rint(_lagged_field(nr, nc, order, lag_ev,
                                     field)).astype(np.uint32)
        arr = np.rint(vals[:, None] * pat[None, :]).astype(np.uint32)
        d = tmp_path / f"{int(ev)}_{int(round((ev % 1) * 100)):02d}eV"
        d.mkdir()
        for det_name in dets:
            arr.tofile(str(d / f"{det_name}_0.bin"))
    return ScanInfo(path=str(tmp_path), kind="stack", h5_file=None,
                    completed_energies=list(energies), detectors=dets)


def _stripe_content_grid(g):
    """argmax column of every display row (NaN-safe)."""
    filled = np.where(np.isfinite(g), g, -np.inf)
    return np.argmax(filled, axis=1)


@pytest.fixture(autouse=True)
def _clean_caches():
    """Deterministic process state: every test starts with empty caches
    (tmp_path keeps the keys apart anyway)."""
    def drop():
        viewer._STREAMSHIFT_CACHE.clear()
        viewer._xas_cache.clear()
        viewer._xas_base_cache.clear()
        viewer._CLUSTER_MEM.clear()
        viewer._bin_cache.clear()
        viewer._bin_cache_bytes = 0
    drop()
    yield
    drop()


# --------------------------------------------------------------------------- #
# the estimator: known lags, pooling, gates, persistence
# --------------------------------------------------------------------------- #

def test_estimate_recovers_positive_lag(tmp_path, monkeypatch):
    # positive-lag case: recordings lag the trajectory by K = +4 samples; the
    # zigzag is 2K = 8 cols, inside the +-12 search range
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    est = viewer.estimate_stream_shift(info, det="sdd3")
    assert est["applied"] and est["serpentine"]
    assert est["lag"] == pytest.approx(4.0)
    assert est["lag_samples"] == est["lag"] == est["delta_cols"]
    assert est["n_rows"] == 10 and est["n_cols"] == 12
    assert est["n_energies"] == 2 and est["pooled_energies"] == 2
    assert est["n_applied"] == 2
    assert est["spread"] == pytest.approx(0.0)   # identical energies
    assert est["delta_mm"] == pytest.approx(4.0 * STEP)
    assert est["version"] == viewer._STREAMSHIFT_VERSION
    assert est["scan"] and est["det"] == "sdd3"


def test_estimate_recovers_negative_lag(tmp_path, monkeypatch):
    # negative-lag case: the lag (and the measured zigzag) flips sign
    info = _stack(tmp_path, monkeypatch, lag=-1.0)
    est = viewer.estimate_stream_shift(info, det="sdd3")
    assert est["applied"] and est["serpentine"]
    assert est["lag"] == pytest.approx(-1.0)
    assert est["delta_mm"] == pytest.approx(-STEP)
    assert est["pooled_energies"] == 2


def test_estimate_cached_hit_is_identical(tmp_path, monkeypatch):
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    first = viewer.estimate_stream_shift(info, det="sdd3")
    second = viewer.estimate_stream_shift(info, det="sdd3")
    assert second["cached"]
    assert second["lag"] == first["lag"]
    assert second["energy_lags"] == first["energy_lags"]
    assert second["source"] == first["source"]


def test_estimate_persists_and_revalidates(tmp_path, monkeypatch):
    # under a raw/ ancestor the estimate persists as one JSON per
    # scan+detector, validated by the probed files' (mtime, size)
    # fingerprint: a restart is served from disk, a changed detector file
    # is re-measured
    scan = tmp_path / "SGM" / "raw" / "2026-01-01" / "100000_stack"
    scan.mkdir(parents=True)
    info = _stack(scan, monkeypatch, lag=4.0)
    for d in scan.iterdir():
        os.utime(d, (OLD, OLD))
    est = viewer.estimate_stream_shift(info, det="sdd3")
    assert est["applied"]
    p = os.path.join(viewer._preprocessed_dir(info), "streamshift",
                     "100000_stack__sdd3.json")
    assert os.path.exists(p)

    viewer._STREAMSHIFT_CACHE.clear()
    viewer._bin_cache.clear()
    est2 = viewer.estimate_stream_shift(info, det="sdd3")
    assert est2["cached"] and est2["lag"] == pytest.approx(4.0)

    binf = next(os.path.join(d.path, "sdd3_0.bin")
                for d in os.scandir(info.path) if d.is_dir())
    os.utime(binf, (OLD + 1000, OLD + 1000))   # fingerprint changes
    viewer._STREAMSHIFT_CACHE.clear()
    est3 = viewer.estimate_stream_shift(info, det="sdd3")
    assert not est3["cached"] and est3["lag"] == pytest.approx(4.0)


def test_estimate_probe_cap_spreads_energies(tmp_path, monkeypatch):
    energies = tuple(500.0 + 0.1 * i for i in range(30))
    info = _stack(tmp_path, monkeypatch, energies=energies, lag=4.0)
    probes = viewer._streamshift_probes(info, "sdd3")
    assert len(probes) == viewer._STREAMSHIFT_ENERGY_CAP
    est = viewer.estimate_stream_shift(info, det="sdd3")
    assert est["applied"] and est["lag"] == pytest.approx(4.0)
    assert est["n_energies"] == viewer._STREAMSHIFT_ENERGY_CAP


def test_estimate_non_serpentine_not_applied(tmp_path, monkeypatch):
    info = _stack(tmp_path, monkeypatch, serpentine=False, lag=2.0)
    est = viewer.estimate_stream_shift(info, det="sdd3")
    assert not est["applied"] and not est["serpentine"]
    assert "serpentine" in (est["note"] or "")
    assert est["lag"] is None and est["n_applied"] == 0


def test_estimate_range_saturation_not_applied(tmp_path, monkeypatch):
    # a zigzag of 2K = 52 cols exceeds even the wide retry range (+-48):
    # the pairs pin at the wide edge and the estimate is refused instead of
    # applied as a clipped lower bound (the v3 under-correction that left
    # banding).  A zigzag of 2K = 16 (lag 8) now measures via the retry
    # pass instead of pinning at the +-12 default edge.
    info = _stack(tmp_path, monkeypatch, nr=10, nc=60, lag=26.0, field="step")
    est = viewer.estimate_stream_shift(info, det="sdd3")
    assert not est["applied"] and est["serpentine"]
    assert "range" in (est["note"] or "")
    # every probed energy pinned at the wide range edge (the refusal criterion)
    assert all(r["edge_frac"] == pytest.approx(1.0)
               for r in est["energy_lags"])


def test_estimate_missing_detector_raises(tmp_path, monkeypatch):
    info = _stack(tmp_path, monkeypatch)
    with pytest.raises(UnsupportedScan):
        viewer.estimate_stream_shift(info, det="sdd9")


# --------------------------------------------------------------------------- #
# get_xas: the correction resamples the cached integrated stream
# --------------------------------------------------------------------------- #

def test_summary_shift_aligns_stripe(tmp_path, monkeypatch):
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    plain = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64)
    shifted = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64,
                             shift_dets=["sdd3"])
    # intensities are scalar sums: translation-invariant, never change
    assert (shifted["intensities"]["sdd3"] == plain["intensities"]["sdd3"])
    g_plain, _ = plain["_grids"]["sdd3"]
    g_shift, _ = shifted["_grids"]["sdd3"]
    assert g_shift.shape == g_plain.shape
    # uncorrected: interior display rows alternate stripe 10 / 2
    cols_plain = _stripe_content_grid(g_plain)
    assert set(cols_plain[1:-2].tolist()) == {STRIPE_COL - 4, STRIPE_COL + 4}
    # corrected: every display row's stripe lands back on the field column
    cols_shift = _stripe_content_grid(g_shift)
    assert np.all(cols_shift == STRIPE_COL)
    # the report describes the scan-wide treatment
    rep = shifted["shift"]["sdd3"]
    assert rep["applied"] and not rep["fractional"]
    assert rep["lag"] == pytest.approx(4.0)
    assert rep["n_energies"] == 2 and rep["pooled_energies"] == 2
    assert rep["n_applied"] == 2
    assert rep["delta_mm"] == pytest.approx(4.0 * STEP)
    assert rep["n_rows"] == 10 and rep["n_cols"] == 12
    # without a shift request there is no shift report
    assert not plain.get("shift")


def test_summary_shift_not_applied_is_identical_to_plain(tmp_path,
                                                         monkeypatch):
    # the correction re-positions the map, it never re-scales it: with no
    # lag applied (non-serpentine raster) the shifted summary must be
    # exactly the plain one
    info = _stack(tmp_path, monkeypatch, serpentine=False, lag=2.0)
    plain = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64)
    shifted = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64,
                             shift_dets=["sdd3"])
    rep = shifted["shift"]["sdd3"]
    assert not rep["applied"] and rep["note"]
    g_plain, _ = plain["_grids"]["sdd3"]
    g_shift, _ = shifted["_grids"]["sdd3"]
    np.testing.assert_allclose(g_shift, g_plain, rtol=1e-5, atol=1e-5,
                               equal_nan=True)


def test_summary_shift_unknown_detector_raises(tmp_path, monkeypatch):
    info = _stack(tmp_path, monkeypatch)
    with pytest.raises(UnsupportedScan):
        viewer.get_xas(info, xrf_roi=(100.0, 110.0), shift_dets=["sdd9"])


def test_fractional_is_a_request_time_option(tmp_path, monkeypatch):
    # the estimate never changes with the fractional flag - only the
    # resample does. On an integer-lag raster the lerp at integer
    # positions equals the index shift, so the grids agree.
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    a = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64,
                       shift_dets=["sdd3"])
    b = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64,
                       shift_dets=["sdd3"], fractional=True)
    assert not a["shift"]["sdd3"]["fractional"]
    assert b["shift"]["sdd3"]["fractional"]
    assert a["shift"]["sdd3"]["lag"] == b["shift"]["sdd3"]["lag"]
    ga, _ = a["_grids"]["sdd3"]
    gb, _ = b["_grids"]["sdd3"]
    np.testing.assert_allclose(ga, gb, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_shift_apply_blends_at_fractional_lag(tmp_path, monkeypatch):
    # a fractional lag blends the two recordings bounding each position
    # (corr[m] = lerp(z, m + 3.5)); the integer path takes the nearest
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    monkeypatch.setattr(
        viewer, "estimate_stream_shift",
        lambda info, det: {"applied": True, "lag": 3.5, "serpentine": True,
                           "note": None,
                           "version": viewer._STREAMSHIFT_VERSION})
    z = np.arange(10, dtype=float)
    zc, rep = viewer._shift_apply(info, "sdd3", z, fractional=True)
    assert rep["fractional"]
    np.testing.assert_allclose(zc[:6], [3.5, 4.5, 5.5, 6.5, 7.5, 8.5])
    assert not np.isfinite(zc[6:]).any()  # tail uncovered by the lag
    zi, rep_i = viewer._shift_apply(info, "sdd3", z, fractional=False)
    assert not rep_i["fractional"]
    np.testing.assert_allclose(zi[:6], [4, 5, 6, 7, 8, 9])


def _flat_dets(tmp_path, monkeypatch, nr=10, nc=12, trunc_det=None,
               trunc_n=17):
    """Flat (map-kind) scan: four SDDs at slightly different scales (the
    combination is then sensitive to which detectors contributed). With
    ``trunc_det``, that detector's file stops ``trunc_n`` points short of
    the coordinate stream - an interrupted acquisition."""
    dets = ["sdd1", "sdd2", "sdd3", "sdd4"]
    x, y = _serpentine_xy(nr, nc)
    monkeypatch.setattr(viewer, "get_xy", lambda info: (x, y))
    monkeypatch.setattr(
        viewer, "calibration_for",
        lambda info: {d: {"profile": _FakeProfile(), "era": "current",
                          "epoch": "test", "gain": 10.0, "offset": 0.0,
                          "position": "test"} for d in dets})
    order = _row_order(nr, nc, True)
    vals = np.rint(_lagged_field(nr, nc, order, 0.0)).astype(np.uint32)
    pat = np.ones(viewer.SDD_PIXELS)
    pat[10:12] = 2.0
    for i, d in enumerate(dets):
        arr = np.rint(vals[:, None] * (1.0 + 0.3 * i)
                      * pat[None, :]).astype(np.uint32)
        if d == trunc_det:
            arr = arr[:len(arr) - trunc_n]
        arr.tofile(str(tmp_path / f"{d}_0.bin"))
    return ScanInfo(path=str(tmp_path), kind="map", h5_file=None,
                    completed_energies=[], detectors=dets)


def test_composite_maps_survive_a_truncated_detector(tmp_path, monkeypatch):
    # an interrupted scan left sdd2's file 17 points short of the
    # coordinate stream (the real case: 135541_B1_19_320). The composite
    # views must bin every detector on one shared raster: the full frame
    # survives, the unrecorded tail is covered by the three detectors
    # that did record, and no shape mismatch reaches numpy
    d_full = tmp_path / "full"
    d_trunc = tmp_path / "trunc"
    d_full.mkdir()
    d_trunc.mkdir()
    info_full = _flat_dets(d_full, monkeypatch)
    info_trunc = _flat_dets(d_trunc, monkeypatch, trunc_det="sdd2")
    kw = dict(xrf_roi=(100.0, 110.0), bins=64)
    out_f = viewer.get_composite_view_map(info_full, view="sum", **kw)
    out_t = viewer.get_composite_view_map(info_trunc, view="sum", **kw)
    # one shared raster: same frame for both scans
    assert out_t["grid"].shape == out_f["grid"].shape
    assert out_t["extent"] == out_f["extent"]
    # no new blank cells: the three remaining detectors cover the tail
    assert (np.isfinite(out_t["grid"]).sum()
            >= np.isfinite(out_f["grid"]).sum())
    # and the truncation is visible: sdd2's contribution is gone
    # (the per-detector scales differ, so the means must differ)
    assert not np.allclose(out_t["grid"], out_f["grid"])
    # the unmix path (get_composite_map) shares the fix
    out_u = viewer.get_composite_map(info_trunc, comp="xrf", **kw)
    assert out_u["grid"].shape == out_t["grid"].shape


def test_region_paths_survive_a_truncated_detector(tmp_path, monkeypatch):
    # the interrupted scan's region paths: the region mask is coordinate
    # length while the value stream is shorter, so clustering, the cluster
    # mask and the region-restricted spectrum all have to live on the
    # recorded part instead of crashing on the length mismatch
    d = tmp_path / "trunc"
    d.mkdir()
    info = _flat_dets(d, monkeypatch, trunc_det="sdd2")
    x, y = viewer.get_xy(info)
    n_stream = len(x) - 17            # what _flat_dets leaves on disk
    roi = (-1.0, 0.06, -1.0, 1.0)     # left half of the raster
    want = (np.isfinite(x[:n_stream]) & np.isfinite(y[:n_stream]) &
            (x[:n_stream] >= roi[0]) & (x[:n_stream] <= roi[1]) &
            (y[:n_stream] >= roi[2]) & (y[:n_stream] <= roi[3]))
    assert int(want.sum()) >= 4       # the region is worth clustering
    out = viewer.run_cluster(info, "sdd2", k=4, d=8, map_roi=roi)
    assert out["n_total"] == n_stream
    # no region either: the label grid bins the recorded overlap
    out_nr = viewer.run_cluster(info, "sdd2", k=4, d=8)
    assert out_nr["n_total"] == n_stream
    # the cluster mask and the region spectrum follow the same stream
    m = viewer.cluster_point_mask(info, out["key"], [0], map_roi=roi)
    assert len(m) == n_stream
    assert int(m.sum()) == int((m & want).sum())
    spec = viewer.get_xrf_sum(info, "sdd2", map_roi=roi)
    assert spec["n"] == int(want.sum())


def test_label_grid_pins_to_the_displayed_map_extent(tmp_path, monkeypatch):
    # the RGB composite view over an interrupted scan: the map on screen
    # spans the full coordinate extent while the truncated detector's label
    # stream stops short. Binning the labels onto the displayed extent keeps
    # the overlay cell-aligned with the composite - same cell size, the
    # recorded rows keep their labels, the unrecorded tail stays unlabeled;
    # without an extent the grid follows the recorded bbox as before
    d = tmp_path / "trunc_extent"
    d.mkdir()
    info = _flat_dets(d, monkeypatch, trunc_det="sdd2")
    x, y = viewer.get_xy(info)
    full = (float(x.min()), float(x.max()), float(y.min()), float(y.max()))
    out_def = viewer.run_cluster(info, "sdd2", k=4, d=8)
    out_ext = viewer.run_cluster(info, "sdd2", k=4, d=8, map_extent=full)
    g_def = np.frombuffer(base64.b64decode(out_def["grid"]),
                          dtype=np.int8).reshape(out_def["gh"], out_def["gw"])
    g_ext = np.frombuffer(base64.b64decode(out_ext["grid"]),
                          dtype=np.int8).reshape(out_ext["gh"], out_ext["gw"])
    assert out_ext["gw"] == out_def["gw"]      # same x extent and cell size
    assert out_ext["gh"] > out_def["gh"]       # the composite is taller
    assert out_ext["extent"] == pytest.approx(full)
    # the recorded part forms one contiguous band at the bottom of the
    # taller grid (row 0 = ymax, so the missing tail is on top); the ±1 row
    # of slack is the row-phase rounding between the two extents - what
    # matters is that the band meets the map raster binned on the SAME
    # extent, cell for cell
    tail = out_ext["gh"] - out_def["gh"]
    labeled = (g_ext >= 0).any(axis=1)
    first = int(np.argmax(labeled))
    assert labeled[first:].all()
    assert first in (tail - 1, tail, tail + 1)
    assert (g_ext[-1] >= 0).any()   # the band reaches y0, where the
                                    # recording starts


def test_composite_summary_shift_per_detector(tmp_path, monkeypatch):
    info = _stack(tmp_path, monkeypatch, det=["sdd1", "sdd3"], lag=4.0)
    out = viewer.get_composite_summary(info, view="sum",
                                       xrf_roi=(100.0, 110.0), bins=64,
                                       shift=True)
    rep = out["shift"]
    assert set(rep) == {"sdd1", "sdd3"}
    assert all(r["applied"] and r["lag"] == pytest.approx(4.0)
               for r in rep.values())
    g = out["grid"]
    # stripe back on the field column
    assert np.all(_stripe_content_grid(g) == STRIPE_COL)
    # never dims: the correction re-positions counts, it does not drop an
    # energy's worth of them (the v4 accumulator bug class)
    plain = viewer.get_composite_summary(info, view="sum",
                                         xrf_roi=(100.0, 110.0), bins=64)
    assert np.nanmax(g) >= np.nanmax(plain["grid"])
    # without shift there is no shift report
    assert not plain.get("shift")


# --------------------------------------------------------------------------- #
# single-energy and RGB paths resample the same stream
# --------------------------------------------------------------------------- #

def test_single_map_shift(tmp_path, monkeypatch):
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    out = viewer.get_single_map(info, "sdd3", ev=500.0,
                                xrf_roi=(100.0, 110.0), bg=0, shift=True)
    assert np.all(_stripe_content_grid(out["grid"]) == STRIPE_COL)
    rep = out["shift"]
    assert rep["applied"] and rep["lag"] == pytest.approx(4.0)
    # without shift: the uncorrected zigzag raster and no report
    raw = viewer.get_single_map(info, "sdd3", ev=500.0,
                                xrf_roi=(100.0, 110.0), bg=0)
    assert raw.get("shift") is None
    cols_raw = _stripe_content_grid(raw["grid"])
    assert set(cols_raw[1:-2].tolist()) == {STRIPE_COL - 4, STRIPE_COL + 4}


def test_energy_lags_carry_ev_and_mad(tmp_path, monkeypatch):
    # each probed energy's report entry carries the excitation energy that
    # produced it (a single-energy product applies its own lag) and the
    # pair-shift MAD (the measurement's noise floor); the pool carries its
    # own pair_mad
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    est = viewer.estimate_stream_shift(info, det="sdd3")
    assert [e["ev"] for e in est["energy_lags"]] == [500.0, 500.5]
    assert all(e["lag"] == pytest.approx(4.0) for e in est["energy_lags"])
    assert all(e["mad"] is not None and e["mad"] >= 0.0
               for e in est["energy_lags"])
    assert est["pair_mad"] is not None and est["pair_mad"] >= 0.0


def test_per_energy_lag_selection_and_fallback(tmp_path, monkeypatch):
    # a probed energy gets its own measured lag; unprobed energies, a
    # flat scan (ev None), a non-numeric ev and a refused estimate all
    # fall back to the pooled lag
    info = _stack(tmp_path, monkeypatch,
                  lag_by_ev={500.0: 4.0, 500.5: -1.0})
    rep = viewer.estimate_stream_shift(info, det="sdd3")
    assert rep["applied"]
    lag, source = viewer._per_energy_lag(rep, 500.0)
    assert source == "energy" and lag == pytest.approx(4.0)
    lag, source = viewer._per_energy_lag(rep, 500.5)
    assert source == "energy" and lag == pytest.approx(-1.0)
    # the pool is the median across energies: (4 + -1) / 2 = 1.5
    assert rep["lag"] == pytest.approx(1.5)
    for ev in (None, 999.0, "abc"):
        lag, source = viewer._per_energy_lag(rep, ev)
        assert source == "pooled" and lag == pytest.approx(1.5)
    # a refused estimate has no per-energy lag to pick
    bad = dict(rep, applied=False, lag=None)
    lag, source = viewer._per_energy_lag(bad, 500.0)
    assert source == "pooled" and lag is None


def test_single_map_uses_own_energy_lag(tmp_path, monkeypatch):
    # the two energies record with different lags (+4 / -1): a
    # single-energy map corrects with the lag measured for that very
    # energy (lag_source "energy"), and the stripe lands back on its
    # column at each energy
    info = _stack(tmp_path, monkeypatch,
                  lag_by_ev={500.0: 4.0, 500.5: -1.0})
    for ev, lag in ((500.0, 4.0), (500.5, -1.0)):
        out = viewer.get_single_map(info, "sdd3", ev=ev,
                                    xrf_roi=(100.0, 110.0), bg=0,
                                    shift=True)
        assert np.all(_stripe_content_grid(out["grid"]) == STRIPE_COL)
        rep = out["shift"]
        assert rep["lag_source"] == "energy"
        assert rep["lag_applied"] == pytest.approx(lag)
        # the pooled lag stays in the report (it is the scan-wide estimate)
        assert rep["lag"] == pytest.approx(1.5)


def test_summary_shift_stays_pooled(tmp_path, monkeypatch):
    # the energy-integrated summary stream already integrates over the
    # energies, so it keeps the pooled scan-wide lag (lag_source pooled)
    info = _stack(tmp_path, monkeypatch,
                  lag_by_ev={500.0: 4.0, 500.5: -1.0})
    out = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64,
                         shift_dets=["sdd3"])
    rep = out["shift"]["sdd3"]
    assert rep["lag_source"] == "pooled"
    assert rep["lag_applied"] == pytest.approx(rep["lag"])


def test_rgb_map_shift_shares_lag_across_channels(tmp_path, monkeypatch):
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    ch = [{"line": "O_Ka", "roi": (100.0, 110.0)} for _ in range(3)]
    out = viewer.get_rgb_map(info, "sdd3", ch, bins=64, shift=True)
    g = out["grid"]                       # (3, ny, nx)
    assert g.shape[0] == 3
    for ci in range(3):
        # all three channels share the geometry and the one scan-wide lag
        assert np.all(_stripe_content_grid(g[ci]) == STRIPE_COL)
    assert set(out["shift"]) == {"sdd3"}
    assert out["shift"]["sdd3"]["applied"]


# --------------------------------------------------------------------------- #
# the cluster overlay follows the intensity map's resample
# --------------------------------------------------------------------------- #

def test_cluster_shift_resamples_label_stream(tmp_path, monkeypatch):
    # the cached label stream is resampled with the scan-wide lag
    # (integer - labels are categorical) before gridding; the cluster
    # cache token stays raw, so the correction is display-time only
    info = _stack(tmp_path, monkeypatch, nr=10, nc=12,
                  energies=(500.0, 500.5, 501.0), lag=2.0)
    n = 120
    X = np.zeros((n, 3))                  # N x E: two clear pixel groups
    X[:60, 0] = 10.0
    X[60:, 1] = 10.0
    X[:, 2] = 5.0
    monkeypatch.setattr(
        viewer, "_stack_cluster_features",
        lambda info, det, eroi: (X, [500.0, 500.5, 501.0],
                                 [1.0, 1.0, 1.0], n))
    monkeypatch.setattr(
        viewer, "estimate_stream_shift",
        lambda info, det: {"applied": True, "lag": 2.0, "serpentine": True,
                           "note": None,
                           "version": viewer._STREAMSHIFT_VERSION})
    calls = []
    real_grid = viewer._label_grid

    def spy(x, y, labels, k, **kw):
        calls.append(np.asarray(labels).copy())
        return real_grid(x, y, labels, k, **kw)

    monkeypatch.setattr(viewer, "_label_grid", spy)

    out_plain = viewer.run_cluster(info, "sdd3", k=2, shift=False)
    assert len(calls) == 1
    calls.clear()
    out_shift = viewer.run_cluster(info, "sdd3", k=2, shift=True)
    # two griddings: the raw labels, then the resampled stream
    assert len(calls) == 2
    lab = ss.resample_stream(calls[0].astype(float), 2.0)
    expected = np.where(np.isfinite(lab), lab, -1.0)
    np.testing.assert_array_equal(calls[1], expected)
    # the token is shift-independent: the cache stays raw
    assert out_plain["key"] == out_shift["key"]
    assert out_shift["shift"]["applied"] and out_shift["shift"]["lag"] \
        == pytest.approx(2.0)


# --------------------------------------------------------------------------- #
# the nudge offset: a user fine-tune on top of the measured lag
# --------------------------------------------------------------------------- #

def test_shift_apply_offset_nudges_resample(tmp_path, monkeypatch):
    # the offset is added to the measured lag before resampling; the
    # estimate (and its cache) never changes. Fractional: lag 4 + 0.25 ->
    # corr[m] = lerp(z, m + 4.25); integer: round(4.25) = 4.
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    z = np.arange(10, dtype=float)
    zc, rep = viewer._shift_apply(info, "sdd3", z, fractional=True,
                                  offset=0.25)
    assert rep["offset"] == pytest.approx(0.25)
    assert rep["lag"] == pytest.approx(4.0)          # measured lag kept
    np.testing.assert_allclose(zc[:5], [4.25, 5.25, 6.25, 7.25, 8.25])
    assert not np.isfinite(zc[5:]).any()             # tail uncovered
    zi, rep_i = viewer._shift_apply(info, "sdd3", z, fractional=False,
                                    offset=0.25)
    assert rep_i["offset"] == pytest.approx(0.25)
    np.testing.assert_allclose(zi[:5], [4, 5, 6, 7, 8])
    # no offset: unchanged behaviour
    z0, rep0 = viewer._shift_apply(info, "sdd3", z, fractional=True)
    assert rep0["offset"] == 0.0
    np.testing.assert_allclose(z0[:4], [4.0, 5.0, 6.0, 7.0])


def test_shift_offset_is_clamped(tmp_path, monkeypatch):
    # a nudge can never leave the estimator's own search range, and a
    # non-finite value (NaN in the query string) must not poison the grid
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    z = np.arange(10, dtype=float)
    _, rep = viewer._shift_apply(info, "sdd3", z, offset=100.0)
    assert rep["offset"] == viewer.MAX_SHIFT_OFFSET
    _, rep = viewer._shift_apply(info, "sdd3", z, offset=-1e9)
    assert rep["offset"] == -viewer.MAX_SHIFT_OFFSET
    _, rep = viewer._shift_apply(info, "sdd3", z, offset=float("nan"))
    assert rep["offset"] == 0.0


def test_summary_shift_offset_cancels_and_caches_apart(tmp_path,
                                                       monkeypatch):
    # nudging by the negative of the measured lag reproduces the uncorrected
    # grid exactly, and every offset is its own cache entry (the base product
    # is shared, the resample is not)
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    plain = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64)
    off = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64,
                         shift_dets=["sdd3"], shift_offset=-4.0)
    assert off["shift"]["sdd3"]["offset"] == pytest.approx(-4.0)
    g_plain, _ = plain["_grids"]["sdd3"]
    g_off, _ = off["_grids"]["sdd3"]
    np.testing.assert_allclose(g_off, g_plain, rtol=1e-5, atol=1e-5,
                               equal_nan=True)
    shifted = viewer.get_xas(info, xrf_roi=(100.0, 110.0), bins=64,
                             shift_dets=["sdd3"])
    g_shift, _ = shifted["_grids"]["sdd3"]
    assert np.all(_stripe_content_grid(g_shift) == STRIPE_COL)
    # plain + offset -4 + offset 0: three distinct summary entries
    assert len(viewer._xas_cache) == 3


def test_cluster_shift_offset_follows_the_map(tmp_path, monkeypatch):
    # the label stream takes the same nudge as the intensity stream:
    # lag 2 + offset 1 resamples at 3 (integer - labels are categorical)
    info = _stack(tmp_path, monkeypatch, nr=10, nc=12,
                  energies=(500.0, 500.5), lag=2.0)
    n = 120
    X = np.zeros((n, 3))
    X[:60, 0] = 10.0
    X[60:, 1] = 10.0
    X[:, 2] = 5.0
    monkeypatch.setattr(
        viewer, "_stack_cluster_features",
        lambda info, det, eroi: (X, [500.0, 500.5], [1.0, 1.0], n))
    monkeypatch.setattr(
        viewer, "estimate_stream_shift",
        lambda info, det: {"applied": True, "lag": 2.0, "serpentine": True,
                           "note": None,
                           "version": viewer._STREAMSHIFT_VERSION})
    calls = []
    real_grid = viewer._label_grid

    def spy(x, y, labels, k, **kw):
        calls.append(np.asarray(labels).copy())
        return real_grid(x, y, labels, k, **kw)

    monkeypatch.setattr(viewer, "_label_grid", spy)
    viewer.run_cluster(info, "sdd3", k=2, shift=False)
    calls.clear()
    out = viewer.run_cluster(info, "sdd3", k=2, shift=True, shift_offset=1.0)
    assert len(calls) == 2
    lab = ss.resample_stream(calls[0].astype(float), 3.0)
    expected = np.where(np.isfinite(lab), lab, -1.0)
    np.testing.assert_array_equal(calls[1], expected)
    assert out["shift"]["offset"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# the slip (drift) term: a per-sample ramp on top of the measured lag
# --------------------------------------------------------------------------- #

def test_slip_lag_zero_returns_scalar(tmp_path, monkeypatch):
    # slip = 0 (and non-finite slip) must leave the scalar path untouched:
    # byte-identical to today's behaviour
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    lag = viewer._slip_lag(info, 4.0, 0.5, 0.0)
    assert lag == pytest.approx(4.5)
    assert np.isscalar(lag) or np.ndim(lag) == 0
    lag = viewer._slip_lag(info, 4.0, 0.5, float("nan"))
    assert lag == pytest.approx(4.5)


def test_slip_lag_ramp_orientation_and_clamp(tmp_path, monkeypatch):
    # slip is the full bottom-vs-top nudge difference in mm of stage
    # travel: converted through the scan's x step (STEP = 0.01 mm here)
    # and split around lag + nudge at the mid-line - +slp/2 samples at
    # the bottom edge (y min), -slp/2 at the top edge (y max); the
    # per-sample total is clipped to the measurement search range
    info = _stack(tmp_path, monkeypatch, nr=10, nc=12, lag=4.0)
    x, y = viewer.get_xy(info)
    w = ss.slip_weights(y)
    # 0.01 mm = 1 sample of full difference: +0.5 bottom, -0.5 top
    lag = viewer._slip_lag(info, 4.0, 0.5, 0.01, step_mm=STEP)
    np.testing.assert_allclose(lag, 4.5 + 0.5 * w)
    i_bot = int(np.argmin(y))
    i_top = int(np.argmax(y))
    assert lag[i_bot] == pytest.approx(5.0)      # bottom gets the +
    assert lag[i_top] == pytest.approx(4.0)      # top gets the -
    # the full bottom-vs-top difference is the slip itself, in samples
    assert lag[i_bot] - lag[i_top] == pytest.approx(0.01 / STEP)
    # clamp: the per-sample total never leaves +/-MAX_SHIFT_OFFSET
    lag = viewer._slip_lag(info, 11.5, 0.0, 0.01, step_mm=STEP)
    assert lag[i_bot] == viewer.MAX_SHIFT_OFFSET
    assert lag[i_top] == pytest.approx(11.0)
    # no step (the scan's x spacing is not measured): honest no-op
    lag = viewer._slip_lag(info, 4.0, 0.5, 0.01)
    assert np.ndim(lag) == 0 and lag == pytest.approx(4.5)
    # a y range with no height: slip is a no-op (plain scalar)
    monkeypatch.setattr(viewer, "get_xy",
                        lambda info_: (x, np.zeros_like(y)))
    lag = viewer._slip_lag(info, 4.0, 0.5, 0.01, step_mm=STEP)
    assert np.ndim(lag) == 0 and lag == pytest.approx(4.5)


def test_slip_lag_truncated_stream_ramps_recorded_part(tmp_path, monkeypatch):
    # an interrupted scan can leave a detector's value stream shorter than
    # the coordinate stream (its file stops early): the ramp must be built
    # over the recorded part - streams are in stream order - instead of
    # failing the broadcast (the shape-mismatch 422 on such scans)
    info = _stack(tmp_path, monkeypatch, nr=10, nc=12, lag=4.0)
    x, y = viewer.get_xy(info)
    n = len(y) - 17
    lag = viewer._slip_lag(info, 4.0, 0.5, 0.01, step_mm=STEP, n=n)
    np.testing.assert_allclose(lag, 4.5 + 0.5 * ss.slip_weights(y[:n]))
    # the resample accepts the truncated ramp
    out = ss.resample_stream(np.arange(n, dtype=float), lag,
                             fractional=True)
    assert out.shape == (n,) and np.isfinite(out).sum() > n // 2
    # and the whole correction path runs on the short stream
    z, _rep = viewer._shift_apply(info, "sdd3", np.arange(n, dtype=float),
                                  fractional=True, slip=0.01)
    assert z.shape == (n,)
    # coordinates *shorter* than the stream: no ramp basis for the tail,
    # so the slip honestly falls back to the plain scalar lag
    lag = viewer._slip_lag(info, 4.0, 0.5, 0.01, step_mm=STEP,
                           n=len(y) + 5)
    assert np.ndim(lag) == 0 and lag == pytest.approx(4.5)


def test_estimate_report_carries_slip_hint(tmp_path, monkeypatch):
    # the pooled report carries the drift suggestion (None or ~0 for a
    # constant-lag synthetic raster); the version bump v6 invalidates the
    # v5 disk caches once
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    rep = viewer.estimate_stream_shift(info, "sdd3")
    assert rep["version"] == viewer._STREAMSHIFT_VERSION
    assert "slip_hint" in rep
    assert rep["slip_hint"] is None or abs(rep["slip_hint"]) < 0.1


def test_shift_apply_slip_zero_identical(tmp_path, monkeypatch):
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    z = np.arange(10, dtype=float)
    z0, rep0 = viewer._shift_apply(info, "sdd3", z, fractional=True)
    zs, reps = viewer._shift_apply(info, "sdd3", z, fractional=True,
                                   slip=0.0)
    np.testing.assert_array_equal(zs, z0)
    assert reps["slip"] == 0.0
    assert reps["offset"] == rep0["offset"]


def test_shift_apply_slip_ramps_and_clamps(tmp_path, monkeypatch):
    # the measured lag stays; the slip ramps the resample per sample.
    # The stream spans the whole raster (10 rows x 12 cols), row-major in
    # acquisition order: row 0 (y = 0) is the bottom (+slip), row 9 the top.
    info = _stack(tmp_path, monkeypatch, lag=4.0)
    monkeypatch.setattr(
        viewer, "estimate_stream_shift",
        lambda info_, det: {"applied": True, "lag": 4.0,
                            "step_x_mm": STEP,
                            "serpentine": True, "note": None,
                            "version": viewer._STREAMSHIFT_VERSION})
    n = 120
    z = np.arange(n, dtype=float)
    x, y = viewer.get_xy(info)
    w = ss.slip_weights(y)
    assert len(w) == n
    # fractional: lag 4 + slip 0.012 mm (= 1.2 samples of full difference
    # at STEP = 0.01 mm, i.e. a +/-0.6-sample ramp) ramps the lag
    # 4.6 (bottom) .. 3.4 (top). With the identity-valued stream the lerp
    # reads src = m + lag[m] itself.
    zc, rep = viewer._shift_apply(info, "sdd3", z, fractional=True,
                                  slip=0.012)
    assert rep["slip"] == pytest.approx(0.012)
    assert rep["lag"] == pytest.approx(4.0)
    assert zc[0] == pytest.approx(4.6)               # bottom row: +0.6
    assert zc[108] == pytest.approx(111.4)           # top row: -0.6
    # integer: each sample's lag rounds independently (round(4.6) = 5,
    # round(3.4) = 3)
    zi, _ = viewer._shift_apply(info, "sdd3", z, fractional=False,
                                slip=0.012)
    assert zi[0] == 5.0
    assert zi[108] == 111.0
    # clamp: an oversized slip leaves the total inside +/-MAX (base
    # 4 + 11.5 = 15.5 everywhere; a 0.07 mm slip = 7 samples of full
    # difference ramps +/-3.5, so every sample is >= 12 and clips to
    # exactly 12)
    zc2, _ = viewer._shift_apply(info, "sdd3", z, offset=11.5, slip=0.07)
    np.testing.assert_allclose(zc2[:108], np.arange(12, 120))
    assert np.all(np.isnan(zc2[108:]))               # the +12 tail uncovered
    # no step in the report: the slip cannot convert to samples, and an
    # unconvertible slip is an honest no-op
    monkeypatch.setattr(
        viewer, "estimate_stream_shift",
        lambda info_, det: {"applied": True, "lag": 4.0,
                            "serpentine": True, "note": None,
                            "version": viewer._STREAMSHIFT_VERSION})
    zc3, rep3 = viewer._shift_apply(info, "sdd3", z, fractional=True,
                                    slip=0.012)
    z0, _ = viewer._shift_apply(info, "sdd3", z, fractional=True)
    np.testing.assert_array_equal(zc3, z0)
    assert rep3["slip"] == pytest.approx(0.012)      # the echo stays honest


# --------------------------------------------------------------------------- #
# web integration: the soff query parameter
# --------------------------------------------------------------------------- #

def test_soff_sanitiser():
    from sgmviewer import web
    assert web._soff(0.5) == 0.5
    assert web._soff(-2.25) == -2.25
    assert web._soff(100.0) == viewer.MAX_SHIFT_OFFSET
    assert web._soff(-100.0) == -viewer.MAX_SHIFT_OFFSET
    assert web._soff(float("nan")) == 0.0
    assert web._soff(None) == 0.0


def test_web_map_soff_reaches_viewer_and_header(monkeypatch):
    import json
    from fastapi.testclient import TestClient
    from sgmviewer import web

    class _FakeInfo:
        kind = "map"
        detectors = ["sdd3"]
        path = "/fake/scan"

    captured = {}

    def fake_single(info, det, **kw):
        captured.update(kw)
        return {"grid": np.zeros((8, 8)),
                "extent": [0.0, 1.0, 0.0, 1.0],
                "energy": 500.0, "era": "current",
                "xrf_roi": [100.0, 110.0], "channels": [10, 11],
                "n_points": 64,
                "shift": {"applied": True, "lag": 3.75,
                          "offset": kw["shift_offset"],
                          "fractional": kw["fractional"]}}

    monkeypatch.setattr(web, "_info_or_400", lambda scan_id: _FakeInfo())
    monkeypatch.setattr(web.viewer, "get_single_map", fake_single)
    client = TestClient(web.app)
    r = client.get("/api/dataset/1/map?det=sdd3&shift=1&frac=1&soff=0.5")
    assert r.status_code == 200
    assert captured["shift"] is True
    assert captured["fractional"] is True
    assert captured["shift_offset"] == 0.5
    sh = json.loads(r.headers["X-Shift"])
    assert sh["offset"] == 0.5 and sh["lag"] == 3.75
    # an out-of-range nudge is clamped on the way in
    r = client.get("/api/dataset/1/map?det=sdd3&shift=1&soff=99")
    assert captured["shift_offset"] == viewer.MAX_SHIFT_OFFSET
    # without shift the offset is inert but still sanitised
    r = client.get("/api/dataset/1/map?det=sdd3&soff=0.25")
    assert r.status_code == 200
    assert captured["shift_offset"] == 0.25


def test_web_cluster_soff_reaches_viewer(monkeypatch):
    from fastapi.testclient import TestClient
    from sgmviewer import web

    class _FakeInfo:
        kind = "stack"
        detectors = ["sdd3"]
        path = "/fake/scan"

    captured = {}

    def fake_cluster(info, det, eroi, **kw):
        captured.update(kw)
        return {"key": "t", "k": 2, "grid": ""}

    monkeypatch.setattr(web, "_info_or_400", lambda scan_id: _FakeInfo())
    monkeypatch.setattr(web.viewer, "run_cluster", fake_cluster)
    client = TestClient(web.app)
    r = client.get("/api/dataset/1/cluster?det=sdd3&shift=1&soff=-0.75")
    assert r.status_code == 200
    assert captured["shift"] is True
    assert captured["shift_offset"] == -0.75


def test_slp_sanitiser():
    # slp is mm of stage travel now: the request-side bound is
    # MAX_SLIP_MM, not the sample-range bound
    from sgmviewer import web
    assert web._slp(0.4) == 0.4
    assert web._slp(-2.25) == -2.25
    assert web._slp(100.0) == viewer.MAX_SLIP_MM
    assert web._slp(-100.0) == -viewer.MAX_SLIP_MM
    assert web._slp(float("nan")) == 0.0
    assert web._slp(None) == 0.0


def test_web_map_slp_reaches_viewer_and_header(monkeypatch):
    import json
    from fastapi.testclient import TestClient
    from sgmviewer import web

    class _FakeInfo:
        kind = "map"
        detectors = ["sdd3"]
        path = "/fake/scan"

    captured = {}

    def fake_single(info, det, **kw):
        captured.update(kw)
        return {"grid": np.zeros((8, 8)),
                "extent": [0.0, 1.0, 0.0, 1.0],
                "energy": 500.0, "era": "current",
                "xrf_roi": [100.0, 110.0], "channels": [10, 11],
                "n_points": 64,
                "shift": {"applied": True, "lag": 3.75,
                          "lag_applied": 2.5, "lag_source": "energy",
                          "pair_mad": 0.2,
                          "offset": kw["shift_offset"],
                          "slip": kw["slip"],
                          "fractional": kw["fractional"]}}

    monkeypatch.setattr(web, "_info_or_400", lambda scan_id: _FakeInfo())
    monkeypatch.setattr(web.viewer, "get_single_map", fake_single)
    client = TestClient(web.app)
    r = client.get("/api/dataset/1/map?det=sdd3&shift=1&slp=0.4")
    assert r.status_code == 200
    assert captured["slip"] == 0.4
    sh = json.loads(r.headers["X-Shift"])
    assert sh["slip"] == 0.4 and sh["lag"] == 3.75
    assert "slip_hint" in sh       # the drift suggestion rides the header
    # the applied lag and its source ride the header too (a single-energy
    # view corrects with the energy's own measured lag)
    assert sh["lag_applied"] == 2.5 and sh["lag_source"] == "energy"
    assert sh["pair_mad"] == 0.2
    # an out-of-range slip is clamped on the way in (mm bound)
    r = client.get("/api/dataset/1/map?det=sdd3&shift=1&slp=99")
    assert captured["slip"] == viewer.MAX_SLIP_MM


def test_web_summary_slp_reaches_viewer(monkeypatch):
    from fastapi.testclient import TestClient
    from sgmviewer import web

    class _FakeInfo:
        kind = "stack"
        detectors = ["sdd3"]
        path = "/fake/scan"

    captured = {}

    def fake_xas(info, **kw):
        captured.update(kw)
        return {"_grids": {"sdd3": (np.zeros((8, 8)),
                                    [0.0, 1.0, 0.0, 1.0])},
                "calibration": {}}

    monkeypatch.setattr(web, "_info_or_400", lambda scan_id: _FakeInfo())
    monkeypatch.setattr(web.viewer, "get_xas", fake_xas)
    client = TestClient(web.app)
    r = client.get("/api/dataset/1/summary?det=sdd3&shift=1&slp=0.4")
    assert r.status_code == 200
    assert captured["shift_dets"] == ["sdd3"]
    assert captured["slip"] == 0.4


def test_web_cluster_slp_reaches_viewer(monkeypatch):
    from fastapi.testclient import TestClient
    from sgmviewer import web

    class _FakeInfo:
        kind = "stack"
        detectors = ["sdd3"]
        path = "/fake/scan"

    captured = {}

    def fake_cluster(info, det, eroi, **kw):
        captured.update(kw)
        return {"key": "t", "k": 2, "grid": ""}

    monkeypatch.setattr(web, "_info_or_400", lambda scan_id: _FakeInfo())
    monkeypatch.setattr(web.viewer, "run_cluster", fake_cluster)
    client = TestClient(web.app)
    r = client.get("/api/dataset/1/cluster?det=sdd3&shift=1&slp=0.4")
    assert r.status_code == 200
    assert captured["slip"] == 0.4


# --------------------------------------------------------------------------- #
# the electronic baseline correction (bl): head-channel mean as offset
# --------------------------------------------------------------------------- #

def test_bl_sanitiser():
    from sgmviewer import web
    assert web._bl(16) == 16
    assert web._bl(0) == 0
    assert web._bl(-3) == 0                    # negative: off
    assert web._bl(999) == viewer.MAX_BASELINE_N
    assert web._bl("12") == 12
    assert web._bl("abc") == 0
    assert web._bl(None) == 0
    assert web._bl(3.9) == 3                   # fractional: floor to int


def test_roi_sum_baseline_zero_identical():
    # the default (baseline_n = 0) must be byte-identical to the raw sum
    arr = np.array([[10, 5, 5, 7, 3],
                    [20, 4, 4, 12, 9]], dtype=np.uint32)
    z0 = viewer.roi_sum(arr, 1, 4, bg=1)
    zb = viewer.roi_sum(arr, 1, 4, bg=1, baseline_n=0)
    np.testing.assert_array_equal(zb, z0)


def test_roi_sum_baseline_subtracts_head_mean():
    # the head (channels [0, 2)) defines the baseline; every channel
    # above it loses the head mean of its own spectrum
    arr = np.array([[10, 5, 5, 7, 3],
                    [20, 4, 4, 12, 9]], dtype=np.uint32)
    # head means: row 0 -> (10 + 5) / 2 = 7.5, row 1 -> (20 + 4) / 2 = 12
    # corrected channels [2, 4): row 0 -> [5 - 7.5, 7 - 7.5] = [-2.5, -0.5],
    #                          row 1 -> [4 - 12, 12 - 12] = [-8, 0]
    z = viewer.roi_sum(arr, 2, 4, bg=0, baseline_n=2)
    np.testing.assert_allclose(z, [-3.0, -8.0])
    # the head channels themselves are untouched (they ARE the baseline)
    zh = viewer.roi_sum(arr, 0, 2, bg=0, baseline_n=2)
    np.testing.assert_allclose(zh, [15.0, 24.0])
    # the raw array is never touched (the bins are cached and shared)
    np.testing.assert_array_equal(
        arr, [[10, 5, 5, 7, 3], [20, 4, 4, 12, 9]])


def test_web_map_bl_reaches_viewer(monkeypatch):
    from fastapi.testclient import TestClient
    from sgmviewer import web

    class _FakeInfo:
        kind = "map"
        detectors = ["sdd3"]
        path = "/fake/scan"

    captured = {}

    def fake_single(info, det, **kw):
        captured.update(kw)
        return {"grid": np.zeros((8, 8)),
                "extent": [0.0, 1.0, 0.0, 1.0],
                "energy": 500.0, "era": "current",
                "xrf_roi": [100.0, 110.0], "channels": [10, 11],
                "n_points": 64, "shift": None}

    monkeypatch.setattr(web, "_info_or_400", lambda scan_id: _FakeInfo())
    monkeypatch.setattr(web.viewer, "get_single_map", fake_single)
    client = TestClient(web.app)
    r = client.get("/api/dataset/1/map?det=sdd3&bl=16")
    assert r.status_code == 200
    assert captured["baseline_n"] == 16
    # out-of-range depths clamp on the way in
    r = client.get("/api/dataset/1/map?det=sdd3&bl=999")
    assert captured["baseline_n"] == viewer.MAX_BASELINE_N
    # non-integer garbage is refused at the parameter layer (FastAPI's
    # int parsing), not silently served raw
    r = client.get("/api/dataset/1/map?det=sdd3&bl=abc")
    assert r.status_code == 422
    # fit mode serves raw counts: an honest 422, not a silent ignore
    r = client.get("/api/dataset/1/map?det=sdd3&mode=fit&bl=16")
    assert r.status_code == 422


def test_web_summary_bl_reaches_viewer(monkeypatch):
    from fastapi.testclient import TestClient
    from sgmviewer import web

    class _FakeInfo:
        kind = "stack"
        detectors = ["sdd3"]
        path = "/fake/scan"

    captured = {}

    def fake_xas(info, **kw):
        captured.update(kw)
        return {"_grids": {"sdd3": (np.zeros((8, 8)),
                                    [0.0, 1.0, 0.0, 1.0])},
                "calibration": {}}

    monkeypatch.setattr(web, "_info_or_400", lambda scan_id: _FakeInfo())
    monkeypatch.setattr(web.viewer, "get_xas", fake_xas)
    client = TestClient(web.app)
    r = client.get("/api/dataset/1/summary?det=sdd3&bl=8")
    assert r.status_code == 200
    assert captured["baseline_n"] == 8