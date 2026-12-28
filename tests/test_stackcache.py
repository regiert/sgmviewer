"""Stack reduction caches: one read pass shared across the heavy endpoints.

A stack is ~35 GB on HR scans; xas, summary (shift or not, any bins), xrftot,
peaks and the calibration all reduce the same files. These tests pin that

* a second get_xas variant (other bins / stream shift) does not re-read the
  stack: the base is shared, and - because v5 resamples the *integrated*
  summary stream instead of re-reading per-energy rasters - a shift request
  over a cached base (with a warm estimate) reads nothing at all;
* unmasked spectrum consumers read the per-energy spectra table, not rasters;
* the products persist under preprocessed/ and survive a "restart" (all
  in-process caches dropped) with zero raster reads, while a scan that may
  still be growing is never persisted and a changed stack is re-read;
* cached and freshly computed results agree.
"""
import os

import numpy as np
import pytest

from sgmviewer import viewer
from test_streamshift import _stack

ROI = (100.0, 110.0)
OLD = 1_700_000_000.0           # eV-dir mtime far in the past: "stable"


def _scan(tmp_path, monkeypatch, age=OLD, det=("sdd3", "sdd4"),
          energies=(500.0, 500.5, 501.0)):
    """A stack under <root>/raw/<day>/<scan> (so a preprocessed/ sibling
    exists) with every eV dir stamped ``age``."""
    scan = tmp_path / "SGM" / "raw" / "2026-01-01" / "100000_stack"
    scan.mkdir(parents=True)
    info = _stack(scan, monkeypatch, nr=10, nc=12, energies=energies, det=det)
    if age is not None:
        for d in scan.iterdir():
            os.utime(d, (age, age))
    return info


def _drop_process_caches():
    viewer._xas_cache.clear()
    viewer._xas_base_cache.clear()
    viewer._SPEC_TABLES.clear()
    viewer._bin_cache.clear()
    viewer._STREAMSHIFT_CACHE.clear()
    viewer._bin_cache_bytes = 0


@pytest.fixture
def reads(monkeypatch):
    """Record every raster read (path list) without changing behaviour."""
    log = []
    real = viewer.read_bin

    def spy(path, pixels=viewer.SDD_PIXELS):
        log.append(os.path.basename(path))
        return real(path, pixels)

    monkeypatch.setattr(viewer, "read_bin", spy)
    _drop_process_caches()
    return log


def _pre(info, sub):
    return os.path.join(viewer._preprocessed_dir(info), sub)


def test_second_bins_variant_does_not_reread(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    viewer.get_xas(info, xrf_roi=ROI, bins=64)
    first = len(reads)
    assert first >= 6                       # 3 energies x 2 detectors
    other = viewer.get_xas(info, xrf_roi=ROI, bins=32)
    assert len(reads) == first              # base shared across bins
    assert other["summary"]["sdd3"]["grid_shape"][1] <= 32


def test_shift_over_cached_base_reads_nothing(tmp_path, monkeypatch, reads):
    # v5: the correction resamples the cached *integrated* summary stream,
    # so once base and estimate are warm a shift request re-reads no
    # detector file at all (v4 re-read the roll detector's per-energy
    # rasters to integrate them per energy)
    info = _scan(tmp_path, monkeypatch)
    viewer.get_xas(info, xrf_roi=ROI, bins=64)
    viewer.estimate_stream_shift(info, "sdd3")          # estimator warms up
    del reads[:]
    out = viewer.get_xas(info, xrf_roi=ROI, bins=64, shift_dets=["sdd3"])
    assert reads == []
    assert out["shift"]["sdd3"]["applied"]
    assert out["shift"]["sdd3"]["n_energies"] == 3
    # the plain sdd4 grid is still there next to the shifted sdd3 one
    assert "sdd4" in out["_grids"]


def test_shift_request_measures_the_lag_once(tmp_path, monkeypatch, reads):
    # cold estimator: the shift request measures the lag itself, touching
    # only the shifted detector's files - and every later request is free
    info = _scan(tmp_path, monkeypatch)
    viewer.get_xas(info, xrf_roi=ROI, bins=64)
    del reads[:]
    out = viewer.get_xas(info, xrf_roi=ROI, bins=64, shift_dets=["sdd3"])
    assert reads and all(n.startswith("sdd3") for n in reads)
    assert out["shift"]["sdd3"]["applied"]
    del reads[:]
    viewer.get_xas(info, xrf_roi=ROI, bins=64, shift_dets=["sdd3"])
    assert reads == []


def test_base_plus_shift_in_one_pass(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    viewer.get_xas(info, xrf_roi=ROI, bins=64, shift_dets=["sdd3"])
    n = len(reads)
    del reads[:]
    plain = viewer.get_xas(info, xrf_roi=ROI, bins=64)      # base was built
    assert reads == [] and n >= 6
    assert np.isfinite(plain["_grids"]["sdd3"][0]).any()    # plain sdd3 too


def test_spectra_table_serves_unmasked_spectra(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    viewer.get_xas(info, xrf_roi=ROI)
    del reads[:]
    spec, n_used, evs = viewer._stack_window_spectrum(info, "sdd3", None)
    assert reads == []
    assert evs == [500.0, 500.5, 501.0]
    # reference: straight from the files
    ref = sum(viewer.read_bin(str(f)).sum(axis=0, dtype=np.float64)
              for f in sorted(
                  p for d in os.scandir(info.path) if d.is_dir()
                  for p in [os.path.join(d.path, "sdd3_0.bin")]))
    np.testing.assert_array_equal(spec, ref)
    assert n_used == 120
    # window selection and mutation safety
    one, _, evs1 = viewer._stack_window_spectrum(info, "sdd3", (500.5, 500.5))
    assert evs1 == [500.5]
    one *= 0
    again, _, _ = viewer._stack_window_spectrum(info, "sdd3", (500.5, 500.5))
    assert again.sum() > 0


def test_uncached_few_energies_read_directly(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    spec, _, evs = viewer._stack_window_spectrum(info, "sdd4", (500.0, 500.0))
    assert evs == [500.0] and spec.sum() > 0
    assert any(n.startswith("sdd4") for n in reads)
    del reads[:]
    viewer._stack_window_spectrum(info, "sdd4", (500.0, 500.0))
    assert reads == []                      # now tabled


def test_masked_spectrum_still_reads_rasters(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    viewer.get_xas(info, xrf_roi=ROI)
    del reads[:]
    mask = np.zeros(120, dtype=bool)
    mask[:30] = True
    spec, n_used, _ = viewer._stack_window_spectrum(
        info, "sdd3", None, cluster_mask=mask)
    assert reads and n_used == 30


def test_heatmap_stack_served_from_the_spectra_table(tmp_path, monkeypatch,
                                                     reads):
    info = _scan(tmp_path, monkeypatch)
    viewer.get_xas(info, xrf_roi=ROI)          # fills the spectra table
    del reads[:]
    out = viewer.get_xrf_heatmap_stack(info, "sdd3")
    assert reads == []                          # the table, not rasters
    # every energy owns one display bin on the uniform grid; the three
    # energies carry the same raster, so every heatmap row is that
    # raster's pixel sum (reference straight off the files)
    ref = viewer.read_bin(sorted(
        p for d in os.scandir(info.path) if d.is_dir()
        for p in [os.path.join(d.path, "sdd3_0.bin")])[0]
    ).sum(axis=0, dtype=np.float64)
    assert out["n_rows"] == 3
    z = out["intensity"]
    assert z.shape == (3, 256)
    for k in range(3):
        np.testing.assert_allclose(z[k], ref)
    # the columns sit at the completed energies
    np.testing.assert_allclose(out["excitation"], [500.0, 500.5, 501.0])
    assert out["detector"] == "sdd3" and out["era"] == "current"


def test_heatmap_stack_window_and_mask(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    # a single energy: one column
    one = viewer.get_xrf_heatmap_stack(info, "sdd3",
                                       energy_roi=(500.5, 500.5))
    assert one["n_rows"] == 1
    assert one["intensity"].shape == (1, 256)
    np.testing.assert_allclose(one["excitation"], [500.5])
    # masked: the spectra table holds unmasked sums, so the rasters are
    # read again - and each row is the masked per-energy sum, exactly a
    # third of _stack_window_spectrum's total over the three energies
    viewer.get_xas(info, xrf_roi=ROI)
    del reads[:]
    mask = np.zeros(120, dtype=bool)
    mask[:30] = True
    out = viewer.get_xrf_heatmap_stack(info, "sdd3", cluster_mask=mask)
    assert reads and all(n.startswith("sdd3") for n in reads)
    spec, n_used, _ = viewer._stack_window_spectrum(
        info, "sdd3", None, cluster_mask=mask)
    assert n_used == 30
    np.testing.assert_allclose(out["intensity"], np.tile(spec / 3, (3, 1)))
    # cached like every other served product (identity, not equality)
    again = viewer.get_xrf_heatmap_stack(info, "sdd3", cluster_mask=mask)
    assert again is out


def test_heatmap_stack_honest_refusals(tmp_path, monkeypatch):
    info = _scan(tmp_path, monkeypatch)
    info.kind = "map"
    with pytest.raises(viewer.UnsupportedScan, match="needs a stack"):
        viewer.get_xrf_heatmap_stack(info, "sdd3")
    info.kind = "stack"
    with pytest.raises(viewer.UnsupportedScan, match="no completed"):
        viewer.get_xrf_heatmap_stack(info, "sdd3",
                                     energy_roi=(10.0, 20.0))


def test_persisted_products_survive_restart(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    ref = viewer.get_xas(info, xrf_roi=ROI, bins=64, shift_dets=["sdd3"])
    assert os.listdir(_pre(info, "stackxas"))
    assert os.listdir(_pre(info, "stackspec"))
    assert os.listdir(_pre(info, "streamshift"))

    _drop_process_caches()
    del reads[:]
    again = viewer.get_xas(info, xrf_roi=ROI, bins=64, shift_dets=["sdd3"])
    spec, _, _ = viewer._stack_window_spectrum(info, "sdd3", None)
    assert reads == []                      # restart: zero raster reads
    assert again["energies"] == ref["energies"]
    assert again["intensities"] == ref["intensities"]
    assert again["mcc_cols"] == ref["mcc_cols"]
    for k, (g, ext) in ref["_grids"].items():
        g2, ext2 = again["_grids"][k]
        np.testing.assert_array_equal(g2, g)
        assert ext2 == ext
    assert again["shift"]["sdd3"]["n_applied"] == ref["shift"]["sdd3"]["n_applied"]
    assert again["shift"]["sdd3"]["delta_cols"] == ref["shift"]["sdd3"]["delta_cols"]
    assert spec.sum() > 0


def test_fresh_scan_is_not_persisted(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch, age=None)    # eV dirs written "now"
    viewer.get_xas(info, xrf_roi=ROI, bins=64, shift_dets=["sdd3"])
    viewer._stack_window_spectrum(info, "sdd3", None)
    pp = viewer._preprocessed_dir(info)
    assert not os.path.exists(os.path.join(pp, "stackxas"))
    assert not os.path.exists(os.path.join(pp, "stackspec"))
    # a growing stack is measured but its lag estimate is never persisted
    assert not os.path.exists(os.path.join(pp, "streamshift"))


def test_changed_stack_is_reread(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    viewer.get_xas(info, xrf_roi=ROI, bins=64)
    _drop_process_caches()
    # an energy directory is touched: the stamp changes, nothing is reused
    d = next(p for p in os.scandir(info.path) if p.is_dir())
    os.utime(d.path, (OLD + 1000, OLD + 1000))
    del reads[:]
    viewer.get_xas(info, xrf_roi=ROI, bins=64)
    assert len(reads) >= 6


def test_calibration_change_is_not_served_stale(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    viewer.get_xas(info, xrf_roi=ROI, bins=64)
    cal = viewer.calibration_for(info)
    shifted = {d: dict(c, gain=c["gain"] * 1.01) for d, c in cal.items()}
    monkeypatch.setattr(viewer, "calibration_for", lambda i: shifted)
    del reads[:]
    out = viewer.get_xas(info, xrf_roi=ROI, bins=64)
    assert reads                            # different calibration -> new key
    assert out["calibration"]["sdd3"]["gain"] == pytest.approx(10.1)


def test_corrupt_cache_file_is_ignored(tmp_path, monkeypatch, reads):
    info = _scan(tmp_path, monkeypatch)
    ref = viewer.get_xas(info, xrf_roi=ROI, bins=64)
    for sub in ("stackxas", "stackspec"):
        for fn in os.listdir(_pre(info, sub)):
            with open(os.path.join(_pre(info, sub), fn), "wb") as f:
                f.write(b"garbage")
    _drop_process_caches()
    out = viewer.get_xas(info, xrf_roi=ROI, bins=64)
    assert out["intensities"] == ref["intensities"]


def test_old_cache_files_are_pruned(tmp_path, monkeypatch, reads):
    monkeypatch.setattr(viewer, "_XAS_DISK_KEEP", 3)
    info = _scan(tmp_path, monkeypatch)
    for hi in (110.0, 111.0, 112.0, 113.0, 114.0):
        viewer.get_xas(info, xrf_roi=(100.0, hi), bins=64)
    assert len(os.listdir(_pre(info, "stackxas"))) == 3




def test_heat_axis_uneven_spacing_has_no_empty_columns():
    # fine steps across an edge, coarse outside it: every measured energy
    # owns a column at its own position - no empty bins between the coarse
    # points (the blank bands a uniform grid left)
    evs = np.concatenate([np.arange(1800.0, 1830.0, 5.0),
                          np.arange(1830.0, 1850.0, 0.25),
                          np.arange(1850.0, 1900.0, 5.0)])
    shuffled = evs[np.random.default_rng(0).permutation(len(evs))]
    centres, idx = viewer._heat_axis(shuffled)
    np.testing.assert_allclose(centres, np.sort(evs))
    assert sorted(set(idx.tolist())) == list(range(len(evs)))
    # repeated setpoints (encoder jitter) share a column
    c2, i2 = viewer._heat_axis([1.0, 1.0 + 1e-9, 2.0])
    assert len(c2) == 2 and i2.tolist() == [0, 0, 1]
    # past the cap neighbours merge in equal runs; still no empty column
    c3, i3 = viewer._heat_axis(evs, max_bins=20)
    assert len(c3) == 20 and np.all(np.diff(c3) > 0)
    assert set(i3.tolist()) == set(range(20))
    spec = np.arange(len(evs))[:, None] * np.ones((1, 4))
    cc, z = viewer._bin_spectra(evs, spec, max_bins=20)
    assert np.isfinite(z).all() and z.shape == (20, 4)
