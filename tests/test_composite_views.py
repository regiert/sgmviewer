"""SDD-composite map views, window energies and MCC channel maps.

The map window's composite detector merges the SDD rasters with one of
four views (sum / normalized sum / max / norm max); stacks integrate the
excitation window instead of a single energy, and every MCC frame channel
is a map detector option. These are the pure-logic pieces behind that.
"""
import os

import numpy as np
import pytest

from sgmviewer.viewer import (
    COMPOSITE_VIEWS, ScanInfo, UnsupportedScan, _combine_amp_grids,
    _shared_grid_geometry, _window_energies, combine_view_grids,
    get_mcc_map, make_grid,
)


def _g(rows):
    return np.array(rows, dtype=np.float64)


# --------------------------------------------------------------------------- #
# combine_view_grids
# --------------------------------------------------------------------------- #

def test_views_tuple():
    assert COMPOSITE_VIEWS == ("sum", "normsum", "max", "normmax")


def test_sum_adds_and_keeps_nan_pixels():
    a = _g([[1.0, 2.0], [np.nan, 4.0]])
    b = _g([[10.0, np.nan], [20.0, 30.0]])
    out = combine_view_grids([a, b], "sum")
    assert out[0, 0] == 11.0
    assert out[0, 1] == 2.0          # only a has data here
    assert out[1, 0] == 20.0         # only b has data here
    assert out[1, 1] == 34.0
    # a pixel NaN in every detector stays NaN (transparent), never 0
    c = _g([[np.nan]])
    d = _g([[np.nan]])
    assert np.isnan(combine_view_grids([c, d], "sum")[0, 0])


def test_normsum_scales_each_detector_then_adds():
    a = _g([[0.0, 10.0]])            # min 0, max 10 -> 0, 1
    b = _g([[100.0, 200.0]])         # min 100, max 200 -> 0, 1
    out = combine_view_grids([a, b], "normsum")
    assert out[0, 0] == pytest.approx(0.0)
    assert out[0, 1] == pytest.approx(2.0)


def test_normsum_constant_detector_contributes_nothing():
    a = _g([[5.0, 5.0]])             # no variation -> all 0
    b = _g([[0.0, 1.0]])
    out = combine_view_grids([a, b], "normsum")
    assert out[0, 0] == pytest.approx(0.0)
    assert out[0, 1] == pytest.approx(1.0)


def test_max_takes_the_brightest_raw_counts():
    a = _g([[3.0, 1.0]])
    b = _g([[2.0, 9.0]])
    out = combine_view_grids([a, b], "max")
    assert out[0, 0] == 3.0
    assert out[0, 1] == 9.0


def test_max_ignores_nan_and_stays_nan_only_when_all_nan():
    a = _g([[np.nan, 1.0]])
    b = _g([[7.0, np.nan]])
    out = combine_view_grids([a, b], "max")
    assert out[0, 0] == 7.0
    assert out[0, 1] == 1.0
    assert np.isnan(combine_view_grids(
        [_g([[np.nan]]), _g([[np.nan]])], "max")[0, 0])


def test_normmax_normalizes_before_picking():
    # each detector is brightest at a different pixel; after 0-1
    # normalisation every pixel is won by its brightest detector
    a = _g([[100.0, 1.0]])
    b = _g([[1.0, 100.0]])
    out = combine_view_grids([a, b], "normmax")
    assert out[0, 0] == pytest.approx(1.0)   # a wins after normalizing
    assert out[0, 1] == pytest.approx(1.0)   # b wins after normalizing


def test_bad_view_raises():
    with pytest.raises(UnsupportedScan):
        combine_view_grids([_g([[1.0]])], "scatter")
    with pytest.raises(UnsupportedScan):
        combine_view_grids([], "sum")


def test_mismatched_shapes_raise_honest_error():
    # an interrupted scan can leave detector rasters of different sizes;
    # the combination must refuse with a named reason, not a numpy
    # broadcast/stack message
    with pytest.raises(UnsupportedScan, match="disagree"):
        combine_view_grids([_g([[1.0, 2.0]]), _g([[1.0], [2.0]])], "sum")
    with pytest.raises(UnsupportedScan, match="disagree"):
        _combine_amp_grids([_g([[1.0, 2.0]]), _g([[1.0], [2.0]])],
                           [1.0, 1.0])


# --------------------------------------------------------------------------- #
# shared grid geometry: composites of unequal-length detector streams
# --------------------------------------------------------------------------- #

def test_shared_geometry_covers_all_coordinate_points():
    x = np.asarray([0.0, 1.0, 0.0, np.nan])
    y = np.asarray([0.0, 0.0, 1.0, 1.0])
    geo = _shared_grid_geometry(x, y, 64)
    assert geo is not None
    extent, nx, ny = geo
    # the non-finite point is no coordinate: the frame covers the rest
    assert extent == [0.0, 1.0, 0.0, 1.0]


def test_shared_geometry_mask_narrows_the_frame():
    x = np.asarray([0.0, 1.0, 2.0, 3.0])
    y = np.zeros(4)
    mask = np.asarray([True, True, False, False])
    geo = _shared_grid_geometry(x, y, 64, mask=mask)
    extent, _nx, _ny = geo
    assert extent[0] == 0.0 and extent[1] == 1.0


def test_shared_geometry_no_points_is_none():
    assert _shared_grid_geometry(np.array([np.nan]), np.array([0.0]), 64) \
        is None


def test_make_grid_geo_pins_the_raster():
    x = np.arange(12, dtype=float) % 4
    y = np.arange(12, dtype=float) // 4
    z_short = np.arange(12, dtype=float)[:8]   # recorded: y only up to 1
    geo = _shared_grid_geometry(x, y, 8)
    pinned, pext = make_grid(x, y, z_short, geo=geo)
    assert pinned.shape == (geo[2], geo[1])
    assert np.isfinite(pinned).sum() == 8
    # the pin keeps the full frame (y up to 2, the coordinate stream's
    # extent); the derived grid shrinks to the recorded points - exactly
    # the per-detector divergence the shared geometry prevents
    assert pext == list(geo[0]) and pext[3] == 2.0
    _own, oext = make_grid(x, y, z_short)
    assert oext[3] == 1.0


def test_make_grid_empty_stream_with_geo_keeps_the_frame():
    x = np.arange(8, dtype=float)
    y = np.zeros(8)
    geo = _shared_grid_geometry(x, y, 8)
    grid, extent = make_grid(x, y, np.array([]), geo=geo)
    assert grid.shape == (geo[2], geo[1])
    assert np.isnan(grid).all()
    assert extent == list(geo[0])


# --------------------------------------------------------------------------- #
# _window_energies
# --------------------------------------------------------------------------- #

def _stack_info(energies):
    return ScanInfo(path="/nowhere", kind="stack", h5_file=None,
                    completed_energies=list(energies))


def test_window_energies_filters_and_sorts():
    info = _stack_info([300.0, 280.0, 290.0, 310.0])
    assert _window_energies(info) == [280.0, 290.0, 300.0, 310.0]
    assert _window_energies(info, (285.0, 305.0)) == [290.0, 300.0]


def test_window_energies_empty_raises():
    with pytest.raises(UnsupportedScan):
        _window_energies(_stack_info([280.0]), (400.0, 500.0))
    with pytest.raises(UnsupportedScan):
        _window_energies(_stack_info([]))


# --------------------------------------------------------------------------- #
# get_mcc_map (flat scan: the scan's own mcc_flyer csv)
# --------------------------------------------------------------------------- #

def _flat_scan(tmp_path, n=4):
    """A flat scan whose geometry falls back to a 0-byte-per-channel fake
    sdd bin: n = size // 4 // SDD_PIXELS points on a line."""
    (tmp_path / "sdd1_0.bin").write_bytes(b"\0" * (n * 4 * 256))
    rows = [",".join(str(i * 10 + c) for c in range(8)) for i in range(n)]
    (tmp_path / "mcc_flyer_0.csv").write_text("\n".join(rows) + "\n")
    os.utime(tmp_path / "mcc_flyer_0.csv", (1_000_000, 1_000_000))
    return ScanInfo(path=str(tmp_path), kind="map", h5_file=None)


def test_get_mcc_map_channel_values(tmp_path):
    info = _flat_scan(tmp_path, n=4)
    out = get_mcc_map(info, 0, bins=4)
    finite = out["grid"][np.isfinite(out["grid"])]
    # ch1 (column 0): every point's frame count lands in some bin
    assert finite.sum() == pytest.approx(0 + 10 + 20 + 30)
    out3 = get_mcc_map(info, 3, bins=4)
    finite3 = out3["grid"][np.isfinite(out3["grid"])]
    assert finite3.sum() == pytest.approx(3 + 13 + 23 + 33)
    assert out["detector"] == "mcc0"


def test_get_mcc_map_roi_masks(tmp_path):
    info = _flat_scan(tmp_path, n=4)          # x = [0, 1, 2, 3]
    out = get_mcc_map(info, 0, map_roi=(1.5, 10.0, -1.0, 1.0), bins=4)
    finite = out["grid"][np.isfinite(out["grid"])]
    assert finite.sum() == pytest.approx(20 + 30)   # x >= 1.5 survives


def test_get_mcc_map_channel_range(tmp_path):
    info = _flat_scan(tmp_path)
    with pytest.raises(UnsupportedScan):
        get_mcc_map(info, 8)
    with pytest.raises(UnsupportedScan):
        get_mcc_map(info, -1)


def test_get_mcc_map_single_row_frame_raises(tmp_path):
    # a 1-row frame is a scalar readout, not an image
    info = _flat_scan(tmp_path, n=4)
    (tmp_path / "mcc_flyer_0.csv").write_text("1,2,3,4,5,6,7,8\n")
    os.utime(tmp_path / "mcc_flyer_0.csv", (2_000_000, 2_000_000))
    with pytest.raises(UnsupportedScan):
        get_mcc_map(info, 0)


def test_get_mcc_map_no_csv_raises(tmp_path):
    (tmp_path / "sdd1_0.bin").write_bytes(b"\0" * (4 * 4 * 256))
    info = ScanInfo(path=str(tmp_path), kind="map", h5_file=None)
    with pytest.raises(UnsupportedScan):
        get_mcc_map(info, 0)