"""The viewer's default XRF window follows the scan's edge (Phase B)."""
import pytest

from sgmviewer import viewer


class _Info:
    """Minimal stand-in for ScanInfo (the adapter only reads these fields)."""

    def __init__(self, name, energies=None, excitation=None):
        self.scan_name = name
        self.completed_energies = list(energies or [])
        self.excitation = excitation


def test_c_k_stack_opens_on_carbon():
    r = viewer.default_xrf_roi(_Info("094556_C_k_fine_stack",
                                     energies=[284.2, 300.0]))
    assert r["line"] == "C_Ka" and r["edge"] == "C K"
    assert (r["lo"], r["hi"]) == (284.2, 300.0)


def test_fe_l_stack_opens_on_iron_la():
    r = viewer.default_xrf_roi(_Info("Fe_l3l2_fine", energies=[700.0, 720.0]))
    assert r["line"] == "Fe_La" and r["energy"] == 705.0


def test_si_k_stack():
    r = viewer.default_xrf_roi(_Info("si_k_scan", energies=[1830.0, 1860.0]))
    assert r["line"] == "Si_Ka"


def test_unknown_scan_falls_back_to_o_ka():
    # window contains no edge onset (the N K edge is at 398 eV: use 300-380)
    r = viewer.default_xrf_roi(_Info("random_scan", energies=[300.0, 380.0]))
    assert r["line"] == "O_Ka" and r["basis"] == "fallback"
    assert list(viewer.DEFAULT_XRF_ROI) == [r["lo"], r["hi"]]


def test_fallback_scan_outside_the_line_window():
    # a 300-380 eV scan has no edge and no O K-alpha: the window stays a real
    # window around the fallback line rather than collapsing to a point
    r = viewer.default_xrf_roi(_Info("random_scan", energies=[300.0, 380.0]))
    assert r["line"] == "O_Ka" and r["basis"] == "fallback"
    assert (r["lo"], r["hi"]) == (474.9, 574.9)


def test_flat_map_uses_excitation():
    r = viewer.default_xrf_roi(_Info("Fe_l_map", excitation=708.0))
    assert r["line"] == "Fe_La" and r["lo"] <= 708.0 <= r["hi"]


def test_to_dict_serves_the_edge_window():
    # the acceptance checklist: the page a browser opens must start on the
    # edge-based window - xrf_roi_default can no longer be the hardcoded
    # O K-alpha constant for scans whose edge says otherwise
    info = viewer.ScanInfo(path="/nonexistent", kind="map", h5_file=None,
                           scan_name="Fe_l3l2_fine",
                           completed_energies=[700.0, 720.0])
    d = info.to_dict()
    assert d["xrf_roi_info"]["line"] == "Fe_La"
    assert d["xrf_roi_default"] == [d["xrf_roi_info"]["lo"],
                                    d["xrf_roi_info"]["hi"]]
    assert d["xrf_roi_default"] != list(viewer.DEFAULT_XRF_ROI)
    # a scan with no identifiable edge still gets the historic window
    d2 = viewer.ScanInfo(path="/nonexistent", kind="map", h5_file=None,
                         scan_name="random_scan",
                         completed_energies=[300.0, 380.0]).to_dict()
    assert d2["xrf_roi_default"] == list(viewer.DEFAULT_XRF_ROI)
