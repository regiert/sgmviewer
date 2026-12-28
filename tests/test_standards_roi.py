"""Default XRF window per scan (standards.default_xrf_roi)."""
from sgmcore import standards


def test_fallback_is_o_ka():
    r = standards.default_xrf_roi("random_scan", None, None)
    assert (r["line"], r["basis"]) == ("O_Ka", "fallback")
    assert (r["lo"], r["hi"]) == (round(524.9 - standards.K_LINE_HALF_EV, 1),
                                  round(524.9 + standards.K_LINE_HALF_EV, 1))


def test_c_k_scan_opens_on_carbon_ka():
    r = standards.default_xrf_roi("094556_C_k_fine_stack", None, None)
    assert (r["line"], r["edge"]) == ("C_Ka", "C K")
    assert r["energy"] == 277.0 and r["basis"].startswith("name")
    assert r["lo"] < 277.0 < r["hi"]
    # a carbon K scan runs from just above the edge (284 eV); the window is
    # clipped to the scanned range so it never shows dead energy
    r = standards.default_xrf_roi("094556_C_k_fine_stack", 284.2, 300.0)
    assert (r["lo"], r["hi"]) == (284.2, 300.0)


def test_fe_l_scan_opens_on_iron_la():
    r = standards.default_xrf_roi("101010_Fe_l3l2_map", None, None)
    assert r["line"] == "Fe_La" and r["energy"] == 705.0
    assert r["half_ev"] == standards.L_LINE_HALF_EV


def test_si_k_scan():
    r = standards.default_xrf_roi("si_k_stack", None, None)
    assert (r["line"], r["energy"]) == ("Si_Ka", 1740.0)


def test_window_from_energy_when_name_says_nothing():
    # a 530-560 eV window contains only the O K edge
    r = standards.default_xrf_roi("scan_1", 530.0, 560.0)
    assert r["edge"] == "O K" and r["line"] == "O_Ka" and r["basis"] == "energy: O K"


def test_name_wins_over_ambiguous_window():
    r = standards.default_xrf_roi("Fe_l3l2_sample", 270.0, 720.0)
    assert r["edge"] == "Fe L3L2" and r["line"] == "Fe_La"


def test_ambiguous_window_without_name_falls_back():
    r = standards.default_xrf_roi("unknown", 270.0, 720.0)
    assert r["line"] == "O_Ka" and r["basis"] == "fallback"


def test_never_crosses_zero():
    r = standards.default_xrf_roi("b_k_map", None, None)
    assert r["line"] == "B_Ka" and r["energy"] == 183.3
    assert r["lo"] >= 0.0 and r["lo"] < r["energy"] < r["hi"]


def test_table_line_energies_match_the_library():
    # every EDGE_LINE entry must name a real line in the fit library (except
    # the documented library gaps: B and F, whose K-alpha lines are outside
    # the current detector library) and its energy must match
    from sgmcore.xrf import LINES
    gap = {"B K", "F K"}
    for edge, (line, ev) in standards.EDGE_LINE.items():
        if edge in gap:
            continue
        assert line in LINES, edge
        assert abs(LINES[line] - ev) < 0.5, (edge, line, LINES[line], ev)
