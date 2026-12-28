"""Unit tests for sgmcore.standards: edge inference and role guessing.

Real names and windows come from prj42G15399 / prj42G15188 / prj40G14618
(the scientist's test projects), so the tricky cases are the real ones.
"""

from sgmcore import standards


# ---------------- edge from name ----------------

def test_name_tokens():
    assert standards.edge_from_name("092259_D1_F_SR_R_c_k_coarse_stack") == ["C K"]
    assert standards.edge_from_name("183120_D1_C_RA2_R_fe_l3l2_fine_stack") == ["Fe L3L2"]
    assert standards.edge_from_name("085936_D1_C_RA2_R_as_l3l2_coarse_stack") == ["As L3L2"]
    assert standards.edge_from_name("195107_D1_C_PA2_R_as_l3_fine_stack") == ["As L3"]
    assert standards.edge_from_name("104246_ref_SodiumArsenite_o_k_fine_stack") == ["O K"]
    # core-level naming: o1s / n1s are K edges
    assert standards.edge_from_name("PhotoDiode_o1s_stack") == ["O K"]
    assert standards.edge_from_name("PhotoDiode_n1s_stack") == ["N K"]


def test_name_tokens_no_false_positives():
    # sample IDs and words must not parse as element+shell tokens
    assert standards.edge_from_name("143247_D1_C_RA2_R_as_l3_fine_stack".replace("_as_l3", "")) == []
    assert standards.edge_from_name("035710_AB1_Sample1_as_l3_fine_stack")[0] == "As L3"
    assert standards.edge_from_name("095739_ZY-2-PWD_o_k_coarse_stack") == ["O K"]
    # "c" alone with no shell token, and non-element two-letter words
    assert standards.edge_from_name("230715_photo_diode_o_k_fine_stack") == ["O K"]
    assert standards.edge_from_name("182145_BSC_40_N_1_fe_l3l2_fine_stack") == ["Fe L3L2"]


# ---------------- edges in window ----------------

def test_window_matching():
    assert standards.edges_in_window(270, 320) == ["C K"]
    assert standards.edges_in_window(695, 745) == ["Fe L3L2"]
    assert standards.edges_in_window(520, 580) == ["O K"]
    # the coarse As window (1300-1380) does contain the Mg K onset (1306 eV)
    # - evidence, not proof, which is exactly the point of candidates
    assert standards.edges_in_window(1300, 1380) == ["Mg K"]
    assert standards.edges_in_window(1315, 1360) == []  # above the As L3 onset
    assert standards.edges_in_window(None, None) == []


def test_window_overlap_is_ambiguous():
    # a window spanning F K and Fe L3L2 contains two edges: candidates, no decision
    hits = standards.edges_in_window(680, 750)
    assert "F K" in hits and "Fe L3L2" in hits


# ---------------- combined guess ----------------

def test_guess_name_and_energy_agree():
    g = standards.guess_edge("092259_D1_F_SR_R_c_k_coarse_stack", 270, 320)
    assert g["edge"] == "C K" and g["confidence"] == "name+energy"


def test_guess_name_only_above_onset():
    # As L3 scans sit above the As L3 onset (1310-1380 eV): the name is all
    # there is, and the guess must say so
    g = standards.guess_edge("195107_D1_C_PA2_R_as_l3_fine_stack", 1315, 1360)
    assert g["edge"] == "As L3" and g["confidence"] == "name"


def test_guess_energy_only():
    g = standards.guess_edge("230715_mystery_stack", 695, 745)
    assert g["edge"] == "Fe L3L2" and g["confidence"] == "energy"


def test_guess_conflict():
    # name says C K but the window is an Fe L window: user decides
    g = standards.guess_edge("badly_named_c_k_stack", 695, 745)
    assert g["confidence"] == "conflict"
    assert "C K" in g["candidates"] and "Fe L3L2" in g["candidates"]


def test_guess_ambiguous_window():
    g = standards.guess_edge("mystery_stack", 680, 750)
    assert g["edge"] is None and g["confidence"] == "ambiguous"
    assert len(g["candidates"]) >= 2


def test_guess_no_information():
    g = standards.guess_edge("182145_BSC_40_N_1_fe_l3l2_fine_stack", 2000, 2100)
    assert g["edge"] == "Fe L3L2" and g["confidence"] == "name"
    g2 = standards.guess_edge("random_sample_stack", 3000, 3100)
    assert g2["edge"] is None and g2["confidence"] == "none"


# ---------------- role ----------------

def test_role_standards():
    assert standards.guess_role("154123_boron_nitride_c_k_fine_stack")["role"] == "standard"
    assert standards.guess_role("230715_photo_diode_o_k_fine_stack")["role"] == "standard"
    assert standards.guess_role("185109_Carbon tape_o_k_fine_stack")["role"] == "standard"
    assert standards.guess_role("115342_ref_SodiumArsenite_as_l3_fine_stack")["role"] == "standard"
    assert standards.guess_role("ref_something_else")["role"] == "standard"


def test_role_default_is_sample():
    r = standards.guess_role("143247_D1_C_RA2_R_as_l3_fine_stack")
    assert r["role"] == "sample" and r["basis"] == "default"
    assert standards.guess_role("035710_AB1_Sample1_as_l3_fine_stack")["role"] == "sample"


def test_role_basis_is_informative():
    assert "bn" in standards.guess_role("154123_boron_nitride_c_k_fine_stack")["basis"]
    assert "compound" in standards.guess_role("115342_ref_SodiumArsenite_as_l3_fine_stack")["basis"]