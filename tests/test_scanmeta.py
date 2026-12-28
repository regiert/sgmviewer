"""scanmeta.extract_scan_meta: the h5-attr -> scan metadata chain."""
import json

from sgmcore import scanmeta


def test_energy_attr_wins():
    r = scanmeta.extract_scan_meta({"energy": 650.0177, "plan_name": "map"})
    assert r["excitation"] == 650.0177
    assert r["excitation_source"] == "energy"
    assert r["plan_name"] == "map"


def test_bytes_attrs_are_decoded():
    r = scanmeta.extract_scan_meta({b"energy": b"560.02", b"plan_name": b"map"})
    assert r["excitation"] == 560.02
    assert r["plan_name"] == "map"


def test_zero_energy_falls_through():
    # some files encode a placeholder 0.00eV: never trust it
    r = scanmeta.extract_scan_meta(
        {"energy": 0.0,
         "Beamline state": json.dumps({"sgm_state": {"energy_readback": 1050.03}})})
    assert r["excitation"] == 1050.03
    assert r["excitation_source"] == "beamline"


def test_beamline_state_json_string():
    md = {"Beamline state": json.dumps(
        {"Motor positions": {"var": 974.0},
         "sgm_state": {"energy_readback": 410.01}})}
    r = scanmeta.extract_scan_meta(md)
    assert r["excitation"] == 410.01
    assert r["excitation_source"] == "beamline"


def test_beamline_state_plain_dict_with_sgm_key():
    md = {"beamline_state": {"sgm": {"en": 1320.02}}}
    assert scanmeta.extract_scan_meta(md)["excitation"] == 1320.02


def test_broken_beamline_state_is_ignored():
    md = {"Beamline state": "{not json", "plan_name": "map"}
    r = scanmeta.extract_scan_meta(md)
    assert r["excitation"] is None
    assert r["plan_name"] == "map"


def test_scan_name_token():
    r = scanmeta.extract_scan_meta({}, scan_name="HestiaBarleySection_map_650eV")
    assert r["excitation"] == 650.0
    assert r["excitation_source"] == "scan_name"


def test_h5_name_fallback_after_scan_name():
    r = scanmeta.extract_scan_meta(
        {}, scan_name="091422_Test1_map",
        h5_name="Test1_map_2026-11-28_091422_560.02eV.h5")
    assert r["excitation"] == 560.02
    assert r["excitation_source"] == "h5_name"


def test_scan_name_wins_over_h5_name():
    r = scanmeta.extract_scan_meta({}, scan_name="x_map_720eV",
                                   h5_name="y_650.00eV.h5")
    assert r["excitation"] == 720.0
    assert r["excitation_source"] == "scan_name"


def test_nothing_found_is_all_none():
    r = scanmeta.extract_scan_meta({"plan_type": "generator"})
    assert r == {"excitation": None, "excitation_source": None,
                 "plan_name": None, "plan_type": "generator"}


def test_garbage_energy_is_not_a_value():
    r = scanmeta.extract_scan_meta({"energy": "n/a"})
    assert r["excitation"] is None