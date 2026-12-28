"""Flat gen-3 scan metadata enrichment (maps/surveys without eV subdirs).

The scanner reads the excitation energy and plan name from the h5's group
attributes (the walk's only payload read), stores them in ``scans.signals``
and the project API exposes them, so the energy-range column can be filled
for flat scans. ``ev_min``/``ev_max`` stay NULL there on purpose: edge
inference keys off those columns and a flat map has no scanned window.
"""
import json
import os
import sqlite3

import h5py
import pytest

from sgmviewer import access, scanner, web


def _make_h5(path, attrs, groups=("scan_metadata",), file_attrs=None):
    """Minimal h5: attr mapping on the metadata group(s) (+ file attrs)."""
    with h5py.File(path, "w", libver="latest") as f:
        for k, v in (file_attrs or {}).items():
            f.attrs[k] = v
        for g in groups:
            grp = f.create_group(g)
            for k, v in attrs.items():
                grp.attrs[k] = v
    return path


def _flat_dir(root, name="120000_test_map", h5_name=None, **attrs):
    d = os.path.join(root, "raw", "2026-01-01", name)
    os.makedirs(d, exist_ok=True)
    base = {"energy": 650.0177, "plan_name": "map", "plan_type": "generator"}
    base.update(attrs)
    _make_h5(os.path.join(d, h5_name or f"{name}_2026-01-01_120000_650.00eV.h5"),
             base)
    return d


# --- flat_scan_meta / _h5_attrs -------------------------------------------

def test_flat_scan_meta_reads_excitation(tmp_path):
    d = _flat_dir(str(tmp_path))
    meta = scanner.flat_scan_meta(d, "120000_test_map")
    assert meta["excitation"] == pytest.approx(650.0177)
    assert meta["excitation_source"] == "energy"
    assert meta["plan_name"] == "map"
    assert meta["plan_type"] == "generator"


def test_flat_scan_meta_missing_h5(tmp_path):
    d = os.path.join(str(tmp_path), "raw", "2026-01-01", "120000_empty_map")
    os.makedirs(d)
    assert scanner.flat_scan_meta(d, "120000_empty_map") == {}


def test_flat_scan_meta_broken_h5_is_quiet(tmp_path):
    # one corrupt file must never kill a rescan
    d = os.path.join(str(tmp_path), "raw", "2026-01-01", "120000_broken_map")
    os.makedirs(d)
    with open(os.path.join(d, "x.h5"), "wb") as f:
        f.write(b"this is not an hdf5 file")
    assert scanner.flat_scan_meta(d, "120000_broken_map") == {}


def test_flat_scan_meta_prefers_scan_name_token(tmp_path):
    # no energy attr anywhere: fall back to the scan-name token, then the
    # h5 file name
    root = str(tmp_path)
    d1 = os.path.join(root, "raw", "2026-01-01", "120000_x_720eV_map")
    os.makedirs(d1)
    _make_h5(os.path.join(d1, "x.h5"), {"plan_name": "map"})
    m = scanner.flat_scan_meta(d1, "120000_x_720eV_map")
    assert m["excitation"] == 720.0
    assert m["excitation_source"] == "scan_name"

    d2 = os.path.join(root, "raw", "2026-01-01", "120000_y_map")
    os.makedirs(d2)
    _make_h5(os.path.join(d2, "y_2026-01-01_120000_410.01eV.h5"),
             {"plan_name": "map"})
    m = scanner.flat_scan_meta(d2, "120000_y_map")
    assert m["excitation"] == pytest.approx(410.01)
    assert m["excitation_source"] == "h5_name"


def test_flat_scan_meta_skips_directories(tmp_path):
    # a *directory* named *.h5 must not be opened as a file
    d = _flat_dir(str(tmp_path))
    os.makedirs(os.path.join(d, "decoy.h5"))
    meta = scanner.flat_scan_meta(d, "120000_test_map")
    assert meta["excitation"] == pytest.approx(650.0177)


def test_flat_scan_meta_does_not_recurse(tmp_path):
    # an h5 only inside a subdir (flat scans have none by definition):
    # the top-level read finds nothing
    d = os.path.join(str(tmp_path), "raw", "2026-01-01", "120000_nested_map")
    os.makedirs(os.path.join(d, "650_00eV"))
    _make_h5(os.path.join(d, "650_00eV", "inner.h5"), {"energy": 650.0})
    assert scanner.flat_scan_meta(d, "120000_nested_map") == {}


def test_scan_meta_group_attrs_override_file_attrs(tmp_path):
    path = str(tmp_path / "x.h5")
    _make_h5(path, {"energy": 2.0}, groups=("scan_metadata",),
             file_attrs={"energy": 1.0, "plan_name": "fileplan"})
    attrs = scanner._h5_attrs(path)
    assert attrs["energy"] == 2.0            # group wins over file
    assert attrs["plan_name"] == "fileplan"  # file-only keys survive


def test_scan_meta_stack_metadata_wins(tmp_path):
    path = str(tmp_path / "z.h5")
    with h5py.File(path, "w", libver="latest") as f:
        f.create_group("stack_metadata").attrs["energy"] = 10.0
        f.create_group("scan_metadata").attrs["energy"] = 20.0
    assert scanner._h5_attrs(path)["energy"] == 10.0


# --- full walk + project API ----------------------------------------------

@pytest.fixture
def flat_catalog(tmp_path):
    """A user-layout catalogue with one flat map scan (real h5)."""
    root = tmp_path / "data"
    _flat_dir(str(root / "prjFLAT00001"), name="120000_sample_survey",
              h5_name="sample_survey_2026-01-01_120000_1050.03eV.h5",
              energy=1050.03, plan_name="map")
    db = str(tmp_path / "cat.db")
    rc = scanner.main(["--data-root", str(root), "--db", db,
                       "--layout", "user", "--workers", "1"])
    assert rc == 0
    return str(root), db


def _api_project(root, db, name="prjFLAT00001"):
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = root
    web.STATE["mode"] = "staff"
    web.STATE["scope"] = access.Scope("staff", root)
    try:
        return web.api_project(name)
    finally:
        web.STATE.clear()
        web.STATE.update(saved)


def test_api_project_exposes_flat_meta(flat_catalog):
    root, db = flat_catalog
    s = _api_project(root, db)["scans"][0]
    assert s["name"] == "120000_sample_survey"
    assert s["kind"] == "map"
    assert s["ev_min"] is None               # the scanned-window columns
    assert s["ev_max"] is None               # stay NULL for flat maps
    assert s["excitation"] == pytest.approx(1050.03)
    assert s["plan_name"] == "map"
    assert "signals" not in s                # parsed out of the payload


def test_flat_meta_is_additive_to_signals(flat_catalog):
    root, db = flat_catalog
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        sig = json.loads(con.execute(
            "SELECT signals FROM scans WHERE project='prjFLAT00001'"
        ).fetchone()[0])
    finally:
        con.close()
    # the existing classification keys survive alongside the new ones
    assert sig["rationale"].startswith("flat dir")
    assert sig["day"] == "2026-01-01"
    assert sig["hint"] == "survey"           # survey name hint kept
    assert "structure" in sig
    assert sig["excitation"] == pytest.approx(1050.03)
    assert sig["plan_name"] == "map"
    assert sig["excitation_source"] == "energy"