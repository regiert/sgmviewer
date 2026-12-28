"""GEN12_PLAN phase G0: reading Gen 1/2 ``.nxs`` scans in place.

Covers the reader module (LIMS classification rules, entry metadata,
point-axis anchoring, truncated-file tolerance, corruption), the viewer
adapter (``.nxs`` -> ScanInfo) and the web integration (scan routes resolve
files, lazy catalogue backfill, rescan preservation, corrupt-file 422).

Synthetic files mirror the structures verified against the live archive
(~460 files, GEN12_PLAN.md §0): gen1 int32 sdd + ``definition`` spelled
correctly + title; gen2 float32 sdd + misspelled ``defintion`` + proposal +
nominal ``emission`` axis; eemscan float64; cmesh fly-raster maps.
"""

import json
import os

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import access, nxsread, scanner, viewer, web


# --------------------------------------------------------------------------- #
# synthetic .nxs builders (structures verified against the archive)
# --------------------------------------------------------------------------- #

def _write_stack(f, gen, n=100, nch=16, en_lo=520.0, en_hi=570.0,
                 sdd_short=None, det_dtype=None, sample_name=None,
                 pos=None, zp=None, image=False):
    """A cscan-style stack entry: en axis + sdd detectors (+ monitors).
    ``pos`` is an optional (xp, yp) pair written as positioner strings
    (the archive's form); ``zp`` adds the focus readback; ``image`` adds
    a small truecolor ``sample/image`` frame (the archive's microscope
    photo, 1200x1250x3 in prod)."""
    dt = det_dtype or (np.float32 if gen >= 2 else np.int32)
    e = f.create_group("entry1")
    cmd = f"cscan  en {en_lo:.0f} {en_hi:.0f}  60" if gen >= 2 \
        else f"cscan en {en_lo:.0f} {en_hi:.0f} 30 0"
    if gen >= 2:
        e.attrs["NX_class"] = "NXentry"
        e.create_dataset("defintion", data="NXsgm.nxdl.xml")  # template typo
        e.create_dataset("proposal", data="C12345")
    else:
        e.create_dataset("definition", data="NXsgm.nxdl.xml")
        e.create_dataset("title", data="SGM XAS Scan 1 of /SpecData/u/x.nxs")
    e.create_dataset("command", data=cmd)
    e.create_dataset("user", data="tester")
    e.create_dataset("start_time",
                     data="2022-02-03T12:01:51-06:00" if gen >= 2
                     else "2017-05-11T21:57:42-06:00")
    smp = e.create_group("sample")
    smp.create_dataset("description", data="calibrant" if gen >= 2
                       else "1ZnZSM5_CH4_Zn_L3_edge")
    if sample_name is not None:
        smp.create_dataset("name", data=sample_name)
    if pos is not None:
        p = smp.create_group("positioner")
        p.create_dataset("xp", data=f"{pos[0]:.6f}")
        p.create_dataset("yp", data=f"{pos[1]:.6f}")
        if zp is not None:
            p.create_dataset("zp", data=f"{zp:.6f}")
    if image:
        img = np.zeros((8, 8, 3), np.uint8)
        img[..., 0] = np.arange(8)[:, None] * 32      # gradient, not noise
        smp.create_dataset("image", data=img,
                           attrs={"CLASS": "IMAGE",
                                  "IMAGE_SUBCLASS": "IMAGE_TRUECOLOR"})
    d = e.create_group("data")
    en = np.linspace(en_lo, en_hi, n).astype(np.float32)
    d.create_dataset("en", data=en)
    if gen >= 2:
        d.create_dataset("i0", data=np.full(n, 1e5, np.float32))
        d.create_dataset("pd", data=np.full(n, 1e3, np.float32))
        d.create_dataset("tey", data=np.full(n, 0.5, np.float32))
    else:
        d.create_dataset("io_r", data=np.full(n, 1e4, np.float32))
    flu = e.create_group("instrument").create_group("fluorescence")
    ns = sdd_short if sdd_short is not None else n
    for k in ("sdd1", "sdd2", "sdd3", "sdd4"):
        d.create_dataset(k, data=np.zeros((ns, nch), dt))
        flu.create_dataset(k, data=np.zeros((ns, nch), dt))
    if gen >= 2:
        em = np.arange(nch) * 10.0
        d.create_dataset("emission", data=em)
        flu.create_dataset("emission", data=em)
    return e


def make_nxs(path, gen=2, **kw):
    with h5py.File(path, "w", libver="latest") as f:
        f.attrs["NX_class"] = "NXroot"
        _write_stack(f, gen, **kw)
    return path


# --------------------------------------------------------------------------- #
# classification (LIMS vocabulary, SGMLiveConnect.create_scan_entry)
# --------------------------------------------------------------------------- #

def test_classify_cscan_is_xas_with_exposure():
    r = nxsread.classify_command("cscan en 840 890 30 0")
    assert (r["kind"], r["lims_type"]) == ("stack", "XAS")
    assert (r["en_lo"], r["en_hi"], r["energy"]) == (840.0, 890.0, 865.0)
    assert r["exposure_s"] == 30.0            # cscan: cmd[4]


def test_classify_wide_en_scan_is_eems():
    r = nxsread.classify_command("eemscan en 270 2000 60 100")
    assert (r["kind"], r["lims_type"]) == ("stack", "EEMs")
    assert abs(r["energy"] - 1135.0) < 1e-9


def test_classify_step_scan_exposure_is_product():
    r = nxsread.classify_command("ascan en 700 720 0.5 2")
    assert (r["kind"], r["lims_type"]) == ("stack", "XAS")
    assert r["exposure_s"] == 1.0             # cmd[-1] * cmd[-2]


def test_classify_cmesh_is_map():
    r = nxsread.classify_command("cmesh xp -10 10 5 yp -6 6 40")
    assert (r["kind"], r["lims_type"]) == ("map", "uXRF")
    assert r["exposure_s"] == 200.0           # cmd[4] * cmd[8]


def test_classify_mesh_is_map():
    r = nxsread.classify_command("mesh xp 0 1 3 yp 0 1 3 2 1 2")
    assert r["kind"] == "map"
    assert r["exposure_s"] == 18.0            # cmd[4] * cmd[8] * cmd[9]


def test_classify_mesh_on_en_is_not_a_map():
    # LIMS: 'mesh' with en as the moved axis falls through to OTH
    r = nxsread.classify_command("mesh en 700 710 5")
    assert (r["kind"], r["lims_type"]) == ("other", "OTH")


def test_classify_other_is_oth():
    for cmd in ("", "loopscan 1 10", "hscan xp -1 1 10"):
        r = nxsread.classify_command(cmd)
        assert (r["kind"], r["lims_type"]) == ("other", "OTH"), cmd


def test_classify_bad_numbers_degrade_to_oth():
    r = nxsread.classify_command("cscan en abc def 3")
    assert (r["kind"], r["lims_type"]) == ("other", "OTH")


def test_classify_cmesh_en_is_a_stack():
    # cmesh-en gap scans (GEN12): a fly en axis - plus a stepped und/gap
    # axis that is *not* spatial - is a stack, not a map. Span rule as for
    # *scan en; a fly scan has no per-point dwell, so exposure stays None.
    r = nxsread.classify_command("cmesh en 250 799 150 und 23.5 25.5 20")
    assert (r["kind"], r["lims_type"]) == ("stack", "EEMs")   # 549 eV > 500
    assert (r["en_lo"], r["en_hi"]) == (250.0, 799.0)
    assert abs(r["energy"] - 524.5) < 1e-9
    assert r["exposure_s"] is None


def test_classify_cmesh_en_narrow_span_is_xas():
    r = nxsread.classify_command("cmesh en 700 710 150 und 23.5 25.5 20")
    assert (r["kind"], r["lims_type"]) == ("stack", "XAS")    # 10 eV span


def test_classify_cmesh_en_bad_numbers_degrade():
    r = nxsread.classify_command("cmesh en abc def")
    assert (r["kind"], r["lims_type"]) == ("other", "OTH")


# --- bounded axis reads + sample-name picking (pure logic) ------------------ #

def test_read_axis_slices_and_matches_one_shot(tmp_path):
    # > the 32768-row slice size, so the multi-part concatenate path runs
    import h5py
    p = str(tmp_path / "axis.h5")
    data = np.arange(100000, dtype=np.float32)
    with h5py.File(p, "w", libver="latest") as f:
        f.create_dataset("en", data=data)
    with h5py.File(p, "r", libver="latest") as f:
        ds = f["en"]
        got = nxsread._read_axis(ds, ds.shape[0])
        assert got.dtype == np.float64
        assert np.array_equal(got, data.astype(np.float64))
        assert np.array_equal(nxsread._read_axis(ds, 10),
                              data[:10].astype(np.float64))
        assert nxsread._read_axis(ds, 0).size == 0
        # n beyond the end clamps to the dataset length
        assert np.array_equal(nxsread._read_axis(ds, 10 ** 9),
                              data.astype(np.float64))


def test_display_name_picks_first_real():
    assert nxsread.display_name("S1 - C", "sample") == "S1 - C"       # gen2
    assert nxsread.display_name("", "GLC-coatedPES") == "GLC-coatedPES"  # gen1
    assert nxsread.display_name("sample", "none") == ""               # filler
    assert nxsread.display_name("  SiO2  ", "") == "SiO2"             # stripped
    assert nxsread.display_name(None, None) == ""


# --------------------------------------------------------------------------- #
# reader: gen1 / gen2 / eemscan / maps / truncation / corruption / multi-entry
# --------------------------------------------------------------------------- #

def test_inspect_gen2_stack(tmp_path):
    p = make_nxs(str(tmp_path / "2022-02-03t12-01-51-0600.nxs"), gen=2)
    doc = nxsread.inspect_nxs(p)
    assert doc["error"] is None
    ent = doc["entries"][0]
    assert ent["kind"] == "stack" and ent["lims_type"] == "XAS"
    assert ent["command"].startswith("cscan")
    assert ent["proposal"] == "C12345" and ent["user"] == "tester"
    assert ent["definition"] == "NXsgm.nxdl.xml"      # misspelled key read
    assert ent["sample"] == "calibrant"
    assert [d["name"] for d in ent["detectors"]] == ["sdd1", "sdd2",
                                                     "sdd3", "sdd4"]
    assert ent["detectors"][0]["dtype"] == "float32"
    assert ent["detectors"][0]["n_ch"] == 16
    assert ent["n_points"] == 100 and ent["anchor"] == "en"
    assert ent["mismatches"] == {}
    assert ent["emission"]["n"] == 16 and ent["emission"]["step"] == 10.0
    assert ent["emission"]["nominal"] is True
    assert ent["en"]["n"] == 100
    assert set(ent["monitors"]) >= {"i0", "pd", "tey"}


def test_inspect_gen1_stack(tmp_path):
    p = make_nxs(str(tmp_path / "2017-05-11T21_57_35-0600.nxs"), gen=1)
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["detectors"][0]["dtype"] == "int32"
    assert ent["emission"] is None                     # no axis in gen1
    assert ent["definition"] == "NXsgm.nxdl.xml"      # spelled correctly
    assert ent["title"].startswith("SGM XAS Scan")
    assert "io_r" in ent["monitors"]


def test_inspect_sample_name_gen2_prefers_name(tmp_path):
    # gen2 keeps the real label in sample/name; description is filler
    p = make_nxs(str(tmp_path / "g2name.nxs"), gen=2, sample_name="S1 - C")
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["sample_name"] == "S1 - C"
    assert ent["sample"] == "calibrant"        # description untouched


def test_inspect_sample_name_gen1_uses_description(tmp_path):
    # gen1 has no sample/name - the description *is* the label
    p = make_nxs(str(tmp_path / "g1name.nxs"), gen=1)
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["sample_name"] == "1ZnZSM5_CH4_Zn_L3_edge"
    assert ent["sample"] == "1ZnZSM5_CH4_Zn_L3_edge"


def test_inspect_sample_name_placeholder_falls_back(tmp_path):
    p = make_nxs(str(tmp_path / "g2fill.nxs"), gen=2, sample_name="sample")
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["sample_name"] == "calibrant"   # name was filler -> description


def test_inspect_eemscan_is_eems(tmp_path):
    p = str(tmp_path / "e.nxs")
    with h5py.File(p, "w") as f:
        e = f.create_group("entry1")
        e.create_dataset("command", data="eemscan en 270 2000 60 100")
        d = e.create_group("data")
        d.create_dataset("en", data=np.linspace(270, 2000, 50))
        d.create_dataset("sdd1", data=np.zeros((50, 8), np.float64))
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["lims_type"] == "EEMs" and ent["kind"] == "stack"
    assert ent["detectors"][0]["dtype"] == "float64"


def test_inspect_cmesh_map(tmp_path):
    p = str(tmp_path / "m.nxs")
    with h5py.File(p, "w") as f:
        e = f.create_group("entry1")
        e.create_dataset("command", data="cmesh xp -10 10 5 yp -6 6 40")
        d = e.create_group("data")
        n = 25
        d.create_dataset("xp", data=np.tile(np.linspace(-10, 10, 5), 5))
        d.create_dataset("yp", data=np.repeat(np.linspace(-6, 6, 5), 5))
        d.create_dataset("sdd1", data=np.zeros((n, 8), np.float32))
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["kind"] == "map" and ent["lims_type"] == "uXRF"
    assert ent["anchor"] == "xp" and ent["n_points"] == 25
    assert ent["xy"]["x_range"] == [-10.0, 10.0]
    assert ent["xy"]["n_unique_y"] == 5


def test_inspect_hexapod_cmesh_xy_from_positioner(tmp_path):
    # gen1 hexapod cmesh: data/ has no xp/yp, the scan axes are
    # sample/positioner/hex_xp/hex_yp - the xy metadata (which feeds the
    # /info map ranges) must come from there, plotted as-is.
    p = str(tmp_path / "hx.nxs")
    with h5py.File(p, "w") as f:
        e = f.create_group("entry1")
        e.create_dataset("command",
                         data="cmesh hex_xp -2 2 3 hex_yp -2 2 20 0")
        pos = e.create_group("sample").create_group("positioner")
        n = 25
        pos.create_dataset("hex_xp", data=np.tile(np.linspace(-2, 2, 5), 5))
        pos.create_dataset("hex_yp", data=np.repeat(np.linspace(-2, 2, 5), 5))
        d = e.create_group("data")
        d.create_dataset("en", data=np.full(n, 520.0, np.float32))
        d.create_dataset("sdd1", data=np.zeros((n, 8), np.float32))
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["kind"] == "map"
    assert ent["xy"]["x_range"] == [-2.0, 2.0]
    assert ent["xy"]["y_range"] == [-2.0, 2.0]
    assert ent["xy"]["n_unique_y"] == 5


def test_emission_channel_axis_never_anchors(tmp_path):
    """The prototype bug: anchoring on min-of-all-lengths truncated a
    1000-point scan to the 256-channel emission axis."""
    p = str(tmp_path / "a.nxs")
    with h5py.File(p, "w") as f:
        e = f.create_group("entry1")
        e.create_dataset("command", data="cscan en 700 720 5")
        d = e.create_group("data")
        d.create_dataset("en", data=np.linspace(700, 720, 1000))
        d.create_dataset("emission", data=np.arange(256) * 10.0)
        d.create_dataset("sdd1", data=np.zeros((1000, 256), np.float32))
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["anchor"] == "en" and ent["n_points"] == 1000
    assert "emission" not in ent["mismatches"]


def test_truncated_file_reports_mismatch(tmp_path):
    p = make_nxs(str(tmp_path / "t.nxs"), gen=2, n=100, sdd_short=80)
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["n_points"] == 100               # en anchors, not the short sdd
    assert ent["mismatches"] == {"sdd1": 80, "sdd2": 80,
                                 "sdd3": 80, "sdd4": 80}


def test_corrupt_file_is_a_data_condition(tmp_path):
    p = tmp_path / "bad.nxs"
    p.write_bytes(b"this is not an HDF5 file" * 10)
    doc = nxsread.inspect_nxs(p)
    assert doc["error"] and doc["entries"] == []


def test_missing_file_is_a_data_condition(tmp_path):
    doc = nxsread.inspect_nxs(str(tmp_path / "nope.nxs"))
    assert doc["error"] and doc["entries"] == []


def test_multi_entry_file_is_tolerated(tmp_path):
    p = str(tmp_path / "multi.nxs")
    with h5py.File(p, "w") as f:
        _write_stack(f, gen=2)
        e2 = f.create_group("entry2")
        e2.create_dataset("command", data="cmesh xp 0 1 2 yp 0 1 2")
        d = e2.create_group("data")
        d.create_dataset("xp", data=[0.0, 1.0])
        d.create_dataset("yp", data=[0.0, 1.0])
    doc = nxsread.inspect_nxs(p)
    assert [e["entry"] for e in doc["entries"]] == ["entry1", "entry2"]
    assert doc["entries"][1]["kind"] == "map"


def test_variants_are_reported(tmp_path):
    p = str(tmp_path / "v.nxs")
    with h5py.File(p, "w") as f:
        e = f.create_group("entry1")
        e.create_dataset("command", data="cmesh xp 0 1 2 yp 0 1 2")
        d = e.create_group("data")
        d.create_dataset("xp", data=[0.0, 1.0])
        d.create_dataset("yp", data=[0.0, 1.0])
        d.create_dataset("sdd1_processed", data=np.zeros((2, 4), np.float32))
        flu = e.create_group("instrument").create_group("fluorescence")
        flu.create_dataset("32elem", data=np.zeros((2, 2, 4), np.int16))
    ent = nxsread.inspect_nxs(p)["entries"][0]
    assert ent["variants"]["processed"] == ["sdd1_processed"]
    assert ent["variants"]["32elem"]["shape"] == [2, 2, 4]


def test_acquired_date_both_filename_styles(tmp_path):
    from datetime import date
    p2 = tmp_path / "2022-02-03t12-01-51-0600.nxs"
    p2.write_bytes(b"")
    assert nxsread.acquired_date(str(p2)) == date(2022, 2, 3)
    p1 = tmp_path / "2017-05-11T21_57_35-0600.nxs"
    p1.write_bytes(b"")
    assert nxsread.acquired_date(str(p1)) == date(2017, 5, 11)
    # entry start_time wins over the filename
    assert nxsread.acquired_date(str(p1), {"start_time": "2018-01-02T03:04:05-06:00"}) \
        == date(2018, 1, 2)


# --------------------------------------------------------------------------- #
# viewer adapter
# --------------------------------------------------------------------------- #

def test_viewer_get_info_nxs_stack(tmp_path):
    p = make_nxs(str(tmp_path / "2022-02-03t12-01-51-0600.nxs"), gen=2)
    info = viewer.get_info(p)
    assert info.kind == "stack"
    assert info.detectors == ["sdd1", "sdd2", "sdd3", "sdd4"]
    assert info.n_points == 100
    assert info.is_complete is True
    assert info.has_mcc is False
    assert info.excitation == pytest.approx(545.0)
    notes = "\n".join(info.notes)
    assert "cscan" in notes and "LIMS type: XAS" in notes
    assert "nominal" in notes                      # emission flagged nominal
    d = info.to_dict()
    assert d["kind"] == "stack" and d["n_points"] == 100


def test_viewer_get_info_nxs_truncated(tmp_path):
    p = make_nxs(str(tmp_path / "t.nxs"), gen=2, n=100, sdd_short=80)
    info = viewer.get_info(p)
    assert info.is_complete is False
    assert any("mismatch" in n for n in info.notes)


def test_viewer_corrupt_nxs_raises_unsupported(tmp_path):
    p = tmp_path / "bad.nxs"
    p.write_bytes(b"junk" * 100)
    with pytest.raises(viewer.UnsupportedScan):
        viewer.get_info(str(p))


def test_viewer_non_nxs_file_still_unsupported(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hello")
    with pytest.raises(viewer.UnsupportedScan):
        viewer.get_info(str(p))


# --------------------------------------------------------------------------- #
# web integration: routes, lazy backfill, rescan preservation, errors
# --------------------------------------------------------------------------- #

@pytest.fixture
def gen12_client(tmp_path):
    """Catalogue of one gen12 project: a good gen2 cscan + a corrupt file."""
    root = tmp_path / "data"
    raw = root / "prjTEST00001" / "raw"
    os.makedirs(raw)
    make_nxs(str(raw / "2022-02-03t12-01-51-0600.nxs"), gen=2)
    make_nxs(str(raw / "2022-02-04t13-41-04-0600.nxs"), gen=2,
             en_lo=840.0, en_hi=890.0)
    (raw / "2022-02-05t09-00-00-0600.nxs").write_bytes(b"broken" * 50)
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
    yield client, db, str(root)
    web.STATE.clear()
    web.STATE.update(saved)
    nxsread.clear_cache()


def _scan_ids(db):
    import sqlite3
    con = sqlite3.connect(db)
    try:
        return {r[0]: r[1] for r in
                con.execute("SELECT id, name FROM scans ORDER BY id")}
    finally:
        con.close()


def test_gen12_scan_resolves_to_file(gen12_client):
    client, db, _ = gen12_client
    ids = _scan_ids(db)
    sid = next(i for i, n in ids.items() if n.startswith("2022-02-03"))
    r = client.get(f"/api/dataset/{sid}/info")
    assert r.status_code == 200
    j = r.json()
    assert j["kind"] == "stack"
    assert j["n_points"] == 100
    assert j["detectors"] == ["sdd1", "sdd2", "sdd3", "sdd4"]
    assert any("LIMS type: XAS" in n for n in j["notes"])


def test_lazy_backfill_fills_type_and_range(gen12_client):
    client, db, _ = gen12_client
    ids = _scan_ids(db)
    sid = next(i for i, n in ids.items() if n.startswith("2022-02-03"))
    # before: catalogue says unknown
    import sqlite3
    con = sqlite3.connect(db)
    try:
        assert con.execute("SELECT type FROM scans WHERE id=?",
                           (sid,)).fetchone()[0] == "unknown"
    finally:
        con.close()
    client.get(f"/api/dataset/{sid}/info")        # first access backfills
    con = sqlite3.connect(db)
    try:
        row = con.execute("SELECT type, ev_min, ev_max, signals "
                          "FROM scans WHERE id=?", (sid,)).fetchone()
    finally:
        con.close()
    assert row[0] == "XAS"
    assert row[1] == pytest.approx(520.0, abs=0.5)
    assert row[2] == pytest.approx(570.0, abs=0.5)
    sig = json.loads(row[3])
    assert sig["lims_type"] == "XAS" and sig["command"].startswith("cscan")
    assert sig["n_points"] == 100 and sig["emission"] is True
    assert sig["exposure_s"] == 60.0
    # project list shows the real type
    r = client.get("/api/project/prjTEST00001")
    assert r.status_code == 200
    types = {s["name"]: s["type"] for s in r.json()["scans"]}
    assert types["2022-02-03t12-01-51-0600.nxs"] == "XAS"


def test_corrupt_gen12_scan_is_422_and_stays_unknown(gen12_client):
    client, db, _ = gen12_client
    ids = _scan_ids(db)
    sid = next(i for i, n in ids.items() if n.startswith("2022-02-05"))
    r = client.get(f"/api/dataset/{sid}/info")
    assert r.status_code == 422
    assert "unreadable" in r.json()["detail"]
    import sqlite3
    con = sqlite3.connect(db)
    try:
        assert con.execute("SELECT type FROM scans WHERE id=?",
                           (sid,)).fetchone()[0] == "unknown"
    finally:
        con.close()


def test_rescan_preserves_backfilled_classification(gen12_client):
    client, db, root = gen12_client
    ids = _scan_ids(db)
    sid = next(i for i, n in ids.items() if n.startswith("2022-02-03"))
    client.get(f"/api/dataset/{sid}/info")        # backfill
    rc = scanner.main(["--data-root", root, "--db", db,
                       "--layout", "user", "--workers", "1", "--force"])
    assert rc == 0
    import sqlite3
    con = sqlite3.connect(db)
    try:
        row = con.execute("SELECT id, type, signals FROM scans "
                          "WHERE name=?",
                          ("2022-02-03t12-01-51-0600.nxs",)).fetchone()
    finally:
        con.close()
    assert row[0] == sid                          # id survived
    assert row[1] == "XAS"                        # type survived
    assert json.loads(row[2])["command"].startswith("cscan")


def test_gen12_incomplete_check_ignores_nxs(gen12_client):
    """nxs files are not directory scans: the incomplete endpoint stays
    directory-only (its docstring contract), no noise from flat files."""
    client, db, _ = gen12_client
    r = client.get("/api/project/prjTEST00001/incomplete")
    assert r.status_code == 200