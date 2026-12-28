"""Off-line I0 store + API (three-mode normalization workflow, phase 1).

Saving an entry IS the approval: the curve is written once (immutable JSON
next to the catalogue DB), listed for every project with the project's
own first and marked, and resolved by the unified /flux source
``inline:<channel>`` / ``offline:<id>``. The old ``method=`` aliases keep
working unchanged. Legacy migrated entries (the P1 migration's converted
committed products) are retired: hidden from every list and the registry.

The scan itself is faked (``_load_scan`` + the MCC/gain reads are
monkeypatched): this file tests the store, the creator rules and the API
wiring - the curve math lives in sgmcore.flux and is tested there.
"""

import json
import os
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmcore import flux as sflux

from sgmviewer import access, normalization, web

SCAN_ID = 7
ROW = {"id": SCAN_ID, "project": "prjA", "name": "sample_c_k_stack"}


class _FakeScan:
    """Duck-typed stand-in: the store only reads .energies / .name."""
    name = "sample_c_k_stack"
    kind = "stack"
    energies = np.linspace(270.0, 320.0, 51)


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "off.db")
    con = sqlite3.connect(path)
    con.executescript(normalization.SCHEMA)
    con.execute("""CREATE TABLE scans (
                       id INTEGER PRIMARY KEY, project TEXT, name TEXT, kind TEXT,
                       ts TEXT, bytes INTEGER, n_ev INTEGER, ev_min REAL, ev_max REAL)""")
    con.execute("INSERT INTO scans VALUES "
                "(7, 'prjA', 'sample_c_k_stack', 'stack', "
                "'2026-12-01T12:00:00', 2048, 50, 270.0, 320.0)")
    con.commit()
    con.close()
    return path


@pytest.fixture
def data_root(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    return str(d)


@pytest.fixture
def fake_scan(monkeypatch):
    monkeypatch.setattr(normalization, "_load_scan",
                        lambda db_path, root, scan_id: (dict(ROW), _FakeScan()))


@pytest.fixture
def client(db, data_root):
    """TestClient in staff mode; STATE restored (same pattern as
    test_norm_boot)."""
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = data_root
    web.STATE["mode"] = "staff"
    web.STATE["scope"] = access.Scope("staff")
    yield TestClient(web.app)
    web.STATE.clear()
    web.STATE.update(saved)


def _patch_mcc_trace(monkeypatch, energies, volts=None):
    e = np.asarray(energies, float)
    if volts is None:
        v = np.tile(np.linspace(1.0, 2.0, e.size)[:, None], (1, 8))
    else:
        v = np.asarray(volts, float)
    monkeypatch.setattr(normalization.flux, "mcc_channel_traces",
                        lambda scan: (e, v))


def _mk_entry(db, project, name, creator="", trace_kind="mcc"):
    """An approved entry without going through a scan (for rule tests)."""
    return normalization._write_offline_entry(
        db, name=name, project=project, source_scan_id=SCAN_ID,
        source_name="src", trace_kind=trace_kind, trace_meta={"trace": {}},
        conversion={"preset": "as_is"}, creator=creator,
        curve={"energies": [270.0, 280.0], "flux": [1.0, 2.0], "n_nan": 0})


# ---------------- create: store + curve math wiring ----------------

def test_create_from_plot_trace(db, data_root):
    es = [270.0, 271.0, 272.0, 273.0, 274.0]
    vs = [1.0, 2.0, None, -1.0, 4.0]          # gap + non-positive -> gaps
    body = {"name": "", "creator": "Bob",
            "trace": {"kind": "plot", "label": "sdd1", "energies": es,
                      "values": vs}}
    pv = normalization.create_offline_i0(db, data_root, SCAN_ID,
                                         dict(body, preview=True))
    assert pv["preview"] and pv["n_nan"] == 2
    assert normalization.list_offline(db)["entries"] == []
    out = normalization.create_offline_i0(db, data_root, SCAN_ID, body)
    assert out["trace_kind"] == "plot" and out["n_nan"] == 2
    assert out["ev_min"] == 270.0 and out["ev_max"] == 274.0
    curve = json.load(open(out["curve_path"]))
    assert curve["flux"] == [1.0, 2.0, None, None, 4.0]       # verbatim
    assert curve["conversion"]["preset"] == "as_is"
    assert [e["id"] for e in normalization.list_offline(db)["entries"]] == [out["id"]]
    for bad in ({"energies": [1.0], "values": [1.0]},
                {"energies": [2.0, 1.0], "values": [1.0, 1.0]},
                {"energies": [1.0, 2.0], "values": [-1.0, 0.0]}):
        with pytest.raises(ValueError):
            normalization.create_offline_i0(db, data_root, SCAN_ID, {
                "trace": dict(kind="plot", label="x", **bad)})


def test_create_preview_stores_nothing(db, data_root, fake_scan, monkeypatch):
    e = np.linspace(272.0, 318.0, 9)
    v = np.zeros((e.size, 8))
    v[:, 3] = np.linspace(1.0, 2.0, e.size)
    _patch_mcc_trace(monkeypatch, e, v)
    out = normalization.create_offline_i0(db, data_root, SCAN_ID, {
        "preview": True, "trace": {"kind": "mcc", "channel": 4},
        "conversion": {"preset": "as_is"}})
    assert out["preview"] is True and out["n_nan"] == 4
    assert out["ev_min"] == pytest.approx(272.0)
    assert len(out["energies"]) == len(out["flux"])
    assert not os.path.isdir(normalization.offline_dir(db)) or \
        not os.listdir(normalization.offline_dir(db))
    assert normalization.list_offline(db)["entries"] == []


def test_create_mcc_as_is_partial_coverage(db, data_root, fake_scan, monkeypatch):
    e = np.linspace(272.0, 318.0, 9)          # trace narrower than the scan
    v = np.zeros((e.size, 8))
    v[:, 3] = np.linspace(1.0, 2.0, e.size)   # ch4 volts
    _patch_mcc_trace(monkeypatch, e, v)
    out = normalization.create_offline_i0(db, data_root, SCAN_ID, {
        "name": "my PD reference", "creator": "  Alice ",
        "trace": {"kind": "mcc", "channel": 4},
        "conversion": {"preset": "as_is"}})
    assert out["name"] == "my PD reference"
    assert out["project"] == "prjA"
    assert out["trace_kind"] == "mcc"
    assert out["creator"] == "Alice"                    # trimmed
    assert out["curve_path"].startswith(normalization.offline_dir(db))
    assert os.path.exists(out["curve_path"])
    curve = json.load(open(out["curve_path"]))
    assert curve["entry_id"] == out["id"]
    assert curve["conversion"]["preset"] == "as_is"
    # resampled onto the scan grid: 270/271/319/320 eV fall outside the
    # trace coverage and stay gaps - shown, never filled
    assert out["n_nan"] == 4
    assert curve["flux"][0] is None and curve["flux"][1] is None
    assert curve["flux"][-1] is None and curve["flux"][-2] is None
    assert curve["flux"][2] == pytest.approx(1.0)       # 272 eV, trace start
    assert curve["flux"][48] == pytest.approx(2.0)      # 318 eV, trace end
    # coverage is the real one, not the grid's
    assert out["ev_min"] == pytest.approx(272.0)
    assert out["ev_max"] == pytest.approx(318.0)


def test_create_default_name_and_system_creator(db, data_root, fake_scan, monkeypatch):
    _patch_mcc_trace(monkeypatch, np.linspace(270.0, 320.0, 51))
    out = normalization.create_offline_i0(db, data_root, SCAN_ID, {
        "trace": {"kind": "mcc", "channel": 1},
        "conversion": {"preset": "as_is"}})
    assert out["name"] == "sample_c_k_stack as_is"
    assert out["creator"] == ""


def test_create_pd_responsivity_charge(db, data_root, fake_scan, monkeypatch):
    e = np.linspace(270.0, 320.0, 51)
    v = np.zeros((e.size, 8))
    v[:, 3] = 2.0                                   # ch4 volts flat at 2 V
    _patch_mcc_trace(monkeypatch, e, v)
    monkeypatch.setattr(normalization.flux, "mcc_channel_gains",
                        lambda scan, channel, i0_column=0: np.full(e.size, 1e-6))
    monkeypatch.setattr(normalization.flux, "dwell_per_pixel",
                        lambda scan, n: 0.5)
    out = normalization.create_offline_i0(db, data_root, SCAN_ID, {
        "trace": {"kind": "mcc", "channel": 4},
        "conversion": {"preset": "pd_responsivity"}})
    curve = json.load(open(out["curve_path"]))
    # 2 V x 1e-6 A/V x 0.5 s -> 1000 nC, no gaps on the scan's own grid
    assert out["n_nan"] == 0
    np.testing.assert_allclose([x for x in curve["flux"] if x is not None],
                               np.full(51, 1000.0))
    assert curve["meta"]["dwell_s"] == 0.5
    assert len(curve["conversion"]["gain_a_per_v"]) == 51


def test_create_rejects_bad_requests(db, data_root, fake_scan, monkeypatch):
    _patch_mcc_trace(monkeypatch, np.linspace(270.0, 320.0, 51))
    with pytest.raises(ValueError, match="unknown conversion"):
        normalization.create_offline_i0(db, data_root, SCAN_ID, {
            "trace": {"kind": "mcc", "channel": 4},
            "conversion": {"preset": "magic"}})
    # presets pair with the trace they convert
    with pytest.raises(ValueError, match="mcc trace"):
        normalization.create_offline_i0(db, data_root, SCAN_ID, {
            "trace": {"kind": "i0"},
            "conversion": {"preset": "pd_responsivity"}})
    with pytest.raises(ValueError, match="sdd_roi trace"):
        normalization.create_offline_i0(db, data_root, SCAN_ID, {
            "trace": {"kind": "mcc", "channel": 4},
            "conversion": {"preset": "bn_bpfy"}})
    with pytest.raises(ValueError, match="unknown trace kind"):
        normalization.create_offline_i0(db, data_root, SCAN_ID, {
            "trace": {"kind": "telepathy"}, "conversion": {"preset": "as_is"}})
    with pytest.raises(ValueError, match="channel must be 1-8"):
        normalization.create_offline_i0(db, data_root, SCAN_ID, {
            "trace": {"kind": "mcc", "channel": 99},
            "conversion": {"preset": "as_is"}})
    with pytest.raises(ValueError, match="needs a channel"):
        normalization.create_offline_i0(db, data_root, SCAN_ID, {
            "trace": {"kind": "mcc"}, "conversion": {"preset": "as_is"}})


# ---------------- list / creator rules ----------------

def test_list_own_first_and_marked(db, data_root):
    a = _mk_entry(db, "prjA", "A1")
    b = _mk_entry(db, "prjB", "B1")
    out = normalization.list_offline(db, project="prjA")
    assert out["project"] == "prjA"
    ids = [e["id"] for e in out["entries"]]
    assert ids[0] == a["id"] and out["entries"][0]["own"] is True
    assert ids[1] == b["id"] and out["entries"][1]["own"] is False


def test_list_visible_filter(db, data_root):
    _mk_entry(db, "prjA", "A1")
    _mk_entry(db, "prjB", "B1")
    out = normalization.list_offline(db, visible={"prjB"})
    assert [e["project"] for e in out["entries"]] == ["prjB"]


def test_delete_creator_rules(db, data_root):
    e = _mk_entry(db, "prjA", "A1", creator="Alice")
    with pytest.raises(normalization.CreatorMismatch):
        normalization.delete_offline_i0(db, e["id"], "bob")
    res = normalization.delete_offline_i0(db, e["id"], " alice ")
    assert res["removed"] is True                    # case/whitespace-insensitive
    assert not os.path.exists(e["curve_path"])
    assert normalization.list_offline(db)["entries"] == []   # tombstoned
    with pytest.raises(ValueError, match="removed"):
        normalization.delete_offline_i0(db, e["id"], "alice")


def test_delete_system_entry_anyone(db, data_root):
    e = _mk_entry(db, "prjA", "M1", creator="")
    assert normalization.delete_offline_i0(db, e["id"], "bob")["removed"]


def test_delete_reports_dependents(db, data_root):
    e = _mk_entry(db, "prjA", "A1", creator="")
    con = sqlite3.connect(db)
    con.execute("INSERT INTO scans VALUES "
                "(8, 'prjA', 'other_stack', 'stack', '2026-12-01T00:00:00', "
                "2048, 3, 270.0, 290.0)")
    con.execute("""INSERT INTO normalization (scan_id, method, ref_scan_id,
                   product_path, verdict, status, meta, created_at)
                   VALUES (7, 'offline_i0', NULL, NULL, NULL, 'committed', ?, '2026-12-01')""",
                (json.dumps({"status": "committed",
                             "params": {"source": f"offline:{e['id']}"}}),))
    # a lookalike id (offline:<id>9) must NOT count as a dependent
    con.execute("""INSERT INTO normalization (scan_id, method, ref_scan_id,
                   product_path, verdict, status, meta, created_at)
                   VALUES (8, 'offline_i0', NULL, NULL, NULL, 'committed', ?, '2026-12-01')""",
                (json.dumps({"params": {"source": f"offline:{e['id']}9"}}),))
    con.commit()
    con.close()
    res = normalization.delete_offline_i0(db, e["id"], "x")
    assert res["dependents"] == [{"kind": "committed", "scan_id": 7,
                                  "scan_name": "sample_c_k_stack"}]


def test_rename_creator_only(db, data_root):
    e = _mk_entry(db, "prjA", "old", creator="Alice")
    with pytest.raises(normalization.CreatorMismatch):
        normalization.rename_offline_i0(db, e["id"], "bob", "new")
    out = normalization.rename_offline_i0(db, e["id"], "alice", "new name")
    assert out["name"] == "new name" and out["renamed_from"] == "old"
    with pytest.raises(ValueError, match="empty"):
        normalization.rename_offline_i0(db, e["id"], "alice", "   ")


# ---------------- retired migrated entries ----------------

def test_registry_hides_retired_migrated(db, data_root):
    ap = _mk_entry(db, "prjA", "approved one")            # status=approved
    mg = normalization._write_offline_entry(
        db, name="legacy migrated one", project="prjA", source_scan_id=SCAN_ID,
        source_name="src", trace_kind="mcc", trace_meta={"trace": {}},
        conversion={"preset": "as_is"}, creator="",
        curve={"energies": [270.0, 280.0], "flux": [1.0, 2.0], "n_nan": 0},
        status="migrated")
    # legacy migrated rows are retired: hidden from the dropdown and from
    # the management registry alike - only approved entries are served
    assert [e["id"] for e in normalization.list_offline(db)["entries"]] == [ap["id"]]
    reg = {e["id"]: e["status"] for e in normalization.offline_registry(db)["entries"]}
    assert reg == {ap["id"]: "approved"}


def test_registry_api_serves_only_approved(client, db, data_root):
    ap = _mk_entry(db, "prjA", "approved one")
    normalization._write_offline_entry(
        db, name="legacy migrated one", project="prjA", source_scan_id=SCAN_ID,
        source_name="src", trace_kind="mcc", trace_meta={"trace": {}},
        conversion={"preset": "as_is"}, creator="",
        curve={"energies": [270.0, 280.0], "flux": [1.0, 2.0], "n_nan": 0},
        status="migrated")
    r = client.get("/api/offline_i0/registry")
    assert r.status_code == 200
    assert {e["id"] for e in r.json()["entries"]} == {ap["id"]}
    # the retired row is invisible in the dropdown too
    assert [e["id"] for e in client.get("/api/offline_i0").json()["entries"]] == [ap["id"]]


# ---------------- API ----------------

def test_api_create_list_and_flux_roundtrip(client, db, data_root, fake_scan,
                                            monkeypatch):
    e = np.linspace(270.0, 320.0, 51)
    v = np.zeros((e.size, 8))
    v[:, 3] = np.linspace(1.0, 2.0, e.size)
    _patch_mcc_trace(monkeypatch, e, v)
    r = client.post("/api/dataset/7/offline_i0",
                    json={"name": "api PD", "creator": "alice",
                          "trace": {"kind": "mcc", "channel": 4},
                          "conversion": {"preset": "as_is"}})
    assert r.status_code == 200
    entry_id = r.json()["id"]
    r = client.get("/api/offline_i0", params={"project": "prjA"})
    assert r.status_code == 200
    entries = r.json()["entries"]
    assert entries[0]["id"] == entry_id and entries[0]["own"] is True
    # the curve resolves through the unified source
    r = client.get("/api/dataset/7/flux",
                   params={"source": f"offline:{entry_id}"})
    assert r.status_code == 200
    d = r.json()
    assert d["source"] == f"offline:{entry_id}"
    assert d["method"] == "offline_i0"
    assert d["entry_name"] == "api PD"
    assert d["n_nan"] == 0
    np.testing.assert_allclose(d["flux"][:3], [1.0, 1.02, 1.04], rtol=1e-9)


def test_api_flux_source_errors(client, db, data_root):
    assert client.get("/api/dataset/7/flux",
                      params={"source": "offline:999"}).status_code == 404
    assert client.get("/api/dataset/7/flux",
                      params={"source": "inline:9"}).status_code == 422
    assert client.get("/api/dataset/7/flux",
                      params={"source": "inline:abc"}).status_code == 422
    assert client.get("/api/dataset/7/flux",
                      params={"source": "quantum:1"}).status_code == 422
    assert client.get("/api/dataset/999/flux",
                      params={"source": "inline:1"}).status_code == 404


def test_api_flux_inline_source(client, db, data_root, fake_scan, monkeypatch):
    e = np.linspace(270.0, 320.0, 51)
    monkeypatch.setattr(
        normalization.flux, "scan_flux_channel",
        lambda scan, channel, method="pd_axuv100", i0_column=None:
        sflux.FluxCurve(e, np.full(e.size, 7.0), method,
                        meta={"source": f"MCC ch{channel}"}))
    r = client.get("/api/dataset/7/flux", params={"source": "inline:4"})
    assert r.status_code == 200
    d = r.json()
    assert d["source"] == "inline:4"
    assert d["method"] == "mcc_ch4"          # not the I0 column -> channel tag
    np.testing.assert_allclose(d["flux"], np.full(51, 7.0))
    # ch1 is the standard I0 column -> the i0_inline method tag
    r = client.get("/api/dataset/7/flux", params={"source": "inline:1"})
    assert r.json()["method"] == "i0_inline"


def test_flux_auto_retired_no_source(client, db, data_root, tmp_path):
    """Phase 4: auto resolution is retired. A committed product no longer
    auto-applies - /flux with neither source nor an explicit method returns
    ``source: "none"`` with a hint, so nothing is applied until a source is
    chosen. ``method=auto`` is treated the same, not as the product."""
    # scan 11 has a committed BN product on disk - it must NOT auto-apply
    path = str(tmp_path / "product_11.json")
    with open(path, "w") as fh:
        json.dump({"scan_id": 11, "method": "bn_bpfy",
                   "energies": [270.0, 280.0, 290.0], "flux": [1.0, 1.5, 2.0],
                   "reference_scan_id": 3}, fh)
    con = sqlite3.connect(db)
    con.execute("INSERT INTO scans VALUES "
                "(11,'prjA','prod_stack','stack','2026-12-01T00:00:00',"
                "2048,3,270.0,290.0)")
    con.execute("""INSERT INTO normalization (scan_id, method, ref_scan_id,
                   product_path, verdict, status, meta, created_at)
                   VALUES (11, 'bn_bpfy', 3, ?, NULL, 'committed', '{}', 'x')""",
                (path,))
    con.commit()
    con.close()
    r = client.get("/api/dataset/11/flux")             # no params at all
    assert r.status_code == 200
    d = r.json()
    assert d["source"] == "none" and d["product"] is None
    assert "choose" in d["hint"].lower()
    r2 = client.get("/api/dataset/11/flux", params={"method": "auto"})
    assert r2.json()["source"] == "none"


def test_xasnorm_no_source_409(client, db, data_root, monkeypatch):
    """Phase 4: /xasnorm without a source cannot normalise - it answers 409
    with the hint instead of silently auto-resolving a committed product."""
    monkeypatch.setattr(web, "_info_or_400",
                        lambda scan_id: SimpleNamespace(kind="stack"))
    r = client.get("/api/dataset/7/xasnorm")
    assert r.status_code == 409
    assert "no flux source" in r.text.lower()


def test_flux_legacy_method_still_computes(client, db, data_root, monkeypatch):
    """Explicit legacy ?flux= method links keep computing the curve with the
    saved project parameters (never commits) - the hard requirement that
    shared old links keep resolving."""
    monkeypatch.setattr(
        normalization, "extract",
        lambda db_path, root, scan_id, params: {
            "energies": [270.0, 280.0], "flux": [1.0, 1.5],
            "method": params.get("method"), "meta": {}, "n_nan": 0})
    r = client.get("/api/dataset/7/flux", params={"method": "bn_bpfy"})
    assert r.status_code == 200
    d = r.json()
    assert d["source"] == "computed" and d["method"] == "bn_bpfy"
    np.testing.assert_allclose(d["flux"], [1.0, 1.5])


def test_api_create_validation(client, db, data_root, fake_scan, monkeypatch):
    _patch_mcc_trace(monkeypatch, np.linspace(270.0, 320.0, 51))
    r = client.post("/api/dataset/7/offline_i0",
                    json={"trace": {"kind": "mcc", "channel": 4},
                          "conversion": {"preset": "magic"}})
    assert r.status_code == 422
    r = client.post("/api/dataset/7/offline_i0",
                    json={"trace": {"kind": "mcc", "channel": 99},
                          "conversion": {"preset": "as_is"}})
    assert r.status_code == 422
    assert client.post("/api/dataset/999/offline_i0",
                       json={}).status_code == 404


def test_api_delete_rename_creator(client, db, data_root):
    e = _mk_entry(db, "prjA", "A1", creator="Alice")
    assert client.delete(f"/api/offline_i0/{e['id']}",
                         params={"creator": "bob"}).status_code == 403
    assert client.patch(f"/api/offline_i0/{e['id']}",
                        json={"creator": "bob", "name": "x"}).status_code == 403
    r = client.patch(f"/api/offline_i0/{e['id']}",
                     json={"creator": "alice", "name": "renamed"})
    assert r.status_code == 200 and r.json()["name"] == "renamed"
    r = client.delete(f"/api/offline_i0/{e['id']}", params={"creator": "alice"})
    assert r.status_code == 200
    # gone from the dropdown and from flux resolution
    ids = [e["id"] for e in client.get("/api/offline_i0").json()["entries"]]
    assert e["id"] not in ids
    assert client.get("/api/dataset/7/flux",
                      params={"source": f"offline:{e['id']}"}).status_code == 404


def test_api_xasnorm_gap_tolerant(client, db, data_root, monkeypatch):
    """A partial-coverage entry normalises the covered subset: nulls at the
    gaps, the edge step anchored on the covered points, and coverage
    warnings for edge windows reaching past the flux."""
    grid = np.linspace(270.0, 320.0, 51)
    flux_vals = [None if not (270.5 <= x <= 319.5) else 1.0 for x in grid]
    entry = normalization._write_offline_entry(
        db, name="partial", project="prjA", source_scan_id=7,
        source_name="sample_c_k_stack", trace_kind="mcc",
        trace_meta={"trace": {}}, conversion={"preset": "as_is"}, creator="",
        curve={"energies": grid.tolist(), "flux": flux_vals,
               "n_nan": 2, "engine": "test"})
    monkeypatch.setattr(web, "_info_or_400",
                        lambda scan_id: SimpleNamespace(kind="stack"))
    xas_e = np.linspace(270.0, 320.0, 51)
    sig = 0.2 + 0.001 * (xas_e - 270) + 0.8 / (1 + np.exp(-(xas_e - 290) / 2))
    monkeypatch.setattr(web.viewer, "get_xas",
                        lambda info, **kw: {"energies": xas_e,
                                            "intensities": {"sdd1": sig},
                                            "mcc_cols": []})
    r = client.get("/api/dataset/7/xasnorm",
                   params={"source": f"offline:{entry['id']}"})
    assert r.status_code == 200
    d = r.json()
    # gaps survive as nulls, both in the flux curve and the divided series
    assert d["flux"][0] is None and d["flux"][-1] is None
    assert d["flux"][1] == pytest.approx(1.0)
    assert d["intensity_flux"]["sdd1"][0] is None
    assert d["intensity_flux"]["sdd1"][1] is not None
    # the edge step is computable on the covered subset (pre/post windows
    # each keep two covered points) and nulls outside the coverage
    assert d["intensity_edge"]["sdd1"][0] is None
    assert d["intensity_edge"]["sdd1"][1] is not None
    assert "sdd1" not in d["edge_step"]
    # both edge windows reach past the coverage (270 and 320 eV are gaps)
    assert d["coverage_warnings"] == [
        "pre-edge window extends beyond flux coverage",
        "post-edge window extends beyond flux coverage"]


def test_api_xasnorm_inverse(client, db, data_root, monkeypatch):
    """IPFY: inverse=1 inverts the raw sums before normalising - the divided
    series is (1/x)/F(E), a raw zero becomes a gap, and the inverted
    (negative-step) curve falls back to flux-divided with the usual note."""
    grid = np.linspace(270.0, 320.0, 51)
    entry = normalization._write_offline_entry(
        db, name="full", project="prjA", source_scan_id=7,
        source_name="sample_c_k_stack", trace_kind="mcc",
        trace_meta={"trace": {}}, conversion={"preset": "as_is"}, creator="",
        curve={"energies": grid.tolist(), "flux": [1.0] * 51,
               "n_nan": 0, "engine": "test"})
    monkeypatch.setattr(web, "_info_or_400",
                        lambda scan_id: SimpleNamespace(kind="stack"))
    xas_e = np.linspace(270.0, 320.0, 51)
    sig = 0.2 + 0.001 * (xas_e - 270) + 0.8 / (1 + np.exp(-(xas_e - 290) / 2))
    sig[10] = 0.0                    # zero-count point -> gap after inversion
    monkeypatch.setattr(web.viewer, "get_xas",
                        lambda info, **kw: {"energies": xas_e,
                                            "intensities": {"sdd1": sig},
                                            "mcc_cols": []})
    src = f"offline:{entry['id']}"
    d0 = client.get("/api/dataset/7/xasnorm", params={"source": src}).json()
    d1 = client.get("/api/dataset/7/xasnorm",
                    params={"source": src, "inverse": 1}).json()
    # without the flag: plain division, monotonic edge present
    assert d0["intensity_flux"]["sdd1"][20] == pytest.approx(sig[20])
    assert "sdd1" in d0["intensity_edge"]
    # with the flag: the raw sums invert first - (1/x)/F(E), F(E) is 1 here
    assert d1["intensity_flux"]["sdd1"][20] == pytest.approx(1.0 / sig[20])
    assert d1["intensity_flux"]["sdd1"][10] is None
    # the inverted edge step is negative: no edge curve, just the note
    assert "sdd1" not in d1["intensity_edge"]
    assert "sdd1" in d1["edge_step"]


def test_api_xasnorm_all_gaps_422(client, db, data_root, monkeypatch):
    entry = normalization._write_offline_entry(
        db, name="empty", project="prjA", source_scan_id=7,
        source_name="sample_c_k_stack", trace_kind="mcc",
        trace_meta={"trace": {}}, conversion={"preset": "as_is"}, creator="",
        curve={"energies": [270.0, 280.0], "flux": [None, None],
               "n_nan": 2, "engine": "test"})
    monkeypatch.setattr(web, "_info_or_400",
                        lambda scan_id: SimpleNamespace(kind="stack"))
    r = client.get("/api/dataset/7/xasnorm",
                   params={"source": f"offline:{entry['id']}"})
    assert r.status_code == 422


def test_api_xasnorm_no_overlap_422(client, db, data_root, monkeypatch):
    """An entry whose coverage misses the scan's energies entirely is a
    422, not a 200 full of nulls (seen in prod: a 275-320 eV reference
    asked to normalize a 500-600 eV scan)."""
    entry = normalization._write_offline_entry(
        db, name="elsewhere", project="prjA", source_scan_id=7,
        source_name="sample_c_k_stack", trace_kind="mcc",
        trace_meta={"trace": {}}, conversion={"preset": "as_is"}, creator="",
        curve={"energies": [500.0, 550.0, 600.0], "flux": [1.0, 2.0, 3.0],
               "n_nan": 0, "engine": "test"})
    monkeypatch.setattr(web, "_info_or_400",
                        lambda scan_id: SimpleNamespace(kind="stack"))
    xas_e = np.linspace(270.0, 320.0, 51)
    sig = 0.2 + 0.8 / (1 + np.exp(-(xas_e - 290) / 2))
    monkeypatch.setattr(web.viewer, "get_xas",
                        lambda info, **kw: {"energies": xas_e,
                                            "intensities": {"sdd1": sig},
                                            "mcc_cols": []})
    r = client.get("/api/dataset/7/xasnorm",
                   params={"source": f"offline:{entry['id']}"})
    assert r.status_code == 422
    assert "overlap" in r.json()["detail"]


def test_api_info_exposes_i0_column(client, db, monkeypatch):
    """The dataset page's In-line dropdown labels its channels with the
    scan's resolved I0 column (the per-scan override included) - /info
    must carry it, so the I0 option sits on the column the gain engine
    actually reads."""
    fake = SimpleNamespace(kind="stack",
                           to_dict=lambda: {"scan_id": 7, "kind": "stack",
                                            "has_mcc": True})
    monkeypatch.setattr(web, "_info_or_400", lambda scan_id: fake)
    monkeypatch.setattr(web.viewer, "save_detector_status", lambda info: None)
    d = client.get("/api/dataset/7/info").json()
    assert d["i0_column"] == 0          # no override: the standard ch1
    normalization.set_class(db, 7, {"i0_column": 1})
    d = client.get("/api/dataset/7/info").json()
    assert d["i0_column"] == 1


# ---------------- batch coverage endpoint (P4b) ----------------

def test_api_batch_coverage(client, db, data_root):
    """The coverage pass runs through the endpoint: an approved off-line
    entry against the fixture's scan 7 (270-320 eV; the entry covers
    270-280 eV) reports the missing window, and a bad source is a 422 -
    the pass fails loudly, it never half-runs."""
    e = _mk_entry(db, "prjA", "ref", creator="t")
    r = client.post("/api/normalization/prjA/batch_coverage",
                    json={"source": f"offline:{e['id']}"})
    assert r.status_code == 200
    out = r.json()
    assert out["source"] == f"offline:{e['id']}"
    row = out["results"][0]
    assert row["scan_id"] == 7 and row["status"] == "partial"
    assert "nothing above 280.00" in row["detail"]
    bad = client.post("/api/normalization/prjA/batch_coverage",
                      json={"source": "magic"})
    assert bad.status_code == 422


# ---------------- standards catalog endpoint ----------------

def _add_scan(db, scan_id, project, name, ev=(270.0, 320.0)):
    con = sqlite3.connect(db)
    con.execute("INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?)",
                (scan_id, project, name, "stack",
                 "2026-12-01T12:00:00", 2048, 50, ev[0], ev[1]))
    con.commit()
    con.close()


def test_api_standards(client, db):
    """/api/standards lists role=standard scans across all projects
    (staff mode: no scope restriction), each carrying the basis for why
    it is a standard - the Normalization page's standards lists."""
    _add_scan(db, 8, "prjA", "ref_ti_l2_stack")
    _add_scan(db, 9, "prjB", "citric_acid_c_k_stack")
    _add_scan(db, 10, "prjB", "mystery_stack")
    normalization.set_class(db, 10, {"role": "standard"})
    d = client.get("/api/standards").json()
    by_id = {e["id"]: e for e in d["entries"]}
    assert set(by_id) == {8, 9, 10}       # scan 7 is a sample: out
    assert by_id[8]["project"] == "prjA"
    assert by_id[9]["basis"].startswith("compound:")
    assert by_id[10]["overridden"] is True


def test_api_info_carries_role(client, db, monkeypatch):
    """The Dataset page's Info tab marks the standard role: /info must
    carry the resolved role + basis (the marking control writes it back
    via the classify endpoint; the Normalization page reads the same
    role, so a scan marked there shows up in the project's list)."""
    fake = SimpleNamespace(kind="stack",
                           to_dict=lambda: {"scan_id": 7, "kind": "stack"})
    monkeypatch.setattr(web, "_info_or_400", lambda scan_id: fake)
    monkeypatch.setattr(web.viewer, "save_detector_status", lambda info: None)
    d = client.get("/api/dataset/7/info").json()
    assert d["role"] == {"role": "sample", "basis": "default",
                         "overridden": False}
    normalization.set_class(db, 7, {"role": "standard"})
    d = client.get("/api/dataset/7/info").json()
    assert d["role"]["role"] == "standard"
    assert d["role"]["overridden"] is True
