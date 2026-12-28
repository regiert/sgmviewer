"""Tests for the reference-picking and batch-coverage rules in
sgmviewer.normalization.

The reference-picking policy (scientist, 2026-12-14): the project's own
reference of the right class comes first; if the project has none (covering
the target's energy range), the nearest-in-date scan from any project is
used. Only scans whose range fully contains the target's qualify.

The batch coverage pass (P4b, scientist 2026-12-20): coverage-only - one
flux source (an inline channel or an approved off-line entry) across the
project's stacks, reporting per-scan coverage / gaps / skips. It writes
nothing: the old committing batch pass went away with auto-resolution
(P4c), so a pass that wrote products would be misleading.
"""

import json
import sqlite3

import pytest

from sgmviewer import normalization


# ---------------- fixtures / helpers ----------------

@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "test.db")
    con = sqlite3.connect(path)
    con.executescript(normalization.SCHEMA)
    con.execute("""CREATE TABLE scans (
                       id INTEGER PRIMARY KEY, project TEXT, name TEXT, kind TEXT,
                       ts TEXT, bytes INTEGER, n_ev INTEGER, ev_min REAL, ev_max REAL)""")
    con.commit()
    con.close()
    return path


def _add(db, scan_id, project, name, kind="stack",
         ts="2026-12-01T00:00:00", ev=(270.0, 320.0), bytes=2048):
    con = sqlite3.connect(db)
    con.execute("INSERT INTO scans VALUES (?,?,?,?,?,?,?,?,?)",
                (scan_id, project, name, kind, ts, bytes, 50, ev[0], ev[1]))
    con.commit()
    con.close()


def _verdict(db, scan_id, verdict):
    con = sqlite3.connect(db)
    con.execute("""INSERT INTO normalization (scan_id, verdict, status, meta, created_at)
                   VALUES (?, ?, 'analyzed', '{}', '2026-12-01T00:00:00')""",
                (scan_id, verdict))
    con.commit()
    con.close()


def _cand(scan_id, project, ts, ev=(270.0, 320.0)):
    return {"id": scan_id, "project": project, "name": f"BN_{scan_id}",
            "ts": ts, "ev_min": ev[0], "ev_max": ev[1]}


TARGET = {"id": 1, "project": "prjA", "name": "sample_c_k_stack",
          "ts": "2026-12-01T12:00:00", "ev_min": 270.0, "ev_max": 320.0}


# ---------------- pick_reference ----------------

def test_own_project_first_even_if_farther():
    own = _cand(10, "prjA", "2026-11-01T00:00:00")          # 30 days off
    near = _cand(11, "prjB", "2026-12-01T06:00:00")         # 6 h off
    ref = normalization.pick_reference([near, own], TARGET)
    assert ref["scan_id"] == 10 and ref["cross_project"] is False


def test_nearest_cross_project_when_project_has_none():
    far = _cand(10, "prjB", "2026-11-01T00:00:00")
    near = _cand(11, "prjB", "2026-12-01T06:00:00")
    ref = normalization.pick_reference([far, near], TARGET)
    assert ref["scan_id"] == 11 and ref["cross_project"] is True
    assert ref["offset_h"] == pytest.approx(-6.0)  # reference minus target


def test_coverage_is_required():
    # nearest in date does NOT cover the target (starts 5 eV high) - it must
    # not be picked; the farther one that covers wins
    no_cov = _cand(10, "prjB", "2026-12-01T06:00:00", ev=(275.0, 320.0))
    cov = _cand(11, "prjB", "2026-11-20T00:00:00", ev=(265.0, 325.0))
    ref = normalization.pick_reference([no_cov, cov], TARGET)
    assert ref["scan_id"] == 11


def test_no_candidate_qualifies():
    assert normalization.pick_reference([], TARGET) is None
    assert normalization.pick_reference(
        [_cand(10, "prjB", "2026-12-01T00:00:00", ev=(280.0, 310.0))], TARGET) is None


def test_target_without_energy_range():
    t = dict(TARGET, ev_min=None, ev_max=None)
    assert normalization.pick_reference([_cand(10, "prjB", "2026-12-01T00:00:00")], t) is None


def test_exact_bounds_cover():
    ref = normalization.pick_reference(
        [_cand(10, "prjB", "2026-12-01T00:00:00", ev=(270.0, 320.0))], TARGET)
    assert ref is not None


# ---------------- references() fallback ----------------

def test_references_fallback_only_for_missing_classes(db):
    _add(db, 1, "prjA", "sample_stack")
    _add(db, 2, "prjA", "photo_diode_o_k_stack")        # project HAS a PD
    _add(db, 3, "prjB", "boron_nitride_c_k_stack")      # BN only in prjB
    out = normalization.references(db, "prjA")
    assert "bn" in out["fallback"] and out["fallback"]["bn"][0]["id"] == 3
    assert "pd" not in out["fallback"]                  # PD present locally


# ---------------- references() pairing trim ----------------

def _ref_with_targets(db, n=40):
    """One BN reference at 2026-12-01T12:00 plus n stack targets, one per
    hour from 2026-12-01T00:00 (ids 100..100+n-1)."""
    _add(db, 1, "prjA", "120000_boron_nitride_c_k_stack",
         ts="2026-12-01T12:00:00")
    for i in range(n):
        _add(db, 100 + i, "prjA", f"sample_{i:02d}_stack",
             ts=f"2026-12-{1 + i // 24:02d}T{i % 24:02d}:00:00")


def test_references_pairings_trimmed_nearest_first(db):
    _ref_with_targets(db)
    p = normalization.references(db, "prjA")["pairings"]["1"]
    assert p["total"] == 40
    assert len(p["candidates"]) == 25               # the page's window
    assert p["candidates"][0]["target_id"] == 112   # exactly at the ref's hour
    offs = [abs(c["offset_h"]) for c in p["candidates"]]
    assert offs == sorted(offs)                     # nearest in time first


def test_references_pairing_limit(db):
    _ref_with_targets(db)
    p = normalization.references(db, "prjA", pairing_limit=3)["pairings"]["1"]
    assert p["total"] == 40
    assert [c["target_id"] for c in p["candidates"]] == [112, 111, 113]
    p = normalization.references(db, "prjA", pairing_limit=None)["pairings"]["1"]
    assert len(p["candidates"]) == p["total"] == 40


# ---------------- batch coverage (P4b: QC-only, writes nothing) -------------

def _mk_offline(db, name, project, energies, flux, status="approved"):
    """An off-line entry (approved by default) for the coverage tests."""
    return normalization._write_offline_entry(
        db, name=name, project=project, source_scan_id=1,
        source_name="src", trace_kind="plot", trace_meta={"trace": {}},
        conversion={"preset": "as_is"}, creator="tester",
        curve={"energies": energies, "flux": flux, "n_nan": 0},
        status=status)


def test_batch_coverage_offline_statuses(db, tmp_path):
    _add(db, 1, "prjA", "sample_c_k_stack", ev=(270.0, 320.0))
    _verdict(db, 1, "contaminated")   # reported, never gates a coverage pass
    _add(db, 2, "prjA", "sample_c_k_wide", ev=(250.0, 340.0))
    _add(db, 3, "prjA", "sample_c_k_far", ev=(400.0, 450.0))
    _add(db, 4, "prjA", "154123_boron_nitride_c_k_stack", ev=(270.0, 320.0))
    _add(db, 5, "prjA", "map_scan", kind="map")   # not a target at all
    e = _mk_offline(db, "BN ref", "prjB",
                    [260.0, 270.0, 280.0, 290.0, 300.0, 310.0, 320.0, 330.0],
                    [1.0, 1.1, None, 1.3, 1.4, 1.5, 1.6, 1.7])
    out = normalization.batch_coverage(db, str(tmp_path / "data"), "prjA",
                                       {"source": f"offline:{e['id']}"})
    by_id = {r["scan_id"]: r for r in out["results"]}
    assert set(by_id) == {1, 2, 3, 4}      # the map scan is not a target
    # scan 1 (270-320): full window, one interior gap at 280 eV
    assert by_id[1]["status"] == "partial"
    assert "1 gap energies inside" in by_id[1]["detail"]
    assert by_id[1]["verdict"] == "contaminated"
    # scan 2 (250-340): entry window 260-330 -> missing below and above
    assert by_id[2]["status"] == "partial"
    assert "nothing below 260.00" in by_id[2]["detail"]
    assert "nothing above 330.00" in by_id[2]["detail"]
    # scan 3 (400-450): no overlap at all
    assert by_id[3]["status"] == "none"
    assert "260.00-330.00 eV" in by_id[3]["reason"]
    # scan 4: a reference measurement, never a target
    assert by_id[4]["status"] == "skipped"
    assert "reference measurement" in by_id[4]["reason"]
    assert out["summary"]["partial"] == 2
    assert out["summary"]["none"] == 1
    assert out["summary"]["skipped"] == 1


def test_batch_coverage_offline_full(db, tmp_path):
    _add(db, 1, "prjA", "sample_c_k_stack", ev=(270.0, 320.0))
    e = _mk_offline(db, "ref", "prjA", [265.0, 270.0, 320.0, 325.0],
                    [1.0, 1.1, 1.2, 1.3])
    out = normalization.batch_coverage(db, str(tmp_path / "data"), "prjA",
                                       {"source": f"offline:{e['id']}"})
    r = out["results"][0]
    assert r["status"] == "ok" and "in full" in r["detail"]


def test_batch_coverage_edge_filter(db, tmp_path):
    _add(db, 1, "prjA", "092259_sample_c_k_stack", ev=(270.0, 320.0))
    _add(db, 2, "prjA", "183120_sample_fe_l3l2_stack", ev=(700.0, 740.0))
    e = _mk_offline(db, "ref", "prjA", [265.0, 325.0], [1.0, 1.1])
    out = normalization.batch_coverage(db, str(tmp_path / "data"), "prjA",
                                       {"source": f"offline:{e['id']}",
                                        "edges": ["Fe L3L2"]})
    assert [r["scan_id"] for r in out["results"]] == [2]
    assert out["edges"] == ["Fe L3L2"]


def test_batch_coverage_bad_sources(db):
    _add(db, 1, "prjA", "sample_c_k_stack")
    for bad in ("", "magic", "inline:0", "inline:9", "inline:x",
                "offline:999", "offline:x"):
        with pytest.raises(ValueError):
            normalization.batch_coverage(db, "/nonexistent", "prjA",
                                         {"source": bad})
    e = _mk_offline(db, "ref", "prjA", [265.0, 325.0], [1.0, 1.1],
                    status="migrated")
    with pytest.raises(ValueError, match="not approved"):
        normalization.batch_coverage(db, "/nonexistent", "prjA",
                                     {"source": f"offline:{e['id']}"})


def test_batch_coverage_inline_without_data(db, tmp_path):
    # no scan file on disk: reported per scan as failed, never silent
    _add(db, 1, "prjA", "sample_c_k_stack", ev=(270.0, 320.0))
    out = normalization.batch_coverage(db, str(tmp_path / "data"), "prjA",
                                       {"source": "inline:1"})
    r = out["results"][0]
    assert r["status"] == "failed" and r["reason"]


def test_batch_coverage_inline_gaps(db, tmp_path, monkeypatch):
    import numpy as np
    from sgmcore import flux
    _add(db, 1, "prjA", "sample_c_k_stack", ev=(270.0, 320.0))
    e = np.linspace(270.0, 320.0, 51)
    f = np.ones(51)
    f[10:13] = np.nan
    monkeypatch.setattr(
        normalization, "inline_channel_curve",
        lambda db_path, root, scan_id, channel:
            flux.FluxCurve(e, f, "mcc_ch2", meta={"target_scan": scan_id}))
    out = normalization.batch_coverage(db, str(tmp_path / "data"), "prjA",
                                       {"source": "inline:2"})
    r = out["results"][0]
    assert r["status"] == "partial"
    assert "3 gap energies inside" in r["detail"]
    assert "MCC ch2" in r["detail"]


# ---------------- re-analysis must never downgrade a committed product -----
# Regression (2026-12-15): analyze_scan's upsert overwrote status/meta/created_at
# unconditionally, so the Dec-14 verdict re-run silently downgraded the committed
# 410265 row to 'analyzed' (product file outlived its registry row; found during
# the id repair). _cache_analysis must keep commit provenance intact.

def test_cache_analysis_keeps_committed(db):
    con = sqlite3.connect(db)
    con.execute("""INSERT INTO normalization (scan_id, method, ref_scan_id, product_path,
                                              verdict, status, meta, created_at)
                   VALUES (1, 'bn_bpfy', 9, '/p/1.json', 'contaminated', 'committed',
                           '{"status": "committed", "method": "bn_bpfy"}',
                           '2026-12-14T19:40:57+00:00')""")
    con.commit()
    normalization._cache_analysis(con, 1, "good",
                                  {"status": "analyzed", "verdict": {"state": "good"}})
    con.commit()
    row = con.execute("SELECT status, verdict, meta, created_at, method, product_path "
                      "FROM normalization WHERE scan_id = 1").fetchone()
    con.close()
    assert row[0] == "committed"                        # status preserved
    assert row[1] == "good"                             # verdict still refreshed
    assert json.loads(row[2])["status"] == "committed"  # meta preserved
    assert row[3] == "2026-12-14T19:40:57+00:00"        # created_at preserved
    assert row[4] == "bn_bpfy" and row[5] == "/p/1.json"


def test_cache_analysis_still_refreshes_analyzed(db):
    con = sqlite3.connect(db)
    normalization._cache_analysis(con, 1, "good", {"status": "analyzed", "n": 1})
    con.commit()
    row = con.execute("SELECT status, verdict, meta FROM normalization "
                      "WHERE scan_id = 1").fetchone()
    assert row[0] == "analyzed" and row[1] == "good"
    normalization._cache_analysis(con, 1, "unverified", {"status": "analyzed", "n": 2})
    con.commit()
    row = con.execute("SELECT status, verdict, meta FROM normalization "
                      "WHERE scan_id = 1").fetchone()
    con.close()
    assert row[0] == "analyzed"                         # non-committed rows fully upsert
    assert row[1] == "unverified"
    assert json.loads(row[2])["n"] == 2


# ---------------- degenerate I0 payloads must stay JSON-serializable -------
# Regression (2026-12-15): analyzing a scan with zero/missing charge produced
# NaN/Inf inside the analysis meta. Python's json caches NaN tokens happily,
# but FastAPI's response serializer refuses them ("Out of range float values
# are not JSON compliant") - and the row was already committed, so every read
# of the scan kept failing. _json_safe must null them out on write and on read
# of pre-fix cached rows.

def test_json_safe_nulls_non_finite():
    obj = {"a": float("nan"), "b": [1.0, float("inf"), -float("inf"), None,
                                    {"c": float("nan"), "d": 2.5}], "s": "x"}
    clean = normalization._json_safe(obj)
    assert json.dumps(clean)                       # must serialize cleanly
    assert clean["a"] is None
    assert clean["b"][1] is None and clean["b"][2] is None
    assert clean["b"][3] is None
    assert clean["b"][4]["c"] is None and clean["b"][4]["d"] == 2.5
    assert clean["s"] == "x"


# ---------------- I0 MCC column override (January wiring: ch2) -------------
# The mesh monitor was patched to a different MCC column in the January
# session; the per-scan override must reach flux.scan_i0 and round-trip
# through set_class/census.

def test_set_class_i0_column(db):
    _add(db, 7, "prjA", "stack_7")
    out = normalization.set_class(db, 7, {"i0_column": 1})
    assert out["i0_column"] == 1
    out = normalization.set_class(db, 7, {"i0_column": 0})   # explicit ch1
    assert out["i0_column"] == 0
    with pytest.raises(ValueError):
        normalization.set_class(db, 7, {"i0_column": 9})
    with pytest.raises(ValueError):
        normalization.set_class(db, 7, {})


def test_resolved_i0_column(db):
    """The public resolver behind the dataset page's In-line dropdown:
    the per-scan override when set, else the standard ch1 (column 0)."""
    _add(db, 7, "prjA", "stack_7")
    assert normalization.resolved_i0_column(db, 7) == 0
    normalization.set_class(db, 7, {"i0_column": 1})
    assert normalization.resolved_i0_column(db, 7) == 1
    normalization.set_class(db, 7, {"i0_column": 0})
    assert normalization.resolved_i0_column(db, 7) == 0


def test_analyze_uses_i0_column_override(db, tmp_path, monkeypatch):
    import numpy as np

    _add(db, 7, "prjA", "stack_7")
    (tmp_path / "projects" / "prjA" / "raw" / "stack_7").mkdir(parents=True)
    normalization.set_class(db, 7, {"i0_column": 1})

    class FakeTrace:
        energies = np.array([270.0, 271.0])
        amps = np.array([1e-12, 2e-12])
        charge_nc = np.array([1.0, 2.0])
        dwell_s = 1.0
        incomplete = 0
        column, column_detected, column_note = 1, False, ""

    class FakeVerdict:
        state, reason, noise_rel = "good", "ok", 0.01
        edges_in_range, features = [], []

    captured = {}
    monkeypatch.setattr(normalization.loader, "load_scan",
                        lambda p: type("S", (), {"name": "stack_7"})())
    monkeypatch.setattr(normalization.flux, "scan_i0_auto",
                        lambda scan, **kw: captured.update(kw) or FakeTrace())
    monkeypatch.setattr(normalization.flux, "i0_verdict", lambda t: FakeVerdict())
    monkeypatch.setattr(normalization.flux, "classify_scan", lambda s: None)

    meta = normalization.analyze_scan(db, str(tmp_path), 7, force=True)
    assert captured.get("i0_column") == 1
    assert meta["i0_column"] == 1
    assert meta["i0_detected"] is False


def test_analyze_detects_i0_column_without_override(db, tmp_path, monkeypatch):
    """No stored override -> the engine detects the channel from the scan's
    own frames; the detected column + note travel into the cached meta so the
    UI can surface them (never a silent switch)."""
    import numpy as np

    _add(db, 8, "prjA", "stack_8")
    (tmp_path / "projects" / "prjA" / "raw" / "stack_8").mkdir(parents=True)

    class FakeTrace:
        energies = np.array([270.0, 271.0])
        amps = np.array([1e-12, 2e-12])
        charge_nc = np.array([1.0, 2.0])
        dwell_s = 1.0
        incomplete = 0
        column = 1
        column_detected = True
        column_note = "ch1 shows no flux structure - I0 auto-read from ch2"

    class FakeVerdict:
        state, reason, noise_rel = "good", "ok", 0.01
        edges_in_range, features = [], []

    captured = {}
    monkeypatch.setattr(normalization.loader, "load_scan",
                        lambda p: type("S", (), {"name": "stack_8"})())
    monkeypatch.setattr(normalization.flux, "scan_i0_auto",
                        lambda scan, **kw: captured.update(kw) or FakeTrace())
    monkeypatch.setattr(normalization.flux, "i0_verdict", lambda t: FakeVerdict())
    monkeypatch.setattr(normalization.flux, "classify_scan", lambda s: None)

    meta = normalization.analyze_scan(db, str(tmp_path), 8, force=True)
    assert captured.get("i0_column") is None      # detection, not a choice
    assert meta["i0_column"] == 1
    assert meta["i0_detected"] is True
    assert "ch2" in meta["i0_note"]


def test_analyze_serves_cached_meta_json_safe(db):
    """A cached meta holding NaN tokens (written before the fix) must come
    back sanitized instead of blowing up response serialization."""
    _add(db, 7, "prjA", "stack_7")
    con = sqlite3.connect(db)
    bad_meta = {"status": "analyzed", "scan_id": 7,
                "amps": [float("nan"), 1.0],
                "verdict": {"state": "unverified", "noise_rel": float("inf")}}
    con.execute("""INSERT INTO normalization (scan_id, method, ref_scan_id,
                                              product_path, verdict, status, meta,
                                              created_at)
                   VALUES (7, NULL, NULL, NULL, 'unverified', 'analyzed', ?,
                           '2026-12-15T00:00:00+00:00')""",
                (json.dumps(bad_meta),))
    con.commit()
    con.close()
    meta = normalization.analyze_scan(db, "/nonexistent", 7, force=False)
    assert json.dumps(meta)                        # serializable end to end
    assert meta["amps"][0] is None and meta["amps"][1] == 1.0
    assert meta["verdict"]["noise_rel"] is None


def test_census_carries_bytes(db):
    """The census rows carry the dataset's file size so the scan table can
    sort by it (feature: all dataset lists sortable by file size)."""
    _add(db, 1, "prjA", "small_stack", bytes=512)
    _add(db, 2, "prjA", "big_stack", bytes=99_999)
    cen = normalization.census(db, "prjA")
    by_id = {r["id"]: r for r in cen["scans"]}
    assert by_id[1]["bytes"] == 512
    assert by_id[2]["bytes"] == 99_999


# ---------------- standards catalog (Normalization page lists) ----------------

def test_norm_project_idempotent_and_collapse():
    assert normalization._norm_project("42G15188") == "prj42G15188"
    assert normalization._norm_project("prj42G15188") == "prj42G15188"
    # a doubled prefix is a caller accident (a page that already has the
    # prefix prepending it again) - collapse, don't serve an empty view
    assert normalization._norm_project("prjprj42G15188") == "prj42G15188"


def test_scan_role_user_override_wins(db):
    _add(db, 1, "prjA", "sample_c_k_stack")
    normalization.set_class(db, 1, {"role": "standard"})
    assert normalization.scan_role(db, 1) == {
        "role": "standard", "basis": "marked by a user", "overridden": True}
    # clearing the override falls back to the name inference
    normalization.set_class(db, 1, {"role": None})
    assert normalization.scan_role(db, 1)["overridden"] is False


def test_scan_role_inferred_from_name(db):
    _add(db, 2, "prjA", "ref_ti_l2_stack")
    r = normalization.scan_role(db, 2)
    assert r["role"] == "standard" and r["overridden"] is False
    assert "ref_" in r["basis"]
    _add(db, 3, "prjA", "plain_sample_stack")
    assert normalization.scan_role(db, 3)["role"] == "sample"


def test_scan_role_missing(db):
    with pytest.raises(ValueError):
        normalization.scan_role(db, 99)


def test_standards_catalog_filters_and_explains(db):
    """The catalog lists role=standard scans only - user-marked or inferred -
    and carries the basis so the page can show why."""
    _add(db, 1, "prjA", "sample_c_k_stack")             # sample - out
    _add(db, 2, "prjA", "ref_ti_l2_stack")              # standard: ref_ prefix
    _add(db, 3, "prjB", "citric_acid_c_k_stack")        # standard: compound
    _add(db, 4, "prjB", "BN_415611")                    # standard: BN reference
    _add(db, 5, "prjB", "mystery_stack")
    normalization.set_class(db, 5, {"role": "standard"})        # user-marked
    normalization.set_class(db, 1, {"role": "sample"})          # marked sample - out
    out = normalization.standards_catalog(db)
    by_id = {e["id"]: e for e in out["entries"]}
    assert set(by_id) == {2, 3, 4, 5}
    assert by_id[2]["basis"] == "ref_ prefix"
    assert by_id[2]["overridden"] is False
    assert by_id[3]["basis"].startswith("compound:")
    assert by_id[4]["basis"] == "reference: bn"
    assert by_id[5]["basis"] == "marked by a user"
    assert by_id[5]["overridden"] is True
    # the entry carries what the page's lists show
    assert by_id[3]["project"] == "prjB"
    assert by_id[3]["ev_min"] == 270.0 and by_id[3]["ev_max"] == 320.0


def test_standards_catalog_visible_filter(db):
    """``visible`` is the scope filter (None = no restriction), same
    semantics as list_offline."""
    _add(db, 1, "prjA", "ref_a_stack")
    _add(db, 2, "prjB", "ref_b_stack")
    out = normalization.standards_catalog(db, visible={"prjB"})
    assert [e["id"] for e in out["entries"]] == [2]


def test_standards_catalog_edge_precedence(db):
    """Edge resolution matches the census: user override > energy-range
    rule > name/window inference."""
    from sgmcore import standards
    _add(db, 1, "prjA", "mystery_stack", ev=(280.0, 310.0))
    normalization.set_class(db, 1, {"role": "standard", "edge": "U1"})
    assert normalization.standards_catalog(db)["entries"][0]["edge"] == "U1"
    # a range rule supersedes the per-scan override (set_class clears it)
    normalization.set_class(db, 1, {"edge": "R1", "apply_range": True})
    assert normalization.standards_catalog(db)["entries"][0]["edge"] == "R1"
    # no override, no rule: the inference (whatever it suggests)
    con = sqlite3.connect(db)
    con.execute("DELETE FROM edge_rules")
    con.execute("UPDATE scan_class SET edge = NULL")
    con.commit()
    con.close()
    guess = standards.guess_edge("mystery_stack", 280.0, 310.0)["edge"]
    assert normalization.standards_catalog(db)["entries"][0]["edge"] == guess

