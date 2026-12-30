import pytest

from sgmcore import health


def _dir(ev=700.0, dets=None, has_mcc=True, n_files=1):
    return {"ev": ev, "dets": dets if dets is not None else {"sdd1": 100},
            "has_mcc": has_mcc, "n_files": n_files}


def _stack(n_ev=4, dets=("sdd1", "sdd2", "sdd3", "sdd4"), rows=100,
           intended=None, completed=None, **extra):
    structure = {
        "kind": "stack",
        "dirs": [_dir(ev=700.0 + i, dets={d: rows for d in dets},
                      n_files=len(dets) + 1)
                 for i in range(n_ev)],
        "intended": intended if intended is not None else [700.0 + i for i in range(n_ev)],
        "completed": completed if completed is not None else [700.0 + i for i in range(n_ev)],
        "is_complete": True,
        "n_points": rows,
        "newest_mtime": None,
    }
    structure.update(extra)
    return structure


def _codes(result):
    return [f["code"] for f in result["findings"]]


# --- clean scans -----------------------------------------------------------

def test_clean_stack_is_ok():
    r = health.assess(_stack())
    assert r["status"] == "ok"
    assert r["findings"] == []
    assert r["valid_fraction"] == 1.0
    assert r["usable_energies"] == [700.0, 701.0, 702.0, 703.0]
    assert r["expected_rows"] == 100
    assert r["n_detectors"] == 4
    assert "complete" in r["summary"]


def test_clean_flat_map_is_ok():
    r = health.assess({"kind": "map", "dirs": [_dir(ev=None, dets={"sdd1": 256})],
                       "intended": None, "completed": [], "is_complete": None,
                       "n_points": 256, "newest_mtime": None})
    assert r["status"] == "ok"
    assert r["usable"] is True
    assert "single-energy map" in r["summary"]


# --- stopped / incomplete scans ---------------------------------------------

def test_stopped_stack_is_incomplete_with_usable_prefix():
    intended = [700.0 + i for i in range(171)]
    completed = intended[:30]
    r = health.assess(_stack(n_ev=30, intended=intended, completed=completed))
    assert r["status"] == "incomplete"
    assert "energies_missing" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "energies_missing")
    assert f["detail"]["n_missing"] == 141
    assert f["detail"]["first_missing"] == 730.0
    # the 30 energies that are on disk stay usable
    assert r["usable_energies"] == [700.0 + i for i in range(30)]
    assert "stopped after 30 of 171" in r["summary"]


def test_full_energies_without_clean_stop_warn():
    r = health.assess(_stack(is_complete=False))
    assert r["status"] == "warn"
    assert "not_marked_complete" in _codes(r)


def test_still_arriving_is_incomplete():
    r = health.assess(_stack(newest_mtime=1000.0), now=1030.0)
    assert r["status"] == "incomplete"
    assert "still_arriving" in _codes(r)
    # quiet for longer than the window: settled
    r = health.assess(_stack(newest_mtime=1000.0), now=1000.0 + 3600.0)
    assert r["status"] == "ok"


def test_future_mtime_is_not_still_arriving():
    r = health.assess(_stack(newest_mtime=2000.0), now=1000.0)
    assert r["status"] == "ok"


# --- truncation and detector defects -----------------------------------------

def test_truncated_raster_is_bad_and_excluded_from_usable():
    s = _stack()
    s["dirs"][2]["dets"]["sdd1"] = 90       # one detector short in one energy
    r = health.assess(s)
    assert r["status"] == "bad"
    assert "truncated_raster" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "truncated_raster")
    assert f["ev"] == 702.0
    assert f["detail"]["short"] == [{"det": "sdd1", "rows": 90, "expected": 100}]
    assert r["usable_energies"] == [700.0, 701.0, 703.0]
    # 15 of 16 slots full
    assert r["valid_fraction"] == pytest.approx(15 / 16)


def test_h5_point_count_raises_expected_rows():
    s = _stack(n_points=200)      # command expected 200 px, files hold 100
    r = health.assess(s)
    assert r["expected_rows"] == 200
    assert "truncated_raster" in _codes(r)
    assert r["valid_fraction"] == 0.0


def test_detectors_disagree_warns():
    s = _stack()
    s["dirs"][1]["dets"]["sdd2"] = 99
    r = health.assess(s)
    assert "detectors_disagree" in _codes(r)
    assert "truncated_raster" in _codes(r)   # 99 < 100 is also truncation
    assert r["status"] == "bad"


def test_detectors_missing_warns():
    s = _stack()
    del s["dirs"][0]["dets"]["sdd4"]
    r = health.assess(s)
    assert "detectors_missing" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "detectors_missing")
    assert f["detail"]["missing"] == ["sdd4"]
    assert r["status"] == "warn"
    # a missing detector is not a bad finding: the energy stays usable
    assert 700.0 in r["usable_energies"]


def test_empty_energy_dir_is_bad():
    s = _stack()
    s["dirs"][1]["dets"] = {}
    r = health.assess(s)
    assert "empty_energy" in _codes(r)
    assert r["status"] == "bad"
    assert 701.0 not in r["usable_energies"]
    assert "1 energy dirs without data" in r["summary"]


def test_no_detector_data_is_bad():
    s = _stack()
    for d in s["dirs"]:
        d["dets"] = {}
    r = health.assess(s)
    assert r["status"] == "bad"
    assert _codes(r) == ["no_detector_data"]   # one finding, not per dir
    assert r["valid_fraction"] == 0.0
    assert r["usable_energies"] == []


def test_missing_i0_file_warns():
    s = _stack()
    s["dirs"][0]["has_mcc"] = False
    r = health.assess(s)
    assert "no_i0_file" in _codes(r)
    assert r["status"] == "warn"


# --- structure failures -------------------------------------------------------

def test_missing_directory_is_bad():
    r = health.assess(None)
    assert r["status"] == "bad"
    assert _codes(r) == ["dir_missing"]
    assert r["valid_fraction"] == 0.0


def test_worst_finding_wins():
    # warn (no i0) + bad (truncated) + incomplete (stopped) -> incomplete
    s = _stack(intended=[700.0, 701.0, 702.0], completed=[700.0, 701.0])
    s["dirs"][0]["has_mcc"] = False
    s["dirs"][1]["dets"]["sdd1"] = 50
    r = health.assess(s)
    assert r["status"] == "incomplete"
    codes = _codes(r)
    assert {"no_i0_file", "truncated_raster", "energies_missing"} <= set(codes)


# --- Tier 1: h5 metadata, ring current, I0 traces (phase H2) -----------------

def _traces(s, **by_ev):
    """Attach an I0 trace per energy dir (ev -> values)."""
    for d in s["dirs"]:
        d["i0_trace"] = by_ev.get(d["ev"], [1.0] * 32)


def test_clean_tier1_is_still_ok():
    s = _stack(ring=[219.0 + 0.1 * i for i in range(4)])
    _traces(s)
    r = health.assess(s)
    assert r["status"] == "ok"
    assert r["findings"] == []


def test_tier1_absent_evidence_adds_nothing():
    # no ring, no h5_error, no i0_trace keys: verdict identical to H1
    r = health.assess(_stack())
    assert r["status"] == "ok"


def test_i0_collapse_is_bad_and_excludes_the_energy():
    s = _stack()
    _traces(s)
    # energy 701: normal flux, then a beam dump that stays down
    s["dirs"][1]["i0_trace"] = [100.0] * 20 + [0.5] * 10
    r = health.assess(s)
    assert r["status"] == "bad"
    assert "i0_collapse" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "i0_collapse")
    assert f["ev"] == 701.0
    assert f["detail"]["tail_samples"] == 10
    assert 701.0 not in r["usable_energies"]
    assert 700.0 in r["usable_energies"]
    assert "I0 collapse" in r["summary"]


def test_i0_brief_dip_is_not_a_collapse():
    s = _stack()
    for d in s["dirs"]:
        d["i0_trace"] = [100.0] * 32
    # a collapse that recovers before the end does not "stay down"
    s["dirs"][0]["i0_trace"] = [100.0] * 10 + [0.5] * 3 + [100.0] * 19
    r = health.assess(s)
    assert "i0_collapse" not in _codes(r)
    assert r["status"] == "ok"


def test_i0_collapse_needs_a_sustained_tail():
    s = _stack()
    _traces(s)
    # only 2 samples of 32 below threshold: below the tail-fraction floor
    s["dirs"][0]["i0_trace"] = [100.0] * 30 + [0.5, 0.4]
    r = health.assess(s)
    assert "i0_collapse" not in _codes(r)


def test_i0_unreadable_file_warns():
    s = _stack()
    _traces(s)
    s["dirs"][2]["i0_trace"] = None      # mcc file present, nothing readable
    r = health.assess(s)
    assert "i0_unreadable" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "i0_unreadable")
    assert f["ev"] == 702.0
    assert r["status"] == "warn"
    # unreadable I0 does not make the energy unusable
    assert 702.0 in r["usable_energies"]


def test_i0_level_jump_warns():
    s = _stack()
    _traces(s)
    s["dirs"][2]["i0_trace"] = [10.0] * 32     # flux came back 10x weaker
    r = health.assess(s)
    assert "i0_level_jump" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "i0_level_jump")
    assert f["ev"] == 702.0
    assert f["detail"]["from_ev"] == 701.0
    assert f["detail"]["ratio"] == pytest.approx(10.0, abs=0.01)
    # a jump alone is advisory: the energy stays usable
    assert 702.0 in r["usable_energies"]


def test_i0_outlier_energy_warns():
    s = _stack(n_ev=6)
    _traces(s)
    s["dirs"][3]["i0_trace"] = [1000.0] * 32   # one hot energy among calm ones
    r = health.assess(s)
    assert "i0_outlier_energy" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "i0_outlier_energy")
    assert f["ev"] == 703.0
    assert r["status"] == "warn"


def test_i0_outlier_needs_three_energies():
    s = _stack(n_ev=2)
    _traces(s)
    s["dirs"][1]["i0_trace"] = [1000.0] * 32
    r = health.assess(s)
    assert "i0_outlier_energy" not in _codes(r)
    # ...but the pair-wise jump still fires
    assert "i0_level_jump" in _codes(r)


# --- Tier 1: dark I0 monitors (calibration 2026-12-17) ----------------------

def test_trace_is_dark_classification():
    # steady flux and a real dump (clean early half) are NOT dark
    assert not health._trace_is_dark([1.0] * 32)
    assert not health._trace_is_dark([7.0] * 20 + [0.0] * 12)
    # no flux at all: early-half median <= 0
    assert health._trace_is_dark([-0.5] * 32)
    # majority-negative early half (>25%) is dark even when the median of
    # the early half is still positive
    assert health._trace_is_dark([0.5] * 10 + [-0.5] * 6 + [10.0] * 16)
    # early-half median <= 0 is dark
    assert health._trace_is_dark([-0.5] * 10 + [0.5] * 6 + [10.0] * 16)


def test_dark_scan_reports_i0_dark_and_skips_ratio_noise():
    s = _stack(n_ev=4)
    # every energy is dark noise, but with overall medians that would look
    # like a ~19x level jump if they were allowed into the ratio checks
    s["dirs"][0]["i0_trace"] = [-0.5] * 16 + [1.0] * 16      # median 0.25
    s["dirs"][1]["i0_trace"] = [-0.5] * 16 + [10.0] * 16     # median 4.75
    s["dirs"][2]["i0_trace"] = [-0.5] * 16 + [1.0] * 16
    s["dirs"][3]["i0_trace"] = [-0.5] * 16 + [1.0] * 16
    r = health.assess(s)
    assert "i0_dark" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "i0_dark")
    assert f["detail"]["n_dark"] == 4
    # the ratio checks are skipped on a dark scan: no noise findings
    assert "i0_level_jump" not in _codes(r)
    assert "i0_outlier_energy" not in _codes(r)
    assert "i0_collapse" not in _codes(r)
    # i0_dark informs, never blocks: warn, and the energies stay usable
    assert r["status"] == "warn"
    assert r["usable_energies"] == [700.0, 701.0, 702.0, 703.0]


def test_genuine_dump_in_a_dark_scan_still_collapses():
    s = _stack(n_ev=4)
    # three dark energies ...
    for d in s["dirs"][:3]:
        d["i0_trace"] = [-0.5] * 16 + [1.0] * 16
    # ... and one that carried real flux then dumped (the observed signature):
    # the dark-scan handling must not mask a real beam dump
    s["dirs"][3]["i0_trace"] = [7.2] * 20 + [-0.001] * 12
    r = health.assess(s)
    assert "i0_dark" in _codes(r)          # 3 of 4 energies dark
    assert "i0_collapse" in _codes(r)      # the dump is real
    f = next(f for f in r["findings"] if f["code"] == "i0_collapse")
    assert f["ev"] == 703.0
    assert 703.0 not in r["usable_energies"]
    assert r["status"] == "bad"


def test_ring_dip_and_loss():
    s = _stack(ring=[219.0, 219.2, 150.0, 219.1])     # 32% dip
    _traces(s)
    r = health.assess(s)
    assert "ring_dip" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "ring_dip")
    assert f["detail"]["min_index"] == 2
    assert f["ev"] == 702.0          # ring follows sorted energy order
    assert r["status"] == "warn"

    s = _stack(ring=[219.0, 219.2, 40.0, 219.1])      # 82% drop: a loss
    _traces(s)
    r = health.assess(s)
    assert "ring_loss" in _codes(r)
    assert "ring_dip" not in _codes(r)      # worst wins, not both
    assert r["status"] == "bad"


def test_ring_without_energy_mapping_still_judges():
    s = _stack(ring=[219.0, 219.2, 40.0])    # length != n dirs: no ev
    _traces(s)
    r = health.assess(s)
    f = next(f for f in r["findings"] if f["code"] == "ring_loss")
    assert f["ev"] is None
    assert f["detail"]["min_index"] == 2


def test_flat_map_collapse_has_no_energy():
    s = {"kind": "map",
         "dirs": [{"ev": None, "dets": {"sdd1": 256}, "has_mcc": True,
                   "n_files": 3,
                   "i0_trace": [50.0] * 100 + [0.2] * 20}],
         "intended": None, "completed": [], "is_complete": None,
         "n_points": 256, "newest_mtime": None,
         "ring": [], "h5_error": None}
    r = health.assess(s)
    assert "i0_collapse" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "i0_collapse")
    assert f["ev"] is None
    assert r["usable"] is False              # bad -> the map is not usable


def test_h5_unreadable_warns():
    s = _stack(h5_error="h5 metadata unreadable: unable to open file")
    _traces(s)
    r = health.assess(s)
    assert "h5_unreadable" in _codes(r)
    assert r["status"] == "warn"


def test_energy_list_anomalies_warn():
    s = _stack(intended=[700.0, 700.0, 701.0])
    _traces(s)
    r = health.assess(s)
    assert "energy_list_anomaly" in _codes(r)
    f = next(f for f in r["findings"] if f["code"] == "energy_list_anomaly")
    assert f["detail"]["which"] == "intended"
    assert f["detail"]["issue"] == "duplicates"

    s = _stack(completed=[701.0, 700.0, 702.0])
    _traces(s)
    r = health.assess(s)
    f = next(f for f in r["findings"] if f["code"] == "energy_list_anomaly")
    assert f["detail"]["issue"] == "non_monotonic"


def test_single_sample_trace_is_silent():
    s = _stack()
    for d in s["dirs"]:
        d["i0_trace"] = [7.0]
    r = health.assess(s)
    assert r["status"] == "ok"
