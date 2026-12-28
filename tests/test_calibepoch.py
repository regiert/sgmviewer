"""Phase G epochs (sgmcore.calibepoch): pooling, change points, resolution.

Synthetic, no real data. Covers the plan 4.5/4.6 requirements: pooling
robust to a bad scan, a step change mid-project making two epochs, a single
deviating scan flagged and never promoted, tiny projects (1-3 scans), weak
epochs labelled weak, the resolution order (own -> epoch -> stored), the
deviates flag, and degenerate inputs (no usable evidence never invents an
epoch).
"""
import math

from sgmcore import calibepoch as ce


def _pt(scan_id, ts, gain, offset, *, sg=0.02, so=0.5, trusted=True,
        quality=0.9):
    return {"scan_id": scan_id, "ts": ts, "gain": gain, "offset": offset,
            "sigma_gain": sg, "sigma_offset": so, "trusted": trusted,
            "quality": quality}


# ---------------------------------------------------------------------------
# build_epochs
# ---------------------------------------------------------------------------

def test_single_scan_project():
    # one scan -> one epoch from that scan (or none if weak): the sigma here
    # is tight enough for a strong epoch
    pts = [_pt(1, "2026-01-01 10:00:00", 10.0, 2.0, sg=0.01, so=0.5)]
    eps = ce.build_epochs(pts)
    assert len(eps) == 1
    e = eps[0]
    assert e["seq"] == 0 and e["n_scans"] == 1 and e["n_dev"] == 0
    assert abs(e["gain"] - 10.0) < 1e-9 and abs(e["offset"] - 2.0) < 1e-9
    assert e["scan_ids"] == [1]
    assert e["weak"] is False
    # the same scan with a fat sigma is a weak epoch (still one, still used)
    pts = [_pt(1, "2026-01-01 10:00:00", 10.0, 2.0, sg=0.05, so=2.0)]
    e = ce.build_epochs(pts)[0]
    assert e["weak"] is True


def test_pooling_robust_to_a_bad_scan():
    # five trusted scans, one wildly off: the epoch stays with the four,
    # the bad one is flagged (n_dev), never promoted, never splits
    pts = [_pt(i, f"2026-01-0{i} 10:00:00", 10.0 + 0.001 * i, 1.0)
           for i in range(1, 5)]
    pts.append(_pt(5, "2026-01-05 10:00:00", 10.8, 40.0))
    eps = ce.build_epochs(pts)
    assert len(eps) == 1
    e = eps[0]
    assert abs(e["gain"] - 10.0025) < 0.02      # the outlier did not move it
    assert abs(e["offset"] - 1.0) < 0.5
    assert e["n_scans"] == 4                    # pooled members only
    assert e["n_dev"] == 1                      # the bad one is flagged
    assert e["weak"] is False


def test_step_change_makes_two_epochs():
    # >= 2 consecutive deviating scans that agree: a real shift, two epochs
    pts = ([_pt(i, f"2026-01-0{i} 10:00:00", 10.0, 0.0) for i in range(1, 4)]
           + [_pt(i, f"2026-01-{i:02d} 10:00:00", 10.6, 3.0)
              for i in range(4, 7)])
    eps = ce.build_epochs(pts)
    assert len(eps) == 2
    e0, e1 = eps
    assert e0["seq"] == 0 and e1["seq"] == 1
    assert abs(e0["gain"] - 10.0) < 0.02 and abs(e0["offset"]) < 0.5
    assert abs(e1["gain"] - 10.6) < 0.02 and abs(e1["offset"] - 3.0) < 0.5
    assert e0["n_scans"] == 3 and e1["n_scans"] == 3
    assert e0["n_dev"] == 0 and e1["n_dev"] == 0
    assert e0["t1"] == "2026-01-03 10:00:00"
    assert e1["t0"] == "2026-01-04 10:00:00"


def test_single_deviating_scan_is_flagged_not_promoted():
    # the last scan deviates alone: one epoch at the pooled value, the
    # deviating scan counted, nothing split
    pts = [_pt(i, f"2026-01-0{i} 10:00:00", 10.0, 0.0) for i in range(1, 5)]
    pts.append(_pt(5, "2026-01-05 10:00:00", 10.5, 5.0))
    eps = ce.build_epochs(pts)
    assert len(eps) == 1
    e = eps[0]
    assert abs(e["gain"] - 10.0) < 0.02         # NOT the deviating value
    assert e["n_dev"] == 1 and e["n_scans"] == 4


def test_two_deviations_that_disagree_do_not_split():
    # two consecutive outliers pointing in different directions are two
    # errors, not a shift: one epoch, both flagged
    pts = [_pt(i, f"2026-01-0{i} 10:00:00", 10.0, 0.0) for i in range(1, 4)]
    pts.append(_pt(4, "2026-01-04 10:00:00", 10.7, 0.0))
    pts.append(_pt(5, "2026-01-05 10:00:00", 9.3, 0.0))
    eps = ce.build_epochs(pts)
    assert len(eps) == 1
    assert abs(eps[0]["gain"] - 10.0) < 0.02
    assert eps[0]["n_dev"] == 2


def test_tiny_projects():
    # 1, 2 and 3 stable scans each yield exactly one epoch
    for n in (1, 2, 3):
        pts = [_pt(i, f"2026-01-0{i} 10:00:00", 10.0, 0.0)
               for i in range(1, n + 1)]
        eps = ce.build_epochs(pts)
        assert len(eps) == 1, n
        assert eps[0]["n_scans"] == n, n
        assert abs(eps[0]["gain"] - 10.0) < 0.02


def test_untrusted_and_low_quality_contribute_no_weight():
    # they still receive the epoch (they are not deviations)
    pts = [_pt(1, "2026-01-01 10:00:00", 10.0, 0.0),
           _pt(2, "2026-01-02 10:00:00", 10.0, 0.0)]
    pts.append(_pt(3, "2026-01-03 10:00:00", 20.0, 500.0, trusted=False))
    pts.append(_pt(4, "2026-01-04 10:00:00", 30.0, 900.0, quality=0.1))
    eps = ce.build_epochs(pts)
    assert len(eps) == 1
    assert eps[0]["n_scans"] == 2               # only the trusted pair pooled
    assert eps[0]["n_dev"] == 0                 # neither is a "deviation"
    assert abs(eps[0]["gain"] - 10.0) < 0.02


def test_no_usable_points_never_invents_an_epoch():
    assert ce.build_epochs([]) == []
    pts = [_pt(1, "2026-01-01 10:00:00", 10.0, 0.0, trusted=False)]
    assert ce.build_epochs(pts) == []


def test_unordered_input_is_sorted_by_ts():
    pts = [_pt(3, "2026-01-03 10:00:00", 10.6, 3.0),
           _pt(1, "2026-01-01 10:00:00", 10.0, 0.0),
           _pt(4, "2026-01-04 10:00:00", 10.6, 3.0),
           _pt(2, "2026-01-02 10:00:00", 10.0, 0.0)]
    eps = ce.build_epochs(pts)
    assert len(eps) == 2                        # step after the 10.0 pair
    assert eps[0]["n_scans"] == 2 and eps[1]["n_scans"] == 2
    assert eps[0]["t0"] == "2026-01-01 10:00:00"
    assert eps[0]["t1"] == "2026-01-02 10:00:00"
    assert eps[1]["t0"] == "2026-01-03 10:00:00"


# ---------------------------------------------------------------------------
# resolve (plan 4.6)
# ---------------------------------------------------------------------------

def _epoch(gain=10.0, offset=0.0, *, weak=False):
    return {"seq": 0, "t0": "2026-01-01 00:00:00",
            "t1": "2026-01-31 00:00:00", "gain": gain, "offset": offset,
            "sigma_gain": 0.01, "sigma_offset": 0.5,
            "sigma500": 8.0 if weak else 1.0,
            "sigma1000": 15.0 if weak else 2.0,
            "n_scans": 3, "n_dev": 0, "weak": weak, "scan_ids": [1, 2, 3]}


def _own(gain=10.02, offset=0.2, *, trusted=True):
    return {"trusted": trusted, "gain": gain, "offset": offset,
            "sigma_gain": 0.05, "sigma_offset": 2.0}


def test_resolve_own_consistent():
    r = ce.resolve(_own(), [_epoch()], "2026-01-15 10:00:00")
    assert r["source"] == "own" and not r["deviates"]
    assert r["state"] == "ok" and r["epoch_seq"] == 0


def test_resolve_own_deviating_is_flagged_not_overwritten():
    # a +0.4 eV/ch gain jump: 20 eV at 500 eV against a combined sigma of
    # ~4 eV -> deviates, suspect - the value stays "own", never promoted
    r = ce.resolve(_own(gain=10.4), [_epoch()], "2026-01-15 10:00:00")
    assert r["source"] == "own" and r["deviates"] is True
    assert r["state"] == "suspect"


def test_resolve_falls_back_to_epoch():
    # no usable own evidence: the epoch answers, labelled inferred (or
    # unverified when weak) - never "ok"
    r = ce.resolve(None, [_epoch()], "2026-01-15 10:00:00")
    assert r["source"] == "epoch" and r["state"] == "inferred"
    r = ce.resolve(_own(trusted=False), [_epoch(weak=True)],
                   "2026-01-15 10:00:00")
    assert r["source"] == "epoch" and r["state"] == "unverified"


def test_resolve_stored_fallback():
    # nothing but the stored profile: unverified, and the only state a
    # stored value may ever carry
    r = ce.resolve(None, [], "2026-01-15 10:00:00")
    assert r == {"source": "stored", "deviates": False, "epoch": None,
                 "epoch_seq": None, "state": "unverified"}


def test_resolve_scan_covers_all_detectors():
    own = {"sdd1": _own(), "sdd3": _own(trusted=False)}
    epochs = {"sdd1": [_epoch()], "sdd2": [_epoch()]}
    res = ce.resolve_scan(own, epochs, "2026-01-15 10:00:00")
    assert set(res) == {"sdd1", "sdd2", "sdd3"}
    assert res["sdd1"]["source"] == "own"
    assert res["sdd2"]["source"] == "epoch"
    # sdd3 has no epoch and untrusted own evidence -> honest stored fallback
    assert res["sdd3"]["source"] == "stored" and res["sdd3"]["state"] == "unverified"