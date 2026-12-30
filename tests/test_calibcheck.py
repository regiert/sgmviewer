"""Phase D energy-calibration diagnostics (sgmcore.calibcheck).

Synthetic, no real data: a weighted gain/offset recovery, the scatter-free
(90 deg, in-polarization-plane) detector that must never be flagged for lacking
elastic peaks, a missing-element case, and an energy-shift case.
"""
import numpy as np

from sgmcore import calibcheck as cc


def test_weighted_calibration_recovers_gain_offset():
    # a detector whose true response is E = 10*ch + 5; sharp peaks dominate
    gain, offset = 10.0, 5.0
    pts = [(1000.0 + 100 * i, (1000.0 + 100 * i - offset) / gain, 1.0)
           for i in range(6)]
    r = cc.weighted_linear_calibration(pts)
    assert abs(r["gain"] - gain) < 1e-6 and abs(r["offset"] - offset) < 1e-6
    assert r["rms"] < 1e-6 and r["n"] == 6


def test_weighted_calibration_weights_sharper_peaks():
    # a noisy point should not move the fit much compared to sharp ones
    pts = [(525.0, 52.5, 1.0), (1254.0, 125.4, 1.0), (1740.0, 174.0, 50.0)]
    r = cc.weighted_linear_calibration(pts)
    assert abs(r["gain"] - 10.0) < 0.5  # the 50-sigma point barely matters


def test_weighted_calibration_too_few_points():
    r = cc.weighted_linear_calibration([(525.0, 52.5, 1.0)])
    assert r["gain"] is None and r["offset"] is None and r["n"] == 1


def _geo():
    # sdd1 in the polarization plane (thomson 0), others off-plane
    return [{"det": "sdd1", "thomson": 0.0},
            {"det": "sdd2", "thomson": 0.5},
            {"det": "sdd3", "thomson": 0.5},
            {"det": "sdd4", "thomson": 1.0}]


def test_scatter_free_detection_and_unknown_polarization():
    sf, known = cc.scatter_free_dets(_geo(), True)
    assert known is True and sf == {"sdd1"}
    # polarization unknown -> nothing guessed, flagged unknown
    sf, known = cc.scatter_free_dets(_geo(), False)
    assert known is False and sf == set()


def test_missing_element_flags_the_detector():
    per = {
        "sdd1": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
        "sdd2": {"O_Ka": 525.1, "Mg_Ka": 1254.1, "Si_Ka": 1740.1},
        "sdd3": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
        "sdd4": {"O_Ka": 525.0, "Si_Ka": 1740.0},   # missing Mg_Ka
    }
    shared = cc.shared_lines(per)
    missing = cc.missing_lines(per, shared)
    assert "Mg_Ka" in missing["sdd4"]
    state, why = cc.detector_state("sdd4", per, shared, missing, set())
    assert state == "suspect" and "Mg_Ka" in why
    # a complete, consistent detector is ok
    state, _ = cc.detector_state("sdd1", per, shared, missing, set())
    assert state == "ok"


def test_systematic_energy_shift_flags_the_detector():
    # a calibration drift shifts *every* line the same way; the median signed
    # deviation across a detector's shared lines must catch it
    per = {
        "sdd1": {"O_Ka": 525.0, "Mg_Ka": 1254.0},
        "sdd2": {"O_Ka": 525.0, "Mg_Ka": 1254.0},
        "sdd3": {"O_Ka": 525.0, "Mg_Ka": 1254.0},
        "sdd4": {"O_Ka": 545.0, "Mg_Ka": 1274.0},   # every line +20 eV
    }
    shared = cc.shared_lines(per)
    missing = cc.missing_lines(per, shared)
    state, why = cc.detector_state("sdd4", per, shared, missing, set())
    assert state == "suspect" and "eV" in why


def test_single_bad_line_does_not_flag_the_detector():
    # one mis-measured line among several must not flag an otherwise good
    # detector: the median signed deviation ignores the outlier
    per = {
        "sdd1": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
        "sdd2": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
        "sdd3": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
        "sdd4": {"O_Ka": 525.0, "Mg_Ka": 1320.0, "Si_Ka": 1740.0},  # Mg +66 eV
    }
    shared = cc.shared_lines(per)
    missing = cc.missing_lines(per, shared)
    state, _ = cc.detector_state("sdd4", per, shared, missing, set())
    assert state == "ok"


def test_too_few_shared_lines_cannot_tell():
    per = {
        "sdd1": {"O_Ka": 525.0},          # only one line shared anywhere
        "sdd2": {"O_Ka": 525.1},
        "sdd3": {}, "sdd4": {},
    }
    shared = cc.shared_lines(per)
    missing = cc.missing_lines(per, shared)
    state, _ = cc.detector_state("sdd1", per, shared, missing, set())
    assert state == "cannot tell"


def test_agreement_tolerance_scales_with_channel_width():
    # the tolerance is a generous floor (15 eV) plus a channel-width-scaled
    # term, so peak-centroid scatter of a few eV must not flag a good detector,
    # while a systematic drift beyond the tolerance must
    per = {"sdd1": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
           "sdd2": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
           "sdd3": {"O_Ka": 528.0, "Mg_Ka": 1257.0, "Si_Ka": 1743.0}}
    shared = cc.shared_lines(per)
    missing = cc.missing_lines(per, shared)
    gains = {"sdd1": 10.0, "sdd2": 10.0, "sdd3": 10.0}
    # every line +3 eV: well within the 15 eV floor -> ok
    state, _ = cc.detector_state("sdd3", per, shared, missing, set(), gains)
    assert state == "ok"
    # every line +20 eV: beyond the tolerance -> suspect
    per["sdd3"] = {"O_Ka": 545.0, "Mg_Ka": 1274.0, "Si_Ka": 1760.0}
    shared = cc.shared_lines(per)
    missing = cc.missing_lines(per, shared)
    state, why = cc.detector_state("sdd3", per, shared, missing, set(), gains)
    assert state == "suspect" and "eV" in why


def test_fit_confidence():
    assert cc.fit_confidence({"gain": None, "n": 1, "rms": None}) == "low"
    assert cc.fit_confidence({"gain": 10.0, "n": 1, "rms": 1.0}) == "low"
    assert cc.fit_confidence({"gain": 10.0, "n": 2, "rms": 1.0}) == "medium"
    assert cc.fit_confidence({"gain": 10.0, "n": 3, "rms": 1.0}) == "high"
    assert cc.fit_confidence({"gain": 10.0, "n": 3, "rms": 9.0}) == "medium"


def test_scatter_free_detector_not_flagged_for_lacking_elastic():
    # sdd1 is scatter-free; it shows the same element lines as the others and
    # simply has no elastic peaks (which are not element lines). It must be ok.
    per = {
        "sdd1": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
        "sdd2": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
        "sdd3": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
        "sdd4": {"O_Ka": 525.0, "Mg_Ka": 1254.0, "Si_Ka": 1740.0},
    }
    shared = cc.shared_lines(per)
    missing = cc.missing_lines(per, shared)
    sf, known = cc.scatter_free_dets(_geo(), True)
    state, _ = cc.detector_state("sdd1", per, shared, missing, sf)
    assert "sdd1" in sf and state == "ok"


# ---------------------------------------------------------------------------
# phase F: the automatic decision
# ---------------------------------------------------------------------------

def _fit(gain, offset, residuals):
    """A calibration_report-style fit record: residuals are (line, resid_eV)."""
    return {"gain": gain, "offset": offset, "rms": 1.0, "n": len(residuals),
            "residuals": [{"line": l, "true": 0.0, "channel": 0.0, "fit": 0.0,
                           "resid": r} for l, r in residuals]}


def _rec(det, fit, state="ok", why="", cg=10.0, co=-30.0):
    return {"det": det, "calibration": fit, "state": state, "why": why,
            "current_gain": cg, "current_offset": co}


def test_line_agreement_counts_and_tolerance():
    fit = _fit(20.0, 0.0, [("O_Ka", 2.0), ("Mg_Ka", -25.0), ("Si_Ka", 35.0)])
    ag = cc.line_agreement(fit)
    # tol = max(15, 1.5*20) = 30: only the 35 eV line disagrees
    assert ag["n"] == 3 and ag["tol_ev"] == 30.0
    assert [r["line"] for r in ag["agree"]] == ["O_Ka", "Mg_Ka"]
    assert [r["line"] for r in ag["outliers"]] == ["Si_Ka"]
    assert cc.line_agreement({"gain": None})["n"] == 0


def test_auto_decide_applies_trustworthy_fit():
    # a suspect detector (systematic offset) whose four lines all agree with
    # the proposed fit: the fit is applied exactly
    fit = _fit(10.4, -33.0, [("O_Ka", 1.0), ("Mg_Ka", -2.0),
                             ("Si_Ka", 0.5), ("Ca_Ka", -1.5)])
    dec = cc.auto_decide([_rec("sdd2", fit, state="suspect",
                               why="systematic offset +12.3 eV")])["sdd2"]
    assert dec["applied"] is True
    assert dec["gain"] == 10.4 and dec["offset"] == -33.0
    assert "systematic offset +12.3 eV" in dec["reason"]
    assert dec["state"] == "suspect" and dec["n_agree"] == 4 and dec["n_lines"] == 4


def test_auto_decide_ok_state_applies_fit():
    # an ok detector is calibrated by the same cross-detector evidence
    fit = _fit(10.0, -30.0, [("O_Ka", 0.5), ("Mg_Ka", 1.0), ("Si_Ka", -0.5)])
    dec = cc.auto_decide([_rec("sdd1", fit)])["sdd1"]
    assert dec["applied"] is True and dec["reason"] == "cross-detector fit applied"


def test_auto_decide_rejects_outlier_driven_fit():
    # the sdd2 stored-error signature: six fitted lines, only two agree with the
    # proposed calibration - the fit is mis-assigned-peak driven and must not
    # be applied even though it "exists"
    fit = _fit(10.08, -10.3,
               [("O_Ka", -1.8), ("Si_Ka", 4.2), ("N_Ka", 45.3),
                ("Mg_Ka", 20.3), ("Na_Ka", 35.3), ("Si_Ka", 43.6)])
    dec = cc.auto_decide([_rec("sdd2", fit, state="ok")])["sdd2"]
    assert dec["applied"] is False
    # the *stored* calibration is what gets applied when the fit is rejected
    assert dec["gain"] == 10.0 and dec["offset"] == -30.0
    assert dec["n_agree"] == 2 and dec["n_lines"] == 6
    assert "not trustworthy" in dec["reason"]
    assert "N_Ka" in dec["reason"]          # the outliers are named
    assert [o["line"] for o in dec["outliers"]] == ["N_Ka", "Mg_Ka", "Na_Ka", "Si_Ka"]


def test_auto_decide_two_line_fit_proves_nothing():
    # two points always fit a line exactly; without a third agreeing line the
    # decision must fall back to the stored calibration
    fit = _fit(10.2, -31.0, [("O_Ka", 0.0), ("Mg_Ka", 0.0)])
    dec = cc.auto_decide([_rec("sdd3", fit)])["sdd3"]
    assert dec["applied"] is False
    assert dec["gain"] == 10.0 and dec["offset"] == -30.0
    assert dec["n_agree"] == 2 and dec["n_lines"] == 2


def test_auto_decide_no_fit_keeps_stored():
    dec = cc.auto_decide([_rec("sdd4", {"gain": None, "offset": None,
                                        "residuals": []},
                               state="cannot tell")])["sdd4"]
    assert dec["applied"] is False
    assert dec["gain"] == 10.0 and dec["offset"] == -30.0
    assert "cannot decide" in dec["reason"]


def test_auto_decide_rejects_nonsense_gain():
    # perfect residuals but a gain four times the stored one: nonsense wins
    fit = _fit(40.0, -30.0, [("O_Ka", 0.1), ("Mg_Ka", -0.2),
                             ("Si_Ka", 0.0), ("Ca_Ka", 0.3)])
    dec = cc.auto_decide([_rec("sdd1", fit)])["sdd1"]
    assert dec["applied"] is False
    assert dec["gain"] == 10.0
    assert "outside" in dec["reason"]


def test_auto_decide_missing_lines_still_applies_present_fit():
    # "missing Mg_Ka" is an intensity/geometry problem, not a calibration
    # one: the fit from the present lines is applied and the reason says so
    fit = _fit(10.1, -32.0, [("O_Ka", 1.0), ("Si_Ka", -1.0), ("Ca_Ka", 0.5)])
    dec = cc.auto_decide([_rec("sdd2", fit, state="suspect",
                               why="missing Mg_Ka")])["sdd2"]
    assert dec["applied"] is True
    assert "missing Mg_Ka" in dec["reason"]