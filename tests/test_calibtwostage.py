"""Two-stage calibration determination (sgmcore.calibevidence.align /
absolute_scale / two_stage), the 2026-12-21 re-evaluation of the pipeline.

Stage 1 registers the detectors to each other with no line table (features
of the same sample must coincide under the correct calibrations); stage 2
pins the one free global parameter - the overall energy scale - by matching
the aligned shared features onto the tabulated lines. Synthetic only:

- recovery from stored errors of tens of eV / a few % (the 416238/414192
  failure mode that nearest-line assignment locks onto wrong lines for);
- stage 1 alone leaves the global frame at the prior - stage 2 is what
  fixes it (coincidence is invariant under a global affine shift);
- single-detector artifacts cannot drag the solution (no partner, zero
  coincidence score);
- a thin component set that matches the lines exactly under a wild gain
  jump is rejected (the 415689 lesson: only the plausibility band catches
  it);
- degenerate inputs return the prior untrusted and never raise.
"""
import numpy as np

from sgmcore import calibevidence as ce

RNG = np.random.default_rng(54321)

LINES = {"C_Ka": 277.0, "O_Ka": 524.9, "Fe_La": 705.0,
         "Ni_La": 851.5, "Cu_La": 929.7, "Zn_La": 1011.7,
         "Na_Ka": 1041.0, "Si_Ka": 1740.0}


def _peaks(gain, offset, sigma_ch=0.3):
    """Components of one synthetic detector: every tabulated line at the
    true calibration with centroid jitter, log-spread areas (the same
    recipe as the consensus tests)."""
    out = []
    for ev in LINES.values():
        ch = (ev - offset) / gain + RNG.normal(0.0, sigma_ch)
        out.append((ch, float(np.exp(RNG.uniform(0.0, 3.0)))))
    return out


def _world():
    """Four detectors with distinct true calibrations."""
    truth, dets = {}, {}
    for d in ("sdd1", "sdd2", "sdd3", "sdd4"):
        g_true = 10.0 + RNG.normal(0.0, 0.1)
        o_true = RNG.normal(0.0, 3.0)
        truth[d] = (g_true, o_true)
        dets[d] = _peaks(g_true, o_true)
    return truth, dets


def test_two_stage_recovers_from_bad_priors():
    """The 416238/414192 mode: stored offsets 10-30 eV off, gains a few %
    off. Nearest-line assignment locks onto wrong lines and keeps the
    stored value; the two-stage registration must converge to the truth."""
    truth, dets = _world()
    priors = {d: (truth[d][0] * (1 + RNG.uniform(-0.03, 0.03)),
                  truth[d][1] + RNG.uniform(10.0, 30.0)) for d in dets}
    res = ce.two_stage(dets, priors)
    for d in dets:
        g, o = res[d]["gain"], res[d]["offset"]
        assert abs(g - truth[d][0]) < 0.05, (d, g, truth[d])
        assert abs(o - truth[d][1]) < 3.0, (d, o, truth[d])
        assert res[d]["trusted"], d
        assert res[d]["n_coinc"] >= 4, d
        # every element line lands at its true energy in every detector
        for name, e in LINES.items():
            ch = (e - truth[d][1]) / truth[d][0]
            assert abs(g * ch + o - e) < 3.0, (d, name, g * ch + o)
    # estimate() consumes the stage-2 result unchanged
    ev = ce.estimate("sdd1", cons=res["sdd1"],
                     prior_gain=priors["sdd1"][0],
                     prior_offset=priors["sdd1"][1])
    assert ev.trusted and "consensus" in ev.methods


def test_stage1_alone_leaves_global_frame_at_prior():
    """A *common* stored error keeps the four detectors mutually aligned,
    so stage 1 cannot see it - and stage 2 must then fix it."""
    truth, dets = _world()
    priors = {d: (truth[d][0] * 1.05, truth[d][1] + 30.0) for d in dets}
    al = ce.align(dets, priors)
    for d in dets:
        # still sitting in the (wrong) common frame
        assert al[d]["gain"] > truth[d][0] * 1.02, d
        assert al[d]["offset"] > truth[d][1] + 10.0, d
    res = ce.two_stage(dets, priors)
    for d in dets:
        assert abs(res[d]["gain"] - truth[d][0]) < 0.05, d
        assert abs(res[d]["offset"] - truth[d][1]) < 3.0, d
        assert res[d]["trusted"], d


def test_single_detector_artifacts_do_not_move_result():
    """Detector-specific artifacts have no partner in the others: they
    dilute the coincidence mean but cannot drag the solution."""
    truth, dets = _world()
    priors = {d: (truth[d][0] * (1 + RNG.uniform(-0.02, 0.02)),
                  truth[d][1] + RNG.uniform(10.0, 25.0)) for d in dets}
    clean = ce.two_stage(dets, priors)
    rng2 = np.random.default_rng(7)
    dirty = {d: list(v) for d, v in dets.items()}
    for d in ("sdd1", "sdd3"):
        max_area = max(a for _, a in dets[d])
        for _ in range(6):
            # channels >= 20 eV away from every tabulated line under the
            # true calibration (mid-continuum junk)
            e_art = 300.0 + rng2.uniform(0.0, 1400.0)
            if min(abs(e_art - e) for e in LINES.values()) < 20.0:
                continue
            ch = (e_art - truth[d][1]) / truth[d][0]
            dirty[d].append((ch, 3.0 * max_area))
    res = ce.two_stage(dirty, priors)
    for d in dets:
        assert abs(res[d]["gain"] - clean[d]["gain"]) < 0.01 * clean[d]["gain"], d
        assert abs(res[d]["offset"] - clean[d]["offset"]) < 2.0, d
        assert res[d]["trusted"] == clean[d]["trusted"], d


def test_wild_gain_exact_match_is_rejected():
    """The 415689 lesson: a thin component set can match the tabulated
    lines exactly under a +32 % gain jump. Stage 1's search window stops
    short of it and the plausibility band rejects what is left - never
    trusted."""
    truth, _ = _world()
    jump = 1.32
    dets = {}
    for d in ("sdd1", "sdd2", "sdd3", "sdd4"):
        g_j = truth[d][0] * jump
        o_j = truth[d][1] - 40.0
        dets[d] = [((LINES[n] - o_j) / g_j, 10.0)
                   for n in ("C_Ka", "O_Ka", "Fe_La")]
    priors = {d: truth[d] for d in dets}
    res = ce.two_stage(dets, priors)
    for d in dets:
        assert not res[d]["trusted"], d
        # whichever guard fires - the thin component set trips the anchor
        # floor, the window edge or the plausibility band - the result must
        # stay untrusted
        assert (not res[d]["sanity_ok"] or res[d]["at_edge"]
                or res[d]["n_abs"] < ce.MIN_ANCHORS_TRUSTED
                or res[d]["quality"] < ce.MIN_QUALITY_TRUSTED), d


def test_narrow_line_set_prior_locks_global_gain():
    """With less than the minimum span of matched lines the global gain has
    no lever arm: the global search goes offset-only and the result is
    never trusted as a full determination."""
    truth, dets = _world()
    priors = {d: (truth[d][0], truth[d][1] + 25.0) for d in dets}
    narrow = {"N_Ka": 415.0, "O_Ka": 524.9}          # 110 eV span
    res = ce.two_stage(dets, priors, lines=narrow)
    for d in dets:
        assert res[d]["offset_only"], d
        # two anchors only: the offset is ill-conditioned by construction
        assert abs(res[d]["offset"] - truth[d][1]) < 5.0, d
        assert not res[d]["trusted"], d


def test_degenerate_inputs_never_raise():
    assert ce.two_stage({}, {}) == {}
    dets = {"sdd1": [], "sdd2": [(50.0, 1.0)]}
    res = ce.two_stage(dets, {"sdd1": (10.0, 0.0), "sdd2": (10.0, 0.0)})
    assert not res["sdd1"]["trusted"] and not res["sdd2"]["trusted"]
    # a lone detector: nothing to coincide with
    res = ce.two_stage({"sdd1": _peaks(10.0, 0.0)}, {"sdd1": (10.0, 0.0)})
    assert not res["sdd1"]["trusted"]