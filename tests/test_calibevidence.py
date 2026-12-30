"""Phase G evidence-pooled calibration (sgmcore.calibevidence).

Synthetic, no real data. Covers: elastic ladder recovery (full span and
the offset-only fine-stack case), fixed-line persistence, consensus
convergence from a badly-wrong prior (the G0 failure mode), the
G0 grid-edge runaway guard, degenerate inputs, and the Bayesian
combination in ``estimate``.
"""
import numpy as np

from sgmcore import calibevidence as ce

RNG = np.random.default_rng(12345)

LINES = {"C_Ka": 277.0, "O_Ka": 524.9, "Fe_La": 705.0,
         "Ni_La": 851.5, "Cu_La": 929.7, "Zn_La": 1011.7,
         "Na_Ka": 1041.0, "Si_Ka": 1740.0}


def _synthetic_peaks(gain, offset, sigma_ch=0.3):
    """Peaks of a synthetic detector: every tabulated line at the true
    calibration (gain, offset) plus realistic centroid jitter (a fitted
    peak sits within a few tenths of a channel), areas log-spread."""
    out = []
    for ev in LINES.values():
        ch = (ev - offset) / gain + RNG.normal(0.0, sigma_ch)
        area = float(np.exp(RNG.uniform(0.0, 3.0)))
        out.append((ch, area))
    return out


def test_elastic_ladder_recovers_gain_offset():
    gain, offset = 10.5, 4.0
    evs = np.linspace(700.0, 760.0, 25)          # 60 eV span: slope OK
    ch = (evs - offset) / gain + RNG.normal(0.0, 0.05, evs.size)
    r = ce.elastic_ladder(evs, ch, 10.0, 0.0)
    assert r is not None and not r["offset_only"]
    assert abs(r["gain"] - gain) < 0.1
    # the offset is an extrapolation to ch=0 from a ~6-channel lever arm:
    # ill-conditioned by construction - require it within the fit's sigma
    assert abs(r["offset"] - offset) < max(2.0, 3.0 * r["sigma_offset"])
    assert r["n"] >= 0.8 * evs.size


def test_elastic_ladder_rejects_outliers():
    gain, offset = 10.5, 4.0
    evs = np.linspace(700.0, 760.0, 25)
    ch = (evs - offset) / gain + RNG.normal(0.0, 0.05, evs.size)
    ch[:5] += 0.8                                # mis-picked: fluorescence
    r = ce.elastic_ladder(evs, ch, 10.0, 0.0)
    assert abs(r["gain"] - gain) < 0.1
    assert abs(r["offset"] - offset) < max(1.0, 3.0 * r["sigma_offset"])


def test_elastic_ladder_fine_stack_is_offset_only():
    # isolate the offset: true gain == prior gain, stored offset 120 eV low
    gain, offset = 10.0, 4.0
    evs = np.linspace(700.0, 708.0, 20)          # 8 eV span, moves < 1 ch
    ch = (evs - offset) / gain + RNG.normal(0.0, 0.05, evs.size)
    r = ce.elastic_ladder(evs, ch, gain, offset - 120.0)
    assert r is not None and r["offset_only"]
    assert abs(r["offset"] - offset) < 0.5       # recovers the stored offset
    assert r["gain"] == gain                     # gain untouched (prior)
    assert r["sigma_offset"] > 0.1


def test_elastic_ladder_degenerate():
    assert ce.elastic_ladder([], [], 10.0, 0.0) is None
    assert ce.elastic_ladder([700.0], [70.0], 10.0, 0.0) is None
    r = ce.elastic_ladder([700.0, np.nan, 710.0], [70.0, 3.0, 71.0], 10.0, 0.0)
    assert r is not None and r["n"] == 2


def test_fixed_lines_persistence():
    n_ev, n_ch = 12, 400
    S = np.full((n_ev, n_ch), 100.0)
    # a fixed line at ch 120 and a moving peak at 200 + 3k
    S[:, 118:123] += 4000.0
    for k in range(n_ev):
        c = 200 + 3 * k
        S[k, c - 1:c + 2] += 2000.0
    fl = ce.fixed_lines(S)
    chans = [p["channel"] for p in fl]
    assert any(117 <= c <= 123 for c in chans)
    assert not any(c >= 230 for c in chans)      # the moving peak is not fixed


def test_consensus_converges_from_bad_prior():
    """G0 bad-prior case: stored calibrations 10-30 eV off, O Ka is the
    strongest anchor - every detector must converge to the true lines."""
    truth = {}
    dets = {}
    for d in ("sdd1", "sdd2", "sdd3", "sdd4"):
        g_true = 10.0 + RNG.normal(0.0, 0.1)
        o_true = RNG.normal(0.0, 3.0)
        truth[d] = (g_true, o_true)
        dets[d] = _synthetic_peaks(g_true, o_true)
    priors = {d: (truth[d][0] + RNG.uniform(0.2, 1.2),
                  truth[d][1] + RNG.uniform(30.0, 80.0)) for d in dets}
    # the prior gain stays within the +-15 % plausibility band (real stored
    # gains are a few percent off; the sanity band deliberately refuses to
    # "correct" more than that - see test_consensus_sanity_band_*); the
    # offset error (tens of eV, like the G0 case) is what the search must fix
    res = ce.consensus(dets, priors, lines=LINES)
    for d in dets:
        g, o = res[d]["gain"], res[d]["offset"]
        assert abs(g - truth[d][0]) / truth[d][0] < 0.02, (d, g)
        assert abs(o - truth[d][1]) < 5.0, (d, o)
        assert res[d]["trusted"], (d, res[d])


def test_consensus_grid_edge_is_not_trusted():
    """G0 runaway guard: peaks that match no tabulated line and no other
    detector must not yield a trusted estimate - even if the search moved."""
    junk = [(10.0 + 5.0 * i, 100.0) for i in range(8)]
    dets = {"sdd1": junk, "sdd2": junk, "sdd3": junk}
    priors = {d: (10.0, 0.0) for d in dets}
    res = ce.consensus(dets, priors, lines=LINES)
    for d in dets:
        assert not res[d]["trusted"], (d, res[d])


def test_consensus_degenerate_inputs():
    res = ce.consensus({}, {"sdd1": (10.0, 0.0)}, lines=LINES)
    assert res == {}
    res = ce.consensus({"sdd1": []}, {"sdd1": (10.0, 0.0)}, lines=LINES)
    assert res["sdd1"]["gain"] == 10.0 and not res["sdd1"]["trusted"]
    # single detector with good peaks: absolute term alone must converge
    # (prior offset within the +-80 eV search window of the truth)
    dets = {"sdd1": _synthetic_peaks(12.0, -30.0)}
    res = ce.consensus(dets, {"sdd1": (10.0, 20.0)}, lines=LINES)
    assert abs(res["sdd1"]["gain"] - 12.0) < 0.5
    assert abs(res["sdd1"]["offset"] - -30.0) < 10.0


def test_estimate_prior_only_is_untrusted():
    ev = ce.estimate("sdd1", prior_gain=10.0, prior_offset=5.0)
    assert ev.gain == 10.0 and ev.offset == 5.0
    assert not ev.trusted
    assert ev.methods == ["prior"]
    assert ev.sigma_gain > 0.4 and ev.sigma_offset >= 40.0
    assert ev.sigma500 > 0 and ev.sigma1000 > ev.sigma500


def test_estimate_combines_trusted_consensus():
    cons = {"gain": 11.0, "offset": 2.0, "sigma_gain": 0.05,
            "sigma_offset": 2.0, "n_anchors": 4, "margin_far": 0.3,
            "quality": 0.8, "trusted": True}
    ev = ce.estimate("sdd1", cons=cons, prior_gain=10.0, prior_offset=5.0)
    assert ev.trusted
    assert abs(ev.gain - 11.0) < 0.2            # tight consensus dominates
    assert abs(ev.offset - 2.0) < 0.5
    assert ev.sigma_gain < 0.05                 # sharper than either input
    assert "consensus" in ev.methods


def test_estimate_untrusted_consensus_ignored():
    cons = {"gain": 50.0, "offset": -500.0, "sigma_gain": 0.01,
            "sigma_offset": 0.1, "n_anchors": 4, "margin_far": 0.0,
            "quality": 0.0, "trusted": False}
    ev = ce.estimate("sdd1", cons=cons, prior_gain=10.0, prior_offset=5.0)
    assert not ev.trusted
    assert ev.gain == 10.0 and ev.offset == 5.0
    assert ev.methods == ["prior"]
    assert ev.notes


def test_estimate_offset_only_ladder():
    ladder = {"gain": 10.0, "offset": 12.0, "sigma_gain": 0.5,
              "sigma_offset": 3.0, "n": 20, "rms": 0.5, "span_ev": 8.0,
              "offset_only": True}
    ev = ce.estimate("sdd1", ladder=ladder, prior_gain=10.0, prior_offset=5.0)
    assert abs(ev.offset - 12.0) < 1.0
    assert abs(ev.gain - 10.0) < 0.3            # gain stays near the prior
    assert "ladder-offset" in ev.methods
    assert not ev.trusted                       # offset-only alone is weak


# ---------------------------------------------------------------------------
# prototype regressions (Dec 2026, five real scans): thin component sets and
# artifacts must not produce trusted estimates
# ---------------------------------------------------------------------------

def test_consensus_sanity_band_rejects_degenerate_far_match():
    """Prototype sdd3: a thin component set can match tabulated lines EXACTLY
    under a calibration far outside any physical drift. The exact match
    gives a huge margin and passes every other guard - only the plausibility
    band (gain +/-15 % of the stored prior) rejects it."""
    g0, o0 = 10.0, 0.0
    g_far, o_far = 11.8, 70.0                   # +18 % gain, +70 eV offset
    comps = [((e - o_far) / g_far, 100.0)
             for e in (277.0, 524.9, 705.0, 1011.7)]
    res = ce.consensus({"sdd1": comps}, {"sdd1": (g0, o0)}, lines=LINES)
    r = res["sdd1"]
    assert not r["trusted"], r
    assert r["sanity_ok"] is False
    assert r["n_anchors"] >= ce.MIN_ANCHORS_TRUSTED   # anchors are not why
    ev = ce.estimate("sdd1", cons=r, prior_gain=g0, prior_offset=o0)
    assert not ev.trusted
    assert ev.gain == g0 and ev.offset == o0    # the prior stands alone
    assert any("plausibility" in n for n in ev.notes)


def test_consensus_two_anchors_are_not_trusted():
    """Two exact point-matches exist for ANY (gain, offset) pair: with only
    two anchors there is no over-determination, so no trust - even when the
    match is correct and inside the plausibility band."""
    g0, o0 = 10.0, 0.0
    g_true, o_true = 10.2, 3.0
    comps = [((e - o_true) / g_true, 100.0) for e in (277.0, 524.9)]
    res = ce.consensus({"sdd1": comps}, {"sdd1": (g0, o0)}, lines=LINES)
    r = res["sdd1"]
    assert abs(r["gain"] - g_true) < 0.3 and abs(r["offset"] - o_true) < 3.0
    assert r["n_anchors"] == 2
    assert r["sanity_ok"] is True               # the band would NOT catch this
    assert not r["trusted"]


def test_nnls_components_are_tabulated_only():
    """The NNLS filter yields components only at tabulated lines (or the
    elastic): artifacts have no design-matrix column, so they cannot become
    anchors. Strong present lines are components; absent ones are not."""
    from sgmcore import xrf
    from sgmcore.detectors import DetectorProfile
    prof = DetectorProfile(detector="sdd1", gain_ev_per_ch=10.0, offset_ev=0.0)
    ev = 700.0
    n_ch = len(xrf.CHANNELS)
    y = np.full(n_ch, 40.0)
    y += 6e5 * prof.line_shape(524.9)
    y += 3e5 * prof.line_shape(277.0)
    # an artifact blob at 830 eV - no tabulated line anywhere near it
    c = prof.channel_of(830.0)
    y += 1e5 * np.exp(-0.5 * ((xrf.CHANNELS - c) / 2.5) ** 2) \
        / (2.5 * np.sqrt(2.0 * np.pi))
    rng = np.random.default_rng(7)
    y += rng.poisson(np.clip(y * 0.02, 0, None))
    comps = ce.nnls_components(y, ev, prof)
    chans = [ch for ch, _ in comps]
    assert chans, "the two strong lines must produce components"
    assert any(abs(ch - prof.channel_of(524.9)) < 1.0 for ch in chans)
    assert any(abs(ch - prof.channel_of(277.0)) < 1.0 for ch in chans)
    # every component sits at a tabulated line (or the elastic) - by
    # construction no component can exist at an artifact energy
    tab_ch = sorted(prof.channel_of(e) for e in ce._tab_energies(None))
    tab_ch.append(prof.channel_of(ev))          # elastic1
    for ch in chans:
        assert min(abs(ch - t) for t in tab_ch) < 1.0, ch
    # a strong-but-absent line is not a component
    assert not any(abs(ch - prof.channel_of(1740.0)) < 2.0 for ch in chans)


def test_nnls_components_empty_spectrum():
    from sgmcore.detectors import DetectorProfile
    prof = DetectorProfile(detector="sdd1", gain_ev_per_ch=10.0, offset_ev=0.0)
    assert ce.nnls_components(np.zeros(len(prof.line_shape(500.0))),
                              700.0, prof) == []