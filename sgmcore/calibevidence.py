"""Phase G: evidence-pooled detector energy calibration (CALIBRATION_PLAN.md).

A detector's gain/offset is stable over days to weeks, so every scan of a
project is evidence about the *same* two numbers. This module turns
per-scan observations into *evidence*: calibrated estimates with
uncertainties, meant to be pooled across a project (epochs) by the web
layer. It is pure logic - numpy in, dataclasses out; nothing here touches
scan data, stored profiles or the database.

Evidence sources (see the G0 findings, CALIBRATION_PLAN.md section 13):

* :func:`consensus` - the primary anchor. All detectors view the same
  sample, so element lines must coincide across detectors *and* match the
  tabulated energies. A grid search over (gain, offset) per detector that
  maximises area-weighted cross-detector coincidence plus absolute line
  match is assignment-free: a stored calibration tens of eV off cannot lock
  onto the wrong line the way nearest-line assignment does (G0: on scan
  416238 the four detectors' O Ka converged to 524.4-525.2 eV from a 17 eV
  stored spread).
* :func:`elastic_ladder` - a soft constraint, not a gate. The elastic peak
  sits at the excitation energy exactly, so per-energy peak channels
  regress onto gain and offset without any line table. G0 showed it is
  degenerate with intense fluorescence near an absorption edge and that
  fine stacks move the elastic by less than a channel, so it constrains
  wide-span stacks only and reports honestly when it cannot.
* :func:`fixed_lines` - fluorescence channels persist across a stack while
  scatter moves; upstream code uses them to mask the elastic search.

:func:`estimate` combines whatever evidence exists with the stored-profile
prior by inverse-variance weighting and reports posterior sigmas, a quality
score and a trust flag. Degeneracy guards (G0): a best hypothesis at the
grid edge, too few anchors, or a flat score landscape invalidate the
estimate instead of being trusted - the G0 spike chased bright fluorescence
to the grid edge, and that failure mode is a regression test here. The
real-data prototype (Dec 2026, 5 scans) added two more: trust needs three
anchors (two exact point-matches exist for *any* calibration) and a
physical plausibility band around the stored prior (thin component sets
admit exact matches at wildly wrong calibrations that pass every other
guard). :func:`nnls_components` is the artifact-free component source the
prototype showed the consensus needs.

The current primary determination is the explicit two-stage pipeline
(:func:`two_stage`): stage 1 (:func:`align`) registers the detectors on
coincidence alone over the raw ID-free peak list - no line table, no
assignment - and stage 2 (:func:`absolute_scale`) pins the global energy
scale on the aligned frame. It is fed the *observed* peak positions (not
:func:`nnls_components`' predicted-channel components, which encode the
stored calibration and so cannot see a detector stored tens of eV off),
which is what lets stage 1 pull a bad detector back into coincidence.
:func:`consensus` above remains the legacy joint search.

Nothing is applied to scan data or stored profiles; the caller decides.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: cross-detector coincidence tolerance (eV): two detectors see the same
#: line within this and it counts as a shared anchor
COINC_TOL_EV = 8.0
#: absolute-match tolerance (eV): a peak within this of a tabulated line
#: energy counts as that line
ABS_TOL_EV = 5.0

#: search grid around the stored (prior) calibration
GAIN_LO_FRAC = 0.75
GAIN_HI_FRAC = 1.25
OFFSET_SPAN_EV = 80.0
GAIN_STEP_FRAC = 0.01
OFFSET_STEP_EV = 1.0
#: coordinate-ascent iterations per resolution level
MAX_ITER = 8
#: multi-resolution refinement rounds after the coarse pass (4x finer steps
#: each): a 1 % gain grid cannot resolve the high-energy lines (Si Ka needs
#: ~0.3 %), so the coarse argmax alone lands in the wrong basin (G0)
REFINE_LEVELS = 3
#: coincidence counts for less than absolute line matching: identical
#: detectors make coincidence degenerate, tabulated energies must dominate
COINC_WEIGHT = 0.5

#: stored-profile prior used when no evidence exists: a detector's
#: calibration drifts, but rarely by more than a few percent gain /
#: tens of eV offset between characterisations
PRIOR_SIGMA_GAIN_FRAC = 0.05
PRIOR_SIGMA_OFFSET_EV = 40.0

#: the weighted refinement fit of the matched anchors needs this many; below
#: it the grid argmax stands, with grid-resolution sigmas
MIN_ANCHORS_FIT = 2
#: ... and trust needs this many: three anchors give one degree of
#: over-determination - two exact point-matches exist for ANY (gain, offset)
#: pair, so a two-anchor solution is evidence-free (prototype: a thin
#: component set trusted a +32 % gain jump on 415689/sdd3)
MIN_ANCHORS_TRUSTED = 3
#: physical plausibility band around the stored prior: a detector's gain does
#: not jump tens of percent, so a converged hypothesis outside this gain
#: band is a degenerate line-match, never trusted (prototype: 415689/sdd3 -
#: an exact match with a huge margin at +32 % gain, which only the band
#: rejects). The offset band is wide on purpose: stored offsets are known to
#: be tens of eV off (G0/416238), the search window is +-80 eV by design,
#: and line aliases are handled by the absolute-anchor requirement, not here.
SANITY_GAIN_FRAC = 0.15
SANITY_OFFSET_EV = 100.0
#: ... and at least one anchor must be an *absolute* (tabulated-line) match:
#: coincidence-only anchors let detectors that share a wrong calibration
#: confirm each other (G0 regression)
MIN_ABS_ANCHORS = 1
MIN_QUALITY_TRUSTED = 0.25
#: the score must improve on its flat-landscape value by this much to count
#: as a sharp (unambiguous) hypothesis
MARGIN_FAR_FLOOR = 0.05

#: below this elastic motion in channels the ladder cannot constrain a
#: slope and reports an offset-only estimate (gain stays at the prior).
#: G0: fine stacks move the elastic < 1.5 channels - the slope is not
#: recoverable from one scan at all.
LADDER_MIN_MOVE_CH = 3.0

# ---- two-stage determination (2026-12-21 re-evaluation) ----
# Stage 1 (registration) and stage 2 (absolute scale); see :func:`two_stage`.

#: stage-2 global-affine search window on top of the aligned frame: the
#: alignment fixes the *relative* calibrations, so only the small global
#: correction that moves the shared features onto the tabulated lines is
#: searched here (the wide +-25 % / +-80 eV window lives in stage 1).
GLOBAL_GAIN_SPAN_FRAC = 0.10
GLOBAL_OFFSET_SPAN_EV = 40.0
GLOBAL_GAIN_STEP_FRAC = 0.005
GLOBAL_OFFSET_STEP_EV = 1.0
#: below this span of matched lines the global gain has no lever arm and is
#: prior-locked (the global search becomes offset-only)
MIN_GLOBAL_SPAN_EV = 150.0
#: stage-1 registration window around the stored gain: +-15 %, exactly the
#: trust plausibility band (SANITY_GAIN_FRAC). A stored gain is accurate to
#: a few percent between characterisations, and a hypothesis further off
#: could never be trusted - searching there only exposes the compressed
#: many-to-one basins (all four line sets squeezed onto each other score
#: well on coincidence alone: more small partial matches than the true
#: 1:1 alignment, as the artifact regression showed at -17 %).
ALIGN_GAIN_SPAN_FRAC = 0.15
#: stage-1 outlier rejection rounds. A real feature appears in at least two
#: detectors (they all view the same sample), so after a registration round
#: peaks that find no partner within :data:`COINC_TOL_EV` are detector-
#: specific artifacts: drop them and re-register. A detector keeps its
#: peaks when fewer than half of them coincide - that means the *frame* is
#: wrong, not the peaks, and rejecting would compound the error.
ALIGN_REJECT_ROUNDS = 2


@dataclass
class Evidence:
    """One detector's calibrated estimate with its uncertainties.

    ``gain``/``offset`` are eV/channel and eV; ``sigma_gain``/``sigma_offset``
    the posterior 1-sigma uncertainties; ``sigma500``/``sigma1000`` the
    energy uncertainty (eV) at 500/1000 eV (via :meth:`sigma_ev`).
    ``methods`` lists the contributing sources ("prior", "consensus",
    "ladder", "ladder-offset"); ``margin`` the sharpness of the best
    hypothesis over its neighbourhood; ``quality`` in [0, 1]; ``trusted``
    means the estimate is evidence-backed (a prior-only estimate is not).
    """

    det: str
    gain: float
    offset: float
    sigma_gain: float
    sigma_offset: float
    sigma500: float = 0.0
    sigma1000: float = 0.0
    n_anchors: int = 0
    methods: list = field(default_factory=list)
    margin: float = 0.0
    quality: float = 0.0
    trusted: bool = False
    notes: list = field(default_factory=list)

    def __post_init__(self):
        self.sigma500 = self.sigma_ev(500.0)
        self.sigma1000 = self.sigma_ev(1000.0)

    def sigma_ev(self, ev: float) -> float:
        """Energy uncertainty (eV) at ``ev``: the channel of that energy
        carries the gain uncertainty, the offset carries directly."""
        if not self.gain:
            return self.sigma_offset
        ch = (ev - self.offset) / self.gain
        return math.hypot(ch * self.sigma_gain, self.sigma_offset)


def elastic_ladder(energies, channels, prior_gain, prior_offset, *,
                   min_move_ch: float = LADDER_MIN_MOVE_CH,
                   sig_reject: float = 3.0):
    """Robust linear fit of elastic-peak channels: ``E = gain*ch + offset``.

    ``energies``/``channels`` are the measured elastic-peak channel per
    excitation energy (the elastic sits at E exactly - no line table, no
    assignment). A Theil-Sen seed plus an IRLS/MAD loop rejects outliers
    (a fluorescence line picked as "the elastic" on a few energies cannot
    move the fit).

    Returns ``{gain, offset, sigma_gain, sigma_offset, n, rms, span_ev,
    offset_only}`` or ``None`` when fewer than two usable points exist
    (never raises). When the elastic moves less than ``min_move_ch``
    channels across the stack the slope is not recoverable (G0: fine
    stacks move < 1.5 ch): the estimate is *offset-only* - the gain stays
    at the prior, its uncertainty leaks into ``sigma_offset``, and
    ``offset_only`` is True.
    """
    ev = np.asarray(list(energies), dtype=float).ravel()
    ch = np.asarray(list(channels), dtype=float).ravel()
    n = min(ev.size, ch.size)
    ev, ch = ev[:n], ch[:n]
    ok = np.isfinite(ev) & np.isfinite(ch)
    ev, ch = ev[ok], ch[ok]
    prior_gain, prior_offset = float(prior_gain), float(prior_offset)
    if ev.size < 2:
        return None
    span = float(ev.max() - ev.min())
    if span / max(abs(prior_gain), 1e-9) < min_move_ch:
        resid = ev - (prior_gain * ch + prior_offset)
        med = float(np.median(resid))
        mad = 1.4826 * float(np.median(np.abs(resid - med)))
        keep = np.abs(resid - med) <= max(sig_reject * mad, 0.5)
        if not keep.any():
            keep = np.ones(resid.shape, dtype=bool)
        off = prior_offset + float(np.mean(resid[keep]))
        scatter = float(np.std(resid[keep]))
        # the gain is unconstrained: its prior uncertainty leaks into the
        # offset through the mean channel
        sig_off = math.hypot(scatter / math.sqrt(int(keep.sum())),
                             PRIOR_SIGMA_GAIN_FRAC * prior_gain
                             * float(np.mean(ch[keep])))
        return {"gain": prior_gain, "offset": off,
                "sigma_gain": PRIOR_SIGMA_GAIN_FRAC * abs(prior_gain),
                "sigma_offset": max(sig_off, 1.0),
                "n": int(keep.sum()), "rms": scatter, "span_ev": span,
                "offset_only": True}
    # Theil-Sen seed: median pairwise slope is robust to ~30 % outliers,
    # unlike a least-squares start (G0 regression: one fluorescence line
    # picked as "the elastic" on 5 of 25 energies otherwise drags the fit).
    # Reject once up front - a full-data least-squares iteration would
    # just re-contaminate the seed.
    ii, jj = np.triu_indices(ev.size, 1)
    dch = ch[jj] - ch[ii]
    with np.errstate(divide="ignore", invalid="ignore"):
        sl = (ev[jj] - ev[ii]) / dch
    good = np.isfinite(sl) & (np.abs(dch) > 1e-9)
    if good.sum():
        g = float(np.median(sl[good]))
        o = float(np.median(ev - g * ch))
    else:
        g, o = prior_gain, prior_offset
    r0 = ev - (g * ch + o)
    m0 = float(np.median(r0))
    mad0 = 1.4826 * float(np.median(np.abs(r0 - m0)))
    keep = np.abs(r0 - m0) <= max(sig_reject * mad0, 0.5)
    if keep.sum() < 3:
        keep = np.ones(ev.size, dtype=bool)
    for _ in range(10):
        nk = int(keep.sum())
        if nk < 3:
            break
        A = np.column_stack([ch[keep], np.ones(nk)])
        sol = np.linalg.lstsq(A, ev[keep], rcond=None)[0]
        g, o = float(sol[0]), float(sol[1])
        r = ev - (g * ch + o)
        med = float(np.median(r[keep]))
        mad = 1.4826 * float(np.median(np.abs(r[keep] - med)))
        new = np.abs(r - med) <= max(sig_reject * mad, 0.5)
        if new.sum() < 3 or bool((new == keep).all()):
            keep = new if new.sum() >= 3 else keep
            break
        keep = new
    nk = int(keep.sum())
    r = ev[keep] - (g * ch[keep] + o)
    rms = float(np.sqrt(np.mean(r ** 2))) if nk else float("nan")
    A = np.column_stack([ch[keep], np.ones(nk)])
    sigma2 = float(np.sum(r ** 2)) / max(nk - 2, 1)
    try:
        cov = sigma2 * np.linalg.inv(A.T @ A)
        sig_g = math.sqrt(max(float(cov[0, 0]), 0.0))
        sig_o = math.sqrt(max(float(cov[1, 1]), 0.0))
    except np.linalg.LinAlgError:
        sig_g = sig_o = float("nan")
    return {"gain": g, "offset": o, "sigma_gain": max(sig_g, 1e-3),
            "sigma_offset": max(sig_o, 1e-3), "n": nk, "rms": rms,
            "span_ev": span, "offset_only": False}


def fixed_lines(spectra, *, min_frac: float = 0.6, tol_ch: float = 2.0,
                sig_min: float = 5.0):
    """Channels that carry a significant peak in (nearly) every spectrum.

    ``spectra`` is a (n_energies, n_channels) array of per-energy spectra
    (e.g. a stack's pixel-summed spectra). Fluorescence lines sit at the
    same channel at every excitation energy while scatter moves, so a
    channel whose peak persists across ``min_frac`` of the energies (within
    ``tol_ch``) is a fixed line; upstream code masks those when searching
    for the elastic. Returns ``[{"channel", "frac"}, ...]`` (adjacent
    channels of one line may each be listed). Fewer than four energies:
    empty list.
    """
    S = np.asarray(spectra, dtype=float)
    if S.ndim != 2 or S.shape[0] < 4 or S.shape[1] < 8:
        return []
    n_ev, n_ch = S.shape
    # box-filter continuum (width <= 25) via cumulative sums
    w = min(25, n_ch)
    cs = np.concatenate([np.zeros((n_ev, 1)), np.cumsum(S, axis=1)], axis=1)
    lo = np.clip(np.arange(n_ch) - w // 2, 0, n_ch)
    hi = np.clip(np.arange(n_ch) + w // 2 + 1, 0, n_ch)
    bg = (cs[:, hi] - cs[:, lo]) / np.maximum(hi - lo, 1)[None, :]
    excess = S - bg
    # significant local maxima
    mid = S[:, 1:-1]
    is_max = (mid >= S[:, :-2]) & (mid > S[:, 2:])
    sig_ok = excess[:, 1:-1] >= sig_min * np.sqrt(np.maximum(bg[:, 1:-1], 1.0))
    peak = np.zeros_like(S, dtype=bool)
    peak[:, 1:-1] = is_max & sig_ok
    if not peak.any():
        return []
    counts = peak.sum(axis=0).astype(float)
    # a channel counts as "fixed" when a peak sits within tol_ch of it in
    # min_frac of the energies: window *sum* of the counts (no averaging -
    # one single-channel line must not be diluted below the threshold)
    tw = int(2 * tol_ch) + 1
    pad = tw // 2
    sm = np.convolve(np.pad(counts, pad, mode="constant"),
                     np.ones(tw), mode="valid")
    thresh = min_frac * n_ev
    return [{"channel": float(c), "frac": float(sm[c] / n_ev)}
            for c in np.nonzero(sm >= thresh)[0]]


def _tab_energies(lines) -> np.ndarray:
    if lines is None:
        from sgmcore.xrf import LINES  # local import keeps the module lean
        lines = LINES
    return np.asarray(sorted(float(e) for e in lines.values()))


def consensus(det_peaks, priors, *, lines=None,
              coinc_tol: float = COINC_TOL_EV, abs_tol: float = ABS_TOL_EV,
              gain_lo_frac: float = GAIN_LO_FRAC,
              gain_hi_frac: float = GAIN_HI_FRAC,
              offset_span: float = OFFSET_SPAN_EV,
              gain_step_frac: float = GAIN_STEP_FRAC,
              offset_step: float = OFFSET_STEP_EV,
              max_iter: int = MAX_ITER):
    """Assignment-free cross-detector calibration search (the G1 anchor).

    ``det_peaks`` maps detector -> peak components ``[(channel, area), ...]``
    (from the NNLS fit or a peak report - *not* assigned to lines);
    ``priors`` maps detector -> ``(stored_gain, stored_offset)``.

    Every detector's (gain, offset) is searched to maximise the area-weighted score

        mean_peak( max(0, 1 - d_tab/abs_tol)                # on a tabulated line
                 + COINC_WEIGHT * max(0, 1 - d_coinc/coinc_tol) )  # shared with another det

    by multi-resolution coordinate ascent: a coarse pass over the full
    prior window (gain +-25 %, offset +-80 eV), then refinement rounds
    centred on the current best with 4x-finer steps. The absolute term is
    weighted above coincidence on purpose: identical detectors make the
    coincidence term degenerate (any shared wrong calibration scores
    perfectly), so only the tabulated energies pin the solution (G0
    regression: coincidence-weighted drift reached a -6 % gain "solution"
    that four detectors happily confirmed for each other).

    Each detector's result carries ``gain, offset, sigma_gain, sigma_offset,
    n_anchors, n_abs, rms, margin_prior, margin_far, at_edge, quality,
    trusted``. The refined estimate comes from an unweighted fit of the
    matched anchors (tabulated energy for absolute matches, the mean of the
    other detectors' energies for coincidence-only ones); below
    :data:`MIN_ANCHORS_TRUSTED` anchors the grid argmax stands with grid-
    resolution sigmas. ``trusted`` is False when the best hypothesis sits
    at a grid edge, no peak lands on a tabulated line, anchors are too few,
    or the landscape is flat (``margin_far``) - G0's failure modes must
    never be trusted.
    """
    tab = _tab_energies(lines)
    dets = sorted(det_peaks)
    ch = {d: np.asarray([float(p[0]) for p in det_peaks[d]], dtype=float)
          for d in dets}
    w = {d: np.sqrt(np.maximum(np.asarray(
        [float(p[1]) for p in det_peaks[d]], dtype=float), 0.0))
        for d in dets}
    cur = {d: (float(priors[d][0]), float(priors[d][1])) for d in dets}
    order = sorted(dets, key=lambda d: -ch[d].size)

    def score_matrix(d, gs, os_, oth):
        """(n_gain, n_offset) area-weighted absolute + coincidence score."""
        c, wt = ch[d], w[d]
        tot = float(wt.sum())
        if c.size == 0 or tot <= 0:
            return np.zeros((gs.size, os_.size))
        out = np.zeros((gs.size, os_.size))
        for i, g in enumerate(gs):
            E = g * c[None, :] + os_[:, None]              # (no, npk)
            if oth.size:
                dd = np.abs(E[:, :, None] - oth[None, None, :]).min(axis=-1)
                coinc = np.clip(1.0 - dd / coinc_tol, 0.0, None)
            else:
                coinc = np.zeros_like(E)
            dt = np.abs(E[:, :, None] - tab[None, None, :]).min(axis=-1)
            absm = np.clip(1.0 - dt / abs_tol, 0.0, None)
            out[i] = (wt[None, :] * (absm + COINC_WEIGHT * coinc)).sum(axis=1) / tot
        return out

    def others_energies(d):
        parts = []
        for d2 in dets:
            if d2 == d or ch[d2].size == 0:
                continue
            g2, o2 = cur[d2]
            parts.append(g2 * ch[d2] + o2)
        return np.concatenate(parts) if parts else np.zeros(0)

    def ascent(g_frac, o_span, g_step, o_step, fixed_center):
        """Coordinate ascent on grids of the given resolution; ``fixed_center``
        grids around the stored priors (coarse pass), else around ``cur``."""
        for _ in range(max_iter):
            changed = False
            for d in order:
                if ch[d].size == 0:
                    continue
                gc, oc = ((float(priors[d][0]), float(priors[d][1]))
                          if fixed_center else cur[d])
                gs = np.arange(gc * (1 - g_frac), gc * (1 + g_frac) + 1e-12,
                               gc * g_step)
                os_ = np.arange(oc - o_span, oc + o_span + 1e-12, o_step)
                sm = score_matrix(d, gs, os_, others_energies(d))
                i, j = np.unravel_index(int(np.argmax(sm)), sm.shape)
                g_new, o_new = float(gs[i]), float(os_[j])
                if (abs(g_new - cur[d][0]) > 1e-9
                        or abs(o_new - cur[d][1]) > 1e-9):
                    cur[d] = (g_new, o_new)
                    changed = True
            if not changed:
                break

    # coarse pass over the full prior window, then 4x-finer refinement
    # rounds around the current best (a 1 % gain grid cannot resolve the
    # high-energy lines: Si Ka needs ~0.3 % - G0 regression)
    ascent(gain_lo_frac, offset_span, gain_step_frac, offset_step, True)
    g_sf, o_sf = gain_step_frac, offset_step
    for _ in range(REFINE_LEVELS):
        g_sf /= 4.0
        o_sf /= 4.0
        ascent(4.0 * g_sf, 4.0 * o_sf, g_sf, o_sf, False)

    out = {}
    for d in dets:
        g0, o0 = float(priors[d][0]), float(priors[d][1])
        g, o = cur[d]
        res = {"gain": g, "offset": o, "sigma_gain": float("nan"),
               "sigma_offset": float("nan"), "n_anchors": 0, "n_abs": 0,
               "rms": float("nan"), "margin_prior": 0.0, "margin_far": 0.0,
               "at_edge": True, "quality": 0.0, "trusted": False,
               "sanity_ok": True}
        if ch[d].size == 0 or w[d].sum() <= 0:
            res.update({"gain": g0, "offset": o0, "at_edge": False,
                        "notes": "no peaks"})
            res["sigma_gain"] = PRIOR_SIGMA_GAIN_FRAC * abs(g0)
            res["sigma_offset"] = PRIOR_SIGMA_OFFSET_EV
            out[d] = res
            continue
        # final evaluation on a fine grid around the converged best
        gs = np.arange(g * (1 - 4 * g_sf), g * (1 + 4 * g_sf) + 1e-12,
                       g * g_sf)
        os_ = np.arange(o - 4 * o_sf, o + 4 * o_sf + 1e-12, o_sf)
        oth = others_energies(d)
        sm = score_matrix(d, gs, os_, oth)
        i, j = np.unravel_index(int(np.argmax(sm)), sm.shape)
        at_edge = i in (0, gs.size - 1) or j in (0, os_.size - 1)
        # ambiguity guard: is there an equally good hypothesis a little
        # away (a neighbouring line alias, a fluorescence doublet)? scored
        # on a coarse-step grid +-4 % gain / +-8 eV offset, excluding the
        # immediate neighbourhood - a flat or rival landscape means the
        # best is not sharp and must not be trusted (G0 regression: the
        # spike chased bright fluorescence to equally-scoring hypotheses)
        gm = np.arange(g * 0.96, g * 1.04 + 1e-12, g * gain_step_frac)
        om = np.arange(o - 8.0, o + 8.0 + 1e-9, max(offset_step, 0.5))
        if gm.size and om.size:
            sm_m = score_matrix(d, gm, om, oth)
            near = ((np.abs(gm[:, None] - g) <= 0.02 * abs(g))
                    & (np.abs(om[None, :] - o) <= 4.0))
            far = sm_m[~near]
            margin_far = float(sm[i, j] - far.max()) if far.size else 0.0
        else:
            margin_far = 0.0
        # score at the stored prior (same landscape)
        s_prior = float(score_matrix(d, np.array([g0]), np.array([o0]),
                                     oth)[0, 0])
        # matched anchors -> refine
        c, wt = ch[d], w[d]
        E = g * c + o
        if oth.size:
            dd = np.abs(E[:, None] - oth[None, :])
            coinc_hit = dd.min(axis=1) <= coinc_tol
        else:
            coinc_hit = np.zeros(c.size, dtype=bool)
        dt = np.abs(E[:, None] - tab[None, :])
        kt = dt.argmin(axis=1)
        abs_hit = dt.min(axis=1) <= abs_tol
        anchors, n_anch = [], 0
        for p in range(c.size):
            if abs_hit[p]:
                anchors.append((c[p], float(tab[kt[p]])))
                n_anch += 1
            elif coinc_hit[p]:
                # mean energy of the other detectors' coincident peaks
                sel = dd[p][dd[p] <= coinc_tol]
                tgt = float(oth[dd[p] <= coinc_tol].mean()) if sel.size else None
                if tgt is not None:
                    anchors.append((c[p], tgt))
                    n_anch += 1
        rms = float("nan")
        if n_anch >= MIN_ANCHORS_FIT:
            A = np.asarray([a for a, _ in anchors])
            T = np.asarray([t for _, t in anchors])
            Aa = np.column_stack([A, np.ones(A.size)])
            sol, *_ = np.linalg.lstsq(Aa, T, rcond=None)
            g_fit, o_fit = float(sol[0]), float(sol[1])
            r = T - (g_fit * A + o_fit)
            rms = float(np.sqrt(np.mean(r ** 2))) if A.size else float("nan")
            # OLS sigmas, floored at the grid resolution (two exact anchors
            # would otherwise claim zero uncertainty)
            s2 = float(np.sum(r ** 2)) / max(A.size - 2, 1)
            try:
                cov = s2 * np.linalg.inv(Aa.T @ Aa)
                sig_g = math.sqrt(max(float(cov[0, 0]), 0.0))
                sig_o = math.sqrt(max(float(cov[1, 1]), 0.0))
            except np.linalg.LinAlgError:
                sig_g = sig_o = float("nan")
            floor_g = abs(g0) * gain_step_frac
            floor_o = offset_step
            g, o = g_fit, o_fit
            res["sigma_gain"] = max(sig_g, floor_g)
            res["sigma_offset"] = max(sig_o, floor_o)
        else:
            res["sigma_gain"] = abs(g0) * gain_step_frac * 2.0
            res["sigma_offset"] = offset_step * 2.0
        q = 0.0
        if not at_edge and n_anch >= MIN_ANCHORS_FIT:
            rms_f = (max(0.0, 1.0 - rms / coinc_tol)
                     if math.isfinite(rms) else 0.0)
            q = (min(1.0, n_anch / 4.0) * rms_f
                 * min(1.0, margin_far / MARGIN_FAR_FLOOR))
        n_abs = int(abs_hit.sum())
        # plausibility band: the converged calibration must sit within
        # physical drift of the stored prior (see SANITY_*) - an exact but
        # far-away match is a degenerate line combination, not evidence
        sanity = (abs(g - g0) <= SANITY_GAIN_FRAC * abs(g0)
                  and abs(o - o0) <= SANITY_OFFSET_EV)
        res.update({"gain": g, "offset": o, "n_anchors": n_anch,
                    "n_abs": n_abs, "rms": rms,
                    "margin_prior": float(sm[i, j] - s_prior),
                    "margin_far": margin_far, "at_edge": at_edge,
                    "quality": q, "sanity_ok": sanity,
                    "trusted": (not at_edge and n_anch >= MIN_ANCHORS_TRUSTED
                                and n_abs >= MIN_ABS_ANCHORS
                                and q >= MIN_QUALITY_TRUSTED
                                and sanity)})
        out[d] = res
    return out


def _comp_weights(areas):
    """Robust per-peak weights for the coincidence/consensus score.

    Area is only a proxy for centroid reliability, so a sub-linear weight
    (sqrt) is natural - but an *unbounded* sqrt lets a handful of high-area
    artifacts (pile-up blobs, escape shoulders) dominate the registration
    and even create a spurious optimum where aligning the artifacts beats
    aligning the real lines: the Dec 2026 stress test put 3x-max-area junk
    peaks in two detectors and the sqrt-weighted coincidence score actually
    preferred a frame that matched the artifacts over the true one, because
    the artifact matches outweighed the (down-weighted relative to their
    number) real-line matches. Equal weights are the robust choice - the
    registration asks *where* features coincide, not how bright they are -
    and they keep a genuine line (seen by every detector) ahead of an
    artifact pair (seen by two) no matter how heavy the artifacts are.
    """
    a = np.maximum(np.asarray(areas, dtype=float), 0.0)
    return np.ones_like(a)


def _comp_arrays(det_peaks):
    """Shared component arrays: detector -> channels and robust weights."""
    dets = sorted(det_peaks)
    ch = {d: np.asarray([float(p[0]) for p in det_peaks[d]], dtype=float)
          for d in dets}
    w = {d: _comp_weights([float(p[1]) for p in det_peaks[d]])
         for d in dets}
    return dets, ch, w


def align(det_peaks, priors, *, coinc_tol: float = COINC_TOL_EV,
          gain_span_frac: float = ALIGN_GAIN_SPAN_FRAC,
          offset_span: float = OFFSET_SPAN_EV,
          gain_step_frac: float = GAIN_STEP_FRAC,
          offset_step: float = OFFSET_STEP_EV,
          max_iter: int = MAX_ITER):
    """Stage 1 of the two-stage determination: register the detectors to
    each other, with no line table and no assignment.

    Every SDD views the same sample, so a feature that is real appears in
    at least two detectors and must land at the same energy in all of them
    under their correct calibrations. This searches each detector's
    (gain, offset) to maximise the mean coincidence kernel against the
    *other* detectors' peak energies - the same machinery as
    :func:`consensus` minus the absolute term - counting support per
    detector. Peaks are weighted equally (:func:`_comp_weights`): the
    registration asks *where* features coincide, not how bright they are,
    and equal weights keep a heavy detector-specific artifact from
    out-voting the real lines the way an unbounded sqrt-area weight did:

        mean_peak( mean_other_det( max(0, 1 - d_min/coinc_tol) ) )

    Detector-specific artifacts have no partner in the others and score
    zero, so they dilute the mean but can never drag the solution - and
    after each registration round, peaks that still find no partner are
    *rejected* outright (:data:`ALIGN_REJECT_ROUNDS`) and the frame is
    re-registered without them, so heavy artifacts cannot create local
    optima either. No line identity is assumed anywhere, so a stored
    calibration tens of eV off cannot lock onto the wrong line the way
    nearest-line assignment does (phase F's failure on 416238/414192).
    Multi-resolution coordinate ascent, exactly as in :func:`consensus`.

    Coincidence alone is invariant under shifting *all four* calibrations
    by the same affine transform - the global energy scale is one free
    parameter and stays at the stored initialization; that is precisely
    what :func:`absolute_scale` pins next.

    Returns ``{det: {gain, offset, n_peaks, n_coinc, at_edge}}``; a
    detector without peaks keeps its prior and ``at_edge`` False.
    """
    dets, ch, w = _comp_arrays(det_peaks)
    cur = {d: (float(priors[d][0]), float(priors[d][1])) for d in dets}
    order = sorted(dets, key=lambda d: -ch[d].size)
    keep = {d: np.ones(ch[d].size, dtype=bool) for d in dets}

    def coinc_matrix(d, c, wt, gs, os_, oths):
        """Mean coincidence kernel, counted *per other detector*.

        A peak's score is the mean over the other detectors of the best
        coincidence kernel each offers. That matters: detector-specific
        artifacts can coincide with each other by chance (two random junk
        peaks landing within the tolerance of both), and a pairwise kernel
        would reward such an accident exactly like a real line. Real lines
        are supported by every detector - they all view the same sample -
        so per-detector counting gives an artifact pair only 1/n_others of
        the credit of a genuine line.
        """
        tot = float(wt.sum())
        if c.size == 0 or tot <= 0 or not oths:
            return np.zeros((gs.size, os_.size))
        out = np.zeros((gs.size, os_.size))
        noth = len(oths)
        for i, g in enumerate(gs):
            E = g * c[None, :] + os_[:, None]
            acc = np.zeros_like(E)
            for oth in oths:
                dd = np.abs(E[:, :, None] - oth[None, None, :]).min(axis=-1)
                acc += np.clip(1.0 - dd / coinc_tol, 0.0, None)
            out[i] = (wt[None, :] * acc / noth).sum(axis=1) / tot
        return out

    def others_energies(d, chv):
        parts = [cur[d2][0] * chv[d2] + cur[d2][1]
                 for d2 in dets if d2 != d and chv[d2].size]
        return np.concatenate(parts) if parts else np.zeros(0)

    def ascent(chv, wv, g_frac, o_span, g_step, o_step, fixed_center):
        for _ in range(max_iter):
            changed = False
            for d in order:
                if chv[d].size == 0:
                    continue
                gc, oc = ((float(priors[d][0]), float(priors[d][1]))
                          if fixed_center else cur[d])
                gs = np.arange(gc * (1 - g_frac), gc * (1 + g_frac) + 1e-12,
                               gc * g_step)
                os_ = np.arange(oc - o_span, oc + o_span + 1e-12, o_step)
                oths = [cur[d2][0] * chv[d2] + cur[d2][1]
                        for d2 in dets if d2 != d and chv[d2].size]
                sm = coinc_matrix(d, chv[d], wv[d], gs, os_, oths)
                i, j = np.unravel_index(int(np.argmax(sm)), sm.shape)
                g_new, o_new = float(gs[i]), float(os_[j])
                if (abs(g_new - cur[d][0]) > 1e-9
                        or abs(o_new - cur[d][1]) > 1e-9):
                    cur[d] = (g_new, o_new)
                    changed = True
            if not changed:
                break

    def registration(chv, wv):
        # coarse pass over the full prior window, then 4x-finer refinement
        # rounds around the current best (as in consensus)
        ascent(chv, wv, gain_span_frac, offset_span, gain_step_frac,
               offset_step, True)
        g_sf, o_sf = gain_step_frac, offset_step
        for _ in range(REFINE_LEVELS):
            g_sf /= 4.0
            o_sf /= 4.0
            ascent(chv, wv, 4.0 * g_sf, 4.0 * o_sf, g_sf, o_sf, False)
        # The coincidence score is *exactly* invariant under a common energy
        # shift - moving every detector's offset by the same amount keeps
        # all features aligned - a degenerate direction along which the
        # ascent can drift (artifacts make the drift asymmetric). Re-centre
        # the frame so the peak-count-weighted mean offset (peaks weighted
        # equally) sits at the prior mean: the global energy scale is one
        # free parameter by design, and
        # keeping it at the stored initialisation is what lets
        # :func:`absolute_scale` search it in a small window on top.
        live = [d for d in dets if chv[d].size]
        if live:
            tot = float(sum(wv[d].sum() for d in live))
            drift = float(sum(wv[d].sum() * (cur[d][1] - priors[d][1])
                              for d in live)) / tot
            for d in live:
                g, o = cur[d]
                cur[d] = (g, o - drift)

    chv = dict(ch)
    wv = dict(w)
    for rnd in range(ALIGN_REJECT_ROUNDS + 1):
        registration(chv, wv)
        if rnd == ALIGN_REJECT_ROUNDS:
            break
        # outlier rejection: a real feature appears in at least two
        # detectors (they all view the same sample), so peaks that find no
        # partner within coinc_tol under the converged frame are detector-
        # specific artifacts - drop them and re-register. A detector keeps
        # its peaks when fewer than a third of them coincide: that means
        # the *frame* is wrong, not the peaks, and rejecting would compound
        # the error.
        changed = False
        chv_k = {d: ch[d][keep[d]] for d in dets}
        for d in dets:
            idx = np.nonzero(keep[d])[0]
            if idx.size == 0:
                continue
            oth = others_energies(d, chv_k)
            if oth.size == 0:
                continue
            E = cur[d][0] * chv_k[d] + cur[d][1]
            k = (np.abs(E[:, None] - oth[None, :]).min(axis=1)
                 <= coinc_tol)
            if k.mean() < 1.0 / 3.0:
                continue
            newkeep = keep[d].copy()
            newkeep[idx[~k]] = False
            if not np.array_equal(newkeep, keep[d]):
                keep[d] = newkeep
                changed = True
        if not changed:
            break
        chv = {d: ch[d][keep[d]] for d in dets}
        wv = {d: w[d][keep[d]] for d in dets}

    out = {}
    for d in dets:
        g0, o0 = float(priors[d][0]), float(priors[d][1])
        g, o = cur[d]
        res = {"gain": g, "offset": o, "n_peaks": int(keep[d].sum()),
               "n_coinc": 0, "at_edge": True}
        if keep[d].sum() == 0:
            res.update({"gain": g0, "offset": o0, "at_edge": False,
                        "notes": "no peaks"})
            out[d] = res
            continue
        # at_edge: the converged hypothesis sits at the boundary of the
        # physical prior window - inside it the score is unbounded and the
        # solution is chasing artifacts, so never trusted. Testing the
        # refinement grids' edges instead would fire falsely: an edge there
        # only means "one window further", not unbounded.
        res["at_edge"] = (
            abs(g - g0) >= gain_span_frac * abs(g0)
            - 1.5 * abs(g0) * gain_step_frac
            or abs(o - o0) >= offset_span - 1.5 * offset_step)
        oth = others_energies(d, chv)
        if oth.size:
            E = g * chv[d] + o
            res["n_coinc"] = int((np.abs(E[:, None] - oth[None, :])
                                  .min(axis=1) <= coinc_tol).sum())
        out[d] = res
    return out


def absolute_scale(aligned, det_peaks, priors, *, lines=None,
                   abs_tol: float = ABS_TOL_EV,
                   coinc_tol: float = COINC_TOL_EV,
                   gain_span_frac: float = GLOBAL_GAIN_SPAN_FRAC,
                   offset_span: float = GLOBAL_OFFSET_SPAN_EV,
                   min_span_ev: float = MIN_GLOBAL_SPAN_EV):
    """Stage 2 of the two-stage determination: assign the overall energy
    scale on the frame stage 1 aligned.

    Builds the consensus feature list - peaks of different detectors that
    coincide under the stage-1 registration - then searches *one* global
    affine (gain fraction, offset) applied on top of every detector's
    aligned calibration that lands the shared features on tabulated line
    energies. Coincidence alone leaves the global scale free (shifting all
    four calibrations together keeps every feature aligned); matching the
    shared features against the line table is what pins it. Below
    :data:`MIN_GLOBAL_SPAN_EV` of matched lines the gain has no lever arm
    and the global search is prior-locked (offset-only).

    Each detector's final (gain, offset) is the global affine composed
    with its stage-1 solution, refined by an unweighted fit of the matched
    anchors (channel -> true line energy), with the same guards as
    :func:`consensus` (grid edge, anchor minimum, quality floor, plausibility
    band around the stored prior). The result dict carries the consensus
    keys so :func:`estimate` consumes it unchanged, plus the stage
    diagnostics (``n_coinc``, ``global_gain_frac``, ``global_offset``,
    ``n_features``, ``matched_span_ev``, ``offset_only``).
    """
    dets, ch, w = _comp_arrays(det_peaks)
    tab = _tab_energies(lines)
    # ---- consensus features from the aligned frame ----
    members = []
    for d in dets:
        a = aligned.get(d) or {}
        if ch[d].size == 0:
            continue
        g, o = float(a.get("gain", priors[d][0])), float(a.get("offset", priors[d][1]))
        for p in range(ch[d].size):
            members.append((g * ch[d][p] + o, float(w[d][p]), d, p))
    members.sort(key=lambda t: t[0])
    feats: list[dict] = []
    for E, wt, d, p in members:
        if feats and E - feats[-1]["last"] <= coinc_tol:
            f = feats[-1]
            f["num"] += E * wt
            f["weight"] += wt
            f["last"] = E
            if d not in f["dets"]:
                f["dets"].append(d)
            f["mem"].append((d, p))
        else:
            feats.append({"num": E * wt, "weight": wt, "last": E,
                          "dets": [d], "mem": [(d, p)]})
    for f in feats:
        f["E"] = f["num"] / f["weight"]
    shared = [f for f in feats if len(f["dets"]) >= 2 and f["weight"] > 0]
    if not shared:
        # nothing coincides across detectors: no absolute scale can be
        # assigned - everyone keeps the prior, untrusted
        out = {}
        for d in dets:
            g0, o0 = float(priors[d][0]), float(priors[d][1])
            out[d] = {"gain": g0, "offset": o0,
                      "sigma_gain": PRIOR_SIGMA_GAIN_FRAC * abs(g0),
                      "sigma_offset": PRIOR_SIGMA_OFFSET_EV,
                      "n_anchors": 0, "n_abs": 0, "rms": float("nan"),
                      "margin_prior": 0.0, "margin_far": 0.0,
                      "at_edge": False, "quality": 0.0, "trusted": False,
                      "sanity_ok": True,
                      "n_coinc": 0, "global_gain_frac": 1.0,
                      "global_offset": 0.0, "n_features": len(feats),
                      "matched_span_ev": 0.0, "offset_only": False,
                      "notes": "no shared features"}
        return out
    tot_w = float(sum(f["weight"] for f in shared))
    Ef = np.asarray([f["E"] for f in shared]) if shared else np.zeros(0)
    Wf = np.asarray([f["weight"] for f in shared]) if shared else np.zeros(0)

    # global affine search (vectorised over both axes)
    def grid(gg_c, gg_span, gg_step, oo_c, oo_span, oo_step):
        gs = np.arange(gg_c - gg_span, gg_c + gg_span + 1e-12, gg_step)
        os_ = np.arange(oo_c - oo_span, oo_c + oo_span + 1e-12, oo_step)
        if not shared:
            return gs, os_, np.zeros((gs.size, os_.size))
        sm = np.zeros((gs.size, os_.size))
        for i, g in enumerate(gs):
            Et = g * Ef[None, :] + os_[:, None]          # (no, nfeat)
            dt = np.abs(Et[:, :, None] - tab[None, None, :]).min(axis=2)
            k = np.clip(1.0 - dt / abs_tol, 0.0, None)
            sm[i] = (Wf[None, :] * k).sum(axis=1) / tot_w
        return gs, os_, sm

    gs, os_, sm = grid(1.0, gain_span_frac, GLOBAL_GAIN_STEP_FRAC,
                       0.0, offset_span, GLOBAL_OFFSET_STEP_EV)
    g_sf, o_sf = GLOBAL_GAIN_STEP_FRAC, GLOBAL_OFFSET_STEP_EV
    for _ in range(REFINE_LEVELS):
        i, j = np.unravel_index(int(np.argmax(sm)), sm.shape)
        g_sf /= 4.0
        o_sf /= 4.0
        gs, os_, sm = grid(float(gs[i]), 4 * g_sf, g_sf,
                           float(os_[j]), 4 * o_sf, o_sf)
    i, j = np.unravel_index(int(np.argmax(sm)), sm.shape)
    gg, oo = float(gs[i]), float(os_[j])
    # at_edge: the converged global affine sits at the boundary of the
    # searched window (same reasoning as align: a refinement-grid edge only
    # means "one window further")
    at_edge = (gg <= 1 - gain_span_frac + 1.5 * GLOBAL_GAIN_STEP_FRAC
               or gg >= 1 + gain_span_frac - 1.5 * GLOBAL_GAIN_STEP_FRAC
               or abs(oo) >= offset_span - 1.5 * GLOBAL_OFFSET_STEP_EV)
    # rival landscape: an equally good global affine a little away means the
    # line match is ambiguous (alias) and must not be trusted
    gm = np.arange(gg * 0.96, gg * 1.04 + 1e-12, GLOBAL_GAIN_STEP_FRAC)
    om = np.arange(oo - 8.0, oo + 8.0 + 1e-9, max(GLOBAL_OFFSET_STEP_EV, 0.5))
    sm_m = np.zeros((gm.size, om.size))
    if shared:
        for a, g in enumerate(gm):
            Et = g * Ef[None, :] + om[:, None]        # (nom, nfeat)
            dt = np.abs(Et[:, :, None] - tab[None, None, :]).min(axis=2)
            k = np.clip(1.0 - dt / abs_tol, 0.0, None)
            sm_m[a] = (Wf[None, :] * k).sum(axis=1) / tot_w
    near = ((np.abs(gm[:, None] - gg) <= 0.02 * abs(gg))
            & (np.abs(om[None, :] - oo) <= 4.0))
    far = sm_m[~near]
    margin_far = float(sm[i, j] - far.max()) if far.size else 0.0

    def hits_for(gg_, oo_):
        dt = np.abs((gg_ * Ef + oo_)[:, None] - tab[None, :])
        h = dt.min(axis=1) <= abs_tol
        k = dt.argmin(axis=1)
        for f, hh, kk in zip(shared, h, k):
            f["tab"] = float(tab[kk]) if hh else None
        return h

    hit = hits_for(gg, oo)
    tab_hits = sorted({f["tab"] for f in shared if f.get("tab") is not None})
    span = (tab_hits[-1] - tab_hits[0]) if len(tab_hits) >= 2 else 0.0
    offset_only = span < min_span_ev
    if offset_only:
        # no lever arm for the global gain: prior-lock it and re-search the
        # offset alone on a fine grid. The re-search is centred at oo=0 (the
        # aligned frame's own offset), *not* at the 2-D search's oo: with a
        # single matchable line the global gain is unidentifiable, so the 2-D
        # argmax can land on a compressed-gain solution (gg<1, oo>0) that
        # fits the one line just as well - re-centring the offset on that
        # would search the wrong window and miss the gg=1 optimum entirely.
        gg = 1.0
        _, os2, sm2 = grid(1.0, 0.0, 1.0, 0.0, offset_span,
                           GLOBAL_OFFSET_STEP_EV / 4)
        # sm2 is (1, n_offsets): the score axis is the last one
        oo = float(os2[int(np.argmax(sm2.ravel()))])
        at_edge = False
        hit = hits_for(gg, oo)
        tab_hits = sorted({f["tab"] for f in shared
                           if f.get("tab") is not None})
        span = (tab_hits[-1] - tab_hits[0]) if len(tab_hits) >= 2 else span
    matched = [f for f in shared if f.get("tab") is not None]

    out = {}
    for d in dets:
        g0, o0 = float(priors[d][0]), float(priors[d][1])
        a = aligned.get(d) or {}
        base = {"gain": g0, "offset": o0}
        res = {"gain": g0, "offset": o0, "sigma_gain": float("nan"),
               "sigma_offset": float("nan"), "n_anchors": 0, "n_abs": 0,
               "rms": float("nan"), "margin_prior": 0.0, "margin_far": 0.0,
               "at_edge": True, "quality": 0.0, "trusted": False,
               "sanity_ok": True,
               "n_coinc": int(a.get("n_coinc", 0)),
               "global_gain_frac": gg, "global_offset": oo,
               "n_features": len(feats), "matched_span_ev": span,
               "offset_only": offset_only}
        if ch[d].size == 0:
            res.update({"sigma_gain": PRIOR_SIGMA_GAIN_FRAC * abs(g0),
                        "sigma_offset": PRIOR_SIGMA_OFFSET_EV,
                        "at_edge": False, "notes": "no peaks"})
            out[d] = res
            continue
        g1 = float(a.get("gain", g0))
        o1 = float(a.get("offset", o0))
        g, o = gg * g1, gg * o1 + oo
        # matched-anchor refinement: this detector's members of the matched
        # features, target = the true line energy they landed on
        anchors = []
        for f in matched:
            for (d2, p) in f["mem"]:
                if d2 == d:
                    anchors.append((ch[d][p], f["tab"]))
        n_abs = len(anchors)
        rms = float("nan")
        # offset-only mode: the global gain is prior-locked, so a two-point
        # anchor fit would let jitter swing the gain - keep the composed
        # (stage-1 gain, stage-2 offset) instead
        if n_abs >= MIN_ANCHORS_FIT and not offset_only:
            A = np.asarray([c for c, _ in anchors])
            T = np.asarray([t for _, t in anchors])
            Aa = np.column_stack([A, np.ones(A.size)])
            sol, *_ = np.linalg.lstsq(Aa, T, rcond=None)
            g_fit, o_fit = float(sol[0]), float(sol[1])
            r = T - (g_fit * A + o_fit)
            rms = float(np.sqrt(np.mean(r ** 2)))
            s2 = float(np.sum(r ** 2)) / max(A.size - 2, 1)
            try:
                cov = s2 * np.linalg.inv(Aa.T @ Aa)
                sig_g = math.sqrt(max(float(cov[0, 0]), 0.0))
                sig_o = math.sqrt(max(float(cov[1, 1]), 0.0))
            except np.linalg.LinAlgError:
                sig_g = sig_o = float("nan")
            g, o = g_fit, o_fit
            res["sigma_gain"] = max(sig_g, abs(g0) * GAIN_STEP_FRAC)
            res["sigma_offset"] = max(sig_o, OFFSET_STEP_EV)
        else:
            res["sigma_gain"] = abs(g0) * gain_span_frac * 0.25
            res["sigma_offset"] = max(offset_span * 0.25, 2.0)
        q = 0.0
        stage1_ok = bool(a) and not bool(a.get("at_edge", True))
        if stage1_ok and n_abs >= MIN_ANCHORS_FIT:
            rms_f = (max(0.0, 1.0 - rms / coinc_tol)
                     if math.isfinite(rms) else 0.0)
            q = (min(1.0, n_abs / 4.0) * rms_f
                 * min(1.0, margin_far / MARGIN_FAR_FLOOR))
        sanity = (abs(g - g0) <= SANITY_GAIN_FRAC * abs(g0)
                  and abs(o - o0) <= SANITY_OFFSET_EV)
        global_ok = (not at_edge or offset_only) and margin_far >= MARGIN_FAR_FLOOR
        res.update({"gain": g, "offset": o, "n_anchors": n_abs,
                    "n_abs": n_abs, "rms": rms, "margin_far": margin_far,
                    "at_edge": at_edge and not offset_only,
                    "quality": q, "sanity_ok": sanity,
                    "trusted": (stage1_ok and global_ok and not offset_only
                                and n_abs >= MIN_ANCHORS_TRUSTED
                                and q >= MIN_QUALITY_TRUSTED and sanity)})
        out[d] = res
    return out


def two_stage(det_peaks, priors, *, lines=None, **kw):
    """The full two-stage determination: :func:`align` then
    :func:`absolute_scale`.

    Stage 1 registers the four detectors to each other (coincidence only,
    no line table), stage 2 assigns the overall energy scale on the aligned
    frame (one global affine onto the tabulated lines). This is the order
    the physics asks for - see the module comment above - and the result
    dicts carry the consensus keys so :func:`estimate` and the web layer
    consume them unchanged.
    """
    aligned = align(det_peaks, priors)
    return absolute_scale(aligned, det_peaks, priors, lines=lines, **kw)


def estimate(det, cons=None, ladder=None, prior_gain=10.0, prior_offset=0.0):
    """Combine prior + consensus + ladder into one :class:`Evidence`.

    Inverse-variance (MAP) combination per parameter: the stored profile is
    the prior (sigma = 5 % gain / 40 eV offset), a *trusted* consensus and a
    usable ladder add their terms. An offset-only ladder refines the offset
    but leaves the gain at the prior. With no evidence the estimate is the
    prior with the prior's (large) sigmas and ``trusted`` False - the caller
    must label it unverified, never "ok".
    """
    prior_gain, prior_offset = float(prior_gain), float(prior_offset)
    notes: list = []
    methods = ["prior"]
    g_num = prior_gain / (PRIOR_SIGMA_GAIN_FRAC * abs(prior_gain)) ** 2
    g_den = 1.0 / (PRIOR_SIGMA_GAIN_FRAC * abs(prior_gain)) ** 2
    o_num = prior_offset / PRIOR_SIGMA_OFFSET_EV ** 2
    o_den = 1.0 / PRIOR_SIGMA_OFFSET_EV ** 2
    n_anchors = 0
    quality = 0.0
    margin = 0.0
    trusted = False
    if cons is not None:
        n_anchors += int(cons.get("n_anchors", 0))
        margin = float(cons.get("margin_far", 0.0))
        if cons.get("trusted"):
            sg = max(float(cons["sigma_gain"]), 1e-6)
            so = max(float(cons["sigma_offset"]), 1e-6)
            g_num += float(cons["gain"]) / sg ** 2
            g_den += 1.0 / sg ** 2
            o_num += float(cons["offset"]) / so ** 2
            o_den += 1.0 / so ** 2
            methods.append("consensus")
            quality = max(quality, float(cons.get("quality", 0.0)))
            trusted = True
        else:
            if cons.get("sanity_ok") is False:
                notes.append(
                    "consensus outside the plausibility band (gain "
                    f"+/-{SANITY_GAIN_FRAC:.0%} / offset "
                    f"+/-{SANITY_OFFSET_EV:.0f} eV of the stored prior) - "
                    "degenerate line-match, untrusted")
            else:
                notes.append("consensus not trusted "
                             "(guards: edge/anchors/flat)")
    if ladder is not None:
        n_anchors += int(ladder.get("n", 0))
        if not ladder.get("offset_only", False):
            sg = max(float(ladder["sigma_gain"]), 1e-6)
            so = max(float(ladder["sigma_offset"]), 1e-6)
            g_num += float(ladder["gain"]) / sg ** 2
            g_den += 1.0 / sg ** 2
            o_num += float(ladder["offset"]) / so ** 2
            o_den += 1.0 / so ** 2
            methods.append("ladder")
            trusted = True
        else:
            so = max(float(ladder["sigma_offset"]), 1e-6)
            o_num += float(ladder["offset"]) / so ** 2
            o_den += 1.0 / so ** 2
            methods.append("ladder-offset")
            notes.append("elastic ladder: offset only (span too small for "
                         "a slope); gain stays at the prior")
    ev = Evidence(det=det,
                  gain=g_num / g_den, offset=o_num / o_den,
                  sigma_gain=1.0 / math.sqrt(g_den),
                  sigma_offset=1.0 / math.sqrt(o_den),
                  n_anchors=n_anchors, methods=methods, margin=margin,
                  quality=quality, trusted=trusted, notes=notes)
    return ev


def nnls_components(counts, excitation_ev, profile, *, lines=None,
                    min_frac: float = 0.03, bg_spacing: float = 20.0):
    """Calibration components from a weighted NNLS fit: ``[(channel, area)]``.

    A component exists only where a *tabulated* line (or the elastic) got
    significant fitted amplitude - by construction no artifact (pile-up
    blob, escape shoulder, baseline wiggle) can become an anchor, because
    artifacts have no design-matrix column. This is the evidence source the
    real-data prototype (Dec 2026, 5 scans) showed the consensus needs: the
    raw peak-engine list let artifacts outvote the real lines and the
    consensus trusted gains 25-90 % off; NNLS-filtered components gave
    1-2 eV cross-detector consistency on the same scans.

    ``lines`` defaults to every catalog line excitable at ``excitation_ev``
    (plus the pile-up lines it implies); ``min_frac`` is the amplitude
    threshold relative to the strongest real component. Pure logic: numpy
    in, list out - nothing is applied or persisted.
    """
    from sgmcore import xrf
    from sgmcore.xrf import LINES, PILEUP_LINES
    e_of = dict(LINES)
    e_of.update(PILEUP_LINES)
    ev = float(excitation_ev)
    if lines is None:
        lines = sorted(
            [n for n, e in LINES.items() if 250.0 < e < ev + 300.0]
            + [n for n, e in PILEUP_LINES.items() if e < 2 * ev + 50.0])
    fit, _ = xrf.fit_spectrum(np.asarray(counts, dtype=float), ev, profile,
                              list(lines), background=True, noise=True,
                              bg_spacing=bg_spacing)
    amps = dict(zip(fit.names, fit.amplitudes))
    real = [a for n, a in amps.items()
            if n in e_of or n.startswith("elastic")]
    mx = max(real) if real else 0.0
    if mx <= 0:
        return []
    comps = []
    for n, a in amps.items():
        a = float(a)
        if a <= min_frac * mx:
            continue
        if n in e_of:
            comps.append((float(profile.channel_of(e_of[n])), a))
        elif n.startswith("elastic"):
            try:
                k = int(n[len("elastic"):]) or 1
            except ValueError:
                continue
            comps.append((float(profile.channel_of(k * ev)), a))
    return comps
