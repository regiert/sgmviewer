"""Energy-calibration diagnostics across the four SDDs (Phase D).

All detectors view the same sample, so every XRF spectrum must show the same
element lines at the same energies. A line that one detector places at a
different energy than the others - or a strong line one detector is missing
while the others see it - marks a calibration or detector problem.

This module is pure logic: it consumes the per-detector Phase C peak
assignments (``sgmcore.xrf_peaks``) and the detector geometry and returns
proposed gain/offset corrections, per-line residuals and consistency flags.
It proposes; nothing here is applied to scan data or stored calibration.

Elastic exclusion: the detector sitting in the polarization plane at 90 deg
scattering has Thomson factor 1-(e.d)^2 == 0 and therefore never sees an
elastic peak. It must never be penalised for lacking elastic peaks and its
calibration must not be driven by elastic peaks - only by element lines.
"""
from __future__ import annotations

import numpy as np

#: a detector whose Thomson factor is at or below this sees essentially no
#: elastic scattering and is treated as scatter-free for calibration checks
SCATTER_FREE_THOMSON = 0.05

#: a detector with fewer shared element lines than this cannot be judged
MIN_SHARED_LINES = 2

#: cross-detector energy-agreement tolerance. The state is decided by the
#: *median systematic offset* of a detector's shared lines (robust to a single
#: bad line), not by the worst single line: even a well-calibrated detector
#: scatters a few eV line-to-line from peak-shape systematics at this
#: ~100 eV-FWHM resolution, so the tolerance is a generous floor plus a
#: channel-width-scaled term.
AGREE_TOL_CH = 1.5
AGREE_MIN_EV = 15.0


def weighted_linear_calibration(points):
    """Weighted least-squares fit ``true_energy = gain*channel + offset``.

    ``points`` is a sequence of ``(true_energy_ev, channel, unc_ev)`` where
    ``unc_ev`` is how well the peak pins its energy (e.g. gain/snr for a
    centroid). Weights are 1/unc^2, so well-localised peaks dominate noise
    bumps that happen to borrow a line name. Returns
    ``{gain, offset, rms, n, residuals}`` where ``rms`` is the weighted
    residual energy spread and each residual carries the true, fit and
    residual energy. With fewer than two points the fit is undefined and
    ``gain``/``offset`` are None (the caller reports "cannot tell").
    """
    pts = [(float(e), float(c), float(s)) for e, c, s in points if float(s) > 0]
    if len(pts) < 2:
        return {"gain": None, "offset": None, "rms": None, "n": len(pts),
                "residuals": []}
    E = np.array([p[0] for p in pts])
    C = np.array([p[1] for p in pts])
    W = 1.0 / np.array([p[2] for p in pts]) ** 2
    A = np.column_stack([C, np.ones_like(C)])
    sw = np.sqrt(W)
    (g, o), *_ = np.linalg.lstsq(A * sw[:, None], E * sw, rcond=None)
    fit = g * C + o
    resid = E - fit
    rms = float(np.sqrt(np.average(resid ** 2, weights=W)))
    return {"gain": float(g), "offset": float(o), "rms": rms, "n": len(pts),
            "residuals": [{"true": e, "channel": c, "fit": float(f),
                           "resid": float(r)}
                          for e, c, f, r in zip(E, C, fit, resid)]}


def scatter_free_dets(geo, polarization_known):
    """Which detectors are scatter-free, and whether polarization is known.

    ``geo`` is the list of per-detector geometry records produced by
    ``viewer.sdd_geometry`` (each with ``det`` and ``thomson``). A record whose
    Thomson factor is at or below :data:`SCATTER_FREE_THOMSON` sits in the
    polarization plane and never sees an elastic peak. ``polarization_known``
    says whether the scan's polarization was actually known; when it is not,
    the result is flagged unknown and no detector is guessed scatter-free.
    """
    if not polarization_known:
        return set(), False
    out = {rec["det"] for rec in geo
           if rec.get("thomson") is not None
           and rec["thomson"] <= SCATTER_FREE_THOMSON}
    return out, True


def shared_lines(per_det_lines, min_dets=MIN_SHARED_LINES):
    """Element lines seen by several detectors, with their measured energies.

    ``per_det_lines`` maps detector -> {line_name: measured_energy_ev}. Returns
    a list of ``{line, energies: {det: eV}, spread, dets}`` for every line seen
    by at least ``min_dets`` detectors, sorted by how many detectors see it.
    """
    dets = [d for d, lines in per_det_lines.items() if lines]
    acc: dict[str, dict[str, float]] = {}
    for det, lines in per_det_lines.items():
        for name, e in lines.items():
            acc.setdefault(name, {})[det] = float(e)
    out = []
    for name, energies in acc.items():
        if len(energies) >= min_dets:
            vals = list(energies.values())
            out.append({"line": name, "energies": energies,
                        "spread": float(max(vals) - min(vals)),
                        "dets": sorted(energies)})
    out.sort(key=lambda d: (-len(d["dets"]), d["line"]))
    return out


def missing_lines(per_det_lines, shared):
    """Strong shared lines that a given detector is missing.

    Returns ``{det: [line, ...]}`` for lines that most other detectors show but
    this one does not - the signature of a calibration or detector problem. A
    line counts as "most" when it is seen by a majority of the detectors that
    have any data.
    """
    dets = [d for d, lines in per_det_lines.items() if lines]
    n = len(dets)
    majority = n // 2 + 1
    out: dict[str, list[str]] = {d: [] for d in dets}
    for entry in shared:
        seen = set(entry["dets"])
        if len(seen) < majority:
            continue
        for det in dets:
            if det not in seen:
                out[det].append(entry["line"])
    return out


def detector_state(det, per_det_lines, shared, missing, scatter_free,
                   gains=None):
    """ok / suspect / cannot tell for one detector.

    * ``cannot tell`` - fewer shared lines than :data:`MIN_SHARED_LINES`.
    * ``suspect`` - the detector is missing a strong shared line, or its shared
      lines show a *systematic* energy offset against the other detectors (the
      median signed deviation exceeds a tolerance scaled to its channel width).
      A single mis-measured line does not trip this; a calibration drift that
      shifts every line does.
    * ``ok`` otherwise. Scatter-free detectors are judged on element lines
      only, exactly like the others (they are never flagged for missing
      elastic peaks, which are not element lines in the first place).

    ``gains`` maps detector -> gain (eV/channel) and scales the agreement
    tolerance; when absent a nominal 10 eV/channel is assumed.
    """
    lines = per_det_lines.get(det, {})
    seen_here = [s for s in shared if det in s["dets"]]
    if len(seen_here) < MIN_SHARED_LINES and not missing.get(det):
        return "cannot tell", ""
    if missing.get(det):
        return "suspect", "missing " + ", ".join(missing[det])
    # Energy agreement, judged by the *systematic* offset rather than the worst
    # single line. For each shared line this detector sees, measure how far its
    # energy sits from the ensemble median of the detectors sharing that line
    # (a true median, robust to one detector being wildly off). A calibration
    # drift shifts *every* line the same way, so it shows up as a large median
    # signed deviation; a single mis-measured line does not move the median, so
    # one bad peak cannot flag an otherwise good detector. Peak-centroid
    # scatter of a few eV line-to-line is random and cancels in the median.
    devs = []
    for s in seen_here:
        vals = sorted(s["energies"].values())
        m = len(vals)
        med = vals[m // 2] if m % 2 else 0.5 * (vals[m // 2 - 1] + vals[m // 2])
        devs.append(s["energies"][det] - med)
    g = float((gains or {}).get(det) or 10.0)
    tol = max(AGREE_MIN_EV, AGREE_TOL_CH * g)
    if devs:
        devs_sorted = sorted(devs)
        n = len(devs_sorted)
        med_dev = (devs_sorted[n // 2] if n % 2
                   else 0.5 * (devs_sorted[n // 2 - 1] + devs_sorted[n // 2]))
        if abs(med_dev) > tol:
            return "suspect", f"systematic offset {med_dev:+.1f} eV"
    return "ok", ""


def fit_confidence(fit):
    """low / medium / high for a :func:`weighted_linear_calibration` result.

    Confidence says how much the proposed gain/offset can be trusted: it needs
    at least two lines, and three or more lines with a small weighted residual
    spread make it high.
    """
    if fit.get("gain") is None or fit.get("n", 0) < 2:
        return "low"
    rms = fit.get("rms")
    if fit.get("n", 0) >= 3 and rms is not None and rms <= 4.0:
        return "high"
    return "medium"


# ---------------------------------------------------------------------------
# automatic calibration (phase F)
#
# The viewer applies the cross-detector determination without user action.
# A few mis-assigned peaks can drag a weighted fit far from the truth, so the
# decision is gated on how many of the fit's lines actually agree with it
# within the agreement tolerance: a trustworthy fit is applied, anything else
# keeps the stored calibration and says why. A bad fit must never silently
# rewrite a working detector.
# ---------------------------------------------------------------------------

#: minimum number of lines that must agree with the proposed fit within the
#: tolerance before its gain/offset is applied. Two points always fit a line
#: exactly, so a two-line fit proves nothing - require three independent ones.
AUTO_MIN_AGREE_LINES = 3

#: minimum fraction of the fitted lines that must agree. An outlier-dominated
#: fit fails this even if the absolute agreeing count happens to be high
#: enough, so a single mis-assigned peak cannot carry the decision.
AUTO_MIN_AGREE_FRACTION = 0.6

#: a fitted gain outside this factor of the stored gain is nonsense regardless
#: of its residuals (e.g. two peaks mistaken for a line pair twice apart)
AUTO_GAIN_FACTOR = (0.5, 2.0)


def line_agreement(fit):
    """Lines of ``fit`` that agree with it within the tolerance, and outliers.

    Returns ``{n, tol_ev, agree, outliers}`` where ``n`` is the number of
    fitted lines, ``tol_ev`` the tolerance ``max(AGREE_MIN_EV,
    AGREE_TOL_CH * gain)`` and ``outliers`` carries the disagreeing lines with
    their residual (``{line, resid}``; ``line`` may be None for unnamed
    residuals).
    """
    gain = fit.get("gain")
    if gain is None:
        return {"n": 0, "tol_ev": None, "agree": [], "outliers": []}
    tol = max(AGREE_MIN_EV, AGREE_TOL_CH * float(gain))
    agree, outliers = [], []
    for r in fit.get("residuals", []):
        (agree if abs(r["resid"]) <= tol else outliers).append(r)
    return {"n": len(agree) + len(outliers), "tol_ev": tol,
            "agree": agree, "outliers": outliers}


def auto_decide(detector_records):
    """Per-detector automatic calibration decisions (phase F).

    ``detector_records`` is the ``detectors`` list of
    ``viewer.calibration_report``: each record carries ``det``, the
    ``calibration`` fit (with per-line ``residuals``), ``current_gain`` /
    ``current_offset`` (the stored calibration the fit was made against) and
    ``state``. Returns ``{det: decision}`` with

    ``gain`` / ``offset``    the calibration to apply (the fit's when
                             ``applied``, else the stored values),
    ``applied``              whether the fit was applied,
    ``reason``               human-readable decision basis,
    ``state``                the detector state the decision was made from,
    ``stored_gain`` / ``stored_offset``, ``n_agree`` / ``n_lines``,
    ``tol_ev`` and ``outliers`` (the lines that disagreed with the fit).

    The fit is applied only when it is trustworthy: at least
    :data:`AUTO_MIN_AGREE_LINES` lines agree with it within the tolerance,
    they are at least :data:`AUTO_MIN_AGREE_FRACTION` of the fitted lines,
    and the fitted gain is within :data:`AUTO_GAIN_FACTOR` of the stored
    gain. Everything else keeps the stored calibration with the reason in
    ``reason`` - the decision is never silent about what it did.
    """
    out: dict[str, dict] = {}
    for rec in detector_records:
        det = rec["det"]
        fit = rec.get("calibration") or {}
        cur_g = rec.get("current_gain")
        cur_o = rec.get("current_offset")
        state = rec.get("state", "")
        base = {"state": state, "stored_gain": cur_g, "stored_offset": cur_o,
                "n_agree": 0, "n_lines": 0, "tol_ev": None, "outliers": []}
        if fit.get("gain") is None or fit.get("offset") is None:
            out[det] = dict(
                base, gain=cur_g, offset=cur_o, applied=False,
                reason="cannot decide - fewer than two assigned lines; "
                       "stored calibration kept")
            continue
        ag = line_agreement(fit)
        n, k = ag["n"], len(ag["agree"])
        frac = (k / n) if n else 0.0
        base.update(n_agree=k, n_lines=n, tol_ev=ag["tol_ev"],
                    outliers=[{"line": r.get("line"), "resid": r["resid"]}
                              for r in ag["outliers"]])
        gain, offset = float(fit["gain"]), float(fit["offset"])
        if cur_g and not (AUTO_GAIN_FACTOR[0] * float(cur_g) <= gain
                          <= AUTO_GAIN_FACTOR[1] * float(cur_g)):
            out[det] = dict(
                base, gain=cur_g, offset=cur_o, applied=False,
                reason=(f"fitted gain {gain:.2f} eV/ch is outside "
                        f"{AUTO_GAIN_FACTOR[0]:g}-{AUTO_GAIN_FACTOR[1]:g}x the "
                        f"stored {float(cur_g):.2f} - rejected; stored "
                        "calibration kept"))
            continue
        if k < AUTO_MIN_AGREE_LINES or frac < AUTO_MIN_AGREE_FRACTION:
            names = ", ".join(str(o["line"]) for o in base["outliers"][:4])
            out[det] = dict(
                base, gain=cur_g, offset=cur_o, applied=False,
                reason=(f"fit not trustworthy - only {k}/{n} lines agree "
                        f"within {ag['tol_ev']:.0f} eV"
                        + (f" (outliers: {names})" if names else "")
                        + "; stored calibration kept - check peak assignment"))
            continue
        if state == "suspect":
            why = rec.get("why") or ""
            reason = (f"auto-corrected: {why}" if why
                      else "auto-corrected: cross-detector fit")
        else:
            reason = "cross-detector fit applied"
        out[det] = dict(base, gain=gain, offset=offset, applied=True,
                        reason=reason)
    return out