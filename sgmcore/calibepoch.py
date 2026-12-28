"""Phase G epochs: pool per-scan calibration evidence into stable
(detector, time-epoch) values and resolve what a scan uses
(CALIBRATION_PLAN.md sections 4.5 / 4.6).

A detector's gain/offset is stable for days to weeks, so every scan of a
project is evidence about the *same* two numbers per detector. This module
pools that evidence into *epochs* - periods where the calibration was
stable - and resolves each scan to the value it should be calibrated
with: its own trusted estimate, the project epoch, or the stored profile.
Nothing else - the resolution chain is project-local by design (the
packaged app may hold exactly one project; CALIBRATION_PLAN.md section 2).

Pure logic: dicts in, dicts out. No scan data, no database, no profiles.

Change-point rule (plan 4.5): a shift is declared only when
:data:`MIN_DEVIATING` consecutive scans deviate from the running pool by
more than :data:`DEVIATION_K` sigma *and* agree with each other. A single
deviating scan is flagged instead - it still *receives* the epoch (counted
in ``n_dev``) and never splits one: thin evidence cannot override a pooled
answer (the 415689/sdd3 lesson, CALIBRATION_PLAN.md G2).

Pooling uses inverse-variance weights with one Huber reweighting pass, so
one bad-but-trusted scan cannot move the epoch much either.

Weak epochs: the plan's tolerance (posterior sigma below ~3 eV) would mark
*every* real single-scan evidence weak - measured on the beamline (Dec
2026) a trusted single-scan estimate has sigma500 ~ 4.5-5.6 eV and
sigma1000 ~ 9-10 eV, and pooling only shrinks sigma by sqrt(n). The
defaults here keep the plan's sigma500 tolerance and scale the sigma1000
tolerance with the lever arm (2x); the G5 sweep reviews them against the
acceptance numbers (plan section 10).
"""
from __future__ import annotations

import math

#: a scan counts as deviating when it sits further than k sigma from the
#: running epoch pool (gain and offset jointly, whichever is worse)
DEVIATION_K = 4.0
#: ... and a shift needs this many *consecutive* deviating scans that agree
#: with each other; a single deviating scan is flagged, never promoted
MIN_DEVIATING = 2
#: evidence below this quality contributes no weight to an epoch (it still
#: receives one). Real trusted evidence measured >= 0.35, rejected evidence
#: 0.0 - the floor separates the two with margin (G5 reviews).
QUALITY_FLOOR = 0.25
#: an epoch whose posterior sigma exceeds these is "weak": the resolver may
#: still use it, but it is labelled unverified (plan 4.5). sigma1000 gets
#: twice the tolerance of sigma500 - the same relative strictness given the
#: lever arm - see the module docstring.
WEAK_SIGMA500_EV = 3.0
WEAK_SIGMA1000_EV = 6.0
#: Huber reweighting delta for the pooling mean
HUBER_DELTA = 2.0


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _point_ok(p: dict) -> bool:
    """A point whose gain/offset can be pooled at all."""
    return (_finite(p.get("gain")) and _finite(p.get("offset")))


def _weights_ok(p: dict) -> bool:
    """A point poolable *with weight*: finite, positive sigmas."""
    return (_point_ok(p)
            and _finite(p.get("sigma_gain")) and float(p["sigma_gain"]) > 0
            and _finite(p.get("sigma_offset"))
            and float(p["sigma_offset"]) > 0)


def sigma_ev(gain, offset, sigma_gain, sigma_offset, ev: float) -> float:
    """Energy uncertainty (eV) at ``ev`` - the same convention as
    :meth:`sgmcore.calibevidence.Evidence.sigma_ev`."""
    if not gain:
        return float(sigma_offset) if _finite(sigma_offset) else float("nan")
    ch = (ev - offset) / gain
    sg = sigma_gain if _finite(sigma_gain) else 0.0
    so = sigma_offset if _finite(sigma_offset) else 0.0
    return math.hypot(ch * sg, so)


def _pool(points):
    """Inverse-variance pool with one Huber reweighting pass.

    ``{gain, offset, sigma_gain, sigma_offset, n}`` or ``None`` when no
    point carries weight. The mean is Huber-downweighted (a wild member
    cannot drag it); the reported sigmas are the plain inverse-variance
    ones (Honest, not shrunken, by robustification).
    """
    pts = [p for p in points if _weights_ok(p)]
    if not pts:
        return None
    wg = [1.0 / float(p["sigma_gain"]) ** 2 for p in pts]
    wo = [1.0 / float(p["sigma_offset"]) ** 2 for p in pts]
    sg = math.sqrt(1.0 / sum(wg))
    so = math.sqrt(1.0 / sum(wo))
    mg = sum(w * p["gain"] for w, p in zip(wg, pts)) / sum(wg)
    mo = sum(w * p["offset"] for w, p in zip(wo, pts)) / sum(wo)
    hg = []
    ho = []
    for w, p in zip(wg, pts):
        rg = abs(p["gain"] - mg) / sg
        ro = abs(p["offset"] - mo) / so
        hg.append(w * min(1.0, HUBER_DELTA / rg) if rg > 0 else w)
        ho.append(w * min(1.0, HUBER_DELTA / ro) if ro > 0 else w)
    if sum(hg) > 0:
        mg = sum(w * p["gain"] for w, p in zip(hg, pts)) / sum(hg)
    if sum(ho) > 0:
        mo = sum(w * p["offset"] for w, p in zip(ho, pts)) / sum(ho)
    return {"gain": mg, "offset": mo, "sigma_gain": sg,
            "sigma_offset": so, "n": len(pts)}


def _deviation_z(p: dict, m: dict) -> float:
    """How far ``p`` sits from pool ``m`` in combined sigmas (gain and
    offset jointly; whichever is worse)."""
    sg = math.hypot(float(p["sigma_gain"]), float(m["sigma_gain"]))
    so = math.hypot(float(p["sigma_offset"]), float(m["sigma_offset"]))
    return max(abs(p["gain"] - m["gain"]) / sg,
               abs(p["offset"] - m["offset"]) / so)


def _agree(p: dict, q: dict) -> bool:
    """Two deviating scans agree when they sit within 2 combined sigmas of
    each other in both gain and offset - a shift, not two unrelated errors."""
    sg = math.hypot(float(p["sigma_gain"]), float(q["sigma_gain"]))
    so = math.hypot(float(p["sigma_offset"]), float(q["sigma_offset"]))
    return (abs(p["gain"] - q["gain"]) <= 2 * sg
            and abs(p["offset"] - q["offset"]) <= 2 * so)


def _covering(epochs, ts):
    """The epoch whose [t0, t1] contains ``ts`` (ISO strings compare
    correctly); outside every span the nearest epoch (first/last); ``None``
    when there are no epochs or no timestamp."""
    if not epochs or ts is None:
        return None
    for e in epochs:
        if (e["t0"] is None or e["t0"] <= ts) and (e["t1"] is None
                                                    or ts <= e["t1"]):
            return e
    return epochs[0] if ts < epochs[0]["t0"] else epochs[-1]


def build_epochs(points, *, k: float = DEVIATION_K,
                 quality_floor: float = QUALITY_FLOOR,
                 weak_sigma500: float = WEAK_SIGMA500_EV,
                 weak_sigma1000: float = WEAK_SIGMA1000_EV):
    """Pool one detector's evidence series into epochs.

    ``points``: dicts with ``scan_id``, ``ts`` (ISO string or None),
    ``gain``, ``offset``, ``sigma_gain``, ``sigma_offset``, ``trusted``,
    ``quality`` - the persisted :mod:`sgmcore.calibevidence` evidence of
    the project's scans, any order (sorted by ``ts`` internally, ties by
    ``scan_id``).

    Only *trusted* evidence at or above ``quality_floor`` contributes to
    the pooling; everything else still *receives* the epoch covering its
    timestamp (counted in ``n_dev`` when it was flagged deviating).

    Returns ``[{seq, t0, t1, gain, offset, sigma_gain, sigma_offset,
    sigma500, sigma1000, n_scans, n_dev, weak, scan_ids}]`` ordered by
    time, or ``[]`` when no point is usable (the resolver then falls back
    to own/stored - an epoch is never invented from nothing).
    """
    pts = sorted(points, key=lambda p: (p.get("ts") or "",
                                        int(p.get("scan_id") or 0)))
    usable = [p for p in pts
              if p.get("trusted")
              and float(p.get("quality") or 0.0) >= quality_floor
              and _point_ok(p)]
    if not usable:
        return []
    segments, cur, pend, deviated = [], [usable[0]], None, []
    for p in usable[1:]:
        m = _pool(cur)
        if m is None or _deviation_z(p, m) <= k:
            if pend is not None:
                deviated.append(pend)      # a lone deviation: flagged
                pend = None
            cur.append(p)
            continue
        if pend is not None and _agree(pend, p):
            # >= MIN_DEVIATING consecutive deviating scans that agree:
            # a real shift - split here
            segments.append(cur)
            cur, pend = [pend, p], None
        else:
            if pend is not None:
                deviated.append(pend)      # two deviations that disagree:
            pend = p                       # neither is a shift
    if pend is not None:
        deviated.append(pend)
    segments.append(cur)
    epochs = []
    for i, seg in enumerate(segments):
        m = _pool(seg) or {"gain": seg[0]["gain"], "offset": seg[0]["offset"],
                           "sigma_gain": float("inf"),
                           "sigma_offset": float("inf")}
        s5 = sigma_ev(m["gain"], m["offset"], m["sigma_gain"],
                      m["sigma_offset"], 500.0)
        s10 = sigma_ev(m["gain"], m["offset"], m["sigma_gain"],
                       m["sigma_offset"], 1000.0)
        epochs.append({
            "seq": i, "t0": seg[0].get("ts"), "t1": seg[-1].get("ts"),
            "gain": m["gain"], "offset": m["offset"],
            "sigma_gain": m["sigma_gain"], "sigma_offset": m["sigma_offset"],
            "sigma500": s5, "sigma1000": s10,
            "n_scans": len(seg),
            "n_dev": 0,
            "weak": (not _finite(s5) or s5 > weak_sigma500
                     or not _finite(s10) or s10 > weak_sigma1000),
            "scan_ids": [int(p.get("scan_id") or 0) for p in seg],
        })
    for p in deviated:
        e = _covering(epochs, p.get("ts"))
        if e is not None:
            e["n_dev"] += 1
    return epochs


def resolve(own, epochs, ts=None, *, k: float = DEVIATION_K):
    """What one scan's detector uses (plan 4.6).

    ``own``: this scan's evidence dict for the detector (or None);
    ``epochs``: the detector's epochs from :func:`build_epochs`;
    ``ts``: the scan's catalogue timestamp.

    Returns ``{source, deviates, epoch, epoch_seq, state}``:

    * ``source`` ``own`` | ``epoch`` | ``stored`` - the resolution chain,
      project-local and nothing else.
    * ``deviates`` True when the scan's own trusted estimate disagrees with
      its epoch (> k sigma at 500 or 1000 eV): a candidate detector
      adjustment/damage. Flagged, never silently overwritten, never
      silently trusted (state ``suspect``).
    * ``state`` ``ok`` (own, or ...), ``inferred`` (a non-weak epoch the
      scan had no usable own evidence for), ``unverified`` (stored
      fallback, or a weak epoch), ``suspect`` (deviating). Never "ok" for
      an unverified value.
    """
    out = {"source": "stored", "deviates": False, "epoch": None,
           "epoch_seq": None, "state": "unverified"}
    own_ok = (bool(own) and own.get("trusted")
              and _finite(own.get("gain")) and _finite(own.get("offset")))
    ep = _covering(epochs, ts)
    if own_ok:
        if ep is None:
            out["source"] = "own"
            out["state"] = "ok"
            return out
        sg_o = (float(own["sigma_gain"])
                if _finite(own.get("sigma_gain")) else 0.0)
        so_o = (float(own["sigma_offset"])
                if _finite(own.get("sigma_offset")) else 0.0)
        s5o = sigma_ev(own["gain"], own["offset"], sg_o, so_o, 500.0)
        s10o = sigma_ev(own["gain"], own["offset"], sg_o, so_o, 1000.0)
        dev = False
        for ev, s_o, s_e in ((500.0, s5o, ep.get("sigma500")),
                             (1000.0, s10o, ep.get("sigma1000"))):
            if not ep.get("gain"):
                continue
            ch = (ev - ep["offset"]) / ep["gain"]
            delta = abs(own["gain"] * ch + own["offset"] - ev)
            comb = math.hypot(s_o if _finite(s_o) else 0.0,
                              float(s_e) if _finite(s_e) else 0.0)
            if delta > k * comb:
                dev = True
                break
        out["source"] = "own"
        out["epoch"] = ep
        out["epoch_seq"] = ep["seq"]
        out["deviates"] = dev
        out["state"] = "suspect" if dev else "ok"
    elif ep is not None:
        out["source"] = "epoch"
        out["epoch"] = ep
        out["epoch_seq"] = ep["seq"]
        out["state"] = "unverified" if ep.get("weak") else "inferred"
    return out


def resolve_scan(own_by_det, epochs_by_det, ts=None, *,
                 k: float = DEVIATION_K):
    """Per-detector :func:`resolve` for one scan: ``{det: resolution}``
    over every detector that has own evidence or epochs."""
    dets = sorted(set(own_by_det or {}) | set(epochs_by_det or {}))
    return {d: resolve((own_by_det or {}).get(d),
                       (epochs_by_det or {}).get(d) or [], ts, k=k)
            for d in dets}