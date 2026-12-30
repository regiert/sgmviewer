"""Scan health - pure structural + Tier-1 signal assessment.

Phases H1 (structure) and H2 (Tier 1: h5 metadata, ring current, I0
trace statistics) of SCAN_HEALTH_PLAN.md.

Decision logic only: it takes a plain-data description of one scan directory
(as collected by ``sgmviewer.health`` - per-energy detector file sizes,
the h5's intended vs completed energies, ring current, downsampled I0
traces, ...) and returns findings, an overall status and a usable-energy
mask. No filesystem access, no database, no numpy - everything here is
unit-testable on synthetic structures.

Vocabulary (phase H0): a scan is a ``stack`` (2+ energy dirs) or a ``map``
(one energy dir or a flat dir); "survey" and "series" are retired - a survey
is a map, an interrupted stack is a stack with a health finding.

Statuses, worst first: ``unreadable`` > ``incomplete`` > ``bad`` > ``warn``
> ``ok``. A scan carries *findings* (code, severity, where) and the status
is derived from them - nothing is hidden or deleted, health informs.
"""
from __future__ import annotations

import time

#: algorithm version of this assessment. Bumping it invalidates stored rows
#: (a scan is re-examined on the next job run).
ALGO_VERSION = "h2-2"

#: a scan whose newest file is newer than *now* minus this is "still
#: arriving" (SCAN_HEALTH_PLAN.md open question 3; provisional default:
#: quiet for 30 minutes before a scan counts as settled).
STILL_ARRIVING_QUIET_SECONDS = 1800.0

# --- Tier 1 thresholds (provisional; calibrate on commissioning data, H2) -

#: an I0 trace that falls below this fraction of its median and *stays*
#: down is a beam dump / flux collapse: the signal goes from normal to
#: near zero (SCAN_HEALTH_PLAN.md §9). Only a sustained tail counts -
#: a single noisy pixel does not.
I0_COLLAPSE_FRACTION = 0.05

#: ... for at least this fraction of the trace's length (measured on the
#: downsampled trace, so a collapse in the last 10% of the scan counts).
I0_COLLAPSE_TAIL_FRACTION = 0.10

#: consecutive-energy median ratio beyond this flags a level jump (the
#: beam came back at a different level, or the monochromator moved).
I0_JUMP_RATIO = 3.0

#: an energy whose I0 median deviates from its *neighbourhood* (the
#: +-I0_OUTLIER_NEIGHBORS energies around it) by this factor is a
#: count-rate outlier: a one-off beam anomaly, not a smooth flux trend
#: (calibration 2026-12-17: a global-scan-median comparison flagged the
#: edge-shaped I0 rise of fine edge scans - 272 of 302 hits were the
#: healthy high side of a C-1s edge - so the reference is local).
I0_OUTLIER_RATIO = 5.0
I0_OUTLIER_NEIGHBORS = 5

#: a trace is *dark* (the monitor is not measuring flux) when its early
#: half never saw real flux: median <= 0, or most of its samples are
#: negative - I0 is a non-negative ionisation monitor, so negatives are
#: electronic noise, not photons. Calibration 2026-12-17: healthy traces
#: have ~0% negative samples, unstable-beam scans run 11-85%. Any ratio
#: computed on a dark trace is noise, so dark energies are excluded from
#: collapse and from the ratio checks (jump / outlier); a scan that is
#: dark over a substantial part gets one scan-level ``i0_dark`` finding
#: instead of per-energy noise.
I0_DARK_NEG_FRACTION = 0.25

#: ... once at least this fraction of the scan's energies are dark. Dark
#: energies are always kept out of the ratio checks (their medians are
#: noise, and they cluster at scan edges where flux is legitimately
#: weak, so flagging them would be a false positive); this fraction only
#: decides whether the scan gets one scan-level ``i0_dark`` finding or
#: none. A real mid-scan beam dropout still shows up as ``i0_collapse``
#: on the energy that carried flux before it dropped.
I0_DARK_SCAN_FRACTION = 0.25

#: ring current (one value per energy) below these fractions of its median:
#: a dip is suspicious, a loss means the data around it is unreliable.
RING_DIP_FRACTION = 0.75
RING_LOSS_FRACTION = 0.25

#: traces longer than this are downsampled by the collector before they
#: reach ``assess`` (memory bound for a 150k-row flat-map csv); assess
#: itself never resamples.
I0_MAX_SAMPLES = 2048

_SEVERITY = {"ok": 0, "warn": 1, "bad": 2, "incomplete": 3, "unreadable": 4}


def _finding(code: str, severity: str, ev=None, det=None, **detail) -> dict:
    return {"code": code, "severity": severity, "ev": ev, "det": det,
            "detail": detail}


def _median(vals) -> float:
    """Plain-Python median (no numpy in this module)."""
    s = sorted(vals)
    n = len(s)
    if not n:
        return 0.0
    mid = n // 2
    return float(s[mid]) if n % 2 else (float(s[mid - 1]) + float(s[mid])) / 2.0


def _numlist(seq) -> list:
    """Keep only the numeric members of *seq* (defensive against None)."""
    out = []
    for v in seq or []:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out


def _trace_is_dark(trace) -> bool:
    """True when a trace's early half never saw real flux.

    I0 is a non-negative ionisation monitor, so negative samples are
    electronic noise, not photons. A trace whose early half has a median
    <= 0 (no flux at all) or is mostly negative is *dark*: any ratio
    computed on it is noise. The early half is the discriminator - a real
    beam dump starts with flux and drops later, a dark trace is noise
    from the start (calibration 2026-12-17)."""
    half = len(trace) // 2
    early = trace[:half] if half else trace
    if not early:
        return True
    if _median(early) <= 0:
        return True
    neg = sum(1 for v in early if v < 0)
    return neg / len(early) > I0_DARK_NEG_FRACTION


def _list_anomaly(vals) -> str | None:
    """Duplicates / non-monotonic order in an energy list, else None."""
    try:
        r = [round(float(v), 2) for v in vals]
    except (TypeError, ValueError):
        return None
    if len(r) < 2:
        return None
    if len(set(r)) < len(r):
        return "duplicates"
    if any(b < a for a, b in zip(r, r[1:])):
        return "non_monotonic"
    return None


def _fmt_age(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def _fmt_ev(ev) -> str:
    """An energy as at most 2 decimals, no trailing zeros (fmtEv rule)."""
    s = f"{float(ev):.2f}".rstrip("0").rstrip(".")
    return s or "0"


def assess(structure: dict | None, *, now: float | None = None,
           quiet_seconds: float = STILL_ARRIVING_QUIET_SECONDS) -> dict:
    """Assess one scan from its collected *structure*.

    *structure* (plain data, see ``sgmviewer.health.collect_structure``)::

        {
            "kind": "stack" | "map",
            "dirs": [                    # one entry per energy dir; a flat
                {                        # map has a single entry with ev=None
                    "ev": float | None,  # energy from the dir name, if known
                    "dets": {"sdd1": rows_int, ...},   # sdd bins only
                    "has_mcc": bool,     # an I0 (mcc_flyer) file is present
                    "n_files": int,      # files directly inside the dir
                    # Tier 1 (phase H2, collector-supplied; key absent when
                    # Tier 1 did not run): the newest mcc_flyer csv's I0
                    # column, downsampled to I0_MAX_SAMPLES (tail kept),
                    # or None when the file is present but unreadable.
                    "i0_trace": [float] | None,
                }, ...
            ],
            "intended": [float] | None,  # h5 measurement plan, None = unknown
            "completed": [float],        # energies the h5 records as measured
            "is_complete": bool | None,  # h5 clean-stop flag, None = unknown
            "n_points": int | None,      # expected raster points (h5), if any
            "newest_mtime": float | None,
            # Tier 1 (phase H2): ring current, one value per energy (or
            # per recorded map); [] when the h5 carries none.
            "ring": [float],
            # Tier 1: an h5 file exists but could not be read, as text;
            # None when the h5 is fine or absent (legacy scans have none).
            "h5_error": str | None,
        }

    ``None`` means the scan directory is gone. Returns::

        {"status": str, "summary": str, "valid_fraction": float,
         "usable_energies": [float],   # stacks: energies without bad findings
         "usable": bool,               # maps: is the single map sound
         "expected_rows": int, "n_detectors": int,
         "findings": [{"code", "severity", "ev", "det", "detail"}, ...]}
    """
    if structure is None:
        return {
            "status": "bad", "summary": "scan directory missing on disk",
            "valid_fraction": 0.0, "usable_energies": [], "usable": False,
            "expected_rows": 0, "n_detectors": 0,
            "findings": [_finding("dir_missing", "bad")],
        }

    now = time.time() if now is None else now
    kind = structure.get("kind") or "map"
    dirs = [d for d in (structure.get("dirs") or [])]
    intended = structure.get("intended") or None
    completed = structure.get("completed") or []
    is_complete = structure.get("is_complete")
    n_points = structure.get("n_points")
    newest = structure.get("newest_mtime")

    findings: list[dict] = []

    # --- detector inventory and expected raster size ----------------------
    dets_union = sorted({d for e in dirs for d in (e.get("dets") or {})})
    observed_max = max((rows for e in dirs
                        for rows in (e.get("dets") or {}).values()),
                       default=0)
    expected = max(observed_max, int(n_points or 0))

    if not dets_union:
        findings.append(_finding("no_detector_data", "bad",
                                 n_dirs=len(dirs)))

    # --- per-energy structure ---------------------------------------------
    bad_evs: list = []          # energies with a bad-severity finding
    n_truncated = n_empty = 0
    for e in dirs:
        ev = e.get("ev")
        dets = e.get("dets") or {}
        has_mcc = bool(e.get("has_mcc"))

        if not dets:
            if dets_union:      # whole-scan emptiness is one finding, not per dir
                n_empty += 1
                bad_evs.append(ev)
                findings.append(_finding("empty_energy", "bad", ev=ev))
            continue

        if expected > 0:
            short = [{"det": d, "rows": r, "expected": expected}
                     for d, r in sorted(dets.items()) if r < expected]
            if short:
                n_truncated += 1
                bad_evs.append(ev)
                findings.append(_finding("truncated_raster", "bad", ev=ev,
                                         short=short))

        if len(set(dets.values())) > 1:
            findings.append(_finding("detectors_disagree", "warn", ev=ev,
                                     rows={d: r for d, r in sorted(dets.items())}))

        missing_dets = sorted(set(dets_union) - set(dets))
        if missing_dets:
            findings.append(_finding("detectors_missing", "warn", ev=ev,
                                     missing=missing_dets,
                                     present=sorted(dets)))

        if not has_mcc:
            findings.append(_finding("no_i0_file", "warn", ev=ev))

    # --- measurement command vs generated data ----------------------------
    n_stopped = 0
    if intended:
        done_set = {round(float(c), 2) for c in completed}
        missing = [round(float(i), 2) for i in intended
                   if round(float(i), 2) not in done_set]
        n_stopped = len(missing)
        if missing:
            findings.append(_finding(
                "energies_missing", "incomplete",
                n_intended=len(intended), n_completed=len(completed),
                n_missing=len(missing), first_missing=missing[0],
                last_missing=missing[-1], missing=missing[:32]))
    if is_complete is False and not n_stopped and completed:
        # full energy list but no clean stop recorded: worth a look, not bad
        findings.append(_finding("not_marked_complete", "warn"))

    # --- still arriving ----------------------------------------------------
    if newest is not None:
        age = now - float(newest)
        if 0 <= age < quiet_seconds:
            findings.append(_finding("still_arriving", "incomplete",
                                     age_seconds=round(age)))

    # --- Tier 1: h5 metadata, ring current, I0 trace statistics (phase H2) --
    # All of this rides on evidence the collector already paid for (the h5
    # is read once through the viewer cache; the I0 column of the newest
    # mcc_flyer csv is read downsampled). Every check is optional: absent
    # evidence simply produces no finding.

    h5_error = structure.get("h5_error")
    if h5_error:
        findings.append(_finding("h5_unreadable", "warn",
                                 error=str(h5_error)[:200]))

    # energy-list consistency (duplicates / non-monotonic order)
    for label, lst in (("intended", intended), ("completed", completed)):
        issue = _list_anomaly(lst)
        if issue:
            findings.append(_finding("energy_list_anomaly", "warn",
                                     which=label, issue=issue, n=len(lst)))

    # ring current: one value per energy (stacks) or per recorded map
    ring = _numlist(structure.get("ring"))
    if len(ring) >= 2:
        med = _median(ring)
        mn = min(ring)
        code = None
        if med > 0:
            if mn < RING_LOSS_FRACTION * med:
                code = "ring_loss"
            elif mn < RING_DIP_FRACTION * med:
                code = "ring_dip"
        if code:
            detail = {"n": len(ring), "median": round(med, 3),
                      "min": round(mn, 3), "min_index": ring.index(mn)}
            # stacks: the ring trace follows the (sorted) energy order
            evs = sorted(e["ev"] for e in dirs if e.get("ev") is not None)
            if len(ring) == len(evs):
                detail["ev"] = evs[detail["min_index"]]
            findings.append(_finding(code, "bad" if code == "ring_loss"
                                     else "warn", **detail))

    # I0 trace statistics, per energy
    i0_meds: list = []           # (ev, median) of the non-dark, flux-carrying
    n_traced = n_dark = 0
    for e in dirs:
        if "i0_trace" not in e:
            continue             # Tier 1 did not run for this structure
        ev = e.get("ev")
        trace = e.get("i0_trace")
        if trace is None:
            if e.get("has_mcc"):
                findings.append(_finding("i0_unreadable", "warn", ev=ev))
            continue
        if len(trace) < 2:
            continue             # a single sample says nothing
        n_traced += 1
        dark = _trace_is_dark(trace)
        if dark:
            n_dark += 1
        med = _median(trace)
        # a dark trace carries no flux: it neither collapses nor takes part
        # in the ratio checks, where its median would be noise.
        if not dark and ev is not None and med > 0:
            i0_meds.append((ev, med))
        if dark or med <= 0:
            continue
        # collapse: the trace falls below a fraction of its median and
        # *stays* down to the end (a beam dump looks like a flux drop -
        # SCAN_HEALTH_PLAN.md §9). A sustained trailing run only; the
        # median is robust, so a collapsed tail does not mask the level.
        thr = I0_COLLAPSE_FRACTION * med
        run = 0
        for v in reversed(trace):
            if v < thr:
                run += 1
            else:
                break
        n = len(trace)
        if run >= 2 and run / n >= I0_COLLAPSE_TAIL_FRACTION:
            findings.append(_finding(
                "i0_collapse", "bad", ev=ev, median=round(med, 3),
                below=round(thr, 3), tail_samples=run,
                tail_fraction=round(run / n, 3), n_samples=n))
            bad_evs.append(ev)   # the collapsed energy is not usable

    # a scan whose monitor is dark over a substantial part of it is not
    # measuring flux: report that once at scan level and skip the per-energy
    # ratio checks, which would be noise (calibration 2026-12-17: the noisy
    # jump/outlier scans were 40-99% dark). Collapse above still ran for the
    # energies that did carry flux - a dump inside a dark scan is real.
    i0_scan_dark = bool(n_traced) and \
        n_dark / n_traced >= I0_DARK_SCAN_FRACTION
    if i0_scan_dark:
        findings.append(_finding(
            "i0_dark", "warn", n_dark=n_dark, n_traced=n_traced,
            dark_fraction=round(n_dark / n_traced, 3)))
    i0_meds.sort()
    if not i0_scan_dark:
        # level jumps between consecutive energies (beam came back at another
        # level, or the monochromator moved mid-scan)
        for (ev1, m1), (ev2, m2) in zip(i0_meds, i0_meds[1:]):
            if m1 <= 0 or m2 <= 0:
                continue
            r = m2 / m1
            if r > I0_JUMP_RATIO or r < 1.0 / I0_JUMP_RATIO:
                findings.append(_finding(
                    "i0_level_jump", "warn", ev=ev2, from_ev=ev1, to_ev=ev2,
                    ratio=round(max(r, 1.0 / r), 2),
                    median_from=round(m1, 3), median_to=round(m2, 3)))
        # count-rate outlier energies: an energy whose median deviates from
        # its neighbourhood, not from the global scan median - a smooth flux
        # trend (e.g. the edge-shaped I0 rise of a fine edge scan, or normal
        # mono drift) is not an anomaly; a one-off deviation is (beam
        # recovered at some energies only, SCAN_HEALTH_PLAN.md §3).
        if len(i0_meds) >= 3:
            k = I0_OUTLIER_NEIGHBORS
            for i, (ev, m) in enumerate(i0_meds):
                lo = max(0, i - k)
                hi = min(len(i0_meds), i + k + 1)
                neigh = [mm for j, (_e, mm) in enumerate(i0_meds)
                         if lo <= j < hi and j != i]
                if len(neigh) < 2:
                    continue
                nmed = _median(neigh)
                if nmed <= 0 or m <= 0:
                    continue
                r = m / nmed
                if r > I0_OUTLIER_RATIO or r < 1.0 / I0_OUTLIER_RATIO:
                    findings.append(_finding(
                        "i0_outlier_energy", "warn", ev=ev,
                        median=round(m, 3), neighbor_median=round(nmed, 3),
                        ratio=round(max(r, 1.0 / r), 2)))

    # --- status, valid fraction, usable mask ------------------------------
    status = "ok"
    for f in findings:
        if _SEVERITY[f["severity"]] > _SEVERITY[status]:
            status = f["severity"]

    slots = full = 0
    if dets_union and expected > 0:
        for e in dirs:
            dets = e.get("dets") or {}
            slots += len(dets_union)
            full += sum(1 for d in dets_union if dets.get(d, 0) >= expected)
        valid_fraction = full / slots if slots else 0.0
    else:
        valid_fraction = 0.0

    if kind == "stack":
        # no detector data anywhere: no energy of the stack is usable
        usable = ([] if not dets_union
                  else [e.get("ev") for e in dirs
                        if e.get("ev") not in bad_evs])
        usable_flag = None
    else:
        usable = []
        usable_flag = status not in ("bad", "unreadable")

    summary = _summary(kind, findings, dirs, dets_union, expected,
                       n_truncated, n_empty, n_stopped,
                       len(intended or []), newest, now)

    return {"status": status, "summary": summary,
            "valid_fraction": round(valid_fraction, 4),
            "usable_energies": usable, "usable": usable_flag,
            "expected_rows": expected, "n_detectors": len(dets_union),
            "findings": findings}


def _summary(kind, findings, dirs, dets_union, expected, n_truncated,
             n_empty, n_stopped, n_intended, newest, now) -> str:
    """One-line human summary: what is wrong first, then the shape."""
    parts = []
    codes = {f["code"] for f in findings}
    if "dir_missing" in codes:
        return "scan directory missing on disk"
    if "no_detector_data" in codes:
        parts.append("no SDD detector data")
    if n_stopped:
        parts.append(f"stopped after {len(dirs)} of {n_intended} energies")
    if "still_arriving" in codes:
        for f in findings:
            if f["code"] == "still_arriving":
                parts.append(f"still arriving (last file "
                             f"{_fmt_age(f['detail']['age_seconds'])} ago)")
    if n_empty:
        parts.append(f"{n_empty} energy dirs without data")
    if n_truncated:
        parts.append(f"truncated raster in {n_truncated} of {len(dirs)} "
                     f"energies")
    if "detectors_missing" in codes:
        parts.append("detectors missing in some energies")
    if "detectors_disagree" in codes:
        parts.append("detectors disagree on row counts")
    if "no_i0_file" in codes:
        parts.append("I0 file missing in some energies")
    if "i0_collapse" in codes:
        evs = [f["ev"] for f in findings if f["code"] == "i0_collapse"]
        evs = [e for e in evs if e is not None]
        if evs:
            shown = ", ".join(_fmt_ev(e) for e in evs[:3])
            more = f" (+{len(evs) - 3})" if len(evs) > 3 else ""
            parts.append(f"I0 collapse (beam dump) at {shown}{more}")
        else:
            parts.append("I0 collapse (beam dump)")
    if "i0_level_jump" in codes:
        parts.append("I0 level jumps between energies")
    if "i0_outlier_energy" in codes:
        parts.append("I0 outlier energies")
    if "i0_dark" in codes:
        f = next(f for f in findings if f["code"] == "i0_dark")
        parts.append(f"I0 monitor dark in {f['detail']['n_dark']} of "
                     f"{f['detail']['n_traced']} energies")
    if "i0_unreadable" in codes:
        parts.append("I0 file unreadable in some energies")
    if "ring_loss" in codes:
        parts.append("ring current loss during the scan")
    if "ring_dip" in codes:
        parts.append("ring current dip during the scan")
    if "h5_unreadable" in codes:
        parts.append("h5 metadata unreadable")
    if "energy_list_anomaly" in codes:
        parts.append("energy list inconsistent")
    if "not_marked_complete" in codes:
        parts.append("no clean stop recorded")
    if not parts:
        if kind == "stack":
            parts.append(f"complete: {len(dirs)} energies x "
                         f"{len(dets_union)} detectors")
        else:
            parts.append("complete: single-energy map")
        if expected:
            parts[-1] += f", {expected} px"
    return "; ".join(parts)
