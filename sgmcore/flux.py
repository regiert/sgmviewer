"""Incident-flux reference and normalization primitives for SGM scans.

Pure functions over `loader.Scan` objects and arrays only: no web, no DB, no
globals. The server layer (sgmviewer), the future batch pipeline and the
user-local package all call these same functions - see
sgmviewer/NORMALIZATION_PLAN.md for the design this implements.

Read-only: data directories are never written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter

from . import config, loader

# Known contaminants on the Au I0 mesh: their TEY XAS rides on top of the
# true drain current, so an inline-I0 normalization of a scan stepping across
# these edges would divide the sample's own edge feature back out. C and O
# are chronic (the mesh has not been cleaned for years and sits at a steady
# contaminated state). Positive I0 structure at one of these edges means
# "contaminated"; positive structure elsewhere means "unverified" (a scan
# artifact or an unrecognised contaminant - a person decides). (Scientist,
# 2026-12, refined after a flux-reference scan.)
CONTAMINANT_EDGES = {"C_K": 284.0, "O_K": 543.0}

# Fuzzy name patterns for the non-inline reference measurements. No naming
# convention exists (scientist), so matching is deliberately loose; the user
# always confirms or overrides what is found.
REFERENCE_PATTERNS = {
    # BN name matching must tolerate underscore-delimited tokens ("_BN_",
    # "BN-GMS", "BN3", "163912_BN"): "\bBN\b" never fires there because "_" is
    # a word char, so there is no boundary between it and the B/N. Match BN as
    # a token - not flanked by letters - which also admits a trailing digit
    # ("BN3") but excludes C-B-N-C samples ("CBNC"). "hBN" = hexagonal BN.
    "bn": re.compile(r"boron[ _\-]?nitride|(?<![A-Za-z])h?BN(?![A-Za-z])", re.I),
    "pd": re.compile(r"photo[ _\-]?diode|\bPD\b|AXUV", re.I),     # AXUV100 photodiode at end of beamline
    "carbon_tape": re.compile(r"carbon[ _\-]?tape", re.I),        # routine standard measurement
}


def _sensitivity(scan: loader.Scan, pt: loader.EnergyPoint) -> dict[str, float]:
    """Amplifier A/V per signal; stacks may change the gain from point to point."""
    sens = dict(scan.amplifier_sensitivity)
    for sig, amp in config.MCC_AMPLIFIERS.items():
        idx = pt.amplifier_indices.get(amp)
        if idx is not None and idx in config.SENSITIVITY_A_PER_V:
            sens[sig] = config.SENSITIVITY_A_PER_V[idx]
    return sens


@dataclass
class I0Trace:
    """Gain-corrected I0 (MCC ch1, the Au mesh drain current) of a stack.

    `amps` is the mean per-pixel I0 current at each excitation energy;
    `charge_nc` is the incident-flux charge (amps x dwell, in nC) using the
    same convention as sgmxrf (sum of amps x dwell per map).

    `column` records which MCC column (0-based) the amps were read from;
    `column_detected`/`column_note` say when it was *not* the standard ch1
    wiring and the engine picked a different channel automatically (the UI
    must surface the note - the channel is never switched silently).
    """

    energies: np.ndarray        # excitation energies (eV), ascending
    amps: np.ndarray            # mean I0 current per energy (A), gain-corrected
    dwell_s: float              # dwell per pixel (s); nan when the file does not say
    charge_nc: np.ndarray       # flux charge per energy (nC)
    pixels: np.ndarray | None = None  # per-pixel I0 amps, shape (n_ev, n_pix), when per_pixel
    incomplete: int = 0         # energy points without MCC data (skipped)
    column: int = 0             # MCC column (0-based) the amps were read from
    column_detected: bool = False  # True when auto-detected, not the standard wiring
    column_note: str = ""       # human explanation when not the standard wiring

    def __len__(self) -> int:
        return len(self.energies)


def dwell_per_pixel(scan: loader.Scan, n_pixels: int) -> float:
    """Dwell time per pixel (s) from the map time recorded by the plan; nan when unknown."""
    for key in ("time_per_map", "time"):
        v = scan.plan_args.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return float(v) / n_pixels
    return float("nan")


def scan_i0(scan: loader.Scan, *, per_pixel: bool = False,
            i0_column: int = 0) -> I0Trace:
    """I0 for every energy point of a stack, with per-point amplifier gains applied.

    ``i0_column`` is the MCC column carrying the mesh drain current (0 = ch1,
    the standard wiring). Sessions whose hardware was patched differently
    record I0 on another column; the inventory stores that per scan and
    passes it through instead of assuming ch1.
    """
    if scan.kind != "stack":
        raise ValueError(f"scan_i0 needs a stack, got {scan.kind!r}")
    x, _y = loader.pixel_positions(scan)
    n = len(x)
    dwell = dwell_per_pixel(scan, n)
    pts = [pt for pt in scan.points if pt.mcc_file is not None]
    incomplete = len(scan.points) - len(pts)
    energies, amps, pix = [], [], []
    # parallel reads: GPFS open latency per MCC file (~16 ms) otherwise
    # dominates a stack's first analysis, paid serially per energy point
    for pt, mcc in zip(pts, loader.read_mcc_many([pt.mcc_file for pt in pts])):
        sens = _sensitivity(scan, pt)
        i0 = mcc[: min(n, len(mcc))][:, i0_column] * sens.get("I0", 1.0)
        energies.append(pt.energy)
        amps.append(float(np.mean(i0)))
        if per_pixel:
            pix.append(i0)
    order = np.argsort(np.asarray(energies, float)) if energies else np.array([], int)
    amps_arr = np.asarray(amps, float)[order]
    pix_arr = np.stack(pix, axis=0)[order] if per_pixel and pix else None
    return I0Trace(
        energies=np.asarray(energies, float)[order],
        amps=amps_arr,
        dwell_s=dwell,
        charge_nc=amps_arr * dwell * 1e9,
        pixels=pix_arr,
        incomplete=incomplete,
        column=int(i0_column),
    )


# --------------------------------------------------------------------------- #
# I0 channel detection: which MCC column carries the mesh drain current
# --------------------------------------------------------------------------- #

def _col_is_structured(col: np.ndarray) -> bool:
    """Flux-monitor character: smooth and varying.

    Unconnected SR570 inputs sit on the negative rail (~-10.2 V, constant)
    or are flat; a dead-but-connected monitor is flat *noise* (point-to-point
    jumps as large as the signal). Both fail the roughness test, so neither
    is mistaken for structure. A healthy monitor is smooth on the scale of
    the scan - drift plus at most an edge step - so std(diff)/std stays well
    below the noise value (~1.4 for white noise). No absolute-amplitude or
    relative-variation cut: a monitor with a flat-but-stable beam is still
    perfectly usable as I0, and real edge steps are small compared to the
    baseline.
    """
    if len(col) < 8:
        return False
    std = float(np.std(col))
    if std <= 1e-6:
        return False                       # constant: floating input
    rough = float(np.std(np.diff(col))) / std
    if rough >= 0.5:
        return False                       # noise-dominated: dead monitor
    return True


def pick_i0_column(energies, volts) -> tuple[int, bool, str]:
    """Pick the MCC column (0-based) carrying the mesh I0 from per-energy
    mean volts; returns (column, detected, note).

    Tool-level rule, no project assumptions: ch1 (the standard wiring) when
    it shows flux-like structure; otherwise the best candidate among the
    remaining columns - positive mean first (analog inputs read positive on
    flux), then the largest relative variation - flagged ``detected`` so the
    UI asks for confirmation. When nothing is structured, ch1 is kept and a
    note says the recorded I0 may be dead.
    """
    e = np.asarray(energies, float)
    v = np.asarray(volts, float)
    if e.size < 8 or v.ndim != 2 or v.shape[1] == 0:
        return 0, False, "too few energy points to detect the I0 channel - ch1 assumed"
    structured = [c for c in range(v.shape[1]) if _col_is_structured(v[:, c])]
    if 0 in structured:
        return 0, False, ""
    cands = [c for c in structured if c != 0]
    if not cands:
        return 0, False, ("no MCC channel shows flux-like structure; ch1 kept - "
                          "the recorded I0 may be dead (see the verdict)")

    def _score(c):
        med = float(np.median(v[:, c]))
        return (1 if med > 0 else 0,
                float(np.std(v[:, c])) / max(abs(med), 1e-9))

    best = max(cands, key=_score)
    note = (f"ch1 shows no flux structure - I0 auto-read from ch{best + 1}; "
            "confirm the wiring with the channel picker")
    if len(cands) > 1:
        note += " (candidates: " + ", ".join(f"ch{c + 1}" for c in cands) + ")"
    return best, True, note


def scan_i0_auto(scan: loader.Scan, *, per_pixel: bool = False,
                 i0_column: int | None = None) -> I0Trace:
    """I0 extraction that detects the MCC column when none is given.

    ``i0_column`` (0-based) wins when provided - the inventory stores an
    explicit per-scan choice there. Otherwise the scan's own MCC frames are
    characterised (one read pass) and ``pick_i0_column`` decides; the note
    travels on the trace so callers can surface it instead of switching
    channels silently.
    """
    if scan.kind != "stack":
        raise ValueError(f"scan_i0_auto needs a stack, got {scan.kind!r}")
    if i0_column is not None or per_pixel:
        # Explicit choice, or per-pixel output: plain extraction without the
        # detection pass (callers that need both do detection themselves).
        return scan_i0(scan, per_pixel=per_pixel, i0_column=i0_column or 0)
    x, _y = loader.pixel_positions(scan)
    n = len(x)
    dwell = dwell_per_pixel(scan, n)
    pts = [pt for pt in scan.points if pt.mcc_file is not None]
    incomplete = len(scan.points) - len(pts)
    energies, rows, sens_i0 = [], [], []
    for pt, mcc in zip(pts, loader.read_mcc_many([pt.mcc_file for pt in pts])):
        rows.append(mcc[: min(n, len(mcc))].mean(axis=0))
        sens_i0.append(_sensitivity(scan, pt).get("I0", 1.0))
        energies.append(pt.energy)
    if not energies:
        return I0Trace(energies=np.array([]), amps=np.array([]), dwell_s=dwell,
                       charge_nc=np.array([]), incomplete=incomplete)
    order = np.argsort(np.asarray(energies, float))
    e = np.asarray(energies, float)[order]
    volts = np.stack(rows, axis=0)[order]
    sens = np.asarray(sens_i0, float)[order]
    col, detected, note = pick_i0_column(e, volts)
    amps = volts[:, col] * sens
    return I0Trace(
        energies=e,
        amps=amps,
        dwell_s=dwell,
        charge_nc=amps * dwell * 1e9,
        incomplete=incomplete,
        column=col,
        column_detected=detected,
        column_note=note,
    )


@dataclass
class Feature:
    """A structure in the I0 trace relative to its smooth baseline."""

    kind: str                   # "positive" (mesh TEY = contamination) | "negative" (optics attenuation)
    ev_center: float
    ev_range: tuple[float, float]
    amplitude: float            # relative deviation from the baseline
    sigma: float                # significance in units of the trace noise
    edge: str | None = None     # matched CONTAMINANT_EDGES label, when the feature sits on one


@dataclass
class Verdict:
    """Per-scan I0 quality decision (all-or-nothing, per the scientist)."""

    state: str                  # "good" | "contaminated" | "unverified"
    reason: str
    noise_rel: float = 0.0      # relative noise: MAD-based sigma of the baseline residuals
    features: list = field(default_factory=list)
    edges_in_range: list = field(default_factory=list)  # contaminant edges inside the scan window


def _run_features(energies: np.ndarray, resid: np.ndarray, thr: float, kind: str) -> list[Feature]:
    """Contiguous runs where sign*resid > thr (one-point gaps bridged); runs of <2 points ignored."""
    sign = 1.0 if kind == "positive" else -1.0
    mask = sign * resid > thr
    out: list[Feature] = []
    i, n = 0, len(resid)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (mask[j + 1] or (j + 2 < n and mask[j + 2])):
            j += 1
        idx = np.where(mask[i : j + 1])[0] + i
        if len(idx) >= 2:
            w = sign * resid[idx]
            amp = float(w.max())
            out.append(Feature(
                kind,
                float(np.sum(energies[idx] * w) / np.sum(w)),
                (float(energies[idx[0]]), float(energies[idx[-1]])),
                amp,
                amp,  # sigma fixed up by the caller (divided by the noise)
            ))
        i = j + 1
    return out


def _edge_step_features(energies: np.ndarray, amps: np.ndarray,
                        contaminants: dict[str, float], thr: float,
                        min_pts: int = 3) -> list[Feature]:
    """Sustained steps across known contaminant edges.

    Contamination on the mesh shows up as a *step*, not a bump: above the
    edge the contaminant's TEY adds to the drain current and stays high.
    The local median baseline used for bump detection slides up with the
    step, so a step leaves almost no residual - one scan's 10x C-K step
    was read "good" by the run detector alone. So every in-range edge also
    gets a before/after level comparison: post-edge median above pre-edge
    median by more than thr, with the rise sustained (at least 60% of the
    post-edge points stay above the pre-edge level), means the edge sits on
    the mesh current. Localized dips do not move medians, so an optics dip
    near the edge is not misread; a sustained rise for other reasons (flux
    drift) is flagged too - conservative is the right direction here.
    """
    out: list[Feature] = []
    for label, onset in contaminants.items():
        pre = amps[energies <= onset - 3.0]
        post = amps[energies >= onset + 3.0]
        if len(pre) < min_pts or len(post) < min_pts:
            continue
        pre_med = float(np.median(pre))
        if pre_med <= 0:
            continue
        ratio = float(np.median(post)) / pre_med
        if ratio - 1.0 <= thr:
            continue
        if float(np.mean(post > pre_med * (1.0 + thr))) < 0.6:
            continue
        out.append(Feature(
            "positive",
            onset,
            (float(energies[energies <= onset - 3.0].max()),
             float(energies[energies >= onset + 3.0].max())),
            ratio - 1.0,
            ratio - 1.0,  # sigma fixed up by the caller
            edge=label,
        ))
    return out


def _match_edge(feature: Feature, contaminants: dict[str, float]) -> str | None:
    # Mesh TEY features can sit below the nominal onset (pre-edge resonances of
    # the contaminant chemistry); a +-15 eV window labels them with the edge.
    for label, onset in contaminants.items():
        if feature.ev_range[0] - 15.0 <= onset <= feature.ev_range[1] + 15.0:
            return label
    return None


def i0_verdict(trace: I0Trace, *, contaminants: dict[str, float] | None = None,
               sigma_min: float = 4.0, prominence_min: float = 0.02,
               window_fraction: float = 0.25) -> Verdict:
    """Quality check for inline-I0 normalization of one scan.

    The mesh's own TEY response appears as *positive* structure in I0 at the
    contaminant's absorption edge: the monitor then no longer tracks the
    incident flux, so the scan must not be normalized with it. *Negative*
    structure is a real flux decrease (beamline optics absorption) that the
    mesh legitimately tracks: valid, reported but tolerated.

    Verdict rules (scientist, 2026-12-14, after a flux-reference scan):
    positive structure at a *known* contaminant edge -> "contaminated";
    positive structure at an unknown energy -> "unverified" (often a
    scan-start settling artifact, or an unrecognised contaminant - only a
    person can tell); otherwise "good". The check is per scan, all-or-nothing.
    """
    contaminants = CONTAMINANT_EDGES if contaminants is None else contaminants
    e, a = trace.energies, trace.amps
    if len(e) < 8 or not np.all(np.isfinite(a)) or np.any(a <= 0):
        return Verdict("unverified", "trace too short, or I0 currents non-positive / non-finite")
    w = max(int(window_fraction * len(e)) | 1, 9)
    baseline = median_filter(a, size=w, mode="nearest")
    resid = a / baseline - 1.0
    # MAD-based relative noise, floored: some traces are smooth to <0.01%,
    # which would make sigma meaningless (and the display absurd).
    noise = max(1.4826 * float(np.median(np.abs(resid - np.median(resid)))), 1e-4)
    thr = max(sigma_min * noise, prominence_min)
    features = (_run_features(e, resid, thr, "positive")
                + _run_features(e, resid, thr, "negative")
                + _edge_step_features(e, a, contaminants, thr))
    for f in features:
        f.sigma = float(f.amplitude / noise)
        if f.kind == "positive":
            f.edge = _match_edge(f, contaminants)
    edges = sorted(k for k, ev in contaminants.items() if e.min() - 5.0 <= ev <= e.max() + 5.0)
    pos_known = [f for f in features if f.kind == "positive" and f.edge]
    pos_unknown = [f for f in features if f.kind == "positive" and not f.edge]
    neg = [f for f in features if f.kind == "negative"]
    if pos_known:
        why = "; ".join(
            f"{f.edge} near {f.ev_center:.1f} eV "
            f"(+{f.amplitude * 100:.1f}%, {f.sigma:.0f} sigma)" for f in pos_known)
        return Verdict("contaminated", f"positive (TEY-like) structure at a known "
                       f"contaminant edge: {why}", noise, features, edges)
    if pos_unknown:
        # Positive structure away from any known contaminant edge is not proof
        # of contamination - it is often a scan-start settling artifact (the
        # first energies sit below the plateau before the monitor stabilises,
        # e.g. a flux-reference scan) or an unrecognised contaminant. Only a
        # person can tell, so the verdict is "unverified", never "contaminated".
        why = "; ".join(
            f"near {f.ev_center:.1f} eV (+{f.amplitude * 100:.1f}%, {f.sigma:.0f} sigma)"
            for f in pos_unknown)
        return Verdict("unverified", f"positive structure not at a known contaminant "
                       f"edge (settling artifact or unrecognised contaminant - review): "
                       f"{why}", noise, features, edges)
    if neg:
        why = "; ".join(f"dip near {f.ev_center:.1f} eV ({f.amplitude * 100:.1f}%)" for f in neg)
        return Verdict("good", f"clean apart from negative dips (beamline optics absorption, "
                       f"valid flux tracking): {why}", noise, features, edges)
    return Verdict("good", "no structure above noise", noise, features, edges)


@dataclass
class ReferenceMatch:
    """A scan whose name matches a non-inline reference pattern."""

    kind: str                   # "bn" | "pd" | "carbon_tape"
    scan: loader.Scan


def classify_scan(scan: loader.Scan) -> str | None:
    """Reference kind suggested by the scan name, or None."""
    for kind, pat in REFERENCE_PATTERNS.items():
        if pat.search(scan.name):
            return kind
    return None


def find_references(scans) -> list[ReferenceMatch]:
    """All reference-classified scans of an iterable of scans."""
    return [ReferenceMatch(kind, s) for s in scans if (kind := classify_scan(s)) is not None]


@dataclass
class ReferencePair:
    """A reference matched to a target scan: when and how well it can serve it."""

    kind: str
    scan: loader.Scan
    offset_h: float | None      # reference start minus target start (hours); None when unknown
    overlap_ev: float | None    # width in eV of the shared energy range (None when either is unknown)


def pair_reference(target: loader.Scan, ref: ReferenceMatch) -> ReferencePair:
    """Time offset and energy-coverage overlap of `ref` against `target`.

    Validity in time is days-to-weeks and is judged by the user (the page
    asks them to attest that the optics have not been adjusted); this only
    reports the facts.
    """
    dt = None
    if target.start_time is not None and ref.scan.start_time is not None:
        dt = (ref.scan.start_time - target.start_time).total_seconds() / 3600.0
    te, re_ = np.asarray(target.energies, float), np.asarray(ref.scan.energies, float)
    overlap = None
    if te.size and re_.size:
        lo, hi = max(float(te.min()), float(re_.min())), min(float(te.max()), float(re_.max()))
        overlap = max(0.0, hi - lo)
    return ReferencePair(ref.kind, ref.scan, dt, overlap)


def edge_step_norm(energies, signal, pre_ev, post_ev) -> np.ndarray:
    """Unitless XAS normalization: pre-edge (first several eV) -> 0, post-edge -> 1.

    mu(E) = (S(E) - mean(pre)) / (mean(post) - mean(pre)); the windows are
    (lo, hi) energy ranges. Apply *after* flux normalization for edge scans.
    Raises when a window holds fewer than two points or the edge step is not
    positive (no monotonic edge in the windows).
    """
    energies = np.asarray(energies, float)
    signal = np.asarray(signal, float)
    pre = signal[(energies >= pre_ev[0]) & (energies <= pre_ev[1])]
    post = signal[(energies >= post_ev[0]) & (energies <= post_ev[1])]
    if pre.size < 2 or post.size < 2:
        raise ValueError("pre/post windows must each contain at least two energies")
    mu0, mu1 = float(np.mean(pre)), float(np.mean(post))
    if mu1 <= mu0:
        raise ValueError(f"post-edge level ({mu1:.6g}) is not above pre-edge ({mu0:.6g})")
    return (signal - mu0) / (mu1 - mu0)


def invert_signal(signal) -> np.ndarray:
    """1/x of a detector signal - the IPFY display transform.

    Positive values invert; non-positive values become NaN so the gap
    survives flux division and the edge-step windows (inverting through
    zero would explode). Pure transform: the caller decides where in the
    pipeline it applies - IPFY inverts the *raw* sums before normalizing,
    never an already-normalized curve."""
    s = np.asarray(signal, float)
    inv = np.full(s.shape, np.nan)
    ok = np.isfinite(s) & (s > 0)
    inv[ok] = 1.0 / s[ok]
    return inv


def apply_flux(flux, data) -> np.ndarray:
    """Divide data by the flux curve F(E); `flux` must broadcast along the energy axis."""
    return np.asarray(data, float) / np.asarray(flux, float)


# --------------------------------------------------------------------------- #
# F(E) extraction: the flux curve of a scan (inline I0 or a reference detector)
# --------------------------------------------------------------------------- #

#: suggested B PFY window for BN flux references: the scientist's "ROI ~200 eV"
#: (B K-alpha is 183.4 eV); always user-adjustable on the page.
DEFAULT_BN_ROI_EV = (170.0, 230.0)


@dataclass
class FluxCurve:
    """Incident-flux curve F(E) of one scan: shape plus drift, relative.

    For ``i0_inline`` the flux is the I0 charge per energy (nC); for a
    reference detector it is the ROI count *rate* per pixel per second on
    that detector. Units differ by method and are never mixed within a
    product; XAS products are edge-step-normalised afterwards, so the
    absolute anchor does not matter (NORMALIZATION_PLAN.md §3).
    """

    energies: np.ndarray      # excitation energies (eV), ascending
    flux: np.ndarray          # F(E), same length as energies
    method: str               # i0_inline | bn_bpfy | pd_axuv100 | reference | none
    dwell_s: float = float("nan")
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.energies)


def roi_channels(profile, ev_lo: float, ev_hi: float) -> tuple[int, int]:
    """eV window -> integer channel ROI [lo, hi) via the detector calibration
    (same convention as the viewer's ev_roi_channels)."""
    lo = int(np.floor(float(np.min(profile.channel_of(ev_lo)))))
    hi = int(np.ceil(float(np.max(profile.channel_of(ev_hi))))) + 1
    return (max(0, min(lo, 255)), max(0, min(hi, 256)))


def _roi_sum(arr: np.ndarray, lo: int, hi: int, bg: int = 0) -> np.ndarray:
    """Counts in channels [lo, hi) per spectrum, minus a flat background from
    ``bg`` channels on each side (sgmxrf.pixelmaps.roi_counts convention)."""
    n = arr.shape[1]
    lo = max(0, min(lo, n))
    hi = max(lo, min(hi, n))
    peak = arr[:, lo:hi].sum(axis=1, dtype=np.float64)
    if bg > 0 and hi > lo:
        left = arr[:, max(0, lo - bg):lo]
        right = arr[:, hi:min(n, hi + bg)]
        parts = [p.mean(axis=1, dtype=np.float64)
                 for p in (left, right) if p.shape[1]]
        if parts:
            peak -= np.mean(parts, axis=0) * (hi - lo)
    return peak


def reference_flux_scan(scan: loader.Scan, detector: str, roi_ev: tuple[float, float],
                        *, bg: int = 0, ev_window: tuple[float, float] | None = None
                        ) -> FluxCurve:
    """F(E) of a reference stack: per-energy ROI count rate on one detector.

    ``detector`` is the *file label* (sdd1..sdd4 - labels are detector
    identities); the eV->channel conversion uses that label's calibrated
    profile for the scan's acquisition date (epoch system, sgmcore.tracking).
    The rate is counts per pixel per second, so reference and target scans
    with different dwells remain comparable. Never raises on a missing
    energy point - it is skipped and reported in ``meta["skipped"]``.
    """
    from . import tracking  # local import: keeps module import light
    if scan.kind != "stack":
        raise ValueError(f"reference_flux_scan needs a stack, got {scan.kind!r}")
    if roi_ev is None or not (roi_ev[1] > roi_ev[0]):
        raise ValueError("a reference extraction needs an eV window (roi_ev)")
    profile, characterized = tracking.profile_for(detector, scan.acquired)
    lo, hi = roi_channels(profile, *roi_ev)
    if hi <= lo:
        raise ValueError(f"ROI {roi_ev} eV is empty on {detector} "
                         f"(channels [{lo}, {hi}))")
    try:
        x, _y = loader.pixel_positions(scan)
        n_pix = max(len(x), 1)
    except Exception:
        n_pix = 1
    dwell = dwell_per_pixel(scan, n_pix)
    energies, rates = [], []
    skipped = 0
    for pt in scan.points:
        if ev_window is not None and not (ev_window[0] - 1e-6 <= pt.energy <= ev_window[1] + 1e-6):
            continue
        f = pt.sdd_files.get(detector)
        if f is None:
            skipped += 1
            continue
        arr = loader.read_sdd(f)
        counts = _roi_sum(arr, lo, hi, bg=bg)
        rate = float(counts.mean()) / dwell if np.isfinite(dwell) and dwell > 0 \
            else float(counts.mean())
        energies.append(pt.energy)
        rates.append(rate)
    if not energies:
        raise ValueError(f"no usable energies for detector {detector} in {scan.name}")
    order = np.argsort(np.asarray(energies, float))
    e = np.asarray(energies, float)[order]
    f_arr = np.asarray(rates, float)[order]
    return FluxCurve(
        energies=e, flux=f_arr, method="reference", dwell_s=dwell,
        meta={"detector": detector, "roi_ev": list(roi_ev), "bg": bg,
              "epoch": profile.epoch, "characterized": characterized,
              "ref_scan": scan.name, "skipped": skipped,
              "counts_per_pixel_s": True},
    )


def i0_flux_scan(scan: loader.Scan) -> FluxCurve:
    """F(E) of a stack from its own inline I0 monitor (method i0_inline)."""
    tr = scan_i0(scan)
    return FluxCurve(energies=tr.energies, flux=tr.charge_nc, method="i0_inline",
                     dwell_s=tr.dwell_s,
                     meta={"source": "MCC ch1 (Au mesh drain current)",
                           "incomplete": tr.incomplete})


def mcc_channel_traces(scan: loader.Scan) -> tuple[np.ndarray, np.ndarray]:
    """Mean volts of every MCC channel at each excitation energy.

    Returns (energies, volts) with volts shaped (n_ev, 8). Unconnected
    channels come back pinned at their preamp rail (e.g. -10.21 V).
    """
    if scan.kind != "stack":
        raise ValueError(f"mcc_channel_traces needs a stack, got {scan.kind!r}")
    x, _y = loader.pixel_positions(scan)
    n = len(x)
    energies, rows = [], []
    pts = [pt for pt in scan.points if pt.mcc_file is not None]
    for pt, mcc in zip(pts, loader.read_mcc_many([pt.mcc_file for pt in pts])):
        rows.append(mcc[: min(n, len(mcc))].mean(axis=0))
        energies.append(pt.energy)
    order = np.argsort(np.asarray(energies, float)) if energies else np.array([], int)
    return (np.asarray(energies, float)[order],
            np.stack(rows, axis=0)[order] if rows else np.zeros((0, 8)))


#: an SR570 input sitting on its negative rail reads about -10.2 V; treat
#: anything within this many volts of the rail as "not connected".
_MCC_RAIL_V = -10.0


def flux_channel_report(scan: loader.Scan) -> list[dict]:
    """Per-MCC-channel diagnosis for picking the incident-flux (PD) wiring.

    The photodiode cable has historically been plugged into different MCC
    inputs by different people (scientist, 2026-12), so no channel index is
    trusted: this reports, per channel, whether it is connected at all, how
    much it varies, and how strongly it tracks the I0 channel (both measure
    the incident flux, so a working PD correlates with I0 away from
    contamination edges). The page shows this and the user confirms; the
    engine never guesses silently.
    """
    e, v = mcc_channel_traces(scan)
    if len(e) < 3:
        return []
    i0 = v[:, config.MCC_COLUMNS["I0"]]
    out = []
    for ch in range(config.MCC_NUM_COLUMNS):
        col = v[:, ch]
        std = float(np.std(col))
        pinned = bool(std < 1e-6 or np.all(np.abs(col - _MCC_RAIL_V) < 0.5))
        rng = (float(col.min()), float(col.max()))
        corr = None
        if not pinned and np.std(i0) > 0:
            with np.errstate(invalid="ignore"):
                corr = float(np.corrcoef(col, i0)[0, 1])
            if not np.isfinite(corr):
                corr = None
        out.append({"channel": ch + 1,             # 1-based, as labelled ch1..ch8
                    "pinned": pinned,
                    "std_v": std,
                    "rel_range": (rng[1] - rng[0]) / max(abs(float(np.mean(col))), 1e-12),
                    "corr_i0": corr,
                    "mean_v": float(np.mean(col))})
    return out


def scan_flux_channel(scan: loader.Scan, channel: int, *,
                      method: str = "pd_axuv100",
                      i0_column: int | None = None) -> FluxCurve:
    """F(E) from one MCC channel (1-based index), amplifier gains applied.

    The channel's volts become amps with the scan's amplifier sensitivity
    (per-point overrides included, same as I0), then charge = amps x dwell -
    the same convention as the I0 trace, so products are comparable.

    ``i0_column`` (0-based): when given, the gain follows the channel's role
    (:func:`channel_gain_key` - I0 amp on the I0 column, TEY amp on the
    standard TEY column, PD amp elsewhere). When None (default) every
    channel keeps the historical PD gain.
    """
    if not 1 <= channel <= config.MCC_NUM_COLUMNS:
        raise ValueError(f"channel must be 1..{config.MCC_NUM_COLUMNS}, got {channel}")
    col = channel - 1
    sens_key = "PD" if i0_column is None else channel_gain_key(channel, i0_column)
    x, _y = loader.pixel_positions(scan)
    n = len(x)
    dwell = dwell_per_pixel(scan, n)
    pts = [pt for pt in scan.points if pt.mcc_file is not None]
    energies, charges = [], []
    for pt, mcc in zip(pts, loader.read_mcc_many([pt.mcc_file for pt in pts])):
        volts = float(np.mean(mcc[: min(n, len(mcc)), col]))
        sens = _sensitivity(scan, pt).get(sens_key, 1.0)
        energies.append(pt.energy)
        charges.append(volts * sens * dwell * 1e9)
    if not energies:
        raise ValueError(f"no MCC data in {scan.name}")
    order = np.argsort(np.asarray(energies, float))
    return FluxCurve(
        energies=np.asarray(energies, float)[order],
        flux=np.asarray(charges, float)[order],
        method=method, dwell_s=dwell,
        meta={"source": f"MCC ch{channel}",
              "gain": f"{sens_key} Amplifier (per-point)",
              "signed": bool(np.any(np.asarray(charges) < 0))},
    )



def resample_flux(curve: FluxCurve, energies) -> np.ndarray:
    """F(E) of `curve` evaluated on `energies` (linear interpolation).

    Energies outside the reference coverage come back NaN - a reference can
    only normalise the range it actually measured (the pairing report shows
    the overlap; the page refuses to commit a product with NaNs).
    """
    e = np.asarray(energies, float)
    if curve.energies.size < 2:
        return np.full(e.shape, np.nan)
    out = np.interp(e, curve.energies, curve.flux,
                    left=np.nan, right=np.nan)
    return out


def bn_xs_correction():
    """Callable E -> multiplier removing BN's own absorption variation, so
    the B PFY rate tracks the incident flux alone.

    The B PFY yield is proportional to the incident flux times BN's total
    absorption at the excitation energy; across the C K edge (275-320 eV)
    that absorption falls ~1.4x, which would otherwise be divided back out
    of the sample's spectrum. The multiplier is 1/mu(BN, E) from xraydb
    (Elam tables; they carry a known ~reliability caveat below 500 eV -
    recorded in the product meta, scientist to review).
    """
    import xraydb  # noqa: F401  (deliberately late: optional dependency)

    def correction(energies):
        import warnings
        e = np.asarray(energies, float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Elam <500 eV caveat, noted in meta
            mu = np.asarray(xraydb.material_mu("BN", e), float)
        mu = np.where(np.isfinite(mu) & (mu > 0), mu, np.nan)
        return 1.0 / mu

    return correction


def flux_curve(target: loader.Scan, method: str, *,
               reference: loader.Scan | None = None,
               detector: str | None = None,
               roi_ev: tuple[float, float] | None = None,
               bg: int = 0,
               channel: int = 4,
               ev_window: tuple[float, float] | None = None,
               xs_correction: object | None = None) -> FluxCurve:
    """F(E) of `target` under a method tag, dispatching on `method`.

    ``i0_inline`` uses the target's own I0. ``pd_axuv100`` uses a photodiode
    MCC channel - the target's own by default (ch4, the current default
    wiring; confirm with flux_channel_report, the wiring has moved
    historically), or the paired reference scan's channel when given.
    ``bn_bpfy`` / ``reference`` extract a detector ROI rate from `reference`
    (BN defaults its ROI to DEFAULT_BN_ROI_EV and applies the B-absorption
    cross-section correction unless xs_correction=False). ``none`` returns a
    flat unit curve. Reference results are resampled onto the target's
    energy grid (NaN outside reference coverage), provenance in ``meta``.
    """
    method = (method or "none").lower()
    if method == "none":
        return FluxCurve(np.asarray(target.energies, float),
                         np.ones(len(target.energies)), "none")
    if method == "i0_inline":
        curve = i0_flux_scan(target)
        curve.meta["target_scan"] = target.name
        # energy points without MCC are skipped by scan_i0; resample onto the
        # full target grid so the product aligns point-for-point with the XAS data
        te = np.asarray(target.energies, float)
        curve.energies, curve.flux = te, resample_flux(curve, te)
        return curve
    if method == "pd_axuv100":
        src = reference if reference is not None else target
        curve = scan_flux_channel(src, channel)
        curve.meta["target_scan"] = target.name
        te = np.asarray(target.energies, float)
        if src is not target:
            curve.meta["ref_scan"] = src.name
            curve.energies, curve.flux = te, resample_flux(curve, te)
            curve.meta["resampled"] = True
        return curve
    if method not in ("bn_bpfy", "reference"):
        raise ValueError(f"unknown flux method {method!r}")
    if reference is None:
        raise ValueError(f"method {method!r} needs a reference scan")
    if method == "bn_bpfy" and roi_ev is None:
        roi_ev = DEFAULT_BN_ROI_EV
    if detector is None or roi_ev is None:
        raise ValueError(f"method {method!r} needs detector and roi_ev")
    curve = reference_flux_scan(reference, detector, roi_ev, bg=bg, ev_window=ev_window)
    curve.method = method
    if method == "bn_bpfy" and xs_correction is not False:
        # BN's own B absorption varies across the C K edge, so the raw B PFY
        # rate is not proportional to the incident flux alone (scientist).
        try:
            corr = bn_xs_correction() if xs_correction is None else xs_correction
            curve.flux = curve.flux * np.asarray(corr(curve.energies), float)
            curve.meta["xs_correction"] = "BN total mu, xraydb (Elam; <500 eV caveat)"
        except ImportError:
            curve.meta["xs_correction"] = "unavailable: xraydb not installed"
    elif xs_correction is not None and xs_correction is not False:
        curve.flux = curve.flux * np.asarray(xs_correction(curve.energies), float)
        curve.meta["xs_correction"] = True
    te = np.asarray(target.energies, float)
    curve.meta.update({"target_scan": target.name,
                       "resampled": bool(curve.energies.size != te.size
                                         or not np.allclose(curve.energies, te))})
    curve.energies, curve.flux = te, resample_flux(curve, te)
    return curve


# --------------------------------------------------------------------------- #
# Off-line I0: approved F(E) curves built from a scan's own non-inline traces
# --------------------------------------------------------------------------- #

#: Conversion presets for "Create Off-line I0": the raw trace is not flux,
#: the preset is the server-side conversion that makes it proportional to
#: the incident flux. Saving an entry IS the approval - the curve is built
#: once, stored immutable, and listed for every project.
OFFLINE_CONVERSIONS = ("as_is", "bn_bpfy", "pd_responsivity")


def channel_gain_key(channel: int, i0_column: int = 0) -> str:
    """Which amplifier's gain turns one MCC channel's volts into amps.

    The I0 amp on the (resolved) I0 column, the TEY amp on the standard TEY
    column, the PD amp elsewhere - the photodiode carries the flux-monitor
    role, and its wiring has moved between MCC inputs historically, so no
    channel beyond the I0 override is trusted for anything more.
    """
    col = channel - 1
    if col == i0_column:
        return "I0"
    if col == config.MCC_COLUMNS["TEY"]:
        return "TEY"
    return "PD"


def mcc_channel_gains(scan: loader.Scan, channel: int, *,
                      i0_column: int = 0) -> np.ndarray:
    """Per-energy-point amplifier sensitivity (A/V) of one MCC channel.

    Ordered exactly like :func:`mcc_channel_traces` (same points, same
    energy sort), so ``volts * gains * dwell * 1e9`` gives charge nC - the
    conversion the ``pd_responsivity`` preset applies.
    """
    if not 1 <= channel <= config.MCC_NUM_COLUMNS:
        raise ValueError(f"channel must be 1..{config.MCC_NUM_COLUMNS}, got {channel}")
    key = channel_gain_key(channel, i0_column)
    pts = [pt for pt in scan.points if pt.mcc_file is not None]
    rows = [(pt.energy, _sensitivity(scan, pt).get(key, 1.0)) for pt in pts]
    rows.sort(key=lambda r: r[0])
    return np.asarray([r[1] for r in rows], float)


def build_offline_i0(trace: FluxCurve, energies, conversion: dict) -> FluxCurve:
    """Convert one raw trace into an off-line incident-flux curve F(E).

    The trace carries raw values - volts for an MCC channel, counts/pixel/s
    for a detector ROI, nC for an I0 trace - and the conversion preset makes
    them proportional to the incident flux:

    ``as_is``            the values already track flux (charges, rates);
    ``bn_bpfy``          B PFY rate x 1/mu(BN, E) via xraydb (Elam; raises
                         when xraydb is missing - an approved curve must be
                         what it claims to be, never silently degraded);
    ``pd_responsivity``  volts x responsivity (A/V) x dwell -> nC, the same
                         charge convention as the I0 trace; requires
                         ``gain_a_per_v`` (scalar or per-point array, see
                         :func:`mcc_channel_gains`) and a finite positive
                         dwell (looked up in ``conversion["dwell_s"]``, the
                         trace meta, then the trace itself).

    The result is resampled onto ``energies`` (the target scan's grid);
    energies outside the trace coverage come back NaN - partial coverage is
    allowed and shown, never silently filled: the page displays the gap and
    edge-step normalization works on the covered subset.
    """
    preset = str(conversion.get("preset") or "as_is").lower()
    if preset not in OFFLINE_CONVERSIONS:
        raise ValueError(f"unknown offline-I0 conversion {preset!r} "
                         f"(expected one of {list(OFFLINE_CONVERSIONS)})")
    trace_e = np.asarray(trace.energies, float)
    vals = np.asarray(trace.flux, float)
    if vals.size == 0 or vals.shape != trace_e.shape:
        raise ValueError("offline-I0 trace is empty")
    if trace_e.size < 2:
        raise ValueError("offline-I0 trace needs at least two energies")
    meta = {"conversion": preset, "trace_method": trace.method,
            "trace_meta": dict(trace.meta or {})}
    if preset == "as_is":
        out = vals
    elif preset == "bn_bpfy":
        try:
            corr = bn_xs_correction()
        except ImportError as exc:
            raise ValueError("bn_bpfy conversion needs xraydb "
                             "(pip install xraydb)") from exc
        out = vals * np.asarray(corr(trace_e), float)
        meta["xs_correction"] = "BN total mu, xraydb (Elam; <500 eV caveat)"
    else:  # pd_responsivity
        gain = conversion.get("gain_a_per_v")
        if gain is None:
            raise ValueError("pd_responsivity needs gain_a_per_v "
                             "(amplifier sensitivity, A/V)")
        gain_arr = np.asarray(gain, float)
        if gain_arr.shape not in ((), vals.shape):
            raise ValueError("gain_a_per_v must be a scalar or match the "
                             "trace length")
        dwell = None
        for cand in (conversion.get("dwell_s"),
                     (trace.meta or {}).get("dwell_s"), trace.dwell_s):
            try:
                dwell = float(cand)
            except (TypeError, ValueError):
                dwell = None
                continue
            if np.isfinite(dwell):
                break
            dwell = None
        if dwell is None or dwell <= 0:
            raise ValueError("pd_responsivity needs a finite positive dwell "
                             "time (conversion dwell_s, trace meta or the "
                             "trace itself)")
        out = vals * gain_arr * float(dwell) * 1e9   # volts -> amps -> nC
        meta["dwell_s"] = float(dwell)
    src = FluxCurve(energies=trace_e, flux=out, method="offline_i0",
                    dwell_s=trace.dwell_s, meta=meta)
    te = np.asarray(energies, float)
    src.energies, src.flux = te, resample_flux(src, te)
    return src