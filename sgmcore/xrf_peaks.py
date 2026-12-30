"""Peak finding and element assignment for XRF spectra (sgmcore.xrf_peaks).

Every significant peak must come back assigned to an element line, to
scatter (elastic at k x E_exc, or Compton) or explicitly as "unassigned".
Assignment is a weighted NNLS over the detector's own line shapes, with a
per-line penalty that keeps weak, redundant lines out unless the data
demand them; the winner per line is the element whose line explains it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import SDD_NUM_CHANNELS
from .detectors import CHANNELS, DetectorProfile
from .xrf import LINES, design_matrix

# --------------------------------------------------------------------------- #
# line library with relative intensities
#
# K-alpha = 1.0 by definition. K-beta and the L family are relative to the
# K-alpha of the same element (K-beta/K-alpha ~ 0.13 for light elements,
# L-alpha/L-alpha(K) ~ 0.2 for 3d metals). Values are the standard weak-line
# ratios used for a first-pass assignment; they set which lines are
# *expected together*, not fitted intensities.
# --------------------------------------------------------------------------- #

#: element -> {line: (energy eV, relative intensity)}
ELEMENT_LINES: dict[str, dict[str, tuple[float, float]]] = {
    "C":  {"K":  {"Ka": (277.0, 1.0), "Kb": (284.0, 0.06)}},
    "N":  {"K":  {"Ka": (392.4, 1.0), "Kb": (400.0, 0.05)}},
    "O":  {"K":  {"Ka": (524.9, 1.0), "Kb": (532.0, 0.10)}},
    "F":  {"K":  {"Ka": (676.8, 1.0), "Kb": (688.0, 0.12)}},
    "Na": {"K":  {"Ka": (1041.0, 1.0), "Kb": (1071.1, 0.17)}},
    "Mg": {"K":  {"Ka": (1253.6, 1.0), "Kb": (1253.6, 0.0)}},   # Mg Kb ~ 20 eV away, unresolvable
    "Al": {"K":  {"Ka": (1486.7, 1.0), "Kb": (1493.1, 0.10)}},
    "Si": {"K":  {"Ka": (1739.98, 1.0), "Kb": (1746.6, 0.11)}},
    "P":  {"K":  {"Ka": (2013.7, 1.0), "Kb": (2021.9, 0.11)}},
    "S":  {"K":  {"Ka": (2307.8, 1.0), "Kb": (2317.6, 0.11)}},
    "Cl": {"K":  {"Ka": (2622.28, 1.0), "Kb": (2634.4, 0.12)}},
    "K":  {"K":  {"Ka": (3313.85, 1.0), "Kb": (3329.3, 0.12)}},
    "Ca": {"K":  {"Ka": (3691.68, 1.0), "Kb": (3708.2, 0.12)}},
    "Ti": {"K":  {"Ka": (4510.8, 1.0), "Kb": (4531.6, 0.12)},
          "L":  {"La": (452.2, 0.20), "Lb": (458.3, 0.10)}},
    "V":  {"K":  {"Ka": (4952.2, 1.0), "Kb": (4974.0, 0.13)},
          "L":  {"La": (511.3, 0.15), "Lb": (516.3, 0.08)}},
    "Cr": {"K":  {"Ka": (5414.7, 1.0), "Kb": (5427.9, 0.13)},
          "L":  {"La": (572.8, 0.12), "Lb": (578.2, 0.07)}},
    "Mn": {"K":  {"Ka": (5898.8, 1.0), "Kb": (5914.3, 0.13)},
          "L":  {"La": (637.4, 0.13), "Lb": (645.0, 0.07)}},
    "Fe": {"K":  {"Ka": (6399.9, 1.0), "Kb": (6413.0, 0.13)},
          "L":  {"La": (705.0, 0.25), "Lb": (713.0, 0.12), "Ll": (721.6, 0.05)}},
    "Co": {"K":  {"Ka": (6920.0, 1.0), "Kb": (6933.7, 0.13)},
          "L":  {"La": (776.2, 0.20), "Lb": (785.0, 0.10)}},
    "Ni": {"K":  {"Ka": (7478.2, 1.0), "Kb": (7494.4, 0.13)},
          "L":  {"La": (851.5, 0.18), "Lb": (863.2, 0.09)}},
    "Cu": {"K":  {"Ka": (8047.8, 1.0), "Kb": (8064.6, 0.13)},
          "L":  {"La": (929.7, 0.18), "Lb": (944.2, 0.09)}},
    "Zn": {"K":  {"Ka": (8638.9, 1.0), "Kb": (8654.4, 0.13)},
          "L":  {"La": (1011.7, 0.16), "Lb": (1026.6, 0.08)}},
    "Ga": {"K":  {"Ka": (9251.7, 1.0), "Kb": (9269.0, 0.13)}},
    "As": {"L":  {"La": (1281.9, 1.0), "Lb": (1300.3, 0.5)}},
    "Se": {"K":  {"Ka": (11215.0, 1.0)}},
    "Sr": {"K":  {"Ka": (14165.0, 1.0)}},
    "Y":  {"L":  {"La": (1922.6, 1.0), "Lb": (1942.0, 0.5)}},
    "Zr": {"L":  {"La": (2042.4, 1.0), "Lb": (2066.0, 0.5)}},
    "Mo": {"L":  {"La": (2293.1, 1.0)}},
    "Ag": {"L":  {"La": (2984.3, 1.0)}},
}

#: Compton (incoherent) scattering: energy of a photon scattered through 2θ
#: from the elastic line. Wavelength shift = 0.02426 Å x (1 - cos 2θ).
COMPTON_SHIFT_ANGSTROM = 0.02426


def compton_energy(excitation_ev: float, two_theta_deg: float) -> float:
    """Energy of the Compton-scattered peak at 2θ for excitation E.

    Wavelength shift Δλ = λ_C (1 - cos 2θ) with the Compton wavelength
    λ_C = 0.02426 Å. Because the shift is a fixed amount of wavelength it is a
    tiny fraction at soft-X-ray wavelengths (700 eV -> ~699 eV) and a large
    fraction at hard X-rays (20 keV -> ~19.2 keV).
    """
    import math
    hc = 12398.41984  # eV·Å
    lam = hc / max(excitation_ev, 1e-6)                   # Å
    lam2 = lam + COMPTON_SHIFT_ANGSTROM * (1 - math.cos(math.radians(two_theta_deg)))
    return hc / lam2


def _nnls(A: np.ndarray, b: np.ndarray, R: np.ndarray | None = None
          ) -> tuple[np.ndarray, float]:
    """NNLS of [A; R] x ~ [b; 0] (Tikhonov rows pull amplitudes to zero)."""
    from scipy.optimize import nnls
    if R is None:
        return nnls(A, b)
    A2 = np.vstack([A, R])
    b2 = np.concatenate([b, np.zeros(R.shape[0])])
    return nnls(A2, b2)


def element_lines(excitation_ev: float, *, min_excitation_margin: float = 0.0,
                  orders: tuple[int, ...] = (2, 3)) -> list[dict]:
    """Every candidate line reachable at this excitation.

    A line is reachable directly (E_line < E_exc) or via a higher monochromator
    order k >= 2 (E_line < k x E_exc). Each entry: {"element", "line",
    "energy", "rel", "order"}. The line name is the xrf.LINES spelling when
    the library knows it ("C_Ka"), otherwise "<El>_<family><tag>" ("Fe_KKa",
    "As_LLa"). ``min_excitation_margin`` keeps out lines whose energy sits
    within it of the excitation (the elastic peak's neighbourhood, where the
    response is uncertain).
    """
    from .xrf import LINES as _LIB

    def name_of(el, fam, tag):
        for lib, suffix in (("Ka", "Ka"), ("Kb", "Kb"), ("La", "La"),
                            ("Lb", "Lb"), ("Ll", "Ll")):
            if tag == suffix and f"{el}_{lib}" in _LIB:
                return f"{el}_{lib}"
        return f"{el}_{fam}{tag}"

    out = []
    for el, fams in ELEMENT_LINES.items():
        for fam, lines in fams.items():
            for tag, (energy, rel) in lines.items():
                if rel <= 0:
                    continue
                if energy >= excitation_ev - min_excitation_margin:
                    continue
                out.append({"element": el, "line": name_of(el, fam, tag),
                            "energy": float(energy), "rel": float(rel),
                            "order": 1})
    # higher-order excitation only matters for K lines of elements heavier
    # than the light-element lines already reachable directly
    for el, fams in ELEMENT_LINES.items():
        for fam, lines in fams.items():
            if fam != "K":
                continue
            for tag, (energy, rel) in lines.items():
                if rel <= 0:
                    continue
                for k in orders:
                    if k * excitation_ev > energy >= excitation_ev:
                        out.append({"element": el, "line": name_of(el, fam, tag),
                                    "energy": float(energy),
                                    "rel": float(rel), "order": k})
                        break
    out.sort(key=lambda d: d["energy"])
    return out


# --------------------------------------------------------------------------- #
# peak finding
# --------------------------------------------------------------------------- #

@dataclass
class Peak:
    channel: int
    energy: float
    height: float          # counts above the local background at the top
    area: float            # background-subtracted counts in the peak window
    sigma: float           # height / 1-sigma of the background estimate
    assigned: str = ""     # "C_Ka", "elastic1", "compton", "" = unassigned
    element: str = ""
    role: str = ""         # "line" | "scatter" | ""
    weight: float = 0.0    # share of the peak explained by the assigned name


def estimate_background(counts: np.ndarray, width: int = 24) -> np.ndarray:
    """SNIP continuum background (Statistics-sensitive Non-linear Iterative
    Peak-clipping; Ryan et al. 1988).

    Each point is clipped down towards the chord between its neighbours
    ``width`` channels away, iterated for growing ``width``. Peaks (locally
    convex) are clipped away; a smooth continuum already satisfies
    ``v[i] == chord`` and survives. Unlike a rolling minimum this does not
    latch onto the valley *between* broad, closely spaced SDD peaks (which sit
    far above the true continuum) and so does not tilt the background under a
    peak. Channels with no data (<= 0 or non-finite) count as zero.
    """
    y = np.asarray(counts, dtype=float)
    n = len(y)
    v = np.where(np.isfinite(y) & (y > 0), y, 0.0)
    for p in range(1, width + 1):
        for i in range(p, n - p):
            chord = 0.5 * (v[i - p] + v[i + p])
            if v[i] > chord:
                v[i] = chord
    return v


def find_peaks(counts: np.ndarray, profile: DetectorProfile | None = None,
               *, min_sigma: float = 5.0, min_area_sigma: float = 10.0,
               smooth_ch: int = 1.0, merge_ch: float = 2.0,
               max_peaks: int = 60) -> list[Peak]:
    """Significant peaks of one spectrum: channel, energy, height, area, sigma.

    The spectrum is lightly smoothed (Gaussian, ``smooth_ch`` sigma) before
    detection; significance is the smoothed excess over the SNIP continuum
    background divided by the Poisson noise of that background (sqrt(max(bg,1))
    plus a 1 % floor for calibration/model systematics). Neighbouring maxima
    closer than ``merge_ch`` channels are merged into the stronger one. The
    reported energy is the parabolic vertex through the three samples around
    the maximum, so it is not quantised to the channel grid. Peaks are returned
    strongest-first.
    """
    y = np.asarray(counts, dtype=float)
    n = len(y)
    if n < 8:
        return []
    if smooth_ch > 0:
        k = int(np.ceil(4 * smooth_ch)) | 1
        ker = np.exp(-0.5 * ((np.arange(k) - k // 2) / smooth_ch) ** 2)
        ker /= ker.sum()
        ys = np.convolve(np.nan_to_num(y), ker, mode="same")
    else:
        ys = np.nan_to_num(y)
    bg = estimate_background(y)
    excess = ys - bg
    # Poisson noise of the background plus a fractional floor
    noise = np.sqrt(np.clip(bg, 0.0, None) + 1.0) + 0.01 * np.clip(bg, 0.0, None)
    snr = excess / noise
    # local maxima of the smoothed excess, above threshold
    cand = []
    for i in range(2, n - 2):
        v = snr[i]
        if v < min_sigma:
            continue
        if v >= snr[i - 1] and v >= snr[i + 1] and v > snr[i - 2] and v > snr[i + 2]:
            cand.append(i)
    # merge neighbours within merge_ch channels, keep the strongest
    cand.sort(key=lambda i: -snr[i])
    kept: list[int] = []
    for i in cand:
        if any(abs(i - j) < merge_ch for j in kept):
            continue
        kept.append(i)
    kept.sort()
    peaks: list[Peak] = []
    for i in kept:
        # sub-channel vertex of the peak from a parabola through the three
        # smoothed-excess samples around the maximum. The integer channel alone
        # quantises energies by a whole channel (~10 eV at this gain), which
        # swamps both the marker positions and the cross-detector comparison
        # in calibcheck. Clamped to +-0.75 ch so a noisy shoulder can never
        # fling the estimate into a neighbouring peak.
        if 1 <= i < n - 1:
            y0, y1, y2 = float(snr[i - 1]), float(snr[i]), float(snr[i + 1])
            denom = y0 - 2.0 * y1 + y2
            shift = float(np.clip(0.5 * (y0 - y2) / denom, -0.75, 0.75)) if denom < 0 else 0.0
        else:
            shift = 0.0
        # peak window: +-3 sigma of the detector resolution at this energy,
        # at least +-4 channels
        sig_ch = max(2.0, float(profile.sigma_ch(profile.energy_of(i))) if profile else 4.0)
        w = max(4, int(np.ceil(3 * sig_ch)))
        lo, hi = max(0, i - w), min(n, i + w + 1)
        net = y[lo:hi] - bg[lo:hi]
        # integrate only the positive part of the excess (the peak itself)
        area = float(np.clip(net, 0, None).sum())
        fwhm = 2.355 * sig_ch
        peaks.append(Peak(channel=i,
                          energy=float(profile.energy_of(i + shift)) if profile
                          else float(i + shift),
                          height=float(excess[i]), area=area, sigma=float(snr[i])))
    peaks.sort(key=lambda p: -p.sigma)
    return peaks[:max_peaks]


# --------------------------------------------------------------------------- #
# assignment
# --------------------------------------------------------------------------- #

@dataclass
class Assignment:
    peaks: list[Peak]
    elements: list[dict] = field(default_factory=list)   # [{element, lines, score, z, peaks}]
    scatter: list[dict] = field(default_factory=list)    # [{name, energy, weight}]
    unassigned: list[Peak] = field(default_factory=list)
    design: dict = field(default_factory=dict)
    fit: object = None
    notes: list[str] = field(default_factory=list)

    @property
    def all_peaks_accounted(self) -> bool:
        """Every detected peak is either assigned (line/scatter) or unassigned."""
        assigned = sum(len(e.get("lines", [])) for e in self.elements) \
            + len(self.scatter)
        return assigned + len(self.unassigned) == len(self.peaks)

    def line_z(self) -> dict[str, float]:
        """Significance (peak sigma) per assigned element line, strongest peak
        winning. Empty for scatter-only / unassigned peaks."""
        out: dict[str, float] = {}
        for p in self.peaks:
            if p.role == "line" and p.assigned:
                out[p.assigned] = max(out.get(p.assigned, 0.0), float(p.sigma))
        return out


def _scatter_names(excitation_ev: float, orders: tuple[int, ...],
                   two_theta_deg: float | None = None) -> list[tuple[str, float]]:
    out = [(f"elastic{k}", k * excitation_ev) for k in orders]
    if two_theta_deg is not None:
        out.append(("compton", compton_energy(excitation_ev, two_theta_deg)))
    return out


def scatter_components(excitation_ev: float, orders: tuple[int, ...],
                       two_theta_deg: float | None = None) -> list[tuple[str, float]]:
    """(name, energy) of every scatter component at this excitation: elastic
    at k x E for k in orders, plus the Compton peak at 2θ when given."""
    return [(n, e) for n, e in _scatter_names(excitation_ev, orders, two_theta_deg)
            if e < SDD_NUM_CHANNELS * 20]



def assign_peaks(counts: np.ndarray, excitation_ev: float,
                 profile: DetectorProfile,
                 *, two_theta_deg: float | None = None,
                 min_sigma: float = 5.0, penalty: float = 1.0,
                 floor: float = 0.02,
                 orders: tuple[int, ...] = (1, 2, 3, 4, 5),
                 exclude_lines: tuple[str, ...] = (),
                 max_elements: int = 12,
                 max_line_dist_ev: float = 60.0) -> Assignment:
    """Find the peaks of one spectrum and assign every one of them.

    Model: the detector's own line shapes for every reachable emission line
    (``element_lines``), the elastic peaks at k x E_exc, the Compton peak at
    ``two_theta_deg`` (when given) and the smooth background / noise basis.
    Solved by weighted NNLS; a line's penalty (in units of its 1-sigma) keeps
    a weak, redundant line at zero unless the data demand it.

    ``exclude_lines`` names lines to leave out of the model entirely (e.g. the
    degenerate V_La/Cr_La pair that would otherwise steal O_Ka amplitude).

    Returns an ``Assignment`` whose ``peaks`` carry the winner per peak:
    the model component with the largest share of the counts under that peak.
    A peak whose winning *line* sits more than ``max_line_dist_ev`` from the
    peak is left unassigned - the largest-share winner of a distant, strong
    line's tail is not evidence the peak belongs to that line.
    """
    y = np.asarray(counts, dtype=float)
    from .xrf import LINES as _LIB
    _excl = set(exclude_lines)
    # only lines the design matrix knows how to shape can be candidates
    cand = [c for c in element_lines(excitation_ev, orders=tuple(k for k in orders if k >= 2))
            if c["line"] in _LIB and c["line"] not in _excl]
    scat = scatter_components(excitation_ev, tuple(k for k in orders if k >= 1),
                              two_theta_deg)
    # columns: emission lines, then scatter, then background / noise
    design = design_matrix(profile, excitation_ev, [c["line"] for c in cand],
                           orders=orders, background=True, noise=True)
    # design_matrix drops lines above the detector range; keep the mapping
    names = [c["line"] for c in cand if c["line"] in design]
    colmap = {c["line"]: c for c in cand if c["line"] in design}
    for nm, _e in scat:
        base = nm.rstrip("0123456789")
        k = int(nm[len(base):]) if nm[len(base):].isdigit() else 1
        ch = profile.channel_of(k * excitation_ev)
        if 0 <= ch < SDD_NUM_CHANNELS - 3:
            design[nm] = profile.line_shape(k * excitation_ev)
            names.append(nm)
    if not names:
        # Nothing to fit against at this excitation: every reachable emission
        # line sits above the detector range (design_matrix drops it) and no
        # scatter column lands in the channel window. Solve nothing and report
        # the reason - an empty design would make column_stack([]) raise a raw
        # numpy message that leaked out as an endpoint error.
        peaks = find_peaks(y, profile, min_sigma=min_sigma)
        for p in peaks:
            p.assigned, p.element, p.role, p.weight = "", "", "", 0.0
        return Assignment(
            peaks=peaks, unassigned=list(peaks),
            notes=[f"no emission line or scatter model within the detector "
                   f"range at {excitation_ev:g} eV excitation"])
    # penalty: penalty * sigma of each emission line amplitude. Sigma from the
    # weighted design (diagonal of pinv(A^T A) scaled by the reduced chi2 of a
    # first pass), computed once.
    A = np.column_stack([design[n] for n in names])
    lo = profile.threshold_ch
    w = 1.0 / np.sqrt(np.clip(y, 1.0, None) + (floor * y) ** 2)
    Aw = A[lo:] * w[lo:, None]
    try:
        cov = np.linalg.pinv(Aw.T @ Aw)
        sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        sig = np.ones(len(names))
    # Tikhonov rows pull weak, redundant emission lines toward zero unless the
    # data demand them; scatter components are never penalised. The row weight
    # is 1/(penalty * sigma): a larger penalty is a weaker pull.
    lam = np.array([0.0 if n.startswith(("elastic", "compton"))
                    else 1.0 / (max(penalty, 1e-9) * max(s, 1e-12))
                    for n, s in zip(names, sig)])
    R = np.diag(lam)
    a, _ = _nnls(Aw, y[lo:] * w[lo:], R)
    model = A @ a
    resid = y - model
    chi2 = float(np.sum((resid[lo:] * w[lo:]) ** 2))
    dof = max(1, (SDD_NUM_CHANNELS - lo) - int(np.count_nonzero(a)))
    amp = {n: float(v) for n, v in zip(names, a)}

    # every peak is assigned to exactly one model component: the one holding
    # the largest share of the counts under the peak window
    peaks = find_peaks(y, profile, min_sigma=min_sigma)
    scat_out, unassigned = [], []
    elem_peaks: dict[str, list[Peak]] = {}
    for p in peaks:
        sig_ch = max(2.0, float(profile.sigma_ch(p.energy)))
        ww = max(4, int(np.ceil(3 * sig_ch)))
        lo_i, hi_i = max(0, p.channel - ww), min(len(y), p.channel + ww + 1)
        counts_by_comp = {n: float(amp[n] * design[n][lo_i:hi_i].sum())
                          for n in names if amp[n] > 0}
        total = sum(counts_by_comp.values())
        if total <= 0:
            p.assigned, p.element, p.role, p.weight = "", "", "", 0.0
            unassigned.append(p)
            continue
        best = max(counts_by_comp, key=lambda n: counts_by_comp[n])
        share = counts_by_comp[best] / total
        if best.startswith("elastic") or best == "compton":
            p.assigned, p.element, p.role = best, "", "scatter"
            p.weight = share
            scat_out.append({"name": best, "energy": p.energy,
                             "weight": share, "peak_channel": p.channel})
            continue
        c = colmap.get(best)
        if c is None:
            unassigned.append(p)
            continue
        # distance guard: the largest-share winner can be a *distant* line whose
        # broad tail (the resolution here is ~100 eV FWHM) covers the peak
        # window while its amplitude is large. A real fluorescence peak sits at
        # its line's tabulated energy (chemistry shifts are <1 eV; the stored
        # calibration is good to a few eV), so a winner more than
        # ``max_line_dist_ev`` away is not that line: leave the peak unassigned
        # rather than mislabel it. This keeps the "<60 eV" assignment invariant
        # honest and stops mislabels from poisoning energy-calibration fits.
        if abs(p.energy - float(c["energy"])) > max_line_dist_ev:
            p.assigned, p.element, p.role, p.weight = "", "", "", 0.0
            unassigned.append(p)
            continue
        p.assigned, p.element, p.role, p.weight = best, c["element"], "line", share
        elem_peaks.setdefault(c["element"], []).append(p)

    # per-element summary: every assigned peak of the element, its strongest
    # line's significance and how much of the peak window that line explains
    elements = []
    for el, ps in elem_peaks.items():
        lines_found = [p.assigned for p in ps]
        elements.append({
            "element": el, "lines": lines_found,
            "z": max(p.sigma for p in ps),
            "score": float(np.mean([p.weight for p in ps])),
            "n_peaks": len(ps),
            "peak_channels": [p.channel for p in ps],
            "amplitudes": {p.assigned: amp.get(p.assigned, 0.0) for p in ps},
        })
    elements.sort(key=lambda d: (-d["z"], d["element"]))
    notes = []
    if unassigned:
        notes.append(f"{len(unassigned)} peak(s) not explained by any line or scatter")
    return Assignment(peaks=peaks, elements=elements[:max_elements],
                      scatter=scat_out, unassigned=unassigned,
                      design=design, fit=(model, chi2, dof, amp), notes=notes)


def assignment_to_json(a: Assignment, excitation_ev: float) -> dict:
    """JSON-safe summary of an assignment (the viewer's peak/element panel)."""
    return {
        "excitation": excitation_ev,
        "peaks": [{"channel": p.channel, "energy": round(p.energy, 2),
                   "height": round(p.height, 1), "area": round(p.area, 1),
                   "sigma": round(p.sigma, 1), "assigned": p.assigned,
                   "element": p.element, "role": p.role,
                   "weight": round(p.weight, 3)} for p in a.peaks],
        "elements": [{k: v for k, v in e.items() if k != "peak_channels"}
                     for e in a.elements],
        "scatter": a.scatter,
        "unassigned": [{"channel": p.channel, "energy": round(p.energy, 2),
                        "sigma": round(p.sigma, 1), "area": round(p.area, 1)}
                       for p in a.unassigned],
        "notes": a.notes,
        "n_peaks": len(a.peaks),
        "all_peaks_accounted": not a.unassigned,
    }

