"""Empirical XRF spectral model for SDD spectra.

A measured spectrum at excitation energy E is modelled as a non-negative linear combination of
detector-response shapes:
  * elastic scatter at the fundamental and higher orders (E, 2E, 3E ...) from the monochromator,
  * emission lines (including lines excited by higher-order light),
  * the low-channel noise pile-up,
  * a smooth non-negative background (a comb of broad Gaussians).
The shapes depend on the DetectorProfile; amplitudes are solved by weighted NNLS.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .config import SDD_NUM_CHANNELS
from .detectors import CHANNELS, DetectorProfile

# Emission line energies (eV).
LINES: dict[str, float] = {
    "C_Ka": 277.0, "Ca_La": 341.3, "N_Ka": 392.4, "Ti_La": 452.2, "O_Ka": 524.9,
    "V_La": 511.3, "Cr_La": 572.8, "Mn_La": 637.4, "F_Ka": 676.8, "Fe_La": 705.0, "Co_La": 776.2,
    "Ni_La": 851.5, "Cu_La": 929.7, "Zn_La": 1011.7, "Na_Ka": 1040.98, "Mg_Ka": 1253.6,
    "Al_Ka": 1486.7, "Si_Ka": 1739.98, "Y_La": 1922.6, "P_Ka": 2013.7, "Zr_La": 2042.4,
    "S_Ka": 2307.8,
}

# Pulse pile-up (two photons in one shaping window) of the intense light-element lines
PILEUP_LINES: dict[str, float] = {
    "PU_CC": 2 * 277.0, "PU_CN": 277.0 + 392.4, "PU_NN": 2 * 392.4, "PU_CO": 277.0 + 524.9,
    "PU_NO": 392.4 + 524.9, "PU_OO": 2 * 524.9,
}

# Elastic line (order k) summed with a C or O K-alpha photon in one shaping window; the energy depends on the excitation,
# so these are named PUE<k>_<C|O> and resolved in design_matrix
ELASTIC_PILEUP = [f"PUE{k}_{x}" for k in (1, 2) for x in ("C", "O")]
_PILEUP_PARTNER = {"C": 277.0, "O": 524.9}


def _pileup_energy(name: str, excitation_ev: float) -> float:
    k, x = name[3:].split("_")
    return int(k) * excitation_ev + _PILEUP_PARTNER[x]


CARBON_LINES = ["C_Ka", "N_Ka", "O_Ka", "Fe_La", "Ni_La", "Cu_La", "Zn_La", "Na_Ka", "Mg_Ka",
                "Al_Ka", "Si_Ka", "P_Ka", "S_Ka"]
# C-edge lines for the joint four-detector fit: adds the L lines of Ca, Ti, V, Cr, Mn and the F and Co lines that higher-order
# light excites in soils and that otherwise leak into the O K-alpha amplitude
EXTENDED_CARBON_LINES = CARBON_LINES + ["Ca_La", "Ti_La", "V_La", "Cr_La", "Mn_La", "F_Ka", "Co_La"]
NITROGEN_LINES = ["C_Ka", "N_Ka", "Ti_La", "O_Ka", "Mn_La", "Fe_La", "Ni_La", "Cu_La", "Zn_La",
                  "Na_Ka", "Mg_Ka", "Al_Ka", "Si_Ka", "P_Ka", "S_Ka"]
WIDE_LINES = list(LINES)


@dataclass
class SpectrumFit:
    names: list[str]
    amplitudes: np.ndarray
    model: np.ndarray
    chi2: float
    dof: int

    def amplitude(self, name: str) -> float:
        return float(self.amplitudes[self.names.index(name)]) if name in self.names else 0.0

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / max(self.dof, 1)

    def component(self, name: str, design: dict) -> np.ndarray:
        return self.amplitude(name) * design[name]


def background_basis(first_ch: int, spacing: float = 14.0, width: float = 10.0) -> dict[str, np.ndarray]:
    centers = np.arange(first_ch, SDD_NUM_CHANNELS + spacing, spacing)
    return {f"bg{int(c)}": np.exp(-0.5 * ((CHANNELS - c) / width) ** 2) for c in centers}


def design_matrix(
    profile: DetectorProfile,
    excitation_ev: float,
    lines: list[str],
    orders: tuple[int, ...] = (1, 2, 3, 4, 5),
    background: bool = True,
    noise: bool = True,
    bg_spacing: float = 14.0,
    bg_width: float = 10.0,
) -> dict[str, np.ndarray]:
    """Named unit shapes (columns) for one excitation energy."""
    cols: dict[str, np.ndarray] = {}
    for k in orders:
        ch = float(profile.channel_of(k * excitation_ev))
        if ch < SDD_NUM_CHANNELS - 3:
            cols[f"elastic{k}"] = profile.line_shape(k * excitation_ev)
    for name in lines:
        if name.startswith("PUE"):
            if profile.channel_of(_pileup_energy(name, excitation_ev)) >= SDD_NUM_CHANNELS - 3:
                continue
            cols[name] = profile.line_shape(_pileup_energy(name, excitation_ev))
        else:
            cols[name] = profile.line_shape(LINES[name] if name in LINES else PILEUP_LINES[name])
    if noise:
        cols["noise"] = profile.noise_shape()
        cols["noise_slow"] = profile.noise_shape(slow=True)
        cols["noise_peak"] = profile.noise_peak_shape()
    if background:
        for name, shape in background_basis(profile.threshold_ch, bg_spacing, bg_width).items():
            shape[CHANNELS < profile.threshold_ch] = 0.0
            cols[name] = shape
    return cols


def pileup_template(profile: DetectorProfile, photons: dict[str, tuple[float, float]], omega: float,
                    n_f: int = 10, min_frac: float = 0.003) -> np.ndarray:
    """Pile-up spectrum (counts) predicted from the photon lines, the count rate and the trapezoid timing.

    photons maps name -> (energy eV, area counts). omega = sum over pixels of N_p * r_p (counts^2/s), with N_p the
    counts and r_p = N_p / dwell the count rate of pixel p. A second photon arriving less than flat_top/2 after the
    first is summed in full; one arriving in the next peaking_time is summed with weight f (0..1, uniform) because
    the sampled trapezoid contains only part of its rise. Rate x timing gives the amplitude: nothing is fitted."""
    total = sum(a for _, a in photons.values())
    out = np.zeros(SDD_NUM_CHANNELS)
    if total <= 0 or omega <= 0:
        return out
    sel = [(e, a / total) for e, a in photons.values() if a / total >= min_frac]
    t_full = 0.5 * profile.flat_top_us * 1e-6
    t_part = (profile.pileup_window_us or profile.peaking_time_us) * 1e-6
    for i, (e1, f1) in enumerate(sel):
        for j in range(i, len(sel)):
            e2, f2 = sel[j]
            out += (1 if i == j else 2) * f1 * f2 * t_full * profile.line_shape(e1 + e2)
    if t_part:
        # partial sums put a photon pair at e1 + f*e2 with f uniform in 0..1: a flat continuum from e1 to e1+e2,
        # integrated exactly from the cumulative line-shape integral on an energy grid finer than the resolution
        e_max = 2.0 * max(e for e, _ in sel) + 100.0
        step = 12.0
        grid = np.arange(0.0, e_max + step, step)
        cum = np.concatenate([np.zeros((1, SDD_NUM_CHANNELS)),
                              np.cumsum([profile.line_shape(e) for e in grid], axis=0)[:-1] * step + 0.0])

        def integral(e):
            x = np.clip(e / step, 0, len(grid) - 1.000001)
            k = int(x)
            return cum[k] + (x - k) * (cum[k + 1] - cum[k])
        for e1, f1 in sel:
            for e2, f2 in sel:
                out += f1 * f2 * t_part * (integral(e1 + e2) - integral(e1)) / e2
    return out * omega


def _solve(design: dict, y: np.ndarray, w: np.ndarray, lo: int, hi: int,
           priors: dict[str, float] | None = None,
           prior_strength: float = 0.5) -> SpectrumFit:
    """Weighted NNLS, optionally with amplitude priors (Phase E start
    intensities).

    ``priors`` maps column names to target amplitudes; each becomes one
    Tikhonov-style row ``prior_strength * ||W A_i|| * (a_i - target_i)``
    appended to the weighted system, so a prior's stiffness is measured
    against the data's own constraint on that amplitude (its weighted column
    norm). Priors centred on the plain NNLS amplitudes leave the solution
    unchanged - the penalty vanishes there and the data term cannot improve -
    so start intensities at x1.0 reproduce the plain fit exactly, and the
    sliders only steer ambiguous (overlapping) amplitudes. ``chi2``/``dof``
    keep their plain meaning: data rows only, prior rows excluded."""
    names = list(design)
    idx = {nm: i for i, nm in enumerate(names)}
    a = np.column_stack([design[n] for n in names])
    n_rows = a.shape[0]
    n_data = hi - lo
    if priors:
        rows, targets = [], []
        for nm in names:  # design order: deterministic, catalog-driven
            if nm not in priors:
                continue
            target = float(priors[nm])
            if not np.isfinite(target):
                continue
            lam = prior_strength * float(
                np.linalg.norm(a[lo:hi, idx[nm]] * w[lo:hi]))
            if lam <= 0.0:
                continue
            row = np.zeros(len(names))
            row[idx[nm]] = lam
            rows.append(row)
            targets.append(lam * target)
        if rows:
            a = np.vstack([a, np.array(rows)])
            y = np.concatenate([y, np.array(targets)])
            w = np.concatenate([w, np.ones(len(rows))])
            hi += len(rows)
    sel = slice(lo, hi)
    amp, _ = nnls(a[sel] * w[sel, None], y[sel] * w[sel])
    model = (a @ amp)[:n_rows]
    dsel = slice(lo, lo + n_data)
    chi2 = float(np.sum(((y[dsel] - model[dsel]) * w[dsel]) ** 2))
    return SpectrumFit(names, amp, model, chi2,
                       n_data - int(np.count_nonzero(amp)))


def fit_spectrum(
    counts: np.ndarray,
    excitation_ev: float,
    profile: DetectorProfile,
    lines: list[str],
    orders: tuple[int, ...] = (1, 2, 3, 4, 5),
    background: bool = True,
    noise: bool = True,
    channel_range: tuple[int, int] | None = None,
    floor: float = 0.0,
    bg_spacing: float = 14.0,
    bg_width: float = 10.0,
    omega: float | None = None,
    pileup_iter: int = 3,
    pileup_scale: float | None = None,
    pileup_nf: int = 10,
    pileup_min_frac: float = 0.003,
    priors: dict[str, float] | None = None,
    prior_strength: float = 0.5,
) -> tuple[SpectrumFit, dict[str, np.ndarray]]:
    """Weighted NNLS fit of one spectrum. Returns (fit, design columns).

    With omega (see pileup_template) the free pile-up lines are dropped and one predicted pile-up column
    'pileup' is added; its fitted amplitude is a scale that should be close to 1. With pileup_scale the scale is
    fixed instead: the template is subtracted from the data, so the physics alone sets the pile-up.

    ``priors`` ({line: target amplitude}) steers ambiguous amplitudes toward
    the given targets - see :func:`_solve`; at the plain-fit amplitudes it is
    a no-op, so it never changes an unambiguous fit."""
    lo, hi = channel_range or (profile.threshold_ch, SDD_NUM_CHANNELS)
    if omega is not None:
        lines = [n for n in lines if not n.startswith(("PU_", "PUE"))]
    design = design_matrix(profile, excitation_ev, lines, orders, background, noise, bg_spacing, bg_width)
    y = np.asarray(counts, dtype=float)
    w = 1.0 / np.sqrt(np.clip(y, 1.0, None) + (floor * y) ** 2)  # floor: fractional model systematic
    fit = _solve(design, y, w, lo, hi, priors, prior_strength)
    if omega is not None:
        energies = {n: LINES[n] for n in lines if n in LINES}
        energies.update({f"elastic{k}": k * excitation_ev for k in orders})
        for _ in range(pileup_iter):
            photons = {n: (e, fit.amplitude(n)) for n, e in energies.items() if n in design and n != "pileup"}
            tpl = pileup_template(profile, photons, omega, pileup_nf, pileup_min_frac)
            if pileup_scale is None:
                design["pileup"] = tpl
                fit = _solve(design, y, w, lo, hi, priors, prior_strength)
            else:
                design.pop("pileup", None)
                tpl = pileup_scale * tpl
                fit = _solve(design, y - tpl, w, lo, hi, priors, prior_strength)
                fit.model = fit.model + tpl
                fit.names.append("pileup")
                fit.amplitudes = np.append(fit.amplitudes, pileup_scale)
                design["pileup"] = tpl / pileup_scale if pileup_scale else tpl
    return fit, design
