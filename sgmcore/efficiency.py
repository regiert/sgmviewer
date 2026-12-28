"""Energy-dependent detector efficiency from absorbing surface layers (non-depleted Si, C-containing window material).

eta_d(E) = exp(-sum_l rho_l * t_l * mu_l(E)); mu from the Chantler tables (xraydb), which resolve the C K edge.
Efficiency varies with the photon energy, so it matters for the elastic line (energy = incident energy) but is constant for a
fluorescence line of fixed energy.
"""
import warnings

import numpy as np

_ATOMIC_MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "Si": 28.086, "Al": 26.982}
LAYERS = {  # name -> (formula as {element: atoms}, density g/cm3)
    "Si": ({"Si": 1}, 2.33),
    "polymer": ({"C": 22, "H": 10, "N": 2, "O": 5}, 1.43),  # polyimide-like window material
    "Al": ({"Al": 1}, 2.70),
}
# C2 window, fitted to the vendor transmission table (B..Si K-alpha, 2026-11): polyimide + Al film on a support grid
C2_WINDOW_NM = {"polymer": 49.0, "Al": 79.0}
C2_OPEN_FRACTION = 0.80


def mass_attenuation(layer: str, energy_ev) -> np.ndarray:
    """Mass attenuation coefficient (cm2/g) of a layer material (photoabsorption)."""
    import xraydb
    formula, _ = LAYERS[layer]
    mass = sum(n * _ATOMIC_MASS[el] for el, n in formula.items())
    mu = np.zeros_like(np.asarray(energy_ev, dtype=float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for el, n in formula.items():
            if el == "H":
                continue  # negligible photoabsorption at these energies
            mu += n * _ATOMIC_MASS[el] / mass * xraydb.mu_chantler(el, np.asarray(energy_ev, dtype=float))
    return mu


def optical_depth_per_nm(layer: str, energy_ev) -> np.ndarray:
    """rho * mu * 1 nm (dimensionless)."""
    return mass_attenuation(layer, energy_ev) * LAYERS[layer][1] * 1e-7


def efficiency(energy_ev, thickness_nm: dict, open_fraction: float = 1.0) -> np.ndarray:
    tau = sum(t * optical_depth_per_nm(layer, energy_ev) for layer, t in thickness_nm.items())
    return open_fraction * np.exp(-tau)
