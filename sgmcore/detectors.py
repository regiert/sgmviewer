"""Empirical silicon-drift-detector response model.

A detector is described by an energy calibration (gain, offset), an energy dependent
resolution FWHM(E)^2 = w0^2 + w1*E, a hardware low-channel threshold, and a line shape made of
a Gaussian plus a flat low-energy shelf and an exponential low-energy tail (incomplete charge
collection). All parameters are fitted to data (see scripts/characterize_detectors.py) and
stored in JSON profiles, so aging or damaged detectors can be re-characterised.
"""

from __future__ import annotations

import json
from functools import lru_cache
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import erfc

from .config import SDD_NUM_CHANNELS

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
LOW_ENERGY_EV = 400.0  # lines below this energy use the low-energy shift and width corrections
CHANNELS = np.arange(SDD_NUM_CHANNELS, dtype=float)
PROFILE_DIR = Path(__file__).parent / "profiles"


@lru_cache(maxsize=None)
def _si_mu_cached(e_ev: float) -> float:
    import xraydb
    return float(xraydb.mu_chantler("Si", e_ev)) * 2.33  # 1/cm


def _si_mu(energy_ev: float) -> float:
    return _si_mu_cached(round(max(energy_ev, 50.0)))


@dataclass
class DetectorProfile:
    detector: str  # physical detector name
    epoch: str = "default"  # label of the period this profile describes
    gain_ev_per_ch: float = 10.0
    offset_ev: float = 0.0
    quad_ev_per_ch2: float = 0.0  # E = offset + gain*ch + quad*ch^2
    fwhm0_ev: float = 90.0  # noise term of the FWHM at E -> 0
    fwhm_slope: float = 0.0  # FWHM(E)^2 = fwhm0^2 + fwhm_slope * E  (eV^2 per eV)
    threshold_ch: int = 16  # first live channel
    shelf: float = 0.0  # shelf height relative to the Gaussian peak height
    tail_frac: float = 0.0  # exponential tail area fraction (relative to Gaussian area)
    tail_slope: float = 0.0  # extra tail fraction at E -> 0: tail(E) = tail_frac + tail_slope*(1 - E/1000)
    tail_ch: float = 8.0  # exponential tail length (channels)
    noise_decay_ch: float = 2.0  # decay length of the noise pile-up above the threshold
    noise_peak_ch: float = 17.0  # centre of the noise peak just above the threshold (truncated by it)
    noise_peak_sigma_ch: float = 1.0
    noise_slow_factor: float = 5.0  # slow noise component decay = factor * noise_decay_ch
    dead_time_us: float = 0.0  # non-paralyzable dead time per pulse
    peaking_time_us: float = 0.0  # trapezoidal shaping filter (0 = unknown)
    flat_top_us: float = 0.5
    pileup_window_us: float = 0.0  # time window in which a second photon partly sums (0 = use peaking_time_us)
    total_gain: float = 0.0  # pulse-processor total gain setting
    low_shift_ev: float = 0.0  # extra energy shift of lines below LOW_ENERGY_EV (low-energy calibration error)
    low_width_scale: float = 1.0  # FWHM multiplier for lines below LOW_ENERGY_EV
    icc_broad_ev: float = 0.0  # extra FWHM (eV, added in quadrature) scaled by the dead-layer event fraction p(E)
    icc_depth_um: float = 0.0  # >0: incomplete-charge-collection depth; shelf and tail_frac then split that fraction of events (see line_shape)
    notes: dict = field(default_factory=dict)

    @property
    def pulse_width_us(self) -> float:
        """Full width of the trapezoidal pulse; photons arriving closer together than this pile up (no pile-up rejection is used)."""
        return 2.0 * self.peaking_time_us + self.flat_top_us if self.peaking_time_us > 0 else 0.0

    def channel_of(self, energy_ev):
        d = np.asarray(energy_ev, dtype=float) - self.offset_ev
        q = self.quad_ev_per_ch2
        if abs(q) < 1e-12:
            return d / self.gain_ev_per_ch
        g = self.gain_ev_per_ch
        return (-g + np.sqrt(np.clip(g * g + 4 * q * d, 0, None))) / (2 * q)

    def energy_of(self, channel):
        ch = np.asarray(channel, dtype=float)
        return self.offset_ev + self.gain_ev_per_ch * ch + self.quad_ev_per_ch2 * ch**2

    def local_gain(self, channel):
        return self.gain_ev_per_ch + 2 * self.quad_ev_per_ch2 * np.asarray(channel, dtype=float)

    def fwhm_ev(self, energy_ev):
        e = np.asarray(energy_ev, dtype=float)
        var = self.fwhm0_ev**2 + self.fwhm_slope * np.clip(e, 0, None)
        if self.icc_broad_ev and self.icc_depth_um > 0:
            mu = np.array([_si_mu(float(x)) for x in np.atleast_1d(e)]).reshape(e.shape)
            var = var + self.icc_broad_ev**2 * (1.0 - np.exp(-self.icc_depth_um * 1e-4 * mu))
        return np.sqrt(np.clip(var, 100.0, None))

    def sigma_ch(self, energy_ev):
        scale = self.low_width_scale if float(np.max(energy_ev)) < LOW_ENERGY_EV else 1.0
        return scale * self.fwhm_ev(energy_ev) * FWHM_TO_SIGMA / self.local_gain(self.channel_of(energy_ev))

    def line_shape(self, energy_ev: float, channels: np.ndarray = CHANNELS) -> np.ndarray:
        """Unit-area (Gaussian part) response to a monoenergetic line, zero below the threshold."""
        if float(energy_ev) < LOW_ENERGY_EV:
            energy_ev = float(energy_ev) + self.low_shift_ev
        mu = float(self.channel_of(energy_ev))
        sig = float(self.sigma_ch(energy_ev))
        x = channels - mu
        gauss = np.exp(-0.5 * (x / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
        if self.icc_depth_um > 0:
            # photons absorbed within the entrance dead layer of depth d (probability p) collect only part of their
            # charge: a fraction `shelf` of those events falls uniformly between 0 and E, `tail_frac` in an
            # exponential tail below the peak, and the Gaussian keeps the rest. p falls steeply with energy.
            p = 1.0 - np.exp(-self.icc_depth_um * 1e-4 * _si_mu(float(energy_ev)))
            s_frac, t_frac = self.shelf, self.tail_frac
            norm = max(s_frac + t_frac, 1.0)
            s_area, t_area = p * s_frac / norm, p * t_frac / norm
            shape = (1.0 - s_area - t_area) * gauss
            width = max(mu - float(self.channel_of(0.0)), 1.0)
            if s_area:
                shape += s_area / width * 0.5 * erfc(x / (np.sqrt(2) * sig))
            if t_area:
                t = self.tail_ch
                arg = np.clip(x / t + sig**2 / (2 * t**2), -50, 50)
                tail = np.exp(arg) * 0.5 * erfc(x / (np.sqrt(2) * sig) + sig / (np.sqrt(2) * t))
                shape += t_area * tail / (2 * t)
            shape[channels < self.threshold_ch] = 0.0
            return shape
        shape = gauss.copy()
        if self.shelf:
            # flat shelf below the peak, smoothed by the resolution
            shape += self.shelf * gauss.max() * 0.5 * erfc(x / (np.sqrt(2) * sig))
        tail_frac = max(self.tail_frac + self.tail_slope * (1 - float(energy_ev) / 1000.0), 0.0)
        if tail_frac:
            t = self.tail_ch
            arg = np.clip(x / t + sig**2 / (2 * t**2), -50, 50)
            tail = np.exp(arg) * 0.5 * erfc(x / (np.sqrt(2) * sig) + sig / (np.sqrt(2) * t))
            shape += tail_frac * tail / (2 * t)
        shape[channels < self.threshold_ch] = 0.0
        return shape

    def noise_shape(self, channels: np.ndarray = CHANNELS, slow: bool = False) -> np.ndarray:
        """Noise pile-up decaying from the hardware threshold (fast or slow component)."""
        decay = self.noise_decay_ch * (self.noise_slow_factor if slow else 1.0)
        s = np.exp(-(channels - self.threshold_ch) / decay)
        s[channels < self.threshold_ch] = 0.0
        return s

    def noise_peak_shape(self, channels: np.ndarray = CHANNELS) -> np.ndarray:
        """Electronic-noise peak just above the threshold; present in any detector whose
        low-energy cutoff is set low enough to let it through."""
        s = np.exp(-0.5 * ((channels - self.noise_peak_ch) / self.noise_peak_sigma_ch) ** 2)
        s[channels < self.threshold_ch] = 0.0
        return s

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path) -> "DetectorProfile":
        return cls(**json.loads(Path(path).read_text()))


def load_profile(detector: str, epoch: str = "default") -> DetectorProfile:
    """Load a stored profile, falling back to nominal values when none exists."""
    path = PROFILE_DIR / f"{detector}_{epoch}.json"
    if path.exists():
        return DetectorProfile.from_json(path)
    return DetectorProfile(detector=detector, epoch=epoch)


def estimate_threshold(spectrum: np.ndarray, floor: float = 0.0) -> int:
    """First live channel of a (summed) spectrum: the hardware low-energy cutoff."""
    live = np.nonzero(np.asarray(spectrum) > floor)[0]
    return int(live[0]) if live.size else 0
