"""Static description of the SGM beamline measurement geometry and data conventions.

Lab frame: beam travels along +z, x is horizontal (the usual polarization
direction), y is vertical. "Left" of the sample (w.r.t. the incident beam) is
taken as +x and "front" as -z (toward upstream); only squared projections onto
the polarization vector are used downstream, so the sign of x does not matter.
The "front" sign is an assumption to be confirmed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math

import numpy as np

SDD_NUM_CHANNELS = 256  # MCA channels per spectrum
SDD_DTYPE = np.int32
SDD_EV_PER_CHANNEL = 10.0  # nominal; per-detector gain/offset are fitted later
SDD_DISTANCE_MM = 35.0
SDD_ACTIVE_AREA_MM = (5.0, 5.0)

# The four SDDs sit at fixed positions around the sample, but which software
# label referred to which position changed on SDD_SWAP_DATE: the detectors
# were moved and the labels in the data files follow the hardware, so a label
# always names the same detector (and the same calibration profile) - only its
# position depends on when the scan was taken.
#
#   label   before SDD_SWAP_DATE ("legacy")   from SDD_SWAP_DATE on ("current")
#   sdd1    directly above the sample         beside the sample, horizontal plane
#   sdd2    above, 45 deg toward front        above, 45 deg toward front  (unchanged)
#   sdd3    beside the sample, horizontal     beside, 45 deg toward front
#   sdd4    beside, 45 deg toward front       directly above the sample
SDD_SWAP_DATE = date(2026, 7, 1)
# label -> (description, polar_deg from the beam axis, azimuth_deg from +x)
SDD_PLACEMENTS: dict[str, dict[str, tuple[str, float, float]]] = {
    "legacy": {
        "sdd1": ("directly above the sample", 90.0, 90.0),
        "sdd2": ("above, 45 deg toward front", 135.0, 90.0),
        "sdd3": ("beside the sample, horizontal plane", 90.0, 0.0),
        "sdd4": ("beside, 45 deg toward front", 135.0, 0.0),
    },
    "current": {
        "sdd1": ("beside the sample, horizontal plane", 90.0, 0.0),
        "sdd2": ("above, 45 deg toward front", 135.0, 90.0),
        "sdd3": ("beside, 45 deg toward front", 135.0, 0.0),
        "sdd4": ("directly above the sample", 90.0, 90.0),
    },
}


def sdd_era(acquired: date) -> str:
    """'legacy' before the 2026-07-01 rearrangement, 'current' from then on."""
    return "current" if acquired >= SDD_SWAP_DATE else "legacy"

# MCC CSV columns (0-based): flyer files have a "# ch1,...,ch8" header.
# Unconnected channels are ignored unless a scan says otherwise.
MCC_COLUMNS = {"I0": 0, "TEY": 1, "PD": 2}
MCC_NUM_COLUMNS = 8
# Amplifier names in the HDF5 metadata for each MCC signal.
MCC_AMPLIFIERS = {"I0": "I0 Amplifier", "TEY": "TEY Amplifier", "PD": "PD Amplifier"}

# SR570-style preamp sensitivity: index -> A/V (0 = 1 pA/V ... 9 = 1 nA/V ... 27 = 1 mA/V).
_MANTISSA = [1, 2, 5, 10, 20, 50, 100, 200, 500]
_UNITS = [1e-12, 1e-9, 1e-6, 1e-3]
SENSITIVITY_A_PER_V = {
    9 * u + i: m * unit for u, unit in enumerate(_UNITS) for i, m in enumerate(_MANTISSA)
}


POLARIZATION_VECTORS = {
    "linear-horizontal": (1.0, 0.0, 0.0),
    "linear-vertical": (0.0, 1.0, 0.0),
}
DEFAULT_POLARIZATION = "Linear-Horizontal"


def spherical_to_unit(polar_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit vector from polar angle (from the beam axis +z) and azimuth (from +x toward +y)."""
    th, ph = math.radians(polar_deg), math.radians(azimuth_deg)
    return np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])


def rect_solid_angle(width: float, height: float, distance: float) -> float:
    """Solid angle (sr) of a width x height rectangle seen on-axis from `distance` (same units)."""
    return 4.0 * math.asin(
        width * height / math.sqrt((width**2 + 4 * distance**2) * (height**2 + 4 * distance**2)))


@dataclass(frozen=True)
class DetectorSpec:
    """A silicon drift detector located by spherical coordinates.

    `name` is the detector's file label (its identity across the 2026-07-01
    rearrangement; build era-correct specs with config.detector_spec).

    The sample is at the origin. `polar_deg` is measured from the incident beam
    axis (+z), so it equals the scattering angle; `azimuth_deg` is measured in
    the x-y plane from +x (horizontal, polarization direction) toward +y (up).
    The detector face points at the sample.
    """

    name: str
    description: str
    polar_deg: float
    azimuth_deg: float
    distance_mm: float = SDD_DISTANCE_MM
    active_area_mm: tuple[float, float] = SDD_ACTIVE_AREA_MM

    @property
    def direction(self) -> np.ndarray:
        return spherical_to_unit(self.polar_deg, self.azimuth_deg)

    @property
    def position_mm(self) -> np.ndarray:
        return self.distance_mm * self.direction

    @property
    def face_normal(self) -> np.ndarray:
        return -self.direction

    @property
    def solid_angle_sr(self) -> float:
        return rect_solid_angle(*self.active_area_mm, self.distance_mm)

    @property
    def scattering_angle_deg(self) -> float:
        return self.polar_deg

    def angle_to(self, vector) -> float:
        """Angle (deg) between the sample->detector direction and a vector."""
        v = np.asarray(vector, dtype=float)
        v = v / np.linalg.norm(v)
        return math.degrees(math.acos(float(np.clip(np.dot(self.direction, v), -1, 1))))


# "Front" = toward the upstream side of the sample (assumed; to be confirmed).
# Positions as of today (the "current" placement, from SDD_SWAP_DATE on). For
# era-aware geometry use detector_spec(label, acquired): before the 2026-07-01
# rearrangement the labels sat at different positions.
DETECTORS: dict[str, DetectorSpec] = {
    lab: DetectorSpec(lab, desc, polar, azim)
    for lab, (desc, polar, azim) in SDD_PLACEMENTS["current"].items()
}


def detector_spec(file_label: str, acquired: date) -> DetectorSpec:
    """The SDD `file_label` as located on date `acquired`.

    Labels name detectors, not positions: a label always refers to the same
    hardware (and calibration profile), but its position changed on
    SDD_SWAP_DATE, so the geometry depends on when the scan was taken."""
    desc, polar, azim = SDD_PLACEMENTS[sdd_era(acquired)][file_label.lower()]
    return DetectorSpec(file_label.lower(), desc, polar, azim)

BEAM_DIRECTION = np.array([0.0, 0.0, 1.0])


def rotation_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rotation_y(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def sample_normal(tilt_back_deg: float = 45.0, tilt_side_deg: float = -45.0) -> np.ndarray:
    """Outward surface normal. At normal incidence it points at the source (-z); it is tilted
    back (toward +y, up) about x, then sideways about y. The default compound 45/45 tilt gives
    n = (0.5, 0.707, -0.5): up and left, 60 deg from the beam (confirmed by the beamline
    scientist; an optical microscope views the sample along the normal)."""
    n = rotation_y(tilt_side_deg) @ rotation_x(tilt_back_deg) @ np.array([0.0, 0.0, -1.0])
    return n / np.linalg.norm(n)


def incidence_angle_deg(normal: np.ndarray) -> float:
    """Angle between the incident beam and the surface normal (0 = normal incidence)."""
    return math.degrees(math.acos(float(np.clip(-BEAM_DIRECTION @ normal, -1, 1))))


def exit_angle_deg(detector: DetectorSpec, normal: np.ndarray) -> float:
    """Angle between the surface normal and the direction toward `detector`."""
    return math.degrees(math.acos(float(np.clip(detector.direction @ normal, -1, 1))))


def thomson_factor(detector: DetectorSpec, polarization: str = DEFAULT_POLARIZATION) -> float:
    """Relative elastic (Thomson) scattering intensity toward a detector for linear polarization:
    1 - (e . d)^2. Circular polarization averages the two transverse components."""
    key = polarization.lower()
    d = detector.direction
    if key in POLARIZATION_VECTORS:
        return float(1.0 - (d @ np.asarray(POLARIZATION_VECTORS[key])) ** 2)
    if key.startswith("circular"):
        return float(1.0 - 0.5 * (d[0] ** 2 + d[1] ** 2))
    raise ValueError(f"Unknown polarization {polarization!r}")




@dataclass(frozen=True)
class Edge:
    name: str
    element: str
    scan_tag: str  # token in the scan name, e.g. "c_k"
    energy_range: tuple[float, float]  # eV
    emission_line_ev: float


EDGES: dict[str, Edge] = {
    "C_K": Edge("C_K", "C", "c_k", (270.0, 330.0), 277.0),
    "N_K": Edge("N_K", "N", "n_k", (380.0, 450.0), 392.4),
}


def physical_detector(file_label: str, acquired: date) -> str:
    """Deprecated: file labels are detector identities (no relabelling happened),
    so this is the identity. Detector *positions* are era-dependent - use
    detector_spec(file_label, acquired) for geometry."""
    return file_label.lower()


# Empirical scatter weights r_d (detector labels, relative to SDD4) for the October 2026
# ("current") placement. Fitted on four soils (scripts/fit_free_scatter_weights.py); the
# Thomson geometry of the legacy placement (1, 1, 0, 0.5) describes the January 2026 data
# but not these.
# C Ka fluorescence weights q_d (relative to SDD1) come from the N-edge stacks (scripts/nedge_ratios.py).
EMPIRICAL_SCATTER_WEIGHTS = {"2026-10": {"sdd1": 0.465, "sdd2": 0.357, "sdd3": 0.054, "sdd4": 1.0}}
EMPIRICAL_FLUORESCENCE_WEIGHTS = {"2026-10": {"sdd1": 1.0, "sdd2": 0.68, "sdd3": 1.0, "sdd4": 0.95}}

# Joint four-detector C-edge fit (scripts/fit_absorption_scatter.py; 6 soils, Oct 2026): C Ka_d = q_d*PFY and
# elastic1_d = r_d*(c*I - m*PFY) with sample constants c, m. q is relative to SDD3, r to SDD4.
JOINT_FIT_WEIGHTS = {"2026-10": {"q": {"sdd1": 0.455, "sdd2": 0.607, "sdd3": 1.0, "sdd4": 0.958},
                                 "r": {"sdd1": 0.127, "sdd2": 0.392, "sdd3": 0.154, "sdd4": 1.0}}}
