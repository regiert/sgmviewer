"""Read-only access to SGM beamline data.

Nothing in this module ever opens a file for writing; data directories (which
may be network mounts of the beamline storage) are only read.
"""

from __future__ import annotations

import ast
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import h5py
import numpy as np

from . import config

_ENERGY_DIR_RE = re.compile(r"_(\d+)_(\d+)eV$")
_TIME_PREFIX_RE = re.compile(r"^(\d{6})_(.*)$")
_SDD_FILE_RE = re.compile(r"^(sdd[1-4])_?\d*\.(?:bin|out)$")  # sdd1_0.bin, sdd10.out
_MCC_FILE_RE = re.compile(r"^mcc.*\.csv$")


@dataclass
class EnergyPoint:
    """One map (one photon energy) of a stack, or the single map of a survey/map scan."""

    energy: float
    directory: Path
    sdd_files: dict[str, Path]  # file label (as written by the DAQ) -> path
    mcc_file: Path | None
    ring_current: float | None = None
    amplifier_indices: dict[str, int] = field(default_factory=dict)


@dataclass
class Scan:
    name: str
    kind: str  # "stack", "map" or "survey"
    directory: Path
    h5_path: Path
    start_time: datetime
    points: list[EnergyPoint]
    metadata: dict  # attributes of stack_metadata / scan_metadata
    plan_args: dict
    amplifier_sensitivity: dict[str, float]  # signal -> A/V from initial settings
    sdd_parameters: dict[str, str]
    polarization: str

    @property
    def energies(self) -> np.ndarray:
        return np.array([p.energy for p in self.points])

    @property
    def acquired(self) -> date:
        return self.start_time.date()

    def physical_sdd(self, file_label: str) -> str:
        """Deprecated: labels are detector identities; use config.detector_spec(label, acquired)."""
        return config.physical_detector(file_label, self.acquired)


def _decode(value):
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _parse_dict(text):
    if isinstance(text, dict):
        return text
    for parser in (json.loads, ast.literal_eval):
        try:
            out = parser(text)
            if isinstance(out, dict):
                return out
        except (ValueError, SyntaxError, TypeError):
            continue
    return {}


def find_project_dir(root: str | os.PathLike, proposal_id: str) -> Path:
    """Locate the directory 'prj<proposal>/raw' below a user-supplied data root."""
    root = Path(root)
    name = f"prj{proposal_id}"
    candidates = [root, root / name, root / "projects" / name, root / "SGM" / "projects" / name]
    for cand in candidates:
        if cand.name == name and (cand / "raw").is_dir():
            return cand / "raw"
        if cand.name == "raw" and cand.parent.name == name:
            return cand
    max_depth = 5
    for dirpath, dirnames, _ in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if name in dirnames and (Path(dirpath) / name / "raw").is_dir():
            return Path(dirpath) / name / "raw"
        if depth >= max_depth:
            dirnames[:] = []
    raise FileNotFoundError(f"Could not find {name}/raw under {root}")


def _parse_energy_dir(name: str) -> float | None:
    m = _ENERGY_DIR_RE.search(name)
    return float(f"{m.group(1)}.{m.group(2)}") if m else None


def _collect_files(directory: Path):
    sdd, mcc = {}, None
    for entry in sorted(directory.iterdir()):
        m = _SDD_FILE_RE.match(entry.name)
        if m:
            sdd[m.group(1)] = entry
        elif _MCC_FILE_RE.match(entry.name) and mcc is None:
            mcc = entry
    return sdd, mcc


def _amplifier_sensitivity(group) -> dict[str, float]:
    out = {}
    if group is None:
        return out
    for signal, amp in config.MCC_AMPLIFIERS.items():
        idx = group.attrs.get(amp)
        if idx is not None and int(idx) in config.SENSITIVITY_A_PER_V:
            out[signal] = config.SENSITIVITY_A_PER_V[int(idx)]
    return out


def _find_h5(directory: Path) -> Path | None:
    h5s = sorted(p for p in directory.iterdir() if p.suffix == ".h5")
    return h5s[0] if h5s else None


def _start_time(f, directory: Path, day: date | None, tm) -> datetime:
    """Scan start: the HDF5 creation time, else the dated parent folder plus 'HHMMSS_' prefix."""
    stamp = f.attrs.get("file_creation_time")
    if stamp is not None:
        return datetime.fromtimestamp(float(stamp))
    iso = f.attrs.get("file_creation_timestamp_iso")
    if iso is not None:
        try:
            return datetime.strptime(_decode(iso), "%a %b %d %H:%M:%S %Y")
        except ValueError:
            pass
    if day is None:
        day = datetime.strptime(directory.parent.name, "%Y-%m-%d").date()
    clock = datetime.strptime(tm.group(1), "%H%M%S").time() if tm else datetime.min.time()
    return datetime.combine(day, clock)


def discover_local(root: str | os.PathLike) -> list[Scan]:
    """Scans in a flat directory of scan folders (no project/date hierarchy)."""
    scans = []
    for entry in sorted(Path(root).iterdir()):
        if entry.is_dir() and _find_h5(entry) is not None:
            try:
                scan = load_scan(entry)
            except (OSError, KeyError, ValueError):
                continue
            if scan is not None:
                scans.append(scan)
    return sorted(scans, key=lambda s: s.start_time)


def load_scan(directory: str | os.PathLike, day: date | None = None) -> Scan | None:
    """Parse one scan directory. Returns None if it has no readable HDF5 file."""
    directory = Path(directory)
    h5_path = _find_h5(directory)
    if h5_path is None:
        return None

    tm = _TIME_PREFIX_RE.match(directory.name)

    with h5py.File(h5_path, "r") as f:
        start_time = _start_time(f, directory, day, tm)
        is_stack = "stack_metadata" in f
        md_group = f["stack_metadata"] if is_stack else f.get("scan_metadata")
        metadata = {k: _decode(v) for k, v in md_group.attrs.items()} if md_group else {}
        if "sgm_beamline_state" in f:  # older files keep grating/harmonic here
            state = {k: _decode(v) for k, v in f["sgm_beamline_state"].attrs.items()}
            metadata.setdefault("grating", state.get("grating"))
            metadata.setdefault("harmonic", state.get("undulator_harmonic"))
            metadata.setdefault("stripe", state.get("mirror_stripe"))
        if "full_command" in f.attrs:
            metadata.setdefault("full_command", _decode(f.attrs["full_command"]))
        plan_args = _parse_dict(metadata.get("plan_args", {}))
        for key in ("xstart", "xstop", "ystart", "ystop", "time_per_map", "vel", "step_size"):
            if key in metadata:
                plan_args.setdefault(key, metadata[key])
        sens = _amplifier_sensitivity(f.get("initial_amplifier_settings"))
        sdd_params = metadata.get("sdd_parameters", {})
        sdd_params = _parse_dict(sdd_params) if sdd_params else {}

        points: list[EnergyPoint] = []
        if is_stack:
            md = f["map_data"]
            energies = md["energy"][:]
            ring = md["ring_current"][:] if "ring_current" in md else None
            amps = md["amplifier_settings"][:] if "amplifier_settings" in md else None
            by_dir = {}
            for entry in directory.iterdir():
                e = _parse_energy_dir(entry.name) if entry.is_dir() else None
                if e is not None:
                    by_dir[e] = entry
            for i, energy in enumerate(energies):
                key = min(by_dir, key=lambda e: abs(e - energy), default=None)
                if key is None or abs(key - energy) > 0.006:
                    continue
                sdd, mcc = _collect_files(by_dir[key])
                amp_idx = {}
                if amps is not None:
                    amp_idx = {k: int(v) for k, v in _parse_dict(_decode(amps[i])).items()}
                points.append(EnergyPoint(
                    float(energy), by_dir[key], sdd, mcc,
                    float(ring[i]) if ring is not None else None, amp_idx))
        else:
            sdd, mcc = _collect_files(directory)
            points.append(EnergyPoint(
                float(metadata.get("energy", np.nan)), directory, sdd, mcc,
                float(f.attrs["ring_current"]) if "ring_current" in f.attrs else None))

    name = str(metadata.get("scan_name") or (tm.group(2) if tm else directory.name))
    if is_stack:
        kind = "stack"
    elif "survey" in name.lower() or metadata.get("plan_name") == "survey":
        kind = "survey"
    else:
        kind = "map"

    pol = metadata.get("polarization") or config.DEFAULT_POLARIZATION
    return Scan(name, kind, directory, h5_path, start_time, points, metadata, plan_args,
                sens, sdd_params, str(pol))


def discover_scans(root, proposal_id: str, start: date, end: date) -> list[Scan]:
    """All scans of a proposal between two dates (inclusive), sorted by start time."""
    raw = find_project_dir(root, proposal_id)
    scans = []
    for n in range((end - start).days + 1):
        day = start + timedelta(days=n)
        day_dir = raw / day.isoformat()
        if not day_dir.is_dir():
            continue
        for entry in sorted(day_dir.iterdir()):
            if entry.is_dir():
                scan = load_scan(entry, day)
                if scan is not None:
                    scans.append(scan)
    return sorted(scans, key=lambda s: s.start_time)


def discover_dated(root: str | os.PathLike) -> list[Scan]:
    """Scans in a directory of YYYY-MM-DD folders (a 'raw' directory, whatever its name)."""
    scans = []
    for day_dir in sorted(Path(root).iterdir()):
        try:
            day = date.fromisoformat(day_dir.name)
        except ValueError:
            continue
        for entry in sorted(day_dir.iterdir()):
            if entry.is_dir() and _find_h5(entry) is not None:
                try:
                    scan = load_scan(entry, day)
                except (OSError, KeyError, ValueError):
                    continue
                if scan is not None:
                    scans.append(scan)
    return sorted(scans, key=lambda s: s.start_time)


def read_sdd(path: str | os.PathLike) -> np.ndarray:
    """Pixel spectra of one SDD file as an (n_pixels, 256) int32 array."""
    raw = np.fromfile(path, dtype=config.SDD_DTYPE)
    if raw.size == 0 or raw.size % config.SDD_NUM_CHANNELS:
        raise ValueError(f"{path}: size {raw.size} is not a multiple of {config.SDD_NUM_CHANNELS}")
    return raw.reshape(-1, config.SDD_NUM_CHANNELS)


def read_mcc(path: str | os.PathLike) -> np.ndarray:
    """Raw MCC voltages as an (n_pixels, 8) array; the '# ch1,...' header is skipped."""
    data = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    if data.shape[1] != config.MCC_NUM_COLUMNS:
        raise ValueError(f"{path}: expected {config.MCC_NUM_COLUMNS} columns, got {data.shape[1]}")
    return data


def read_mcc_many(paths, *, max_workers: int = 8):
    """Yield read_mcc() results for `paths` in input order, reading concurrently.

    A stack stores one MCC CSV per energy point on GPFS; a serial loop pays
    the network-filesystem open+read latency (~16-19 ms per small file,
    measured on the beamline host) once per energy - several seconds for a 100-200
    point stack. The wait is I/O-bound, so a small thread pool overlaps it
    (~8x on the reads). Results are yielded lazily in order; the pool is
    shut down when the generator is exhausted or closed.
    """
    paths = list(paths)
    if not paths:
        return
    if len(paths) == 1 or max_workers <= 1:
        for p in paths:
            yield read_mcc(p)
        return
    with ThreadPoolExecutor(max_workers=min(max_workers, len(paths))) as ex:
        yield from ex.map(read_mcc, paths)


def mcc_signals(mcc: np.ndarray, sensitivity: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """Named per-pixel signals; converted to amps when a sensitivity (A/V) is known."""
    out = {}
    for name, col in config.MCC_COLUMNS.items():
        out[name] = mcc[:, col] * (sensitivity or {}).get(name, 1.0)
    return out


def pixel_positions(scan: Scan) -> tuple[np.ndarray, np.ndarray]:
    """Hexapod x, y of each pixel (shared by every energy of a stack)."""
    with h5py.File(scan.h5_path, "r") as f:
        return f["hexapod_waves/x"][:], f["hexapod_waves/y"][:]
