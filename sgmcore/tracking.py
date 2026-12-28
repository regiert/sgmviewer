"""Detector history: which profile applies on which date, and how the detectors drift between characterizations.

The log (profiles/detector_log.json) is a list of entries, each describing one characterization:
epoch (profile label), valid_from (ISO date, first day it applies), dataset, conditions (free-form beamline/
detector settings) and the fitted parameters of every detector. A profile applies from valid_from until the next
entry starts. New characterizations are compared with the previous entry so unexpected changes are flagged before
a profile is used.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .detectors import PROFILE_DIR, DetectorProfile, load_profile

LOG_PATH = PROFILE_DIR / "detector_log.json"
TRACKED = ["gain_ev_per_ch", "offset_ev", "quad_ev_per_ch2", "fwhm0_ev", "fwhm_slope", "threshold_ch", "tail_frac"]
# Changes larger than these are reported as drift. Detectors are normally stable for days.
TOLERANCE = {"gain_ev_per_ch": 0.01, "offset_ev": 10.0, "quad_ev_per_ch2": 0.002, "fwhm0_ev": 0.10,
             "fwhm_slope": 5.0, "threshold_ch": 0, "tail_frac": 0.1}
RELATIVE = {"gain_ev_per_ch", "fwhm0_ev"}
CHECK_CHANNELS = (30, 60, 120)  # energy scale is compared at fixed channels: gain, offset and quad trade off against each other
SCALE_TOLERANCE = 0.01  # relative change in assigned energy at a fixed channel


def read_log(path: Path = LOG_PATH) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def register(epoch: str, valid_from: str, dataset: str, profiles: dict[str, DetectorProfile], conditions: dict | None = None,
             fit_quality: dict | None = None, path: Path = LOG_PATH) -> None:
    """Add (or replace) the log entry for `epoch`. Entries are kept sorted by valid_from."""
    log = [e for e in read_log(path) if e["epoch"] != epoch]
    log.append({"epoch": epoch, "valid_from": valid_from, "dataset": dataset, "conditions": conditions or {},
                "fit_quality": fit_quality or {}, "detectors": {d: {**{k: asdict(p)[k] for k in TRACKED},
                                                                    "energy_at_ch": {str(c): float(p.energy_of(c)) for c in CHECK_CHANNELS}}
                                                for d, p in profiles.items()}})
    log.sort(key=lambda e: e["valid_from"])
    path.write_text(json.dumps(log, indent=1))


def epoch_for(day: date | str, path: Path = LOG_PATH) -> str | None:
    """Epoch whose profile applies on `day` (the latest entry starting on or before it)."""
    day = str(day)
    valid = [e for e in read_log(path) if e["valid_from"] <= day]
    return valid[-1]["epoch"] if valid else None


def profile_for(detector: str, day: date | str) -> tuple[DetectorProfile, bool]:
    """Profile applicable on `day`. The flag is False when the day is before the first characterization."""
    ep = epoch_for(day)
    return (load_profile(detector, ep), True) if ep else (load_profile(detector, "default"), False)


def compare(old: dict, new: dict) -> dict[str, dict[str, tuple[float, float, bool]]]:
    """Per detector and parameter: (old, new, exceeds tolerance). Inputs are 'detectors' dicts from log entries.
    Keys 'E@ch<N>' give the assigned energy at channel N."""
    out = {}
    for d in new:
        if d not in old:
            continue
        out[d] = {}
        for k in TRACKED:
            o, n = old[d][k], new[d][k]
            change = abs(n - o) / abs(o) if k in RELATIVE and o else abs(n - o)
            out[d][k] = (o, n, bool(change > TOLERANCE[k]))
        for c in CHECK_CHANNELS:
            o, n = old[d]["energy_at_ch"][str(c)], new[d]["energy_at_ch"][str(c)]
            out[d][f"E@ch{c}"] = (o, n, bool(abs(n - o) / o > SCALE_TOLERANCE))
    return out


def drift_report(epoch_a: str, epoch_b: str, path: Path = LOG_PATH) -> str:
    log = {e["epoch"]: e for e in read_log(path)}
    cmp = compare(log[epoch_a]["detectors"], log[epoch_b]["detectors"])
    lines = [f"Detector drift {epoch_a} ({log[epoch_a]['valid_from']}) -> {epoch_b} ({log[epoch_b]['valid_from']})"]
    for d, row in cmp.items():
        flags = [k for k, (_, _, bad) in row.items() if bad]
        lines.append(f"  {d}: " + ", ".join(f"{k} {o:.4g}->{n:.4g}{'*' if bad else ''}" for k, (o, n, bad) in row.items() if k.startswith("E@") or k == "threshold_ch")
                     + (f"   DRIFT in: {', '.join(flags)}" if flags else "   stable"))
    return "\n".join(lines)
