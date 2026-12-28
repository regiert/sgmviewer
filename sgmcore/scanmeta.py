"""Pure extraction of scan metadata from HDF5 attribute mappings.

Flat gen-3 scans (maps and surveys) carry no per-eV subdirectories, so the
catalogue cannot derive an energy range from the filesystem alone. Their
excitation energy and scan-plan name live in the h5's ``scan_metadata`` /
``stack_metadata`` group attributes. This module turns such a mapping into
plain values with no I/O of its own (the caller opens the file), which keeps
the logic unit-testable and the scanner's filesystem walk testable too.

The extraction chain mirrors the dataset viewer (viewer.get_info): an
explicit ``energy`` attribute first, then the beamline-state readback, then
an ``<N>eV`` token in the scan or h5 name. ``excitation_source`` records
which link fired so a wrong value can be traced; it is informational only.
"""

from __future__ import annotations

import json
import re

__all__ = ["extract_scan_meta"]

_EV_RE = re.compile(r"(\d+(?:\.\d+)?)\s*eV")

# keys inside the beamline-state dict that carry the monochromator readback
_BEAMLINE_KEYS = ("energy_readback", "energy", "mono_energy", "en")


def _text(v):
    """Decode bytes attrs so a mapping stays usable as plain strings."""
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return v


def _as_float(v):
    """Positive float or None (0 / garbage / None all mean "not set")."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def _beamline_excitation(md: dict):
    """Monochromator readback from the beamline-state attr, if present."""
    bs = md.get("Beamline state") or md.get("beamline_state")
    if isinstance(bs, str):
        try:
            bs = json.loads(bs)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
    if not isinstance(bs, dict):
        return None
    sg = bs.get("sgm_state") or bs.get("sgm") or {}
    if not isinstance(sg, dict):
        return None
    for key in _BEAMLINE_KEYS:
        exc = _as_float(sg.get(key))
        if exc is not None:
            return exc
    return None


def extract_scan_meta(md, *, scan_name: str = "", h5_name: str = "") -> dict:
    """Extract scan metadata from an h5 attribute mapping.

    *md* is the attribute mapping (group attrs, file attrs or their merge;
    bytes values are tolerated). Returns::

        {"excitation": float | None,     # monochromator energy in eV
         "excitation_source": str | None,  # energy|beamline|scan_name|h5_name
         "plan_name": str | None,        # e.g. "map"
         "plan_type": str | None}        # e.g. "generator"

    Nothing raises: an absent or unreadable mapping yields None values.
    """
    md = {_text(k): _text(v) for k, v in dict(md).items()}
    exc = _as_float(md.get("energy"))
    source = "energy" if exc is not None else None
    if exc is None:
        exc = _beamline_excitation(md)
        source = "beamline" if exc is not None else None
    if exc is None:
        m = _EV_RE.search(scan_name or "")
        if m:
            exc, source = float(m.group(1)), "scan_name"
    if exc is None:
        m = _EV_RE.search(h5_name or "")
        if m:
            exc, source = float(m.group(1)), "h5_name"
    plan_name, plan_type = md.get("plan_name"), md.get("plan_type")
    return {"excitation": exc, "excitation_source": source,
            "plan_name": plan_name or None, "plan_type": plan_type or None}