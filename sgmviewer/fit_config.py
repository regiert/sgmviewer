"""Per-scan fit configurations — the Phase E persistence store.

The fit-configuration window (periodic table, start intensities, log/linear)
lets the scientist assemble a fit setup per scan. Configurations are recorded
here — in their own table, keyed by (scan_id, name) — so a setup can be
reloaded for the same scan or applied as a template to another scan. Nothing
is ever written back into beamline data, and a saved configuration only ever
*seeds* the fit: the NNLS solve stays the scientist's explicit "run fit".

What a configuration stores (XRF_VIEWER_PLAN.md Phase E):

* ``elements`` - the selected emission-line names (sgmcore.xrf.LINES);
* ``features`` - the model features (ELASTIC / BACKGROUND / NOISE / PILEUP);
* ``starts``   - per-line start-intensity *multipliers* of the auto-estimated
  start. Multipliers, not absolute amplitudes: they are spectrum-independent,
  so a template keeps its meaning when applied to another scan (the window
  re-estimates the auto-start from each spectrum and scales it);
* ``yscale``   - the fit plot's y axis ("log" | "linear", default "log").

Validation is strict and explicit: an unknown line, a start key that is not
among the selected elements, a negative or non-finite multiplier or an unknown
yscale is a ``ValueError`` (the API answers 422) — never a silent drop.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS fit_config (
    scan_id    INTEGER NOT NULL,
    name       TEXT    NOT NULL,
    elements   TEXT    NOT NULL,   -- JSON list of emission-line names
    features   TEXT    NOT NULL,   -- JSON list of model-feature ids
    starts     TEXT    NOT NULL,   -- JSON {line: start-intensity multiplier}
    yscale     TEXT    NOT NULL,   -- 'log' | 'linear'
    note       TEXT,
    created_at TEXT,
    PRIMARY KEY (scan_id, name)
);
"""

#: Model features a configuration may carry (the viewer's fit vocabulary).
FEATURES = frozenset({"ELASTIC", "BACKGROUND", "NOISE", "PILEUP"})
YSCALES = ("log", "linear")
DEFAULT_YSCALE = "log"
MAX_NAME_LEN = 64
#: Sanity cap on a start multiplier: beyond this a "start" is a different fit,
#: not a nudge, and it is far more likely a typo than an intent.
MAX_START = 100.0


def _connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path, timeout=30.0)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate(name, elements, features, starts, yscale, known_lines, note=None):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("config name must be a non-empty string")
    name = name.strip()
    if len(name) > MAX_NAME_LEN:
        raise ValueError(f"config name too long (max {MAX_NAME_LEN} chars)")
    if not isinstance(elements, list) or not all(isinstance(x, str) for x in elements):
        raise ValueError("elements must be a list of line names")
    if known_lines is not None:
        unknown = [x for x in elements if x not in known_lines]
        if unknown:
            raise ValueError(f"unknown emission line(s): {', '.join(unknown)}")
    if not isinstance(features, list) or not all(isinstance(x, str) for x in features):
        raise ValueError("features must be a list of feature ids")
    bad = [x for x in features if x not in FEATURES]
    if bad:
        raise ValueError(f"unknown feature(s): {', '.join(bad)}")
    if not isinstance(starts, dict):
        raise ValueError("starts must be an object {line: multiplier}")
    sel = set(elements)
    for k, v in starts.items():
        if k not in sel:
            raise ValueError(f"start for {k!r} but {k!r} is not among the selected elements")
        try:
            v = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"start for {k!r} must be a number, got {v!r}") from exc
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"start for {k!r} must be finite and >= 0, got {v!r}")
        if v > MAX_START:
            raise ValueError(f"start for {k!r} unreasonably large (max {MAX_START}), got {v!r}")
    if yscale not in YSCALES:
        raise ValueError(f"yscale must be one of {YSCALES}, got {yscale!r}")
    if note is not None and not isinstance(note, str):
        raise ValueError(f"note must be a string or null, got {note!r}")
    if len(note or "") > 512:
        raise ValueError("note too long (max 512 chars)")
    return name, list(elements), list(features), {str(k): float(v) for k, v in starts.items()}, yscale


def set_config(db_path: str, scan_id: int, name, elements, features, starts,
               yscale=DEFAULT_YSCALE, note=None, known_lines=None) -> dict:
    """Save (upsert by name) one scan's fit configuration. Returns the stored
    config. Raises ``ValueError`` on anything it would otherwise silently drop
    (unknown line, start off the selection, bad yscale, ...)."""
    name, elements, features, starts, yscale = _validate(
        name, elements, features, starts, yscale, known_lines, note)
    con = _connect(db_path)
    try:
        con.execute(
            """INSERT OR REPLACE INTO fit_config
               (scan_id, name, elements, features, starts, yscale, note, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (int(scan_id), name, json.dumps(elements), json.dumps(features),
             json.dumps(starts), yscale, note, _now()))
        con.commit()
    finally:
        con.close()
    return {"scan_id": int(scan_id), "name": name, "elements": elements,
            "features": features, "starts": starts, "yscale": yscale,
            "note": note}


def _row_to_config(r: sqlite3.Row) -> dict:
    return {"scan_id": r["scan_id"], "name": r["name"],
            "elements": json.loads(r["elements"]),
            "features": json.loads(r["features"]),
            "starts": json.loads(r["starts"]),
            "yscale": r["yscale"], "note": r["note"],
            "created_at": r["created_at"]}


def get_configs(db_path: str, scan_id: int) -> dict[str, dict]:
    """Every fit configuration saved for a scan: {name: config}."""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """SELECT scan_id, name, elements, features, starts, yscale,
                      note, created_at
                 FROM fit_config WHERE scan_id = ? ORDER BY name""",
            (int(scan_id),)).fetchall()
    finally:
        con.close()
    return {r["name"]: _row_to_config(r) for r in rows}


def clear_config(db_path: str, scan_id: int, name: str) -> dict:
    """Remove one saved configuration. Idempotent: removing an absent name is
    not an error."""
    con = _connect(db_path)
    try:
        cur = con.execute("DELETE FROM fit_config WHERE scan_id = ? AND name = ?",
                          (int(scan_id), str(name)))
        con.commit()
        removed = cur.rowcount > 0
    finally:
        con.close()
    return {"scan_id": int(scan_id), "name": str(name), "removed": removed}


def list_configs(db_path: str) -> list[dict]:
    """Every saved configuration across scans, newest first, joined with the
    catalogue's project/scan name (templates list). Scan metadata is left out
    when the catalogue cannot be read - the configuration itself is the point."""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """SELECT f.scan_id, f.name, f.elements, f.features, f.starts,
                      f.yscale, f.note, f.created_at,
                      s.project AS project, s.name AS scan_name
                 FROM fit_config f LEFT JOIN scans s ON s.id = f.scan_id
                ORDER BY f.created_at DESC, f.scan_id, f.name""").fetchall()
    finally:
        con.close()
    out = []
    for r in rows:
        cfg = _row_to_config(r)
        cfg["project"] = r["project"]
        cfg["scan_name"] = r["scan_name"]
        out.append(cfg)
    return out