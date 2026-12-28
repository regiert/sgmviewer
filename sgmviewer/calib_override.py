"""Per-scan energy-calibration overrides — the Phase D acceptance store.

The cross-detector calibration diagnostics (:mod:`sgmcore.calibcheck`, surfaced
by ``viewer.calibration_report``) only *propose* a gain/offset correction; they
never apply it and never touch the scan's data. When a user explicitly accepts a
proposal in the viewer, the corrected gain/offset is recorded here — in its own
table, separate from the catalogue and from the stored detector profiles.

This module is the thin persistence layer; ``web.py`` exposes it as the accept /
list / clear API and the dataset UI calls those. Nothing is ever written back
into beamline data or the stored calibration (XRF_VIEWER_PLAN.md Phase D).
"""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS calibration_override (
    scan_id    INTEGER NOT NULL,
    det        TEXT    NOT NULL,
    gain       REAL    NOT NULL,
    offset     REAL    NOT NULL,
    ev         REAL,               -- excitation energy the proposal was made at
    note       TEXT,
    created_at TEXT,
    PRIMARY KEY (scan_id, det)
);
"""


def _connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path, timeout=30.0)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def set_override(db_path: str, scan_id: int, det: str, gain, offset,
                 ev=None, note=None) -> dict:
    """Record the accepted gain/offset for one detector of one scan (upsert).

    Raises ``ValueError`` on an unknown detector label or a non-finite /
    non-positive gain so the API can answer 422 rather than store nonsense.
    """
    if not det or not str(det).startswith("sdd"):
        raise ValueError(f"unknown detector {det!r}")
    try:
        gain = float(gain)
        offset = float(offset)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"gain/offset must be numbers, got {gain!r}/{offset!r}") from exc
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError(f"gain must be a positive finite number, got {gain!r}")
    if not math.isfinite(offset):
        raise ValueError(f"offset must be finite, got {offset!r}")
    con = _connect(db_path)
    try:
        con.execute(
            """INSERT OR REPLACE INTO calibration_override
               (scan_id, det, gain, offset, ev, note, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (int(scan_id), str(det), gain, offset,
             None if ev is None else float(ev), note, _now()))
        con.commit()
    finally:
        con.close()
    return {"scan_id": int(scan_id), "det": str(det), "gain": gain,
            "offset": offset, "ev": ev, "note": note}


def get_overrides(db_path: str, scan_id: int) -> dict[str, dict]:
    """Accepted overrides for a scan: {det: {gain, offset, ev, note, created_at}}."""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """SELECT det, gain, offset, ev, note, created_at
                 FROM calibration_override WHERE scan_id = ? ORDER BY det""",
            (int(scan_id),)).fetchall()
    finally:
        con.close()
    return {r["det"]: {"gain": r["gain"], "offset": r["offset"], "ev": r["ev"],
                       "note": r["note"], "created_at": r["created_at"]}
            for r in rows}


def clear_override(db_path: str, scan_id: int, det: str | None = None) -> dict:
    """Remove one detector's override, or every override for the scan when
    ``det`` is None. Returns which detectors were removed."""
    if det is not None and (not det or not str(det).startswith("sdd")):
        raise ValueError(f"unknown detector {det!r}")
    con = _connect(db_path)
    try:
        if det is None:
            rows = con.execute(
                "SELECT det FROM calibration_override WHERE scan_id = ?",
                (int(scan_id),)).fetchall()
            removed = [r["det"] for r in rows]
            con.execute("DELETE FROM calibration_override WHERE scan_id = ?",
                        (int(scan_id),))
        else:
            con.execute(
                "DELETE FROM calibration_override WHERE scan_id = ? AND det = ?",
                (int(scan_id), str(det)))
            removed = [str(det)]
        con.commit()
    finally:
        con.close()
    return {"scan_id": int(scan_id), "removed": removed}