"""Per-scan automatic *detector* energy calibration - the applied SDD
gain/offset store (phase F).

"Detector" energy calibration is the SDD channel->energy mapping only; the
incident (monochromator) energy calibration is a different thing and is not
implemented here.

The cross-detector check (:mod:`sgmcore.calibcheck`, surfaced by
``viewer.calibration_report``) is *decided* automatically: for every
detector the weighted fit from the shared element lines is applied when it
is trustworthy, and the stored calibration is kept otherwise (:func:`sgmcore.calibcheck.auto_decide`).
The determination - and the report it was made from - is recorded here, in
its own tables, separate from the catalogue and from the stored detector
profiles. The viewer applies the recorded values to every energy conversion
of that scan; nothing is ever written back into beamline data or the stored
calibration (XRF_VIEWER_PLAN.md phase F).

This module is the thin persistence layer; ``web.py`` exposes it as the
``/calibration/auto`` API and injects the applied values into
``viewer.calibration_for``. The legacy manual-acceptance store
(:mod:`sgmviewer.calib_override`) is untouched: it is no longer read by
the UI, kept only for API compatibility.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS energy_calibration (
    scan_id       INTEGER NOT NULL,
    det           TEXT    NOT NULL,
    gain          REAL    NOT NULL,   -- applied gain (eV/channel)
    offset        REAL    NOT NULL,   -- applied offset (eV)
    stored_gain   REAL,               -- profile gain the decision was made from
    stored_offset REAL,               -- profile offset the decision was made from
    applied       INTEGER NOT NULL,   -- 1 = auto-applied fit; 0 = stored kept
    reason        TEXT,               -- the decision basis (auto_decide)
    state         TEXT,               -- detector state at determination time
    n_agree       INTEGER,            -- lines agreeing with the fit within tol
    n_lines       INTEGER,            -- lines the fit used
    tol_ev        REAL,               -- the agreement tolerance (eV)
    outliers      TEXT,               -- JSON: lines disagreeing with the fit
    created_at    TEXT,
    PRIMARY KEY (scan_id, det)
);

CREATE TABLE IF NOT EXISTS energy_calibration_report (
    scan_id    INTEGER PRIMARY KEY,
    ev         REAL,                  -- excitation energy the check ran at
    report     TEXT NOT NULL,         -- JSON of viewer.calibration_report
    created_at TEXT,
    algo       TEXT                   -- algorithm version of the
                                      -- determination (staleness stamp: a
                                      -- scan is fresh iff this equals the
                                      -- current ALGO_VERSION - including
                                      -- featureless scans whose evidence is
                                      -- empty, which the evidence rows alone
                                      -- cannot tell apart)
);

CREATE TABLE IF NOT EXISTS calibration_evidence (
    scan_id       INTEGER NOT NULL,
    det           TEXT    NOT NULL,
    gain          REAL,               -- evidence estimate (eV/channel)
    offset        REAL,               -- evidence estimate (eV)
    sigma_gain    REAL,               -- posterior 1-sigma (eV/channel)
    sigma_offset  REAL,               -- posterior 1-sigma (eV)
    sigma500      REAL,               -- energy sigma at 500 eV (eV)
    sigma1000     REAL,               -- energy sigma at 1000 eV (eV)
    n_anchors     INTEGER,            -- matched anchors (absolute + coincidence)
    methods       TEXT,               -- JSON list of contributing sources
    margin        REAL,               -- hypothesis sharpness
    quality       REAL,               -- 0..1
    trusted       INTEGER NOT NULL,   -- 1 = evidence-backed (guards passed)
    notes         TEXT,               -- JSON list of human-readable reasons
    ev            REAL,               -- excitation energy it was computed at
    algo          TEXT    NOT NULL,   -- algorithm version (bump invalidates)
    created_at    TEXT,
    PRIMARY KEY (scan_id, det)
);

CREATE TABLE IF NOT EXISTS calibration_epoch (
    project       TEXT    NOT NULL,
    det           TEXT    NOT NULL,
    seq           INTEGER NOT NULL,   -- epoch number within the detector
    t0            TEXT,               -- first scan ts pooled into the epoch
    t1            TEXT,               -- last scan ts pooled into the epoch
    gain          REAL,               -- pooled gain (eV/channel)
    offset        REAL,               -- pooled offset (eV)
    sigma_gain    REAL,               -- pooled 1-sigma (eV/channel)
    sigma_offset  REAL,               -- pooled 1-sigma (eV)
    sigma500      REAL,               -- energy sigma at 500 eV (eV)
    sigma1000     REAL,               -- energy sigma at 1000 eV (eV)
    n_scans       INTEGER,            -- scans pooled into the epoch
    n_dev         INTEGER,            -- deviating/unusable scans received
    weak          INTEGER NOT NULL,   -- 1 = sigma above tolerance: unverified
    scan_ids      TEXT,               -- JSON list of the pooled scan ids
    algo          TEXT    NOT NULL,   -- evidence algorithm version pooled
    created_at    TEXT,
    PRIMARY KEY (project, det, seq)
);
"""

#: algorithm version of the phase G evidence. Bumping it invalidates stored
#: evidence (a scan is re-determined on next access). g2c-1: the explicit
#: two-stage pipeline (sgmcore.calibevidence.two_stage) - stage 1 registers
#: the detectors on coincidence alone, stage 2 assigns the global energy
#: scale on the aligned frame - over the peak engine's raw ID-free peak list
#: (observed positions, so a detector stored tens of eV off is recoverable)
#: with the plausibility-band/anchor guards (Dec 2026 re-evaluation). Still
#: advisory: application stays phase F's auto_decide until the G5 sweep.
ALGO_VERSION = "g2c-1"

# Columns added after the first release of the table; applied idempotently so
# an existing database picks them up without a manual migration step.
_EXTRA_COLS = {
    "n_agree": "INTEGER",
    "n_lines": "INTEGER",
    "tol_ev": "REAL",
    "outliers": "TEXT",
    # phase G: where the applied value came from and how sure we are
    "source": "TEXT",   # own | epoch | stored
    "sigma500": "REAL",
    "sigma1000": "REAL",
    # phase G3: the evidence-pooled resolution of the scan's calibration
    # (advisory until the G5 shadow sweep arms the gate): which source the
    # project epochs resolve to, whether the scan's own estimate deviates
    # from its epoch, and which epoch that was
    "resolved_source": "TEXT",   # own | epoch | stored
    "deviates": "INTEGER",       # 1 = own estimate disagrees with epoch
    "epoch_seq": "INTEGER",      # the covering epoch's seq (NULL: none)
}


def _connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path, timeout=30.0)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    have = {r["name"] for r in
            con.execute("PRAGMA table_info(energy_calibration)")}
    for col, typ in _EXTRA_COLS.items():
        if col not in have:
            con.execute(f"ALTER TABLE energy_calibration ADD COLUMN {col} {typ}")
    # the report table gained its algo stamp after the first release (the
    # staleness marker for featureless scans, whose evidence is empty)
    have_rep = {r["name"] for r in
                con.execute("PRAGMA table_info(energy_calibration_report)")}
    if "algo" not in have_rep:
        con.execute("ALTER TABLE energy_calibration_report ADD COLUMN algo TEXT")
    # one-time backfill, keyed on "any stamp still NULL" rather than "column
    # just added": a determination whose evidence is stored keeps its stamp
    # (no re-determination on the first access after the upgrade), while
    # featureless / phase F-era reports stay NULL -> stale. Keying on the
    # NULLs also heals a DB whose first migration added the column but lost
    # the backfill (the UPDATE below is DML and must be committed - close()
    # without commit rolls it back, while the ALTER auto-commits).
    if con.execute("SELECT 1 FROM energy_calibration_report "
                   "WHERE algo IS NULL LIMIT 1").fetchone():
        con.execute(
            """UPDATE energy_calibration_report
                  SET algo = (SELECT e.algo FROM calibration_evidence e
                               WHERE e.scan_id =
                                         energy_calibration_report.scan_id
                               ORDER BY e.det LIMIT 1)
                WHERE algo IS NULL""")
        con.commit()
    return con


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _num(v, name: str, positive: bool = False) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {v!r}") from exc
    if not math.isfinite(v) or (positive and v <= 0):
        kind = "a positive finite number" if positive else "finite"
        raise ValueError(f"{name} must be {kind}, got {v!r}")
    return v


def replace_decisions(db_path: str, scan_id: int, decisions: dict,
                      ev=None, report=None, evidence=None, algo=None) -> dict:
    """Write one scan's determination, replacing any previous one.

    ``decisions`` maps detector -> the applied-calibration record
    (``gain``, ``offset``, ``applied``, ``reason``, ``state``,
    ``stored_gain``, ``stored_offset``, ``n_agree``, ``n_lines``, ``tol_ev``,
    ``outliers``, and phase G ``source``/``sigma500``/``sigma1000``);
    ``report`` is the JSON-serialisable ``viewer.calibration_report`` the
    decisions were made from; ``evidence`` (phase G) maps detector -> the
    :func:`sgmcore.calibevidence.Evidence` dict (asdict form) and is stored
    in ``calibration_evidence`` in the same transaction, tagged with
    ``algo`` so a version bump invalidates and recomputes it. The rows are
    written in one transaction, so a reader never sees half a determination.

    Raises ``ValueError`` on a non-finite / non-positive gain or offset so a
    corrupt decision can never be stored.
    """
    if not decisions:
        raise ValueError("no decisions to store")
    rows = []
    for det, d in sorted(decisions.items()):
        if not det or not str(det).startswith("sdd"):
            raise ValueError(f"unknown detector {det!r}")
        gain = _num(d.get("gain"), "gain", positive=True)
        offset = _num(d.get("offset"), "offset")
        stored_gain = d.get("stored_gain")
        stored_offset = d.get("stored_offset")
        tol = d.get("tol_ev")
        rows.append((int(scan_id), str(det), gain, offset,
                     None if stored_gain is None else _num(stored_gain, "stored_gain"),
                     None if stored_offset is None else _num(stored_offset, "stored_offset"),
                     1 if d.get("applied") else 0,
                     d.get("reason"), d.get("state"),
                     d.get("n_agree"), d.get("n_lines"),
                     None if tol is None else float(tol),
                     json.dumps(d.get("outliers") or []), _now(),
                     d.get("source"),
                     None if d.get("sigma500") is None else float(d["sigma500"]),
                     None if d.get("sigma1000") is None else float(d["sigma1000"]),
                     d.get("resolved_source"),
                     None if d.get("deviates") is None else (1 if d["deviates"] else 0),
                     None if d.get("epoch_seq") is None else int(d["epoch_seq"])))
    ev_rows = []
    for det, e in sorted((evidence or {}).items()):
        if not det or not str(det).startswith("sdd"):
            raise ValueError(f"unknown detector {det!r}")
        gain = e.get("gain")
        offset = e.get("offset")
        ev_rows.append((
            int(scan_id), str(det),
            None if gain is None else _num(gain, "evidence gain", positive=True),
            None if offset is None else _num(offset, "evidence offset"),
            None if e.get("sigma_gain") is None else float(e["sigma_gain"]),
            None if e.get("sigma_offset") is None else float(e["sigma_offset"]),
            None if e.get("sigma500") is None else float(e["sigma500"]),
            None if e.get("sigma1000") is None else float(e["sigma1000"]),
            e.get("n_anchors"),
            json.dumps(e.get("methods") or []),
            None if e.get("margin") is None else float(e["margin"]),
            None if e.get("quality") is None else float(e["quality"]),
            1 if e.get("trusted") else 0,
            json.dumps(e.get("notes") or []),
            None if ev is None else float(ev),
            str(algo or "unknown"), _now()))
    con = _connect(db_path)
    try:
        con.execute("BEGIN")
        con.execute("DELETE FROM energy_calibration WHERE scan_id = ?",
                    (int(scan_id),))
        con.executemany(
            """INSERT INTO energy_calibration
               (scan_id, det, gain, offset, stored_gain, stored_offset,
                applied, reason, state, n_agree, n_lines, tol_ev, outliers,
                created_at, source, sigma500, sigma1000, resolved_source,
                deviates, epoch_seq)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?)""", rows)
        con.execute("DELETE FROM calibration_evidence WHERE scan_id = ?",
                    (int(scan_id),))
        if ev_rows:
            con.executemany(
                """INSERT INTO calibration_evidence
                   (scan_id, det, gain, offset, sigma_gain, sigma_offset,
                    sigma500, sigma1000, n_anchors, methods, margin, quality,
                    trusted, notes, ev, algo, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ev_rows)
        if report is not None:
            con.execute(
                """INSERT OR REPLACE INTO energy_calibration_report
                   (scan_id, ev, report, created_at, algo)
                   VALUES (?, ?, ?, ?, ?)""",
                (int(scan_id), None if ev is None else float(ev),
                 json.dumps(report), _now(), str(algo or "unknown")))
        con.commit()
    finally:
        con.close()
    return {"scan_id": int(scan_id), "n": len(rows),
            "applied": [d for d, r in sorted(decisions.items()) if r.get("applied")],
            "ev": None if ev is None else float(ev)}


def get_decisions(db_path: str, scan_id: int) -> dict[str, dict]:
    """The stored determination for a scan: {det: decision} (may be {})."""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """SELECT det, gain, offset, stored_gain, stored_offset, applied,
                      reason, state, n_agree, n_lines, tol_ev, outliers,
                      created_at, source, sigma500, sigma1000,
                      resolved_source, deviates, epoch_seq
                 FROM energy_calibration WHERE scan_id = ? ORDER BY det""",
            (int(scan_id),)).fetchall()
    finally:
        con.close()
    out = {}
    for r in rows:
        try:
            outliers = json.loads(r["outliers"]) if r["outliers"] else []
        except (json.JSONDecodeError, TypeError):
            outliers = []
        out[r["det"]] = {"gain": r["gain"], "offset": r["offset"],
                         "stored_gain": r["stored_gain"],
                         "stored_offset": r["stored_offset"],
                         "applied": bool(r["applied"]), "reason": r["reason"],
                         "state": r["state"],
                         "n_agree": r["n_agree"], "n_lines": r["n_lines"],
                         "tol_ev": r["tol_ev"], "outliers": outliers,
                         "source": r["source"],
                         "sigma500": r["sigma500"],
                         "sigma1000": r["sigma1000"],
                         "resolved_source": r["resolved_source"],
                         "deviates": (None if r["deviates"] is None
                                      else bool(r["deviates"])),
                         "epoch_seq": r["epoch_seq"],
                         "created_at": r["created_at"]}
    return out


def get_evidence(db_path: str, scan_id: int) -> dict[str, dict]:
    """The persisted phase G evidence for a scan: {det: evidence} (may {})."""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """SELECT det, gain, offset, sigma_gain, sigma_offset, sigma500,
                      sigma1000, n_anchors, methods, margin, quality, trusted,
                      notes, ev, algo, created_at
                 FROM calibration_evidence WHERE scan_id = ? ORDER BY det""",
            (int(scan_id),)).fetchall()
    finally:
        con.close()
    out = {}
    for r in rows:
        try:
            methods = json.loads(r["methods"]) if r["methods"] else []
            notes = json.loads(r["notes"]) if r["notes"] else []
        except (json.JSONDecodeError, TypeError):
            methods, notes = [], []
        out[r["det"]] = {
            "det": r["det"], "gain": r["gain"], "offset": r["offset"],
            "sigma_gain": r["sigma_gain"], "sigma_offset": r["sigma_offset"],
            "sigma500": r["sigma500"], "sigma1000": r["sigma1000"],
            "n_anchors": r["n_anchors"], "methods": methods,
            "margin": r["margin"], "quality": r["quality"],
            "trusted": bool(r["trusted"]), "notes": notes,
            "ev": r["ev"], "algo": r["algo"], "created_at": r["created_at"]}
    return out


def evidence_algo(db_path: str, scan_id: int) -> str | None:
    """The algorithm version the scan's evidence was computed with
    (None when there is none). Callers compare against :data:`ALGO_VERSION`
    to decide whether the evidence is stale."""
    con = _connect(db_path)
    try:
        row = con.execute(
            "SELECT algo FROM calibration_evidence WHERE scan_id = ? "
            "ORDER BY det LIMIT 1", (int(scan_id),)).fetchone()
    finally:
        con.close()
    return row["algo"] if row else None


def report_algo(db_path: str, scan_id: int) -> str | None:
    """The algorithm version the scan's *determination* was made with
    (None when there is none). This - not :func:`evidence_algo` - is the
    staleness marker: a scan is fresh iff this equals the current
    :data:`ALGO_VERSION`, which also covers featureless scans whose
    determination produced no evidence rows at all (the phase G4 job and
    the /calibration/auto endpoint skip exactly those)."""
    con = _connect(db_path)
    try:
        row = con.execute(
            "SELECT algo FROM energy_calibration_report WHERE scan_id = ?",
            (int(scan_id),)).fetchone()
    finally:
        con.close()
    return row["algo"] if row else None


def applied_map(db_path: str, scan_id: int) -> dict[str, dict]:
    """The calibration to apply for a scan: {det: {gain, offset}} - only the
    detectors whose auto decision was ``applied`` (the rest keep their stored
    profile, so they must not appear here)."""
    return {det: {"gain": d["gain"], "offset": d["offset"]}
            for det, d in get_decisions(db_path, scan_id).items()
            if d["applied"]}


def has_report(db_path: str, scan_id: int) -> bool:
    con = _connect(db_path)
    try:
        row = con.execute(
            "SELECT 1 FROM energy_calibration_report WHERE scan_id = ?",
            (int(scan_id),)).fetchone()
    finally:
        con.close()
    return row is not None


def get_report(db_path: str, scan_id: int) -> dict | None:
    """The persisted determination report: {ev, report, created_at} or None."""
    con = _connect(db_path)
    try:
        row = con.execute(
            """SELECT ev, report, created_at
                 FROM energy_calibration_report WHERE scan_id = ?""",
            (int(scan_id),)).fetchone()
    finally:
        con.close()
    if row is None:
        return None
    try:
        parsed = json.loads(row["report"])
    except (json.JSONDecodeError, TypeError):
        return None
    return {"ev": row["ev"], "report": parsed, "created_at": row["created_at"]}


def clear(db_path: str, scan_id: int) -> dict:
    """Remove a scan's determination (decisions + evidence + report)."""
    con = _connect(db_path)
    try:
        con.execute("DELETE FROM energy_calibration WHERE scan_id = ?",
                    (int(scan_id),))
        con.execute("DELETE FROM calibration_evidence WHERE scan_id = ?",
                    (int(scan_id),))
        con.execute("DELETE FROM energy_calibration_report WHERE scan_id = ?",
                    (int(scan_id),))
        con.commit()
    finally:
        con.close()
    return {"scan_id": int(scan_id), "removed": True}


def update_resolution(db_path: str, scan_id: int, resolutions: dict) -> dict:
    """Persist the phase G resolution of a scan's decisions: per detector
    ``{resolved_source, deviates, epoch_seq}`` (from
    :func:`sgmcore.calibepoch.resolve`). Only the three resolution columns
    are touched; the determination itself stays as decided."""
    if not resolutions:
        return {"scan_id": int(scan_id), "updated": 0}
    con = _connect(db_path)
    try:
        con.execute("BEGIN")
        n = 0
        for det, r in sorted(resolutions.items()):
            if not det or not str(det).startswith("sdd"):
                raise ValueError(f"unknown detector {det!r}")
            cur = con.execute(
                """UPDATE energy_calibration
                      SET resolved_source = ?, deviates = ?, epoch_seq = ?
                    WHERE scan_id = ? AND det = ?""",
                (r.get("resolved_source"),
                 None if r.get("deviates") is None
                 else (1 if r["deviates"] else 0),
                 None if r.get("epoch_seq") is None else int(r["epoch_seq"]),
                 int(scan_id), str(det)))
            n += cur.rowcount
        con.commit()
    finally:
        con.close()
    return {"scan_id": int(scan_id), "updated": n}


def replace_project_epochs(db_path: str, project: str, det_epochs: dict,
                           algo: str | None = None) -> dict:
    """Replace a project's epochs with ``{det: [epoch, ...]}`` (the output
    of :func:`sgmcore.calibepoch.build_epochs`), one transaction. Epochs
    are project-keyed: writing one project never touches another."""
    if not project:
        raise ValueError("project is required")
    rows = []
    for det in sorted(det_epochs or {}):
        if not det or not str(det).startswith("sdd"):
            raise ValueError(f"unknown detector {det!r}")
        for e in det_epochs[det]:
            rows.append((str(project), str(det), int(e.get("seq") or 0),
                         e.get("t0"), e.get("t1"),
                         None if e.get("gain") is None else float(e["gain"]),
                         None if e.get("offset") is None else float(e["offset"]),
                         None if e.get("sigma_gain") is None
                         else float(e["sigma_gain"]),
                         None if e.get("sigma_offset") is None
                         else float(e["sigma_offset"]),
                         None if e.get("sigma500") is None
                         else float(e["sigma500"]),
                         None if e.get("sigma1000") is None
                         else float(e["sigma1000"]),
                         e.get("n_scans"), e.get("n_dev"),
                         1 if e.get("weak") else 0,
                         json.dumps(e.get("scan_ids") or []),
                         str(algo or "unknown"), _now()))
    con = _connect(db_path)
    try:
        con.execute("BEGIN")
        con.execute("DELETE FROM calibration_epoch WHERE project = ?",
                    (str(project),))
        if rows:
            con.executemany(
                """INSERT INTO calibration_epoch
                   (project, det, seq, t0, t1, gain, offset, sigma_gain,
                    sigma_offset, sigma500, sigma1000, n_scans, n_dev, weak,
                    scan_ids, algo, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                           ?)""", rows)
        con.commit()
    finally:
        con.close()
    return {"project": str(project), "n": len(rows),
            "dets": sorted(det_epochs or {})}


def get_project_epochs(db_path: str, project: str) -> dict:
    """A project's stored epochs: ``{det: [epoch, ...]}`` ordered by seq
    (may be {} when the project has none)."""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """SELECT det, seq, t0, t1, gain, offset, sigma_gain, sigma_offset,
                      sigma500, sigma1000, n_scans, n_dev, weak, scan_ids,
                      algo, created_at
                 FROM calibration_epoch WHERE project = ?
                ORDER BY det, seq""", (str(project),)).fetchall()
    finally:
        con.close()
    out: dict[str, list] = {}
    for r in rows:
        try:
            scan_ids = json.loads(r["scan_ids"]) if r["scan_ids"] else []
        except (json.JSONDecodeError, TypeError):
            scan_ids = []
        out.setdefault(r["det"], []).append(
            {"det": r["det"], "seq": r["seq"], "t0": r["t0"], "t1": r["t1"],
             "gain": r["gain"], "offset": r["offset"],
             "sigma_gain": r["sigma_gain"], "sigma_offset": r["sigma_offset"],
             "sigma500": r["sigma500"], "sigma1000": r["sigma1000"],
             "n_scans": r["n_scans"], "n_dev": r["n_dev"],
             "weak": bool(r["weak"]), "scan_ids": scan_ids,
             "algo": r["algo"], "created_at": r["created_at"]})
    return out


def clear_project_epochs(db_path: str, project: str) -> dict:
    """Remove a project's epochs (its evidence stays; epochs recompute
    from it)."""
    con = _connect(db_path)
    try:
        con.execute("DELETE FROM calibration_epoch WHERE project = ?",
                    (str(project),))
        con.commit()
    finally:
        con.close()
    return {"project": str(project), "removed": True}


def project_evidence(db_path: str, project: str, algo: str | None = None,
                     ) -> list[dict]:
    """Every scan's persisted evidence for a project, joined with the
    catalogue timestamp and name (epochs order by the timestamp, the G4
    timeline plots it): one dict per (scan, det) with ``scan_id, name, det,
    gain, offset, sigma_gain, sigma_offset, sigma500, sigma1000, trusted,
    quality, ts``. Only rows stamped ``algo`` are returned (a version bump
    invalidates them; None defaults to :data:`ALGO_VERSION`)."""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """SELECT e.scan_id, e.det, e.gain, e.offset, e.sigma_gain,
                      e.sigma_offset, e.sigma500, e.sigma1000, e.trusted,
                      e.quality, s.ts, s.name
                 FROM calibration_evidence e
                 JOIN scans s ON s.id = e.scan_id
                WHERE s.project = ? AND e.algo = ?
                ORDER BY s.ts, e.scan_id, e.det""",
            (str(project), str(algo or ALGO_VERSION))).fetchall()
    finally:
        con.close()
    return [{"scan_id": r["scan_id"], "name": r["name"], "det": r["det"],
             "gain": r["gain"], "offset": r["offset"],
             "sigma_gain": r["sigma_gain"], "sigma_offset": r["sigma_offset"],
             "sigma500": r["sigma500"], "sigma1000": r["sigma1000"],
             "trusted": bool(r["trusted"]), "quality": r["quality"],
             "ts": r["ts"]} for r in rows]