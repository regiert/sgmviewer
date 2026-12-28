"""Scan health: collect, persist and serve (phase H1, SCAN_HEALTH_PLAN.md).

Thin layer around :mod:`sgmcore.health` (the pure decision logic). This
module walks one scan directory - stat only, detector payloads are never
opened - reads the h5 metadata through the viewer's cache, hands the plain
structure to ``sgmcore.health.assess`` and stores the verdict in its own
tables. Writes go to the app DB only; beamline data and stored detector
profiles are never touched.

The walk prefers the per-eV detector structure the catalogue scanner
captured for free while it stat'd the files (``scans.signals.structure``);
scans catalogued before that get a live stat pass instead (measured:
~0.4 s/scan on GPFS, background-job only).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone

from . import scanner, viewer

from sgmcore import health as health_core

__all__ = ["ALGO_VERSION", "collect_structure", "src_sig", "examine",
           "is_fresh", "store_unreadable", "project_health", "scan_health",
           "ensure_schema"]

#: algorithm version of the stored verdicts (delegates to sgmcore.health)
ALGO_VERSION = health_core.ALGO_VERSION

SCHEMA = """
CREATE TABLE IF NOT EXISTS scan_health (
    scan_id        INTEGER PRIMARY KEY,
    status         TEXT,          -- ok | warn | bad | incomplete | unreadable
    summary        TEXT,
    valid_fraction REAL,
    usable_json    TEXT,          -- JSON {"energies": [...], "usable": bool}
    tier           INTEGER,       -- deepest evidence tier examined
    algo           TEXT,          -- ALGO_VERSION the verdict was made with
    src_sig        TEXT,          -- catalogue fingerprint it was made from
    examined_at    TEXT
);
CREATE TABLE IF NOT EXISTS scan_health_finding (
    scan_id     INTEGER,
    code        TEXT,
    severity    TEXT,
    ev          REAL,
    det         TEXT,
    detail_json TEXT
);
CREATE INDEX IF NOT EXISTS scan_health_finding_scan
    ON scan_health_finding(scan_id);
"""

_SDD_RE = scanner.SDD_BIN_RE
_MCC_RE = scanner.MCC_FILE_RE
_EV_RE = scanner.EV_DIR_RE
#: bytes per sample / detector width -> pixel rows in a .bin file
_BIN_ITEMSIZE = 4


def _connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path, timeout=30.0)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def ensure_schema(db_path: str) -> None:
    """Create the health tables if they do not exist yet (idempotent)."""
    con = _connect(db_path)
    con.commit()
    con.close()


# --------------------------------------------------------------------------- #
# structure collection (stat-only; never opens a detector payload)
# --------------------------------------------------------------------------- #

def _dirs_from_raw(raw_dirs: dict) -> list:
    """Raw per-dir {dets: bytes} (the scanner's shape) -> the rows shape
    :func:`sgmcore.health.assess` consumes."""
    dirs = []
    for name, d in sorted(raw_dirs.items()):
        m = _EV_RE.search(name)
        if m:
            whole = int(m.group(1))
            frac = int(m.group(2)) / 100.0 if m.group(2) else 0.0
            ev: float | None = whole + frac
        else:
            ev = None
        dets = {det: b // (_BIN_ITEMSIZE * viewer.SDD_PIXELS)
                for det, b in (d.get("dets") or {}).items()}
        dirs.append({"name": name, "ev": ev, "dets": dets,
                     "has_mcc": bool(d.get("mcc")),
                     "n_files": int(d.get("n_files") or 0)})
    return dirs


def _stored_structure(signals: str | None, path: str) -> dict | None:
    """The scanner-captured structure, if it still matches the directory.

    One listdir of the scan dir verifies coverage (the eV subdir names are
    unchanged); the expensive per-eV recursion is then skipped entirely.
    Returns None when there is no usable stored structure.
    """
    if not signals:
        return None
    try:
        sig = json.loads(signals)
    except (ValueError, TypeError):
        return None
    stored = sig.get("structure")
    if not isinstance(stored, dict):
        return None
    sdirs = stored.get("dirs") or {}
    try:
        on_disk = {e.name for e in os.scandir(path)
                   if e.is_dir(follow_symlinks=False)}
    except OSError:
        return None
    ev_on_disk = {n for n in on_disk if _EV_RE.search(n)}
    if ev_on_disk:
        if set(sdirs) != ev_on_disk:
            return None          # dirs added/removed since the catalogue walk
    elif "." not in sdirs:
        return None
    return {"dirs": _dirs_from_raw(sdirs),
            "newest_mtime": stored.get("newest_mtime")}


def _live_structure(path: str) -> dict:
    """Stat-only walk of one scan dir (the backfill path)."""
    ev_names: dict[str, float] = {}
    try:
        entries = sorted(os.scandir(path), key=lambda e: e.name)
    except OSError:
        entries = []
    for e in entries:
        try:
            if e.is_dir(follow_symlinks=False) and _EV_RE.search(e.name):
                m = _EV_RE.search(e.name)
                whole = int(m.group(1))
                frac = int(m.group(2)) / 100.0 if m.group(2) else 0.0
                ev_names[e.name] = whole + frac
        except OSError:
            continue
    _total, _nfiles, structure = scanner.scan_dir_stats(path, set(ev_names))
    return {"dirs": _dirs_from_raw(structure["dirs"]),
            "newest_mtime": structure["newest_mtime"]}


def _i0_trace(dir_path: str) -> list | None:
    """The I0 column (field 0) of the newest ``mcc_flyer_*.csv`` in *dir_path*.

    Trace statistics only - the file is read line by line and just the
    first field is parsed (the viewer's full 8-channel parse is not needed
    here). Traces longer than ``sgmcore.health.I0_MAX_SAMPLES`` are
    strided down, always keeping the final sample (a collapse is a
    *sustained tail*, so the end of the trace must survive). None when no
    csv exists or none carries a numeric row.
    """
    try:
        files = [e for e in os.scandir(dir_path)
                 if _MCC_RE.match(e.name) and e.name.endswith(".csv")]
    except OSError:
        return None
    if not files:
        return None
    # newest file wins (same rule as viewer.parse_mcc)
    best, best_mt = None, -1.0
    for e in files:
        try:
            mt = e.stat().st_mtime
        except OSError:
            continue
        if mt > best_mt:
            best, best_mt = e, mt
    if best is None:
        return None
    vals: list = []
    try:
        with open(best.path, newline="") as fh:
            for line in fh:
                head = line.split(",", 1)[0].strip()
                if not head or head.startswith("#"):
                    continue
                try:
                    vals.append(float(head))
                except ValueError:
                    continue
    except OSError:
        return None
    if not vals:
        return None
    cap = health_core.I0_MAX_SAMPLES
    if len(vals) > cap:
        last = vals[-1]
        stride = -(-len(vals) // cap)          # ceil division
        vals = vals[::stride]
        if vals[-1] != last:
            vals.append(last)
    return vals


def _metadata(path: str, metadata_fn=None) -> dict:
    """h5 metadata through the viewer cache; empty on any failure."""
    fn = metadata_fn or viewer.get_info_cached
    out = {"kind": "map", "intended": None, "completed": [],
           "is_complete": None, "n_points": None,
           "ring": [], "h5_error": None}
    try:
        info = fn(path)
    except Exception:  # noqa: BLE001 - health never sinks on unreadable h5
        return out
    try:
        out["kind"] = info.kind if info.kind in ("stack", "map") else "map"
        out["intended"] = list(info.intended_energies or []) or None
        out["completed"] = list(info.completed_energies or [])
        out["is_complete"] = bool(info.is_complete)
        out["n_points"] = int(info.n_points) if info.n_points else None
        # Tier 1 (H2): ring current and h5 readability ride on the same
        # cached info object - no extra I/O.
        out["ring"] = _numlist(getattr(info, "ring_current", None))
        for note in getattr(info, "notes", None) or []:
            if isinstance(note, str) and note.startswith(
                    "h5 metadata unreadable"):
                out["h5_error"] = note
                break
    except (AttributeError, TypeError, ValueError):
        pass
    return out


def _numlist(seq) -> list:
    out = []
    for v in seq or []:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out


def collect_structure(path: str, signals: str | None = None,
                      *, metadata_fn=None) -> dict | None:
    """The plain structure :func:`sgmcore.health.assess` consumes.

    None when the scan directory is gone. Structure comes from the catalogue
    (``signals``) when it still matches the directory, else from a live
    stat-only walk; h5 metadata rides on top (best-effort). Tier 1 (phase
    H2) adds the ring current and, per energy dir that has an I0 file, the
    downsampled I0 trace - the detector payloads themselves are never
    opened.
    """
    if not os.path.isdir(path):
        return None
    structure = _stored_structure(signals, path)
    if structure is None:
        structure = _live_structure(path)
    md = _metadata(path, metadata_fn=metadata_fn)
    structure["kind"] = md["kind"]
    structure["intended"] = md["intended"]
    structure["completed"] = md["completed"]
    structure["is_complete"] = md["is_complete"]
    structure["n_points"] = md["n_points"]
    structure["ring"] = md["ring"]
    structure["h5_error"] = md["h5_error"]
    for d in structure["dirs"]:
        if not d.get("has_mcc"):
            d["i0_trace"] = None
            continue
        name = d.get("name") or "."
        dir_path = path if name == "." else os.path.join(path, name)
        d["i0_trace"] = _i0_trace(dir_path)
    return structure


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #

def src_sig(scan: dict, path: str | None) -> str:
    """Catalogue fingerprint a verdict was made from.

    The scan row's bytes/file-count/eV-dir-count (what the catalogue saw)
    plus the scan directory's own mtime (what changed on disk since). A
    mismatch marks the stored verdict stale and queues re-examination.
    """
    mtime = None
    if path:
        try:
            mtime = os.stat(path).st_mtime
        except OSError:
            mtime = None
    return json.dumps({"n_ev": scan.get("n_ev"), "bytes": scan.get("bytes"),
                       "n_files": scan.get("n_files"),
                       "dir_mtime": mtime, "missing": path is None},
                      sort_keys=True)


def is_fresh(db_path: str, scan_id: int, sig: str) -> bool:
    """True when a stored verdict matches algo + signature (skip re-run)."""
    try:
        con = _connect(db_path)
    except sqlite3.Error:
        return False
    try:
        row = con.execute(
            "SELECT algo, src_sig FROM scan_health WHERE scan_id = ?",
            (scan_id,)).fetchone()
    finally:
        con.close()
    return bool(row and row["algo"] == ALGO_VERSION and row["src_sig"] == sig)


def examine(db_path: str, scan: dict, path: str | None, *,
            now: float | None = None, metadata_fn=None) -> dict:
    """Assess one scan and persist the verdict. Returns the result dict.

    *scan* carries the catalogue row (id, n_ev, bytes, n_files, signals);
    *path* is the scan directory on disk (None when it is gone). One bad
    scan never sinks a job: collection degrades to what it can see.
    """
    scan_id = int(scan["id"])
    structure = collect_structure(path, scan.get("signals"),
                                  metadata_fn=metadata_fn) if path else None
    result = health_core.assess(structure, now=now)
    _store(db_path, scan_id, result, src_sig(scan, path))
    return result


def _store(db_path: str, scan_id: int, result: dict, sig: str) -> None:
    con = _connect(db_path)
    try:
        cur = con.cursor()
        cur.execute("DELETE FROM scan_health_finding WHERE scan_id = ?",
                    (scan_id,))
        cur.executemany(
            "INSERT INTO scan_health_finding"
            " (scan_id, code, severity, ev, det, detail_json)"
            " VALUES (?,?,?,?,?,?)",
            [(scan_id, f["code"], f["severity"], f.get("ev"), f.get("det"),
              json.dumps(f.get("detail") or {}))
             for f in result["findings"]])
        usable = {"energies": result.get("usable_energies"),
                  "usable": result.get("usable"),
                  "expected_rows": result.get("expected_rows"),
                  "n_detectors": result.get("n_detectors")}
        cur.execute(
            """INSERT OR REPLACE INTO scan_health
               (scan_id, status, summary, valid_fraction, usable_json,
                tier, algo, src_sig, examined_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (scan_id, result["status"], result["summary"],
             result["valid_fraction"], json.dumps(usable), 1,
             ALGO_VERSION, sig,
             datetime.now(timezone.utc).isoformat(timespec="seconds")))
        con.commit()
    finally:
        con.close()


def store_unreadable(db_path: str, scan_id: int, message: str,
                     sig: str) -> None:
    """Record a scan the job could not examine at all (status unreadable).

    Kept as a verdict row - like every other outcome - so the project page
    shows *why* a scan has no health instead of silently skipping it.
    """
    con = _connect(db_path)
    try:
        con.execute("DELETE FROM scan_health_finding WHERE scan_id = ?",
                    (scan_id,))
        con.execute(
            "INSERT INTO scan_health_finding"
            " (scan_id, code, severity, ev, det, detail_json)"
            " VALUES (?,?,?,?,?,?)",
            (scan_id, "examine_failed", "unreadable", None, None,
             json.dumps({"error": message})))
        con.execute(
            """INSERT OR REPLACE INTO scan_health
               (scan_id, status, summary, valid_fraction, usable_json,
                tier, algo, src_sig, examined_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (scan_id, "unreadable", message, None, "{}", 0,
             ALGO_VERSION, sig,
             datetime.now(timezone.utc).isoformat(timespec="seconds")))
        con.commit()
    finally:
        con.close()


# --------------------------------------------------------------------------- #
# queries
# --------------------------------------------------------------------------- #

def _findings_by_scan(con: sqlite3.Connection, scan_ids: list) -> dict:
    if not scan_ids:
        return {}
    marks = ",".join("?" * len(scan_ids))
    out: dict = {}
    for r in con.execute(
            f"""SELECT scan_id, code, severity, ev, det, detail_json
                FROM scan_health_finding WHERE scan_id IN ({marks})
                ORDER BY scan_id, ev, code""", scan_ids):
        try:
            detail = json.loads(r["detail_json"] or "{}")
        except (ValueError, TypeError):
            detail = {}
        out.setdefault(int(r["scan_id"]), []).append(
            {"code": r["code"], "severity": r["severity"], "ev": r["ev"],
             "det": r["det"], "detail": detail})
    return out


def project_health(db_path: str, project: str) -> dict:
    """Health rows + findings for a project's viewable scans, and the
    status counts for the project-page chips."""
    con = _connect(db_path)
    try:
        scans = [dict(r) for r in con.execute(
            """SELECT s.id AS scan_id, s.name, s.ts, s.kind, s.n_ev,
                      h.status, h.summary, h.valid_fraction, h.usable_json,
                      h.tier, h.examined_at
               FROM scans s LEFT JOIN scan_health h ON h.scan_id = s.id
               WHERE s.project = ? AND s.kind IN ('stack', 'map')
               ORDER BY s.ts DESC, s.id""", (project,))]
        by_scan = _findings_by_scan(con, [s["scan_id"] for s in scans])
    finally:
        con.close()
    counts = {"ok": 0, "warn": 0, "bad": 0, "incomplete": 0,
              "unreadable": 0, "unexamined": 0}
    n_examined = 0
    for s in scans:
        s["findings"] = by_scan.get(s["scan_id"], [])
        try:
            s["usable"] = json.loads(s.pop("usable_json") or "{}")
        except (ValueError, TypeError):
            s["usable"] = {}
        st = s["status"] or "unexamined"
        counts[st] = counts.get(st, 0) + 1
        if s["status"]:
            n_examined += 1
        s["status"] = st          # payload contract: never null
    return {"project": project, "scans": scans, "counts": counts,
            "n_scans": len(scans), "n_examined": n_examined}


def scan_health(db_path: str, scan_id: int) -> dict | None:
    """One scan's health row + findings (None when never examined)."""
    con = _connect(db_path)
    try:
        row = con.execute(
            """SELECT s.id AS scan_id, s.name, s.ts, s.kind,
                      h.status, h.summary, h.valid_fraction, h.usable_json,
                      h.tier, h.examined_at
               FROM scans s LEFT JOIN scan_health h ON h.scan_id = s.id
               WHERE s.id = ?""", (scan_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        by_scan = _findings_by_scan(con, [scan_id])
    finally:
        con.close()
    out["findings"] = by_scan.get(scan_id, [])
    try:
        out["usable"] = json.loads(out.pop("usable_json") or "{}")
    except (ValueError, TypeError):
        out["usable"] = {}
    out["status"] = out["status"] or "unexamined"
    return out
