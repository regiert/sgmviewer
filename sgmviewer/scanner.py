"""Filesystem-only scanner that builds the SGM data catalogue.

Walks /beamlinedata/SGM/projects metadata-only (names, sizes, mtimes — never
opens scan payloads) and writes a SQLite catalogue. Read-only on the data
root; the only writes go to the database file. The one exception: flat
gen-3 scans (maps/surveys, no per-eV subdirs) carry their excitation energy
and plan name in the h5 metadata, so the walk reads those group *attributes*
(never pixel data) via :func:`flat_scan_meta` to fill the catalogue's
energy-range column for them.

Layouts handled (from the 2026-12 survey of the beamline archive):

- Gen 3 (2025->):  raw/YYYY-MM-DD/HHMMSS_<name>_stack|_Survey|.../
                   per-eV subdirs (``*_270_00eV``) holding ``sdd*_*.bin``
- Gen 1/2 (2017-2024):  raw/*.nxs  (flat; gen2 names look like
                   ``2021-03-13t00-37-42-0600.nxs``), sometimes with a
                   same-named companion directory.
- Generic (any structure): scan dirs and loose ``.nxs`` files found
                   anywhere under the data root - laptop / Globus
                   downloads and ad-hoc folders need no fixed layout.
                   The default (``--layout auto``) uses the beamline
                   discovery when ``<root>/projects`` exists and the
                   generic one otherwise.

Usage:
    python -m sgmviewer.scanner [--data-root PATH] [--db PATH]
                                   [--workers N] [--force] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import hashlib
import os
import re
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

from sgmcore import scanmeta

from .access import MAX_PROJECT_DEPTH

DEFAULT_DATA_ROOT = "/beamlinedata/SGM"
DEFAULT_DB = os.path.expanduser("~/sgm/inventory/sgm_inventory.db")

DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# gen1 names use T + underscores (2018-06-03T01_41_49-0600.nxs);
# gen2 names use t + dashes (2021-03-13t00-37-42-0600.nxs)
GEN12_TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[tT](\d{2})[-_](\d{2})[-_](\d{2})")
HHMMSS_RE = re.compile(r"^(\d{6})_")
EV_DIR_RE = re.compile(r"_(\d+)(?:_(\d+))?eV$", re.IGNORECASE)
REPORT_ID_RE = re.compile(r"-(\d+)$")
# h5 files of loose downloads carry the run stamp in the name:
# 2026-03-15_002828_stack_data.h5, 2026-10-30_190347_stack_data.h5
GENERIC_TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_(\d{2})(\d{2})(\d{2})")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS projects (
    name            TEXT PRIMARY KEY,
    path            TEXT,
    generation      INTEGER,          -- 1, 2, 3, or 0 = unknown/empty
    layout          TEXT,             -- gen3 | gen12_flat | generic | empty | other
    n_scans         INTEGER DEFAULT 0,
    total_bytes     INTEGER DEFAULT 0,
    first_ts        TEXT,
    last_ts         TEXT,
    n_exp           INTEGER DEFAULT 0,     -- preprocessed/EXP* dirs
    n_reports       INTEGER DEFAULT 0,     -- report dirs inside EXP*
    processed_bytes INTEGER DEFAULT 0,
    sig             TEXT,             -- incremental-rescan signature (json)
    scanned_at      TEXT,
    error           TEXT
);
CREATE TABLE IF NOT EXISTS scans (
    id       INTEGER PRIMARY KEY,
    project  TEXT,
    name     TEXT,
    kind     TEXT,      -- stack | map | nxs | dir | other
    type     TEXT,      -- stack | map | unknown
    ts       TEXT,      -- ISO local time when known
    bytes    INTEGER DEFAULT 0,
    n_files  INTEGER DEFAULT 0,
    n_ev     INTEGER DEFAULT 0,
    ev_min   REAL,
    ev_max   REAL,
    signals  TEXT       -- json with the raw classification signals
);
CREATE INDEX IF NOT EXISTS scans_project ON scans(project);
CREATE INDEX IF NOT EXISTS scans_ts      ON scans(ts);
-- grouping pass: one project's nxs scans in time order
CREATE INDEX IF NOT EXISTS scans_project_kind_ts ON scans(project, kind, ts, id);
CREATE TABLE IF NOT EXISTS processed (
    id        INTEGER PRIMARY KEY,
    project   TEXT,
    exp       TEXT,
    report    TEXT,
    scan_ref  TEXT,     -- trailing id from the report dir name, if any
    bytes     INTEGER DEFAULT 0,
    mtime     TEXT
);
CREATE INDEX IF NOT EXISTS processed_project ON processed(project);
"""


# --------------------------------------------------------------------------- #
# filesystem helpers (metadata only)
# --------------------------------------------------------------------------- #

def dir_stats(path: str) -> tuple[int, int]:
    """Total bytes and file count under *path* (recursive, stat-only)."""
    total = 0
    nfiles = 0
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        else:
                            total += e.stat(follow_symlinks=False).st_size
                            nfiles += 1
                    except OSError:
                        pass
        except OSError:
            pass
    return total, nfiles


#: detector/I0 file names inside an eV dir (the health Tier-0 signals)
SDD_BIN_RE = re.compile(r"^(sdd[1-4])_\d*\.bin$")
MCC_FILE_RE = re.compile(r"^mcc_flyer")


def _h5_attrs(path: str) -> dict:
    """Attrs of the first metadata group present in *path* ({} on failure).

    Reads ``scan_metadata``/``stack_metadata`` group attrs (group wins over
    file attrs, like the viewer); never touches datasets. Any failure -
    missing h5py, unreadable file, corrupt header - yields {} so one bad
    scan can never kill a rescan.
    """
    try:
        import h5py
    except ImportError:
        return {}
    try:
        try:
            f = h5py.File(path, "r", swmr=True, libver="latest")
        except OSError:
            f = h5py.File(path, "r", libver="latest")
        with f:
            attrs = dict(f.attrs)
            for grp in ("stack_metadata", "scan_metadata"):
                if grp in f:
                    attrs.update(f[grp].attrs)
                    break
            return dict(attrs)
    except Exception:            # unreadable h5: stay quiet (advisory)
        return {}


def flat_scan_meta(path: str, name: str) -> dict:
    """h5 metadata of a flat gen-3 scan dir ({} when absent/unreadable).

    Flat dirs have no eV subdirs, so the catalogue's energy range has to
    come from the single h5 in them. Returns sgmcore.scanmeta's extraction
    (excitation / source / plan_name / plan_type); the caller stores it in
    the scan's signals. ``ev_min``/``ev_max`` stay NULL on purpose: edge
    inference keys off those columns and a flat map has no scanned window.
    """
    try:
        h5s = sorted(se.name for se in os.scandir(path)
                     if se.name.endswith(".h5")
                     and se.is_file(follow_symlinks=False))
    except OSError:
        return {}
    if not h5s:
        return {}
    attrs = _h5_attrs(os.path.join(path, h5s[0]))
    if not attrs:
        return {}
    return scanmeta.extract_scan_meta(attrs, scan_name=name, h5_name=h5s[0])


def scan_dir_stats(path: str, ev_subdirs: set) -> tuple[int, int, dict]:
    """Recursive stat-only walk of one Gen 3 scan directory.

    Returns (total_bytes, n_files, structure). The walk stats every file
    anyway, so it also aggregates the detector files of each eV subdir into
    *structure* for free (SCAN_HEALTH_PLAN.md §4, health Tier 0)::

        {"dirs": {dirname: {"dets": {det: bytes}, "mcc": bool,
                            "n_files": n, "newest_mtime": t}},
         "newest_mtime": t}

    A scan without eV subdirs (flat map) gets a single ``"."`` entry for the
    files in the scan dir itself. Directories that are not eV subdirs
    contribute to the totals only.
    """
    total = 0
    nfiles = 0
    newest = 0.0
    dirs: dict = {}
    flat = not ev_subdirs
    if flat:
        dirs["."] = {"dets": {}, "mcc": False, "n_files": 0,
                     "newest_mtime": 0.0}
    stack = [(path, None)]
    while stack:
        cur, sub = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if sub is None and e.name in ev_subdirs:
                                dirs[e.name] = {"dets": {}, "mcc": False,
                                                "n_files": 0,
                                                "newest_mtime": 0.0}
                                stack.append((e.path, e.name))
                            else:
                                stack.append((e.path, sub))
                            continue
                        st = e.stat(follow_symlinks=False)
                        total += st.st_size
                        nfiles += 1
                        if st.st_mtime > newest:
                            newest = st.st_mtime
                        target = sub if sub is not None else ("." if flat else None)
                        if target is not None and target in dirs:
                            d = dirs[target]
                            d["n_files"] += 1
                            if st.st_mtime > d["newest_mtime"]:
                                d["newest_mtime"] = st.st_mtime
                            m = SDD_BIN_RE.match(e.name)
                            if m:
                                det = m.group(1)
                                d["dets"][det] = d["dets"].get(det, 0) + st.st_size
                            elif MCC_FILE_RE.match(e.name):
                                d["mcc"] = True
                    except OSError:
                        pass
        except OSError:
            pass
    return total, nfiles, {"dirs": dirs, "newest_mtime": newest}


def _iso_from_parts(y: int, mo: int, d: int, hh: int, mm: int, ss: int) -> str:
    try:
        return datetime(y, mo, d, hh, mm, ss).isoformat(sep=" ")
    except ValueError:
        return ""


def _mtime_iso(path: str) -> str:
    try:
        return datetime.fromtimestamp(os.stat(path).st_mtime).isoformat(sep=" ", timespec="seconds")
    except OSError:
        return ""


# --------------------------------------------------------------------------- #
# per-layout scan discovery
# --------------------------------------------------------------------------- #

def _parse_ev_dir(name: str) -> float | None:
    m = EV_DIR_RE.search(name)
    if not m:
        return None
    whole = int(m.group(1))
    frac = int(m.group(2)) / 100.0 if m.group(2) else 0.0
    return whole + frac


def classify(n_ev: int, energies: list[float], name: str) -> tuple[str, str, str]:
    """Return (kind, type, rationale) from filesystem signals only.

    kind  = structural layout   (stack / map / nxs / dir / other)
    type  = semantic scan type  (stack / map / unknown)

    Rules (v2, phase H0 - SCAN_HEALTH_PLAN.md §2; survey/series retired):
      - >= 2 per-eV dirs  -> stack (an interrupted stack is still a stack;
                             its completeness is a health finding, not a type)
      - 1 per-eV dir      -> map
      - 0 per-eV dirs     -> map (flat dir, single excitation energy; a
                             "survey" is a map - the name is kept as a hint
                             in the signals, nothing else)

    *energies* is accepted for signature compatibility; the old spacing/series
    rule is retired and no longer influences the result.
    """
    if n_ev >= 2:
        return "stack", "stack", f"{n_ev} eV dirs (>=2)"
    if n_ev == 1:
        return "map", "map", "single eV dir"
    hint = ", survey in name" if "survey" in name.lower() else ""
    return "map", "map", f"flat dir, no eV dirs{hint}"


def scan_gen3_project(project_dir: str) -> dict:
    """Walk raw/YYYY-MM-DD/<scan>/ trees."""
    scans = []
    raw = os.path.join(project_dir, "raw")
    try:
        days = sorted(e.name for e in os.scandir(raw) if e.is_dir() and DATE_DIR_RE.match(e.name))
    except OSError:
        return {"scans": scans, "error": "raw/ unreadable" if not os.path.isdir(raw) else None}

    for day in days:
        day_path = os.path.join(raw, day)
        try:
            entries = sorted(os.scandir(day_path), key=lambda e: e.name)
        except OSError:
            continue
        for e in entries:
            if not e.is_dir():
                continue
            name = e.name
            ts = ""
            m = HHMMSS_RE.match(name)
            if m:
                hh, mm, ss = m.group(1)[:2], m.group(1)[2:4], m.group(1)[4:6]
                y, mo, d = (int(x) for x in day.split("-"))
                ts = _iso_from_parts(y, mo, d, int(hh), int(mm), int(ss))
            if not ts:
                ts = _mtime_iso(e.path)

            # per-eV subdirs (cheap: one listdir, no recursion yet)
            ev_names: dict[str, float] = {}
            try:
                with os.scandir(e.path) as sub:
                    for se in sub:
                        if se.is_dir(follow_symlinks=False):
                            ev = _parse_ev_dir(se.name)
                            if ev is not None:
                                ev_names[se.name] = ev
            except OSError:
                pass
            energies = list(ev_names.values())
            n_ev = len(energies)
            kind, stype, rationale = classify(n_ev, energies, name)

            # one recursive stat walk: totals + per-eV detector structure
            # (health Tier-0 signals, captured while the files are stat'd)
            t, nf, structure = scan_dir_stats(e.path, set(ev_names))
            signals = {"rationale": rationale, "day": day}
            if "survey" in name.lower():
                signals["hint"] = "survey"
            signals["structure"] = structure
            if n_ev == 0:
                # flat scan: the excitation energy and the plan name live
                # only in the h5 metadata (the walk's single h5 read)
                meta = flat_scan_meta(e.path, name)
                for key in ("plan_name", "plan_type", "excitation_source"):
                    if meta.get(key):
                        signals[key] = meta[key]
                if meta.get("excitation") is not None:
                    signals["excitation"] = meta["excitation"]
            scans.append({
                "name": name, "kind": kind, "type": stype, "ts": ts,
                "bytes": t, "n_files": nf, "n_ev": n_ev,
                "ev_min": min(energies) if energies else None,
                "ev_max": max(energies) if energies else None,
                "signals": json.dumps(signals),
            })
    return {"scans": scans}


def scan_gen12_project(project_dir: str) -> dict:
    """Walk raw/*.nxs flat layout (2017-2024)."""
    scans = []
    raw = os.path.join(project_dir, "raw")
    try:
        entries = list(os.scandir(raw))
    except OSError:
        return {"scans": scans, "error": "raw/ unreadable"}

    dirnames = {e.name for e in entries if e.is_dir()}
    n_style1 = n_style2 = 0
    for e in entries:
        if not e.is_file() or not e.name.lower().endswith(".nxs"):
            continue
        name = e.name
        stem = name[:-4]
        ts = ""
        m = GEN12_TS_RE.match(stem)
        if m:
            y, mo, d, hh, mm, ss = (int(g) for g in m.groups())
            ts = _iso_from_parts(y, mo, d, hh, mm, ss)
            if re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}_\d{2}_\d{2}", stem):
                n_style1 += 1      # gen1: T + underscores
            elif re.match(r"^\d{4}-\d{2}-\d{2}t\d{2}-\d{2}-\d{2}", stem):
                n_style2 += 1      # gen2: t + dashes
        if not ts:
            ts = _mtime_iso(e.path)
        try:
            st = e.stat(follow_symlinks=False)
            t, nf = st.st_size, 1
        except OSError:
            t, nf = 0, 0
        # companion directory with the same stem counts toward this scan
        if stem in dirnames:
            dt, dnf = dir_stats(os.path.join(raw, stem))
            t += dt
            nf += dnf
        year = ts[:4] if ts else ""
        scans.append({
            "name": name, "kind": "nxs", "type": "unknown", "ts": ts,
            "bytes": t, "n_files": nf, "n_ev": 0, "ev_min": None, "ev_max": None,
            "signals": json.dumps({"stem": stem, "year": year,
                                   "companion_dir": stem in dirnames}),
        })
    return {"scans": scans, "style1": n_style1, "style2": n_style2}


def scan_processed(project_dir: str) -> dict:
    """Index preprocessed/EXP*/<report dirs> (the processing registry)."""
    exps, reports, pbytes = [], [], 0
    pp = os.path.join(project_dir, "preprocessed")
    try:
        exp_entries = [e for e in os.scandir(pp) if e.is_dir()]
    except OSError:
        return {"exps": exps, "reports": reports, "bytes": 0}
    for ee in sorted(exp_entries, key=lambda x: x.name):
        exps.append(ee.name)
        try:
            rep_entries = [e for e in os.scandir(ee.path) if e.is_dir()]
        except OSError:
            continue
        for re_ in rep_entries:
            m = REPORT_ID_RE.search(re_.name)
            t, _nf = dir_stats(re_.path)
            pbytes += t
            reports.append({
                "exp": ee.name, "report": re_.name,
                "scan_ref": m.group(1) if m else None,
                "bytes": t, "mtime": _mtime_iso(re_.path),
            })
    return {"exps": exps, "reports": reports, "bytes": pbytes}


def project_signature(project_dir: str,
                      exclude: frozenset = frozenset()) -> str:
    """Cheap change-detection signature for incremental rescans.

    Projects with a ``raw/`` tree use the historical raw/+preprocessed/
    signature; structure-free projects hash their directory structure
    instead (see :func:`generic_signature`).
    """
    if not os.path.isdir(os.path.join(project_dir, "raw")):
        return generic_signature(project_dir, exclude)
    parts = []
    for sub in ("raw", "preprocessed"):
        p = os.path.join(project_dir, sub)
        try:
            st = os.stat(p)
            n = sum(1 for _ in os.scandir(p))
            parts.append(f"{sub}:{st.st_mtime_ns}:{n}")
        except OSError:
            parts.append(f"{sub}:missing")
    return "|".join(parts)


# --------------------------------------------------------------------------- #
# per-project worker
# --------------------------------------------------------------------------- #

def scan_project(project_dir: str, name: str,
                 exclude: frozenset = frozenset()) -> dict:
    """Full metadata scan of one project. Runs in a worker process.

    *exclude* holds the realpaths of the other catalogued projects; the
    structure-free fallback scan skips them so a parent project never
    swallows a sub-project's scans.
    """
    result = {
        "name": name, "path": os.path.realpath(project_dir),
        "generation": 0, "layout": "other",
        "scans": [], "exps": [], "reports": [], "processed_bytes": 0,
        "sig": project_signature(project_dir, exclude), "error": None,
    }
    try:
        has_raw = os.path.isdir(os.path.join(project_dir, "raw"))
    except OSError:
        result["error"] = "project dir unreadable"
        return result

    raw = os.path.join(project_dir, "raw")
    gen3_days = []
    if has_raw:
        try:
            gen3_days = [e.name for e in os.scandir(raw)
                         if e.is_dir() and DATE_DIR_RE.match(e.name)]
        except OSError:
            pass

    if gen3_days:
        result["layout"] = "gen3"
        result["generation"] = 3
        r = scan_gen3_project(project_dir)
        result["scans"] = r["scans"]
        if r.get("error"):
            result["error"] = r["error"]
    elif has_raw:
        try:
            n_nxs = sum(1 for e in os.scandir(raw)
                        if e.is_file() and e.name.lower().endswith(".nxs"))
        except OSError:
            n_nxs = 0
        if n_nxs:
            result["layout"] = "gen12_flat"
            r = scan_gen12_project(project_dir)
            result["scans"] = r["scans"]
            # generation: filename style first (T/underscore = gen1,
            # t/dash = gen2), acquisition era as fallback
            years = [s["ts"][:4] for s in result["scans"] if s["ts"]]
            if r.get("style1") or r.get("style2"):
                result["generation"] = 1 if r["style1"] >= r["style2"] else 2
            elif years:
                result["generation"] = 1 if max(years) < "2019" else 2
            else:
                result["generation"] = 0
        else:
            result["layout"] = "empty"
    else:
        # no raw/ tree: structure-free scan (any tree of scan dirs and
        # loose .nxs files - laptop / Globus downloads, arbitrary folders)
        r = scan_generic_project(project_dir, exclude)
        result["scans"] = r["scans"]
        if r["scans"]:
            result["layout"] = "generic"
            if r["style1"] or r["style2"]:
                # loose gen1/2 .nxs downloads: same inference as gen12-flat
                result["generation"] = (1 if r["style1"] >= r["style2"]
                                        else 2)
            else:
                result["generation"] = 0   # acquisition generation unknown
        else:
            result["layout"] = "empty"     # nothing scan-shaped inside

    pr = scan_processed(project_dir)
    result["exps"] = pr["exps"]
    result["reports"] = pr["reports"]
    result["processed_bytes"] = pr["bytes"]
    return result


# --------------------------------------------------------------------------- #
# database
# --------------------------------------------------------------------------- #

#: H0 vocabulary migration (SCAN_HEALTH_PLAN.md §2): survey retired (a survey
#: is a map), series retired (2..7 eV dirs are stacks), flat dirs are maps.
#: Applied idempotently by :func:`open_db` so every catalogue self-heals.
_KIND_MIGRATION = (
    "UPDATE scans SET kind = 'map' WHERE kind = 'survey'",
    "UPDATE scans SET kind = 'stack', type = 'stack' "
    "WHERE kind = 'map' AND type = 'series'",
    "UPDATE scans SET type = 'map' WHERE kind IN ('stack', 'map') "
    "AND type IN ('survey', 'series', 'unknown')",
)


def migrate_scan_kinds(con: sqlite3.Connection) -> int:
    """Apply the H0 kind/type vocabulary migration; returns rows touched."""
    n = 0
    for sql in _KIND_MIGRATION:
        n += con.execute(sql).rowcount
    con.commit()
    return n


def open_db(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path, timeout=30.0)
    con.execute("PRAGMA busy_timeout=30000")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    migrate_scan_kinds(con)
    return con


def store_project(con: sqlite3.Connection, r: dict) -> None:
    scans = r["scans"]
    ts_list = sorted(s["ts"] for s in scans if s["ts"])
    total_bytes = sum(s["bytes"] for s in scans) + r["processed_bytes"]
    cur = con.cursor()
    cur.execute(
        """INSERT INTO projects
           (name, path, generation, layout, n_scans, total_bytes,
            first_ts, last_ts, n_exp, n_reports, processed_bytes,
            sig, scanned_at, error)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(name) DO UPDATE SET
            path=excluded.path, generation=excluded.generation,
            layout=excluded.layout, n_scans=excluded.n_scans,
            total_bytes=excluded.total_bytes, first_ts=excluded.first_ts,
            last_ts=excluded.last_ts, n_exp=excluded.n_exp,
            n_reports=excluded.n_reports,
            processed_bytes=excluded.processed_bytes,
            sig=excluded.sig, scanned_at=excluded.scanned_at,
            error=excluded.error""",
        (r["name"], r["path"], r["generation"], r["layout"], len(scans),
         total_bytes, ts_list[0] if ts_list else None,
         ts_list[-1] if ts_list else None,
         len(r["exps"]), len(r["reports"]), r["processed_bytes"],
         r["sig"], datetime.now(timezone.utc).isoformat(timespec="seconds"),
         r["error"]))
    # Scan ids must survive rescan: other tables (normalization, scan_class,
    # project defaults) reference scans by id, and the previous delete+reinsert
    # reassigned every id on each rescan, orphaning those references
    # (2026-12-15 incident: a rescan renumbered 24 projects and stranded 86
    # normalization rows). Match old rows by (name, ts) and reuse their id so
    # only genuinely new scans receive a new id. Lazily-backfilled gen12
    # classification (GEN12_PLAN G0: web._record_nxs_meta writes type/signals
    # from the .nxs file) is preserved the same way, so a rescan never
    # reverts a scan to type=unknown.
    old_rows: dict = {}
    for name, ts, sid, otype, osig in con.execute(
            "SELECT name, ts, id, type, signals FROM scans WHERE project=?",
            (r["name"],)):
        old_rows.setdefault((name, ts or ""), (sid, otype, osig))
    # new scans get explicit ids above everything the table has held. Leaving
    # them NULL lets SQLite pick MAX(id)+1 *after* this project's rows are
    # deleted below, which (a) collides with a later row of the same batch
    # that reuses its old id when a new scan sorts before it, and (b) can
    # hand a vanished scan's id to a different scan.
    next_id = (con.execute("SELECT COALESCE(MAX(id), 0) FROM scans")
               .fetchone()[0]) + 1
    cur.execute("DELETE FROM scans WHERE project=?", (r["name"],))
    used: set = set()
    rows = []
    for s in scans:
        old = old_rows.get((s["name"], s["ts"] or ""))
        sid = old[0] if old else None
        if sid is not None and sid in used:  # duplicate old rows: reuse once
            sid = None
        stype, sig = s["type"], s["signals"]
        if sid is not None and s["kind"] == "nxs" and old[1] \
                and old[1] != "unknown":
            stype = old[1]
            try:
                merged = json.loads(old[2] or "{}")
                merged.update(json.loads(sig or "{}"))
                sig = json.dumps(merged)
            except (ValueError, TypeError):
                pass
        if sid is None:
            sid = next_id
            next_id += 1
        used.add(sid)
        rows.append((sid, r["name"], s["name"], s["kind"], stype, s["ts"],
                     s["bytes"], s["n_files"], s["n_ev"], s["ev_min"],
                     s["ev_max"], sig))
    cur.executemany(
        """INSERT INTO scans
           (id, project, name, kind, type, ts, bytes, n_files, n_ev,
            ev_min, ev_max, signals)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        rows)
    cur.execute("DELETE FROM processed WHERE project=?", (r["name"],))
    cur.executemany(
        """INSERT INTO processed (project, exp, report, scan_ref, bytes, mtime)
           VALUES (?,?,?,?,?,?)""",
        [(r["name"], p["exp"], p["report"], p["scan_ref"], p["bytes"], p["mtime"])
         for p in r["reports"]])
    con.commit()


# --------------------------------------------------------------------------- #
# project discovery (two layouts)
# --------------------------------------------------------------------------- #

def discover_beamline_projects(data_root: str) -> list[tuple[str, str]]:
    """Beamline layout: <data_root>/projects/<name>/ (the archive as-is).

    The archive's projects/ entries are symlinks into the real tree
    (``<data_root>/../projects/<prj>/SGM``), so they ARE followed here -
    the original catalogue was built that way and scan_project records the
    realpath. (User-layout discovery must NOT follow symlinks: there they
    may point outside the user's data directory - access.py escape guard.)
    """
    projects_root = os.path.join(data_root, "projects")
    try:
        return sorted((e.name, e.path) for e in os.scandir(projects_root)
                      if e.is_dir())
    except OSError:
        return []


def discover_user_projects(data_root: str,
                           max_depth: int = MAX_PROJECT_DEPTH) -> list[tuple[str, str]]:
    """User layout (laptop / Globus download): any directory under
    *data_root* containing a ``raw/`` child is a project; the project name
    is the directory's own name. Structure below the data root is preserved
    by Globus but the exact nesting varies (<data>/<prj>/raw,
    <data>/projects/<prj>/raw, ...), so discovery is recursive and
    depth-limited. Hidden directories are skipped; symlinked directories
    are not followed (they may point outside the data directory). When two
    directories share a name, the shallowest wins."""

    found: list[tuple[int, str, str]] = []

    def walk(directory: str, depth: int) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError:
            return
        for e in entries:
            try:
                if not e.is_dir(follow_symlinks=False) or e.name.startswith("."):
                    continue
                if os.path.isdir(os.path.join(e.path, "raw")):
                    found.append((depth, e.name, e.path))
                    continue  # a project: do not descend into it
            except OSError:
                continue
            if depth < max_depth:
                walk(e.path, depth + 1)

    walk(os.path.realpath(data_root), 0)
    found.sort()  # shallowest first, then by name
    seen: set[str] = set()
    out = []
    for _depth, name, path in found:
        if name not in seen:
            seen.add(name)
            out.append((name, path))
    return out


# --------------------------------------------------------------------------- #
# generic (structure-free) discovery
# --------------------------------------------------------------------------- #

#: directory names that are plumbing rather than project identity: a scan
#: sits under them (``raw/YYYY-MM-DD/...``), so the project is what's above.
_TRANSPARENT_DIRS = frozenset(("raw", "preprocessed"))


def _is_report_dirname(name: str) -> bool:
    """True for processing-report dirs (``<sample>-...-report-<scanid>``):
    processed output, never raw scan data - skipped everywhere in generic
    mode (the beamline registry indexes them via ``preprocessed/`` instead).
    """
    return "report" in name.lower() and bool(REPORT_ID_RE.search(name))


def _list_dir(path: str) -> list:
    try:
        return sorted(os.scandir(path), key=lambda e: e.name)
    except OSError:
        return []


def _has_h5_directly(path: str) -> bool:
    return any(e.is_file() and e.name.lower().endswith(".h5")
               for e in _list_dir(path))


def _ev_subdirs(path: str) -> list:
    """Per-eV subdirs of *path*, with the two traps generic mode has to
    dodge: a time-prefixed scan dir whose name ends in an energy
    (``143032_PM_GC_map_720eV``) is a scan, not an eV bin; neither is a
    scan dir whose name happens to end in an energy (``NIST_map_1320eV`` -
    it carries its own .h5). Real eV dirs hold detector files only.
    """
    out = []
    for e in _list_dir(path):
        try:
            if not e.is_dir(follow_symlinks=False) or e.name.startswith("."):
                continue
            if HHMMSS_RE.match(e.name) or not EV_DIR_RE.search(e.name):
                continue
            if _has_h5_directly(e.path):
                continue
            out.append(e)
        except OSError:
            continue
    return out


def _scan_dir_signal(path: str) -> bool:
    """Direct-content probe: does *path* look like one gen-3 scan dir?"""
    if _has_h5_directly(path):
        return True
    return bool(_ev_subdirs(path))


def _iter_scan_sites(root: str, exclude: frozenset = frozenset()):
    """Yield ``("dir", path)`` / ``("nxs", path)`` for every scan under
    *root*, however the tree is shaped.

    Walks the whole tree. Hidden dirs, symlinked dirs and report dirs are
    skipped; subtrees in *exclude* (other catalogued projects) are not
    entered. A directory that looks like a scan dir stops the walk: its
    eV subdirs and detector files belong to that scan. Loose ``.nxs``
    files (gen1/2 style) are collected wherever they sit outside a scan
    dir; a companion directory with the same stem is counted with them by
    the caller.
    """
    root = os.path.realpath(root)   # canonical: *exclude* holds realpaths
    stack = [root]
    while stack:
        d = stack.pop()
        nxs_here = []
        subdirs = []
        for e in _list_dir(d):
            try:
                if e.is_dir(follow_symlinks=False):
                    if (e.name.startswith(".")
                            or _is_report_dirname(e.name)
                            or e.path in exclude):
                        continue
                    subdirs.append(e.path)
                elif e.is_file():
                    if e.name.lower().endswith(".nxs"):
                        nxs_here.append(e.path)
            except OSError:
                continue
        if _scan_dir_signal(d):
            yield "dir", d
            continue
        for p in nxs_here:
            yield "nxs", p
        stack.extend(subdirs)


def _project_of(path: str, root: str) -> str:
    """Nearest ancestor of *path* that carries the project name: date dirs
    and plumbing (``raw/``, ``preprocessed/``) are transparent, so a scan
    under ``projA/2026-11-28/`` belongs to ``projA``. Scans with no such
    ancestor (loose downloads at the top level) collect under the data root
    itself - better catalogued than invisible.
    """
    cur = os.path.dirname(path)
    while cur != root and cur.startswith(root + os.sep):
        base = os.path.basename(cur)
        if DATE_DIR_RE.match(base) or base in _TRANSPARENT_DIRS:
            cur = os.path.dirname(cur)
            continue
        return cur
    return root


def discover_generic_projects(data_root: str) -> list[tuple[str, str]]:
    """Structure-free project discovery: every scan dir and loose ``.nxs``
    file anywhere under *data_root*, grouped by nearest naming ancestor
    (see :func:`_project_of`). The data root itself becomes a project when
    it holds scans directly; name collisions get a ``_2``-style suffix,
    shallowest directory keeping the bare name. Returns ``[]`` when the
    tree holds no scan data at all.
    """
    root = os.path.realpath(data_root)
    groups: dict[str, list[str]] = {}
    for _kind, path in _iter_scan_sites(root):
        groups.setdefault(_project_of(path, root), []).append(path)
    if not groups:
        return []
    out = []
    used: set[str] = set()
    # shallowest first, then by path: deterministic suffix assignment
    for proj in sorted(groups, key=lambda p: (p.count(os.sep), p)):
        base = os.path.basename(proj) or "root"
        name, n = base, 2
        while name in used:
            name = f"{base}_{n}"
            n += 1
        used.add(name)
        out.append((name, proj))
    out.sort()
    return out


def _dir_scan_ts(path: str, stop: str) -> tuple[str, str | None]:
    """``(ts, day)`` for one scan dir. A ``HHMMSS_`` prefix combined with a
    ``YYYY-MM-DD`` ancestor dir inside the project wins (the beamline
    convention); otherwise the date is read from the h5 file name
    (``2026-03-15_002828_stack_data.h5``); otherwise the dir mtime.
    """
    m = HHMMSS_RE.match(os.path.basename(path))
    day = None
    cur = os.path.dirname(path) if path != stop else ""
    while cur and cur != stop and cur != os.path.dirname(cur):
        base = os.path.basename(cur)
        if DATE_DIR_RE.match(base):
            day = base
            break
        cur = os.path.dirname(cur)
    if m and day:
        hh, mm, ss = m.group(1)[:2], m.group(1)[2:4], m.group(1)[4:6]
        y, mo, d = (int(x) for x in day.split("-"))
        return _iso_from_parts(y, mo, d, int(hh), int(mm), int(ss)), day
    for e in _list_dir(path):
        try:
            if not e.is_file() or not e.name.lower().endswith(".h5"):
                continue
            g = (GENERIC_TS_RE.match(e.name)
                 or GEN12_TS_RE.match(e.name[:-3]))
            if g:
                y, mo, d, hh, mm, ss = (int(x) for x in g.groups())
                return _iso_from_parts(y, mo, d, hh, mm, ss), None
        except OSError:
            continue
    return _mtime_iso(path), None


def scan_generic_project(project_dir: str,
                         exclude: frozenset = frozenset()) -> dict:
    """Scan a project that has no ``raw/`` tree: find scan dirs and loose
    ``.nxs`` files anywhere inside it (same site rules as
    :func:`discover_generic_projects`, minus the grouping). Scan-dir
    entries carry the same fields the gen3 walker produces; ``.nxs``
    entries mirror :func:`scan_gen12_project` (companion dir included).
    """
    project_dir = os.path.realpath(project_dir)
    scans = []
    n_style1 = n_style2 = 0
    dir_sites = []
    for kind, path in _iter_scan_sites(project_dir, exclude):
        if kind == "dir":
            dir_sites.append(path)
            continue
        # loose gen1/2 .nxs file
        name = os.path.basename(path)
        stem = name[:-4]
        ts = ""
        m = GEN12_TS_RE.match(stem)
        if m:
            y, mo, d, hh, mm, ss = (int(g) for g in m.groups())
            ts = _iso_from_parts(y, mo, d, hh, mm, ss)
            if re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}_\d{2}_\d{2}", stem):
                n_style1 += 1      # gen1: T + underscores
            elif re.match(r"^\d{4}-\d{2}-\d{2}t\d{2}-\d{2}-\d{2}", stem):
                n_style2 += 1      # gen2: t + dashes
        if not ts:
            ts = _mtime_iso(path)
        try:
            st = os.stat(path, follow_symlinks=False)
            t, nf = st.st_size, 1
        except OSError:
            t, nf = 0, 0
        companion = os.path.join(os.path.dirname(path), stem)
        has_companion = os.path.isdir(companion)
        if has_companion:
            dt, dnf = dir_stats(companion)
            t += dt
            nf += dnf
        year = ts[:4] if ts else ""
        scans.append({
            "name": name, "kind": "nxs", "type": "unknown", "ts": ts,
            "bytes": t, "n_files": nf, "n_ev": 0, "ev_min": None,
            "ev_max": None,
            "signals": json.dumps({"stem": stem, "year": year,
                                   "companion_dir": has_companion,
                                   "relpath": os.path.relpath(path,
                                                              project_dir)}),
        })
    # scan dirs, in deterministic order
    for path in sorted(dir_sites):
        name = os.path.basename(path)
        # per-eV subdirs (position-based, as in the gen3 walker)
        ev_names: dict[str, float] = {}
        for se in _list_dir(path):
            try:
                if se.is_dir(follow_symlinks=False):
                    ev = _parse_ev_dir(se.name)
                    if ev is not None:
                        ev_names[se.name] = ev
            except OSError:
                pass
        energies = list(ev_names.values())
        n_ev = len(energies)
        kind, stype, rationale = classify(n_ev, energies, name)
        t, nf, structure = scan_dir_stats(path, set(ev_names))
        ts, day = _dir_scan_ts(path, project_dir)
        signals = {"rationale": rationale,
                   # where the scan dir lives under the project: generic
                   # layouts have no raw/ convention, so the catalogue
                   # records the exact relative path for the server
                   "relpath": os.path.relpath(path, project_dir)}
        if day:
            signals["day"] = day
        if "survey" in name.lower():
            signals["hint"] = "survey"
        signals["structure"] = structure
        if n_ev == 0:
            # flat scan: excitation energy and plan name live only in the
            # h5 metadata (the walk's single h5 read)
            meta = flat_scan_meta(path, name)
            for key in ("plan_name", "plan_type", "excitation_source"):
                if meta.get(key):
                    signals[key] = meta[key]
            if meta.get("excitation") is not None:
                signals["excitation"] = meta["excitation"]
        scans.append({
            "name": name, "kind": kind, "type": stype, "ts": ts,
            "bytes": t, "n_files": nf, "n_ev": n_ev,
            "ev_min": min(energies) if energies else None,
            "ev_max": max(energies) if energies else None,
            "signals": json.dumps(signals),
        })
    scans.sort(key=lambda s: (s["ts"] or "", s["name"]))
    return {"scans": scans, "style1": n_style1, "style2": n_style2}


def generic_signature(project_dir: str,
                      exclude: frozenset = frozenset()) -> str:
    """Change-detection signature for structure-free projects: hash of the
    directory structure below *project_dir* (path, mtime, entry count of
    every directory). Other catalogued projects (*exclude*) are skipped so
    a sub-project's changes never invalidate the parent.
    """
    project_dir = os.path.realpath(project_dir)
    h = hashlib.sha1()
    stack = [project_dir]
    while stack:
        d = stack.pop()
        try:
            st = os.stat(d)
            entries = _list_dir(d)
        except OSError:
            h.update(f"{os.path.relpath(d, project_dir)}:missing\n".encode())
            continue
        rel = os.path.relpath(d, project_dir)
        h.update(f"{rel}:{st.st_mtime_ns}:{len(entries)}\n".encode())
        for e in entries:
            try:
                if (e.is_dir(follow_symlinks=False)
                        and not e.name.startswith(".")
                        and not _is_report_dirname(e.name)
                        and e.path not in exclude):
                    stack.append(e.path)
            except OSError:
                continue
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default=os.environ.get("SGM_INV_DATA", DEFAULT_DATA_ROOT),
                    help="SGM data root (default %(default)s)")
    ap.add_argument("--db", default=os.environ.get("SGM_INV_DB", DEFAULT_DB),
                    help="SQLite catalogue path (default %(default)s)")
    ap.add_argument("--layout",
                    choices=("auto", "beamline", "user", "generic"),
                    default="auto",
                    help="auto: beamline when <root>/projects exists, else "
                         "generic; beamline: <root>/projects/<name>; user: "
                         "any directory under the root containing raw/; "
                         "generic: scan dirs and loose .nxs files anywhere "
                         "under the root (structure-free)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true",
                    help="rescan every project, ignoring signatures")
    ap.add_argument("--limit", type=int, default=0,
                    help="scan at most N projects (debugging)")
    ap.add_argument("--only", default="",
                    help="comma-separated project names to (re)scan")
    args = ap.parse_args(argv)

    layout = args.layout
    if layout == "auto":
        layout = ("beamline"
                  if os.path.isdir(os.path.join(args.data_root, "projects"))
                  else "generic")
    if layout == "user":
        if not os.path.isdir(args.data_root):
            print(f"error: data directory {args.data_root!r} not found",
                  file=sys.stderr)
            return 2
        all_projects = discover_user_projects(args.data_root)
    elif layout == "generic":
        if not os.path.isdir(args.data_root):
            print(f"error: data directory {args.data_root!r} not found",
                  file=sys.stderr)
            return 2
        all_projects = discover_generic_projects(args.data_root)
        if not all_projects:
            print(f"error: no scan data found under {args.data_root!r} "
                  "(looked for scan directories with .h5 files, per-eV "
                  "subdirectories, or loose .nxs files)", file=sys.stderr)
            return 2
    else:
        projects_root = os.path.join(args.data_root, "projects")
        if not os.path.isdir(projects_root):
            print(f"error: {projects_root} not found", file=sys.stderr)
            return 2
        all_projects = discover_beamline_projects(args.data_root)

    # a project's generic scan must not swallow the other projects' trees
    all_project_paths = frozenset(os.path.realpath(p) for _n, p in all_projects)

    only = {p for p in args.only.split(",") if p}
    if only:
        all_projects = [(n, p) for n, p in all_projects if n in only]
    if args.limit:
        all_projects = all_projects[: args.limit]

    con = open_db(args.db)
    existing = dict(con.execute("SELECT name, sig FROM projects"))

    todo = []
    for name, pdir in all_projects:
        excl = all_project_paths - {os.path.realpath(pdir)}
        if not args.force and existing.get(name) is not None:
            # signature check is cheap; but for first-run correctness we
            # recompute it here only when the project was seen before
            try:
                if project_signature(pdir, excl) == existing[name]:
                    continue
            except OSError:
                pass
        todo.append((name, pdir, excl))

    print(f"{len(all_projects)} projects total, {len(todo)} to scan "
          f"({len(all_projects) - len(todo)} unchanged), {args.workers} workers")
    if not todo:
        con.close()
        return 0

    t0 = time.time()
    done = 0
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(scan_project, pdir, name, excl): name
                for name, pdir, excl in todo}
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:            # noqa: BLE001
                print(f"[error] {name}: {exc}", file=sys.stderr)
                errors += 1
                continue
            store_project(con, r)
            done += 1
            if done % 25 == 0 or done == len(todo):
                el = time.time() - t0
                print(f"  {done}/{len(todo)} projects "
                      f"({el:.0f}s, {el / max(done, 1):.2f}s/project, {errors} errors)",
                      flush=True)

    n_proj = con.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    n_scans = con.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
    n_bytes = con.execute("SELECT COALESCE(SUM(total_bytes),0) FROM projects").fetchone()[0]
    print(f"done in {time.time() - t0:.0f}s: {n_proj} projects, {n_scans} scans, "
          f"{n_bytes / 2**40:.2f} TiB catalogued, {errors} errors")

    # Rescans preserve ids for unchanged scans, but a scan renamed or removed
    # on disk still strands rows that reference it. Report so the operator can
    # remap or clean up instead of discovering silent breakage later.
    for table in ("normalization", "scan_class"):
        try:
            n_orphan = con.execute(
                f"SELECT COUNT(*) FROM {table} t "
                f"LEFT JOIN scans s ON s.id = t.scan_id "
                f"WHERE s.id IS NULL").fetchone()[0]
        except sqlite3.OperationalError:
            continue  # table not created yet
        if n_orphan:
            print(f"warning: {n_orphan} {table} rows reference scans that no "
                  f"longer exist (renamed or removed on disk?)",
                  file=sys.stderr)

    con.close()
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())