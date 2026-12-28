"""Gen 1/2 scan grouping (GEN12_PLAN.md phase G0b): which ``.nxs`` files
belong together, and a per-project background job that computes it.

The archive's natural unit is the *run*: consecutive scans with the same
command and the same sample form one measurement session - the same rule
SGMLive used to accumulate a ``data_id``'s ``frames`` list (a command or
sample change resets it). Measured over two full projects (~18.7k files):
95-98% of files live in multi-file runs, run lengths cluster at protocol
sizes (10/20/30/40 repeats), cadence ~80-90 s, and only ~4% of runs
contain a >30 min pause - so runs are kept whole (LIMS semantics) and
their gap statistics are shown instead of being silently split.

The sample label is the intuitive ``sample_name`` when present (G4a: one
command block can hold several samples distinguished only by their
names), else the ``sample/description``.

The LIMS postgres itself is unreachable from the serving nodes, so groups
are *reconstructed* from the files, not read from ``lims_xasscan``. The
reconstruction reads each file's ``command`` + sample with a lightweight
metadata-only reader (worker processes in parallel for large projects),
caches the resulting facts in ``scans.signals`` so recomputes skip HDF5,
and builds runs. The same pass backfills each scan's catalogue
type/signals (G0) in batched transactions, so a project's group job also
makes its list views truthful. Unreadable (corrupt) files become
single-file groups - never a crash, never merged with their neighbours.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from . import nxsread

_log = logging.getLogger(__name__)

__all__ = ["SCHEMA", "ensure_schema", "build_runs", "file_facts",
           "compute_groups", "project_groups", "group_members",
           "apply_facts"]

#: version of the per-file facts cached in ``scans.signals``. The grouping
#: pass trusts cached facts (no HDF5 open) when this marker and the row's
#: byte count still match; only missing/stale rows are inspected.
FACTS_VERSION = 2
_FACTS_BATCH = 200
_READ_CHUNK = 16
_SERIAL_THRESHOLD = 64
_MAX_WORKERS = 12

SCHEMA = """
CREATE TABLE IF NOT EXISTS scan_groups (
    id          INTEGER PRIMARY KEY,
    project     TEXT,
    command     TEXT,          -- the SPEC command line (display form)
    sample      TEXT,          -- sample/description of the run (run key)
    sample_name TEXT,          -- intuitive label: sample/name (gen2) or
                               --   description (gen1); display-only
    kind        TEXT,          -- stack | map | other (viewer geometry)
    lims_type   TEXT,          -- XAS | EEMs | uXRF | OTH (LIMS vocabulary)
    n_files     INTEGER,
    first_ts    TEXT,
    last_ts     TEXT,
    med_gap_s   REAL,          -- median inter-file start gap (s)
    max_gap_s   REAL,          -- largest inter-file gap (s)
    members     TEXT,          -- JSON [{"id":..,"name":..,"ts":..}]
    computed_at TEXT
);
CREATE INDEX IF NOT EXISTS scan_groups_project ON scan_groups(project);

-- A group's id is its address (/dataset/-<id>, cache keys, shared links), but
-- a regroup deletes and re-inserts a project's rows. This registry is never
-- deleted from: a group is identified by (project, first member file), keeps
-- its id across regroups, and an id is never handed to a different group
-- (AUTOINCREMENT never reuses one).
CREATE TABLE IF NOT EXISTS scan_group_ids (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    project    TEXT NOT NULL,
    first_name TEXT NOT NULL,
    UNIQUE (project, first_name)
);
"""

_WS_RE = re.compile(r"\s+")
_TS_FMT_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[tT](\d{2})[-_](\d{2})"
                        r"[-_](\d{2})")


def _connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path, timeout=30.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    _migrate(con)
    return con


def _migrate(con: sqlite3.Connection) -> None:
    """Idempotent column adds: existing databases predate ``sample_name``
    (CREATE TABLE IF NOT EXISTS never alters a table that already exists)."""
    cols = {r["name"] for r in con.execute("PRAGMA table_info(scan_groups)")}
    if "sample_name" not in cols:
        con.execute("ALTER TABLE scan_groups ADD COLUMN sample_name TEXT")
    # grouping's main SELECT: project + kind, ordered by (ts, id). Add it
    # lazily on existing catalogues (scanner.SCHEMA creates it for new ones).
    try:
        has_scans = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='scans'"
        ).fetchone()
        has_idx = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' "
            "AND name='scans_project_kind_ts'").fetchone()
        if has_scans and not has_idx:
            con.execute(
                "CREATE INDEX IF NOT EXISTS scans_project_kind_ts "
                "ON scans(project, kind, ts, id)")
            con.commit()
    except sqlite3.Error:
        try:
            con.rollback()
        except sqlite3.Error:
            pass
    # groups stored before the registry existed keep the id they were
    # already shared under. Committed here: most callers only read, and a
    # seed that rolls back with their connection would never persist.
    seeded = False
    for r in con.execute("""SELECT id, project, members FROM scan_groups
                            WHERE id NOT IN (SELECT id FROM scan_group_ids)"""
                         ).fetchall():
        first = _first_member_name(r["members"])
        if first:
            con.execute("""INSERT OR IGNORE INTO scan_group_ids
                           (id, project, first_name) VALUES (?,?,?)""",
                        (r["id"], r["project"], first))
            seeded = True
    if seeded:
        con.commit()


def _first_member_name(members) -> str | None:
    """File name of a stored/constructed member list's first entry."""
    try:
        ms = json.loads(members) if isinstance(members, str) else members
        return ms[0]["name"] if ms else None
    except (ValueError, KeyError, IndexError, TypeError):
        return None


def stable_group_id(con: sqlite3.Connection, project: str,
                    first_name: str) -> int:
    """The id of the group whose chronologically first file is
    *first_name*: allocated on first sight, the same on every later
    regroup. A group that gains files at its end keeps its id; one whose
    first file changes is a different group and gets a new id (an old link
    then 404s instead of silently opening another dataset)."""
    con.execute("""INSERT OR IGNORE INTO scan_group_ids (project, first_name)
                   VALUES (?,?)""", (project, first_name))
    return con.execute("""SELECT id FROM scan_group_ids
                          WHERE project=? AND first_name=?""",
                       (project, first_name)).fetchone()["id"]


def ensure_schema(db_path: str) -> None:
    """Create the groups table if it does not exist yet (idempotent)."""
    con = _connect(db_path)
    con.commit()
    con.close()


# --------------------------------------------------------------------------- #
# pure run construction (no I/O: unit-testable)
# --------------------------------------------------------------------------- #

def _ts_dt(ts: str | None):
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def _norm_cmd(cmd: str) -> str:
    """Run keys collapse whitespace: 'cscan  en 520 570' and 'cscan en
    520 570' are the same scan program (the writer's spacing varies); the
    display form keeps the first raw string."""
    return _WS_RE.sub(" ", (cmd or "")).strip()


#: a trailing '... part 3of7' series suffix - the cmesh-en gap scans are
#: one measurement split across parts; the parts must stay one group.
_PART_RE = re.compile(r"\s+part\s*\d+\s*of\s*\d+\s*$")


def _norm_name(name: str) -> str:
    """Run key for a sample label: case-folded, whitespace collapsed, with
    a trailing 'part NofM' series suffix stripped."""
    s = _WS_RE.sub(" ", (name or "")).strip().casefold()
    return _PART_RE.sub("", s).strip()


def build_runs(files: list[dict]) -> list[dict]:
    """Consecutive identical (command, sample label) runs -> group dicts.

    *files* is time-ordered: [{"id", "name", "ts", "command", "sample",
    "sample_name", "unreadable"}]. Unreadable files are single-file groups
    (their content is unknown - merging them with neighbours would invent a
    session). Gaps are wall-clock start-time deltas of the run's own files;
    runs with pauses are kept whole and their med/max gaps reported (the
    LIMS frames rule never split on pauses either).

    The run *key* is (command, sample label) where the label is the
    intuitive ``sample_name`` when the files carry one (G4a: prj38G13340's
    220-file 'cscan en 270 320 60' block is ten different samples whose
    descriptions are all the placeholder 'sample' - only the names tell
    them apart), falling back to ``sample/description`` when no name
    exists. Labels are normalised (case/whitespace/part-suffix) so 'PD ...
    part 1of7' and '... part 7of7' stay one group."""
    runs: list[dict] = []
    cur = None
    cur_key = None
    for f in files:
        if f.get("unreadable"):
            key = ("__unreadable__", f.get("name"))
        else:
            nm = (f.get("sample_name") or "").strip()
            label = (("name", _norm_name(nm)) if nm
                     else ("desc", (f.get("sample") or "")))
            key = (_norm_cmd(f.get("command")), label)
        if cur is not None and key == cur_key:
            cur["members"].append(f)
            continue
        cls = nxsread.classify_command(f.get("command") or "")
        cur = {"command": f.get("command") or "",
               "sample": f.get("sample") or "",
               "sample_name": f.get("sample_name") or "",
               "kind": cls["kind"], "lims_type": cls["lims_type"],
               "members": [f]}
        cur_key = key
        runs.append(cur)
    out = []
    for r in runs:
        mem = r["members"]
        tss = [_ts_dt(m.get("ts")) for m in mem]
        gaps = []
        for a, b in zip(tss, tss[1:]):
            if a is not None and b is not None:
                gaps.append((b - a).total_seconds())
        r["n_files"] = len(mem)
        r["first_ts"] = mem[0].get("ts") or ""
        r["last_ts"] = mem[-1].get("ts") or ""
        if gaps:
            gs = sorted(gaps)
            k = len(gs) // 2
            r["med_gap_s"] = gs[k] if len(gs) % 2 else (gs[k - 1] + gs[k]) / 2
            r["max_gap_s"] = gs[-1]
        else:
            r["med_gap_s"] = r["max_gap_s"] = None
        out.append(r)
    return out


# --------------------------------------------------------------------------- #
# per-file facts (one h5py open; the grouping pass reuses G0's inspect)
# --------------------------------------------------------------------------- #

def file_facts(path: str) -> tuple[str, str]:
    """(command, sample description) of a ``.nxs`` file's first entry.

    Raises :class:`nxsread.NxsError` (or any HDF5 error) for unreadable
    files - the caller turns that into a single-file group."""
    import h5py
    with h5py.File(path, "r", libver="latest") as f:
        names = sorted(k for k in f.keys() if k.startswith("entry")
                       and not k.startswith("__"))
        if not names:
            raise nxsread.NxsError("no entry* group")
        ent = nxsread.read_entry(f, names[0])
    return ent.get("command") or "", ent.get("sample") or ""


_CACHED_KEYS = ("command", "sample", "sample_name", "nxs_kind", "lims_type")
_LEGACY_FACT_KEYS = _CACHED_KEYS + (
    "n_points", "exposure_s", "energy", "emission", "user", "title",
    "truncated")


def apply_facts(con: sqlite3.Connection, row: dict, ent: dict) -> None:
    """Backfill one scan row from an inspected entry (shared with the web
    layer's lazy per-access path): type = LIMS vocabulary, stacks get the
    en range, signals gain the file-derived facts. Corrupt entries
    (``error`` set / empty) are left untouched - ``unknown`` is honest.

    The facts are stamped with :data:`FACTS_VERSION` + the row's byte count
    so a regroup can reuse them without reopening the HDF5 file; the byte
    count changes on a rescan when the file was replaced."""
    if not ent or ent.get("error"):
        return
    try:
        sig = json.loads(row.get("signals") or "{}")
    except (ValueError, TypeError):
        sig = {}
    if not isinstance(sig, dict):
        sig = {}
    lims = ent.get("lims_type") or "OTH"
    en = ent.get("en") or {}
    ev_min = ev_max = None
    if ent.get("kind") == "stack":
        ev_min = en.get("lo") if en else ent.get("en_lo")
        ev_max = en.get("hi") if en else ent.get("en_hi")
    sig.update({
        "command": ent.get("command") or "",
        "lims_type": lims,
        "n_points": ent.get("n_points") or 0,
        "exposure_s": ent.get("exposure_s"),
        "energy": ent.get("energy"),
        "emission": bool(ent.get("emission")),
        "user": ent.get("user") or "",
        "title": ent.get("title") or "",
        "sample": ent.get("sample") or "",
        "sample_name": ent.get("sample_name") or "",
        "nxs_kind": ent.get("kind") or "other",
        "truncated": bool(ent.get("mismatches")),
        "nxs_facts_v": FACTS_VERSION,
    })
    if row.get("bytes") is not None:
        sig["nxs_bytes"] = row.get("bytes")
    payload = json.dumps(sig)
    if all(k in row for k in ("type", "ev_min", "ev_max", "signals")) \
            and row.get("type") == lims \
            and row.get("ev_min") == ev_min \
            and row.get("ev_max") == ev_max \
            and row.get("signals") == payload:
        return
    con.execute(
        """UPDATE scans SET type=?, ev_min=?, ev_max=?, signals=?
           WHERE id=?""",
        (lims, ev_min, ev_max, payload, row["id"]))


def _cached_file(row: dict) -> dict | None:
    """The run-member file dict for *row* when its cached signals already
    carry this version's facts and the file has not changed size; None means
    the HDF5 file must be inspected."""
    try:
        sig = json.loads(row.get("signals") or "{}")
    except (ValueError, TypeError):
        return None
    if not isinstance(sig, dict):
        return None
    version = sig.get("nxs_facts_v")
    if version == FACTS_VERSION:
        if not all(k in sig for k in _LEGACY_FACT_KEYS):
            return None
        cb, rb = sig.get("nxs_bytes"), row.get("bytes")
        if cb is not None and rb is not None and cb != rb:
            return None
    elif not all(k in sig for k in _LEGACY_FACT_KEYS):
        return None
    return {"id": row["id"], "name": row["name"], "ts": row.get("ts") or "",
            "command": sig.get("command") or "",
            "sample": sig.get("sample") or "",
            "sample_name": sig.get("sample_name") or "",
            "unreadable": False}


def _read_one_file(task: tuple[int, str]) -> tuple[int, dict | None]:
    """Worker body: lightweight inspect of one ``.nxs`` file. Returns
    ``(scan_id, entry_dict)`` or ``(scan_id, None)`` for unreadable files."""
    sid, path = task
    try:
        doc = nxsread.inspect_nxs_light(path)
        ent = (doc.get("entries") or [None])[0]
        if doc.get("error") or not ent or ent.get("error"):
            return sid, None
        return sid, ent
    except Exception:                       # noqa: BLE001 - corrupt file
        return sid, None


def _group_workers(n_tasks: int) -> int:
    if n_tasks <= _SERIAL_THRESHOLD:
        return 1
    try:
        cpus = os.cpu_count() or 1
    except OSError:
        cpus = 1
    workers = min(_MAX_WORKERS, max(1, cpus - 2))
    chunks = (n_tasks + _READ_CHUNK - 1) // _READ_CHUNK
    return max(1, min(workers, chunks))


def _worker_env() -> dict:
    """Env for the standalone inspect worker: the package root on
    PYTHONPATH (the web process is usually started from the repo root)."""
    env = os.environ.copy()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    old = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([root, old]) if old else root
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _subprocess_slice(slice_tasks, env, cancel, results, report) -> bool:
    """Inspect one slice of files in a separate interpreter process.

    subprocess + module entrypoint deliberately replaces multiprocessing:
    forkserver/spawn workers launched from the threaded uvicorn server can
    stall at shutdown, leaving the job "running" forever after every file
    was read. A plain child interpreter has none of that shared state.
    Returns True when cancelled; failures fall back to serial reads."""
    if not slice_tasks:
        return False
    if cancel is not None and cancel.is_set():
        return True
    names = {sid: name for sid, _path, name in slice_tasks}
    seen: set[int] = set()
    tpath = None
    proc = None
    cancelled = False
    try:
        fd, tpath = tempfile.mkstemp(prefix="sgm_grp_", suffix=".json")
        with os.fdopen(fd, "w") as fh:
            json.dump([[sid, path] for sid, path, _n in slice_tasks], fh)
        proc = subprocess.Popen(
            [sys.executable, "-m", "sgmviewer._group_worker", tpath],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
        for line in proc.stdout:
            if cancel is not None and cancel.is_set():
                cancelled = True
                proc.terminate()
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                sid = int(obj["sid"])
            except (ValueError, KeyError, TypeError):
                continue
            if sid in seen:
                continue
            seen.add(sid)
            results[sid] = obj.get("ent")
            report(names.get(sid, ""))
        if cancelled:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return True
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        err = ""
        try:
            err = (proc.stderr.read() or "").strip()
        except (OSError, ValueError):
            pass
        missing = [t for t in slice_tasks if t[0] not in seen]
        if missing and not (cancel is not None and cancel.is_set()):
            _log.warning("grouping worker returned %d/%d results (rc=%s%s); "
                         "reading the rest serially",
                         len(seen), len(slice_tasks), proc.returncode,
                         f": {err[:400]}" if err else "")
            for sid, path, name in missing:
                if cancel is not None and cancel.is_set():
                    return True
                _sid, ent = _read_one_file((sid, path))
                results[sid] = ent
                report(name)
        return False
    except Exception as exc:                # noqa: BLE001 - fall back serially
        _log.warning("grouping worker failed (%s); reading rest serially", exc)
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:               # noqa: BLE001
                pass
        for sid, path, name in slice_tasks:
            if sid in seen:
                continue
            if cancel is not None and cancel.is_set():
                return True
            _sid, ent = _read_one_file((sid, path))
            results[sid] = ent
            report(name)
        return False
    finally:
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
        if tpath:
            try:
                os.unlink(tpath)
            except OSError:
                pass


def _inspect_parallel(tasks: list[tuple[int, str, str]],
                      cancel, progress, total: int,
                      start_done: int) -> tuple[dict, bool]:
    """Inspect uncached files, in worker processes for large projects.
    Returns ({scan_id: entry_or_None}, cancelled)."""
    results: dict[int, dict | None] = {}
    if not tasks:
        return results, False
    done = start_done
    plock = threading.Lock()

    def report(name: str) -> None:
        nonlocal done
        with plock:
            done += 1
            if progress is not None:
                progress({"done": done, "total": total, "current": name})

    workers = _group_workers(len(tasks))
    if workers <= 1:
        for sid, path, name in tasks:
            if cancel is not None and cancel.is_set():
                return results, True
            _sid, ent = _read_one_file((sid, path))
            results[sid] = ent
            report(name)
        return results, False

    env = _worker_env()
    # strided slices balance unreadable/slow files across workers
    slices = [tasks[i::workers] for i in range(workers)]
    cancelled = False
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_subprocess_slice, sl, env, cancel, results,
                          report) for sl in slices if sl]
        for fut in as_completed(futs):
            try:
                if fut.result():
                    cancelled = True
            except Exception as exc:        # noqa: BLE001 - defensive
                _log.warning("grouping inspection task failed: %s", exc)
                cancelled = True
    return results, cancelled


def _apply_facts_batched(con: sqlite3.Connection,
                         pairs: list[tuple[dict, dict]]) -> None:
    """Backfill the catalogue in short transactions (one commit per
    ``_FACTS_BATCH`` rows, not per file); a failure is logged and rolled back
    without ever affecting group membership."""
    pending = 0
    for row, ent in pairs:
        try:
            apply_facts(con, row, ent)
            pending += 1
            if pending >= _FACTS_BATCH:
                con.commit()
                pending = 0
        except Exception as exc:            # noqa: BLE001 - backfill only
            _log.warning("facts backfill failed for scan %s (%s): %s",
                         row.get("name"), row.get("id"), exc)
            try:
                con.rollback()
            except sqlite3.Error:
                pass
            pending = 0
    if pending:
        try:
            con.commit()
        except Exception as exc:            # noqa: BLE001 - backfill only
            _log.warning("facts backfill commit failed: %s", exc)
            try:
                con.rollback()
            except sqlite3.Error:
                pass


# --------------------------------------------------------------------------- #
# the project pass
# --------------------------------------------------------------------------- #

def compute_groups(db_path: str, project: str, base: str | None,
                   progress=None, cancel=None) -> dict:
    """Compute + store one project's scan groups.

    *base* is the project directory (projects.path); scans are taken from
    the catalogue (kind='nxs', time order). Files already carrying this
    version's cached facts are reused without opening HDF5; missing/stale
    files are read with the lightweight reader in worker processes, runs
    built, old rows replaced, and the new facts backfilled in batched
    transactions. *progress(step_dict)* is called per file; *cancel*
    (threading.Event) stops between batches - completed groups are NOT stored
    when cancelled (a partial pass would misreport membership; re-run
    instead). Returns a summary dict."""
    con = _connect(db_path)
    try:
        if cancel is not None and cancel.is_set():
            return {"cancelled": True, "n_files": 0, "n_groups": 0}
        prow = con.execute("SELECT path FROM projects WHERE name=?",
                           (project,)).fetchone()
        root = (prow["path"] if prow else None) or base or ""
        rows = [dict(r) for r in con.execute(
            """SELECT id, name, ts, bytes, type, ev_min, ev_max, signals
               FROM scans WHERE project=? AND kind='nxs'
               ORDER BY ts, id""", (project,))]

        cached: dict[int, dict] = {}
        tasks: list[tuple[int, str, str]] = []
        for r in rows:
            cf = _cached_file(r)
            if cf is not None:
                cached[r["id"]] = cf
            else:
                tasks.append((r["id"], os.path.join(root, "raw", r["name"]),
                              r["name"]))
        if progress is not None and cached:
            progress({"done": len(cached), "total": len(rows), "current": None})
        results, cancelled = _inspect_parallel(tasks, cancel, progress,
                                               len(rows), len(cached))
        if cancelled:
            return {"cancelled": True,
                    "n_files": len(cached) + len(results), "n_groups": 0}

        files = []
        to_backfill: list[tuple[dict, dict]] = []
        for r in rows:
            sid = r["id"]
            if sid in cached:
                files.append(cached[sid])
                continue
            ent = results.get(sid)
            if ent is None:
                files.append({"id": sid, "name": r["name"],
                              "ts": r["ts"] or "", "command": "",
                              "sample": "", "sample_name": "",
                              "unreadable": True})
            else:
                # membership is fixed by the inspect above; the catalogue
                # backfill is best-effort and must NEVER join the try -
                # a backfill failure used to double-append the row (once
                # readable, once "unreadable"), duplicating the scan into
                # two groups.
                files.append({"id": sid, "name": r["name"],
                              "ts": r["ts"] or "",
                              "command": ent.get("command") or "",
                              "sample": ent.get("sample") or "",
                              "sample_name": ent.get("sample_name") or "",
                              "unreadable": False})
                to_backfill.append((r, ent))
        _apply_facts_batched(con, to_backfill)
        runs = build_runs(files)
        now = datetime.now().isoformat(timespec="seconds")
        con.execute("DELETE FROM scan_groups WHERE project=?", (project,))
        for run in runs:
            members = [{"id": m["id"], "name": m["name"], "ts": m["ts"]}
                       for m in run["members"]]
            con.execute(
                """INSERT INTO scan_groups
                   (id, project, command, sample, sample_name, kind,
                    lims_type, n_files, first_ts, last_ts, med_gap_s,
                    max_gap_s, members, computed_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (stable_group_id(con, project, members[0]["name"]),
                 project, run["command"], run["sample"],
                 run["sample_name"], run["kind"],
                 run["lims_type"], run["n_files"], run["first_ts"],
                 run["last_ts"], run["med_gap_s"], run["max_gap_s"],
                 json.dumps(members), now))
        con.commit()
        return {"cancelled": False, "n_files": len(files),
                "n_groups": len(runs),
                "n_unreadable": sum(1 for f in files if f["unreadable"]),
                "computed_at": now}
    finally:
        con.close()


def project_groups(db_path: str, project: str) -> list[dict]:
    """A project's stored groups, newest first (members excluded; the
    member list is served by :func:`group_members`). Each row carries
    ``first_id`` - the chronologically first member's scan id - so the
    project page can open the group's first file in the dataset viewer
    without fetching the member list. The page shows groups and scans
    under one column set, so each row also carries the member
    aggregates those columns need: the energy range the group spans
    (``ev_min``/``ev_max`` - the members' lowest low and highest high)
    and their total ``bytes``. A member whose scan row is gone, or was
    never inspected, contributes nothing - honest nulls, never a
    guess."""
    con = _connect(db_path)
    try:
        rows = con.execute(
            """SELECT id, project, command, sample, sample_name, kind,
                      lims_type, n_files, first_ts, last_ts, med_gap_s,
                      max_gap_s, computed_at, members
               FROM scan_groups WHERE project=?
               ORDER BY first_ts DESC, id""", (project,)).fetchall()
        out = []
        per_group: list[list[int]] = []
        all_ids: list[int] = []
        for r in rows:
            d = dict(r)
            ids: list[int] = []
            try:
                mem = json.loads(d.pop("members") or "[]")
                d["first_id"] = mem[0]["id"] if mem else None
                ids = [m["id"] for m in mem
                       if isinstance(m, dict) and m.get("id") is not None]
            except (ValueError, KeyError, TypeError):
                d["first_id"] = None
            per_group.append(ids)
            all_ids.extend(ids)
            out.append(d)
        # one pass over the members' scan rows (never an N+1 per group)
        agg: dict[int, sqlite3.Row] = {}
        if all_ids:
            ph = ",".join("?" * len(all_ids))
            agg = {s["id"]: s for s in con.execute(
                f"SELECT id, ev_min, ev_max, bytes FROM scans "
                f"WHERE id IN ({ph})", all_ids)}
        for d, ids in zip(out, per_group):
            lo = [agg[i]["ev_min"] for i in ids
                  if i in agg and agg[i]["ev_min"] is not None]
            hi = [agg[i]["ev_max"] for i in ids
                  if i in agg and agg[i]["ev_max"] is not None]
            by = [agg[i]["bytes"] for i in ids
                  if i in agg and agg[i]["bytes"] is not None]
            d["ev_min"] = min(lo) if lo else None
            d["ev_max"] = max(hi) if hi else None
            d["bytes"] = sum(by) if by else None
        return out
    finally:
        con.close()


def group_members(db_path: str, group_id: int) -> dict | None:
    """One group with its member scan rows (catalogue-joined: the fields
    the project's Scans tab renders - id, name, ts, bytes, type, kind,
    energy range and the grouping pass' signals facts). None when the
    group id is unknown."""
    con = _connect(db_path)
    try:
        g = con.execute("SELECT * FROM scan_groups WHERE id=?",
                        (group_id,)).fetchone()
        if g is None:
            return None
        g = dict(g)
        members = json.loads(g.pop("members") or "[]")
        out = []
        for m in members:
            s = con.execute(
                """SELECT id, name, ts, bytes, type, kind, ev_min, ev_max,
                          signals
                   FROM scans WHERE id=?""", (m["id"],)).fetchone()
            row = dict(s) if s else {**m, "bytes": None, "type": None,
                                     "kind": None, "ev_min": None,
                                     "ev_max": None, "signals": None}
            # the grouping pass (G0b) backfills the intuitive facts into
            # signals; promote them like /api/project does, so a member
            # row carries the same fields the project's Scans tab shows
            try:
                sig = json.loads(row.pop("signals") or "{}")
            except (TypeError, ValueError):
                sig = {}
            row["sample"] = sig.get("sample")
            row["sample_name"] = sig.get("sample_name")
            row["command"] = sig.get("command")
            row["nxs_kind"] = sig.get("nxs_kind")
            row["lims_type"] = sig.get("lims_type")
            out.append(row)
        g["members"] = out
        return g
    finally:
        con.close()