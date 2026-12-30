"""FastAPI server for the SGM inventory web UI.

Serves the static single-page UI plus JSON APIs over the SQLite catalogue.
Read-only on beamline data; the only mutable action is triggering an
incremental rescan (a child ``sgmviewer.scanner`` process).

Usage:
    python -m sgmviewer.web [--host 127.0.0.1] [--port 8765]
                               [--db PATH] [--data-root PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import zlib
from collections import OrderedDict
from datetime import date, datetime, timezone

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders
import numpy as np

from . import access, calib_override, energy_calib, fit_config, grouping, health, normalization, nxssample, sample_selection, samplestack, scanner, viewer


class GZipText:
    """Gzips text-ish responses (the JSON APIs, HTML/JS/CSS) above a minimum
    size.

    The stock starlette GZipMiddleware compresses everything, including the
    already-compressed binaries this app serves (HDF5 scan downloads, PNG
    plots) - CPU for no size win. The JSON payloads are verbose and
    repetitive and shrink ~10x, which matters for browsers reaching the
    server through tunnels or VPN links (the normalization page's boot
    fetches once totalled ~3.5 MiB on the wire). ``pathsend`` responses
    (servers that can sendfile directly) pass through untouched.
    """

    _TYPES = ("application/json", "application/javascript", "text/",
              "image/svg+xml")

    def __init__(self, app, minimum_size: int = 512, compresslevel: int = 6):
        self.app = app
        self.minimum_size = minimum_size
        self.compresslevel = compresslevel

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if "gzip" not in Headers(scope=scope).get("accept-encoding", "").lower():
            await self.app(scope, receive, send)
            return

        # mode: None (undecided) -> "gz" | "raw"; the start message is held
        # until the first chunk reveals the content type and body size
        st = {"start": None, "mode": None, "co": None, "sent": False}

        async def send_gz(message):
            mtype = message["type"]
            if mtype == "http.response.start":
                st["start"] = message
                return
            if st["mode"] is None:
                body = message.get("body", b"") if mtype == "http.response.body" else b""
                more = (message.get("more_body", False)
                        if mtype == "http.response.body" else True)
                ctype = ""
                if mtype == "http.response.body":
                    for k, v in st["start"]["headers"]:
                        if k == b"content-type":
                            ctype = v.decode("latin-1").lower()
                            break
                if (mtype != "http.response.body"        # pathsend & co.
                        or not ctype.startswith(self._TYPES)
                        or (not more and len(body) < self.minimum_size)):
                    st["mode"] = "raw"
                else:
                    st["mode"] = "gz"
                    st["co"] = zlib.compressobj(self.compresslevel,
                                                zlib.DEFLATED,
                                                zlib.MAX_WBITS | 16)
                    h = MutableHeaders(scope=st["start"])
                    h.add_vary_header("Accept-Encoding")
                    h["Content-Encoding"] = "gzip"
                    if more and "content-length" in h:
                        del h["content-length"]
            if st["mode"] == "raw":
                if not st["sent"]:
                    st["sent"] = True
                    await send(st["start"])
                await send(message)
                return
            if mtype != "http.response.body":            # after start: odd, pass on
                await send(message)
                return
            body = message.get("body", b"")
            more = message.get("more_body", False)
            chunk = st["co"].compress(body)
            if not more:
                chunk += st["co"].flush()
            if not st["sent"]:
                st["sent"] = True
                if not more:
                    MutableHeaders(scope=st["start"])["Content-Length"] = str(len(chunk))
                await send(st["start"])
            await send({"type": "http.response.body", "body": chunk,
                        "more_body": more})

        await self.app(scope, receive, send_gz)


app = FastAPI(title="SGM inventory")
app.add_middleware(GZipText, minimum_size=512)

STATE = {
    "db": scanner.DEFAULT_DB,
    "data_root": scanner.DEFAULT_DATA_ROOT,
    # import-time placeholders: web.main() sets every field from the CLI
    # (the CLI default mode is "user"; the beamline passes --mode staff)
    "mode": "staff",
    "layout": "beamline",
    "scope": access.Scope("staff"),
    "rescan": {"running": False, "started": None, "finished": None,
               "returncode": None, "log_tail": ""},
}
_rescan_lock = threading.Lock()

# Short-lived cache for the catalogue-wide aggregates behind the overview
# page.  /api/summary and /api/timeline each full-scan the scans table
# (412k rows at time of writing); caches keep repeat page loads instant and
# are invalidated whenever the catalogue changes underneath them.
_CATALOGUE_CACHE: dict = {}
_CATALOGUE_CACHE_LOCK = threading.Lock()
_CATALOGUE_CACHE_TTL = 30.0


def _catalogue_cache_get(key):
    with _CATALOGUE_CACHE_LOCK:
        ent = _CATALOGUE_CACHE.get(key)
        if ent is not None and ent[0] > time.monotonic():
            return ent[1]
    return None


def _catalogue_cache_put(key, value):
    with _CATALOGUE_CACHE_LOCK:
        _CATALOGUE_CACHE[key] = (time.monotonic() + _CATALOGUE_CACHE_TTL,
                                 value)
    return value


def _invalidate_catalogue_cache() -> None:
    with _CATALOGUE_CACHE_LOCK:
        _CATALOGUE_CACHE.clear()


@app.exception_handler(access.AccessDenied)
def _on_access_denied(request, exc):
    """Out-of-scope projects/scans are 404, never 403: existence must not
    leak (UI_PLAN.md phase 0)."""
    return JSONResponse({"detail": "not found"}, status_code=404)


@app.exception_handler(ValueError)
def _on_value_error(request, exc):
    """ValueErrors from the data layer are client-facing problems (bad
    scan, unreadable file, missing directory): 422 with the message, not
    a raw 500 (UI_PLAN.md phase 4)."""
    return JSONResponse({"detail": str(exc) or "invalid request"},
                        status_code=422)


@app.exception_handler(viewer.UnsupportedScan)
def _on_unsupported_scan(request, exc):
    """Wrong scan kind / unreadable detector file / not-ready fit: the
    caller asked for something this scan cannot provide. 422 with the
    message, never a 500 (UI_PLAN.md phase 4 names UnsupportedScan
    explicitly). Routes that catch it locally keep doing so."""
    return JSONResponse({"detail": str(exc) or "unsupported scan"},
                        status_code=422)


@app.exception_handler(Exception)
def _on_unhandled(request, exc):
    """Never leak a stack trace to the browser: log it server-side and
    answer with a readable 500 the UI can turn into a banner with
    'Copy diagnostics'."""
    logging.getLogger("sgmviewer.web").exception(
        "unhandled error on %s %s", request.method, request.url.path,
        exc_info=exc)
    return JSONResponse(
        {"detail": "internal server error - logged on the server; "
                   "please report it (Help > Copy diagnostics)"},
        status_code=500)


def _scope() -> access.Scope:
    return STATE["scope"]


def _check_project(name: str) -> None:
    """Raise AccessDenied (-> 404) when the project is out of scope."""
    con = db()
    try:
        _scope().guard_project(con, name)
    finally:
        con.close()


def _check_scan(scan_id: int) -> None:
    """Raise AccessDenied (-> 404) when the scan's project is out of scope."""
    con = db()
    try:
        if scan_id < 0:
            # G5b virtual scan: a synthesized group addressed as -gid.
            # There is no scans row (the scanner wipes those on rescan),
            # so the group table is the catalogue and scope is guarded
            # through the group's project.
            row = con.execute("SELECT project FROM scan_groups WHERE id = ?",
                              (-scan_id,)).fetchone()
            if row is None or not _scope().visible(con, row["project"]):
                raise access.AccessDenied(f"scan {scan_id}")
            return
        _scope().guard_scan(con, scan_id)
    finally:
        con.close()


def db() -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{STATE['db']}?mode=ro", uri=True,
                          timeout=30.0)
    con.row_factory = sqlite3.Row
    return con


def _rows(con, sql, params=()):
    return [dict(r) for r in con.execute(sql, params)]


def _fmt_bytes(n):
    for unit, div in (("TiB", 2**40), ("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{n} B"


# --------------------------------------------------------------------------- #
# APIs
# --------------------------------------------------------------------------- #

def _sgmcore_info() -> dict:
    """Version + latest calibration-profile date, for /api/config and the
    diagnostics bundle (UI_PLAN.md phase 4). Tolerates sgmcore being
    absent (viewer already degrades gracefully without it)."""
    out = {"sgmcore_version": "unknown", "profiles_latest": None}
    try:
        import sgmcore
        out["sgmcore_version"] = getattr(sgmcore, "__version__", "unknown")
    except ImportError:
        return out
    try:
        from sgmcore import tracking
        log = tracking.read_log()
        dates = [e.get("valid_from") for e in log if e.get("valid_from")]
        if dates:
            out["profiles_latest"] = max(dates)
    except Exception:
        pass
    return out


@app.get("/api/config")
def api_config():
    """Server configuration the UI needs up front: which mode this instance
    runs in, whether a data directory still has to be chosen (user mode),
    and the app version for the footer / bug reports."""
    scope = _scope()
    return {"mode": scope.mode, "layout": STATE["layout"],
            "data_root": scope.data_root,
            "needs_data_dir": scope.needs_data_dir,
            "version": __import__("sgmviewer").__version__,
            "recents": _load_datadir_state(STATE["db"]).get("recents", []),
            **_sgmcore_info()}

@app.get("/api/summary")
def api_summary():
    cache_key = ("summary", STATE["db"], STATE["mode"], _scope().data_root)
    cached = _catalogue_cache_get(cache_key)
    if cached is not None:
        return {**cached, "rescan": STATE["rescan"]}
    con = db()
    try:
        # user mode: totals cover only the projects under the data directory
        names = _scope().visible_names(con)
        pf, pp = access.in_clause(names, "name")
        sf, sp = access.in_clause(names, "s.project")
        qf, qp = access.in_clause(names, "project")
        w = f"WHERE {pf}" if pf else ""
        ws = f"WHERE {sf}" if sf else ""
        nw = f"WHERE n_exp > 0 AND {pf}" if pf else "WHERE n_exp > 0"
        qw = f"WHERE {qf}" if qf else ""
        totals = dict(con.execute(
            f"""SELECT COUNT(*) AS n_projects,
                      COALESCE(SUM(n_scans),0) AS n_scans,
                      COALESCE(SUM(total_bytes),0) AS total_bytes,
                      COALESCE(SUM(processed_bytes),0) AS processed_bytes,
                      MIN(first_ts) AS first_ts, MAX(last_ts) AS last_ts
               FROM projects {w}""", pp).fetchone())
        by_gen = _rows(con, f"""SELECT generation, COUNT(*) AS n_projects,
                                      COALESCE(SUM(n_scans),0) AS n_scans,
                                      COALESCE(SUM(total_bytes),0) AS bytes
                               FROM projects {w} GROUP BY generation
                               ORDER BY generation""", pp)
        by_type = _rows(con, f"""SELECT s.type, COUNT(*) AS n,
                                        COALESCE(SUM(s.bytes),0) AS bytes
                                 FROM scans s JOIN projects p
                                   ON p.name = s.project
                                 {ws} GROUP BY s.type ORDER BY n DESC""", sp)
        by_kind = _rows(con, f"""SELECT s.kind, COUNT(*) AS n,
                                        COALESCE(SUM(s.bytes),0) AS bytes
                                 FROM scans s JOIN projects p
                                   ON p.name = s.project
                                 {ws} GROUP BY s.kind ORDER BY n DESC""", sp)
        processed = dict(con.execute(
            f"""SELECT (SELECT COUNT(*) FROM projects {nw}) AS n_projects_processed,
                      (SELECT COUNT(*) FROM processed {qw}) AS n_reports""",
            pp + qp).fetchone())
        errors = con.execute(
            f"""SELECT COUNT(*) FROM projects
                WHERE error IS NOT NULL{' AND ' + pf if pf else ''}""",
            pp).fetchone()[0]
        last_scan = con.execute(
            "SELECT MAX(scanned_at) FROM projects").fetchone()[0]
    finally:
        con.close()
    totals["total_bytes_h"] = _fmt_bytes(totals["total_bytes"])
    totals["processed_bytes_h"] = _fmt_bytes(totals["processed_bytes"])
    for row in by_gen + by_type + by_kind:
        if "bytes" in row:
            row["bytes_h"] = _fmt_bytes(row["bytes"])
    out = {"totals": totals, "by_generation": by_gen, "by_type": by_type,
           "by_kind": by_kind, "processed": processed,
           "catalog_errors": errors, "last_catalog_update": last_scan}
    _catalogue_cache_put(cache_key, out)
    return {**out, "rescan": STATE["rescan"]}


@app.get("/api/timeline")
def api_timeline(bin: str = Query("month", pattern="^(month|year)$"),
                 gen: int | None = None, typ: str | None = None):
    """Dataset count and total bytes per time bin, for the charts."""
    cache_key = ("timeline", STATE["db"], STATE["mode"],
                 _scope().data_root, bin, gen, typ)
    cached = _catalogue_cache_get(cache_key)
    if cached is not None:
        return cached
    fmt = "%Y-%m" if bin == "month" else "%Y"
    where, params = [], []
    con = db()
    try:
        sf, sp = access.in_clause(_scope().visible_names(con), "s.project")
        if sf:
            where.append(sf)
            params += sp
        if gen is not None:
            where.append("p.generation = ?")
            params.append(gen)
        if typ:
            where.append("s.type = ?")
            params.append(typ)
        where.append("s.ts IS NOT NULL AND s.ts != ''")
        w = ("WHERE " + " AND ".join(where)) if where else ""
        sql = f"""
            SELECT strftime(?, s.ts) AS t,
                   COUNT(*) AS n,
                   COALESCE(SUM(s.bytes),0) AS bytes
            FROM scans s JOIN projects p ON p.name = s.project
            {w}
            GROUP BY t ORDER BY t
        """.strip()
        rows = _rows(con, sql, (fmt, *params))
    finally:
        con.close()
    for r in rows:
        r["bytes_h"] = _fmt_bytes(r["bytes"])
    return _catalogue_cache_put(cache_key, {"bin": bin, "points": rows})


_PI_PRJ_RE = re.compile(r"prj\d\d[A-Z](\d+)$")
_PI_CACHE: dict[str, str] | None = None


def _pi_names() -> dict[str, str]:
    """Principal-investigator names per proposal number, crawled from
    the facility user portal. Place a ``pi_names.json`` (``{"pis": {prj:
    name}}``) next to this module to enable PI search; none is shipped."""
    global _PI_CACHE
    if _PI_CACHE is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "pi_names.json")
        try:
            with open(path) as f:
                _PI_CACHE = json.load(f).get("pis", {})
        except (OSError, ValueError):
            _PI_CACHE = {}
    return _PI_CACHE


def _pi_for(project: str) -> str:
    m = _PI_PRJ_RE.match(project)
    return _pi_names().get(m.group(1), "") if m else ""


def _pi_name_hits(q: str) -> list[str]:
    """Project names whose PI contains ``q`` (case-insensitive substring).
    PI names live in pi_names.json keyed by proposal number, not in a SQL
    column, so the match happens here and the caller folds the hits into
    the query as an IN list (scope filters still apply on top)."""
    ql = (q or "").lower()
    pis = _pi_names()
    if not ql or not pis:
        return []
    hits = []
    con = db()
    try:
        for (name,) in con.execute("SELECT name FROM projects"):
            m = _PI_PRJ_RE.match(name)
            if m and ql in pis.get(m.group(1), "").lower():
                hits.append(name)
    finally:
        con.close()
    return hits


@app.get("/api/projects")
def api_projects(gen: int | None = None, q: str = "", dsq: str = "",
                 layout: str = "", limit: int = 200, offset: int = 0,
                 sort: str = "last_ts", dir: str = "desc"):
    # whitelist sortable columns / directions (never interpolate user input)
    sort_cols = {"last_ts", "first_ts", "n_scans", "total_bytes", "name"}
    if sort not in sort_cols:
        sort = "last_ts"
    dir_sql = "ASC" if dir.lower() == "asc" else "DESC"
    where, params = [], []
    if gen is not None:
        where.append("generation = ?")
        params.append(gen)
    if layout:
        where.append("layout = ?")
        params.append(layout)
    if q or dsq:
        # q matches the project name or one of its PI names; dsq matches
        # projects that *contain* a dataset (scan) whose name partially
        # matches. The landing-page search box sends both with the same
        # text, giving the union "name/PI matches OR holds a matching
        # dataset"; dsq alone is the cross-project "which project has this
        # dataset?" question.
        conds = []
        if q:
            conds.append("name LIKE ?")
            params.append(f"%{q}%")
            # PI names are not a column (pi_names.json, keyed by proposal
            # number): match them in Python and fold the hits in
            pi_hits = _pi_name_hits(q)
            for i in range(0, len(pi_hits), 500):
                chunk = pi_hits[i:i + 500]
                conds.append("name IN (%s)" % ",".join("?" * len(chunk)))
                params += chunk
        if dsq:
            conds.append("name IN (SELECT project FROM scans"
                         " WHERE name LIKE ?)")
            params.append(f"%{dsq}%")
        where.append("(" + " OR ".join(conds) + ")")
    con = db()
    try:
        pf, pp = _scope().project_sql(con, "name")
        if pf:
            where.append(pf)
            params += pp
        w = ("WHERE " + " AND ".join(where)) if where else ""
        # normalization progress per project; the normalization table only
        # exists once the normalization feature has been used
        has_norm = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='normalization'").fetchone() is not None
        norm_expr = ("(SELECT COUNT(*) FROM normalization n"
                     "  JOIN scans s ON s.id = n.scan_id"
                     " WHERE s.project = p.name)") if has_norm else "0"
        total = con.execute(f"SELECT COUNT(*) FROM projects p {w}",
                            params).fetchone()[0]
        rows = _rows(con, f"""SELECT p.name, p.generation, p.layout, p.n_scans,
                                     p.total_bytes, p.first_ts, p.last_ts,
                                     p.n_exp, p.n_reports, p.processed_bytes,
                                     p.error,
                                     {norm_expr} AS n_norm
                              FROM projects p {w}
                              ORDER BY p.{sort} {dir_sql} NULLS LAST, p.name
                              LIMIT ? OFFSET ?""", (*params, limit, offset))
    finally:
        con.close()
    for r in rows:
        r["total_bytes_h"] = _fmt_bytes(r["total_bytes"])
        r["pi"] = _pi_for(r["name"])
    return {"total": total, "offset": offset, "limit": limit,
            "sort": sort, "dir": dir_sql.lower(), "projects": rows}


#: minimum query length for the dataset-name search: one character matches
#: half the catalogue and is never what the user meant.
DS_SEARCH_MIN = 2


@app.get("/api/search/datasets")
def api_search_datasets(q: str = "", limit: int = 40,
                        sort: str = "ts", dir: str = "desc"):
    """Partial-name search over dataset (scan) names, across projects.

    The landing page's "which project has this dataset?" search. Scope-
    filtered like every list endpoint (user mode only sees datasets whose
    project is inside the data directory); ``truncated`` says when more
    matches exist than *limit* allows. ``sort`` orders the whole match
    set server-side (the size column sorts every match, not just the
    displayed page); default newest first.
    """
    q = (q or "").strip()
    # whitelist sortable columns / directions (never interpolate user input)
    sort_cols = {"ts": "s.ts", "name": "s.name", "bytes": "s.bytes",
                 "kind": "s.kind", "project": "s.project"}
    if sort not in sort_cols:
        sort = "ts"
    dir_sql = "ASC" if dir.lower() == "asc" else "DESC"
    if len(q) < DS_SEARCH_MIN:
        return {"q": q, "total": 0, "n_projects": 0,
                "truncated": False, "sort": sort, "dir": dir_sql.lower(),
                "results": []}
    limit = max(1, min(limit, 100))
    con = db()
    try:
        where, params = ["s.name LIKE ?"], [f"%{q}%"]
        pf, pp = _scope().project_sql(con, "p.name")
        if pf:
            where.append(pf)
            params += pp
        w = " AND ".join(where)
        total, n_proj = con.execute(
            f"""SELECT COUNT(*), COUNT(DISTINCT s.project)
                FROM scans s JOIN projects p ON p.name = s.project
                WHERE {w}""", params).fetchone()
        rows = _rows(con, f"""SELECT s.id, s.name, s.project, s.kind, s.ts,
                                    s.bytes
                             FROM scans s JOIN projects p ON p.name = s.project
                             WHERE {w}
                             ORDER BY {sort_cols[sort]} {dir_sql} NULLS LAST,
                                      s.id DESC
                             LIMIT ?""", (*params, limit + 1))
    finally:
        con.close()
    truncated = len(rows) > limit
    for r in rows[:limit]:
        r["bytes_h"] = _fmt_bytes(r["bytes"])
    return {"q": q, "total": total, "n_projects": n_proj,
            "truncated": truncated, "sort": sort, "dir": dir_sql.lower(),
            "results": rows[:limit]}


@app.get("/api/project/{name}")
def api_project(name: str, limit: int = 500):
    _check_project(name)
    con = db()
    try:
        proj = con.execute("SELECT * FROM projects WHERE name=?", (name,)).fetchone()
        if proj is None:
            raise HTTPException(404, "project not found")
        proj = dict(proj)
        proj["pi"] = _pi_for(name)
        proj["scans"] = _rows(con, """SELECT id, name, kind, type, ts, bytes,
                                             n_files, n_ev, ev_min, ev_max,
                                             signals
                                      FROM scans WHERE project=?
                                      ORDER BY ts DESC, name LIMIT ?""",
                              (name, limit))
        proj["processed"] = _rows(con, """SELECT exp, report, scan_ref, bytes, mtime
                                          FROM processed WHERE project=?
                                          ORDER BY exp, report""", (name,))
        for s in proj["scans"]:
            s["bytes_h"] = _fmt_bytes(s["bytes"])
            # signals carry the classification extras; for flat gen-3 maps
            # they include the excitation energy and plan name the scanner
            # read from the h5 metadata (ev_min/ev_max stay NULL there)
            try:
                sig = json.loads(s.pop("signals") or "{}")
            except (TypeError, ValueError):
                sig = {}
            s["plan_name"] = sig.get("plan_name")
            s["excitation"] = sig.get("excitation")
            # gen1/2 dataset list: the grouping pass (G0b) backfills an
            # intuitive sample label, the LIMS type, the geometry class and
            # the command line into signals; promote them so the Scans tab
            # can lead with sample/type/command
            s["sample_name"] = sig.get("sample_name")
            s["sample"] = sig.get("sample")
            s["command"] = sig.get("command")
            s["nxs_kind"] = sig.get("nxs_kind")
            s["lims_type"] = sig.get("lims_type")
        proj["total_bytes_h"] = _fmt_bytes(proj["total_bytes"])
    finally:
        con.close()
    return proj


@app.get("/api/project/{name}/incomplete")
def api_project_incomplete(name: str, limit: int = 2000):
    """Scans whose files look missing or still arriving (UI_PLAN.md phase 4:
    incomplete transfers are reported, never treated as errors).

    Cheap on purpose: one isdir + one non-recursive scandir per scan, most
    recent first, capped by *limit*. A scan is incomplete when its
    directory is gone, or when a stack has fewer energy directories on
    disk than the catalogue recorded at scan time.

    Only directory-based kinds (stack/map) are checked: Gen
    1/2 ``raw/*.nxs`` files are not directory scans, and the viewer does
    not serve them, so "missing" would be noise rather than a transfer
    signal.
    """
    _check_project(name)
    con = db()
    try:
        prow = con.execute("SELECT path FROM projects WHERE name = ?",
                           (name,)).fetchone()
        if prow is None:
            raise HTTPException(404, "project not found")
        base = prow["path"] or os.path.join(STATE["data_root"],
                                            "projects", name)
        rows = _rows(con, """SELECT id, name, kind, n_ev, signals
                             FROM scans WHERE project = ?
                               AND kind IN ('stack', 'map')
                             ORDER BY ts DESC, name LIMIT ?""",
                     (name, limit))
    finally:
        con.close()
    root = os.path.join(base, "raw")
    incomplete = []
    for r in rows:
        try:
            sig = json.loads(r.get("signals") or "{}")
        except (ValueError, TypeError):
            sig = {}
        candidates = []
        rel = sig.get("relpath", "")
        if rel:
            candidates.append(os.path.normpath(os.path.join(base, rel)))
        day = sig.get("day", "")
        if day:
            candidates.append(os.path.join(root, day, r["name"]))
        candidates.append(os.path.join(root, r["name"]))
        path = next((p for p in candidates if os.path.isdir(p)), None)
        if path is None:
            incomplete.append({"scan_id": r["id"], "name": r["name"],
                               "reason": "missing",
                               "detail": "scan directory not found on disk"})
            continue
        n_ev = r["n_ev"] or 0
        if n_ev > 0:
            try:
                n_dirs = sum(1 for e in os.scandir(path) if e.is_dir())
            except OSError:
                continue
            if n_dirs < n_ev:
                incomplete.append({
                    "scan_id": r["id"], "name": r["name"],
                    "reason": "partial",
                    "detail": f"{n_dirs} of {n_ev} energy directories present"})
    return {"project": name, "checked": len(rows),
            "incomplete": incomplete}


@app.get("/api/rescan/status")
def api_rescan_status():
    """Lightweight rescan progress poll (the summary carries the same
    state but is too heavy for pages that only need this)."""
    return STATE["rescan"]


@app.post("/api/rescan")
def api_rescan(force: bool = False):
    r = _start_rescan(force)
    if r.get("status") == "already running":
        return JSONResponse(r, status_code=409)
    return r


def _watch_rescan(proc):
    out = proc.stdout.read() if proc.stdout else ""
    proc.wait()
    STATE["rescan"].update(running=False,
                           finished=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           returncode=proc.returncode,
                           log_tail=out[-4000:])
    _invalidate_catalogue_cache()


# --------------------------------------------------------------------------- #
# data-directory setup (UI_PLAN.md phase 4, user mode)
# --------------------------------------------------------------------------- #

def _datadir_state_file(db_path: str) -> str:
    """Sidecar file remembering the user's chosen data directory across
    restarts (the laptop deployment must not ask twice)."""
    d = os.path.dirname(os.path.abspath(db_path)) or "."
    return os.path.join(d, "sgm_datadir.json")


def _load_datadir_state(db_path: str) -> dict:
    try:
        with open(_datadir_state_file(db_path)) as f:
            j = json.load(f)
        return j if isinstance(j, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_datadir_state(db_path: str, data_root: str) -> None:
    """Remember *data_root* as the current + most recent data directory
    (best effort: a read-only catalogue directory only loses the memory,
    not the session)."""
    st = _load_datadir_state(db_path)
    recents = [r for r in st.get("recents", []) if r != data_root]
    recents.insert(0, data_root)
    try:
        with open(_datadir_state_file(db_path), "w") as f:
            json.dump({"data_root": data_root, "recents": recents[:5]}, f)
    except OSError:
        pass


def _project_hint(data_root: str) -> int:
    """How many projects the scanner will find in *data_root*: the honest
    hint for the setup screen. It mirrors the scanner's discovery for the
    active layout (``auto``: the beamline archive shape when
    ``<root>/projects`` exists, structure-free search otherwise), so scan
    data sitting directly in the data directory - loose scan dirs at the
    top level, collected under the root project - and generic project
    folders are counted too, not just ``raw/``-shaped ones. The walk is
    directory-only and cheap next to the rescan it precedes."""
    layout = STATE["layout"]
    if layout == "auto":
        layout = ("beamline"
                  if os.path.isdir(os.path.join(data_root, "projects"))
                  else "generic")
    if layout == "beamline":
        found = scanner.discover_beamline_projects(data_root)
    elif layout == "user":
        found = scanner.discover_user_projects(data_root)
    else:
        found = scanner.discover_generic_projects(data_root)
    return len(found)


@app.get("/api/datadir")
def api_get_datadir():
    """Current data-directory state for the setup screen."""
    scope = _scope()
    return {"mode": scope.mode, "data_root": scope.data_root,
            "needs_data_dir": scope.needs_data_dir,
            "recents": _load_datadir_state(STATE["db"]).get("recents", [])}


@app.post("/api/datadir")
def api_set_datadir(body: dict):
    """Point a user-mode instance at a data directory (UI_PLAN.md phase 4).

    Validation is existence + readability only; the scan that follows does
    the real discovery. Staff mode refuses: there the data directory is the
    beamline root, set by the operator at launch."""
    if STATE["mode"] != "user":
        raise HTTPException(409, "this instance runs in staff mode; the "
                                 "data directory is set by the operator")
    path = str(body.get("path") or "").strip()
    if not path:
        raise HTTPException(422, "enter the full path of your data folder")
    real = os.path.realpath(os.path.expanduser(path))
    if not os.path.isdir(real):
        raise HTTPException(422, f"{real!r} is not a folder (or does not exist)")
    if not os.access(real, os.R_OK | os.X_OK):
        raise HTTPException(422, f"{real!r} is not readable")
    hint = _project_hint(real)
    STATE["data_root"] = real
    STATE["scope"] = access.Scope("user", real)
    _invalidate_catalogue_cache()
    _save_datadir_state(STATE["db"], real)
    out = {"data_root": real, "n_projects_hint": hint,
           "recents": _load_datadir_state(STATE["db"]).get("recents", [])}
    if body.get("scan", True):
        out["scan"] = _start_rescan()
    return out


def _start_rescan(force: bool = False) -> dict:
    """Launch the scanner child process; shared by POST /api/rescan and the
    data-directory setup flow."""
    with _rescan_lock:
        if STATE["rescan"]["running"]:
            return {"status": "already running"}
        cmd = [sys.executable, "-m", "sgmviewer.scanner",
               "--db", STATE["db"], "--data-root", STATE["data_root"],
               "--layout", STATE["layout"],
               "--workers", "8"]
        if force:
            cmd.append("--force")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        STATE["rescan"] = {"running": True,
                           "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "finished": None, "returncode": None, "log_tail": ""}
        _invalidate_catalogue_cache()
        threading.Thread(target=_watch_rescan, args=(proc,), daemon=True).start()
        return {"status": "started", "pid": proc.pid}


# --------------------------------------------------------------------------- #
# dataset viewer (Gen 3 stacks / maps / surveys)
# --------------------------------------------------------------------------- #

#: dataset features a synthesized group (virtual scan, G5) serves from
#: the synthesis cache. Everything else - calibration, fits, clusters,
#: composites, geometry - needs gen3 machinery the virtual scan does
#: not have and refuses honestly. The gate below applies it in one
#: place instead of 20+ per-route guards; G5c adds the panels it serves
#: by moving them out of this set's complement, G5d the summary map the
#: dataset page's map panel fetches. flux/xasnorm joined when the
#: group's own synthesized monitors became its In-line sources
#: (mon:<name>): the group normalizes like gen3 does, with the F(E)
#: counters it carries - MCC channels and off-line I0 entries stay
#: gen3 machinery and the handlers refuse them honestly.
_SAMPLE_SERVED = frozenset({"info", "map", "map/rgb", "summary", "xas",
                            "xrftot", "xrfheat", "point", "progress",
                            "flux", "xasnorm"})
#: captures the id + the *whole* feature path, so sub-routes like
#: ``map/rgb`` and ``calibration/auto`` are matched in full (``map`` and
#: ``map/rgb`` are served; ``calibration`` is not)
_VIRTUAL_ROUTE_RE = re.compile(r"^/api/dataset/(-?\d+)(?:/(.*))?$")


@app.middleware("http")
async def _virtual_scan_gate(request, call_next):
    """422 for the dataset features a synthesized group cannot serve.

    Virtual scans are addressed as ``-gid`` (``scan_groups.id`` is a
    global autoincrement and real scans rowids are positive, so it can
    never collide). They have no catalogue row - the scanner wipes
    ``scans`` on every rescan - so they never appear in listings; the
    group's Synthesize job builds them and the Groups tab links here.
    The gate keeps every dataset route honest without touching them:
    a negative id on a non-served feature is refused here, and the
    served features resolve the group through :func:`_scan_path` /
    :func:`_info_or_400` (scope included)."""
    m = _VIRTUAL_ROUTE_RE.match(request.url.path)
    if m is not None and int(m.group(1)) < 0 \
            and (m.group(2) or "") not in _SAMPLE_SERVED:
        return JSONResponse(
            {"detail": "this feature is not available for synthesized "
                       "groups (virtual scan)"},
            status_code=422)
    return await call_next(request)


def _virtual_group(gid: int) -> dict | None:
    """The ``scan_groups`` row for a virtual scan (``scan_id = -gid``),
    or None when the group is unknown. The group table is the catalogue
    for synthesized groups: a ``scans`` row would be deleted by the next
    rescan (scanner.py wipes the project's rows and re-inserts only the
    files it found)."""
    con = db()
    try:
        g = con.execute(
            """SELECT g.*, p.path AS project_path
               FROM scan_groups g
               LEFT JOIN projects p ON p.name = g.project
               WHERE g.id = ?""", (gid,)).fetchone()
    finally:
        con.close()
    return dict(g) if g is not None else None


def _centre_step(centres: list) -> float | None:
    """The median positive step between cluster centres - the raster's
    cell size (the map UI's nominal spacing); None for a single centre
    or no positive step."""
    if len(centres) < 2:
        return None
    d = sorted(b - a for a, b in zip(centres, centres[1:]) if b > a)
    return d[len(d) // 2] if d else None


def _virtual_scan_path(scan_id: int) -> tuple[dict, str]:
    """Resolve a virtual scan id (``-gid``, G5b) like :func:`_scan_path`
    does a catalogue id: a synthetic catalogue row + a path.

    The path is the project's ``raw`` *directory*, never a data file:
    serving branches on ``info.source == "sample"`` and reads the
    synthesis cache (G5c), never the raw tree through this path."""
    row = _virtual_group(-scan_id)
    if row is None:
        raise HTTPException(404, "scan not found")
    _check_scan(scan_id)          # scope: the group's project
    base = row.get("project_path") or os.path.join(
        STATE["data_root"], "projects", row["project"])
    scope = _scope()
    if scope.mode == "user" and not access.is_within(scope.data_root, base):
        raise HTTPException(404, "scan not found")
    row = dict(row)
    row["id"] = scan_id
    row["project_path"] = base
    return row, os.path.join(base, "raw")


def _virtual_info(scan_id: int) -> viewer.ScanInfo:
    """ScanInfo for a synthesized group (G5b virtual scan).

    The synthesis cache's meta *is* the catalogue: the binned energy
    grid becomes the viewer's completed/intended energies (a synthesized
    group's "scan" runs on the bin centres), the surviving detectors and
    monitors fill the detector list and the MCC flag. Not synthesized
    yet -> an honest 422 pointing at the Synthesize job; the arrays
    themselves are served by the G5c sample branches, never through
    gen3's file machinery."""
    row, path = _scan_path(scan_id)          # 404s + scope + the row
    # G7: the group box's stored selection decides which members were
    # pooled; G7b: its recorded spacing decides which cache - /info must
    # describe the same dataset the serving endpoints resolve, not the
    # full-member one
    excl = sample_selection.get_excluded(STATE["db"], row["project"],
                                         -scan_id)
    km = _sample_key_and_members(row["project"], -scan_id, exclude=excl)
    _key, _members, stored = _sample_active_cache(row["project"], -scan_id,
                                                  excl, km)
    if stored is None:
        raise HTTPException(
            422, "this group is not synthesized yet - run the synthesis "
                 "job first (project page, Groups tab)")
    meta = stored["meta"]
    if meta.get("kind") == "mesh":
        # G6b: a 2D en x gap mesh group - the map panel's grid is energy
        # x gap, there is no member lattice and no energy slider to pin
        info = _mesh_scan_info(row, meta, path)
        info.scan_id = scan_id
        return info
    ok = [m for m in meta["members"] if m.get("status") == "ok"]
    nb = int(meta["n_bins"])
    centres = [float(meta["lo"]) + float(meta["bin_w"]) * (b + 0.5)
               for b in range(nb)]
    acq = None
    try:
        acq = date.fromisoformat(str(row.get("first_ts") or "")[:10])
    except ValueError:
        acq = None
    xs = sorted({float(c) for c in meta.get("x_centres") or []})
    ys = sorted({float(c) for c in meta.get("y_centres") or []})
    info = viewer.ScanInfo(
        path=path, kind="stack", h5_file=None,
        # the gen3 convention: the payload carries the project name
        # WITHOUT the "prj" prefix (viewer.py strips it for nxs scans;
        # the dataset page prepends it for titles/links); catalog_project
        # keeps the catalogue key verbatim for catalog-relative links
        project=(row["project"] or "").removeprefix("prj"),
        catalog_project=(row["project"] or ""),
        scan_name=(row.get("sample_name") or "").strip()
        or f"group {-scan_id}",
        acquired=acq,
        n_points=len(ok),
        step_mm=_centre_step(xs),
        x_range=(xs[0], xs[-1]) if len(xs) > 1 else None,
        y_range=(ys[0], ys[-1]) if len(ys) > 1 else None,
        intended_energies=list(centres),
        completed_energies=centres,
        detectors=list(meta.get("det_names") or []),
        has_mcc=bool(meta.get("mon_names")),
        source="sample",
        is_complete=True,
        notes=[f"synthesized from {len(ok)} file(s) at "
               f"{float(meta['bin_w']):g} eV bins "
               f"({meta.get('classification') or 'unknown'} positions)"]
        + ([f"the positions lie on a line {meta['line_axis']['length']:.3g} "
            f"mm long, not along a stage axis: the map's x is the distance "
            f"along that line"] if meta.get("line_axis") else []),
    )
    info.scan_id = scan_id
    return info


def _mesh_scan_info(row: dict, meta: dict, path: str) -> viewer.ScanInfo:
    """ScanInfo for a synthesized 2D en x gap mesh group (G6b): the map
    panel's grid *is* the energy x gap mesh - no member lattice, no
    energy slider (the map covers every bin), so the geometry rides in
    ``ScanInfo.mesh`` for the page's chips/overlay. Not synthesized yet
    -> the caller 422s before here."""
    ok = [m for m in meta.get("members") or []
          if m.get("status") == "ok"]
    acq = None
    try:
        acq = date.fromisoformat(str(row.get("first_ts") or "")[:10])
    except ValueError:
        acq = None
    n_seg = int(meta.get("n_seg") or 0)
    gap = [float(g) for g in meta.get("gap_centres") or []]
    nb = int(meta.get("n_bins") or 0)
    w = float(meta.get("bin_w") or 0.0)
    span = (f"2D energy x undulator-gap mesh: {n_seg} gap steps"
            + (f" ({gap[0]:.3g}-{gap[-1]:.3g} mm)" if len(gap) > 1 else "")
            + f" x {nb} energy bins at {w:g} eV - the map's x axis is "
              "energy, y axis gap; cell values are per-point XRF counts"
              " (an eV ROI window engages once the emission axis is "
              "calibrated)")
    return viewer.ScanInfo(
        path=path, kind="map", h5_file=None,
        # the gen3 convention: the payload carries the project name
        # WITHOUT the "prj" prefix; catalog_project keeps the catalogue
        # key verbatim for catalog-relative links
        project=(row["project"] or "").removeprefix("prj"),
        catalog_project=(row["project"] or ""),
        scan_name=(row.get("sample_name") or "").strip()
        or f"group {-int(row.get('id') or 0)}",
        acquired=acq,
        n_points=sum(int(m.get("n_points") or 0) for m in ok),
        detectors=list(meta.get("det_names") or []),
        has_mcc=False,
        source="sample",
        is_complete=True,
        notes=[span],
        mesh={"n_seg": n_seg, "gap_centres": gap, "n_bins": nb,
              "bin_w": w, "lo": float(meta.get("lo") or 0.0),
              "hi": float(meta.get("hi") or 0.0),
              "nch": int(meta.get("nch") or 0)},
    )


def _scan_path(scan_id: int) -> tuple[dict, str]:
    """Resolve a catalogue scan id to its on-disk path.

    Gen 3: a scan *directory* (raw/[day/]name). Gen 1/2 (GEN12_PLAN.md G0):
    the ``.nxs`` file itself (raw/name.nxs) - read in place, never
    transcoded.

    The project's recorded filesystem path (``projects.path``) is the
    anchor, so any layout works (beamline ``projects/<prj>/raw/...`` or a
    user's Globus download). In user mode the resolved path must stay
    inside the data directory (symlink-safe)."""
    if scan_id < 0:
        # G5b virtual scan: a synthesized group, no catalogue row
        return _virtual_scan_path(scan_id)
    con = db()
    try:
        row = con.execute(
            """SELECT s.*, p.path AS project_path
               FROM scans s LEFT JOIN projects p ON p.name = s.project
               WHERE s.id = ?""", (scan_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        raise HTTPException(404, "scan not found")
    _check_scan(scan_id)  # single choke point: every dataset route resolves
    # its files through here, so scope is enforced for all of them
    row = dict(row)
    project, name = row["project"], row["name"]
    base = row.get("project_path") or os.path.join(STATE["data_root"],
                                                   "projects", project)
    root = os.path.join(base, "raw")
    # Scan location: structure-free scans record their exact path relative
    # to the project in signals ("relpath"); fixed-layout scans fall back
    # to the raw/ convention (Gen 3: raw/<day>/<name>, day comes from the
    # scanner's signals json).
    try:
        sig = json.loads(row.get("signals") or "{}")
    except (ValueError, TypeError):
        sig = {}
    day = sig.get("day", "")
    is_nxs = name.lower().endswith(".nxs")
    candidates = []
    rel = sig.get("relpath", "")
    if rel:
        candidates.append(os.path.normpath(os.path.join(base, rel)))
    if day:
        candidates.append(os.path.join(root, day, name))
    candidates.append(os.path.join(root, name))
    scope = _scope()
    for p in candidates:
        if os.path.isdir(p) or (is_nxs and os.path.isfile(p)):
            if scope.mode == "user" and not access.is_within(scope.data_root, p):
                raise HTTPException(404, "scan not found")
            return row, p
    raise HTTPException(404, f"scan not found on disk for {project}/{name}")


def _record_nxs_meta(scan_id: int, row: dict, path: str) -> None:
    """Lazily backfill the catalogue's gen12 classification (GEN12_PLAN G0).

    On first access, a ``kind='nxs'`` scan's ``type`` becomes its LIMS
    vocabulary value (XAS/EEMs/uXRF/OTH) and its signals json gains the
    file-derived facts (command, n_points, exposure, emission axis, ...);
    energy scans also get the measured en range in ev_min/ev_max so list
    views show real ranges. Corrupt files are left ``unknown`` - the info
    endpoint reports them honestly. Writes happen only when something
    actually changes, so steady-state access is read-only. The write
    itself is shared with the G0b project grouping pass
    (:func:`grouping.apply_facts`)."""
    from sgmviewer import nxsread
    try:
        sig = json.loads(row.get("signals") or "{}")
    except (ValueError, TypeError):
        sig = {}
    if sig.get("command") and row.get("type") not in (None, "", "unknown"):
        return
    doc = nxsread.inspect_nxs(path)
    entries = doc.get("entries") or []
    ent = entries[0] if entries else {}
    if not ent or ent.get("error") or doc.get("error"):
        return
    # writable connection: web.db() is deliberately read-only (mode=ro);
    # the backfill is the one write a scan-data route performs.  It is an
    # optimisation, so use a short lock timeout and never let a busy
    # catalogue turn a dataset page into a 500: the next access retries.
    con = sqlite3.connect(STATE["db"], timeout=1.0)
    try:
        con.execute("PRAGMA busy_timeout=1000")
        grouping.apply_facts(con, {"id": scan_id, "signals": row.get("signals")}, ent)
        con.commit()
        _invalidate_catalogue_cache()
    except sqlite3.Error as exc:
        logging.getLogger("sgmviewer.web").warning(
            "metadata backfill deferred for scan %s: %s", scan_id, exc)
    finally:
        con.close()


def _info_or_400(scan_id: int) -> viewer.ScanInfo:
    if scan_id < 0:
        # G5b virtual scan: the synthesis cache is the catalogue
        return _virtual_info(scan_id)
    row, path = _scan_path(scan_id)
    try:
        info = viewer.get_info_cached(path)
    except viewer.UnsupportedScan as exc:
        raise HTTPException(422, str(exc)) from exc
    if row.get("kind") == "nxs":
        _record_nxs_meta(scan_id, row, path)
    if not info.scan_name and row.get("name"):
        # the catalogue name is the best fallback for name-parsed metadata
        # (e.g. "..._map_1300eV" carries the excitation energy); scans whose
        # h5 metadata has no scan name would otherwise look anonymous
        info.scan_name = row["name"]
    if row.get("project"):
        # the catalogue key verbatim: what catalog-relative links (project
        # page, normalization, standards, prev/next) must address the
        # project by. ``project`` stays the prefix-stripped display
        # convention; gen1/2 .nxs files carry no h5 scan_metadata, so the
        # catalogue row is their source for it too
        info.catalog_project = row["project"]
        if not info.project:
            info.project = row["project"].removeprefix("prj")
    if info.acquired is None and row.get("ts"):
        # loose scans (user mode: scan dirs sit directly under the data
        # root, no <day> level) carry no date in the path, and the viewer's
        # two derivations (name prefix, day dir) find nothing: the
        # catalogue's scan timestamp (the file mtime the scanner recorded)
        # is the honest fallback - the dataset page's date chip and the
        # Info tab's "acquired" row ride this field
        m = re.match(r"^(\d{4}-\d{2}-\d{2})", str(row["ts"]))
        if m:
            try:
                info.acquired = date.fromisoformat(m.group(1))
            except ValueError:
                pass
    _attach_calibration(info, scan_id)
    return info


def _nxs_unsupported(info, feature: str, why: str | None = None) -> None:
    """422 for gen1/2 ``.nxs`` scans on features that need gen3 machinery
    (GEN12_PLAN.md: data serving lands per phase). Honest refusal beats a
    crash or a silent empty result - the message says which phase will
    carry it, or (``why``) why the feature cannot apply at all."""
    if getattr(info, "source", "gen3") == "nxs":
        if why:
            raise HTTPException(
                422, f"{feature} is not available for gen1/2 .nxs scans - "
                     f"{why}")
        raise HTTPException(
            422, f"{feature} is not available for gen1/2 .nxs scans yet "
                 "(GEN12_PLAN.md: it lands in a later phase)")


#: Per-scan cache of the applied (phase F) calibration map, keyed by
#: (db_path, scan_id) so a test that swaps STATE["db"] cannot read a stale
#: entry. Populated on first use and invalidated by /calibration/auto when a
#: determination is (re-)written.
_APPLIED_CACHE: dict[tuple, dict] = {}
_APPLIED_CACHE_LOCK = threading.Lock()


def _applied_calibration(scan_id: int) -> dict:
    """The scan's applied calibration map {det: {gain, offset}} ({} if none)."""
    key = (STATE["db"], int(scan_id))
    with _APPLIED_CACHE_LOCK:
        if key in _APPLIED_CACHE:
            return _APPLIED_CACHE[key]
    try:
        m = energy_calib.applied_map(STATE["db"], scan_id)
    except (sqlite3.Error, OSError):
        m = {}
    with _APPLIED_CACHE_LOCK:
        _APPLIED_CACHE[key] = m
    return m


def _set_applied_cache(scan_id: int, applied: dict) -> None:
    with _APPLIED_CACHE_LOCK:
        _APPLIED_CACHE[(STATE["db"], int(scan_id))] = dict(applied or {})


def _attach_calibration(info: viewer.ScanInfo, scan_id: int) -> None:
    """Tag ``info`` with its scan id and register the scan's automatic
    (phase F) calibration so every energy conversion built from it - spectra,
    peak assignment, ROI channels, map fits - uses the applied gain/offset.
    A scan with no determination simply keeps its stored profiles."""
    info.scan_id = int(scan_id)
    viewer.set_applied_calibration(scan_id, _applied_calibration(scan_id))


def _parse_roi(s: str | None) -> tuple[float, float, float, float] | None:
    if not s:
        return None
    try:
        v = [float(x) for x in s.split(",")]
        assert len(v) == 4
        return tuple(v)  # type: ignore[return-value]
    except (ValueError, AssertionError):
        raise HTTPException(400, "mroi must be xmin,xmax,ymin,ymax")


def _parse_extent(s: str | None) -> tuple[float, float, float, float] | None:
    """Layout (x0, x1, y0, y1) of the map a cluster overlay lands on: an
    interrupted recording covers only part of the coordinate stream while
    the raster on screen (e.g. the RGB composite) spans the full extent -
    binning the label grid onto the displayed layout keeps the overlay
    cell-aligned, unrecorded cells stay unlabeled."""
    if not s:
        return None
    r = _parse_roi(s)
    if r[1] <= r[0] or r[3] <= r[2]:
        raise HTTPException(400, "ext must be an increasing x0,x1,y0,y1")
    return r


def _parse_poly(s: str | None):
    """Lasso region: "x0,y0;x1,y1;..." -> tuple of (x, y) pairs (>=3)."""
    if not s:
        return None
    pts = []
    for chunk in s.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            a, b = chunk.split(",")
            pts.append((float(a), float(b)))
        except ValueError:
            raise HTTPException(400, f"mpoly point must be x,y: {chunk!r}")
    if len(pts) < 3:
        raise HTTPException(400, "mpoly needs at least 3 points")
    return tuple(pts)


def _parse_eroi(s: str | None) -> tuple[float, float] | None:
    if not s:
        return None
    try:
        v = [float(x) for x in s.split(",")]
        assert len(v) == 2
        return (v[0], v[1])  # type: ignore[return-value]
    except (ValueError, AssertionError):
        raise HTTPException(400, "eroi must be lo,hi")


def _parse_cl(s: str | None) -> list[int]:
    """Cluster ids to isolate: "2" or "0,3" -> [2] / [0, 3]."""
    if not s:
        return []
    try:
        return [int(x) for x in s.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(400, "cl must be a list of cluster ids")


def _cluster_mask(info, cl: list[int], ctok: str, map_roi, map_poly):
    """Per-pixel mask for the isolated cluster ids, or None when no cluster
    selection is active."""
    if not cl or not ctok:
        return None
    try:
        return viewer.cluster_point_mask(info, ctok, cl, map_roi, map_poly)
    except viewer.UnsupportedScan as exc:
        raise HTTPException(409, str(exc)) from exc


def _binary_grid(grid, extent: list[float], extra: dict | None = None) -> Response:
    import numpy as np
    grid = np.ascontiguousarray(grid, dtype=np.float32)
    h, w = grid.shape
    finite = grid[np.isfinite(grid)]
    headers = {
        "X-Grid-Width": str(w),
        "X-Grid-Height": str(h),
        "X-Grid-Extent": json.dumps(extent),
        "X-Grid-Pixel": str(float((extent[1] - extent[0]) / w)),
        "X-Grid-Min": str(float(finite.min()) if finite.size else 0.0),
        "X-Grid-Max": str(float(finite.max()) if finite.size else 0.0),
        "Access-Control-Expose-Headers": "*",
        "Cache-Control": "no-store",
    }
    if extra:
        headers.update({f"X-{k}": str(v) for k, v in extra.items()})
    return Response(content=grid.tobytes(), media_type="application/octet-stream",
                    headers=headers)


@app.get("/api/lines")
def api_lines():
    """Emission-line energies (eV) for the viewer's element presets -
    exactly the line-fit model's elements, in fit order."""
    from sgmcore import xrf
    return {name: xrf.LINES[name] for name in viewer.FIT_LINES
            if name in xrf.LINES}


@app.get("/api/fit_lines")
def api_fit_lines(ev: float | None = None):
    """All available emission lines for the fit model, plus the default
    selection. Used by the Fit Configuration picker.

    With ``ev`` (the scan's excitation energy), also per-element excitation
    info - the lowest absorption edge, whether the *fundamental* reaches it
    (within the documented grey-out allowance), and the lowest harmonic order
    that does. The fit-window periodic table greys out elements the
    fundamental cannot excite and explains each with these numbers; it never
    blocks a click, since harmonics and Phase C evidence can still matter."""
    from sgmcore import xrf
    # group by element symbol (prefix before '_')
    lines = {}
    for name, line_ev in xrf.LINES.items():
        el = name.split("_")[0]
        lines[name] = {"energy": line_ev, "element": el, "label": name}
    out = {"lines": lines, "default": list(viewer.DEFAULT_FIT_CONFIG),
           "order": list(xrf.LINES.keys()),
           "features": ["ELASTIC", "BACKGROUND", "NOISE", "PILEUP"]}
    if ev is not None:
        from sgmcore import fitconfig as xrf_fitconfig
        tol = xrf_fitconfig.greyout_tolerance(ev)
        elements = {}
        for el in {meta["element"] for meta in lines.values()}:
            elements[el] = {
                "edge": xrf_fitconfig.ELEMENT_EDGE[el],
                "fundamental": xrf_fitconfig.is_excitable(
                    el, ev, orders=(1,), tol_ev=tol),
                "order": xrf_fitconfig.exciting_order(el, ev, tol_ev=tol),
            }
        out["excitation"] = {"ev": ev, "tolerance_ev": tol,
                             "elements": elements}
    return out


@app.get("/api/dataset/{scan_id}/element_guess")
def api_element_guess(scan_id: int, z: float = viewer.GUESS_Z,
                      min_dets: int = viewer.GUESS_MIN_DETS):
    """Initial guess of the emission lines present in a dataset: every SDD's
    pixel-summed spectrum is fitted (per excitation energy) with the full line
    library, and a line is kept only when enough detectors agree on it -
    element lines appear at the same energy in all four detectors, while
    elastic / pile-up / background artifacts are detector-specific. Drives the
    fit configuration's initial selection when a dataset opens."""
    info = _info_or_400(scan_id)
    _nxs_unsupported(info, "element-line guessing")
    return viewer.guess_elements(info, z_min=z, min_dets=min_dets)


@app.get("/api/dataset/{scan_id}/peaks")
def api_peak_report(scan_id: int, det: str | None = None,
                    ev: float | None = None,
                    min_sigma: float = viewer.PEAK_MIN_SIGMA):
    """Per-peak element assignment for one detector's spectrum: every
    significant peak is assigned to an element line, to elastic/Compton
    scatter, or listed as unassigned (never silently dropped). Drives the
    XRF view's peak annotation and the calibration / fit-window diagnostics.
    """
    info = _info_or_400(scan_id)
    # gen1/2 (GEN12_PLAN G1): peak_report runs on the single-spot spectrum
    # at the nearest measured energy, on the file's nominal emission scale
    return viewer.peak_report(info, det=det, ev=ev, min_sigma=min_sigma)


@app.get("/api/dataset/{scan_id}/calibration")
def api_calibration_report(scan_id: int, ev: float | None = None,
                           min_sigma: float = viewer.PEAK_MIN_SIGMA):
    """Cross-detector energy-calibration diagnostics: compares the element
    lines the four SDDs assign, fits a weighted gain/offset per detector, and
    flags suspect detectors. Proposes only - acceptance is explicit and stored
    as a per-scan override, never written to scan data."""
    info = _info_or_400(scan_id)
    _nxs_unsupported(info, "calibration diagnostics")
    return viewer.calibration_report(info, ev=ev, min_sigma=min_sigma)


#: serialises determinations (a few seconds each, only on first access or
#: recheck): two concurrent first loads of a scan must not compute twice.
_CALIB_LOCK = threading.Lock()


def _epoch_context(scan_id: int):
    """(project, ts, epochs) computed fresh from the project's persisted
    evidence - phase G3.

    Reads every current-algorithm evidence row of the scan's project,
    joins the catalogue timestamp (epochs order by it), pools per detector
    with :mod:`sgmcore.calibepoch`. Pure pooling over stored rows: no
    spectra are read, so this is milliseconds. The project scope is
    already enforced for ``scan_id`` by the caller; a project's evidence
    never reaches another project. Any failure degrades to ``({}, the
    endpoint then serves the phase F determination alone)."""
    try:
        from sgmcore import calibepoch
    except ImportError:
        return None, None, {}
    try:
        con = sqlite3.connect(STATE["db"], timeout=30.0)
        try:
            row = con.execute("SELECT project, ts FROM scans WHERE id = ?",
                              (int(scan_id),)).fetchone()
        finally:
            con.close()
    except (sqlite3.Error, OSError):
        return None, None, {}
    if not row or not row[0]:
        return None, None, {}
    project, ts = row[0], row[1]
    try:
        rows = energy_calib.project_evidence(STATE["db"], project,
                                             energy_calib.ALGO_VERSION)
    except (sqlite3.Error, OSError, ValueError):
        return project, ts, {}
    by_det: dict = {}
    for r in rows:
        by_det.setdefault(r["det"], []).append(r)
    try:
        epochs = {det: calibepoch.build_epochs(pts)
                  for det, pts in by_det.items()}
    except (TypeError, ValueError):
        return project, ts, {}
    return project, ts, epochs


@app.get("/api/dataset/{scan_id}/calibration/auto")
def api_calibration_auto(scan_id: int, refresh: bool = False,
                         ev: float | None = None):
    """The scan's *automatic* detector energy calibration (SDD gain/offset;
    phase F + G3 resolution).

    Determines the applied gain/offset for every detector from the
    cross-detector element lines and returns the decisions plus the report
    they were made from. The determination runs automatically the first time
    it is requested and is cached; ``?refresh=1`` re-runs it against the
    stored profiles. ``ev`` overrides the excitation energy the check runs
    at (default: the scan's excitation, the middle completed energy of a
    stack, or the name-parsed energy). The decision is the phase F
    auto_decide rule; the phase G evidence is computed alongside it,
    persisted per (scan, detector) with its algorithm version and returned
    for display (sigmas, source), but does not gate application yet
    (CALIBRATION_PLAN.md G2a).

    Phase G3 adds the project *epochs*: the project's persisted evidence is
    pooled per detector (:mod:`sgmcore.calibepoch`), and every decision
    carries the resolution - ``resolved_source`` (own | epoch | stored),
    ``deviates`` (the scan's own estimate disagrees with its epoch) and
    ``epoch_seq`` - plus the project's epochs in ``epochs``. The resolution
    is advisory: what is *applied* stays the phase F decision until the G5
    shadow sweep arms the evidence gate. The applied values feed every
    energy conversion of this scan; nothing is written to the scan data or
    the stored detector profile.
    """
    # scope + support validation (404/422); the determination itself goes
    # through _determine_scan (shared with the project calibration job)
    _nxs_unsupported(_info_or_400(scan_id), "automatic calibration")
    determined_now = False
    project, p_ts, epochs = None, None, {}

    def _stale() -> bool:
        """No determination yet, or its determination predates the current
        algorithm version (a bump invalidates and recomputes). The report's
        algo stamp is the marker - it also covers featureless scans whose
        determination produced no evidence rows (phase G4)."""
        return (refresh
                or not energy_calib.has_report(STATE["db"], scan_id)
                or energy_calib.report_algo(STATE["db"], scan_id)
                != energy_calib.ALGO_VERSION)

    try:
        if _stale():
            with _CALIB_LOCK:
                # re-check inside the lock: another request may have
                # determined it while we waited (unless refresh was asked)
                if _stale():
                    determined_now = True
                    _determine_scan(scan_id, ev=ev)
        applied = _applied_calibration(scan_id)
        decisions = energy_calib.get_decisions(STATE["db"], scan_id)
        evidence = energy_calib.get_evidence(STATE["db"], scan_id)
        rep = energy_calib.get_report(STATE["db"], scan_id) or {}
        # phase G3: pool the project's evidence into epochs (fresh every
        # request - pure pooling over stored rows) and, when this request
        # just determined the scan, persist the epochs and the scan's
        # resolution
        project, p_ts, epochs = _epoch_context(scan_id)
        if determined_now and project and decisions:
            resolutions = _resolve_scan(evidence, epochs, p_ts)
            try:
                energy_calib.replace_project_epochs(
                    STATE["db"], project, epochs, energy_calib.ALGO_VERSION)
                if resolutions:
                    energy_calib.update_resolution(
                        STATE["db"], scan_id,
                        {d: {"resolved_source": r["source"],
                             "deviates": r["deviates"],
                             "epoch_seq": r["epoch_seq"]}
                         for d, r in resolutions.items()})
            except (sqlite3.Error, OSError, ValueError):
                pass
    except sqlite3.Error as exc:
        raise HTTPException(500, f"calibration store: {exc}") from exc
    except OSError as exc:
        raise HTTPException(500, f"calibration store: {exc}") from exc
    out = {"decisions": decisions, "applied": applied,
           "evidence": evidence,
           "report": rep.get("report"), "ev": rep.get("ev"),
           "created_at": rep.get("created_at"),
           # the scan's project (DB name): the calibration tab fetches the
           # project timeline / badge from it (phase G4)
           "project": project,
           # whether this request just ran the determination: a cached one is
           # already in force for every energy conversion (the web layer
           # registers it), so the client only needs to re-fetch spectra when
           # it is true
           "determined_now": determined_now}
    if epochs:
        out["epochs"] = epochs
        # annotate the fresh resolution onto the decisions (the persisted
        # columns may lag when the determination is cached but the epochs
        # moved on - e.g. a newer scan of the project was determined)
        resolutions = _resolve_scan(evidence, epochs, p_ts)
        for det, d in decisions.items():
            r = resolutions.get(det)
            if r:
                d["resolved_source"] = r["source"]
                d["deviates"] = r["deviates"]
                d["epoch_seq"] = r["epoch_seq"]
                d["resolution_state"] = r["state"]
    return out


def _resolve_scan(evidence: dict, epochs: dict, ts):
    """``sgmcore.calibepoch.resolve_scan`` with a lazy import ({} when the
    core module is unavailable: the endpoint then serves the phase F
    determination alone)."""
    try:
        from sgmcore import calibepoch
    except ImportError:
        return {}
    try:
        return calibepoch.resolve_scan(evidence, epochs, ts)
    except (TypeError, ValueError):
        return {}


def _determine_scan(scan_id: int, ev=None) -> dict:
    """Determine one scan against its *stored* profiles and persist the
    determination (decisions + phase G evidence + report) and the applied
    cache - the first-access flow of ``/calibration/auto``, shared with the
    project calibration job (G4) so both paths can never drift.

    Raises whatever the determination raises (``UnsupportedScan``,
    ``OSError``, ``sqlite3.Error``, ``ValueError``, or ``HTTPException``
    from the path/scope resolution); callers decide how to serve it.
    """
    row, path = _scan_path(scan_id)
    info = viewer.get_info_cached(path)
    if not info.scan_name and row.get("name"):
        # the catalogue name is the best fallback for name-parsed metadata
        info.scan_name = row["name"]
    info.scan_id = int(scan_id)
    # determine against the *stored* profiles so residuals describe
    # stored -> applied, not applied -> applied
    viewer.clear_applied_calibration(scan_id)
    res = viewer.determine_calibration(info, ev=ev)
    # detector energy calibration applies to the SDDs only: a scan's other
    # detectors (XEOL, photodiode, ...) carry no detector energy calibration,
    # and the store
    # validates labels, so they must not reach it. A scan without SDDs is
    # not calibratable (the job counts it as such, not as a failure).
    decisions = {d: v for d, v in (res.get("decisions") or {}).items()
                 if str(d).startswith("sdd")}
    evidence = {d: v for d, v in (res.get("evidence") or {}).items()
                if str(d).startswith("sdd")}
    if not decisions:
        raise viewer.UnsupportedScan("no sdd detectors to analyse")
    energy_calib.replace_decisions(
        STATE["db"], scan_id, decisions,
        ev=res.get("ev"), report=res.get("report"),
        evidence=evidence,
        algo=energy_calib.ALGO_VERSION)
    applied = energy_calib.applied_map(STATE["db"], scan_id)
    viewer.set_applied_calibration(scan_id, applied)
    _set_applied_cache(scan_id, applied)
    return decisions


# --------------------------------------------------------------------------- #
# project calibration (phase G4): the evidence job, its status and the
# project timeline payload. The job determines every SDD-capable scan of a
# project that lacks fresh evidence, then pools the project's evidence into
# epochs and refreshes every scan's persisted resolution - the plan's "a
# detector's calibration is stable over days to weeks, so calibrate the
# project, not the scan" (CALIBRATION_PLAN.md sections 2/6/7). Staff and
# user mode alike; only the app DB is written, never scan data.
# --------------------------------------------------------------------------- #

#: One job per project at a time (the plan limits concurrency per project;
#: different projects may run together): project -> {"state": dict,
#: "cancel": threading.Event}. In-memory like the rescan state: a restart
#: loses the progress report, never the persisted results.
_PROJ_CAL: dict[str, dict] = {}
_PROJ_CAL_LOCK = threading.Lock()

#: scan kinds the viewer can determine (Gen 3 directory scans); nxs/dir/
#: other are not served by the viewer and carry no calibration evidence.
#: (phase H0: survey retired - a survey is a map)
_CAL_SCAN_KINDS = ("stack", "map")


def _proj_cal_state(name: str) -> dict:
    """A copy of the project's job state (an idle default when none ran)."""
    with _PROJ_CAL_LOCK:
        j = _PROJ_CAL.get(name)
        if j is None:
            return {"running": False, "started": None, "finished": None,
                    "total": 0, "done": 0, "determined": 0, "skipped": 0,
                    "unsupported": 0, "current": None, "errors": [],
                    "cancelled": False, "error": None}
        st = dict(j["state"])
        st["errors"] = list(st.get("errors") or [])
    return st


def _proj_cal_worker(project: str, refresh: bool, st: dict,
                     cancel: threading.Event) -> None:
    """The job body (runs in its own thread): determine every scan of the
    project without fresh evidence, then finalise (pool epochs, refresh
    resolutions). Progress rides *st*; *cancel* is checked between scans -
    a cancelled job still finalises, so the stored state stays consistent
    with whatever was determined."""
    try:
        con = db()
        try:
            scans = _rows(
                con,
                """SELECT id, name, ts FROM scans
                    WHERE project = ? AND kind IN (?, ?)
                    ORDER BY ts, id""",
                (project, *_CAL_SCAN_KINDS))
        finally:
            con.close()
        st["total"] = len(scans)
        for s in scans:
            if cancel.is_set():
                st["cancelled"] = True
                break
            sid = int(s["id"])
            st["current"] = sid
            st["done"] += 1            # every scan we looked at
            try:
                fresh = ((not refresh)
                         and energy_calib.has_report(STATE["db"], sid)
                         and energy_calib.report_algo(STATE["db"], sid)
                         == energy_calib.ALGO_VERSION)
                if fresh:
                    st["skipped"] += 1      # idempotent: re-runs are cheap
                    continue
                _determine_scan(sid)
                st["determined"] += 1
            except viewer.UnsupportedScan:
                # not calibratable at all (no SDD detectors, no excitation
                # energy): structural, not a failure - counted separately
                st["unsupported"] += 1
            except (HTTPException, ValueError, OSError, sqlite3.Error) as exc:
                # one unreadable/unsupported scan never sinks the project
                st["errors"].append(
                    {"scan_id": sid, "name": s["name"],
                     "error": str(getattr(exc, "detail", None) or exc)})
        _proj_cal_finalize(project)
    except Exception as exc:  # pragma: no cover - never leave "running"
        logging.getLogger("sgmviewer.web").exception(
            "project calibration job failed for %s", project)
        st["error"] = str(exc)
    finally:
        st["running"] = False
        st["current"] = None
        st["finished"] = (datetime.now(timezone.utc)
                          .isoformat(timespec="seconds"))


def _proj_cal_finalize(project: str) -> None:
    """Pool the project's persisted evidence into epochs, persist them, and
    refresh the resolution columns (G3) of every scan the project has
    determined - the job's last step, so stored state matches the final
    evidence. Best-effort: a failure here degrades to the per-scan state
    (the /calibration/auto endpoint re-pools fresh on every request)."""
    try:
        from sgmcore import calibepoch
    except ImportError:
        return
    try:
        rows = energy_calib.project_evidence(STATE["db"], project,
                                             energy_calib.ALGO_VERSION)
    except (sqlite3.Error, OSError, ValueError):
        return
    by_det: dict = {}
    for r in rows:
        by_det.setdefault(r["det"], []).append(r)
    try:
        epochs = {det: calibepoch.build_epochs(pts)
                  for det, pts in by_det.items()}
        energy_calib.replace_project_epochs(STATE["db"], project, epochs,
                                            energy_calib.ALGO_VERSION)
    except (TypeError, ValueError, sqlite3.Error, OSError):
        return
    con = db()
    try:
        scans = _rows(
            con,
            """SELECT DISTINCT s.id, s.ts FROM scans s
                JOIN energy_calibration c ON c.scan_id = s.id
               WHERE s.project = ?""", (project,))
    except sqlite3.Error:
        scans = []
    finally:
        con.close()
    ev_by_scan: dict = {}
    for r in rows:
        ev_by_scan.setdefault(int(r["scan_id"]), {})[r["det"]] = r
    for s in scans:
        sid = int(s["id"])
        res = _resolve_scan(ev_by_scan.get(sid) or {}, epochs, s["ts"])
        if not res:
            continue
        try:
            energy_calib.update_resolution(
                STATE["db"], sid,
                {d: {"resolved_source": r["source"],
                     "deviates": r["deviates"],
                     "epoch_seq": r["epoch_seq"]}
                 for d, r in res.items()})
        except (sqlite3.Error, OSError, ValueError):
            pass


@app.get("/api/project/{name}/calibration")
def api_project_calibration(name: str):
    """The project's calibration state (phase G4): the pooled epochs per
    detector, one evidence point per (scan, detector) with its resolution
    (source/state/deviates), and the resolution-state counts for the project
    badge. Everything pools fresh from the persisted evidence (no spectra,
    milliseconds); the job (``POST .../run``) is what makes the evidence
    exist. 404 for unknown or out-of-scope projects."""
    _check_project(name)
    con = db()
    try:
        prj = con.execute("SELECT 1 FROM projects WHERE name = ?",
                          (name,)).fetchone()
        if prj is None:
            raise HTTPException(404, "project not found")
        scans = _rows(
            con,
            """SELECT id, name, ts FROM scans
                WHERE project = ? AND kind IN (?, ?)
                ORDER BY ts, id""",
            (name, *_CAL_SCAN_KINDS))
    finally:
        con.close()
    scan_by_id = {int(s["id"]): s for s in scans}
    try:
        rows = energy_calib.project_evidence(STATE["db"], name,
                                             energy_calib.ALGO_VERSION)
    except (sqlite3.Error, OSError, ValueError):
        rows = []
    # pool fresh (same pure pooling as /calibration/auto) and resolve every
    # scan's evidence against the epochs - all in memory
    try:
        from sgmcore import calibepoch
    except ImportError:
        calibepoch = None
    epochs: dict = {}
    if calibepoch is not None:
        by_det: dict = {}
        for r in rows:
            by_det.setdefault(r["det"], []).append(r)
        try:
            epochs = {det: calibepoch.build_epochs(pts)
                      for det, pts in by_det.items()}
        except (TypeError, ValueError):
            epochs = {}
    points: list = []
    states = {"ok": 0, "inferred": 0, "unverified": 0, "suspect": 0}
    ev_by_scan: dict = {}
    for r in rows:
        ev_by_scan.setdefault(int(r["scan_id"]), {})[r["det"]] = r
    for sid, own in sorted(ev_by_scan.items()):
        s = scan_by_id.get(sid) or {}
        res = (_resolve_scan(own, epochs, s.get("ts"))
               if calibepoch is not None else {})
        for det, r in sorted(own.items()):
            rr = res.get(det) or {}
            points.append({
                "scan_id": sid, "name": r.get("name"), "ts": r.get("ts"),
                "det": det, "gain": r["gain"], "offset": r["offset"],
                "sigma500": r["sigma500"], "sigma1000": r["sigma1000"],
                "quality": r["quality"], "trusted": r["trusted"],
                "source": rr.get("source"), "state": rr.get("state"),
                "deviates": rr.get("deviates"),
                "epoch_seq": rr.get("epoch_seq")})
            if rr.get("state") in states:
                states[rr["state"]] += 1
    return {"project": name, "epochs": epochs, "points": points,
            "states": states, "n_scans": len(scans),
            "n_determined": len(ev_by_scan), "job": _proj_cal_state(name)}


@app.get("/api/project/{name}/calibration/status")
def api_project_calibration_status(name: str):
    """The project's calibration-job progress (idle state when none ran;
    a restart forgets a running job - the persisted results stay)."""
    _check_project(name)
    return _proj_cal_state(name)


@app.post("/api/project/{name}/calibration/run")
def api_project_calibration_run(name: str, refresh: bool = False):
    """Queue the project's calibration job (G4): determine every SDD scan
    without fresh evidence, then pool the evidence into epochs. One job per
    project at a time (409 while one runs); scans already determined with
    the current algorithm version are skipped, so re-running is cheap and
    ``?refresh=1`` forces a full re-determination."""
    _check_project(name)
    with _PROJ_CAL_LOCK:
        cur = _PROJ_CAL.get(name)
        if cur is not None and cur["state"]["running"]:
            return JSONResponse({"detail": "calibration job already running"},
                                status_code=409)
        st = {"running": True,
              "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "finished": None, "total": 0, "done": 0, "determined": 0,
              "skipped": 0, "unsupported": 0, "current": None, "errors": [],
              "cancelled": False, "error": None, "refresh": bool(refresh)}
        cancel = threading.Event()
        _PROJ_CAL[name] = {"state": st, "cancel": cancel}
        threading.Thread(target=_proj_cal_worker,
                         args=(name, bool(refresh), st, cancel),
                         daemon=True).start()
    return {"started": True, "project": name, "refresh": bool(refresh),
            "state": dict(st)}


@app.delete("/api/project/{name}/calibration/run")
def api_project_calibration_cancel(name: str):
    """Ask the project's running calibration job to stop after the scan it
    is on. The job still finalises (epochs + resolutions stay consistent
    with what was determined). 404 when no job runs."""
    _check_project(name)
    with _PROJ_CAL_LOCK:
        cur = _PROJ_CAL.get(name)
        if cur is None or not cur["state"]["running"]:
            return JSONResponse({"detail": "no calibration job running"},
                                status_code=404)
        cur["cancel"].set()
    return {"cancelling": True, "project": name}


# --------------------------------------------------------------------------- #
# scan health (phase H1): per-scan structural completeness, one background
# job per project, results in the app DB only. Mirrors the calibration job
# above: newest scans first, fresh verdicts skipped, cancel between scans.
# --------------------------------------------------------------------------- #

_PROJ_HEALTH: dict[str, dict] = {}
_PROJ_HEALTH_LOCK = threading.Lock()

#: kinds with a directory layout the viewer serves (and health can judge);
#: gen1/2 nxs files carry no structure to examine (phase H0 vocabulary).
_HEALTH_SCAN_KINDS = ("stack", "map")


def _scan_dir(base: str | None, signals: str | None, name: str) -> str | None:
    """Locate a scan's directory: <project>/raw/<day>/<name> (the day the
    catalogue recorded), falling back to <project>/raw/<name>."""
    root = os.path.join(base or "", "raw")
    try:
        day = json.loads(signals or "{}").get("day", "")
    except (ValueError, TypeError):
        day = ""
    candidates = [os.path.join(root, day, name)] if day else []
    candidates.append(os.path.join(root, name))
    return next((p for p in candidates if os.path.isdir(p)), None)


def _proj_health_state(name: str) -> dict:
    """A copy of the project's health-job state (idle default when none)."""
    with _PROJ_HEALTH_LOCK:
        j = _PROJ_HEALTH.get(name)
        if j is None:
            return {"running": False, "started": None, "finished": None,
                    "total": 0, "done": 0, "examined": 0, "skipped": 0,
                    "current": None, "errors": [], "cancelled": False,
                    "error": None}
        st = dict(j["state"])
        st["errors"] = list(st.get("errors") or [])
    return st


def _proj_health_worker(project: str, refresh: bool, st: dict,
                        cancel: threading.Event) -> None:
    """The job body (runs in its own thread): examine every viewable scan
    of the project, newest first. Progress rides *st*; *cancel* is checked
    between scans - a cancelled job keeps the verdicts it already wrote."""
    try:
        con = db()
        try:
            prow = con.execute("SELECT path FROM projects WHERE name = ?",
                               (project,)).fetchone()
            scans = _rows(
                con,
                """SELECT id, name, ts, kind, n_ev, bytes, n_files, signals
                   FROM scans WHERE project = ? AND kind IN (?, ?)
                   ORDER BY ts DESC, id""",
                (project, *_HEALTH_SCAN_KINDS))
        finally:
            con.close()
        base = (prow["path"] if prow else None) or os.path.join(
            STATE["data_root"], "projects", project)
        st["total"] = len(scans)
        for s in scans:
            if cancel.is_set():
                st["cancelled"] = True
                break
            sid = int(s["id"])
            st["current"] = sid
            st["done"] += 1            # every scan we looked at
            try:
                path = _scan_dir(base, s.get("signals"), s["name"])
                sig = health.src_sig(s, path)
                if not refresh and health.is_fresh(STATE["db"], sid, sig):
                    st["skipped"] += 1     # idempotent: re-runs are cheap
                    continue
                health.examine(STATE["db"], s, path)
                st["examined"] += 1
            except Exception as exc:      # noqa: BLE001 - one bad scan never
                # sinks the project: record it as an unreadable verdict
                st["errors"].append(
                    {"scan_id": sid, "name": s["name"], "error": str(exc)})
                try:
                    health.store_unreadable(STATE["db"], sid, str(exc),
                                            health.src_sig(s, None))
                except Exception:         # noqa: BLE001
                    pass
    except Exception as exc:  # pragma: no cover - never leave "running"
        logging.getLogger("sgmviewer.web").exception(
            "project health job failed for %s", project)
        st["error"] = str(exc)
    finally:
        st["running"] = False
        st["current"] = None
        st["finished"] = (datetime.now(timezone.utc)
                          .isoformat(timespec="seconds"))


@app.get("/api/project/{name}/health")
def api_project_health(name: str):
    """Per-scan health for a project (phase H1): findings, status, usable
    energies and the job state. Unexamined scans carry status
    "unexamined". 404 for unknown or out-of-scope projects."""
    _check_project(name)
    con = db()
    try:
        prj = con.execute("SELECT 1 FROM projects WHERE name = ?",
                          (name,)).fetchone()
    finally:
        con.close()
    if prj is None:
        raise HTTPException(404, "project not found")
    try:
        data = health.project_health(STATE["db"], name)
    except (sqlite3.Error, OSError):
        data = {"project": name, "scans": [], "counts": {},
                "n_scans": 0, "n_examined": 0}
    data["job"] = _proj_health_state(name)
    return data


@app.post("/api/project/{name}/health/run")
def api_project_health_run(name: str, refresh: bool = False):
    """Queue the project's health job: examine every viewable scan (newest
    first) at Tier 0 - structure, truncation, measurement-command
    completeness. One job per project at a time (409 while one runs);
    scans whose stored verdict matches the current catalogue signature are
    skipped, ``?refresh=1`` forces a full re-examination."""
    _check_project(name)
    with _PROJ_HEALTH_LOCK:
        cur = _PROJ_HEALTH.get(name)
        if cur is not None and cur["state"]["running"]:
            return JSONResponse({"detail": "health job already running"},
                                status_code=409)
        st = {"running": True,
              "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "finished": None, "total": 0, "done": 0, "examined": 0,
              "skipped": 0, "current": None, "errors": [],
              "cancelled": False, "error": None, "refresh": bool(refresh)}
        cancel = threading.Event()
        _PROJ_HEALTH[name] = {"state": st, "cancel": cancel}
        threading.Thread(target=_proj_health_worker,
                         args=(name, bool(refresh), st, cancel),
                         daemon=True).start()
    return {"started": True, "project": name, "refresh": bool(refresh),
            "state": dict(st)}


@app.delete("/api/project/{name}/health/run")
def api_project_health_cancel(name: str):
    """Ask the project's running health job to stop after the scan it is
    on. The verdicts it already wrote stay. 404 when no job runs."""
    _check_project(name)
    with _PROJ_HEALTH_LOCK:
        cur = _PROJ_HEALTH.get(name)
        if cur is None or not cur["state"]["running"]:
            return JSONResponse({"detail": "no health job running"},
                                status_code=404)
        cur["cancel"].set()
    return {"cancelling": True, "project": name}


# --------------------------------------------------------------------------- #
# gen1/2 scan groups (GEN12_PLAN.md phase G0b)
# --------------------------------------------------------------------------- #

_PROJ_GROUPS: dict[str, dict] = {}
_PROJ_GROUPS_LOCK = threading.Lock()


def _proj_groups_state(name: str) -> dict:
    """A copy of the project's grouping-job state (idle default when none)."""
    with _PROJ_GROUPS_LOCK:
        j = _PROJ_GROUPS.get(name)
        if j is None:
            return {"running": False, "started": None, "finished": None,
                    "total": 0, "done": 0, "current": None,
                    "cancelled": False, "error": None}
        return dict(j["state"])


def _proj_groups_worker(project: str, st: dict,
                        cancel: threading.Event) -> None:
    """The job body (own thread): one h5py open per .nxs file of the
    project, runs built, groups stored in one transaction at the end
    (a cancelled pass stores nothing - partial membership would lie)."""
    try:
        con = db()
        try:
            prow = con.execute("SELECT path FROM projects WHERE name = ?",
                               (project,)).fetchone()
        finally:
            con.close()
        base = (prow["path"] if prow else None) or os.path.join(
            STATE["data_root"], "projects", project)
        con = db()   # count for the progress total
        try:
            st["total"] = con.execute(
                """SELECT COUNT(*) FROM scans WHERE project=? AND kind='nxs'""",
                (project,)).fetchone()[0]
        finally:
            con.close()

        def _progress(step: dict) -> None:
            st["done"] = step.get("done", st["done"])
            st["current"] = step.get("current")

        summary = grouping.compute_groups(STATE["db"], project, base,
                                          progress=_progress, cancel=cancel)
        if summary.get("cancelled"):
            st["cancelled"] = True
        else:
            st["n_groups"] = summary.get("n_groups", 0)
            st["n_unreadable"] = summary.get("n_unreadable", 0)
    except Exception as exc:  # noqa: BLE001 - never leave "running"
        logging.getLogger("sgmviewer.web").exception(
            "grouping job failed for %s", project)
        st["error"] = str(exc)
    finally:
        st["running"] = False
        st["current"] = None
        st["finished"] = (datetime.now(timezone.utc)
                          .isoformat(timespec="seconds"))
        _invalidate_catalogue_cache()


@app.get("/api/project/{name}/groups")
def api_project_groups(name: str):
    """The project's gen1/2 scan groups (consecutive same-command runs -
    the archive's measurement sessions, GEN12_PLAN G0b), newest first,
    without member lists (see /api/group/{id}), plus the job state.
    Gen 3 projects have no groups (empty list)."""
    _check_project(name)
    con = db()
    try:
        prow = con.execute("SELECT generation FROM projects WHERE name = ?",
                           (name,)).fetchone()
        n_nxs = con.execute(
            """SELECT COUNT(*) FROM scans WHERE project=? AND kind='nxs'""",
            (name,)).fetchone()[0]
    finally:
        con.close()
    if prow is None:
        raise HTTPException(404, "project not found")
    groups = []
    if n_nxs:
        try:
            groups = grouping.project_groups(STATE["db"], name)
        except (sqlite3.Error, OSError):
            groups = []
    for g in groups:
        # the project page shows groups and scans under one column set:
        # the group's size column reads the members' total like a scan's
        # own size (grouping.project_groups aggregates it)
        g["bytes_h"] = (_fmt_bytes(g["bytes"])
                        if g.get("bytes") is not None else None)
    return {"project": name, "generation": prow["generation"],
            "n_files": n_nxs, "groups": groups,
            "job": _proj_groups_state(name)}


@app.post("/api/project/{name}/groups/run")
def api_project_groups_run(name: str):
    """Queue the project's grouping job: read every .nxs file's command +
    sample, build the runs, store the groups (and backfill each scan's
    catalogue type on the way). One job per project at a time (409 while
    one runs)."""
    _check_project(name)
    with _PROJ_GROUPS_LOCK:
        cur = _PROJ_GROUPS.get(name)
        if cur is not None and cur["state"]["running"]:
            return JSONResponse({"detail": "grouping job already running"},
                                status_code=409)
        st = {"running": True,
              "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "finished": None, "total": 0, "done": 0, "current": None,
              "n_groups": None, "n_unreadable": None,
              "cancelled": False, "error": None}
        cancel = threading.Event()
        _PROJ_GROUPS[name] = {"state": st, "cancel": cancel}
        threading.Thread(target=_proj_groups_worker,
                         args=(name, st, cancel), daemon=True).start()
    return {"started": True, "project": name, "state": dict(st)}


@app.delete("/api/project/{name}/groups/run")
def api_project_groups_cancel(name: str):
    """Ask the project's running grouping job to stop. Nothing is stored
    for a cancelled pass (partial membership would misreport); re-run to
    compute. 404 when no job runs."""
    _check_project(name)
    with _PROJ_GROUPS_LOCK:
        cur = _PROJ_GROUPS.get(name)
        if cur is None or not cur["state"]["running"]:
            return JSONResponse({"detail": "no grouping job running"},
                                status_code=404)
        cur["cancel"].set()
    return {"cancelling": True, "project": name}


@app.get("/api/group/{group_id}")
def api_group(group_id: int):
    """One group with its member scan rows (catalogue-joined: name, ts,
    size, type). 404 when the group id is unknown."""
    try:
        g = grouping.group_members(STATE["db"], group_id)
    except (sqlite3.Error, OSError):
        g = None
    if g is None:
        raise HTTPException(404, "group not found")
    _check_project(g["project"])   # scope: the group's project, like every
    # dataset route does for its own
    return g


# --------------------------------------------------------------------------- #
# gen1/2 sample synthesis (GEN12_PLAN.md phase G4b)
# --------------------------------------------------------------------------- #

_SAMPLE_JOBS: dict[str, dict] = {}
_SAMPLE_JOBS_LOCK = threading.Lock()


def _sample_cache_dir() -> str:
    return os.path.join(os.path.dirname(STATE["db"]), "sample_cache")


def _sample_key_and_members(project: str, gid: int, exclude=()):
    """(key, member paths) for a group, or None when the group is unknown.
    *exclude* names member ids left out of the synthesis - the group
    box's unchecked files (G7). The key covers the *included* members'
    ids + mtimes, so each selection has its own cache, a rescan that
    changes a file invalidates it automatically, and the full-set cache
    of a pre-G7 group keeps resolving (no selection -> nothing excluded
    -> the same key it always had). G7b: the key is width-less - the
    legacy base of a selection's caches, one file per recorded spacing
    on top (:func:`_sample_active_cache` resolves the serving one)."""
    con = db()
    try:
        g = con.execute("SELECT project, members FROM scan_groups "
                        "WHERE id=?", (gid,)).fetchone()
        prow = con.execute("SELECT path FROM projects WHERE name=?",
                           (project,)).fetchone()
    finally:
        con.close()
    if g is None or g["project"] != project:
        return None
    base = (prow["path"] if prow else None) or ""
    excl = {int(i) for i in exclude or ()}
    members = []
    for m in json.loads(g["members"] or "[]"):
        if m["id"] in excl:
            continue
        path = os.path.join(base, "raw", m["name"])
        try:
            mt = os.path.getmtime(path)
        except OSError:
            mt = 0                      # missing: synthesis excludes it
        members.append({"id": m["id"], "name": m["name"], "path": path,
                        "mtime": int(mt)})
    key = nxssample.cache_key(project, gid, members,
                              [m["mtime"] for m in members])
    return key, members


def _sample_active_cache(project: str, gid: int, excl, km):
    """(key, members, stored) of the cache that SERVES the group's
    current selection (G7b): the last successful build's energy spacing -
    every spacing of a selection is its own cache file, so rebuilding at
    another width keeps the earlier dataset - or, while no width is
    recorded (a pre-G7b build), the legacy width-less key. *km* is
    :func:`_sample_key_and_members`' (key, members) pair."""
    if km is None:
        return None, None, None
    key, members = km
    w = sample_selection.get_active_width(STATE["db"], project, gid)
    if w is not None:
        key = nxssample.cache_key(project, gid, members,
                                  [m["mtime"] for m in members], bin_w=w)
    return key, members, _sample_load(
        nxssample.cache_path_for(_sample_cache_dir(), key))


def _sample_width_choices(project: str, gid: int, km) -> list[dict]:
    """Which energy spacings have a cache for the group's current
    selection (G7b): the widths the selection's successful builds
    recorded, plus the legacy cache's width when one is around (a
    pre-G7b dataset the group box can still switch back to). ``cached``
    is False for a width whose cache file is gone - rebuilding brings it
    back; serving never pretends otherwise."""
    if km is None:
        return []
    _key, members = km
    mtimes = [m["mtime"] for m in members]
    cdir = _sample_cache_dir()
    out: list[dict] = []

    def _has(w) -> bool:
        return any(abs(w - o["bin_w"]) < 1e-12 for o in out)

    for w in sample_selection.get_widths(STATE["db"], project, gid):
        if _has(w):
            continue
        k = nxssample.cache_key(project, gid, members, mtimes, bin_w=w)
        out.append({"bin_w": w,
                    "cached": os.path.exists(
                        nxssample.cache_path_for(cdir, k))})
    # the legacy width-less cache: its meta names the spacing it holds
    # (load_meta reads just that - listing widths must not pull the
    # tens-of-MB arrays into the memoised store)
    lpath = nxssample.cache_path_for(cdir, _key)
    if os.path.exists(lpath):
        w = (nxssample.load_meta(lpath) or {}).get("bin_w")
        if w is not None and not _has(float(w)):
            out.append({"bin_w": float(w), "cached": True})
    return out


#: Memoised synthesis caches: npz path -> (mtime, stored dict). The cube
#: is tens of MB and every served panel of a virtual scan (G5c) wants
#: it; a rebuild (new mtime) evicts the stale entry. Bounded LRU - the
#: groups in flight are few, and the hot group's cache must survive the
#: others (an OrderedDict: a plain dict has no popitem(last=False)).
_SAMPLE_LOADED_MAX = 4
_SAMPLE_LOADED: OrderedDict = OrderedDict()
_SAMPLE_LOADED_LOCK = threading.Lock()


def _sample_load(npz_path: str) -> dict | None:
    """The synthesis npz as a dict, memoised by (path, mtime)."""
    try:
        mt = os.path.getmtime(npz_path)
    except OSError:
        return None
    with _SAMPLE_LOADED_LOCK:
        hit = _SAMPLE_LOADED.get(npz_path)
        if hit is not None and hit[0] == mt:
            _SAMPLE_LOADED.move_to_end(npz_path)   # LRU: hot stays hot
            return hit[1]
    stored = nxssample.load(npz_path)
    if stored is None:
        return None
    with _SAMPLE_LOADED_LOCK:
        _SAMPLE_LOADED[npz_path] = (mt, stored)
        while len(_SAMPLE_LOADED) > _SAMPLE_LOADED_MAX:
            _SAMPLE_LOADED.popitem(last=False)
    return stored


def _virtual_sample_store(scan_id: int):
    """(info, stored, npz path) for a virtual scan's synthesis cache -
    any layout (G5c stack cube / G6b mesh sums). Not synthesized (or
    unreadable) -> honest 422s."""
    info = _info_or_400(scan_id)          # 422 when not synthesized
    # the cache key uses the DB's full project name - info.project
    # follows the dataset page's prefix-stripped convention (the viewer
    # re-adds "prj" for display), so resolve the row's name here
    row, _path = _scan_path(scan_id)
    # G7: the group box's selection decides which members were pooled;
    # G7b: its recorded spacing decides which cache - serving resolves
    # the dataset of the last successful build for it
    excl = sample_selection.get_excluded(STATE["db"], row["project"],
                                         -scan_id)
    km = _sample_key_and_members(row["project"], -scan_id, exclude=excl)
    key, _members, stored = _sample_active_cache(row["project"], -scan_id,
                                                 excl, km)
    npz = (nxssample.cache_path_for(_sample_cache_dir(), key)
           if key is not None else None)
    if stored is None:
        raise HTTPException(
            422, "this group is not synthesized yet (or its cache is "
                 "unreadable) - run the synthesis job first")
    return info, stored, npz


def _virtual_store(scan_id: int):
    """(info, SampleStack) for a virtual scan (G5c): the group's
    synthesis cache is the data source of every served panel. Not
    synthesized (or unreadable) -> honest 422s. A G6b mesh cache is not
    a stack: the SampleStack adapter refuses it (the mesh endpoints
    serve through _virtual_sample_store directly)."""
    info, stored, npz = _virtual_sample_store(scan_id)
    try:
        return info, samplestack.SampleStack(stored, npz)
    except samplestack.SampleStackError as exc:
        raise HTTPException(422, str(exc)) from exc


def _sample_state(project: str, gid: int) -> dict:
    with _SAMPLE_JOBS_LOCK:
        j = _SAMPLE_JOBS.get(f"{project}/{gid}")
        if j is None:
            return {"running": False, "stage": None, "done": 0, "total": 0,
                    "current": None, "started": None, "finished": None,
                    "eta_s": None, "cancelled": False, "error": None}
        return dict(j["state"])


def _sample_worker(project: str, gid: int, st: dict,
                   cancel: threading.Event,
                   bin_w: float | None = None,
                   exclude=()) -> None:
    """The job body (own thread): read the group's member files once,
    bin them onto the common energy grid, store the .npz cache. A
    cancelled pass stores nothing (a partial cube would lie). *exclude*
    names the member ids the group box leaves out (G7): only the rest is
    synthesized, and the selection becomes the group's active one only
    once this pass succeeds - a failed or cancelled pass leaves the
    previous dataset serving. *bin_w*, when given, names the energy
    spacing: its cache is its own file (G7b), so a rebuild at another
    width keeps the earlier dataset available to switch back to."""
    t0 = time.monotonic()
    # the job belongs to the configuration it was queued under: the db
    # path is captured here (never re-read from STATE mid-pass), so a
    # pass still running when STATE moves writes to the database it
    # started against - in prod that is always the same, in tests it
    # keeps passes hermetic
    db_path = STATE["db"]
    try:
        km = _sample_key_and_members(project, gid, exclude=exclude)
        if km is None:
            st["error"] = "group not found"
            return
        key, members = km
        st["total"] = len(members)
        mtimes = [m["mtime"] for m in members]
        cdir = _sample_cache_dir()
        if bin_w is not None and not cancel.is_set():
            # G7b: every spacing is its own cache - an explicit width
            # whose cache already holds this selection is a switch, not
            # a rebuild. Auto (None) cannot be verified without re-
            # reading the en axes, so it always re-runs; the status
            # endpoint still reports "built" from the cache either way
            wpath = nxssample.cache_path_for(
                cdir, nxssample.cache_key(project, gid, members,
                                          mtimes, bin_w=bin_w))
            if os.path.exists(wpath):
                # the cache of this very selection+width exists: make it
                # the group's active one (switching back to an earlier
                # selection or spacing is then instant, not a rebuild)
                sample_selection.set_excluded(db_path, project, gid,
                                              exclude, bin_w=bin_w)
                st.update(stage="done", done=len(members), cached=True)
                return
            # a pre-G7b cache holding exactly this width (the legacy
            # width-less key) is adopted into the width's cache - moved,
            # not copied: once the width is recorded serving resolves
            # the new key, and the width-less file is what it replaces
            lpath = nxssample.cache_path_for(cdir, key)
            if os.path.exists(lpath):
                cw = (nxssample.load_meta(lpath) or {}).get("bin_w")
                if cw is not None and abs(cw - bin_w) < 1e-9:
                    try:
                        os.replace(lpath, wpath)
                    except OSError:
                        pass      # not adoptable: fall through, rebuild
                    else:
                        sample_selection.set_excluded(
                            db_path, project, gid, exclude,
                            bin_w=bin_w)
                        st.update(stage="done", done=len(members),
                                  cached=True)
                        return

        def _progress(step: dict) -> None:
            st["stage"] = step.get("stage", st["stage"])
            st["done"] = step.get("done", st["done"])
            st["current"] = step.get("current")
            d = st["done"]
            if d > 0 and st["total"]:
                st["eta_s"] = round(((time.monotonic() - t0) / d)
                                    * (st["total"] - d), 1)

        res = nxssample.synthesize(members, bin_w=bin_w,
                                   progress=_progress, cancel=cancel)
        if res.get("cancelled"):
            st["cancelled"] = True
            return
        if "meta" not in res:
            # G6b: a group whose members are *all* 2D en x gap meshes is
            # mesh data, not a broken stack - the stack synthesis refuses
            # every member on purpose (G6a), so run the mesh synthesis
            # instead of reporting the group as unusable. A mixed group
            # keeps the stack result (its 2D members stay excluded with
            # their reason: honest, and the mesh path pools nothing with
            # them).
            mo_members = res.get("meta_only", {}).get("members", [])
            if mo_members and all(m.get("mesh2d") for m in mo_members):
                res = nxssample.synthesize_mesh(members, bin_w=bin_w,
                                                progress=_progress,
                                                cancel=cancel)
                if res.get("cancelled"):
                    st["cancelled"] = True
                    return
        if "meta" in res:
            # G7b: the pass's effective spacing names the cache - every
            # spacing of the selection keeps its own dataset, so
            # rebuilding at another width leaves the earlier one serving
            # capable (switch back = the hit path above, never a rebuild)
            w = res["meta"].get("bin_w")
            k = key if w is None else nxssample.cache_key(
                project, gid, members, mtimes, bin_w=w)
            nxssample.build(cdir, k, res)
            # G7: this pass succeeded - its selection becomes the group's
            # active one, and serving (_virtual_sample_store) resolves
            # the cache it just stored
            sample_selection.set_excluded(db_path, project, gid,
                                          exclude, bin_w=w)
            st["cached"] = True
            st["kind"] = res.get("kind", "stack")
        else:
            st["meta_only"] = True     # nothing usable in the group
            # the reasons are the point of a refusal (G6a: a 2D en x gap
            # cmesh member is excluded on purpose) - surface them in the
            # job error the group bar shows, deduplicated
            excl = [m for m in res.get("meta_only", {}).get("members", [])
                    if m.get("status") == "excluded"]
            reasons = []
            for m in excl:
                r = m.get("reason") or "unreadable file"
                if r not in reasons:
                    reasons.append(r)
            if reasons:
                st["error"] = (f"{len(excl)} of {st['total']} members "
                               "excluded: " + "; ".join(reasons))
        st["stage"] = "done"
    except Exception as exc:           # noqa: BLE001 - never leave running
        logging.getLogger("sgmviewer.web").exception(
            "sample synthesis failed for %s/%s", project, gid)
        st["error"] = str(exc)
    finally:
        st["running"] = False
        st["current"] = None
        st["finished"] = (datetime.now(timezone.utc)
                          .isoformat(timespec="seconds"))


@app.get("/api/sample/{project}/{gid}")
def api_sample(project: str, gid: int):
    """One sample group's synthesis state (G4b): group meta, the cached
    result's meta (positions, classification, bin grid) when built, and
    the job state. The arrays themselves are served by the G4c endpoints."""
    _check_project(project)
    con = db()
    try:
        g = con.execute(
            """SELECT id, project, command, sample, sample_name, kind,
                      lims_type, n_files, first_ts, last_ts
               FROM scan_groups WHERE id=?""", (gid,)).fetchone()
    finally:
        con.close()
    if g is None or g["project"] != project:
        raise HTTPException(404, "group not found")
    # Read the job state BEFORE the cache: the worker commits its cache
    # (and the selection) before clearing "running", so a poll that sees
    # the job finished is guaranteed to see the cache it stored. The two
    # reads must not straddle the worker's finish - cache-first could
    # report "finished, nothing built" for a cache that lands one
    # instruction later (the synthesis test's race, fixed here).
    job = _sample_state(project, gid)
    # G7: the stored selection (the group box's last successful build)
    # decides which members "built" and "meta" describe; G7b: the
    # recorded spacing decides which of the selection's caches serves
    excl = sample_selection.get_excluded(STATE["db"], project, gid)
    km = _sample_key_and_members(project, gid, exclude=excl)
    key, _members, stored = _sample_active_cache(project, gid, excl, km)
    meta = stored["meta"] if stored else None
    return {"project": project, "group": dict(g), "cache_key": key,
            "built": meta is not None, "meta": meta, "excluded": excl,
            # G7b: the spacings with a cache for this selection - each
            # one switchable without a rebuild (cached=False: its cache
            # file is gone, rebuilding brings it back)
            "widths": _sample_width_choices(project, gid, km),
            "default_roi": _sample_default_roi(g),
            # the selectable bin widths (eV) for the synthesis trigger;
            # "auto" (omitted bin_w) guesses from the pooled density
            "nice_widths": list(nxssample.NICE_WIDTHS),
            "job": job}


def _parse_exclude(spec: str | None) -> set[int]:
    """The run endpoint's *exclude* query parameter -> the member ids it
    names (the group box's unchecked files, G7). Omitted/empty -> nothing
    excluded. Garbage is an honest 422, never a silently ignored word."""
    if spec is None or not spec.strip():
        return set()
    out = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.add(int(tok))
        except ValueError:
            raise HTTPException(
                422, "exclude must be a comma-separated list of member "
                     f"ids, got {tok!r}") from None
    return out


@app.post("/api/sample/{project}/{gid}/run")
def api_sample_run(project: str, gid: int, bin_w: float | None = None,
                   exclude: str | None = None):
    """Queue the group's synthesis job (read members once, bin, cache).
    *bin_w* is the excitation bin width in eV (omitted -> the automatic
    guess from the pooled point density). *exclude* is the comma-separated
    member ids the group box leaves out of the synthesis (omitted ->
    every member). 409 while one runs for the same group."""
    _check_project(project)
    if bin_w is not None and not bin_w > 0:
        raise HTTPException(422, "bin width must be positive")
    excl = _parse_exclude(exclude)
    km = _sample_key_and_members(project, gid)
    if km is None:
        raise HTTPException(404, "group not found")
    member_ids = {m["id"] for m in km[1]}
    unknown = sorted(i for i in excl if i not in member_ids)
    if unknown:
        raise HTTPException(
            422, "not a member of this group: "
            + ", ".join(str(i) for i in unknown))
    if len(excl) >= len(member_ids):
        raise HTTPException(422, "at least one file must stay selected - "
                                 "nothing to synthesize")
    excl = sorted(excl)
    k = f"{project}/{gid}"
    with _SAMPLE_JOBS_LOCK:
        cur = _SAMPLE_JOBS.get(k)
        if cur is not None and cur["state"]["running"]:
            return JSONResponse({"detail": "synthesis job already running"},
                                status_code=409)
        st = {"running": True, "stage": "reading", "done": 0, "total": 0,
              "current": None, "bin_w": bin_w, "exclude": excl,
              "started": datetime.now(timezone.utc)
              .isoformat(timespec="seconds"),
              "finished": None, "eta_s": None, "cancelled": False,
              "error": None}
        cancel = threading.Event()
        _SAMPLE_JOBS[k] = {"state": st, "cancel": cancel}
        threading.Thread(target=_sample_worker,
                         args=(project, gid, st, cancel, bin_w, excl),
                         daemon=True).start()
    return {"started": True, "project": project, "group": gid,
            "state": dict(st)}


@app.delete("/api/sample/{project}/{gid}/run")
def api_sample_cancel(project: str, gid: int):
    """Ask the group's synthesis job to stop between files. Nothing is
    cached for a cancelled pass; re-run to compute. 404 when none runs."""
    _check_project(project)
    with _SAMPLE_JOBS_LOCK:
        cur = _SAMPLE_JOBS.get(f"{project}/{gid}")
        if cur is None or not cur["state"]["running"]:
            return JSONResponse({"detail": "no synthesis job running"},
                                status_code=404)
        cur["cancel"].set()
    return {"cancelling": True, "project": project, "group": gid}


def _sample_group_or_404(project: str, gid: int):
    con = db()
    try:
        g = con.execute(
            """SELECT id, project, command, sample, sample_name, kind,
                      lims_type, n_files, first_ts, last_ts, members
               FROM scan_groups WHERE id=?""", (gid,)).fetchone()
    finally:
        con.close()
    if g is None or g["project"] != project:
        raise HTTPException(404, "group not found")
    return g


def _sample_default_roi(g) -> tuple[float, float] | None:
    """The group's default SDD ROI (eV): the emission line the sample
    name suggests, else the historic O K-alpha window. Not clamped to
    the excitation range - the ROI selects *emission* channels."""
    try:
        from sgmcore import standards
    except ImportError:
        return None
    r = standards.default_xrf_roi(name=g["sample_name"])
    return (r["lo"], r["hi"])


@app.get("/api/sample/{project}/{gid}/image")
def api_sample_image(project: str, gid: int, name: str):
    """One member's microscope photo (``sample/image``) as JPEG - the
    sample page opens it in its own window. *name* must be a member of
    the group (no arbitrary paths); 404 when the file carries no photo."""
    _check_project(project)
    g = _sample_group_or_404(project, gid)
    members = {m["name"] for m in json.loads(g["members"] or "[]")}
    if name not in members:
        raise HTTPException(404, "not a member of this group")
    km = _sample_key_and_members(project, gid)
    path = next((m["path"] for m in km[1] if m["name"] == name), None)
    if not path:
        raise HTTPException(404, "member file not found")
    import h5py
    try:
        with h5py.File(path, "r", libver="latest") as f:
            ents = sorted(k for k in f.keys()
                          if k.startswith("entry") and not k.startswith("__"))
            ds = None
            for ename in ents:
                smp = f[ename].get("sample")
                if smp is not None and "image" in smp:
                    ds = smp["image"][:]
                    break
            if ds is None:
                raise HTTPException(404, "this file carries no photo")
    except OSError as exc:
        raise HTTPException(404, f"unreadable file: {exc}") from exc
    try:
        import io

        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(np.asarray(ds)).save(buf, format="JPEG",
                                             quality=88)
        content = buf.getvalue()
    except ImportError as exc:
        raise HTTPException(422, f"photo encoding unavailable: {exc}") \
            from exc
    return Response(content=content, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/dataset/{scan_id}/health")
def api_scan_health(scan_id: int):
    """One scan's health (phase H1) for the dataset-page banner: status,
    findings and the usable-energy mask. Status "unexamined" when the
    project has not been examined yet. 404 out of scope / unknown scan."""
    _check_scan(scan_id)
    try:
        data = health.scan_health(STATE["db"], scan_id)
    except (sqlite3.Error, OSError):
        data = None
    if data is None:
        raise HTTPException(404, "scan not found")
    return data


@app.post("/api/dataset/{scan_id}/calibration/accept")
def api_calibration_accept(scan_id: int, body: dict):
    """Store an explicitly-accepted calibration proposal as a per-scan override.

    .. deprecated:: phase F
       The viewer now applies the automatic determination
       (``GET /calibration/auto``) without user action; this manual
       acceptance path is kept only for API compatibility and its overrides
       are no longer read by the UI.

    Body: {"det": "sdd2", "gain": 10.4, "offset": -28.9, "ev": 706, "note": ...}.
    The correction is recorded in its own table; it is never written to the
    scan's data or the stored detector profile (XRF_VIEWER_PLAN.md Phase D).
    """
    info = _info_or_400(scan_id)
    _nxs_unsupported(info, "calibration acceptance")
    body = body or {}
    det = body.get("det")
    sdds = [str(d) for d in info.detectors if str(d).startswith("sdd")]
    if det not in sdds:
        raise HTTPException(422, f"scan has no detector {det!r}")
    try:
        return calib_override.set_override(
            STATE["db"], scan_id, det,
            gain=body.get("gain"), offset=body.get("offset"),
            ev=body.get("ev"), note=body.get("note"))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/dataset/{scan_id}/calibration/override")
def api_calibration_override_get(scan_id: int):
    """The calibration overrides currently accepted for this scan (may be {})."""
    _check_scan(scan_id)
    try:
        return {"overrides": calib_override.get_overrides(STATE["db"], scan_id)}
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.delete("/api/dataset/{scan_id}/calibration/override/{det}")
def api_calibration_override_delete(scan_id: int, det: str):
    """Remove an accepted override (undo an acceptance for one detector)."""
    _check_scan(scan_id)
    try:
        return calib_override.clear_override(STATE["db"], scan_id, det)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


# --------------------------------------------------------------------------- #
# Fit configuration (Phase E)
# --------------------------------------------------------------------------- #

@app.post("/api/dataset/{scan_id}/fit_trial")
def api_fit_trial(scan_id: int, body: dict):
    """Trial fit for the fit-configuration window: weighted NNLS of the
    pixel-summed spectrum with the window's current selection.

    Body: {"det": "sdd3", "ev": 706, "lines": [...], "features": [...],
    "priors": {line: target amplitude} | omitted}. ``priors`` carry the
    start-intensity steering (multiplier x the plain-fit amplitude, which
    the response returns as ``plain_amps``); every key must be a selected
    emission line and every value finite and >= 0 - anything else is a 422,
    never a silent drop. The trial never touches the production fit cache
    or the per-pixel map fit (XRF_VIEWER_PLAN.md Phase E)."""
    info = _info_or_400(scan_id)
    _nxs_unsupported(info, "fit trials")
    body = body or {}
    from sgmcore import xrf as _xrf
    lines = body.get("lines") or []
    if not isinstance(lines, list):
        raise HTTPException(422, "lines must be a list of emission-line names")
    bad = [n for n in lines
           if not isinstance(n, str) or n not in _xrf.LINES]
    if bad:
        raise HTTPException(422,
                            f"unknown emission line(s): {', '.join(map(str, bad))}")
    features = body.get("features") or []
    if not isinstance(features, list):
        raise HTTPException(422, "features must be a list")
    badf = [f for f in features if f not in fit_config.FEATURES]
    if badf:
        raise HTTPException(422, f"unknown feature(s): {', '.join(map(str, badf))}")
    priors = body.get("priors")
    if priors is not None:
        if not isinstance(priors, dict):
            raise HTTPException(422, "priors must be an object {line: amplitude}")
        sel = set(lines)
        clean = {}
        for k, v in priors.items():
            if k not in _xrf.LINES or k not in sel:
                raise HTTPException(
                    422, f"prior for {k!r} is not a selected emission line")
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise HTTPException(422,
                                    f"prior for {k!r} must be a number, got {v!r}")
            if not math.isfinite(v) or v < 0.0:
                raise HTTPException(422, f"prior for {k!r} must be finite and >= 0, "
                                         f"got {v!r}")
            clean[k] = v
        priors = clean or None
    ev = body.get("ev")
    if ev is not None:
        try:
            ev = float(ev)
        except (TypeError, ValueError):
            raise HTTPException(422, f"ev must be a number, got {ev!r}")
    return viewer.fit_trial(info, det=body.get("det") or "sdd3", ev=ev,
                            lines=lines, features=features, priors=priors)


@app.get("/api/dataset/{scan_id}/fitconfig")
def api_fit_config_list(scan_id: int):
    """The fit configurations saved for this scan ({name: config}, may be
    {}), plus the name of the most recently saved one: the dataset page
    seeds its fit selection from it at boot (saved config > element guess
    > defaults - XRF_VIEWER_PLAN.md Phase E)."""
    _check_scan(scan_id)
    try:
        configs = fit_config.get_configs(STATE["db"], scan_id)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc
    latest = (max(configs.values(), key=lambda c: c.get("created_at") or "")["name"]
              if configs else None)
    return {"configs": configs, "latest": latest}


@app.post("/api/dataset/{scan_id}/fitconfig")
def api_fit_config_set(scan_id: int, body: dict):
    """Save (upsert by name) one fit configuration for this scan.

    Body: {"name": ..., "elements": [line names], "features": [...],
    "starts": {line: multiplier}, "yscale": "log"|"linear", "note": ...}.
    ``starts`` are multipliers of the auto-estimated start, not absolute
    amplitudes, so a config keeps its meaning as a template on another scan.
    Validation is strict: an unknown line, a start off the selection, a bad
    yscale or a silly name is a 422 - never a silent drop."""
    _check_scan(scan_id)
    body = body or {}
    from sgmcore import xrf as _xrf
    try:
        return fit_config.set_config(
            STATE["db"], scan_id,
            name=body.get("name"),
            elements=body.get("elements") or [],
            features=body.get("features") or [],
            starts=body.get("starts") or {},
            yscale=body.get("yscale") or fit_config.DEFAULT_YSCALE,
            note=body.get("note"),
            known_lines=set(_xrf.LINES.keys()))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.delete("/api/dataset/{scan_id}/fitconfig/{name}")
def api_fit_config_delete(scan_id: int, name: str):
    """Remove one saved fit configuration (idempotent)."""
    _check_scan(scan_id)
    try:
        return fit_config.clear_config(STATE["db"], scan_id, name)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/fitconfig/templates")
def api_fit_config_templates():
    """Every saved fit configuration the caller may see, newest first, with
    its project/scan name - the fit window's template list (apply loads into
    the editor; the user saves explicitly, and it is never written to scan
    data). Out-of-scope scans are skipped row by row: they simply do not
    exist for this caller (404 philosophy, never 403)."""
    con = db()
    try:
        scope = _scope()
        out = []
        for cfg in fit_config.list_configs(STATE["db"]):
            try:
                scope.guard_scan(con, cfg["scan_id"])
            except access.AccessDenied:
                continue
            out.append(cfg)
        return {"configs": out}
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc
    finally:
        con.close()


@app.get("/dataset/{scan_id}", include_in_schema=False)
def dataset_page(scan_id: int):
    _check_scan(scan_id)
    # no-store: the UI evolves often and a stale cached copy hides new
    # features (e.g. the interactive ROI window) from the user
    return FileResponse(os.path.join(STATIC_DIR, "dataset.html"),
                        headers={"Cache-Control": "no-store"})


@app.get("/api/dataset/{scan_id}/info")
def api_dataset_info(scan_id: int):
    info = _info_or_400(scan_id)
    viewer.save_detector_status(info)   # keep the preprocessed record current
    d = info.to_dict()
    # the resolved I0 MCC column (scan_class override, else ch1): the
    # dataset page's In-line dropdown labels its channels with it, so the
    # I0 option sits on the column the gain engine actually reads
    try:
        d["i0_column"] = normalization.resolved_i0_column(STATE["db"], scan_id)
    except (sqlite3.Error, OSError):
        d["i0_column"] = 0   # no catalogue readable: the standard ch1
    # the standard/sample role (user override, else name inference) + why:
    # the Info tab's marking controls write it back via the classify
    # endpoint; the Standards page's lists read the same role, so a scan
    # marked here shows up there
    try:
        d["role"] = normalization.scan_role(STATE["db"], scan_id)
    except (sqlite3.Error, OSError, ValueError):
        d["role"] = None   # no catalogue readable: the page hides the control
    if getattr(info, "source", "gen3") == "nxs":
        # the file's own in-line analog monitors: the gen1/2 In-line
        # dropdown's options (mon:<name>) and the nsrc= validation. The
        # list is metadata-only (the cached inspect facts), so /info stays
        # cheap; an unopenable file simply offers nothing
        d["monitors"] = viewer.nxs_monitor_names(info)
    elif getattr(info, "source", "gen3") == "sample":
        # a synthesized group's In-line sources are the group's own
        # monitor counters (its members' analog channels pooled per point
        # onto the bin grid) - the same mon:<name> contract the nxs file's
        # monitors ride. Synthesis keeps only the six XAS counters, so the
        # list needs no status-channel filtering. A mesh group has no XAS
        # curve (and an unreadable cache serves nothing): offer nothing.
        try:
            _vinfo, stack = _virtual_store(scan_id)
            d["monitors"] = list(stack.mon_names)
        except HTTPException:
            d["monitors"] = []
    return d


@app.get("/api/dataset/{scan_id}/xas")
def api_dataset_xas(scan_id: int,
                    eroi: str = "", xlo: float = -1.0, xhi: float = -1.0,
                    mroi: str = "", mpoly: str = "", bins: int = 256,
                    bg: int = 0, cl: str = "", ctok: str = ""):
    info = _info_or_400(scan_id)
    if getattr(info, "source", "gen3") == "sample" \
            and getattr(info, "mesh", None):
        raise HTTPException(
            422, "this group is a 2D energy x gap mesh - the XAS curve "
                 "sums a stack's excitation energies; a mesh's x axis is "
                 "energy, served by its map (a curve view comes with a "
                 "calibrated emission axis)")
    if info.kind != "stack":
        raise HTTPException(409, "XAS requires a stack dataset "
                                 f"(this scan is a '{info.kind}')")
    map_roi = _parse_roi(mroi)
    map_poly = _parse_poly(mpoly)
    energy_roi = _parse_eroi(eroi)
    xrf_roi = (xlo, xhi) if xhi > xlo > -1.0 else viewer.DEFAULT_XRF_ROI
    if getattr(info, "source", "gen3") == "sample":
        # G5c: the synthesized group serves the gen1/2 stack's XAS
        # contract - bin-centre energies, per-detector ROI sums of the
        # member-summed spectra, monitor channels. The spatial machinery
        # (map regions, clusters, Σ-window summaries, stream shift) has
        # nothing to bite on and refuses honestly.
        if map_roi or map_poly or cl or ctok or energy_roi is not None:
            raise HTTPException(
                422, "the synthesized group's XAS curve sums every member "
                     "over every bin - no map region, cluster mask or "
                     "Σ-window summary to restrict (use the XRF panel's "
                     "Σ energy window for that)")
        _, stack = _virtual_store(scan_id)
        try:
            result = viewer.get_sample_xas(info, stack, xrf_roi=xrf_roi,
                                           bg=bg)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
        return viewer.xas_payload(result)
    cmask = _cluster_mask(info, _parse_cl(cl), ctok, map_roi, map_poly)
    try:
        result = viewer.get_xas(info, xrf_roi=xrf_roi, map_roi=map_roi,
                                map_poly=map_poly,
                                energy_roi=energy_roi,
                                bins=min(bins, viewer.MAX_GRID_BINS), bg=bg,
                                cluster_mask=cmask,
                                cluster_key=(ctok + "|" + cl)
                                if cmask is not None else None)
    except viewer.UnsupportedScan as exc:
        raise HTTPException(422, str(exc)) from exc
    return viewer.xas_payload(result)


@app.get("/api/dataset/{scan_id}/cluster")
def api_cluster(scan_id: int, det: str = "sdd3", eroi: str = "",
                k: int = 4, norm: str = "shape", mroi: str = "",
                mpoly: str = "", elbow: int = 0, kmax: int = 12,
                ev: float = -1.0, d: int = 8, shift: int = 0,
                soff: float = 0.0, slp: float = 0.0, ext: str = ""):
    """k-means clustering of one detector's per-pixel emission behaviour.
    Stacks: excitation spectra (XRF-ROI intensity vs energy). Maps/surveys:
    the full per-pixel emission spectrum, PCA-reduced to ``d`` components
    (``d <= 0``: raw channels) at excitation energy ``ev``. ``shift=1``
    applies the serpentine stream-shift correction to the label grid
    (integer resample of the label stream, matching the intensity map);
    ``soff`` is the user's nudge in stream samples, added to the measured
    lag like on the intensity map, and ``slp`` is the drift term in mm of
    stage travel (the full bottom-vs-top nudge difference, ramped across
    the raster height). ``ext`` is the displayed map's extent (x0,x1,y0,y1):
    the label grid is binned onto that layout so the overlay stays
    cell-aligned with whatever raster is on screen (an interrupted
    recording covers only part of the coordinate stream).
    Returns the majority-vote label grid (base64 int8, row 0 = ymax), the
    cache token for ``cl=``/``ctok=`` on the spectrum endpoints,
    per-cluster centroids/counts and the inertia; ``elbow=1`` adds the
    k=1..kmax inertia curve."""
    info = _info_or_400(scan_id)
    if getattr(info, "source", "gen3") == "sample" \
            and getattr(info, "mesh", None):
        raise HTTPException(
            422, "this group is a 2D energy x gap mesh - clustering "
                 "integrates per-pixel emission spectra; a mesh's per-cell "
                 "spectra are not fetched individually yet (v1), the "
                 "energy x gap map is the view")
    _nxs_unsupported(info, "clustering",
                     why=("a single-spot energy scan has one pixel - there "
                          "is no population to cluster")
                     if info.kind == "stack" else
                     "clustering integrates per-energy populations; a "
                     "cmesh fly-raster has none, and its map view is the "
                     "spatial product")
    if det not in info.detectors:
        raise HTTPException(404, f"detector {det} not in {info.detectors}")
    try:
        return viewer.run_cluster(info, det, _parse_eroi(eroi), k=k,
                                  norm=norm, map_roi=_parse_roi(mroi),
                                  map_poly=_parse_poly(mpoly),
                                  elbow=elbow, kmax=kmax,
                                  ev=None if ev < 0 else ev, d=d,
                                  shift=bool(shift),
                                  shift_offset=_soff(soff),
                                  slip=_slp(slp),
                                  map_extent=_parse_extent(ext))
    except viewer.UnsupportedScan as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/dataset/{scan_id}/progress")
def api_dataset_progress(scan_id: int):
    """Load-progress feedback for the long stack passes (XAS/summary, RGB
    window): energies done/total and bytes read by the in-flight (or just
    finished) read pass, plus the dataset's total size from the catalogue.
    Cheap to poll: one registry lookup plus the scan row - the page polls
    it while a busy fetch is in flight."""
    row, path = _scan_path(scan_id)
    out = {"active": False, "done": 0, "total": 0, "bytes": 0,
           "bytes_total": row.get("bytes")}
    snap = viewer.progress_snapshot(path)
    if snap:
        out.update(snap)
    return out


@app.get("/api/dataset/{scan_id}/map")
def api_dataset_map(scan_id: int, det: str, ev: float = -1.0,
                    xlo: float = -1.0, xhi: float = -1.0,
                    bins: int = 256, mroi: str = "", bg: int = 6,
                    mode: str = "roi", line: str = "O_Ka",
                    shift: int = 0, frac: int = 0, soff: float = 0.0,
                    slp: float = 0.0, bl: int = 0,
                    comp: str = "xrf", lines: str = "", eroi: str = ""):
    info = _info_or_400(scan_id)
    xrf_roi = (xlo, xhi) if xhi > xlo > -1.0 else viewer.DEFAULT_XRF_ROI
    if getattr(info, "source", "gen3") == "nxs":
        # G2: a cmesh raster is served as the same binned ROI grid the
        # gen3 flat scans use (the map UI works unchanged). Line fits and
        # MCC channels refuse honestly; the composite detector combines
        # the SDD rasters with the four combination views (the archive
        # carries no era tables, so the unmix views do not apply).
        if info.kind != "map":
            _nxs_unsupported(
                info, "map views",
                why="a single-spot energy scan has no spatial grid - "
                    "the XAS panel carries the data")
        if mode == "fit":
            raise HTTPException(
                422, "line-fit maps are not available for gen1/2 .nxs "
                     "scans - the gen1/2 detectors have no characterized "
                     "profile to fit against")
        if re.fullmatch(r"mcc[0-7]", det):
            raise HTTPException(
                422, "MCC-channel maps are not available for gen1/2 .nxs "
                     "scans - the archive carries no MCC frames")
        if det == "composite":
            try:
                out = viewer.get_nxs_composite_map(
                    info, comp, xrf_roi=xrf_roi,
                    bins=min(bins, viewer.MAX_GRID_BINS))
            except viewer.UnsupportedScan as exc:
                raise HTTPException(422, str(exc)) from exc
            extra = {"Energy": "",
                     "Detector-Era": out.get("era") or "",
                     "Xrf-Roi": json.dumps(list(out["xrf_roi"])),
                     "Channels": "[]",
                     "Composite": json.dumps(out["composite"])}
            return _binary_grid(out["grid"], out["extent"], extra)
        if det not in info.detectors:
            raise HTTPException(404,
                                f"detector {det} not in {info.detectors}")
        try:
            out = viewer.get_nxs_map(info, det, xrf_roi=xrf_roi,
                                     bins=min(bins, viewer.MAX_GRID_BINS))
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
        extra = {"Energy": "",
                 "Detector-Era": out.get("era") or "",
                 "Xrf-Roi": json.dumps(out["xrf_roi"]),
                 "Channels": json.dumps(out["channels"])}
        return _binary_grid(out["grid"], out["extent"], extra)
    if getattr(info, "source", "gen3") == "sample":
        # G5c: the synthesized group's raster - one member per cell, the
        # XRF-ROI sum at the selected excitation energy (ev: nearest bin
        # centre; eroi or no selection: the window summed). The composite
        # detector combines the SDD rasters with the four combination
        # views. Line fits and MCC channels refuse honestly, like the nxs
        # map branch above.
        if mode == "fit" or re.fullmatch(r"mcc[0-7]", det):
            raise HTTPException(
                422, "line-fit and MCC-channel maps are not "
                     "available for synthesized groups - the group's cube "
                     "carries no gen3 era tables or MCC frames")
        if mroi.strip() or shift or frac or soff or slp or bl:
            raise HTTPException(
                422, "map regions and stream-shift corrections are not "
                     "available for synthesized groups - every member is "
                     "one cell of the raster")
        vinfo, stored, npz = _virtual_sample_store(scan_id)
        if stored.get("kind") == "mesh":
            # G6b: the energy x gap mesh map - the grid is native (the
            # bins parameter and the single-energy slice have nothing to
            # bite on: the x axis *is* energy), the axes carry their own
            # units (energy eV / gap mm, free aspect - the renderer
            # stretches instead of letterboxing two different units),
            # and the colour window engages only on a calibrated
            # emission axis (get_mesh_map: the cmesh files' emission is
            # all zeros until the SDDs are calibrated, and a fabricated
            # channel mapping would be a lie - total counts per point
            # serve instead, flagged in the payload). bg has no side
            # channels to subtract on the total view (v1).
            if ev >= 0:
                raise HTTPException(
                    422, "the mesh map covers the whole energy axis - "
                         "its x axis is energy, there is no single-"
                         "energy slice to fetch")
            if _parse_eroi(eroi) is not None:
                raise HTTPException(
                    422, "the Σ energy window is a stack selection - "
                         "the mesh map's energy axis is its x axis")
            try:
                stt = os.stat(npz)
                stamp = (stt.st_size, round(stt.st_mtime, 3))
            except OSError:
                stamp = None
            if det == "composite":
                try:
                    out = viewer.get_mesh_composite_map(
                        vinfo, stored, comp, xrf_roi=xrf_roi, stamp=stamp)
                except viewer.UnsupportedScan as exc:
                    raise HTTPException(422, str(exc)) from exc
                extra = {"Energy": "", "Detector-Era": "",
                         "Xrf-Roi": json.dumps(out["xrf_roi"])
                         if out["xrf_roi"] else "",
                         "Channels": "[]",
                         "Grid-Aspect": "free",
                         "Grid-X-Label": "energy", "Grid-X-Unit": "eV",
                         "Grid-Y-Label": "gap", "Grid-Y-Unit": "mm",
                         "Mesh-Value": out["value"],
                         "Mesh-Note": out["note"],
                         "Composite": json.dumps(out["composite"])}
                return _binary_grid(out["grid"], out["extent"], extra)
            if det not in info.detectors:
                raise HTTPException(
                    404, f"detector {det} not in {info.detectors}")
            try:
                out = viewer.get_mesh_map(vinfo, stored, det,
                                          xrf_roi=xrf_roi, stamp=stamp)
            except viewer.UnsupportedScan as exc:
                raise HTTPException(422, str(exc)) from exc
            extra = {"Energy": "", "Detector-Era": "",
                     "Xrf-Roi": json.dumps(out["xrf_roi"])
                     if out["xrf_roi"] else "",
                     "Channels": json.dumps(list(out["channels"]))
                     if out["channels"] else "[]",
                     "Grid-Aspect": "free",
                     "Grid-X-Label": "energy", "Grid-X-Unit": "eV",
                     "Grid-Y-Label": "gap", "Grid-Y-Unit": "mm",
                     "Mesh-Value": out["value"], "Mesh-Note": out["note"]}
            return _binary_grid(out["grid"], out["extent"], extra)
        if det == "composite":
            # the group's lattice: every SDD's member-mean raster,
            # combined with the selected view at the same energy
            # selection as the single-detector map
            try:
                stack = samplestack.SampleStack(stored, npz)
            except samplestack.SampleStackError as exc:
                raise HTTPException(422, str(exc)) from exc
            try:
                out = viewer.get_sample_composite_map(
                    info, stack, comp, xrf_roi=xrf_roi,
                    ev=None if ev < 0 else ev,
                    energy_roi=_parse_eroi(eroi), bg=bg)
            except viewer.UnsupportedScan as exc:
                raise HTTPException(422, str(exc)) from exc
            extra = {"Energy": "" if out["energy"] is None
                     else str(out["energy"]),
                     "Detector-Era": out.get("era") or "",
                     "Xrf-Roi": json.dumps(out["xrf_roi"]),
                     "Channels": "[]",
                     "Composite": json.dumps(out["composite"])}
            return _binary_grid(out["grid"], out["extent"], extra)
        if det not in info.detectors:
            raise HTTPException(
                404, f"detector {det} not in {info.detectors}")
        try:
            stack = samplestack.SampleStack(stored, npz)
        except samplestack.SampleStackError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            out = viewer.get_sample_map(info, stack, det, xrf_roi=xrf_roi,
                                        ev=None if ev < 0 else ev,
                                        energy_roi=_parse_eroi(eroi),
                                        bg=bg)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
        extra = {"Energy": "" if out["energy"] is None
                 else str(out["energy"]),
                 "Detector-Era": out.get("era") or "",
                 "Xrf-Roi": json.dumps(out["xrf_roi"]),
                 "Channels": json.dumps(out["channels"])}
        return _binary_grid(out["grid"], out["extent"], extra)
    map_roi = _parse_roi(mroi)
    energy_roi = _parse_eroi(eroi)
    soff = _soff(soff)
    slp = _slp(slp)
    bl = _bl(bl)
    if bl and mode == "fit":
        raise HTTPException(
            422, "the electronic baseline correction applies to "
                 "ROI-summed views; line fits carry their own background "
                 "handling and serve raw counts")
    mcc_ch = re.fullmatch(r"mcc([0-7])", det)
    if mcc_ch:
        # MCC frame channels: window-integrated per-pixel sums (stacks go
        # through /summary; flat scans read the scan's own mcc csv)
        if info.kind == "stack":
            raise HTTPException(409, "MCC channel maps for stacks come "
                                     "from the summary endpoint")
        if mode == "fit":
            raise HTTPException(404, "MCC channels have no line fit")
        try:
            out = viewer.get_mcc_map(info, int(mcc_ch.group(1)),
                                     map_roi=map_roi,
                                     bins=min(bins, viewer.MAX_GRID_BINS))
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
        extra = {"Energy": "", "Detector-Era": "", "Xrf-Roi": "[]",
                 "Channels": "[]", "Mcc-Channel": mcc_ch.group(1)}
        return _binary_grid(out["grid"], out["extent"], extra)
    if det == "composite":
        # synthetic view across all SDDs: the four combination views
        # (sum/normsum/max/normmax), or the legacy fluorescence/scatter
        # unmix, or combined NNLS amplitudes in fit mode
        sel = [x for x in lines.split(",") if x.strip()] if lines else None
        try:
            if mode == "fit":
                if info.kind == "stack":
                    # the map window has no energy slider: stack fit maps
                    # sum the per-energy amplitudes over the Sigma window
                    out = viewer.get_composite_fit_window_map(
                        info, line=line, energy_roi=energy_roi,
                        bins=min(bins, viewer.MAX_GRID_BINS),
                        map_roi=map_roi, shift=bool(shift), lines=sel,
                        fractional=bool(frac), shift_offset=soff, slip=slp)
                else:
                    out = viewer.get_composite_fit_map(
                        info, line=line, ev=None if ev < 0 else ev,
                        bins=min(bins, viewer.MAX_GRID_BINS),
                        map_roi=map_roi, shift=bool(shift), lines=sel,
                        fractional=bool(frac), shift_offset=soff, slip=slp)
            elif comp in viewer.COMPOSITE_VIEWS:
                if info.kind == "stack":
                    out = viewer.get_composite_summary(
                        info, view=comp, xrf_roi=xrf_roi,
                        energy_roi=energy_roi, map_roi=map_roi,
                        bins=min(bins, viewer.MAX_GRID_BINS), bg=bg,
                        shift=bool(shift), fractional=bool(frac),
                        shift_offset=soff, slip=slp, baseline_n=bl)
                else:
                    out = viewer.get_composite_view_map(
                        info, view=comp, ev=None if ev < 0 else ev,
                        xrf_roi=xrf_roi, map_roi=map_roi,
                        bins=min(bins, viewer.MAX_GRID_BINS),
                        bg=bg, shift=bool(shift), fractional=bool(frac),
                        shift_offset=soff, slip=slp, baseline_n=bl)
            else:
                out = viewer.get_composite_map(info,
                                               ev=None if ev < 0 else ev,
                                               xrf_roi=xrf_roi,
                                               map_roi=map_roi,
                                               bins=min(bins, viewer.MAX_GRID_BINS),
                                               bg=bg, shift=bool(shift),
                                               fractional=bool(frac),
                                               comp=comp,
                                               shift_offset=soff,
                                               slip=slp, baseline_n=bl)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(409 if mode == "fit" else 422,
                                str(exc)) from exc
        extra = {"Energy": out["energy"] if out["energy"] is not None else "",
                 "Xrf-Roi": json.dumps(out["xrf_roi"]),
                 "Composite": json.dumps(out["composite"])}
        if mode == "fit":
            extra["Fit-Line"] = line
        if out.get("shift"):
            extra["Shift"] = json.dumps(
                {d: _shift_summary(r) for d, r in out["shift"].items()})
        return _binary_grid(out["grid"], out["extent"], extra)
    if det not in info.detectors:
        raise HTTPException(404, f"detector {det} not in {info.detectors}")
    if mode == "fit":
        sel = [x for x in lines.split(",") if x.strip()] if lines else None
        try:
            if info.kind == "stack":
                out = viewer.get_fit_window_map(
                    info, det, line, energy_roi=energy_roi,
                    bins=min(bins, viewer.MAX_GRID_BINS),
                    map_roi=map_roi, shift=bool(shift), lines=sel,
                    fractional=bool(frac), shift_offset=soff, slip=slp)
            else:
                out = viewer.get_fit_grid(info, det, line,
                                          ev=None if ev < 0 else ev,
                                          bins=min(bins, viewer.MAX_GRID_BINS),
                                          map_roi=map_roi, shift=bool(shift),
                                          lines=sel, fractional=bool(frac),
                                          shift_offset=soff, slip=slp)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(409, str(exc)) from exc
        extra = {"Energy": out["energy"] if out["energy"] is not None else "",
                 "Detector-Era": out.get("era") or "",
                 "Fit-Line": line}
        if out.get("shift"):
            extra["Shift"] = json.dumps(_shift_summary(out["shift"]))
        return _binary_grid(out["grid"], out["extent"], extra)
    try:
        out = viewer.get_single_map(info, det,
                                    ev=None if ev < 0 else ev,
                                    xrf_roi=xrf_roi, map_roi=map_roi,
                                    bins=min(bins, viewer.MAX_GRID_BINS),
                                    bg=bg, shift=bool(shift),
                                    fractional=bool(frac),
                                    shift_offset=soff, slip=slp,
                                    baseline_n=bl)
    except viewer.UnsupportedScan as exc:
        raise HTTPException(422, str(exc)) from exc
    extra = {"Energy": out["energy"] if out["energy"] is not None else "",
             "Detector-Era": out.get("era") or "",
             "Xrf-Roi": json.dumps(out["xrf_roi"]),
             "Channels": json.dumps(out["channels"])}
    if out.get("shift"):
        extra["Shift"] = json.dumps(_shift_summary(out["shift"]))
    return _binary_grid(out["grid"], out["extent"], extra)


@app.get("/api/dataset/{scan_id}/point")
def api_dataset_point(scan_id: int, x: float, y: float,
                      det: str = "sdd3", xlo: float = -1.0,
                      xhi: float = -1.0):
    """The spectrum of the cmesh point nearest (x, y): the map's per-point
    inspector (GEN12_PLAN.md G2). gen1/2 only - the fly-raster is irregular,
    so the nearest measured point is the honest answer, and the payload
    carries the distance the click travelled."""
    info = _info_or_400(scan_id)
    if getattr(info, "source", "gen3") == "sample":
        if getattr(info, "mesh", None):
            raise HTTPException(
                422, "the point inspector is a cmesh map feature - a "
                     "mesh group's per-cell spectra are not fetched "
                     "individually yet; the energy x gap map is the view")
        raise HTTPException(
            422, "the point inspector is a cmesh map feature - a "
                 "synthesized group's per-member spectra come through "
                 "the XAS and XRF panels")
    if getattr(info, "source", "gen3") != "nxs" or info.kind != "map":
        raise HTTPException(
            422, "the point inspector is a gen1/2 cmesh map feature - "
                 "these scans have no per-point spectrum to fetch")
    if det not in info.detectors:
        raise HTTPException(404, f"detector {det} not in {info.detectors}")
    xrf_roi = (xlo, xhi) if xhi > xlo > -1.0 else viewer.DEFAULT_XRF_ROI
    try:
        return viewer.get_nxs_point(info, det, x, y, xrf_roi=xrf_roi)
    except viewer.UnsupportedScan as exc:
        raise HTTPException(422, str(exc)) from exc


def _shift_summary(shift: dict) -> dict:
    """Header-safe subset of a stream-shift estimate (the full record, incl.
    the per-file fingerprints, lives in preprocessed/streamshift/). The
    per-detector summary maps send one of these per detector; ``spread`` is
    the check on the one-lag-per-scan assumption and ``energy_lags`` the
    per-energy diagnostics behind it. ``offset`` is the user's nudge in
    stream samples (added to the measured ``lag`` before resampling),
    ``slip`` the user's drift term in mm of stage travel (the full
    bottom-vs-top nudge difference, ramped across the raster height),
    ``slip_hint`` the measured drift suggestion (None when the raster has
    no measurable height), ``lag_applied``/``lag_source`` the lag this
    view actually resampled with and whether it is one energy's own
    measurement (``energy``) or the pooled scan-wide estimate (``pooled``)
    and ``pair_mad`` the pooled pair shifts' median absolute deviation -
    the measurement's own noise floor in lag units."""
    return {k: shift.get(k) for k in
            ("scan", "det", "version", "applied", "serpentine", "note",
             "lag", "lag_samples", "delta_cols", "delta_mm", "step_x_mm",
             "n_rows", "n_cols", "n_energies", "pooled_energies",
             "n_applied", "spread", "fractional", "energy_lags", "offset",
             "slip", "slip_hint", "lag_applied", "lag_source", "pair_mad")}


def _soff(v: float) -> float:
    """Sanitise the ``soff`` query parameter (the user's stream-shift
    nudge): finite and within the measurement search range."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(-viewer.MAX_SHIFT_OFFSET, min(viewer.MAX_SHIFT_OFFSET, v))


def _slp(v: float) -> float:
    """Sanitise the ``slp`` query parameter (the stream-shift slip/drift
    term, in mm of stage travel - the full bottom-vs-top nudge difference
    the correction ramps across the raster height). The mm-to-samples
    conversion happens server-side at application time (the scan's x
    step); the per-sample effective lag is clipped to the measurement
    search range downstream."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(-viewer.MAX_SLIP_MM, min(viewer.MAX_SLIP_MM, v))


def _bl(v: int) -> int:
    """Sanitise the ``bl`` query parameter (the electronic baseline: how
    many of the lowest detector channels are averaged into each spectrum's
    baseline offset; 0 = off). Non-numeric values and out-of-range counts
    fall back to 0 / the bound - the correction is a view option, never a
    reason to refuse a fetch."""
    try:
        n = int(v)
    except (TypeError, ValueError):
        return 0
    return max(0, min(viewer.MAX_BASELINE_N, n))


def _rgb_grid_response(out: dict, extra: dict | None = None) -> Response:
    """The RGB endpoint's binary response: the (3, H, W) float32 grid as
    raw bytes (R, G, B order) plus the grid/RGB headers. *extra* adds
    X- headers the shape needs (the mesh branch's free-aspect + axis
    labels, a composite's detector list). Shared by every source so the
    gen1/2 branches ride the exact gen3 wire format."""
    import numpy as np
    grid = np.ascontiguousarray(out["grid"], dtype=np.float32)
    h, w = grid.shape[1], grid.shape[2]
    finite = grid[np.isfinite(grid)]
    hdr = {
        "Energy": out["energy"] if out["energy"] is not None else "",
        "Detector-Era": out.get("era") or "",
        "Grid-Channels": "3",
        "Rgb-Channels": json.dumps(out["channels"]),
        "Rgb-Min": str(float(finite.min()) if finite.size else 0.0),
        "Rgb-Max": str(float(finite.max()) if finite.size else 0.0),
    }
    if out.get("channel_rois"):
        hdr["Rgb-Rois"] = json.dumps(out["channel_rois"])
    if out.get("shift"):
        hdr["Shift"] = json.dumps(
            {d: _shift_summary(r) for d, r in out["shift"].items()})
    if extra:
        hdr.update(extra)
    headers = {
        "X-Grid-Width": str(w),
        "X-Grid-Height": str(h),
        "X-Grid-Extent": json.dumps(out["extent"]),
        "X-Grid-Pixel": str(float((out["extent"][1] - out["extent"][0]) / w)),
        "Access-Control-Expose-Headers": "*",
        "Cache-Control": "no-store",
    }
    headers.update({f"X-{k}": str(v) for k, v in hdr.items()})
    return Response(content=grid.tobytes(),
                    media_type="application/octet-stream", headers=headers)


def _heatmap_response(out: dict) -> Response:
    """The XRF heatmap endpoint's binary response: the (n_bins, n_ch)
    float32 excitation x emission matrix as raw bytes - row-major, one
    excitation bin per row, one emission channel per column (the
    transpose of plotly's z, which the client flips), followed by the
    excitation column centres (float64 x n_bins) - plus the axis and
    range headers. The emission axis rides as a JSON array: the
    calibration profiles are quadratic in places, so no lo/step pair is
    lossless. Same wire conventions as :func:`_rgb_grid_response`
    (expose-headers, no-store)."""
    import numpy as np
    z = np.ascontiguousarray(out["intensity"], dtype=np.float32)
    finite = z[np.isfinite(z)]
    headers = {
        "X-Heat-Width": str(z.shape[1]),
        "X-Heat-Height": str(z.shape[0]),
        "X-Heat-Energy": json.dumps([float(e) for e in out["energy"]]),
        "X-Heat-Min": str(float(finite.min()) if finite.size else 0.0),
        "X-Heat-Max": str(float(finite.max()) if finite.size else 0.0),
        "X-Heat-Detector": out["detector"],
        "X-Heat-Era": out.get("era") or "",
        "X-Heat-Rows": str(int(out.get("n_rows") or 0)),
        "X-Heat-Window": (json.dumps(list(out["window"]))
                          if out.get("window") else ""),
        "Access-Control-Expose-Headers": "*",
        "Cache-Control": "no-store",
    }
    # body: the float32 matrix, then the Height excitation column centres as
    # float64 (non-uniform when the scan steps unevenly - too many values
    # for a header)
    exc = np.ascontiguousarray(out["excitation"], dtype="<f8")
    return Response(content=z.tobytes() + exc.tobytes(),
                    media_type="application/octet-stream", headers=headers)


@app.get("/api/dataset/{scan_id}/map/rgb")
def api_dataset_map_rgb(scan_id: int, det: str = "sdd3", ev: float = -1.0,
                        bins: int = 256, mroi: str = "",
                        mode: str = "roi", lines: str = "",
                        shift: int = 0, frac: int = 0, soff: float = 0.0,
                        slp: float = 0.0, bl: int = 0,
                        r: str = "Fe_La", g: str = "Ca_La", b: str = "S_Ka",
                        rroi: str = "", groi: str = "", broi: str = "",
                        eroi: str = "", comp: str = "sum"):
    """3-channel RGB element map. ``r``/``g``/``b`` are emission-line names
    (or group names like "background" in fit mode). ``*roi`` are optional
    "lo,hi" eV windows (ROI mode only); default is line energy ±50 eV.
    ``det="composite"`` computes every colour channel on all SDDs and
    combines them with ``comp`` (ROI mode) or on one fluorescence scale
    (fit mode); stacks integrate over the ``eroi`` excitation window.

    gen1/2 ``.nxs`` rasters and synthesized groups serve ROI-mode RGB too:
    each channel is one eV window on the file's/group's (nominal) emission
    scale, summed raw - no background subtraction, the same convention as
    their single-detector maps. Line-fit mode, map regions and stream
    shifts stay gen3-only and refuse honestly (422)."""
    info = _info_or_400(scan_id)
    source = getattr(info, "source", "gen3")
    if det != "composite" and det not in info.detectors:
        raise HTTPException(404, f"detector {det} not in {info.detectors}")
    if det == "composite" and not _sdd_list(info):
        raise HTTPException(404, "no sdd detectors to combine")
    map_roi = _parse_roi(mroi)
    sel = [x for x in lines.split(",") if x.strip()] if lines else None
    soff = _soff(soff)
    slp = _slp(slp)
    bl = _bl(bl)

    def _parse_roi_ev(s: str):
        if not s:
            return None
        try:
            lo, hi = [float(v) for v in s.split(",")]
            return (lo, hi) if hi > lo else None
        except ValueError:
            raise HTTPException(400, "channel ROI must be 'lo,hi' in eV")

    channels = [
        {"line": r, "roi": _parse_roi_ev(rroi)},
        {"line": g, "roi": _parse_roi_ev(groi)},
        {"line": b, "roi": _parse_roi_ev(broi)},
    ]
    if source in ("nxs", "sample"):
        # the gen3-only knobs (fit mode, map regions, stream shifts) have
        # nothing to bite on here - refuse before computing anything, so
        # the message names the shape, not a missing calibration
        if mode == "fit":
            raise HTTPException(
                422, "line-fit RGB maps are not available for gen1/2 "
                     ".nxs scans and synthesized groups - the detectors "
                     "have no characterized profile to fit against")
        if mroi.strip() or shift or frac or soff or slp or bl:
            raise HTTPException(
                422, "map regions and stream-shift corrections are not "
                     "available for gen1/2 .nxs scans and synthesized "
                     "groups - there is no region frame or stream to "
                     "shift")
        if source == "nxs":
            # G2: the cmesh raster's RGB - three eV windows on the file's
            # nominal emission scale, the same raw-sum convention as its
            # single-detector map. A single-spot stack has no spatial grid
            # (the XAS panel carries the data) and refuses honestly.
            if info.kind != "map":
                raise HTTPException(
                    422, "RGB maps need a spatial grid - a single-spot "
                         "energy scan has none; the XAS panel carries "
                         "the data")
            try:
                out = viewer.get_nxs_rgb_map(
                    info, det, channels,
                    bins=min(bins, viewer.MAX_GRID_BINS),
                    view=comp if det == "composite" else None)
            except viewer.UnsupportedScan as exc:
                raise HTTPException(422, str(exc)) from exc
            extra = ({"Composite": json.dumps(out["composite"])}
                     if out.get("composite") else None)
            return _rgb_grid_response(out, extra)
        # G5c/G6b: the synthesized group - the lattice RGB scatters member
        # means on the group's lattice; the mesh RGB resolves the windows
        # on the group's emission axis (a degenerate axis refuses: every
        # channel would collapse onto the same total-counts plane)
        vinfo, stored, npz = _virtual_sample_store(scan_id)
        if stored.get("kind") == "mesh":
            if ev >= 0:
                raise HTTPException(
                    422, "the mesh RGB covers the whole energy axis - "
                         "its x axis is energy, there is no single-"
                         "energy slice to fetch")
            if _parse_eroi(eroi) is not None:
                raise HTTPException(
                    422, "the Σ energy window is a stack selection - "
                         "the mesh map's energy axis is its x axis")
            try:
                stt = os.stat(npz)
                stamp = (stt.st_size, round(stt.st_mtime, 3))
            except OSError:
                stamp = None
            try:
                out = viewer.get_mesh_rgb_map(
                    vinfo, stored, det, channels, stamp=stamp,
                    view=comp if det == "composite" else None)
            except viewer.UnsupportedScan as exc:
                raise HTTPException(422, str(exc)) from exc
            extra = {"Grid-Aspect": "free",
                     "Grid-X-Label": "energy", "Grid-X-Unit": "eV",
                     "Grid-Y-Label": "gap", "Grid-Y-Unit": "mm"}
            if out.get("composite"):
                extra["Composite"] = json.dumps(out["composite"])
            return _rgb_grid_response(out, extra)
        try:
            stack = samplestack.SampleStack(stored, npz)
        except samplestack.SampleStackError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            out = viewer.get_sample_rgb_map(
                info, stack, det, channels,
                ev=None if ev < 0 else ev,
                energy_roi=_parse_eroi(eroi),
                view=comp if det == "composite" else None)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
        extra = ({"Composite": json.dumps(out["composite"])}
                 if out.get("composite") else None)
        return _rgb_grid_response(out, extra)
    if bl and mode == "fit":
        raise HTTPException(
            422, "the electronic baseline correction applies to ROI-mode "
                 "RGB maps; line fits carry their own background handling")
    try:
        out = viewer.get_rgb_map(info, det, channels,
                                 ev=None if ev < 0 else ev,
                                 bins=min(bins, viewer.MAX_GRID_BINS),
                                 map_roi=map_roi, lines=sel, mode=mode,
                                 shift=bool(shift), fractional=bool(frac),
                                 energy_roi=_parse_eroi(eroi),
                                 view=comp, shift_offset=soff, slip=slp,
                                 baseline_n=bl)
    except viewer.UnsupportedScan as exc:
        raise HTTPException(409, str(exc)) from exc
    return _rgb_grid_response(out)


def _sdd_list(info):
    """The scan's SDD detectors (composite views combine exactly these)."""
    return [d for d in info.detectors if d.startswith("sdd")]


@app.post("/api/dataset/{scan_id}/fit")
def api_fit_start(scan_id: int, det: str = "sdd3", ev: float = -1.0, lines: str = "",
                  eroi: str | None = None):
    """Kick off the background line fit for the selected dataset. `lines` is an
    optional comma-separated emission-line selection (default = FIT_LINES).
    det="composite" fans out to every SDD - the composite fit map combines
    their per-detector amplitudes. On stacks with an `eroi` parameter the
    fit covers every energy of that excitation window (the map window has
    no energy slider): one window job fits all (det, ev) pairs."""
    info = _info_or_400(scan_id)
    _nxs_unsupported(info, "line fits")
    sel = [x for x in lines.split(",") if x.strip()] if lines else None
    if info.kind == "stack" and eroi is not None:
        dets = _sdd_list(info) if det == "composite" else [det]
        if det != "composite" and det not in info.detectors:
            raise HTTPException(404, f"detector {det} not in {info.detectors}")
        try:
            state = viewer.start_window_fits(info, dets, _parse_eroi(eroi), sel)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"state": state, "window": True, "detectors": {d: state for d in dets}}
    if det == "composite":
        dets = _sdd_list(info)
        if not dets:
            raise HTTPException(404, "no sdd detectors to fit")
        states = {d: viewer.start_fit(info, d, None if ev < 0 else ev, sel)
                  for d in dets}
        vals = list(states.values())
        state = ("running" if "running" in vals else
                 "done" if all(v == "done" for v in vals) else
                 "error" if "error" in vals else "idle")
        return {"state": state, "detectors": states}
    if det not in info.detectors:
        raise HTTPException(404, f"detector {det} not in {info.detectors}")
    return {"state": viewer.start_fit(info, det, None if ev < 0 else ev, sel)}


@app.get("/api/dataset/{scan_id}/fitstatus")
def api_fit_status(scan_id: int, det: str = "sdd3", ev: float = -1.0, lines: str = "",
                   eroi: str | None = None):
    info = _info_or_400(scan_id)
    sel = [x for x in lines.split(",") if x.strip()] if lines else None
    if info.kind == "stack" and eroi is not None:
        # window job status: progress over all (det, ev) pairs of the window
        dets = _sdd_list(info) if det == "composite" else [det]
        st = viewer.window_fit_status(info, dets, _parse_eroi(eroi), sel)
        st["window"] = True
        st["detectors"] = {d: st["state"] for d in dets}
        return st
    if det == "composite":
        dets = _sdd_list(info)
        per = {d: viewer.fit_status(info, d, None if ev < 0 else ev, sel)
               for d in dets}
        vals = [p["state"] for p in per.values()]
        # the composite map combines whatever detectors are ready, so
        # "done" once at least one fit is done and nothing is running
        if "running" in vals:
            state = "running"
        elif "done" in vals:
            state = "done"
        elif "error" in vals:
            state = "error"
        else:
            state = "idle"
        return {"state": state,
                "lines": per[dets[0]]["lines"] if dets else [],
                "error": next((p["error"] for p in per.values()
                               if p.get("error")), None),
                "detectors": per}
    return viewer.fit_status(info, det, None if ev < 0 else ev, sel)


@app.get("/api/dataset/{scan_id}/fitspectrum")
def api_fit_spectrum(scan_id: int, det: str = "sdd3", ev: float = -1.0,
                     lines: str = "", mroi: str = "", mpoly: str = "",
                     eroi: str = "", cl: str = "", ctok: str = ""):
    """Pixel-summed XRF spectrum + NNLS fit model (for the spectrum plot).
    ``mroi`` ("x0,x1,y0,y1" mm) / ``mpoly`` ("x0,y0;x1,y1;..." mm) restrict
    the sum - and the fit - to that map region; ``eroi`` (stacks) to the
    excitation energies in that window."""
    info = _info_or_400(scan_id)
    _nxs_unsupported(info, "fit spectra")
    if det not in info.detectors:
        raise HTTPException(404, f"detector {det} not in {info.detectors}")
    sel = [x for x in lines.split(",") if x.strip()] if lines else None
    map_roi, map_poly = _parse_roi(mroi), _parse_poly(mpoly)
    try:
        return viewer.get_fit_spectrum(info, det, None if ev < 0 else ev,
                                       sel, map_roi=map_roi,
                                       map_poly=map_poly,
                                       energy_roi=_parse_eroi(eroi),
                                       cluster_mask=_cluster_mask(
                                           info, _parse_cl(cl), ctok,
                                           map_roi, map_poly))
    except viewer.UnsupportedScan as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/dataset/{scan_id}/xrftot")
def api_xrf_tot(scan_id: int, det: str = "sdd3", ev: float = -1.0,
                mroi: str = "", mpoly: str = "", eroi: str = "",
                cl: str = "", ctok: str = ""):
    """Pixel-summed XRF spectrum with no fit, so the spectrum panel can be
    shown immediately on load instead of waiting for the NNLS fit.
    ``mroi`` / ``mpoly`` restrict the sum to that map region (gen3; a
    synthesized group ignores them - it sums every member - and gen1/2
    refuse them); ``eroi`` (stacks) to the excitation energies in that
    window."""
    info = _info_or_400(scan_id)
    if det not in info.detectors:
        raise HTTPException(404, f"detector {det} not in {info.detectors}")
    source = getattr(info, "source", "gen3")
    if source == "nxs":
        # GEN12_PLAN G1/G2: a stack's spectrum sums over excitation energies
        # (the Σ window is the only axis there is); a cmesh raster sums over
        # every fly-raster point - it has no excitation axis to window.
        map_roi, map_poly = _parse_roi(mroi), _parse_poly(mpoly)
        if map_roi or map_poly or cl or ev >= 0.0:
            raise HTTPException(
                422, "gen1/2 .nxs scans have no map region, cluster mask "
                     "or single excitation energy to restrict"
                + (" - use the Σ energy window (eroi) instead"
                   if info.kind == "stack" else
                   " - the sum covers every fly-raster point"))
        if info.kind == "map" and eroi.strip():
            raise HTTPException(
                422, "a cmesh fly-raster has no excitation axis - the Σ "
                     "window applies to energy scans; the map sum covers "
                     "every point")
        try:
            return viewer.get_xrf_sum(info, det, None,
                                      energy_roi=_parse_eroi(eroi))
        except viewer.UnsupportedScan as exc:
            raise HTTPException(409, str(exc)) from exc
    if source == "sample":
        # G5c: the synthesized group's spectrum - the detector's channels
        # summed over the selected excitation energies (ev snaps to the
        # nearest bin centre; eroi the Σ window; everything otherwise),
        # over every member. The group sums every member, so a spatial
        # param has nothing to restrict: it is ignored - mpoly=hex
        # included (never parsed here, so it cannot 400 either). Only the
        # map case refuses: a 2D en x gap mesh is not an energy stack.
        vinfo, stored, npz = _virtual_sample_store(scan_id)
        if stored.get("kind") == "mesh" or info.kind == "map":
            raise HTTPException(
                422, "this group is a 2D energy x gap mesh - the XRF "
                     "spectrum panel sums a stack's energy bins; a mesh "
                     "serves its energy x gap map (a spectrum view comes "
                     "with a calibrated emission axis)")
        try:
            stack = samplestack.SampleStack(stored, npz)
        except samplestack.SampleStackError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            return viewer.get_sample_xrf_sum(info, stack, det,
                                             energy_roi=_parse_eroi(eroi),
                                             ev=None if ev < 0 else ev)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(409, str(exc)) from exc
    map_roi, map_poly = _parse_roi(mroi), _parse_poly(mpoly)
    try:
        return viewer.get_xrf_sum(info, det, None if ev < 0 else ev,
                                  map_roi=map_roi,
                                  map_poly=map_poly,
                                  energy_roi=_parse_eroi(eroi),
                                  cluster_mask=_cluster_mask(
                                      info, _parse_cl(cl), ctok,
                                      map_roi, map_poly))
    except viewer.UnsupportedScan as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/dataset/{scan_id}/xrfheat")
def api_xrf_heatmap(scan_id: int, det: str = "sdd3", eroi: str = "",
                    mroi: str = "", mpoly: str = "",
                    cl: str = "", ctok: str = ""):
    """XRF heatmap of a stack: excitation energy x XRF energy x mean
    intensity, the matrix the summed spectrum collapses. Binary float32
    (see :func:`_heatmap_response`). ``eroi`` (stacks) restricts the
    excitation window; ``mroi`` / ``mpoly`` / ``cl`` restrict the map
    region (gen3 only - a synthesized group ignores them, summing every
    member, and gen1/2 refuse them). There is no single-excitation-energy
    view: the heatmap *is* the full-axis picture, and ``ev=`` has no
    meaning here."""
    info = _info_or_400(scan_id)
    if det not in info.detectors:
        raise HTTPException(404, f"detector {det} not in {info.detectors}")
    source = getattr(info, "source", "gen3")
    if source == "nxs":
        # GEN12_PLAN G1: a stack's heatmap bins the measured en axis; a
        # cmesh fly-raster's excitation is fixed - no axis to plot. No map
        # region or cluster mask to restrict either (the sum's contract).
        if info.kind != "stack":
            raise HTTPException(
                422, "the XRF heatmap needs a stack - an excitation-energy "
                     "axis; a cmesh fly-raster's excitation is fixed (one "
                     "energy), so there is no axis to plot")
        if mroi or mpoly or cl:
            raise HTTPException(
                422, "gen1/2 .nxs scans have no map region or cluster mask "
                     "to restrict - use the Σ energy window (eroi) instead")
        try:
            out = viewer.get_xrf_heatmap_nxs(info, det,
                                             energy_roi=_parse_eroi(eroi))
        except viewer.UnsupportedScan as exc:
            raise HTTPException(409, str(exc)) from exc
        return _heatmap_response(out)
    if source == "sample":
        # G5c: the synthesized group's cube rows are the heatmap rows
        # (uniform bin grid by construction). The group sums every member,
        # so a spatial param has nothing to restrict: it is ignored -
        # mpoly=hex included (a gen3 map client's region marker; never
        # parsed here, so it cannot 400 either). Only the map case
        # refuses: a 2D en x gap mesh is not an excitation stack.
        vinfo, stored, npz = _virtual_sample_store(scan_id)
        if stored.get("kind") == "mesh" or info.kind == "map":
            raise HTTPException(
                422, "this group is a 2D energy x gap mesh - the XRF "
                     "heatmap serves a stack's excitation x emission "
                     "matrix; a mesh serves its energy x gap map")
        try:
            stack = samplestack.SampleStack(stored, npz)
        except samplestack.SampleStackError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            out = viewer.get_xrf_heatmap_sample(info, stack, det,
                                                energy_roi=_parse_eroi(eroi))
        except viewer.UnsupportedScan as exc:
            raise HTTPException(409, str(exc)) from exc
        return _heatmap_response(out)
    if info.kind != "stack":
        raise HTTPException(
            422, "the XRF heatmap needs a stack - an excitation-energy "
                 "axis; this scan has none")
    try:
        out = viewer.get_xrf_heatmap_stack(
            info, det, energy_roi=_parse_eroi(eroi),
            map_roi=_parse_roi(mroi), map_poly=_parse_poly(mpoly),
            cluster_mask=_cluster_mask(info, _parse_cl(cl), ctok,
                                       _parse_roi(mroi), _parse_poly(mpoly)))
    except viewer.UnsupportedScan as exc:
        raise HTTPException(409, str(exc)) from exc
    return _heatmap_response(out)


@app.get("/api/dataset/{scan_id}/sddgeom")
def api_sdd_geom(scan_id: int):
    """Scattering-geometry labels for every SDD in the scan (position,
    scattering angle 2θ, azimuth, Thomson factor), per x-ray scattering
    convention - used to label the four-detector XRF view."""
    info = _info_or_400(scan_id)
    _nxs_unsupported(info, "detector geometry")
    return viewer.sdd_geometry(info)


@app.get("/api/dataset/{scan_id}/linexas")
def api_line_xas(scan_id: int, line: str = "O_Ka", lines: str = "",
                 mroi: str = "", mpoly: str = ""):
    """Fit-intensity XAS: one fit component's amplitude (summed over the
    map pixels) vs excitation energy, per detector. Starts the background
    job on first request; poll for progress until state == "done".
    ``mroi`` / ``mpoly`` restrict the summed pixels to that map region."""
    info = _info_or_400(scan_id)
    _nxs_unsupported(info, "line XAS fits")
    sel = [x for x in lines.split(",") if x.strip()] if lines else None
    map_roi = _parse_roi(mroi)
    map_poly = _parse_poly(mpoly)
    st = viewer.line_xas_status(info, line, sel, map_roi, map_poly)
    if st["state"] == "idle":
        try:
            viewer.start_line_xas(info, line, sel, map_roi, map_poly)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(409, str(exc)) from exc
        st = viewer.line_xas_status(info, line, sel, map_roi, map_poly)
    if st["state"] == "error":
        raise HTTPException(422, st.get("error") or "line XAS failed")
    out = {"state": st["state"], "line": line,
           "progress": {"done": st.get("done"), "total": st.get("total")}}
    if st["state"] == "done":
        out.update(st["result"])
    return out


@app.get("/api/dataset/{scan_id}/summary")
def api_dataset_summary(scan_id: int, det: str, eroi: str = "",
                        xlo: float = -1.0, xhi: float = -1.0,
                        bins: int = 256, mroi: str = "", bg: int = 0,
                        comp: str = "sum", shift: int = 0, frac: int = 0,
                        soff: float = 0.0, slp: float = 0.0,
                        bl: int = 0):
    """XRF-ROI map integrated over the excitation-energy window (binary).
    ``det`` is a detector, an MCC frame channel (mcc0..mcc7, "i0" being the
    historical name for mcc0), or "composite" - the SDD rasters combined
    with ``comp`` (one of sum/normsum/max/normmax). ``shift=1`` applies the
    serpentine stream-shift correction to the SDD rasters: one scan-wide
    stream lag per detector resamples the window-integrated value stream
    before binning (MCC frame channels are not stage rasters and ignore
    it); ``frac=1`` lets the correction blend the two recordings bounding
    each position; ``soff`` nudges the correction by that many
    stream samples and ``slp`` adds the slip (drift) ramp - mm of stage
    travel, the full bottom-vs-top nudge difference across the raster
    height. ``bl`` applies the electronic baseline correction (the mean
    of the lowest that many detector channels, subtracted from every
    higher channel; 0 = off)."""
    info = _info_or_400(scan_id)
    if getattr(info, "source", "gen3") == "sample" \
            and getattr(info, "mesh", None):
        raise HTTPException(
            422, "this group is a 2D energy x gap mesh - the summary map "
                 "integrates a stack's excitation energies; a mesh's "
                 "spatial summary is its own map (energy x gap)")
    _nxs_unsupported(info, "summary maps",
                     why=("a single-spot energy scan has no spatial grid "
                          "to summarize")
                     if info.kind == "stack" else
                     "the cmesh map view already is the spatial summary; "
                     "this endpoint integrates a stack's excitation "
                     "energies")
    if info.kind != "stack":
        raise HTTPException(409, "summary maps require a stack dataset")
    map_roi = _parse_roi(mroi)
    energy_roi = _parse_eroi(eroi)
    xrf_roi = (xlo, xhi) if xhi > xlo > -1.0 else viewer.DEFAULT_XRF_ROI
    soff = _soff(soff)
    slp = _slp(slp)
    bl = _bl(bl)
    if getattr(info, "source", "gen3") == "sample":
        # G5d: the synthesized group's summary map - the XRF-ROI sum at
        # each lattice cell, integrated over the Σ window (eroi) or every
        # bin. The same lattice raster /map serves for one energy, with
        # the same refusals: gen3's raster machinery (composites, MCC
        # frames, stream shift, map regions) has nothing to bite on for a
        # group whose members *are* the cells.
        if det == "composite" or re.fullmatch(r"mcc[0-7]", det):
            raise HTTPException(
                422, "composite and MCC-channel summary maps are not "
                     "available for synthesized groups - the group's cube "
                     "carries no gen3 era tables or MCC frames")
        if map_roi:
            raise HTTPException(
                422, "map regions are not available for synthesized "
                     "groups - every member is one cell of the raster "
                     "(use the Σ energy window instead)")
        if shift or frac or soff or slp or bl:
            raise HTTPException(
                422, "stream-shift corrections are not available for "
                     "synthesized groups - every member is one cell of "
                     "the raster, there is no acquisition stream to "
                     "resample")
        if det not in info.detectors:
            raise HTTPException(
                404, f"detector {det} not in {info.detectors}")
        _, stack = _virtual_store(scan_id)
        if energy_roi is not None \
                and not stack.window_rows(*energy_roi).any():
            raise HTTPException(
                422, "the Σ window covers none of the group's "
                     "excitation bins")
        try:
            out = viewer.get_sample_map(info, stack, det, xrf_roi=xrf_roi,
                                        energy_roi=energy_roi, bg=bg)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
        extra = {"Detector": det,
                 "Xrf-Roi": json.dumps(list(out["xrf_roi"])),
                 "Channels": json.dumps(list(out["channels"]))}
        return _binary_grid(out["grid"], out["extent"], extra)
    if det == "composite":
        if comp not in viewer.COMPOSITE_VIEWS:
            raise HTTPException(
                400, f"composite view must be one of "
                     f"{list(viewer.COMPOSITE_VIEWS)}")
        try:
            out = viewer.get_composite_summary(
                info, view=comp, xrf_roi=xrf_roi, energy_roi=energy_roi,
                map_roi=map_roi, bins=min(bins, viewer.MAX_GRID_BINS),
                bg=bg, shift=bool(shift), fractional=bool(frac),
                shift_offset=soff, slip=slp, baseline_n=bl)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
        extra = {"Detector": "composite", "Composite-View": comp,
                 "Composite": json.dumps(out["composite"]),
                 "Xrf-Roi": json.dumps(list(xrf_roi))}
        if out.get("shift"):
            extra["Shift"] = json.dumps(
                {d: _shift_summary(r) for d, r in out["shift"].items()})
        return _binary_grid(out["grid"], out["extent"], extra)
    grid_key = det
    if det == "i0":
        grid_key = "mcc0"
    else:
        m = re.fullmatch(r"mcc([0-7])", det)
        if m:
            grid_key = det
        elif det not in info.detectors:
            raise HTTPException(404, f"detector {det} not in "
                                     f"{info.detectors + ['mcc0..mcc7', 'i0']}")
    # the correction applies to SDD rasters; MCC frame channels are not
    # stage rasters
    shift_dets = [det] if (shift and det in info.detectors) else None
    try:
        result = viewer.get_xas(info, xrf_roi=xrf_roi, energy_roi=energy_roi,
                                map_roi=map_roi,
                                bins=min(bins, viewer.MAX_GRID_BINS), bg=bg,
                                shift_dets=shift_dets,
                                fractional=bool(frac),
                                shift_offset=soff, slip=slp,
                                baseline_n=bl)
    except viewer.UnsupportedScan as exc:
        raise HTTPException(422, str(exc)) from exc
    hit = viewer.cached_grid(result, grid_key)
    if hit is None:
        raise HTTPException(404, f"no summary data for {det} in this window")
    grid, extent = hit
    extra = {"Detector": det, "Xrf-Roi": json.dumps(list(xrf_roi))}
    if det in result["calibration"]:
        extra["Channels"] = json.dumps(result["calibration"][det]["channels"])
    rr = (result.get("shift") or {}).get(grid_key)
    if rr:
        extra["Shift"] = json.dumps(_shift_summary(rr))
    return _binary_grid(grid, extent, extra)


# --------------------------------------------------------------------------- #
# normalization & standards pages
# --------------------------------------------------------------------------- #

@app.get("/normalization/{project}", include_in_schema=False)
def normalization_page(project: str):
    _check_project(project)
    return FileResponse(os.path.join(STATIC_DIR, "normalization.html"),
                        headers={"Cache-Control": "no-store"})


@app.get("/standards/{project}", include_in_schema=False)
def standards_page(project: str):
    _check_project(project)
    return FileResponse(os.path.join(STATIC_DIR, "standards.html"),
                        headers={"Cache-Control": "no-store"})


@app.get("/project/{name}", include_in_schema=False)
def project_page(name: str):
    _check_project(name)
    return FileResponse(os.path.join(STATIC_DIR, "project.html"),
                        headers={"Cache-Control": "no-store"})


@app.get("/settings", include_in_schema=False)
def settings_page():
    """Instance settings (UI_PLAN.md phase 4): data directory, versions,
    diagnostics. No scope guard - the page itself serves no project data."""
    return FileResponse(os.path.join(STATIC_DIR, "settings.html"),
                        headers={"Cache-Control": "no-store"})


@app.get("/api/normalization/{project}/census")
def api_norm_census(project: str):
    """Scan table of a project with reference classification and cached I0 verdicts."""
    _check_project(project)
    try:
        return normalization.census(STATE["db"], project)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/normalization/{project}/analyze/{scan_id}")
def api_norm_analyze(project: str, scan_id: int, force: int = 0):
    """Run the I0 extraction + quality verdict for one stack scan (cached)."""
    _check_project(project)
    _check_scan(scan_id)
    try:
        return normalization.analyze_scan(STATE["db"], STATE["data_root"], scan_id,
                                          force=bool(force))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/normalization/{project}/analysis")
def api_norm_analysis(project: str):
    """Cached analyses (verdicts + I0 traces) of a project."""
    _check_project(project)
    try:
        return normalization.analysis(STATE["db"], project)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/normalization/{project}/references")
def api_norm_references(project: str,
                        pairing_limit: int = Query(25, ge=1, le=500)):
    """Reference-classified scans (BN / PD / carbon tape) with candidate
    target pairings: time offsets and energy-coverage overlap. Each pairing
    carries the full candidate count plus the ``pairing_limit`` nearest-in-
    time candidates (the page shows 25; shipping all of them once made the
    boot payload 3 MiB on big projects)."""
    _check_project(project)
    try:
        return normalization.references(STATE["db"], project,
                                        pairing_limit=pairing_limit)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.put("/api/normalization/{project}/classify/{scan_id}")
def api_norm_classify(project: str, scan_id: int, body: dict):
    """Persist the user's edge/role override for one scan.

    Body: {"edge": "<label>"|null, "role": "standard"|"sample"|null};
    null clears back to the inference, omitted fields stay untouched.
    """
    _check_project(project)
    _check_scan(scan_id)
    try:
        return normalization.set_class(STATE["db"], scan_id, body or {})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/normalization/channels/{scan_id}")
def api_norm_channels(scan_id: int):
    """MCC per-channel diagnosis for confirming the photodiode wiring of a scan."""
    _check_scan(scan_id)
    try:
        return normalization.channel_report(STATE["db"], STATE["data_root"], scan_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/normalization/{project}/defaults")
def api_norm_defaults_get(project: str):
    _check_project(project)
    try:
        return normalization.get_defaults(STATE["db"], project)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.put("/api/normalization/{project}/defaults")
def api_norm_defaults_put(project: str, body: dict):
    """Persist the user's normalization choices as the project default
    (NORMALIZATION_PLAN.md §9: overrides persist unless changed per scan)."""
    _check_project(project)
    try:
        return normalization.put_defaults(STATE["db"], project, body or {})
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/normalization/{project}/extract/{scan_id}")
def api_norm_extract(project: str, scan_id: int, body: dict):
    """Compute F(E) for one scan under a method (preview; nothing written)."""
    _check_project(project)
    _check_scan(scan_id)
    try:
        return normalization.extract(STATE["db"], STATE["data_root"], scan_id, body or {})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/normalization/{project}/commit/{scan_id}")
def api_norm_commit(project: str, scan_id: int, body: dict):
    """Write the F(E) product to preprocessed/normalization/ and mark the
    registry row committed."""
    _check_project(project)
    _check_scan(scan_id)
    try:
        return normalization.commit(STATE["db"], STATE["data_root"], scan_id, body or {})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/normalization/{project}/batch_coverage")
def api_norm_batch_coverage(project: str, body: dict):
    """Coverage-only batch pass (P4b): one flux source across the project's
    stacks - per-scan coverage / gaps / skips, writes nothing.

    Body: {"source": "inline:<channel 1-8>" | "offline:<entry id>",
    "edges": [labels] (omit = all stacks)}. Replaces the old committing
    batch pass: since auto-resolution was retired a committed product no
    longer applies by itself, so a pass that wrote them would mislead.
    """
    _check_project(project)
    try:
        return normalization.batch_coverage(STATE["db"], STATE["data_root"],
                                            project, body or {})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.delete("/api/normalization/{scan_id}")
def api_norm_remove(scan_id: int):
    """Remove the committed product (registry row kept as status=removed)."""
    _check_scan(scan_id)
    try:
        return normalization.remove_product(STATE["db"], scan_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


# --------------------------------------------------------------------------- #
# off-line I0: approved flux references shared across projects
# --------------------------------------------------------------------------- #

@app.get("/api/offline_i0")
def api_offline_list(project: str = ""):
    """Approved off-line I0 entries - the off-line dropdown's source list.

    ``project`` marks that project's own entries (listed first). Coverage
    and gap counts only, never the curve itself: the curve arrives via
    /flux ``source=offline:<id>``.
    """
    if project:
        _check_project(project)
    con = db()
    try:
        visible = _scope().visible_names(con)
    finally:
        con.close()
    try:
        return normalization.list_offline(STATE["db"], project=project or None,
                                          visible=visible)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/dataset/{scan_id}/offline_i0")
def api_offline_create(scan_id: int, body: dict):
    """Build + approve one off-line I0 from the scan's own trace.

    Body: {"name": str (optional - defaults to "<scan> <preset>"),
    "creator": str (browser-set display name),
    "trace": {"kind": "i0"|"mcc"|"sdd_roi", "channel": int, "detector": str,
              "roi_ev": [lo, hi], "bg": int},
    "conversion": {"preset": "as_is"|"bn_bpfy"|"pd_responsivity"}}.
    Saving IS the approval: the curve is immutable from here on.
    """
    try:
        row = _scan_row(scan_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    _check_scan(scan_id)   # 404 (never 403) when out of scope
    if row.get("kind") == "nxs":
        raise HTTPException(
            422, "off-line I0 is not available for gen1/2 .nxs scans yet "
                 "(GEN12_PLAN.md)")
    try:
        return normalization.create_offline_i0(STATE["db"], STATE["data_root"],
                                               scan_id, body or {})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.patch("/api/offline_i0/{entry_id}")
def api_offline_rename(entry_id: int, body: dict):
    """Rename an off-line I0 entry (creator-only; the curve is immutable)."""
    body = body or {}
    try:
        return normalization.rename_offline_i0(STATE["db"], entry_id,
                                               body.get("creator"),
                                               body.get("name"))
    except normalization.CreatorMismatch as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.delete("/api/offline_i0/{entry_id}")
def api_offline_delete(entry_id: int, creator: str = ""):
    """Remove an off-line I0 entry (creator-only). Dependents - committed
    normalizations referencing offline:<id> - are reported, never blocked:
    their curves are immutable history."""
    try:
        return normalization.delete_offline_i0(STATE["db"], entry_id, creator)
    except normalization.CreatorMismatch as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/standards")
def api_standards():
    """Every standard-role scan across all projects (scope-filtered): the
    Standards page's lists. The page splits entries into this
    project / other projects client-side, so the endpoint returns one flat
    list with each entry's ``project`` on it."""
    con = db()
    try:
        visible = _scope().visible_names(con)
    finally:
        con.close()
    try:
        return normalization.standards_catalog(STATE["db"], visible=visible)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc


@app.get("/api/offline_i0/registry")
def api_offline_registry(project: str = ""):
    """Approved off-line I0 entries - the Normalization page's lists.

    Approved entries are the live sources, saved that way from the Dataset
    page's Create off-line I0 popup. Legacy migrated rows are retired:
    never served here (nor anywhere) any more."""
    if project:
        _check_project(project)
    con = db()
    try:
        visible = _scope().visible_names(con)
    finally:
        con.close()
    try:
        return normalization.offline_registry(STATE["db"],
                                              project=project or None,
                                              visible=visible)
    except (sqlite3.Error, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc





@app.get("/api/dataset/{scan_id}/flux")
def api_dataset_flux(scan_id: int, method: str = "", source: str = ""):
    """The flux curve the Dataset page should use for this scan.

    ``source`` (the unified three-mode source): ``inline:<channel>`` - one
    inline MCC channel (1-based) as charge nC with that channel's amplifier
    gain - ``offline:<entry_id>`` - an approved off-line I0 entry - or
    ``mon:<name>`` - for gen1/2 ``.nxs`` scans, one of the file's own
    in-line analog monitor channels (i0/pd/tey, gen1 io_r/pd1_r/tey_r,
    aux*), used exactly as written; for a synthesized group, one of the
    group's own monitor counters (its members' analog channels pooled per
    point onto the bin grid), used exactly as pooled.

    Old explicit ``method=`` values (``i0_inline`` / ``bn_bpfy`` /
    ``pd_axuv100``) keep computing that curve with the saved project
    parameters (never commits), so shared ``?flux=<method>`` links keep
    resolving. Auto resolution is retired (phase 4): with neither
    ``source`` nor an explicit method nothing is applied - the response
    carries ``source: "none"`` and a hint until a source is chosen.
    """
    try:
        row = _scan_row(scan_id)
    except ValueError:
        if scan_id >= 0:
            raise HTTPException(404, f"scan {scan_id} not found")
        # a synthesized group (G5b virtual scan): no catalogue row - the
        # group table is its catalogue; _virtual_scan_path 404s an unknown
        # group and checks the scope
        row, _path = _virtual_scan_path(scan_id)
    else:
        _check_scan(scan_id)   # 404 (never 403) when out of scope
    if (source or (method and method != "auto")) \
            and not source.startswith("mon:"):
        # the MCC/off-line flux paths are gen3 machinery; a gen1/2 scan's
        # in-line analog channels are its own file monitors, served as
        # mon:<name> (the scientist, 2026-12-27 - values as written, the
        # raw-vs-processed question of GEN12_PLAN.md §4 Q1 stays the
        # archive's, not a blocker). A synthesized group's in-line channels
        # are the group's own monitor counters (its members' analog
        # channels pooled per point), served the same way.
        if scan_id < 0:
            raise HTTPException(
                422, "MCC channels, legacy flux methods and off-line I0 "
                     "entries are gen3 machinery; a synthesized group "
                     "normalizes with its own synthesized monitors (In-line "
                     "dropdown, mon:<name>) instead")
        if row.get("kind") == "nxs":
            raise HTTPException(
                422, "MCC channels and legacy flux methods are gen3 "
                     "machinery; for a gen1/2 .nxs scan choose one of the "
                     "file's own in-line monitors (In-line dropdown, "
                     "mon:<name>) instead")
    if source:
        return _flux_from_source(scan_id, source)
    if not method or method == "auto":
        # auto resolution is retired (phase 4): nothing is applied until a
        # source is chosen. The committed-product / project-default /
        # verdict-recommendation fallbacks are gone. Old explicit
        # ?flux=<method> links keep computing below.
        return {"scan_id": scan_id, "source": "none", "product": None,
                "verdict": _cached_verdict(scan_id),
                "hint": "no flux source selected - choose an In-line channel "
                        "or an Off-line I0 entry"}
    project = row["project"]
    defaults = normalization.get_defaults(STATE["db"], project).get("params") or {}
    params = dict(defaults.get(method.split("_")[0] if method.startswith(("bn", "pd"))
                               else method, {}) or {})
    params.setdefault("method", method)
    if method == "bn_bpfy" and not params.get("reference_scan_id"):
        bn = defaults.get("bn") or {}
        params["reference_scan_id"] = bn.get("reference_scan_id")
        params.setdefault("detector", bn.get("detector"))
        params.setdefault("roi_ev", bn.get("roi_ev"))
    if method == "pd_axuv100" and params.get("channel") is None:
        params["channel"] = (defaults.get("pd") or {}).get("channel", 4)
    try:
        curve = normalization.extract(STATE["db"], STATE["data_root"], scan_id, params)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"scan_id": scan_id, "source": "computed", "product": None,
            "verdict": _cached_verdict(scan_id), **curve}


def _flux_from_source(scan_id: int, source: str) -> dict:
    """Resolve the unified flux source: ``inline:<channel>``,
    ``offline:<entry_id>`` or ``mon:<name>``.

    inline: one inline MCC channel of the scan itself (1-based), charge nC
    with that channel's amplifier gain - I0 amp on the resolved I0 column,
    TEY amp on the standard TEY column, PD elsewhere. offline: an approved
    off-line I0 entry's immutable curve, gaps included (partial coverage is
    shown, never filled). mon: a gen1/2 .nxs scan's own in-line analog
    monitor (i0/pd/tey, gen1 io_r/pd1_r/tey_r, aux*), on the file's en
    axis and exactly as written; a synthesized group's own monitor
    counters (its members' analog channels pooled per point onto the bin
    grid) and exactly as pooled.
    """
    if source.startswith("inline:"):
        try:
            channel = int(source.split(":", 1)[1])
        except ValueError:
            raise HTTPException(422, f"bad flux source {source!r} "
                                     "(expected inline:<channel 1-8>)") from None
        if not 1 <= channel <= 8:
            raise HTTPException(422, f"bad flux source {source!r} "
                                     "(expected inline:<channel 1-8>)")
        try:
            curve = normalization.inline_channel_curve(
                STATE["db"], STATE["data_root"], scan_id, channel)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        arr = np.asarray(curve.flux, float)
        return {"scan_id": scan_id, "source": source, "method": curve.method,
                "energies": curve.energies.tolist(),
                "flux": [None if np.isnan(v) else float(v) for v in arr],
                "n_nan": int(np.isnan(arr).sum()), "meta": curve.meta,
                "warnings": [], "product": None,
                "verdict": _cached_verdict(scan_id)}
    if source.startswith("offline:"):
        try:
            entry_id = int(source.split(":", 1)[1])
        except ValueError:
            raise HTTPException(422, f"bad flux source {source!r} "
                                     "(expected offline:<entry id>)") from None
        got = normalization.get_offline_entry(STATE["db"], entry_id)
        if got is None or got["status"] != "approved":
            raise HTTPException(404, f"offline I0 entry {entry_id} not found")
        curve = got["curve"]
        if not curve or not curve.get("energies"):
            raise HTTPException(422, f"curve file for offline I0 entry "
                                     f"{entry_id} is unreadable")
        flux_list = curve.get("flux") or []
        n_nan = sum(1 for v in flux_list if v is None)
        warnings = []
        if n_nan:
            warnings.append(f"{n_nan} of {len(flux_list)} energies lie "
                            "outside the entry's coverage - normalization "
                            "uses the covered subset")
        return {"scan_id": scan_id, "source": source, "method": "offline_i0",
                "entry_id": entry_id, "entry_name": got["name"],
                "entry_project": got["project"],
                "energies": curve["energies"], "flux": flux_list,
                "n_nan": n_nan, "meta": curve.get("meta") or {},
                "warnings": warnings, "product": None,
                "verdict": _cached_verdict(scan_id)}
    if source.startswith("mon:"):
        # a gen1/2 .nxs scan's own in-line analog monitor, exactly as
        # written on the file's en axis (no gain, no rescaling); a
        # synthesized group's own monitor counters (its members' analog
        # channels pooled per point onto the bin grid), exactly as pooled
        name = source.split(":", 1)[1].strip()
        if not name:
            raise HTTPException(422, f"bad flux source {source!r} "
                                     "(expected mon:<monitor name>)")
        info = _info_or_400(scan_id)
        src_kind = getattr(info, "source", "gen3")
        if src_kind == "sample":
            _, stack = _virtual_store(scan_id)
            if name not in stack.mon_names:
                raise HTTPException(
                    422, f"the group has no monitor {name!r} - available: "
                         + (", ".join(stack.mon_names) or "none"))
            arr = np.asarray(stack.read_mon(name), float)
            return {"scan_id": scan_id, "source": source,
                    "method": f"mon_{name}",
                    "energies": [float(e) for e in stack.centers],
                    "flux": _numlist(arr),
                    "n_nan": int(np.isnan(arr).sum()),
                    "meta": {"monitor": name, "synthesized": True,
                             "note": "the group's monitor counters pooled "
                                     "per point over the member scans"},
                    "warnings": [], "product": None,
                    "verdict": _cached_verdict(scan_id)}
        if src_kind != "nxs":
            raise HTTPException(
                422, "mon: sources name a gen1/2 scan's or group's own "
                     "monitor channels - this scan has none (gen3 scans "
                     "normalize with inline:<MCC channel> or an off-line "
                     "I0 entry)")
        try:
            en, vals = viewer.nxs_monitor_curve(info, name)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
        arr = np.asarray(vals, float)
        return {"scan_id": scan_id, "source": source,
                "method": f"mon_{name}",
                "energies": [float(e) for e in en],
                "flux": _numlist(arr),
                "n_nan": int(np.isnan(arr).sum()),
                "meta": {"monitor": name, "as_written": True,
                         "note": "values exactly as recorded in the "
                                 "file's own monitor channel"},
                "warnings": [], "product": None,
                "verdict": _cached_verdict(scan_id)}
    raise HTTPException(422, f"unknown flux source {source!r} "
                             "(inline:<channel>, offline:<id> or mon:<name>)")


def _project_products(scan_id: int) -> list:
    """The scan's project's committed flux products, named
    ``<scan name>_<method>``, for the "no flux data" banner."""
    try:
        project = _scan_row(scan_id)["project"]
        rows = normalization.committed_products(STATE["db"], project)
    except (ValueError, sqlite3.Error):
        return []
    return [{"scan_id": r["scan_id"], "name": f"{r['name']}_{r['method']}",
             "method": r["method"], "ref_scan_id": r["ref_scan_id"]}
            for r in rows if r["method"] != "i0_inline"]


@app.get("/api/dataset/{scan_id}/normstatus")
def api_dataset_normstatus(scan_id: int):
    """Cheap flux-status probe for the Dataset page (header chip + banner).

    Reports the committed product (method + reference scan) or the reason
    there is none yet. Never computes a curve - use /flux for that.
    """
    try:
        _scan_row(scan_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    _check_scan(scan_id)   # 404 (never 403) when out of scope
    try:
        product = normalization.get_product(STATE["db"], scan_id)
    except sqlite3.OperationalError:
        product = None     # catalogue without a normalization table yet
    if product and product.get("product"):
        return {"scan_id": scan_id, "source": "committed",
                "method": product["method"],
                "ref_scan_id": product["ref_scan_id"],
                "project_products": _project_products(scan_id),
                "verdict": product.get("verdict")}
    verdict = _cached_verdict(scan_id)
    return {"scan_id": scan_id, "source": "none", "method": None,
            "ref_scan_id": None, "verdict": verdict,
            "project_products": _project_products(scan_id),
            "hint": "no committed product; I0 verdict is "
                    f"{verdict or 'unanalyzed'} - choose a method "
                    "on the Normalization page or in the selector"}


def _scan_row(scan_id: int) -> dict:
    con = sqlite3.connect(f"file:{STATE['db']}?mode=ro", uri=True,
                          timeout=30.0)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        raise ValueError(f"scan {scan_id} not found")
    return dict(row)


def _cached_verdict(scan_id: int) -> str | None:
    con = sqlite3.connect(f"file:{STATE['db']}?mode=ro", uri=True,
                          timeout=30.0)
    try:
        row = con.execute("SELECT verdict FROM normalization WHERE scan_id = ?",
                          (scan_id,)).fetchone()
    except sqlite3.OperationalError:
        return None   # catalogue without a normalization table yet
    finally:
        con.close()
    return row[0] if row else None


def _numlist(arr) -> list:
    """Floats with the non-finite values as None - JSON has no NaN, and a
    flux gap must render as a plot gap, not a serialisation error."""
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(arr, float)]


#: the gen1/2 monitor channels that ride the XAS panel's monitor strip -
#: and so the normalized view's strip: the six XAS counters, the same line
#: synthesis draws (nxssample._MONS); engineering telemetry (aux/temp/
#: clock) stays out. tests/test_nxsmon.py guards the equality.
_XAS_MONS = ("i0", "io_r", "tey", "tey_r", "pd", "pd1_r")


@app.get("/api/dataset/{scan_id}/xasnorm")
def api_dataset_xasnorm(scan_id: int, method: str = "", source: str = "",
                        xlo: float = -1.0, xhi: float = -1.0,
                        mroi: str = "", mpoly: str = "", eroi: str = "",
                        bins: int = 256, bg: int = 0, inverse: int = 0):
    """Edge scans normalized for the Dataset page: flux-divided XAS series
    (per detector) plus the edge-step-normalised unitless spectra
    (pre-edge 0, post-edge 1) when the scan has a monotonic edge.

    ``mroi`` / ``mpoly`` restrict the summed pixels to that map region,
    exactly like /xas - the normalized view must follow the lasso/rectangle
    selection on the map.

    ``inverse=1`` (the IPFY checkbox) inverts the raw detector sums
    (1/x, non-positive counts become gaps) *before* the flux division and
    the edge step, so the normalized view shows normalize(1/x) and not
    normalize(x); the edge step of an inverted edge scan is negative and
    falls back to flux-divided with the usual note. MCC channels are not
    inverted - IPFY is about the SDD detectors.

    Uses the same flux curve as /flux (unified ``source=`` or the old
    ``method=``); the math stays in sgmcore.flux. Sources that may have
    partial coverage (inline:<channel>, offline:<id>, mon:<name>) normalise
    the covered subset - gaps come back null and ``coverage_warnings``
    reports edge windows reaching past the flux coverage; committed/computed
    curves keep the full-coverage contract (422 otherwise). For gen1/2
    .nxs scans ``mon:<name>`` is the only source: the file's own in-line
    analog monitors, exactly as written - and since a monitor already
    rides the scan's measured en axis, it divides index-aligned, never
    interpolated. A synthesized group normalizes the same way with its own
    monitor counters (``mon:<name>``, pooled per point over the members);
    the group's monitors also ride back as ``mon_flux``/``mon_edge`` -
    the normalized view's strip, the analogue of gen3's mcc_flux/mcc_edge.
    """
    info = _info_or_400(scan_id)
    # gen1/2: the file's own monitors are the inline channels (mon:<name>,
    # as written); the MCC/off-line/legacy paths stay gen3-only
    if getattr(info, "source", "gen3") == "nxs" \
            and not source.startswith("mon:"):
        _nxs_unsupported(
            info, "normalized XAS from MCC or off-line sources",
            "a gen1/2 scan normalizes with the file's own in-line "
            "monitors (the In-line dropdown) instead - MCC channels and "
            "legacy flux methods are gen3 machinery")
    is_sample = getattr(info, "source", "gen3") == "sample"
    if is_sample and getattr(info, "mesh", None):
        raise HTTPException(
            422, "this group is a 2D energy x gap mesh - there is no XAS "
                 "curve to normalize (its map is the view)")
    if info.kind != "stack":
        raise HTTPException(409, "normalized XAS requires a stack")
    xrf_roi = (xlo, xhi) if xhi > xlo > -1.0 else viewer.DEFAULT_XRF_ROI
    flux_resp = api_dataset_flux(scan_id, method=method, source=source)
    if flux_resp.get("source") == "none":
        raise HTTPException(409, flux_resp.get("hint", "no flux curve available"))
    energies = flux_resp["energies"]
    flux_arr = np.array([np.nan if v is None else float(v)
                         for v in flux_resp["flux"]], float)
    bad = ~np.isfinite(flux_arr) | (flux_arr <= 0)
    # a monitor as written can hold zeros/gaps like any partial source
    gap_ok = str(flux_resp.get("source", "")).startswith(
        ("inline:", "offline:", "mon:"))
    if np.any(bad) and not gap_ok:
        raise HTTPException(422, "flux curve has non-positive or missing values")
    if bad.all():
        raise HTTPException(422, "flux curve has no usable energies")
    if is_sample:
        # G5: the group's XAS contract is get_sample_xas's - bin-centre
        # energies, member-pooled ROI sums, the group's monitor counters.
        # The spatial machinery has nothing to bite on and refuses
        # honestly, exactly like the raw /xas endpoint does
        if _parse_roi(mroi) or _parse_poly(mpoly) or _parse_eroi(eroi) \
                is not None:
            raise HTTPException(
                422, "the synthesized group's XAS curve sums every member "
                     "over every bin - no map region or Σ-window summary "
                     "to restrict (use the XRF panel's Σ energy window "
                     "for that)")
        _, stack = _virtual_store(scan_id)
        try:
            result = viewer.get_sample_xas(info, stack, xrf_roi=xrf_roi,
                                           bg=bg)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
    else:
        try:
            result = viewer.get_xas(info, xrf_roi=xrf_roi,
                                    map_roi=_parse_roi(mroi),
                                    map_poly=_parse_poly(mpoly),
                                    energy_roi=_parse_eroi(eroi),
                                    bins=min(bins, viewer.MAX_GRID_BINS),
                                    bg=bg)
        except viewer.UnsupportedScan as exc:
            raise HTTPException(422, str(exc)) from exc
    xas_e = np.asarray(result["energies"], float)
    # flux on the XAS grid. A mon: curve already rides the very axis the
    # XAS energies come from - the gen1/2 file's measured en axis, a
    # synthesized group's bin-centre grid - so its values are
    # index-aligned with xas_e and divide exactly as written: no
    # interpolation. (The measured en axis carries encoder jitter -
    # inversions are normal - and np.interp's sorted-grid assumption
    # would mis-bracket it and invent gaps; one scan grew 326 of
    # them.) Any other source's curve lives on its own grid: linear
    # interpolation, on the energy-sorted copy so jitter there cannot
    # poison the brackets either.
    from sgmcore import flux as _flux
    fe = np.asarray(energies, float)
    if str(flux_resp.get("source", "")).startswith("mon:") \
            and fe.size >= xas_e.size \
            and np.allclose(fe[:xas_e.size], xas_e, rtol=0.0, atol=1e-6):
        f_on_xas = flux_arr[:xas_e.size]
    else:
        order = np.argsort(fe, kind="stable")
        f_on_xas = _flux.resample_flux(
            _flux.FluxCurve(fe[order], flux_arr[order],
                            flux_resp.get("method", "?")), xas_e)
    cov = np.isfinite(f_on_xas) & (f_on_xas > 0)
    if not cov.any():
        raise HTTPException(422,
                            "flux curve does not overlap the scan's energies")
    out = {"scan_id": scan_id, "energies": xas_e.tolist(),
           "flux": _numlist(f_on_xas),
           "method": flux_resp.get("method"), "source": flux_resp.get("source"),
           "ref_scan_id": flux_resp.get("ref_scan_id"),
           "flux_method_meta": (flux_resp.get("product") or {}).get("provenance", {}).get("extract_meta")
           if flux_resp.get("source") == "committed" else flux_resp.get("meta"),
           "intensity_flux": {}, "intensity_edge": {}, "edge_step": {}}
    span = float(xas_e.max() - xas_e.min()) if len(xas_e) else 0.0
    edge_w = max(min(0.05 * span, 6.0), 1.0) if span else 1.0
    pre_ev = [float(xas_e.min()), float(xas_e.min()) + edge_w] if len(xas_e) else None
    post_ev = [float(xas_e.max()) - edge_w, float(xas_e.max())] if len(xas_e) else None

    def _divided(series):
        """series / F(E) on the covered subset; gaps stay NaN."""
        s = np.asarray(series, float)
        div = np.full(s.shape, np.nan)
        div[cov] = s[cov] / f_on_xas[cov]
        return div

    def _edge_step(div):
        """(unitless array on the XAS grid, note or None). The step is
        computed on the covered subset, so pre/post windows reaching past
        the flux coverage raise the usual note instead of poisoning the
        window means with NaN."""
        if not (pre_ev and post_ev) or not cov.any():
            return None, None
        try:
            mu = _flux.edge_step_norm(xas_e[cov], div[cov],
                                      tuple(pre_ev), tuple(post_ev))
        except ValueError as exc:
            return None, str(exc)
        arr = np.full(xas_e.shape, np.nan)
        arr[cov] = mu
        return arr, None

    for det, series in result["intensities"].items():
        # IPFY: invert the raw sums before any normalization - the curve the
        # view draws is then normalize(1/x), never 1/(normalize(x))
        if inverse:
            series = _flux.invert_signal(series)
        div = _divided(series)
        out["intensity_flux"][det] = _numlist(div)
        arr, note = _edge_step(div)
        if arr is not None:
            out["intensity_edge"][det] = _numlist(arr)
        if note:
            out["edge_step"][det] = note
    # MCC channels get the same treatment as the detectors: flux-divided,
    # then edge-step normalised on the same pre/post windows. I0 divides
    # itself out of a flux derived from its own scan and reads ~1 flat;
    # against a reference product it shows this scan's beam relative to the
    # reference. Channels without a monotonic edge fall back to
    # flux-divided (same rule as the detectors).
    out["mcc_flux"], out["mcc_edge"] = {}, {}
    mcc_rows = result.get("mcc_cols") or []   # per energy: per-channel mean
    for c in range(len(mcc_rows[0]) if mcc_rows else 0):
        div = _divided([row[c] for row in mcc_rows])
        out["mcc_flux"][c] = _numlist(div)
        arr, _note = _edge_step(div)
        if arr is not None:
            out["mcc_edge"][c] = _numlist(arr)
    # a synthesized group's monitor counters get the same treatment as
    # gen3's MCC channels - flux-divided, then edge-step normalised on
    # the same pre/post windows where a monotonic edge exists. Keyed by
    # monitor name (the raw view's monitors contract), so the normalized
    # view's monitor strip shows the group's I0/TEY/PD divided by the
    # chosen source. Not IPFY-inverted - like the MCC channels, IPFY is
    # about the SDD detectors. Bins no member measured stay gaps.
    out["mon_flux"], out["mon_edge"] = {}, {}
    for m, series in (result.get("monitors") or {}).items():
        if m not in _XAS_MONS:
            # engineering telemetry (aux/temp/clock) rides the raw view's
            # strip but is not a flux-like counter: the normalized strip
            # draws the same six XAS counters synthesis draws
            continue
        div = _divided(series)
        out["mon_flux"][m] = _numlist(div)
        arr, _note = _edge_step(div)
        if arr is not None:
            out["mon_edge"][m] = _numlist(arr)
    out["edge_step_windows"] = {"pre_ev": pre_ev, "post_ev": post_ev} if pre_ev else None
    # coverage warnings: an edge window reaching past the flux coverage
    # anchors the step on fewer energies than the window suggests
    cov_warn = []
    if pre_ev and post_ev and len(xas_e):
        pm = (xas_e >= pre_ev[0]) & (xas_e <= pre_ev[1])
        qm = (xas_e >= post_ev[0]) & (xas_e <= post_ev[1])
        if pm.size and not cov[pm].all():
            cov_warn.append("pre-edge window extends beyond flux coverage")
        if qm.size and not cov[qm].all():
            cov_warn.append("post-edge window extends beyond flux coverage")
    out["coverage_warnings"] = cov_warn
    return out



# --------------------------------------------------------------------------- #
# static UI
# --------------------------------------------------------------------------- #

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class _RevalidateStatic(StaticFiles):
    """Static assets with Cache-Control: no-cache: the browser must
    revalidate on every load (etag makes the round trip a cheap 304), so
    a deploy reaches users on a plain reload instead of a stale cached
    copy of main.js / app.js."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"),
                        headers={"Cache-Control": "no-store"})


app.mount("/static", _RevalidateStatic(directory=STATIC_DIR), name="static")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default=os.environ.get("SGM_INV_DB", scanner.DEFAULT_DB))
    ap.add_argument("--data-root", default=None,
                    help="data directory (default: $SGM_INV_DATA, then the "
                         "folder remembered by a previous user-mode session)")
    ap.add_argument("--mode", choices=access.MODES,
                    default=os.environ.get("SGM_INV_MODE", "user"),
                    help="user: only the data directory (laptop deployment, "
                         "the default); staff: whole catalogue (on-site "
                         "beamline deployment)")
    ap.add_argument("--layout",
                    choices=("auto", "beamline", "user", "generic"),
                    default="",
                    help="scanner layout for UI-triggered rescans "
                         "(default: auto for user mode, beamline for staff "
                         "mode)")
    args = ap.parse_args(argv)
    layout = args.layout or ("auto" if args.mode == "user" else "beamline")
    data_root = args.data_root or os.environ.get("SGM_INV_DATA") or ""
    if not data_root and args.mode == "user":
        # restore the folder chosen through the setup screen (phase 4)
        data_root = _load_datadir_state(args.db).get("data_root") or ""
    if not data_root:
        data_root = scanner.DEFAULT_DATA_ROOT
    if args.mode == "user" and not os.path.isdir(data_root):
        print(f"warning: user mode but data directory {data_root!r} does "
              f"not exist - the UI will ask for one", file=sys.stderr)
    if not os.path.exists(args.db):
        print(f"warning: catalogue {args.db} does not exist yet — "
              f"run 'python -m sgmviewer.scanner' first", file=sys.stderr)
    STATE["db"] = args.db
    STATE["data_root"] = data_root
    STATE["mode"] = args.mode
    STATE["layout"] = layout
    STATE["scope"] = access.Scope(args.mode, data_root)
    import uvicorn
    print(f"SGM inventory UI on http://{args.host}:{args.port}  "
          f"(mode: {args.mode}, layout: {layout}, db: {args.db})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())