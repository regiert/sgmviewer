"""Normalization server layer: I0 analysis over a project's scans.

Thin wrapper around the pure engine (``sgmcore.flux``): resolves catalogue
scan ids to on-disk directories, runs the I0 extraction and quality verdict,
and caches the result in the ``normalization`` table of the inventory DB.
No flux logic lives here - it all lives in sgmcore.flux so the batch
pipeline and the user-local package can call the same code.

The DB connection here is writable (unlike the read-only catalogue access in
web.py); beamline data directories are only ever read.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from datetime import datetime, timezone

import numpy as np

from sgmcore import config, flux, loader, standards

SCHEMA = """
CREATE TABLE IF NOT EXISTS normalization (
    scan_id      INTEGER PRIMARY KEY,
    method       TEXT,             -- i0_inline | bn_bpfy | pd_axuv100 | none (committed products)
    ref_scan_id  INTEGER,          -- reference scan for fallback methods
    product_path TEXT,             -- committed product file under preprocessed/normalization/
    verdict      TEXT,             -- good | contaminated | unverified (I0 analysis)
    status       TEXT,             -- analyzed | committed | removed
    meta         TEXT,             -- json: I0 trace + verdict + analysis parameters
    created_at   TEXT
);
CREATE INDEX IF NOT EXISTS normalization_status ON normalization(status);
CREATE TABLE IF NOT EXISTS project_defaults (
    project      TEXT PRIMARY KEY,
    params       TEXT,             -- json: {"method": ..., "bn": {...}, "pd": {...}}
    updated_at   TEXT
);
CREATE TABLE IF NOT EXISTS scan_class (
    scan_id      INTEGER PRIMARY KEY,
    edge         TEXT,             -- user override of the edge label (NULL = auto)
    role         TEXT,             -- user override of standard|sample (NULL = auto)
    i0_column    INTEGER,          -- user override: MCC column carrying I0 (0 = ch1)
    note         TEXT,
    updated_at   TEXT
);
CREATE TABLE IF NOT EXISTS edge_rules (
    project      TEXT,
    ev_min       REAL,
    ev_max       REAL,
    edge         TEXT,
    updated_at   TEXT,
    PRIMARY KEY (project, ev_min, ev_max)
);
CREATE TABLE IF NOT EXISTS offline_i0 (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT,             -- display name (creator can rename)
    project         TEXT,             -- owning project: its own entries list first
    source_scan_id  INTEGER,          -- scan the curve was built from
    source_name     TEXT,
    trace_kind      TEXT,             -- i0 | mcc | sdd_roi ('product': legacy migrated rows only)
    trace_meta      TEXT,             -- json: {"trace": spec}
    conversion      TEXT,             -- json: {"preset": as_is|bn_bpfy|pd_responsivity, ...}
    curve_path      TEXT,             -- immutable curve JSON next to the DB (offline_dir)
    creator         TEXT,             -- browser-set display name (rename/delete check)
    status          TEXT,             -- approved | removed (tombstone); legacy 'migrated' rows are retired
    created_at      TEXT
);
CREATE INDEX IF NOT EXISTS offline_i0_project ON offline_i0(project);
"""


def _connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path, timeout=30.0)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    _migrate(con)
    return con


def _migrate(con: sqlite3.Connection) -> None:
    """Add columns introduced after a DB was first created. CREATE TABLE IF
    NOT EXISTS never alters an existing table, so guard each addition; the
    scanner-only DBs may lack these tables entirely, hence the truthiness
    check on the column list."""
    cols = {r["name"] for r in con.execute("PRAGMA table_info(scan_class)")}
    if cols and "i0_column" not in cols:
        con.execute("ALTER TABLE scan_class ADD COLUMN i0_column INTEGER")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def scan_path(row: dict, data_root: str) -> str | None:
    """On-disk directory of a catalogue scan row (Gen 3 layout: raw/<day>/<name>)."""
    project, name = row["project"], row["name"]
    root = os.path.join(data_root, "projects", project, "raw")
    try:
        day = json.loads(row.get("signals") or "{}").get("day", "")
    except (ValueError, TypeError):
        day = ""
    for p in ([os.path.join(root, day, name)] if day else []) + [os.path.join(root, name)]:
        if os.path.isdir(p):
            return p
    return None


def census(db_path: str, project: str) -> dict:
    """Scan table of a project with reference classification, edge/role
    inference (+ any user overrides) and any cached I0 verdict."""
    project = project if project.startswith("prj") else "prj" + project
    con = _connect(db_path)
    try:
        rows = [dict(r) for r in con.execute(
            """SELECT s.id, s.project, s.name, s.kind, s.ts, s.bytes,
                      s.n_ev, s.ev_min, s.ev_max,
                      n.verdict, n.status AS norm_status, n.method, n.created_at,
                      c.edge AS user_edge, c.role AS user_role,
                      c.i0_column AS user_i0
               FROM scans s
               LEFT JOIN normalization n ON n.scan_id = s.id
               LEFT JOIN scan_class c ON c.scan_id = s.id
               WHERE s.project = ? ORDER BY s.ts""", (project,))]
        rules = {(r["ev_min"], r["ev_max"]): r["edge"] for r in con.execute(
            "SELECT ev_min, ev_max, edge FROM edge_rules WHERE project = ?",
            (project,))}
    finally:
        con.close()
    # how many scans share each energy range (for the "apply to all" hint)
    range_n: dict[tuple, int] = {}
    for r in rows:
        if r["ev_min"] is not None:
            key = (r["ev_min"], r["ev_max"])
            range_n[key] = range_n.get(key, 0) + 1
    for r in rows:
        r["ref_class"] = flux.classify_scan(_NameStub(r["name"]))
        r["analyzable"] = r["kind"] == "stack"
        # edge precedence: per-scan override > energy-range rule > inference
        guess = standards.guess_edge(r["name"], r["ev_min"], r["ev_max"])
        key = (r["ev_min"], r["ev_max"]) if r["ev_min"] is not None else None
        rule_edge = rules.get(key) if key else None
        r["range_n"] = range_n.get(key, 0) if key else 0
        if r["user_edge"]:
            r["edge"] = r["user_edge"]
            r["edge_confidence"] = "user"
        elif rule_edge:
            r["edge"] = rule_edge
            r["edge_confidence"] = "rule"
        else:
            r["edge"] = guess["edge"]
            r["edge_confidence"] = guess["confidence"]
        r["edge_candidates"] = guess["candidates"]
        r.pop("user_edge")
        # role: suggested standard/sample, user override wins
        role = standards.guess_role(r["name"])
        r["role"] = r["user_role"] or role["role"]
        r["role_overridden"] = bool(r["user_role"])
        r["role_basis"] = "user override" if r["user_role"] else role["basis"]
        r.pop("user_role")
        # I0 MCC column: per-scan user override, else the standard ch1
        r["i0_column"] = r.pop("user_i0") or 0
    n_refs = sum(1 for r in rows if r["ref_class"])
    n_good = sum(1 for r in rows if r["verdict"] == "good")
    n_bad = sum(1 for r in rows if r["verdict"] == "contaminated")
    return {"project": project, "n_scans": len(rows),
            "n_analyzed": sum(1 for r in rows if r["norm_status"]),
            "n_references": n_refs, "n_good": n_good, "n_contaminated": n_bad,
            "n_standards": sum(1 for r in rows if r["role"] == "standard"),
            "scans": rows}


def set_class(db_path: str, scan_id: int, body: dict) -> dict:
    """Persist the user's edge/role overrides for one scan (M3).

    Body fields: ``edge`` (string label, or null to clear back to the
    inference), ``role`` ("standard" | "sample", or null to clear), and
    ``apply_range`` (bool). With ``apply_range: true`` an edge choice
    becomes an energy-range rule for the whole project - every scan with
    the same (ev_min, ev_max) gets it, now and in future scans - and the
    per-scan override is removed so the rule is the single source.
    Omitted fields are left untouched. The inference itself is never
    written - stored rows only carry what the user changed.
    """
    if not ({"edge", "role", "i0_column"} & body.keys()):
        raise ValueError("body must carry at least one of: edge, role, i0_column")
    edge = body.get("edge")
    if edge is not None:
        edge = str(edge).strip()[:40] or None
    role = body.get("role")
    if role is not None:
        role = str(role).strip().lower()
        if role not in ("standard", "sample"):
            raise ValueError(f"role must be 'standard' or 'sample', got {role!r}")
        role = role or None
    i0_col = body.get("i0_column")
    if i0_col is not None:
        try:
            i0_col = int(i0_col)
        except (TypeError, ValueError):
            raise ValueError(
                f"i0_column must be an integer, got {body.get('i0_column')!r}") from None
        if not 0 <= i0_col <= 7:          # MCC frames have 8 columns (ch1-ch8)
            raise ValueError(f"i0_column must be 0-7, got {i0_col}")
    apply_range = bool(body.get("apply_range")) and "edge" in body
    con = _connect(db_path)
    try:
        row = con.execute("SELECT id, project, ev_min, ev_max FROM scans WHERE id = ?",
                          (scan_id,)).fetchone()
        if row is None:
            raise ValueError(f"scan {scan_id} not found")
        if apply_range:
            if row["ev_min"] is None:
                raise ValueError("scan has no energy range - nothing to apply to")
            if edge is None:
                con.execute("DELETE FROM edge_rules WHERE project = ? AND ev_min = ? "
                            "AND ev_max = ?", (row["project"], row["ev_min"], row["ev_max"]))
            else:
                con.execute(
                    """INSERT INTO edge_rules (project, ev_min, ev_max, edge, updated_at)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(project, ev_min, ev_max) DO UPDATE SET
                         edge = excluded.edge, updated_at = excluded.updated_at""",
                    (row["project"], row["ev_min"], row["ev_max"], edge, _now()))
            # the rule supersedes any per-scan edge override on this scan
            con.execute("UPDATE scan_class SET edge = NULL WHERE scan_id = ?", (scan_id,))
        # with apply_range the rule is the single source: never persist a
        # per-scan edge alongside it
        con.execute(
            """INSERT INTO scan_class (scan_id, edge, role, i0_column, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(scan_id) DO UPDATE SET
                 edge = COALESCE(excluded.edge, scan_class.edge),
                 role = COALESCE(excluded.role, scan_class.role),
                 i0_column = COALESCE(excluded.i0_column, scan_class.i0_column),
                 updated_at = excluded.updated_at""",
            (scan_id, None if apply_range else edge, role, i0_col, _now()))
        # explicit nulls must clear, not be ignored by COALESCE: handle by
        # rewriting the field the caller sent as null
        for field, val in (("edge", edge), ("role", role), ("i0_column", i0_col)):
            if val is None and field in body and not (field == "edge" and apply_range):
                con.execute(f"UPDATE scan_class SET {field} = NULL WHERE scan_id = ?",
                            (scan_id,))
        con.commit()
        out = con.execute(
            """SELECT edge, role, i0_column, updated_at
               FROM scan_class WHERE scan_id = ?""",
            (scan_id,)).fetchone()
    finally:
        con.close()
    return {"scan_id": scan_id,
            "edge": out["edge"] if out else None,
            "role": out["role"] if out else None,
            "i0_column": out["i0_column"] if out else None,
            "rule_applied": apply_range}


class _NameStub:
    """flux.classify_scan only needs .name."""
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name


def _json_safe(obj):
    """Recursively replace non-finite floats with None.

    Degenerate I0 traces produce NaN/Inf in the analysis payload (zero or
    missing charge, empty feature fits). Python's json happily caches such
    values as NaN tokens, but JSON has no NaN/Inf and FastAPI refuses to
    send them ("Out of range float values are not JSON compliant") - the
    analyze call failed on exactly this. None renders as a plot gap or a
    "?" in the page instead.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _verdict_payload(v: flux.Verdict) -> dict:
    return {"state": v.state, "reason": v.reason, "noise_rel": v.noise_rel,
            "edges_in_range": v.edges_in_range,
            "features": [{"kind": f.kind, "ev_center": f.ev_center,
                          "ev_range": list(f.ev_range), "amplitude": f.amplitude,
                          "sigma": f.sigma, "edge": f.edge} for f in v.features]}


def _cache_analysis(con, scan_id: int, verdict_state: str, meta: dict) -> None:
    """Cache one scan's analysis result.

    Re-analysis must never downgrade a committed product: it refreshes the
    verdict column, but a row that is 'committed' keeps its status, meta and
    created_at (commit provenance). The 2026-12-14 verdict re-run silently
    rewrote the committed 410265 row to 'analyzed' this way; found during
    the 2026-12-15 id repair, when the product file outlived its row.
    """
    prev = con.execute("SELECT status FROM normalization WHERE scan_id = ?",
                       (scan_id,)).fetchone()
    if prev is not None and prev[0] == "committed":
        con.execute("UPDATE normalization SET verdict = ? WHERE scan_id = ?",
                    (verdict_state, scan_id))
        return
    con.execute(
        """INSERT INTO normalization (scan_id, method, ref_scan_id, product_path,
                                      verdict, status, meta, created_at)
           VALUES (?, NULL, NULL, NULL, ?, 'analyzed', ?, ?)
           ON CONFLICT(scan_id) DO UPDATE SET
             verdict = excluded.verdict, status = excluded.status,
             meta = excluded.meta, created_at = excluded.created_at""",
        (scan_id, verdict_state, json.dumps(meta), _now()))


def analyze_scan(db_path: str, data_root: str, scan_id: int, *, force: bool = False) -> dict:
    """Run the I0 extraction + verdict for one stack scan and cache it.

    Returns the analysis payload; raises ValueError when the scan is missing,
    off-disk (Gen 1/2), or not a stack.
    """
    con = _connect(db_path)
    try:
        row = con.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if row is None:
            raise ValueError(f"scan {scan_id} not found")
        row = dict(row)
        cached = con.execute("SELECT meta FROM normalization WHERE scan_id = ?",
                             (scan_id,)).fetchone()
        if cached is not None and not force:
            meta = json.loads(cached["meta"])
            if meta.get("status") == "analyzed":
                # rows cached before _json_safe may still hold NaN tokens
                return _json_safe(meta)
        if row["kind"] != "stack":
            raise ValueError(f"scan {scan_id} is a '{row['kind']}', not a stack")
        path = scan_path(row, data_root)
        if path is None:
            raise ValueError(f"scan directory not found for {row['project']}/{row['name']}")
        scan = loader.load_scan(path)
        if scan is None:
            raise ValueError(f"cannot read HDF5 for {row['name']}")
        # the MCC column carrying I0: an explicit per-scan override wins;
        # otherwise the channel is detected from the scan's own frames (ch1
        # when it shows flux structure, else the best candidate - flagged for
        # user confirmation, never switched silently)
        ov = con.execute("SELECT i0_column FROM scan_class WHERE scan_id = ?",
                         (scan_id,)).fetchone()
        i0_ov = ov["i0_column"] if ov is not None else None
        trace = flux.scan_i0_auto(scan, i0_column=i0_ov)
        verdict = flux.i0_verdict(trace)
        meta = _json_safe({
            "scan_id": scan_id, "status": "analyzed", "method": None,
            "ref_scan_id": None, "i0_column": trace.column,
            "i0_detected": trace.column_detected,
            "i0_note": trace.column_note,
            "verdict": _verdict_payload(verdict),
            "energies": trace.energies.tolist(),
            "charge_nc": trace.charge_nc.tolist(),
            "amps": trace.amps.tolist(),
            "dwell_s": None if not np.isfinite(trace.dwell_s) else trace.dwell_s,
            "incomplete": trace.incomplete,
            "scan_name": scan.name, "ref_class": flux.classify_scan(scan),
            "engine": "sgmcore.flux", "created_at": _now(),
        })
        _cache_analysis(con, scan_id, verdict.state, meta)
        con.commit()
        return meta
    finally:
        con.close()


def analysis(db_path: str, project: str) -> dict:
    """Cached analyses of a project: verdicts + I0 traces, for the page."""
    project = _norm_project(project)
    con = _connect(db_path)
    try:
        rows = [dict(r) for r in con.execute(
            """SELECT n.scan_id, n.verdict, n.status, n.meta, n.created_at,
                      s.name, s.kind, s.ts, s.n_ev, s.ev_min, s.ev_max
               FROM normalization n JOIN scans s ON s.id = n.scan_id
               WHERE s.project = ? ORDER BY s.ts""", (project,))]
    finally:
        con.close()
    out = []
    for r in rows:
        # cached metas may predate _json_safe and hold NaN tokens
        meta = _json_safe(json.loads(r.pop("meta")))
        r["analysis"] = meta
        out.append(r)
    return {"project": project, "analyses": out}


def _norm_project(project: str) -> str:
    project = str(project or "")
    # a doubled prefix ("prjprjX") is always a caller accident (a page that
    # already has the prefix prepending it again) - collapse it rather than
    # serve an empty view of a project that cannot exist
    if project.startswith("prjprj"):
        project = project[3:]
    return project if project.startswith("prj") else "prj" + project


# --------------------------------------------------------------------------- #
# M2: reference discovery, F(E) extraction, committed products
# --------------------------------------------------------------------------- #

def _prod_dir(data_root: str, project: str) -> str:
    """The approved write area for normalization products: the project's
    preprocessed/normalization/ (sibling of raw/, same rule as the viewer's
    detector-status and fit sidecars)."""
    return os.path.join(data_root, "projects", _norm_project(project),
                        "preprocessed", "normalization")


def _load_scan(db_path: str, data_root: str, scan_id: int):
    con = _connect(db_path)
    try:
        row = con.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        raise ValueError(f"scan {scan_id} not found")
    row = dict(row)
    path = scan_path(row, data_root)
    if path is None:
        raise ValueError(f"scan directory not found for {row['project']}/{row['name']}")
    scan = loader.load_scan(path)
    if scan is None:
        raise ValueError(f"cannot read scan {scan_id}")
    return row, scan


def _dt_of(ts):
    try:
        return datetime.fromisoformat(ts)
    except (TypeError, ValueError):
        return None


# method -> reference class it needs (flux.classify_scan kinds)
_REF_KIND = {"bn_bpfy": "bn", "pd_axuv100": "pd"}
# methods that REQUIRE a reference scan and auto-resolve one when the caller
# did not name it (pd_axuv100 without a reference means "this scan's own PD
# channel" - a valid mode, so it is not in here)
_AUTO_REF = ("bn_bpfy",)


def _ref_candidates(db_path: str, kind: str) -> list[dict]:
    """All scans of one reference class (BN / PD), any project."""
    con = _connect(db_path)
    try:
        rows = [dict(r) for r in con.execute(
            "SELECT id, project, name, ts, ev_min, ev_max FROM scans "
            "WHERE ev_min IS NOT NULL")]
    finally:
        con.close()
    return [r for r in rows if flux.classify_scan(_NameStub(r["name"])) == kind]


def _covers(ref: dict, target: dict) -> bool:
    """True when the reference's energy range fully contains the target's.

    Extraction returns NaN outside the reference coverage and commit refuses
    those curves, so a reference that does not cover is not a reference.
    """
    return (ref["ev_min"] <= target["ev_min"]
            and ref["ev_max"] >= target["ev_max"])


def pick_reference(cands: list[dict], target: dict) -> dict | None:
    """Best reference for ``target`` from candidate scans (pure, no DB).

    Scientist policy (2026-12-14): a reference of the right class from the
    target's own project comes first; if the project has none (covering) it,
    the nearest-in-date scan from any project is used. Only scans whose
    energy range fully contains the target's qualify.
    """
    if target.get("ev_min") is None:
        return None
    tt = _dt_of(target.get("ts"))
    best, best_key = None, None
    for r in cands:
        if not _covers(r, target):
            continue
        rt = _dt_of(r.get("ts"))
        delta = abs((rt - tt).total_seconds()) / 3600.0 if rt and tt else 1e18
        tproj = target.get("project")
        key = (0 if tproj is not None and r["project"] == tproj else 1, delta)
        if best_key is None or key < best_key:
            best, best_key = r, key
    if best is None:
        return None
    rt = _dt_of(best.get("ts"))
    tproj = target.get("project")
    return {"scan_id": best["id"], "name": best["name"], "project": best["project"],
            "ts": best["ts"], "ev_min": best["ev_min"], "ev_max": best["ev_max"],
            "offset_h": ((rt - tt).total_seconds() / 3600.0 if rt and tt else None),
            "cross_project": tproj is not None and best["project"] != tproj}


def resolve_reference(db_path: str, target: dict, method: str) -> dict | None:
    """:func:`pick_reference` over the inventory's reference scans."""
    kind = _REF_KIND.get(method)
    if kind is None:
        return None
    return pick_reference(_ref_candidates(db_path, kind), target)


def references(db_path: str, project: str, pairing_limit: int | None = 25) -> dict:
    """Reference-classified scans of a project, paired with candidate targets.

    Pairing facts only (NORMALIZATION_PLAN.md §2.3): time offset (reference
    minus target, hours) and energy-coverage overlap. Validity in time is
    days-to-weeks and judged by the user with an optics attestation; the
    engine reports, the page asks.

    Each pairing entry is ``{"total": n, "candidates": [...]}`` - the
    candidates nearest in time first, trimmed to ``pairing_limit`` (the
    page shows 25 and nothing reads the tail; a 33-ref project with 564
    targets once shipped the full ~18k-entry matrix, 3 MiB, at page boot).
    ``pairing_limit=None`` keeps every candidate.

    ``fallback`` lists cross-project BN / photodiode scans for the classes
    the project does not have itself - the nearest-in-date one is what
    extraction and the batch pass use (scientist, 2026-12-14).
    """
    project = _norm_project(project)
    con = _connect(db_path)
    try:
        rows = [dict(r) for r in con.execute(
            """SELECT s.id, s.name, s.kind, s.ts, s.n_ev, s.ev_min, s.ev_max,
                      n.verdict, n.status AS norm_status
               FROM scans s LEFT JOIN normalization n ON n.scan_id = s.id
               WHERE s.project = ? ORDER BY s.ts""", (project,))]
    finally:
        con.close()
    for r in rows:
        r["ref_class"] = flux.classify_scan(_NameStub(r["name"]))
    refs = [r for r in rows if r["ref_class"]]
    targets = [r for r in rows if r["kind"] == "stack" and not r["ref_class"]]

    pairings = {}
    for ref in refs:
        rt = _dt_of(ref["ts"])
        cand = []
        for t in targets:
            tt = _dt_of(t["ts"])
            offset_h = ((rt - tt).total_seconds() / 3600.0
                        if rt and tt else None)
            overlap = None
            if ref["ev_min"] is not None and t["ev_min"] is not None:
                lo = max(ref["ev_min"], t["ev_min"])
                hi = min(ref["ev_max"], t["ev_max"])
                overlap = max(0.0, hi - lo)
            cand.append({"target_id": t["id"], "target_name": t["name"],
                         "target_ts": t["ts"], "offset_h": offset_h,
                         "overlap_ev": overlap, "verdict": t["verdict"]})
        cand.sort(key=lambda c: (abs(c["offset_h"])
                                 if c["offset_h"] is not None else 1e9))
        pairings[str(ref["id"])] = {
            "total": len(cand),
            "candidates": cand if pairing_limit is None else cand[:pairing_limit],
        }
    # cross-project fallbacks, only for classes the project lacks itself
    fallback = {}
    have = {r["ref_class"] for r in refs}
    for kind in ("bn", "pd"):
        if kind not in have:
            others = [r for r in _ref_candidates(db_path, kind)
                      if r["project"] != project]
            others.sort(key=lambda r: (r["project"], r["ts"] or ""))
            fallback[kind] = others
    return {"project": project, "references": refs, "pairings": pairings,
            "fallback": fallback}


def channel_report(db_path: str, data_root: str, scan_id: int) -> dict:
    """MCC per-channel diagnosis for confirming the photodiode wiring."""
    _row, scan = _load_scan(db_path, data_root, scan_id)
    return {"scan_id": scan_id, "channels": flux.flux_channel_report(scan)}


def get_defaults(db_path: str, project: str) -> dict:
    project = _norm_project(project)
    con = _connect(db_path)
    try:
        row = con.execute("SELECT params, updated_at FROM project_defaults "
                          "WHERE project = ?", (project,)).fetchone()
    finally:
        con.close()
    params = json.loads(row["params"]) if row and row["params"] else {}
    return {"project": project, "params": params,
            "updated_at": row["updated_at"] if row else None}


def put_defaults(db_path: str, project: str, params: dict) -> dict:
    project = _norm_project(project)
    con = _connect(db_path)
    try:
        con.execute(
            """INSERT INTO project_defaults (project, params, updated_at)
               VALUES (?, ?, ?)
               ON CONFLICT(project) DO UPDATE SET
                 params = excluded.params, updated_at = excluded.updated_at""",
            (project, json.dumps(params), _now()))
        con.commit()
    finally:
        con.close()
    return get_defaults(db_path, project)


def _extract_params(params: dict) -> dict:
    """Validate/normalise extraction params coming from the page."""
    method = (params.get("method") or "none").lower()
    if method not in ("i0_inline", "bn_bpfy", "pd_axuv100", "reference", "none"):
        raise ValueError(f"unknown method {method!r}")
    out = {"method": method,
           "reference_scan_id": params.get("reference_scan_id"),
           "detector": params.get("detector"),
           "bg": int(params.get("bg") or 0)}
    roi = params.get("roi_ev")
    if roi is not None:
        roi = [float(roi[0]), float(roi[1])]
        if not roi[1] > roi[0]:
            raise ValueError("roi_ev must be [lo, hi] with hi > lo")
    out["roi_ev"] = roi
    ch = params.get("channel")
    out["channel"] = int(ch) if ch else 4
    xs = params.get("xs_correction")
    out["xs_correction"] = None if xs is None else bool(xs)
    return out


def extract(db_path: str, data_root: str, scan_id: int, params: dict) -> dict:
    """Compute F(E) for one scan under the given method; no commit.

    Returns the curve plus coverage warnings (energies outside reference
    coverage come back NaN and must be reviewed before committing).
    """
    p = _extract_params(params)
    row, scan = _load_scan(db_path, data_root, scan_id)
    if p["method"] in _AUTO_REF and not p["reference_scan_id"]:
        # scientist policy (2026-12-14): the project's own reference of the
        # right class, else the nearest-in-date one from any project - the
        # engine itself only errors without a reference.
        ref = resolve_reference(db_path, row, p["method"])
        if ref is None:
            raise ValueError(
                f"no {_REF_KIND[p['method']].upper()} reference covers scan "
                f"{scan_id} ({row['ev_min']}-{row['ev_max']} eV) in any project")
        p["reference_scan_id"] = ref["scan_id"]
    reference = ref_row = None
    if p["reference_scan_id"]:
        ref_row, reference = _load_scan(db_path, data_root, int(p["reference_scan_id"]))
        p["reference_name"] = reference.name
    xs = p.pop("xs_correction")
    if p["method"] == "bn_bpfy":
        xs = False if xs is False else None  # None = engine default (correct)
    curve = flux.flux_curve(scan, p["method"], reference=reference,
                            detector=p["detector"], roi_ev=tuple(p["roi_ev"]) if p["roi_ev"] else None,
                            bg=p["bg"], channel=p["channel"], xs_correction=xs)
    flux_arr = np.asarray(curve.flux, float)
    n_nan = int(np.isnan(flux_arr).sum())
    warnings = []
    if n_nan:
        bad = curve.energies[np.isnan(flux_arr)]
        warnings.append(f"{n_nan} of {len(curve.energies)} energies lie "
                        f"outside the reference coverage ({bad.min():.1f}-"
                        f"{bad.max():.1f} eV); committing requires full coverage")
    if p["method"] == "pd_axuv100" and curve.meta.get("signed"):
        warnings.append("PD channel trace is negative - check the wiring "
                        "(flux_channel_report) and amplifier polarity")
    if curve.meta.get("xs_correction"):
        warnings.append("BN cross-section correction applied via xraydb "
                        "(Elam tables; reliability caveat below 500 eV)")
    return {"scan_id": scan_id, "scan_name": row["name"],
            "method": curve.method, "energies": curve.energies.tolist(),
            "flux": [None if np.isnan(v) else float(v) for v in flux_arr],
            "n_nan": n_nan, "meta": curve.meta, "warnings": warnings,
            "reference": ({"scan_id": ref_row["id"], "name": ref_row["name"],
                           "project": ref_row["project"], "ts": ref_row["ts"],
                           "cross_project": ref_row["project"] != row["project"]}
                          if reference is not None else None)}


def commit(db_path: str, data_root: str, scan_id: int, params: dict) -> dict:
    """Extract F(E), write the product JSON, mark the registry row committed.

    Refuses to commit a curve with NaN coverage. Product schema per
    NORMALIZATION_PLAN.md §4.3; the file is the source of truth, the DB row
    points at it.
    """
    ex = extract(db_path, data_root, scan_id, params)
    if ex["n_nan"]:
        raise ValueError("cannot commit: " + ex["warnings"][0])
    p = _extract_params(params)
    row, _scan = _load_scan(db_path, data_root, scan_id)
    project = row["project"]
    out_dir = _prod_dir(data_root, project)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{scan_id}__{p['method']}.json")
    con = _connect(db_path)
    try:
        cached = con.execute("SELECT verdict, meta FROM normalization WHERE scan_id = ?",
                             (scan_id,)).fetchone()
    finally:
        con.close()
    verdict = cached["verdict"] if cached else None
    product = {
        "scan_id": scan_id,
        "scan_name": row["name"],
        "project": project,
        "method": p["method"],
        "verdict": verdict,
        "reference_scan_id": p["reference_scan_id"],
        "reference_provenance": ex["meta"].get("reference_name"),
        "created": _now(),
        "sgmcore_version": getattr(flux, "__sgmcore_version", None) or _sgmcore_version(),
        "norm_to": ("xas: edge-step pre=0/post=1 after flux division; "
                    "xrf: counts per relative flux"),
        "energies": ex["energies"],
        "flux": ex["flux"],
        "absolute_phps": None,
        "params": {"detector": p["detector"], "roi_ev": p["roi_ev"], "bg": p["bg"],
                   "channel": p["channel"], "xs_correction": ex["meta"].get("xs_correction"),
                   "edge_step": params.get("edge_step")},
        "provenance": {"source": scan_path(row, data_root),
                       "engine": "sgmcore.flux", "extract_meta": ex["meta"]},
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(product, f)
    os.replace(tmp, path)
    con = _connect(db_path)
    try:
        con.execute(
            """INSERT INTO normalization (scan_id, method, ref_scan_id, product_path,
                                          verdict, status, meta, created_at)
               VALUES (?, ?, ?, ?, ?, 'committed', ?, ?)
               ON CONFLICT(scan_id) DO UPDATE SET
                 method = excluded.method, ref_scan_id = excluded.ref_scan_id,
                 product_path = excluded.product_path, verdict = excluded.verdict,
                 status = excluded.status, meta = excluded.meta,
                 created_at = excluded.created_at""",
            (scan_id, p["method"], p["reference_scan_id"], path, verdict,
             json.dumps({"status": "committed", "params": params,
                         "extract": ex["meta"]}), _now()))
        con.commit()
    finally:
        con.close()
    product["product_path"] = path
    return product


def batch_coverage(db_path: str, data_root: str, project: str, body: dict) -> dict:
    """Coverage-only batch pass (P4b): one flux source across a project's stacks.

    body: ``{"source": "inline:<channel 1-8>" | "offline:<entry_id>",
    "edges": [labels] (omit = all stacks)}``.

    Reports per target scan whether the source can normalise it and where the
    coverage gaps are - writes nothing. The old batch pass committed products;
    since P4c retired auto-resolution a committed product no longer applies by
    itself, so writing them in a pass would be misleading - this is the
    QC/planning view instead (scientist, 2026-12-20).

    Target rules are the old pass's: stacks with an energy range only;
    reference measurements (BN / PD / carbon tape) are skipped - they are
    references, not targets (normalising BN with BN is circular); optional
    edge filter. Verdicts are reported but no longer gate: a coverage pass
    never writes, so a contaminated I0 is information, not a blocker.

    Per scan:
      * ``inline:<ch>`` - the scan's own MCC channel resampled onto its
        energy grid (the same curve /flux serves); energies without MCC data
        or with non-positive values are gaps.
      * ``offline:<id>`` - an approved entry's immutable curve measured
        against the scan's range. The entry must exist and be approved or the
        whole pass fails loudly (ValueError) - it never half-runs.

    Statuses: ``ok`` (fully covered), ``partial`` (gaps), ``none`` (no
    overlap), ``skipped`` (not a target), ``failed`` (could not evaluate).
    """
    source = str(body.get("source") or "")
    edges = body.get("edges") or None
    channel = None
    entry = None
    if source.startswith("inline:"):
        try:
            channel = int(source.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"bad flux source {source!r} "
                             "(expected inline:<channel 1-8>)") from None
        if not 1 <= channel <= config.MCC_NUM_COLUMNS:
            raise ValueError(f"bad flux source {source!r} "
                             "(expected inline:<channel 1-8>)")
    elif source.startswith("offline:"):
        try:
            entry_id = int(source.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"bad flux source {source!r} "
                             "(expected offline:<entry id>)") from None
        entry = get_offline_entry(db_path, entry_id)
        if entry is None:
            raise ValueError(f"offline I0 entry {entry_id} not found")
        if entry["status"] != "approved":
            raise ValueError(f"offline I0 entry {entry_id} is not approved - "
                             "only approved entries are usable as flux sources "
                             "(save one from the Dataset page's Create "
                             "off-line I0 popup)")
        if not (entry.get("curve") or {}).get("energies"):
            raise ValueError(f"curve file for offline I0 entry {entry_id} "
                             "is unreadable")
    else:
        raise ValueError(f"unknown flux source {source!r} "
                         "(inline:<channel> or offline:<id>)")
    results = []
    for s in census(db_path, project)["scans"]:
        if not s["analyzable"] or s["ev_min"] is None:
            continue
        if edges is not None and s["edge"] not in edges:
            continue
        r = {"scan_id": s["id"], "name": s["name"], "edge": s["edge"],
             "verdict": s["verdict"]}
        if s["ref_class"]:
            r.update(status="skipped",
                     reason=f"reference measurement ({s['ref_class']}), not a target")
            results.append(r)
            continue
        try:
            if entry is None:
                _inline_scan_coverage(r, db_path, data_root, s, channel)
            else:
                _offline_scan_coverage(r, entry, s)
        except (ValueError, OSError) as exc:
            r.update(status="failed", reason=str(exc))
        results.append(r)
    summary: dict[str, int] = {}
    for r in results:
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    return {"project": project, "source": source, "edges": edges,
            "summary": summary, "results": results}


# energies are reported to 2 decimals; a hair of slack so a source that
# reaches exactly the scan's edge counts as covering it
_EV_TOL = 1e-6


def _coverage_report(pairs, s0, s1, prefix):
    """Status + detail for one scan's source coverage.

    ``pairs``: (energy, usable) over the source's energies that fall inside
    the scan's range - usable = finite and positive, exactly what /xasnorm
    refuses to divide on. ``s0``-``s1`` the scan's energy range, ``prefix``
    names the source in the detail text. Statuses: ``ok`` (the source covers
    the whole range with no gaps), ``partial`` (windows or gaps missing),
    ``none`` (no usable energy at all - the caller fills the reason)."""
    good = [ev for ev, ok in pairs if ok]
    if not good:
        return {"status": "none", "detail": None}
    lo, hi = min(good), max(good)
    inside = sum(1 for ev, ok in pairs if not ok and lo <= ev <= hi)
    below = lo > s0 + _EV_TOL
    above = hi < s1 - _EV_TOL
    if not inside and not below and not above:
        return {"status": "ok",
                "detail": f"{prefix} {s0:.2f}-{s1:.2f} eV in full"}
    det = [f"{prefix} covers {lo:.2f}-{hi:.2f} eV of the scan's "
           f"{s0:.2f}-{s1:.2f} eV"]
    if below:
        det.append(f"nothing below {lo:.2f} eV")
    if inside:
        det.append(f"{inside} gap energies inside")
    if above:
        det.append(f"nothing above {hi:.2f} eV")
    return {"status": "partial", "detail": " · ".join(det)}


def _inline_scan_coverage(r, db_path, data_root, s, channel):
    """One scan's inline-channel coverage: the channel resampled onto the
    scan's own grid - the curve /flux serves for inline:<channel>."""
    curve = inline_channel_curve(db_path, data_root, s["id"], channel)
    e = np.asarray(curve.energies, float)
    arr = np.asarray(curve.flux, float)
    pairs = [(float(ev), bool(np.isfinite(v) and v > 0))
             for ev, v in zip(e, arr)]
    rep = _coverage_report(pairs, float(s["ev_min"]), float(s["ev_max"]),
                           "I0" if curve.method == "i0_inline"
                           else f"MCC ch{channel}")
    r["status"] = rep["status"]
    if rep["status"] == "none":
        r["reason"] = (f"MCC ch{channel} has no usable energies on this scan "
                       "(no MCC data or non-positive values)")
    else:
        r["detail"] = rep["detail"]


def _offline_scan_coverage(r, entry, s):
    """One scan's off-line-entry coverage: the entry's own curve measured
    against the scan's energy range (the entry keeps the grid it was saved
    on; coverage is what it actually measured, gaps included)."""
    curve = entry["curve"]
    ee = [float(v) for v in (curve.get("energies") or [])]
    vv = curve.get("flux") or []
    s0, s1 = float(s["ev_min"]), float(s["ev_max"])
    pairs = []
    for ev, v in zip(ee, vv):
        if ev < s0 or ev > s1:
            continue
        try:
            ok = v is not None and np.isfinite(float(v)) and float(v) > 0
        except (TypeError, ValueError):
            ok = False
        pairs.append((ev, ok))
    rep = _coverage_report(pairs, s0, s1, f"{entry['name']} (id {entry['id']})")
    r["status"] = rep["status"]
    if rep["status"] == "none":
        e_min, e_max, _ = _coverage(ee, vv)
        cov = (f"{e_min:.2f}-{e_max:.2f} eV" if e_min is not None
               else "no usable energies")
        r["reason"] = (f"the entry does not overlap the scan's {s0:.2f}-"
                       f"{s1:.2f} eV (entry covers {cov})")
    else:
        r["detail"] = rep["detail"]


def _sgmcore_version() -> str:
    try:
        import sgmcore
        return getattr(sgmcore, "__version__", "unknown")
    except ImportError:
        return "unknown"


def get_product(db_path: str, scan_id: int) -> dict | None:
    """The committed product of a scan, or None."""
    con = _connect(db_path)
    try:
        row = con.execute(
            """SELECT n.product_path, n.method, n.ref_scan_id, n.verdict, n.status,
                      s.project, s.name
               FROM normalization n JOIN scans s ON s.id = n.scan_id
               WHERE n.scan_id = ? AND n.status = 'committed'""", (scan_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        return None
    try:
        with open(row["product_path"]) as f:
            product = json.load(f)
    except (OSError, ValueError):
        product = None
    return {"product": product, "method": row["method"],
            "ref_scan_id": row["ref_scan_id"], "verdict": row["verdict"]}


def committed_products(db_path: str, project: str) -> list[dict]:
    """The project's committed F(E) products - which flux references this
    project already has - for the dataset page's "no flux source" banner: a
    scan with no flux of its own is pointed at the references that exist.
    Each entry: scan_id, name, method, ref_scan_id (the scan a fallback
    method's curve was taken from; null for i0_inline). The bn_bpfy /
    pd_axuv100 ones were once converted to off-line I0 entries by the P1
    migration (retired); the i0_inline ones are each scan's own I0."""
    project = _norm_project(project)
    con = _connect(db_path)
    try:
        rows = con.execute(
            """SELECT n.scan_id, s.name, n.method, n.ref_scan_id
               FROM normalization n JOIN scans s ON s.id = n.scan_id
               WHERE s.project = ? AND n.status = 'committed'
                 AND n.product_path IS NOT NULL
               ORDER BY s.ts""", (project,)).fetchall()
    finally:
        con.close()
    return [{"scan_id": r["scan_id"], "name": r["name"],
             "method": r["method"], "ref_scan_id": r["ref_scan_id"]}
            for r in rows]


def remove_product(db_path: str, scan_id: int) -> dict:
    """Delete the committed product (registry row kept as status=removed)."""
    con = _connect(db_path)
    try:
        row = con.execute("SELECT product_path FROM normalization WHERE scan_id = ?",
                          (scan_id,)).fetchone()
        if row is None:
            raise ValueError(f"no registry row for scan {scan_id}")
        path = row["product_path"]
        if path and os.path.exists(path):
            os.remove(path)
        con.execute("UPDATE normalization SET status = 'removed', product_path = NULL "
                    "WHERE scan_id = ?", (scan_id,))
        con.commit()
    finally:
        con.close()
    return {"scan_id": scan_id, "removed": path}


# --------------------------------------------------------------------------- #
# Off-line I0: approved flux references shared across projects
# --------------------------------------------------------------------------- #
#
# The three-mode normalization workflow (In-line I0 / Off-line I0 / Create
# Off-line I0): an off-line I0 entry is an approved F(E) reference built
# from a measurement other than the target scan's own inline I0. Saving an
# entry IS the approval - the curve is written once (immutable JSON next to
# the catalogue DB, under <dir of db>/offline_i0/), listed for every
# project (the project's own first, marked), and resolved by the unified
# /flux source ``offline:<id>``. (Not under the data root: /beamlinedata/SGM
# is root-owned and not writable by the service - the store is service
# metadata, so it lives with the DB that references it.)
# Partial coverage is allowed: energies outside the source trace's coverage
# stay gaps in the curve - shown, never silently filled.


class CreatorMismatch(ValueError):
    """The caller's browser-set display name is not the entry's creator.

    Entries record the creator they were made with (a per-browser display
    name - the service runs as one shared OS account, so the OS user says
    nothing); rename and delete check it. Legacy entries with no creator
    may be managed by anyone.
    """


OFFLINE_TRACE_KINDS = ("i0", "mcc", "sdd_roi")


def offline_dir(db_path: str) -> str:
    """The shared (cross-project) store of approved off-line I0 curves.

    Next to the catalogue DB that references them: the curves are service
    metadata, and the beamline data root (/beamlinedata/SGM) is root-owned
    and not writable by the service.
    """
    return os.path.join(os.path.dirname(os.path.abspath(db_path)), "offline_i0")


def _norm_creator(creator) -> str:
    return str(creator or "").strip()[:40]


def _json_obj(value) -> dict:
    """json.loads that never raises and never returns a non-dict."""
    try:
        v = json.loads(value) if value else {}
    except (TypeError, ValueError):
        return {}
    return v if isinstance(v, dict) else {}


def _read_curve(path):
    """The immutable curve payload of an entry, or None when unreadable."""
    if not path:
        return None
    try:
        with open(path) as fh:
            curve = json.load(fh)
    except (OSError, ValueError):
        return None
    return curve if isinstance(curve, dict) else None


def _coverage(energies, flux):
    """(ev_min, ev_max, n_nan) over the finite entries - the real coverage
    of the curve, not the grid it was resampled onto (a partial entry must
    not claim the gaps it has)."""
    e = list(np.asarray(energies, float)) if energies is not None else []
    vals = list(flux or [])
    good = [ev for ev, v in zip(e, vals)
            if v is not None and np.isfinite(float(v))]
    n_nan = sum(1 for v in vals if v is None or not np.isfinite(float(v)))
    return (min(good) if good else None,
            max(good) if good else None, n_nan)


def _offline_i0_column(con, scan_id: int) -> int:
    """The per-scan I0 MCC column override (0-based), else the standard ch1."""
    ov = con.execute("SELECT i0_column FROM scan_class WHERE scan_id = ?",
                     (scan_id,)).fetchone()
    if ov is not None and ov["i0_column"] is not None:
        return int(ov["i0_column"])
    return 0


def resolved_i0_column(db_path: str, scan_id: int) -> int:
    """The MCC column (0-based) carrying I0 for this scan: the user's
    scan_class override when set, else the standard ch1 (column 0). The
    dataset page labels the In-line dropdown's channels with it, so the
    I0 option sits on the column the gain engine actually reads."""
    con = _connect(db_path)
    try:
        return _offline_i0_column(con, scan_id)
    finally:
        con.close()


def _n_pixels(scan) -> int:
    try:
        x, _y = loader.pixel_positions(scan)
        return max(len(x), 1)
    except Exception:
        return 1


def _extract_trace(row: dict, scan, spec: dict, i0_column: int) -> flux.FluxCurve:
    """The raw trace of a scan for the off-line I0 builder (no conversion).

    Kinds: ``i0`` - the inline I0 charge trace (the per-scan column
    override applied); ``mcc`` - the mean volts of one MCC channel
    (1-based); ``sdd_roi`` - the ROI count rate (counts/pixel/s) of one
    SDD detector. The raw values are *not* flux - the conversion preset
    (:func:`sgmcore.flux.build_offline_i0`) makes them so.
    """
    kind = (spec.get("kind") or "").lower()
    if kind not in OFFLINE_TRACE_KINDS:
        raise ValueError(f"unknown trace kind {kind!r} (expected one of "
                         f"{list(OFFLINE_TRACE_KINDS)})")
    if kind == "i0":
        tr = flux.scan_i0_auto(scan, i0_column=i0_column)
        if len(tr) == 0:
            raise ValueError(f"no MCC data in {row['name']} for an I0 trace")
        return flux.FluxCurve(tr.energies, tr.charge_nc, "i0_inline",
                              dwell_s=tr.dwell_s,
                              meta={"column": tr.column,
                                    "column_detected": tr.column_detected,
                                    "column_note": tr.column_note,
                                    "units": "nC"})
    if kind == "mcc":
        try:
            ch = int(spec.get("channel"))
        except (TypeError, ValueError):
            raise ValueError(f"mcc trace needs a channel (1-{config.MCC_NUM_COLUMNS}), "
                             f"got {spec.get('channel')!r}") from None
        if not 1 <= ch <= config.MCC_NUM_COLUMNS:
            raise ValueError(f"channel must be 1-{config.MCC_NUM_COLUMNS}, got {ch}")
        e, v = flux.mcc_channel_traces(scan)
        if e.size == 0:
            raise ValueError(f"no MCC data in {row['name']}")
        return flux.FluxCurve(e, v[:, ch - 1], "raw_mcc",
                              meta={"channel": ch, "units": "V"})
    det = spec.get("detector")
    roi = spec.get("roi_ev")
    if not det or not roi or len(roi) < 2:
        raise ValueError("sdd_roi trace needs a detector and roi_ev [lo, hi]")
    return flux.reference_flux_scan(scan, det, (float(roi[0]), float(roi[1])),
                                    bg=int(spec.get("bg") or 0))


def _write_offline_entry(db_path: str, *, name: str,
                         project: str, source_scan_id, source_name,
                         trace_kind: str, trace_meta: dict, conversion: dict,
                         creator: str, curve: dict,
                         status: str = "approved") -> dict:
    """Insert the registry row, write the immutable curve file, point the
    row at it (INSERT -> file -> UPDATE; a crash in between leaves a row
    with curve_path NULL, which the list reports as curve_missing)."""
    created = curve.get("created") or _now()
    out_dir = offline_dir(db_path)
    os.makedirs(out_dir, exist_ok=True)
    con = _connect(db_path)
    try:
        cur = con.execute(
            """INSERT INTO offline_i0 (name, project, source_scan_id,
                                       source_name, trace_kind, trace_meta,
                                       conversion, curve_path, creator,
                                       status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)""",
            (name, project, source_scan_id, source_name, trace_kind,
             json.dumps(trace_meta), json.dumps(conversion), creator, status,
             created))
        entry_id = cur.lastrowid
        con.commit()
    finally:
        con.close()
    path = os.path.join(out_dir, f"offline_i0_{entry_id}.json")
    payload = dict(curve)
    payload["entry_id"] = entry_id
    payload.setdefault("created", created)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)
    con = _connect(db_path)
    try:
        con.execute("UPDATE offline_i0 SET curve_path = ? WHERE id = ?",
                    (path, entry_id))
        con.commit()
    finally:
        con.close()
    ev_min, ev_max, n_nan = _coverage(payload.get("energies"),
                                      payload.get("flux"))
    return {"id": entry_id, "name": name, "project": project,
            "source_scan_id": source_scan_id, "source_name": source_name,
            "trace_kind": trace_kind,
            "conversion_preset": conversion.get("preset"),
            "creator": creator, "created_at": created, "curve_path": path,
            "n_nan": n_nan,
            "ev_min": ev_min, "ev_max": ev_max}


def _create_from_plot_trace(db_path: str, scan_id: int, body: dict, name: str,
                            creator: str, spec: dict) -> dict:
    """An off-line I0 from a trace as plotted in the XAS window.

    ``spec``: {"kind": "plot", "label": "sdd1" | "ch1 ...", "energies": [...],
    "values": [...]} - the very series the user picked on the plot (detector
    ROI sum or MCC channel, region/window as drawn), stored verbatim in the
    plotted units: no conversion (a flux-proportional curve is all the
    division needs). Energies must be ascending; non-finite values become
    gaps.
    """
    es = spec.get("energies") or []
    vs = spec.get("values") or []
    if len(es) != len(vs) or len(es) < 2:
        raise ValueError("plot trace needs matching energies/values "
                         "(at least 2 points)")
    try:
        e = np.asarray(es, float)
        v = np.array([np.nan if x is None else float(x) for x in vs], float)
    except (TypeError, ValueError):
        raise ValueError("plot trace has non-numeric entries") from None
    if not np.all(np.isfinite(e)) or np.any(np.diff(e) <= 0):
        raise ValueError("plot trace energies must be finite and ascending")
    v = np.where(np.isfinite(v) & (v > 0), v, np.nan)   # the division needs F > 0
    good = np.isfinite(v)
    if int(good.sum()) < 2:
        raise ValueError("plot trace has no positive values - a flux "
                         "reference must be positive")
    label = str(spec.get("label") or "trace")[:40]
    row = _scan_row_basic(db_path, scan_id)
    n_nan = int((~good).sum())
    flux_list = [None if np.isnan(x) else float(x) for x in v]
    if not name:
        name = f"{row['name']} {label}"[:80]
    meta_spec = {"kind": "plot", "label": label}
    if body.get("preview"):
        ev_min, ev_max, _n = _coverage(e, flux_list)
        return {"preview": True, "name": name, "n_nan": n_nan,
                "ev_min": ev_min, "ev_max": ev_max,
                "energies": e.tolist(), "flux": flux_list}
    return _write_offline_entry(
        db_path, name=name, project=row["project"],
        source_scan_id=scan_id, source_name=row["name"],
        trace_kind="plot", trace_meta={"trace": meta_spec},
        conversion={"preset": "as_is"}, creator=creator,
        curve={"engine": "plot trace (verbatim)", "n_nan": n_nan,
               "energies": e.tolist(), "flux": flux_list,
               "meta": {"label": label}, "conversion": {"preset": "as_is"},
               "created": _now()})


def _scan_row_basic(db_path: str, scan_id: int) -> dict:
    con = _connect(db_path)
    try:
        row = con.execute("SELECT project, name FROM scans WHERE id = ?",
                          (scan_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        raise ValueError(f"scan {scan_id} not found")
    return dict(row)


def create_offline_i0(db_path: str, data_root: str, scan_id: int,
                      body: dict) -> dict:
    """Build, store and approve one off-line I0 entry from a scan trace.

    Body: ``{"name": str (optional - defaults to "<scan> <preset>"),
    "creator": str (the browser-set display name),
    "trace": {"kind": "i0"|"mcc"|"sdd_roi", "channel": int, "detector": str,
              "roi_ev": [lo, hi], "bg": int},
    "conversion": {"preset": "as_is"|"bn_bpfy"|"pd_responsivity"}}``.

    Saving IS the approval: the curve is immutable from here on (rename
    changes the display name only). Partial coverage is allowed - energies
    outside the trace coverage stay gaps, counted in ``n_nan``.
    """
    body = body or {}
    name = str(body.get("name") or "").strip()[:80]
    creator = _norm_creator(body.get("creator"))
    spec = body.get("trace") or {}
    conv_spec = body.get("conversion") or {}
    preset = str(conv_spec.get("preset") or "as_is").lower()
    if preset not in flux.OFFLINE_CONVERSIONS:
        raise ValueError(f"unknown conversion {preset!r} (expected one of "
                         f"{list(flux.OFFLINE_CONVERSIONS)})")
    kind = (spec.get("kind") or "").lower()
    if kind == "plot":
        return _create_from_plot_trace(db_path, scan_id, body, name, creator,
                                       spec)
    # presets pair with the trace they convert: responsivity turns MCC
    # volts into charge, the BN correction turns a detector ROI rate into
    # a flux-proportional rate. Anything else would silently mislabel.
    if preset == "pd_responsivity" and kind != "mcc":
        raise ValueError("pd_responsivity converts an MCC channel's volts - "
                         "pick an mcc trace")
    if preset == "bn_bpfy" and kind != "sdd_roi":
        raise ValueError("bn_bpfy converts a detector ROI rate - pick an "
                         "sdd_roi trace")
    row, scan = _load_scan(db_path, data_root, scan_id)
    con = _connect(db_path)
    try:
        i0_col = _offline_i0_column(con, scan_id)
    finally:
        con.close()
    trace = _extract_trace(row, scan, spec, i0_col)
    conv = {"preset": preset}
    if preset == "pd_responsivity":
        # the scan resolves what the pure conversion cannot: the per-point
        # amplifier gains (stacks may change gain between points) and dwell
        conv["gain_a_per_v"] = flux.mcc_channel_gains(
            scan, int(spec.get("channel")), i0_column=i0_col).tolist()
        dwell = flux.dwell_per_pixel(scan, _n_pixels(scan))
        if np.isfinite(dwell):
            conv["dwell_s"] = float(dwell)
    curve = flux.build_offline_i0(trace, np.asarray(scan.energies, float), conv)
    flux_arr = np.asarray(curve.flux, float)
    n_nan = int(np.isnan(flux_arr).sum())
    if not name:
        name = f"{row['name']} {preset}"[:80]
    if body.get("preview"):
        # dry run: the curve the entry would have, nothing stored (saving is
        # the approval and the curve is immutable - look before you save)
        ev_min, ev_max, _n = _coverage(curve.energies, flux_arr.tolist())
        return {"preview": True, "name": name, "n_nan": n_nan,
                "ev_min": ev_min, "ev_max": ev_max,
                "energies": curve.energies.tolist(),
                "flux": [None if np.isnan(v) else float(v) for v in flux_arr]}
    return _write_offline_entry(
        db_path,
        name=name, project=row["project"],
        source_scan_id=scan_id, source_name=row["name"],
        trace_kind=kind,
        trace_meta={"trace": spec},
        conversion=conv, creator=creator,
        curve={"engine": "sgmcore.flux.build_offline_i0",
               "n_nan": n_nan,
               "energies": curve.energies.tolist(),
               "flux": [None if np.isnan(v) else float(v) for v in flux_arr],
               "meta": curve.meta,
               "conversion": conv,
               "created": _now()})


def scan_role(db_path: str, scan_id: int) -> dict:
    """The effective standard/sample role of one scan: the user override if
    set, else the name inference (:func:`standards.guess_role`). ``basis``
    says why - the Dataset page's Info tab shows it next to the marking
    controls - and ``overridden`` whether a user marked the scan."""
    con = _connect(db_path)
    try:
        row = con.execute(
            """SELECT s.name, c.role AS user_role FROM scans s
               LEFT JOIN scan_class c ON c.scan_id = s.id
               WHERE s.id = ?""", (scan_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        raise ValueError(f"scan {scan_id} not found")
    if row["user_role"]:
        return {"role": row["user_role"], "basis": "marked by a user",
                "overridden": True}
    guess = standards.guess_role(row["name"])
    return {"role": guess["role"], "basis": guess["basis"],
            "overridden": False}


def standards_catalog(db_path: str, visible: set | None = None) -> dict:
    """Every standard-role scan across all projects - the Standards
    page's lists (this project / other projects, split client-side from
    ``project``).

    Role is the census's: a user override wins, else the name inference
    (:func:`standards.guess_role` - standard compounds, ``ref_`` prefix,
    BN / PD / carbon-tape references). ``visible`` is the scope filter
    (None = no restriction), same semantics as :func:`list_offline`. Each
    entry carries the ``basis`` so the page can show why a scan is a
    standard, and the edge (user override > range rule > inference) so a
    C-K standard is not mistaken for an N-K one."""
    con = _connect(db_path)
    try:
        rows = [dict(r) for r in con.execute(
            """SELECT s.id, s.project, s.name, s.kind, s.ts,
                      s.ev_min, s.ev_max,
                      c.role AS user_role, c.edge AS user_edge
               FROM scans s
               LEFT JOIN scan_class c ON c.scan_id = s.id
               ORDER BY s.project, s.ts""")]
        rules = {(r["project"], r["ev_min"], r["ev_max"]): r["edge"]
                 for r in con.execute(
                     "SELECT project, ev_min, ev_max, edge FROM edge_rules")}
    finally:
        con.close()
    out = []
    for r in rows:
        if visible is not None and r["project"] not in visible:
            continue
        if r["user_role"]:
            if r["user_role"] != "standard":
                continue
            basis, overridden = "marked by a user", True
        else:
            guess = standards.guess_role(r["name"])
            if guess["role"] != "standard":
                continue
            basis, overridden = guess["basis"], False
        edge = r["user_edge"]
        if not edge:
            key = (r["project"], r["ev_min"], r["ev_max"])
            edge = rules.get(key) or standards.guess_edge(
                r["name"], r["ev_min"], r["ev_max"])["edge"]
        out.append({"id": r["id"], "project": r["project"], "name": r["name"],
                    "kind": r["kind"], "ts": r["ts"],
                    "ev_min": r["ev_min"], "ev_max": r["ev_max"],
                    "edge": edge, "basis": basis, "overridden": overridden})
    return {"entries": out}


def list_offline(db_path: str, project: str | None = None,
                 visible: set | None = None) -> dict:
    """Approved off-line I0 entries - the off-line dropdown's source list.

    ``project`` marks that project's own entries, which are listed first
    (scientist policy: a project's own references come first); ``visible``
    is the user-mode scope filter (None = no restriction). Each entry
    carries its energy coverage and gap count so a dropdown can show what
    an entry covers without shipping the curve itself.
    """
    con = _connect(db_path)
    try:
        rows = [dict(r) for r in con.execute(
            """SELECT id, name, project, source_scan_id, source_name,
                      trace_kind, trace_meta, conversion, curve_path,
                      creator, created_at
               FROM offline_i0 WHERE status = 'approved'
               ORDER BY created_at DESC""")]
    finally:
        con.close()
    own_project = _norm_project(project) if project else None
    out = [_decorate_offline_row(r, own_project) for r in rows
           if visible is None or r["project"] in visible]
    # stable sort: own project's entries first, newest first within groups
    out.sort(key=lambda r: not r["own"])
    return {"project": own_project, "entries": out}


def _decorate_offline_row(r: dict, own_project) -> dict:
    """Coverage / gap / provenance fields a dropdown or management table
    shows, without shipping the curve itself."""
    tm = _json_obj(r.get("trace_meta"))
    conv = _json_obj(r.get("conversion"))
    r["own"] = bool(own_project) and r["project"] == own_project
    r["trace"] = tm.get("trace") or {}
    r["conversion_preset"] = conv.get("preset")
    curve = _read_curve(r.get("curve_path"))
    if curve is None:
        r.update(ev_min=None, ev_max=None, n_nan=None, n_points=0,
                 curve_missing=True)
    else:
        ev_min, ev_max, n_nan = _coverage(curve.get("energies"),
                                          curve.get("flux"))
        r.update(ev_min=ev_min, ev_max=ev_max, n_nan=n_nan,
                 n_points=len(curve.get("flux") or []),
                 curve_missing=False)
    return r


def offline_registry(db_path: str, project: str | None = None,
                     visible: set | None = None) -> dict:
    """Every approved off-line I0 entry - the Normalization page's lists.

    Approved entries are the live sources: saved that way from the Dataset
    page's Create off-line I0 popup. Legacy ``migrated`` rows (the P1
    migration's converted committed products) are retired - hidden from the
    registry and every list, their data removed - so nothing is served here
    but approved entries. Same ``project``/``visible`` semantics as
    :func:`list_offline`; own project's entries first."""
    con = _connect(db_path)
    try:
        rows = [dict(r) for r in con.execute(
            """SELECT id, name, project, source_scan_id, source_name,
                      trace_kind, trace_meta, conversion, curve_path,
                      creator, created_at, status
               FROM offline_i0 WHERE status = 'approved'
               ORDER BY created_at DESC""")]
    finally:
        con.close()
    own_project = _norm_project(project) if project else None
    out = [_decorate_offline_row(r, own_project) for r in rows
           if visible is None or r["project"] in visible]
    # own before others, newest first within groups
    out.sort(key=lambda r: not r["own"])
    return {"project": own_project, "entries": out}


def get_offline_entry(db_path: str, entry_id: int) -> dict | None:
    """One off-line I0 entry (any status) plus its curve payload."""
    con = _connect(db_path)
    try:
        row = con.execute("SELECT * FROM offline_i0 WHERE id = ?",
                          (entry_id,)).fetchone()
    finally:
        con.close()
    if row is None:
        return None
    entry = dict(row)
    entry["trace_meta"] = _json_obj(entry.get("trace_meta"))
    entry["conversion"] = _json_obj(entry.get("conversion"))
    entry["curve"] = _read_curve(entry.get("curve_path"))
    return entry


def _check_creator(entry: dict, creator: str) -> None:
    """The browser-set display name recorded at creation must match
    (case-insensitively). Legacy entries with no creator may be managed by
    anyone; user-created entries belong to their creator."""
    if not entry.get("creator"):
        return
    if entry["creator"].casefold() != str(creator or "").strip().casefold():
        raise CreatorMismatch(
            f"entry {entry['id']} was created by {entry['creator']!r} - "
            "only the creator can rename or delete it")


def _references_offline(obj, entry_id: int) -> bool:
    """True when a parsed meta/params structure uses this entry as flux
    source (``offline:<id>`` string or ``offline_i0_id`` field)."""
    if isinstance(obj, str):
        return obj == f"offline:{entry_id}"
    if isinstance(obj, dict):
        if obj.get("offline_i0_id") == entry_id:
            return True
        return any(_references_offline(v, entry_id) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_references_offline(v, entry_id) for v in obj)
    return False


def _offline_dependents(con, entry_id: int) -> list:
    """Committed normalizations / project defaults that use this entry as
    their flux source."""
    needle = f"%offline:{entry_id}%"
    dep = []
    for r in con.execute(
            """SELECT n.scan_id, n.meta, s.name FROM normalization n
               JOIN scans s ON s.id = n.scan_id WHERE n.meta LIKE ?""",
            (needle,)):
        if _references_offline(_json_obj(r["meta"]), entry_id):
            dep.append({"kind": "committed", "scan_id": r["scan_id"],
                        "scan_name": r["name"]})
    for r in con.execute("SELECT project, params FROM project_defaults "
                         "WHERE params LIKE ?", (needle,)):
        if _references_offline(_json_obj(r["params"]), entry_id):
            dep.append({"kind": "default", "project": r["project"]})
    return dep


def delete_offline_i0(db_path: str, entry_id: int,
                      creator) -> dict:
    """Remove an approved entry: curve file deleted, row tombstoned.

    Creator rule as :func:`_check_creator`. Dependents are reported, not
    blocked: committed normalizations that reference ``offline:<id>`` keep
    their committed curve (products are immutable history) but lose the
    dropdown source - the response lists what was affected so the UI can
    warn before it deletes.
    """
    creator = _norm_creator(creator)
    con = _connect(db_path)
    try:
        row = con.execute("SELECT * FROM offline_i0 WHERE id = ?",
                          (entry_id,)).fetchone()
        if row is None:
            raise ValueError(f"offline I0 entry {entry_id} not found")
        entry = dict(row)
        if entry["status"] != "approved":
            raise ValueError(f"offline I0 entry {entry_id} is "
                             f"{entry['status']}")
        _check_creator(entry, creator)
        dependents = _offline_dependents(con, entry_id)
        path = entry.get("curve_path")
        if path and os.path.exists(path):
            os.remove(path)
        con.execute("UPDATE offline_i0 SET status = 'removed', curve_path = NULL "
                    "WHERE id = ?", (entry_id,))
        con.commit()
    finally:
        con.close()
    return {"id": entry_id, "removed": True, "name": entry["name"],
            "dependents": dependents}


def rename_offline_i0(db_path: str, entry_id: int, creator, name) -> dict:
    """Rename an entry (creator-only; the curve file itself is immutable)."""
    name = str(name or "").strip()[:80]
    if not name:
        raise ValueError("name must not be empty")
    creator = _norm_creator(creator)
    con = _connect(db_path)
    try:
        row = con.execute("SELECT id, name, creator, status FROM offline_i0 "
                          "WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            raise ValueError(f"offline I0 entry {entry_id} not found")
        if row["status"] != "approved":
            raise ValueError(f"offline I0 entry {entry_id} is {row['status']}")
        _check_creator(dict(row), creator)
        old = row["name"]
        con.execute("UPDATE offline_i0 SET name = ? WHERE id = ?",
                    (name, entry_id))
        con.commit()
    finally:
        con.close()
    return {"id": entry_id, "name": name, "renamed_from": old}


def inline_channel_curve(db_path: str, data_root: str, scan_id: int,
                         channel: int) -> flux.FluxCurve:
    """F(E) of one inline MCC channel of a catalogue scan: charge nC with
    the channel's amplifier gain (I0 amp on the resolved I0 column, TEY amp
    on the standard TEY column, PD elsewhere), resampled onto the scan's
    full energy grid (energies without MCC data stay NaN)."""
    if not 1 <= channel <= config.MCC_NUM_COLUMNS:
        raise ValueError(f"channel must be 1-{config.MCC_NUM_COLUMNS}, got {channel}")
    row, scan = _load_scan(db_path, data_root, scan_id)
    con = _connect(db_path)
    try:
        i0_col = _offline_i0_column(con, scan_id)
    finally:
        con.close()
    method = "i0_inline" if channel - 1 == i0_col else f"mcc_ch{channel}"
    curve = flux.scan_flux_channel(scan, channel, method=method, i0_column=i0_col)
    te = np.asarray(scan.energies, float)
    curve.energies, curve.flux = te, flux.resample_flux(curve, te)
    curve.meta["target_scan"] = row["name"]
    curve.meta["i0_column"] = i0_col
    return curve