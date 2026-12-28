"""Which member files of a gen1/2 group feed the synthesis cache, and at
which energy spacings caches exist.

The dataset page's group box lists every member; the checkbox beside a
file decides whether the virtual dataset pools it (G7). The decision is
user state, not derived data, so it lives in its own table rather than
in the cache directory (rebuildable - losing it must not lose the
selection) or in ``scan_groups`` (every regroup deletes and re-inserts a
project's rows). Keyed by (project, group id); the ids are the registry's
stable ones (:mod:`grouping.scan_group_ids`), never reused.

The stored value is the EXCLUDED member ids, not the included: a group
that gains a file at a regroup includes it by default - the user's
exclusions were about the files they saw. Stale ids (a member that left
the group) are harmless: the synthesis filter simply never matches them.

G7b adds the build widths: each successful synthesis records its
effective energy spacing in ``widths`` (a JSON list, most recent last -
the last entry is the ACTIVE spacing, the one serving resolves). Every
spacing of a selection is then its own cache file
(:func:`nxssample.cache_key` takes the width), so rebuilding at another
spacing keeps the earlier dataset and switching back to it is a lookup,
not a rebuild. Groups built before G7b have no recorded width; serving
falls back to the legacy width-less cache key for them.

The same thin persistence shape as :mod:`calib_override`: web.py opens
its catalogue read-only, so this module brings its own writable
connection and schema.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS sample_selection (
    project    TEXT    NOT NULL,
    gid        INTEGER NOT NULL,
    excluded   TEXT    NOT NULL,   -- JSON list of excluded member ids
    updated_at TEXT,
    PRIMARY KEY (project, gid)
);
"""

#: G7b: the recorded build widths live in their own column; existing
#: databases get it through _migrate, never a schema rewrite
WIDTHS_COL = "widths"


def _connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path, timeout=30.0)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    _migrate(con)
    return con


def _migrate(con: sqlite3.Connection) -> None:
    cols = {r["name"] for r in
            con.execute("PRAGMA table_info(sample_selection)")}
    if WIDTHS_COL not in cols:
        con.execute(f"ALTER TABLE sample_selection "
                    f"ADD COLUMN {WIDTHS_COL} TEXT")


def _row(con: sqlite3.Connection, project: str, gid: int) -> sqlite3.Row | None:
    return con.execute(
        "SELECT excluded, widths FROM sample_selection "
        "WHERE project=? AND gid=?", (project, int(gid))).fetchone()


def _parse_excluded(raw) -> list[int]:
    try:
        return [int(i) for i in json.loads(raw)]
    except (ValueError, TypeError):
        return []          # a corrupt row reads as "all selected"


def _parse_widths(raw) -> list[float]:
    try:
        out = [float(w) for w in json.loads(raw)]
    except (ValueError, TypeError):
        # corrupt -> no recorded width -> the legacy width-less cache key
        # serves (honest: never a guessed spacing)
        return []
    return [w for w in out if w > 0]


def get_excluded(db_path: str, project: str, gid: int) -> list[int]:
    """The group's stored excluded member ids ([] when never chosen -
    every member synthesizes by default). A corrupt row reads as "all
    selected" rather than guessing a subset."""
    con = _connect(db_path)
    try:
        r = _row(con, project, gid)
    finally:
        con.close()
    if r is None:
        return []
    return _parse_excluded(r["excluded"])


def get_widths(db_path: str, project: str, gid: int) -> list[float]:
    """The spacings the group's successful builds recorded, most recent
    last ([] when none - a pre-G7b group, or never built)."""
    con = _connect(db_path)
    try:
        r = _row(con, project, gid)
    finally:
        con.close()
    if r is None:
        return []
    return _parse_widths(r[WIDTHS_COL])


def get_active_width(db_path: str, project: str, gid: int) -> float | None:
    """The spacing the last successful build synthesized - the one
    serving resolves. None when no width was ever recorded: serving
    then falls back to the legacy width-less cache key."""
    ws = get_widths(db_path, project, gid)
    return ws[-1] if ws else None


def set_excluded(db_path: str, project: str, gid: int,
                 excluded, bin_w: float | None = None) -> None:
    """Store the group's excluded member ids (the synthesis worker calls
    this once a pass with that selection succeeded - serving resolves
    the cache the *last successful* build made). *bin_w*, when given,
    records that pass's effective spacing as the new active one, keeping
    the earlier spacings as candidates (G7b). The write reads the row
    first: either column alone must not clobber the other."""
    con = _connect(db_path)
    try:
        r = _row(con, project, gid)
        widths = _parse_widths(r[WIDTHS_COL]) if r is not None else []
        if bin_w is not None:
            # most recent last; an already-recorded spacing moves to the
            # end instead of piling up (floats come from the same few
            # sources, so exact equality is the right dedupe)
            widths = [w for w in widths if w != float(bin_w)]
            widths.append(float(bin_w))
        con.execute(
            """INSERT OR REPLACE INTO sample_selection
               (project, gid, excluded, widths, updated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (project, int(gid),
             json.dumps(sorted({int(i) for i in excluded})),
             json.dumps(widths),
             datetime.now(timezone.utc).isoformat(timespec="seconds")))
        con.commit()
    finally:
        con.close()
