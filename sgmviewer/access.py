"""Server access scope (UI_PLAN.md phase 0).

One security boundary shared by every route. Two modes:

- ``staff``  - the on-site beamline deployment: the whole catalogue is
  visible (all projects under the beamline data root).
- ``user``   - the laptop / packaged deployment: only projects whose
  recorded filesystem path lies inside the configured data directory are
  visible. Users only ever see data they were given (e.g. via Globus).

Rules:

- Visibility is decided from the ``projects.path`` column (the project's
  realpath on disk) being inside the data directory - symlink-safe.
- Out-of-scope projects and scans must return 404 (never 403), so the
  existence of other people's data is not leaked.
- Every route that takes a project name or a scan id MUST consult a
  ``Scope`` before touching data; list endpoints must filter with
  ``Scope.project_sql`` / ``Scope.in_clause``.
"""

from __future__ import annotations

import os
import sqlite3

MODES = ("user", "staff")

# User-mode project discovery: a directory is a project when it contains a
# ``raw/`` child. Discovery depth is limited so we never walk the whole
# disk looking for strays.
MAX_PROJECT_DEPTH = 6


class AccessDenied(Exception):
    """Raised when a project/scan is outside the current scope.

    The web layer maps this to 404 - not 403 - so that the existence of
    out-of-scope projects or scans is never revealed.
    """


def is_within(root: str, path: str) -> bool:
    """True when *path*, realpath-resolved, lies inside *root* (also
    realpath-resolved). Symlinks that point out of *root* are excluded."""
    if not root or not path:
        return False
    try:
        r = os.path.realpath(root)
        p = os.path.realpath(path)
        return os.path.commonpath([r, p]) == r
    except (OSError, ValueError):
        return False


def in_clause(names: set[str] | None, column: str) -> tuple[str, list]:
    """SQL ``WHERE`` fragment restricting *column* to *names*.

    ``names is None`` means "no restriction" (staff mode) and returns an
    empty fragment; an empty set returns an always-false fragment. Callers
    join the fragment with their own conditions using ``AND``.
    """
    if names is None:
        return "", []
    if not names:
        return "1 = 0", []
    placeholders = ",".join("?" * len(names))
    return f"{column} IN ({placeholders})", sorted(names)


class Scope:
    """The set of projects this server instance is allowed to serve."""

    def __init__(self, mode: str = "staff", data_root: str = ""):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.data_root = os.path.realpath(data_root) if data_root else ""

    # -- configuration ------------------------------------------------------ #

    @property
    def needs_data_dir(self) -> bool:
        """User mode without a usable data directory: the UI must offer the
        'choose your data folder' flow and no data may be served."""
        return self.mode == "user" and not (
            self.data_root and os.path.isdir(self.data_root))

    # -- visibility --------------------------------------------------------- #

    def project_path(self, con: sqlite3.Connection, name: str) -> str | None:
        row = con.execute("SELECT path FROM projects WHERE name = ?",
                          (name,)).fetchone()
        return row["path"] if row is not None else None

    def visible_names(self, con: sqlite3.Connection) -> set[str] | None:
        """Set of visible project names, or None for "no restriction"
        (staff mode)."""
        if self.mode != "user":
            return None
        if not self.data_root:
            return set()
        root = self.data_root
        return {name for name, path in
                con.execute("SELECT name, path FROM projects")
                if path and is_within(root, path)}

    def visible(self, con: sqlite3.Connection, name: str) -> bool:
        names = self.visible_names(con)
        if names is None:      # staff mode: no restriction
            return True
        return name in names

    def project_sql(self, con: sqlite3.Connection,
                    column: str = "name") -> tuple[str, list]:
        """WHERE fragment for project rows (see :func:`in_clause`)."""
        return in_clause(self.visible_names(con), column)

    # -- guards ------------------------------------------------------------- #

    def guard_project(self, con: sqlite3.Connection, name: str) -> None:
        if not self.visible(con, name):
            raise AccessDenied(f"project {name!r}")

    def guard_scan(self, con: sqlite3.Connection, scan_id: int) -> None:
        row = con.execute("SELECT project FROM scans WHERE id = ?",
                          (scan_id,)).fetchone()
        if row is None or not self.visible(con, row["project"]):
            raise AccessDenied(f"scan {scan_id}")
