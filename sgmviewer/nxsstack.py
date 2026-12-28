"""Chunked slice reader for Gen 1/2 ``.nxs`` stacks (GEN12_PLAN.md phase G1).

The gen3 viewer reads a stack as per-eV directories of flat binary rasters;
gen1/2 stores one scan as a single HDF5 file whose detector datasets are
``(n_points, 256)`` arrays. This module is the slice layer between the two
worlds: it describes the file through :mod:`sgmviewer.nxsread` (cached
inspection - shapes and axes only) and serves *bounded row ranges*, never
whole files. A cscan (~2k rows) reads in one or two chunks; an eemscan
(~33k rows, ~280 MB) streams through in bounded chunks so memory stays flat
and an interrupted request never pulls the archive into RAM.

Dataset resolution follows the verified archive layout (GEN12_PLAN.md §0):

- detectors: ``instrument/fluorescence/sddN`` (canonical) then ``data/sddN``;
- the ``en`` axis: ``data/en`` (the scan's own log; ``instrument/
  monochromator/en`` is the instrument reading and is not used here);
- monitors: ``data/<name>`` first, then a one-level scan of ``instrument/*``
  (gen1 puts some counters in instrument groups);
- the point axis of a raster map: ``data/xp`` / ``data/yp``, or the gen1
  hexapod cmesh fallback ``sample/positioner/hex_xp`` / ``hex_yp`` (a cmesh
  fly-raster drifts continuously - never a grid), described by
  :attr:`NxsStack.xy`;
- the 256-ch ``emission`` axis is *never* a point axis - it is the channel
  calibration, described by :attr:`NxsStack.emission`.

Truncated/length-mismatched files are the live writer's expected condition:
slices clamp to the anchored point count, short reads return their real
prefix, and nothing raises - callers report conditions, not exceptions
(:class:`NxsStackError` is reserved for files with no usable structure).
"""
from __future__ import annotations

import os

import numpy as np

from . import nxsread

#: rows per slice read. 2048 x 256 ch is ~2 MB per detector at float32
#: (~4 MB for eemscan float64) - small against GPFS read granularity, big
#: enough to keep thousands of small reads off the latency path.
CHUNK = 2048

#: monitor dataset names worth exposing. Values are served *as written*:
#: gen1 continuous-scan counters may be counts/s while the sdd stays raw
#: counts (GEN12_PLAN.md §0.2.2) - units are nominal, never assumed.
MONITOR_NAMES = ("i0", "io_r", "pd", "pd1_r", "tey", "tey_r",
                 "aux1", "aux2", "aux3", "aux4", "aux5", "aux6",
                 "clock", "temp1", "temp2")


class NxsStackError(Exception):
    """The file has no usable stack structure (corrupt, no entry, no data).
    A data condition - callers degrade, never crash the request."""


def _open(path: str):
    import h5py
    try:
        return h5py.File(path, "r", libver="latest")
    except OSError as exc:
        raise NxsStackError(f"cannot open: {exc}") from exc


class NxsStack:
    """One ``.nxs`` file as a sliceable point stack.

    ::

        with NxsStack(path) as st:
            n = st.n_points
            en = st.en                          # measured energies, (n,)
            for i0 in range(0, n, CHUNK):
                i1 = min(i0 + CHUNK, n)
                arr = st.read_det("sdd3", i0, i1)   # (rows, 256) native dt
                mon = st.read_mon("i0", i0, i1)     # (rows,) native dt

    The metadata (detectors, monitors, emission axis, point count) comes
    from the cached :func:`nxsread.inspect_nxs` pass - opening a stack for
    reading costs one file open plus the axis arrays, never a full
    inspection of a different kind. Row ranges clamp to the anchored point
    count *and* to each dataset's own length, so a truncated file serves
    its real prefix and nothing more.
    """

    def __init__(self, path: str):
        self.path = path
        doc = nxsread.inspect_nxs(path)
        if doc.get("error") or not doc.get("entries"):
            raise NxsStackError(doc.get("error") or "no entry* group")
        ent = doc["entries"][0]
        if ent.get("error"):
            raise NxsStackError(str(ent["error"]))
        self._ent = ent
        self.n_points = int(ent.get("n_points") or 0)
        self.detectors = {d["name"]: d for d in ent.get("detectors") or []}
        self.emission = ent.get("emission")
        self._f = None
        self._ds: dict = {}          # resolved dataset handles, by key
        self._en = None              # cached measured en axis
        self._xy = None              # cached (xp, yp), False when absent

    # -- lifecycle -------------------------------------------------------- #

    @property
    def entry(self) -> dict:
        """The inspected entry metadata (command, sample, LIMS type, ...)."""
        return self._ent

    def _file(self):
        if self._f is None:
            self._f = _open(self.path)
        return self._f

    def close(self) -> None:
        if self._f is not None:
            try:
                self._f.close()
            except (OSError, ValueError):
                pass
            self._f = None
        self._ds.clear()

    def __enter__(self) -> "NxsStack":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- dataset resolution ----------------------------------------------- #

    def _node(self, *parts):
        """An h5 node by path parts, or None when absent/unreadable."""
        node = self._file()
        for p in parts:
            try:
                if p not in node:
                    return None
                node = node[p]
            except (KeyError, OSError, ValueError):
                return None
        return node

    def _monitor_names(self) -> list[str]:
        """Monitor datasets that exist: data/ first, then entry groups.

        Gen1 keeps some counters two levels down (``instrument/<group>/``
        - nxsread's monitors list only sees ``data/``), so the instrument
        side is scanned to depth 2 as well. Duplicates of data/ names are
        skipped - the data/ copy is canonical (same values, same anchor)."""
        names = [m for m in (self._ent.get("monitors") or [])
                 if m in MONITOR_NAMES]
        seen = set(names)
        e = self._node(self._ent["entry"])
        if e is None:
            return names
        try:
            for grp in e.keys():
                if grp == "data" or grp.startswith("__"):
                    continue
                node = e[grp]
                if not hasattr(node, "keys"):
                    continue
                # depth 1: entry/<grp>/<name>; depth 2: entry/<grp>/<sub>/<name>
                for k in node.keys():
                    if k in MONITOR_NAMES and k not in seen:
                        names.append(k)
                        seen.add(k)
                for g2 in node.keys():
                    try:
                        sub = node[g2]
                        if not hasattr(sub, "keys"):
                            continue
                    except (KeyError, OSError, ValueError):
                        continue
                    for k in sub.keys():
                        if k in MONITOR_NAMES and k not in seen:
                            names.append(k)
                            seen.add(k)
        except (KeyError, OSError, ValueError, TypeError):
            pass
        return names

    @property
    def monitors(self) -> list[str]:
        return self._monitor_names()

    def _dataset(self, key):
        """Resolve + cache one dataset: ('det', name) | ('mon', name) | 'en'."""
        hit = self._ds.get(key)
        if hit is not None:
            return None if hit is False else hit
        ent_name = self._ent["entry"]
        ds = None
        if key == "en":
            ds = self._node(ent_name, "data", "en")
        elif key[0] == "pos":
            ds = self._node(ent_name, "data", key[1])
        elif key[0] == "spos":
            # sample/positioner/<name>: the gen1 hexapod cmesh scans record
            # their scan axes (hex_xp/hex_yp) here when data/ has no xp/yp
            ds = self._node(ent_name, "sample", "positioner", key[1])
        elif key[0] == "det":
            name = key[1]
            info = self.detectors.get(name) or {}
            where = info.get("where") or "instrument/fluorescence"
            parts = (ent_name,) + tuple(where.split("/")) + (name,)
            ds = self._node(*parts)
            if ds is None:
                # the other holder (data/ <-> instrument/fluorescence/)
                other = "data" if where != "data" else "instrument/fluorescence"
                ds = self._node(ent_name, *other.split("/"), name)
        else:
            name = key[1]
            ds = self._node(ent_name, "data", name)
            if ds is None:
                # gen1 counters live two levels down (instrument/<grp>/<name>)
                e = self._node(ent_name)
                if e is not None:
                    try:
                        for grp in e.keys():
                            if grp == "data" or grp.startswith("__"):
                                continue
                            node = e[grp]
                            if not hasattr(node, "keys"):
                                continue
                            if name in node:
                                ds = node[name]
                                break
                            for g2 in node.keys():
                                sub = node[g2]
                                if hasattr(sub, "keys") and name in sub:
                                    ds = sub[name]
                                    break
                            if ds is not None:
                                break
                    except (KeyError, OSError, ValueError, TypeError):
                        ds = None
        self._ds[key] = ds if ds is not None else False
        return ds

    # -- arrays ----------------------------------------------------------- #

    @property
    def en(self) -> np.ndarray | None:
        """Measured excitation energies, float64, clamped to the anchor.

        Irregular and non-monotonic in practice (encoder jitter): callers
        address points by index and plot against these values, never assume
        a grid. None when the file carries no en axis."""
        if self._en is None:
            ds = self._dataset("en")
            if ds is None:
                self._en = np.array([])
                return None
            try:
                n = self.n_points or int(ds.shape[0])
                a = nxsread._read_axis(ds, n)
            except (OSError, ValueError, RuntimeError):
                self._en = np.array([])
                return None
            self._en = a
        if not self._en.size:
            return None
        return self._en

    @property
    def xy(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Measured (xp, yp) stage positions, float64, clamped to the anchor.

        The point axis of a raster map; a stack carries ``en`` instead and
        returns None here. ``data/xp``/``data/yp`` first, then the gen1
        hexapod cmesh fallback ``sample/positioner/hex_xp``/``hex_yp`` -
        those are the *commanded* scan axes of a ``cmesh hex_xp .. hex_yp
        ..`` scan (data/ then holds no positions), plotted as-is: their
        ranges are the cmesh frame. Irregular by design (a cmesh fly-raster
        drifts continuously, ~5% of xp values even repeat within a row), so
        callers address points by index and bin them themselves - never
        assume a grid."""
        if self._xy is False:
            return None
        if self._xy is None:
            dsx = self._dataset(("pos", "xp"))
            dsy = self._dataset(("pos", "yp"))
            if dsx is None or dsy is None:
                # gen1 hexapod cmesh: the scan axes live in
                # sample/positioner, not data/
                dsx = self._dataset(("spos", "hex_xp"))
                dsy = self._dataset(("spos", "hex_yp"))
            if dsx is None or dsy is None:
                self._xy = False
                return None
            try:
                n = self.n_points or int(dsx.shape[0])
                xp = nxsread._read_axis(dsx, n)
                yp = nxsread._read_axis(dsy, n)
            except (OSError, ValueError, RuntimeError):
                self._xy = False
                return None
            m = min(len(xp), len(yp))
            self._xy = (xp[:m], yp[:m])
        return self._xy

    def _slice(self, ds, i0: int, i1: int):
        """Clamped read of rows [i0, i1): None when empty/unreadable."""
        try:
            n = min(int(i1), self.n_points, int(ds.shape[0]))
            i0 = max(0, min(int(i0), n))
            if n <= i0:
                return None
            return np.asarray(ds[i0:n])
        except (OSError, ValueError, RuntimeError):
            return None

    def read_det(self, det: str, i0: int, i1: int) -> np.ndarray | None:
        """Detector rows [i0, i1) as a (rows, n_ch) array, native dtype."""
        ds = self._dataset(("det", det))
        if ds is None:
            return None
        return self._slice(ds, i0, i1)

    def read_mon(self, name: str, i0: int, i1: int) -> np.ndarray | None:
        """Monitor values [i0, i1) as a (rows,) array, native dtype."""
        ds = self._dataset(("mon", name))
        if ds is None:
            return None
        return self._slice(ds, i0, i1)


def iter_chunks(n: int, size: int = CHUNK):
    """Row-range chunks over ``range(n)``: (i0, i1) pairs."""
    if n <= 0:
        return
    size = max(1, int(size))
    for i0 in range(0, n, size):
        yield i0, min(i0 + size, n)