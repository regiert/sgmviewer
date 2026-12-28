"""The synthesized group's cache as a slice layer - the ``SampleStack``
analogue of :mod:`sgmviewer.nxsstack` for the G5 virtual scans.

A group's synthesis (:func:`sgmviewer.nxssample.synthesize`) bins its
members onto one uniform excitation grid and keeps every SDD detector's
spectrum plus the monitor counters. This adapter presents that cache the
way the viewer's serving functions expect a stack:

* the bin centres stand in for the measured ``data/en`` axis (uniform,
  so ``bin_of`` snaps a requested energy to the nearest centre),
* ``read_det`` / ``read_mon`` return the per-point mean pooled over the
  members (signal summed over the member x bin selection divided by the
  measured points - bin occupancy never prints into the data),
* the group's emission axis rides along for the channel -> eV scale
  (``emission``, ``None`` when the files carried none).

Everything is already in memory - the cache exists precisely so serving
never re-reads the member files - so the slices are numpy views and no
chunking is needed (unlike :mod:`sgmviewer.nxsstack`, which keeps an
eemscan-sized file out of RAM).
"""

from __future__ import annotations

import os

import numpy as np


class SampleStackError(ValueError):
    """A cache that cannot serve (missing/corrupt arrays, inconsistent
    shapes). The caller turns it into an honest 422 - never a guess."""


def _median_step(centres) -> float | None:
    """Median positive step between sorted cluster centres - the raster's
    cell size (the same convention as the virtual scan's ``step_mm``)."""
    c = sorted(float(v) for v in centres or [])
    if len(c) < 2:
        return None
    d = [b - a for a, b in zip(c, c[1:]) if b > a]
    return d[len(d) // 2] if d else None


class SampleStack:
    """One synthesized group, ready to serve.

    *stored* is an :func:`sgmviewer.nxssample.load` result (cube
    ``[S, B, D, C]``, monitors ``[S, B, M]``, edges, emission axis,
    meta); *path* is the npz it came from, used only as the serving
    caches' identity stamp (a rebuild changes the mtime)."""

    def __init__(self, stored: dict, path: str = ""):
        meta = stored.get("meta") or {}
        if meta.get("kind") == "mesh":
            raise SampleStackError(
                "the group is a 2D en x gap mesh - the stack adapter "
                "serves stack caches only; the mesh endpoints read the "
                "mesh cache directly")
        self.meta = meta
        # cube row si <-> the si-th member with status "ok", in meta
        # order (synthesize enumerates exactly that list)
        self._members = [m for m in meta.get("members") or []
                         if m.get("status") == "ok"]
        if not self._members:
            raise SampleStackError("the group has no synthesised members")
        self.cube = np.asarray(stored.get("cube"))
        self.mons = np.asarray(stored.get("mons"))
        self.cnts = (np.asarray(stored["cnts"], dtype="f8")
                     if stored.get("cnts") is not None else None)
        self.det_ok = (np.asarray(stored["det_ok"], dtype=bool)
                       if stored.get("det_ok") is not None else None)
        if self.cnts is None or self.det_ok is None:
            raise SampleStackError(
                "the cache predates per-bin point counts - re-synthesise "
                "the group")
        self.det_names = list(stored.get("det_names") or [])
        self.mon_names = list(stored.get("mon_names") or [])
        self.em = stored.get("em")
        nb = int(meta.get("n_bins") or 0)
        if nb < 1:
            raise SampleStackError("the bin grid is empty")
        if self.cube.ndim != 4 or self.cube.shape[0] != len(self._members) \
                or self.cube.shape[1] != nb:
            raise SampleStackError(
                "cube does not match the member list - re-synthesise the "
                "group")
        if len(self.det_names) != self.cube.shape[2]:
            raise SampleStackError("detector names do not match the cube")
        if self.mons.ndim != 3 or self.mons.shape[0] != len(self._members) \
                or self.mons.shape[2] != len(self.mon_names):
            raise SampleStackError(
                "monitor stack does not match the member list")
        if self.cnts.shape != self.cube.shape[:2] \
                or self.det_ok.shape != (self.cube.shape[0],
                                         self.cube.shape[2]):
            raise SampleStackError(
                "point counts do not match the cube - re-synthesise the "
                "group")
        self.path = path
        # a NaN anywhere in a member's bin spectrum makes that (member,
        # bin, detector) unmeasured: it carries no weight and its sum is
        # zeroed once here so every reader drops it consistently (never
        # filled in, never interpolated)
        self.bad = np.isnan(self.cube).any(axis=3)
        if self.bad.any():
            self.cube = np.nan_to_num(self.cube, nan=0.0)
        self.stamp: tuple | None = None
        if path:
            try:
                stt = os.stat(path)
                self.stamp = (stt.st_size, round(stt.st_mtime, 3))
            except OSError:
                self.stamp = None
        #: bin centres - the synthesized group's "measured en axis"
        self.centers = (float(meta["lo"]) + float(meta["bin_w"])
                        * (np.arange(nb) + 0.5))

    # -- shape ---------------------------------------------------------- #

    @property
    def members(self) -> list[dict]:
        """The synthesised members, in cube-row order."""
        return self._members

    @property
    def n_bins(self) -> int:
        return int(self.centers.size)

    @property
    def n_points(self) -> int:
        return len(self._members)

    @property
    def x_step(self) -> float | None:
        """Lattice spacing along x (median positive step between the
        group's cluster centres) - the raster's honest cell size; the
        member positions sit on this lattice, so the served grid must
        not oversample it into holes."""
        return _median_step(self.meta.get("x_centres"))

    @property
    def y_step(self) -> float | None:
        """Lattice spacing along y (see :attr:`x_step`)."""
        return _median_step(self.meta.get("y_centres"))

    # -- energy axis ------------------------------------------------------ #

    def bin_of(self, ev: float) -> int:
        """The index of the bin centre nearest *ev* (the grid is uniform,
        so a requested energy always has an honest home)."""
        return int(np.argmin(np.abs(self.centers - float(ev))))

    def window_rows(self, lo: float, hi: float) -> np.ndarray:
        """Boolean mask of the bin centres inside ``[lo, hi]`` eV
        (inclusive - the centres are exact, unlike a jittered axis)."""
        lo, hi = float(lo), float(hi)
        return ((self.centers >= lo - 1e-9) & (self.centers <= hi + 1e-9))

    @property
    def emission(self) -> dict | None:
        """The group's emission axis as ``{"lo", "step", "axis"}`` - the
        SDD channel -> eV scale - or None when the files carried none
        (the caller falls back to the generic profile, nominal)."""
        em = self.em
        if em is None or len(em) < 2:
            return None
        d = np.diff(np.asarray(em, dtype="f8"))
        d = d[d > 0]
        if not len(d):
            return None
        return {"lo": float(np.min(em)), "step": float(np.median(d)),
                "axis": np.asarray(em, dtype="f8")}

    # -- slices: per-point means ------------------------------------------- #
    #
    # A bin holds a varying number of samples (2, 3 or 4 on a 0.1 eV bin of
    # a 0.04 eV ramp - the phase of the ramp against the bin edges), so a
    # *sum* prints that occupancy into the data as a comb. Every served
    # value is therefore a mean per measured point: the pooled
    # sum(signal) / sum(points) over the selected members and bins (the
    # ratio estimator - bins with more points weigh more, exactly as a
    # longer integration would). A selection with no points is NaN: a
    # hole, never a zero and never interpolated.

    def _bin_range(self, b0: int | None, b1: int | None) -> tuple[int, int]:
        lo = 0 if b0 is None else max(0, int(b0))
        hi = self.n_bins if b1 is None else min(self.n_bins, int(b1))
        if hi <= lo:
            raise SampleStackError(f"empty bin range [{lo}, {hi})")
        return lo, hi

    def _weights(self, j: int | None, kind: str) -> np.ndarray:
        """The ``[S, B]`` point counts that belong to detector/monitor
        *j*: members lacking it (zeros in the cube, NaN in the monitor
        stack) carry no weight."""
        if kind == "det":
            return (self.cnts * self.det_ok[:, j][:, None]
                    * ~self.bad[:, :, j])
        return self.cnts * ~np.isnan(self.mons[:, :, j])

    def _num(self, kind: str, j: int) -> np.ndarray:
        if kind == "det":
            return self.cube[:, :, j, :]
        return np.nan_to_num(self.mons[:, :, j], nan=0.0)

    def _mean(self, kind: str, j: int, members, bins) -> np.ndarray:
        """Pooled per-point mean over ``members`` x ``bins`` (index
        arrays/slices); the leading axes are summed, a trailing channel
        axis (detectors) is kept."""
        num = self._num(kind, j)[members][:, bins]
        w = self._weights(j, kind)[members][:, bins]
        n = w.sum(axis=(0, 1))
        s = num.sum(axis=(0, 1), dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, s / np.maximum(n, 1), np.nan)

    def points(self, b0: int | None = None, b1: int | None = None,
               sel=None) -> int:
        """The number of measured samples behind a bin selection (all
        members) - what the served ``n`` reports."""
        if sel is not None:
            return int(self.cnts[:, sel].sum())
        lo, hi = self._bin_range(b0, b1)
        return int(self.cnts[:, lo:hi].sum())

    def read_det(self, det: str, b0: int | None = None,
                 b1: int | None = None) -> np.ndarray:
        """The detector's ``[bins, C]`` spectra: per-point means pooled
        over the members (NaN where no member measured a bin)."""
        if det not in self.det_names:
            raise SampleStackError(
                f"detector {det} not in {self.det_names}")
        j = self.det_names.index(det)
        lo, hi = self._bin_range(b0, b1)
        num = self.cube[:, lo:hi, j, :].sum(axis=0, dtype=np.float64)
        n = self._weights(j, "det")[:, lo:hi].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n[:, None] > 0, num / np.maximum(n, 1)[:, None],
                            np.nan)

    def read_mon(self, mon: str, b0: int | None = None,
                 b1: int | None = None) -> np.ndarray:
        """A monitor counter's ``[bins]`` per-point means pooled over the
        members (members without the counter carry no weight; a bin no
        member measured is NaN)."""
        if mon not in self.mon_names:
            raise SampleStackError(
                f"monitor {mon} not in {self.mon_names}")
        j = self.mon_names.index(mon)
        lo, hi = self._bin_range(b0, b1)
        num = np.nan_to_num(self.mons[:, lo:hi, j], nan=0.0).sum(
            axis=0, dtype=np.float64)
        n = self._weights(j, "mon")[:, lo:hi].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, num / np.maximum(n, 1), np.nan)

    def member_mean(self, det: str, sel) -> np.ndarray:
        """``[S, C]`` per-point mean spectrum of each member over the bin
        selection *sel* (an int bin or a boolean/index mask) - the map's
        cell values. A member with no point in the selection (or without
        the detector) is a NaN row."""
        if det not in self.det_names:
            raise SampleStackError(
                f"detector {det} not in {self.det_names}")
        j = self.det_names.index(det)
        bins = [int(sel)] if np.isscalar(sel) else sel
        num = self.cube[:, bins, j, :].sum(axis=1, dtype=np.float64)
        n = self._weights(j, "det")[:, bins].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n[:, None] > 0, num / np.maximum(n, 1)[:, None],
                            np.nan)

    def pooled_mean(self, det: str, sel) -> np.ndarray:
        """``[C]`` per-point mean spectrum pooled over every member and
        the bin selection *sel* (the XRF panel's spectrum)."""
        if det not in self.det_names:
            raise SampleStackError(
                f"detector {det} not in {self.det_names}")
        j = self.det_names.index(det)
        bins = [int(sel)] if np.isscalar(sel) else sel
        return self._mean("det", j, slice(None), bins)