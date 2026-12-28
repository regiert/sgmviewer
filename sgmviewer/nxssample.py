"""Gen 1/2 sample synthesis (GEN12_PLAN.md phase G4b).

A *sample* group (G4a: one command run of one sample) is a series of
independent cscans, each acquired at its own position on the sample
(``xp``/``yp``; ``hex_x``/``hex_y`` only as a fallback, sign-flipped
because the readbacks run opposite). This module synthesizes the members
of one group into a single dataset:

* **position model** - each axis is clustered with a tolerance of 0.35 x
  the median positive step between distinct coordinates, giving integer
  ``(ix, iy)``; the group is classified ``grid`` / ``line`` / ``series``
  / ``single`` / ``sparse`` / ``nopos``.
* **energy synthesis** - each ``data/en`` axis is cleaned (keep points
  strictly above the running max: drops the settle duplicates, the few
  reversals and the constant tail the live writer leaves), then binned
  onto one uniform grid. The bin width is a *synthesis parameter* (the
  Groups tab offers it; ``None`` -> derived from the pooled point
  density: smallest "nice" width >= 1.3 x the pooled p95 step whose
  (scan, bin) empty-cell fraction stays under 1%). Per (scan, bin) we
  keep the ratio-of-sums ingredients - the monitor counters (I0, TEY,
  PD and their readback variants) - and a 256-channel spectrum **per
  SDD detector** (``sdd1..4`` kept separate, never summed, so the full
  XRF spectrum of each detector survives the binning and the group can
  be displayed as a gen3-style stack). The stored values are the files'
  raw values: the ``bkg`` attributes are constant per beamline setup
  (measured over prj38G13340: tey 5301, i0 12, pd 212 in every file)
  and contradict the stored signals (pd medians sit *at* their bkg;
  tey medians span both sides of theirs, so subtracting would make half
  the files negative) - the live writer's values are already corrected,
  and the viewer shows raw values too. Calibration is layered at serve
  time.
* **2D cmesh refusal** (G6a) - a ``cmesh en`` file is an energy x
  undulator-gap mesh: ``en`` zigzags through its range while ``gap``
  steps through tens of values, and the stack synthesis would silently
  collapse the gap axis and keep only part of the samples (measured on
  2023-12-10t12-46-53: 12.75% of the samples - the first ~10 of 61 gap
  passes). A member whose ``gap`` dataset varies beyond GAP_VARY_EPS is
  therefore excluded with a reason instead of truncated; the gap axis is
  reduced in bounded slices (a ``(5,)``-chunked cmesh axis costs 1.24 GB
  of transient HDF5 state on ``ds[:]``). These are the mesh map's (G6b)
  data, not a stack's.
* **2D mesh synthesis** (G6b) - a group whose members are *all* 2D en x
  gap meshes (:func:`synthesize_mesh`, reached when every stack member
  was excluded as mesh data) is synthesized onto a shared (gap segment x
  en bin) grid instead: the gap axis segments at jumps > GAP_STEP_EPS
  (contiguous index blocks, median centre), the members' en ranges union
  into one grid, and the detector spectra stream in row chunks into
  per-cell channel sums + sample counts. Every measured sample lands in
  the grid - nothing is dropped - and empty cells serve as NaN holes.
  The cache payload is ~4 KB per cell per detector, so the auto bin
  width keeps (segments x bins) under MESH_CELL_CAP.
* **cache** - the result is stored as one ``.npz`` keyed by (member
  ids + mtimes); a second open of an unchanged group is instant.
  Changing the bin width re-runs the synthesis (the cached cube is
  overwritten under the same key). The layout (stack cube vs mesh sums)
  follows the result's ``kind`` - the files decide it, never the key -
  so pre-G6b caches keep loading without a version bump.
Serving the cache is *not* here: a synthesized group is a virtual scan
(``-gid``) whose panels go through :mod:`sgmviewer.samplestack` (and
:func:`sgmviewer.viewer.get_mesh_map` for meshes) and the viewer's
sample serving functions (GEN12_PLAN G5c), so the legacy G4c
raster/spectrum helpers are gone.

Read-only on scan data; files are read sequentially (one open per
member), the datasets are small and uncompressed.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

__all__ = ["CACHE_VERSION", "clean_axis", "ramp_energy", "cluster_axis",
           "classify_positions", "position_model", "snap_drift",
           "choose_bin_width",
           "gap_segments", "choose_mesh_bin_width", "cache_key",
           "synthesize", "synthesize_mesh", "build", "load", "load_meta",
           "cache_path_for", "read_zpos", "NICE_WIDTHS"]

#: bump when the stored arrays or the binning rule change
#: (2: v1 subtracted the files' bkg attrs - wrong, they are constant
#:  setup constants that contradict the stored signals; v2 stores raw;
#:  3: G4c serving - meta carries zp / cluster indices / has_image,
#:  the emission axis joins the cache for the SDD ROI mapping;
#:  4: G5a - the SDD cube keeps every detector ([S, B, D, C], never
#:  summed) and the monitor counters join it as [S, B, M]; the bin
#:  width is a synthesis parameter recorded in meta;
#:  5: binning correctness - every sample is kept (energies between
#:  encoder updates are interpolated, not dropped) and the per-(member,
#:  bin) point counts + per-detector availability join the cache, so the
#:  served values are per-point means instead of sums whose bin
#:  occupancy printed a comb into the data;
#:  6: position drift snap - an axis spanning < DRIFT_SPAN is encoder
#:  drift around one position, not a raster: its members snap to the
#:  axis mean before clustering, so a line scan's constant axis is one
#:  centre (x_centres/y_centres/ix/iy and the served raster's shape
#:  change)
#:  7: position model - cluster_axis splits at the jitter/step gap (a
#:  2x10 grid whose values drift by 1 um per file used to mint one
#:  "centre" per file), classification runs on the cluster indices, a
#:  collinear sparse group becomes a line along its own axis, and gen1's
#:  per-point array positioners are read (centres/ix/iy/classification
#:  change)
CACHE_VERSION = 7

#: candidate bin widths, eV - the served grid picks the first that fits
#: the pooled point density (see choose_bin_width)
NICE_WIDTHS = (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)

#: a (scan, bin) cell with no counts is empty; a width is acceptable
#: while under this fraction of cells stays empty
MAX_EMPTY_FRAC = 0.01

_SDDS = ("sdd1", "sdd2", "sdd3", "sdd4")

#: monitor counters the synthesis keeps alongside the SDD detectors -
#: the XAS panel's non-SDD channels (I0 for normalisation, TEY/PD yields
#: and their readback variants). Engineering counters (aux, temp, clock)
#: are not XAS channels and stay out of the stack.
_MONS = ("i0", "io_r", "tey", "tey_r", "pd", "pd1_r")


# --------------------------------------------------------------------------- #
# positions
# --------------------------------------------------------------------------- #

def _pos_float(v) -> float | None:
    """A positioner value is a string in the archive ('-5.779800'); accept
    numbers too. gen1 stores the positioners as per-point readback arrays
    (one value per scan point, ~constant while the stage rests): the
    median of the finite values is the scan's position. None / unparsable
    / empty -> None (honest: no position)."""
    if v is None:
        return None
    if isinstance(v, np.ndarray) and v.ndim > 0:
        if v.size == 0:
            return None
        if v.size > 1:
            try:
                a = v.astype("f8")
            except (TypeError, ValueError):
                return None
            a = a[np.isfinite(a)]
            return float(np.median(a)) if a.size else None
        v = v.reshape(-1)[0]
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def read_positions(f, ent) -> tuple[float | None, float | None]:
    """(x, y) of one entry: ``xp``/``yp`` (the user-chosen axes), falling
    back to ``-hex_x``/``-hex_y`` (the hexapod readback runs opposite)."""
    smp = ent.get("sample") if hasattr(ent, "get") else None
    if smp is None:
        return None, None
    pos = smp.get("positioner") if hasattr(smp, "get") else None
    if pos is None:
        return None, None
    x = _pos_float(pos["xp"][()]) if "xp" in pos else None
    y = _pos_float(pos["yp"][()]) if "yp" in pos else None
    if x is None or y is None:
        hx = _pos_float(pos["hex_x"][()]) if "hex_x" in pos else None
        hy = _pos_float(pos["hex_y"][()]) if "hex_y" in pos else None
        if x is None and hx is not None:
            x = -hx
        if y is None and hy is not None:
            y = -hy
    return x, y


def read_zpos(f, ent) -> float | None:
    """The ``zp`` readback of one entry (the focus axis; the sample page
    shows it in the scan info). ``hex_z`` is deliberately *not* used as
    a fallback: unlike hex_x/hex_y there is no evidence for its sign
    convention, and every prod file surveyed carries ``zp``."""
    smp = ent.get("sample") if hasattr(ent, "get") else None
    if smp is None:
        return None
    pos = smp.get("positioner") if hasattr(smp, "get") else None
    if pos is None or "zp" not in pos:
        return None
    return _pos_float(pos["zp"][()])


#: the smallest multiplicative break in a coordinate axis's sorted gaps that
#: separates readout jitter from resolved stage steps
CLUSTER_RATIO = 10.0


def _cluster_tol(steps: list) -> float:
    """Merge tolerance for one axis from its sorted-unique-value gaps.

    A readback axis carries two kinds of gaps: jitter (the same position
    read slightly differently: 1e-6 .. 1e-3 mm) and resolved stage steps
    (>= ~0.05 mm in this archive). Their sizes sit orders of magnitude
    apart, so the largest multiplicative break in the sorted gaps is the
    boundary - provided the jitter side is below DRIFT_SPAN, the scale of
    stage-resolved motion (so a fine genuine raster is never merged).

    A fraction of the *median* gap (the previous rule) fails exactly when
    jitter dominates the gap list: a 2x10 grid whose values drift by 1 um
    per file has 18 jitter gaps and 1 real one, median = jitter, and every
    file minted its own "centre". Without a clean break (a regular grid,
    or gaps all of one kind) the median rule still applies."""
    if not steps:
        return 0.0
    sd = np.sort(np.asarray(steps, dtype="f8"))
    if sd.size >= 2:
        lo = np.maximum(sd[:-1], 1e-12)
        ratio = sd[1:] / lo
        i = int(np.argmax(ratio))
        if ratio[i] >= CLUSTER_RATIO:
            cut = float(np.sqrt(lo[i] * sd[i + 1]))
            if cut <= DRIFT_SPAN:
                return cut
    return 0.35 * float(np.median(sd))


def cluster_axis(vals: list) -> tuple[list[float], dict] | None:
    """Cluster one coordinate axis: distinct values closer than the jitter
    tolerance (:func:`_cluster_tol`) merge. Returns
    (centres, {value: index}) or None when there is nothing to cluster."""
    ok = sorted({v for v in vals if v is not None})
    if not ok:
        return None
    steps = [b - a for a, b in zip(ok, ok[1:]) if b - a > 0]
    tol = _cluster_tol(steps)
    groups: list[list[float]] = [[ok[0]]]
    for v in ok[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    centres = [float(np.mean(g)) for g in groups]
    index = {v: i for i, g in enumerate(groups) for v in g}
    return centres, index


#: A coordinate axis whose whole span is below this (mm) is encoder drift
#: around ONE position, not a resolved raster: the positioner readout runs
#: to a micron while the stage's resolved motion steps are orders of
#: magnitude larger. A line scan's fixed axis drifts by tens of nanometres
#: across its files, and cluster_axis - whose tolerance is a fraction of
#: the axis's own median step - then mints one "centre" per file: a single
#: position's drift became ten columns, inflating the group's raster to a
#: 10x10 grid whose x axis collapsed to a point.
DRIFT_SPAN = 0.01


def snap_drift(vals: list, span: float = DRIFT_SPAN) -> list:
    """Collapse a coordinate axis whose entire span is below *span*: its
    values are drift around one position, so every member shares the axis
    mean. A wider span is a resolved raster and passes through unchanged;
    ``None`` (no position) passes through whatever the span. Run this
    before :func:`cluster_axis` / :func:`classify_positions` so a constant
    axis reads as one coordinate, not as readout jitter."""
    ok = [v for v in vals if v is not None]
    if not ok or max(ok) - min(ok) >= span:
        return vals
    m = float(np.mean(ok))
    return [m if v is not None else None for v in vals]


def classify_positions(xs: list, ys: list) -> str:
    """grid / line / series / single / sparse / nopos for one group's
    members. Repeats at a position count as measurements (a radiation
    series), not as grid cells."""
    pos = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if not pos:
        return "nopos"
    uniq = set(pos)
    if len(uniq) == 1:
        return "single"
    nx = len({x for x, _ in uniq})
    ny = len({y for _, y in uniq})
    if nx == 1 or ny == 1:
        return "line"
    if len(uniq) <= 3 and len(pos) > len(uniq):
        return "series"
    return "grid" if len(pos) / (nx * ny) >= 0.5 else "sparse"


#: a sparse group counts as a line when every distinct position lies within
#: this fraction of the line's length (or DRIFT_SPAN, whichever is larger)
#: of the best-fit line
LINE_FIT_FRAC = 0.02


def _line_axis(xs: list, ys: list):
    """Fit a line through a group's distinct positions. Returns
    (x0, y0, ux, uy, s) - origin, unit direction and each member's signed
    distance along it (None for members without a position) - when every
    distinct position lies on one straight line, else None. Needs >= 3
    distinct positions (two always make a line, which says nothing)."""
    pts = [(i, x, y) for i, (x, y) in enumerate(zip(xs, ys))
           if x is not None and y is not None]
    uniq = sorted({(x, y) for _, x, y in pts})
    if len(uniq) < 3:
        return None
    a = np.asarray(uniq, dtype="f8")
    c = a.mean(axis=0)
    _, sv, vt = np.linalg.svd(a - c, full_matrices=False)
    u = vt[0]
    if u[np.argmax(np.abs(u))] < 0:           # a stable sign: first axis up
        u = -u
    along = (a - c) @ u
    length = float(along.max() - along.min())
    if length <= 0:
        return None
    perp = np.abs((a - c) @ vt[1])
    if float(perp.max()) > max(LINE_FIT_FRAC * length, DRIFT_SPAN):
        return None
    s = [None] * len(xs)
    for i, x, y in pts:
        s[i] = float((np.array([x, y]) - c) @ u)
    return float(c[0]), float(c[1]), float(u[0]), float(u[1]), s


def position_model(xs: list, ys: list) -> dict:
    """The lattice a group's member positions live on.

    Clusters each axis (jitter-tolerant), classifies the group *on the
    cluster indices* (raw values would read every jittered readout as its
    own position), and turns a collinear sparse group - a line scan
    along a tilted or diagonal stage axis, e.g. gen1's hexapod - into a
    ``line`` along its own axis: the x coordinate becomes the distance
    along the line and y a single row, so the served raster is a solid
    strip at the true step instead of an n x n scatter with n filled
    cells. Returns {classification, x_centres, y_centres, ix, iy,
    line_axis}; ``line_axis`` is None unless the line is not axis-aligned
    (then {"x0","y0","ux","uy","length"} lets a caller say what x means).
    Members without a position get ix = iy = None."""
    xs = snap_drift(xs)
    ys = snap_drift(ys)
    cx = cluster_axis(xs)
    cy = cluster_axis(ys)
    ix = [cx[1].get(v) if cx and v is not None else None for v in xs]
    iy = [cy[1].get(v) if cy and v is not None else None for v in ys]
    cls = classify_positions(ix, iy)
    line = None
    if cls == "sparse":
        fit = _line_axis(xs, ys)
        if fit is not None:
            x0, y0, ux, uy, s = fit
            cs = cluster_axis(s)
            if cs is not None and len(cs[0]) >= 3:
                cls = "line"
                length = max(s_ for s_ in s if s_ is not None) - min(
                    s_ for s_ in s if s_ is not None)
                line = {"x0": x0, "y0": y0, "ux": ux, "uy": uy,
                        "length": float(length)}
                cx = cs
                cy = ([0.0], {0.0: 0})
                ix = [cs[1].get(v) if v is not None else None for v in s]
                iy = [0 if v is not None else None for v in s]
    return {"classification": cls,
            "x_centres": (cx or ([], {}))[0],
            "y_centres": (cy or ([], {}))[0],
            "ix": ix, "iy": iy, "line_axis": line}


# --------------------------------------------------------------------------- #
# energy axes
# --------------------------------------------------------------------------- #

def _clean_mask(en: np.ndarray) -> np.ndarray:
    """True for the points of a measured axis that form its rising ramp:
    strictly above the running maximum. Drops the settle duplicates at
    the head, the few encoder reversals and the constant tail the live
    writer leaves (a 1582-point axis typically loses 3-4%)."""
    en = np.asarray(en, dtype="f8")
    if en.size == 0:
        return np.zeros(0, dtype=bool)
    keep = np.ones(en.size, dtype=bool)
    keep[1:] = en[1:] > np.maximum.accumulate(en)[:-1]
    return keep


def clean_axis(en: np.ndarray) -> np.ndarray:
    """The cleaned (rising-ramp) points of a measured axis."""
    en = np.asarray(en, dtype="f8")
    return en[_clean_mask(en)]


def ramp_energy(en: np.ndarray) -> tuple[int, int, np.ndarray]:
    """``(i0, i1, energy)`` for the samples ``[i0, i1)`` that lie on the
    scan's ramp, each with its own energy.

    The mono encoder updates more slowly than the DAQ samples: on a slow
    file nearly half of the raw ``en`` values repeat the previous one
    (stale), and a few reverse by the encoder jitter. Every one of those
    samples is a real measurement (their counts match their neighbours'),
    so dropping them - as :func:`clean_axis` does - throws away up to 40 %
    of the signal. Here the encoder *updates* (strict new maxima) are the
    anchors and every sample in between gets the energy interpolated by
    sample index (the DAQ runs at a constant rate), which is monotone
    non-decreasing by construction. The settle head before the first
    update and the parked tail after the last one carry no ramp energy and
    are excluded."""
    en = np.asarray(en, dtype="f8")
    keep = _clean_mask(en)
    anchors = np.flatnonzero(keep)
    if anchors.size < 2:
        return 0, 0, np.zeros(0)
    i0, i1 = int(anchors[0]), int(anchors[-1]) + 1
    e = np.interp(np.arange(i0, i1), anchors, en[anchors])
    return i0, i1, e


#: a ``gap`` dataset whose whole span exceeds this (mm) means the scan
#: swept the undulator gap across the energy fly - a 2D en x gap mesh, not
#: a 1D stack. Measured on the ``cmesh en`` population: real gap sweeps
#: step by >= 0.1 mm (spans of 0.2-30 mm), encoder jitter on a parked gap
#: is ~0.001 mm, so anything above this is a resolved second axis.
GAP_VARY_EPS = 0.05

#: a ``gap`` jump beyond this (mm) between consecutive samples starts a new
#: gap segment (the mesh's second axis): measured gap steps are >= 0.1 mm
#: while within-segment encoder jitter stays ~0.001 mm.
GAP_STEP_EPS = 0.02

#: the mesh synthesis streams the detector spectra in row chunks of this
#: size (measured: a full 4-detector stream of the 971639-point prod file
#: runs in ~22 s at this chunk size, I/O bound, flat memory).
MESH_CHUNK = 16384

#: (gap segments x en bins) cell cap for the auto bin width: the per-cell
#: channel sums are the cache's payload (~4 KB per cell per detector at
#: 256 channels), so the cap keeps a mesh cache around half a GB per
#: detector-set. An explicit width is honoured whatever it costs - the cap
#: only guides the auto guess, never the data.
MESH_CELL_CAP = 131072

#: more gap segments than this is encoder chatter, not a swept second
#: axis: refused with a reason rather than a pathological grid.
MESH_MAX_SEG = 512


class Mesh2DExcluded(ValueError):
    """A member excluded because it is 2D en x gap mesh data: the stack
    synthesis cannot represent it (it would collapse the gap axis and keep
    only part of the samples), so :func:`synthesize` excludes it with this
    type - the web layer turns an all-mesh group into a mesh synthesis
    (G6b) instead of a refusal."""


def _read_en_sliced(ds, slice_size: int = 32768) -> np.ndarray:
    """The whole 1-D dataset (``en``) in bounded slices, float64. A direct
    ``ds[:]`` on the archive's ``(5,)``-chunked cmesh axes makes HDF5 build
    gigabytes of transient state in one go (measured: 1.24 GB resident on a
    971639-point axis); bounded slices keep the peak flat (~165 MB)."""
    n = int(ds.shape[0])
    if n <= slice_size:
        return np.asarray(ds[:n], dtype="f8")
    parts = [np.asarray(ds[i0:i0 + slice_size], dtype="f8")
             for i0 in range(0, n, slice_size)]
    return np.concatenate(parts)


def _axis_ptp(ds, slice_size: int = 32768) -> float:
    """``max - min`` of a 1-D dataset, read in bounded slices and reduced on
    the fly - the whole axis never resides in memory (same ``(5,)``-chunk
    trap as :func:`_read_en_sliced`). Used to ask "does ``gap`` vary?"
    without assembling a second multi-hundred-thousand-point array."""
    lo = hi = None
    for i0 in range(0, int(ds.shape[0]), slice_size):
        part = np.asarray(ds[i0:i0 + slice_size], dtype="f8")
        if part.size == 0:
            break
        pmin, pmax = float(part.min()), float(part.max())
        lo = pmin if lo is None else min(lo, pmin)
        hi = pmax if hi is None else max(hi, pmax)
    return (hi - lo) if lo is not None else 0.0


def _axis_max_jump(ds, slice_size: int = 32768) -> float:
    """Largest ``|x[i+1] - x[i]|`` of a 1-D dataset, in bounded slices (the
    last value of a slice carries into the next so a jump on a slice
    boundary is not missed). Separates a *stepped* axis (resolved jumps:
    an undulator-gap pass boundary) from a smooth ramp (every step tiny):
    their ``max - min`` can be identical."""
    prev = None
    worst = 0.0
    for i0 in range(0, int(ds.shape[0]), slice_size):
        part = np.asarray(ds[i0:i0 + slice_size], dtype="f8")
        if part.size == 0:
            break
        if prev is not None:
            part = np.concatenate([[prev], part])
        if part.size > 1:
            worst = max(worst, float(np.abs(np.diff(part)).max()))
        prev = float(part[-1])
    return worst


def _command_verb(ent) -> str:
    """First word of the entry's SPEC command, lower-cased ('' if absent)."""
    from . import nxsread
    try:
        words = str(nxsread._read_ds(ent, "command") or "").split()
    except Exception:                       # noqa: BLE001 - best effort
        return ""
    return words[0].lower() if words else ""


def choose_bin_width(axes: list[np.ndarray]) -> float:
    """The smallest 'nice' width >= 1.3 x the pooled p95 step whose
    (scan, bin) empty-cell fraction over the common window stays under
    MAX_EMPTY_FRAC. When no width satisfies the contract the one with
    the smallest empty fraction wins (reported, never hidden)."""
    steps = np.concatenate([np.diff(a) for a in axes if a.size > 1])
    if steps.size == 0:
        return NICE_WIDTHS[-1]
    need = 1.3 * float(np.percentile(steps, 95))
    lo = max(float(a[0]) for a in axes)
    hi = min(float(a[-1]) for a in axes)
    if hi <= lo:
        return NICE_WIDTHS[-1]
    best = None
    for w in NICE_WIDTHS:
        if w < need:
            continue
        nb = int(np.ceil((hi - lo) / w))
        empty = 0
        tot = 0
        for a in axes:
            idx = np.floor((a - lo) / w).astype(int)
            idx = idx[(idx >= 0) & (idx <= nb)]
            idx = np.minimum(idx, nb - 1)   # right edge joins the last bin
            cnt = np.bincount(idx, minlength=nb)
            empty += int((cnt == 0).sum())
            tot += nb
        frac = empty / tot if tot else 1.0
        if best is None or frac < best[1]:
            best = (w, frac)
        if frac < MAX_EMPTY_FRAC:
            return w
    return best[0] if best else NICE_WIDTHS[-1]


# --------------------------------------------------------------------------- #
# synthesis
# --------------------------------------------------------------------------- #

def _locate(ent, name, holder: str):
    """Dataset *name* inside the entry's group *holder* ('data',
    'instrument/fluorescence', ...), or None."""
    node = ent
    for p in holder.split("/"):
        node = node.get(p) if hasattr(node, "get") else None
        if node is None:
            return None
    try:
        return node[name] if name in node else None
    except (KeyError, OSError, ValueError, TypeError):
        return None


def _locate_monitor(ent, name):
    """A monitor counter: ``data/<name>`` first (gen2, and gen1's io_r),
    then one and two levels down in the instrument groups (gen1 keeps
    ``pd1_r`` / ``tey_r`` in ``instrument/absorbed_beam``) - the same
    order :mod:`nxsstack` resolves them in for single files."""
    ds = _locate(ent, name, "data")
    if ds is not None:
        return ds
    try:
        groups = [k for k in ent.keys()
                  if k != "data" and not k.startswith("__")]
    except (OSError, ValueError, TypeError):
        return None
    for grp in groups:
        node = ent.get(grp)
        if node is None or not hasattr(node, "keys"):
            continue
        try:
            if name in node and hasattr(node[name], "shape"):
                return node[name]
            for g2 in node.keys():
                sub = node[g2]
                if hasattr(sub, "keys") and name in sub:
                    return sub[name]
        except (KeyError, OSError, ValueError, TypeError):
            continue
    return None


def _read_one(path: str) -> dict:
    """One member file: positions (x, y, z) + cleaned en axis + a 256-ch
    spectrum **per SDD detector** (``sdds``, kept separate - the full XRF
    spectrum of each detector is the point of the synthesis) + the
    monitor counters (``mons``: I0/TEY/PD and variants) + the emission
    axis (the SDD ROI mapping) + whether the file carries a microscope
    photo. Raises on unreadable files and on 2D en x gap cmesh scans (the
    caller records the reason and moves on)."""
    import h5py
    with h5py.File(path, "r", libver="latest") as f:
        names = sorted(k for k in f.keys()
                       if k.startswith("entry") and not k.startswith("__"))
        if not names:
            raise ValueError("no entry* group")
        ent = f[names[0]]
        x, y = read_positions(f, ent)
        z = read_zpos(f, ent)
        d = ent["data"]
        # G6a: 2D cmesh en x gap detection. A cmesh sweeps the undulator
        # gap in resolved passes across the energy fly: a 2D mesh the
        # stack synthesis cannot represent (it ignores gap, collapsing the
        # second axis, and the ramp's record window keeps only part of
        # the samples - measured: 12.75% on a 61-gap-pass file). Refuse
        # instead of truncating silently. The gap axis is reduced in
        # bounded slices (the same (5,)-chunk trap as en: a whole-array
        # ds[:] costs 1.24 GB of transient HDF5 state).
        #
        # A gap that merely TRACKS the energy is not a mesh: an ordinary
        # cscan's undulator follows the mono, so gap ranges over ~0.5 mm
        # (measured: AlPO4 cscan en 1550-1610, 513 distinct values) in
        # steps of ~0.001 mm. That varies beyond GAP_VARY_EPS yet has no
        # resolved jump - a plain stack, and the synthesis keeps every
        # sample. Refuse only on resolved steps, or on a mesh command
        # (where a smooth gap is still unrepresentable).
        if "gap" in d and _axis_ptp(d["gap"]) > GAP_VARY_EPS and (
                _command_verb(ent) in ("cmesh", "mesh")
                or _axis_max_jump(d["gap"]) > GAP_STEP_EPS):
            raise Mesh2DExcluded(
                "2D energy x undulator-gap cmesh scan (gap varies): the "
                "stack synthesis would silently collapse the gap axis and "
                "keep only part of the samples - refusing rather than "
                "truncating; this scan is mesh-map data")
        # sliced read: the (5,)-chunked cmesh en axes make a whole-array
        # ds[:] cost 1.24 GB of transient HDF5 state (measured)
        en_raw = _read_en_sliced(d["en"])
        n = en_raw.size
        i0, i1, en = ramp_energy(en_raw)
        if en.size < 2:
            raise ValueError("empty energy axis")

        def rows(ds, cast):
            """A per-point array aligned to the en axis and sliced to the
            ramp. The live writer occasionally leaves a short tail; rather
            than guess the alignment, such a file is excluded with a
            reason."""
            v = ds[:].astype(cast)
            if v.size < n:
                raise ValueError("per-point tail shorter than en axis")
            return v[:n][i0:i1]

        # detectors: each sddN is its own [n_clean, C] spectrum - never
        # summed, so every detector's full XRF spectrum survives. gen2
        # mirrors them into data/; gen1 holds them ONLY in
        # instrument/fluorescence (so "no sdd detectors" excluded every
        # gen1 member before)
        sdds: dict = {}
        nch = None
        for s in _SDDS:
            ds = _locate(ent, s, "data")
            if ds is None:
                ds = _locate(ent, s, "instrument/fluorescence")
            if ds is not None:
                a = rows(ds, "f4")
                sdds[s] = a
                nch = a.shape[1] if nch is None else nch
        if not sdds:
            raise ValueError("no sdd detectors")
        # monitor counters (the XAS panel's non-SDD channels)
        mons: dict = {}
        for m in _MONS:
            ds = _locate_monitor(ent, m)
            if ds is not None:
                mons[m] = rows(ds, "f8")
        smp = ent.get("sample")
        out = {"x": x, "y": y, "z": z, "en": en, "n_raw": n,
               "sdds": sdds, "mons": mons, "nch": int(nch),
               "em": (d["emission"][:].astype("f8")
                      if "emission" in d else None),
               "has_image": bool(smp is not None and hasattr(smp, "get")
                                 and smp.get("image") is not None)}
        return out


def synthesize(members: list[dict], bin_w: float | None = None,
               progress=None, cancel=None) -> dict:
    """Read + bin one group's members. *members* is
    [{"id", "name", "path"}] in time order. *bin_w* is the excitation bin
    width in eV (``None`` -> :func:`choose_bin_width` auto-guess). Returns
    the cache-ready dict: meta + arrays (per-detector cube [S, B, D, C],
    monitor sums [S, B, M], edges [B+1], emission axis [C] or None,
    det_names / mon_names)."""
    total = len(members)
    reads = []
    for i, m in enumerate(members):
        if cancel is not None and cancel.is_set():
            return {"cancelled": True, "done": i, "total": total}
        row = dict(m)
        try:
            row.update(_read_one(m["path"]))
            row["status"] = "ok"
        except Exception as exc:                # noqa: BLE001 - one bad file
            row["status"] = "excluded"
            row["reason"] = str(exc)
            # the 2D cmesh members are flagged so the web layer can turn
            # an all-2D group into a mesh synthesis instead of a refusal
            row["mesh2d"] = isinstance(exc, Mesh2DExcluded)
        reads.append(row)
        if progress is not None:
            progress({"stage": "reading", "done": i + 1, "total": total,
                      "current": m["name"]})
    ok = [r for r in reads if r["status"] == "ok"]
    if not ok:
        return {"cancelled": False, "meta_only": {"members": reads},
                "done": total, "total": total}
    # Position drift: an axis whose whole span is encoder noise around one
    # position (snap_drift) reads as that single coordinate from here on -
    # clustering, classification and the served raster all see one
    # position, not one "centre" per file's readout jitter. The raw x/y
    # stay in the meta as the honest record of what each file carried.
    for r, xv, yv in zip(ok, snap_drift([r["x"] for r in ok]),
                         snap_drift([r["y"] for r in ok])):
        r["xs"], r["ys"] = xv, yv
    axes = [r["en"] for r in ok]
    w = float(bin_w) if bin_w else choose_bin_width(axes)
    lo = max(float(a[0]) for a in axes)
    hi = min(float(a[-1]) for a in axes)
    if hi <= lo:                      # disjoint windows: nothing common
        for r in reads:
            if r["status"] == "ok":
                r["status"] = "excluded"
                r["reason"] = "energy window disjoint from the others"
        return {"cancelled": False, "meta_only": {"members": reads,
                                                  "bin_w": w},
                "done": total, "total": total}
    nb = int(np.ceil((hi - lo) / w + 1e-9))
    if progress is not None:
        progress({"stage": "binning", "done": 0, "total": total,
                  "current": None})
    nch = max(r["nch"] for r in ok)
    S = len(ok)
    # detectors: the union across members in sdd1..sdd4 order; a member
    # without one keeps zeros for it (the gen3 convention for a mid-stack
    # gap - never interpolated). Monitors: the union in _MONS order.
    det_names = [s for s in _SDDS if any(s in r["sdds"] for r in ok)]
    mon_names = [m for m in _MONS if any(m in r["mons"] for r in ok)]
    cube = np.zeros((S, nb, len(det_names), nch), dtype="f4")
    mons = np.full((S, nb, len(mon_names)), np.nan, dtype="f4")
    # points that fell in each (member, bin): the denominator of every
    # served mean (a bin holds 2 or 3 or 4 samples depending on where the
    # ramp's phase sits - a plain sum would print that into the data)
    cnts = np.zeros((S, nb), dtype="i4")
    det_ok = np.zeros((S, len(det_names)), dtype=bool)
    det_ix = {s: j for j, s in enumerate(det_names)}
    mon_ix = {m: j for j, m in enumerate(mon_names)}
    ch_ar = np.arange(nch, dtype=np.int64)[None, :]
    for si, r in enumerate(ok):
        if cancel is not None and cancel.is_set():
            return {"cancelled": True, "done": si, "total": total}
        # points of this member inside the common window only: members
        # scanned over slightly different ranges, and their out-of-window
        # points contribute nothing (counted in n_out, never silent)
        idx = np.floor((r["en"] - lo) / w).astype(int)
        keep = (idx >= 0) & (idx <= nb)
        idx = np.minimum(idx[keep], nb - 1)   # right edge joins last bin
        cnt = np.bincount(idx, minlength=nb)
        cnts[si] = cnt
        for m in mon_names:
            vals = r["mons"].get(m)
            if vals is not None:
                mons[si, :, mon_ix[m]] = np.bincount(
                    idx, weights=vals[keep], minlength=nb)
        # one bincount per detector over a flattened (bin, channel) index
        flat = idx[:, None] * nch + ch_ar
        for s in det_names:
            arr = r["sdds"].get(s)
            if arr is None:
                continue                      # zeros, never interpolated
            det_ok[si, det_ix[s]] = True
            cube[si, :, det_ix[s], :] = np.bincount(
                flat.ravel(), weights=arr[keep].ravel(),
                minlength=nb * nch).reshape(nb, nch)
        r["n_bins"] = nb
        r["n_empty"] = int((cnt == 0).sum())
        r["lo"] = float(r["en"][0])
        r["hi"] = float(r["en"][-1])
        r["n_points"] = int(r["en"].size)
        r["n_out"] = int((~keep).sum())
        if progress is not None:
            progress({"stage": "binning", "done": si + 1, "total": total,
                      "current": r["name"]})
    pm = position_model([r["xs"] for r in ok], [r["ys"] for r in ok])
    lattice = {id(r): (pm["ix"][k], pm["iy"][k]) for k, r in enumerate(ok)}
    # the emission axis: identical on every gen2 file of a setup (one
    # SDD calibration); when members disagree the first axis is used and
    # the mismatch is flagged, never hidden
    ems = [r["em"] for r in ok if r.get("em") is not None]
    em = ems[0] if ems else None
    em_mismatch = bool(ems) and any(
        a.shape != em.shape or not np.array_equal(a, em) for a in ems[1:])
    meta = {
        "bin_w": w, "lo": lo, "hi": hi, "n_bins": nb, "nch": nch,
        "det_names": det_names, "mon_names": mon_names,
        "classification": pm["classification"],
        "line_axis": pm["line_axis"],
        "x_centres": pm["x_centres"], "y_centres": pm["y_centres"],
        "em_n": len(ems), "em_mismatch": em_mismatch,
        "em_lo": float(em[0]) if em is not None and em.size else None,
        "em_hi": float(em[-1]) if em is not None and em.size else None,
        "members": [{**{k: r.get(k) for k in
                        ("id", "name", "x", "y", "z", "status", "reason",
                         "n_points", "n_out", "n_empty", "lo", "hi",
                         "has_image")},
                     # cluster indices: where the member sits on the
                     # served raster (None: excluded or no position);
                     # the snapped coordinate, so a drift axis indexes
                     # into its single centre
                     "ix": (lattice[id(r)][0]
                            if r.get("status") == "ok" else None),
                     "iy": (lattice[id(r)][1]
                            if r.get("status") == "ok" else None)}
                    for r in reads],
    }
    return {"cancelled": False, "meta": meta, "em": em,
            "cube": cube, "mons": mons, "cnts": cnts, "det_ok": det_ok,
            "det_names": det_names, "mon_names": mon_names,
            "edges": lo + w * np.arange(nb + 1),
            "done": total, "total": total}


# --------------------------------------------------------------------------- #
# 2D en x gap mesh synthesis (G6b)
# --------------------------------------------------------------------------- #

def gap_segments(gap, eps: float = GAP_STEP_EPS):
    """(labels, centres, n_seg) for a measured ``gap`` axis: contiguous
    index blocks separated by jumps beyond ``eps`` (mm) are the gap
    segments - the mesh's second axis. Measured structure (prod file
    2023-12-10t12-46-53): gap steps by >= 0.1 mm between ~16k-sample
    blocks while within-block encoder jitter stays ~0.001 mm. A segment's
    centre is its median gap - robust to the jitter riding the readback."""
    gap = np.asarray(gap, dtype="f8")
    n = int(gap.size)
    if n == 0:
        return np.zeros(0, dtype="i4"), np.zeros(0), 0
    if n == 1:
        return np.zeros(1, dtype="i4"), gap.copy(), 1
    brk = np.flatnonzero(np.abs(np.diff(gap)) > eps) + 1
    starts = np.concatenate([[0], brk])
    stops = np.concatenate([brk, [n]])
    centres = np.array([float(np.median(gap[a:b]))
                        for a, b in zip(starts, stops)])
    labels = np.repeat(np.arange(starts.size, dtype="i4"), stops - starts)
    return labels, centres, int(starts.size)


def choose_mesh_bin_width(span: float, n_seg: int) -> float:
    """The smallest 'nice' width keeping (gap segments x en bins) under
    :data:`MESH_CELL_CAP`: the per-cell channel sums are the mesh cache's
    payload, so the cap keeps it around half a GB. An explicit width is
    honoured whatever it costs - the cap only guides the auto guess. When
    even the widest nice width overflows, that width is returned and the
    cell count rides in the meta (reported, never hidden)."""
    span = max(float(span), 0.0)
    n_seg = max(1, int(n_seg))
    for w in NICE_WIDTHS:
        nb = max(1, int(np.ceil(span / w)))
        if n_seg * nb <= MESH_CELL_CAP:
            return w
    return NICE_WIDTHS[-1]


def _mesh_entry(f):
    """The file's first ``entry*`` group (same convention as
    :func:`_read_one`)."""
    names = sorted(k for k in f.keys()
                   if k.startswith("entry") and not k.startswith("__"))
    if not names:
        raise ValueError("no entry* group")
    return f[names[0]]


def _mesh_member_axes(path: str) -> dict:
    """Validate one member as a 2D en x gap mesh and read its axes:
    ``en`` (the fly axis, resident float64 - the sliced read, never a
    whole-array ``ds[:]``), the gap segmentation (labels + per-segment
    centres + index ranges), the en range, the present SDD detectors with
    their channel count, and the emission axis. Raises on anything that
    is not a mesh member (the caller records the reason and moves on)."""
    import h5py
    with h5py.File(path, "r", libver="latest") as f:
        d = _mesh_entry(f)["data"]
        if "en" not in d:
            raise ValueError("no en dataset")
        if "gap" not in d:
            raise ValueError("no gap dataset - not a 2D en x gap mesh")
        gap = _read_en_sliced(d["gap"])
        if _axis_ptp(d["gap"]) <= GAP_VARY_EPS:
            raise ValueError("gap does not vary - not a 2D en x gap mesh")
        en = _read_en_sliced(d["en"])
        n = int(en.size)
        if n < 2:
            raise ValueError("empty energy axis")
        if not np.isfinite(en).all():
            raise ValueError("en axis carries non-finite energies")
        if gap.size < n:
            raise ValueError("gap axis shorter than en axis")
        # the fly axis defines the sample count: gap rows past it are not
        # samples (segment everything within [0, n) so the index ranges
        # and the en axis never disagree)
        gap = gap[:n]
        if not np.isfinite(gap).all():
            raise ValueError("gap axis carries non-finite readbacks")
        labels, centres, n_seg = gap_segments(gap)
        if n_seg < 2:
            raise ValueError("gap has no resolved steps - not a 2D mesh")
        if n_seg > MESH_MAX_SEG:
            raise ValueError(
                f"gap splits into {n_seg} segments (> {MESH_MAX_SEG}): "
                "encoder chatter, not a swept second axis")
        det_member = []
        nch = None
        for s in _SDDS:
            if s in d:
                ds = d[s]
                if ds.ndim != 2:
                    raise ValueError(f"{s} is not a per-point spectrum")
                if int(ds.shape[0]) < n:
                    raise ValueError(f"{s} rows shorter than en axis")
                det_member.append(s)
                nch = int(ds.shape[1]) if nch is None else nch
        if not det_member:
            raise ValueError("no sdd detectors")
        # segment index ranges from the labels (contiguous ascending runs)
        starts = np.concatenate([[0], np.flatnonzero(np.diff(labels)) + 1])
        stops = np.concatenate([starts[1:], [n]])
        return {"en": en, "n_raw": n, "en_lo": float(en.min()),
                "en_hi": float(en.max()), "n_seg": n_seg,
                "gap_centres": centres, "seg_ranges": list(
                    zip(starts.tolist(), stops.tolist())),
                "gap_lo": float(np.min(centres)),
                "gap_hi": float(np.max(centres)),
                "det_member": det_member, "nch": int(nch),
                "em": (d["emission"][:].astype("f8")
                       if "emission" in d else None)}


def synthesize_mesh(members: list[dict], bin_w: float | None = None,
                    progress=None, cancel=None) -> dict:
    """The 2D en x gap mesh synthesis (G6b): what :func:`synthesize`
    refuses, this builds. Every member is a ``cmesh en`` energy fly x
    undulator-gap mesh; the result is the per-cell (gap segment x en bin)
    channel sums + sample counts for every SDD detector - the payload the
    mesh map serves (x = energy, y = gap, colour = ROI mean).

    Structure: pass 1 reads and validates every member's axes (no detector
    data yet); the members' en ranges union into one energy grid and their
    gap-segment centres cluster (GAP_STEP_EPS) into the shared gap rows;
    pass 2 re-opens each file and streams the detector spectra in
    :data:`MESH_CHUNK` row chunks, segment by segment (segments are
    contiguous index blocks, so a chunk's samples bin onto one row at a
    time - a per-chunk bincount over (bin x channel), never a whole-array
    read). Cells no sample falls into stay counts-0: serving turns them
    into NaN holes, never interpolation. Every measured sample lands in
    the grid - unlike the stack path there is no ramp window and nothing
    is dropped.

    Returns the cache-ready dict (meta ``kind: "mesh"`` + sums
    [G, B, D, C], cnts [G, B, D], det_ok, gap centres, en edges, emission
    axis, det_names) or a ``meta_only`` result when no member is a mesh."""
    total = len(members)
    reads = []
    for i, m in enumerate(members):
        if cancel is not None and cancel.is_set():
            return {"cancelled": True, "done": i, "total": total}
        row = dict(m)
        try:
            row.update(_mesh_member_axes(m["path"]))
            row["status"] = "ok"
        except Exception as exc:                # noqa: BLE001 - one bad file
            row["status"] = "excluded"
            row["reason"] = str(exc)
        reads.append(row)
        if progress is not None:
            progress({"stage": "reading", "done": i + 1, "total": total,
                      "current": m["name"]})
    ok = [r for r in reads if r["status"] == "ok"]
    if not ok:
        return {"cancelled": False, "meta_only": {"members": reads},
                "done": total, "total": total}
    # uniform channel count across the pooled members: a member with fewer
    # channels would dilute the per-cell means (its samples counted, its
    # missing channels zero) - excluded with a reason, never pooled
    nch_max = max(int(r["nch"]) for r in ok)
    for r in ok:
        if int(r["nch"]) != nch_max:
            r["status"] = "excluded"
            r["reason"] = (f"channel count {int(r['nch'])} differs from "
                           f"the group's {nch_max}")
    ok = [r for r in reads if r["status"] == "ok"]
    if not ok:
        return {"cancelled": False, "meta_only": {"members": reads},
                "done": total, "total": total}
    # the shared grids: en = union of the members' ranges; gap rows = the
    # members' segment centres clustered together (a member that does not
    # cover a row leaves holes, never fabricates them)
    lo = min(float(r["en_lo"]) for r in ok)
    hi = max(float(r["en_hi"]) for r in ok)
    pairs = sorted((float(c), ri, si)
                   for ri, r in enumerate(ok)
                   for si, c in enumerate(r["gap_centres"]))
    clusters: list = []                    # [{"sum", "n"}] per gap row
    row_of: dict = {}
    for c, ri, si in pairs:
        if clusters and c - clusters[-1]["sum"] / clusters[-1]["n"] \
                <= GAP_STEP_EPS:
            clusters[-1]["sum"] += c
            clusters[-1]["n"] += 1
            ci = len(clusters) - 1
        else:
            clusters.append({"sum": c, "n": 1})
            ci = len(clusters) - 1
        row_of[(ri, si)] = ci
    gap_centres = [cl["sum"] / cl["n"] for cl in clusters]
    G = len(gap_centres)
    if G > MESH_MAX_SEG:
        for r in reads:
            if r["status"] == "ok":
                r["status"] = "excluded"
                r["reason"] = (f"gap segments across members total {G} "
                               f"(> {MESH_MAX_SEG}): encoder chatter")
        return {"cancelled": False, "meta_only": {"members": reads},
                "done": total, "total": total}
    for ri, r in enumerate(ok):
        r["rows"] = [row_of[(ri, si)] for si in range(int(r["n_seg"]))]
    w = float(bin_w) if bin_w else choose_mesh_bin_width(hi - lo, G)
    nb = max(1, int(np.ceil((hi - lo) / w + 1e-9)))
    nch = nch_max
    det_names = [s for s in _SDDS
                 if any(s in r["det_member"] for r in ok)]
    det_ix = {s: j for j, s in enumerate(det_names)}
    sums = np.zeros((G, nb, len(det_names), nch), dtype="f4")
    cnts = np.zeros((G, nb, len(det_names)), dtype="i4")
    det_ok = np.zeros((len(ok), len(det_names)), dtype=bool)
    ch_ar = np.arange(nch, dtype=np.int32)[None, :]
    if progress is not None:
        progress({"stage": "binning", "done": 0, "total": len(ok),
                  "current": None})
    for ri, r in enumerate(ok):
        if cancel is not None and cancel.is_set():
            return {"cancelled": True, "done": ri, "total": total}
        import h5py
        with h5py.File(r["path"], "r", libver="latest") as f:
            d = _mesh_entry(f)["data"]
            en = r["en"]
            for s in det_names:
                if s not in r["det_member"]:
                    continue              # zeros, never interpolated
                di = det_ix[s]
                ds = d[s]
                for g, (a, b) in zip(r["rows"], r["seg_ranges"]):
                    for i0 in range(a, b, MESH_CHUNK):
                        i1 = min(i0 + MESH_CHUNK, b)
                        idx = np.floor((en[i0:i1] - lo) / w).astype("i8")
                        np.clip(idx, 0, nb - 1, out=idx)
                        # right edge joins the last bin; the union window
                        # means no sample is ever outside [lo, hi]
                        flat = (idx[:, None] * nch
                                + ch_ar).astype("i4").ravel()
                        bc = np.bincount(
                            flat,
                            weights=np.asarray(ds[i0:i1],
                                               dtype="f8").ravel(),
                            minlength=nb * nch)
                        sums[g, :, di, :] += bc.reshape(nb, nch)
                        cnts[g, :, di] += np.bincount(idx, minlength=nb)
                det_ok[ri, di] = True
        r["n_points"] = int(r["en"].size)
        r["lo"] = r["en_lo"]
        r["hi"] = r["en_hi"]
        if progress is not None:
            progress({"stage": "binning", "done": ri + 1,
                      "total": len(ok), "current": r["name"]})
    # the emission axis: identical on every gen2 file of a setup (one SDD
    # calibration); when members disagree the first axis is used and the
    # mismatch is flagged, never hidden
    ems = [r.get("em") for r in ok if r.get("em") is not None]
    em = ems[0] if ems else None
    em_mismatch = bool(ems) and any(
        a.shape != em.shape or not np.array_equal(a, em) for a in ems[1:])
    meta = {
        "kind": "mesh",
        "bin_w": w, "lo": lo, "hi": hi, "n_bins": nb, "nch": nch,
        "det_names": det_names, "mon_names": [],
        "gap_centres": gap_centres, "n_seg": G,
        "cells": G * nb,
        "em_n": len(ems), "em_mismatch": em_mismatch,
        "em_lo": float(em[0]) if em is not None and em.size else None,
        "em_hi": float(em[-1]) if em is not None and em.size else None,
        "members": [{**{k: r.get(k) for k in
                        ("id", "name", "status", "reason", "n_points",
                         "lo", "hi", "n_seg", "gap_lo", "gap_hi")}}
                    for r in reads],
    }
    return {"cancelled": False, "kind": "mesh", "meta": meta, "em": em,
            "sums": sums, "cnts": cnts, "det_ok": det_ok,
            "det_names": det_names,
            "gap": np.asarray(gap_centres, dtype="f8"),
            "edges": lo + w * np.arange(nb + 1),
            "done": total, "total": total}


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #

def cache_path_for(cache_dir: str, key: str) -> str:
    return os.path.join(cache_dir, f"{key}.npz")


def cache_key(project: str, group_id: int, members: list[dict],
              mtimes: list, bin_w: float | None = None) -> str:
    """The cache file's name: the members' ids + mtimes and - G7b, when
    *bin_w* is given - the synthesized energy spacing. Each spacing of a
    selection is then its own cache: rebuilding at another width keeps
    the earlier dataset, and switching back to it is a lookup, not a
    rebuild. *bin_w* omitted hashes exactly as before G7b, so the
    width-less caches of pre-G7b builds keep resolving (the web layer
    records each build's width and falls back to this key only while no
    width is recorded)."""
    h = hashlib.sha256()
    h.update(f"{project}:{group_id}:v{CACHE_VERSION}".encode())
    for m, mt in zip(members, mtimes):
        h.update(f"{m['id']}:{m['name']}:{mt}".encode())
    if bin_w is not None:
        h.update(f"bw:{float(bin_w):.12g}".encode())
    return h.hexdigest()[:32]


def build(cache_dir: str, key: str, result: dict) -> str:
    """Store a synthesis result; returns the cache path. The layout is
    chosen by the result's ``kind``: a stack cube (the default) or a G6b
    mesh (per-cell channel sums + counts). Both live under one cache key
    (member ids + mtimes) - the kind follows the files, never the key, so
    no version bump: a pre-G6b cache keeps loading as a stack."""
    os.makedirs(cache_dir, exist_ok=True)
    path = cache_path_for(cache_dir, key)
    tmp = path + ".tmp.npz"
    em = result.get("em")
    if result.get("kind") == "mesh":
        np.savez(tmp, sums=result["sums"], cnts=result["cnts"],
                 det_ok=result["det_ok"],
                 det_names=json.dumps(result["det_names"]).encode(),
                 gap=np.asarray(result["gap"], dtype="f8"),
                 edges=result["edges"],
                 em=np.zeros(0) if em is None else np.asarray(em),
                 meta=json.dumps(result["meta"]).encode())
    else:
        np.savez(tmp, cube=result["cube"], mons=result["mons"],
                 cnts=result["cnts"], det_ok=result["det_ok"],
                 det_names=json.dumps(result["det_names"]).encode(),
                 mon_names=json.dumps(result["mon_names"]).encode(),
                 edges=result["edges"],
                 em=np.zeros(0) if em is None else np.asarray(em),
                 meta=json.dumps(result["meta"]).encode())
    os.replace(tmp, path)
    return path


def load(path: str) -> dict | None:
    """A stored synthesis, or None when missing/corrupt (a pre-G5a v3
    cache lacks the per-detector arrays and reads as None here, so the
    group simply rebuilds at the new layout). The ``kind`` key ("mesh" /
    "stack") discriminates the layouts: a cache built before G6b has no
    ``sums`` and loads as a stack; mesh arrays only exist on meshes."""
    try:
        with np.load(path, allow_pickle=False) as z:
            em = z["em"] if "em" in z.files else None
            em = em if em is not None and em.size else None
            out = {"meta": json.loads(bytes(z["meta"]).decode()),
                   "em": em}
            if "sums" in z.files:
                out.update(kind="mesh", sums=z["sums"], cnts=z["cnts"],
                           det_ok=z["det_ok"],
                           det_names=json.loads(
                               bytes(z["det_names"]).decode()),
                           gap=z["gap"], edges=z["edges"])
            else:
                out.update(kind="stack", cube=z["cube"], mons=z["mons"],
                           cnts=z["cnts"], det_ok=z["det_ok"],
                           det_names=json.loads(
                               bytes(z["det_names"]).decode()),
                           mon_names=json.loads(
                               bytes(z["mon_names"]).decode()),
                           edges=z["edges"])
            return out
    except (OSError, ValueError, KeyError):
        return None


def load_meta(path: str) -> dict | None:
    """Just a stored synthesis' meta dict - the group box lists which
    energy spacings have a cache without reading (and memoising) the
    tens-of-MB arrays. None when missing/corrupt/meta-less."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if "meta" not in z.files:
                return None
            return json.loads(bytes(z["meta"]).decode())
    except (OSError, ValueError, KeyError):
        return None

