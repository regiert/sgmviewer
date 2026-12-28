"""Read-only reader for Gen 1/2 ``.nxs`` scans (2017-2024, specHDF writer).

These files are written *live* by the ``specHDF`` recorder beside SPEC:
datasets are created in append mode at scan start and resized/appended every
0.2 s, so interrupted scans leave truncated, length-mismatched files - that
is an expected condition here, reported as findings, never an error (the
recorder's own macro aborts scans when it dies; a handful of truly corrupt
files also exist, ~4 in 11k in one project).

Layout (verified against ~460 files across both generations, see
GEN12_PLAN.md §0):

- root ``NXroot`` -> ``entry1``..``entryN`` (+ ``__db__``: SPEC-internal,
  never traversed). One entry per file in practice; multi-entry files are
  tolerated (the recorder opens append-mode).
- entry datasets: ``command`` (the SPEC command line - the ONLY trustworthy
  classifier), ``definition``/``defintion`` (the template misspells it; read
  both), ``start_time``, ``title`` (gen1), ``user``, ``proposal`` (gen2),
  ``sample/description``.
- NXdata ``axes``/``signal`` attrs are STALE by design (specHDF writes them
  from SPEC ``motors`` metadata; default signal is ``'tey'``). Never used.
- ``data/``: gen1 ``{en, io_r}``; gen2 ``{en, emission, i0, pd, tey, sdd1-4,
  aux1, clock, temp1/2}``. ``instrument/fluorescence/``: ``sdd1-4`` (+
  ``emission`` in gen2, a *channel* axis, 256 ch at a nominal 10 eV/ch).
- dtypes: axis arrays float32 (forced by the writer); detector arrays keep
  their shared-memory dtype - gen1 int32, gen2 float32, eemscan float64.

Classification reuses the beamline's own LIMS vocabulary
(``SGMLiveConnect.create_scan_entry``): ``*scan en lo hi`` -> XAS (span
<= 500 eV) / EEMs; ``*mesh`` (not en) -> uXRF maps; else OTH.

This module never writes, never assumes a uniform grid, and never fails on a
partially-written file: it anchors on the point axis (``en`` / ``xp`` /
detector rows - NOT the 256-channel ``emission`` axis) and reports per
dataset length mismatches.
"""

from __future__ import annotations

import os
import re
import threading
from datetime import datetime

import numpy as np

#: LIMS span rule: an ``*scan en`` wider than this is an EEM, not a XAS.
EEM_SPAN_EV = 500.0

#: detector dataset names (both generations share the fluorescence group)
SDD_RE = re.compile(r"^sdd\d+$")


class NxsError(Exception):
    """The file cannot be opened or has no readable entry (corrupt/truncated
    beyond recovery). Callers degrade gracefully - this is data, not a bug."""


_lock = threading.Lock()
_cache: dict = {}


def _open(path: str):
    import h5py
    try:
        return h5py.File(path, "r", libver="latest")
    except OSError as exc:
        raise NxsError(f"cannot open: {exc}") from exc


def sval(v):
    """Decode an HDF5 scalar/dataset value to a plain Python value."""
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            v = v.item()
        else:
            return " ".join(sval(x) for x in v.ravel()[:16])
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", "replace")
    if isinstance(v, (list, tuple)):
        return " ".join(sval(x) for x in v)
    return str(v)


#: sample/description values the writers left as filler - never a real name
_PLACEHOLDERS = {"", "sample", "none", "n/a", "na", "unknown", "-"}


def display_name(*candidates: str) -> str:
    """First candidate that is a real sample name, else ``""``.

    The gen2 writer stores the meaningful label in ``sample/name`` and a
    filler ``sample/description`` ('sample'/'none'/''); gen1 has no
    ``name`` and its ``description`` *is* the real label. Taking the first
    non-placeholder of (name, description) yields an intuitive name for
    both generations; an all-placeholder sample yields "" and callers fall
    back to the command."""
    for c in candidates:
        c = (c or "").strip()
        if c and c.lower() not in _PLACEHOLDERS:
            return c
    return ""


def _read_axis(ds, n: int, slice_size: int = 32768) -> np.ndarray:
    """Read up to ``n`` elements of a 1-D dataset in bounded slices.

    The live specHDF writer sometimes leaves a 1-D axis (``en``, ``xp``,
    ``yp``) chunked at ``(1,)`` - one chunk per element, 600k+ chunks on a
    long fly scan. A single ``ds[:n]`` selection over such a dataset makes
    HDF5 build gigabytes of transient state in one go (measured: 4 GB RSS /
    12 s on a 611k-point ``en`` axis); bounded slices keep peak memory flat
    (0.3 GB, same wall time) with identical results. float64, length
    ``min(n, ds.shape[0])``."""
    n = min(int(n), int(ds.shape[0]))
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    if n <= slice_size:
        return np.asarray(ds[:n], dtype=np.float64)
    parts = [np.asarray(ds[i0:i0 + slice_size], dtype=np.float64)
             for i0 in range(0, n, slice_size)]
    return np.concatenate(parts)


def classify_command(cmd: str) -> dict:
    """LIMS scan-type rules, verbatim from SGMLiveConnect.create_scan_entry.

    Returns {kind, lims_type, en_lo, en_hi, energy, exposure_s, toks}.
    ``kind`` is the viewer geometry (stack = en axis, map = positioner
    axes, other = unknown); ``energy``/``exposure_s`` follow the LIMS
    derivations (cscan: cmd[4]; step scan: cmd[-1]*cmd[-2]; cmesh:
    cmd[4]*cmd[8]; mesh: cmd[4]*cmd[8]*cmd[9] - frame-count multiples are
    a LIMS-side concept, not per-file, so they are not applied here)."""
    toks = (cmd or "").split()
    out = {"kind": "other", "lims_type": "OTH", "en_lo": None,
           "en_hi": None, "energy": None, "exposure_s": None, "toks": toks}

    def _f(i):
        try:
            return float(toks[i])
        except (IndexError, ValueError):
            return None

    if len(toks) >= 4 and "scan" in toks[0] and toks[1] == "en":
        lo, hi = _f(2), _f(3)
        if lo is None or hi is None:
            return out
        out["en_lo"], out["en_hi"] = min(lo, hi), max(lo, hi)
        out["energy"] = (out["en_lo"] + out["en_hi"]) / 2.0
        out["kind"] = "stack"
        out["lims_type"] = "EEMs" if abs(hi - lo) > EEM_SPAN_EV else "XAS"
        if "cscan" in toks[0]:
            out["exposure_s"] = _f(4)
        else:
            a, b = _f(-1), _f(-2)
            out["exposure_s"] = a * b if a is not None and b is not None else None
        return out
    if len(toks) >= 4 and "cmesh" in toks[0] and toks[1] == "en":
        # cmesh (continuous mesh) with an *en fly axis*: a stack, not a map.
        # The second axis (e.g. "und" - the undulator gap) is stepped once
        # per en pass and recorded as data/gap; it is not a spatial axis, so
        # the map view has nothing to raster. Same en/span rule as *scan en;
        # a fly scan has no per-point dwell, so exposure stays None. Plain
        # step "mesh en" is left OTH (the LIMS rule never classified it).
        lo, hi = _f(2), _f(3)
        if lo is None or hi is None:
            return out
        out["en_lo"], out["en_hi"] = min(lo, hi), max(lo, hi)
        out["energy"] = (out["en_lo"] + out["en_hi"]) / 2.0
        out["kind"] = "stack"
        out["lims_type"] = "EEMs" if abs(hi - lo) > EEM_SPAN_EV else "XAS"
        return out
    if toks and "mesh" in toks[0] and (len(toks) < 2 or toks[1] != "en"):
        out["kind"] = "map"
        out["lims_type"] = "uXRF"   # uXRFS/TEYM need the LIMS frame/spec state
        if "cmesh" in toks[0]:
            a, b = _f(4), _f(8)
        else:
            a, b, c = _f(4), _f(8), _f(9)
            if c is not None:
                b = None if b is None else b * c
        out["exposure_s"] = a * b if a is not None and b is not None else None
        return out
    return out


def _read_ds(node, name: str):
    """Read one dataset to a plain value; None when absent/unreadable."""
    try:
        if name in node:
            return sval(node[name][()])
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def read_entry(f, name: str) -> dict:
    """Entry-level metadata: everything the classifier and info page need
    without touching detector arrays."""
    e = f[name]
    cmd = _read_ds(e, "command") or ""
    cls = classify_command(cmd)
    meta = {
        "entry": name,
        "command": cmd,
        "kind": cls["kind"],
        "lims_type": cls["lims_type"],
        "en_lo": cls["en_lo"],
        "en_hi": cls["en_hi"],
        "energy": cls["energy"],
        "exposure_s": cls["exposure_s"],
        "title": _read_ds(e, "title") or "",
        "user": _read_ds(e, "user") or "",
        "proposal": _read_ds(e, "proposal") or "",
        "start_time": _read_ds(e, "start_time") or "",
        "definition": (_read_ds(e, "definition")
                       or _read_ds(e, "defintion") or ""),
    }
    sample = ""
    try:
        if "sample" in e and "description" in e["sample"]:
            sample = _read_ds(e["sample"], "description") or ""
    except (KeyError, OSError):
        pass
    meta["sample"] = sample
    # intuitive label: gen2 keeps the real name in sample/name (its
    # description is filler); gen1 has no name and description *is* the
    # label. display_name takes the first real one. Grouping still keys runs
    # on `sample` (description) - this is display-only, membership is unchanged.
    name = ""
    try:
        if "sample" in e and "name" in e["sample"]:
            name = _read_ds(e["sample"], "name") or ""
    except (KeyError, OSError):
        pass
    meta["sample_name"] = display_name(name, sample)
    return meta


def _point_anchor(d, det_keys: list[str]):
    """(anchor dataset name, n_points) for the scan's POINT axis.

    ``en`` (energy scans) then ``xp`` (raster maps), else the detector rows.
    The 256-channel ``emission`` axis is never an anchor - anchoring on it
    is the classic bug that truncates processing to 256 points."""
    import h5py
    for key in ("en", "xp"):
        if key in d and isinstance(d[key], h5py.Dataset) and d[key].ndim >= 1:
            return key, int(d[key].shape[0])
    for key in det_keys:
        if key in d and isinstance(d[key], h5py.Dataset) and d[key].ndim >= 2:
            return key, int(d[key].shape[0])
    lens = [int(d[k].shape[0]) for k in d.keys()
            if k != "emission" and isinstance(d[k], h5py.Dataset)
            and d[k].ndim >= 1]
    if lens:
        return "", min(lens)
    return "", 0


def inspect_entry(f, name: str) -> dict:
    """Full single-entry inspection: metadata + datasets + anchors.

    Cheap by construction (shapes and 1-D axes only; detector arrays are
    described, not read). Raises NxsError only when the entry itself is
    unreadable."""
    import h5py
    meta = read_entry(f, name)
    out = dict(meta)
    out["error"] = None
    e = f[name]

    d = e["data"] if "data" in e else None
    inst = e["instrument"] if "instrument" in e else None
    flu = None
    if inst is not None and "fluorescence" in inst:
        flu = inst["fluorescence"]

    # detectors: fluorescence group first (canonical), data/ as fallback
    dets = []
    src = None
    for holder, tag in ((flu, "instrument/fluorescence"), (d, "data")):
        if holder is None:
            continue
        keys = sorted(k for k in holder.keys() if SDD_RE.match(k))
        if keys:
            src, loc = holder, tag
            for k in keys:
                ds = holder[k]
                if not isinstance(ds, h5py.Dataset) or ds.ndim < 2:
                    continue
                dets.append({"name": k, "n_points": int(ds.shape[0]),
                             "n_ch": int(ds.shape[1]),
                             "dtype": str(ds.dtype), "where": loc})
            break
    out["detectors"] = dets
    det_keys = [x["name"] for x in dets]

    # emission (channel axis, gen2): nominal 10 eV/ch per the writer macro
    em = None
    for holder in (flu, d):
        if holder is not None and "emission" in holder:
            try:
                a = np.asarray(holder["emission"][:], dtype=float)
                if a.size:
                    step = float(np.median(np.diff(a))) if a.size > 1 else None
                    em = {"n": int(a.size), "lo": float(a[0]),
                          "hi": float(a[-1]), "step": step,
                          "nominal": True}
                    break
            except (OSError, ValueError):
                pass
    out["emission"] = em

    if d is None:
        out["error"] = "no data group"
        out["n_points"] = 0
        out["anchor"] = ""
        out["mismatches"] = {}
        out["en"] = None
        out["xy"] = None
        out["monitors"] = []
        out["variants"] = {}
        return out

    # point anchor + per-dataset length mismatches (truncated files: the
    # live writer's expected condition - report, never fail)
    anchor, n0 = _point_anchor(d, det_keys)
    mism = {}
    for k in d.keys():
        ds = d[k]
        if k == "emission" or not isinstance(ds, h5py.Dataset) \
                or ds.ndim < 1:
            continue
        if int(ds.shape[0]) != n0:
            mism[k] = int(ds.shape[0])
    out["anchor"], out["n_points"], out["mismatches"] = anchor, n0, mism

    # en axis summary (stacks): measured, irregular, non-monotonic in
    # practice - described, not assumed
    en_info = None
    if "en" in d and d["en"].ndim >= 1:
        try:
            a = _read_axis(d["en"], n0 if n0 else int(d["en"].shape[0]))
            if a.size:
                dif = np.diff(a)
                en_info = {"n": int(a.size), "lo": float(a.min()),
                           "hi": float(a.max()),
                           "monotonic": bool(np.all(dif >= -1e-9))
                           if dif.size else True,
                           "step_med": float(np.median(np.abs(dif)))
                           if dif.size else None}
        except (OSError, ValueError):
            pass
    out["en"] = en_info

    # command-less files (gen1 writer variants exist with an empty
    # ``command``): classify from dataset presence instead - an en point
    # axis plus fluorescence detectors is an energy scan, whatever the
    # SPEC command line said (or failed to record). Flagged so every
    # consumer can label it as inference, not LIMS truth.
    out["inferred"] = False
    if not out["command"] and anchor == "en" and dets and en_info:
        lo, hi = en_info["lo"], en_info["hi"]
        out["kind"] = "stack"
        out["lims_type"] = "EEMs" if hi - lo > EEM_SPAN_EV else "XAS"
        out["en_lo"], out["en_hi"] = lo, hi
        out["energy"] = (lo + hi) / 2.0
        out["inferred"] = True

    # map axes (xp/yp): data/ first, then the gen1 hexapod cmesh fallback
    # (sample/positioner/hex_xp/hex_yp - the commanded scan frame; a
    # ``cmesh hex_xp ..`` scan leaves data/ without any position axes)
    xy = None
    axis_pairs = []
    if "xp" in d and "yp" in d:
        axis_pairs.append((d["xp"], d["yp"]))
    else:
        try:
            pos = e["sample"]["positioner"] if "sample" in e else None
            if pos is not None and "hex_xp" in pos and "hex_yp" in pos:
                axis_pairs.append((pos["hex_xp"], pos["hex_yp"]))
        except (KeyError, OSError):
            pass
    for dsx, dsy in axis_pairs:
        try:
            xp = _read_axis(dsx, n0)
            yp = _read_axis(dsy, n0)
        except (OSError, ValueError):
            continue
        if xp.size and yp.size:
            xy = {"x_range": [float(xp.min()), float(xp.max())],
                  "y_range": [float(yp.min()), float(yp.max())],
                  "n_unique_x": int(len(np.unique(np.round(xp, 3)))),
                  "n_unique_y": int(len(np.unique(np.round(yp, 3))))}
            break
    out["xy"] = xy

    # monitors: gen2 i0/pd/tey (+clock/temp) in data/; gen1 io_r (data/) and
    # pd1_r/tey_r (instrument groups). Sums only - values are read by the
    # G1 data layer, never here.
    mon_names = [k for k in d.keys()
                 if k in ("i0", "io_r", "pd", "pd1_r", "tey", "tey_r",
                          "aux1", "aux2", "aux3", "aux4", "aux5", "aux6",
                          "clock", "temp1", "temp2")]
    out["monitors"] = mon_names

    # writer variants (rare; GEN12_PLAN.md §0.2.9): 32elem XMAP fly-camera
    # data, microscope image, *_processed copies
    variants = {}
    if flu is not None and "32elem" in flu:
        ds = flu["32elem"]
        variants["32elem"] = {"shape": list(ds.shape), "dtype": str(ds.dtype)}
    img_keys = [k for k in d.keys() if "image" in k.lower()]
    if img_keys:
        variants["image"] = img_keys
    proc_keys = sorted(k for k in d.keys() if k.endswith("_processed"))
    if proc_keys:
        variants["processed"] = proc_keys
    out["variants"] = variants
    return out


def inspect_entry_light(f, name: str) -> dict:
    """Cheap entry facts for the grouping pass / catalogue backfill.

    Same shape as :func:`inspect_entry` for the fields :func:`grouping.apply_facts`
    consumes, but reads only the tiny scalar metadata datasets and dataset
    *shapes*: ``en``/``xp``/``yp`` axes, emission values and detector payloads
    are never read. Files without a ``command`` fall back to the full reader
    (they are rare, and their classification is inferred from the axes)."""
    import h5py
    meta = read_entry(f, name)
    if not meta.get("command"):
        return inspect_entry(f, name)
    out = dict(meta)
    out["entry"] = name
    out["error"] = None
    out["inferred"] = False
    out["en"] = None
    out["xy"] = None
    out["detectors"] = []
    out["variants"] = {}
    e = f[name]
    d = e["data"] if "data" in e else None
    if d is None:
        out.update(n_points=0, anchor="", mismatches={}, emission=None,
                   monitors=[])
        return out
    inst = e["instrument"] if "instrument" in e else None
    flu = None
    if inst is not None and "fluorescence" in inst:
        flu = inst["fluorescence"]

    # detector names (for the anchor fallback when there is no en/xp)
    det_keys = []
    for holder in (flu, d):
        if holder is None:
            continue
        keys = sorted(k for k in holder.keys() if SDD_RE.match(k))
        if keys:
            det_keys = keys
            break
    anchor, n0 = _point_anchor(d, det_keys)
    mism = {}
    for k in d.keys():
        ds = d[k]
        if k == "emission" or not isinstance(ds, h5py.Dataset) \
                or ds.ndim < 1:
            continue
        if int(ds.shape[0]) != n0:
            mism[k] = int(ds.shape[0])
    out["anchor"], out["n_points"], out["mismatches"] = anchor, n0, mism

    em = None
    for holder in (flu, d):
        if holder is not None and "emission" in holder:
            ds = holder["emission"]
            try:
                if isinstance(ds, h5py.Dataset) and int(ds.size) > 0:
                    em = {"n": int(ds.shape[0]) if ds.ndim else int(ds.size)}
                    break
            except (OSError, ValueError, AttributeError):
                pass
    out["emission"] = em
    out["monitors"] = [k for k in d.keys()
                       if k in ("i0", "io_r", "pd", "pd1_r", "tey", "tey_r",
                                "aux1", "aux2", "aux3", "aux4", "aux5",
                                "aux6", "clock", "temp1", "temp2")]
    return out


def inspect_nxs_light(path: str) -> dict:
    """Lightweight :func:`inspect_nxs` for the grouping pass.

    Reads the first ``entry*`` group's scalar metadata + dataset shapes only
    (no axis/emission/detector payload reads); corrupt/unreadable files are
    reported as a data condition exactly like :func:`inspect_nxs`."""
    out = {"path": path, "size": 0, "mtime": 0.0, "error": None,
           "entries": []}
    try:
        st = os.stat(path)
        out["size"], out["mtime"] = st.st_size, round(st.st_mtime, 3)
    except OSError:
        pass
    f = None
    try:
        f = _open(path)
        names = sorted(k for k in f.keys() if k.startswith("entry")
                       and not k.startswith("__"))
        if names:
            nm = names[0]
            try:
                out["entries"].append(inspect_entry_light(f, nm))
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                out["entries"].append({"entry": nm, "error": str(exc),
                                       "kind": "other", "lims_type": "OTH",
                                       "command": "", "n_points": 0})
        else:
            out["error"] = "no entry* group"
    except NxsError as exc:
        out["error"] = str(exc)
    finally:
        if f is not None:
            try:
                f.close()
            except (OSError, ValueError):
                pass
    return out


def inspect_nxs(path: str) -> dict:
    """Inspect a ``.nxs`` file: {path, size, mtime, error, entries: [...]}.

    ``error`` is set (entries empty) when the file cannot be opened or no
    readable entry exists - corrupt/truncated files are data conditions the
    caller reports, never exceptions. Results are cached by
    (path, size, mtime) so repeated access is free."""
    try:
        st = os.stat(path)
        stamp = (st.st_size, round(st.st_mtime, 3))
    except OSError:
        stamp = None
    key = (path, stamp)
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            return hit
    out = {"path": path, "size": stamp[0] if stamp else 0,
           "mtime": stamp[1] if stamp else 0.0, "error": None,
           "entries": []}
    f = None
    try:
        f = _open(path)
        names = [k for k in f.keys() if k.startswith("entry")
                 and not k.startswith("__")]
        for nm in sorted(names):
            try:
                out["entries"].append(inspect_entry(f, nm))
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                out["entries"].append({"entry": nm, "error": str(exc),
                                       "kind": "other", "lims_type": "OTH",
                                       "command": "", "n_points": 0})
        if not out["entries"]:
            out["error"] = "no entry* group"
    except NxsError as exc:
        out["error"] = str(exc)
    finally:
        if f is not None:
            try:
                f.close()
            except (OSError, ValueError):
                pass
    if stamp is not None:
        with _lock:
            if len(_cache) > 500:
                _cache.clear()
            _cache[key] = out
    return out


def clear_cache() -> None:
    """Drop the inspect cache (tests; production never needs it)."""
    with _lock:
        _cache.clear()


def acquired_date(path: str, meta: dict | None = None):
    """Date of the scan: the entry ``start_time`` when parseable, else the
    filename timestamp (gen1 ``...T21_57_35-0600``, gen2 ``...t21-57-35-0600``)."""
    txt = (meta or {}).get("start_time") or ""
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})", txt)
    if m:
        try:
            return datetime(*[int(g) for g in m.groups()[:3]]).date()
        except ValueError:
            pass
    stem = os.path.basename(path)[:-4]
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})[tT]", stem)
    if m:
        try:
            return datetime(*[int(g) for g in m.groups()]).date()
        except ValueError:
            pass
    return None