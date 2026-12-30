"""Dataset viewer backend: parse Gen 3 stacks / maps into
compact arrays for the web UI. Display-only — no fitting, no macros.

Clean-room port of the SGMBskyLive data_parser logic (stack status, XAS via
channel-ROI sums, histogram2d gridding, MCC i0/tey), rewritten without
pydantic/pandas/lmfit and with:

- in-process caches keyed by (path, mtime, params) with a lock
- detector calibration; detector labels are identities whose *positions*
  changed on 2026-07-01 (era-aware, mirrors sgmcore.config.SDD_PLACEMENTS)
- eV-space ROIs converted to per-detector channel ROIs
- binary float32 grid outputs for the canvas renderer

All functions take absolute paths under the (read-only) data root.
"""

from __future__ import annotations

import base64
import copy
import csv
import glob
import hashlib
import json
import os
import re
import threading
import warnings
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np

SDD_SWAP_DATE = date(2026, 7, 1)
# Detector labels are detector identities (calibration profiles follow them);
# what changed on SDD_SWAP_DATE is which *position* each label occupied.
# Mirror of sgmcore.config.SDD_PLACEMENTS, used when sgmcore is not importable.
SDD_PLACEMENTS = {
    "legacy": {  # before 2026-07-01
        "sdd1": ("directly above the sample", 90.0, 90.0),
        "sdd2": ("above, 45 deg toward front", 135.0, 90.0),
        "sdd3": ("beside the sample, horizontal plane", 90.0, 0.0),
        "sdd4": ("beside, 45 deg toward front", 135.0, 0.0),
    },
    "current": {  # from 2026-07-01 on
        "sdd1": ("beside the sample, horizontal plane", 90.0, 0.0),
        "sdd2": ("above, 45 deg toward front", 135.0, 90.0),
        "sdd3": ("beside, 45 deg toward front", 135.0, 0.0),
        "sdd4": ("directly above the sample", 90.0, 90.0),
    },
}


def sdd_era(acquired: date) -> str:
    """'legacy' before the 2026-07-01 rearrangement, 'current' from then on."""
    return "current" if acquired >= SDD_SWAP_DATE else "legacy"


DEFAULT_CHANNEL_ROI = (46, 56)
SDD_PIXELS = 256
XEOL_PIXELS = 2048
MAX_GRID_BINS = 512
# user nudge range for the stream-shift correction (stream samples): the
# pairwise estimator's own search range, so a nudge can never push the
# effective lag outside what the measurement could have found. The slip
# (drift) term shares the bound per sample: the per-sample total (lag +
# nudge + slip ramp) is clipped to it, so neither term alone nor their
# sum can push the effective lag past the measurable window
MAX_SHIFT_OFFSET = 12.0
# the slip (drift) term is expressed in mm of stage travel - the full
# bottom-vs-top nudge difference - and converted through the scan's x step;
# this is the request-side bound (the per-sample clip above still applies)
MAX_SLIP_MM = 5.0
# electronic baseline correction: the mean of the lowest BASELINE_N
# detector channels is each spectrum's baseline, subtracted from every
# higher channel. 16 = the SDD discriminator threshold (channels below it
# read zero, so the correction is an honest no-op there); the user may
# widen the head up to MAX_BASELINE_N channels
BASELINE_N = 16
MAX_BASELINE_N = 64


class UnsupportedScan(Exception):
    """Scan layout the viewer cannot open (e.g. Gen 1/2 flat .nxs)."""


# --------------------------------------------------------------------------- #
# caches
# --------------------------------------------------------------------------- #

_lock = threading.Lock()
_bin_cache: dict[str, tuple[float, int, np.ndarray]] = {}
_bin_cache_bytes = 0
# Total cached raster bytes. The entry-count cap alone is not enough: a stack
# XAS/summary pass touches hundreds of full rasters (hundreds of MB each on HR
# scans), which blew past the web job's memory limit and got it OOM-killed.
# Evict oldest entries (insertion order ~ least recently used) once over the
# budget, so memory stays bounded on any path. The budget must leave room
# inside the web job's cgroup (web_slurm.sh defaults to --mem 6G) for the
# process baseline, fit workers, fit results and JSON payloads: 6 GiB here
# once let a big map fit OOM-kill the (then 4G) job (2026-12-16); 2 GiB keeps
# ample headroom.
_BIN_CACHE_BUDGET = 2 << 30
_xy_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_xas_cache: dict[str, dict] = {}
_grid_cache: dict[str, tuple[float, int, tuple]] = {}
_MAX_BINS = 400
_MAX_XAS = 24
_MAX_GRIDS = 200

# --------------------------------------------------------------------------- #
# parallel detector-file reads
# --------------------------------------------------------------------------- #
# A stack is hundreds of ~1 MB detector files plus a per-energy MCC csv, and
# a single-stream read is latency-bound: every open/read is a GPFS
# round-trip to the storage nodes (~9-26 ms measured), so reading one file
# at a time leaves the link idle most of the time. The XAS read pass
# therefore fetches files through a small thread pool with a bounded
# lookahead - the next few energies' detector files and MCC frames are
# already in flight while the current energy is reduced. This is I/O-bound
# work (the reads release the GIL; measured np.fromfile overlap is ~10x on
# prod numpy) and adds no compute; the reduction itself stays sequential and
# in energy order, so the base product is bit-identical to a single-stream
# pass - only cold-load wall time drops.
_READ_WORKERS = 16          # concurrent file reads (I/O-bound; job has 8 CPUs)
_READ_LOOKAHEAD = 5         # energies kept in flight (~5x n_det reads queued)
_READ_POOL = None
_READ_POOL_LOCK = threading.Lock()


def _read_pool():
    """Lazily-created shared pool for detector-file reads. Shared module-wide
    so concurrent passes bound their combined GPFS pressure; sized for I/O
    overlap, not CPU. ``_READ_WORKERS`` is read at creation, so tests can
    reset ``_READ_POOL`` and change it to force a different width."""
    global _READ_POOL
    if _READ_POOL is None:
        with _READ_POOL_LOCK:
            if _READ_POOL is None:
                from concurrent.futures import ThreadPoolExecutor
                _READ_POOL = ThreadPoolExecutor(
                    max_workers=_READ_WORKERS, thread_name_prefix="binread")
    return _READ_POOL

# --------------------------------------------------------------------------- #
# load progress
# --------------------------------------------------------------------------- #
# Long read passes over a stack (the XAS/summary pass, the RGB map window)
# tick a per-scan counter so the page can show how far the load has got
# (/api/dataset/{id}/progress). Counters only - a concurrent pass for the
# same scan may clobber the entry, and a lost update under the GIL would at
# worst skew the percentage; this is feedback, not accounting.
_progress: dict[str, dict] = {}


def _progress_start(info: "ScanInfo", total: int) -> None:
    _progress[info.path] = {"done": 0, "total": total, "bytes": 0,
                            "t0": time.monotonic(), "active": True}


def _progress_tick(info: "ScanInfo", nbytes: int = 0) -> None:
    rec = _progress.get(info.path)
    if rec is not None and rec["active"]:
        rec["done"] += 1
        rec["bytes"] += int(nbytes)


def _progress_end(info: "ScanInfo") -> None:
    rec = _progress.get(info.path)
    if rec is not None:
        rec["active"] = False


def progress_snapshot(path: str) -> dict | None:
    """Latest progress record for the scan (None: never loaded here).
    ``active`` stays true only while a pass is reading; the snapshot outlives
    it so a late poller still sees the finished counts."""
    rec = _progress.get(path)
    if rec is None:
        return None
    out = {k: v for k, v in rec.items() if k != "t0"}
    out["age_s"] = round(time.monotonic() - rec["t0"], 1)
    return out


def _file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


# --------------------------------------------------------------------------- #
# scan discovery
# --------------------------------------------------------------------------- #

_EV_DIR_RE = re.compile(r"(\d+)[._](\d+)eV$")
_HHMMSS_RE = re.compile(r"^(\d{6})_")


@dataclass
class ScanInfo:
    path: str
    kind: str                     # stack | map
    h5_file: str | None
    project: str = ""
    #: the catalogue's project name VERBATIM (the projects table's key):
    #: what catalog-relative links and API calls must use. ``project`` is
    #: the prefix-stripped convention (beamline archives name projects
    #: "prj...", user folders do not), so the two differ whenever the
    #: catalogue key carries no "prj" prefix or the h5 metadata disagrees
    #: with the folder name. Set by the web layer from the catalogue row.
    catalog_project: str = ""
    scan_name: str = ""
    plan_name: str = ""
    time_per_map: float | None = None
    vel: float | None = None
    acquired: date | None = None
    n_points: int = 0
    step_mm: float | None = None     # nominal point spacing of the scan path
    x_range: tuple[float, float] | None = None
    y_range: tuple[float, float] | None = None
    intended_energies: list[float] = field(default_factory=list)
    completed_energies: list[float] = field(default_factory=list)
    detectors: list[str] = field(default_factory=list)
    has_mcc: bool = False
    #: archive generation: "gen3" (scan directory) or "nxs" (gen1/2 file,
    #: GEN12_PLAN.md) - data-serving branches on it
    source: str = "gen3"
    is_complete: bool = False
    excitation: float | None = None   # excitation energy (flat maps/surveys)
    ring_current: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    scan_id: int | None = None        # catalogue id; set by the web layer so
                                      # calibration_for can apply the scan's
                                      # automatic calibration (phase F)
    timing: dict | None = None        # measured acquisition timing from file
                                      # mtimes (best effort; None -> the UI
                                      # falls back to nominal time_per_map)
    #: G6b: a synthesized group's 2D en x gap mesh geometry (n_seg, gap
    #: segment centres, en bin grid) when the group is a mesh rather than
    #: a stack - the map panel's x axis is energy, y axis gap, and the
    #: energy slider has nothing to pin
    mesh: dict | None = None

    def to_dict(self) -> dict:
        _roi_info = default_xrf_roi(self)
        return {
            "path": self.path, "kind": self.kind,
            "h5_file": os.path.basename(self.h5_file) if self.h5_file else None,
            "project": self.project, "catalog_project": self.catalog_project,
            "scan_name": self.scan_name,
            "plan_name": self.plan_name, "time_per_map": self.time_per_map,
            "vel": self.vel,
            "acquired": self.acquired.isoformat() if self.acquired else None,
            "n_points": self.n_points,
            "step_mm": self.step_mm,
            "x_range": list(self.x_range) if self.x_range else None,
            "y_range": list(self.y_range) if self.y_range else None,
            "intended_energies": self.intended_energies,
            "completed_energies": self.completed_energies,
            "detectors": self.detectors, "has_mcc": self.has_mcc,
            "source": self.source,
            "is_complete": self.is_complete,
            "excitation": self.excitation,
            "ring_current": self.ring_current, "notes": self.notes,
            "timing": self.timing,
            "n_completed": len(self.completed_energies),
            "n_intended": len(self.intended_energies),
            # the window the viewer opens on is the scan's own edge line
            # (default_xrf_roi), never the historic O K-alpha constant:
            # xrf_roi_default carries its lo/hi so older clients that only
            # read this key still open on the right window
            "xrf_roi_info": _roi_info,
            "xrf_roi_default": [_roi_info["lo"], _roi_info["hi"]],
            "mesh": self.mesh,
        }


def _open_h5(path: str):
    import h5py
    try:
        return h5py.File(path, "r", swmr=True, libver="latest")
    except OSError:
        return h5py.File(path, "r", libver="latest")


def _ev_dirs(stack_dir: str) -> dict[float, str]:
    """Map completed energy -> directory name for ``*_<E>eV`` subdirs."""
    out: dict[float, str] = {}
    try:
        entries = os.listdir(stack_dir)
    except OSError:
        return out
    for name in entries:
        m = _EV_DIR_RE.search(name)
        if not m:
            continue
        full = os.path.join(stack_dir, name)
        if not os.path.isdir(full):
            continue
        ev = int(m.group(1)) + int(m.group(2)) / 100.0
        out[ev] = name
    return dict(sorted(out.items()))


def _scan_timing(path: str, ev_dirs: dict[float, str], is_stack: bool,
                 acquired: date | None) -> dict | None:
    """Measured acquisition timing from filesystem mtimes (best effort).

    Stacks: each eV dir is written when its map completes, so consecutive
    dir mtimes give the true map period - scan time *plus* the dead time
    (stage travel, readout, inter-map processing) that the nominal
    ``time_per_map`` excludes.  The median gap is robust against operator
    pauses; ``total_s`` is the wall time from scan start to last write
    (pauses included).

    Flat maps (and single-eV-dir stacks): the scan dir's mtime is its
    last write; the start comes from the ``HHMMSS_`` name prefix dated by
    ``acquired``, else the h5 mtime.

    Returns None whenever the signal is missing or non-sensical; callers
    must then fall back to nominal estimates.  Never raises.
    """
    try:
        if is_stack and len(ev_dirs) >= 2:
            mt = sorted(os.stat(os.path.join(path, name)).st_mtime
                        for name in ev_dirs.values())
            period = float(np.median(np.diff(mt)))
            if period <= 0:
                return None
            return {"n_maps": len(mt),
                    "period_s": period,          # median map period (s)
                    "total_s": float(mt[-1] - mt[0]) + period,
                    "source": "dir-mtime"}
        end = os.stat(path).st_mtime
        start = None
        m = re.match(r"^(\d{2})(\d{2})(\d{2})_", os.path.basename(path))
        if m and acquired is not None:
            start = datetime(acquired.year, acquired.month, acquired.day,
                             int(m.group(1)), int(m.group(2)),
                             int(m.group(3))).timestamp()
        if start is None:
            h5s = sorted(glob.glob(os.path.join(path, "*.h5")))
            if h5s:
                start = os.stat(h5s[0]).st_mtime
        if start is None:
            return None
        total = end - start
        if total <= 0:
            return None
        return {"n_maps": 1, "period_s": None, "total_s": float(total),
                "source": "dir-mtime"}
    except OSError:
        return None


def get_info(path: str, acquired: date | None = None) -> ScanInfo:
    """Describe a Gen 3 scan directory (stack or flat map) - or a Gen 1/2
    ``.nxs`` file (GEN12_PLAN.md phase G0: read in place, never transcoded)."""
    path = os.path.realpath(path)
    if os.path.isfile(path) and path.lower().endswith(".nxs"):
        return _get_info_nxs(path)
    if not os.path.isdir(path):
        raise UnsupportedScan(f"not a directory: {path}")

    # --- find the h5 and classify layout -------------------------------
    h5_files = sorted(glob.glob(os.path.join(path, "*_stack_data.h5")))
    is_stack = bool(h5_files)
    if not h5_files:
        h5_files = sorted(glob.glob(os.path.join(path, "*.h5")))
    h5_file = h5_files[0] if h5_files else None

    ev_dirs = _ev_dirs(path) if is_stack else {}
    completed = list(ev_dirs.keys())

    if is_stack:
        kind = "stack" if len(completed) >= 2 else "map"
    else:
        # flat dir: h5 + sdd bins, no eV subdirs. A "survey" is a map
        # (phase H0, SCAN_HEALTH_PLAN.md §2): the name hint lives in the
        # catalogue's signals, the kind is just "map".
        kind = "map"

    info = ScanInfo(path=path, kind=kind, h5_file=h5_file,
                    completed_energies=completed)

    # --- metadata from the stack h5 -------------------------------------
    if h5_file:
        try:
            with _open_h5(h5_file) as f:
                md = {}
                for grp in ("stack_metadata", "scan_metadata"):
                    if grp in f:
                        md = {k: _jsonable(v) for k, v in f[grp].attrs.items()}
                        if md:
                            break
                info.project = str(md.get("project", "")).lstrip("prj") or ""
                info.scan_name = str(md.get("scan_name", ""))
                info.plan_name = str(md.get("plan_name", ""))
                for key, attr in (("time_per_map", "time_per_map"),
                                  ("vel", "vel")):
                    v = md.get(attr) or f.attrs.get(attr)
                    if v is not None:
                        try:
                            setattr(info, key, float(v))
                        except (TypeError, ValueError):
                            pass
                # excitation energy (flat maps / surveys): the monochromator
                # energy recorded in the h5 metadata. Prefer explicit/beamline
                # readback values over the filename (some files encode a
                # placeholder 0.00eV in the name but carry the real energy in
                # scan_metadata.Beamline state -> sgm_state.energy_readback).
                exc = None
                for src in (md, dict(f.attrs)):
                    v = src.get("energy")
                    if v is not None:
                        try:
                            exc = float(v)
                            break
                        except (TypeError, ValueError):
                            pass
                if exc is None or exc <= 0:
                    bs = md.get("Beamline state") or md.get("beamline_state")
                    if isinstance(bs, str):
                        try:
                            bs = json.loads(bs)
                        except (TypeError, ValueError, json.JSONDecodeError):
                            bs = None
                    if isinstance(bs, dict):
                        sg = bs.get("sgm_state") or bs.get("sgm") or {}
                        for key in ("energy_readback", "energy", "mono_energy", "en"):
                            v = sg.get(key)
                            if v is not None:
                                try:
                                    exc = float(v)
                                    break
                                except (TypeError, ValueError):
                                    pass
                if exc is None or exc <= 0:
                    m = (re.search(r"(\d+(?:\.\d+)?)\s*eV", info.scan_name or "")
                         or re.search(r"(\d+(?:\.\d+)?)\s*eV",
                                      os.path.basename(h5_file or "")))
                    if m:
                        try:
                            exc = float(m.group(1))
                        except (ValueError, TypeError):
                            exc = None
                if exc is not None:
                    info.excitation = exc
                # nominal point spacing (survey/map raster step)
                step = md.get("step_size")
                if step is None and md.get("plan_args"):
                    try:
                        step = json.loads(md["plan_args"]).get("step_size")
                    except (TypeError, ValueError):
                        step = None
                if step is not None:
                    try:
                        info.step_mm = float(step)
                    except (TypeError, ValueError):
                        pass
                # intended energies
                if "intended_energies" in f:
                    info.intended_energies = [float(e) for e in f["intended_energies"][:]]
                else:
                    for src in (md, dict(f.attrs)):
                        for key in ("energies", "intended_energies"):
                            if key in src:
                                v = src[key]
                                try:
                                    if isinstance(v, str):
                                        info.intended_energies = json.loads(v)
                                    else:
                                        info.intended_energies = [float(e) for e in v]
                                except (ValueError, TypeError, json.JSONDecodeError):
                                    pass
                                if info.intended_energies:
                                    break
                        if info.intended_energies:
                            break
                    if not info.intended_energies and "plan_args" in md:
                        try:
                            pa = json.loads(md["plan_args"])
                            info.intended_energies = [float(e) for e in pa.get("energies", [])]
                        except (ValueError, TypeError, json.JSONDecodeError):
                            pass
                if "map_data/energy" in f:
                    try:
                        f["map_data/energy"][:]  # touch; completion from dirs wins
                    except OSError:
                        pass
                if "map_data/ring_current" in f:
                    try:
                        info.ring_current = [float(v) for v in f["map_data/ring_current"][:]]
                    except OSError:
                        pass
                info.is_complete = bool(md.get("is_complete", False)) or "stop_time" in f.attrs
                if info.intended_energies:
                    info.is_complete = info.is_complete or len(completed) >= len(info.intended_energies)
                ts = f.attrs.get("file_creation_timestamp_iso")
                if ts:
                    info.notes.append(f"file created: {ts}")
        except Exception as exc:  # noqa: BLE001 - viewer must stay alive
            info.notes.append(f"h5 metadata unreadable: {exc}")

    # --- acquisition date (for detector-label epoch) --------------------
    if acquired is None:
        m = re.match(r"^(\d{4}-\d{2}-\d{2})", os.path.basename(path))
        if m:
            try:
                acquired = date.fromisoformat(m.group(1))
            except ValueError:
                acquired = None
    if acquired is None:
        # day dir is the parent
        day = os.path.basename(os.path.dirname(path))
        try:
            acquired = date.fromisoformat(day)
        except ValueError:
            acquired = None
    info.acquired = acquired

    # --- measured acquisition timing (dead time included; best effort) ---
    info.timing = _scan_timing(path, ev_dirs, kind == "stack", acquired)

    # --- detectors + geometry from the first eV dir (or flat dir) -------
    probe_dir = os.path.join(path, ev_dirs[completed[0]]) if completed else path
    if os.path.isdir(probe_dir):
        det_names = set()
        for fn in os.listdir(probe_dir):
            # sdd1_0.bin (current) and sdd10.bin (old format) both name
            # detector sdd1 - the trailing digits are the frame index
            m = re.match(r"(sdd[1-4]|xeol\d*)_?\d*[\._]", fn)
            if m and (fn.endswith(".bin") or fn.endswith(".out")):
                det_names.add(m.group(1))
            if fn.startswith("mcc_flyer") and fn.endswith(".csv"):
                info.has_mcc = True
        info.detectors = sorted(det_names)

    x, y = get_xy(info)
    if len(x):
        info.n_points = len(x)
        info.x_range = (float(np.min(x)), float(np.max(x)))
        info.y_range = (float(np.min(y)), float(np.max(y)))
    else:
        # no h5 geometry: infer point count from a detector bin
        bins = sorted(glob.glob(os.path.join(probe_dir, "sdd*_*.bin")))
        if bins:
            sz = os.path.getsize(bins[0])
            info.n_points = sz // 4 // SDD_PIXELS
            info.notes.append("x/y geometry missing; using index axis")
    return info


def _get_info_nxs(path: str) -> ScanInfo:
    """ScanInfo for a Gen 1/2 ``.nxs`` file (GEN12_PLAN.md phase G0).

    Read in place via :mod:`sgmviewer.nxsread`; the structural catalogue
    kind stays ``nxs`` - this is the *viewer* geometry (stack/map/other)
    from the LIMS classification rules. Corrupt/truncated files surface as
    honest notes and an incomplete flag, never an exception (the live
    writer's partial files are expected data conditions)."""
    from sgmviewer import nxsread

    doc = nxsread.inspect_nxs(path)
    if doc.get("error") or not doc.get("entries"):
        raise UnsupportedScan(f"unreadable .nxs: {doc.get('error') or 'empty'}")
    ent = doc["entries"][0]
    kind = ent.get("kind") or "other"
    info = ScanInfo(path=path, kind=kind, h5_file=None,
                    source="nxs",
                    is_complete=not ent.get("mismatches"))
    info.scan_name = os.path.basename(path)
    info.acquired = nxsread.acquired_date(path, ent)
    info.n_points = int(ent.get("n_points") or 0)
    info.detectors = [d["name"] for d in ent.get("detectors") or []]
    info.has_mcc = False  # no MCC in the gen1/2 archive
    xy = ent.get("xy")
    if xy:
        info.x_range = tuple(xy["x_range"])
        info.y_range = tuple(xy["y_range"])
    en = ent.get("en")
    if ent.get("en_lo") is not None and ent.get("en_hi") is not None:
        info.excitation = (ent["en_lo"] + ent["en_hi"]) / 2.0
    elif en:
        info.excitation = (en["lo"] + en["hi"]) / 2.0
    # the Σ energy slider rides this list (GEN12_PLAN G1): the *measured*
    # axis, not a nominal grid - eemscan energies are index-addressed and
    # jitter, so the page needs the real values to window them
    en_axis = _nxs_en_axis(path)
    if en_axis:
        info.completed_energies = en_axis

    notes = info.notes
    cmd = ent.get("command") or ""
    notes.append(f"command: {cmd}" if cmd else "command: (missing)")
    notes.append(f"LIMS type: {ent.get('lims_type', 'OTH')}")
    if ent.get("inferred"):
        notes.append("type inferred from datasets (no command recorded)")
    if ent.get("user"):
        notes.append(f"user: {ent['user']}")
    if ent.get("sample"):
        notes.append(f"sample: {ent['sample']}")
    if ent.get("title"):
        notes.append(ent["title"])
    if ent.get("proposal"):
        notes.append(f"proposal: {ent['proposal']}")
    if ent.get("start_time"):
        notes.append(f"start: {ent['start_time']}")
    if ent.get("emission"):
        em = ent["emission"]
        notes.append(f"emission axis: {em['lo']:.0f}-{em['hi']:.0f} eV, "
                     f"{em['n']} ch (nominal, uncalibrated)")
    if ent.get("mismatches"):
        info.is_complete = False
        mm = ", ".join(f"{k}={v}" for k, v in sorted(ent["mismatches"].items()))
        notes.append(f"dataset length mismatches (truncated file?): {mm}")
    if ent.get("variants"):
        notes.append("variants: " + ", ".join(sorted(ent["variants"])))
    if ent.get("error"):
        info.is_complete = False
        notes.append(f"entry problem: {ent['error']}")
    return info


def _jsonable(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


_info_cache: dict[str, tuple[float, "ScanInfo"]] = {}


def get_info_cached(path: str) -> ScanInfo:
    """get_info with a cheap (path, mtime, size, h5-mtime) cache."""
    try:
        st = os.stat(path)
        mtime, size = st.st_mtime, st.st_size
    except OSError:
        mtime, size = 0.0, 0
    h5 = None
    try:
        cands = sorted(glob.glob(os.path.join(path, "*.h5")))
        h5 = cands[0] if cands else ""
        hm = os.stat(h5).st_mtime if h5 else 0.0
    except OSError:
        hm = 0.0
    key = f"{path}|{mtime}|{size}|{hm}"
    with _lock:
        hit = _info_cache.get(key)
        if hit:
            return hit[1]
    info = get_info(path)
    with _lock:
        if len(_info_cache) > 200:
            _info_cache.clear()
        _info_cache[key] = (key, info)
    return info


def get_xy(info: ScanInfo) -> tuple[np.ndarray, np.ndarray]:
    """Map point positions from the stack h5 (cached)."""
    key = info.h5_file or info.path
    with _lock:
        if key in _xy_cache:
            return _xy_cache[key]
    x = y = np.array([])
    if info.h5_file:
        try:
            with _open_h5(info.h5_file) as f:
                if "hexapod_waves/x" in f and "hexapod_waves/y" in f:
                    x = np.asarray(f["hexapod_waves/x"][:], dtype=np.float64)
                    y = np.asarray(f["hexapod_waves/y"][:], dtype=np.float64)
        except Exception:  # noqa: BLE001
            pass
    if not len(x):
        # fallback: geometry from the first eV dir's map h5, if any
        ev_dirs = _ev_dirs(info.path) if info.kind == "stack" else {}
        if ev_dirs:
            for fn in glob.glob(os.path.join(info.path, ev_dirs[info.completed_energies[0]], "*.h5")):
                try:
                    with _open_h5(fn) as f:
                        if "hexapod_waves/x" in f:
                            x = np.asarray(f["hexapod_waves/x"][:], dtype=np.float64)
                            y = np.asarray(f["hexapod_waves/y"][:], dtype=np.float64)
                            break
                except Exception:  # noqa: BLE001
                    continue
    if not len(x):
        probe = os.path.join(info.path, next(iter(ev_dirs.values()))) if ev_dirs else info.path
        bins = sorted(glob.glob(os.path.join(probe, "sdd*_*.bin")))
        if bins:
            n = os.path.getsize(bins[0]) // 4 // SDD_PIXELS
            x = np.arange(n, dtype=np.float64)
            y = np.zeros(n)
    with _lock:
        _xy_cache[key] = (x, y)
        if len(_xy_cache) > 100:
            _xy_cache.clear()
            _xy_cache[key] = (x, y)
    return x, y


# --------------------------------------------------------------------------- #
# detector data
# --------------------------------------------------------------------------- #

def read_bin(path: str, pixels: int = SDD_PIXELS) -> np.ndarray | None:
    """(n_points, pixels) uint32 array, cached by (mtime, size)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = path
    with _lock:
        hit = _bin_cache.get(key)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
    try:
        data = np.fromfile(path, dtype=np.uint32)
    except OSError:
        return None
    if data.size == 0:
        return None
    n = data.size // pixels
    arr = data[: n * pixels].reshape(n, pixels)
    global _bin_cache_bytes
    with _lock:
        if len(_bin_cache) > _MAX_BINS:
            _bin_cache.clear()
            _bin_cache_bytes = 0
        while (_bin_cache_bytes + arr.nbytes > _BIN_CACHE_BUDGET
               and _bin_cache):
            _, _, old = _bin_cache.pop(next(iter(_bin_cache)))
            _bin_cache_bytes -= old.nbytes
        _bin_cache[key] = (st.st_mtime, st.st_size, arr)
        _bin_cache_bytes += arr.nbytes
    return arr


#: MCC frame columns, in file order. The beamline convention (and the
#: normalization i0 override) counts ch1 = column 0; TEY is column 3.
MCC_N_CH = 8
MCC_I0_COL = 0
MCC_TEY_COL = 3


def _mcc_cols_slow(path: str) -> list[list[float]]:
    """Tolerant row-by-row parse (the reference semantics, see parse_mcc)."""
    cols: list[list[float]] = [[] for _ in range(MCC_N_CH)]
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#"):
                continue
            try:
                float(row[0])          # validates the row head
            except (ValueError, IndexError):
                continue
            for c in range(MCC_N_CH):
                try:
                    cols[c].append(float(row[c]) if c < len(row) else 0.0)
                except (ValueError, IndexError):
                    cols[c].append(0.0)
    return cols


def _mcc_cols_fast(path: str) -> list[list[float]] | None:
    """Vectorised parse of a well-formed frame (every row numeric and the
    same width, '#' comment lines allowed): ~10x faster than the row loop,
    which dominated a 200-energy stack pass (0.34 s per 50k-row frame).
    None for anything irregular - the caller then uses the tolerant path,
    so ragged / non-numeric files keep their exact semantics."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")      # empty-file warning -> slow
            arr = np.loadtxt(path, delimiter=",", comments="#", ndmin=2,
                             dtype=np.float64)
    except (ValueError, UserWarning, OSError):
        return None
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    cols = [arr[:, c].tolist() if c < arr.shape[1] else [0.0] * arr.shape[0]
            for c in range(MCC_N_CH)]
    return cols


def parse_mcc(map_dir: str, n_points: int) -> dict | None:
    """All MCC channels from mcc_flyer_*.csv.

    Returns ``{"cols": [list per column 0..7], "is_map": bool}`` (newest
    file wins). A row whose first column is not numeric is skipped; a row
    shorter than the frame pads the missing channels with 0.0 (older
    frames carry fewer columns). ``is_map`` is False for a single-row
    (non-imaging) frame, which must not be truncated to n_points.
    """
    files = sorted(glob.glob(os.path.join(map_dir, "mcc_flyer_*.csv")),
                   key=os.path.getmtime, reverse=True)
    if not files:
        return None
    try:
        cols = _mcc_cols_fast(files[0])
        if cols is None:
            cols = _mcc_cols_slow(files[0])
        if not cols[MCC_I0_COL]:
            return None
        is_map = len(cols[MCC_I0_COL]) > 2
        take = min(n_points, len(cols[0])) if is_map else len(cols[0])
        return {"cols": [c[:take] for c in cols], "is_map": is_map}
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# calibration (sgmcore detector profiles)
# --------------------------------------------------------------------------- #

CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "calibration_config.json")


def load_calibration() -> dict:
    try:
        with open(CALIB_PATH) as fh:
            return json.load(fh)
    except OSError:
        return {}


def _import_sgmcore():
    """Import sgmcore.tracking (sgmcore ships in the same wheel; the
    sibling-checkout path hack is gone now that it lives in this repo)."""
    try:
        import sgmcore.tracking as tracking
        return tracking
    except ImportError:
        return None


_tracking = _import_sgmcore()
try:
    from sgmcore.xrf import LINES as _XRF_LINES
except ImportError:
    _XRF_LINES = {"O_Ka": 524.9, "C_Ka": 277.0, "N_Ka": 392.4}
try:
    # stream-shift estimator/correction (pure logic); without sgmcore the
    # shift correction reports itself unavailable instead of failing a map
    from sgmcore import streamshift as _streamshift
except ImportError:
    _streamshift = None

O_KA_EV = float(_XRF_LINES.get("O_Ka", 524.9))
#: historic default XRF window (O K-alpha +/- 50 eV); used when the scan
#: gives no edge information (see standards.default_xrf_roi)
DEFAULT_XRF_ROI = (round(O_KA_EV - 50.0, 1), round(O_KA_EV + 50.0, 1))


def default_xrf_roi(info) -> dict:
    """XRF window the viewer opens on for this scan, and why.

    The scan's own edge (name tokens, then its excitation range) decides
    which emission line the view centres on - a C K scan opens on C K-alpha,
    an Fe L scan on Fe L-alpha - falling back to the historic O K-alpha
    window. Pure logic lives in sgmcore.standards; this only adapts the
    catalogue row to it.
    """
    try:
        from sgmcore import standards
    except ImportError:
        standards = None
    es = list(info.completed_energies or [])
    ev_min = float(info.excitation) if info.excitation is not None else (es[0] if es else None)
    ev_max = ev_min if ev_min is not None else None
    if es:
        ev_min, ev_max = float(es[0]), float(es[-1])
    if standards is None:
        return {"lo": DEFAULT_XRF_ROI[0], "hi": DEFAULT_XRF_ROI[1],
                "line": "O_Ka", "energy": O_KA_EV, "edge": None,
                "basis": "fallback", "half_ev": 50.0}
    r = standards.default_xrf_roi(info.scan_name, ev_min, ev_max)
    # a scan whose range ends below the fallback line has no O K-alpha to
    # show either (e.g. a C K scan at 284-300 eV): keep the line's window
    # instead of a collapsed one
    lo, hi = r["lo"], r["hi"]
    if hi <= lo:
        lo, hi = standards.FALLBACK_LINE[1] - standards.K_LINE_HALF_EV, \
                 standards.FALLBACK_LINE[1] + standards.K_LINE_HALF_EV
        r = dict(r, lo=round(max(0.0, lo), 1), hi=round(hi, 1))
    return r


class _LinearProfile:
    """Fallback calibration: E = offset + gain*ch (from calibration_config.json)."""

    def __init__(self, gain: float, offset: float, threshold_ch: int = 16):
        self.gain_ev_per_ch = gain
        self.offset_ev = offset
        self.quad_ev_per_ch2 = 0.0
        self.threshold_ch = threshold_ch

    def channel_of(self, energy_ev):
        return (np.asarray(energy_ev, dtype=float) - self.offset_ev) / self.gain_ev_per_ch

    def energy_of(self, channel):
        return self.offset_ev + self.gain_ev_per_ch * np.asarray(channel, dtype=float)


#: Per-scan *applied* (automatic, phase F) calibration, injected by the web
#: layer from the energy_calibration store (web._attach_calibration / the
#: /calibration/auto endpoint). scan_id -> {det: {"gain", "offset"}}; a
#: detector absent from the map keeps its stored profile. calibration_for
#: consults it so every energy conversion of a scan - spectra, peak
#: assignment, ROI channels, map fits - uses the applied values. The store
#: itself lives in the web layer; this module never touches the database.
_APPLIED_CALIB: dict[int, dict[str, dict]] = {}
_APPLIED_LOCK = threading.Lock()


def set_applied_calibration(scan_id: int, applied: dict | None) -> None:
    """Register (or, with ``None``/empty, clear) a scan's applied calibration.

    ``applied`` maps detector -> {"gain": eV/channel, "offset": eV}. Only
    detectors whose automatic decision was applied belong here.
    """
    sid = int(scan_id)
    with _APPLIED_LOCK:
        if applied:
            _APPLIED_CALIB[sid] = {
                str(d): {"gain": float(v["gain"]), "offset": float(v["offset"])}
                for d, v in applied.items()}
        else:
            _APPLIED_CALIB.pop(sid, None)


def clear_applied_calibration(scan_id: int) -> None:
    """Drop a scan's applied calibration (stored profiles take over again)."""
    with _APPLIED_LOCK:
        _APPLIED_CALIB.pop(int(scan_id), None)


def applied_calibration(info) -> dict[str, dict]:
    """The applied calibration in force for ``info`` ({} when none / no id)."""
    sid = getattr(info, "scan_id", None)
    if sid is None:
        return {}
    with _APPLIED_LOCK:
        return dict(_APPLIED_CALIB.get(int(sid), {}))


def calibration_for(info: ScanInfo) -> dict:
    """Per file-label detector calibration.

    Keys are *file* labels (sdd1..sdd4 as written on disk). Labels are detector
    identities - a label always names the same hardware and calibration profile
    - but the position it occupied depends on the scan era (2026-07-01
    rearrangement, sgmcore.config.SDD_PLACEMENTS); each value carries the
    sgmcore DetectorProfile for that label and acquisition date (epoch chosen
    from profiles/detector_log.json), plus display metadata.

    When the scan carries an automatic (phase F) determination - ``info.scan_id``
    set and the web layer has registered applied values for it - the affected
    detectors get the applied gain/offset on a copy of their profile (the line
    shape, threshold and any quadratic term stay as characterized); ``calib_applied``
    marks them. The scan data and the stored profiles are never modified.
    """
    out = {}
    acquired = info.acquired or date.today()
    era = sdd_era(acquired)
    fallback = load_calibration()
    applied = applied_calibration(info)
    for det in info.detectors:
        epoch, characterized = "default", False
        profile = None
        if _tracking is not None:
            profile, characterized = _tracking.profile_for(det, acquired)
            epoch = profile.epoch
        if profile is None:
            base = fallback.get(det, {})
            profile = _LinearProfile(float(base.get("m", 10.0)),
                                     float(base.get("b", 0.0)))
        calib_applied = False
        if det in applied:
            profile = copy.copy(profile)
            profile.gain_ev_per_ch = float(applied[det]["gain"])
            profile.offset_ev = float(applied[det]["offset"])
            calib_applied = True
        out[det] = {"profile": profile, "era": era, "epoch": epoch,
                    "characterized": characterized,
                    "position": SDD_PLACEMENTS[era].get(det, ("", 0, 0))[0],
                    "gain": float(profile.gain_ev_per_ch),
                    "offset": float(profile.offset_ev),
                    "calib_applied": calib_applied}
    return out


def ev_roi_channels(profile, ev_lo: float, ev_hi: float) -> tuple[int, int]:
    """eV window -> integer channel ROI [lo, hi) via the detector calibration."""
    lo = int(np.floor(float(np.min(profile.channel_of(ev_lo)))))
    hi = int(np.ceil(float(np.max(profile.channel_of(ev_hi))))) + 1
    return (max(0, min(lo, 255)), max(0, min(hi, 256)))


def roi_sum(arr: np.ndarray, lo: int, hi: int, bg: int = 0,
            baseline_n: int = 0) -> np.ndarray:
    """Counts in channels [lo, hi) per spectrum, minus a flat background from
    ``bg`` channels on each side (sgmxrf.pixelmaps.roi_counts convention).

    ``baseline_n`` > 0 first subtracts each spectrum's electronic baseline
    - the mean of its lowest ``baseline_n`` channels (sgmcore.streamshift.
    baseline_correct) - from every higher channel; the head channels define
    the baseline and are left alone. 0 (the default) leaves the sum
    byte-identical to the raw counts."""
    if baseline_n and baseline_n > 0:
        if _streamshift is None:
            raise UnsupportedScan("sgmcore.streamshift unavailable")
        arr = _streamshift.baseline_correct(arr, int(baseline_n))
    n = arr.shape[1]
    lo = max(0, min(lo, n))
    hi = max(lo, min(hi, n))
    peak = arr[:, lo:hi].sum(axis=1, dtype=np.float64)
    if bg > 0 and hi > lo:
        left = arr[:, max(0, lo - bg):lo]
        right = arr[:, hi:min(n, hi + bg)]
        parts = []
        if left.shape[1]:
            parts.append(left.mean(axis=1, dtype=np.float64))
        if right.shape[1]:
            parts.append(right.mean(axis=1, dtype=np.float64))
        if parts:
            peak -= np.mean(parts, axis=0) * (hi - lo)
    return peak


# --------------------------------------------------------------------------- #
# gridding
# --------------------------------------------------------------------------- #

def _infer_steps(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    """Nominal raster spacing per axis from the coordinates themselves: the
    median gap between sorted unique positions. Used when the scan metadata
    lacks step_size, so the display grid can still be capped at the native
    measurement spacing (per axis - scans are not always square) instead of
    oversampling it into holes."""
    out = []
    for a in (x, y):
        u = np.unique(np.round(a, 6))
        d = np.diff(u)
        d = d[d > 0]
        out.append(float(np.median(d)) if len(d) else None)
    return out[0], out[1]


_BIN_EPS = 1e-4          # bin-index nudge in cell units; see _bin_xy


def _bin_xy(xa: np.ndarray, ya: np.ndarray, x0: float, dx: float,
            y0: float, dy: float, nx: int, ny: int) -> np.ndarray:
    """Flat (iy*nx + ix) bin index per point over a nx x ny grid with cell
    size (dx, dy) anchored at (x0, y0) - the same floor-into-bin semantics
    as np.histogram2d, plus a tiny epsilon nudge.

    Regular rasters place points exactly on bin edges (row spacing equals
    the cell size), while the edges themselves carry wobble: ~1e-14 from
    the float64 span/bins arithmetic on gen3 scans, and up to ~1e-5 cell
    units from the float32-stored coordinates of gen1/2 fly-rasters (the
    ulp at a 15 mm coordinate is ~1e-6 mm).  Without the nudge a row
    sitting one ulp *below* its edge floors into the bin above the one
    meant to hold it, emptying that bin - the full-width black stripes
    seen on survey maps (rows 4/8/12/16 of one map) and the dotted cmesh
    maps of GEN12_PLAN G2.  The nudge is ~4 orders of magnitude below the
    point spacing (one cell) and ~10 nm of travel, so it only resolves the
    exactly-on-the-edge case: an edge belongs to the bin that starts there.
    Out-of-range points are clipped into the border bin (histogram2d would
    drop them; x0/x1 are the data extent, so this only matters for the max
    coordinate)."""
    ix = np.floor((xa - x0) / dx + _BIN_EPS).astype(np.int64)
    iy = np.floor((ya - y0) / dy + _BIN_EPS).astype(np.int64)
    np.clip(ix, 0, nx - 1, out=ix)
    np.clip(iy, 0, ny - 1, out=iy)
    return iy * nx + ix


def _pass_step(pos: np.ndarray) -> float | None:
    """Pass-to-pass spacing from the positive consecutive gaps of the pass
    axis.  A jittering positioner buries the jumps under a bulk of within-
    pass wobble (one scan: wobble ~1.4e-4 mm with a tail past 1e-3 vs
    jumps ~0.4 mm), so peel the bulk off iteratively: keep the gaps above
    5x the median of the previous selection until fewer than two survive,
    and take the median of the last selection that still held two or more
    (the two-or-more guard rejects a single encoder glitch).  With no
    wobble bulk - an axis that repeats exactly within a pass - every
    positive gap is already a jump and the plain median is right."""
    if not len(pos):
        return None
    med = float(np.median(pos))
    sel = pos[pos > 5.0 * med]
    best = sel if len(sel) >= 2 else None
    while best is not None:
        nxt = best[best > 5.0 * float(np.median(best))]
        if len(nxt) < 2:
            break
        best = nxt
    return float(np.median(best)) if best is not None else med


def _grid_holes(grid: np.ndarray) -> tuple[float, float]:
    """(row, col) fraction of fully-empty lines *interleaved* with
    occupied ones - the stripe signature of an axis binned finer than its
    measurement structure (dots and stripes instead of a solid raster).
    Empty lines outside the occupied span are footprint sparsity (a small
    sample in a large scan area), not oversampling, so they do not count.
    Row occupancy depends on the y-binning alone and column occupancy on
    the x-binning alone, so the two fractions localize a striped axis."""
    def frac(occ: np.ndarray) -> float:
        idx = np.flatnonzero(occ)
        if len(idx) < 3:
            return 0.0
        return float((~occ[idx[0]:idx[-1] + 1]).mean())
    return (frac(np.isfinite(grid).any(axis=1)),
            frac(np.isfinite(grid).any(axis=0)))


def _native_steps(x: np.ndarray, y: np.ndarray
                  ) -> tuple[float | None, float | None]:
    """Measurement spacing (sx, sy) of a fly-raster, from the *acquisition
    order* - never unique-value diffs, which read a drifting axis as
    infinite density and oversample it into holes (GEN12_PLAN G2: the
    served map must read as a raster, not dots).

    The scan axis advances by ~one spacing at every point, so its median
    |gap| is the spacing; the pass axis repeats within a pass, so its
    median |gap| is encoder wobble (~0).  Roles come from that magnitude,
    not from sign fractions: a serpentine raster (one map reverses
    every pass) has ~half its scan-axis gaps negative, exactly like a
    jittery pass axis - and rasters are not square anyway (another scan:
    0.11 mm along the scan axis vs 0.53 mm across it).  Scan-axis spacing:
    the median positive gap (serpentine reversals and row resets are
    negative or rare).  Pass-axis spacing: the jumps peeled out of the
    wobble by :func:`_pass_step`."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dx, dy = np.diff(x), np.diff(y)
    if not len(dx) or not len(dy):
        return None, None
    if np.median(np.abs(dx)) >= np.median(np.abs(dy)):
        pos_f, pos_s = dx[dx > 0], dy[dy > 0]
        return (float(np.median(pos_f)) if len(pos_f) else None,
                _pass_step(pos_s))
    pos_f, pos_s = dy[dy > 0], dx[dx > 0]
    return (_pass_step(pos_s),
            float(np.median(pos_f)) if len(pos_f) else None)


def _grid_geometry(xa: np.ndarray, ya: np.ndarray, bins: int,
                   step: float | None = None,
                   steps: tuple[float | None, float | None] | None = None,
                   ) -> tuple[list[float], int, int]:
    """(extent, nx, ny) of the gridded raster: the cell size is span/bins
    but never smaller than the measurement spacing on that axis (no invented
    resolution; capped per axis, since scans are not always square). Shared
    by make_grid and the cluster label grid, so overlay layouts match the
    map raster. ``steps`` overrides the per-axis spacing estimate (e.g. the
    acquisition-order spacing of a fly-raster); a ``None`` entry falls back
    to :func:`_infer_steps` for that axis."""
    x0, x1 = float(xa.min()), float(xa.max())
    y0, y1 = float(ya.min()), float(ya.max())
    if x0 == x1:
        x1 = x0 + 1
    if y0 == y1:
        y1 = y0 + 1
    extent = [x0, x1, y0, y1]
    base = max(x1 - x0, y1 - y0) / bins
    ix, iy = _infer_steps(xa, ya)
    if steps is not None:
        sx, sy = (steps[0] or ix, steps[1] or iy)
    elif step:
        sx, sy = float(step), float(step)
    else:
        sx, sy = ix, iy
    # cell size per axis: never finer than the measurement spacing there
    px = max(base, sx or 0.0)
    py = max(base, sy or 0.0)
    nx = int(max(8, min(MAX_GRID_BINS, round((x1 - x0) / px))))
    ny = int(max(8, min(MAX_GRID_BINS, round((y1 - y0) / py))))
    return extent, nx, ny


def _empty_grid(bins: int, geo=None):
    """The all-NaN grid of a geometry-less or data-less product: the
    shared ``geo`` raster when the caller pinned one (a family of
    detector rasters that must line up), else the plain bins square."""
    if geo is not None:
        return (np.full((geo[2], geo[1]), np.nan, dtype=np.float32),
                list(geo[0]))
    return np.full((bins, bins), np.nan, dtype=np.float32), [0, 1, 0, 1]


def _shared_grid_geometry(x: np.ndarray, y: np.ndarray, bins: int,
                          step: float | None = None,
                          mask=None):
    """(extent, nx, ny) for a family of detector rasters that must share
    one grid.

    An interrupted scan can leave a detector's value stream shorter than
    the coordinate stream: geometry derived from each stream's own finite
    points would then differ per detector, and every cross-detector
    combination (the unmix, the view combine, the amplitude sum) needs
    one raster - shapes must line up before any per-pixel NaN handling
    can. The shared geometry covers every point with a coordinate (and
    inside ``mask`` when given); a cell no detector recorded stays NaN
    and the combination's per-pixel NaN handling covers it."""
    pts = np.isfinite(x) & np.isfinite(y)
    if mask is not None:
        pts &= mask
    if not pts.any():
        return None
    return _grid_geometry(x[pts], y[pts], bins, step)


def make_grid(x: np.ndarray, y: np.ndarray, z: np.ndarray,
              bins: int = 256, step: float | None = None,
              steps: tuple[float | None, float | None] | None = None,
              geo=None,
              ) -> tuple[np.ndarray, list[float]]:
    """Histogram2d -> (ny, nx) float32, C-contiguous; extent [xmin,xmax,ymin,ymax].

    The cell size is ``span/bins`` but never smaller than the measurement
    spacing on that axis (no invented resolution; capped per axis, since
    scans are not always square), and ``bins`` counts along the longer
    axis. A square bins x bins grid on a non-square extent would sample x
    and y at different physical sizes.

    Value per bin is the *mean* of the points that fell into it (SGMBskyLive
    grid_data convention); bins with no valid points are NaN and are never
    filled or fabricated.

    ``geo`` (a precomputed ``(extent, nx, ny)`` from :func:`_grid_geometry`)
    pins the raster instead of deriving it from this stream's finite points
    - the shared-geometry contract of a composite family (see
    :func:`_shared_grid_geometry`); None keeps the derived behaviour.
    """
    bins = int(max(8, min(bins, MAX_GRID_BINS)))
    if not len(x) or not len(y) or not len(z):
        return _empty_grid(bins, geo)
    n = min(len(x), len(y), len(z))
    xa, ya, za = x[:n], y[:n], z[:n]
    mask = np.isfinite(xa) & np.isfinite(ya) & np.isfinite(za)
    xa, ya, za = xa[mask], ya[mask], za[mask]
    if not len(xa):
        return _empty_grid(bins, geo)
    if geo is not None:
        extent, nx, ny = geo
    else:
        extent, nx, ny = _grid_geometry(xa, ya, bins, step, steps)
    x0, y0 = extent[0], extent[2]
    flat = _bin_xy(xa, ya, x0, (extent[1] - x0) / nx, y0,
                   (extent[3] - y0) / ny, nx, ny)
    sums = np.bincount(flat, weights=za, minlength=nx * ny).reshape(ny, nx)
    hits = np.bincount(flat, minlength=nx * ny).reshape(ny, nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(hits > 0, sums / np.maximum(hits, 1), np.nan)
    # rows = y, row 0 = ymax (image convention: +y up on screen)
    grid = np.ascontiguousarray(grid[::-1].astype(np.float32))
    return grid, extent


def _grid_key(*parts) -> str:
    return "|".join(str(p) for p in parts)


# --------------------------------------------------------------------------- #
# XAS + maps
# --------------------------------------------------------------------------- #

def _detector_files(map_dir: str) -> dict[str, str]:
    out = {}
    try:
        entries = os.listdir(map_dir)
    except OSError:
        return out
    for fn in entries:
        # sdd1_0.bin (current) and sdd10.bin (old format) both name
        # detector sdd1; trailing digits are the frame index
        m = re.match(r"(sdd[1-4]|xeol\d*)_?\d*[\._]", fn)
        if m and (fn.endswith(".bin") or fn.endswith(".out")):
            out.setdefault(m.group(1), os.path.join(map_dir, fn))
    return out


# --------------------------------------------------------------------------- #
# stack reduction caches
# --------------------------------------------------------------------------- #
# A stack is ~35 GB on HR scans and the viewer's heavy endpoints (xas,
# summary, xrftot, peaks, calibration) all want a reduction of the same
# files. Two shared products avoid re-reading them:
#
# * the *spectra table*: per (energy, detector) the pixel-summed spectrum.
#   Unmasked spectrum consumers (xrftot, peaks, element guess, calibration)
#   sum rows of this table instead of re-reading rasters.
# * the *base* of get_xas (energies, ROI intensities, per-point window sums,
#   MCC): independent of ``bins`` and of the stream-shift correction, so xas
#   and summary requests (different bins, shift or not) share one pass; the
#   correction resamples the cached base's integrated stream at assembly
#   time, so a shift request over a cached base re-reads no detector files.
#
# Passes run one at a time per scan (a concurrent pass over the same files
# only thrashes the file cache). Both products also persist under
# preprocessed/, validated by the eV directories' mtimes; a scan whose newest
# eV directory is younger than _STACK_FRESH_S may still be growing and is
# never persisted.

_STACK_FRESH_S = 300.0
_SPEC_VERSION = 1
_XAS_DISK_VERSION = 1
_XAS_DISK_KEEP = 24          # persisted xas base products kept per scan
_SPEC_BULK = 8               # uncached energies that justify a full pass
_MAX_XAS_BASE = 8
_MAX_SPEC_TABLES = 16
_xas_base_cache: dict[str, dict] = {}
_SPEC_TABLES: dict[str, dict] = {}
_SPEC_LOCK = threading.Lock()


def _prune_dir(d: str, prefix: str, keep: int) -> None:
    try:
        paths = [os.path.join(d, n) for n in os.listdir(d)
                 if n.startswith(prefix) and n.endswith(".npz")]
        ents = sorted(((os.stat(p).st_mtime, p) for p in paths), reverse=True)
    except OSError:
        return
    for _, p in ents[keep:]:
        try:
            os.remove(p)
        except OSError:
            pass


def _npz_save(path: str | None, meta: dict, arrays: dict,
              prefix: str | None = None, keep: int = 0) -> None:
    """Atomic best-effort write of ``meta`` (JSON) + ``arrays``."""
    if not path:
        return
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        blob = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        with open(tmp, "wb") as f:
            np.savez(f, meta=blob, **arrays)
        os.replace(tmp, path)
    except (OSError, ValueError, TypeError):
        try:
            os.remove(tmp)
        except OSError:
            pass
        return
    if prefix and keep:
        _prune_dir(os.path.dirname(path), prefix, keep)


def _npz_load(path: str | None):
    """(meta, arrays) or None when missing/unreadable."""
    if not path or not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode("utf-8"))
            arrays = {k: z[k] for k in z.files if k != "meta"}
        return meta, arrays
    except (OSError, ValueError, KeyError):
        return None


def _ev_stamp(info, ev_dirs: dict, ev: float) -> float | None:
    d = ev_dirs.get(ev)
    if not d:
        return None
    try:
        return os.stat(os.path.join(info.path, d)).st_mtime
    except OSError:
        return None


def _stack_stamp(info, ev_dirs: dict) -> dict:
    """Fingerprint of a stack's completed energies: count, newest eV-dir
    write and h5 mtime. Any change invalidates the persisted products."""
    newest = 0.0
    for ev in info.completed_energies:
        s = _ev_stamp(info, ev_dirs, ev)
        if s is not None and s > newest:
            newest = s
    try:
        h5 = os.path.getmtime(info.h5_file) if info.h5_file else 0.0
    except OSError:
        h5 = 0.0
    return {"n": len(info.completed_energies), "newest": newest, "h5": h5}


def _stack_stable(stamp: dict) -> bool:
    return stamp["newest"] > 0 and time.time() - stamp["newest"] > _STACK_FRESH_S


def _stackcache_path(info, sub: str, name: str) -> str | None:
    pp = _preprocessed_dir(info)
    if not pp:
        return None
    return os.path.join(pp, sub, name)


# ---- spectra table ---------------------------------------------------------

def _spec_disk_path(info) -> str | None:
    return _stackcache_path(
        info, "stackspec", os.path.basename(info.path.rstrip("/")) + ".npz")


def _spec_table(info) -> dict:
    """ev -> {"stamp", "spec": {det: (spectrum, n_rows)}}; loads the
    persisted table on first use."""
    with _SPEC_LOCK:
        tab = _SPEC_TABLES.get(info.path)
    if tab is not None:
        return tab
    tab = {}
    got = _npz_load(_spec_disk_path(info))
    if got and got[0].get("version") == _SPEC_VERSION:
        meta, arrs = got
        evs, stamps = arrs.get("evs"), arrs.get("stamps")
        for det in meta.get("dets", []):
            spec = arrs.get(f"spec_{det}")
            have = arrs.get(f"have_{det}")
            rows = arrs.get(f"rows_{det}")
            if evs is None or stamps is None or spec is None \
                    or have is None or rows is None:
                continue
            for i, ev in enumerate(evs):
                if have[i]:
                    ent = tab.setdefault(
                        float(ev), {"stamp": float(stamps[i]), "spec": {}})
                    ent["spec"][det] = (spec[i], int(rows[i]))
    with _SPEC_LOCK:
        if len(_SPEC_TABLES) >= _MAX_SPEC_TABLES:
            _SPEC_TABLES.pop(next(iter(_SPEC_TABLES)))
        return _SPEC_TABLES.setdefault(info.path, tab)


def _spec_save(info, tab: dict) -> None:
    p = _spec_disk_path(info)
    if not p:
        return
    now = time.time()
    with _SPEC_LOCK:
        evs = sorted(ev for ev, e in tab.items()
                     if now - e["stamp"] > _STACK_FRESH_S)
        snap = {ev: dict(tab[ev]["spec"]) for ev in evs}
        stamps = [tab[ev]["stamp"] for ev in evs]
    dets = sorted({d for ev in evs for d in snap[ev]})
    if not evs or not dets:
        return
    arrays = {"evs": np.asarray(evs, dtype=np.float64),
              "stamps": np.asarray(stamps, dtype=np.float64)}
    for det in dets:
        nch = next(len(snap[ev][det][0]) for ev in evs if det in snap[ev])
        spec = np.zeros((len(evs), nch))
        have = np.zeros(len(evs), dtype=bool)
        rows = np.zeros(len(evs), dtype=np.int64)
        for i, ev in enumerate(evs):
            ent = snap[ev].get(det)
            if ent is not None and len(ent[0]) == nch:
                spec[i], have[i], rows[i] = ent[0], True, ent[1]
        arrays[f"spec_{det}"], arrays[f"have_{det}"] = spec, have
        arrays[f"rows_{det}"] = rows
    _npz_save(p, {"version": _SPEC_VERSION, "dets": dets}, arrays)


def _spec_merge(info, new: dict) -> None:
    """Add a pass's per-energy spectra: ev -> {"stamp", "spec": {det: ..}}."""
    tab = _spec_table(info)
    with _SPEC_LOCK:
        for ev, rec in new.items():
            ent = tab.get(ev)
            if ent is None or ent["stamp"] != rec["stamp"]:
                ent = tab[ev] = {"stamp": rec["stamp"], "spec": {}}
            ent["spec"].update(rec["spec"])
    _spec_save(info, tab)


def _raster_spectrum(arr: np.ndarray) -> np.ndarray:
    # uint64 accumulation is exact and skips the float conversion pass
    return arr.sum(axis=0, dtype=np.uint64).astype(np.float64)


def _ensure_spectra(info) -> None:
    """Fill the spectra table in one fused pass: the default-ROI get_xas the
    page itself requests (same cache entry), so the map/XAS requests that
    follow are cache hits instead of a second read of the stack."""
    roi = default_xrf_roi(info)
    try:
        get_xas(info, xrf_roi=(round(float(roi["lo"]), 2),
                               round(float(roi["hi"]), 2)))
    except UnsupportedScan:
        pass


def _spectra_for(info, det: str, energies: list, ev_dirs: dict):
    """{ev: (spectrum, n_rows)} for the energies that carry ``det``,
    from the spectra table; uncached energies are read (and tabled)."""
    pix = XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS
    tab = _spec_table(info)

    def lookup():
        found, missing = {}, []
        for ev in energies:
            st = _ev_stamp(info, ev_dirs, ev)
            with _SPEC_LOCK:
                ent = tab.get(ev)
                rec = (ent["spec"].get(det)
                       if ent and st is not None and ent["stamp"] == st
                       else None)
            if rec is not None:
                found[ev] = rec
            else:
                missing.append((ev, st))
        return found, missing

    found, missing = lookup()
    if len(missing) >= _SPEC_BULK and info.kind == "stack":
        _ensure_spectra(info)
        found, missing = lookup()
    new = {}
    for ev, st in missing:
        d = ev_dirs.get(ev)
        if not d or st is None:
            continue
        f = _detector_files(os.path.join(info.path, d)).get(det)
        if not f:
            continue
        arr = read_bin(f, pix)
        if arr is None:
            continue
        rec = (_raster_spectrum(arr), arr.shape[0])
        found[ev] = rec
        new[ev] = {"stamp": st, "spec": {det: rec}}
    if new:
        _spec_merge(info, new)
    return found


# ---- xas base product -------------------------------------------------------

def _xas_sig(xrf_roi, bg, per_det_ch, cal, map_roi, map_poly, energy_roi,
             cluster_key, baseline_n=0) -> str:
    # the baseline depth only rides the signature when it is on: with the
    # default (0) the key stays byte-identical to the pre-baseline builds,
    # so existing in-memory and on-disk base products survive untouched
    extra = int(baseline_n) if baseline_n and baseline_n > 0 else ""
    return _grid_key(
        xrf_roi, bg, json.dumps(per_det_ch, sort_keys=True),
        json.dumps({d: [c["gain"], c["offset"], c["era"], c["epoch"],
                        c["position"]] for d, c in sorted(cal.items())},
                   sort_keys=True, default=str),
        map_roi, map_poly, energy_roi, cluster_key, extra)


def _xas_disk_name(info, kind: str, text: str) -> str:
    token = hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]
    return f"{os.path.basename(info.path.rstrip('/'))}__{kind}_{token}.npz"


def _xas_base_save(info, path, stamp, base, n_pts) -> None:
    meta = {"version": _XAS_DISK_VERSION, "stamp": stamp, "n_pts": n_pts,
            "energies": [float(e) for e in base["energies"]],
            "intensities": {d: [float(v) for v in s]
                            for d, s in base["intensities"].items()},
            "mcc_cols": base["mcc_cols"],
            "has_summary": base["has_summary"],
            "mcc_has": base["mcc_has_ch"]}
    arrays = {f"sum_{d}": a for d, a in base["summaries"].items()
              if base["has_summary"].get(d)}
    arrays.update({f"mcc_{c}": a for c, a in enumerate(base["mcc_sums"])
                   if base["mcc_has_ch"][c]})
    _npz_save(path, meta, arrays,
              os.path.basename(info.path.rstrip("/")) + "__", _XAS_DISK_KEEP)


def _xas_base_load(info, path, stamp, n_pts):
    got = _npz_load(path)
    if not got:
        return None
    meta, arrs = got
    if meta.get("version") != _XAS_DISK_VERSION \
            or meta.get("stamp") != stamp or meta.get("n_pts") != n_pts:
        return None
    try:
        summaries = {d: (arrs[f"sum_{d}"] if f"sum_{d}" in arrs
                         else np.zeros(n_pts))
                     for d in info.detectors}
        mcc_sums = [arrs[f"mcc_{c}"] if f"mcc_{c}" in arrs
                    else np.zeros(n_pts) for c in range(MCC_N_CH)]
        if any(len(a) != n_pts for a in summaries.values()):
            return None
        has_summary = {d: bool(meta["has_summary"].get(d))
                       for d in info.detectors}
        return {"energies": meta["energies"],
                "intensities": meta["intensities"],
                "mcc_cols": meta["mcc_cols"],
                "summaries": summaries, "has_summary": has_summary,
                "mcc_sums": mcc_sums,
                "mcc_has_ch": [bool(v) for v in meta["mcc_has"]]}
    except (KeyError, TypeError):
        return None


def _xas_pass(info, ev_dirs, x, y, n_pts, per_det_ch, bg, mask, energy_roi,
              baseline_n=0):
    """One read pass over the completed energies: the bins-independent base
    product (all detectors, MCC, spectra table, per-point window sums).

    ``baseline_n`` > 0 applies the electronic baseline correction to the
    ROI sums (and the intensities derived from them); the persisted spectra
    table stays raw counts - it feeds the fit machinery, which has its own
    background handling.

    Detector files *and* the per-energy MCC frame are fetched through
    :func:`_read_pool` with a bounded lookahead: the next
    ``_READ_LOOKAHEAD`` energies are being read in the background while the
    current one is reduced - a single-stream read of hundreds of small
    files is latency-bound on GPFS round-trips, so the link idles between
    files unless several are in flight (the MCC csv is ~10 ms of the
    ~21 ms per-energy budget on its own, so it prefetches too). The
    reduction below is unchanged and stays in energy order, so the result
    is bit-identical to a sequential pass; only the fetch is parallelised.
    """
    energies: list[float] = []
    intensities: dict[str, list[float]] = {d: [] for d in info.detectors}
    mcc_cols: list[list[float]] = []
    summaries = {d: np.zeros(n_pts) for d in info.detectors}
    has_summary = {d: False for d in info.detectors}
    mcc_sums = [np.zeros(n_pts) for _ in range(MCC_N_CH)]
    mcc_has_ch = [False] * MCC_N_CH
    spec_new: dict = {}

    # read-ahead window: ev -> (det_files, {det: future}, mcc_future).
    # arm() runs once per energy (primed for the first few, then one step
    # ahead of the reduction); the loop below consumes each entry exactly
    # once.
    armed: dict = {}

    def arm(ev: float) -> None:
        if ev in armed:
            return
        md = os.path.join(info.path, ev_dirs.get(ev, ""))
        if not os.path.isdir(md):
            return
        det_files = _detector_files(md)
        pool = _read_pool()
        armed[ev] = (det_files,
                     {det: pool.submit(read_bin, fpath,
                                       XEOL_PIXELS if det.startswith("xeol")
                                       else SDD_PIXELS)
                      for det, fpath in det_files.items()},
                     pool.submit(parse_mcc, md, n_pts))

    ev_list = info.completed_energies
    look = max(1, _READ_LOOKAHEAD)

    # progress feedback for large stacks: one tick per completed energy,
    # plus the bytes its detector files carry (the page polls
    # /api/dataset/{id}/progress while the load is in flight). Started
    # before the read-ahead is primed, so even the first prefetched read
    # sees an active registry.
    _progress_start(info, len(ev_list))
    for ev in ev_list[:look]:
        arm(ev)

    try:
        for i, ev in enumerate(ev_list):
            map_dir = os.path.join(info.path, ev_dirs.get(ev, ""))
            if not os.path.isdir(map_dir):
                _progress_tick(info)
                continue
            stamp = _ev_stamp(info, ev_dirs, ev)
            in_window = (energy_roi is None
                         or energy_roi[0] - 1e-6 <= ev <= energy_roi[1] + 1e-6)
            pre = armed.pop(ev, None)
            if pre is None:
                det_files = _detector_files(map_dir)
                futures = None
                mcc_fut = None
            else:
                det_files, futures, mcc_fut = pre
            ev_bytes = sum(_file_size(p) for p in det_files.values())
            found = False
            for det, fpath in det_files.items():
                if futures is not None and det in futures:
                    arr = futures[det].result()
                else:
                    arr = read_bin(fpath, XEOL_PIXELS if det.startswith("xeol")
                                   else SDD_PIXELS)
                if arr is None:
                    continue
                found = True
                if stamp is not None:
                    spec_new.setdefault(ev, {"stamp": stamp, "spec": {}})[
                        "spec"][det] = (_raster_spectrum(arr), arr.shape[0])
                ch = per_det_ch.get(det)
                z = (roi_sum(arr, *ch, bg=bg, baseline_n=baseline_n)
                     if ch else None)
                if z is None:
                    continue
                m = min(len(z), n_pts) if n_pts else len(z)
                scalar = (float(z[:m].sum()) if mask is None
                          else float(z[mask[:m]].sum()))
                intensities.setdefault(det, []).append(scalar)
                if in_window:
                    nn = min(len(z), len(summaries[det]))
                    summaries[det][:nn] += z[:nn]
                    has_summary[det] = True
            mcc = (mcc_fut.result() if mcc_fut is not None
                   else parse_mcc(map_dir, n_pts))
            if mcc:
                cols = mcc["cols"]
                mcc_cols.append([float(np.asarray(c, dtype=np.float64).mean())
                                 if len(c) else 0.0 for c in cols])
                if in_window:
                    for c in range(MCC_N_CH):
                        col = np.asarray(cols[c], dtype=np.float64)
                        nn = min(len(col), n_pts)
                        if nn:
                            mcc_sums[c][:nn] += col[:nn]
                            mcc_has_ch[c] = True
            if found or mcc:
                energies.append(ev)
            _progress_tick(info, ev_bytes)
            j = i + look
            if j < len(ev_list):
                arm(ev_list[j])
    finally:
        _progress_end(info)

    # pad detector series that appeared mid-stack
    for det in intensities:
        if len(intensities[det]) < len(energies):
            intensities[det] += [0.0] * (len(energies) - len(intensities[det]))
    _spec_merge(info, spec_new)
    return {"energies": energies, "intensities": intensities,
            "mcc_cols": mcc_cols, "summaries": summaries,
            "has_summary": has_summary, "mcc_sums": mcc_sums,
            "mcc_has_ch": mcc_has_ch}


def _nxs_calibration(info: ScanInfo, stack=None) -> dict:
    """Per-detector calibration for a gen1/2 ``.nxs`` scan (GEN12_PLAN G1).

    :func:`calibration_for` with the file's own nominal emission axis
    (when it carries one - gen2 stores a fixed grid, e.g. 10 eV/ch from
    ch0) applied over the stored profile's gain/offset. The gen1/2
    detectors were never characterized here, so every energy scale is
    nominal; overriding on a *copy* of the profile keeps the line shape,
    threshold and any quadratic term that peak assignment needs, and
    leaves the stored profiles and the scan data untouched. A no-op for
    gen3 scans. ``stack`` is an open :class:`~sgmviewer.nxsstack.NxsStack`
    when the caller already has one; otherwise it is opened here (an
    unreadable file keeps the generic calibration - the caller reports
    the file condition, the calibration does not raise)."""
    cal = calibration_for(info)
    if getattr(info, "source", "gen3") != "nxs":
        return cal
    if stack is None:
        from .nxsstack import NxsStack, NxsStackError
        try:
            with NxsStack(info.path) as st:
                return _nxs_calibration(info, st)
        except NxsStackError:
            return cal
    em = stack.emission
    if em and em.get("step"):
        for d in cal:
            prof = copy.copy(cal[d]["profile"])
            prof.gain_ev_per_ch = float(em["step"])
            prof.offset_ev = float(em["lo"])
            cal[d] = dict(cal[d], profile=prof,
                          gain=float(em["step"]), offset=float(em["lo"]))
    return cal


#: Measured ``data/en`` axes of gen1/2 files, keyed by (path, size, mtime):
#: the Σ energy slider needs the full axis in every /info payload, the axis
#: is one float per point (small) and immutable once written.
_NXS_EN: dict = {}
_NXS_EN_MAX = 64


def _nxs_en_axis(path: str) -> list[float] | None:
    """The measured ``data/en`` axis as a list of floats (``None`` when the
    file has none or cannot be opened). Rounded to 3 decimals: the slider
    and the energy chips show 1-2 decimals, and 1 meV is far below the
    encoder's own jitter."""
    from .nxsstack import NxsStack, NxsStackError
    try:
        stt = os.stat(path)
        key = (path, stt.st_size, round(stt.st_mtime, 3))
    except OSError:
        return None
    with _lock:
        hit = _NXS_EN.get(key)
    if hit is not None:
        return hit
    try:
        with NxsStack(path) as stack:
            en = stack.en
            out = None if en is None else [round(float(v), 3) for v in en]
    except NxsStackError:
        return None
    with _lock:
        if len(_NXS_EN) > _NXS_EN_MAX:
            _NXS_EN.clear()
        _NXS_EN[key] = out
    return out


def nxs_monitor_names(info: ScanInfo) -> list[str]:
    """The gen1/2 ``.nxs`` file's own monitor channels (metadata only -
    the cached inspect facts, no payload read). ``[]`` when the file
    cannot be opened: the In-line dropdown then simply offers nothing."""
    from .nxsstack import NxsStack, NxsStackError
    try:
        with NxsStack(info.path) as stack:
            return list(stack.monitors)
    except (NxsStackError, OSError):
        return []


def nxs_monitor_curve(info: ScanInfo, name: str):
    """One in-file monitor of a gen1/2 ``.nxs`` stack as
    ``(energies, values)`` on the file's own ``en`` axis, **exactly as
    written** - no gain, no rescaling, no unit claim (whether the
    counters hold raw counts or processed sums is the archive's own
    business, GEN12_PLAN.md §0.2.2; the /flux layer labels it as such).

    A monitor shorter than the point axis pads with NaN - the live
    writer's short tail is a gap, never a zero (the /xas payload's
    monitors follow the same convention). ValueError when the file
    carries no such monitor; the message lists what it does."""
    from .nxsstack import CHUNK, NxsStack, NxsStackError, iter_chunks

    try:
        with NxsStack(info.path) as stack:
            avail = list(stack.monitors)
            if name not in avail:
                raise ValueError(
                    f"the file has no monitor {name!r} "
                    f"(available: {', '.join(avail) or 'none'})")
            n = stack.n_points
            vals: list[float] = []
            for i0, i1 in iter_chunks(n, CHUNK):
                chunk = stack.read_mon(name, i0, i1)
                if chunk is not None and len(chunk):
                    vals.extend(float(v) for v in chunk)
            out = np.full(n, np.nan)
            k = min(n, len(vals))
            out[:k] = vals[:k]
            en = stack.en
            if en is None or len(en) < n:
                en = np.arange(n, dtype=float)
            return np.asarray(en[:n], float), out
    except NxsStackError as exc:
        raise UnsupportedScan(f"unreadable .nxs stack: {exc}") from exc


def _get_xas_nxs(info: ScanInfo,
                 xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                 bg: int = 0) -> dict:
    """XAS for a gen1/2 ``.nxs`` stack (GEN12_PLAN.md phase G1).

    The energies are the measured ``data/en`` axis (irregular,
    index-addressed - plotted against the measured values, never assumed
    to be a grid); each detector's intensity is the XRF-ROI sum of that
    energy's 256-channel spectrum. Read in bounded chunks through
    :mod:`sgmviewer.nxsstack` (an eemscan is ~280 MB; never whole).

    No MCC and no spatial summary: a cscan is a single-spot scan, so the
    gen3 path's raster/mask machinery has nothing to operate on. Channel
    -> eV conversion uses the file's own nominal emission axis when it
    carries one (gen2: a fixed 10 eV/ch grid), else the generic fallback
    profile - either way *nominal*: gen1/2 detectors were never
    characterized here (G0 skips save_detector_status until a
    provenance story exists).

    Truncated files serve their real prefix: the common length is the
    shortest present detector series; short ones pad with zeros (the same
    convention the gen3 pass uses for mid-stack arrivals)."""
    from .nxsstack import CHUNK, NxsStack, NxsStackError, iter_chunks

    try:
        stt = os.stat(info.path)
        stamp = (stt.st_size, round(stt.st_mtime, 3))
    except OSError:
        stamp = None

    try:
        stack = NxsStack(info.path)   # cached inspect metadata; no file read
    except NxsStackError as exc:
        raise UnsupportedScan(f"unreadable .nxs stack: {exc}") from exc
    with stack:
        n = stack.n_points
        if n < 2:
            raise UnsupportedScan("XAS requires a stack (>=2 energies)")
        # the file's own nominal emission axis wins over the generic
        # fallback when it carries one (see _nxs_calibration)
        cal = _nxs_calibration(info, stack)
        per_det_ch = {d: ev_roi_channels(cal[d]["profile"], *xrf_roi)
                      for d in info.detectors}
        # the channel ROIs fully determine the served numbers, so they are
        # part of the cache key: an applied calibration or a profile-config
        # change must never return a stale curve
        sig = tuple(sorted((d, ch[0], ch[1]) for d, ch in per_det_ch.items()))
        key = ("nxs", info.path, stamp, tuple(xrf_roi), int(bg), sig)
        with _lock:
            hit = _xas_cache.get(key)
        if hit is not None:
            return hit

        en = stack.en
        intensities: dict[str, list[float]] = {d: [] for d in info.detectors}
        mon_names = stack.monitors
        mon_series: dict[str, list[float]] = {m: [] for m in mon_names}
        chunks = list(iter_chunks(n, CHUNK))
        _progress_start(info, len(chunks))
        try:
            for i0, i1 in chunks:
                nbytes = 0
                for d in info.detectors:
                    arr = stack.read_det(d, i0, i1)
                    if arr is None or not len(arr):
                        continue
                    nbytes += arr.nbytes
                    z = roi_sum(arr, *per_det_ch[d], bg=bg)
                    intensities[d].extend(float(v) for v in z)
                for m in mon_names:
                    vals = stack.read_mon(m, i0, i1)
                    if vals is None or not len(vals):
                        continue
                    mon_series[m].extend(float(v) for v in vals)
                _progress_tick(info, nbytes)
        finally:
            _progress_end(info)

        present = [len(s) for s in intensities.values()]
        n_out = min([n] + [p for p in present if p]) if any(present) else 0
        if n_out < 2:
            raise UnsupportedScan("no detector data in this .nxs stack")
        for s in intensities.values():
            if len(s) < n_out:
                s.extend([0.0] * (n_out - len(s)))
        energies = ([float(e) for e in en[:n_out]]
                    if en is not None and len(en) >= n_out
                    else [float(i) for i in range(n_out)])
        truncated = n_out < n

        result = {
            "energies": energies,
            "intensities": {d: s for d, s in intensities.items()},
            "mcc_cols": [],
            "has_mcc": False,
            # in-file monitors as written (gen1 cont-scan counters may be
            # counts/s while sdd stays raw counts - units nominal,
            # GEN12_PLAN.md §0.2.2). Aligned to the served energies: a
            # truncated counter (the live writer's short tail) pads with
            # nulls, NaN -> null - a gap, never a zero, and never a series
            # shorter than the plot it rides on.
            "monitors": {m: _nan_none(s)[:n_out]
                         + [None] * max(0, n_out - len(s))
                         for m, s in mon_series.items()},
            "calibration": {d: {"era": c["era"], "epoch": c["epoch"],
                                "gain": c["gain"], "offset": c["offset"],
                                "channels": per_det_ch[d],
                                "position": c["position"]}
                            for d, c in cal.items()},
            "xrf_roi": list(xrf_roi),
            "n_points": 0,          # no spatial points: single-spot scans
            "summary": {},
            "_grids": {},
            "source": "nxs",
            "truncated": truncated,
        }
        if truncated:
            result["notes"] = [f"truncated file: serving the first {n_out} "
                               f"of {n} points"]
        with _lock:
            if len(_xas_cache) > _MAX_XAS:
                _xas_cache.clear()
            _xas_cache[key] = result
        return result


def _get_xrf_sum_nxs(info: ScanInfo, det: str,
                     energy_roi: tuple[float, float] | None = None) -> dict:
    """XRF spectrum of a gen1/2 ``.nxs`` stack (GEN12_PLAN.md G1): the
    detector's channel spectrum summed over the excitation energies in
    ``energy_roi`` (all of them when ``None``).

    Same payload skeleton as the gen3 stack window sum, so the XRF panel
    draws it unchanged. The window restricts rows by the *measured* en
    axis - a value mask, never an index range, because the encoder's
    jitter makes the axis non-monotonic (GEN12_PLAN.md §0.2). Rows are
    read in bounded chunks and accumulated channel-wise (an eemscan is
    ~280 MB; never whole), and the sum is cached by
    (file, detector, window, energy scale)."""
    from .nxsstack import CHUNK, NxsStack, NxsStackError, iter_chunks

    try:
        stt = os.stat(info.path)
        stamp = (stt.st_size, round(stt.st_mtime, 3))
    except OSError:
        stamp = None

    try:
        stack = NxsStack(info.path)
    except NxsStackError as exc:
        raise UnsupportedScan(f"unreadable .nxs stack: {exc}") from exc
    with stack:
        n = stack.n_points
        if n < 1:
            raise UnsupportedScan("no data points in this .nxs file")
        if det not in stack.detectors:
            raise UnsupportedScan(f"detector {det} not in {info.detectors}")
        cal = _nxs_calibration(info, stack)

        # rows to sum: the energy window against the measured axis
        row_ok = None
        win_key = None
        if energy_roi is not None:
            en = stack.en
            if en is None or not len(en):
                raise UnsupportedScan(
                    "the Σ energy window needs a measured en axis; "
                    "this file has none")
            lo_ev, hi_ev = float(energy_roi[0]), float(energy_roi[1])
            # anchored to n_points: a truncated en axis excludes the rows
            # it no longer describes rather than mis-indexing them
            row_ok = np.zeros(n, dtype=bool)
            m = min(n, len(en))
            row_ok[:m] = ((en[:m] >= lo_ev - 1e-9)
                          & (en[:m] <= hi_ev + 1e-9))
            win_key = (round(lo_ev, 3), round(hi_ev, 3))

        # the sum is fully determined by (file, detector, window, scale):
        # the same no-stale-cache reasoning as the XAS curve
        c = cal[det]
        key = ("nxsxrf", info.path, stamp, det, win_key,
               (c["gain"], c["offset"]))
        with _lock:
            hit = _xas_cache.get(key)
        if hit is not None:
            return hit

        acc = None
        n_used = 0
        for i0, i1 in iter_chunks(n, CHUNK):
            arr = stack.read_det(det, i0, i1)
            if arr is None or not len(arr):
                continue
            sub = arr[row_ok[i0:i1]] if row_ok is not None else arr
            if not len(sub):
                continue
            acc = (sub.sum(axis=0, dtype=np.float64) if acc is None
                   else acc + sub.sum(axis=0, dtype=np.float64))
            n_used += len(sub)
        if acc is None or n_used == 0:
            raise UnsupportedScan(
                f"detector {det} has no data in the selected energy window")

        energy = np.asarray(c["profile"].energy_of(np.arange(len(acc))))
        result = {"energy": energy.tolist(), "data": acc.tolist(),
                  "detector": det, "era": c["era"],
                  "ev": None, "excitation": None, "n": n_used}
        with _lock:
            if len(_xas_cache) > _MAX_XAS:
                _xas_cache.clear()
            _xas_cache[key] = result
        return result


# --------------------------------------------------------------------------- #
# the XRF heatmap: a stack's excitation x emission matrix unbundled. The
# spectrum sum (:func:`get_xrf_sum` and its nxs/sample siblings) collapses
# this matrix over the excitation axis; the heatmap shows both axes.
#
# The excitation axis is the *measured* energies, sorted - one column per
# distinct energy, drawn by plotly as non-uniform cells that span to their
# neighbours' midpoints. A uniform grid is wrong for a stack with uneven
# spacing (gen3 stacks step finely across an edge and coarsely outside it):
# the coarse regions would leave empty bins, i.e. blank bands in the plot.
# Only past HEAT_MAX_BINS columns do neighbouring energies merge (mean
# spectrum, equal-count groups), so no column is ever empty. An energy that
# was planned but yielded no spectrum stays a NaN column - never a fill,
# never an interpolation. Every source produces the same payload skeleton:
# ``excitation`` (the column centres, strictly increasing), ``intensity``
# [n_cols, n_ch], ``energy`` (the calibrated emission axis),
# ``detector``/``era``/``n_rows``/``window``.
# --------------------------------------------------------------------------- #

#: columns of the heatmap's excitation axis. A 1024-column matrix is
#: ~1 MB as the served float32 body and already past the plot's pixel
#: width, so finer columns would only cost bytes.
HEAT_MAX_BINS = 1024

#: energies closer than this (eV) are the same column (encoder jitter on a
#: repeated setpoint must not make zero-width cells)
HEAT_ENERGY_TOL = 1e-6


def _heat_axis(evs, max_bins: int = HEAT_MAX_BINS):
    """The excitation columns a set of measured energies fall into.

    Returns ``(centres, idx)``: *centres* the strictly increasing column
    positions (the mean of the energies in each column), *idx* the column
    of every input energy (input order). Distinct energies each own a
    column up to *max_bins*; past that, runs of neighbouring distinct
    energies share one (equal count per column)."""
    evs = np.asarray(evs, dtype=np.float64)
    n = len(evs)
    order = np.argsort(evs, kind="stable")
    s = evs[order]
    level = np.concatenate(([0], np.cumsum(np.diff(s) > HEAT_ENERGY_TOL)))
    n_u = int(level[-1]) + 1
    if n_u > max_bins:
        level = (level * int(max_bins)) // n_u
    nb = int(level[-1]) + 1
    sums = np.bincount(level, weights=s, minlength=nb)
    counts = np.bincount(level, minlength=nb)
    centres = sums / np.maximum(counts, 1)
    idx = np.empty(n, dtype=np.int64)
    idx[order] = level
    return centres, idx


def _bin_spectra(evs, spectra, max_bins: int = HEAT_MAX_BINS):
    """Mean per-energy spectra per excitation column
    (:func:`_heat_axis`). Returns ``(centres, z)`` with *z*
    ``[n_cols, n_ch]``; every column holds at least one input row."""
    centres, idx = _heat_axis(evs, max_bins)
    spec = np.asarray(spectra, dtype=np.float64)
    nb = len(centres)
    sums = np.zeros((nb, spec.shape[1]))
    np.add.at(sums, idx, spec)
    counts = np.bincount(idx, minlength=nb)
    return centres, sums / np.maximum(counts, 1)[:, None]


def get_xrf_heatmap_nxs(info: ScanInfo, det: str,
                        energy_roi: tuple[float, float] | None = None,
                        max_bins: int = HEAT_MAX_BINS) -> dict:
    """XRF heatmap of a gen1/2 ``.nxs`` stack: excitation energy (the
    measured ``en`` axis) x XRF energy (the calibrated channels) x mean
    intensity - cscan and eemscan alike.

    Rows are read in bounded chunks and accumulated into the display grid
    bin-by-bin (mean per measured row), never whole: an eemscan-sized file
    streams through with flat memory, exactly as the spectrum sum does. The
    window restricts rows by the *measured* en axis - a value mask, never
    an index range, because the encoder's jitter makes the axis
    non-monotonic - and the grid stays uniform over the selected rows'
    extent, so jittered energies land where they were measured. Cached by
    (file, detector, window, energy scale)."""
    from .nxsstack import CHUNK, NxsStack, NxsStackError, iter_chunks

    if info.kind != "stack":
        raise UnsupportedScan(
            "the XRF heatmap needs a stack - an excitation-energy axis; "
            "a cmesh fly-raster's excitation is fixed (one energy), so "
            "there is no axis to plot")
    try:
        stt = os.stat(info.path)
        stamp = (stt.st_size, round(stt.st_mtime, 3))
    except OSError:
        stamp = None

    try:
        stack = NxsStack(info.path)
    except NxsStackError as exc:
        raise UnsupportedScan(f"unreadable .nxs stack: {exc}") from exc
    with stack:
        n = stack.n_points
        if n < 1:
            raise UnsupportedScan("no data points in this .nxs file")
        if det not in stack.detectors:
            raise UnsupportedScan(f"detector {det} not in {info.detectors}")
        cal = _nxs_calibration(info, stack)
        c = cal[det]
        n_ch = int((stack.detectors.get(det) or {}).get("n_ch") or 0)
        if n_ch < 1:
            raise UnsupportedScan(
                f"detector {det} carries no channel count")
        en = stack.en
        if en is None or not len(en):
            raise UnsupportedScan(
                "the XRF heatmap needs the measured en axis; this file "
                "has none")

        # the selected rows: the window against the measured axis (the
        # sum's value-mask convention, anchored to n_points)
        m = min(n, len(en))
        row_ok = np.zeros(n, dtype=bool)
        row_ok[:m] = True
        win_key = None
        if energy_roi is not None:
            lo_ev, hi_ev = float(energy_roi[0]), float(energy_roi[1])
            en_sel = en[:m]
            row_ok[:m] = ((en_sel >= lo_ev - 1e-9)
                          & (en_sel <= hi_ev + 1e-9))
            win_key = (round(lo_ev, 3), round(hi_ev, 3))
        sel_idx = np.flatnonzero(row_ok)
        if not len(sel_idx):
            raise UnsupportedScan(
                f"detector {det} has no data in the selected energy window")

        key = ("nxshmap", info.path, stamp, det, win_key,
               (c["gain"], c["offset"]))
        with _lock:
            hit = _xas_cache.get(key)
        if hit is not None:
            return hit

        # one column per measured energy (rows binned by their own value)
        centres, col_of = _heat_axis(en[sel_idx], max_bins)
        nb = len(centres)
        col_row = np.full(n, -1, dtype=np.int64)
        col_row[sel_idx] = col_of
        sums = np.zeros((nb, n_ch))
        counts = np.zeros(nb)
        for i0, i1 in iter_chunks(n, CHUNK):
            sub = row_ok[i0:i1]
            if not sub.any():
                continue
            arr = stack.read_det(det, i0, i1)
            if arr is None or not len(arr):
                continue
            arr = np.asarray(arr, dtype=np.float64)
            if arr.shape[1] != n_ch:
                raise UnsupportedScan(
                    f"detector {det} changed channel count mid-file "
                    f"({arr.shape[1]} != {n_ch})")
            rows = np.flatnonzero(sub)
            bidx = col_row[i0 + rows]
            np.add.at(sums, bidx, arr[rows])
            counts += np.bincount(bidx, minlength=nb)
        if not counts.any():
            raise UnsupportedScan(
                f"detector {det} has no data in the selected energy window")
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(counts[:, None] > 0,
                         sums / np.maximum(counts, 1)[:, None], np.nan)

        energy = np.asarray(c["profile"].energy_of(np.arange(n_ch)))
        result = {"excitation": centres, "intensity": z,
                  "energy": energy, "detector": det, "era": c["era"],
                  "n_rows": int(len(sel_idx)), "window": win_key}
        with _lock:
            if len(_xas_cache) > _MAX_XAS:
                _xas_cache.clear()
            _xas_cache[key] = result
        return result


def get_xrf_heatmap_stack(info: ScanInfo, det: str,
                          energy_roi: tuple[float, float] | None = None,
                          map_roi=None, map_poly=None, cluster_mask=None,
                          max_bins: int = HEAT_MAX_BINS) -> dict:
    """XRF heatmap of a gen3 stack: excitation energy x XRF energy x mean
    intensity. One spectrum per completed excitation energy (the per-energy
    spectra table when unmasked - the same source the spectrum sum reads -
    the masked raster rows otherwise), binned onto a uniform excitation
    grid: the mean spectrum of the energies in each bin, NaN where no
    energy landed (a failed or skipped energy is a hole, never a fill).

    ``map_roi`` / ``map_poly`` / ``cluster_mask`` restrict the rows of
    every energy's raster exactly as the spectrum sum does, so the heatmap
    and the summed spectrum describe the same selection. Cached by
    (stack, detector, window, region, energy scale)."""
    if info.kind != "stack":
        raise UnsupportedScan(
            "the XRF heatmap needs a stack - an excitation-energy axis; "
            "a single-energy scan has no axis to plot")
    ev_dirs = _ev_dirs(info.path)
    wanted = [ev for ev in info.completed_energies
              if energy_roi is None
              or energy_roi[0] - 1e-6 <= ev <= energy_roi[1] + 1e-6]
    if not wanted:
        raise UnsupportedScan(
            "no completed excitation energies in the selected window")
    mask = None
    if map_roi or map_poly:
        x, y = get_xy(info)
        mask = _mask_for(x, y, map_roi, map_poly)
    if cluster_mask is not None:
        mask = cluster_mask if mask is None else (mask & cluster_mask)
    cal = calibration_for(info)
    if det not in cal:
        raise UnsupportedScan(f"detector {det} not in {info.detectors}")
    c = cal[det]
    win_key = None if energy_roi is None else (
        round(float(energy_roi[0]), 3), round(float(energy_roi[1]), 3))
    key = ("gen3hmap", info.path, len(info.completed_energies), det,
           win_key,
           "" if mask is None else _grid_key(
               json.dumps(map_roi), json.dumps(map_poly),
               hashlib.sha1(cluster_mask.tobytes()).hexdigest()
               if cluster_mask is not None else ""),
           (c["gain"], c["offset"]))
    with _lock:
        hit = _xas_cache.get(key)
    if hit is not None:
        return hit

    # one column per completed energy (merged only past max_bins); an
    # energy the data cannot serve stays a NaN column
    centres, col_of = _heat_axis(wanted, max_bins)
    nb = len(centres)
    ev_bin = {ev: int(c) for ev, c in zip(wanted, col_of)}
    sums, counts, n_ch = None, np.zeros(nb), 0
    n_used = 0
    if mask is None:
        # unmasked: the per-energy spectra table (bulk-filled and
        # persisted like the spectrum sum's source); an energy the table
        # cannot serve is an honest hole
        got = _spectra_for(info, det, wanted, ev_dirs)
        for ev in wanted:
            rec = got.get(ev)
            if rec is None:
                continue
            spec = np.asarray(rec[0], dtype=np.float64)
            if sums is None:
                n_ch = spec.shape[0]
                sums = np.zeros((nb, n_ch))
            sums[ev_bin[ev]] += spec
            counts[ev_bin[ev]] += 1
            n_used += 1
    else:
        pix = XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS
        for ev in wanted:
            d = ev_dirs.get(ev)
            if not d:
                continue
            f = _detector_files(os.path.join(info.path, d)).get(det)
            if not f:
                continue
            arr = read_bin(f, pix)
            if arr is None:
                continue
            # a truncated/partial raster can be shorter than the point
            # cloud: sum the rows that exist (the masked sum's convention)
            a = arr[mask[:arr.shape[0]]]
            if not len(a):
                continue
            spec = a.sum(axis=0, dtype=np.float64)
            if sums is None:
                n_ch = spec.shape[0]
                sums = np.zeros((nb, n_ch))
            sums[ev_bin[ev]] += spec
            counts[ev_bin[ev]] += 1
            n_used += 1
    if sums is None or not counts.any():
        raise UnsupportedScan(
            f"detector {det} has no data in the selected energy window")
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(counts[:, None] > 0,
                     sums / np.maximum(counts, 1)[:, None], np.nan)

    energy = np.asarray(c["profile"].energy_of(np.arange(n_ch)))
    result = {"excitation": centres, "intensity": z,
              "energy": energy, "detector": det, "era": c["era"],
              "n_rows": n_used, "window": win_key}
    with _lock:
        if len(_xas_cache) > _MAX_XAS:
            _xas_cache.clear()
        _xas_cache[key] = result
    return result


def get_xrf_heatmap_sample(info: ScanInfo, stack, det: str,
                           energy_roi: tuple[float, float] | None = None,
                           max_bins: int = HEAT_MAX_BINS) -> dict:
    """XRF heatmap of a synthesized group (G5c virtual scan, including the
    LIMS EEMs): the cube's per-point-mean bin spectra *are* the heatmap
    rows - the bin grid is uniform by construction, so the rows pass
    through (downsampled by mean only past :data:`HEAT_MAX_BINS` bins).

    ``energy_roi`` restricts the excitation bins (the Σ window); a bin no
    member measured stays a NaN hole. Cached by (npz, detector, window,
    channel scale)."""
    from .samplestack import SampleStackError

    if det not in stack.det_names:
        raise UnsupportedScan(f"detector {det} not in {stack.det_names}")
    cal = _sample_calibration(info, stack)
    c = cal[det]
    win_key = None if energy_roi is None else (
        round(float(energy_roi[0]), 3), round(float(energy_roi[1]), 3))
    key = ("samplehmap", stack.path, stack.stamp, det, win_key,
           (c["gain"], c["offset"]))
    with _lock:
        hit = _xas_cache.get(key)
    if hit is not None:
        return hit

    try:
        if energy_roi is not None:
            sel = stack.window_rows(*energy_roi)
            idxs = np.flatnonzero(sel)
            if not len(idxs):
                raise UnsupportedScan(
                    f"detector {det} has no data in the selected energy "
                    f"window")
            z = stack.read_det(det)[idxs]
            evs = stack.centers[idxs]
        else:
            z = stack.read_det(det)
            evs = stack.centers
    except SampleStackError as exc:
        raise UnsupportedScan(str(exc)) from exc
    if not np.isfinite(z).any():
        raise UnsupportedScan(
            f"detector {det} has no measured points in the selected "
            f"energy window")
    # the cube's bin grid is uniform by construction, so an uneven-step
    # group leaves bins no member measured: drop those (count 0) - the
    # axis is the measured bins, no blank bands. A measured bin whose
    # values are NaN stays a NaN column.
    keep = (stack.cnts.sum(axis=0) > 0)
    keep = keep[idxs] if energy_roi is not None else keep
    if not keep.all():
        evs, z = evs[keep], z[keep]
        if not len(evs):
            raise UnsupportedScan(
                f"detector {det} has no measured points in the selected "
                f"energy window")
    if len(evs) > max_bins:
        evs, z = _bin_spectra(evs, z, max_bins)

    energy = np.asarray(c["profile"].energy_of(np.arange(z.shape[1])))
    result = {"excitation": evs, "intensity": z,
              "energy": energy, "detector": det, "era": c["era"],
              "n_rows": int(stack.cnts[:, :].sum()) if energy_roi is None
              else int(stack.cnts[:, idxs].sum()),
              "window": win_key}
    with _lock:
        if len(_xas_cache) > _MAX_XAS:
            _xas_cache.clear()
        _xas_cache[key] = result
    return result


def _nxs_grid(xp: np.ndarray, yp: np.ndarray, z: np.ndarray, bins: int,
              steps: tuple) -> tuple:
    """The cmesh raster of a per-point value array: the histogram-2d
    mean-per-bin grid (:func:`make_grid`, NaN holes, row 0 = ymax) at the
    given acquisition-order spacing, plus the safety net that keeps the
    served grid readable.

    Safety net, whatever the spacing estimate said: the served grid must
    hold about one point per cell and have no fully-empty row or column
    interleaved with occupied ones (dots and stripes). Occupancy alone is
    not the signal - a genuinely sparse sample (a small disc in a large
    scan area) stays sparse at any resolution. A striped axis is coarsened
    alone (row holes localize to the y-binning, column holes to the
    x-binning), keeping the resolution of the healthy axis - one map's
    passes are irregularly spaced, so its native grid striped in y only,
    and coarsening y alone keeps all 78 x columns at native spacing.
    A density violation coarsens both. The step never goes below the
    one-cell-per-point density cell, so a too-fine estimate sitting under
    the client's base cell size still escapes (blind doubling would not:
    doubling changes nothing while the estimate is below base). Monotonic
    steps bound the retries.

    Shared by the single-detector map, its composite views and the RGB
    channels, so every colour window on a cmesh file griddles identically.
    Returns ``(grid, extent)``."""
    sx, sy = steps
    n = len(z)
    grid, extent = make_grid(xp, yp, z, bins=bins, steps=(sx, sy))
    cell = 0.0
    for _ in range(5):
        row_h, col_h = _grid_holes(grid)
        if (grid.size <= 1.75 * max(n, 1)
                and row_h <= 0.3 and col_h <= 0.3):
            break
        cell = max(cell * 2.0,
                   float(np.sqrt((extent[1] - extent[0])
                                 * (extent[3] - extent[2])
                                 / (1.75 * max(n, 1)))))
        if row_h > 0.3 and row_h >= col_h:
            sy = cell if sy is None else max(sy * 2.0, cell)
        elif col_h > 0.3:
            sx = cell if sx is None else max(sx * 2.0, cell)
        else:
            sx = cell if sx is None else max(sx, cell)
            sy = cell if sy is None else max(sy, cell)
        grid, extent = make_grid(xp, yp, z, bins=bins,
                                 steps=(sx, sy))
    return grid, extent


def get_nxs_map(info: ScanInfo, det: str,
                 xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                 bins: int = 256) -> dict:
    """Binned ROI map of a gen1/2 cmesh ``.nxs`` raster (GEN12_PLAN.md G2).

    The fly-raster points (``data/xp`` / ``data/yp``, irregular - xp drifts
    continuously) carry one 256-channel spectrum each; the map value of a
    point is the XRF-ROI sum of its spectrum, and the served raster is the
    same histogram-2d mean-per-bin grid the gen3 flat scans use
    (:func:`make_grid`: NaN holes, row 0 = ymax), so the whole map UI -
    axes, colourbar, scale track, region dimming, PNG - works unchanged.
    Detector rows are read in bounded chunks (an eemscan-sized file never
    loads whole) and the grid is cached by (file, detector, ROI, bins,
    energy scale)."""
    from .nxsstack import CHUNK, NxsStack, NxsStackError, iter_chunks

    try:
        stt = os.stat(info.path)
        stamp = (stt.st_size, round(stt.st_mtime, 3))
    except OSError:
        stamp = None

    try:
        stack = NxsStack(info.path)
    except NxsStackError as exc:
        raise UnsupportedScan(f"unreadable .nxs: {exc}") from exc
    with stack:
        xy = stack.xy
        if xy is None:
            raise UnsupportedScan(
                "maps need positioner axes (data/xp/yp, or the gen1 "
                "hexapod hex_xp/hex_yp); this file has none")
        xp, yp = xy
        n = len(xp)
        if n < 1:
            raise UnsupportedScan("no data points in this .nxs file")
        if det not in stack.detectors:
            raise UnsupportedScan(f"detector {det} not in {info.detectors}")
        cal = _nxs_calibration(info, stack)
        c = cal[det]
        lo, hi = ev_roi_channels(c["profile"], float(xrf_roi[0]),
                                 float(xrf_roi[1]))
        roi_key = (round(float(xrf_roi[0]), 3), round(float(xrf_roi[1]), 3))
        key = ("nxsmap", info.path, stamp, det, roi_key, int(bins),
               (c["gain"], c["offset"]))
        with _lock:
            hit = _xas_cache.get(key)
        if hit is not None:
            return hit

        z = np.full(n, np.nan)          # rows we never read stay holes
        for i0, i1 in iter_chunks(n, CHUNK):
            arr = stack.read_det(det, i0, i1)
            if arr is None or not len(arr):
                continue
            z[i0:i0 + len(arr)] = roi_sum(arr, lo, hi)
        # spacing from the acquisition order and the axis roles, not
        # unique-value diffs: a drifting axis read as infinite density would
        # oversample the raster into a scatter of dots (GEN12_PLAN G2)
        grid, extent = _nxs_grid(xp, yp, z, bins, _native_steps(xp, yp))
        result = {"grid": grid, "extent": extent, "energy": None,
                  "era": c["era"], "xrf_roi": (float(xrf_roi[0]),
                                               float(xrf_roi[1])),
                  "channels": (lo, hi), "n_points": n}
        with _lock:
            if len(_xas_cache) > _MAX_XAS:
                _xas_cache.clear()
            _xas_cache[key] = result
        return result


def get_nxs_point(info: ScanInfo, det: str, x: float, y: float,
                  xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI) -> dict:
    """The spectrum of the point nearest (x, y) of a gen1/2 cmesh ``.nxs``
    (GEN12_PLAN.md G2's per-point inspector).

    Nearest-neighbour by stage position - the fly-raster is irregular, so
    there is no grid cell to look up; the returned distance says how far
    the click travelled, and the caller shows it honestly. The spectrum is
    the raw 256-channel row on the file's nominal emission scale, plus the
    XRF-ROI sum the map colour encodes."""
    from .nxsstack import NxsStack, NxsStackError

    try:
        stack = NxsStack(info.path)
    except NxsStackError as exc:
        raise UnsupportedScan(f"unreadable .nxs: {exc}") from exc
    with stack:
        xy = stack.xy
        if xy is None:
            raise UnsupportedScan(
                "point spectra need positioner axes (data/xp/yp, or the "
                "gen1 hexapod hex_xp/hex_yp); this file has none")
        xp, yp = xy
        if not len(xp):
            raise UnsupportedScan("no data points in this .nxs file")
        if det not in stack.detectors:
            raise UnsupportedScan(f"detector {det} not in {info.detectors}")
        d2 = (xp - float(x)) ** 2 + (yp - float(y)) ** 2
        i = int(np.argmin(d2))
        row = stack.read_det(det, i, i + 1)
        if row is None or not len(row):
            raise UnsupportedScan(f"detector {det} has no spectrum at "
                                  f"point {i}")
        cal = _nxs_calibration(info, stack)
        c = cal[det]
        lo, hi = ev_roi_channels(c["profile"], float(xrf_roi[0]),
                                 float(xrf_roi[1]))
        spec = np.asarray(row[0], dtype=np.float64)
        return {"index": i,
                "x": float(xp[i]), "y": float(yp[i]),
                "distance_mm": float(np.sqrt(d2[i])),
                "detector": det,
                "energy": np.asarray(
                    c["profile"].energy_of(np.arange(len(spec)))).tolist(),
                "spectrum": spec.tolist(),
                "xrf_roi": (float(xrf_roi[0]), float(xrf_roi[1])),
                "channels": (lo, hi),
                "roi_sum": float(spec[lo:hi].sum())}


def get_nxs_composite_map(info: ScanInfo, comp: str,
                          xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                          bins: int = 256) -> dict:
    """Composite view across the SDD detectors of a gen1/2 cmesh raster.

    Every SDD's binned ROI map (:func:`get_nxs_map` - the same per-point
    means, the same grid, so the rasters are directly comparable) is
    combined with one of :data:`COMPOSITE_VIEWS`, exactly as the gen3
    composite combines its detector rasters. The gen1/2 detectors were
    never characterized here and the archive carries no era tables, so
    the fluorescence/scatter unmix views do not apply - only the four
    combination views. No acquisition stream rides the fly raster, so
    there is nothing to stream-shift either."""
    if comp not in COMPOSITE_VIEWS:
        raise UnsupportedScan(
            f"composite view must be one of {COMPOSITE_VIEWS} - the "
            f"fluorescence/scatter unmix views need gen3's era tables")
    dets = [d for d in info.detectors if d.startswith("sdd")]
    if not dets:
        raise UnsupportedScan("no sdd detectors to combine")
    grids, extent, era, n_pts = [], [0.0, 1.0, 0.0, 1.0], "", 0
    for d in dets:
        out = get_nxs_map(info, d, xrf_roi=xrf_roi, bins=bins)
        if grids and out["grid"].shape != grids[0].shape:
            raise UnsupportedScan(
                "the detectors disagree on the raster grid - re-check the "
                "file's point rows")
        grids.append(out["grid"])
        extent = out["extent"]
        era = era or out.get("era") or ""
        n_pts = out.get("n_points", n_pts)
    return {"grid": combine_view_grids(grids, comp), "extent": extent,
            "energy": None, "era": era,
            "xrf_roi": (float(xrf_roi[0]), float(xrf_roi[1])),
            "channels": None,
            "composite": {"comp": comp, "view": comp, "detectors": dets,
                          "n_detectors": len(dets), "mode": "roi"},
            "n_points": n_pts, "shift": {}}


def get_nxs_rgb_map(info: ScanInfo, det: str, channels: list,
                    bins: int = 256, view: str | None = None) -> dict:
    """3-channel RGB map of a gen1/2 cmesh ``.nxs`` raster.

    Each colour channel is one eV window on the file's (nominal) emission
    scale - the explicit ``roi`` of the channel, else the named line's
    energy +/- 50 eV - summed raw over the point's spectrum (no background
    subtraction, the same convention as :func:`get_nxs_map` so a single
    channel's plane equals the detector's ROI map). ``det="composite"``
    computes every channel on all SDDs and combines them per channel with
    ``view`` (one of :data:`COMPOSITE_VIEWS`), exactly as the gen3 RGB
    composite combines them. ROI mode only: the gen1/2 detectors have no
    characterized profile to fit against."""
    if channels is None or len(channels) != 3:
        raise UnsupportedScan("RGB map requires exactly 3 channels")
    composite = det == "composite"
    if composite:
        dets = [d for d in info.detectors if d.startswith("sdd")]
        if not dets:
            raise UnsupportedScan("no sdd detectors to combine")
        if view is not None and view not in COMPOSITE_VIEWS:
            raise UnsupportedScan(
                f"composite view must be one of {COMPOSITE_VIEWS}")
    else:
        dets = [det]
        if det not in info.detectors:
            raise UnsupportedScan(f"detector {det} not in {info.detectors}")
    # the three eV windows: explicit first, else the line's ±50 eV
    rois = []
    for ch in channels:
        roi_ev = ch.get("roi")
        if roi_ev is None:
            line_ev = _XRF_LINES.get(ch.get("line"))
            if line_ev is None:
                raise UnsupportedScan(
                    f"unknown emission line {ch.get('line')!r} "
                    f"(and no explicit ROI window)")
            roi_ev = (float(line_ev) - 50.0, float(line_ev) + 50.0)
        lo, hi = float(roi_ev[0]), float(roi_ev[1])
        if not hi > lo:
            raise UnsupportedScan("RGB channel windows need hi > lo")
        rois.append((lo, hi))

    from .nxsstack import CHUNK, NxsStack, NxsStackError, iter_chunks

    try:
        stt = os.stat(info.path)
        stamp = (stt.st_size, round(stt.st_mtime, 3))
    except OSError:
        stamp = None
    try:
        stack = NxsStack(info.path)
    except NxsStackError as exc:
        raise UnsupportedScan(f"unreadable .nxs: {exc}") from exc
    with stack:
        xy = stack.xy
        if xy is None:
            raise UnsupportedScan(
                "maps need positioner axes (data/xp/yp, or the gen1 "
                "hexapod hex_xp/hex_yp); this file has none")
        xp, yp = xy
        n = len(xp)
        if n < 1:
            raise UnsupportedScan("no data points in this .nxs file")
        cal = _nxs_calibration(info, stack)
        # the window -> channel spans per detector on its own scale
        spans = {}
        for d in dets:
            if d not in stack.detectors:
                raise UnsupportedScan(
                    f"detector {d} not in {info.detectors}")
            c = cal[d]
            spans[d] = [ev_roi_channels(c["profile"], *r) for r in rois]
        key = ("nxsrgb", info.path, stamp, det, tuple(rois), int(bins),
               tuple((d, cal[d]["gain"], cal[d]["offset"]) for d in dets))
        with _lock:
            hit = _xas_cache.get(key)
        if hit is not None:
            return hit

        # one pass per detector: three raw window sums per row chunk
        plane = {(d, ci): np.full(n, np.nan)
                 for d in dets for ci in range(3)}
        for i0, i1 in iter_chunks(n, CHUNK):
            for d in dets:
                arr = stack.read_det(d, i0, i1)
                if arr is None or not len(arr):
                    continue
                for ci in range(3):
                    lo, hi = spans[d][ci]
                    plane[(d, ci)][i0:i0 + len(arr)] = roi_sum(arr, lo, hi)
        # grid every (detector, channel) plane identically, then combine
        # the detectors per channel
        steps = _native_steps(xp, yp)
        grids3, extent, era = [], [0.0, 1.0, 0.0, 1.0], ""
        for ci in range(3):
            per_det = []
            for d in dets:
                grid, ext = _nxs_grid(xp, yp, plane[(d, ci)], bins, steps)
                if per_det and grid.shape != per_det[0].shape:
                    raise UnsupportedScan(
                        "the detectors disagree on the raster grid - "
                        "re-check the file's point rows")
                per_det.append(grid)
                extent = ext
                era = era or cal[d]["era"]
            grids3.append(combine_view_grids(per_det, view)
                          if composite else per_det[0])
        result = {
            "grid": np.stack(grids3).astype(np.float32),
            "extent": extent, "energy": None, "era": era,
            "channels": [ch.get("line") for ch in channels],
            "channel_rois": [[lo, hi] for lo, hi in rois],
            "composite": ({"comp": view, "view": view, "detectors": dets,
                           "n_detectors": len(dets), "mode": "roi"}
                          if composite else None),
            "n_points": n, "mode": "roi", "shift": {},
        }
        with _lock:
            if len(_xas_cache) > _MAX_XAS:
                _xas_cache.clear()
            _xas_cache[key] = result
        return result


# --------------------------------------------------------------------------- #
# synthesized groups (G5 virtual scans): the same contracts as the gen1/2
# paths, served from the group's synthesis cache instead of files. The
# stack is a :class:`sgmviewer.samplestack.SampleStack` the web layer
# hands in - this module never touches the database or the cache layout.
# --------------------------------------------------------------------------- #

def _sample_calibration(info: ScanInfo, stack) -> dict:
    """Per-detector calibration for a synthesized group (G5c): the stored
    profile with the group's own emission axis (when its files carried
    one) overriding gain/offset on a *copy* - the same nominal-scale
    reasoning as :func:`_nxs_calibration` (gen1/2 detectors were never
    characterized here), and no emission axis at all keeps the generic
    fallback profile."""
    cal = calibration_for(info)
    em = stack.emission
    if em and em.get("step"):
        for d in cal:
            prof = copy.copy(cal[d]["profile"])
            prof.gain_ev_per_ch = float(em["step"])
            prof.offset_ev = float(em["lo"])
            cal[d] = dict(cal[d], profile=prof,
                          gain=float(em["step"]), offset=float(em["lo"]))
    return cal


def _sample_roi_channels(cal: dict, det: str,
                         xrf_roi: tuple[float, float],
                         nch: int) -> tuple[int, int]:
    """The XRF ROI's channels for one detector of a synthesized group,
    clipped to the group's actual channel count. An ROI that does not
    intersect them is an honest error - the legacy group map's "outside
    the emission axis" contract (GEN12_PLAN.md G4c) - never a silently
    empty sum."""
    lo, hi = ev_roi_channels(cal[det]["profile"], float(xrf_roi[0]),
                             float(xrf_roi[1]))
    lo = max(0, min(lo, nch))
    hi = max(lo, min(hi, nch))
    if hi <= lo:
        raise UnsupportedScan(
            f"the XRF ROI {float(xrf_roi[0]):.1f}-"
            f"{float(xrf_roi[1]):.1f} eV does not intersect the group's "
            f"emission channels (0-{nch - 1}); pick a window inside the "
            f"detector's emission axis")
    return (lo, hi)


def _nan_none(a) -> list:
    """A float array as a JSON-safe list: NaN (a bin no member measured)
    becomes ``null`` - a gap in the plot, never a zero."""
    a = np.asarray(a, dtype="f8")
    out = a.tolist()
    if np.isfinite(a).all():
        return out
    return [None if not np.isfinite(v) else v for v in out]


def get_sample_xas(info: ScanInfo, stack,
                   xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                   bg: int = 0) -> dict:
    """XAS for a synthesized group (G5c virtual scan).

    Same payload contract as :func:`_get_xas_nxs`, so the XAS panel draws
    it unchanged: the binned grid's centres are the energies, each
    detector's intensity is the XRF-ROI sum of the member-pooled
    per-point mean spectrum of each bin (counts per measured sample - the
    bin occupancy is divided out), and the monitor counters ride along as
    their own series (per-point means, units as written - nominal). A bin
    no member measured is ``null``. The channel -> eV scale is the group's
    emission axis when it carried one, else the generic profile.

    The whole product lives in the synthesis cache - no file reads - and
    is cached by (npz, ROI, bg, channel scale) like the nxs curves."""
    from .samplestack import SampleStackError

    cal = _sample_calibration(info, stack)
    nch = stack.cube.shape[3]
    per_det_ch = {d: _sample_roi_channels(cal, d, xrf_roi, nch)
                  for d in stack.det_names}
    key = ("samplexas", stack.path, stack.stamp, tuple(xrf_roi), int(bg),
           tuple(sorted((d, ch[0], ch[1])
                        for d, ch in per_det_ch.items())),
           tuple((d, cal[d]["gain"], cal[d]["offset"])
                 for d in stack.det_names))
    with _lock:
        hit = _xas_cache.get(key)
    if hit is not None:
        return hit

    try:
        intensities = {d: roi_sum(stack.read_det(d), *per_det_ch[d], bg=bg)
                       for d in stack.det_names}
        monitors = {m: stack.read_mon(m) for m in stack.mon_names}
    except SampleStackError as exc:
        raise UnsupportedScan(str(exc)) from exc

    result = {
        "energies": stack.centers.astype("f8").tolist(),
        "intensities": {d: _nan_none(s) for d, s in intensities.items()},
        "mcc_cols": [],
        "has_mcc": False,
        # the group's monitor counters as written (raw counts/charge -
        # units nominal, GEN12_PLAN.md §0.2.2), member-summed
        "monitors": {m: _nan_none(s) for m, s in monitors.items()},
        "calibration": {d: {"era": c["era"], "epoch": c["epoch"],
                            "gain": c["gain"], "offset": c["offset"],
                            "channels": per_det_ch[d],
                            "position": c["position"]}
                        for d, c in cal.items()},
        "xrf_roi": list(xrf_roi),
        "n_points": stack.n_points,
        "summary": {},
        "_grids": {},
        "source": "sample",
        "truncated": False,
    }
    if stack.meta.get("em_mismatch"):
        result["notes"] = [
            "the member files disagree on the emission axis; the first "
            "file's axis scales the channels"]
    with _lock:
        if len(_xas_cache) > _MAX_XAS:
            _xas_cache.clear()
        _xas_cache[key] = result
    return result


def _lattice_scatter(z, members, nx: int, ny: int):
    """Scatter per-member values onto the group's cluster lattice.

    A NaN member value propagates into its cell (a hole, never filled), a
    cell no member occupies stays NaN (never interpolated), and a site
    measured more than once (a radiation series) shows the mean of its
    members - the values are per-point means already, a sum would scale
    the cell with the number of repeats. Returns ``(grid, seen)`` with
    row 0 = the *smallest* y (the callers flip to the map convention)."""
    acc = np.zeros((ny, nx))
    nmem = np.zeros((ny, nx))
    for s, m in enumerate(members):
        if m.get("ix") is None or m.get("iy") is None:
            continue
        ix, iy = int(m["ix"]), int(m["iy"])
        if ix >= nx or iy >= ny:
            continue
        acc[iy, ix] += float(z[s])
        nmem[iy, ix] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(nmem > 0, acc / np.maximum(nmem, 1), np.nan)
    return grid, nmem > 0


def get_sample_map(info: ScanInfo, stack, det: str,
                   xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                   ev: float | None = None,
                   energy_roi: tuple[float, float] | None = None,
                   bg: int = 0) -> dict:
    """Binned ROI raster of a synthesized group (G5c virtual scan).

    The group's lattice *is* the grid: one cell per cluster-centre pair
    (``meta``'s ``x_centres``/``y_centres``), row 0 = ymax, solid cells
    at the true cluster step, extent = centres +/- half the step - the
    same convention as the legacy group map (GEN12_PLAN.md G4c), so the
    map UI - axes, colourbar, scale track, PNG - works unchanged. The
    cell value is the detector's XRF-ROI per-point mean at the selected
    excitation energy: ``ev`` snaps to the nearest bin centre,
    ``energy_roi`` (or no selection at all) pools the window. Members
    sharing a cell (a radiation series) show the mean of their values;
    cells no member occupies are NaN holes, and a NaN member value stays
    a hole - never interpolated.
    Members without a position never reach the raster (their counts stay
    in the XAS sums). Cached by (npz, detector, ROI, energy selection,
    channel scale)."""
    from .samplestack import SampleStackError

    if det not in stack.det_names:
        raise UnsupportedScan(f"detector {det} not in {stack.det_names}")
    meta = stack.meta
    xc = [float(c) for c in meta.get("x_centres") or []]
    yc = [float(c) for c in meta.get("y_centres") or []]
    if not xc or not yc:
        raise UnsupportedScan("the group has no member positions to map")
    nx, ny = len(xc), len(yc)
    cal = _sample_calibration(info, stack)
    c = cal[det]
    lo, hi = _sample_roi_channels(cal, det, xrf_roi, stack.cube.shape[3])
    roi_key = (round(float(xrf_roi[0]), 3), round(float(xrf_roi[1]), 3))
    ev_key = None if ev is None else round(float(ev), 3)
    win_key = None
    if ev is None and energy_roi is not None:
        win_key = (round(float(energy_roi[0]), 3),
                   round(float(energy_roi[1]), 3))
    key = ("samplemap", stack.path, stack.stamp, det, roi_key,
           ev_key, win_key, int(bg), (c["gain"], c["offset"]))
    with _lock:
        hit = _xas_cache.get(key)
    if hit is not None:
        return hit

    try:
        if ev is not None:
            z = roi_sum(stack.member_mean(det, stack.bin_of(ev)),
                        lo, hi, bg=bg)
        else:
            sel = (stack.window_rows(*energy_roi)
                   if energy_roi is not None
                   else np.ones(stack.n_bins, dtype=bool))
            z = roi_sum(stack.member_mean(det, np.flatnonzero(sel)),
                        lo, hi, bg=bg)
    except SampleStackError as exc:
        raise UnsupportedScan(str(exc)) from exc

    # scatter the member values onto the lattice (a NaN member value
    # stays a hole, never filled; a site measured more than once shows
    # the mean of its members - never a sum that scales with repeats)
    grid, seen = _lattice_scatter(z, stack.members, nx, ny)
    grid = np.ascontiguousarray(grid[::-1].astype(np.float32))

    sx = stack.x_step if stack.x_step is not None else stack.y_step
    sy = stack.y_step if stack.y_step is not None else stack.x_step
    if sx is None or sy is None:
        sx = sy = 1.0        # single-position groups: no spacing to honour
    extent = [xc[0] - sx / 2.0, xc[-1] + sx / 2.0,
              yc[0] - sy / 2.0, yc[-1] + sy / 2.0]
    result = {"grid": grid, "extent": extent,
              "energy": (None if ev is None
                         else float(stack.centers[stack.bin_of(ev)])),
              "era": c["era"],
              "xrf_roi": (float(xrf_roi[0]), float(xrf_roi[1])),
              "channels": (lo, hi), "n_points": int(seen.sum())}
    with _lock:
        if len(_xas_cache) > _MAX_XAS:
            _xas_cache.clear()
        _xas_cache[key] = result
    return result


def get_sample_composite_map(info: ScanInfo, stack, comp: str,
                             xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                             ev: float | None = None,
                             energy_roi: tuple[float, float] | None = None,
                             bg: int = 0) -> dict:
    """Composite view across the SDD detectors of a synthesized group.

    Every SDD's lattice raster (:func:`get_sample_map` - same energy
    selection, same per-point means, same lattice) is combined with one
    of :data:`COMPOSITE_VIEWS`, exactly as the gen3 composite combines
    its detector rasters. The group's monitors are counters as written,
    not spatial frame channels, and the cube carries no era tables: only
    the four combination views apply."""
    if comp not in COMPOSITE_VIEWS:
        raise UnsupportedScan(
            f"composite view must be one of {COMPOSITE_VIEWS} - the "
            f"fluorescence/scatter unmix views need gen3's era tables")
    dets = [d for d in stack.det_names if d.startswith("sdd")]
    if not dets:
        raise UnsupportedScan("no sdd detectors to combine")
    grids, extent, era = [], None, ""
    for d in dets:
        out = get_sample_map(info, stack, d, xrf_roi=xrf_roi, ev=ev,
                             energy_roi=energy_roi, bg=bg)
        if grids and out["grid"].shape != grids[0].shape:
            raise UnsupportedScan(
                "the detectors disagree on the lattice grid")
        grids.append(out["grid"])
        extent = out["extent"]
        era = era or out.get("era") or ""
    return {"grid": combine_view_grids(grids, comp), "extent": extent,
            "energy": (None if ev is None
                       else float(stack.centers[stack.bin_of(ev)])),
            "era": era,
            "xrf_roi": (float(xrf_roi[0]), float(xrf_roi[1])),
            "channels": None,
            "composite": {"comp": comp, "view": comp, "detectors": dets,
                          "n_detectors": len(dets), "mode": "roi"},
            "shift": {}}


def get_sample_rgb_map(info: ScanInfo, stack, det: str, channels: list,
                       ev: float | None = None,
                       energy_roi: tuple[float, float] | None = None,
                       bg: int = 0, view: str | None = None) -> dict:
    """3-channel RGB map of a synthesized group's lattice.

    Each colour channel is one eV window on the group's emission scale -
    the explicit ``roi``, else the named line's energy +/- 50 eV - summed
    over each member's per-point mean spectrum with the same window
    convention as :func:`get_sample_map` (the group's emission axis when
    it carried one, else the generic nominal profile), scattered on the
    same lattice at the same energy selection (``ev`` snaps to the
    nearest bin centre, ``energy_roi`` pools the window).
    ``det="composite"`` computes every channel on all SDDs and combines
    them per channel with ``view``. ROI mode only: the cube carries no
    gen3 era tables to fit against."""
    if channels is None or len(channels) != 3:
        raise UnsupportedScan("RGB map requires exactly 3 channels")
    composite = det == "composite"
    if composite:
        dets = [d for d in stack.det_names if d.startswith("sdd")]
        if not dets:
            raise UnsupportedScan("no sdd detectors to combine")
        if view is not None and view not in COMPOSITE_VIEWS:
            raise UnsupportedScan(
                f"composite view must be one of {COMPOSITE_VIEWS}")
    else:
        dets = [det]
        if det not in stack.det_names:
            raise UnsupportedScan(
                f"detector {det} not in {stack.det_names}")
    meta = stack.meta
    xc = [float(c) for c in meta.get("x_centres") or []]
    yc = [float(c) for c in meta.get("y_centres") or []]
    if not xc or not yc:
        raise UnsupportedScan("the group has no member positions to map")
    nx, ny = len(xc), len(yc)
    rois = []
    for ch in channels:
        roi_ev = ch.get("roi")
        if roi_ev is None:
            line_ev = _XRF_LINES.get(ch.get("line"))
            if line_ev is None:
                raise UnsupportedScan(
                    f"unknown emission line {ch.get('line')!r} "
                    f"(and no explicit ROI window)")
            roi_ev = (float(line_ev) - 50.0, float(line_ev) + 50.0)
        lo, hi = float(roi_ev[0]), float(roi_ev[1])
        if not hi > lo:
            raise UnsupportedScan("RGB channel windows need hi > lo")
        rois.append((lo, hi))
    cal = _sample_calibration(info, stack)
    nch = stack.cube.shape[3]
    # the windows clipped to the group's actual channel count (the same
    # outside-the-axis refusal as the lattice map, never a silent zero)
    spans = {d: [_sample_roi_channels(cal, d, r, nch) for r in rois]
             for d in dets}
    ev_key = None if ev is None else round(float(ev), 3)
    win_key = None
    if ev is None and energy_roi is not None:
        win_key = (round(float(energy_roi[0]), 3),
                   round(float(energy_roi[1]), 3))
    key = ("samplergb", stack.path, stack.stamp, det, tuple(rois), ev_key,
           win_key, int(bg), view,
           tuple((d, cal[d]["gain"], cal[d]["offset"])
                 for d in stack.det_names))
    with _lock:
        hit = _xas_cache.get(key)
    if hit is not None:
        return hit

    from .samplestack import SampleStackError

    # the excitation selection: one snapped bin, the Σ window, or every bin
    if ev is not None:
        sel = stack.bin_of(ev)
    elif energy_roi is not None:
        sel = stack.window_rows(*energy_roi)
        if not np.any(sel):
            raise UnsupportedScan("the Σ window covers none of the "
                                  "group's excitation bins")
    else:
        sel = np.ones(stack.n_bins, dtype=bool)
    try:
        per_mem = {d: stack.member_mean(d, sel) for d in dets}
    except SampleStackError as exc:
        raise UnsupportedScan(str(exc)) from exc

    sx = stack.x_step if stack.x_step is not None else stack.y_step
    sy = stack.y_step if stack.y_step is not None else stack.x_step
    if sx is None or sy is None:
        sx = sy = 1.0        # single-position groups: no spacing to honour
    extent = [xc[0] - sx / 2.0, xc[-1] + sx / 2.0,
              yc[0] - sy / 2.0, yc[-1] + sy / 2.0]
    grids3, era, n_pts = [], "", 0
    for ci in range(3):
        per_det = []
        for d in dets:
            z = roi_sum(per_mem[d], *spans[d][ci], bg=bg)   # [S]
            grid, seen = _lattice_scatter(z, stack.members, nx, ny)
            per_det.append(grid)
            era = era or cal[d]["era"]
            if ci == 0:
                n_pts = int(seen.sum())
        grids3.append(combine_view_grids(per_det, view)
                      if composite else per_det[0])
    # row 0 = ymax, the map convention (one flip for all three planes)
    grid = np.stack([g[::-1] for g in grids3]).astype(np.float32)
    result = {
        "grid": grid, "extent": extent,
        "energy": (None if ev is None
                   else float(stack.centers[stack.bin_of(ev)])),
        "era": era,
        "channels": [ch.get("line") for ch in channels],
        "channel_rois": [[lo, hi] for lo, hi in rois],
        "composite": ({"comp": view, "view": view, "detectors": dets,
                       "n_detectors": len(dets), "mode": "roi"}
                      if composite else None),
        "n_points": n_pts, "mode": "roi", "shift": {},
    }
    with _lock:
        if len(_xas_cache) > _MAX_XAS:
            _xas_cache.clear()
        _xas_cache[key] = result
    return result


def _mesh_window(stored: dict, xrf_roi, nch: int):
    """The colour-window resolution shared by the mesh map, its composite
    views and its RGB channels: ``(lo, hi, value, note, roi_key)``.

    An ``xrf_roi`` maps onto channels only when the group's emission axis
    is a real calibration (monotone, increasing); the cmesh files'
    emission datasets are all zeros until the SDDs are calibrated, and a
    fabricated channel mapping on a degenerate axis would be a lie - so
    the window is ignored and the cell value is the total per-point
    counts (``value == "total"``), flagged in the note. Once the axis is
    calibrated the same request serves the ROI window automatically."""
    em = stored.get("em")
    em_valid = (em is not None and np.asarray(em).size == nch
                and np.asarray(em).size > 1
                and bool(np.all(np.diff(np.asarray(em, dtype="f8")) > 0)))
    roi_key = (None if xrf_roi is None else
               (round(float(xrf_roi[0]), 3), round(float(xrf_roi[1]), 3)))
    if xrf_roi is not None and em_valid:
        emf = np.asarray(em, dtype="f8")
        lo = int(np.searchsorted(emf, float(xrf_roi[0])))
        hi = int(np.searchsorted(emf, float(xrf_roi[1]), side="right"))
        lo = max(0, min(lo, nch))
        hi = max(lo, min(hi, nch))
        if hi <= lo:
            raise UnsupportedScan(
                f"the XRF ROI {float(xrf_roi[0]):.1f}-"
                f"{float(xrf_roi[1]):.1f} eV does not intersect the "
                f"group's emission channels ({float(em[0]):.1f}-"
                f"{float(em[-1]):.1f} eV); pick a window inside it")
        return (lo, hi, "roi",
                f"XRF ROI {float(xrf_roi[0]):.1f}-"
                f"{float(xrf_roi[1]):.1f} eV = channels {lo}-{hi}, "
                "per-point mean",
                roi_key)
    note = (("total counts per point - the group's emission axis is "
             "degenerate (all zeros or missing), so an eV window "
             "cannot map onto channels; the ROI engages once the "
             "SDDs are calibrated") if xrf_roi is not None else
            "total counts per point - no ROI window requested")
    return 0, nch, "total", note, roi_key


def _mesh_cell_grid(sums, cnts, di: int, lo: int, hi: int) -> np.ndarray:
    """One detector's mesh grid: the per-point mean in channels [lo, hi)
    per (gap segment x energy bin) cell - the density swings between
    cells (a mesh revisits energies unevenly) divide out exactly like the
    stack map's member means. Cells no sample falls into are NaN holes,
    never interpolated; row 0 = the largest gap (the map convention)."""
    roi_sums = sums[:, :, di, lo:hi].sum(axis=2, dtype="f8")   # (G, B)
    cnt = cnts[:, :, di].astype("f8")
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(cnt > 0, roi_sums / np.maximum(cnt, 1.0), np.nan)
    return np.ascontiguousarray(grid[::-1].astype(np.float32))


def _mesh_extent(stored: dict) -> list:
    """The mesh map's extent: x = the bin edges, y = the gap centres
    +/- half the median row step."""
    gap = np.asarray(stored.get("gap"), dtype="f8")
    if gap.size > 1:
        dg = float(np.median(np.diff(gap)))
        half = dg / 2.0 if dg > 0 else 0.5
    else:
        half = 0.5
    edges = np.asarray(stored.get("edges"), dtype="f8")
    return [float(edges[0]), float(edges[-1]),
            float(gap[0]) - half, float(gap[-1]) + half]


def get_mesh_map(info: ScanInfo, stored: dict, det: str,
                 xrf_roi: tuple[float, float] | None = None,
                 stamp: tuple | None = None) -> dict:
    """The energy x gap mesh map of a synthesized 2D cmesh group (G6b).

    The group's grid *is* the image: x = the shared en bins, y = the gap
    segments (row 0 = the largest gap, the map convention), cell value =
    the detector's per-point mean counts in the cell - the density
    swings between cells (a mesh revisits energies unevenly) divide out
    exactly like the stack map's member means. Cells no sample falls into
    are NaN holes, never interpolated.

    The colour window is the group's emission axis: an ``xrf_roi`` maps
    onto channels only when the axis is a real calibration (monotone,
    increasing); the cmesh files' emission datasets are all zeros until
    the SDDs are calibrated, and a fabricated channel mapping on a
    degenerate axis would be a lie - so the window is ignored and the
    cell value is the total per-point counts, flagged in the payload
    (``value``/``note``). Once the axis is calibrated the same request
    serves the ROI window automatically. ``bg`` has no side channels to
    subtract on the total view and is not applied (v1). Cached by (npz
    identity, detector, window)."""
    det_names = list(stored.get("det_names") or [])
    if det not in det_names:
        raise UnsupportedScan(f"detector {det} not in {det_names}")
    di = det_names.index(det)
    sums = np.asarray(stored["sums"])          # (G, B, D, C) f4
    cnts = np.asarray(stored["cnts"])          # (G, B, D) i4
    nch = int(sums.shape[3])
    lo, hi, value, note, roi_key = _mesh_window(stored, xrf_roi, nch)
    key = ("samplemeshmap", stamp, det, roi_key, (lo, hi))
    with _lock:
        hit = _xas_cache.get(key)
    if hit is not None:
        return hit

    # row 0 = ymax: the largest gap on top (the map convention)
    grid = _mesh_cell_grid(sums, cnts, di, lo, hi)
    result = {
        "grid": grid,
        "extent": _mesh_extent(stored),
        "energy": None,
        "era": "",
        "xrf_roi": (float(xrf_roi[0]), float(xrf_roi[1]))
        if (xrf_roi is not None and value == "roi") else None,
        "channels": (lo, hi) if value == "roi" else None,
        "n_points": int((cnts[:, :, di] > 0).sum()),
        "value": value,
        "note": note,
    }
    with _lock:
        if len(_xas_cache) > _MAX_XAS:
            _xas_cache.clear()
        _xas_cache[key] = result
    return result


def get_mesh_composite_map(info: ScanInfo, stored: dict, comp: str,
                           xrf_roi: tuple[float, float] | None = None,
                           stamp: tuple | None = None) -> dict:
    """Composite view across the SDD detectors of a synthesized 2D cmesh
    group (G6b).

    Every SDD's energy x gap mesh map (:func:`get_mesh_map` - same cells,
    same value semantics) is combined with one of
    :data:`COMPOSITE_VIEWS`, exactly as the gen3 composite combines its
    detector rasters. The colour window follows the group's emission axis:
    the ROI view when the axis is a real calibration, the flagged total
    view when it is degenerate (all detectors share the one axis, so they
    all report the same ``value``)."""
    if comp not in COMPOSITE_VIEWS:
        raise UnsupportedScan(
            f"composite view must be one of {COMPOSITE_VIEWS} - the "
            f"fluorescence/scatter unmix views need gen3's era tables")
    det_names = list(stored.get("det_names") or [])
    dets = [d for d in det_names if d.startswith("sdd")]
    if not dets:
        raise UnsupportedScan("no sdd detectors to combine")
    grids, extent, value, note, n_pts = [], None, "total", "", 0
    for d in dets:
        out = get_mesh_map(info, stored, d, xrf_roi=xrf_roi, stamp=stamp)
        if grids and out["grid"].shape != grids[0].shape:
            raise UnsupportedScan(
                "the detectors disagree on the mesh grid")
        grids.append(out["grid"])
        extent = out["extent"]
        value = out.get("value") or value
        note = out.get("note") or note
        n_pts = max(n_pts, int(out.get("n_points") or 0))
    return {"grid": combine_view_grids(grids, comp), "extent": extent,
            "energy": None, "era": "",
            "xrf_roi": (float(xrf_roi[0]), float(xrf_roi[1]))
            if value == "roi" else None,
            "channels": None,
            "composite": {"comp": comp, "view": comp, "detectors": dets,
                          "n_detectors": len(dets), "mode": "roi"},
            "n_points": n_pts, "value": value, "note": note, "shift": {}}


def get_mesh_rgb_map(info: ScanInfo, stored: dict, det: str,
                     channels: list, stamp: tuple | None = None,
                     view: str | None = None) -> dict:
    """3-channel RGB map of a synthesized 2D cmesh group.

    Each colour channel is one eV window on the group's emission axis -
    the explicit ``roi`` of the channel, else the named line's energy
    +/- 50 eV - resolved to channels exactly like the mesh map's window
    and scattered into the energy x gap cells (per-point mean per cell).
    ``det="composite"`` computes every channel on all SDDs and combines
    them per channel with ``view``.

    ROI mode only, and it *requires* a real (monotone, increasing)
    emission axis: on a degenerate axis every window collapses onto the
    same total-counts plane, so the three colour planes would be identical
    - three copies of one grey picture. Rather than serve that lie, the
    request refuses honestly; the axis engages once the SDDs are
    calibrated."""
    if channels is None or len(channels) != 3:
        raise UnsupportedScan("RGB map requires exactly 3 channels")
    composite = det == "composite"
    if composite:
        det_names = list(stored.get("det_names") or [])
        dets = [d for d in det_names if d.startswith("sdd")]
        if not dets:
            raise UnsupportedScan("no sdd detectors to combine")
        if view is not None and view not in COMPOSITE_VIEWS:
            raise UnsupportedScan(
                f"composite view must be one of {COMPOSITE_VIEWS}")
    else:
        det_names = list(stored.get("det_names") or [])
        if det not in det_names:
            raise UnsupportedScan(f"detector {det} not in {det_names}")
        dets = [det]
    sums = np.asarray(stored["sums"])          # (G, B, D, C) f4
    cnts = np.asarray(stored["cnts"])          # (G, B, D) i4
    nch = int(sums.shape[3])
    # the three eV windows -> channel spans, each refusing a degenerate
    # axis on its own (never a fabricated window mapping)
    spans = []
    for ch in channels:
        roi_ev = ch.get("roi")
        if roi_ev is None:
            line_ev = _XRF_LINES.get(ch.get("line"))
            if line_ev is None:
                raise UnsupportedScan(
                    f"unknown emission line {ch.get('line')!r} "
                    f"(and no explicit ROI window)")
            roi_ev = (float(line_ev) - 50.0, float(line_ev) + 50.0)
        lo, hi, value, _, _ = _mesh_window(stored, roi_ev, nch)
        if value != "roi":
            raise UnsupportedScan(
                "the RGB view needs the group's emission axis to be a "
                "real calibration (monotone, increasing); this group's "
                "axis is degenerate (all zeros or missing), so every "
                "window would collapse onto the same total-counts plane")
        spans.append((lo, hi))
    key = ("samplemeshrgb", stamp, det, tuple(spans), view)
    with _lock:
        hit = _xas_cache.get(key)
    if hit is not None:
        return hit

    grids3 = []
    for lo, hi in spans:
        per_det = []
        for d in dets:
            di = det_names.index(d)
            per_det.append(_mesh_cell_grid(sums, cnts, di, lo, hi))
        grids3.append(combine_view_grids(per_det, view)
                      if composite else per_det[0])
    result = {
        "grid": np.stack(grids3).astype(np.float32),
        "extent": _mesh_extent(stored),
        "energy": None, "era": "",
        "channels": [ch.get("line") for ch in channels],
        "channel_rois": [[float(r[0]), float(r[1])] for r in
                         [tuple(ch.get("roi") or
                                (float(_XRF_LINES[ch["line"]]) - 50.0,
                                 float(_XRF_LINES[ch["line"]]) + 50.0))
                          for ch in channels]],
        "composite": ({"comp": view, "view": view, "detectors": dets,
                       "n_detectors": len(dets), "mode": "roi"}
                      if composite else None),
        "n_points": int(((cnts > 0).any(axis=2)).sum()),
        "mode": "roi", "shift": {},
    }
    with _lock:
        if len(_xas_cache) > _MAX_XAS:
            _xas_cache.clear()
        _xas_cache[key] = result
    return result


def get_sample_xrf_sum(info: ScanInfo, stack, det: str,
                       energy_roi: tuple[float, float] | None = None,
                       ev: float | None = None) -> dict:
    """XRF spectrum of a synthesized group (G5c virtual scan): the
    detector's channel spectrum summed over the selected excitation
    energies - ``ev`` snaps to the nearest bin centre, ``energy_roi`` the
    Σ window, everything when neither - over every member.

    Same payload skeleton as :func:`_get_xrf_sum_nxs`, so the spectrum
    panel draws it unchanged; the channel -> eV scale is the group's
    emission axis when it carried one, else the generic profile. Cached
    by (npz, detector, selection, channel scale)."""
    from .samplestack import SampleStackError

    if det not in stack.det_names:
        raise UnsupportedScan(f"detector {det} not in {stack.det_names}")
    cal = _sample_calibration(info, stack)
    c = cal[det]
    ev_key = None if ev is None else round(float(ev), 3)
    win_key = None
    if ev is None and energy_roi is not None:
        win_key = (round(float(energy_roi[0]), 3),
                   round(float(energy_roi[1]), 3))
    key = ("samplexrf", stack.path, stack.stamp, det, ev_key, win_key,
           (c["gain"], c["offset"]))
    with _lock:
        hit = _xas_cache.get(key)
    if hit is not None:
        return hit

    try:
        if ev is not None:
            b = stack.bin_of(ev)
            spec = stack.pooled_mean(det, b)
            n_used = stack.points(b0=b, b1=b + 1)
            used_ev = float(stack.centers[b])
        else:
            sel = (stack.window_rows(*energy_roi)
                   if energy_roi is not None
                   else np.ones(stack.n_bins, dtype=bool))
            if not sel.any():
                raise UnsupportedScan(
                    f"detector {det} has no data in the selected energy "
                    f"window")
            spec = stack.pooled_mean(det, np.flatnonzero(sel))
            n_used = stack.points(sel=np.flatnonzero(sel))
            used_ev = None
    except SampleStackError as exc:
        raise UnsupportedScan(str(exc)) from exc
    if not np.isfinite(spec).any():
        raise UnsupportedScan(
            f"detector {det} has no measured points in the selected "
            f"energy window")

    energy = np.asarray(c["profile"].energy_of(np.arange(len(spec))))
    result = {"energy": energy.tolist(), "data": _nan_none(spec),
              "detector": det, "era": c["era"], "ev": used_ev,
              "excitation": None, "n": n_used}
    with _lock:
        if len(_xas_cache) > _MAX_XAS:
            _xas_cache.clear()
        _xas_cache[key] = result
    return result


def get_xas(info: ScanInfo, xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
            map_roi: tuple[float, float, float, float] | None = None,
            map_poly=None,
            energy_roi: tuple[float, float] | None = None,
            bins: int = 256, bg: int = 0,
            cluster_mask=None, cluster_key=None,
            shift_dets: list[str] | None = None,
            fractional: bool = False,
            shift_offset: float = 0.0,
            slip: float = 0.0,
            baseline_n: int = 0) -> dict:
    """Full stack XAS: per-detector XRF-ROI-summed intensity vs excitation
    energy, MCC, and energy-ROI summary point clouds (gridded float32).

    ``xrf_roi`` is an emission-energy window in eV; each detector's channel
    ROI follows from its calibrated profile (sgmcore), so the same element
    line is integrated on every detector.

    ``shift_dets`` applies the serpentine stream-shift correction to those
    detectors' summary grids: one scan-wide stream lag per detector
    (``estimate_stream_shift``) resamples the detector's energy-integrated
    point stream before binning. The lag is scan-wide and the resampling is
    linear, so correcting the integrated stream equals correcting every
    energy's raster before the integral - the base product stays
    correction-independent, so a shift request over a cached base re-reads
    nothing. Intensities are scalar sums and stay uncorrected: the shift
    re-positions counts within the raster, dropping only the ~K head/tail
    samples that fall outside it.

    The stack is read at most once per (window, ROI) however many ``bins`` /
    shift variants are requested: the bins-independent base is cached (and
    persisted), and a shift variant over a cached base only resamples.
    See "stack reduction caches"."""
    if info.kind != "stack":
        raise UnsupportedScan("XAS requires a stack (>=2 energies)")
    if shift_dets:
        unknown = [d for d in shift_dets if d not in info.detectors]
        if unknown:
            raise UnsupportedScan(
                f"detector(s) {unknown} not in {info.detectors}")
    if getattr(info, "source", "gen3") == "nxs":
        # gen1/2 (GEN12_PLAN.md G1): one file, point-indexed energies, no
        # raster and no MCC - the spatial summary/mask/shift machinery has
        # nothing to bite on, so the slice pass serves the curve directly.
        if (map_roi or map_poly or cluster_mask is not None or shift_dets
                or energy_roi is not None):
            raise UnsupportedScan(
                "gen1/2 .nxs stacks are single-spot energy scans: no "
                "spatial summary to mask, cluster or stream-shift")
        return _get_xas_nxs(info, xrf_roi=xrf_roi, bg=bg)

    x, y = get_xy(info)
    n_pts = len(x)
    cal = calibration_for(info)
    per_det_ch = {d: ev_roi_channels(cal[d]["profile"], *xrf_roi)
                  for d in info.detectors}

    h5m = os.path.getmtime(info.h5_file) if info.h5_file else 0
    bl = int(baseline_n or 0)
    sig = _xas_sig(xrf_roi, bg, per_det_ch, cal, map_roi, map_poly,
                   energy_roi, cluster_key, bl)
    base_key = _grid_key(info.path, h5m, len(info.completed_energies), sig)
    cache_key = _grid_key(
        base_key, bins,
        json.dumps(sorted(shift_dets)) if shift_dets else "",
        "frac" if fractional else "",
        _clamp_shift_offset(shift_offset) if shift_dets else 0.0,
        _clamp_slip(slip) if shift_dets else 0.0)
    with _lock:
        if cache_key in _xas_cache:
            return _xas_cache[cache_key]

    persist = (map_roi is None and map_poly is None
               and cluster_mask is None)
    with _key_lock(("xaspass", info.path)):
        with _lock:
            if cache_key in _xas_cache:
                return _xas_cache[cache_key]
        mask = _mask_for(x, y, map_roi, map_poly) if n_pts else None
        if cluster_mask is not None:
            mask = cluster_mask if mask is None else (mask & cluster_mask)
        ev_dirs = _ev_dirs(info.path)
        stamp = _stack_stamp(info, ev_dirs)
        disk_ok = persist and _stack_stable(stamp)

        with _lock:
            base = _xas_base_cache.get(base_key)
        base_path = (_stackcache_path(info, "stackxas",
                                      _xas_disk_name(info, "base", sig))
                     if persist else None)
        if base is None and base_path:
            base = _xas_base_load(info, base_path, stamp, n_pts)

        if base is None:
            fresh = _xas_pass(info, ev_dirs, x, y, n_pts, per_det_ch, bg,
                              mask, energy_roi, bl)
            if fresh is not None:
                base = fresh
                if disk_ok and base_path:
                    _xas_base_save(info, base_path, stamp, base, n_pts)
        with _lock:
            if len(_xas_base_cache) >= _MAX_XAS_BASE:
                _xas_base_cache.pop(next(iter(_xas_base_cache)))
            _xas_base_cache[base_key] = base

        result = _xas_assemble(info, base, x, y, n_pts, cal, per_det_ch,
                               xrf_roi, bins, map_roi, map_poly,
                               cluster_mask, shift_dets, fractional,
                               _clamp_shift_offset(shift_offset),
                               _clamp_slip(slip))
        with _lock:
            if len(_xas_cache) > _MAX_XAS:
                _xas_cache.clear()
            _xas_cache[cache_key] = result
        return result


def _xas_assemble(info, base, x, y, n_pts, cal, per_det_ch, xrf_roi, bins,
                  map_roi, map_poly, cluster_mask, shift_dets=None,
                  fractional=False, shift_offset=0.0, slip=0.0):
    """Result dict (grids included) from a base product and, optionally, the
    stream-shift-corrected summaries of ``shift_dets``."""
    summaries, has_summary = base["summaries"], base["has_summary"]
    mcc_sums, mcc_has_ch = base["mcc_sums"], base["mcc_has_ch"]

    # stream-shift-corrected summaries: one scan-wide lag per detector
    # resamples the energy-integrated point stream before binning. The
    # resampling is linear, so this equals correcting every energy's raster
    # and then integrating - but only while every energy shares the lag:
    # the per-energy lags (report energy_lags) cannot be applied here, the
    # stream is already the integral over them, so the pooled lag (the
    # median across energies) is the best single-lag choice and the
    # spread tells how much variation it averages over. Positions, masks
    # and hit counts stay put, and uncovered head/tail cells come back
    # empty (NaN out of make_grid).
    shifted: dict[str, np.ndarray] = {}
    shift_report: dict = {}
    soff = _clamp_shift_offset(shift_offset)
    slp = _clamp_slip(slip)
    for det in shift_dets or ():
        if not has_summary.get(det):
            continue
        try:
            rep = estimate_stream_shift(info, det)
        except UnsupportedScan as exc:
            rep = {"scan": os.path.basename(info.path), "det": det,
                   "applied": False, "serpentine": False, "note": str(exc),
                   "version": _STREAMSHIFT_VERSION}
        rep = dict(rep, fractional=bool(fractional and rep.get("applied")),
                   offset=soff, slip=slp,
                   # the energy-integrated stream always takes the pooled
                   # scan-wide lag (see the comment above)
                   lag_applied=rep.get("lag"), lag_source="pooled")
        if rep.get("applied") and rep.get("lag") is not None:
            shifted[det] = _streamshift.resample_stream(
                summaries[det],
                _slip_lag(info, rep["lag"], soff, slp,
                          rep.get("step_x_mm"), n=len(summaries[det])),
                fractional=fractional)
        shift_report[det] = rep

    result = {
        "energies": base["energies"],
        "intensities": base["intensities"],
        # per energy, per MCC channel (column 0 = I0, column 3 = TEY): the
        # beam-average of that channel's frame at this excitation energy
        "mcc_cols": base["mcc_cols"],
        "has_mcc": bool(base["mcc_cols"]),
        "calibration": {d: {"era": c["era"], "epoch": c["epoch"],
                            "gain": c["gain"], "offset": c["offset"],
                            "channels": per_det_ch[d],
                            "position": c["position"]}
                        for d, c in cal.items()},
        "xrf_roi": list(xrf_roi),
        "n_points": n_pts,
        "summary": {},
        "_grids": {},
    }
    if shift_report:
        result["shift"] = shift_report

    # gridded summaries over the selected energy window (all energies if none)
    mask_pts = np.isfinite(x) & np.isfinite(y)
    if (map_roi or map_poly) and len(x):
        if map_roi:
            mask_pts &= (x >= map_roi[0]) & (x <= map_roi[1]) & \
                        (y >= map_roi[2]) & (y <= map_roi[3])
        if map_poly:
            mask_pts &= _poly_mask(x, y, map_poly)
    if cluster_mask is not None:
        mask_pts &= cluster_mask
    for det in info.detectors:
        if has_summary[det]:
            z = shifted.get(det, summaries[det])
            grid, extent = make_grid(x, y, z, bins, step=info.step_mm)
            grid = _mark_empty(grid, x, y, extent, mask_pts)
            result["summary"][det] = {"grid_shape": list(grid.shape),
                                      "extent": extent}
            result["_grids"][det] = (grid, extent)
    for c in range(MCC_N_CH):
        if not mcc_has_ch[c]:
            continue
        grid, extent = make_grid(x, y, mcc_sums[c], bins, step=info.step_mm)
        grid = _mark_empty(grid, x, y, extent, mask_pts)
        key = f"mcc{c}"
        result["summary"][key] = {"grid_shape": list(grid.shape),
                                  "extent": extent}
        result["_grids"][key] = (grid, extent)
    # "i0" stays as the historical name for channel 1 (column 0)
    if "mcc0" in result["_grids"]:
        result["summary"]["i0"] = result["summary"]["mcc0"]
        result["_grids"]["i0"] = result["_grids"]["mcc0"]
    return result


# --------------------------------------------------------------------------- #
# stream shift: the serpentine acquisition stream lags the stage trajectory
# --------------------------------------------------------------------------- #
# The stage rasters a map in serpentine order and acquisition timing makes
# the recorded count stream lag the true stage trajectory by a constant
# number of samples K per scan: the count recorded at stream index j was
# emitted while the stage sat at position p[j - K].  K is measured from the
# data and is scan- and detector-specific (one map: K = +3.75, another:
# K = -1.125 - even the sign differs). estimate_stream_shift measures it by
# pooling the pairwise row-shift landscapes of the scan's energies (pure
# logic in sgmcore.streamshift: s_j = -2 K sign_j, so
# K = -median(s_j * sign_j) / 2), and the correction resamples each
# detector's per-point value stream before binning: the value belonging at
# position m is the overlap-weighted average of the recordings covering
# p[m] (integer lag: an index shift).  Positions, masks and hit counts do
# not move; the head/tail cells the lag uncovers stay empty.
#
# The search range must cover the largest zigzag the beamline produces:
# one map's is ~7.5 cols (= 2K); a 6-col range clipped it. Estimates that
# pin to the range edge are refused rather than applied as a clipped lower
# bound, and a large per-energy lag spread (the one-lag-per-scan check) is
# reported for diagnosis.

_STREAMSHIFT_VERSION = 7         # v7: sub-pixel-refined pair shifts (the
                                  # grid minimum refined to its parabolic
                                  # vertex), a wide retry pass for pairs
                                  # pinned at the search edge, and the
                                  # reliability fields (per-energy ev/mad,
                                  # pooled pair_mad); v6 reports are
                                  # re-measured once
_STREAMSHIFT_CACHE: dict = {}    # (path, det, fingerprint) -> report
_STREAMSHIFT_ENERGY_CAP = 24     # energies probed per estimate (evenly
                                 # spread when a stack has more)


def _streamshift_probes(info, det: str):
    """(ev, file path) pairs whose rasters feed the estimate: every
    completed energy of a stack (evenly spread over ``_STREAMSHIFT_ENERGY_CAP``
    when there are more), the single directory of a flat scan. Files that
    cannot be stat'ed drop out; empty when the detector has no data here."""
    cap = _STREAMSHIFT_ENERGY_CAP
    if info.kind == "stack":
        ev_dirs = _ev_dirs(info.path)
        probes = []
        for ev in info.completed_energies:
            d = ev_dirs.get(ev)
            if not d:
                continue
            f = _detector_files(os.path.join(info.path, d)).get(det)
            if f:
                probes.append((ev, f))
        if len(probes) > cap:
            idx = np.unique(np.linspace(0, len(probes) - 1, cap).round().astype(int))
            probes = [probes[i] for i in idx.tolist()]
        return probes
    f = _detector_files(info.path).get(det)
    return [(None, f)] if f else []


def estimate_stream_shift(info, det: str = "sdd3") -> dict:
    """One pooled stream-lag estimate per scan+detector.

    Rasterises each probed energy's detector file (total counts), recovers
    the pairwise row shifts and travel directions, and pools them into one
    lag K (sgmcore.streamshift.estimate_lag). Energies that are not strictly
    serpentine, too sparse, or pinned at the search-range edge drop out of
    the pool and are reported; ``spread`` (std of the per-energy lags) is
    the check on the one-lag-per-scan assumption.

    Persists under ``preprocessed/streamshift/`` keyed by the (mtime, size)
    fingerprint of every probed detector file, so repeated map requests do
    not re-measure. A growing stack (newest eV dir < 300 s old) is measured
    but never persisted, like the other stack products.
    """
    ss = _streamshift
    if ss is None:
        raise UnsupportedScan("sgmcore.streamshift unavailable")
    probes = _streamshift_probes(info, det)
    fps = []
    for _ev, f in probes:
        try:
            st = os.stat(f)
        except OSError:
            continue
        fps.append((round(st.st_mtime, 3), st.st_size))
    if not fps:
        raise UnsupportedScan(f"detector {det} not found in {info.path}")
    fp = tuple(fps)
    key = (info.path, det, fp)
    with _lock:
        hit = _STREAMSHIFT_CACHE.get(key)
    if hit is not None:
        return dict(hit, cached=True)

    # disk cache
    pp = _preprocessed_dir(info)
    name = f"{os.path.basename(info.path.rstrip('/'))}__{det}.json"
    disk_p = os.path.join(pp, "streamshift", name) if pp else None
    if disk_p and os.path.exists(disk_p):
        try:
            with open(disk_p) as f:
                rec = json.load(f)
            if (rec.get("version") == _STREAMSHIFT_VERSION
                    and tuple(tuple(s) for s in
                              rec.get("source", {}).get("fp", [])) == fp):
                res = dict(rec, cached=True)
                with _lock:
                    if len(_STREAMSHIFT_CACHE) > 32:
                        _STREAMSHIFT_CACHE.clear()
                    _STREAMSHIFT_CACHE[key] = res
                return res
        except (OSError, ValueError, TypeError):
            pass

    x, y = get_xy(info)
    per_energy, evs, n_rows, n_cols = [], [], 0, 0
    # per-pair y midpoints (row 0 = ymin): the drift term's coordinate,
    # letting estimate_lag fit the row-wise trend (slip_hint)
    yf = y[np.isfinite(y)]
    uy = np.unique(np.round(yf, 6)) if len(yf) else np.array([])
    ypair = ((uy[:-1] + uy[1:]) / 2.0) if len(uy) > 1 else None
    for _ev, f in probes:
        arr = read_bin(f, XEOL_PIXELS if det.startswith("xeol")
                       else SDD_PIXELS)
        if arr is None:
            continue
        sig = arr.sum(axis=1, dtype=np.float64)
        img, rows, cols, nr, nc = ss.rasterize(x, y, sig)
        shifts, _grid_s, _sse = ss.pairwise_shifts(img)
        dirs = ss.row_directions(rows, cols, nr)
        per_energy.append((shifts, dirs, ypair))
        evs.append(_ev)          # stays aligned with the report entries
        n_rows, n_cols = nr, nc
    rep = ss.estimate_lag(per_energy)

    ux = np.unique(np.round(x, 6)) if len(x) else np.array([])
    step_x = float(np.median(np.diff(ux))) if len(ux) > 1 else 0.0
    lag = rep.get("lag")
    pooled = sum(1 for r in rep.get("per_energy", [])
                 if r.get("lag") is not None)
    res = {
        "scan": os.path.basename(info.path), "det": det, "ev": None,
        "version": _STREAMSHIFT_VERSION,
        "applied": bool(rep.get("applied")),
        "serpentine": bool(rep.get("serpentine")),
        "note": rep.get("note"),
        # lag: the pooled stream lag K in samples (signed). delta_cols /
        # delta_mm carry the v4-compatible names: the lag expressed in
        # columns / mm of the fast scan axis.
        "lag": lag,
        "lag_samples": lag,
        "delta_cols": lag,
        "step_x_mm": step_x,
        "delta_mm": (lag * step_x if lag is not None else None),
        "n_rows": n_rows, "n_cols": n_cols,
        "n_energies": len(probes),
        "pooled_energies": pooled,
        "n_applied": pooled if rep.get("applied") else 0,
        "spread": rep.get("spread"),
        "edge_frac": rep.get("edge_frac"),
        # pair_mad: the pooled pair shifts' median absolute deviation in
        # lag units - the measurement's own noise floor
        "pair_mad": rep.get("pair_mad"),
        # slip_hint: the drift term the row-wise trend of the pairwise
        # shifts implies (stream samples of ramp across the image
        # height) - a suggestion for the user's slip slider, never
        # applied by itself; None when the raster has no measurable
        # height or the pairs are too few
        "slip_hint": rep.get("slip_hint"),
        # energy_lags: the per-probe measurements, each carrying the
        # excitation energy that produced it - a single-energy product
        # applies its own energy's measured lag instead of the pooled one
        "energy_lags": [dict(e, ev=ev)
                        for e, ev in zip(rep.get("per_energy", []), evs)],
        "cached": False,
        "source": {"fp": [list(s) for s in fp]},
    }
    stable = (info.kind != "stack"
              or _stack_stable(_stack_stamp(info, _ev_dirs(info.path))))
    if stable and disk_p:
        try:
            os.makedirs(os.path.dirname(disk_p), exist_ok=True)
            tmp = disk_p + ".tmp"
            with open(tmp, "w") as f:
                json.dump(res, f, indent=1)
            os.replace(tmp, disk_p)
        except OSError:
            pass
    with _lock:
        if len(_STREAMSHIFT_CACHE) > 32:
            _STREAMSHIFT_CACHE.clear()
        _STREAMSHIFT_CACHE[key] = res
    return dict(res)


def _clamp_shift_offset(offset) -> float:
    """Sanitise a user stream-shift nudge: finite, within the measurement
    search range (NaN/None would poison the resample, an unbounded offset
    would leave what the estimator could have measured)."""
    try:
        off = float(offset or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(off):
        return 0.0
    return float(np.clip(off, -MAX_SHIFT_OFFSET, MAX_SHIFT_OFFSET))


def _clamp_slip(slip) -> float:
    """Sanitise the user's slip (drift) term, in mm of stage travel:
    finite and within the request-side bound. The mm-to-samples conversion
    happens at application time (the scan's x step is a measurement
    property, not a request property); the per-sample effective lag is
    still clipped to the measurement search range downstream."""
    try:
        s = float(slip or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(s):
        return 0.0
    return float(np.clip(s, -MAX_SLIP_MM, MAX_SLIP_MM))


def _slip_lag(info, lag: float, off: float, slip, step_mm: float = 0.0,
              n=None):
    """The correction lag for one resample: a scalar, or one value per
    stream sample when a slip is set.

    ``slip`` is the drift term in **mm of stage travel**: the full
    bottom-vs-top difference in the nudge the correction applies. It is
    converted through the scan's x step (``step_mm``, the median x spacing
    of the recorded positions) into stream samples, and split symmetrically
    around ``lag + off`` at the mid-line: +slip/2 samples at the bottom
    edge (y min), -slip/2 at the top edge (y max). It exists because the
    measured lag is one scan-wide constant while the stage can slip during
    the scan - one edge of the image aligns and the other does not, and a
    nudge (a uniform offset) cannot fix both.

    ``n`` is the length of the value stream being resampled. An interrupted
    scan can leave a detector's file shorter than the coordinate stream:
    the ramp is then built over the first ``n`` coordinates - streams are
    in stream order, so those are exactly the positions the stream covers.
    Coordinates *shorter* than the stream leave the tail without positions,
    and the slip falls back to the plain scalar.

    slip = 0, a non-finite slip, a y range with no height (no raster), or
    an unknown/zero x step returns the plain scalar - every existing
    result stays byte-identical. The per-sample total is clipped to the
    measurement search range."""
    s_mm = _clamp_slip(slip)
    base = lag + _clamp_shift_offset(off)
    if s_mm == 0.0:
        return base
    try:
        step = float(step_mm or 0.0)
    except (TypeError, ValueError):
        step = 0.0
    if not np.isfinite(step) or step <= 0.0:
        return base          # no mm -> samples conversion: honest no-op
    s = s_mm / step          # the full bottom-vs-top difference, samples
    _x, y = get_xy(info)
    if n is not None and len(y) != n:
        if len(y) < n:
            return base      # no coordinates for the tail: scalar lag only
        y = y[:n]            # truncated stream: ramp the recorded part
    w = _streamshift.slip_weights(y)
    if not w.any():
        return base
    return np.clip(base + 0.5 * s * w, -MAX_SHIFT_OFFSET, MAX_SHIFT_OFFSET)


def _per_energy_lag(rep: dict, ev):
    """(lag, source) for one energy's stream.

    A single-energy product (a stack map at ``ev``, a fit grid at
    ``ev``) corrects that energy's own recording stream, so it applies
    the lag measured for that very energy when the report probed it -
    the pooled lag is a median across energies and carries their
    energy-to-energy variation (the ``spread``) into this stream.
    Energies the estimator refused (not serpentine, beyond range, lag
    None), energies the probe cap skipped, flat scans (``ev`` None)
    and refused estimates fall back to the pooled lag.  ``source``
    says which one was used - the report records it."""
    lag = rep.get("lag")
    if ev is None or not rep.get("applied") or lag is None:
        return lag, "pooled"
    try:
        evf = float(ev)
    except (TypeError, ValueError):
        return lag, "pooled"
    for e in rep.get("energy_lags") or ():
        e_ev = e.get("ev")
        if e_ev is None:
            continue
        try:
            if abs(float(e_ev) - evf) > 1e-6:
                continue
        except (TypeError, ValueError):
            continue
        if e.get("lag") is not None:
            return float(e["lag"]), "energy"
    return lag, "pooled"


def _shift_apply(info, det: str, z: np.ndarray, fractional: bool = False,
                 offset: float = 0.0, slip: float = 0.0, ev=None):
    """(z_corrected, report): measure (cached) and apply the stream shift to
    a per-point value stream.

    The correction resamples the stream - positions and hit counts stay put,
    the head/tail cells the lag uncovers come back NaN and drop out of the
    grid. The report carries the footer fields; ``fractional`` records
    whether the fractional resample was actually applied (categorical
    streams such as cluster labels always take the integer path).
    ``offset`` is the user's fine-tuning nudge in stream samples, added to
    the measured lag before resampling (the estimate itself never changes).
    ``slip`` is the drift term in mm of stage travel: the full bottom-vs-top
    difference in the nudge, converted through the scan's x step and ramped
    linearly across the raster height (+ at the bottom edge, - at the top),
    for scans where the stage slipped during the scan (see _slip_lag).
    ``ev`` selects the excitation energy whose own measured lag corrects
    the stream (stacks); None - or an energy the report did not probe -
    keeps the pooled scan-wide lag (see _per_energy_lag). The report
    records the applied lag and its source (``lag_applied``/
    ``lag_source``); ``lag`` itself stays the pooled estimate."""
    rep = estimate_stream_shift(info, det)
    off = _clamp_shift_offset(offset)
    slp = _clamp_slip(slip)
    lag, source = _per_energy_lag(rep, ev)
    rep = dict(rep, fractional=bool(fractional and rep.get("applied")),
               offset=off, slip=slp, lag_applied=lag, lag_source=source)
    if rep.get("applied") and lag is not None:
        z = _streamshift.resample_stream(
            z, _slip_lag(info, lag, off, slp, rep.get("step_x_mm"),
                         n=len(z)),
            fractional=fractional)
    return z, rep


def get_single_map(info: ScanInfo, det: str, ev: float | None = None,
                   xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                   map_roi: tuple | None = None, bins: int = 256,
                   bg: int = 6, shift: bool = False,
                   fractional: bool = False,
                   shift_offset: float = 0.0,
                   slip: float = 0.0,
                   baseline_n: int = 0) -> dict:
    """Gridded XRF-ROI map at one energy (stacks) or the only energy (flat
    survey/map dirs).

    Pixel value = counts in the detector's channels covering ``xrf_roi`` (eV,
    via the calibrated profile), minus a flat background from ``bg`` channels
    on each side (sgmxrf roi_counts convention; bg=0 for a raw sum).

    ``shift`` applies the serpentine stream-shift correction (one scan-wide
    lag per detector, resampling the value stream before binning);
    ``fractional`` lets the correction blend the two recordings bounding
    each position instead of taking the nearest one. ``slip`` is the drift
    term in mm of stage travel (the full bottom-vs-top nudge difference,
    ramped across the raster height). ``baseline_n`` > 0 subtracts each
    spectrum's electronic baseline (the mean of its lowest ``baseline_n``
    channels) from every higher channel before the ROI sum.
    """
    x, y = get_xy(info)
    cal = calibration_for(info)
    c = cal.get(det, {})
    if ev is None:
        probe = info.path
        ev_dirs = {}
    else:
        ev_dirs = _ev_dirs(info.path)
        dirname = ev_dirs.get(ev)
        if dirname is None:
            # nearest completed energy
            if not info.completed_energies:
                raise UnsupportedScan("no detector data for this energy")
            ev = min(info.completed_energies, key=lambda e: abs(e - ev))
            dirname = ev_dirs[ev]
        probe = os.path.join(info.path, dirname)

    det_files = _detector_files(probe)
    if det not in det_files:
        raise UnsupportedScan(f"detector {det} not found in {probe}")
    arr = read_bin(det_files[det], XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS)
    if arr is None:
        raise UnsupportedScan("detector file unreadable")
    ch = ev_roi_channels(c["profile"], *xrf_roi) if c.get("profile") is not None \
        else DEFAULT_CHANNEL_ROI
    z = roi_sum(arr, *ch, bg=bg, baseline_n=baseline_n)
    shift_info = None
    if shift:
        # a stack's single-energy map corrects with that energy's own
        # measured lag when the report probed it (ev=None: flat scan,
        # pooled == per-energy)
        z, shift_info = _shift_apply(info, det, z, fractional, shift_offset,
                                     slip, ev=ev)
    if map_roi and len(x):
        mask = (x >= map_roi[0]) & (x <= map_roi[1]) & (y >= map_roi[2]) & (y <= map_roi[3])
        # keep spatial layout: drop points outside the ROI (make_grid excludes
        # non-finite points from both sums and hit counts)
        z = np.where(mask[:len(z)], z, np.nan)
        grid, extent = make_grid(x, y, z, bins, step=info.step_mm)
    else:
        grid, extent = make_grid(x, y, z, bins, step=info.step_mm)
        grid = _mark_empty(grid, x, y, extent, np.isfinite(x) & np.isfinite(y))
    return {"grid": grid, "extent": extent, "energy": ev, "detector": det,
            "era": c.get("era"), "channels": list(ch),
            "xrf_roi": list(xrf_roi),
            "n_points": int(np.isfinite(z).sum()), "shift": shift_info}


# --------------------------------------------------------------------------- #
# composite view: unmix fluorescence and scatter across the four detectors
# --------------------------------------------------------------------------- #
# The four SDDs view the same sample point from different directions around
# the (linear-horizontal polarized) beam, so they weight the two signals in
# a detector's ROI window differently. Per point p and detector d:
#
#     G_d(p) = q_d * F(p) + r_d * S(p) + noise
#
#   F(p)  isotropic fluorescence yield in the window (chemistry - the same
#         in every detector up to its collection efficiency q_d)
#   S(p)  elastic/incoherent scatter strength (Thomson scattering vanishes
#         in the polarization plane at 90 deg, so the in-plane detector
#         sees essentially no scatter; the overhead detector sees the
#         most). r_d is the empirical scatter response.
#
# With four detectors and two unknowns per pixel, a weighted least-squares
# solve (inverse-variance, Poisson) yields the synthetic views:
#
#   xrf      combined fluorescence - scatter-corrected F-hat when the
#            scatter term is globally significant (F-test), else the
#            scatter-free weighted mean of G_d/q_d, which is quieter in
#            windows that carry no scatter (e.g. O Ka at high excitation)
#   scatter  S-hat          scatter view with the polarization modulation
#                           divided out
#   aniso    (S-F)/(S+F)    scatter-to-fluorescence contrast per pixel
#                           (reveals orientation/density structure)
#   sum      sum(G_d)       plain combination, no model (max signal, scatter
#                           included - reference for the unmixing)
#   mean     scatter-free   inverse-variance weighted mean of G_d/q_d -
#            weighted mean   the quietest fluorescence view, always
#
# Response weights (detector labels = identities, sgmcore.config):
#   q_d - fluorescence collection weights from the direct N-edge stack
#     measurement (EMPIRICAL_FLUORESCENCE_WEIGHTS 2026-10, rel. sdd1):
#     with these, all four detectors agree on the fluorescence scale to
#     ~14% on the measured stack (the joint C-edge-fit q values do not - they were
#     fitted on scatter-dominated windows, not fluorescence).
#   r_d - scatter response from the joint four-detector C-edge fit
#     (JOINT_FIT_WEIGHTS 2026-10, rel. sdd4); used for the scatter view
#     and the scatter-corrected fluorescence when scatter is significant.
# Both were fitted on current-placement (from 2026-07-01) data. Before that
# date the ideal geometry applies instead - isotropic fluorescence (q=1) and
# Thomson factors 1-(e.d)^2 for horizontal polarization, per the legacy
# placement of each label (see SDD_PLACEMENTS above).
COMPOSITE_COMPS = ("xrf", "scatter", "aniso", "sum", "mean")

_COMPOSITE_Q = {"sdd1": 1.0, "sdd2": 0.68, "sdd3": 1.0, "sdd4": 0.95}
_COMPOSITE_R = {"sdd1": 0.127, "sdd2": 0.392, "sdd3": 0.154, "sdd4": 1.0}
# 1 - (e_hat . d)^2, e_hat = x (horizontal polarization), for the legacy
# placement: sdd1 was above (1), sdd2 above-front (1), sdd3 beside/in-plane
# (0 - no Thomson scatter), sdd4 side-front (0.5).
_THOMSON_LEGACY = {"sdd1": 1.0, "sdd2": 1.0, "sdd3": 0.0, "sdd4": 0.5}
_COMPOSITE_VERSION = 3


def composite_weights(info: ScanInfo) -> tuple[dict, dict, str]:
    """(q, r, source) fluorescence/scatter response weights, by detector label."""
    if sdd_era(info.acquired or date.today()) == "current":
        return (dict(_COMPOSITE_Q), dict(_COMPOSITE_R),
                "N-edge fluorescence + joint-fit scatter weights (sgmcore 2026-10)")
    return ({d: 1.0 for d in _THOMSON_LEGACY}, dict(_THOMSON_LEGACY),
            "ideal Thomson geometry (pre-2026-07-01 placement)")


def _composite_unmix(grids: list[dict]) -> dict:
    """Per-pixel weighted least-squares unmixing of G_d = q_d F + r_d S.

    Returns {"xrf", "scatter", "aniso", "sum", "mean"} float64 arrays plus
    a scatter-significance test:

    - "mean":  scatter-free inverse-variance weighted mean of G_d/q_d
    - "xrf":   scatter-corrected F when the per-pixel scatter term is
               globally significant (F-test on d-chi2 vs 1 extra parameter
               per pixel), else the weighted mean (lower noise when the
               window carries no scatter, e.g. O Ka at high excitation)
    - "scatter"/"aniso": the unmixed S and the (S-F)/(S+F) contrast

    ``grids`` entries: {"q", "r", "grid"} with equal shapes.
    """
    shape = grids[0]["grid"].shape
    Sw = np.zeros(shape)          # sum w
    Sqq = np.zeros(shape)         # sum q^2 w
    Sqr = np.zeros(shape)         # sum q r w
    Srr = np.zeros(shape)         # sum r^2 w
    Sfq = np.zeros(shape)         # sum q w G
    Sfr = np.zeros(shape)         # sum r w G
    SG  = np.zeros(shape)         # sum w G^2
    Ssum = np.zeros(shape)        # sum G
    for g in grids:
        G = g["grid"]
        m = np.isfinite(G)
        Gz = np.where(m, G, 0.0)
        w = np.where(m, 1.0 / np.maximum(Gz, 1.0), 0.0)   # Poisson inverse var
        q, r = g["q"], g["r"]
        Sw += w
        Sqq += q * q * w
        Sqr += q * r * w
        Srr += r * r * w
        Sfq += q * w * Gz
        Sfr += r * w * Gz
        SG += w * Gz * Gz
        Ssum += Gz
    with np.errstate(invalid="ignore", divide="ignore"):
        # scatter-free model: F-bar = argmin sum w (G - q F)^2
        Fbar = np.where(Sqq > 0, Sfq / np.where(Sqq > 0, Sqq, 1.0), np.nan)
        chi0 = np.where(Sw > 0, SG - np.where(Sqq > 0, Sfq * Sfq /
                                              np.where(Sqq > 0, Sqq, 1.0), 0.0),
                        np.nan)
        # 2-parameter model: solve the 2x2 normal equations
        det = Sqq * Srr - Sqr * Sqr
        ok = (Sw > 0) & (np.abs(det) > 1e-9)
        F = np.where(ok, (Srr * Sfq - Sqr * Sfr) / np.where(ok, det, 1.0), np.nan)
        Sc = np.where(ok, (Sqq * Sfr - Sqr * Sfq) / np.where(ok, det, 1.0), np.nan)
        # chi2 of the 2-parameter fit: SG - b^T M^-1 b
        bfb = np.where(ok, (Srr * Sfq * Sfq - 2 * Sqr * Sfq * Sfr
                            + Sqq * Sfr * Sfr) / np.where(ok, det, 1.0), 0.0)
        chi1 = np.where(ok, SG - bfb, np.nan)
        # global F-test: does the per-pixel scatter term buy more than noise?
        # (one extra parameter per pixel; d-chi2 ~ chi2(1) per pixel under
        # the null, so mean d-chi2 < 2 means "scatter not resolved")
        dchi = np.where(np.isfinite(chi0) & np.isfinite(chi1), chi0 - chi1, np.nan)
        finite = np.isfinite(dchi)
        mean_dchi = float(np.mean(dchi[finite])) if finite.any() else 0.0
        significant = bool(mean_dchi >= 2.0)
        # degenerate (one detector, or q/r proportional): scatter cannot be
        # separated - fall back to the scatter-free estimate
        one = (Sw > 0) & ~ok
        F = np.where(one, Fbar, F)
        chi1 = np.where(one, chi0, chi1)
        significant = significant and bool(len(grids) > 1)
        Fc = np.maximum(Fbar if not significant else F, 0.0)
        Fbar_c = np.maximum(Fbar, 0.0)
        # contrast only meaningful where the scatter component is positive;
        # with Sc, Fc >= 0 the ratio then lies in [-1, 1] by construction
        safe = (Sc > 0) & (Sc + Fbar_c > 1e-6)
        A = np.where(safe, (np.nan_to_num(Sc) - Fbar_c) /
                     np.where(safe, Sc + Fbar_c, 1.0), np.nan)
    return {"xrf": Fc, "scatter": Sc, "aniso": A, "mean": Fbar_c,
            "sum": np.where(Sw > 0, Ssum, np.nan),
            "scatter_test": {"mean_dchi2": mean_dchi,
                             "significant": significant}}


def _combine_amp_grids(grids: list, qs: list) -> np.ndarray:
    """Combine per-detector amplitude grids onto one common fluorescence
    scale. Each detector measures A_d ~= q_d * F (q_d = its collection
    efficiency), so A_d/q_d estimates the same underlying signal for every
    detector; with Poisson-like variance the optimal combination sums the
    amplitudes over the detectors that have data at a pixel and divides by
    the summed collection efficiency: F_hat = sum_d A_d / sum_d q_d.
    Pixels no detector contributed to stay NaN."""
    shape = grids[0].shape
    for g in grids:
        if tuple(np.shape(g)) != tuple(shape):
            raise UnsupportedScan(
                "detector rasters disagree on the grid shape - this "
                "scan's detector streams cannot be combined on one frame")
    num = np.zeros(shape)
    den = np.zeros(shape)
    for g, q in zip(grids, qs):
        m = np.isfinite(g)
        num[m] += g[m]
        den[m] += q
    out = np.full(shape, np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


# --------------------------------------------------------------------------- #
# "SDD composite" views: combine per-detector maps into one
# --------------------------------------------------------------------------- #
# The map window's composite detector offers four ways to merge the
# detectors' rasters (the old fluorescence/scatter unmix views stay in the
# API but left the UI):
#
#   sum      raw counts summed over the detectors
#   normsum  each detector min-max normalised over all valid pixels
#            (dimmest 0, brightest 1), then summed
#   max      per pixel, the detector with the most raw counts
#   normmax  each detector normalised 0-1, then the most intense one per pixel
#
# A pixel no detector has data for stays NaN (transparent) in every view.
COMPOSITE_VIEWS = ("sum", "normsum", "max", "normmax")


def _minmax_norm_stack(stack: np.ndarray) -> np.ndarray:
    """Min-max normalise each detector slice to 0-1 over its valid pixels
    (1 = brightest pixel, 0 = dimmest). NaN pixels stay NaN; a detector with
    no variation contributes nothing (all valid pixels 0)."""
    out = np.full(stack.shape, np.nan)
    for i in range(stack.shape[0]):
        g = stack[i]
        fin = np.isfinite(g)
        if not fin.any():
            continue
        lo = float(g[fin].min())
        hi = float(g[fin].max())
        if hi > lo:
            out[i][fin] = (g[fin] - lo) / (hi - lo)
        # else: constant detector -> stays 0 (no contrast to contribute)
    return out


def combine_view_grids(grids: list, view: str) -> np.ndarray:
    """Combine per-detector grids (same shape) into one map with one of the
    COMPOSITE_VIEWS. Pure numpy; NaN pixels survive as NaN."""
    if view not in COMPOSITE_VIEWS:
        raise UnsupportedScan(
            f"composite view must be one of {COMPOSITE_VIEWS}")
    if not grids:
        raise UnsupportedScan("no grids to combine")
    shapes = {tuple(np.asarray(g).shape) for g in grids}
    if len(shapes) != 1:
        raise UnsupportedScan(
            "detector rasters disagree on the grid shape - this scan's "
            "detector streams cannot be combined on one frame")
    stack = np.stack([np.asarray(g, dtype=np.float64) for g in grids])
    allnan = ~np.isfinite(stack).any(axis=0)
    if view == "sum":
        out = np.nansum(stack, axis=0)
    elif view == "normsum":
        out = np.nansum(_minmax_norm_stack(stack), axis=0)
    elif view == "max":
        # -inf fill so nanargmax never sees an all-NaN slice; the take keeps
        # NaN where every detector was NaN
        filled = np.where(np.isfinite(stack), stack, -np.inf)
        idx = np.argmax(filled, axis=0)
        out = np.take_along_axis(stack, idx[None, ...], axis=0)[0]
    else:  # normmax
        normed = _minmax_norm_stack(stack)
        filled = np.where(np.isfinite(normed), normed, -np.inf)
        out = np.max(filled, axis=0)
        out[~np.isfinite(out)] = np.nan
    out[allnan] = np.nan
    return out


def get_composite_map(info: ScanInfo, ev: float | None = None,
                      xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                      map_roi: tuple | None = None, bins: int = 256,
                      bg: int = 6, shift: bool = False,
                      fractional: bool = False,
                      comp: str = "xrf",
                      shift_offset: float = 0.0,
                      slip: float = 0.0,
                      baseline_n: int = 0) -> dict:
    """Synthetic map combining every SDD's view of the sample.

    Each detector contributes its own ROI-summed raster (own calibration
    channels, own stream-shift correction, own electronic baseline when
    ``baseline_n`` > 0); the rasters are unmixed per display pixel into
    fluorescence and scatter components (see the composite section
    comment). ``comp`` selects the view: xrf | scatter | aniso | sum
    (COMPOSITE_COMPS).
    """
    if comp not in COMPOSITE_COMPS:
        raise UnsupportedScan(
            f"composite component must be one of {COMPOSITE_COMPS}")
    x, y = get_xy(info)
    cal = calibration_for(info)
    sdds = [d for d in info.detectors if d.startswith("sdd")]
    if not sdds:
        raise UnsupportedScan("no sdd detectors to combine")
    q_w, r_w, w_src = composite_weights(info)

    if ev is None:
        probe, ev = info.path, None
    else:
        ev_dirs = _ev_dirs(info.path)
        dirname = ev_dirs.get(ev)
        if dirname is None:
            if not info.completed_energies:
                raise UnsupportedScan("no detector data for this energy")
            ev = min(info.completed_energies, key=lambda e: abs(e - ev))
            dirname = ev_dirs[ev]
        probe = os.path.join(info.path, dirname)
    det_files = _detector_files(probe)

    mask = None
    if map_roi and len(x):
        mask = ((x >= map_roi[0]) & (x <= map_roi[1]) &
                (y >= map_roi[2]) & (y <= map_roi[3]))
    # one raster for the whole family: an interrupted scan can leave a
    # detector's stream shorter than the coordinate stream, and the
    # unmix needs equal shapes - its per-pixel NaN handling then covers
    # the unrecorded tail with the detectors that did record it
    geo = _shared_grid_geometry(x, y, bins, info.step_mm, mask)

    grids, det_info, shifts = [], [], {}
    extent = [0, 1, 0, 1]
    for det in sdds:
        fpath = det_files.get(det)
        if fpath is None:
            continue
        arr = read_bin(fpath, SDD_PIXELS)
        if arr is None:
            continue
        c = cal.get(det, {})
        ch = ev_roi_channels(c["profile"], *xrf_roi) \
            if c.get("profile") is not None else DEFAULT_CHANNEL_ROI
        z = roi_sum(arr, *ch, bg=bg, baseline_n=baseline_n)
        if shift:
            # resample the value stream (the estimator reuses the bin just
            # read; positions and hit counts stay put); a stack's composite
            # map at ev corrects with that energy's own measured lag
            z, shifts[det] = _shift_apply(info, det, z, fractional,
                                          shift_offset, slip, ev=ev)
        # free the raw spectrum promptly: composite only needs the ROI sums
        global _bin_cache_bytes
        with _lock:
            old = _bin_cache.pop(fpath, None)
            if old is not None:
                _bin_cache_bytes -= old[2].nbytes
        del arr
        if mask is not None:
            z = np.where(mask[:len(z)], z, np.nan)
        grid, ext = make_grid(x, y, z, bins, step=info.step_mm, geo=geo)
        extent = ext
        grids.append({"q": q_w.get(det, 1.0), "r": r_w.get(det, 0.0),
                      "grid": grid.astype(np.float64)})
        det_info.append({"det": det, "era": c.get("era"),
                         "q": q_w.get(det, 1.0), "r": r_w.get(det, 0.0),
                         "channels": list(ch)})

    if not grids:
        raise UnsupportedScan("no readable detector data to combine")

    comps = _composite_unmix(grids)
    grid = comps[comp]
    grid = _mark_empty(grid, x, y, extent,
                       np.isfinite(x) & np.isfinite(y))
    meta = {"comp": comp, "components": list(COMPOSITE_COMPS),
            "detectors": det_info, "weights": {"q": q_w, "r": r_w},
            "weight_source": w_src, "version": _COMPOSITE_VERSION,
            "n_detectors": len(grids),
            "scatter_test": comps["scatter_test"]}
    return {"grid": grid, "extent": extent, "energy": ev,
            "detector": "composite", "xrf_roi": list(xrf_roi),
            "composite": meta, "shift": shifts,
            "n_points": int(np.isfinite(x).sum())}


def get_composite_summary(info: ScanInfo, view: str = "sum",
                          xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                          energy_roi: tuple[float, float] | None = None,
                          map_roi: tuple | None = None, bins: int = 256,
                          bg: int = 0, shift: bool = False,
                          fractional: bool = False,
                          shift_offset: float = 0.0,
                          slip: float = 0.0,
                          baseline_n: int = 0) -> dict:
    """SDD composite ROI map over the excitation-energy window (stacks):
    every SDD's window-integrated raster (get_xas summary, same cache) is
    combined with one of the COMPOSITE_VIEWS. ``shift`` applies the
    stream-shift correction to every SDD's integrated raster before the
    combination - each detector carries its own scan-wide estimate.
    ``baseline_n`` > 0 applies the electronic baseline correction inside
    the summed rasters (get_xas)."""
    sdds = [d for d in info.detectors if d.startswith("sdd")]
    res = get_xas(info, xrf_roi=xrf_roi, energy_roi=energy_roi,
                  map_roi=map_roi, bins=bins, bg=bg,
                  shift_dets=sdds if shift else None,
                  fractional=fractional, shift_offset=shift_offset,
                  slip=slip, baseline_n=baseline_n)
    grids, extent = [], None
    for d in sdds:
        hit = res.get("_grids", {}).get(d)
        if hit is None:
            continue
        grids.append(hit[0])
        extent = hit[1]
    if not grids:
        raise UnsupportedScan("no sdd summary data in this window")
    grid = combine_view_grids(grids, view)
    meta = {"comp": view, "view": view, "detectors": sdds,
            "n_detectors": len(grids)}
    return {"grid": grid, "extent": extent, "view": view, "energy": None,
            "detector": "composite", "xrf_roi": list(xrf_roi),
            "composite": meta, "n_points": res["n_points"],
            "shift": res.get("shift")}


def get_composite_view_map(info: ScanInfo, view: str = "sum",
                           xrf_roi: tuple[float, float] = DEFAULT_XRF_ROI,
                           map_roi: tuple | None = None, bins: int = 256,
                           bg: int = 6, shift: bool = False,
                           fractional: bool = False,
                           ev: float | None = None,
                           shift_offset: float = 0.0,
                           slip: float = 0.0,
                           baseline_n: int = 0) -> dict:
    """SDD composite map for flat scans: every detector's ROI raster (its
    own calibrated channels, own stream-shift correction, own electronic
    baseline when ``baseline_n`` > 0 - the get_composite_map loop without
    the fluorescence/scatter unmixing) combined with one of the
    COMPOSITE_VIEWS."""
    if view not in COMPOSITE_VIEWS:
        raise UnsupportedScan(
            f"composite view must be one of {COMPOSITE_VIEWS}")
    x, y = get_xy(info)
    cal = calibration_for(info)
    sdds = [d for d in info.detectors if d.startswith("sdd")]
    if not sdds:
        raise UnsupportedScan("no sdd detectors to combine")

    if ev is None:
        probe, ev = info.path, None
    else:
        ev_dirs = _ev_dirs(info.path)
        dirname = ev_dirs.get(ev)
        if dirname is None:
            if not info.completed_energies:
                raise UnsupportedScan("no detector data for this energy")
            ev = min(info.completed_energies, key=lambda e: abs(e - ev))
            dirname = ev_dirs[ev]
        probe = os.path.join(info.path, dirname)
    det_files = _detector_files(probe)

    mask = None
    if map_roi and len(x):
        mask = ((x >= map_roi[0]) & (x <= map_roi[1]) &
                (y >= map_roi[2]) & (y <= map_roi[3]))
    # one raster for the whole family (the unmix sibling's rationale:
    # truncated detector streams must not desynchronise the shapes)
    geo = _shared_grid_geometry(x, y, bins, info.step_mm, mask)

    grids, extent, det_info, shifts = [], [0, 1, 0, 1], [], {}
    for det in sdds:
        fpath = det_files.get(det)
        if fpath is None:
            continue
        arr = read_bin(fpath, SDD_PIXELS)
        if arr is None:
            continue
        c = cal.get(det, {})
        ch = ev_roi_channels(c["profile"], *xrf_roi) \
            if c.get("profile") is not None else DEFAULT_CHANNEL_ROI
        z = roi_sum(arr, *ch, bg=bg, baseline_n=baseline_n)
        del arr
        if shift:
            z, shifts[det] = _shift_apply(info, det, z, fractional,
                                          shift_offset, slip, ev=ev)
        if mask is not None:
            z = np.where(mask[:len(z)], z, np.nan)
        grid, ext = make_grid(x, y, z, bins, step=info.step_mm, geo=geo)
        extent = ext
        grids.append(np.asarray(grid, dtype=np.float64))
        det_info.append({"det": det, "era": c.get("era"),
                         "channels": list(ch)})
    if not grids:
        raise UnsupportedScan("no readable detector data to combine")
    grid = combine_view_grids(grids, view)
    grid = _mark_empty(grid, x, y, extent,
                       np.isfinite(x) & np.isfinite(y))
    meta = {"comp": view, "view": view, "detectors": det_info,
            "n_detectors": len(grids)}
    return {"grid": grid, "extent": extent, "energy": ev,
            "detector": "composite", "xrf_roi": list(xrf_roi),
            "composite": meta, "shift": shifts,
            "n_points": int(np.isfinite(x).sum())}


def get_mcc_map(info: ScanInfo, ch: int, map_roi: tuple | None = None,
                bins: int = 256) -> dict:
    """Per-pixel map of one MCC frame channel (flat scans: the scan's own
    mcc_flyer csv; stacks integrate the window through get_xas instead).

    MCC channels are beam-monitor frames, not energy-resolved detectors:
    the pixel value is the channel's frame count summed over the excitation
    energies, with no XRF window and no background subtraction."""
    if not 0 <= ch < MCC_N_CH:
        raise UnsupportedScan(f"MCC channel {ch} out of range")
    x, y = get_xy(info)
    mcc = parse_mcc(info.path, len(x))
    if mcc is None or not mcc["is_map"]:
        # flat scans whose frames live in a single energy directory
        if mcc is None and len(info.completed_energies) == 1:
            ev_dirs = _ev_dirs(info.path)
            mcc = parse_mcc(
                os.path.join(info.path, ev_dirs[info.completed_energies[0]]),
                len(x))
        if mcc is None or not mcc["is_map"]:
            raise UnsupportedScan("no MCC map data for this scan")
    z = np.asarray(mcc["cols"][ch], dtype=np.float64)
    if map_roi and len(x):
        mask = ((x >= map_roi[0]) & (x <= map_roi[1]) &
                (y >= map_roi[2]) & (y <= map_roi[3]))
        z = np.where(mask[:len(z)], z, np.nan)
        grid, extent = make_grid(x, y, z, bins, step=info.step_mm)
    else:
        grid, extent = make_grid(x, y, z, bins, step=info.step_mm)
        grid = _mark_empty(grid, x, y, extent, np.isfinite(x) & np.isfinite(y))
    return {"grid": grid, "extent": extent, "channel": ch,
            "detector": f"mcc{ch}",
            "n_points": int(np.isfinite(z).sum())}


# --------------------------------------------------------------------------- #
# per-pixel line fits (non-negative unmixing, sgmxrf-style design matrix)
# --------------------------------------------------------------------------- #

# Line set matching sgmxrf.analysis.CEREAL_LINES plus the pile-up model;
# duplicated here so sgmviewer stays standalone (sgmcore-only imports).
# V_La/Cr_La deliberately excluded: at ~11 eV/ch they straddle O Ka and the
# unconstrained amplitudes cancel (measured on a commissioning cereal stack).
FIT_LINES = ["C_Ka", "N_Ka", "O_Ka", "Mn_La", "Fe_La", "Ni_La", "Cu_La", "Zn_La",
             "Ca_La", "Na_Ka", "Mg_Ka", "Al_Ka", "Si_Ka", "P_Ka", "S_Ka"]

_FIT_CACHE: dict = {}
_FIT_LOCK = threading.Lock()
_FIT_MAX = 4


def _excitation_ev(info, ev):
    """Excitation energy for the design matrix: the resolved energy, or for
    flat maps parsed from the scan name (e.g. '..._map_1320eV_HR')."""
    if ev is not None:
        return float(ev)
    if len(info.completed_energies) == 1:
        return float(info.completed_energies[0])
    m = re.search(r"(\d+(?:\.\d+)?)\s*eV", info.scan_name or "")
    if not m:  # surveys carry the energy in the file name, not the scan name
        m = re.search(r"(\d+(?:\.\d+)?)\s*eV", os.path.basename(info.h5_file or ""))
    if m:
        return float(m.group(1))
    raise UnsupportedScan("cannot determine excitation energy")


def _resolve_probe(info, ev):
    """Mirror get_single_map's energy resolution -> (map_dir, ev_used)."""
    if ev is None:
        return info.path, None
    ev_dirs = _ev_dirs(info.path)
    if ev not in ev_dirs:
        if not info.completed_energies:
            raise UnsupportedScan("no detector data for this energy")
        ev = min(info.completed_energies, key=lambda e: abs(e - ev))
    return os.path.join(info.path, ev_dirs[ev]), ev


FIT_FEATURE_TOKENS = ("ELASTIC", "BACKGROUND", "NOISE", "PILEUP")
DEFAULT_FIT_CONFIG = tuple(FIT_LINES) + FIT_FEATURE_TOKENS


def _normalize_lines(lines):
    """Validate/normalize a fit-configuration selection to a stable tuple.

    The selection may contain emission-line names (sgmcore.xrf.LINES keys) and
    feature tokens: ELASTIC, NOISE, BACKGROUND. Only selected items are
    included in the fit model. The tuple is sorted: the selection arrives
    from the browser in catalog order and from the backend default in
    FIT_LINES order, and both must hash to the same cache key (and build the
    design matrix in the same column order) for the same set of items.
    """
    if lines is None:
        return tuple(sorted(DEFAULT_FIT_CONFIG))
    if isinstance(lines, str):
        lines = [x for x in lines.split(",") if x.strip()]
    try:
        from sgmcore.xrf import LINES as _ALL
        allowed_lines = set(_ALL.keys())
    except Exception:
        allowed_lines = set(FIT_LINES)
    allowed = allowed_lines | set(FIT_FEATURE_TOKENS)
    out = []
    seen = set()
    for nm in lines:
        nm = str(nm).strip()
        if nm in allowed and nm not in seen:
            seen.add(nm); out.append(nm)
    # never return completely empty; keep at least background+noise so solver is sane
    if not out:
        return tuple(sorted(DEFAULT_FIT_CONFIG))
    out.sort()
    return tuple(out)


def _fit_key(info, det, ev, lines=None):
    mt = os.path.getmtime(info.h5_file) if info.h5_file else 0
    lk = ",".join(_normalize_lines(lines))
    return _grid_key(info.path, det, ev, mt, lk)


def _active_set_errors(fit, design, y, floor: float, lo: int, hi: int) -> dict:
    """1-sigma amplitude errors from the weighted normal matrix of the
    active (nonzero) set, inflated by model misfit (the sgmxrf.spectrum
    .fit_with_errors recipe, inlined to stay sgmcore-only)."""
    active = [i for i, a in enumerate(fit.amplitudes) if a > 0]
    errs: dict = {}
    if active:
        w = 1.0 / np.sqrt(np.clip(y, 1.0, None) + (floor * y) ** 2)
        aa = np.column_stack(
            [design[fit.names[i]] for i in active])[lo:hi] * w[lo:hi, None]
        cov = np.linalg.pinv(aa.T @ aa) * max(fit.reduced_chi2, 1.0)
        for i, v in zip(active, np.sqrt(np.clip(np.diag(cov), 0, None))):
            errs[fit.names[i]] = float(v)
    return errs


# --------------------------------------------------------------------------- #
# initial element guess
#
# A sample can be anything, so the fit configuration must not assume a sample
# type: when a dataset opens, the client asks which emission lines are
# present. Each excitation energy's pixel-summed spectra of every SDD are
# fitted with the full line library (plus elastic / background / noise /
# pile-up columns), and a line is kept only when several detectors agree on
# it. Element lines appear at the same energy in all four detectors - only
# their amplitudes differ, with efficiency and geometry - whereas elastic
# scatter, pile-up and background artifacts are detector-specific in
# amplitude and shape, so cross-detector coincidence is what separates real
# element peaks from artifacts. Per energy the elastic peaks of that energy
# are modelled exactly (stacks: up to GUESS_MAX_ENERGIES completed energies,
# evenly spaced, are sampled).
# --------------------------------------------------------------------------- #

GUESS_Z = 3.0            # per (energy, detector) significance (amplitude / 1-sigma)
GUESS_MIN_DETS = 2       # detectors that must agree on a line at one energy
GUESS_MIN_ENERGIES = 2   # energies confirming a line on larger stacks
GUESS_MAX_ENERGIES = 16  # stack energy budget (evenly spaced sample)
#: minimum peak significance (sigma above the SNIP continuum) for the
#: per-peak report (sgmcore.xrf_peaks); lower than the guess threshold so the
#: report shows weak peaks too - they are labelled, not forced into a fit
PEAK_MIN_SIGMA = 4.0

# V_La/Cr_La straddle O_Ka at this detector's energy resolution (measured:
# a full-library NNLS moves the whole ~38M-count O_Ka amplitude onto
# V_La, and O_Ka then reads as absent). They stay in the fit-configuration
# catalog for manual selection, but the automatic guess never proposes them
# and - just as important - never *fits* them: a degenerate column left in
# the model steals O_Ka's significance (measured on sdd1: O_Ka amp
# drops to 0 with V_La at 110K in the library).
GUESS_EXCLUDE = ("V_La", "Cr_La")

_GUESS_CACHE: dict = {}


def _guess_energies(info):
    """Excitation energies the guess analyses: the single one for maps /
    surveys; up to GUESS_MAX_ENERGIES evenly spaced completed energies for
    stacks (first and last always included)."""
    if info.kind != "stack":
        return [_excitation_ev(info, None)]
    es = list(info.completed_energies or [])
    if not es:
        return []
    if len(es) <= GUESS_MAX_ENERGIES:
        return es
    idx = np.linspace(0, len(es) - 1, GUESS_MAX_ENERGIES).round().astype(int)
    return [es[i] for i in dict.fromkeys(idx.tolist())]


def _guess_spectrum(info, det, ev):
    """Pixel-summed spectrum of one detector at one excitation energy."""
    if getattr(info, "source", "gen3") == "nxs":
        # gen1/2 (GEN12_PLAN.md G1): single-spot file, one 256-ch spectrum
        # per point - "the spectrum at ev" is the row whose measured en is
        # nearest (the axis jitters, so never an index arithmetic)
        from .nxsstack import NxsStack, NxsStackError
        try:
            stack = NxsStack(info.path)
        except NxsStackError:
            return None
        with stack:
            n = stack.n_points
            if n < 1 or det not in stack.detectors:
                return None
            en = stack.en
            if ev is None:
                i = n // 2
            elif en is not None and len(en):
                i = int(np.argmin(np.abs(en - float(ev))))
            else:
                i = min(max(int(round(float(ev))), 0), n - 1)
            arr = stack.read_det(det, i, i + 1)
            if arr is None or not len(arr):
                return None
            return np.asarray(arr[0], dtype=np.float64)
    if info.kind == "stack":
        got = _stack_window_spectrum(info, det, (ev, ev))
        return got[0] if got is not None else None
    try:
        probe, ev_used = _resolve_probe(info, ev)
    except UnsupportedScan:
        # flat map: no eV directories, detector files sit at the root
        probe, ev_used = _resolve_probe(info, None)
    det_files = _detector_files(probe)
    if det not in det_files:
        return None
    arr = read_bin(det_files[det], SDD_PIXELS)
    if arr is None:
        return None
    return arr.sum(axis=0, dtype=np.float64)


def guess_elements(info, z_min: float = GUESS_Z,
                   min_dets: int = GUESS_MIN_DETS) -> dict:
    """Initial guess of the emission lines present (see the block comment
    above). Cached per scan; the client uses it to seed the fit
    configuration's initial selection."""
    from sgmcore.xrf import (LINES as _ALL_LINES, PILEUP_LINES as _PU,
                             ELASTIC_PILEUP as _PUE, fit_spectrum)
    cand = [nm for nm in _ALL_LINES if nm not in GUESS_EXCLUDE]
    sdds = [d for d in info.detectors if d.startswith("sdd")]
    evs = _guess_energies(info)
    if not sdds or not evs:
        raise UnsupportedScan("no sdd detectors or energies to analyse")
    key = _fit_key(info, "guess", None)
    with _FIT_LOCK:
        if key in _GUESS_CACHE:
            return _GUESS_CACHE[key]
    # votes[line][energy] = number of detectors seeing the line there
    votes = {nm: {} for nm in cand}
    best_z = {nm: {} for nm in cand}                # line -> det -> best z
    per_det = {}
    for ev in evs:
        for det in sdds:
            spec = _guess_spectrum(info, det, ev)
            if spec is None:
                continue
            prof = calibration_for(info)[det]["profile"]
            fit, design = fit_spectrum(spec, ev, prof,
                                       cand + list(_PU) + list(_PUE),
                                       orders=(1, 2, 3, 4, 5),
                                       background=True, noise=True, floor=0.02)
            errs = _active_set_errors(fit, design, spec, 0.02,
                                      prof.threshold_ch, len(spec))
            zmap = {}
            for i, nm in enumerate(fit.names):
                a = float(fit.amplitudes[i])
                e = errs.get(nm)
                if a > 0 and e:
                    zmap[nm] = a / e
            per_det.setdefault(det, []).append(ev)
            for nm in cand:
                z = zmap.get(nm, 0.0)
                if z >= z_min:
                    votes[nm][ev] = votes[nm].get(ev, 0) + 1
                if z > best_z[nm].get(det, -1.0):
                    best_z[nm][det] = z
    # Tiny stacks (few-energy resonance scans) carry signal that legitimately
    # varies across energies, so one confirmed energy suffices there; on
    # larger stacks a second confirming energy guards against artifacts.
    n_needed = 1 if len(evs) < 4 else GUESS_MIN_ENERGIES
    lines = []
    for nm in cand:
        ev_l = _ALL_LINES[nm]
        n_seen = sum(1 for c in votes[nm].values() if c >= min_dets)
        if n_seen >= n_needed:
            lines.append({"line": nm, "energy": ev_l,
                          "energies": n_seen, "n_energies": len(evs),
                          "z": {d: round(z, 1)
                                for d, z in best_z[nm].items()}})
    out = {"lines": lines,
           "elements": sorted({r["line"].split("_")[0] for r in lines}),
           "detectors": [d for d in sdds if d in per_det],
           "n_energies": len(evs), "z_min": z_min, "min_detectors": min_dets,
           "min_energies": n_needed}
    with _FIT_LOCK:
        _GUESS_CACHE[key] = out
    return out


def peak_report(info, det=None, ev=None, min_sigma: float = PEAK_MIN_SIGMA):
    """Per-peak element assignment for one (detector, excitation) spectrum.

    This is the peak-search engine (``sgmcore.xrf_peaks``) run on a single
    pixel-summed spectrum: it finds every significant peak above the SNIP
    continuum and assigns each one to an element line, to elastic/Compton
    scatter, or lists it explicitly as unassigned - no peak is silently
    dropped. Unlike :func:`guess_elements` (which needs several detectors to
    agree before proposing a line) this shows what *one* detector sees, which
    is what the calibration diagnostics and the fit window build on.

    ``det``/``ev`` default to the detector seeing the most counts and to the
    scan's excitation energy (middle completed energy for a stack).
    """
    try:
        from sgmcore import xrf_peaks
    except ImportError as exc:  # pragma: no cover
        raise UnsupportedScan("sgmcore.xrf_peaks unavailable") from exc
    sdds = [d for d in info.detectors if d.startswith("sdd")]
    if not sdds:
        raise UnsupportedScan("no sdd detectors to analyse")
    if getattr(info, "source", "gen3") == "nxs" and info.kind != "stack":
        # G2: a cmesh fly-raster has no excitation axis, and the peak
        # assignment places elastic scatter at *an* excitation energy -
        # there is none to anchor to (the raster sum would smear it).
        raise UnsupportedScan(
            "peak reports need an excitation energy; a cmesh fly-raster "
            "has none - its product is the map view")
    if ev is None:
        if info.kind == "stack":
            es = list(info.completed_energies or [])
            ev = es[len(es) // 2] if es else _excitation_ev(info, None)
        else:
            ev = _excitation_ev(info, None)
    ev = float(ev)
    # gen1/2 (GEN12_PLAN.md G1): the file's own nominal emission axis when
    # it carries one, so peak assignment rides the same energy scale as the
    # served spectra; a no-op for gen3
    cal = _nxs_calibration(info)
    if det is None or det not in sdds:
        # default: the detector seeing the most counts above threshold
        best, best_sum = None, -1.0
        for d in sdds:
            sp = _guess_spectrum(info, d, ev)
            if sp is None:
                continue
            lo = cal[d]["profile"].threshold_ch
            s = float(np.sum(np.asarray(sp)[lo:]))
            if s > best_sum:
                best, best_sum = d, s
        det = best or sdds[0]
    spec = _guess_spectrum(info, det, ev)
    if spec is None:
        raise UnsupportedScan(f"no spectrum for {det} at {round(ev, 2)} eV")
    prof = cal[det]["profile"]
    if not hasattr(prof, "line_shape"):
        raise UnsupportedScan(
            f"{det} has no detector line-shape model (uncalibrated era); "
            "peak assignment needs a characterized profile")
    two_theta = None
    for rec in sdd_geometry(info):
        if rec.get("det") == det:
            two_theta = rec.get("two_theta_deg")
            break
    assignment = xrf_peaks.assign_peaks(
        spec, ev, prof, two_theta_deg=two_theta,
        exclude_lines=GUESS_EXCLUDE, min_sigma=min_sigma)
    out = xrf_peaks.assignment_to_json(assignment, ev)
    out["detector"] = det
    out["two_theta_deg"] = two_theta
    return out


def calibration_report(info, ev=None, min_sigma: float = PEAK_MIN_SIGMA):
    """Cross-detector energy-calibration diagnostics (Phase D).

    Every SDD views the same sample, so the element lines Phase C assigns must
    land at the same energy in all of them. This runs the per-detector peak
    assignment, compares the shared element lines across detectors, and fits a
    weighted linear gain/offset per detector from its assigned lines. It only
    *proposes*: the result is a report (residuals, proposed gain/offset,
    confidence, state) that the user must accept explicitly; nothing here is
    written to scan data or the stored calibration.

    The detector in the polarization plane (Thomson factor ~0) never sees
    elastic peaks; it is flagged scatter-free and is calibrated from element
    lines only, so it is never penalised for missing elastic peaks.
    """
    try:
        from sgmcore import calibcheck
    except ImportError as exc:  # pragma: no cover
        raise UnsupportedScan("sgmcore.calibcheck unavailable") from exc
    sdds = [d for d in info.detectors if d.startswith("sdd")]
    if not sdds:
        raise UnsupportedScan("no sdd detectors to analyse")
    cal = calibration_for(info)
    per_det_lines: dict[str, dict[str, float]] = {}
    per_det: dict[str, dict] = {}
    gains: dict[str, float] = {}
    for det in sdds:
        try:
            pr = peak_report(info, det=det, ev=ev, min_sigma=min_sigma)
        except UnsupportedScan:
            continue  # a detector with no spectrum / uncalibrated era: skipped
        prof = cal[det]["profile"]
        gains[det] = float(prof.gain_ev_per_ch)
        lines_meas: dict[str, float] = {}
        sig_meas: dict[str, float] = {}
        scatter_meas: dict[str, dict] = {}   # name -> {energy, sigma}, strongest
        points = []
        point_lines = []          # parallel to points: the line name each fits
        for p in pr["peaks"]:
            if p["role"] == "scatter" and p["assigned"]:
                # elastic/Compton peaks are *evidence*, not calibration
                # anchors: collected for the phase-F peak-agreement view (they
                # must appear only in the detectors whose geometry sees them)
                prev = scatter_meas.get(p["assigned"])
                if prev is None or p["sigma"] > prev["sigma"]:
                    scatter_meas[p["assigned"]] = {
                        "energy": float(p["energy"]),
                        "sigma": float(p["sigma"])}
                continue
            if p["role"] != "line" or not p["assigned"]:
                continue
            true_ev = _XRF_LINES.get(p["assigned"])
            if true_ev is None:
                continue  # line not in the library: no true energy to calibrate on
            # several peaks can carry the same line name (pile-up, tails, noise
            # bumps); only the most significant one represents the line's
            # measured energy, so keep it and let the weaker ones pass
            if p["assigned"] not in sig_meas or p["sigma"] > sig_meas[p["assigned"]]:
                lines_meas[p["assigned"]] = p["energy"]
                sig_meas[p["assigned"]] = p["sigma"]
            # x-coordinate: the interpolated peak energy mapped back through
            # this detector's calibration recovers the sub-channel vertex
            # (energy = gain*(ch+shift)+offset), removing the ~5 eV
            # quantisation of the integer channel from the fit. The shift
            # comes from the data (parabolic vertex), so this is not circular
            # even when the stored calibration is the thing being checked.
            frac_ch = (float(p["energy"]) - float(prof.offset_ev)) / gains[det]
            # the third element is the point's energy uncertainty, so the fit
            # weights by 1/unc^2: a centroid is pinned to ~gain/snr eV, hence
            # weight ~ snr^2 - the significant peaks dominate, the noise bumps
            # that happen to borrow a line name do not
            unc = gains[det] / max(float(p["sigma"]), 1.0)
            points.append((float(true_ev), frac_ch, unc))
            point_lines.append(p["assigned"])
        per_det_lines[det] = lines_meas
        fit = calibcheck.weighted_linear_calibration(points)
        # tag each residual with its line name so the UI can label them. The
        # fit keeps the input order (every unc is > 0, so weighted_linear_
        # calibration drops nothing), point_lines[i] matches residuals[i].
        for res, nm in zip(fit.get("residuals", []), point_lines):
            res["line"] = nm
        per_det[det] = {"calibration": fit,
                        "confidence": calibcheck.fit_confidence(fit),
                        "current_gain": float(prof.gain_ev_per_ch),
                        "current_offset": float(prof.offset_ev),
                        "scatter": scatter_meas}
    shared = calibcheck.shared_lines(per_det_lines)
    missing = calibcheck.missing_lines(per_det_lines, shared)
    geo = sdd_geometry(info)
    # the SGM polarization is a known beamline property (linear-horizontal);
    # the engine keeps an explicit unknown branch for scans that lack it
    scatter_free, pol_known = calibcheck.scatter_free_dets(geo, True)
    detectors = []
    for det in sdds:
        if det not in per_det:
            continue
        state, why = calibcheck.detector_state(
            det, per_det_lines, shared, missing, scatter_free, gains)
        rec = {"det": det, "state": state, "why": why,
               "scatter_free": det in scatter_free,
               "missing": missing.get(det, []),
               "n_lines": len(per_det_lines.get(det, {}))}
        rec.update(per_det[det])
        detectors.append(rec)
    return {"detectors": detectors, "shared_lines": shared,
            "polarization_known": pol_known,
            "scatter_free": sorted(scatter_free)}


def determination_ev(info) -> float | None:
    """The excitation energy an automatic determination runs at.

    Mirrors :func:`peak_report`'s own resolution so the energy recorded in
    the report is the one actually used: the scan's excitation when it
    carries one, the middle completed energy for a stack, otherwise the
    name-parsed energy (:func:`_excitation_ev`). None when nothing resolves
    - callers must then pass an explicit energy rather than guess.
    """
    if info.excitation is not None and np.isfinite(info.excitation):
        return float(info.excitation)
    if info.kind == "stack":
        es = list(info.completed_energies or [])
        if es:
            return float(es[len(es) // 2])
    try:
        return float(_excitation_ev(info, None))
    except UnsupportedScan:
        return None


def calibration_evidence(info, ev=None):
    """Per-detector phase G calibration evidence (:mod:`sgmcore.calibevidence`).

    The input is the peak engine's **raw, ID-free peak list**
    (:func:`sgmcore.xrf_peaks.find_peaks`): every significant peak at its
    observed sub-channel position, with no line identity. This is what the
    two-stage registration consumes - and it has to be the *observed*
    positions. The old NNLS filter reported a component at
    ``profile.channel_of(line)``, the channel the *stored* calibration
    predicts for that line, so a detector stored tens of eV off was
    invisible to it: its components always landed back on the tabulated
    energies under the wrong prior (the stored-error failure mode the
    two-stage :func:`~sgmcore.calibevidence.align` exists to recover). Raw
    peaks sit at the true positions, so stage 1 can pull a bad detector
    back into coincidence. Artifact robustness no longer needs the NNLS
    filter - align's equal weighting, per-detector support counting and
    rejection rounds keep detector-specific junk from dragging the frame.

    The determination is the explicit two-stage pipeline
    (:func:`sgmcore.calibevidence.two_stage`), in the order the physics
    asks for: stage 1 (:func:`~sgmcore.calibevidence.align`) registers the
    four detectors to each other on coincidence alone - no line table, no
    assignment - and stage 2 (:func:`~sgmcore.calibevidence.absolute_scale`)
    assigns the overall energy scale by landing the aligned shared features
    on tabulated lines, then refines each detector with its matched anchors.
    :func:`sgmcore.calibevidence.estimate` folds each detector's result back
    with its prior into an :class:`~sgmcore.calibevidence.Evidence` (asdict
    form: gain, offset, sigmas, n_anchors, methods, margin, quality,
    trusted, notes).

    **Advisory by design**: this evidence is computed, persisted and
    displayed, but it does not gate application. What is applied stays
    phase F's :func:`sgmcore.calibcheck.auto_decide` until a real-data
    shadow sweep (G5) confirms the two-stage result across recent projects
    - the G2a lesson (evidence-driven application regressed in production)
    and the G5 precondition both require it.

    Pure proposal: nothing is applied or persisted here.
    """
    try:
        from sgmcore import calibevidence
        from sgmcore import xrf_peaks
    except ImportError as exc:  # pragma: no cover
        raise UnsupportedScan("sgmcore calibration modules unavailable") \
            from exc
    if ev is None:
        ev = determination_ev(info)
    if ev is None:
        raise UnsupportedScan(
            "cannot determine excitation energy for the calibration evidence")
    ev = float(ev)
    cal = calibration_for(info)
    det_peaks, priors = {}, {}
    for det in sorted(cal):
        try:
            spec = _guess_spectrum(info, det, ev)
        except UnsupportedScan:
            continue
        if spec is None:
            continue
        # Raw ID-free peaks at their observed sub-channel positions (no
        # profile: find_peaks then reports energy == channel). Area is
        # carried but the two-stage score weights peaks equally.
        pk = xrf_peaks.find_peaks(np.asarray(spec),
                                  min_sigma=PEAK_MIN_SIGMA)
        if not pk:
            continue
        det_peaks[det] = [(float(p.energy), float(p.area)) for p in pk]
        priors[det] = (float(cal[det]["gain"]), float(cal[det]["offset"]))
    if not det_peaks:
        return {}
    res = calibevidence.two_stage(det_peaks, priors)
    out = {}
    for det in det_peaks:
        e = calibevidence.estimate(det, cons=res.get(det),
                                   prior_gain=priors[det][0],
                                   prior_offset=priors[det][1])
        out[det] = asdict(e)
    return out


def _annotate_with_evidence(decisions, evidence, report):
    """Phase G2b: the evidence is computed, persisted and *displayed*, but
    it does not gate yet.

    The phase F :func:`sgmcore.calibcheck.auto_decide` rule still decides
    what is applied. The evidence now runs over NNLS-filtered components
    (artifact-free by construction) with the plausibility-band guards, and
    the prototype's five-scan consistency (1-2 eV cross-detector) says it
    is sound - but a real-data shadow sweep (G5) still has to confirm it
    before ``trusted`` may override the agreement rule.

    What the annotation adds: ``source`` drives the dot (applied => "own",
    ok; kept => "stored", unverified/suspect - never "ok" for an unverified
    value, the G0 fix), and the posterior sigmas ride along for
    display. The raw evidence stays in the determination payload.
    """
    for det, d in decisions.items():
        e = evidence.get(det) or {}
        d["sigma500"] = e.get("sigma500")
        d["sigma1000"] = e.get("sigma1000")
        d["source"] = "own" if d.get("applied") else "stored"
        d["evidence_trusted"] = bool(e.get("trusted"))
    return decisions


def determine_calibration(info, ev=None, min_sigma: float = PEAK_MIN_SIGMA):
    """Run the cross-detector check, gather the evidence and decide.

    The decision is the phase F :func:`sgmcore.calibcheck.auto_decide` rule
    (a trustworthy cross-detector fit is applied, else the stored
    calibration is kept); the phase G evidence (:func:`calibration_evidence`)
    is computed and returned alongside - annotated onto the decisions for
    display (source, sigmas) and persisted by the web layer, but not
    applied yet (see :func:`_annotate_with_evidence`). Persistence and
    cache injection are the web layer's job, so the viewer never touches
    the application database.

    The report must be computed against the *stored* profiles: callers that
    may have a previous determination registered should
    :func:`clear_applied_calibration` first, so residuals describe
    stored -> applied rather than applied -> applied.
    """
    try:
        from sgmcore import calibcheck
    except ImportError as exc:  # pragma: no cover
        raise UnsupportedScan("sgmcore.calibcheck unavailable") from exc
    if ev is None:
        ev = determination_ev(info)
    if ev is None:
        raise UnsupportedScan(
            "cannot determine excitation energy for the calibration check; "
            "pass ev explicitly")
    ev = float(ev)
    report = calibration_report(info, ev=ev, min_sigma=min_sigma)
    decisions = calibcheck.auto_decide(report["detectors"])
    evidence = calibration_evidence(info, ev=ev)
    decisions = _annotate_with_evidence(decisions, evidence, report)
    return {"report": report, "decisions": decisions,
            "evidence": evidence, "ev": ev}


def fit_status(info, det="sdd3", ev=None, lines=None):
    lines = _normalize_lines(lines)
    key = _fit_key(info, det, ev, lines)
    with _FIT_LOCK:
        st = _FIT_CACHE.get(key)
    if st is None:
        # recover from disk cache (e.g. after web-job restart)
        res = _load_fit_cache(info, det, ev, lines)
        if res is not None:
            with _FIT_LOCK:
                _FIT_CACHE[key] = {"state": "done", "error": None,
                                   "lines": list(res.get("fit_lines", lines)),
                                   "result": res}
            return {"state": "done", "lines": list(res.get("fit_lines", lines)), "error": None}
        return {"state": "idle", "lines": list(lines), "error": None}
    return {"state": st["state"], "lines": list(lines), "error": st.get("error")}


def start_fit(info, det="sdd3", ev=None, lines=None):
    """Launch the background NNLS fit for (scan, detector, energy) unless it
    is already running or cached."""
    lines = _normalize_lines(lines)
    key = _fit_key(info, det, ev, lines)
    with _FIT_LOCK:
        st = _FIT_CACHE.get(key)
        if st is not None and st["state"] in ("running", "done"):
            return st["state"]
        _FIT_CACHE[key] = {"state": "running", "error": None, "lines": list(lines)}
        while len(_FIT_CACHE) > _FIT_MAX:          # evict oldest done entry
            for k in list(_FIT_CACHE):
                if k != key and _FIT_CACHE[k]["state"] == "done":
                    del _FIT_CACHE[k]
                    break
            else:
                break
    threading.Thread(target=_run_fit, args=(info, det, ev, key, lines),
                     daemon=True).start()
    return "running"


def _nnls_worker(payload):
    from sgmcore.nnls import nnls_rows
    aw, yw = payload
    return nnls_rows(aw, yw)


# ---- disk cache: fits survive web-job restarts under the beamline's
# ---- preprocessed/ directory (sibling of raw/, approved write target)
def _preprocessed_dir(info) -> str | None:
    """<beamline root>/preprocessed, found via the ancestor 'raw' dir."""
    p = info.path
    while p and p != os.sep:
        if os.path.basename(p) == "raw":
            cand = os.path.join(os.path.dirname(p), "preprocessed")
            return cand
        p = os.path.dirname(p)
    return None


# ---- provenance records: the detector status a scan was processed with,
# ---- and a summary of every stored fit, are written into the same
# ---- preprocessed/ tree so future analysis can reproduce or inspect them
# ---- without re-deriving anything from the sgmcore checkout.
def detector_status(info) -> dict:
    """Resolved detector/calibration state for every detector of the scan:
    placement era, position description, tracking epoch, gain/offset and the
    full detector profile (resolution, threshold, tailing) the fits use."""
    out = {}
    for det, c in calibration_for(info).items():
        out[det] = {"era": c.get("era"),
                    "position": c.get("position"),
                    "epoch": c.get("epoch"),
                    "gain_ev_per_ch": c["gain"],
                    "offset_ev": c["offset"],
                    "profile": asdict(c["profile"])}
    return out


_STATUS_WRITTEN: dict = {}   # scan path -> hash of the last written status


def save_detector_status(info) -> str | None:
    """Write ``preprocessed/detector_status/<scan>.json`` (atomic,
    best-effort); rewritten only when the resolved status changes.

    Skipped for Gen 1/2 ``.nxs`` files: the detector-placement/calibration
    provenance this records is a Gen 3 concept, and gen12 scans carry no
    such state until the G1+ data layer defines one (GEN12_PLAN.md).
    Also skipped for synthesized groups (``source == "sample"``, G5b):
    there is no single scan file to record placement for."""
    if info.path.lower().endswith(".nxs") \
            or getattr(info, "source", "gen3") == "sample":
        return None
    pp = _preprocessed_dir(info)
    if not pp:
        return None
    status = detector_status(info)
    blob = json.dumps(status, sort_keys=True, default=str)
    if _STATUS_WRITTEN.get(info.path) == blob:
        return None
    base = os.path.basename(info.path.rstrip("/")) or "scan"
    payload = {"scan": base, "path": info.path,
               "written": datetime.now().isoformat(timespec="seconds"),
               "detectors": status}
    d = os.path.join(pp, "detectors")
    try:
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, base + ".tmp.json")
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=1, default=str)
        os.replace(tmp, os.path.join(d, base + ".json"))
        _STATUS_WRITTEN[info.path] = blob
        return os.path.join(d, base + ".json")
    except OSError:
        return None


def _write_fit_sidecar(info, det, ev, res, p) -> None:
    """JSON provenance record next to each fit npz: what produced it (source
    file, calibration, excitation energy) and a summary of the result
    (per-line total amplitudes), so downstream analyses can scan the
    preprocessed tree without opening the npz."""
    side = p[: -len(".npz")] + ".json"
    payload = {"file": os.path.basename(p),
               "scan": os.path.basename(info.path.rstrip("/")) or "scan",
               "detector": det, "era": res.get("era"),
               # older caches predate the epoch field; the gain/offset check
               # in _load_fit_cache proves the calibration is unchanged
               "epoch": res.get("epoch") or
                        calibration_for(info).get(det, {}).get("epoch"),
               "ev": res["ev"], "excitation": res["excitation"],
               "n_pixels": res["n"], "gain_ev_per_ch": res["gain"],
               "offset_ev": res["offset"], "src": res["src"],
               "src_mtime": res["src_mtime"], "lines": res["lines"],
               "amps_total": {nm: float(v) for nm, v in
                              zip(res["lines"], res["amps_total"])},
               "written": datetime.now().isoformat(timespec="seconds")}
    try:
        tmp = side + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=1, default=str)
        os.replace(tmp, side)
    except OSError:
        pass


def _fit_disk_path(info, det, ev, lines=None) -> str | None:
    pp = _preprocessed_dir(info)
    if not pp:
        return None
    lines = _normalize_lines(lines)
    tag = "flat" if ev is None else f"{ev:g}eV"
    # include a short hash of the line selection so different element sets
    # don't collide on disk
    import hashlib
    lk = ",".join(_normalize_lines(lines))
    lh = hashlib.sha1(lk.encode()).hexdigest()[:8]
    base = os.path.basename(info.path.rstrip("/")) or "scan"
    return os.path.join(pp, "linefit", f"{base}__{det}__{tag}__{lh}.npz")


def _save_fit_cache(info, det, ev, res):
    p = _fit_disk_path(info, det, ev, res.get("fit_config") or res.get("fit_lines"))
    if not p:
        return
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p[:-len(".npz")] + ".tmp.npz"   # savez appends .npz if absent
        np.savez(tmp, amps=res["amps"], spec=res["spec"],
                 names=np.array(res["lines"], dtype=str),
                 meta=np.array(json.dumps({
                     "ev": res["ev"], "n": res["n"], "detector": det,
                     "era": res.get("era"), "epoch": res.get("epoch"),
                     "excitation": res["excitation"],
                     "gain": res["gain"], "offset": res["offset"],
                     "src": res["src"], "src_mtime": res["src_mtime"],
                     "fit_lines": res.get("fit_lines", list(FIT_LINES))},
                     default=str)))
        os.replace(tmp, p)
        _write_fit_sidecar(info, det, ev, res, p)
    except OSError:
        pass                                   # cache is best-effort


def _load_fit_cache(info, det, ev, lines=None):
    """Load a persisted fit if the source data and calibration are unchanged."""
    p = _fit_disk_path(info, det, ev, lines)
    if not p or not os.path.exists(p):
        # legacy path (pre line-selection)
        pp = _preprocessed_dir(info)
        if pp:
            tag = "flat" if ev is None else f"{ev:g}eV"
            base = os.path.basename(info.path.rstrip("/")) or "scan"
            legacy = os.path.join(pp, "linefit", f"{base}__{det}__{tag}.npz")
            if os.path.exists(legacy):
                p = legacy
            else:
                return None
        else:
            return None
    try:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            names = [str(s) for s in z["names"]]
            if meta.get("src_mtime") != _safe_mtime(meta.get("src", "")):
                return None
            cal = calibration_for(info)[det]
            if (abs(cal["gain"] - meta["gain"]) > 1e-6 or
                    abs(cal["offset"] - meta["offset"]) > 1e-6):
                return None                    # calibration epoch moved
            fit_lines = meta.get("fit_lines") or [n for n in names if n in set(FIT_LINES)]
            return {"lines": names, "amps": z["amps"], "spec": z["spec"],
                    "n": int(meta["n"]), "ev": meta["ev"], "detector": det,
                    "era": meta.get("era"),
                    "epoch": meta.get("epoch"),
                    "excitation": meta["excitation"],
                    "gain": meta["gain"], "offset": meta["offset"],
                    "src": meta["src"], "src_mtime": meta["src_mtime"],
                    "amps_total": z["amps"].sum(axis=0, dtype=np.float64),
                    "fit_lines": fit_lines}
    except Exception:
        return None


def _safe_mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _run_fit(info, det, ev, key, lines=None):
    save_detector_status(info)      # record the calibration this fit uses
    lines = _normalize_lines(lines)
    try:
        res = _load_fit_cache(info, det, ev, lines)
        if res is None:
            res = _fit_amplitudes(info, det, ev, lines)
            _save_fit_cache(info, det, ev, res)
        with _FIT_LOCK:
            _FIT_CACHE[key].update(state="done", result=res, lines=list(res.get("fit_lines", lines)))
    except Exception as exc:                       # surface via status; stay up
        with _FIT_LOCK:
            _FIT_CACHE[key].update(state="error", error=str(exc))


# --------------------------------------------------------------------------- #
# window fit jobs (stacks): fit every (detector, energy) pair of the
# excitation window, feeding the per-(det, ev) disk cache the window fit
# maps read. One background thread, a bounded worker pool - the same shape
# as the line-XAS job, since the work is identical.
# --------------------------------------------------------------------------- #

_WINDOW_FITS: dict = {}
_WINDOW_LOCK = threading.Lock()
_WINDOW_MAX = 8


def _window_fit_key(info, dets, energy_roi, lines):
    return (info.path, tuple(dets),
            None if energy_roi is None else (energy_roi[0], energy_roi[1]),
            tuple(_normalize_lines(lines)))


def start_window_fits(info, dets, energy_roi=None, lines=None):
    """Fit every (det, ev) pair of the window unless the job is already
    running or done. Fits already on disk are instant; the job returns
    "done" immediately in that case."""
    if info.kind != "stack":
        raise UnsupportedScan("window fits require a stack dataset")
    dets = [d for d in dets if d in info.detectors]
    if not dets:
        raise UnsupportedScan("no detectors to fit")
    key = _window_fit_key(info, dets, energy_roi, lines)
    with _WINDOW_LOCK:
        j = _WINDOW_FITS.get(key)
        if j is not None and j["state"] in ("running", "done"):
            j["last_poll"] = time.monotonic()
            return j["state"]
        _WINDOW_FITS[key] = {"state": "running", "done": 0, "total": 0,
                             "failed": 0, "error": None,
                             "last_poll": time.monotonic()}
        while len(_WINDOW_FITS) > _WINDOW_MAX:
            for k in list(_WINDOW_FITS):
                if k != key and _WINDOW_FITS[k]["state"] == "done":
                    del _WINDOW_FITS[k]
                    break
            else:
                break
    threading.Thread(target=_run_window_fits,
                     args=(info, key, dets, energy_roi, lines),
                     daemon=True).start()
    return "running"


def window_fit_status(info, dets, energy_roi=None, lines=None) -> dict:
    key = _window_fit_key(info, dets, energy_roi, lines)
    with _WINDOW_LOCK:
        j = _WINDOW_FITS.get(key)
        if j is None:
            return {"state": "idle"}
        j["last_poll"] = time.monotonic()
        return {"state": j["state"], "done": j["done"], "total": j["total"],
                "failed": j["failed"], "error": j.get("error")}


def _run_window_fits(info, key, dets, energy_roi, lines) -> None:
    try:
        energies = _window_energies(info, energy_roi)
        avail = _window_avail(info, energies)
        tasks = [(d, ev) for d in dets for ev in energies
                 if d in avail.get(ev, ())]
        with _WINDOW_LOCK:
            if key in _WINDOW_FITS:
                _WINDOW_FITS[key]["total"] = len(tasks)
        done = failed = 0

        def one(task):
            d, ev = task
            try:
                _fit_cached(info, d, ev, lines)
                return True
            except Exception:
                return False

        # many small per-energy rasters in flight so the shared NNLS worker
        # pool stays busy (same policy as the line-XAS job)
        from concurrent.futures import ThreadPoolExecutor
        from sgmcore.nnls import default_workers
        with ThreadPoolExecutor(max_workers=max(4, 2 * default_workers())) as ex:
            for ok in ex.map(one, tasks):
                done += 1
                if not ok:
                    failed += 1
                with _WINDOW_LOCK:
                    if key in _WINDOW_FITS:
                        _WINDOW_FITS[key]["done"] = done
                        _WINDOW_FITS[key]["failed"] = failed
        with _WINDOW_LOCK:
            if key in _WINDOW_FITS:
                _WINDOW_FITS[key].update(
                    state="error" if done == 0 and tasks else "done",
                    error=("every fit failed" if done == 0 and tasks else None))
    except Exception as exc:                       # surface via status; stay up
        with _WINDOW_LOCK:
            if key in _WINDOW_FITS:
                _WINDOW_FITS[key].update(state="error", error=str(exc))


_SOLVE_LOCK = threading.Lock()
_BIG_RASTER = 64 << 20          # bytes; only rasters above this are serialised


def _fit_amplitudes(info, det, ev, lines=None):
    """Per-pixel fit. Big rasters (an HR map: ~155 MB per detector) run one
    at a time - per-detector fit threads each held a raster plus temporaries,
    and four at once OOM-killed the 4G web job (2026-12-16) - while each such
    fit still spreads over every worker. Small rasters (a stack's per-energy
    fits) are not gated, so many run at once and keep all workers busy."""
    try:
        probe, _ = _resolve_probe(info, ev)
        f = _detector_files(probe).get(det)
        big = bool(f) and os.path.getsize(f) > _BIG_RASTER
    except (OSError, UnsupportedScan, KeyError):
        big = False
    if big:
        with _SOLVE_LOCK:
            return _fit_amplitudes_locked(info, det, ev, lines)
    return _fit_amplitudes_locked(info, det, ev, lines)


_KEY_LOCKS: dict = {}
_KEY_LOCKS_GUARD = threading.Lock()


class _key_lock:
    """Per-key mutex (entries vanish when unused)."""

    def __init__(self, key):
        self.key = key

    def __enter__(self):
        with _KEY_LOCKS_GUARD:
            ent = _KEY_LOCKS.setdefault(self.key, [threading.Lock(), 0])
            ent[1] += 1
        self.lock = ent[0]
        self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()
        with _KEY_LOCKS_GUARD:
            ent = _KEY_LOCKS[self.key]
            ent[1] -= 1
            if ent[1] <= 0:
                del _KEY_LOCKS[self.key]


def _fit_cached(info, det, ev, lines):
    """Fit for (scan, det, ev, lines) from the disk cache, computing and
    saving it at most once even when several jobs ask for it at the same
    time (later callers wait for the first, then read its result)."""
    res = _load_fit_cache(info, det, ev, lines)
    if res is not None:
        return res
    with _key_lock(_fit_key(info, det, ev, lines)):
        res = _load_fit_cache(info, det, ev, lines)
        if res is None:
            res = _fit_amplitudes(info, det, ev, lines)
            _save_fit_cache(info, det, ev, res)
    return res


def _fit_amplitudes_locked(info, det, ev, lines=None):
    """Per-pixel non-negative line amplitudes (counts). One shared weighted
    design matrix per (detector, energy); NNLS per pixel (~0.4 ms/px per
    core; solved on worker processes, see sgmcore.nnls)."""
    config = _normalize_lines(lines)
    from sgmcore.nnls import nnls_parallel
    from sgmcore.xrf import design_matrix, LINES as _ALL_LINES

    probe, ev_used = _resolve_probe(info, ev)
    det_files = _detector_files(probe)
    if det not in det_files:
        raise UnsupportedScan(f"detector {det} not found in {probe}")
    arr = read_bin(det_files[det],
                   XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS)
    if arr is None:
        raise UnsupportedScan("detector file unreadable")
    cal = calibration_for(info)[det]
    prof = cal["profile"]

    fit_lines = [n for n in config if n in _ALL_LINES]
    features = set(config)
    include_elastic = "ELASTIC" in features
    include_noise = "NOISE" in features
    include_background = "BACKGROUND" in features
    include_pileup = "PILEUP" in features
    model_lines = list(fit_lines)
    if include_pileup:
        # fixed-energy sum peaks (PU_*) plus the excitation-dependent elastic
        # pile-up columns (PUE<k>_<C|O> = k*E + C/O K-alpha, resolved in
        # design_matrix); the latter carry the ~E+525 eV humps that otherwise
        # get absorbed by Mg_Ka/Na_Ka
        from sgmcore.xrf import PILEUP_LINES as _PU, ELASTIC_PILEUP as _PUE
        model_lines += list(_PU.keys()) + list(_PUE)
    excitation = _excitation_ev(info, ev_used)
    design = design_matrix(prof, excitation, model_lines,
                           orders=(1, 2, 3, 4, 5) if include_elastic else (),
                           background=include_background,
                           noise=include_noise)
    names = list(design)
    a = np.column_stack([design[nm] for nm in names])
    lo = prof.threshold_ch + 2
    # Channel sums accumulate in float64 straight from the uint32 raster,
    # and the solve below converts row-chunk by row-chunk: never build a
    # full-size float64 copy (two used to be made here - the weights' arr
    # and yw - and a big map's ~n x 5 kB of temporaries OOM-killed the
    # 4G web job; 2026-12-16). uint32 -> float64 sums are exact, so the
    # numbers are identical to the old float64 pipeline.
    spec = arr.sum(axis=0, dtype=np.float64)
    mean = np.clip(spec / max(len(arr), 1), 0.05, None)
    w = 1.0 / mean[lo:]
    aw = np.ascontiguousarray(a[lo:] * w[:, None])
    chunk = 512

    def _rows(i0, i1):
        return np.ascontiguousarray(
            arr[i0:i1, lo:].astype(np.float64) * w[None, :])

    # Worker processes are started with subprocess (fork+exec, nothing
    # inherited) and every wait is bounded, with an in-process fallback -
    # never a forked multiprocessing pool, which deadlocks when forked from
    # this threaded server (prod hang, 2026-12-16; PACKAGING.md item 5).
    amps = nnls_parallel(aw, _rows, len(arr), chunk=chunk).astype(np.float32)
    src = det_files[det]
    return {"lines": names, "amps": amps, "n": len(arr), "ev": ev_used,
            "detector": det, "era": cal.get("era"),
            "epoch": cal.get("epoch"),
            "spec": spec, "amps_total": amps.sum(axis=0,
                                                 dtype=np.float64),
            "excitation": excitation, "gain": cal["gain"],
            "offset": cal["offset"], "src": src,
            "src_mtime": _safe_mtime(src),
            "fit_lines": fit_lines,
            "fit_config": list(config)}


def _fit_component_z(res, comp) -> np.ndarray:
    """Per-pixel values for one fit component: a design-matrix column
    (element/PU/elastic names) or a group summed over its columns
    ("background", "noise", "pileup", "elastic")."""
    names = res["lines"]
    amps = res["amps"]
    if comp in names:
        return amps[:, names.index(comp)].astype(np.float64)
    if comp == "elastic":
        comp = next((n for n in names if n.startswith("elastic")), None)
        if comp:
            return amps[:, names.index(comp)].astype(np.float64)
        raise UnsupportedScan("no elastic column in fit model")
    prefixes = {"background": ("bg",), "noise": ("noise",),
                "pileup": ("PU_", "PUE")}
    pref = prefixes.get(comp)
    if not pref:
        raise UnsupportedScan(f"component {comp} not in fit model")
    idx = [i for i, n in enumerate(names) if n.startswith(pref)]
    if not idx:
        raise UnsupportedScan(f"no {comp} columns in fit model")
    return amps[:, idx].sum(axis=1, dtype=np.float64)


def _get_fit_result(info, det, ev, lines=None):
    lines = _normalize_lines(lines)
    key = _fit_key(info, det, ev, lines)
    with _FIT_LOCK:
        st = _FIT_CACHE.get(key)
        if st is not None and st["state"] == "done":
            return st["result"], lines
    # Fall back to disk cache (e.g. after web-job restart / empty memory).
    res = _load_fit_cache(info, det, ev, lines)
    if res is not None:
        with _FIT_LOCK:
            _FIT_CACHE.setdefault(key, {"state": "done", "error": None,
                                       "lines": list(res.get("fit_lines", lines))})
            _FIT_CACHE[key].update(state="done", result=res)
        return res, lines
    raise UnsupportedScan("line fit not ready")


def get_fit_grid(info, det="sdd3", line="O_Ka", ev=None, bins=256,
                 map_roi=None, shift: bool = False, lines=None,
                 fractional: bool = False, shift_offset: float = 0.0,
                 slip: float = 0.0):
    """Gridded per-pixel line amplitude from the cached NNLS fit. ``line``
    is a design-matrix column name or a group: elastic, background, noise,
    pileup (sums over the matching columns). ``shift`` applies the
    stream-shift correction to the amplitude stream (the fit cache stays
    raw - the correction is a display-time resample)."""
    res, lines = _get_fit_result(info, det, ev, lines)
    z = _fit_component_z(res, line)
    x, y = get_xy(info)
    shift_info = None
    if shift:
        # the fit result carries the resolved excitation energy: the
        # amplitude stream is that energy's, so it corrects with that
        # energy's own measured lag (stacks)
        z, shift_info = _shift_apply(info, det, z, fractional, shift_offset,
                                     slip, ev=res.get("ev"))
    if map_roi and len(x):
        mask = ((x >= map_roi[0]) & (x <= map_roi[1]) &
                (y >= map_roi[2]) & (y <= map_roi[3]))
        z = np.where(mask[:len(z)], z, np.nan)
    grid, extent = make_grid(x, y, z, bins, step=info.step_mm)
    grid = _mark_empty(grid, x, y, extent, np.isfinite(x) & np.isfinite(y))
    return {"grid": grid, "extent": extent, "energy": res["ev"],
            "detector": det, "era": res.get("era"), "channels": [],
            "xrf_roi": None, "n_points": int(np.isfinite(z).sum()),
            "fit": True, "shift": shift_info}


def get_composite_fit_map(info, line="O_Ka", ev=None, bins=256,
                          map_roi=None, shift: bool = False, lines=None,
                          fractional: bool = False,
                          shift_offset: float = 0.0,
                          slip: float = 0.0):
    """Composite fit map: per-detector NNLS amplitudes combined across all
    SDDs.

    Each detector's cached fit contributes the requested component's
    per-pixel amplitude A_d (design-matrix column or group sum, as in
    get_fit_grid). Detector d sees fluorescence with collection efficiency
    q_d, so A_d/q_d estimates the same underlying signal for every
    detector; the per-detector grids (each with its own stream-shift
    correction, like the ROI composite) are combined as sum_d A_d / sum_d
    q_d (_combine_amp_grids). Detectors without a ready fit for this
    selection are skipped (reasons in meta["skipped"]); if none is ready
    this raises so the UI can start the fits. The ROI unmix ``comp`` views
    do not apply here - amplitudes are combined regardless of them."""
    x, y = get_xy(info)
    sdds = [d for d in info.detectors if d.startswith("sdd")]
    if not sdds:
        raise UnsupportedScan("no sdd detectors to combine")
    q_w, r_w, w_src = composite_weights(info)

    ready, skipped = [], {}
    for det in sdds:
        try:
            res, _ = _get_fit_result(info, det, ev, lines)
            z = _fit_component_z(res, line)
        except UnsupportedScan as exc:
            skipped[det] = str(exc)
            continue
        ready.append((det, res, z))
    if not ready:
        msgs = list(skipped.values())
        if any("not ready" in m for m in msgs):
            raise UnsupportedScan("line fit not ready")
        raise UnsupportedScan(msgs[0] if msgs else "no fit results")

    mask = None
    if map_roi and len(x):
        mask = ((x >= map_roi[0]) & (x <= map_roi[1]) &
                (y >= map_roi[2]) & (y <= map_roi[3]))
    # one raster for the whole family: detectors whose fit streams cover
    # less of the scan (an interrupted acquisition) must not desynchronise
    # the shapes the amplitude sum combines
    geo = _shared_grid_geometry(x, y, bins, info.step_mm, mask)

    grids, qs, det_info, shifts = [], [], [], {}
    extent = [0, 1, 0, 1]
    ev_used = None
    for det, res, z in ready:
        if shift:
            z, shifts[det] = _shift_apply(info, det, z, fractional,
                                          shift_offset, slip,
                                          ev=res.get("ev"))
        if mask is not None:
            z = np.where(mask[:len(z)], z, np.nan)
        grid, ext = make_grid(x, y, z, bins, step=info.step_mm, geo=geo)
        extent = ext
        ev_used = res["ev"]
        grids.append(np.asarray(grid, dtype=np.float64))
        qs.append(q_w.get(det, 1.0))
        det_info.append({"det": det, "q": q_w.get(det, 1.0)})
    grid = _combine_amp_grids(grids, qs)
    grid = _mark_empty(grid, x, y, extent, np.isfinite(x) & np.isfinite(y))
    meta = {"comp": "fit", "detectors": det_info,
            "weights": {"q": q_w}, "weight_source": w_src,
            "version": _COMPOSITE_VERSION, "n_detectors": len(grids),
            "line": line, "skipped": skipped}
    return {"grid": grid, "extent": extent, "energy": ev_used,
            "detector": "composite", "xrf_roi": None,
            "composite": meta, "shift": shifts, "fit": True,
            "n_points": int(np.isfinite(x).sum())}


def _window_energies(info: ScanInfo,
                     energy_roi: tuple[float, float] | None = None) -> list:
    """Completed excitation energies inside ``energy_roi`` (all of them when
    None), ascending. Raises when the window holds none."""
    energies = sorted(info.completed_energies)
    if energy_roi is not None:
        energies = [e for e in energies
                    if energy_roi[0] - 1e-6 <= e <= energy_roi[1] + 1e-6]
    if not energies:
        raise UnsupportedScan("no completed energies in this window")
    return energies


def _window_avail(info: ScanInfo, energies: list) -> dict:
    """Per energy, the detector files that actually exist in its directory
    (files can be missing mid-stack)."""
    ev_dirs = _ev_dirs(info.path)
    avail = {}
    for ev in energies:
        map_dir = os.path.join(info.path, ev_dirs.get(ev, ""))
        try:
            avail[ev] = (set(_detector_files(map_dir))
                         if os.path.isdir(map_dir) else set())
        except OSError:
            avail[ev] = set()
    return avail


def get_fit_window_map(info, det, line="O_Ka", energy_roi=None, bins=256,
                       map_roi=None, shift: bool = False, lines=None,
                       fractional: bool = False,
                       shift_offset: float = 0.0,
                       slip: float = 0.0):
    """FIT map for stacks: per-pixel line amplitudes summed over every
    excitation energy in the window. Each energy's fit comes from the
    per-(det, ev) cache (memory then disk); every energy whose detector
    file exists must have a ready fit, otherwise this raises "line fit not
    ready" so the UI can offer Run fit. Energies whose detector file is
    missing mid-stack contribute nothing (like get_xas). ``shift`` applies
    the stream-shift correction to each energy's amplitude stream before
    binning (the scan-wide lag is measured once and cached)."""
    if info.kind != "stack":
        raise UnsupportedScan("window fit maps require a stack dataset")
    energies = _window_energies(info, energy_roi)
    x, y = get_xy(info)
    avail = _window_avail(info, energies)
    mask = None
    if map_roi and len(x):
        mask = ((x >= map_roi[0]) & (x <= map_roi[1]) &
                (y >= map_roi[2]) & (y <= map_roi[3]))
    # one raster pinned for every energy's amplitude stream: a truncated
    # recording would otherwise derive a different geometry per energy
    # (the accumulation below needs equal shapes), and a composite of
    # several detectors needs them equal across detectors too
    geo = _shared_grid_geometry(x, y, bins, info.step_mm, mask)
    acc, extent, n_used = None, [0, 1, 0, 1], 0
    shift_info = None
    for ev in energies:
        if det not in avail.get(ev, ()):
            continue
        res, _ = _get_fit_result(info, det, ev, lines)
        z = _fit_component_z(res, line)
        if shift:
            # each energy's amplitude stream is that energy's recording:
            # it corrects with its own measured lag (stacks)
            z, shift_info = _shift_apply(info, det, z, fractional,
                                         shift_offset, slip, ev=ev)
        if mask is not None:
            z = np.where(mask[:len(z)], z, np.nan)
        grid, ext = make_grid(x, y, z, bins, step=info.step_mm, geo=geo)
        extent = ext
        acc = grid.astype(np.float64) if acc is None else acc + grid
        n_used += 1
    if acc is None:
        raise UnsupportedScan(f"no detector data for {det} in this window")
    acc = _mark_empty(acc, x, y, extent, np.isfinite(x) & np.isfinite(y))
    meta = {"comp": "fit-window", "detectors": [det], "n_detectors": 1,
            "line": line, "n_energies": n_used,
            "energy_roi": list(energy_roi) if energy_roi else None}
    return {"grid": acc, "extent": extent, "energy": None,
            "detector": det, "xrf_roi": None, "composite": meta,
            "fit": True, "shift": shift_info,
            "n_points": int(np.isfinite(x).sum())}


def get_composite_fit_window_map(info, line="O_Ka", energy_roi=None,
                                 bins=256, map_roi=None,
                                 shift: bool = False, lines=None,
                                 fractional: bool = False,
                                 shift_offset: float = 0.0,
                                 slip: float = 0.0):
    """Composite FIT map over the excitation window: every SDD's window-summed
    amplitude grid, combined onto one fluorescence scale as
    sum_d A_d / sum_d q_d (_combine_amp_grids), like the single-energy
    composite fit. Detectors without ready fits are skipped (meta["skipped"])."""
    sdds = [d for d in info.detectors if d.startswith("sdd")]
    if not sdds:
        raise UnsupportedScan("no sdd detectors to combine")
    q_w, _r_w, w_src = composite_weights(info)
    grids, qs, det_info, skipped = [], [], [], {}
    for det in sdds:
        try:
            out = get_fit_window_map(info, det, line, energy_roi, bins,
                                     map_roi, shift, lines, fractional,
                                     shift_offset=shift_offset, slip=slip)
        except UnsupportedScan as exc:
            skipped[det] = str(exc)
            continue
        grids.append(out["grid"])
        qs.append(q_w.get(det, 1.0))
        det_info.append({"det": det, "q": q_w.get(det, 1.0)})
    if not grids:
        msgs = list(skipped.values())
        if any("not ready" in m for m in msgs):
            raise UnsupportedScan("line fit not ready")
        raise UnsupportedScan(msgs[0] if msgs else "no fit results")
    grid = _combine_amp_grids(grids, qs)
    x, y = get_xy(info)
    grid = _mark_empty(grid, x, y, out["extent"],
                       np.isfinite(x) & np.isfinite(y))
    meta = {"comp": "fit-window", "detectors": det_info,
            "weights": {"q": q_w}, "weight_source": w_src,
            "n_detectors": len(grids), "line": line, "skipped": skipped}
    return {"grid": grid, "extent": out["extent"], "energy": None,
            "detector": "composite", "xrf_roi": None,
            "composite": meta, "shift": {}, "fit": True,
            "n_points": int(np.isfinite(x).sum())}


def get_rgb_map(info, det="sdd3", channels=None, ev=None, bins=256,
                map_roi=None, shift: bool = False, lines=None, mode="roi",
                energy_roi=None, view=None, fractional: bool = False,
                shift_offset: float = 0.0,
                slip: float = 0.0,
                baseline_n: int = 0):
    """Gridded 3-channel RGB map for element overlay visualization.

    ``channels`` is a list of three dicts, each with:
      - ``line``: emission-line name (e.g. "Fe_Ka") or group name
      - ``roi``: (lo, hi) eV window (only used in mode="roi")

    ``mode`` is "roi" (ROI-summed counts per channel) or "fit" (per-pixel
    NNLS amplitude per channel).

    ``det`` may be "composite": every SDD contributes, and each colour
    channel is combined across detectors with ``view`` (roi mode, one of
    COMPOSITE_VIEWS) or onto one fluorescence scale (fit mode,
    sum(A_d)/sum(q_d)).

    Stacks integrate over ``energy_roi`` (the Sigma window; all completed
    energies when None) instead of a single ``ev``: every energy's rasters
    (roi) or fits (fit mode) are summed per detector/channel before the
    cross-detector combination. Flat scans use the single ``ev`` as before.

    ``shift`` applies the serpentine stream-shift correction (one scan-wide
    lag per detector) to the per-detector value stream before binning; all
    three channels share the geometry and get the same resample.
    ``baseline_n`` > 0 applies the electronic baseline correction (the mean
    of the lowest ``baseline_n`` channels, subtracted from every higher
    channel) to the ROI sums - roi mode only; fit mode carries its own
    background handling.

    Returns a dict with ``grid`` of shape (3, ny, nx) float32, where the
    first axis is [R, G, B].
    """
    if channels is None or len(channels) != 3:
        raise UnsupportedScan("RGB map requires exactly 3 channels")

    x, y = get_xy(info)
    n_pts = len(x)
    cal = calibration_for(info)
    composite = det == "composite"
    if composite:
        dets = [d for d in info.detectors if d.startswith("sdd")]
        if not dets:
            raise UnsupportedScan("no sdd detectors to combine")
        if mode == "roi" and view is not None and view not in COMPOSITE_VIEWS:
            raise UnsupportedScan(
                f"composite view must be one of {COMPOSITE_VIEWS}")
    else:
        dets = [det]
    q_w, _r_w, _w_src = composite_weights(info) if composite else ({}, 0, "")

    # ---- resolve the energies and their probe directories ----
    if info.kind == "stack":
        energies = _window_energies(info, energy_roi)
        ev_dirs = _ev_dirs(info.path)
        probes = {e: os.path.join(info.path, ev_dirs.get(e, ""))
                  for e in energies}
        avail = _window_avail(info, energies)
    else:
        if ev is None:
            probes = {None: info.path}
            avail = {None: set(_detector_files(info.path))}
        else:
            ev_dirs = _ev_dirs(info.path)
            dirname = ev_dirs.get(ev)
            if dirname is None:
                if not info.completed_energies:
                    raise UnsupportedScan("no detector data for this energy")
                ev = min(info.completed_energies, key=lambda e: abs(e - ev))
                dirname = ev_dirs[ev]
            probes = {ev: os.path.join(info.path, dirname)}
            avail = {ev: set(_detector_files(probes[ev]))}
    mask = None
    if map_roi and n_pts:
        mask = ((x >= map_roi[0]) & (x <= map_roi[1]) &
                (y >= map_roi[2]) & (y <= map_roi[3]))

    # ---- accumulate per (detector, channel) rasters over the window ----
    acc = {(d, ci): np.zeros(n_pts) for d in dets for ci in range(3)}
    has = {(d, ci): False for d in dets for ci in range(3)}
    channel_rois = {d: [] for d in dets}
    # progress feedback for large stacks (same registry as the XAS pass):
    # one tick per energy window read
    track = info.kind == "stack"
    if track:
        _progress_start(info, len(probes))
    try:
        for probe_ev, probe in probes.items():
            det_files = _detector_files(probe)
            probe_bytes = sum(_file_size(p) for d, p in det_files.items()
                              if d in dets)
            for d in dets:
                if d not in det_files:
                    continue
                if mode == "fit":
                    res, _ = _get_fit_result(info, d, probe_ev, lines)
                    for ci, ch in enumerate(channels):
                        z = _fit_component_z(res, ch["line"])
                        nn = min(len(z), n_pts)
                        acc[(d, ci)][:nn] += z[:nn]
                        has[(d, ci)] = True
                    continue
                # roi mode: this detector's calibrated channels per window
                if not channel_rois[d]:
                    c = cal.get(d, {})
                    for ch in channels:
                        roi_ev = ch.get("roi")
                        if roi_ev is None:
                            # Default: use the line energy +/- 50 eV
                            line_ev = _XRF_LINES.get(ch["line"])
                            if line_ev is None:
                                raise UnsupportedScan(
                                    f"unknown emission line {ch['line']!r} "
                                    f"(and no explicit ROI window)")
                            roi_ev = (float(line_ev) - 50.0,
                                      float(line_ev) + 50.0)
                        channel_rois[d].append(
                            ev_roi_channels(c["profile"], *roi_ev)
                            if c.get("profile") is not None
                            else DEFAULT_CHANNEL_ROI)
                arr = read_bin(det_files[d],
                               XEOL_PIXELS if d.startswith("xeol")
                               else SDD_PIXELS)
                if arr is None:
                    continue
                for ci in range(3):
                    z = roi_sum(arr, *channel_rois[d][ci], bg=6,
                                baseline_n=baseline_n)
                    nn = min(len(z), n_pts)
                    acc[(d, ci)][:nn] += z[:nn]
                    has[(d, ci)] = True
            if track:
                _progress_tick(info, probe_bytes)
    finally:
        if track:
            _progress_end(info)
    if not any(has.values()):
        if composite:
            raise UnsupportedScan("no readable detector data in this window")
        raise UnsupportedScan(f"detector {det} not found in this scan")

    # ---- per channel: gridded, stream-shift corrected, cross-detector
    # combined (the resampling is linear, so correcting each detector's
    # window-integrated stream equals correcting every energy's raster) ----
    grids3, extent, shifts, era = [], [0, 1, 0, 1], {}, None
    valid_pts = np.isfinite(x) & np.isfinite(y)
    for ci in range(3):
        per_det, det_order = [], []
        for d in dets:
            if not has[(d, ci)]:
                continue
            z = acc[(d, ci)]
            if shift:
                # one scan-wide lag per detector corrects all three channels
                # identically - they share the geometry
                z, shifts[d] = _shift_apply(info, d, z, fractional,
                                            shift_offset, slip)
            if mask is not None:
                z = np.where(mask[:len(z)], z, np.nan)
            grid, ext = make_grid(x, y, z, bins, step=info.step_mm)
            extent = ext
            era = era or cal.get(d, {}).get("era")
            grid = _mark_empty(grid, x, y, extent, valid_pts)
            per_det.append(grid.astype(np.float64))
            det_order.append(d)
        if not per_det:
            # every detector lacked this channel's data for the whole window
            raise UnsupportedScan(
                f"no data for channel {channels[ci]['line']!r} in this window")
        if composite:
            if mode == "fit":
                g = _combine_amp_grids(
                    per_det, [q_w.get(d, 1.0) for d in det_order])
            else:
                g = combine_view_grids(per_det, view or "sum")
        else:
            g = per_det[0]
        grids3.append(g)

    rgb_grid = np.stack(grids3, axis=0).astype(np.float32)
    first_det = det_order if composite else dets[0]
    return {"grid": rgb_grid, "extent": extent,
            "energy": None if info.kind == "stack" else ev,
            "detector": det, "era": era,
            "channels": [ch["line"] for ch in channels],
            "channel_rois": channel_rois.get(first_det, [])
            if not composite else channel_rois.get(det_order[0], []),
            "composite": {"detectors": det_order, "view": view,
                          "mode": mode} if composite else None,
            "xrf_roi": None, "n_points": int(np.isfinite(x).sum()),
            "fit": mode == "fit", "mode": mode, "shift": shifts}


def _roi_mask(x, y, map_roi):
    """Boolean mask of the scan points inside a map-ROI rectangle
    (x0, x1, y0, y1) in mm."""
    return ((x >= map_roi[0]) & (x <= map_roi[1]) &
            (y >= map_roi[2]) & (y <= map_roi[3]) &
            np.isfinite(x) & np.isfinite(y))


def _poly_mask(x, y, poly):
    """Boolean mask of the scan points inside a closed polygon (lasso
    region). Ray-casting (PNPOLY): a point is inside when a ray cast in
    +x crosses an odd number of polygon edges. Vectorised over the points,
    looped over the (few hundred) vertices."""
    px = np.asarray([p[0] for p in poly], dtype=np.float64)
    py = np.asarray([p[1] for p in poly], dtype=np.float64)
    inside = np.zeros(x.shape, dtype=bool)
    n = len(px)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = px[i], py[i], px[j], py[j]
        cross = (yi > y) != (yj > y)
        # x of the edge crossing at this y (denominator never exactly 0
        # where cross is true, but guard anyway for robustness)
        xint = (xj - xi) * (y - yi) / np.where(yj == yi, 1e-300, yj - yi) + xi
        inside ^= cross & (x < xint)
        j = i
    return inside & np.isfinite(x) & np.isfinite(y)


def _mask_for(x, y, map_roi=None, map_poly=None):
    """Combined region mask (None when no region given): finite points,
    optionally restricted to a rectangle and/or a lasso polygon."""
    if not map_roi and not map_poly:
        return None
    m = np.isfinite(x) & np.isfinite(y)
    if map_roi:
        m &= ((x >= map_roi[0]) & (x <= map_roi[1]) &
              (y >= map_roi[2]) & (y <= map_roi[3]))
    if map_poly:
        m &= _poly_mask(x, y, map_poly)
    return m


def _region_mask(x, y, n, map_roi=None, map_poly=None, cluster_mask=None):
    """Region/cluster mask over the first ``n`` coordinate points.

    The coordinate stream and a detector's value stream disagree in length
    whenever a recording was interrupted: the value file stops early (e.g.
    135541_B1_19_320, sdd2 at 205228 of 251001 points). Masks are built on
    the coordinates but select from the value stream, so every path that
    indexes a stream truncates to the recorded part first - the points past
    the last recorded sample have no data to mask or to sum."""
    mask = _mask_for(x[:n], y[:n], map_roi, map_poly)
    if cluster_mask is not None:
        cm = np.asarray(cluster_mask)[:n]
        mask = cm if mask is None else (mask & cm)
    return mask


def _stack_window_spectrum(info, det, energy_roi, map_roi=None,
                           map_poly=None, cluster_mask=None):
    """Pixel-summed detector spectrum over the completed excitation energies
    inside ``energy_roi`` (all completed energies when None): reads each
    energy directory's raster one at a time (memory-safe for big stacks) and
    sums them, optionally restricted to a map region. Returns
    (spec, n_pixels, energies) or None when no energy carries the detector /
    the window is empty."""
    pix = XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS
    ev_dirs = _ev_dirs(info.path)
    mask = None
    if map_roi or map_poly:
        x, y = get_xy(info)
        mask = _mask_for(x, y, map_roi, map_poly)
    if cluster_mask is not None:
        mask = cluster_mask if mask is None else (mask & cluster_mask)
    spec = None
    n_used = 0
    evs: list[float] = []
    if mask is None:
        # unmasked sums come from the per-energy spectra table (filled by the
        # stack pass, persisted): no raster is re-read for a cached energy
        wanted = [ev for ev in info.completed_energies
                  if energy_roi is None
                  or energy_roi[0] - 1e-6 <= ev <= energy_roi[1] + 1e-6]
        got = _spectra_for(info, det, wanted, ev_dirs)
        for ev in wanted:
            rec = got.get(ev)
            if rec is None:
                continue
            spec = rec[0].copy() if spec is None else spec + rec[0]
            evs.append(ev)
            if len(evs) == 1:
                n_used = rec[1]
        if spec is None:
            return None
        return spec, n_used, evs
    for ev in info.completed_energies:
        if energy_roi is not None and \
                not (energy_roi[0] - 1e-6 <= ev <= energy_roi[1] + 1e-6):
            continue
        d = ev_dirs.get(ev)
        if not d:
            continue
        f = _detector_files(os.path.join(info.path, d)).get(det)
        if not f:
            continue
        arr = read_bin(f, pix)
        if arr is None:
            continue
        # a truncated/partial raster can be shorter than the point cloud:
        # sum the rows that exist (same convention as get_xas)
        a = arr[mask[:arr.shape[0]]] if mask is not None else arr
        s = a.sum(axis=0, dtype=np.float64)
        spec = s if spec is None else spec + s
        evs.append(ev)
        if len(evs) == 1:
            n_used = len(arr)
    if spec is None:
        return None
    if mask is not None:
        n_used = int(mask.sum())
    return spec, n_used, evs


# --------------------------------------------------------------------------- #
# k-means clustering: group pixels with similar per-pixel excitation spectra
# (stacks) so the viewer can isolate unique sample regions. Pure numpy:
# k-means++ init + Lloyd iterations with a fixed seed, so a given selection
# always yields the same labels. Results are disk-cached under
# preprocessed/cluster/ and referenced from the spectrum endpoints by token
# (ctok=) plus cluster ids (cl=), which become a per-pixel mask.
# --------------------------------------------------------------------------- #

_CLUSTER_RE = re.compile(r"^[0-9a-f]{16,64}$")
_CLUSTER_MEM: dict = {}      # token -> record (bounded, oldest evicted)
_CLUSTER_MEM_MAX = 4
CLUSTER_KMAX = 12


def _cluster_disk_path(info, token: str) -> str | None:
    pp = _preprocessed_dir(info)
    return os.path.join(pp, "cluster", token + ".npz") if pp else None


def _cluster_mem(token: str):
    return _CLUSTER_MEM.get(token)


def _cluster_mem_put(token: str, rec: dict) -> None:
    _CLUSTER_MEM[token] = rec
    while len(_CLUSTER_MEM) > _CLUSTER_MEM_MAX:
        _CLUSTER_MEM.pop(next(iter(_CLUSTER_MEM)))


def _cluster_token(info, det, energy_roi, norm, k, map_roi, map_poly, mtimes,
                   ev=None, d=0):
    parts = [str(CLUSTER_MATH_VER), info.path, det, norm, str(k), str(d),
             "" if energy_roi is None
             else f"{energy_roi[0]:g},{energy_roi[1]:g}",
             "" if ev is None else f"ev={ev:g}",
             "" if not map_roi else ",".join(f"{v:g}" for v in map_roi),
             "" if not map_poly else
             ";".join(f"{p[0]:g},{p[1]:g}" for p in map_poly),
             ",".join(str(m) for m in mtimes)]
    return hashlib.sha1(_grid_key(*parts).encode()).hexdigest()[:24]


def _kpp_init(X, k, rng):
    """k-means++ seeding: first centre random, each next one sampled with
    probability proportional to its squared distance to the nearest centre."""
    n = len(X)
    i0 = int(rng.integers(n))
    centers = [X[i0]]
    d2 = ((X - X[i0]) ** 2).sum(1)
    for _ in range(1, k):
        tot = float(d2.sum())
        pick = rng.random() * tot if tot > 0 else rng.random()
        i = min(int(np.searchsorted(np.cumsum(d2), pick)), n - 1)
        centers.append(X[i])
        d2 = np.minimum(d2, ((X - X[i]) ** 2).sum(1))
    return np.asarray(centers)


def _kmeans(X, k, seed=0, iters=60, restarts=3):
    """Lloyd's algorithm with k-means++ init; returns (labels, centres,
    inertia). The ||x||^2 - 2xC + ||C||^2 expansion keeps the distance step
    to one N x k matmul instead of an N x k x D broadcast."""
    rng = np.random.default_rng(seed)
    x2 = (X * X).sum(1)
    best = None
    for _ in range(restarts):
        C = _kpp_init(X, k, rng)
        lab = None
        for _it in range(iters):
            d2 = x2[:, None] - 2.0 * (X @ C.T) + (C * C).sum(1)[None, :]
            lab = d2.argmin(1)
            newC = C.copy()
            for c in range(k):
                m = lab == c
                if m.any():
                    newC[c] = X[m].mean(0)
            if np.array_equal(newC, C):
                break
            C = newC
        d2 = x2[:, None] - 2.0 * (X @ C.T) + (C * C).sum(1)[None, :]
        inertia = float(np.maximum(d2.min(1), 0).sum())
        if best is None or inertia < best[2]:
            best = (lab, C, inertia)
    return best


#: Bumped when the clustering math changes, so labels cached under older
#: math (disk npz + the in-memory cache) are not served for the same
#: inputs. 2: validity is taken from the raw feature spectrum - maps used
#: to validate the centred PCA rows, silently dropping every pixel whose
#: total counts sat below the mean.
CLUSTER_MATH_VER = 2


def _raw_valid(X) -> np.ndarray:
    """Pixels whose RAW feature spectrum is finite and carries signal
    (stacks: counts inside the ROI; maps: total emission counts).

    This must be evaluated before any PCA projection: centring subtracts
    the mean pixel, so a centred row's sum compares against the mean
    pixel's - using it would silently drop every below-average pixel
    (about half of a Poisson-like map) from the clusters."""
    return np.isfinite(X).all(1) & (X.sum(1) > 0)


def _cluster_normalize(X, norm):
    """shape: per-pixel L1 (spectral fingerprint, thickness-independent);
    zscore / logz: per-feature standardisation (brightness patterns)."""
    if norm == "shape":
        s = X.sum(1, keepdims=True)
        return X / np.where(s > 0, s, 1.0)
    Z = np.log1p(np.maximum(X, 0.0)) if norm == "logz" else X
    mu, sd = Z.mean(0), Z.std(0)
    return (Z - mu) / np.where(sd > 1e-12, sd, 1.0)


#: max PCA components for the map/survey full-spectrum features (the SDD has
#: 256 channels, the XEOL 2048; more components than that is a no-op)
CLUSTER_PCA_MAX = 64


def _cluster_pca(X, d):
    """Deterministic PCA projection of an N x D feature matrix onto d
    components. Exact covariance eigendecomposition (numpy ``eigh`` - bitwise
    reproducible across processes for the same input), axis signs fixed by
    the largest-magnitude loading so the projection does not depend on LAPACK
    sign conventions. Returns ``(Xt, explained_var_ratio)`` with Xt centred;
    ``d <= 0`` keeps the raw (centred) features."""
    n = len(X)
    X = X - X.mean(0)
    d = int(max(0, min(int(d), min(X.shape[1] - 1, n - 1), CLUSTER_PCA_MAX)))
    if d <= 0:
        return X, np.zeros(0)
    D = X.shape[1]
    if D > 512:
        # XEOL-like wide rasters: a D x D covariance is too big; go through
        # the small n x n Gram matrix instead (same eigenvectors, transposed)
        G = X @ X.T
        w, U = np.linalg.eigh(G)            # ascending
        idx = np.arange(n - d, n)
        s = np.sqrt(np.maximum(w[idx], 0))  # singular values of X (unit-norm U)
        Xt = U[:, idx] * s[None, :]
        tot = float((X * X).sum())
        evr = (s * s / tot) if tot > 0 else np.zeros(d)
        return Xt, evr
    Cov = X.T @ X
    w, V = np.linalg.eigh(Cov)              # ascending eigenvalues; w IS the
    idx = np.arange(D - d, D)               # squared singular value of X
    s2 = np.maximum(w[idx], 0)
    Xt = X @ V[:, idx]                      # scores, centred
    # sign convention: largest-magnitude entry of each component positive
    load = V[:, idx]
    signs = np.sign(load[np.argmax(np.abs(load), axis=0), np.arange(d)])
    signs[signs == 0] = 1.0
    Xt = Xt * signs[None, :]
    tot = float((X * X).sum())
    evr = (s2 / tot) if tot > 0 else np.zeros(d)
    return Xt, evr


def _map_cluster_features(info, det, ev=None):
    """Per-pixel full emission spectra of one detector raster (maps and
    surveys): counts over every channel, one row per pixel. Returns
    ``(X, n_pts, ev_used, mtime)``."""
    probe, ev_used = _resolve_probe(info, ev)
    det_files = _detector_files(probe)
    if det not in det_files:
        raise UnsupportedScan(f"detector {det} not found in {probe}")
    f = det_files[det]
    arr = read_bin(f, XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS)
    if arr is None:
        raise UnsupportedScan("detector file unreadable")
    X = arr.astype(np.float64)
    try:
        mt = int(os.path.getmtime(f))
    except OSError:
        mt = 0
    return X, len(arr), ev_used, mt


def _label_grid(x, y, labels, k, bins=MAX_GRID_BINS, step: float | None = None,
                extent=None):
    """Majority-vote cluster label per display cell, with the same layout
    rules as make_grid (so the overlay aligns with the map raster); -1 where
    no clustered point falls into the cell. The layout (extent, cell size)
    comes from ALL finite points - the clustered subset alone can be too
    sparse to infer the measurement step. ``extent`` overrides the layout
    with the displayed map's own (x0, x1, y0, y1): an interrupted recording
    covers only part of the coordinate stream while the raster on screen
    (e.g. the RGB composite) spans the full extent, and binning onto the
    displayed layout keeps the overlay cell-aligned - cells the recording
    never reached stay -1."""
    # the labels live on the value stream: an interrupted recording stops
    # short of the coordinate stream (see _region_mask) - bin the overlap
    n = min(len(x), len(y), len(labels))
    x, y, labels = x[:n], y[:n], labels[:n]
    fin = np.isfinite(x) & np.isfinite(y)
    if not fin.any():
        return np.full((8, 8), -1, np.int8), [0, 1, 0, 1]
    xa, ya = x[fin], y[fin]
    if extent is None:
        x0, x1 = float(xa.min()), float(xa.max())
        y0, y1 = float(ya.min()), float(ya.max())
    else:
        x0, x1, y0, y1 = (float(v) for v in extent)
    if x0 == x1:
        x1 = x0 + 1
    if y0 == y1:
        y1 = y0 + 1
    extent = [x0, x1, y0, y1]
    bins = int(max(8, min(bins, MAX_GRID_BINS)))
    base = max(x1 - x0, y1 - y0) / bins
    # same cell-size rule as make_grid: never finer than the measurement
    # spacing, and callers pass the known step so layouts match the map
    sx, sy = (float(step), float(step)) if step else _infer_steps(xa, ya)
    px = max(base, sx or 0.0)
    py = max(base, sy or 0.0)
    nx = int(max(8, min(MAX_GRID_BINS, round((x1 - x0) / px))))
    ny = int(max(8, min(MAX_GRID_BINS, round((y1 - y0) / py))))
    flat = _bin_xy(xa, ya, x0, (x1 - x0) / nx, y0, (y1 - y0) / ny, nx, ny)
    counts = np.zeros((k, ny * nx))
    lab = labels[fin]
    sel = lab >= 0
    flat_s = flat[sel]
    for c in range(k):
        counts[c] = np.bincount(flat_s[lab[sel] == c], minlength=nx * ny)
    grid = np.where(counts.max(0) > 0, counts.argmax(0), -1).astype(np.int8)
    # rows = y, row 0 = ymax (image convention), like make_grid
    return np.ascontiguousarray(grid.reshape(ny, nx)[::-1]), extent


def _stack_cluster_features(info, det, energy_roi):
    """Per-pixel XRF-ROI-summed intensity at each completed excitation energy
    (stacks): rows = energies, columns = points; transposed to N x E by the
    caller. Returns ``(X, energies, mtimes, n_pts)``."""
    pix = XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS
    ev_dirs = _ev_dirs(info.path)
    x, _y = get_xy(info)
    n_pts = len(x)
    # per-pixel feature at each energy: the XRF-ROI-summed intensity (the
    # same emission window get_xas integrates, per detector calibration)
    ch = ev_roi_channels(calibration_for(info)[det]["profile"],
                         *DEFAULT_XRF_ROI)
    rows, energies, mtimes = [], [], []
    for ev in info.completed_energies:
        if energy_roi is not None and \
                not (energy_roi[0] - 1e-6 <= ev <= energy_roi[1] + 1e-6):
            continue
        d = ev_dirs.get(ev)
        if not d:
            continue
        f = _detector_files(os.path.join(info.path, d)).get(det)
        if not f:
            continue
        arr = read_bin(f, pix)
        if arr is None:
            continue
        z = roi_sum(arr, *ch, bg=0)
        if z is None:
            continue
        row = np.full(n_pts, np.nan)
        m = min(len(z), n_pts)           # truncated raster: rest stays NaN
        row[:m] = z[:m]
        rows.append(row)
        energies.append(ev)
        try:
            mtimes.append(os.path.getmtime(f))
        except OSError:
            mtimes.append(0)
    if len(rows) < 2:
        raise UnsupportedScan(
            f"detector {det} has data at fewer than 2 energies here")
    X = np.vstack(rows).T.astype(np.float64)          # N x E
    return X, energies, mtimes, n_pts


def run_cluster(info, det, energy_roi=None, k=4, norm="shape",
                map_roi=None, map_poly=None, elbow=0, kmax=CLUSTER_KMAX,
                ev=None, d=8, shift=False, shift_offset=0.0,
                slip=0.0, map_extent=None):
    """Group pixels with similar emission behaviour of one detector:

    - stacks: per-pixel excitation spectra (XRF-ROI intensity vs energy,
      optionally inside ``energy_roi``);
    - maps/surveys: the full per-pixel emission spectrum (all channels),
      PCA-reduced to ``d`` components (``d <= 0`` clusters the raw channels)
      at the excitation energy ``ev`` (nearest completed one when not exact).

    ``shift`` applies the serpentine stream-shift correction to the label
    grid: the scan-wide stream lag (``estimate_stream_shift``, cached)
    resamples the per-point label stream exactly like the intensity map it
    overlays. Labels are categorical, so the resample is integer
    (nearest-recording) only. ``shift_offset`` is the user's fine-tuning
    nudge in stream samples, added to the measured lag - exactly like the
    intensity map's. ``slip`` is the drift term (linear ramp across the
    raster height), like the intensity map's. The cached labels (and the
    token) stay raw - the correction is a display-time transform.

    Returns the label grid, cache token, centroids and inertia; ``elbow``
    adds the k=1..kmax inertia curve for the elbow pick."""
    if info.kind not in ("stack", "map"):
        raise UnsupportedScan(f"cannot cluster a '{info.kind}' dataset")
    if det not in info.detectors:
        raise UnsupportedScan(f"detector {det} not in {info.detectors}")
    if norm not in ("shape", "zscore", "logz"):
        raise UnsupportedScan(f"unknown normalisation {norm!r}")
    x, y = get_xy(info)
    n_pts = len(x)
    evr: list[float] = []
    ev_used = None
    if info.kind == "stack":
        X, energies, mtimes, n_pts = _stack_cluster_features(
            info, det, energy_roi)
        valid = _raw_valid(X)
        token = _cluster_token(info, det, energy_roi, norm, k,
                               map_roi, map_poly, mtimes)
    else:
        X, n_pts, ev_used, mt = _map_cluster_features(info, det, ev)
        energies = [] if ev_used is None else [float(ev_used)]
        mtimes = [mt]
        token = _cluster_token(info, det, energy_roi, norm, k,
                               map_roi, map_poly, mtimes, ev=ev_used, d=d)
        # validity from the RAW emission spectrum, before the PCA projection
        # centres the rows (see _raw_valid)
        valid = _raw_valid(X)
        # PCA before normalisation: the projection is what k-means sees, so
        # the cache token (which includes d) pins the exact feature space
        X, e = _cluster_pca(X, d)
        evr = [float(v) for v in e]
    # an interrupted recording stops short of the coordinate stream: the
    # features, the labels and the region mask all live on the recorded
    # part - the unrecorded tail has no spectrum to cluster
    n = min(int(n_pts), len(x), len(y))
    x, y, X, valid = x[:n], y[:n], X[:n], valid[:n]
    n_pts = n
    rmask = _mask_for(x, y, map_roi, map_poly)
    if rmask is not None:
        valid = valid & rmask
    rec = _cluster_mem(token)
    if rec is None:
        p = _cluster_disk_path(info, token)
        if p and os.path.exists(p):
            with np.load(p) as z:
                rec = {"labels": z["labels"], "centroid": z["centroid"],
                       "energies": z["energies"],
                       "counts": [int(v) for v in z["counts"]],
                       "inertia": float(z["inertia"]), "k": int(z["k"]),
                       "norm": str(z["norm"].tolist()),
                       "mtimes": [int(v) for v in z["mtimes"]]}
            _cluster_mem_put(token, rec)
    if rec is None:
        if int(valid.sum()) < 4:
            raise UnsupportedScan("not enough valid pixels to cluster")
        k_eff = int(max(2, min(int(k), int(valid.sum()))))
        Xv = X[valid]
        lab, _C, inertia = _kmeans(_cluster_normalize(Xv, norm), k_eff)
        labels = np.full(n_pts, -1, dtype=np.int8)
        labels[valid] = lab.astype(np.int8)
        counts = [int((lab == c).sum()) for c in range(k_eff)]
        centroid = np.stack([Xv[lab == c].mean(0) if counts[c]
                             else np.zeros(X.shape[1])
                             for c in range(k_eff)])
        rec = {"labels": labels, "centroid": centroid,
               "energies": np.asarray(energies), "counts": counts,
               "inertia": inertia, "k": k_eff, "norm": norm,
               "mtimes": mtimes}
        _cluster_mem_put(token, rec)
        if p:
            try:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                np.savez(p + ".tmp.npz", labels=rec["labels"],
                         centroid=centroid,
                         energies=np.asarray(energies),
                         counts=np.asarray(counts),
                         inertia=np.asarray(inertia),
                         k=np.asarray(k_eff), norm=np.asarray(norm),
                         mtimes=np.asarray(mtimes))
                os.replace(p + ".tmp.npz", p)
            except OSError:
                pass                             # cache is best-effort
    # the label grid follows the displayed map's layout when given: on an
    # interrupted recording the label stream stops short of the coordinate
    # stream, while the raster on screen (e.g. the RGB composite) spans the
    # full extent - binning onto that extent keeps the overlay cell-aligned
    grid, extent = _label_grid(x, y, rec["labels"], rec["k"],
                               step=getattr(info, "step_mm", None),
                               extent=map_extent)
    # stream-shift correction: the intensity map the overlay replaces is
    # resampled along the acquisition stream, so the labels must follow the
    # same resample or the cluster boundaries sit off the sample edges.
    # Labels are categorical: integer (nearest-recording) resample only.
    # The correction is a display-time transform - the cached labels (and
    # the token) stay raw.
    shift_info = None
    if shift:
        try:
            soff = _clamp_shift_offset(shift_offset)
            slp = _clamp_slip(slip)
            rep = estimate_stream_shift(info, det)
            # a map's label stream is the single-energy recording: it
            # corrects with that energy's own measured lag; a stack's
            # labels come from the energy-integrated spectrum, so
            # ev_used is None there and the pooled lag applies
            lag, source = _per_energy_lag(rep, ev_used)
            shift_info = dict(rep, fractional=False, offset=soff, slip=slp,
                              lag_applied=lag, lag_source=source)
            if shift_info.get("applied") and lag is not None:
                lab = _streamshift.resample_stream(
                    np.asarray(rec["labels"], dtype=np.float64),
                    _slip_lag(info, lag, soff, slp, rep.get("step_x_mm"),
                              n=len(rec["labels"])),
                    fractional=False)
                grid, extent = _label_grid(
                    x, y, np.where(np.isfinite(lab), lab, -1.0), rec["k"],
                    step=getattr(info, "step_mm", None),
                    extent=map_extent)
        except UnsupportedScan as exc:
            # a failed shift measurement must not lose the clustering result
            shift_info = {"applied": False, "note": str(exc)}
    out = {
        "key": token, "k": rec["k"], "norm": rec["norm"],
        "energies": [float(e) for e in rec["energies"]],
        "counts": list(rec["counts"]),
        "centroid": [[float(v) for v in row] for row in rec["centroid"]],
        "inertia": rec["inertia"],
        "n_valid": int((rec["labels"] >= 0).sum()), "n_total": n_pts,
        "gw": grid.shape[1], "gh": grid.shape[0], "extent": extent,
        "grid": base64.b64encode(grid.tobytes()).decode(),
    }
    if info.kind != "stack":
        # the map/survey fingerprint is a PCA projection: report how much of
        # the spectral variance it keeps so the choice of d is visible
        out["explained"] = evr
    if shift_info is not None:
        out["shift"] = shift_info
    if elbow:
        # the same raw-validity mask the clustering itself used
        Xn = _cluster_normalize(X[valid], norm)
        kmax = int(max(2, min(int(kmax), CLUSTER_KMAX)))
        curve = [0.0]
        for kk in range(2, kmax + 1):
            _, _, ine = _kmeans(Xn, kk, restarts=1)
            curve.append(ine)
        out["elbow"] = curve
    return out


def cluster_point_mask(info, ctok, ids, map_roi=None, map_poly=None):
    """Per-pixel boolean mask for a cached cluster run: the points whose
    label is in ``ids``, intersected with the map-region mask."""
    if not ctok or not _CLUSTER_RE.match(ctok):
        raise UnsupportedScan("bad cluster token")
    rec = _cluster_mem(ctok)
    if rec is not None:
        labels = rec["labels"]
    else:
        p = _cluster_disk_path(info, ctok)
        if not (p and os.path.exists(p)):
            raise UnsupportedScan("cluster cache missing; re-run clustering")
        with np.load(p) as z:
            labels = z["labels"]
    m = np.isin(labels, [int(i) for i in ids])
    x, y = get_xy(info)
    # the labels live on the value stream, the coordinates may run further
    # on an interrupted scan (see _region_mask)
    n = min(len(labels), len(x), len(y))
    m = m[:n]
    r = _region_mask(x, y, n, map_roi, map_poly)
    return m & r if r is not None else m


def get_fit_spectrum(info, det="sdd3", ev=None, lines=None, map_roi=None,
                     map_poly=None, energy_roi=None, cluster_mask=None):
    """XRF spectrum fit, sgmxrf-style: weighted NNLS of the pixel-summed
    spectrum (sgmcore.xrf.fit_spectrum, Poisson + 2% systematic floor) with
    1-sigma amplitude errors from the active-set normal matrix (the
    sgmxrf.spectrum.fit_with_errors recipe, inlined to stay sgmcore-only).

    Returns per-component curves (amp x design column) so the client can show
    the individual peaks; background/noise columns are excluded there.
    ``map_roi`` / ``map_poly`` restrict the summed spectrum (and hence the
    fit) to the points inside that map region (rectangle / lasso polygon);
    ``energy_roi`` (stacks only) restricts it to the excitation energies in
    that window, summed over the stack."""
    synthetic = False
    try:
        res, lines = _get_fit_result(info, det, ev, lines)
    except UnsupportedScan:
        if info.kind != "stack":
            raise
        # Cold fit cache on a stack: the panel's fit is the NNLS of exactly
        # this summed spectrum, so fit it directly instead of failing -
        # restricted to the energy window / map region / single energy when
        # asked for.
        win = (energy_roi if energy_roi is not None
               else (ev, ev) if ev is not None else None)
        summed = _stack_window_spectrum(info, det, win, map_roi, map_poly,
                                        cluster_mask)
        if summed is None:
            raise
        spec0, n0, evs = summed
        if energy_roi is not None or ev is not None:
            exc0 = float(np.mean(evs))
        else:
            try:
                exc0 = _excitation_ev(info, None)
            except UnsupportedScan:
                exc0 = float(np.mean(evs))
        cfg = _normalize_lines(lines)
        res = {"spec": spec0, "n": n0, "excitation": exc0,
               "era": calibration_for(info)[det].get("era"),
               "ev": ev, "src": None, "fit_config": list(cfg)}
        lines = cfg
        synthetic = True
    from sgmcore.xrf import fit_spectrum, ELASTIC_PILEUP, PILEUP_LINES

    cal = calibration_for(info)[det]
    prof = cal["profile"]
    config = list(res.get("fit_config") or lines)
    try:
        from sgmcore.xrf import LINES as _ALL_LINES
        allowed_lines = set(_ALL_LINES.keys())
    except Exception:
        allowed_lines = set(FIT_LINES)
    fit_lines = [n for n in config if n in allowed_lines]
    features = set(config)
    include_elastic = "ELASTIC" in features
    include_noise = "NOISE" in features
    include_background = "BACKGROUND" in features
    include_pileup = "PILEUP" in features
    model_lines = list(fit_lines)
    if include_pileup:
        # PU_* fixed-energy sum peaks + PUE<k>_<C|O> excitation-dependent
        # elastic pile-up columns (see the per-energy fit path); on a stack's
        # summed spectrum the PUE columns sit at the mean excitation - the
        # energy spread across the stack (~±25 eV on a measured stack) is small versus
        # the ~130 eV pile-up widths, so one column per name suffices
        model_lines += list(PILEUP_LINES.keys()) + list(ELASTIC_PILEUP)
    spec = np.asarray(res["spec"], dtype=np.float64)
    n_used = res["n"]
    exc = res["excitation"]
    if (energy_roi is not None and info.kind == "stack" and ev is None
            and not synthetic):
        # sum only the excitation energies inside the window (the spectrum
        # panel's "Σ energy range"), then fit that summed spectrum
        summed = _stack_window_spectrum(info, det, energy_roi,
                                        map_roi, map_poly, cluster_mask)
        if summed is None:
            raise UnsupportedScan(
                f"detector {det} has no data in the selected energy window")
        spec, n_used, evs = summed
        exc = float(np.mean(evs))
    elif (map_roi or map_poly or cluster_mask is not None) and res.get("src"):
        # the spectrum-panel fit is a fresh fit to the summed spectrum, so
        # re-read the raster and sum only the region's points: that is
        # exactly "fit this region only" (skipped on the synthetic res,
        # which already carries the region-restricted sum)
        arr = read_bin(res["src"],
                       XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS)
        if arr is None:
            raise UnsupportedScan("detector file unreadable for map region")
        x, y = get_xy(info)
        mask = _region_mask(x, y, min(len(arr), len(x), len(y)),
                            map_roi, map_poly, cluster_mask)
        spec = (arr[mask].sum(axis=0, dtype=np.float64)
                if mask.any() else np.zeros(len(spec)))
        n_used = int(mask.sum())
    floor = 0.02
    fit, design = fit_spectrum(spec, exc, prof, model_lines,
                               orders=(1, 2, 3, 4, 5) if include_elastic else (),
                               background=include_background,
                               noise=include_noise,
                               floor=floor)
    names = fit.names

    # 1-sigma amplitude errors from the weighted normal matrix of the
    # active (nonzero) set, inflated by model misfit
    lo, hi = prof.threshold_ch, len(spec)
    errs = _active_set_errors(fit, design, spec, floor, lo, hi)

    components = {nm: (float(fit.amplitudes[i]) * design[nm]).tolist()
                  for i, nm in enumerate(names)}
    amps = {nm: float(a) for nm, a in zip(names, fit.amplitudes) if a > 0.0}
    energy = np.asarray(prof.energy_of(np.arange(len(spec))))
    return {"energy": energy.tolist(), "data": spec.tolist(),
            "model": fit.model.tolist(), "components": components,
            "amps": amps, "errs": errs, "chi2": fit.reduced_chi2,
            "lines": names, "detector": det, "era": res.get("era"),
            "ev": res["ev"], "excitation": exc, "n": n_used,
            "fit_lines": fit_lines}


def fit_trial(info, det="sdd3", ev=None, lines=None, features=None,
              priors=None):
    """Trial fit for the fit-configuration window (Phase E): a fresh weighted
    NNLS of the pixel-summed spectrum with the window's current selection and
    optional start-intensity priors.

    Deliberately independent of the production fit cache and of the
    per-pixel map fit: the window only *previews* (XRF_VIEWER_PLAN.md Phase
    E); the production fit stays the scientist's explicit "run fit", plain
    NNLS. ``priors`` ({line: target amplitude}) steer ambiguous amplitudes -
    at the plain-fit amplitudes they change nothing, so the client can
    multiply the returned ``plain_amps`` by the start sliders and x1.0
    reproduces the plain fit exactly.

    Returns the displayed fit (``model``/``components``/``amps`` reflect the
    priors when given) plus ``plain_amps`` (the no-priors amplitudes) and
    the spectrum skeleton shared with :func:`get_xrf_sum`."""
    from sgmcore.xrf import (fit_spectrum, LINES as _ALL_LINES,
                             PILEUP_LINES, ELASTIC_PILEUP)

    if info.kind == "stack" and ev is None:
        # stack roots carry no detector raster: sum the energy directories
        summed = _stack_window_spectrum(info, det, None, None, None, None)
        if summed is None:
            raise UnsupportedScan(
                f"detector {det} has no data in this scan")
        spec, n_used, evs = summed
        exc = float(np.mean(evs)) if len(evs) else None
        ev_used = None
    else:
        try:
            probe, ev_used = _resolve_probe(info, ev)
        except UnsupportedScan:
            # flat map: no eV directories, detector files sit at the root
            # (same fallback as _guess_spectrum)
            probe, ev_used = _resolve_probe(info, None)
        det_files = _detector_files(probe)
        if det not in det_files:
            raise UnsupportedScan(f"detector {det} not found in {probe}")
        arr = read_bin(det_files[det],
                       XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS)
        if arr is None:
            raise UnsupportedScan("detector file unreadable")
        # sum in float64 straight from the uint32 raster: no full-size
        # float64 copy (trial fits run on every parameter tweak; a big
        # map's copy would OOM the 4G web job - 2026-12-16)
        spec = arr.sum(axis=0, dtype=np.float64)
        n_used = len(arr)
        try:
            # the requested energy IS the excitation (peak_report's
            # convention); otherwise the scan's own resolved energy
            exc = (float(ev) if ev is not None
                   else _excitation_ev(info, ev_used))
        except UnsupportedScan:
            exc = None
    if exc is None:
        raise UnsupportedScan(
            "no excitation energy for this scan - cannot build the fit model")

    cal = calibration_for(info)[det]
    prof = cal["profile"]
    # the caller validates the selection; filter defensively, keep order
    fit_lines = [n for n in (lines or []) if n in _ALL_LINES]
    feats = set(features or [])
    model_lines = list(fit_lines)
    if "PILEUP" in feats:
        model_lines += list(PILEUP_LINES.keys()) + list(ELASTIC_PILEUP)
    kwargs = dict(orders=(1, 2, 3, 4, 5) if "ELASTIC" in feats else (),
                  background="BACKGROUND" in feats,
                  noise="NOISE" in feats, floor=0.02)

    # plain fit first: its amplitudes are the x1.0 baseline the start
    # sliders multiply (client-side), and the identity property of the
    # priors makes x1.0 a no-op on the steered fit
    fit0, design0 = fit_spectrum(spec, exc, prof, model_lines, **kwargs)
    plain_amps = {nm: float(a)
                  for nm, a in zip(fit0.names, fit0.amplitudes) if a > 0.0}
    if priors:
        fit, design = fit_spectrum(spec, exc, prof, model_lines,
                                   priors=priors, **kwargs)
    else:
        fit, design = fit0, design0
    names = fit.names
    components = {nm: (float(fit.amplitudes[i]) * design[nm]).tolist()
                  for i, nm in enumerate(names)}
    amps = {nm: float(a) for nm, a in zip(names, fit.amplitudes) if a > 0.0}
    energy = np.asarray(prof.energy_of(np.arange(len(spec))))
    return {"energy": energy.tolist(), "data": spec.tolist(),
            "model": fit.model.tolist(), "components": components,
            "amps": amps, "plain_amps": plain_amps,
            "chi2": fit.reduced_chi2, "lines": names,
            "detector": det, "era": cal.get("era"), "ev": ev_used,
            "excitation": exc, "n": n_used, "fit_lines": fit_lines}


def get_xrf_sum(info, det="sdd3", ev=None, map_roi=None, map_poly=None,
                energy_roi=None, cluster_mask=None):
    """Pixel-summed XRF spectrum with NO fit: read the detector raster, sum
    over pixels, calibrate to energy. This is the raw 'data (sum)' curve the
    fit panel draws, returned without the NNLS part (the slow bit) so the
    spectrum can be shown the moment a map opens instead of after a fit runs.
    Same energy/data skeleton as get_fit_spectrum minus the fit fields; the
    client draws it and overlays the fit when that lands. ``map_roi`` /
    ``map_poly`` sum only the points inside that map region; ``energy_roi``
    (stacks only) sums only the excitation energies in that window."""
    if getattr(info, "source", "gen3") == "nxs":
        # gen1/2 (GEN12_PLAN.md G1/G2): no spatial region, cluster mask or
        # single excitation energy to restrict - a stack sums over the
        # excitation energies (the Σ window is the only axis there is), a
        # cmesh raster sums over every fly-raster point (no excitation axis).
        if info.kind not in ("stack", "map"):
            raise UnsupportedScan(
                "XRF spectrum needs an energy scan or a cmesh raster")
        if map_roi or map_poly or cluster_mask is not None or ev is not None:
            raise UnsupportedScan(
                "gen1/2 .nxs scans have no map region, cluster mask or "
                "single energy to restrict"
                + (" - use the Σ energy window (energy_roi) instead"
                   if info.kind == "stack" else
                   " - the sum covers every fly-raster point"))
        if info.kind == "map" and energy_roi is not None:
            raise UnsupportedScan(
                "a cmesh fly-raster has no excitation axis - the Σ window "
                "applies to energy scans; the raster sum covers every point")
        return _get_xrf_sum_nxs(info, det, energy_roi)
    if info.kind == "stack" and ev is None:
        # stack roots carry no detector raster (only h5 + per-energy dirs):
        # sum the energy directories directly, restricted to ``energy_roi``
        # when given (all completed energies otherwise)
        summed = _stack_window_spectrum(info, det, energy_roi,
                                        map_roi, map_poly, cluster_mask)
        if summed is None:
            raise UnsupportedScan(
                f"detector {det} has no data in the selected energy window")
        spec, n_used, _evs = summed
        cal = calibration_for(info)[det]
        energy = np.asarray(cal["profile"].energy_of(np.arange(len(spec))))
        return {"energy": energy.tolist(), "data": spec.tolist(),
                "detector": det, "era": cal.get("era"),
                "ev": None, "excitation": None, "n": n_used}
    try:
        probe, ev_used = _resolve_probe(info, ev)
    except UnsupportedScan:
        # flat map: no eV directories, the detector files sit at the root -
        # the same fallback _guess_spectrum uses, so an explicit excitation
        # energy resolves to the very spectrum the calibration determination
        # consumed instead of failing (the overlay on the calibration tab
        # fetches at the determination's canonical energy)
        probe, ev_used = _resolve_probe(info, None)
    det_files = _detector_files(probe)
    if det not in det_files:
        raise UnsupportedScan(f"detector {det} not found in {probe}")
    arr = read_bin(det_files[det],
                   XEOL_PIXELS if det.startswith("xeol") else SDD_PIXELS)
    if arr is None:
        raise UnsupportedScan("detector file unreadable")
    cal = calibration_for(info)[det]
    if map_roi or map_poly or cluster_mask is not None:
        x, y = get_xy(info)
        # the recorded part of the stream: an interrupted recording stops
        # short of the coordinate stream (see _region_mask)
        mask = _region_mask(x, y, min(len(arr), len(x), len(y)),
                            map_roi, map_poly, cluster_mask)
        spec = (arr[mask].sum(axis=0, dtype=np.float64)
                if mask.any() else np.zeros(arr.shape[1]))
        n_used = int(mask.sum())
    else:
        spec = arr.sum(axis=0, dtype=np.float64)
        n_used = len(arr)
    energy = np.asarray(cal["profile"].energy_of(np.arange(len(spec))))
    try:
        exc = _excitation_ev(info, ev_used)
    except UnsupportedScan:
        exc = None
    return {"energy": energy.tolist(), "data": spec.tolist(),
            "detector": det, "era": cal.get("era"),
            "ev": ev_used, "excitation": exc, "n": n_used}


def sdd_geometry(info):
    """Scattering-geometry description of the scan's SDDs, following x-ray
    scattering convention: each detector sits at a position on the sphere
    around the sample, given by the scattering angle 2θ (= polar angle from
    the incident beam axis) and the azimuth φ measured from the polarization
    direction, plus its relative Thomson-scattering strength. Detector labels
    are identities; the position of each label depends on the scan era (the
    2026-07-01 rearrangement), so every record carries ``era`` and the
    era-correct ``position``.

    The elastic momentum transfer follows from the excitation energy:
    q = (4π/λ_exc)·sin(2θ/2) [Å⁻¹]; since it only scales with 1/λ, the
    client computes it from ``two_theta_deg`` at whatever excitation is
    currently selected."""
    try:
        from sgmcore.config import SDD_PLACEMENTS, detector_spec, thomson_factor
    except ImportError:  # pragma: no cover - sgmcore-free fallback: no angles
        SDD_PLACEMENTS, detector_spec, thomson_factor = None, None, None
    acquired = info.acquired or date.today()
    era = sdd_era(acquired)
    out = []
    for det in info.detectors:
        if not det.startswith("sdd"):
            continue
        rec = {"det": det, "era": era,
               "position": SDD_PLACEMENTS[era][det][0]
               if SDD_PLACEMENTS and det in SDD_PLACEMENTS[era] else None}
        if detector_spec is not None:
            spec = detector_spec(det, acquired)
            rec.update({"position": spec.description,
                        "two_theta_deg": spec.polar_deg,
                        "azimuth_deg": spec.azimuth_deg,
                        "distance_mm": spec.distance_mm,
                        "thomson": (thomson_factor(spec)
                                    if thomson_factor else None)})
        out.append(rec)
    return out


# --------------------------------------------------------------------------- #
# fit-intensity XAS: one selected component's per-pixel amplitude, summed over
# the map pixels, for every (detector, excitation energy) of a stack. The
# per-(det, ev) NNLS fits are the map fits, disk-cached under preprocessed/,
# so a re-run after a restart is nearly free. Runs as one background job with
# progress; a typical stack (a few hundred energies x 4 detectors, small
# rasters) takes minutes on the first pass and seconds afterwards.
# --------------------------------------------------------------------------- #

_LINE_XAS: dict = {}
_LINE_XAS_LOCK = threading.Lock()
_LINE_XAS_MAX = 4
_LINE_XAS_ABANDON = 60.0     # s without a status poll: a running job stops


def _line_xas_key(info, lines=None, map_roi=None, map_poly=None):
    # no ``line`` in the key: the fits do not depend on which line is shown,
    # so one job per (scan, fit settings, region) serves every line's curve
    tag = ""
    if map_roi:
        tag += "|mroi=" + ",".join(f"{float(v):.6g}" for v in map_roi)
    if map_poly:
        tag += "|mpoly=" + ";".join(f"{float(p[0]):.6g},{float(p[1]):.6g}"
                                    for p in map_poly)
    return (info.path, ",".join(_normalize_lines(lines)) + tag)


def _fit_component_columns(res, comp) -> list[int]:
    """Design-matrix column indices of one component (line name or group),
    mirroring _fit_component_z's grouping rules."""
    names = res["lines"]
    if comp in names:
        return [names.index(comp)]
    if comp == "elastic":
        idx = [i for i, n in enumerate(names) if n.startswith("elastic")]
        if not idx:
            raise UnsupportedScan("no elastic column in fit model")
        return idx
    prefixes = {"background": ("bg",), "noise": ("noise",),
                "pileup": ("PU_", "PUE")}
    pref = prefixes.get(comp)
    if not pref:
        raise UnsupportedScan(f"component {comp} not in fit model")
    idx = [i for i, n in enumerate(names) if n.startswith(pref)]
    if not idx:
        raise UnsupportedScan(f"no {comp} columns in fit model")
    return idx


def _fit_component_sum(res, comp, mask=None) -> float:
    """Component amplitude summed over pixels (counts); ``mask`` restricts
    the sum to a map-ROI subset of the pixels."""
    idx = _fit_component_columns(res, comp)
    a = res["amps"][:, idx]
    if mask is not None:
        a = a[mask]
    return float(a.sum(dtype=np.float64))


def _fit_component_sums(res, mask=None) -> dict:
    """Every component's amplitude summed over pixels: each fitted column
    plus the elastic/background/noise/pileup groups the model contains.
    Same numbers as ``_fit_component_sum`` per component."""
    a = res["amps"]
    if mask is not None:
        a = a[mask]
    col = a.sum(axis=0, dtype=np.float64)
    out = {nm: float(col[i]) for i, nm in enumerate(res["lines"])}
    for grp in ("elastic", "background", "noise", "pileup"):
        try:
            out[grp] = float(col[_fit_component_columns(res, grp)].sum())
        except UnsupportedScan:
            pass
    return out


def line_xas_status(info, line, lines=None, map_roi=None, map_poly=None) -> dict:
    with _LINE_XAS_LOCK:
        j = _LINE_XAS.get(_line_xas_key(info, lines, map_roi, map_poly))
        if j is None:
            return {"state": "idle"}
        j["last_poll"] = time.monotonic()
        out = {"state": j["state"], "done": j["done"], "total": j["total"],
               "error": j.get("error"), "result": None}
        if j["state"] == "done":
            curves = j["comps"].get(line)
            if curves is None:
                out.update(state="error",
                           error=f"component {line} not in fit model")
            else:
                out["result"] = {"line": line, **j["base"],
                                 "intensities": curves}
        return out


def start_line_xas(info, line, lines=None, map_roi=None, map_poly=None) -> str:
    """Launch the stack-wide component-fit job for this scan and fit
    settings unless it is already running or done. The job computes every
    component, so any ``line`` is answered from it."""
    if info.kind != "stack":
        raise UnsupportedScan("fit-intensity XAS needs an energy stack")
    lines = _normalize_lines(lines)
    key = _line_xas_key(info, lines, map_roi, map_poly)
    with _LINE_XAS_LOCK:
        j = _LINE_XAS.get(key)
        if j is not None and j["state"] in ("running", "done"):
            j["last_poll"] = time.monotonic()
            return j["state"]
        _LINE_XAS[key] = {"state": "running", "done": 0, "total": 0,
                          "error": None, "comps": None, "base": None,
                          "last_poll": time.monotonic()}
        while len(_LINE_XAS) > _LINE_XAS_MAX:      # evict oldest done entry
            for k in list(_LINE_XAS):
                if k != key and _LINE_XAS[k]["state"] == "done":
                    del _LINE_XAS[k]
                    break
            else:
                break
    threading.Thread(target=_run_line_xas,
                     args=(info, key, lines, map_roi, map_poly),
                     daemon=True).start()
    return "running"


def _run_line_xas(info, key, lines=None, map_roi=None, map_poly=None) -> None:
    save_detector_status(info)      # record the calibration these fits use
    lines = _normalize_lines(lines)
    mask = _mask_for(*get_xy(info), map_roi, map_poly)
    try:
        energies = sorted(info.completed_energies)
        dets = [d for d in info.detectors if d.startswith("sdd")]
        if not energies:
            raise UnsupportedScan("stack has no completed energies")
        if not dets:
            raise UnsupportedScan("stack has no sdd detectors")
        # detector files can be missing mid-stack (e.g. an SDD added or
        # removed between energies): only fit the (det, ev) pairs that
        # actually exist, and pad the rest with 0.0 like get_xas does
        ev_dirs = _ev_dirs(info.path)
        avail = {}
        for ev in energies:
            map_dir = os.path.join(info.path, ev_dirs.get(ev, ""))
            try:
                avail[ev] = (set(_detector_files(map_dir))
                             if os.path.isdir(map_dir) else set())
            except Exception:
                avail[ev] = set()
        tasks = [(det, ev) for det in dets for ev in energies
                 if det in avail.get(ev, ())]
        with _LINE_XAS_LOCK:
            _LINE_XAS[key]["total"] = len(tasks)

        def abandoned() -> bool:
            with _LINE_XAS_LOCK:
                j = _LINE_XAS.get(key)
                return (j is None or time.monotonic() - j["last_poll"]
                        > _LINE_XAS_ABANDON)

        def one(task):
            det, ev = task
            if abandoned():
                return task, None, None
            try:
                res = _fit_cached(info, det, ev, lines)
                return task, _fit_component_sums(res, mask), res["n"]
            except UnsupportedScan:
                return task, None, None     # unreadable file: pad with 0.0

        # Many (det, ev) fits in flight at once so the shared worker pool
        # (sgmcore.nnls) stays busy: one small raster cannot fill it alone.
        from concurrent.futures import ThreadPoolExecutor
        from sgmcore.nnls import default_workers
        sums: dict = {}
        n_pixels = None
        done = 0
        with ThreadPoolExecutor(max_workers=max(4, 2 * default_workers())) as ex:
            for task, comp_sums, n in ex.map(one, tasks):
                if comp_sums is not None:
                    sums[task] = comp_sums
                    n_pixels = n
                done += 1
                with _LINE_XAS_LOCK:
                    if key in _LINE_XAS:
                        _LINE_XAS[key]["done"] = done
        if abandoned():
            # nobody has polled this job for a while (the page moved on):
            # drop it; finished fits are on disk, so a re-request resumes
            with _LINE_XAS_LOCK:
                _LINE_XAS.pop(key, None)
            return
        comps = sorted({c for s in sums.values() for c in s})
        curves = {c: {det: [sums.get((det, ev), {}).get(c, 0.0)
                            for ev in energies] for det in dets}
                  for c in comps}
        base = {"energies": energies, "n_pixels": n_pixels,
                "detectors": dets,
                "mroi": list(map_roi) if map_roi else None,
                "mpoly": [list(p) for p in map_poly] if map_poly else None,
                "n_region": int(mask.sum()) if mask is not None else None}
        with _LINE_XAS_LOCK:
            if key in _LINE_XAS:
                _LINE_XAS[key].update(state="done", comps=curves, base=base)
    except Exception as exc:                       # surface via status; stay up
        with _LINE_XAS_LOCK:
            if key in _LINE_XAS:
                _LINE_XAS[key].update(state="error", error=str(exc))


def _mark_empty(grid, x, y, extent, mask):
    """Set bins with no valid map points to NaN so the client renders them
    as transparent background."""
    ny, nx = grid.shape
    x0, y0 = extent[0], extent[2]
    flat = _bin_xy(x[mask], y[mask], x0, (extent[1] - x0) / nx,
                   y0, (extent[3] - y0) / ny, nx, ny)
    counts = np.bincount(flat, minlength=nx * ny).reshape(ny, nx)
    grid[counts[::-1] == 0] = np.nan
    return grid





def xas_payload(result: dict) -> dict:
    """JSON-safe view of get_xas() (drops the binary grids)."""
    out = {k: v for k, v in result.items() if not k.startswith("_")}
    out["energies"] = [float(e) for e in out["energies"]]
    out["intensities"] = {d: [float(v) for v in s] for d, s in out["intensities"].items()}
    out["mcc_cols"] = [[float(v) for v in ch] for ch in out.get("mcc_cols", [])]
    return out


def cached_grid(result: dict, det: str) -> tuple[np.ndarray, list[float]] | None:
    return result.get("_grids", {}).get(det)