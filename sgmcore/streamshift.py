"""Serpentine stream-shift correction: one lag per scan, measured from the data.

The stage rasters a map in serpentine order (row 0 left-to-right, row 1
right-to-left, ...).  Acquisition timing makes the recorded count stream lag
the true stage trajectory by a constant number of samples K: the count
recorded at stream index j was emitted when the stage sat at position
p[j - K].  The lag is measured, never assumed - YAG_HR 414960 gives
K = +3.75 samples, Hestia 414192 gives K = -1.125, so sign and magnitude
are scan-specific.

Correction
----------
The count recorded at stream index j was emitted while the stage
traversed the trajectory interval centred at p[j - K], so it is an
interval average, not a point sample.  The value belonging at stream
position m is therefore the overlap-weighted average of the recordings
whose intervals cover p[m]:

    corr[m] = lerp(z, m + K)          (fractional lag)
    corr[m] = z[m + round(K)]         (integer lag)

Positions whose recordings fall outside the stream - the last ~K cells
for K > 0, the first ~|K| cells for K < 0 - receive no counts and come
back NaN.  Resampling the value stream (instead of moving the point
positions) keeps the raster geometry, masks and hit counts untouched.
A synthetic ground-truth check (64x64 serpentine, K = 3.75, 2% noise)
measured mean |error| 0.027 for the fractional resample vs 0.057 for
the integer one; moving point positions instead of resampling values
cannot reach the fractional bound at all (0.056-0.113), because the
recorded values already carry the sub-sample blend.

Estimation
----------
Rows alternate travel direction, so a uniform stream lag of K shows up
as alternating pairwise row shifts:  s_j = -2 K * sign_j, where s_j is
the x-shift (cols) that aligns recorded row j+1 with row j (s_j > 0:
row j+1 sits +s_j columns right of row j) and sign_j is the travel
direction of row j (+1 = left-to-right).  Pooling

    K = -median(s_j * sign_j) / 2

over row pairs - and, for stacks, over energies - yields one lag per
scan.  Pairwise shifts come from a sub-pixel SSE landscape over trial
shifts (see ``sse_landscape``/``pairwise_shifts``).
"""

from __future__ import annotations

import numpy as np

DEFAULT_RANGE = 12.0   # pairwise shift search range (cols); 414960
                       # measures ~7.5 (= 2K), 407125 ~4.3
DEFAULT_STEP = 0.125   # sub-pixel resolution of the trial-shift grid
MIN_ROW_PAIRS = 8      # below this a raster is too sparse to measure
MIN_SERP_FRAC = 0.9    # share of rows with a determinable direction
MAX_EDGE_FRAC = 0.5    # share of pairs pinned at the range edge above
                       # which the lag is beyond measurable range


def sse_landscape(img: np.ndarray,
                  rng: float = DEFAULT_RANGE,
                  step: float = DEFAULT_STEP) -> tuple[np.ndarray, np.ndarray]:
    """(trial-shift grid, per-row-pair SSE at each trial shift).

    One trial shift is evaluated for all rows at once (vectorised over
    the row axis): each row is matched against the next row sampled at
    the trial shift, with linear interpolation for fractional shifts.
    """
    img = np.asarray(img, dtype=np.float64)
    nr, nc = img.shape
    grid_s = np.arange(-rng, rng + 1e-9, step)
    cols = np.arange(nc, dtype=float)
    a_all, b_all = img[:-1], img[1:]
    sse = np.empty((len(grid_s), max(nr - 1, 0)))
    for si, s in enumerate(grid_s):
        idx = cols + s
        i0 = np.clip(np.floor(idx).astype(int), 0, nc - 1)
        i1 = np.clip(i0 + 1, 0, nc - 1)
        fr = idx - np.floor(idx)
        bb = b_all[:, i0] * (1 - fr) + b_all[:, i1] * fr
        d = a_all - bb
        ok = np.isfinite(d)
        sse[si] = (np.where(ok, d * d, 0.0).sum(axis=1)
                   / np.maximum(ok.sum(axis=1), 1))
    return grid_s, sse


def pairwise_shifts(img: np.ndarray,
                    rng: float = DEFAULT_RANGE,
                    step: float = DEFAULT_STEP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(shifts, grid_s, sse): the sub-pixel x-shift aligning each row to
    the next (s_r > 0 means row r+1 sits +s_r columns right of row r).

    Ties resolve to the first shift.  The landscape is returned too so
    callers can add their own diagnostics.
    """
    img = np.asarray(img, dtype=np.float64)
    grid_s, sse = sse_landscape(img, rng, step)
    if not sse.shape[1]:
        return np.zeros(max(img.shape[0] - 1, 0)), grid_s, sse
    return grid_s[np.argmin(sse, axis=0)], grid_s, sse


def row_directions(rows: np.ndarray, cols: np.ndarray,
                   n_rows: int) -> np.ndarray:
    """Travel direction per raster row from the acquisition order.

    +1 when the row's first two points go to increasing column
    (left-to-right), -1 when decreasing, 0 when the row holds fewer than
    two points (direction not determinable).  ``rows``/``cols`` are the
    raster coordinates of the stream points in acquisition order.
    """
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    order = np.argsort(rows, kind="stable")
    bounds = np.searchsorted(rows[order], np.arange(n_rows + 1))
    dirs = np.zeros(n_rows, dtype=int)
    for k in range(n_rows):
        lo, hi = int(bounds[k]), int(bounds[k + 1])
        if hi - lo >= 2:
            seq = cols[order[lo:hi]]
            dirs[k] = 1 if seq[1] > seq[0] else -1
    return dirs


def estimate_lag(per_energy: list[tuple[np.ndarray, np.ndarray]], *,
                 rng: float = DEFAULT_RANGE,
                 step: float = DEFAULT_STEP,
                 min_pairs: int = MIN_ROW_PAIRS,
                 max_edge_frac: float = MAX_EDGE_FRAC) -> dict:
    """Pool per-energy pairwise row shifts into one stream lag.

    ``per_energy`` is a sequence of ``(shifts, dirs)`` pairs - the output
    of :func:`pairwise_shifts` and :func:`row_directions` for one
    energy's raster.  Pair j connects recorded rows j and j+1 and uses
    the direction of the upper row (dirs[j]), because the model is
    s_j = -2 K * sign_j.

    Energies that are not strictly serpentine, too sparse, or pinned at
    the search-range edge (true lag beyond the measurable range) are
    excluded from the pool and reported.  ``spread`` is the standard
    deviation of the per-energy lags - the check on the one-lag-per-scan
    assumption.
    """
    reports = []
    usable: list[np.ndarray] = []
    for shifts, dirs in per_energy:
        shifts = np.asarray(shifts, dtype=np.float64)
        dirs = np.asarray(dirs)
        n_pairs = len(shifts)
        drows = dirs != 0
        dk = dirs[drows]
        serp = bool(drows.mean() >= MIN_SERP_FRAC and len(dk) >= min_pairs
                    and np.all(dk[1:] != dk[:-1]))
        edge_frac = (float(np.mean(np.abs(shifts) >= rng - step))
                     if n_pairs else 0.0)
        rep = {"n_pairs": int(n_pairs), "serpentine": serp,
               "edge_frac": edge_frac, "lag": None}
        m = np.zeros(n_pairs, dtype=bool)
        mm = min(n_pairs, len(dirs))
        m[:mm] = dirs[:mm] != 0
        if serp and edge_frac <= max_edge_frac and m.sum():
            u = shifts[m] * dirs[:n_pairs][m]
            rep["lag"] = float(-np.median(u) / 2.0)
            usable.append(u)
        reports.append(rep)

    res = {"applied": False, "note": None, "lag": None,
           "serpentine": any(r["serpentine"] for r in reports),
           "per_energy": reports}
    if not reports:
        res["note"] = "no energies to measure"
        return res
    if not usable:
        if all(r["serpentine"] for r in reports):
            res["note"] = (f"row offsets exceed the measurement range "
                           f"({100.0 * max(r['edge_frac'] for r in reports):.0%}"
                           " of pairs at the range edge) - no correction applied")
        else:
            res["note"] = ("not a strictly serpentine raster - "
                           "no shift applied")
        return res

    U = np.concatenate(usable)
    per_lags = [r["lag"] for r in reports if r["lag"] is not None]
    res.update({"lag": float(-np.median(U) / 2.0), "applied": True,
                "n_pairs": int(len(U)),
                "edge_frac": float(np.mean([r["edge_frac"] for r in reports])),
                "spread": (float(np.std(per_lags)) if len(per_lags) >= 2
                           else None),
                "note": None})
    return res


def resample_stream(z: np.ndarray, lag: float,
                    fractional: bool = False) -> np.ndarray:
    """Correct a per-point value stream for a stream lag.

    The value belonging at stream position m is the overlap-weighted
    average of the recordings whose stage intervals cover p[m]:
    ``lerp(z, m + lag)`` for a fractional lag, ``z[m + round(lag)]``
    for an integer one.  Cells whose recordings fall outside the stream
    (the last ~lag cells for lag > 0, the first ~|lag| for lag < 0)
    receive no counts and come back NaN - binning drops NaN values from
    both sums and hit counts, so the corrected map simply leaves those
    cells empty.

    A NaN in the value stream falls back to its finite neighbour, so
    one masked point cannot punch a hole through the cells it blends
    with.  Positions do not move: masks, hit counts and the raster
    geometry stay exactly as they are for the uncorrected stream.
    """
    z = np.asarray(z, dtype=np.float64)
    n = len(z)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    lag = float(lag)
    if not fractional:
        lag = float(np.round(lag))
    if lag == 0.0:
        return z.copy()
    m = np.arange(n, dtype=np.float64)
    src = m + lag
    vi = np.flatnonzero((src >= 0.0) & (src <= n - 1.0))
    if not len(vi):
        return out
    s = src[vi]
    if fractional:
        fl = np.floor(s).astype(np.int64)
        fr = s - fl
        i0 = np.clip(fl, 0, n - 1)
        i1 = np.minimum(i0 + 1, n - 1)
        a, b = z[i0], z[i1]
        fa, fb = np.isfinite(a), np.isfinite(b)
        out[vi] = np.where(fa & fb, a * (1.0 - fr) + b * fr,
                           np.where(fa, a, np.where(fb, b, np.nan)))
    else:
        idx = np.round(s).astype(np.int64)
        out[vi] = z[idx]
    return out


def rasterize(x: np.ndarray, y: np.ndarray, sig: np.ndarray,
              decimals: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """(img, rows, cols, n_rows, n_cols): rebuild the native raster from
    a per-point value stream.

    ``img[r, c] = sig[j]`` at the stream point's unique-coordinate cell;
    points with non-finite coordinates are dropped (they cannot be
    placed).  ``rows``/``cols`` are the raster coordinates of the kept
    points in stream order - the input of :func:`row_directions`.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sig = np.asarray(sig, dtype=np.float64)
    n = min(len(x), len(y), len(sig))
    x, y, sig = x[:n], y[:n], sig[:n]
    fin = np.isfinite(x) & np.isfinite(y)
    x, y, sig = x[fin], y[fin], sig[fin]
    ux = np.unique(np.round(x, decimals))
    uy = np.unique(np.round(y, decimals))
    r = np.searchsorted(uy, np.round(y, decimals))
    c = np.searchsorted(ux, np.round(x, decimals))
    img = np.full((len(uy), len(ux)), np.nan)
    img[r, c] = sig
    return img, r, c, len(uy), len(ux)