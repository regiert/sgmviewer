"""Serpentine stream-shift correction: one lag per scan, measured from the data.

The stage rasters a map in serpentine order (row 0 left-to-right, row 1
right-to-left, ...).  Acquisition timing makes the recorded count stream lag
the true stage trajectory by a constant number of samples K: the count
recorded at stream index j was emitted when the stage sat at position
p[j - K].  The lag is measured, never assumed - one YAG_HR map gave
K = +3.75 samples, another gave K = -1.125, so sign and magnitude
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
shifts (see ``sse_landscape``/``pairwise_shifts``): the grid minimum is
refined to its parabolic vertex (sub-grid accuracy), and pairs pinned
at the grid's range edge are re-measured on a wider landscape before
they count as beyond-measurable-range.  Each energy's report carries
``mad`` - the median absolute deviation of its pair shifts - the
measurement's own noise floor, the reliability check on the lag.
"""

from __future__ import annotations

import numpy as np

DEFAULT_RANGE = 12.0   # pairwise shift search range (cols); measured
                       # stacks peak at ~7.5 (= 2K) / ~4.3
DEFAULT_STEP = 0.125   # sub-pixel resolution of the trial-shift grid
RETRY_RANGE = 48.0     # wider second pass for pairs pinned at the
                       # DEFAULT_RANGE edge (|K| up to 24 samples);
                       # only pairs still pinned here are beyond range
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


def _subpixel_refine(grid_s: np.ndarray, sse: np.ndarray,
                     idx: np.ndarray) -> np.ndarray:
    """Parabolic vertex of each pair's SSE minimum, clamped to one step.

    The trial grid quantises every shift to ``step``; near its minimum
    the SSE landscape is smooth, so the parabola through the three
    samples around ``idx`` locates the true minimum between grid nodes
    (the vertex offset, in steps, is (y[-1] - y[+1]) / 2 * curvature).
    Flat or non-finite curvature - or a minimum on a grid boundary -
    keeps the grid value: refinement never invents a shift the data
    cannot support.
    """
    n = len(grid_s)
    out = grid_s[idx].astype(np.float64, copy=True)
    if n < 3 or len(idx) == 0:
        return out
    step = float(grid_s[1] - grid_s[0])
    if not (step > 0.0) or not np.isfinite(step):
        return out
    ar = np.arange(len(idx))
    y0 = sse[idx, ar]
    ym = sse[np.maximum(idx - 1, 0), ar]
    yp = sse[np.minimum(idx + 1, n - 1), ar]
    denom = ym - 2.0 * y0 + yp
    good = (idx > 0) & (idx < n - 1) & np.isfinite(denom) & (denom > 1e-12)
    if good.any():
        off = np.clip(0.5 * (ym[good] - yp[good]) / denom[good],
                      -1.0, 1.0)
        out[good] += off * step
    return out


def pairwise_shifts(img: np.ndarray,
                    rng: float = DEFAULT_RANGE,
                    step: float = DEFAULT_STEP,
                    retry_range: float = RETRY_RANGE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(shifts, grid_s, sse): the sub-pixel x-shift aligning each row to
    the next (s_r > 0 means row r+1 sits +s_r columns right of row r).

    Ties resolve to the first shift.  Two accuracy passes run on top of
    the trial grid: pairs whose minimum sits on the grid's range edge
    (the true shift may be beyond it) are re-measured on a wider
    landscape (``retry_range``), and every pair's grid minimum is then
    refined to its parabolic vertex (``_subpixel_refine``).  Only pairs
    still pinned at the wide edge are beyond measurable range - the
    caller's saturation gate sees those.  The main landscape is returned
    too so callers can add their own diagnostics.
    """
    img = np.asarray(img, dtype=np.float64)
    grid_s, sse = sse_landscape(img, rng, step)
    if not sse.shape[1]:
        return np.zeros(max(img.shape[0] - 1, 0)), grid_s, sse
    idx = np.argmin(sse, axis=0)
    shifts = _subpixel_refine(grid_s, sse, idx)
    pinned = (idx == 0) | (idx == len(grid_s) - 1)
    if (retry_range and retry_range > rng and pinned.any()):
        # pairs index rows (pair p aligns rows p/p+1), so the wide pass
        # runs on the full image and keeps the pinned columns
        cols = np.flatnonzero(pinned)
        grid_w, sse_w = sse_landscape(img, retry_range, step)
        sse_w = sse_w[:, cols]
        idx_w = np.argmin(sse_w, axis=0)
        shifts[cols] = _subpixel_refine(grid_w, sse_w, idx_w)
    return shifts, grid_s, sse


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


def _robust_slope(t: np.ndarray, u: np.ndarray,
                  max_pairs: int = 400) -> float:
    """Theil-Sen slope of u over t, with one inlier OLS refinement.

    Theil-Sen (the median of all pairwise slopes) is the robust core: a
    handful of corrupted row pairs cannot move it. The refinement refits
    by least squares on the Theil residuals' inliers, which sharpens the
    slope when most pairs are good. Subsampled to ``max_pairs`` first so
    long stacks stay cheap (the pairwise-slope matrix is O(n^2))."""
    n = len(t)
    if n > max_pairs:
        idx = np.unique(np.linspace(0, n - 1, max_pairs).round().astype(int))
        t, u = t[idx], u[idx]
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    keep = np.abs(dt) > 1e-9
    if not keep.any():
        return 0.0
    slope = float(np.median((u[j][keep] - u[i][keep]) / dt[keep]))
    b = float(np.median(u - slope * t))
    resid = np.abs(u - (slope * t + b))
    mad = float(np.median(resid))
    if mad > 0.0:
        inl = resid <= 3.0 * 1.4826 * mad
        if int(inl.sum()) >= max(8, len(t) // 4):
            slope = float(np.polyfit(t[inl], u[inl], 1)[0])
    return slope


def estimate_lag(per_energy: list, *,
                 rng: float = DEFAULT_RANGE,
                 step: float = DEFAULT_STEP,
                 max_range: float = RETRY_RANGE,
                 min_pairs: int = MIN_ROW_PAIRS,
                 max_edge_frac: float = MAX_EDGE_FRAC) -> dict:
    """Pool per-energy pairwise row shifts into one stream lag.

    ``per_energy`` is a sequence of ``(shifts, dirs)`` pairs (or
    ``(shifts, dirs, ypair)`` triples) - the output of
    :func:`pairwise_shifts` and :func:`row_directions` for one energy's
    raster, optionally with the per-pair y position (the midpoint of the
    two rows' y coordinates, acquisition-row space). Pair j connects
    recorded rows j and j+1 and uses the direction of the upper row
    (dirs[j]), because the model is s_j = -2 K * sign_j.

    Energies that are not strictly serpentine, too sparse, or pinned at
    the measurement-range edge (true lag beyond even the wide retry
    landscape, ``max_range``) are excluded from the pool and reported.
    ``spread`` is the standard deviation of the per-energy lags - the
    check on the one-lag-per-scan assumption.  Each energy's report
    carries ``mad`` (and the pool ``pair_mad``): the median absolute
    deviation of the pair shifts in lag units - the measurement's own
    noise floor, against which a lag's significance is read.

    ``slip_hint`` (when every pooled energy brought y positions) is the
    drift term the row-wise trend of the pooled shifts implies: the
    per-row effective lag is modelled K + slip*(1 - 2q), q in [0, 1]
    being the normalised raster height (0 = bottom), so u = s*sign
    ramps linearly in q with slope 4*slip.  The slope comes from a
    robust fit (_robust_slope) pooled over all usable pairs.  It is a
    suggestion for the user's slip slider, never applied by itself.
    """
    reports = []
    usable: list[np.ndarray] = []
    usable_y: list = []
    for entry in per_energy:
        shifts, dirs = entry[0], entry[1]
        ypair = entry[2] if len(entry) > 2 else None
        shifts = np.asarray(shifts, dtype=np.float64)
        dirs = np.asarray(dirs)
        n_pairs = len(shifts)
        drows = dirs != 0
        dk = dirs[drows]
        serp = bool(drows.mean() >= MIN_SERP_FRAC and len(dk) >= min_pairs
                    and np.all(dk[1:] != dk[:-1]))
        # pinned = at the edge of the WIDE retry landscape: pairwise_shifts
        # measures up to max_range before a pair counts as beyond range
        edge_frac = (float(np.mean(np.abs(shifts) >= max_range - step))
                     if n_pairs else 0.0)
        rep = {"n_pairs": int(n_pairs), "serpentine": serp,
               "edge_frac": edge_frac, "lag": None, "mad": None}
        m = np.zeros(n_pairs, dtype=bool)
        mm = min(n_pairs, len(dirs))
        m[:mm] = dirs[:mm] != 0
        if serp and edge_frac <= max_edge_frac and m.sum():
            u = shifts[m] * dirs[:n_pairs][m]
            rep["lag"] = float(-np.median(u) / 2.0)
            rep["mad"] = float(np.median(np.abs(u - np.median(u))) / 2.0)
            usable.append(u)
            usable_y.append(np.asarray(ypair, dtype=np.float64)[:n_pairs][m]
                            if ypair is not None else None)
        reports.append(rep)

    res = {"applied": False, "note": None, "lag": None,
           "serpentine": any(r["serpentine"] for r in reports),
           "slip_hint": None,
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
                "pair_mad": float(
                    np.median(np.abs(U - np.median(U))) / 2.0),
                "note": None})
    # the drift suggestion: only when every pooled energy brought y
    # positions and the pool has enough pairs spread over a real height
    if (len(usable_y) == len(usable)
            and all(yy is not None for yy in usable_y)
            and len(U) >= min_pairs):
        T = np.concatenate(usable_y)
        span = float(T.max() - T.min())
        if np.isfinite(span) and span > 0.0:
            t = 2.0 * (T - T.min()) / span        # 0 bottom .. 2 top
            res["slip_hint"] = float(_robust_slope(t, U) / 2.0)
    return res


def resample_stream(z: np.ndarray, lag,
                    fractional: bool = False) -> np.ndarray:
    """Correct a per-point value stream for a stream lag.

    ``lag`` is a scalar (one lag for the whole stream) or a per-sample
    array (one lag per stream position - the slip/drift term, where the
    effective lag varies across the raster).

    The value belonging at stream position m is the overlap-weighted
    average of the recordings whose stage intervals cover p[m]:
    ``lerp(z, m + lag[m])`` for a fractional lag, ``z[m + round(lag[m])]``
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
    try:
        lag_arr = np.broadcast_to(np.asarray(lag, dtype=np.float64), (n,))
    except ValueError:
        raise ValueError(f"lag has shape {np.shape(lag)}, expected a "
                         f"scalar or one value per stream sample ({n})")
    if not fractional:
        lag_arr = np.round(lag_arr)
    if not np.any(lag_arr):
        return z.copy()
    m = np.arange(n, dtype=np.float64)
    src = m + lag_arr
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


def slip_weights(y) -> np.ndarray:
    """Per-point ramp weights for the slip (drift) term.

    +1 at the lowest finite y (the bottom of the raster), -1 at the
    highest (the top), linear in between; non-finite y gets 0.  A y
    range with no height (empty, one point, or a constant row) gives all
    zeros, so a slip request is a no-op where there is nothing to drift
    over."""
    y = np.asarray(y, dtype=np.float64)
    w = np.zeros(y.shape, dtype=np.float64)
    fy = y[np.isfinite(y)]
    if fy.size < 2:
        return w
    lo, hi = float(fy.min()), float(fy.max())
    if hi <= lo:
        return w
    t = (y - lo) / (hi - lo)          # 0 at the bottom, 1 at the top
    return np.where(np.isfinite(y), 1.0 - 2.0 * t, 0.0)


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


def baseline_correct(arr, n: int):
    """Electronic baseline correction of a per-point spectrum array.

    ``arr`` is (n_samples, n_channels) detector counts.  The mean of the
    lowest ``n`` channels of each spectrum is that spectrum's electronic
    baseline; it is subtracted from every channel above the head.  The
    head channels themselves define the baseline and stay put.  Returns
    a float64 copy - the caller's array is never touched (the raw bins
    are cached and shared).

    ``n <= 0`` disables the correction (the array comes back unchanged
    as float64); ``n`` at or past the channel count is also a no-op
    copy - there is nothing left to correct.  Counts are integers, so
    the head mean is exact; non-finite inputs propagate as they are.
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"baseline_correct needs a 2-D array, got {a.ndim}-D")
    if n <= 0 or n >= a.shape[1]:
        return a
    head = a[:, :n]
    base = head.mean(axis=1)
    out = a.copy()
    out[:, n:] -= base[:, None]
    return out