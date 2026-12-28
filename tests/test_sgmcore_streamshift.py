"""Stream-shift correction: lag estimation, value-stream resampling, gates."""

import numpy as np
import pytest

from sgmcore import streamshift as ss


# ---- synthetic serpentine stream ------------------------------------------ #

def _serp(nr, nc, mirrored=False):
    """(row, col) of every stream point; mirrored flips the even-row
    travel direction (right-to-left first row)."""
    j = np.arange(nr * nc)
    row = j // nc
    pir = j % nc
    even_left = row % 2 == 0
    col = np.where(even_left ^ mirrored, pir, nc - 1 - pir)
    return row, col


def _field(nr, nc, noise=0.0):
    """Smooth random field with local structure (Gaussian blobs + ramp).

    No globally periodic component: a periodic field aliases the SSE
    landscape (shifts repeat at the period) and defeats the matcher -
    real XRF rasters carry local structure, not global periodicity.
    """
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:nr, 0:nc]
    T = np.zeros((nr, nc))
    for _ in range(8):
        cx, cy = rng.uniform(0, nc), rng.uniform(0, nr)
        sx, sy = rng.uniform(3, 10), rng.uniform(3, 10)
        T += rng.uniform(0.5, 1.5) * np.exp(
            -((xx - cx) ** 2 / (2 * sx ** 2) + (yy - cy) ** 2 / (2 * sy ** 2)))
    T += 0.3 * yy / nr
    if noise:
        T = T + noise * rng.normal(size=(nr, nc))
    return T


def _record(V, K):
    """Stream recorded with lag K: rec[j] holds the field at stream
    index j - K (linear interpolation, head clamped)."""
    j = np.arange(len(V), dtype=np.float64)
    s = j - K
    fl = np.floor(s)
    fr = s - fl
    i0 = np.clip(fl.astype(int), 0, len(V) - 1)
    i1 = np.clip(i0 + 1, 0, len(V) - 1)
    return V[i0] * (1 - fr) + V[i1] * fr


def _estimate(rec, row, col, nr, nc):
    """Full estimation chain on a synthetic stream: rasterise, pairwise
    shifts, row directions, pooled lag."""
    img, rows, cols, n_r, n_c = ss.rasterize(col.astype(float),
                                             row.astype(float), rec)
    assert (n_r, n_c) == (nr, nc)
    shifts, _, _ = ss.pairwise_shifts(img)
    dirs = ss.row_directions(rows, cols, n_r)
    return ss.estimate_lag([(shifts, dirs)])


def _resid_A(img):
    """|median of the parity-alternating pairwise shifts| - the zigzag
    residual (0 = rows aligned)."""
    sp, _, _ = ss.pairwise_shifts(img)
    if not len(sp):
        return 0.0
    u = sp * np.where(np.arange(len(sp)) % 2 == 0, 1, -1)
    return abs(float(np.median(u)))


# ---- estimation ------------------------------------------------------------ #

def test_integer_lag_recovery_exact():
    """Noiseless integer lag: the pooled estimate is exact, and the
    integer resample reproduces the recorded truth cell for cell."""
    nr = nc = 32
    row, col = _serp(nr, nc)
    T = _field(nr, nc)
    V = T[row, col]
    rec = _record(V, 4.0)
    rep = _estimate(rec, row, col, nr, nc)
    assert rep["applied"]
    assert rep["lag"] == pytest.approx(4.0, abs=ss.DEFAULT_STEP)
    assert rep["per_energy"][0]["serpentine"]

    corr = ss.resample_stream(rec, rep["lag"], fractional=False)
    assert np.all(corr[: nr * nc - 4] == V[: nr * nc - 4])   # exact
    assert np.all(np.isnan(corr[nr * nc - 4:]))               # tail empty


def test_fractional_lag_recovery_beats_integer():
    """Ground-truth check (K = 3.75, 2% noise): the fractional resample
    reaches the noise floor and beats the integer one; the zigzag
    residual collapses to ~0."""
    nr = nc = 64
    row, col = _serp(nr, nc)
    T = _field(nr, nc, noise=0.02)
    V = T[row, col]
    rec = _record(V, 3.75)
    rep = _estimate(rec, row, col, nr, nc)
    assert rep["applied"]
    assert rep["lag"] == pytest.approx(3.75, abs=0.07)

    corr_f = ss.resample_stream(rec, rep["lag"], fractional=True)
    corr_i = ss.resample_stream(rec, rep["lag"], fractional=False)

    def err_of(corr):
        img = np.full((nr, nc), np.nan)
        img[row, col] = corr
        vv = np.isfinite(img)
        return np.abs(img[vv] - T[vv]).mean(), _resid_A(img)

    err_f, resid_f = err_of(corr_f)
    err_i, resid_i = err_of(corr_i)
    assert err_f < err_i                     # fractional beats integer
    assert err_f < 0.06                      # noise floor (0.027 on probe)
    assert err_i < 0.12
    # the zigzag is gone for the fractional lag (residual = the estimator's
    # sub-step error + noise); the integer lag keeps a systematic half-step
    # 2*|K_true - round(K_true)| = 0.5 cols
    assert resid_f < resid_i
    assert resid_f <= 0.375 <= resid_i


def test_linear_field_fractional_exact():
    """On a field linear along the stream the fractional resample is
    exact wherever the recordings it blends are unclamped (m >= 1: the
    synthetic stream has no samples before index 0)."""
    n = 500
    V = 3.0 * np.arange(n, dtype=float) + 7.0
    rec = _record(V, 3.75)
    corr = ss.resample_stream(rec, 3.75, fractional=True)
    valid = np.isfinite(corr)
    assert valid[: n - 4].all() and not valid[n - 4:].any()
    assert np.allclose(corr[1:n - 4], V[1:n - 4], atol=1e-9)


def test_sign_robust_to_travel_direction():
    """Mirrored serpentine (even rows right-to-left): the direction-aware
    pooling still returns the positive lag - a parity-only median would
    flip its sign."""
    nr = nc = 32
    row, col = _serp(nr, nc, mirrored=True)
    T = _field(nr, nc)
    rec = _record(T[row, col], 3.0)
    rep = _estimate(rec, row, col, nr, nc)
    assert rep["applied"]
    assert rep["lag"] == pytest.approx(3.0, abs=0.07)
    # the recorded image must really alternate the other way
    img = ss.rasterize(col.astype(float), row.astype(float), rec)[0]
    sp, _, _ = ss.pairwise_shifts(img)
    assert np.median(sp[0::2]) > 0           # even-row pairs flipped sign


def test_negative_lag():
    """Hestia-like negative lag: estimated and corrected."""
    nr = nc = 32
    row, col = _serp(nr, nc)
    T = _field(nr, nc, noise=0.01)
    rec = _record(T[row, col], -2.5)
    rep = _estimate(rec, row, col, nr, nc)
    assert rep["applied"]
    assert rep["lag"] == pytest.approx(-2.5, abs=0.07)
    corr = ss.resample_stream(rec, rep["lag"], fractional=True)
    assert np.isnan(corr[:3]).all()          # head empty for lag < 0
    assert np.isfinite(corr[3:]).all()


def test_pooled_multi_energy():
    """Several energies with the same lag pool into one estimate; the
    per-energy spread stays small."""
    nr = nc = 24
    row, col = _serp(nr, nc)
    T = _field(nr, nc, noise=0.02)
    V = T[row, col]
    rng = np.random.default_rng(1)
    per_energy = []
    for _ in range(3):
        rec = _record(V + rng.normal(scale=0.01, size=V.shape), 3.0)
        img, rows, cols, n_r, _ = ss.rasterize(col.astype(float),
                                               row.astype(float), rec)
        shifts, _, _ = ss.pairwise_shifts(img)
        dirs = ss.row_directions(rows, cols, n_r)
        per_energy.append((shifts, dirs))
    rep = ss.estimate_lag(per_energy)
    assert rep["applied"]
    assert rep["lag"] == pytest.approx(3.0, abs=0.07)
    assert rep["spread"] < 0.1
    assert len(rep["per_energy"]) == 3
    assert all(e["lag"] == pytest.approx(3.0, abs=0.1)
               for e in rep["per_energy"])


# ---- estimation gates ------------------------------------------------------- #

def _alt_dirs(n_pairs):
    return np.tile(np.array([1, -1]), n_pairs // 2 + 1)[:n_pairs + 1]


def test_gate_not_serpentine():
    shifts = np.zeros(12)
    dirs = np.ones(13)                    # every row left-to-right
    rep = ss.estimate_lag([(shifts, dirs)])
    assert not rep["applied"]
    assert "serpentine" in rep["note"]


def test_gate_too_sparse():
    shifts = np.zeros(3)                  # 4 rows -> 3 pairs < min_pairs
    dirs = _alt_dirs(3)
    rep = ss.estimate_lag([(shifts, dirs)])
    assert not rep["applied"]


def test_gate_range_saturation():
    """Pairwise shifts pinned at the search-range edge mean the true lag
    is beyond measurement - recorded, not applied."""
    n_pairs = 20
    shifts = np.full(n_pairs, ss.DEFAULT_RANGE)
    dirs = _alt_dirs(n_pairs)
    rep = ss.estimate_lag([(shifts, dirs)])
    assert not rep["applied"]
    assert rep["per_energy"][0]["serpentine"]
    assert "measurement range" in rep["note"]


def test_mixed_energies_pool_serpentine_only():
    n_pairs = 16
    # model-consistent serpentine shifts: s_j = -2K * sign_j, K = 3
    good = np.tile([-6.0, 6.0], n_pairs // 2)
    rep = ss.estimate_lag([(good, _alt_dirs(n_pairs)),
                           (np.zeros(n_pairs), np.ones(n_pairs + 1))])
    assert rep["applied"]
    assert rep["lag"] == pytest.approx(3.0)
    assert rep["per_energy"][1]["serpentine"] is False


# ---- resampling -------------------------------------------------------------- #

def test_resample_zero_lag_noop():
    z = np.arange(10, dtype=float)
    assert np.array_equal(ss.resample_stream(z, 0.0), z)
    assert np.array_equal(ss.resample_stream(z, 0.0, fractional=True), z)


def test_resample_integer_shift_and_edges():
    z = np.arange(10, dtype=float)
    corr = ss.resample_stream(z, 2.0)              # corr[m] = z[m+2]
    assert np.array_equal(corr[:8], z[2:])
    assert np.all(np.isnan(corr[8:]))              # 2 tail cells
    corr = ss.resample_stream(z, -2.0)             # corr[m] = z[m-2]
    assert np.all(np.isnan(corr[:2]))              # 2 head cells
    assert np.array_equal(corr[2:], z[:8])
    # integer mode rounds a fractional lag
    assert np.array_equal(ss.resample_stream(z, 2.4),
                          ss.resample_stream(z, 2.0), equal_nan=True)


def test_resample_tail_head_pattern_fractional():
    z = np.ones(20)
    corr = ss.resample_stream(z, 3.75, fractional=True)
    assert np.isfinite(corr[:16]).all()            # m <= n-4.75 -> m <= 15
    assert np.all(np.isnan(corr[16:]))             # 4 tail cells
    corr = ss.resample_stream(z, -3.75, fractional=True)
    assert np.all(np.isnan(corr[:4]))              # 4 head cells
    assert np.isfinite(corr[4:]).all()


def test_resample_nan_fallback():
    z = np.arange(20, dtype=float)
    z[10] = np.nan
    corr = ss.resample_stream(z, 3.75, fractional=True)
    # corr[6] blends z[9] (finite) and z[10] (NaN) -> finite neighbour
    assert corr[6] == 9.0
    # corr[7] blends z[10] (NaN) and z[11] -> finite neighbour
    assert corr[7] == 11.0
    z2 = np.full(20, np.nan)
    assert np.all(np.isnan(ss.resample_stream(z2, 3.75, fractional=True)))


def test_resample_lag_beyond_stream():
    z = np.arange(5, dtype=float)
    assert np.all(np.isnan(ss.resample_stream(z, 10.0)))
    assert np.all(np.isnan(ss.resample_stream(z, -10.0, fractional=True)))
    assert ss.resample_stream(np.array([]), 2.0).shape == (0,)


# ---- building blocks ---------------------------------------------------------- #

def test_pairwise_shifts_known_offset():
    rng = np.random.default_rng(0)
    a = rng.normal(size=40)
    b = np.concatenate([a[:2], a[:-2]])            # row 1 = row 0 + 2 cols
    img = np.array([a, b])
    shifts, grid_s, sse = ss.pairwise_shifts(img)
    assert len(shifts) == 1
    assert shifts[0] == pytest.approx(2.0, abs=0.125)
    assert sse.shape == (len(grid_s), 1)


def test_pairwise_shifts_degenerate():
    shifts, _, sse = ss.pairwise_shifts(np.ones((1, 5)))
    assert shifts.shape == (0,)
    assert sse.shape[1] == 0


def test_row_directions():
    rows = np.array([0, 0, 0, 1, 1, 1, 2])
    cols = np.array([0, 1, 2, 2, 1, 0, 4])
    dirs = ss.row_directions(rows, cols, 3)
    assert list(dirs) == [1, -1, 0]                # last row: 1 point


def test_rasterize_drops_nonfinite():
    x = np.array([0.0, 1.0, 2.0, np.nan])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    sig = np.array([1.0, 2.0, 3.0, 4.0])
    img, rows, cols, n_r, n_c = ss.rasterize(x, y, sig)
    assert (n_r, n_c) == (2, 3)
    assert img.shape == (2, 3)
    assert img[0, 0] == 1.0 and img[0, 1] == 2.0 and img[1, 2] == 3.0
    assert np.isnan(img[0, 2]) and np.isnan(img[1, 0]) \
        and np.isnan(img[1, 1])
    assert list(rows) == [0, 0, 1] and list(cols) == [0, 1, 2]


def test_sse_landscape_nan_tolerant():
    img = np.ones((4, 8))
    img[1, 3] = np.nan
    grid_s, sse = ss.sse_landscape(img)
    assert sse.shape == (len(grid_s), 3)
    assert np.isfinite(sse).all()