"""GEN12_PLAN phase G4b: sample synthesis - position model, energy
binning, the cache and the web job surface.

The synthesis is checked against independent numpy models recomputed
from the same files, never against its own internals.
"""

import json
import os
import time
from datetime import date

import h5py
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sgmviewer import (access, grouping, nxsread, nxssample,
                          sample_selection, samplestack, scanner, viewer,
                          web)
from test_nxsread import make_nxs


# --------------------------------------------------------------------------- #
# positions
# --------------------------------------------------------------------------- #

def test_read_positions_strings(tmp_path):
    p = tmp_path / "a.nxs"
    make_nxs(str(p), gen=2, pos=(6.2, -5.0))
    with h5py.File(str(p), "r") as f:
        ent = f["entry1"]
        x, y = nxssample.read_positions(f, ent)
    assert x == pytest.approx(6.2) and y == pytest.approx(-5.0)


def test_read_positions_hex_fallback_sign_flipped(tmp_path):
    p = tmp_path / "b.nxs"
    with h5py.File(str(p), "w") as f:
        e = f.create_group("entry1")
        smp = e.create_group("sample")
        pos = smp.create_group("positioner")
        pos.create_dataset("hex_x", data="-5.779800")
        pos.create_dataset("hex_y", data="3.544800")
    with h5py.File(str(p), "r") as f:
        x, y = nxssample.read_positions(f, f["entry1"])
    assert x == pytest.approx(5.7798) and y == pytest.approx(-3.5448)


def test_read_positions_missing_is_none(tmp_path):
    p = tmp_path / "c.nxs"
    with h5py.File(str(p), "w") as f:
        f.create_group("entry1")
    with h5py.File(str(p), "r") as f:
        assert nxssample.read_positions(f, f["entry1"]) == (None, None)


def test_cluster_axis_merges_jitter():
    cx = nxssample.cluster_axis([0.0, 0.001, 0.5, 0.501, 1.0])
    assert cx is not None
    centres, index = cx
    assert len(centres) == 3
    assert index[0.001] == index[0.0]
    assert index[0.501] == index[0.5]


def _drift(base, i, eps=1e-6):
    """the writer's per-file counter drift: one more eps on every file"""
    return base + eps * (i + 1)


def _make_gen1(path, n=120, nch=16, en_lo=345.0, en_hi=370.0,
               hex_xyz=(0.0, 0.0, 0.0), counts=3):
    """A file laid out exactly like a real gen1 cscan (printed from
    prj23G07489 2017-05-19T14_48_00): the SDD spectra ONLY under
    instrument/fluorescence (int32), data/ holding just en + io_r, the other
    counters in instrument/absorbed_beam, the positioners as per-point
    readback arrays, no emission axis."""
    with h5py.File(path, "w") as f:
        e = f.create_group("entry1")
        e.create_dataset("definition", data="NXsgm.nxdl.xml")
        e.create_dataset("command",
                         data=f"cscan en {en_lo:.0f} {en_hi:.0f} 60 0")
        e.create_dataset("start_time", data="2017-05-19T14:48:00-06:00")
        smp = e.create_group("sample")
        smp.create_dataset("description", data="CaPo4 L edge")
        pos = smp.create_group("positioner")
        for k, v in zip(("hex_x", "hex_y", "hex_z"), hex_xyz):
            pos.create_dataset(k, data=np.full(n, v, "f8"))
        d = e.create_group("data")
        d.create_dataset("en", data=np.linspace(en_lo, en_hi, n))
        d.create_dataset("io_r", data=np.full(n, 10000, "i8"))
        ins = e.create_group("instrument")
        ab = ins.create_group("absorbed_beam")
        ab.create_dataset("pd1_r", data=np.full(n, 200, "i8"))
        ab.create_dataset("tey_r", data=np.full(n, 3000, "i8"))
        ins.create_group("incoming_beam").create_dataset(
            "io_r", data=np.full(n, 10000, "i8"))
        flu = ins.create_group("fluorescence")
        for k in ("sdd1", "sdd2", "sdd3", "sdd4"):
            flu.create_dataset(k, data=np.full((n, nch), counts, "i4"))


def test_synthesize_gen1_layout_builds_from_instrument_groups(tmp_path):
    # prod: every gen1 member was excluded with "no sdd detectors" - the
    # synthesis looked for the spectra in data/ only, but gen1 keeps them
    # solely under instrument/fluorescence (and pd1_r / tey_r under
    # instrument/absorbed_beam)
    raw = tmp_path / "raw"
    os.makedirs(raw)
    n, nch = 120, 16
    for i in range(6):
        # the tilted-hexapod line: x and z step together, y a little
        _make_gen1(str(raw / _fname(i)), n=n, nch=nch,
                   hex_xyz=(-1.84 + 0.034 * i, -2.18 + 0.009 * i,
                            0.92 + 0.035 * i), counts=3 + i)
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(6)]
    res = nxssample.synthesize(members)
    meta = res["meta"]
    assert all(m["status"] == "ok" for m in meta["members"]), \
        [m.get("reason") for m in meta["members"]]
    assert meta["det_names"] == ["sdd1", "sdd2", "sdd3", "sdd4"]
    assert set(res["mon_names"]) == {"io_r", "pd1_r", "tey_r"}
    # arrays positioners resolve (median) and the diagonal is one line
    assert meta["classification"] == "line"
    assert len(meta["x_centres"]) == 6 and meta["y_centres"] == [0.0]
    assert meta["em_n"] == 0                     # gen1: no emission axis
    # the binned sums keep the whole signal (counts constant per member)
    for si, m in enumerate(members):
        total = res["cube"][si, :, 0, :].sum()
        assert total == pytest.approx((3 + si) * nch * n, rel=1e-6)
    # monitor counters carry through: tey_r (absorbed_beam) per point
    names = res["mon_names"]
    tey = res["mons"][:, :, names.index("tey_r")]
    cnt = res["cnts"]
    assert np.nanmax(np.abs(tey / np.maximum(cnt, 1) - 3000)[cnt > 0]) < 1e-3


def test_locate_monitor_prefers_data_then_instrument(tmp_path):
    p = str(tmp_path / "m.h5")
    with h5py.File(p, "w") as f:
        e = f.create_group("entry1")
        e.create_group("data").create_dataset("i0", data=np.arange(3))
        e.create_group("instrument/incoming_beam").create_dataset(
            "i0", data=np.arange(3) + 100)           # mirror: data/ wins
        e.create_group("instrument/absorbed_beam").create_dataset(
            "tey_r", data=np.arange(3))
        e.create_group("sample")
    with h5py.File(p, "r") as f:
        ent = f["entry1"]
        assert list(nxssample._locate_monitor(ent, "i0")[:]) == [0, 1, 2]
        assert list(nxssample._locate_monitor(ent, "tey_r")[:]) == [0, 1, 2]
        assert nxssample._locate_monitor(ent, "pd1_r") is None
        assert nxssample._locate(ent, "sdd1", "instrument/fluorescence") is None


def test_cluster_axis_jitter_dominated_grid_regression():
    # measured on prj35C12468 'MgFe-1-R-EXAFS': 2 columns x 10 files, every
    # file's x drifts by 1e-6 on top of the column value. 18 of the 19 gaps
    # are jitter, so the old median-gap tolerance (3.5e-7) minted one
    # "centre" per file: 15 clusters for 2 columns.
    xs = [_drift(4.9, i) for i in range(10)] + [_drift(4.6, i)
                                                 for i in range(10, 20)]
    centres, index = nxssample.cluster_axis(xs)
    assert len(centres) == 2
    assert centres[0] == pytest.approx(4.6, abs=1e-4)
    assert centres[1] == pytest.approx(4.9, abs=1e-4)
    assert len({index[v] for v in xs[:10]}) == 1
    assert len({index[v] for v in xs[10:]}) == 1


def test_cluster_axis_keeps_resolved_steps_apart():
    # regular raster, no jitter: no break in the gaps -> median rule, every
    # position its own cluster
    xs = [round(0.05 * i, 6) for i in range(10)]
    assert len(nxssample.cluster_axis(xs)[0]) == 10
    # a fine genuine raster next to a big gap: the 20x ratio is there, but
    # the "jitter" side (5 um) is stage-resolved motion, not drift - the
    # break is rejected (above DRIFT_SPAN) and nothing merges
    fine = [0.0, 0.005, 0.010, 0.015, 0.115]
    assert len(nxssample.cluster_axis(fine)[0]) == 5


def test_position_model_classifies_on_cluster_indices():
    xs = [_drift(4.9, i) for i in range(10)] + [_drift(4.6, i)
                                                 for i in range(10, 20)]
    ys = [round(-3.5 + 0.1 * (i % 10), 6) + 1e-6 * i for i in range(20)]
    pm = nxssample.position_model(xs, ys)
    assert pm["classification"] == "grid"          # 2 x 10, fully occupied
    assert len(pm["x_centres"]) == 2 and len(pm["y_centres"]) == 10
    assert pm["line_axis"] is None
    assert all(i is not None for i in pm["ix"] + pm["iy"])
    # members of a column share ix; rows repeat across the two columns
    assert len(set(pm["ix"][:10])) == 1 and pm["ix"][0] != pm["ix"][10]
    assert pm["iy"][:10] == pm["iy"][10:]


def test_position_model_axis_aligned_line_and_drift():
    # x never leaves one position (drift only), y walks: an axis-aligned
    # line, one centre on the constant axis
    xs = [_drift(2.0, i) for i in range(10)]
    ys = [0.1 * i + 1e-6 * i for i in range(10)]
    pm = nxssample.position_model(xs, ys)
    assert pm["classification"] == "line"
    assert len(pm["x_centres"]) == 1 and len(pm["y_centres"]) == 10
    assert pm["line_axis"] is None


def test_position_model_diagonal_line_becomes_a_strip():
    # gen1 hexapod geometry: the stage walks a tilted line, so both
    # readbacks change on every file. n x n "scatter" on raw values; a
    # line along its own axis once collinearity is recognised.
    n = 10
    xs = [0.034 * i + 1e-4 * ((i * 7) % 3) for i in range(n)]
    ys = [0.009 * i + 1e-4 * ((i * 5) % 3) for i in range(n)]
    pm = nxssample.position_model(xs, ys)
    assert pm["classification"] == "line"
    assert len(pm["x_centres"]) == n and pm["y_centres"] == [0.0]
    assert pm["iy"] == [0] * n
    assert pm["ix"] == sorted(pm["ix"]) or pm["ix"] == sorted(pm["ix"],
                                                              reverse=True)
    la = pm["line_axis"]
    assert la["length"] == pytest.approx(
        float(np.hypot(0.034 * 9, 0.009 * 9)), rel=0.02)
    assert abs(la["ux"]) == pytest.approx(0.034 / np.hypot(0.034, 0.009),
                                          rel=0.02)
    # centres are ordered distances along the line with the true step
    steps = np.diff(pm["x_centres"])
    assert steps.min() == pytest.approx(np.hypot(0.034, 0.009), rel=0.05)


def test_position_model_scatter_stays_sparse():
    xs = [0, 0.4, 0.9, 0.1, 0.7, 0.3, 0.8]
    ys = [0, 0.7, 0.2, 0.5, 0.9, 0.1, 0.6]
    pm = nxssample.position_model(xs, ys)
    assert pm["classification"] == "sparse"
    assert pm["line_axis"] is None


def test_position_model_missing_positions_are_none():
    pm = nxssample.position_model([0.0, None, 0.1, 0.2],
                                  [0.0, None, 0.0, 0.0])
    assert pm["classification"] == "line"
    assert pm["ix"][1] is None and pm["iy"][1] is None


def test_read_positions_gen1_array_positioners_use_the_median(tmp_path):
    # gen1 stores the positioners as per-point readback arrays; the scan's
    # position is their median (a stray bad readback must not move it)
    p = tmp_path / "g1.nxs"
    with h5py.File(str(p), "w") as f:
        smp = f.create_group("entry1").create_group("sample")
        pos = smp.create_group("positioner")
        hx = np.full(1510, -1.7, dtype="f4")
        hx[5] = 40.0                                   # glitch
        pos.create_dataset("hex_x", data=hx)
        pos.create_dataset("hex_y", data=np.full(1510, 2.2, dtype="f4"))
    with h5py.File(str(p), "r") as f:
        x, y = nxssample.read_positions(f, f["entry1"])
    assert x == pytest.approx(1.7, abs=1e-5)           # sign-flipped hex_x
    assert y == pytest.approx(-2.2, abs=1e-5)


def test_synthesize_jittered_grid_is_a_grid(tmp_path):
    # end to end: the synthesis of a 2 x 3 grid whose coordinates carry the
    # per-file counter drift must serve 2 x 3 centres, not one per file
    root = tmp_path / "data"
    raw = root / "prjS00001" / "raw"
    os.makedirs(raw)
    cells = [(c, r) for c in range(2) for r in range(3)]
    for i, (c, r) in enumerate(cells):
        make_nxs(str(raw / _fname(i)), gen=2, n=60, nch=16,
                 pos=(_drift(4.9 - 0.3 * c, i), _drift(-3.5 + 0.1 * r, i)),
                 sample_name="Jit")
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(len(cells))]
    meta = nxssample.synthesize(members)["meta"]
    assert meta["classification"] == "grid"
    assert len(meta["x_centres"]) == 2 and len(meta["y_centres"]) == 3
    got = {(m["ix"], m["iy"]) for m in meta["members"]}
    assert len(got) == 6                               # every cell filled once
    assert meta["line_axis"] is None


def test_synthesize_diagonal_line_reports_its_axis(tmp_path):
    root = tmp_path / "data"
    raw = root / "prjS00001" / "raw"
    os.makedirs(raw)
    n = 6
    for i in range(n):
        make_nxs(str(raw / _fname(i)), gen=2, n=60, nch=16,
                 pos=(0.034 * i, 0.009 * i), sample_name="Diag")
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(n)]
    meta = nxssample.synthesize(members)["meta"]
    assert meta["classification"] == "line"
    assert len(meta["x_centres"]) == n and meta["y_centres"] == [0.0]
    assert meta["line_axis"]["length"] > 0
    assert [m["iy"] for m in meta["members"]] == [0] * n


def test_classify_positions():
    assert nxssample.classify_positions([], []) == "nopos"
    assert nxssample.classify_positions([1, 1], [2, 2]) == "single"
    # one axis constant -> line
    assert nxssample.classify_positions([0, 1, 2], [5, 5, 5]) == "line"
    # <=3 distinct positions with repeats -> series (not a grid)
    assert nxssample.classify_positions([0, 0, 0, 1], [0, 1, 0, 1]) == "series"
    # full 2x2 -> grid
    assert nxssample.classify_positions([0, 0, 1, 1], [0, 1, 0, 1]) == "grid"
    assert nxssample.classify_positions([0, 0, 0, 0, 1, 1, 1, 1],
                                        [0, 1, 2, 3, 0, 1, 2, 3]) == "grid"
    # scattered: 7 points over a 4x4 lattice (density < 0.5) -> sparse
    assert nxssample.classify_positions([0, 0, 1, 1, 2, 2, 3],
                                        [0, 3, 1, 3, 0, 2, 1]) == "sparse"


# --------------------------------------------------------------------------- #
# energy axes
# --------------------------------------------------------------------------- #

def test_clean_axis_drops_dups_reversals_tail():
    en = np.array([1.0, 1.0, 1.0, 2.0, 1.9, 3.0, 3.0, 3.0])
    assert list(nxssample.clean_axis(en)) == [1.0, 2.0, 3.0]


def test_snap_drift_merges_noise_axis():
    # an axis spanning less than DRIFT_SPAN is encoder drift around one
    # position: every value becomes the axis mean; a wider axis (a
    # resolved raster) passes through untouched; missing positions stay
    # missing whatever the span
    drift = [-4.953006, -4.953008, -4.953011, -4.953026]
    out = nxssample.snap_drift(drift)
    assert len(out) == 4
    assert all(v == pytest.approx(float(np.mean(drift))) for v in out)
    raster = [0.0, 0.05, 0.10]              # span 0.1 >= 0.01: unchanged
    assert nxssample.snap_drift(raster) == raster
    mixed = [None, -4.953006, -4.953026]
    snapped = nxssample.snap_drift(mixed)
    assert snapped[0] is None
    assert snapped[1] == snapped[2]


def test_ramp_energy_keeps_every_sample_between_updates():
    # the encoder updates (strict new maxima) anchor the ramp; stale
    # repeats and a reversal are real samples and get the energy
    # interpolated by index; the parked tail carries no ramp energy
    en = np.array([1.0, 1.0, 1.0, 2.0, 1.9, 3.0, 3.0, 3.0])
    i0, i1, e = nxssample.ramp_energy(en)
    assert (i0, i1) == (0, 6)
    assert e == pytest.approx([1.0, 4 / 3, 5 / 3, 2.0, 2.5, 3.0])
    assert np.all(np.diff(e) >= 0)
    # nothing to anchor on: no samples rather than a guess
    assert nxssample.ramp_energy(np.array([5.0, 5.0, 5.0]))[2].size == 0


def test_axis_ptp_reduces_in_slices(tmp_path):
    # _axis_ptp reduces a 1-D dataset in bounded slices to its spread -
    # the same value the whole-array ptp would give, whatever the slice
    # size, without the array ever residing in memory. A constant axis
    # (a parked gap) reduces to ~0, below GAP_VARY_EPS: not a 2D scan.
    p = tmp_path / "a.nxs"
    vals = np.concatenate([np.full(40000, 15.5),
                           np.linspace(15.5, 21.5, 100),
                           np.full(30000, 21.5)])
    with h5py.File(str(p), "w") as f:
        f.create_dataset("gap", data=vals)
    with h5py.File(str(p), "r") as f:
        ds = f["gap"]
        assert nxssample._axis_ptp(ds) == pytest.approx(6.0)
        assert nxssample._axis_ptp(ds, slice_size=7) == pytest.approx(6.0)
    with h5py.File(str(p), "r+") as f:
        f["gap"][...] = np.full(vals.size, 15.5)
    with h5py.File(str(p), "r") as f:
        assert nxssample._axis_ptp(f["gap"]) == pytest.approx(0.0)


def _stale_member(path, i, n=400, level=None, rng=None):
    """A member whose mono encoder updates every 4th sample (the slow-file
    pattern: ~half the raw ``en`` values repeat the previous one), the
    phase shifted per member, with a constant or Poisson SDD signal."""
    make_nxs(path, gen=2, n=n, nch=16, pos=(0.0, 0.0), sample_name="T")
    with h5py.File(path, "r+") as f:
        d = f["entry1"]["data"]
        en = np.repeat(np.linspace(520.0 + 0.013 * i, 540.0 + 0.013 * i,
                                   n // 4), 4)
        d["en"][...] = en
        if level is not None:
            vals = (np.full((n, 16), level, dtype="f4") if rng is None
                    else rng.poisson(level, (n, 16)).astype("f4"))
            d["sdd1"][...] = vals


def test_binning_has_no_occupancy_comb(tmp_path):
    # a constant per-point signal must come out constant in every bin
    # however many samples each bin holds: the sum of a 0.1 eV bin over a
    # 0.05 eV ramp holds 2 or 3 samples, and printed that 33 % comb into
    # the data before the counts were divided out
    raw = tmp_path / "raw"
    os.makedirs(raw)
    members = []
    for i in range(3):
        p = str(raw / _fname(i))
        _stale_member(p, i, level=7.0)
        members.append({"id": i, "name": _fname(i), "path": p})
    res = nxssample.synthesize(members, bin_w=0.0875)
    # the raw per-member bin sums DO carry the comb (the old output) ...
    sums = res["cube"][0, :, 0, 0]
    ok = res["cnts"][0] > 0
    assert sums[ok].std() / sums[ok].mean() > 0.2
    # ... the served per-point mean does not
    stack = samplestack.SampleStack(res)
    d = stack.read_det("sdd1")[:, 0]
    assert np.allclose(d[np.isfinite(d)], 7.0)
    assert np.isfinite(d).sum() > 0.9 * stack.n_bins
    # and each member's own samples are all counted: 400 raw samples, the
    # ramp from the first to the last encoder update (397) - none dropped
    # for being stale; only the common window's edges clip (n_out)
    for i, m in enumerate(res["meta"]["members"]):
        assert m["n_points"] == 397
        assert int(res["cnts"][i].sum()) + m["n_out"] == 397
        assert m["n_out"] <= 3


def test_pooling_members_improves_signal_to_noise(tmp_path):
    # the point of the synthesis: independent scans of the same sample
    # pooled bin-by-bin have sqrt(N) the S/N of a single one
    rng = np.random.default_rng(7)
    raw = tmp_path / "raw"
    os.makedirs(raw)
    members = []
    n_mem = 9
    for i in range(n_mem):
        p = str(raw / _fname(i))
        _stale_member(p, i % 4, n=800, level=100.0, rng=rng)
        members.append({"id": i, "name": _fname(i), "path": p})
    res = nxssample.synthesize(members, bin_w=0.25)
    stack = samplestack.SampleStack(res)
    pooled = stack.read_det("sdd1")[:, 0]
    single = res["cube"][0, :, 0, 0] / np.maximum(res["cnts"][0], 1)
    ok = res["cnts"][0] > 0
    s_pooled = np.nanstd(pooled[ok])
    s_single = np.std(single[ok])
    assert pooled[ok].mean() == pytest.approx(100.0, rel=0.02)   # unbiased
    assert s_single / s_pooled > 0.7 * np.sqrt(n_mem)


def test_choose_bin_width_follows_density():
    # ~0.03 eV steps over 50 eV: pooled p95 ~0.031 -> need ~0.04 -> 0.05
    lo, hi = 270.0, 320.0
    axes = [np.arange(lo, hi, 0.03), np.arange(lo, hi, 0.031) + 0.005]
    w = nxssample.choose_bin_width(axes)
    assert w == 0.05
    # the contract: under 1% empty cells at the chosen width
    nb = int(np.ceil((hi - lo) / w))
    empty = tot = 0
    for a in axes:
        idx = np.floor((a - lo) / w).astype(int)
        idx = idx[(idx >= 0) & (idx < nb)]
        cnt = np.bincount(idx, minlength=nb)
        empty += int((cnt == 0).sum())
        tot += nb
    assert empty / tot < 0.01


# --------------------------------------------------------------------------- #
# synthesis
# --------------------------------------------------------------------------- #

def _fname(i):
    """The fixture's file name for member i (single source of truth:
    make_nxs writes exactly the path given)."""
    return f"2024-05-14t10-{i:02d}-00-0600.nxs"


def _grid_project(tmp_path, n_files=4, n=100, nch=16, zp=None,
                  image=False):
    """n_files cscan stacks on a 2x2 grid, same command + sample name."""
    root = tmp_path / "data"
    raw = root / "prjS00001" / "raw"
    os.makedirs(raw)
    pos = [(0.0, 0.0), (0.1, 0.0), (0.0, 0.05), (0.1, 0.05)]
    for i in range(n_files):
        make_nxs(str(raw / _fname(i)), gen=2,
                 n=n + i, nch=nch, pos=pos[i % 4],
                 zp=None if zp is None else zp + 0.1 * i,
                 image=image, sample_name="TriTest")
    db = str(tmp_path / "cat.db")
    assert scanner.main(["--data-root", str(root), "--db", db,
                         "--layout", "user", "--workers", "1"]) == 0
    nxsread.clear_cache()
    return root, db, str(root / "prjS00001"), raw, pos


def test_synthesize_grid_sums_and_cube(tmp_path):
    root, db, base, raw, pos = _grid_project(tmp_path)
    members = [{"id": i, "name": _fname(i),
                "path": str(raw / _fname(i))}
               for i in range(4)]
    res = nxssample.synthesize(members)
    assert not res.get("cancelled")
    meta = res["meta"]
    assert meta["classification"] == "grid"
    assert len(meta["x_centres"]) == 2 and len(meta["y_centres"]) == 2
    assert all(m["status"] == "ok" for m in meta["members"])
    # ratio-of-sums: tey=0.5, i0=1e5 in the fixture -> 5e-6 everywhere
    # (the synthesis keeps the raw [S, B, M] monitor sums)
    names = res["mon_names"]
    tey_m = res["mons"][:, :, names.index("tey")]
    i0_m = res["mons"][:, :, names.index("i0")]
    ratio = tey_m / i0_m
    assert np.nanmax(np.abs(ratio - 5e-6)) < 1e-11
    # the binned sums preserve the total signal (window covers all points)
    for i, m in enumerate(members):
        with h5py.File(m["path"], "r") as f:
            d = f["entry1"]["data"]
            en = d["en"][:].astype("f8")
            keep = np.ones(en.size, bool)
            keep[1:] = en[1:] > np.maximum.accumulate(en)[:-1]
            tey = d["tey"][:].astype("f8")
        assert tey_m[i].sum() == pytest.approx(tey[keep].sum(), rel=1e-5)
    # independent bin model for one scan: recompute bin sums by hand
    with h5py.File(members[0]["path"], "r") as f:
        d = f["entry1"]["data"]
        en = d["en"][:].astype("f8")
        keep = np.ones(en.size, bool)
        keep[1:] = en[1:] > np.maximum.accumulate(en)[:-1]
        en, tey = en[keep], d["tey"][:].astype("f8")[keep]
    lo, w, nb = meta["lo"], meta["bin_w"], meta["n_bins"]
    idx = np.clip(np.floor((en - lo) / w).astype(int), 0, nb - 1)
    model = np.bincount(idx, weights=tey, minlength=nb)
    assert tey_m[0] == pytest.approx(model, rel=1e-5)
    # G5a: the cube keeps every detector separately; the monitor
    # counters join it as their own stack (fixture gen2: i0, tey, pd)
    assert res["cube"].shape == (4, nb, 4, 16)
    assert meta["det_names"] == ["sdd1", "sdd2", "sdd3", "sdd4"]
    assert meta["mon_names"] == ["i0", "tey", "pd"]
    assert res["mons"].shape == (4, nb, 3)


def test_synthesize_excludes_bad_files(tmp_path):
    root, db, base, raw, pos = _grid_project(tmp_path, n_files=2)
    bad = raw / _fname(0)
    bad.write_bytes(b"broken" * 50)
    members = [{"id": 0, "name": _fname(0), "path": str(bad)},
               {"id": 1, "name": _fname(1), "path": str(raw / _fname(1))}]
    res = nxssample.synthesize(members)
    st = {m["name"]: m for m in res["meta"]["members"]}
    assert st[_fname(0)]["status"] == "excluded"
    assert st[_fname(0)].get("reason")
    assert st[_fname(1)]["status"] == "ok"


def test_synthesize_2d_gap_member_refused(tmp_path):
    # G6a: a cmesh en x gap file is a 2D mesh - the stack synthesis would
    # silently collapse the gap axis and keep only part of the samples
    # (measured: 12.75% on the 61-gap-pass prod file). A member whose
    # `gap` dataset varies is refused with a reason; the rest builds.
    raw = tmp_path / "raw"
    os.makedirs(raw)
    make_nxs(str(raw / _fname(0)), gen=2, n=100, nch=16,
             pos=(0.0, 0.0), sample_name="T")
    make_nxs(str(raw / _fname(1)), gen=2, n=100, nch=16,
             pos=(0.1, 0.0), sample_name="T")
    with h5py.File(str(raw / _fname(0)), "r+") as f:
        f["entry1"]["data"].create_dataset(
            "gap", data=np.linspace(15.5, 21.5, 100))   # a swept gap
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(2)]
    res = nxssample.synthesize(members)
    assert "meta" in res                      # the good member still builds
    st = {m["name"]: m for m in res["meta"]["members"]}
    assert st[_fname(0)]["status"] == "excluded"
    assert "2D energy x undulator-gap" in st[_fname(0)]["reason"]
    assert st[_fname(1)]["status"] == "ok"
    # a group of nothing but 2D files: meta_only, reason carried
    res2 = nxssample.synthesize(members[:1])
    assert "meta" not in res2
    m0 = res2["meta_only"]["members"][0]
    assert m0["status"] == "excluded"
    assert "2D energy x undulator-gap" in m0["reason"]


def test_constant_gap_and_jitter_members_synthesize(tmp_path):
    # the guard must not false-positive: a constant gap (a parked readback,
    # ptp below GAP_VARY_EPS) and a jittery en axis are ordinary 1D stacks
    # and keep their members
    raw = tmp_path / "raw"
    os.makedirs(raw)
    make_nxs(str(raw / _fname(0)), gen=2, n=100, nch=16,
             pos=(0.0, 0.0), sample_name="T")
    make_nxs(str(raw / _fname(1)), gen=2, n=100, nch=16,
             pos=(0.1, 0.0), sample_name="T")
    with h5py.File(str(raw / _fname(0)), "r+") as f:
        f["entry1"]["data"].create_dataset(
            "gap", data=np.full(100, 15.5))          # parked gap
    p1 = str(raw / _fname(1))
    with h5py.File(p1, "r+") as f:
        en = np.linspace(520.0, 570.0, 100)
        en[40:43] = en[39]                    # stale repeats, slow encoder
        en[43] = en[42] - 0.03                # one jitter-scale reversal
        f["entry1"]["data"]["en"][...] = en
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(2)]
    res = nxssample.synthesize(members)
    assert "meta" in res
    assert all(m["status"] == "ok" for m in res["meta"]["members"])


def test_synthesize_mismatched_windows(tmp_path):
    # prod G4b lesson: members scanned over slightly different energy
    # ranges - the bin index is clipped to the common window but the
    # signal arrays must be clipped with it (bincount length mismatch
    # crashed the first prod run), and the dropped points are counted.
    raw = tmp_path / "raw"
    os.makedirs(raw)
    make_nxs(str(raw / _fname(0)), gen=2, n=100, nch=16,
             en_lo=520.0, en_hi=570.0, pos=(0.0, 0.0), sample_name="T")
    make_nxs(str(raw / _fname(1)), gen=2, n=100, nch=16,
             en_lo=521.0, en_hi=569.0, pos=(0.1, 0.0), sample_name="T")
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(2)]
    res = nxssample.synthesize(members)
    assert not res.get("cancelled") and "meta" in res
    m0, m1 = res["meta"]["members"]
    assert m0["status"] == "ok" and m1["status"] == "ok"
    assert m0["n_out"] > 0 and m1["n_out"] == 0   # wider scan loses edges
    # independent model: member 0's sums cover only its in-window points
    lo, w, nb = res["meta"]["lo"], res["meta"]["bin_w"], res["meta"]["n_bins"]
    assert lo == pytest.approx(521.0, abs=0.5)   # common window starts at
    # the narrower scan's first point
    with h5py.File(members[0]["path"], "r") as f:
        d = f["entry1"]["data"]
        en = d["en"][:].astype("f8")
        keep = np.ones(en.size, bool)
        keep[1:] = en[1:] > np.maximum.accumulate(en)[:-1]
        en, tey = en[keep], d["tey"][:].astype("f8")[keep]
    sel = (en >= lo) & (en <= lo + nb * w)
    idx = np.clip(np.floor((en[sel] - lo) / w).astype(int), 0, nb - 1)
    model = np.bincount(idx, weights=tey[sel], minlength=nb)
    assert res["mons"][0, :, res["mon_names"].index("tey")] \
        == pytest.approx(model, rel=1e-5)


def test_synthesize_per_detector_integrity(tmp_path):
    # G5a: each SDD keeps its own spectrum through the binning - never
    # summed, no cross-talk between detectors; a member missing one
    # keeps zeros for it (the gen3 mid-stack-gap convention, never
    # interpolated)
    raw = tmp_path / "raw"
    os.makedirs(raw)
    for i in range(2):
        make_nxs(str(raw / _fname(i)), gen=2, n=100, nch=16,
                 pos=(0.1 * i, 0.0), sample_name="T")
        with h5py.File(str(raw / _fname(i)), "r+") as f:
            d = f["entry1"]["data"]
            n = d["en"].size
            for j, s in enumerate(nxssample._SDDS):
                d[s][...] = (np.arange(n)[:, None] * (j + 1)
                             + np.arange(16)[None, :]).astype("f4")
    with h5py.File(str(raw / _fname(1)), "r+") as f:
        del f["entry1/data"]["sdd3"]          # second member lacks sdd3
    members = [{"id": i, "name": _fname(i),
                "path": str(raw / _fname(i))} for i in range(2)]
    res = nxssample.synthesize(members)
    meta = res["meta"]
    assert meta["det_names"] == ["sdd1", "sdd2", "sdd3", "sdd4"]
    nb, nch = meta["n_bins"], 16
    cube = res["cube"]
    assert cube.shape == (2, nb, 4, nch)
    lo, w = meta["lo"], meta["bin_w"]
    for i in range(2):
        with h5py.File(members[i]["path"], "r") as f:
            d = f["entry1"]["data"]
            en = d["en"][:].astype("f8")
            keep = np.ones(en.size, bool)
            keep[1:] = en[1:] > np.maximum.accumulate(en)[:-1]
            en = en[keep]
        idx = np.clip(np.floor((en - lo) / w).astype(int), 0, nb - 1)
        for j, s in enumerate(meta["det_names"]):
            with h5py.File(members[i]["path"], "r") as f:
                if s not in f["entry1"]["data"]:
                    continue                  # zeros, checked below
                arr = f["entry1"]["data"][s][:][keep].astype("f8")
            model = np.zeros((nb, nch))
            for b in range(nb):
                sel = idx == b
                if sel.any():
                    model[b] = arr[sel].sum(axis=0)
            assert cube[i, :, j, :] == pytest.approx(model, rel=1e-4)
    # member 1 lacks sdd3: its slice stays zero, member 0's is real
    assert np.abs(cube[1, :, 2, :]).max() == 0.0
    assert np.abs(cube[0, :, 2, :]).max() > 0.0


def test_synthesize_bin_w_parameter(tmp_path):
    # G5a: an explicit width is honoured exactly (the Groups tab offers
    # it); None keeps the automatic guess from the pooled point density
    raw = tmp_path / "raw"
    os.makedirs(raw)
    for i in range(2):
        make_nxs(str(raw / _fname(i)), gen=2, n=100, nch=16,
                 pos=(0.1 * i, 0.0), sample_name="T")
    members = [{"id": i, "name": _fname(i),
                "path": str(raw / _fname(i))} for i in range(2)]
    res = nxssample.synthesize(members, bin_w=0.2)
    assert res["meta"]["bin_w"] == pytest.approx(0.2)
    assert np.allclose(np.diff(res["edges"]), 0.2)
    auto = nxssample.synthesize(members)
    assert auto["meta"]["bin_w"] in nxssample.NICE_WIDTHS


def test_cache_roundtrip_and_key(tmp_path):
    root, db, base, raw, pos = _grid_project(tmp_path)
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(4)]
    res = nxssample.synthesize(members)
    mtimes = [111, 222, 333, 444]
    k1 = nxssample.cache_key("prjS00001", 1, members, mtimes)
    k2 = nxssample.cache_key("prjS00001", 1, members, [111, 222, 333, 999])
    assert k1 != k2
    assert nxssample.cache_key("prjS00001", 1, members, mtimes) == k1
    # G7b: the energy spacing is part of the key - another width is
    # another cache (the earlier dataset survives a rebuild), and an
    # omitted width keeps the legacy hash exactly (pre-G7b files keep
    # resolving)
    k02 = nxssample.cache_key("prjS00001", 1, members, mtimes, bin_w=0.2)
    k05 = nxssample.cache_key("prjS00001", 1, members, mtimes, bin_w=0.5)
    assert k02 != k05 and k02 != k1 and k05 != k1
    assert nxssample.cache_key("prjS00001", 1, members, mtimes,
                               bin_w=0.2) == k02
    assert nxssample.cache_key("prjS00001", 1, members, mtimes,
                               bin_w=None) == k1
    path = nxssample.build(str(tmp_path / "cache"), k1, res)
    back = nxssample.load(path)
    assert back is not None
    assert back["meta"]["classification"] == "grid"
    assert np.allclose(back["cube"], res["cube"])
    # G5a: per-detector cube + monitor stack + their names survive
    assert np.allclose(back["mons"], res["mons"])
    assert back["det_names"] == res["det_names"]
    assert back["mon_names"] == res["mon_names"]
    # G4c: the emission axis rides along (the SDD ROI mapping needs it)
    assert back["em"] is not None
    assert np.allclose(back["em"], res["em"])
    assert nxssample.load(str(tmp_path / "cache" / "nope.npz")) is None
    # G7b: load_meta reads just the meta (the width list must not pull
    # the cube into the memoised store)
    assert nxssample.load_meta(path)["classification"] == "grid"
    assert nxssample.load_meta(str(tmp_path / "cache" / "nope.npz")) \
        is None
    # a pre-G5a v3 cache (summed cube, tey/i0/pd keys) reads as None,
    # so the group simply rebuilds at the new layout
    legacy = tmp_path / "cache" / "legacy.npz"
    np.savez(legacy, cube=np.zeros((1, 2, 16), "f4"),
             tey=np.zeros((1, 2)), i0=np.zeros((1, 2)),
             pd=np.zeros((1, 2)), edges=np.zeros(3),
             em=np.zeros(0), meta=b"{}")
    assert nxssample.load(str(legacy)) is None


# --------------------------------------------------------------------------- #
# synthesis metadata: positions, z, the emission axis
# --------------------------------------------------------------------------- #

def test_read_zpos_present_and_missing(tmp_path):
    p = tmp_path / "z.nxs"
    make_nxs(str(p), gen=2, pos=(1.0, 2.0), zp=-0.25)
    with h5py.File(str(p), "r") as f:
        assert nxssample.read_zpos(f, f["entry1"]) == pytest.approx(-0.25)
    p2 = tmp_path / "z2.nxs"
    make_nxs(str(p2), gen=2, pos=(1.0, 2.0))
    with h5py.File(str(p2), "r") as f:
        assert nxssample.read_zpos(f, f["entry1"]) is None


def test_synthesize_meta_carries_z_ix_iy_em(tmp_path):
    root, db, base, raw, pos = _grid_project(tmp_path, zp=-1.0)
    members = [{"id": i, "name": _fname(i),
                "path": str(raw / _fname(i))} for i in range(4)]
    res = nxssample.synthesize(members)
    meta = res["meta"]
    # zp per member, cluster indices on the 2x2 lattice
    for i, m in enumerate(meta["members"]):
        assert m["z"] == pytest.approx(-1.0 + 0.1 * i)
        assert m["ix"] == (i % 2)          # pos cycles x: 0, 0.1, 0, 0.1
        assert m["iy"] == (0 if i < 2 else 1)
    assert m["has_image"] is False
    # the emission axis rides in the result, its range in the meta
    assert res["em"] is not None
    assert meta["em_lo"] == pytest.approx(0.0)     # fixture: arange*10
    assert meta["em_hi"] == pytest.approx(150.0)
    assert meta["em_mismatch"] is False


def test_synthesize_emission_mismatch_flag(tmp_path):
    root, db, base, raw, pos = _grid_project(tmp_path, n_files=2)
    # one file's emission axis disagrees: flagged, never hidden
    with h5py.File(str(raw / _fname(1)), "r+") as f:
        f["entry1"]["data"]["emission"][...] += 5.0
    members = [{"id": i, "name": _fname(i),
                "path": str(raw / _fname(i))} for i in range(2)]
    res = nxssample.synthesize(members)
    assert res["meta"]["em_mismatch"] is True


def _built_grid(tmp_path, **kw):
    """A synthesized + cached 2x2-grid project, as the serving helpers
    see it (build + load round trip)."""
    root, db, base, raw, pos = _grid_project(tmp_path, **kw)
    members = [{"id": i, "name": _fname(i),
                "path": str(raw / _fname(i))} for i in range(4)]
    res = nxssample.synthesize(members)
    path = nxssample.build(str(tmp_path / "cache"), "k", res)
    return nxssample.load(path)


# --------------------------------------------------------------------------- #
# web surface
# --------------------------------------------------------------------------- #

@pytest.fixture
def sample_web(tmp_path):
    root, db, base, raw, pos = _grid_project(tmp_path)
    grouping.compute_groups(db, "prjS00001", base)
    saved = dict(web.STATE)
    web.STATE["db"] = db
    web.STATE["data_root"] = str(root)
    web.STATE["mode"] = "user"
    web.STATE["scope"] = access.Scope("user", str(root))
    # the job registry is module-level and every test reuses the same
    # prjS00001/<gid> key: start from an empty one so no earlier test's
    # job state (or a still-running pass's) leaks into this test
    web._SAMPLE_JOBS.clear()
    client = TestClient(web.app, raise_server_exceptions=False)
    import sqlite3
    con = sqlite3.connect(db)
    try:
        gid = con.execute("SELECT id FROM scan_groups LIMIT 1").fetchone()[0]
    finally:
        con.close()
    yield client, db, gid
    web._SAMPLE_JOBS.clear()
    web.STATE.clear()
    web.STATE.update(saved)
    nxsread.clear_cache()


def _wait_sample(client, project, gid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = client.get(f"/api/sample/{project}/{gid}").json()
        if not d["job"]["running"]:
            return d
        time.sleep(0.05)
    raise AssertionError("synthesis job did not finish in time")


def test_sample_endpoint_lifecycle(sample_web):
    client, db, gid = sample_web
    d = client.get("/api/sample/prjS00001/%d" % gid)
    assert d.status_code == 200
    j = d.json()
    assert j["built"] is False and j["meta"] is None
    assert j["group"]["sample_name"] == "TriTest"
    # the synthesis trigger's bin-width choices ride from the server
    assert j["nice_widths"] == list(nxssample.NICE_WIDTHS)

    r = client.post("/api/sample/prjS00001/%d/run" % gid)
    assert r.status_code == 200 and r.json()["started"] is True
    d = _wait_sample(client, "prjS00001", gid)
    job = d["job"]
    assert job["error"] is None and job["cancelled"] is False
    assert job["stage"] == "done" and job["cached"] is True
    assert d["built"] is True
    meta = d["meta"]
    assert meta["classification"] == "grid"
    assert meta["bin_w"] in nxssample.NICE_WIDTHS
    assert len(meta["members"]) == 4
    # G7b: the build's spacing is recorded - the state offers it, cached
    ws = d["widths"]
    assert [w["bin_w"] for w in ws] == [meta["bin_w"]]
    assert all(w["cached"] for w in ws)

    # a second run is a cache hit: instant, still "done"
    client.post("/api/sample/prjS00001/%d/run" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["job"]["stage"] == "done" and d["job"]["cached"] is True
    assert [w["bin_w"] for w in d["widths"]] == [meta["bin_w"]]

    # unknown group / project are honest 404s
    assert client.get("/api/sample/prjS00001/999999").status_code == 404
    assert client.get("/api/sample/prjNOPE/%d" % gid).status_code == 404


def test_sample_run_endpoint_bin_w(sample_web):
    # G5a: the run endpoint takes an explicit bin width; the same width
    # again is a cache hit, a different one re-runs the synthesis, and
    # non-positive widths are honest 422s
    client, db, gid = sample_web
    r = client.post("/api/sample/prjS00001/%d/run?bin_w=0.2" % gid)
    assert r.status_code == 200 and r.json()["state"]["bin_w"] == 0.2
    d = _wait_sample(client, "prjS00001", gid)
    assert d["job"]["error"] is None and d["built"] is True
    assert d["meta"]["bin_w"] == pytest.approx(0.2)
    # the same width again: instant cache hit
    client.post("/api/sample/prjS00001/%d/run?bin_w=0.2" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["job"]["stage"] == "done" and d["job"]["cached"] is True
    # a different width: re-runs onto its own grid (G7b: the 0.2 cache
    # stays on disk - see test_sample_width_switch_keeps_both_caches)
    client.post("/api/sample/prjS00001/%d/run?bin_w=0.5" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["job"]["error"] is None
    assert d["meta"]["bin_w"] == pytest.approx(0.5)
    assert d["meta"]["n_bins"] == pytest.approx(
        int(np.ceil((d["meta"]["hi"] - d["meta"]["lo"]) / 0.5 + 1e-9)))
    # non-positive widths are rejected before any job starts
    assert client.post(
        "/api/sample/prjS00001/%d/run?bin_w=0" % gid).status_code == 422
    assert client.post(
        "/api/sample/prjS00001/%d/run?bin_w=-1" % gid).status_code == 422


def test_sample_width_switch_keeps_both_caches(sample_web):
    # G7b: rebuilding at another spacing keeps the earlier dataset -
    # both caches live side by side, and switching back to the earlier
    # spacing is a cache hit (instant), never a rebuild
    client, db, gid = sample_web
    client.post("/api/sample/prjS00001/%d/run?bin_w=0.2" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is True and d["meta"]["bin_w"] == pytest.approx(0.2)
    key02, nb02 = d["cache_key"], d["meta"]["n_bins"]
    client.post("/api/sample/prjS00001/%d/run?bin_w=0.5" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is True
    assert d["meta"]["bin_w"] == pytest.approx(0.5)
    assert d["meta"]["n_bins"] != nb02          # a coarser grid, really
    assert d["cache_key"] != key02              # its own cache file
    # the 0.2 dataset survived on disk, and the state offers both
    # spacings as cached (recorded most-recent-last)
    cdir = os.path.join(os.path.dirname(db), "sample_cache")
    assert os.path.exists(os.path.join(cdir, key02 + ".npz"))
    ws = client.get("/api/sample/prjS00001/%d" % gid).json()["widths"]
    assert [(round(w["bin_w"], 6), w["cached"]) for w in ws] == \
        [(0.2, True), (0.5, True)]
    # switching back: no synthesis runs, the 0.2 grid serves again
    calls = []
    real = nxssample.synthesize
    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)
    nxssample.synthesize = spy
    try:
        client.post("/api/sample/prjS00001/%d/run?bin_w=0.2" % gid)
        d = _wait_sample(client, "prjS00001", gid)
    finally:
        nxssample.synthesize = real
    assert calls == []                          # a pure switch
    assert d["job"]["stage"] == "done" and d["job"]["cached"] is True
    assert d["meta"]["bin_w"] == pytest.approx(0.2)
    assert d["cache_key"] == key02
    # /info describes the dataset serving resolves (the 0.2 grid)
    assert client.get("/api/dataset/-%d/info" % gid).json()["n_points"] == 4


def test_sample_legacy_cache_adopted_on_width_switch(sample_web):
    # G7b: a pre-G7b dataset lives under the width-less cache key. It
    # serves as-is (no width recorded -> the legacy fallback); asking
    # for the width it holds adopts it into that width's cache - a
    # move, instant, no synthesis - and from then on the recorded
    # width resolves like any other build's
    client, db, gid = sample_web
    km = web._sample_key_and_members("prjS00001", gid)
    assert km is not None
    key, members = km
    # store exactly as pre-G7b code would have: no width in the key,
    # no width recorded
    res = nxssample.synthesize(members, bin_w=0.25)
    cdir = os.path.join(os.path.dirname(db), "sample_cache")
    nxssample.build(cdir, key, res)
    # the state serves it through the fallback and offers its spacing
    # (the meta names it) as cached
    d = client.get("/api/sample/prjS00001/%d" % gid).json()
    assert d["built"] is True
    assert d["meta"]["bin_w"] == pytest.approx(0.25)
    assert d["cache_key"] == key
    assert [(round(w["bin_w"], 6), w["cached"]) for w in d["widths"]] \
        == [(0.25, True)]
    assert client.get("/api/dataset/-%d/info" % gid).status_code == 200
    # switch to the held width: adopted (moved under the width's key),
    # instant - no synthesis runs
    calls = []
    real = nxssample.synthesize
    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)
    nxssample.synthesize = spy
    try:
        client.post("/api/sample/prjS00001/%d/run?bin_w=0.25" % gid)
        d = _wait_sample(client, "prjS00001", gid)
    finally:
        nxssample.synthesize = real
    assert calls == []
    assert d["job"]["cached"] is True
    assert d["cache_key"] != key                # the width's own key now
    assert not os.path.exists(os.path.join(cdir, key + ".npz"))   # moved
    assert os.path.exists(os.path.join(cdir, d["cache_key"] + ".npz"))
    # a spacing with no cache still rebuilds as before
    client.post("/api/sample/prjS00001/%d/run?bin_w=0.5" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is True and d["meta"]["bin_w"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# G7: the group box's file selection (which members the dataset pools)
# --------------------------------------------------------------------------- #

def _member_ids(client, gid):
    return sorted(m["id"] for m in client.get(f"/api/group/{gid}").json()
                  ["members"])


def test_sample_selection_roundtrip_and_corrupt_row(tmp_path):
    db = str(tmp_path / "sel.db")
    # never chosen -> everything selected (the default)
    assert sample_selection.get_excluded(db, "prjS00001", 7) == []
    sample_selection.set_excluded(db, "prjS00001", 7, [3, 1, 3])
    assert sample_selection.get_excluded(db, "prjS00001", 7) == [1, 3]
    # per group, and a corrupt row reads as "all selected", never a guess
    assert sample_selection.get_excluded(db, "prjS00002", 7) == []
    import sqlite3
    con = sqlite3.connect(db)
    con.execute("UPDATE sample_selection SET excluded='{' "
                "WHERE project='prjS00001'")
    con.commit()
    con.close()
    assert sample_selection.get_excluded(db, "prjS00001", 7) == []
    # G7b: build widths record most-recent-last (the last one is the
    # active spacing); a re-run at a recorded spacing moves it to the
    # end instead of piling up, and a width-less write keeps the
    # recorded widths - the two columns never clobber each other
    assert sample_selection.get_widths(db, "prjS00001", 7) == []
    assert sample_selection.get_active_width(db, "prjS00001", 7) is None
    sample_selection.set_excluded(db, "prjS00001", 7, [], bin_w=0.2)
    sample_selection.set_excluded(db, "prjS00001", 7, [], bin_w=0.5)
    assert sample_selection.get_widths(db, "prjS00001", 7) == [0.2, 0.5]
    assert sample_selection.get_active_width(db, "prjS00001", 7) == 0.5
    sample_selection.set_excluded(db, "prjS00001", 7, [1], bin_w=0.2)
    assert sample_selection.get_widths(db, "prjS00001", 7) == [0.5, 0.2]
    assert sample_selection.get_active_width(db, "prjS00001", 7) == 0.2
    assert sample_selection.get_excluded(db, "prjS00001", 7) == [1]
    sample_selection.set_excluded(db, "prjS00001", 7, [1, 3])
    assert sample_selection.get_widths(db, "prjS00001", 7) == [0.5, 0.2]
    # a corrupt widths column reads as "no recorded width" (serving
    # falls back to the legacy key), never a guessed spacing
    con = sqlite3.connect(db)
    con.execute("UPDATE sample_selection SET widths='[' WHERE gid=7")
    con.commit()
    con.close()
    assert sample_selection.get_widths(db, "prjS00001", 7) == []
    assert sample_selection.get_active_width(db, "prjS00001", 7) is None


def test_sample_selection_migrates_widths_column(tmp_path):
    # a pre-G7b database: the table exists without the widths column -
    # connecting adds it, the recorded selection keeps reading, and the
    # first width-bearing write lands next to it
    db = str(tmp_path / "old.db")
    import sqlite3
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE sample_selection (
            project    TEXT    NOT NULL,
            gid        INTEGER NOT NULL,
            excluded   TEXT    NOT NULL,
            updated_at TEXT,
            PRIMARY KEY (project, gid));
        INSERT INTO sample_selection VALUES ('prjX00001', 3, '[2]', 'x');
    """)
    con.commit()
    con.close()
    assert sample_selection.get_excluded(db, "prjX00001", 3) == [2]
    assert sample_selection.get_widths(db, "prjX00001", 3) == []
    sample_selection.set_excluded(db, "prjX00001", 3, [], bin_w=0.1)
    assert sample_selection.get_excluded(db, "prjX00001", 3) == []
    assert sample_selection.get_active_width(db, "prjX00001", 3) == 0.1


def test_sample_run_exclude_synthesizes_and_persists(sample_web):
    client, db, gid = sample_web
    ids = _member_ids(client, gid)
    assert len(ids) == 4
    drop = ids[:2]
    r = client.post("/api/sample/prjS00001/%d/run?exclude=%s"
                    % (gid, ",".join(map(str, drop))))
    assert r.status_code == 200
    assert r.json()["state"]["exclude"] == drop
    d = _wait_sample(client, "prjS00001", gid)
    assert d["job"]["error"] is None and d["built"] is True
    # only the selected members were read and binned
    assert sorted(m["id"] for m in d["meta"]["members"]) == ids[2:]
    # the selection is persisted: the state endpoint reports it, and the
    # combined view resolves the subset's cache
    d2 = client.get("/api/sample/prjS00001/%d" % gid).json()
    assert d2["excluded"] == drop
    info = client.get("/api/dataset/-%d/info" % gid).json()
    assert info["n_points"] == 2


def test_sample_run_exclude_validation(sample_web):
    client, db, gid = sample_web
    ids = _member_ids(client, gid)
    # an id that is not the group's: an honest 422, nothing queued
    r = client.post("/api/sample/prjS00001/%d/run?exclude=999999" % gid)
    assert r.status_code == 422 and "not a member" in r.json()["detail"]
    # everything unchecked: nothing to synthesize
    r = client.post("/api/sample/prjS00001/%d/run?exclude=%s"
                    % (gid, ",".join(map(str, ids))))
    assert r.status_code == 422 and "at least one" in r.json()["detail"]
    # garbage: a 422, never a silently ignored word
    r = client.post("/api/sample/prjS00001/%d/run?exclude=all" % gid)
    assert r.status_code == 422
    # an unknown group is a 404, not a job that fails later
    assert client.post("/api/sample/prjS00001/999999/run"
                       "?exclude=1").status_code == 404
    assert client.get("/api/sample/prjS00001/%d" % gid).json()["built"] \
        is False


def test_sample_selection_switch_serves_either_cache(sample_web):
    # two caches coexist; serving follows the persisted selection, and
    # switching back to an earlier one is a cache hit, not a rebuild
    client, db, gid = sample_web
    ids = _member_ids(client, gid)
    drop = ids[2:]
    client.post("/api/sample/prjS00001/%d/run?bin_w=0.2" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is True and d["excluded"] == []
    assert client.get("/api/dataset/-%d/info" % gid).json()["n_points"] == 4
    # the subset: its own cache, its own selection
    client.post("/api/sample/prjS00001/%d/run?bin_w=0.2&exclude=%s"
                % (gid, ",".join(map(str, drop))))
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is True and d["excluded"] == drop
    assert client.get("/api/dataset/-%d/info" % gid).json()["n_points"] == 2
    # back to all: the first cache still holds it at 0.2 eV -> instant
    client.post("/api/sample/prjS00001/%d/run?bin_w=0.2" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["job"]["stage"] == "done" and d["job"]["cached"] is True
    assert d["excluded"] == []
    assert client.get("/api/dataset/-%d/info" % gid).json()["n_points"] == 4


def test_sample_failed_selection_keeps_previous_dataset(sample_web,
                                                        tmp_path):
    # a rebuild whose selection holds nothing usable fails: the dataset
    # the last successful pass made keeps serving (the selection moves
    # only on success), and the failure is surfaced. (The victim file is
    # broken BEFORE any build - editing it later would invalidate the
    # caches through the mtime-keyed cache, which is a separate, wanted
    # behaviour.)
    client, db, gid = sample_web
    ids = _member_ids(client, gid)
    raw = tmp_path / "data" / "prjS00001" / "raw"
    victim = _member_path(raw, client, gid, ids[0])
    with h5py.File(str(victim), "r+") as f:
        ent = f["entry1"]
        for k in [k for k in ent["data"] if k.startswith("sdd")]:
            del ent["data"][k]
        if "fluorescence" in ent["instrument"]:
            for k in [k for k in ent["instrument"]["fluorescence"]
                      if k.startswith("sdd")]:
                del ent["instrument"]["fluorescence"][k]
    # the full pass builds with the three good members (the broken one
    # excluded with its reason) - this is the dataset that must survive
    client.post("/api/sample/prjS00001/%d/run" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is True and d["excluded"] == []
    assert client.get("/api/dataset/-%d/info" % gid).json()["n_points"] == 3
    # a pass selecting only the broken file fails ...
    r = client.post("/api/sample/prjS00001/%d/run?exclude=%s"
                    % (gid, ",".join(map(str, ids[1:]))))
    assert r.status_code == 200          # a valid selection: the job runs
    d = _wait_sample(client, "prjS00001", gid)
    assert d["job"]["meta_only"] is True
    assert "excluded" in (d["job"]["error"] or "")
    # ... and moves nothing: the three-member dataset still serves
    assert d["excluded"] == []
    assert d["built"] is True
    assert client.get("/api/dataset/-%d/info" % gid).json()["n_points"] == 3


def _member_path(raw, client, gid, member_id):
    for m in client.get(f"/api/group/{gid}").json()["members"]:
        if m["id"] == member_id:
            return raw / m["name"]
    raise AssertionError(member_id)


def test_2d_gap_group_smooth_ramp_on_a_mesh_command_refuses(sample_web,
                                                            tmp_path):
    # G6a end-to-end (reworked for G6b): a group whose members carry a
    # *varying* gap is no longer a bare refusal - the stack synthesis
    # excludes them (mesh2d) and the mesh synthesis takes over. What
    # stays an honest refusal: a MESH command whose gap varies beyond
    # GAP_VARY_EPS without resolved steps (a smooth drift - no jump >
    # GAP_STEP_EPS): neither a stack (it would truncate) nor a mesh (no
    # second axis to resolve). The job fails with the reason surfaced,
    # cache stays empty.
    client, db, gid = sample_web
    raw = tmp_path / "data" / "prjS00001" / "raw"
    for i in range(4):
        p = raw / _fname(i)
        n = 100 + i
        with h5py.File(str(p), "r+") as f:
            # smooth ramp: ptp 0.2 (> GAP_VARY_EPS) but step 0.002
            # (< GAP_STEP_EPS, no resolved segments either)
            f["entry1"]["data"].create_dataset(
                "gap", data=15.5 + 0.2 * np.arange(n) / n)
            del f["entry1"]["command"]
            f["entry1"].create_dataset(
                "command", data="cmesh en 520 570 60 und 15 16 10")
    client.post(f"/api/sample/prjS00001/{gid}/run")
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is False
    assert d["job"]["meta_only"] is True
    err = d["job"]["error"] or ""
    assert "4 of 4 members excluded" in err
    assert "no resolved steps" in err


def test_tracking_gap_cscan_group_builds_as_a_stack(sample_web, tmp_path):
    # prod regression: an ordinary cscan's undulator gap TRACKS the energy
    # (measured on AlPO4 cscan en 1550-1610: gap 27.76 -> 28.27 mm, 513
    # distinct values, ~0.001 mm per sample). It varies past GAP_VARY_EPS
    # but has no resolved jump - it is not a mesh, and the G6a guard
    # refused every such group (the whole group "excluded", nothing built).
    client, db, gid = sample_web
    raw = tmp_path / "data" / "prjS00001" / "raw"
    for i in range(4):
        n = 100 + i
        with h5py.File(str(raw / _fname(i)), "r+") as f:
            f["entry1"]["data"].create_dataset(
                "gap", data=27.76 + 0.51 * np.arange(n) / n)
    client.post(f"/api/sample/prjS00001/{gid}/run")
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is True, d["job"].get("error")
    assert all(m["status"] == "ok" for m in d["meta"]["members"])
    assert d["meta"].get("kind") != "mesh"          # a stack, not a mesh
    assert "x_centres" in d["meta"]


def test_axis_max_jump_sees_steps_not_ramps(tmp_path):
    p = tmp_path / "j.h5"
    with h5py.File(str(p), "w") as f:
        f.create_dataset("ramp", data=27.76 + 0.51 * np.arange(1000) / 1000)
        stepped = np.concatenate([np.full(50, 15.5), np.full(50, 15.6)])
        f.create_dataset("stepped", data=stepped)
        f.create_dataset("one", data=np.array([3.0]))
    with h5py.File(str(p), "r") as f:
        assert nxssample._axis_max_jump(f["ramp"]) < 0.001
        assert nxssample._axis_max_jump(f["stepped"]) == pytest.approx(0.1)
        # the jump sits between index 49 and 50: slice boundary at 50 must
        # not hide it, and neither must any other slicing
        for s in (7, 49, 50, 51):
            assert nxssample._axis_max_jump(f["stepped"],
                                            slice_size=s) == pytest.approx(0.1)
        assert nxssample._axis_max_jump(f["one"]) == 0.0


def test_synthesize_tracking_gap_keeps_every_member_and_sample(tmp_path):
    raw = tmp_path / "raw"
    os.makedirs(raw)
    for i in range(2):
        make_nxs(str(raw / _fname(i)), gen=2, n=100, nch=16,
                 pos=(0.1 * i, 0.0), sample_name="T")
        with h5py.File(str(raw / _fname(i)), "r+") as f:
            f["entry1"]["data"].create_dataset(
                "gap", data=27.76 + 0.51 * np.arange(100) / 100)
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(2)]
    res = nxssample.synthesize(members)
    assert all(m["status"] == "ok" for m in res["meta"]["members"])
    assert all(m["n_points"] >= 90 for m in res["meta"]["members"])


def test_synthesize_smooth_gap_on_a_cmesh_command_is_refused(tmp_path):
    raw = tmp_path / "raw"
    os.makedirs(raw)
    make_nxs(str(raw / _fname(0)), gen=2, n=100, nch=16,
             pos=(0.0, 0.0), sample_name="T")
    with h5py.File(str(raw / _fname(0)), "r+") as f:
        f["entry1"]["data"].create_dataset(
            "gap", data=27.76 + 0.51 * np.arange(100) / 100)
        del f["entry1"]["command"]
        f["entry1"].create_dataset("command",
                                   data="cmesh en 520 570 60 und 27 28 10")
    res = nxssample.synthesize([{"id": 0, "name": _fname(0),
                                 "path": str(raw / _fname(0))}])
    m0 = res["meta_only"]["members"][0]
    assert m0["status"] == "excluded"
    assert "2D energy x undulator-gap" in m0["reason"]


# --------------------------------------------------------------------------- #
# G6b: 2D en x gap mesh synthesis + serving
# --------------------------------------------------------------------------- #

def _mesh_gap(n, n_seg=4, gap0=15.5, gap_step=1.0):
    """A mesh's gap axis: ``n_seg`` contiguous index blocks (exact values
    gap0 + s*gap_step) - the structure the prod cmesh files carry (blocks
    of ~16k samples, steps >= 0.1 mm). Returns (gap, bounds)."""
    bounds = np.linspace(0, n, n_seg + 1).astype(int)
    gap = np.empty(n)
    for s in range(n_seg):
        gap[bounds[s]:bounds[s + 1]] = gap0 + s * gap_step
    return gap, bounds


def test_gap_segments_blocks():
    # contiguous blocks separated by > GAP_STEP_EPS: labels per sample,
    # per-segment centre = the block median (robust to encoder jitter)
    rng = np.random.default_rng(7)
    base = np.repeat([15.5, 16.5, 17.5], 10)
    gap = base + rng.uniform(-0.005, 0.005, base.size)   # within-segment
    labels, centres, n_seg = nxssample.gap_segments(gap)
    assert n_seg == 3
    assert labels.tolist() == [0] * 10 + [1] * 10 + [2] * 10
    assert np.allclose(centres, [15.5, 16.5, 17.5], atol=0.006)
    # degenerate axes
    l0, c0, s0 = nxssample.gap_segments(np.zeros(0))
    assert (s0, c0.size, l0.size) == (0, 0, 0)
    l1, c1, s1 = nxssample.gap_segments([5.0])
    assert s1 == 1 and c1[0] == 5.0 and l1.tolist() == [0]
    # per-sample alternation: every sample its own segment - the chatter
    # MESH_MAX_SEG exists to refuse
    alt = np.tile([15.5, 16.5], 20)
    _, _, s2 = nxssample.gap_segments(alt)
    assert s2 == alt.size


def test_choose_mesh_bin_width_cap():
    # the auto width keeps (segments x bins) under MESH_CELL_CAP: the
    # prod 4102 geometry (183.6 eV span, 61 gap steps) lands on 0.1 eV
    # (61 x 1836 = 112k cells); a small mesh takes the finest width;
    # an overflowing span still gets the widest nice width (reported,
    # never hidden)
    assert nxssample.choose_mesh_bin_width(183.6, 61) == 0.1
    assert 61 * int(np.ceil(183.6 / 0.05)) > nxssample.MESH_CELL_CAP
    assert nxssample.choose_mesh_bin_width(50.0, 4) == 0.005
    assert nxssample.choose_mesh_bin_width(1e6, 512) == nxssample.NICE_WIDTHS[-1]


def test_synthesize_mesh_unit(tmp_path):
    # two mesh members over disjoint en ranges: the union grid covers
    # both, the middle bins belong to no member -> counts 0 (served as
    # NaN holes, never interpolated). Sums/counts checked against an
    # independent loop model; the cache round-trips as kind="mesh" and
    # the stack adapter refuses the layout.
    raw = tmp_path / "raw"
    os.makedirs(raw)
    make_nxs(str(raw / _fname(0)), gen=2, n=80, nch=16,
             en_lo=520.0, en_hi=540.0, pos=(0.0, 0.0), sample_name="T")
    make_nxs(str(raw / _fname(1)), gen=2, n=80, nch=16,
             en_lo=550.0, en_hi=570.0, pos=(0.1, 0.0), sample_name="T")
    paths = [str(raw / _fname(i)) for i in range(2)]
    for p in paths:
        with h5py.File(p, "r+") as f:
            d = f["entry1"]["data"]
            n = d["en"].size
            gap, _ = _mesh_gap(n)
            d.create_dataset("gap", data=gap)
            k = np.arange(n)
            d["sdd1"][...] = (k[:, None] + np.arange(16)[None, :]) \
                .astype(np.float32)
    members = [{"id": i, "name": _fname(i), "path": paths[i]}
               for i in range(2)]
    res = nxssample.synthesize_mesh(members, bin_w=1.0)
    assert res.get("cancelled") is False and "meta" in res
    assert res["kind"] == "mesh"
    meta = res["meta"]
    assert meta["kind"] == "mesh"
    # the union window 520-570 eV at 1 eV bins: the same ceil(+1e-9)
    # convention as the stack path -> 51 bins (the right-edge sample gets
    # its own bin)
    assert meta["n_seg"] == 4 and meta["n_bins"] == 51
    assert meta["lo"] == pytest.approx(520.0)
    assert meta["hi"] == pytest.approx(570.0)
    assert meta["det_names"] == ["sdd1", "sdd2", "sdd3", "sdd4"]
    assert meta["em_mismatch"] is False
    assert all(m["status"] == "ok" for m in meta["members"])
    # independent model: every sample lands in exactly one (segment, bin)
    G, B, D, C = 4, 51, 4, 16
    sums = np.zeros((G, B, D, C))
    cnts = np.zeros((G, B, D))
    gap0, step = 15.5, 1.0
    for mi, p in enumerate(paths):
        with h5py.File(p, "r") as f:
            d = f["entry1"]["data"]
            en = d["en"][:].astype("f8")
            gap = d["gap"][:].astype("f8")
            sdd1 = d["sdd1"][:].astype("f8")
        bounds = np.linspace(0, en.size, 5).astype(int)
        for s in range(4):
            seg = np.arange(bounds[s], bounds[s + 1])
            g = int(round((gap[bounds[s]] - gap0) / step))
            assert g == s                      # blocks are the rows
            b = np.clip(np.floor(en[seg] - 520.0).astype(int), 0, B - 1)
            for bi in np.unique(b):
                m = b == bi
                sums[g, bi, 0, :] += sdd1[seg[m]].sum(axis=0)
                cnts[g, bi, 0] += int(m.sum())
    assert res["sums"].shape == (G, B, D, C)
    assert np.allclose(res["sums"][:, :, 0, :], sums[:, :, 0, :],
                       rtol=1e-5)
    assert np.array_equal(res["cnts"][:, :, 0], cnts[:, :, 0].astype("i4"))
    # the middle bins (540-550 eV) belong to no member: counts 0. Each
    # segment covers an index block - with the monotone fixture en that
    # is an en subrange, so the members' edge bins are covered by the one
    # row whose block ends/starts there (m0's 540 eV in row 3, m1's
    # 550 eV in row 0) - present, never fabricated elsewhere
    assert (res["cnts"][:, 21:30, :] == 0).all()
    assert (res["cnts"][:, 20, 0] > 0).any() and (res["cnts"][:, 30, 0] > 0).any()
    assert res["cnts"][3, 20, 0] > 0 and res["cnts"][0, 30, 0] > 0
    # the zero-signal detectors pool as zeros with counts (served 0, not
    # NaN), and every member carries all four detectors
    assert (res["cnts"][:, :, 1:] > 0).any()
    assert res["det_ok"].all()
    # cache round-trip: kind="mesh", arrays and meta survive
    cdir = str(tmp_path / "cache")
    path = nxssample.build(cdir, "meshkey", res)
    stored = nxssample.load(path)
    assert stored is not None and stored["kind"] == "mesh"
    assert np.array_equal(stored["sums"], res["sums"])
    assert np.array_equal(stored["cnts"], res["cnts"])
    assert stored["meta"]["kind"] == "mesh"
    assert np.array_equal(stored["gap"], res["gap"])
    assert np.allclose(stored["em"], np.arange(16) * 10.0)
    # the stack adapter refuses a mesh store (the mesh endpoints read
    # the cache directly)
    with pytest.raises(samplestack.SampleStackError):
        samplestack.SampleStack(stored, path)


def test_synthesize_mesh_exclusions(tmp_path):
    # a member whose channel count differs from the group's is excluded
    # with a reason (its samples would dilute the per-cell means); a
    # constant-gap file is not a mesh at all
    raw = tmp_path / "raw"
    os.makedirs(raw)
    make_nxs(str(raw / _fname(0)), gen=2, n=80, nch=16,
             en_lo=520.0, en_hi=540.0, pos=(0.0, 0.0), sample_name="T")
    make_nxs(str(raw / _fname(1)), gen=2, n=80, nch=8,
             en_lo=520.0, en_hi=540.0, pos=(0.1, 0.0), sample_name="T")
    make_nxs(str(raw / _fname(2)), gen=2, n=80, nch=16,
             en_lo=520.0, en_hi=540.0, pos=(0.2, 0.0), sample_name="T")
    for i in (0, 1, 2):
        with h5py.File(str(raw / _fname(i)), "r+") as f:
            d = f["entry1"]["data"]
            gap, _ = _mesh_gap(d["en"].size)
            if i == 2:
                gap = np.full(d["en"].size, 15.5)   # parked: not a mesh
            d.create_dataset("gap", data=gap)
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(3)]
    res = nxssample.synthesize_mesh(members, bin_w=1.0)
    st = {m["name"]: m for m in res["meta"]["members"]}
    assert st[_fname(0)]["status"] == "ok"
    assert st[_fname(1)]["status"] == "excluded"
    assert "channel count 8 differs" in st[_fname(1)]["reason"]
    assert st[_fname(2)]["status"] == "excluded"
    assert "does not vary" in st[_fname(2)]["reason"]
    # the pooled grid carries only the good member
    assert res["meta"]["nch"] == 16
    # the 8-channel member alone is a consistent mesh (its own nch is the
    # group's) - it builds on its own
    res1 = nxssample.synthesize_mesh(members[1:2], bin_w=1.0)
    assert "meta" in res1 and res1["meta"]["nch"] == 8
    # a group of nothing but non-mesh members -> meta_only, reasons kept
    res2 = nxssample.synthesize_mesh(members[2:], bin_w=1.0)
    assert "meta" not in res2 and res2["meta_only"]
    assert "does not vary" in res2["meta_only"]["members"][0]["reason"]


def _mesh_store(sums, cnts, gap, edges, em, det_names=("sdd1",)):
    """An in-memory mesh cache dict (the shape nxssample.load returns)."""
    G, B, D, C = sums.shape
    return {"kind": "mesh",
            "meta": {"kind": "mesh", "n_seg": G, "n_bins": B, "nch": C,
                     "det_names": list(det_names), "bin_w": 1.0,
                     "lo": float(edges[0]), "hi": float(edges[-1])},
            "sums": sums, "cnts": cnts,
            "det_ok": np.ones((1, len(det_names)), bool),
            "det_names": list(det_names), "gap": gap, "edges": edges,
            "em": em}


def test_mesh_map_value_modes():
    # viewer.get_mesh_map: the cell value is the per-point mean in the
    # colour window; the window maps onto channels only on a real
    # (monotone, increasing) emission axis - the cmesh files' all-zero
    # emission serves total counts per point, flagged, never a fabricated
    # channel mapping. Cells no sample falls into are NaN holes; row 0 is
    # the largest gap; the extent comes from the bin edges + gap centres.
    sums = np.zeros((2, 3, 1, 4), dtype="f4")
    sums[0, :, 0, :] = [[1, 1, 1, 1], [2, 2, 2, 2], [4, 4, 4, 4]]
    sums[1, :, 0, :] = [[8, 8, 8, 8], [0, 0, 0, 0], [3, 3, 3, 3]]
    cnts = np.ones((2, 3, 1), dtype="i4")
    cnts[1, 1, 0] = 0                       # a hole: no sample landed
    gap = np.array([15.5, 18.5])
    edges = np.array([520.0, 521.0, 522.0, 523.0])
    stamp = (123, 456.0)
    # degenerate (all-zero) emission axis: an ROI window cannot map onto
    # channels -> total counts per point, flagged in the payload
    out = viewer.get_mesh_map(None, _mesh_store(
        sums, cnts, gap, edges, np.zeros(4)),
        "sdd1", xrf_roi=(1.0, 2.0), stamp=stamp)
    assert out["value"] == "total" and "degenerate" in out["note"]
    assert out["xrf_roi"] is None and out["channels"] is None
    assert out["n_points"] == 5              # the one zero-count cell
    g = out["grid"]
    assert g.shape == (2, 3)
    # row 0 = ymax = the largest gap (18.5 = segment 1): the total counts
    # per point = the whole-channel sum / the cell's sample count
    assert np.allclose(g[0], [32.0, np.nan, 12.0], rtol=1e-6,
                       equal_nan=True)
    assert np.allclose(g[1], [4.0, 8.0, 16.0])
    # a real (monotone) emission axis engages the window: channels 1-2 of
    # (0, 1, 2, 3) eV for a (0.5, 2.5) eV ROI
    out2 = viewer.get_mesh_map(None, _mesh_store(
        sums, cnts, gap, edges, np.array([0.0, 1.0, 2.0, 3.0])),
        "sdd1", xrf_roi=(0.5, 2.5), stamp=stamp)
    assert out2["value"] == "roi"
    assert out2["channels"] == (1, 3)
    assert out2["xrf_roi"] == (0.5, 2.5)
    # per-point ROI mean: (2 + 2) / 1 for the (0, 0) cell's row... cell
    # (seg 0, bin 0): channels 1-2 of [1,1,1,1] -> 2.0 per point
    assert out2["grid"][1, 0] == pytest.approx(2.0)
    # a window outside the emission axis is an honest error
    with pytest.raises(viewer.UnsupportedScan):
        viewer.get_mesh_map(None, _mesh_store(
            sums, cnts, gap, edges, np.array([0.0, 1.0, 2.0, 3.0])),
            "sdd1", xrf_roi=(10.0, 20.0), stamp=stamp)
    # extent: x = the bin edges, y = gap centres +/- half the row step
    assert out["extent"] == [520.0, 523.0, 14.0, 20.0]
    # an unknown detector is an honest error
    with pytest.raises(viewer.UnsupportedScan):
        viewer.get_mesh_map(None, _mesh_store(
            sums, cnts, gap, edges, np.zeros(4)), "sdd9", stamp=stamp)


def test_mesh_rgb_map_calibrated_and_degenerate():
    # viewer.get_mesh_rgb_map: three eV windows on the group's emission
    # axis, each plane the per-point mean of that window scattered into the
    # energy x gap cells (row 0 = the largest gap, holes stay NaN). A
    # degenerate (all-zero) axis refuses: the three planes would collapse
    # onto the same total-counts picture - three copies of one grey picture,
    # a lie the endpoint never serves.
    sums = np.zeros((2, 3, 1, 4), dtype="f4")
    sums[:, :, 0, :] = np.arange(1, 5, dtype="f4")   # channel c -> c + 1
    cnts = np.ones((2, 3, 1), dtype="i4")
    cnts[1, 1, 0] = 0                                # a hole: no sample
    gap = np.array([15.5, 18.5])
    edges = np.array([520.0, 521.0, 522.0, 523.0])
    stamp = (123, 456.0)
    channels = [{"line": "R", "roi": (0.5, 1.5)},    # -> channel 1
                {"line": "G", "roi": (1.5, 2.5)},    # -> channel 2
                {"line": "B", "roi": (2.5, 3.5)}]    # -> channel 3
    # a real (monotone, increasing) emission axis engages the windows
    out = viewer.get_mesh_rgb_map(
        None, _mesh_store(sums, cnts, gap, edges,
                          np.array([0.0, 1.0, 2.0, 3.0])),
        "sdd1", channels, stamp=stamp)
    assert out["grid"].shape == (3, 2, 3)
    assert out["channels"] == ["R", "G", "B"]
    assert out["channel_rois"] == [[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]]
    # each plane is the channel's per-point mean; row 0 = the largest gap
    # (segment 1), and the hole (segment 1, bin 1) stays NaN
    exp = np.stack([
        [[2.0, np.nan, 2.0], [2.0, 2.0, 2.0]],
        [[3.0, np.nan, 3.0], [3.0, 3.0, 3.0]],
        [[4.0, np.nan, 4.0], [4.0, 4.0, 4.0]],
    ])
    assert np.all(np.isclose(out["grid"], exp, rtol=1e-6, equal_nan=True))
    # a degenerate (all-zero) axis refuses honestly - never a fabricated
    # channel mapping onto three identical total-counts planes
    with pytest.raises(viewer.UnsupportedScan, match="degenerate"):
        viewer.get_mesh_rgb_map(
            None, _mesh_store(sums, cnts, gap, edges, np.zeros(4)),
            "sdd1", channels, stamp=stamp)
    # a window outside the emission axis is an honest error too
    with pytest.raises(viewer.UnsupportedScan):
        viewer.get_mesh_rgb_map(
            None, _mesh_store(sums, cnts, gap, edges,
                              np.array([0.0, 1.0, 2.0, 3.0])),
            "sdd1", [{"line": "R", "roi": (10.0, 20.0)},
                     {"line": "G", "roi": (0.5, 1.5)},
                     {"line": "B", "roi": (1.5, 2.5)}], stamp=stamp)


def test_2d_gap_group_builds_mesh_end_to_end(sample_web, tmp_path):
    # G6b end-to-end: a group whose members are all 2D en x gap meshes
    # builds as a mesh (the stack synthesis's G6a refusals route here):
    # the virtual scan is a kind="map" dataset with the mesh geometry in
    # its info, the map endpoint serves the energy x gap grid with free
    # aspect + per-axis units, and the stack-only panels (XAS, spectrum,
    # summary, point, cluster) refuse honestly.
    client, db, gid = sample_web
    raw = tmp_path / "data" / "prjS00001" / "raw"
    n_seg = 4
    for i in range(4):
        p = raw / _fname(i)
        n = 100 + i
        with h5py.File(str(p), "r+") as f:
            d = f["entry1"]["data"]
            gap, _ = _mesh_gap(n, n_seg=n_seg)
            d.create_dataset("gap", data=gap)
            k = np.arange(n)
            d["sdd1"][...] = (k[:, None]
                              + np.arange(16)[None, :]).astype(np.float32)
    client.post(f"/api/sample/prjS00001/{gid}/run?bin_w=1.0")
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is True and d["job"]["error"] is None
    meta = d["meta"]
    assert meta["kind"] == "mesh"
    # 520-570 eV at 1 eV bins: the stack path's ceil(+1e-9) convention
    # gives 51 bins (the right-edge sample gets its own bin)
    assert meta["n_seg"] == n_seg and meta["n_bins"] == 51
    assert meta["bin_w"] == pytest.approx(1.0)

    # the virtual scan's info: a map whose grid is energy x gap - no
    # member lattice, no energy slider to pin
    r = client.get(f"/api/dataset/{-gid}/info")
    assert r.status_code == 200
    info = r.json()
    assert info["kind"] == "map" and info["source"] == "sample"
    assert info["completed_energies"] == []
    assert info["mesh"]["n_seg"] == n_seg and info["mesh"]["n_bins"] == 51
    assert info["detectors"] == ["sdd1", "sdd2", "sdd3", "sdd4"]

    # the map: energy x gap, free aspect, per-axis units. ROI (50, 70) eV
    # on the fixture's emission axis (0-150 eV, 10 eV steps) = channels
    # 5-7; the cell value is the per-point mean of those channels.
    r = client.get(f"/api/dataset/{-gid}/map?det=sdd1&xlo=50&xhi=70")
    assert r.status_code == 200
    assert r.headers["X-Grid-Height"] == str(n_seg)
    assert r.headers["X-Grid-Width"] == "51"
    assert r.headers["X-Grid-Aspect"] == "free"
    assert r.headers["X-Grid-X-Label"] == "energy"
    assert r.headers["X-Grid-X-Unit"] == "eV"
    assert r.headers["X-Grid-Y-Label"] == "gap"
    assert r.headers["X-Grid-Y-Unit"] == "mm"
    assert r.headers["X-Mesh-Value"] == "roi"
    grid = np.frombuffer(r.content, dtype=np.float32).reshape(n_seg, 51)
    # independent model: pool every member's samples into (segment, bin)
    # cells; channels 5-7 of sdd1[k] = k + ch -> (k + 5) + (k + 6) + (k + 7)
    acc = np.zeros((n_seg, 51))
    cnt = np.zeros((n_seg, 51))
    for i in range(4):
        with h5py.File(str(raw / _fname(i)), "r") as f:
            dd = f["entry1"]["data"]
            en = dd["en"][:].astype("f8")
            gap = dd["gap"][:].astype("f8")
        bounds = np.linspace(0, en.size, n_seg + 1).astype(int)
        for s in range(n_seg):
            seg = np.arange(bounds[s], bounds[s + 1])
            b = np.clip(np.floor(en[seg] - 520.0).astype(int), 0, 50)
            for bi in np.unique(b):
                m = b == bi
                # channels 5-7 of sdd1[k] = k + ch: (k+5) + (k+6) + (k+7)
                acc[s, bi] += float((3 * seg[m] + 5 + 6 + 7).sum())
                cnt[s, bi] += int(m.sum())
    with np.errstate(invalid="ignore"):
        want = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    # row 0 = ymax = the largest gap segment (3)
    want = want[::-1]
    assert np.allclose(np.nan_to_num(grid, nan=-1e9),
                       np.nan_to_num(want, nan=-1e9), rtol=1e-4)
    # the fixture leaves holes (each gap segment spans ~13 of the 51
    # bins): they serve as NaN, never as zeros
    assert (cnt == 0).any()
    assert np.isnan(grid).any()

    # the stack-only panels refuse honestly (a mesh has no excitation
    # axis to sum, no per-cell spectra to fetch yet) - the heatmap and
    # the spectrum refuse it with or without spatial params (a mesh is
    # a map, not an excitation stack; mpoly=hex is no-op material for
    # stacks, but the mesh refusal comes first)
    assert client.get(
        f"/api/dataset/{-gid}/xas").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/xrftot?det=sdd1").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/xrftot?det=sdd1&mroi=0,0,1,1").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/xrfheat?det=sdd1").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/xrfheat?det=sdd1&mpoly=hex").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/summary?det=sdd1").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/point?x=530&y=16&det=sdd1").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/cluster?det=sdd1").status_code == 422
    # normalization: a mesh has no monitor counters (its x axis is energy,
    # not a stack) - /info offers none for the In-line dropdown, and the
    # flux/xasnorm endpoints refuse what they cannot serve
    assert info["monitors"] == []
    assert client.get(
        f"/api/dataset/{-gid}/flux?source=mon:i0").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/xasnorm?source=mon:i0").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/xasnorm").status_code == 422
    # the mesh map's own v1 limits: no single-energy slice, no Σ window
    assert client.get(
        f"/api/dataset/{-gid}/map?det=sdd1&ev=530").status_code == 422
    assert client.get(
        f"/api/dataset/{-gid}/map?det=sdd1&eroi=530,540"
    ).status_code == 422
    # a window outside the fixture's emission axis is an honest error
    assert client.get(
        f"/api/dataset/{-gid}/map?det=sdd1&xlo=474.9&xhi=574.9"
    ).status_code == 422
    # an unknown detector is a 404
    assert client.get(
        f"/api/dataset/{-gid}/map?det=sdd9").status_code == 404


def test_sample_cancel_stores_nothing(sample_web):
    client, db, gid = sample_web
    import threading
    cancel = threading.Event()
    cancel.set()
    members = [{"id": 0, "name": "x", "path": "x"}]
    res = nxssample.synthesize(members, cancel=cancel)
    assert res.get("cancelled") is True


def test_sample_serving_endpoints_removed(sample_web):
    # G5d: the legacy G4c serving endpoints are gone - a synthesized
    # group is served as a virtual scan (-gid) through the gen3 dataset
    # routes (G5c), never through /api/sample's own raster/spectrum.
    # The state, run and image endpoints stay.
    client, db, gid = sample_web
    base = f"/api/sample/prjS00001/{gid}"
    assert client.get(base + "/map?signal=tey").status_code == 404
    assert client.get(base + "/xas?signal=tey").status_code == 404


def test_sample_page_route_removed(sample_web):
    # the group view ships inside the dataset viewer (the virtual scan
    # /dataset/{-gid}), not as a standalone page: /sample/... 404s
    client, db, gid = sample_web
    assert client.get(f"/sample/prjS00001/{gid}").status_code == 404
    assert client.get("/sample/prjNOPE/%d" % gid).status_code == 404


def test_sample_image_endpoint(sample_web):
    client, db, gid = sample_web
    base = f"/api/sample/prjS00001/{gid}"
    # give one member a photo (the fixture writes none by default)
    import sqlite3
    con = sqlite3.connect(db)
    try:
        prow = con.execute("SELECT path FROM projects "
                           "WHERE name='prjS00001'").fetchone()[0]
    finally:
        con.close()
    p = os.path.join(prow, "raw", _fname(0))
    with h5py.File(p, "r+") as f:
        smp = f["entry1"]["sample"]
        img = np.zeros((8, 8, 3), np.uint8)
        img[..., 1] = 200
        smp.create_dataset("image", data=img)

    r = client.get(base + f"/image?name={_fname(0)}")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8"          # JPEG magic

    # not a member: 404, never an arbitrary path
    assert client.get(base + "/image?name=../../etc/passwd").status_code \
        == 404
    # a member without a photo: honest 404
    assert client.get(base + f"/image?name={_fname(1)}").status_code == 404


# --------------------------------------------------------------------------- #
# G5b: virtual scans - synthesized groups served as -gid through the
# gen3 dataset routes
# --------------------------------------------------------------------------- #

def test_virtual_scan_info(sample_web):
    client, db, gid = sample_web
    vid = -gid
    # not synthesized yet: an honest 422 pointing at the job
    r = client.get("/api/dataset/%d/info" % vid)
    assert r.status_code == 422
    assert "not synthesized" in r.json()["detail"]
    # synthesize, then the info endpoint is the cache's meta
    client.post("/api/sample/prjS00001/%d/run" % gid)
    _wait_sample(client, "prjS00001", gid)
    r = client.get("/api/dataset/%d/info" % vid)
    assert r.status_code == 200
    d = r.json()
    assert d["source"] == "sample" and d["kind"] == "stack"
    assert d["scan_name"] == "TriTest"
    assert d["h5_file"] is None and d["is_complete"] is True
    assert d["n_points"] == 4
    assert d["detectors"] == ["sdd1", "sdd2", "sdd3", "sdd4"]
    assert d["has_mcc"] is True
    # the binned grid is the scan's energy list
    assert d["n_completed"] == d["n_intended"] == len(d["completed_energies"])
    assert d["completed_energies"] == sorted(d["completed_energies"])
    assert d["completed_energies"]
    # positions ride along for the map geometry
    assert d["x_range"] == pytest.approx([0.0, 0.1])
    assert d["y_range"] == pytest.approx([0.0, 0.05])
    assert d["step_mm"] == pytest.approx(0.1)
    assert d["notes"] and "synthesized" in d["notes"][0]
    # unknown virtual ids are honest 404s (the page route included)
    assert client.get("/api/dataset/-999999/info").status_code == 404
    assert client.get("/dataset/-999999").status_code == 404


def test_virtual_scan_gate(sample_web):
    # the gate: unserved features refuse honestly, served ones pass.
    # flux/xasnorm left this list when the group's own synthesized
    # monitors became its In-line sources (they are served now; their
    # honest refusals - not synthesized yet, MCC/legacy/off-line are
    # gen3 machinery - are covered by the mon: tests below)
    client, db, gid = sample_web
    vid = -gid
    for feat in ("calibration", "calibration/auto", "fit", "fitstatus",
                 "cluster", "sddgeom", "linexas",
                 "fitconfig", "map/rgb", "normstatus",
                 "element_guess", "peaks", "health"):
        r = client.get("/api/dataset/%d/%s" % (vid, feat))
        assert r.status_code == 422, feat
        assert "synthesized" in r.json()["detail"]
    # an unsynthesized group's flux is the honest "nothing chosen" -
    # the gate lets it through, the handler says there is no source
    r = client.get("/api/dataset/%d/flux" % vid)
    assert r.status_code == 200 and r.json()["source"] == "none"
    # POSTs are gated too
    assert client.post("/api/dataset/%d/fit" % vid).status_code == 422
    # the viewer page itself loads (the frontend navigates here)
    assert client.get("/dataset/%d" % vid).status_code == 200
    # progress is served (never active for a virtual scan)
    r = client.get("/api/dataset/%d/progress" % vid)
    assert r.status_code == 200 and r.json()["active"] is False


def test_virtual_scan_scope(sample_web):
    # user mode: a group whose project is outside the data root is a 404,
    # exactly like an out-of-scope catalogue scan
    client, db, gid = sample_web
    vid = -gid
    saved = web.STATE["scope"]
    web.STATE["scope"] = access.Scope("user", "/nonexistent-root")
    try:
        assert client.get("/api/dataset/%d/info" % vid).status_code == 404
        assert client.get("/dataset/%d" % vid).status_code == 404
    finally:
        web.STATE["scope"] = saved
    # back in scope: the info endpoint answers again (422 - not
    # synthesized in this fixture, but no longer a scope refusal)
    assert client.get("/api/dataset/%d/info" % vid).status_code == 422


# --------------------------------------------------------------------------- #
# G5c: the synthesis cache served through the gen3 contracts - the
# SampleStack adapter, the sample serving functions and the dataset
# route branches behind the virtual scans
# --------------------------------------------------------------------------- #

def _ramp_sdds(path, i):
    """Give member *i* a per-detector, per-point SDD ramp (the fixture's
    default SDDs are zero): binning and ROI selection then have visible,
    independently checkable effects."""
    with h5py.File(path, "r+") as f:
        d = f["entry1"]["data"]
        n = d["en"].size
        for j, s in enumerate(nxssample._SDDS):
            d[s][...] = (np.arange(n)[:, None] * (j + 1)
                         + 100.0 * (i + 1)).astype("f4")


def _sample_info(stored, path=""):
    """A ScanInfo for a synthesized cache, as ``web._virtual_info``
    builds it (the serving functions read detectors/acquired only)."""
    meta = stored["meta"]
    ok = [m for m in meta["members"] if m.get("status") == "ok"]
    return viewer.ScanInfo(
        path=path, kind="stack", h5_file=None, project="prjS00001",
        scan_name="TriTest", acquired=date(2024, 5, 14),
        n_points=len(ok), detectors=list(meta.get("det_names") or []),
        has_mcc=bool(meta.get("mon_names")), source="sample",
        is_complete=True)


def _served(tmp_path, n_files=4, key="k"):
    """A synthesized + cached grid project with SDD ramps, as the serving
    layer sees it: (ScanInfo, SampleStack)."""
    root, db, base, raw, pos = _grid_project(tmp_path, n_files=n_files)
    members = [{"id": i, "name": _fname(i),
                "path": str(raw / _fname(i))} for i in range(n_files)]
    for i, m in enumerate(members):
        _ramp_sdds(m["path"], i)
    res = nxssample.synthesize(members)
    path = nxssample.build(str(tmp_path / "cache"), key, res)
    stored = nxssample.load(path)
    return _sample_info(stored, path), samplestack.SampleStack(stored, path)


@pytest.fixture
def fresh_xas_cache():
    # path-less stacks share get_sample_map's cache key (path="", no
    # file stamp), so path-less tests must not see each other's rasters
    viewer._xas_cache.clear()
    yield
    viewer._xas_cache.clear()


# -- the adapter ------------------------------------------------------------- #

def test_samplestack_slices_axis_lattice(tmp_path):
    info, stack = _served(tmp_path)
    meta = stack.meta
    assert stack.det_names == ["sdd1", "sdd2", "sdd3", "sdd4"]
    assert stack.mon_names == ["i0", "tey", "pd"]
    assert stack.n_points == 4
    # bin centres: lo + w*(b + 0.5), uniform
    b = stack.centers
    assert b[0] == pytest.approx(meta["lo"] + meta["bin_w"] / 2)
    assert np.allclose(np.diff(b), meta["bin_w"])
    # lattice steps and the group's emission axis (fixture: arange*10)
    assert stack.x_step == pytest.approx(0.1)
    assert stack.y_step == pytest.approx(0.05)
    em = stack.emission
    assert em["lo"] == pytest.approx(0.0)
    assert em["step"] == pytest.approx(10.0)
    # detector slice: per-point means pooled over the members - the
    # member-summed spectra divided by the member-summed point counts
    d = stack.read_det("sdd1")
    assert d.shape == (stack.n_bins, 16)
    cnt = stack.cnts.sum(axis=0)
    assert np.allclose(d, stack.cube[:, :, 0, :].sum(axis=0)
                       / cnt[:, None])
    # a bin range slices the same way
    d2 = stack.read_det("sdd1", 3, 7)
    assert d2.shape == (4, 16)
    assert np.allclose(d2, d[3:7])
    # monitor slice: the fixture's tey is a constant 0.5 per point, so its
    # per-point mean is 0.5 in *every* bin however many samples the bin
    # holds (a sum would print the occupancy into the curve)
    t = stack.read_mon("tey")
    assert t.shape == (stack.n_bins,)
    assert np.allclose(t, 0.5)
    assert np.allclose(stack.read_mon("i0"), 1e5)
    # nearest-centre snapping and the inclusive window mask
    assert stack.bin_of(b[5]) == 5
    assert stack.bin_of(b[5] + meta["bin_w"] * 0.4) == 5
    sel = stack.window_rows(b[2], b[6])
    assert int(sel.sum()) == 5          # centres 2..6, inclusive
    assert not sel[0] and not sel[7]
    # unknown names and empty ranges are errors, never empty answers
    with pytest.raises(samplestack.SampleStackError):
        stack.read_det("sdd9")
    with pytest.raises(samplestack.SampleStackError):
        stack.read_mon("nope")
    with pytest.raises(samplestack.SampleStackError):
        stack.read_det("sdd1", 5, 3)


def test_samplestack_nan_monitor_member_drops_out(tmp_path):
    # a member missing the i0 counter keeps NaNs in the monitor stack:
    # the member-summed slice drops that member (nansum), never fabricates
    raw = tmp_path / "raw"
    os.makedirs(raw)
    for i in range(2):
        make_nxs(str(raw / _fname(i)), gen=2, n=100, nch=16,
                 pos=(0.1 * i, 0.0), sample_name="T")
    with h5py.File(str(raw / _fname(1)), "r+") as f:
        del f["entry1/data"]["i0"]
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(2)]
    res = nxssample.synthesize(members)
    assert res["meta"]["mon_names"] == ["i0", "tey", "pd"]
    # the missing member's i0 column stays NaN in the cache
    assert np.isnan(res["mons"][1, :, 0]).all()
    stack = samplestack.SampleStack(res)
    i0 = stack.read_mon("i0")
    assert np.all(np.isfinite(i0))
    # the mean is member 0's alone: member 1 carries no weight (a zero
    # there would halve it), so the per-point value is the fixture's 1e5
    assert np.allclose(i0, 1e5)


def test_samplestack_nan_detector_bins(tmp_path):
    # NaN in a member's SDD data stays NaN in that member's cube bin; the
    # member-summed slice drops the NaN member, an all-NaN bin stays NaN
    # (never fabricated, never interpolated)
    raw = tmp_path / "raw"
    os.makedirs(raw)
    for i in range(2):
        make_nxs(str(raw / _fname(i)), gen=2, n=100, nch=16,
                 pos=(0.1 * i, 0.0), sample_name="T")
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(2)]
    en = np.linspace(520.0, 570.0, 100)
    with h5py.File(members[0]["path"], "r+") as f:
        f["entry1/data"]["sdd1"][50] = np.nan      # poison one point
    res = nxssample.synthesize(members)
    meta = res["meta"]
    bad = int(np.floor((en[50] - meta["lo"]) / meta["bin_w"]))
    cube = res["cube"]
    assert np.isnan(cube[0, bad, 0, :]).all()        # poisoned bin
    assert np.isfinite(cube[1, bad, 0, :]).all()     # member 1: clean
    stack = samplestack.SampleStack(res)
    d = stack.read_det("sdd1")
    # the NaN member drops out of the mean: the bin is member 1's value
    # per point (member 1 alone, its own point count)
    assert np.isfinite(d[bad]).all()
    assert d[bad] == pytest.approx(
        cube[1, bad, 0, :] / res["cnts"][1, bad])
    # poison the second member too: the all-NaN bin stays NaN
    with h5py.File(members[1]["path"], "r+") as f:
        f["entry1/data"]["sdd1"][50] = np.nan
    res2 = nxssample.synthesize(members)
    meta2 = res2["meta"]
    bad2 = int(np.floor((en[50] - meta2["lo"]) / meta2["bin_w"]))
    d2 = samplestack.SampleStack(res2).read_det("sdd1")
    assert np.isnan(d2[bad2]).all()


def test_samplestack_rejects_inconsistent_cache(tmp_path):
    # no synthesised members / a cube that no longer matches the member
    # list: the caller turns these into honest 422s, never a guess
    with pytest.raises(samplestack.SampleStackError):
        samplestack.SampleStack({"meta": {"members": [], "n_bins": 1}})
    stored = _built_grid(tmp_path)
    bad = dict(stored)
    bad["cube"] = stored["cube"][:1]        # fewer rows than members
    with pytest.raises(samplestack.SampleStackError, match="member list"):
        samplestack.SampleStack(bad)


# -- the serving functions ---------------------------------------------------- #

def test_get_sample_xas_values(tmp_path):
    info, stack = _served(tmp_path)
    out = viewer.get_sample_xas(info, stack, xrf_roi=(50.0, 70.0))
    # energies are the bin centres, in order
    assert out["energies"] == pytest.approx(stack.centers.tolist())
    assert out["source"] == "sample" and out["n_points"] == 4
    assert out["truncated"] is False
    # the emission axis (0-150 eV, 10 eV/ch) maps 50-70 eV to channels
    # [5, 8); every detector shares the group's scale
    for d in stack.det_names:
        assert out["calibration"][d]["channels"] == (5, 8)
        assert out["calibration"][d]["gain"] == pytest.approx(10.0)
        assert out["calibration"][d]["offset"] == pytest.approx(0.0)
    # intensity: the ROI sum of the pooled per-point mean spectrum of each
    # bin (independent model straight off the cube and the point counts)
    cnt = stack.cnts.sum(axis=0)
    for j, d in enumerate(stack.det_names):
        exp = stack.cube[:, :, j, 5:8].sum(axis=(0, 2)) / cnt
        assert out["intensities"][d] == pytest.approx(exp.tolist())
        assert np.all(np.isfinite(out["intensities"][d]))
    # the ramps make the detectors distinguishable (no cross-talk)
    i1 = np.asarray(out["intensities"]["sdd1"])
    i2 = np.asarray(out["intensities"]["sdd2"])
    assert not np.allclose(i1, i2)
    # monitors ride along as written (member-summed, finite)
    assert sorted(out["monitors"]) == ["i0", "pd", "tey"]
    for m, s in out["monitors"].items():
        assert len(s) == stack.n_bins
        assert np.all(np.isfinite(s))


def test_get_sample_map_lattice(tmp_path):
    info, stack = _served(tmp_path, n_files=3)   # one lattice site empty
    out = viewer.get_sample_map(info, stack, "sdd1", xrf_roi=(50.0, 70.0),
                                ev=stack.centers[0], bg=0)
    grid, extent = out["grid"], out["extent"]
    # the lattice is the grid: solid cells at the true cluster step,
    # extent = centres +/- half the step (the legacy G4c convention)
    assert grid.shape == (2, 2)
    assert extent == pytest.approx([-0.05, 0.15, -0.025, 0.075])
    # row 0 = ymax: the y=0.05 member (file 2) sits on the top row; the
    # missing fourth site (file 3) is a NaN hole, never interpolated
    assert np.isnan(grid[0, 1])
    assert np.isfinite(grid[0, 0]) and np.isfinite(grid[1, 0])
    assert np.isfinite(grid[1, 1])
    # cell values: each member's ROI per-point mean at the snapped bin
    mm = lambda s, b: float(stack.cube[s, b, 0, 5:8].sum()
                            / stack.cnts[s, b])
    assert grid[1, 0] == pytest.approx(mm(0, 0))
    assert grid[1, 1] == pytest.approx(mm(1, 0))
    assert grid[0, 0] == pytest.approx(mm(2, 0))
    # the Energy the header carries is the snapped centre
    assert out["energy"] == pytest.approx(stack.centers[0])
    # a window selection (no ev): the ROI sum over the selected bins
    lo_ev, hi_ev = stack.centers[2], stack.centers[5]
    out2 = viewer.get_sample_map(info, stack, "sdd1",
                                 xrf_roi=(50.0, 70.0),
                                 energy_roi=(lo_ev, hi_ev), bg=0)
    g2 = out2["grid"]
    assert np.isnan(g2[0, 1])                  # the hole stays a hole
    assert out2["energy"] is None
    sel = stack.window_rows(lo_ev, hi_ev)
    for s, (row, col) in enumerate([(1, 0), (1, 1), (0, 0)]):
        exp = float(stack.cube[s][sel][:, 0, 5:8].sum()
                    / stack.cnts[s][sel].sum())
        assert g2[row, col] == pytest.approx(exp)


def test_get_sample_map_repeats_mean(tmp_path, fresh_xas_cache):
    # two measurements at the same lattice site (a radiation series): the
    # cell shows the mean of their values - they are repeats of one
    # measurement, a sum would scale the cell with the repeat count; a
    # single-position group has no spacing to honour -> unit cells
    raw = tmp_path / "raw"
    os.makedirs(raw)
    for i in range(2):
        make_nxs(str(raw / _fname(i)), gen=2, n=100, nch=16,
                 pos=(1.0, 2.0), sample_name="T")
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(2)]
    for i, m in enumerate(members):
        _ramp_sdds(m["path"], i)
    res = nxssample.synthesize(members)
    stored = nxssample.load(nxssample.build(str(tmp_path / "cache"), "k",
                                            res))
    info = _sample_info(stored)
    stack = samplestack.SampleStack(stored)
    out = viewer.get_sample_map(info, stack, "sdd1", xrf_roi=(50.0, 70.0),
                                bg=0)
    assert out["grid"].shape == (1, 1)
    per = stack.member_mean("sdd1", np.arange(stack.n_bins))[:, 5:8].sum(
        axis=1)
    assert per[0] != pytest.approx(per[1])          # distinguishable repeats
    assert out["grid"][0, 0] == pytest.approx(float(per.mean()))
    assert out["extent"] == pytest.approx([0.5, 1.5, 1.5, 2.5])


def test_drift_line_scan_maps_at_true_positions(tmp_path, fresh_xas_cache):
    # the group-4075 pattern: a line scan whose constant axis drifts by
    # tens of nanometres across its files. The drift must not rasterise
    # into columns of phantom centres - the pixels belong at the true
    # (xp, yp) positions, and the raster is one column of measured cells
    raw = tmp_path / "raw"
    os.makedirs(raw)
    members = []
    for i in range(10):
        p = str(raw / _fname(i))
        make_nxs(p, gen=2, n=100, nch=16,
                 pos=(-4.953006 - 2e-6 * i, -2.581007 + 0.05 * i),
                 sample_name="T")
        _ramp_sdds(p, i)
        members.append({"id": i, "name": _fname(i), "path": p})
    res = nxssample.synthesize(members, bin_w=0.5)
    meta = res["meta"]
    assert meta["classification"] == "line"
    assert len(meta["x_centres"]) == 1        # the drift collapsed to one
    assert len(meta["y_centres"]) == 10       # the true line survives
    assert all(m["ix"] == 0 for m in meta["members"])
    assert len({m["iy"] for m in meta["members"]}) == 10
    # the raw positions stay recorded as the honest record of the files
    assert meta["members"][0]["x"] == pytest.approx(-4.953006)

    info = _sample_info(res)
    stack = samplestack.SampleStack(res)
    out = viewer.get_sample_map(info, stack, "sdd1", xrf_roi=(50.0, 70.0),
                                bg=0)
    grid = out["grid"]
    assert grid.shape == (10, 1)              # one column, no holes
    assert np.isfinite(grid).all()            # every cell measured
    # the extent is the strip around the drifted x (half a y-step of
    # margin, the collapsed axis inherits the line's spacing)
    xm = float(np.mean([-4.953006 - 2e-6 * i for i in range(10)]))
    assert out["extent"] == pytest.approx([xm - 0.025, xm + 0.025,
                                           -2.606007, -2.106007])
    # pixel values at the acquisition positions: each member's pooled ROI
    # per-point mean, row 0 = ymax
    for s in range(10):
        assert grid[9 - s, 0] == pytest.approx(
            float(stack.cube[s, :, 0, 5:8].sum()) / stack.cnts[s].sum())


def test_drift_single_position_collapses(tmp_path, fresh_xas_cache):
    # both axes are drift around one position (a radiation series with
    # encoder noise): one cell, not a grid of noise columns
    raw = tmp_path / "raw"
    os.makedirs(raw)
    members = []
    for i in range(4):
        p = str(raw / _fname(i))
        make_nxs(p, gen=2, n=100, nch=16,
                 pos=(1.0 + 1e-6 * i, 2.0 - 2e-6 * i), sample_name="T")
        _ramp_sdds(p, i)
        members.append({"id": i, "name": _fname(i), "path": p})
    res = nxssample.synthesize(members, bin_w=0.5)
    meta = res["meta"]
    assert meta["classification"] == "single"
    assert len(meta["x_centres"]) == 1 and len(meta["y_centres"]) == 1
    info = _sample_info(res)
    stack = samplestack.SampleStack(res)
    out = viewer.get_sample_map(info, stack, "sdd1", xrf_roi=(50.0, 70.0),
                                bg=0)
    assert out["grid"].shape == (1, 1)
    assert np.isfinite(out["grid"]).all()


def test_get_sample_map_unknown_detector(tmp_path):
    info, stack = _served(tmp_path)
    with pytest.raises(viewer.UnsupportedScan):
        viewer.get_sample_map(info, stack, "sdd9")


def test_get_sample_roi_outside_emission_axis(tmp_path):
    # the default XRF ROI (474.9-574.9 eV) lies outside the fixture's
    # emission axis (0-150 eV): an honest "outside the emission axis"
    # error on every ROI-consuming panel, never a silently empty sum
    # (the legacy group map's contract, GEN12_PLAN.md G4c)
    info, stack = _served(tmp_path)
    with pytest.raises(viewer.UnsupportedScan,
                       match="does not intersect"):
        viewer.get_sample_map(info, stack, "sdd1")
    with pytest.raises(viewer.UnsupportedScan,
                       match="does not intersect"):
        viewer.get_sample_xas(info, stack)


def test_get_sample_xrf_sum_selections(tmp_path):
    info, stack = _served(tmp_path)
    # everything: all bins, all members
    out = viewer.get_sample_xrf_sum(info, stack, "sdd1")
    exp = stack.cube[:, :, 0, :].sum(axis=(0, 1)) / stack.cnts.sum()
    assert out["data"] == pytest.approx(exp.tolist())
    assert out["n"] == int(stack.cnts.sum())     # measured samples
    assert out["ev"] is None and out["excitation"] is None
    # the channel scale is the group's emission axis: 0-150 eV, 10 eV/ch
    assert out["energy"] == pytest.approx(np.arange(16) * 10.0)
    # one excitation energy: the nearest bin centre, that bin's mean
    b = 3
    out2 = viewer.get_sample_xrf_sum(
        info, stack, "sdd1",
        ev=stack.centers[b] + 0.1 * stack.meta["bin_w"])
    assert out2["ev"] == pytest.approx(stack.centers[b])
    assert out2["data"] == pytest.approx(
        (stack.cube[:, b, 0, :].sum(axis=0) / stack.cnts[:, b].sum()
         ).tolist())
    assert out2["n"] == int(stack.cnts[:, b].sum())
    # a window: the selected bins only
    lo, hi = stack.centers[1], stack.centers[4]
    out3 = viewer.get_sample_xrf_sum(info, stack, "sdd1",
                                     energy_roi=(lo, hi))
    sel = stack.window_rows(lo, hi)
    assert out3["data"] == pytest.approx(
        (stack.cube[:, sel, 0, :].sum(axis=(0, 1))
         / stack.cnts[:, sel].sum()).tolist())
    assert out3["n"] == int(stack.cnts[:, sel].sum())
    # an empty window and an unknown detector are honest errors
    with pytest.raises(viewer.UnsupportedScan):
        viewer.get_sample_xrf_sum(info, stack, "sdd1",
                                  energy_roi=(1e5, 2e5))
    with pytest.raises(viewer.UnsupportedScan):
        viewer.get_sample_xrf_sum(info, stack, "sdd9")


def test_get_sample_heatmap_values(tmp_path):
    info, stack = _served(tmp_path)
    out = viewer.get_xrf_heatmap_sample(info, stack, "sdd3")
    # the cube's per-point-mean bin spectra pass through unchanged (the
    # fixture measures every bin, so none is dropped)
    np.testing.assert_allclose(out["intensity"], stack.read_det("sdd3"))
    np.testing.assert_array_equal(out["excitation"], stack.centers)
    # the group's emission axis (0-150 eV, 10 eV/ch); n = measured samples
    np.testing.assert_allclose(out["energy"], np.arange(16) * 10.0)
    assert out["n_rows"] == int(stack.cnts.sum())
    with pytest.raises(viewer.UnsupportedScan, match="not in"):
        viewer.get_xrf_heatmap_sample(info, stack, "sdd9")


def test_get_sample_heatmap_window(tmp_path):
    info, stack = _served(tmp_path)
    lo, hi = stack.centers[2], stack.centers[5]
    out = viewer.get_xrf_heatmap_sample(info, stack, "sdd3",
                                        energy_roi=(lo, hi))
    idxs = np.flatnonzero(stack.window_rows(lo, hi))
    np.testing.assert_allclose(out["intensity"],
                               stack.read_det("sdd3")[idxs])
    np.testing.assert_array_equal(out["excitation"], stack.centers[idxs])
    assert out["window"] == (round(float(lo), 3), round(float(hi), 3))
    assert out["n_rows"] == int(stack.cnts[:, idxs].sum())
    # a window outside the axis is an honest error
    with pytest.raises(viewer.UnsupportedScan, match="no data"):
        viewer.get_xrf_heatmap_sample(info, stack, "sdd3",
                                      energy_roi=(1e5, 2e5))


def test_get_sample_heatmap_nan_hole(tmp_path):
    # poison both members' one point: that bin is a NaN hole in the
    # heatmap - never a fill, never interpolated
    raw = tmp_path / "raw"
    os.makedirs(raw)
    for i in range(2):
        make_nxs(str(raw / _fname(i)), gen=2, n=100, nch=16,
                 pos=(0.1 * i, 0.0), sample_name="T")
    members = [{"id": i, "name": _fname(i), "path": str(raw / _fname(i))}
               for i in range(2)]
    for i in range(2):
        with h5py.File(members[i]["path"], "r+") as f:
            f["entry1/data"]["sdd1"][50] = np.nan
    res = nxssample.synthesize(members)
    stack = samplestack.SampleStack(res)
    info = _sample_info(res, "")
    d = stack.read_det("sdd1")
    bad = np.flatnonzero(np.isnan(d).any(axis=1))
    assert len(bad) == 1                      # the poisoned bin, all-NaN
    out = viewer.get_xrf_heatmap_sample(info, stack, "sdd1")
    finite = np.isfinite(out["intensity"]).all(axis=1)
    assert not finite[bad[0]]
    assert finite.sum() == stack.n_bins - 1   # every other bin measured


def test_get_sample_heatmap_downsamples_past_max_bins(tmp_path):
    info, stack = _served(tmp_path)
    assert stack.n_bins > 8                   # the fixture's bin count
    out = viewer.get_xrf_heatmap_sample(info, stack, "sdd3", max_bins=4)
    z = out["intensity"]
    assert z.shape == (4, 16)
    assert np.isfinite(z).all()
    # every display bin is a mean of the bins that landed in it: the
    # served matrix stays within the rows' range
    rows = stack.read_det("sdd3")
    assert z.min() >= np.nanmin(rows) - 1e-9
    assert z.max() <= np.nanmax(rows) + 1e-9
    assert np.all(np.diff(out["excitation"]) > 0)


# -- the dataset routes ------------------------------------------------------- #

def test_virtual_xas_endpoint(sample_web):
    client, db, gid = sample_web
    vid = -gid
    # not synthesized: every panel is an honest 422
    for feat in ("xas", "map?det=sdd1", "xrftot?det=sdd1"):
        r = client.get("/api/dataset/%d/%s" % (vid, feat))
        assert r.status_code == 422, feat
        assert "not synthesized" in r.json()["detail"]
    client.post("/api/sample/prjS00001/%d/run" % gid)
    _wait_sample(client, "prjS00001", gid)

    r = client.get("/api/dataset/%d/xas?xlo=50&xhi=70" % vid)
    assert r.status_code == 200
    d = r.json()
    assert d["source"] == "sample" and d["n_points"] == 4
    assert d["xrf_roi"] == [50.0, 70.0]
    assert d["has_mcc"] is False and d["mcc_cols"] == []
    assert len(d["energies"]) > 2
    assert sorted(d["intensities"]) == ["sdd1", "sdd2", "sdd3", "sdd4"]
    for s in d["intensities"].values():
        assert len(s) == len(d["energies"])
    assert sorted(d["monitors"]) == ["i0", "pd", "tey"]
    assert set(d["calibration"]) == {"sdd1", "sdd2", "sdd3", "sdd4"}
    # the fixture's SDDs are zero: a valid ROI serves zeros, not errors
    for s in d["intensities"].values():
        assert np.nanmax(np.abs(s)) == 0.0

    # the spatial machinery refuses honestly
    assert client.get("/api/dataset/%d/xas?mroi=0,0,1,1"
                      % vid).status_code == 422
    assert client.get("/api/dataset/%d/xas?eroi=525,545"
                      % vid).status_code == 422
    assert client.get("/api/dataset/%d/xas?cl=1&ctok=abc123"
                      % vid).status_code == 422


def test_virtual_map_endpoint(sample_web):
    client, db, gid = sample_web
    vid = -gid
    client.post("/api/sample/prjS00001/%d/run" % gid)
    _wait_sample(client, "prjS00001", gid)
    centres = client.get("/api/dataset/%d/info" % vid).json()[
        "completed_energies"]

    # the lattice raster: 2x2 over the cluster centres, row 0 = ymax
    r = client.get("/api/dataset/%d/map?det=sdd1&xlo=50&xhi=70&bg=0" % vid)
    assert r.status_code == 200
    assert r.headers["X-Grid-Width"] == "2"
    assert r.headers["X-Grid-Height"] == "2"
    assert json.loads(r.headers["X-Grid-Extent"]) == \
        pytest.approx([-0.05, 0.15, -0.025, 0.075])
    assert r.headers["X-Energy"] == ""          # no ev selected: the window
    assert json.loads(r.headers["X-Xrf-Roi"]) == [50.0, 70.0]
    assert json.loads(r.headers["X-Channels"]) == [5, 8]
    assert len(r.content) == 2 * 2 * 4          # float32, row-major

    # an ev selection snaps to a bin centre and rides the header
    ev = centres[len(centres) // 2]
    r = client.get("/api/dataset/%d/map?det=sdd2&xlo=50&xhi=70&bg=0&ev=%s"
                   % (vid, ev))
    assert r.status_code == 200
    assert float(r.headers["X-Energy"]) == pytest.approx(ev)

    # gen3's raster machinery and map regions refuse honestly
    for q in ("det=composite", "det=mcc1", "mode=fit", "mroi=0,0,1,1",
              "shift=1"):
        r = client.get("/api/dataset/%d/map?det=sdd1&%s" % (vid, q))
        assert r.status_code == 422, q
    # an unknown detector is a 404
    assert client.get("/api/dataset/%d/map?det=sdd9" % vid).status_code == 404


def test_virtual_rgb_and_composite_endpoint(sample_web, tmp_path):
    # G8: the synthesized group's lattice serves the detector composite and
    # the RGB map, on the same energy selection and the same lattice as the
    # single-detector map. The fixture's SDDs are zero, so write a known
    # ramp to all four (identical -> the sum view is exactly 4x one).
    client, db, gid = sample_web
    vid = -gid
    raw = tmp_path / "data" / "prjS00001" / "raw"
    for i in range(4):
        with h5py.File(str(raw / _fname(i)), "r+") as f:
            d = f["entry1"]["data"]
            n = d["sdd1"].shape[0]
            ramp = (np.arange(n)[:, None]
                    + np.arange(16)[None, :]).astype(np.float32)
            for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
                d[det][...] = ramp
    client.post("/api/sample/prjS00001/%d/run" % gid)
    _wait_sample(client, "prjS00001", gid)

    # the single-detector lattice map at the R window (bg=0 - the RGB
    # convention): the RGB R plane must equal it exactly
    r = client.get("/api/dataset/%d/map?det=sdd1&xlo=10&xhi=30&bg=0" % vid)
    assert r.status_code == 200
    map_grid = np.frombuffer(r.content, dtype="<f4").reshape(2, 2)

    # the RGB map: three eV windows on the group's emission scale (0-150 eV,
    # 10 eV/ch), each plane the same lattice raster as the single map
    r = client.get("/api/dataset/%d/map/rgb?det=sdd1"
                   "&rroi=10,30&groi=40,60&broi=70,90" % vid)
    assert r.status_code == 200, r.text
    assert r.headers["X-Grid-Width"] == "2"
    assert r.headers["X-Grid-Height"] == "2"
    assert len(r.content) == 3 * 2 * 2 * 4
    assert json.loads(r.headers["X-Rgb-Channels"]) == ["Fe_La", "Ca_La",
                                                       "S_Ka"]
    assert json.loads(r.headers["X-Rgb-Rois"]) == [[10.0, 30.0],
                                                   [40.0, 60.0],
                                                   [70.0, 90.0]]
    grid = np.frombuffer(r.content, dtype="<f4").reshape(3, 2, 2)
    # the R plane is the sdd1 map at the R window (same convention, bg=0)
    assert np.all(np.isclose(grid[0], map_grid, rtol=1e-5, equal_nan=True))
    finite = grid[np.isfinite(grid)]
    assert finite.size and finite.min() >= 0.0 and finite.max() > 0.0

    # the composite detector: every SDD's lattice combined per channel.
    # Same window + bg as the single map -> the sum view is 4x it.
    r = client.get("/api/dataset/%d/map?det=composite&comp=sum"
                   "&xlo=10&xhi=30&bg=0" % vid)
    assert r.status_code == 200
    comp = json.loads(r.headers["X-Composite"])
    assert comp["comp"] == "sum" and comp["n_detectors"] == 4
    cg = np.frombuffer(r.content, dtype="<f4").reshape(2, 2)
    assert np.all(np.isclose(cg, 4.0 * map_grid, rtol=1e-5, equal_nan=True))

    r = client.get("/api/dataset/%d/map/rgb?det=composite&comp=sum"
                   "&rroi=10,30&groi=40,60&broi=70,90" % vid)
    assert r.status_code == 200
    comp = json.loads(r.headers["X-Composite"])
    assert comp["comp"] == "sum" and comp["n_detectors"] == 4
    cgrid = np.frombuffer(r.content, dtype="<f4").reshape(3, 2, 2)
    assert np.all(np.isclose(cgrid, 4.0 * grid, rtol=1e-5, equal_nan=True))

    # the gen3-only knobs still refuse honestly on the lattice
    for q in ("mode=fit", "mroi=0,0,1,1", "shift=1", "soff=2"):
        r = client.get("/api/dataset/%d/map/rgb?det=sdd1&%s"
                       "&rroi=10,30&groi=40,60&broi=70,90" % (vid, q))
        assert r.status_code == 422, q


def test_virtual_summary_endpoint(sample_web):
    client, db, gid = sample_web
    vid = -gid
    # not synthesized: an honest 422 pointing at the job
    r = client.get("/api/dataset/%d/summary?det=sdd1" % vid)
    assert r.status_code == 422
    assert "not synthesized" in r.json()["detail"]
    client.post("/api/sample/prjS00001/%d/run" % gid)
    _wait_sample(client, "prjS00001", gid)
    centres = client.get("/api/dataset/%d/info" % vid).json()[
        "completed_energies"]

    # the same lattice raster /map serves for one energy, integrated over
    # every bin: 2x2 over the cluster centres, row 0 = ymax
    r = client.get("/api/dataset/%d/summary?det=sdd1&xlo=50&xhi=70" % vid)
    assert r.status_code == 200
    assert r.headers["X-Grid-Width"] == "2"
    assert r.headers["X-Grid-Height"] == "2"
    assert json.loads(r.headers["X-Grid-Extent"]) == \
        pytest.approx([-0.05, 0.15, -0.025, 0.075])
    assert json.loads(r.headers["X-Xrf-Roi"]) == [50.0, 70.0]
    assert json.loads(r.headers["X-Channels"]) == [5, 8]
    assert len(r.content) == 2 * 2 * 4          # float32, row-major
    # the fixture's SDDs are zero: a valid window serves zeros, not errors
    grid = np.frombuffer(r.content, dtype="<f4")
    assert np.nanmax(np.abs(grid)) == 0.0

    # a Σ window restricts the integration (same cells, fewer bins)
    r2 = client.get("/api/dataset/%d/summary?det=sdd1&xlo=50&xhi=70"
                    "&eroi=%s,%s" % (vid, centres[2], centres[5]))
    assert r2.status_code == 200
    assert len(r2.content) == 2 * 2 * 4
    # a Σ window outside the grid covers no bin: honest 422, not zeros
    r3 = client.get("/api/dataset/%d/summary?det=sdd1&eroi=1e5,2e5" % vid)
    assert r3.status_code == 422
    assert "Σ window" in r3.json()["detail"]

    # gen3's raster machinery and map regions refuse honestly - the same
    # refusals as /map (the frontend hides these controls for a group, so
    # the API stays honest for anything else that sends them)
    for q in ("det=composite", "det=mcc1", "mroi=0,0,1,1", "shift=1",
              "frac=1"):
        r = client.get("/api/dataset/%d/summary?det=sdd1&%s" % (vid, q))
        assert r.status_code == 422, q
    # an unknown detector is a 404
    assert client.get("/api/dataset/%d/summary?det=sdd9"
                      % vid).status_code == 404


def test_sample_load_cache_eviction(sample_web, tmp_path, monkeypatch):
    # the memoised synthesis cache is a bounded LRU: loading more distinct
    # npz paths than its bound evicts the oldest without raising (a plain
    # dict has no popitem(last=False) - this once 500'd every request past
    # the bound, taking every virtual-scan panel with it)
    client, db, gid = sample_web
    paths = []
    for i in range(web._SAMPLE_LOADED_MAX + 2):
        p = tmp_path / ("c%d.npz" % i)
        p.write_bytes(b"")
        paths.append(str(p))
    monkeypatch.setattr(nxssample, "load", lambda p: {"meta": {}})
    with web._SAMPLE_LOADED_LOCK:
        web._SAMPLE_LOADED.clear()
    try:
        for p in paths:
            assert web._sample_load(p) is not None
        # the newest stays, the oldest is out
        with web._SAMPLE_LOADED_LOCK:
            assert len(web._SAMPLE_LOADED) <= web._SAMPLE_LOADED_MAX
            assert paths[-1] in web._SAMPLE_LOADED
            assert paths[0] not in web._SAMPLE_LOADED
        # a hit keeps its entry hot: reloading the oldest cached path moves
        # it to the newest end, so the next insert evicts the *next*-oldest
        assert web._sample_load(paths[2]) is not None
        extra = tmp_path / "extra.npz"
        extra.write_bytes(b"")
        web._sample_load(str(extra))
        with web._SAMPLE_LOADED_LOCK:
            assert paths[2] in web._SAMPLE_LOADED     # moved to the back
            assert paths[3] not in web._SAMPLE_LOADED  # now the oldest
    finally:
        with web._SAMPLE_LOADED_LOCK:
            web._SAMPLE_LOADED.clear()


def test_virtual_xrftot_endpoint(sample_web):
    client, db, gid = sample_web
    vid = -gid
    client.post("/api/sample/prjS00001/%d/run" % gid)
    _wait_sample(client, "prjS00001", gid)
    centres = client.get("/api/dataset/%d/info" % vid).json()[
        "completed_energies"]

    r = client.get("/api/dataset/%d/xrftot?det=sdd1" % vid)
    assert r.status_code == 200
    d = r.json()
    assert d["detector"] == "sdd1" and d["ev"] is None
    assert len(d["energy"]) == 16 and len(d["data"]) == 16
    assert d["n"] > 300                # every measured sample of 4 members
    # one excitation energy: the nearest centre, that bin's spectrum
    r = client.get("/api/dataset/%d/xrftot?det=sdd3&ev=%s" % (vid, centres[0]))
    assert r.status_code == 200
    d = r.json()
    assert d["ev"] == pytest.approx(centres[0])
    assert 0 < d["n"] <= 4 * 10                    # a few samples per member
    # a Σ window and its honest errors
    r = client.get("/api/dataset/%d/xrftot?det=sdd1&eroi=%s,%s"
                   % (vid, centres[2], centres[5]))
    assert r.status_code == 200
    assert r.json()["n"] > d["n"]                  # four bins, not one
    # spatial params are ignored for a synthesized stack - the group sums
    # every member, so the payload is identical to the unrestricted sum;
    # mpoly=hex included (a gen3 map client's marker: never parsed here,
    # so it is a no-op, not a 400)
    base = client.get("/api/dataset/%d/xrftot?det=sdd1" % vid).json()
    for q in ("mroi=0,0,1,1", "mpoly=hex", "cl=0"):
        r = client.get("/api/dataset/%d/xrftot?det=sdd1&%s" % (vid, q))
        assert r.status_code == 200, q
        assert r.json() == base, q
    assert client.get("/api/dataset/%d/xrftot?det=sdd9" % vid).status_code == 404
    # the point inspector is a cmesh feature: refused, with the reason
    r = client.get("/api/dataset/%d/point?x=0&y=0&det=sdd1" % vid)
    assert r.status_code == 422
    assert "point inspector" in r.json()["detail"]


def test_virtual_xrfheat_endpoint(sample_web):
    client, db, gid = sample_web
    vid = -gid
    # not synthesized: an honest 422 (the route reaches the store first)
    r = client.get("/api/dataset/%d/xrfheat?det=sdd1" % vid)
    assert r.status_code == 422
    assert "not synthesized" in r.json()["detail"]
    client.post("/api/sample/prjS00001/%d/run" % gid)
    _wait_sample(client, "prjS00001", gid)
    r = client.get("/api/dataset/%d/xrfheat?det=sdd1" % vid)
    assert r.status_code == 200
    # the wire format: [height, width] float32 + the grid/axis headers
    h = r.headers
    nb, nch = int(h["x-heat-height"]), int(h["x-heat-width"])
    assert nch == 16 and nb > 2
    assert len(r.content) == nb * nch * 4 + nb * 8   # + excitation centres
    assert float(h["x-heat-min"]) <= float(h["x-heat-max"])
    energy = json.loads(h["x-heat-energy"])
    assert len(energy) == 16
    # the four-detector heatmap grid fetches one matrix per SDD: every
    # detector of the group serves its own, labelled as such
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        rd = client.get("/api/dataset/%d/xrfheat?det=%s" % (vid, det))
        assert rd.status_code == 200, det
        assert rd.headers["x-heat-detector"] == det
    # a Σ window restricts the rows; spatial params and unknown
    # detectors are honest errors
    centres = client.get("/api/dataset/%d/info" % vid).json()[
        "completed_energies"]
    r2 = client.get("/api/dataset/%d/xrfheat?det=sdd1&eroi=%s,%s"
                    % (vid, centres[2], centres[5]))
    assert r2.status_code == 200
    assert int(r2.headers["x-heat-height"]) < nb
    # spatial params are ignored for a synthesized stack - the group sums
    # every member, so the served matrix is identical to the unrestricted
    # one; mpoly=hex included (a gen3 map client's marker: never parsed
    # here, so it is a no-op, not a 400)
    for q in ("mroi=0,0,1,1", "mpoly=hex", "cl=0"):
        r3 = client.get("/api/dataset/%d/xrfheat?det=sdd1&%s" % (vid, q))
        assert r3.status_code == 200, q
        assert r3.content == r.content, q
    assert client.get("/api/dataset/%d/xrfheat?det=sdd9" % vid).status_code == 404


# --------------------------------------------------------------------------- #
# normalization: the group's own monitor counters (mon:<name>)
# --------------------------------------------------------------------------- #

def test_sample_mon_flux_requires_synthesis(sample_web):
    # before the Synthesize job the group has no data to normalize with:
    # honest 422s pointing at the job, never an empty curve
    client, db, gid = sample_web
    r = client.get("/api/dataset/-%d/flux?source=mon:i0" % gid)
    assert r.status_code == 422 and "synthesiz" in r.json()["detail"]
    r = client.get("/api/dataset/-%d/xasnorm?source=mon:i0" % gid)
    assert r.status_code == 422 and "synthesiz" in r.json()["detail"]


def test_sample_mon_normalization(sample_web, tmp_path):
    # the group's monitor counters are its in-line sources (mon:<name>,
    # pooled per point over the members, exactly as pooled): /info lists
    # them for the In-line dropdown, /flux serves one on the bin-centre
    # grid, and /xasnorm divides the SDD ROI sums by it index-aligned and
    # rides the normalized monitors back as mon_flux/mon_edge - the
    # analogue of gen3's mcc_flux/mcc_edge. The fixture's monitors are
    # rewritten onto a 545 eV step so the group carries real edges: i0
    # rises 1e5 -> 2.5e5 (the flux), tey rises harder 0.5 -> 5.0 (a rising
    # edge once divided by i0), pd stays flat (no edge either way).
    client, db, gid = sample_web
    raw = tmp_path / "data" / "prjS00001" / "raw"
    for i in range(4):
        p = raw / _fname(i)
        with h5py.File(str(p), "r+") as f:
            d = f["entry1"]["data"]
            en = d["en"][:].astype("f8")
            d["i0"][...] = np.where(en < 545.0, 1e5, 2.5e5).astype(np.float32)
            d["tey"][...] = np.where(en < 545.0, 0.5, 5.0).astype(np.float32)
    client.post("/api/sample/prjS00001/%d/run?bin_w=1.0" % gid)
    d = _wait_sample(client, "prjS00001", gid)
    assert d["built"] is True and d["job"]["error"] is None

    # /info lists the group's monitors: the In-line dropdown's options
    # (and the nsrc= validation). Synthesis keeps the six XAS counters;
    # the gen2 fixture files carry i0/pd/tey
    info = client.get("/api/dataset/-%d/info" % gid).json()
    assert set(info["monitors"]) == {"i0", "pd", "tey"}

    # /flux: one counter, exactly as pooled, on the bin-centre grid
    r = client.get("/api/dataset/-%d/flux?source=mon:i0" % gid)
    assert r.status_code == 200
    fj = r.json()
    assert fj["source"] == "mon:i0" and fj["meta"]["synthesized"] is True
    centres = np.asarray(fj["energies"], float)
    flux = np.asarray([np.nan if v is None else v for v in fj["flux"]], float)
    # independent model: every member's points bin onto the same grid and
    # the pooled mean of a bin's i0 values is the step's value there (545
    # eV is a bin edge, so no bin mixes the two sides)
    want = np.where(centres < 545.0, 1e5, 2.5e5)
    assert np.allclose(flux, want, rtol=1e-6)
    assert fj["n_nan"] == 0
    # an unknown monitor names what the group does carry; MCC channels and
    # legacy flux methods stay gen3 machinery
    r = client.get("/api/dataset/-%d/flux?source=mon:nope" % gid)
    assert r.status_code == 422 and "nope" in r.json()["detail"]
    assert client.get(
        "/api/dataset/-%d/flux?source=inline:1" % gid).status_code == 422
    assert client.get(
        "/api/dataset/-%d/flux?method=bn_bpfy" % gid).status_code == 422

    # /xasnorm: the SDD ROI sums divide by mon:i0 index-aligned (the flux
    # rides the very grid the XAS energies come from), and the group's
    # monitors ride back normalized the way gen3's MCC channels do.
    # xlo/xhi: the fixture's emission axis is 0-150 eV, so the default
    # XRF window (474.9-574.9) does not intersect it - as on the raw /xas
    # endpoint, the caller picks a window inside the group's axis
    r = client.get("/api/dataset/-%d/xasnorm?source=mon:i0&xlo=50&xhi=70" % gid)
    assert r.status_code == 200
    d = r.json()
    assert d["source"] == "mon:i0"
    assert np.allclose(np.asarray(d["energies"], float), centres, atol=1e-9)
    assert np.allclose(
        np.asarray([np.nan if v is None else v for v in d["flux"]], float),
        flux, rtol=1e-6)
    # the fixture's SDD data is all zeros: the ROI sums divide to 0 and
    # carry no monotonic edge - the note says so, the curve stays divided
    for det in ("sdd1", "sdd2", "sdd3", "sdd4"):
        assert d["intensity_flux"][det] == [0.0] * len(centres), det
        assert det not in d.get("intensity_edge", {}), det
    assert len(d.get("edge_step", {})) == 4
    # the monitors: i0 divides itself out flat (no edge); tey (rising
    # harder than i0) has a real rising edge once divided - mon_edge
    # carries the unitless curve, pre ~0, post ~1; pd falls across the
    # step and stays flux-divided only
    assert set(d["mon_flux"]) == {"i0", "pd", "tey"}
    assert set(d["mon_edge"]) == {"tey"}
    assert np.allclose([v for v in d["mon_flux"]["i0"] if v is not None],
                       1.0, rtol=1e-6)
    tey_div = np.asarray([np.nan if v is None else v
                          for v in d["mon_flux"]["tey"]], float)
    assert np.allclose(tey_div[centres < 545.0], 0.5 / 1e5, rtol=1e-6)
    assert np.allclose(tey_div[centres >= 545.0], 5.0 / 2.5e5, rtol=1e-6)
    tey_edge = np.asarray([np.nan if v is None else v
                           for v in d["mon_edge"]["tey"]], float)
    assert np.allclose(tey_edge[centres < 545.0], 0.0, atol=1e-9)
    assert np.allclose(tey_edge[centres >= 545.0], 1.0, atol=1e-9)
    assert d["coverage_warnings"] == []
    # the spatial machinery has nothing to bite on and refuses honestly,
    # exactly like the raw /xas endpoint; with no source chosen the
    # normalized view says so instead of silently normalizing
    assert client.get(
        "/api/dataset/-%d/xasnorm?source=mon:i0&xlo=50&xhi=70&mroi=0,0,1,1"
        % gid).status_code == 422
    assert client.get("/api/dataset/-%d/xasnorm" % gid).status_code == 409
