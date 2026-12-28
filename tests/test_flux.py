"""Unit tests for sgmcore.flux: I0 verdicts, edge-step normalization, reference discovery.

The traces are synthetic but shaped like real ones: a slowly decaying
baseline (monochromator/optics drift), ~0.2% noise, and edge-scale features.
Real-scan validation (carbon-tape O-K, ammonium-sulfate N-K, soils stacks)
runs on the cluster, not here.
"""

from datetime import datetime

import numpy as np
import pytest

from sgmcore import flux


def _trace(energies, amps):
    return flux.I0Trace(energies=np.asarray(energies, float), amps=np.asarray(amps, float),
                        dwell_s=0.01, charge_nc=np.asarray(amps, float) * 1e7)


def _noisy(rng, shape, rel=0.002):
    return 1.0 + rng.normal(0.0, rel, shape)


def test_clean_trace_is_good():
    e = np.linspace(695, 745, 264)
    rng = np.random.default_rng(1)
    a = (1.0 - 0.01 * (e - 695) / 50) * _noisy(rng, e.size)
    v = flux.i0_verdict(_trace(e, a))
    assert v.state == "good"
    assert v.features == []


def test_negative_dip_is_valid():
    # Ammonium-sulfate-like N-K scan: dip near 398 eV from beamline absorption.
    e = np.linspace(385, 430, 226)
    rng = np.random.default_rng(2)
    base = 1.0 - 0.01 * (e - 385) / 45
    dip = 0.10 * np.exp(-0.5 * ((e - 398.0) / 1.5) ** 2)
    a = base * (1.0 - dip) * _noisy(rng, e.size)
    v = flux.i0_verdict(_trace(e, a))
    assert v.state == "good"
    neg = [f for f in v.features if f.kind == "negative"]
    assert neg, "dip near 398 eV should be reported"
    assert abs(neg[0].ev_center - 398.0) < 3.0
    assert neg[0].amplitude > 0.05


def test_positive_mesh_feature_flags_contaminated():
    # Carbon-tape-like O-K scan: mesh O TEY rides on the drain current at 543 eV.
    e = np.linspace(520, 580, 268)
    rng = np.random.default_rng(3)
    base = 1.0 - 0.01 * (e - 520) / 60
    peak = 0.15 * np.exp(-0.5 * ((e - 543.0) / 2.0) ** 2)
    a = base * (1.0 + peak) * _noisy(rng, e.size)
    v = flux.i0_verdict(_trace(e, a))
    assert v.state == "contaminated"
    pos = [f for f in v.features if f.kind == "positive"]
    assert pos and pos[0].edge == "O_K"
    assert abs(pos[0].ev_center - 543.0) < 4.0


def test_positive_feature_unknown_element_is_unverified():
    # Positive structure away from any known contaminant edge is not proof of
    # contamination: it is an artifact or an unrecognised contaminant, and a
    # person must decide -> "unverified", never "contaminated".
    e = np.linspace(695, 745, 264)
    rng = np.random.default_rng(4)
    peak = 0.12 * np.exp(-0.5 * ((e - 712.0) / 2.5) ** 2)
    a = (1.0 + peak) * _noisy(rng, e.size)
    v = flux.i0_verdict(_trace(e, a))
    assert v.state == "unverified"
    pos = [f for f in v.features if f.kind == "positive"]
    assert pos and pos[0].edge is None


def test_scan_start_settling_is_unverified():
    # Scan 409779: the first few energies sit below the plateau before the
    # monitor stabilises; the edge of the trace fakes a positive "peak".
    # Not a peak -> unverified, not contaminated.
    e = np.linspace(1300, 1380, 81)
    trend = 1.0 - 0.25 * (e - 1300) / 80
    a = trend.copy()
    a[0] *= 0.76
    a[1] *= 0.91
    v = flux.i0_verdict(_trace(e, a))
    assert v.state == "unverified"
    assert "settling" in v.reason or "not at a known contaminant" in v.reason


def test_short_trace_unverified():
    e = np.linspace(300, 320, 5)
    v = flux.i0_verdict(_trace(e, np.ones(5)))
    assert v.state == "unverified"


def test_edge_step_is_contaminated():
    # Scan 409781: mesh contamination shows up as a STEP at the edge, not a
    # bump - flat baseline below 284 eV, then the drain current jumps ~10x
    # and stays there. The median baseline of the bump detector slides up
    # with the step and leaves almost no residual, so the before/after level
    # comparison must catch it.
    e = np.arange(270.0, 321.0)
    rng = np.random.default_rng(5)
    a = np.where(e < 285.0, 1.0, 10.0) * _noisy(rng, e.size)
    a = a * (1.0 - 0.04 * np.exp(-0.5 * ((e - 273.4) / 1.0) ** 2))
    v = flux.i0_verdict(_trace(e, a))
    assert v.state == "contaminated"
    pos = [f for f in v.features if f.kind == "positive" and f.edge == "C_K"]
    assert pos, "the C-K step must be flagged as contamination"
    assert pos[0].amplitude > 5.0


def test_post_edge_drop_is_not_contamination():
    # A sustained drop across an in-range edge is flux behavior, not mesh
    # TEY (negative structure is tolerated by the verdict rules).
    e = np.arange(270.0, 321.0)
    rng = np.random.default_rng(6)
    a = np.where(e < 285.0, 1.0, 0.5) * _noisy(rng, e.size)
    v = flux.i0_verdict(_trace(e, a))
    assert v.state == "good"


def test_dip_near_edge_is_not_a_step():
    # An optics dip close to the edge must not trip the level comparison:
    # medians ignore localized deviations.
    e = np.arange(270.0, 321.0)
    rng = np.random.default_rng(7)
    a = _noisy(rng, e.size)
    a = a * (1.0 - 0.15 * np.exp(-0.5 * ((e - 279.0) / 1.5) ** 2))
    v = flux.i0_verdict(_trace(e, a))
    assert v.state == "good"


def test_nonpositive_current_unverified():
    e = np.linspace(300, 340, 40)
    a = np.ones(40)
    a[10] = 0.0
    assert flux.i0_verdict(_trace(e, a)).state == "unverified"


class _FakeScan:
    def __init__(self, name, start=None, energies=None):
        self.name = name
        self.start_time = start if start is not None else datetime(2026, 10, 30, 15, 41)
        self.energies = np.linspace(275, 320, 181) if energies is None else energies


def test_classify_scan():
    assert flux.classify_scan(_FakeScan("154123_boron_nitride_c_k_fine_stack")) == "bn"
    assert flux.classify_scan(_FakeScan("230715_photo_diode_o_k_fine_stack")) == "pd"
    assert flux.classify_scan(_FakeScan("143504_photodiode_f_k_wsu_stack")) == "pd"
    assert flux.classify_scan(_FakeScan("185109_Carbon tape_o_k_fine_stack")) == "carbon_tape"
    assert flux.classify_scan(_FakeScan("003208_Blank Carbon Tape_o_k_fine_stack")) == "carbon_tape"
    assert flux.classify_scan(_FakeScan("182145_BSC_40_N_1_fe_l3l2_fine_stack")) is None
    # "PWD" is a sample id, not the PD monitor
    assert flux.classify_scan(_FakeScan("095739_ZY-2-PWD_o_k_coarse_stack")) is None


def test_classify_scan_bn_underscore_tokens():
    # Regression (2026-12-15): "\bBN\b" never matched "_BN_" because "_" is a
    # word char, so ~80 BN references across Jan-Dec 2026 went unclassified.
    # Real names from the inventory:
    assert flux.classify_scan(_FakeScan("033759_BN_c_k_fine_stack")) == "bn"
    assert flux.classify_scan(_FakeScan("163912_BN")) == "bn"                 # bare token, end of name
    assert flux.classify_scan(_FakeScan("171514_BN_stack")) == "bn"
    assert flux.classify_scan(_FakeScan("153629_Plate4_BN-GMS_n_k_fine_stack")) == "bn"
    assert flux.classify_scan(_FakeScan("194736_Plate5_BN3_n_k_fine_stack")) == "bn"   # trailing digit ok
    assert flux.classify_scan(_FakeScan("111415_BN_c_k_superfine_stack")) == "bn"
    assert flux.classify_scan(_FakeScan("123_hBN_c_k_fine_stack")) == "bn"    # hexagonal BN
    assert flux.classify_scan(_FakeScan("011116_Plate_Sample_1-1-BN_c_k_fine_stack")) == "bn"
    # C-B-N-C is a carbide-nitride sample, NOT a BN flux reference: the BN is
    # flanked by letters, so the token rule must exclude it.
    assert flux.classify_scan(_FakeScan("054958_plate7_CBNC_n_k_fine_bigstep_stack")) is None
    # a lone "B" or "N" in a sample id is still not BN
    assert flux.classify_scan(_FakeScan("182145_BSC_40_N_1_fe_l3l2_fine_stack")) is None


def test_find_and_pair_references():
    target = _FakeScan("142614_citric_acid_c_k_fine_stack",
                       start=datetime(2026, 10, 30, 14, 26),
                       energies=np.linspace(275, 320, 181))
    bn = _FakeScan("154123_boron_nitride_c_k_fine_stack",
                   start=datetime(2026, 10, 30, 15, 41))
    sample = _FakeScan("174756_BF_042_c_k_fine_stack")
    refs = flux.find_references([target, bn, sample])
    assert [r.kind for r in refs] == ["bn"]
    pair = flux.pair_reference(target, refs[0])
    assert pair.offset_h == pytest.approx(1.25, abs=0.01)
    assert pair.overlap_ev == pytest.approx(45.0)


def test_pair_reference_no_overlap():
    target = _FakeScan("sample_c_k", energies=np.linspace(275, 320, 181))
    ref = flux.ReferenceMatch("pd", _FakeScan("photodiode_o_k", energies=np.linspace(520, 580, 223)))
    pair = flux.pair_reference(target, ref)
    assert pair.overlap_ev == 0.0


def test_edge_step_norm():
    e = np.linspace(270, 320, 101)
    s = np.where(e < 284, 0.2 + 0.001 * (e - 270),
                 0.2 + 0.001 * 14 + 0.8 / (1.0 + np.exp(-(e - 290.0) / 2.0)))
    mu = flux.edge_step_norm(e, s, (270, 274), (316, 320))
    pre = mu[(e >= 270) & (e <= 274)]
    post = mu[(e >= 316) & (e <= 320)]
    assert abs(pre.mean()) < 1e-9
    assert abs(post.mean() - 1.0) < 1e-9


def test_edge_step_norm_rejects_flat():
    e = np.linspace(270, 320, 51)
    with pytest.raises(ValueError):
        flux.edge_step_norm(e, np.ones(51), (270, 275), (315, 320))


def test_invert_signal():
    # IPFY transform: positive values invert, non-positive become NaN gaps
    sig = np.array([2.0, 4.0, 0.0, -1.0, np.nan, 0.5])
    inv = flux.invert_signal(sig)
    assert inv[0] == 0.5 and inv[1] == 0.25 and inv[5] == 2.0
    assert np.isnan(inv[2]) and np.isnan(inv[3]) and np.isnan(inv[4])
    # lists are accepted and the input is never mutated
    sig_before = sig.copy()
    np.testing.assert_allclose(flux.invert_signal([4.0, 0.1]), [0.25, 10.0])
    np.testing.assert_array_equal(sig, sig_before)
    # an inverted edge scan has a negative step: edge_step_norm rejects it,
    # which is what makes /xasnorm fall back to flux-divided (the note path)
    e = np.linspace(270, 320, 51)
    s = np.where(e < 284, 0.2 + 0.001 * (e - 270),
                 0.2 + 0.001 * 14 + 0.8 / (1.0 + np.exp(-(e - 290.0) / 2.0)))
    with pytest.raises(ValueError):
        flux.edge_step_norm(e, flux.invert_signal(s), (270, 274), (316, 320))


def test_apply_flux():
    flux_curve = np.array([1.0, 2.0, 0.5])
    data = np.array([[2.0, 4.0, 6.0], [1.0, 2.0, 3.0]])
    out = flux.apply_flux(flux_curve, data)
    np.testing.assert_allclose(out, [[2.0, 2.0, 12.0], [1.0, 1.0, 6.0]])

# --------------------------------------------------------------------------- #
# F(E) extraction: reference ROI rate, resampling, method dispatch
# --------------------------------------------------------------------------- #

def _fake_stack(tmp_path, name, energies, amp_fn, n_pix=4, det="sdd1",
                peak_ev=200.0, sigma_ch=1.5):
    """A tiny on-disk stack: one bin per energy with a Gaussian at peak_ev."""
    import h5py
    from sgmcore import loader
    d = tmp_path / name
    d.mkdir()
    with h5py.File(d / "scan.h5", "w") as f:
        f.create_dataset("hexapod_waves/x", data=np.arange(n_pix, dtype=float))
        f.create_dataset("hexapod_waves/y", data=np.zeros(n_pix))
    points = []
    for i, ev in enumerate(energies):
        sub = d / f"{i:03d}_{int(ev)}eV"
        sub.mkdir()
        arr = np.zeros((n_pix, 256), np.int32)
        ch = int(round(peak_ev / 10.0))  # default profile: 10 eV/ch, 0 offset
        chans = np.arange(256)
        prof = amp_fn(float(ev))
        arr[:] = np.round(prof * np.exp(-0.5 * ((chans - ch) / sigma_ch) ** 2))
        fpath = sub / f"{det}_0.bin"
        arr.tofile(fpath)
        points.append(loader.EnergyPoint(energy=float(ev), directory=sub,
                                         sdd_files={det: fpath}, mcc_file=None))
    return loader.Scan(name=name, kind="stack", directory=d, h5_path=d / "scan.h5",
                       start_time=datetime(2026, 10, 30, 15), points=points,
                       metadata={}, plan_args={"time_per_map": 4.0},
                       amplifier_sensitivity={}, sdd_parameters={}, polarization="")


def test_reference_flux_scan_shape(tmp_path):
    # incident flux decays 2x across the scan; the ROI rate must track it
    ref = _fake_stack(tmp_path, "bn_ref", np.linspace(275, 320, 9),
                      lambda ev: 1000.0 * (1.0 - 0.5 * (ev - 275) / 45))
    curve = flux.reference_flux_scan(ref, "sdd1", (170.0, 230.0))
    assert curve.method == "reference"
    assert curve.meta["detector"] == "sdd1"
    assert curve.meta["counts_per_pixel_s"]
    ratio = curve.flux / curve.flux[0]
    expect = 1.0 - 0.5 * (curve.energies - 275) / 45
    np.testing.assert_allclose(ratio, expect, rtol=0.05)
    # dwell = time_per_map / n_pix = 1 s; rates are counts/s/pixel
    assert curve.dwell_s == 1.0


def test_reference_flux_scan_missing_detector(tmp_path):
    ref = _fake_stack(tmp_path, "bn_ref2", np.linspace(275, 300, 4),
                      lambda ev: 500.0)
    with pytest.raises(ValueError):
        flux.reference_flux_scan(ref, "sdd3", (170.0, 230.0))


def test_resample_flux():
    c = flux.FluxCurve(np.array([10.0, 20.0, 30.0]), np.array([1.0, 2.0, 3.0]), "reference")
    out = flux.resample_flux(c, np.array([5.0, 15.0, 25.0, 35.0]))
    np.testing.assert_allclose(out, [np.nan, 1.5, 2.5, np.nan])


def test_flux_curve_none_is_flat():
    t = _FakeScan("soils_stack")
    out = flux.flux_curve(t, "none")
    assert out.method == "none"
    np.testing.assert_allclose(out.flux, 1.0)


def test_flux_curve_bn_resamples_to_target(tmp_path):
    ref = _fake_stack(tmp_path, "bn_ref3", np.linspace(275, 320, 9),
                      lambda ev: 1000.0 * (1.0 - 0.5 * (ev - 275) / 45))
    target = _FakeScan("soils_c_k", energies=np.linspace(276, 319, 44))
    out = flux.flux_curve(target, "bn_bpfy", reference=ref, detector="sdd1",
                          xs_correction=False)  # test resampling, not the physics
    assert out.method == "bn_bpfy"
    np.testing.assert_allclose(out.energies, target.energies)
    assert out.meta["resampled"]
    assert np.all(np.isfinite(out.flux))  # target grid inside reference coverage
    ratio = out.flux / out.flux[0]
    assert ratio[-1] < 0.6  # decaying, as injected


def test_flux_curve_bn_partial_coverage_is_nan(tmp_path):
    ref = _fake_stack(tmp_path, "bn_ref4", np.linspace(280, 300, 5),
                      lambda ev: 800.0)
    target = _FakeScan("soils_wide", energies=np.linspace(275, 320, 9))
    out = flux.flux_curve(target, "bn_bpfy", reference=ref, detector="sdd1",
                          roi_ev=(170.0, 230.0), xs_correction=False)
    covered = (out.energies >= 280) & (out.energies <= 300)
    assert np.all(np.isfinite(out.flux[covered]))
    assert np.all(np.isnan(out.flux[~covered]))


def test_flux_curve_needs_reference():
    t = _FakeScan("soils_stack")
    with pytest.raises(ValueError):
        flux.flux_curve(t, "bn_bpfy")  # BN needs a paired reference scan
    with pytest.raises(ValueError):
        flux.flux_curve(t, "nonsense")


def _fake_stack_with_mcc(tmp_path, name, energies, flux_fn, *, n_pix=4,
                         pd_scale=1e-5, pd_channel=3):
    """Stack whose MCC carries: ch1 = flux-like I0, one pinned dead channel,
    and the photodiode signal on `pd_channel` (0-based)."""
    import h5py
    from sgmcore import loader
    d = tmp_path / name
    d.mkdir()
    with h5py.File(d / "scan.h5", "w") as f:
        f.create_dataset("hexapod_waves/x", data=np.arange(n_pix, dtype=float))
        f.create_dataset("hexapod_waves/y", data=np.zeros(n_pix))
    points = []
    for i, ev in enumerate(energies):
        sub = d / f"{i:03d}_{int(ev)}eV"
        sub.mkdir()
        arr = np.zeros((n_pix, 256), np.int32)
        arr.tofile(sub / "sdd1_0.bin")
        rows = np.zeros((n_pix, 8))
        rows[:, 0] = flux_fn(float(ev))            # I0-like decay, volts
        rows[:, 2] = -10.2149                      # dead PD channel on the rail
        rows[:, pd_channel] = flux_fn(float(ev)) * 0.01
        np.savetxt(sub / "mcc.csv", rows, delimiter=",",
                   header="ch1,ch2,ch3,ch4,ch5,ch6,ch7,ch8", comments="#")
        points.append(loader.EnergyPoint(energy=float(ev), directory=sub,
                                         sdd_files={"sdd1": sub / "sdd1_0.bin"},
                                         mcc_file=sub / "mcc.csv"))
    return loader.Scan(name=name, kind="stack", directory=d, h5_path=d / "scan.h5",
                       start_time=datetime(2026, 10, 30, 15), points=points,
                       metadata={}, plan_args={"time_per_map": 4.0},
                       amplifier_sensitivity={"I0": 1e-9, "TEY": 1e-10,
                                              "PD": pd_scale},
                       sdd_parameters={}, polarization="")


def test_flux_channel_report_finds_live_pd(tmp_path):
    scan = _fake_stack_with_mcc(tmp_path, "pd_scan", np.linspace(520, 580, 12),
                                lambda ev: 1.5 - 0.3 * (ev - 520) / 60)
    rep = flux.flux_channel_report(scan)
    assert len(rep) == 8
    by_ch = {r["channel"]: r for r in rep}
    assert by_ch[3]["pinned"]                       # dead channel on the rail
    assert not by_ch[4]["pinned"]
    assert by_ch[4]["corr_i0"] > 0.99               # tracks I0 shape
    live = [r["channel"] for r in rep if not r["pinned"] and r["channel"] != 1]
    assert 4 in live


def test_scan_flux_channel_gain_and_shape(tmp_path):
    scan = _fake_stack_with_mcc(tmp_path, "pd_scan2", np.linspace(520, 580, 12),
                                lambda ev: 1.5 - 0.3 * (ev - 520) / 60,
                                pd_channel=3)       # PD wired to ch4 (1-based)
    curve = flux.scan_flux_channel(scan, 4)
    assert curve.method == "pd_axuv100"
    assert curve.meta["source"] == "MCC ch4"
    # injected: volts = flux*0.01, gain 1e-5 A/V, dwell 1 s
    # -> 0.01*1e-5 A * 1e9 nC/A = flux * 100 nC
    np.testing.assert_allclose(curve.flux, (1.5 - 0.3 * (curve.energies - 520) / 60) * 100,
                               rtol=1e-6)


def test_flux_curve_pd_uses_own_channel(tmp_path):
    scan = _fake_stack_with_mcc(tmp_path, "pd_scan3", np.linspace(520, 580, 12),
                                lambda ev: 1.5 - 0.3 * (ev - 520) / 60)
    out = flux.flux_curve(scan, "pd_axuv100", channel=4)
    assert out.method == "pd_axuv100"
    assert out.meta["source"] == "MCC ch4"
    assert np.all(np.isfinite(out.flux))



# --------------------------------------------------------------------------- #
# I0 channel detection: which MCC column carries the mesh drain current
# --------------------------------------------------------------------------- #

def test_col_is_structured_shapes():
    rng = np.random.default_rng(7)
    e = np.linspace(270, 320, 51)
    # smooth decay (healthy flux monitor): structured
    assert flux._col_is_structured(1.2 - 0.3 * (e - 270) / 50 + rng.normal(0, 0.001, 51))
    # sustained step across an edge (C-K contamination step): still smooth
    # enough point-to-point to pass the roughness test
    assert flux._col_is_structured(np.where(e < 285, 0.5, 1.5) + rng.normal(0, 0.002, 51))
    # flat constant (floating input): not structured
    assert not flux._col_is_structured(np.full(51, -10.2149))
    # dead-but-connected monitor: white noise, jumps as large as the signal
    assert not flux._col_is_structured(0.085 + rng.normal(0, 0.01, 51))
    # too short to judge
    assert not flux._col_is_structured(np.array([0.1, 0.2, 0.3]))


def test_pick_i0_column_standard_wiring():
    rng = np.random.default_rng(8)
    e = np.linspace(270, 320, 51)
    v = np.zeros((51, 8))
    v[:, 0] = 1.0 - 0.2 * (e - 270) / 50          # ch1: flux-like
    v[:, 2] = -10.2149                            # dead PD on the rail
    v[:, 3] = 0.085 + rng.normal(0, 0.01, 51)     # dead ch4: noise
    col, detected, note = flux.pick_i0_column(e, v)
    assert col == 0 and detected is False and note == ""


def test_pick_i0_column_detects_alternate():
    # mis-wired session: ch1 dead (flat noise), I0 recorded on ch2
    rng = np.random.default_rng(9)
    e = np.linspace(270, 320, 51)
    v = np.zeros((51, 8))
    v[:, 0] = 0.085 + rng.normal(0, 0.01, 51)     # dead ch1: noise
    v[:, 1] = 1.0 - 0.2 * (e - 270) / 50          # ch2: the real flux
    v[:, 2:] = -10.2149                           # rest floating on the rail
    col, detected, note = flux.pick_i0_column(e, v)
    assert col == 1 and detected is True
    assert "ch2" in note                          # 1-based label for humans


def test_pick_i0_column_all_dead_keeps_ch1():
    rng = np.random.default_rng(10)
    e = np.linspace(270, 320, 51)
    v = np.zeros((51, 8))
    v[:, 0] = 0.085 + rng.normal(0, 0.01, 51)
    v[:, 1:] = -10.2149
    col, detected, note = flux.pick_i0_column(e, v)
    assert col == 0 and detected is False
    assert "dead" in note                         # surfaced, not silent


def test_pick_i0_column_too_few_points():
    col, detected, note = flux.pick_i0_column(np.arange(3.0), np.zeros((3, 8)))
    assert col == 0 and detected is False and "ch1" in note


def _fake_stack_miswired(tmp_path, name, energies, flux_fn, *, n_pix=4):
    """Stack with the January-session wiring: ch1 dead (flat noise),
    I0 recorded on ch2, remaining channels floating on the negative rail."""
    import h5py
    from sgmcore import loader
    rng = np.random.default_rng(11)
    d = tmp_path / name
    d.mkdir()
    with h5py.File(d / "scan.h5", "w") as f:
        f.create_dataset("hexapod_waves/x", data=np.arange(n_pix, dtype=float))
        f.create_dataset("hexapod_waves/y", data=np.zeros(n_pix))
    points = []
    for i, ev in enumerate(energies):
        sub = d / f"{i:03d}_{int(ev)}eV"
        sub.mkdir()
        np.zeros((n_pix, 256), np.int32).tofile(sub / "sdd1_0.bin")
        rows = np.zeros((n_pix, 8))
        rows[:, 0] = 0.085 + rng.normal(0, 0.01, n_pix)   # dead ch1
        rows[:, 1] = flux_fn(float(ev))                   # real I0 on ch2
        rows[:, 2:] = -10.2149                            # floating
        np.savetxt(sub / "mcc.csv", rows, delimiter=",",
                   header="ch1,ch2,ch3,ch4,ch5,ch6,ch7,ch8", comments="#")
        points.append(loader.EnergyPoint(energy=float(ev), directory=sub,
                                         sdd_files={"sdd1": sub / "sdd1_0.bin"},
                                         mcc_file=sub / "mcc.csv"))
    return loader.Scan(name=name, kind="stack", directory=d, h5_path=d / "scan.h5",
                       start_time=datetime(2026, 10, 30, 15), points=points,
                       metadata={}, plan_args={"time_per_map": 4.0},
                       amplifier_sensitivity={"I0": 1e-9},
                       sdd_parameters={}, polarization="")


def test_scan_i0_auto_detects_miswired_channel(tmp_path):
    e = np.linspace(270, 320, 12)
    scan = _fake_stack_miswired(tmp_path, "miswired", e,
                                lambda ev: 1.5 - 0.3 * (ev - 270) / 50)
    tr = flux.scan_i0_auto(scan)
    assert tr.column == 1 and tr.column_detected is True
    assert "ch2" in tr.column_note
    # amps = ch2 volts x I0 gain (1e-9 A/V), mean over pixels
    expect = (1.5 - 0.3 * (tr.energies - 270) / 50) * 1e-9
    np.testing.assert_allclose(tr.amps, expect, rtol=1e-6)


def test_scan_i0_auto_explicit_column_wins(tmp_path):
    e = np.linspace(270, 320, 12)
    scan = _fake_stack_miswired(tmp_path, "explicit", e,
                                lambda ev: 1.5 - 0.3 * (ev - 270) / 50)
    tr = flux.scan_i0_auto(scan, i0_column=0)   # user insists on ch1
    assert tr.column == 0 and tr.column_detected is False
    assert tr.column_note == ""


def test_scan_i0_auto_healthy_keeps_ch1(tmp_path):
    scan = _fake_stack_with_mcc(tmp_path, "healthy", np.linspace(270, 320, 12),
                                lambda ev: 1.5 - 0.3 * (ev - 270) / 50)
    tr = flux.scan_i0_auto(scan)
    assert tr.column == 0 and tr.column_detected is False


# --------------------------------------------------------------------------- #
# Off-line I0: build_offline_i0 conversions, channel gains, gain roles
# --------------------------------------------------------------------------- #

def test_build_offline_i0_as_is_resamples_and_keeps_gaps():
    trace = flux.FluxCurve(np.array([10.0, 20.0, 30.0]),
                           np.array([1.0, 2.0, 3.0]), "reference",
                           meta={"detector": "sdd1"})
    out = flux.build_offline_i0(trace, np.array([5.0, 15.0, 25.0, 35.0]),
                                {"preset": "as_is"})
    # partial coverage is kept, never filled: outside the trace -> NaN
    np.testing.assert_allclose(out.flux, [np.nan, 1.5, 2.5, np.nan])
    np.testing.assert_allclose(out.energies, [5.0, 15.0, 25.0, 35.0])
    assert out.method == "offline_i0"
    assert out.meta["conversion"] == "as_is"
    assert out.meta["trace_method"] == "reference"
    assert out.meta["trace_meta"]["detector"] == "sdd1"


def test_build_offline_i0_as_is_exact_grid_is_identity():
    trace = flux.FluxCurve(np.array([10.0, 20.0, 30.0]),
                           np.array([2.0, 4.0, 8.0]), "i0_inline")
    out = flux.build_offline_i0(trace, trace.energies, {})
    np.testing.assert_allclose(out.flux, [2.0, 4.0, 8.0])


def test_build_offline_i0_rejects_bad_input():
    trace = flux.FluxCurve(np.array([10.0, 20.0]), np.array([1.0, 2.0]), "raw_mcc")
    with pytest.raises(ValueError, match="unknown offline-I0 conversion"):
        flux.build_offline_i0(trace, trace.energies, {"preset": "nonsense"})
    with pytest.raises(ValueError, match="empty"):
        flux.build_offline_i0(flux.FluxCurve(np.array([]), np.array([]), "raw_mcc"),
                              np.array([1.0]), {})
    with pytest.raises(ValueError, match="at least two"):
        flux.build_offline_i0(flux.FluxCurve(np.array([10.0]), np.array([1.0]),
                                             "raw_mcc"), np.array([10.0]), {})


def test_build_offline_i0_bn_applies_xs_correction(monkeypatch):
    monkeypatch.setattr(
        flux, "bn_xs_correction",
        lambda: (lambda e: 2.0 * np.ones_like(np.asarray(e, float))))
    trace = flux.FluxCurve(np.array([270.0, 280.0, 290.0]),
                           np.array([1.0, 2.0, 3.0]), "reference")
    out = flux.build_offline_i0(trace, trace.energies, {"preset": "bn_bpfy"})
    np.testing.assert_allclose(out.flux, [2.0, 4.0, 6.0])
    assert "xraydb" in out.meta["xs_correction"]


def test_build_offline_i0_bn_needs_xraydb(monkeypatch):
    def _no_xraydb():
        raise ImportError("xraydb")
    monkeypatch.setattr(flux, "bn_xs_correction", _no_xraydb)
    trace = flux.FluxCurve(np.array([270.0, 280.0]),
                           np.array([1.0, 2.0]), "reference")
    with pytest.raises(ValueError, match="xraydb"):
        flux.build_offline_i0(trace, trace.energies, {"preset": "bn_bpfy"})


def test_build_offline_i0_pd_responsivity():
    trace = flux.FluxCurve(np.array([10.0, 20.0, 30.0]),
                           np.array([1.0, 2.0, 3.0]), "raw_mcc",
                           meta={"channel": 4})
    # volts x 1e-6 A/V x 0.5 s -> nC: 1*1e-6*0.5*1e9 = 500
    out = flux.build_offline_i0(trace, trace.energies,
                                {"preset": "pd_responsivity",
                                 "gain_a_per_v": 1e-6, "dwell_s": 0.5})
    np.testing.assert_allclose(out.flux, [500.0, 1000.0, 1500.0])
    assert out.meta["dwell_s"] == 0.5
    # per-point gains
    out2 = flux.build_offline_i0(trace, trace.energies,
                                 {"preset": "pd_responsivity",
                                  "gain_a_per_v": [1e-6, 2e-6, 1e-6],
                                  "dwell_s": 0.5})
    np.testing.assert_allclose(out2.flux, [500.0, 2000.0, 1500.0])
    # dwell falls back to the trace meta, then to the trace itself
    t3 = flux.FluxCurve(trace.energies, trace.flux, "raw_mcc",
                        meta={"dwell_s": 2.0})
    out3 = flux.build_offline_i0(t3, t3.energies,
                                 {"preset": "pd_responsivity",
                                  "gain_a_per_v": 1e-6})
    np.testing.assert_allclose(out3.flux, [2000.0, 4000.0, 6000.0])
    t4 = flux.FluxCurve(trace.energies, trace.flux, "raw_mcc", dwell_s=1.0)
    out4 = flux.build_offline_i0(t4, t4.energies,
                                 {"preset": "pd_responsivity",
                                  "gain_a_per_v": 1e-6})
    np.testing.assert_allclose(out4.flux, [1000.0, 2000.0, 3000.0])


def test_build_offline_i0_pd_responsivity_rejects_bad_params():
    trace = flux.FluxCurve(np.array([10.0, 20.0]), np.array([1.0, 2.0]), "raw_mcc")
    with pytest.raises(ValueError, match="gain_a_per_v"):
        flux.build_offline_i0(trace, trace.energies,
                              {"preset": "pd_responsivity", "dwell_s": 1.0})
    with pytest.raises(ValueError, match="gain_a_per_v"):
        flux.build_offline_i0(trace, trace.energies,
                              {"preset": "pd_responsivity",
                               "gain_a_per_v": [1e-6, 2e-6, 3e-6], "dwell_s": 1.0})
    with pytest.raises(ValueError, match="dwell"):
        flux.build_offline_i0(trace, trace.energies,
                              {"preset": "pd_responsivity", "gain_a_per_v": 1e-6})
    with pytest.raises(ValueError, match="dwell"):
        flux.build_offline_i0(trace, trace.energies,
                              {"preset": "pd_responsivity", "gain_a_per_v": 1e-6,
                               "dwell_s": 0.0})


def test_channel_gain_key_roles():
    assert flux.channel_gain_key(1) == "I0"          # standard ch1 wiring
    assert flux.channel_gain_key(2) == "TEY"         # standard ch2 wiring
    assert flux.channel_gain_key(3) == "PD"
    assert flux.channel_gain_key(4) == "PD"
    assert flux.channel_gain_key(3, i0_column=2) == "I0"   # I0 moved to ch3
    assert flux.channel_gain_key(2, i0_column=1) == "I0"   # I0 on the TEY column
    assert flux.channel_gain_key(1, i0_column=1) == "PD"   # ch1 is no longer I0


class _FakePt:
    """mcc_channel_gains only reads .energy / .mcc_file / .amplifier_indices."""

    def __init__(self, energy, amp_indices=None):
        self.energy = energy
        self.mcc_file = f"{energy}.csv"
        self.amplifier_indices = amp_indices or {}


class _FakeMccScan:
    def __init__(self, points, sens):
        self.points = points
        self.amplifier_sensitivity = sens
        self.name = "fake_mcc"


def test_mcc_channel_gains_roles_and_order():
    sens = {"I0": 1e-9, "TEY": 1e-10, "PD": 1e-5}
    # points out of order: gains must come back energy-sorted like the traces
    scan = _FakeMccScan([_FakePt(30.0), _FakePt(10.0), _FakePt(20.0)], sens)
    np.testing.assert_allclose(flux.mcc_channel_gains(scan, 1), [1e-9] * 3)
    np.testing.assert_allclose(flux.mcc_channel_gains(scan, 2), [1e-10] * 3)
    np.testing.assert_allclose(flux.mcc_channel_gains(scan, 4), [1e-5] * 3)
    # I0 overridden onto ch3: ch3 gets the I0 gain, ch1 falls back to PD
    np.testing.assert_allclose(flux.mcc_channel_gains(scan, 3, i0_column=2),
                               [1e-9] * 3)
    np.testing.assert_allclose(flux.mcc_channel_gains(scan, 1, i0_column=2),
                               [1e-5] * 3)
    with pytest.raises(ValueError):
        flux.mcc_channel_gains(scan, 9)


def test_mcc_channel_gains_per_point_override():
    # the PD amplifier switched to index 18 (1 uA/V = 1e-6 A/V) at one point
    idx = 9 * 2 + 0
    assert flux.config.SENSITIVITY_A_PER_V[idx] == pytest.approx(1e-6)
    pts = [_FakePt(10.0), _FakePt(20.0, amp_indices={"PD Amplifier": idx})]
    scan = _FakeMccScan(pts, {"PD": 1e-5})
    np.testing.assert_allclose(flux.mcc_channel_gains(scan, 4), [1e-5, 1e-6])


def test_scan_flux_channel_i0_column_gain(tmp_path):
    e = np.linspace(520, 580, 12)
    volt_fn = lambda ev: 1.5 - 0.3 * (ev - 520) / 60   # noqa: E731
    scan = _fake_stack_with_mcc(tmp_path, "gain_scan", e, volt_fn)
    # default (no i0_column): the historical PD gain on every channel
    c = flux.scan_flux_channel(scan, 1)
    np.testing.assert_allclose(c.flux, volt_fn(c.energies) * 1e-5 * 1.0 * 1e9,
                               rtol=1e-6)
    assert c.meta["gain"] == "PD Amplifier (per-point)"
    # i0_column given: ch1 is the I0 column -> I0 gain (1e-9 A/V, 1 s dwell:
    # the charge in nC numerically equals the volts)
    c = flux.scan_flux_channel(scan, 1, i0_column=0, method="i0_inline")
    np.testing.assert_allclose(c.flux, volt_fn(c.energies), rtol=1e-6)
    assert c.method == "i0_inline"
    assert c.meta["gain"] == "I0 Amplifier (per-point)"
    # ch2 is the standard TEY column -> TEY gain (that channel reads flat 0 V
    # in this fixture; the gain tag is what matters here)
    c = flux.scan_flux_channel(scan, 2, i0_column=0)
    assert c.meta["gain"] == "TEY Amplifier (per-point)"