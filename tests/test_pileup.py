import numpy as np
from sgmcore.detectors import DetectorProfile
from sgmcore.xrf import pileup_template

PROFILE = DetectorProfile(detector="sdd3", gain_ev_per_ch=10.0, fwhm0_ev=60.0, threshold_ch=5,
                          peaking_time_us=2.0, flat_top_us=0.5)


def test_full_sum_peak_area_follows_rate_and_flat_top():
    omega = 1e9  # counts^2/s: e.g. 1e5 counts at 1e4 cps
    tpl = pileup_template(PROFILE, {"a": (500.0, 1.0)}, omega, n_f=1)
    full = pileup_template(replace_peaking(0.0), {"a": (500.0, 1.0)}, omega)
    assert np.isclose(full.sum(), omega * 0.5 * 0.5e-6, rtol=0.02)  # (flat_top / 2) * rate * N for one line
    assert tpl.sum() > full.sum()  # partial sums add counts at lower energy


def test_partial_pileup_total_is_peaking_time_times_rate():
    omega = 1e9
    no_full = replace_peaking(2.0, flat_top=0.0)
    tpl = pileup_template(no_full, {"a": (300.0, 1.0)}, omega, n_f=20)
    assert np.isclose(tpl.sum(), omega * 2.0e-6, rtol=0.03)


def test_no_template_without_rate():
    assert pileup_template(PROFILE, {"a": (500.0, 1.0)}, 0.0).sum() == 0.0


def replace_peaking(peaking, flat_top=0.5):
    from dataclasses import replace
    return replace(PROFILE, peaking_time_us=peaking, flat_top_us=flat_top)
