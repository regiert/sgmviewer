"""Phase E pure helpers: edge-based excitability (sgmcore.fitconfig) and the
start-intensity priors of sgmcore.xrf.fit_spectrum.

The excitability tests pin the criterion to the real beamline case that
motivated it: the Fe-L scan at 706.6 eV sits 0.2 eV *below* the tabulated
Fe L3 edge (706.8 eV) and still excites Fe, so the grey-out carries a small
documented allowance instead of comparing energies as if they were exact.

The prior tests pin the two properties that make "starting intensity" honest
in a direct NNLS solve (there is no initial guess to seed):

* identity - priors centred on the plain NNLS amplitudes reproduce the plain
  fit exactly (the penalty vanishes there and the data term cannot improve);
* steering - off-centre priors move ambiguous (overlapping) amplitudes
  toward their targets.
"""
import numpy as np
import pytest

from sgmcore import standards
from sgmcore.detectors import DetectorProfile
from sgmcore.fitconfig import (ELEMENT_EDGE, exciting_order, excitable_elements,
                               greyout_tolerance, is_excitable)
from sgmcore.xrf import design_matrix, fit_spectrum

PROFILE = DetectorProfile(detector="sdd3", gain_ev_per_ch=10.0, fwhm0_ev=60.0,
                          threshold_ch=5, peaking_time_us=2.0, flat_top_us=0.5)


# ---------------- excitability ----------------

def test_element_edge_matches_curated_edge_table_for_k_lines():
    """The K entries must agree with standards.EDGE_TABLE - one curated
    source of onsets, no drift between the two tables."""
    onsets = {label.split(" ")[0]: onsets[0]
              for label, onsets in standards.EDGE_TABLE
              if label.endswith(" K")}
    for el in ("C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S"):
        assert el in onsets
        assert ELEMENT_EDGE[el] == onsets[el], el


def test_fundamental_excites_light_lines_only():
    # 706 eV fundamental: C/N/O/F K edges are below it, Na K (1071) is not
    assert is_excitable("C", 706.0)
    assert is_excitable("O", 706.0)
    assert not is_excitable("Na", 706.0)
    # ... but the second harmonic (1412 eV) reaches the Na K edge
    assert is_excitable("Na", 706.0, orders=(1, 2))
    assert exciting_order("Na", 706.0) == 2


def test_fe_scan_at_its_own_edge_is_not_greyed_out():
    """The real case: scan 417372 is tuned to 706.6 eV, 0.2 eV under the
    tabulated Fe L3 edge, and Fe is unambiguously present. A strict
    comparison would grey it out; the documented allowance must not."""
    ev = 706.6
    assert not is_excitable("Fe", ev)                    # exact comparison
    assert is_excitable("Fe", ev, tol_ev=greyout_tolerance(ev))
    # with the allowance the excitation reads as the fundamental, not a harmonic
    assert exciting_order("Fe", ev, tol_ev=greyout_tolerance(ev)) == 1
    # Na K (1071 eV) stays out of reach of the fundamental even with allowance
    assert not is_excitable("Na", ev, tol_ev=greyout_tolerance(ev))


def test_unreachable_element_has_no_order():
    # Na K edge 1071 eV: at a 200 eV excitation even the 5th harmonic
    # (5*200 + 5 eV allowance = 1005 eV) falls short
    assert exciting_order("Na", 200.0, tol_ev=greyout_tolerance(200.0)) is None
    assert not is_excitable("Na", 200.0, orders=(1, 2, 3, 4, 5),
                            tol_ev=greyout_tolerance(200.0))
    # ... while carbon (K 284 eV) is reached by the second harmonic
    assert exciting_order("C", 200.0, tol_ev=greyout_tolerance(200.0)) == 2


def test_unknown_element_raises():
    with pytest.raises(KeyError):
        is_excitable("Unobtainium", 706.0)


def test_excitable_elements_default_policy():
    # default policy: fundamental only, with the grey-out allowance
    got = excitable_elements(706.6)
    # L-line transition metals whose L3 edge the fundamental reaches
    assert {"C", "N", "O", "F", "Ca", "Ti", "V", "Cr", "Mn", "Fe"} <= got
    # Na K (1071 eV) is beyond the 706.6 eV fundamental -> not offered as
    # fundamentally excitable (it would need the 2nd harmonic)
    assert "Na" not in got
    # with zero tolerance even Fe (edge 706.8 > 706.6) drops out - the
    # allowance is what keeps a scan tuned at its own edge selectable
    got_strict = excitable_elements(706.6, tol_ev=0.0)
    assert "Fe" not in got_strict and "Fe" in got


# ---------------- start-intensity priors ----------------

def _synth(design, amps, lo=5, hi=256):
    """Noiseless spectrum = sum of amplitude x design-column, plus a smooth
    pedestal so the background column has something to sit on."""
    y = np.zeros(256)
    for nm, a in amps.items():
        y += a * design[nm]
    y[lo:hi] += 50.0
    return y


def test_priors_at_plain_amplitudes_reproduce_the_plain_fit():
    """The identity property: with priors = the plain NNLS amplitudes the
    solution (and the data chi2) must be unchanged - x1.0 on every slider is
    a no-op, never a silent re-fit."""
    lines = ["O_Ka", "Fe_La", "Mg_Ka"]
    design = design_matrix(PROFILE, 706.0, lines, (1,), background=True, noise=True)
    truth = {"O_Ka": 800.0, "Fe_La": 1200.0, "Mg_Ka": 400.0}
    y = _synth(design, truth)
    fit0, _ = fit_spectrum(y, 706.0, PROFILE, lines, orders=(1,))
    fit1, _ = fit_spectrum(y, 706.0, PROFILE, lines, orders=(1,),
                           priors={nm: fit0.amplitude(nm) for nm in lines})
    assert np.allclose(fit1.amplitudes, fit0.amplitudes, rtol=1e-6, atol=1e-6)
    assert fit1.chi2 == pytest.approx(fit0.chi2, rel=1e-9)


def test_priors_steering_overlapping_amplitudes():
    """elastic1 (706 eV) and Fe_La (705 eV) are near-degenerate at a 706 eV
    excitation: the data fixes their sum but hardly their split. A prior must
    move the split toward its target - that is exactly what the start
    sliders are for."""
    lines = ["Fe_La"]
    design = design_matrix(PROFILE, 706.0, lines, (1,), background=True, noise=True)
    # synthesise a peak shared by the elastic column and Fe_La, split evenly
    shared = 0.5 * (design["elastic1"] + design["Fe_La"])
    y = 1000.0 * shared
    y[5:] += 50.0
    fit0, _ = fit_spectrum(y, 706.0, PROFILE, lines, orders=(1,))
    a0 = fit0.amplitude("Fe_La")
    assert a0 > 0
    # target 0: Fe_La gives ground to the elastic column
    fit_lo, _ = fit_spectrum(y, 706.0, PROFILE, lines, orders=(1,),
                             priors={"Fe_La": 0.0})
    # target 2x the plain amplitude: Fe_La takes more
    fit_hi, _ = fit_spectrum(y, 706.0, PROFILE, lines, orders=(1,),
                             priors={"Fe_La": 2.0 * a0})
    assert fit_lo.amplitude("Fe_La") < 0.7 * a0
    assert fit_hi.amplitude("Fe_La") > 1.3 * a0
    # the sum stays data-pinned (the near-degenerate direction is unchanged)
    for f in (fit_lo, fit_hi):
        total = f.amplitude("Fe_La") + f.amplitude("elastic1")
        assert total == pytest.approx(fit0.amplitude("Fe_La")
                                      + fit0.amplitude("elastic1"), rel=0.1)


def test_priors_ignore_lines_outside_the_design():
    lines = ["O_Ka"]
    design = design_matrix(PROFILE, 706.0, lines, (1,), background=True, noise=True)
    y = _synth(design, {"O_Ka": 500.0})
    fit0, _ = fit_spectrum(y, 706.0, PROFILE, lines, orders=(1,))
    fit1, _ = fit_spectrum(y, 706.0, PROFILE, lines, orders=(1,),
                           priors={"O_Ka": fit0.amplitude("O_Ka"),
                                   "Not_A_Line": 123.0,
                                   "elastic9": 5.0})
    assert np.allclose(fit1.amplitudes, fit0.amplitudes, rtol=1e-6, atol=1e-6)