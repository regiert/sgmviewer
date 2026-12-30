"""Peak finding + element assignment (sgmcore.xrf_peaks), synthetic only."""
import numpy as np
import pytest

from sgmcore.config import SDD_NUM_CHANNELS
from sgmcore.detectors import DetectorProfile
from sgmcore import xrf_peaks as xp

PROFILE = DetectorProfile(detector="sdd3", gain_ev_per_ch=10.425,
                          offset_ev=-4.9, threshold_ch=16, fwhm0_ev=98.0)


def _spectrum(lines, excitation, two_theta=90.0, seed=0, noise=0.02, bg=50):
    """Synthetic spectrum: ``lines`` = {energy: counts} plus scatter + noise."""
    rng = np.random.default_rng(seed)
    y = np.full(SDD_NUM_CHANNELS, float(bg))
    for e, a in lines.items():
        y += a * PROFILE.line_shape(e)
    # elastic at the excitation
    y += 1e6 * PROFILE.line_shape(excitation)
    y += rng.poisson(np.clip(y * noise, 0, None))
    return y


def test_compton_energy_matches_wavelength_shift():
    # Compton shift is a fixed 0.02426 A per (1 - cos 2theta). At soft-X-ray
    # wavelengths that is a tiny fraction (700 eV -> ~699 eV at 90 deg); at hard
    # X-rays it is a large fraction (20 keV -> ~19.2 keV).
    e90 = xp.compton_energy(700.0, 90.0)
    assert 690.0 < e90 < 700.0
    # larger angle -> larger shift -> lower energy
    assert xp.compton_energy(700.0, 150.0) < e90
    # hard X-rays: the shift is a large fraction of the energy
    eh = xp.compton_energy(20000.0, 90.0)
    assert 19000.0 < eh < 19500.0


def test_element_lines_respects_excitation():
    # at 700 eV with only 2nd-order light (1400 eV) O K-alpha (525) and C K-alpha
    # (277) are reachable directly, but Si K-alpha (1740) is not
    names = {c["line"] for c in xp.element_lines(700.0, orders=(2,))}
    assert "O_Ka" in names
    assert "C_Ka" in names
    assert "Si_Ka" not in names
    # with 3rd-order light (2100 eV) Si K-alpha becomes reachable
    names3 = {c["line"] for c in xp.element_lines(700.0, orders=(2, 3))}
    assert "Si_Ka" in names3


def test_find_peaks_locates_injected_lines():
    y = _spectrum({277.0: 5e5, 524.9: 3e5}, 700.0)
    peaks = xp.find_peaks(y, PROFILE, min_sigma=5.0)
    energies = [p.energy for p in peaks]
    assert any(abs(e - 277.0) < 15 for e in energies), energies
    assert any(abs(e - 524.9) < 15 for e in energies), energies


def test_find_peaks_recovers_subchannel_peak_position():
    # a Gaussian centred at channel 100.5: the parabolic vertex must report
    # the fractional position, not the quantised integer channel. Without a
    # profile the energy is the (fractional) channel itself.
    ch = np.arange(SDD_NUM_CHANNELS, dtype=float)
    y = 4e5 * np.exp(-0.5 * ((ch - 100.5) / 6.0) ** 2) + 40.0
    peaks = xp.find_peaks(y, None, min_sigma=5.0)
    assert peaks, "peak not found"
    p = max(peaks, key=lambda q: q.sigma)
    assert abs(p.energy - 100.5) < 0.2, p
    # and it is not sitting exactly on the channel grid
    assert abs(p.energy - round(p.energy)) > 0.1


def test_find_peaks_energy_beats_channel_quantisation():
    # with the profile, the reported energy of an injected line must be closer
    # to the true energy than the integer-channel grid would allow (half a
    # channel ~ 5 eV here)
    y = _spectrum({500.0: 4e5}, 700.0, seed=7)
    peaks = xp.find_peaks(y, PROFILE, min_sigma=5.0)
    p = min(peaks, key=lambda q: abs(q.energy - 500.0))
    assert abs(p.energy - 500.0) < 4.0, p


def test_assign_peaks_gives_every_main_peak_an_element():
    y = _spectrum({277.0: 5e5, 524.9: 3e5}, 700.0, seed=1)
    a = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0)
    els = {e["element"] for e in a.elements}
    assert {"C", "O"} <= els
    # every detected peak is accounted for (assigned or explicitly unassigned)
    assert a.all_peaks_accounted


def test_assign_peaks_identifies_elastic_as_scatter():
    y = _spectrum({}, 700.0, seed=2)
    a = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0)
    scatter_names = {s["name"] for s in a.scatter}
    assert "elastic1" in scatter_names


def test_line_peaks_are_never_assigned_to_a_distant_line():
    # invariant: a peak labelled as an element line must sit within a couple of
    # resolution widths of that line's tabulated energy - no peak is stolen by a
    # far-away library line
    from sgmcore.xrf import LINES
    y = _spectrum({277.0: 5e5, 524.9: 3e5, 1739.98: 2e5}, 1900.0, seed=3)
    a = xp.assign_peaks(y, 1900.0, PROFILE, two_theta_deg=90.0)
    for p in a.peaks:
        if p.role == "line" and p.assigned in LINES:
            assert abs(p.energy - LINES[p.assigned]) < 60.0, (p, LINES[p.assigned])


def test_distance_guard_rejects_distant_tail_winner():
    from sgmcore.xrf import LINES
    # a very strong line's broad tail can win a peak that sits far from the
    # line's true energy. The guard must leave such peaks unassigned instead of
    # mislabelling them, while the strong line's own peak stays assigned.
    y = _spectrum({525.0: 3e6, 380.0: 5e5}, 700.0, seed=11)

    def distant(p):
        return (p.role == "line" and p.assigned in LINES
                and abs(p.energy - LINES[p.assigned]) > 60.0)

    off = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0,
                          max_line_dist_ev=1e9)
    on = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0)
    # with the guard off, a peak is claimed by a line it is far from ...
    assert any(distant(p) for p in off.peaks)
    # ... with the guard on, no peak is mislabelled this way ...
    assert not any(distant(p) for p in on.peaks)
    # ... and the strong line's own peak is still assigned
    assert any(p.assigned == "O_Ka" for p in on.peaks)


def test_every_peak_is_accounted_for():
    y = _spectrum({277.0: 5e5, 524.9: 3e5}, 700.0, seed=5)
    a = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0)
    assert a.all_peaks_accounted


def test_assignment_to_json_is_serialisable():
    import json
    y = _spectrum({277.0: 5e5}, 700.0, seed=4)
    a = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0)
    out = xp.assignment_to_json(a, 700.0)
    json.dumps(out)   # must not raise
    assert out["n_peaks"] == len(out["peaks"])
    assert "elements" in out and "scatter" in out


def test_scatter_components_lists_elastic_and_compton():
    comps = xp.scatter_components(700.0, (1, 2), two_theta_deg=90.0)
    names = [n for n, _ in comps]
    assert "elastic1" in names and "elastic2" in names and "compton" in names


# --------------------------------------------------------------------------- #
# the cases the plan calls out: overlaps, noise, low counts, unassigned peak
# --------------------------------------------------------------------------- #

def test_overlap_o_ka_vs_fe_la_both_still_found():
    # O K-alpha (524.9) and Fe L-alpha (705) are close; with both present the
    # joint NNLS must keep both, not collapse one into the other
    y = _spectrum({524.9: 4e5, 705.0: 4e5}, 900.0, seed=6)
    a = xp.assign_peaks(y, 900.0, PROFILE, two_theta_deg=90.0)
    els = {e["element"] for e in a.elements}
    assert "O" in els and "Fe" in els


def test_exclude_lines_keeps_o_ka_when_v_cr_would_steal_it():
    # V_La/Cr_La straddle O_Ka; excluding them (as the guesser does) must leave
    # O_Ka intact. Without exclusion the degenerate pair can take the amplitude.
    y = _spectrum({524.9: 4e5}, 700.0, seed=7)
    a_ex = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0,
                           exclude_lines=("V_La", "Cr_La"))
    assert "O" in {e["element"] for e in a_ex.elements}


def test_low_count_spectrum_still_finds_strong_line():
    # a weak (low-count) spectrum: only the strongest line is recoverable
    y = _spectrum({277.0: 2e4}, 700.0, seed=8, noise=0.05)
    a = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0)
    assert "C" in {e["element"] for e in a.elements}


def test_heavy_noise_does_not_invent_elements():
    # pure background + noise: no element should be claimed
    rng = np.random.default_rng(9)
    y = np.full(SDD_NUM_CHANNELS, 100.0)
    y += rng.poisson(np.clip(y * 0.05, 0, None))
    a = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0)
    assert not a.elements, [e["element"] for e in a.elements]


def test_unassigned_peak_is_reported_not_dropped():
    # a strong feature the model cannot explain must appear in `unassigned`
    # (or be explicitly accounted for), never silently vanish
    y = _spectrum({277.0: 5e5}, 700.0, seed=10)
    a = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0)
    # every detected peak is in exactly one bucket
    n_line = sum(len(e.get("lines", [])) for e in a.elements)
    assert n_line + len(a.scatter) + len(a.unassigned) == len(a.peaks)


def test_line_z_maps_peaks_to_line_significance():
    y = _spectrum({277.0: 5e5, 524.9: 3e5}, 700.0, seed=11)
    a = xp.assign_peaks(y, 700.0, PROFILE, two_theta_deg=90.0)
    lz = a.line_z()
    assert lz.get("C_Ka", 0) > 0 and lz.get("O_Ka", 0) > 0


def test_assign_peaks_without_model_columns_is_honest():
    # excitation beyond the detector range and every line excluded: no
    # emission column and no scatter column survives. The assignment must
    # report that reason with every peak unassigned - this path used to
    # raise a raw numpy ValueError ("need at least one array to
    # concatenate") that leaked out of the endpoint as the error detail
    from sgmcore.xrf import LINES

    y = np.full(SDD_NUM_CHANNELS, 50.0)
    y += 2e5 * PROFILE.line_shape(1500.0)   # in-range line: peaks still found
    a = xp.assign_peaks(y, 25000.0, PROFILE, two_theta_deg=None,
                        exclude_lines=tuple(LINES))
    assert a.elements == [] and a.scatter == [] and a.fit is None
    assert a.peaks, "the in-range bump should still be detected"
    assert all(p.assigned == "" and p.role == "" for p in a.peaks)
    assert len(a.unassigned) == len(a.peaks)
    assert a.all_peaks_accounted
    assert any("no emission line or scatter model" in n for n in a.notes)
    j = xp.assignment_to_json(a, 25000.0)
    assert j["n_peaks"] == len(a.peaks)
    assert "need at least one array" not in str(j)