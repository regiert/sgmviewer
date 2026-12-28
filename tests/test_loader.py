from datetime import date

import h5py
import numpy as np
import pytest

from sgmcore import config, loader


def _make_stack(raw, day, scan_dir, name, energies, npix=4):
    d = raw / day / scan_dir
    d.mkdir(parents=True)
    with h5py.File(d / f"{day}_x_stack_data.h5", "w") as f:
        f.create_group("hexapod_waves")
        f["hexapod_waves/x"] = np.arange(npix, dtype=float)
        f["hexapod_waves/y"] = np.zeros(npix)
        amp = f.create_group("initial_amplifier_settings")
        amp.attrs["I0 Amplifier"] = 5
        amp.attrs["TEY Amplifier"] = 0
        amp.attrs["PD Amplifier"] = 17
        md = f.create_group("map_data")
        md["energy"] = np.array(energies)
        md["ring_current"] = np.full(len(energies), 200.0)
        md["amplifier_settings"] = np.array(['{"I0 Amplifier": 5}'] * len(energies), dtype=object)
        sm = f.create_group("stack_metadata")
        sm.attrs["scan_name"] = name
        sm.attrs["polarization"] = "Linear-Horizontal"
        sm.attrs["xstart"] = 0.0
    for e in energies:
        whole, frac = f"{e:.2f}".split(".")
        ed = d / f"{name}_{whole}_{frac}eV"
        ed.mkdir()
        for i in range(1, 5):
            (np.ones((npix, 256), dtype=np.int32) * i).tofile(ed / f"sdd{i}_0.bin")
        rows = "\n".join(",".join(["1.0", "0.5", "-10.2"] + ["0"] * 5) for _ in range(npix))
        (ed / "mcc_flyer_0.csv").write_text("# ch1,ch2,ch3,ch4,ch5,ch6,ch7,ch8\n" + rows + "\n")


@pytest.fixture
def tree(tmp_path):
    raw = tmp_path / "data" / "SGM" / "projects" / "prj123" / "raw"
    _make_stack(raw, "2026-10-30", "142614_citric_acid_c_k_fine_stack", "citric_acid_c_k_fine",
                [280.0, 280.1, 281.0])
    return tmp_path / "data"


def test_discover_and_read(tree):
    scans = loader.discover_scans(tree, "123", date(2026, 10, 29), date(2026, 10, 31))
    assert len(scans) == 1
    s = scans[0]
    assert s.kind == "stack" and s.name == "citric_acid_c_k_fine"
    np.testing.assert_allclose(s.energies, [280.0, 280.1, 281.0])
    assert s.amplifier_sensitivity["I0"] == pytest.approx(50e-12)
    assert s.physical_sdd("sdd1") == "sdd1"  # labels are identities; positions are era-dependent

    p = s.points[1]
    assert loader.read_sdd(p.sdd_files["sdd2"]).shape == (4, 256)
    sig = loader.mcc_signals(loader.read_mcc(p.mcc_file), s.amplifier_sensitivity)
    assert sig["I0"][0] == pytest.approx(50e-12)


def test_read_mcc_many(tmp_path):
    # order, values and edge cases of the concurrent reader must match the
    # serial one exactly (it feeds the I0 traces)
    paths = []
    for i in range(6):
        p = tmp_path / f"mcc{i}.csv"
        rows = "\n".join(",".join([str(float(i + 1))] * 8) for _ in range(3))
        p.write_text("# ch1,ch2,ch3,ch4,ch5,ch6,ch7,ch8\n" + rows + "\n")
        paths.append(p)
    out = list(loader.read_mcc_many(paths, max_workers=4))
    assert len(out) == 6
    for i, arr in enumerate(out):
        np.testing.assert_allclose(arr[:, 0], float(i + 1))
        np.testing.assert_allclose(arr[:, 7], float(i + 1))
    # serial path, empty input, single file
    assert [a.shape for a in loader.read_mcc_many(paths, max_workers=1)] == [(3, 8)] * 6
    assert list(loader.read_mcc_many([])) == []
    one = list(loader.read_mcc_many(paths[:1]))
    np.testing.assert_allclose(one[0][:, 0], 1.0)
    # errors propagate like read_mcc
    bad = tmp_path / "bad.csv"
    bad.write_text("# ch1\n1\n2\n")
    with pytest.raises(ValueError):
        list(loader.read_mcc_many([paths[0], bad]))


def test_read_mcc_many_matches_serial_on_stack(tree):
    s = loader.discover_scans(tree, "123", date(2026, 10, 30), date(2026, 10, 30))[0]
    paths = [p.mcc_file for p in s.points]
    serial = [loader.read_mcc(p) for p in paths]
    for a, b in zip(serial, loader.read_mcc_many(paths, max_workers=3)):
        np.testing.assert_array_equal(a, b)


def test_find_project_dir_from_prj_or_raw(tree):
    prj = tree / "SGM" / "projects" / "prj123"
    assert loader.find_project_dir(prj, "123") == prj / "raw"
    assert loader.find_project_dir(prj / "raw", "123") == prj / "raw"
    with pytest.raises(FileNotFoundError):
        loader.find_project_dir(tree, "999")


def test_detector_positions_are_era_dependent():
    # before 2026-07-01: sdd1 above, sdd2 above-front, sdd3 beside, sdd4 side-front
    assert config.sdd_era(date(2026, 6, 30)) == "legacy"
    assert config.detector_spec("sdd1", date(2026, 6, 30)).polar_deg == 90.0
    assert config.detector_spec("sdd1", date(2026, 6, 30)).azimuth_deg == 90.0   # above
    assert config.detector_spec("sdd4", date(2026, 6, 30)).polar_deg == 135.0    # side-front
    # from 2026-07-01 on: sdd1 beside, sdd2 above-front, sdd3 side-front, sdd4 above
    assert config.sdd_era(date(2026, 7, 1)) == "current"
    assert config.detector_spec("sdd1", date(2026, 7, 2)).polar_deg == 90.0
    assert config.detector_spec("sdd1", date(2026, 7, 2)).azimuth_deg == 0.0     # beside
    assert config.detector_spec("sdd3", date(2026, 7, 2)).polar_deg == 135.0     # side-front
    assert config.detector_spec("sdd4", date(2026, 7, 2)).azimuth_deg == 90.0    # above
    # sdd2 never moved
    for day in (date(2026, 1, 1), date(2026, 12, 1)):
        spec = config.detector_spec("sdd2", day)
        assert (spec.polar_deg, spec.azimuth_deg) == (135.0, 90.0)


def test_detector_angles_to_horizontal_polarization():
    pol = config.POLARIZATION_VECTORS["linear-horizontal"]
    assert config.DETECTORS["sdd1"].angle_to(pol) == pytest.approx(0.0)    # beside, in plane
    assert config.DETECTORS["sdd4"].angle_to(pol) == pytest.approx(90.0)   # above
    assert config.DETECTORS["sdd3"].angle_to(pol) == pytest.approx(45.0)   # side-front


def test_detector_geometry():
    d = config.DETECTORS  # current placement (from 2026-07-01 on)
    np.testing.assert_allclose(d["sdd1"].direction, [1, 0, 0], atol=1e-12)   # beside
    np.testing.assert_allclose(d["sdd4"].direction, [0, 1, 0], atol=1e-12)   # above
    np.testing.assert_allclose(d["sdd3"].position_mm, 35 * np.array([0.5**0.5, 0, -(0.5**0.5)]), atol=1e-9)  # side-front
    assert d["sdd2"].scattering_angle_deg == 135.0
    assert d["sdd1"].solid_angle_sr == pytest.approx(25 / 35**2, rel=1e-2)
    # Thomson scattering vanishes in the polarization plane at 90 deg
    assert config.thomson_factor(d["sdd1"]) == pytest.approx(0.0, abs=1e-12)
    assert config.thomson_factor(d["sdd4"]) == pytest.approx(1.0)
    assert config.thomson_factor(d["sdd3"]) == pytest.approx(0.5)
    # legacy placement: sdd1 was above (Thomson 1), sdd3 beside (0)
    legacy = {lab: config.detector_spec(lab, date(2026, 6, 30)) for lab in d}
    assert config.thomson_factor(legacy["sdd1"]) == pytest.approx(1.0)
    assert config.thomson_factor(legacy["sdd3"]) == pytest.approx(0.0, abs=1e-12)


def test_sample_orientation():
    assert config.incidence_angle_deg(config.sample_normal(0, 0)) == pytest.approx(0.0)
    assert config.incidence_angle_deg(config.sample_normal(45, 0)) == pytest.approx(45.0)
    n = config.sample_normal(45, 45)
    assert np.linalg.norm(n) == pytest.approx(1.0)


def test_default_geometry_matches_beamline():
    n = config.sample_normal()
    np.testing.assert_allclose(n, [0.5, 0.5**0.5, -0.5], atol=1e-12)
    assert config.incidence_angle_deg(n) == pytest.approx(60.0)
    exits = {k: config.exit_angle_deg(d, n) for k, d in config.DETECTORS.items()}
    assert all(a < 90 for a in exits.values())  # every SDD views the illuminated surface
    assert exits["sdd1"] == pytest.approx(60.0)                       # beside, in plane
    assert exits["sdd3"] == pytest.approx(45.0) and exits["sdd4"] == pytest.approx(45.0)
