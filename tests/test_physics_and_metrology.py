"""Unit tests verifying physical equations, conservation laws, XRD, microscopy, and optical extraction."""

from __future__ import annotations

import math
import unittest

import numpy as np

from oxidelab.materials_studio import (
    calibrate_dft_bandgap_scissors,
    parse_castep_summary,
    parse_forcite_summary,
)
from oxidelab.microscopy_cv import (
    analyze_fesem_micrograph,
    analyze_hrtem_fft,
    simulate_fesem_micrograph,
    simulate_hrtem_fringes,
)
from oxidelab.optical_electrical import extract_tauc_bandgap, simulate_uvvis_absorbance
from oxidelab.thermo_kinetics import (
    compute_thermal_budget,
    fit_avrami_parameters,
    jmak_fraction,
    kroger_vink_brouwer_diagram,
    run_isoconversional_kinetics,
    simulate_tga_curve,
)
from oxidelab.xrd_analysis import (
    analyze_tio2_xrd,
    refine_tetragonal_lattice,
    simulate_tio2_xrd,
    spurr_myers_rutile_fraction,
)


class TestThermoKinetics(unittest.TestCase):
    def test_tga_isoconversional_recovers_activation_energy(self) -> None:
        true_ea = 165.0
        temps = np.linspace(30.0, 700.0, 320)
        rng = np.random.default_rng(7)
        curves = {}
        for beta in (5.0, 10.0, 20.0):
            curves[beta] = simulate_tga_curve(
                temps_c=temps,
                heating_rate_c_min=beta,
                ea_kj_mol=true_ea,
                pre_exp_per_min=9.0e12,
                reaction_order=1.0,
                noise_std_pct=0.02,
                rng=rng,
            )
        profile = run_isoconversional_kinetics(curves)
        self.assertLess(abs(profile.kissinger.ea_kj_mol - true_ea) / true_ea, 0.08)
        self.assertLess(abs(float(np.mean(profile.kas_ea_kj_mol)) - true_ea) / true_ea, 0.08)
        self.assertLess(abs(float(np.mean(profile.ofw_ea_kj_mol)) - true_ea) / true_ea, 0.09)
        self.assertGreater(profile.kissinger.r_squared, 0.99)

    def test_jmak_avrami_parameter_recovery(self) -> None:
        t = np.linspace(5.0, 160.0, 80)
        frac = jmak_fraction(t, temp_c=560.0, ea_kj_mol=220.0, k0_per_min=2.0e12, avrami_n=2.1)
        n_fit, _, r2 = fit_avrami_parameters(t, frac)
        self.assertAlmostEqual(n_fit, 2.1, delta=0.05)
        self.assertGreater(r2, 0.999)

    def test_kroger_vink_charge_neutrality(self) -> None:
        po2 = np.logspace(-24, 1, 50)
        diag = kroger_vink_brouwer_diagram(po2, temp_c=600.0, ov_formation_ev=3.1, acceptor_dopant_frac=0.01)
        lhs = 2.0 * diag["oxygen_vacancies_vo"] + diag["holes_p"]
        rhs = diag["electrons_n"] + diag["acceptor_dopant"]
        rel_err = np.max(np.abs(lhs - rhs) / np.maximum(rhs, 1e-30))
        self.assertLess(rel_err, 1e-5)

    def test_thermal_budget_monotonic_with_temperature(self) -> None:
        low = compute_thermal_budget(450.0, 8.0, 90.0)
        high = compute_thermal_budget(650.0, 8.0, 90.0)
        self.assertGreater(high["arrhenius_thermal_budget_s"], low["arrhenius_thermal_budget_s"])
        self.assertGreater(high["estimated_kwh_per_kg"], low["estimated_kwh_per_kg"])


class TestMetrologyAndMaterialsStudio(unittest.TestCase):
    def test_xrd_phase_and_lattice_recovery(self) -> None:
        tt = np.linspace(20.0, 70.0, 1200)
        rng = np.random.default_rng(11)
        intensity = simulate_tio2_xrd(tt, rutile_fraction=0.30, crystallite_size_nm=18.0, microstrain=0.002, noise_level=6.0, rng=rng)
        res = analyze_tio2_xrd(tt, intensity)
        self.assertAlmostEqual(res.rutile_fraction, 0.30, delta=0.06)
        self.assertAlmostEqual(res.lattice_a_a, 3.785, delta=0.02)
        self.assertAlmostEqual(res.lattice_c_a, 9.514, delta=0.06)
        self.assertGreater(len(res.peaks), 4)

    def test_spurr_myers_limits(self) -> None:
        self.assertAlmostEqual(spurr_myers_rutile_fraction(100.0, 0.0), 0.0)
        self.assertAlmostEqual(spurr_myers_rutile_fraction(0.0, 100.0), 1.0)
        self.assertAlmostEqual(spurr_myers_rutile_fraction(80.0, 80.0), 1.0 / 1.8, places=5)

    def test_tetragonal_lattice_exact(self) -> None:
        a_true, c_true = 3.785, 9.514
        hkls = [(1, 0, 1), (0, 0, 4), (2, 0, 0), (2, 1, 1)]
        ds = [1.0 / math.sqrt((h * h + k * k) / a_true**2 + (l * l) / c_true**2) for h, k, l in hkls]
        a_est, c_est = refine_tetragonal_lattice(hkls, ds)
        self.assertAlmostEqual(a_est, a_true, places=5)
        self.assertAlmostEqual(c_est, c_true, places=5)

    def test_fesem_ground_truth_recovery(self) -> None:
        rng = np.random.default_rng(19)
        img, truth = simulate_fesem_micrograph(image_size=384, nm_per_px=0.8, target_mean_diam_nm=22.0, target_std_nm=3.5, n_particles=100, rng=rng)
        res = analyze_fesem_micrograph(img, nm_per_px=0.8)
        self.assertGreater(res.n_grains, 60)
        rel_bias = abs(res.mean_diameter_nm - truth["mean_diameter_nm"]) / truth["mean_diameter_nm"]
        self.assertLess(rel_bias, 0.20)

    def test_hrtem_fft_spacing_recovery(self) -> None:
        rng = np.random.default_rng(23)
        img = simulate_hrtem_fringes(image_size=256, a_per_px=0.25, d_spacing_a=3.52, orientation_deg=29.0, noise_std=0.18, rng=rng)
        res = analyze_hrtem_fft(img, a_per_px=0.25)
        self.assertLess(res.matching_error_pct, 4.0)
        self.assertEqual(res.matched_plane, "Anatase (101)")

    def test_tauc_bandgap_recovery(self) -> None:
        wl = np.linspace(260.0, 620.0, 320)
        rng = np.random.default_rng(31)
        abs_spec = simulate_uvvis_absorbance(wl, bandgap_ev=2.95, urbach_mev=85.0, transition_type="indirect", noise_std=0.004, rng=rng)
        res = extract_tauc_bandgap(wl, abs_spec, transition_type="indirect")
        self.assertAlmostEqual(res.bandgap_ev, 2.95, delta=0.10)
        self.assertGreater(res.fit_r_squared, 0.99)

    def test_materials_studio_parsers_and_scissors(self) -> None:
        castep_txt = "Final energy, E = -12456.78 eV\nBand gap : 2.12 eV\nCurrent cell volume = 545.22 A**3\n"
        parsed_c = parse_castep_summary(castep_txt)
        self.assertAlmostEqual(parsed_c["bandgap_ev"] or 0.0, 2.12)
        self.assertAlmostEqual(parsed_c["cell_volume_a3"] or 0.0, 545.22)

        forcite_txt = "E_total = -320.5\nE_surface = -205.0\nE_polymer = -68.5\nFFV : 0.162\n"
        parsed_f = parse_forcite_summary(forcite_txt)
        self.assertAlmostEqual(parsed_f["e_adsorption_kcal_mol"] or 0.0, -47.0)
        self.assertAlmostEqual(parsed_f["ffv"] or 0.0, 0.162)

        dft = np.array([1.8, 2.0, 2.2, 2.4])
        exp = dft * 1.0 + 1.02
        sc = calibrate_dft_bandgap_scissors(dft, exp)
        self.assertAlmostEqual(sc["scissors_shift_ev"], 1.02, places=5)
        self.assertAlmostEqual(sc["r_squared"], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
