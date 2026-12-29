"""Unit tests for DoE, KernelSHAP, Pareto hypervolume, burnout gate, HTML escaping, and pipelines."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from oxidelab.bayesian_opt import hypervolume_2d_max, non_dominated_mask
from oxidelab.cli import run_full_pipeline
from oxidelab.config import PipelineConfig
from oxidelab.dashboard import export_interactive_digital_twin_html
from oxidelab.doe import calculate_precursor_masses_g, generate_lhs_doe_plan
from oxidelab.ml_pipeline import compute_kernel_shap


class TestMLAndOptimization(unittest.TestCase):
    def test_kernel_shap_efficiency_axiom(self) -> None:
        rng = np.random.default_rng(42)
        x_bg = rng.normal(size=(30, 5))
        x_ex = rng.normal(size=(6, 5))
        weights = np.array([2.5, -1.2, 0.8, 3.1, -0.4])

        def linear_model(x: np.ndarray) -> np.ndarray:
            return x @ weights + 1.5

        shap = compute_kernel_shap(
            predict_fn=linear_model,
            x_background=x_bg,
            x_explain=x_ex,
            feature_names=[f"f{i}" for i in range(5)],
            n_coalitions=64,
            seed=42,
        )
        preds = linear_model(x_ex)
        reconstructed = shap.base_value + np.sum(shap.shap_values, axis=1)
        np.testing.assert_allclose(reconstructed, preds, atol=1e-6)

    def test_pareto_and_hypervolume_exact(self) -> None:
        pts = np.array([[0.2, 0.9], [0.5, 0.7], [0.8, 0.3], [0.3, 0.4]])
        mask = non_dominated_mask(pts)
        np.testing.assert_array_equal(mask, np.array([True, True, True, False]))
        hv = hypervolume_2d_max(pts, ref_point=(0.0, 0.0))
        expected = 0.2 * 0.9 + (0.5 - 0.2) * 0.7 + (0.8 - 0.5) * 0.3
        self.assertAlmostEqual(hv, expected, places=8)

    def test_doe_and_stoichiometry(self) -> None:
        df = generate_lhs_doe_plan(n_samples=16, material_system="tio2", seed=42, include_replicates=2)
        self.assertEqual(len(df), 18)
        self.assertTrue((df["calcination_temp_c"] >= 380.0).all())
        self.assertTrue((df["calcination_temp_c"] <= 760.0).all())
        stoich = calculate_precursor_masses_g("tio2", "Nb", 2.0, 5.0, target_oxide_mass_g=2.0)
        self.assertGreater(stoich["host_precursor_g"], 5.0)
        self.assertGreater(stoich["dopant_precursor_g"], 0.0)
        self.assertAlmostEqual(stoich["biopolymer_g"], 0.1, places=4)

    def test_html_dashboard_escapes_untrusted_text(self) -> None:
        # Regression check for B9: untrusted cell strings must be HTML escaped
        with tempfile.TemporaryDirectory() as tmp:
            nb = pd.DataFrame(
                [
                    {
                        "dopant_element": "<script>alert(1)</script>",
                        "dopant_at_pct": 1.0,
                        "biopolymer_type": "chitosan",
                        "biopolymer_wt_pct": 5.0,
                        "calcination_temp_c": 520.0,
                        "ramp_rate_c_min": 8.0,
                        "dwell_time_min": 90.0,
                        "pred_performance_mean": 0.75,
                        "pred_performance_std": 0.08,
                        "estimated_kwh_per_kg": 42.0,
                        "energy_savings_vs_mean_pct": 35.0,
                    }
                ]
            )
            ab = pd.DataFrame([{"regime": "Multi_Fidelity_Physics", "model": "GPR_Matern", "rmse": 0.09, "mae": 0.07, "r2": 0.75}])
            out = export_interactive_digital_twin_html(Path(tmp) / "twin.html", {"material_system": "tio2"}, nb, ab)
            txt = out.read_text(encoding="utf-8")
            self.assertNotIn("<script>alert(1)</script>", txt)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", txt)

    def test_end_to_end_tio2_and_azo_smoke(self) -> None:
        for sys_key in ("tio2", "azo"):
            with tempfile.TemporaryDirectory() as tmp:
                cfg = PipelineConfig(
                    project_root=Path(tmp),
                    material_system=sys_key,
                    seed=42,
                    n_literature_samples=60,
                    n_lab_doe_samples=20,
                    bo_budget=4,
                    bo_n_seeds=2,
                )
                summary = run_full_pipeline(cfg)
                self.assertEqual(summary["data_origin"], "synthetic_mechanistic_benchmark")
                self.assertEqual(summary["material_system"], sys_key)
                self.assertTrue((cfg.figures_dir / "07_pareto_active_learning.png").exists())
                rec = pd.read_csv(cfg.reports_dir / "recommended_next_batch.csv")
                # Regression check for B7: every recommendation passes burnout feasibility
                if len(rec) > 0:
                    self.assertTrue(rec["burnout_feasible"].all())


if __name__ == "__main__":
    unittest.main()
