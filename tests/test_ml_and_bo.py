"""Unit tests for DoE, KernelSHAP efficiency axiom, Pareto hypervolume, and full pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from oxidelab.bayesian_opt import hypervolume_2d_max, non_dominated_mask
from oxidelab.cli import run_full_pipeline
from oxidelab.config import PipelineConfig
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

    def test_end_to_end_pipeline_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                project_root=Path(tmp),
                seed=42,
                n_literature_samples=60,
                n_lab_doe_samples=20,
                bo_budget=4,
                bo_n_seeds=2,
            )
            summary = run_full_pipeline(cfg)
            self.assertEqual(summary["data_origin"], "synthetic_mechanistic_benchmark")
            self.assertTrue((cfg.figures_dir / "07_pareto_active_learning.png").exists())
            self.assertTrue((cfg.project_root / "artifacts" / "digital_twin_report.html").exists())
            self.assertGreater(float(summary["gpr_picp_95"]), 0.70)


if __name__ == "__main__":
    unittest.main()
