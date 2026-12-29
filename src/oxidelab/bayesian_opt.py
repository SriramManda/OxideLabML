"""Closed loop multi objective Bayesian Optimization with burnout feasibility and domain checks."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, qmc
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from oxidelab.config import BIOPOLYMER_LIBRARY, PipelineConfig
from oxidelab.data_generator import evaluate_ground_truth_candidate
from oxidelab.materials_studio import compute_physics_descriptors
from oxidelab.ml_pipeline import (
    PHYSICS_DESCRIPTORS,
    PROCESSING_CATEGORICAL,
    PROCESSING_NUMERIC,
    fit_mahalanobis_domain,
    fit_multi_fidelity_gpr,
    mahalanobis_distance,
)
from oxidelab.thermo_kinetics import compute_thermal_budget, estimate_biopolymer_burnout_temp_c


@dataclass
class ActiveLearningResult:
    """Comparison of Bayesian Optimization versus Random and LHS baselines."""

    convergence_df: pd.DataFrame
    all_candidates_df: pd.DataFrame
    pareto_df: pd.DataFrame
    next_batch_df: pd.DataFrame
    final_bo_hv: float
    final_random_hv: float
    final_lhs_hv: float
    hv_gain_pct: float


def non_dominated_mask(objectives_max: np.ndarray) -> np.ndarray:
    """Identify Pareto optimal points when maximizing all columns of objectives_max."""
    n = objectives_max.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        dominates = np.all(objectives_max >= objectives_max[i], axis=1) & np.any(objectives_max > objectives_max[i], axis=1)
        if np.any(dominates):
            mask[i] = False
    return mask


def hypervolume_2d_max(points_max: np.ndarray, ref_point: Tuple[float, float] = (0.0, 0.0)) -> float:
    """Compute exact 2D dominated hypervolume relative to ref_point for maximization."""
    pts = np.asarray(points_max, dtype=float)
    valid = (pts[:, 0] > ref_point[0]) & (pts[:, 1] > ref_point[1])
    pts = pts[valid]
    if len(pts) == 0:
        return 0.0
    pareto = pts[non_dominated_mask(pts)]
    pareto = pareto[np.argsort(pareto[:, 0])]
    hv = 0.0
    prev_x = ref_point[0]
    for x_val, y_val in pareto:
        hv += (x_val - prev_x) * (y_val - ref_point[1])
        prev_x = x_val
    return float(hv)


def sample_candidate_pool(
    n_candidates: int,
    config: PipelineConfig,
    seed: int = 42,
    dopants: Optional[Sequence[str]] = None,
    biopolymers: Sequence[str] = ("none", "chitosan", "PVA", "cellulose_nc"),
) -> pd.DataFrame:
    """Generate physics enriched feasible synthesis candidates with TGA burnout metadata."""
    if dopants is None:
        dopants = ("none", "Al", "Fe", "Cu", "N") if config.material_system == "azo" else ("none", "Fe", "Nb", "Cu", "N")
    rng = np.random.default_rng(seed)
    sampler = qmc.Sobol(d=6, scramble=True, seed=seed)
    unit = sampler.random(n=n_candidates)
    b = config.bounds
    lows = np.array([b.dopant_at_pct[0], b.biopolymer_wt_pct[0], b.calcination_temp_c[0], b.ramp_rate_c_min[0], b.dwell_time_min[0], b.ph[0]])
    highs = np.array([b.dopant_at_pct[1], b.biopolymer_wt_pct[1], b.calcination_temp_c[1], b.ramp_rate_c_min[1], b.dwell_time_min[1], b.ph[1]])
    pts = qmc.scale(unit, lows, highs)

    rows: List[Dict[str, float | str | bool]] = []
    for i in range(n_candidates):
        dop = str(dopants[rng.integers(0, len(dopants))])
        bio = str(biopolymers[rng.integers(0, len(biopolymers))])
        dop_at = 0.0 if dop == "none" else float(round(max(pts[i, 0], 0.35), 3))
        bio_wt = 0.0 if bio == "none" else float(round(max(pts[i, 1], 0.65), 3))
        t_c = float(round(pts[i, 2], 1))
        ramp = float(round(pts[i, 3], 2))
        dwell = float(round(pts[i, 4], 1))
        ph = float(round(pts[i, 5], 2))
        desc = compute_physics_descriptors(config.material_system, dop, dop_at, bio, bio_wt)
        bud = compute_thermal_budget(t_c, ramp, dwell)
        bio_prof = BIOPOLYMER_LIBRARY[bio]
        burn_min = estimate_biopolymer_burnout_temp_c(bio_prof.activation_energy_kj_mol, bio_prof.decomposition_peak_c, dwell) if bio_wt > 0 else 380.0
        rows.append(
            {
                "material_system": config.material_system,
                "dopant_element": dop,
                "dopant_at_pct": dop_at,
                "biopolymer_type": bio,
                "biopolymer_wt_pct": bio_wt,
                "calcination_temp_c": t_c,
                "ramp_rate_c_min": ramp,
                "dwell_time_min": dwell,
                "ph": ph,
                **desc,
                "burnout_min_temp_c": float(burn_min),
                "burnout_feasible": bool(t_c >= burn_min),
                "thermal_budget_index": bud["thermal_budget_index"],
                "estimated_kwh_per_kg": bud["estimated_kwh_per_kg"],
            }
        )
    return pd.DataFrame(rows)


def _fit_fast_gpr(x_mat: np.ndarray, y_vec: np.ndarray, seed: int) -> GaussianProcessRegressor:
    gpr = GaussianProcessRegressor(
        kernel=ConstantKernel(1.0, (0.05, 40.0)) * Matern(length_scale=2.8, nu=2.5, length_scale_bounds=(0.3, 40.0)),
        alpha=0.04,
        normalize_y=True,
        n_restarts_optimizer=0,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gpr.fit(x_mat, y_vec)
    return gpr


def _scalarized_expected_improvement(mu: np.ndarray, sigma: np.ndarray, best_y: float, xi: float = 0.01) -> np.ndarray:
    sd = np.maximum(sigma, 1e-6)
    imp = mu - best_y - xi
    z = imp / sd
    return np.maximum(imp * norm.cdf(z) + sd * norm.pdf(z), 0.0)


def _thermal_saving_score(thermal_budget_index: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(thermal_budget_index, dtype=float)
    return np.clip((6.5 - arr) / 4.2, 0.0, 1.0)


def run_closed_loop_bo_benchmark(
    initial_lab_df: pd.DataFrame,
    config: PipelineConfig,
    literature_df: Optional[pd.DataFrame] = None,
    n_recommend: int = 5,
) -> ActiveLearningResult:
    """Simulate closed loop multi objective optimization with randomized seeds and burnout gate."""
    feat_cols = PROCESSING_NUMERIC + PHYSICS_DESCRIPTORS + PROCESSING_CATEGORICAL
    pool = sample_candidate_pool(256, config, seed=config.seed + 777)

    # Precompute reference ground truth objectives and transformed feature matrix once for speed
    ref_rng = np.random.default_rng(config.seed + 900)
    perf_true = np.zeros(len(pool))
    save_true = np.zeros(len(pool))
    for i in range(len(pool)):
        res = evaluate_ground_truth_candidate(pool.iloc[i].to_dict(), config, noise_scale=0.15, rng=ref_rng)
        perf_true[i] = res["performance_score"]
        save_true[i] = float(_thermal_saving_score(res["thermal_budget_index"]))

    pool_objs = np.column_stack([perf_true, save_true])
    burn_ok = pool["burnout_feasible"].to_numpy(dtype=bool)

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), PROCESSING_NUMERIC + PHYSICS_DESCRIPTORS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), PROCESSING_CATEGORICAL),
        ],
        remainder="drop",
    )
    all_init_x = pre.fit_transform(pd.concat([initial_lab_df[feat_cols], pool[feat_cols]], ignore_index=True))
    n_lab = len(initial_lab_df)
    x_lab_all = all_init_x[:n_lab]
    x_pool = all_init_x[n_lab:]
    lab_objs_all = np.column_stack(
        [
            initial_lab_df["performance_score"].to_numpy(dtype=float),
            _thermal_saving_score(initial_lab_df["thermal_budget_index"].to_numpy(dtype=float)),
        ]
    )

    budget = config.bo_budget
    n_seeds = config.bo_n_seeds
    bo_traces = np.zeros((n_seeds, budget + 1))
    rnd_traces = np.zeros((n_seeds, budget + 1))
    lhs_traces = np.zeros((n_seeds, budget + 1))

    for s in range(n_seeds):
        rng = np.random.default_rng(config.seed + 37 * s)
        # Randomize starting lab subset per seed for honest non degenerate uncertainty bands
        init_idx = rng.choice(n_lab, size=min(10, n_lab), replace=False)
        x_obs = x_lab_all[init_idx].copy()
        bo_obs_objs = lab_objs_all[init_idx].copy()
        rnd_objs = bo_obs_objs.copy()
        lhs_objs = bo_obs_objs.copy()

        order_rnd = rng.permutation(len(pool))[:budget]
        offset = int(rng.integers(0, 17))
        order_lhs = (np.linspace(0, len(pool) - 1, budget, dtype=int) + offset) % len(pool)
        chosen_mask = np.zeros(len(pool), dtype=bool)

        bo_traces[s, 0] = hypervolume_2d_max(bo_obs_objs)
        rnd_traces[s, 0] = hypervolume_2d_max(rnd_objs)
        lhs_traces[s, 0] = hypervolume_2d_max(lhs_objs)

        for step in range(1, budget + 1):
            w_perf = float(rng.uniform(0.40, 0.85))
            w_save = 1.0 - w_perf

            rnd_objs = np.vstack([rnd_objs, pool_objs[order_rnd[step - 1]]])
            lhs_objs = np.vstack([lhs_objs, pool_objs[order_lhs[step - 1]]])
            rnd_traces[s, step] = hypervolume_2d_max(rnd_objs)
            lhs_traces[s, step] = hypervolume_2d_max(lhs_objs)

            scalar_y = w_perf * bo_obs_objs[:, 0] + w_save * bo_obs_objs[:, 1]
            gpr = _fit_fast_gpr(x_obs, scalar_y, seed=config.seed + step + s * 100)
            mu_all, sd_all = gpr.predict(x_pool, return_std=True)
            ei = _scalarized_expected_improvement(mu_all, sd_all, float(np.max(scalar_y)), xi=0.008)
            # Enforce burnout feasibility gate and exclude already evaluated recipes
            ei[~burn_ok] = -1.0
            ei[chosen_mask] = -1.0
            pick = int(np.argmax(ei))
            chosen_mask[pick] = True

            x_obs = np.vstack([x_obs, x_pool[pick : pick + 1]])
            bo_obs_objs = np.vstack([bo_obs_objs, pool_objs[pick]])
            bo_traces[s, step] = hypervolume_2d_max(bo_obs_objs)

    iters = np.arange(budget + 1)
    conv_df = pd.DataFrame(
        {
            "iteration": iters,
            "bo_hv_mean": bo_traces.mean(axis=0),
            "bo_hv_std": bo_traces.std(axis=0),
            "random_hv_mean": rnd_traces.mean(axis=0),
            "random_hv_std": rnd_traces.std(axis=0),
            "lhs_hv_mean": lhs_traces.mean(axis=0),
            "lhs_hv_std": lhs_traces.std(axis=0),
        }
    )

    # Recommendation surrogate uses heteroscedastic multi fidelity cohort when provided
    if literature_df is not None and len(literature_df) > 0:
        full_perf_gpr: Pipeline = fit_multi_fidelity_gpr(literature_df, initial_lab_df, "performance_score", seed=config.seed, n_restarts=1)
        center, inv_cov, thresh95 = fit_mahalanobis_domain(
            pd.concat([literature_df[PROCESSING_NUMERIC], initial_lab_df[PROCESSING_NUMERIC]], ignore_index=True).to_numpy(dtype=float)
        )
    else:
        pre_rec = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), PROCESSING_NUMERIC + PHYSICS_DESCRIPTORS),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), PROCESSING_CATEGORICAL),
            ],
            remainder="drop",
        )
        gpr_rec = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (0.05, 40.0)) * Matern(length_scale=2.5, nu=2.5, length_scale_bounds=(0.3, 40.0)),
            alpha=0.04,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=config.seed,
        )
        full_perf_gpr = Pipeline([("pre", pre_rec), ("gpr", gpr_rec)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            full_perf_gpr.fit(initial_lab_df[feat_cols], initial_lab_df["performance_score"].to_numpy(dtype=float))
        center, inv_cov, thresh95 = fit_mahalanobis_domain(initial_lab_df[PROCESSING_NUMERIC].to_numpy(dtype=float))

    rec_pool = sample_candidate_pool(512, config, seed=config.seed + 1234)
    mu_p, sd_p = full_perf_gpr.predict(rec_pool[feat_cols], return_std=True)
    save_s = _thermal_saving_score(rec_pool["thermal_budget_index"].to_numpy(dtype=float))
    m_dist = mahalanobis_distance(rec_pool[PROCESSING_NUMERIC].to_numpy(dtype=float), center, inv_cov)
    in_dom = m_dist <= max(thresh95 * 1.15, 1e-6)
    ucb_score = 0.68 * (mu_p + 0.5 * sd_p) + 0.32 * save_s

    rec_df = rec_pool.copy()
    rec_df["pred_performance_mean"] = mu_p
    rec_df["pred_performance_std"] = sd_p
    rec_df["thermal_saving_score"] = save_s
    rec_df["mahalanobis_dist"] = m_dist
    rec_df["in_domain_95"] = in_dom
    rec_df["ucb_acquisition"] = np.where(rec_df["burnout_feasible"] & in_dom, ucb_score, -1.0)
    rec_df["is_pareto_optimal"] = False

    feas_idx = rec_df.index[rec_df["burnout_feasible"]].to_numpy()
    if len(feas_idx) > 0:
        feas_objs = np.column_stack([mu_p[feas_idx], save_s[feas_idx]])
        rec_df.loc[feas_idx[non_dominated_mask(feas_objs)], "is_pareto_optimal"] = True

    baseline_kwh = float(initial_lab_df["estimated_kwh_per_kg"].mean())
    rec_df["energy_savings_vs_mean_pct"] = (baseline_kwh - rec_df["estimated_kwh_per_kg"]) / max(baseline_kwh, 1e-6) * 100.0

    pareto_df = rec_df[rec_df["is_pareto_optimal"]].sort_values("pred_performance_mean", ascending=False).reset_index(drop=True)
    next_batch_df = rec_df[rec_df["burnout_feasible"] & rec_df["in_domain_95"]].sort_values("ucb_acquisition", ascending=False).head(n_recommend).reset_index(drop=True)

    final_bo = float(conv_df["bo_hv_mean"].iloc[-1])
    final_rnd = float(conv_df["random_hv_mean"].iloc[-1])
    final_lhs = float(conv_df["lhs_hv_mean"].iloc[-1])
    hv_gain = (final_bo - max(final_rnd, final_lhs)) / max(max(final_rnd, final_lhs), 1e-6) * 100.0

    return ActiveLearningResult(
        convergence_df=conv_df,
        all_candidates_df=rec_df,
        pareto_df=pareto_df,
        next_batch_df=next_batch_df,
        final_bo_hv=final_bo,
        final_random_hv=final_rnd,
        final_lhs_hv=final_lhs,
        hv_gain_pct=float(hv_gain),
    )
