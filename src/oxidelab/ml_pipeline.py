"""Physics informed machine learning, heteroscedastic multi fidelity GPR, and KernelSHAP."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except Exception:
    LGBMRegressor = None

try:
    from catboost import CatBoostRegressor
except Exception:
    CatBoostRegressor = None


PROCESSING_NUMERIC = [
    "dopant_at_pct",
    "biopolymer_wt_pct",
    "calcination_temp_c",
    "ramp_rate_c_min",
    "dwell_time_min",
    "ph",
]
PROCESSING_CATEGORICAL = ["dopant_element", "biopolymer_type"]

PHYSICS_DESCRIPTORS = [
    "ionic_radius_mismatch_pct",
    "electronegativity_diff",
    "dft_bandgap_ev",
    "dft_dopant_eform_ev",
    "dft_ov_eform_ev",
    "dft_lattice_strain_pct",
    "md_adsorption_kcal_mol",
    "md_ffv",
    "md_interaction_radius_a",
    "grain_drag_factor",
    "pore_pinning_index",
    "thermal_budget_index",
]


@dataclass
class UncertaintyMetrics:
    """Calibration diagnostics for probabilistic GPR predictions."""

    rmse: float
    mae: float
    r2: float
    picp_95: float
    nlpd: float
    mean_std: float


@dataclass
class ShapExplanation:
    """KernelSHAP style local and global feature attributions."""

    feature_names: List[str]
    base_value: float
    shap_values: np.ndarray
    feature_matrix: np.ndarray
    mean_abs_importance: Dict[str, float]


@dataclass
class MLBenchmarkSummary:
    """Complete ablation table, uncertainty diagnostics, and fitted surrogate models."""

    ablation_df: pd.DataFrame
    target_column: str
    gpr_parity_y_true: np.ndarray
    gpr_parity_y_pred: np.ndarray
    gpr_parity_y_std: np.ndarray
    uncertainty_metrics: UncertaintyMetrics
    shap_explanation: ShapExplanation
    fitted_gpr_pipeline: Pipeline
    mahalanobis_center: np.ndarray
    mahalanobis_inv_cov: np.ndarray
    mahalanobis_threshold_95: float


def _build_preprocessor(num_cols: Sequence[str], cat_cols: Sequence[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                list(num_cols),
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                list(cat_cols),
            ),
        ],
        remainder="drop",
    )


def _model_registry(seed: int = 42) -> Dict[str, object]:
    models: Dict[str, object] = {
        "Ridge": Ridge(alpha=2.0),
        "SVR_RBF": SVR(C=3.0, epsilon=0.015),
        "RandomForest": RandomForestRegressor(n_estimators=180, max_depth=10, random_state=seed, n_jobs=1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=140, learning_rate=0.06, max_depth=3, random_state=seed),
        "GPR_Matern": GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (0.05, 50.0)) * Matern(length_scale=2.5, nu=2.5, length_scale_bounds=(0.25, 40.0)),
            alpha=0.08,
            normalize_y=True,
            n_restarts_optimizer=1,
            random_state=seed,
        ),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.055,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    if LGBMRegressor is not None:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=160,
            num_leaves=12,
            min_child_samples=5,
            learning_rate=0.055,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    if CatBoostRegressor is not None:
        models["CatBoost"] = CatBoostRegressor(
            iterations=180,
            depth=5,
            learning_rate=0.06,
            random_seed=seed,
            verbose=0,
            thread_count=1,
            allow_writing_files=False,
        )
    return models


def fit_multi_fidelity_gpr(
    literature_df: pd.DataFrame,
    lab_df: pd.DataFrame,
    target_column: str,
    seed: int = 42,
    lit_alpha: float = 0.22,
    lab_alpha: float = 0.035,
    n_restarts: int = 1,
) -> Pipeline:
    """Fit a heteroscedastic multi fidelity GPR assigning higher noise variance to literature priors."""
    feat_num = PROCESSING_NUMERIC + PHYSICS_DESCRIPTORS
    feat_cat = PROCESSING_CATEGORICAL
    all_feat = feat_num + feat_cat
    combined = pd.concat([literature_df, lab_df], ignore_index=True)
    alpha_vec = np.concatenate([np.full(len(literature_df), lit_alpha), np.full(len(lab_df), lab_alpha)])

    pre = _build_preprocessor(feat_num, feat_cat)
    x_mat = pre.fit_transform(combined[all_feat])
    y_vec = combined[target_column].to_numpy(dtype=float)

    gpr = GaussianProcessRegressor(
        kernel=ConstantKernel(1.0, (0.05, 50.0)) * Matern(length_scale=2.5, nu=2.5, length_scale_bounds=(0.25, 40.0)),
        alpha=alpha_vec,
        normalize_y=True,
        n_restarts_optimizer=n_restarts,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gpr.fit(x_mat, y_vec)
    return Pipeline([("pre", pre), ("gpr", gpr)])


def compute_kernel_shap(
    predict_fn,
    x_background: np.ndarray,
    x_explain: np.ndarray,
    feature_names: Sequence[str],
    n_coalitions: int = 128,
    seed: int = 42,
) -> ShapExplanation:
    """Weighted linear regression KernelSHAP estimator enforcing the efficiency axiom.

    Guarantees sum_j(phi_j) + base_value == predict_fn(x_i) for every explained row.
    """
    rng = np.random.default_rng(seed)
    m_feat = x_explain.shape[1]
    bg_ref = np.mean(x_background, axis=0)
    base_val = float(np.mean(predict_fn(x_background)))

    masks = np.zeros((n_coalitions + 2, m_feat), dtype=float)
    masks[1, :] = 1.0
    weights = np.zeros(n_coalitions + 2, dtype=float)
    weights[0] = 1e6
    weights[1] = 1e6

    for k in range(2, n_coalitions + 2):
        s = int(rng.integers(1, max(2, m_feat)))
        chosen = rng.choice(m_feat, size=s, replace=False)
        masks[k, chosen] = 1.0
        weights[k] = (m_feat - 1.0) / max(s * (m_feat - s), 1.0)

    shap_out = np.zeros_like(x_explain, dtype=float)
    w_sqrt = np.sqrt(weights)
    design_w = masks * w_sqrt[:, None]
    a_mat = design_w.T @ design_w + 1e-6 * np.eye(m_feat)

    for i in range(x_explain.shape[0]):
        xi = x_explain[i]
        synth = np.where(masks > 0.5, xi[None, :], bg_ref[None, :])
        fx = np.asarray(predict_fn(synth), dtype=float)
        y_centered = fx - base_val
        b_vec = design_w.T @ (y_centered * w_sqrt)
        phi = np.linalg.solve(a_mat, b_vec)
        target_sum = float(fx[1] - base_val)
        phi = phi + (target_sum - float(np.sum(phi))) / m_feat
        shap_out[i, :] = phi

    mean_abs = {str(name): float(np.mean(np.abs(shap_out[:, j]))) for j, name in enumerate(feature_names)}
    mean_abs = dict(sorted(mean_abs.items(), key=lambda kv: kv[1], reverse=True))
    return ShapExplanation(
        feature_names=list(feature_names),
        base_value=base_val,
        shap_values=shap_out,
        feature_matrix=x_explain,
        mean_abs_importance=mean_abs,
    )


def fit_mahalanobis_domain(x_num: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit applicability domain covariance statistics on numeric design points."""
    center = np.mean(x_num, axis=0)
    cov = np.cov(x_num, rowvar=False) + 1e-4 * np.eye(x_num.shape[1])
    inv_cov = np.linalg.pinv(cov)
    diffs = x_num - center
    dists = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diffs, inv_cov, diffs), 0.0))
    threshold = float(np.percentile(dists, 95))
    return center, inv_cov, threshold


def mahalanobis_distance(x_num: np.ndarray, center: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    diffs = x_num - center
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diffs, inv_cov, diffs), 0.0))


def run_ml_ablation_benchmark(
    literature_df: pd.DataFrame,
    lab_doe_df: pd.DataFrame,
    target_column: str = "performance_score",
    seed: int = 42,
    n_splits: int = 5,
    n_repeats: int = 3,
) -> MLBenchmarkSummary:
    """Compare Processing Only, Physics Informed, and Multi Fidelity regimes via RepeatedKFold."""
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits = list(rkf.split(lab_doe_df))
    models = _model_registry(seed=seed)

    regimes = [
        ("Processing_Only", PROCESSING_NUMERIC, PROCESSING_CATEGORICAL, False),
        ("Physics_Informed", PROCESSING_NUMERIC + PHYSICS_DESCRIPTORS, PROCESSING_CATEGORICAL, False),
        ("Multi_Fidelity_Physics", PROCESSING_NUMERIC + PHYSICS_DESCRIPTORS, PROCESSING_CATEGORICAL, True),
    ]

    y_lab = lab_doe_df[target_column].to_numpy(dtype=float)
    ablation_rows: List[Dict[str, float | str]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for regime_name, num_cols, cat_cols, use_lit_prior in regimes:
            all_cols = list(num_cols) + list(cat_cols)
            for model_name, base_model in models.items():
                rep_rmses: List[float] = []
                rep_maes: List[float] = []
                rep_r2s: List[float] = []

                for rep in range(n_repeats):
                    oof_pred = np.zeros(len(lab_doe_df), dtype=float)
                    for k_i in range(n_splits):
                        train_idx, val_idx = splits[rep * n_splits + k_i]
                        x_tr_lab = lab_doe_df.iloc[train_idx][all_cols]
                        y_tr_lab = y_lab[train_idx]
                        x_va = lab_doe_df.iloc[val_idx][all_cols]

                        pre = _build_preprocessor(num_cols, cat_cols)
                        est = clone(base_model)
                        if use_lit_prior:
                            x_tr_all = pd.concat([literature_df[all_cols], x_tr_lab], ignore_index=True)
                            y_tr_all = np.concatenate([literature_df[target_column].to_numpy(dtype=float), y_tr_lab])
                            x_tr_mat = pre.fit_transform(x_tr_all)
                            if isinstance(est, GaussianProcessRegressor):
                                # True heteroscedastic multi fidelity noise allocation
                                alpha_vec = np.concatenate([np.full(len(literature_df), 0.22), np.full(len(x_tr_lab), 0.035)])
                                est.set_params(alpha=alpha_vec, n_restarts_optimizer=0)
                                est.fit(x_tr_mat, y_tr_all)
                            else:
                                weights = np.concatenate([np.full(len(literature_df), 0.40), np.full(len(x_tr_lab), 2.4)])
                                est.fit(x_tr_mat, y_tr_all, sample_weight=weights)
                        else:
                            x_tr_mat = pre.fit_transform(x_tr_lab)
                            est.fit(x_tr_mat, y_tr_lab)
                        oof_pred[val_idx] = est.predict(pre.transform(x_va))

                    rep_rmses.append(float(np.sqrt(mean_squared_error(y_lab, oof_pred))))
                    rep_maes.append(float(mean_absolute_error(y_lab, oof_pred)))
                    rep_r2s.append(float(r2_score(y_lab, oof_pred)))

                ablation_rows.append(
                    {
                        "regime": regime_name,
                        "model": model_name,
                        "rmse": float(np.mean(rep_rmses)),
                        "rmse_std": float(np.std(rep_rmses)),
                        "mae": float(np.mean(rep_maes)),
                        "r2": float(np.mean(rep_r2s)),
                        "n_features": len(all_cols),
                    }
                )

    ablation_df = pd.DataFrame(ablation_rows).sort_values("rmse").reset_index(drop=True)

    # First repeat OOF predictions from heteroscedastic multi fidelity GPR for calibration diagnostics
    feat_num = PROCESSING_NUMERIC + PHYSICS_DESCRIPTORS
    feat_cat = PROCESSING_CATEGORICAL
    all_feat = feat_num + feat_cat
    gpr_oof_mean = np.zeros(len(lab_doe_df), dtype=float)
    gpr_oof_std = np.zeros(len(lab_doe_df), dtype=float)
    for k_i in range(n_splits):
        train_idx, val_idx = splits[k_i]
        pipe = fit_multi_fidelity_gpr(
            literature_df=literature_df,
            lab_df=lab_doe_df.iloc[train_idx],
            target_column=target_column,
            seed=seed + k_i,
            n_restarts=0,
        )
        mu, sd = pipe.predict(lab_doe_df.iloc[val_idx][all_feat], return_std=True)
        gpr_oof_mean[val_idx] = mu
        gpr_oof_std[val_idx] = np.maximum(sd, 1e-4)

    lower = gpr_oof_mean - 1.96 * gpr_oof_std
    upper = gpr_oof_mean + 1.96 * gpr_oof_std
    picp_95 = float(np.mean((y_lab >= lower) & (y_lab <= upper)))
    nlpd = float(
        np.mean(0.5 * np.log(2.0 * np.pi * (gpr_oof_std ** 2)) + ((y_lab - gpr_oof_mean) ** 2) / (2.0 * (gpr_oof_std ** 2)))
    )
    unc_metrics = UncertaintyMetrics(
        rmse=float(np.sqrt(mean_squared_error(y_lab, gpr_oof_mean))),
        mae=float(mean_absolute_error(y_lab, gpr_oof_mean)),
        r2=float(r2_score(y_lab, gpr_oof_mean)),
        picp_95=picp_95,
        nlpd=nlpd,
        mean_std=float(np.mean(gpr_oof_std)),
    )

    final_pipe = fit_multi_fidelity_gpr(
        literature_df=literature_df,
        lab_df=lab_doe_df,
        target_column=target_column,
        seed=seed,
        n_restarts=1,
    )

    # Explain key physical and processing features with KernelSHAP
    combined_df = pd.concat([literature_df, lab_doe_df], ignore_index=True)
    explain_cols = [
        "calcination_temp_c",
        "dopant_at_pct",
        "biopolymer_wt_pct",
        "ramp_rate_c_min",
        "dwell_time_min",
        "dft_ov_eform_ev",
        "dft_bandgap_ev",
        "md_adsorption_kcal_mol",
        "pore_pinning_index",
        "thermal_budget_index",
    ]
    shap_model = RandomForestRegressor(n_estimators=180, max_depth=10, random_state=seed, n_jobs=1)
    x_num_all = combined_df[explain_cols].to_numpy(dtype=float)
    y_all = combined_df[target_column].to_numpy(dtype=float)
    shap_model.fit(x_num_all, y_all)
    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(x_num_all), size=min(40, len(x_num_all)), replace=False)
    ex_idx = rng.choice(len(x_num_all), size=min(28, len(x_num_all)), replace=False)
    shap_res = compute_kernel_shap(
        predict_fn=shap_model.predict,
        x_background=x_num_all[bg_idx],
        x_explain=x_num_all[ex_idx],
        feature_names=explain_cols,
        n_coalitions=110,
        seed=seed,
    )

    center, inv_cov, thresh95 = fit_mahalanobis_domain(lab_doe_df[PROCESSING_NUMERIC].to_numpy(dtype=float))

    return MLBenchmarkSummary(
        ablation_df=ablation_df,
        target_column=target_column,
        gpr_parity_y_true=y_lab,
        gpr_parity_y_pred=gpr_oof_mean,
        gpr_parity_y_std=gpr_oof_std,
        uncertainty_metrics=unc_metrics,
        shap_explanation=shap_res,
        fitted_gpr_pipeline=final_pipe,
        mahalanobis_center=center,
        mahalanobis_inv_cov=inv_cov,
        mahalanobis_threshold_95=thresh95,
    )
