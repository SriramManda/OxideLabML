"""Publication quality Matplotlib figure generator for OxideLabML outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oxidelab.bayesian_opt import ActiveLearningResult
from oxidelab.microscopy_cv import FESEMMetrologyResult, HRTEMFringeResult
from oxidelab.ml_pipeline import MLBenchmarkSummary
from oxidelab.optical_electrical import TaucResult
from oxidelab.thermo_kinetics import (
    IsoconversionalProfile,
    compute_ttt_curves,
    jmak_fraction,
    kroger_vink_brouwer_diagram,
)
from oxidelab.xrd_analysis import XRDAnalysisResult

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D95F02",
    "purple": "#7570B3",
    "slate": "#4E5D6C",
    "gold": "#C69214",
    "crimson": "#B2182B",
    "light_bg": "#F7F9FB",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": PALETTE["light_bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "savefig.dpi": 240,
            "savefig.bbox": "tight",
        }
    )


def plot_tga_kinetics(
    tga_curves: Dict[float, Dict[str, np.ndarray]],
    iso: IsoconversionalProfile,
    out_path: Path,
) -> Path:
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["coral"]]

    for (beta, data), c in zip(sorted(tga_curves.items()), colors):
        axes[0].plot(data["temp_c"], data["mass_pct"], lw=2.0, color=c, label=f"{beta:.0f} °C/min")
        axes[1].plot(data["temp_c"], -data["dtg_pct_per_c"], lw=1.8, color=c, label=f"{beta:.0f} °C/min")

    axes[0].set_title("A. Multi Rate TGA Mass Loss")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Remaining Mass (%)")
    axes[0].legend()

    axes[1].set_title("B. Derivative Thermogravimetry (DTG)")
    axes[1].set_xlabel("Temperature (°C)")
    axes[1].set_ylabel("Loss Rate (%/°C)")
    axes[1].legend()

    axes[2].plot(iso.alpha_grid, iso.ofw_ea_kj_mol, "o-", color=PALETTE["navy"], lw=1.8, ms=4.5, label="OFW")
    axes[2].plot(iso.alpha_grid, iso.kas_ea_kj_mol, "s--", color=PALETTE["teal"], lw=1.8, ms=4.5, label="KAS")
    axes[2].plot(iso.alpha_grid, iso.friedman_ea_kj_mol, "^:", color=PALETTE["coral"], lw=1.8, ms=4.5, label="Friedman")
    axes[2].axhline(iso.kissinger.ea_kj_mol, color=PALETTE["purple"], lw=1.6, ls="-.", label=f"Kissinger ({iso.kissinger.ea_kj_mol:.1f})")
    axes[2].set_title("C. Isoconversional Activation Energy")
    axes[2].set_xlabel("Conversion α")
    axes[2].set_ylabel("Ea (kJ/mol)")
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Thermogravimetric Decomposition Kinetics of Biopolymer Oxide Precursor", fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_jmak_and_ttt(out_path: Path) -> Path:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    t_min = np.linspace(0.5, 240.0, 240)
    for temp_c, color in zip([480, 520, 560, 600, 640], [PALETTE["navy"], PALETTE["teal"], PALETTE["gold"], PALETTE["coral"], PALETTE["crimson"]]):
        frac = jmak_fraction(t_min, temp_c, ea_kj_mol=235.0, k0_per_min=2.4e13, avrami_n=1.85)
        axes[0].plot(t_min, frac * 100.0, lw=2.0, color=color, label=f"{temp_c} °C")
    axes[0].set_title("A. Isothermal JMAK Anatase to Rutile Kinetics")
    axes[0].set_xlabel("Annealing Dwell Time (min)")
    axes[0].set_ylabel("Rutile Transformed (%)")
    axes[0].legend(title="Temperature")

    temps = np.linspace(430.0, 740.0, 120)
    ttt = compute_ttt_curves(temps, ea_kj_mol=235.0, k0_per_min=2.4e13, avrami_n=1.85, fractions=(0.01, 0.50, 0.99))
    axes[1].semilogx(np.clip(ttt[0.01], 0.1, 1e5), temps, lw=2.2, color=PALETTE["teal"], label="1% transformed")
    axes[1].semilogx(np.clip(ttt[0.50], 0.1, 1e5), temps, lw=2.2, color=PALETTE["gold"], label="50% transformed")
    axes[1].semilogx(np.clip(ttt[0.99], 0.1, 1e5), temps, lw=2.2, color=PALETTE["crimson"], label="99% transformed")
    axes[1].axhspan(450, 560, color=PALETTE["teal"], alpha=0.10, label="Low thermal budget anatase window")
    axes[1].set_xlim(0.5, 5e3)
    axes[1].set_title("B. Phase Transformation TTT Map")
    axes[1].set_xlabel("Time (min, log scale)")
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Phase Transformation Thermodynamics and Kinetics Map", fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_xrd_and_tauc(xrd: XRDAnalysisResult, tauc: TaucResult, out_path: Path) -> Path:
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    axes[0].plot(xrd.two_theta_deg, xrd.intensity_corr, color=PALETTE["slate"], lw=1.0, alpha=0.8, label="Corrected data")
    axes[0].plot(xrd.two_theta_deg, xrd.intensity_fit, color=PALETTE["coral"], lw=1.6, label="Pseudo Voigt fit")
    for p in xrd.peaks[:5]:
        axes[0].annotate(p.label, (p.center_2theta_deg, p.amplitude), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.5, color=PALETTE["navy"])
    axes[0].set_title(f"A. XRD Fit (Rutile {xrd.rutile_fraction * 100:.1f}%)")
    axes[0].set_xlabel("2θ (deg)")
    axes[0].set_ylabel("Intensity (counts)")
    axes[0].legend(fontsize=8.5)

    # Williamson Hall scatter for primary phase reflections
    wh_x, wh_y = [], []
    prefix = "W(" if xrd.material_system == "azo" else "A("
    for p in xrd.peaks:
        if p.label.startswith(prefix):
            th = np.deg2rad(p.center_2theta_deg / 2.0)
            beta_corr = np.deg2rad(np.sqrt(max(p.fwhm_deg ** 2 - 0.08 ** 2, 1e-5)))
            wh_x.append(4.0 * np.sin(th))
            wh_y.append(beta_corr * np.cos(th))
    if len(wh_x) >= 2:
        wh_x_arr = np.asarray(wh_x)
        wh_y_arr = np.asarray(wh_y)
        axes[1].scatter(wh_x_arr, wh_y_arr * 1000, s=55, color=PALETTE["teal"], zorder=4, label="Primary reflections")
        xs = np.linspace(wh_x_arr.min() * 0.9, wh_x_arr.max() * 1.1, 40)
        slope = xrd.wh_microstrain
        intercept = (0.90 * 0.15406) / max(xrd.wh_crystallite_size_nm, 1.0)
        axes[1].plot(xs, (intercept + slope * xs) * 1000, "--", color=PALETTE["navy"], lw=1.8, label=f"D={xrd.wh_crystallite_size_nm:.1f} nm, ε={xrd.wh_microstrain:.4f}")
    axes[1].set_title("B. Williamson Hall UDM Plot")
    axes[1].set_xlabel("4 sin(θ)")
    axes[1].set_ylabel("β cos(θ) (mrad)")
    axes[1].legend(fontsize=8.5)

    axes[2].plot(tauc.photon_energy_ev, tauc.tauc_y, color=PALETTE["navy"], lw=2.0, label="Tauc curve")
    eg_line_x = np.linspace(max(tauc.bandgap_ev - 0.05, tauc.photon_energy_ev.min()), tauc.bandgap_ev + 0.55, 50)
    eg_line_y = tauc.fit_slope * eg_line_x + tauc.fit_intercept
    axes[2].plot(eg_line_x, np.maximum(eg_line_y, 0.0), "--", color=PALETTE["coral"], lw=1.8, label=f"Eg = {tauc.bandgap_ev:.2f} eV")
    axes[2].set_title(f"C. Optical Tauc Plot (Eu={tauc.urbach_energy_mev:.0f} meV)")
    axes[2].set_xlabel("Photon Energy hν (eV)")
    tauc_ylabel = "(α hν)^2 (a.u.)" if tauc.transition_type == "direct" else "(α hν)^0.5 (a.u.)"
    axes[2].set_ylabel(tauc_ylabel)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("X Ray Diffraction Microstructure and Optical Band Gap Metrology", fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_microscopy_cv(sem: FESEMMetrologyResult, tem: HRTEMFringeResult, out_path: Path) -> Path:
    _apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.0), gridspec_kw={"hspace": 0.34, "wspace": 0.28})

    axes[0, 0].imshow(sem.image_gray, cmap="gray")
    axes[0, 0].set_title("A. Raw Calibrated FESEM")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(sem.label_map, cmap="turbo")
    axes[0, 1].set_title(f"B. Watershed Segmentation (n={sem.n_grains})")
    axes[0, 1].axis("off")

    axes[0, 2].hist(sem.diameters_nm, bins=16, color=PALETTE["teal"], edgecolor="white", alpha=0.9)
    axes[0, 2].axvline(sem.d50_nm, color=PALETTE["coral"], lw=2.0, ls="--", label=f"D50 = {sem.d50_nm:.1f} nm")
    axes[0, 2].set_title(f"C. Grain Distribution (Porosity {sem.porosity_pct:.1f}%)")
    axes[0, 2].set_xlabel("Equivalent Diameter (nm)")
    axes[0, 2].set_ylabel("Count")
    axes[0, 2].legend()

    axes[1, 0].imshow(tem.image_gray, cmap="gray")
    axes[1, 0].set_title("D. HRTEM Lattice Fringes")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(tem.fft_log_power, cmap="inferno")
    axes[1, 1].set_title("E. 2D FFT Power Spectrum")
    axes[1, 1].axis("off")

    axes[1, 2].plot(tem.radial_q_inv_a, tem.radial_power, color=PALETTE["navy"], lw=2.0)
    q_dom = 1.0 / max(tem.dominant_d_spacing_a, 1e-6)
    axes[1, 2].axvline(q_dom, color=PALETTE["crimson"], lw=1.8, ls="--", label=f"d = {tem.dominant_d_spacing_a:.3f} Å\n{tem.matched_plane}")
    axes[1, 2].set_title("F. Radial FFT Peak Matching")
    axes[1, 2].set_xlabel("Spatial Frequency q (1/Å)")
    axes[1, 2].set_ylabel("Mean Power")
    axes[1, 2].legend(fontsize=8.5)

    fig.suptitle("Automated FESEM Grain Metrology and HRTEM FFT Lattice Extraction", fontweight="bold", y=1.01)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_ml_ablation_and_parity(ml: MLBenchmarkSummary, out_path: Path) -> Path:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Grouped bar comparison across mean RMSE per regime and model with repeat std error bars
    pivot = ml.ablation_df.pivot(index="model", columns="regime", values="rmse")
    pivot_std = ml.ablation_df.pivot(index="model", columns="regime", values="rmse_std") if "rmse_std" in ml.ablation_df.columns else None
    regime_order = [c for c in ["Processing_Only", "Physics_Informed", "Multi_Fidelity_Physics"] if c in pivot.columns]
    pivot = pivot[regime_order]
    x = np.arange(len(pivot.index))
    width = 0.25
    colors = [PALETTE["slate"], PALETTE["teal"], PALETTE["coral"]]
    for idx, col in enumerate(regime_order):
        vals = pivot[col].to_numpy(dtype=float)
        errs = pivot_std[col].to_numpy(dtype=float) if pivot_std is not None else None
        axes[0].bar(x + (idx - 1) * width, vals, width=width, yerr=errs, capsize=2.5, color=colors[idx], label=col.replace("_", " "), alpha=0.92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pivot.index, rotation=22, ha="right", fontsize=8.5)
    axes[0].set_title("A. Cross Validated RMSE Ablation (Lower Is Better)")
    axes[0].set_ylabel("OOF RMSE (Performance Score)")
    axes[0].set_ylim(0.0, 0.275)
    axes[0].legend(fontsize=8.0, loc="upper left", ncol=3)

    yt = ml.gpr_parity_y_true
    yp = ml.gpr_parity_y_pred
    ys = ml.gpr_parity_y_std
    axes[1].errorbar(yt, yp, yerr=1.96 * ys, fmt="o", color=PALETTE["navy"], ecolor=PALETTE["teal"], elinewidth=1.2, capsize=3, alpha=0.88, label="Lab OOF ±95% CI")
    lo = min(float(yt.min()), float(yp.min())) - 0.05
    hi = max(float(yt.max()), float(yp.max())) + 0.05
    axes[1].plot([lo, hi], [lo, hi], "--", color=PALETTE["coral"], lw=1.8, label="Ideal parity")
    u = ml.uncertainty_metrics
    axes[1].set_title(f"B. GPR Parity (R²={u.r2:.3f}, PICP95={u.picp_95 * 100:.1f}%)")
    axes[1].set_xlabel("Observed Performance Score")
    axes[1].set_ylabel("Predicted Performance Score")
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Physics Informed and Multi Fidelity Machine Learning Verification", fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_shap_and_brouwer(ml: MLBenchmarkSummary, out_path: Path) -> Path:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))

    imp = ml.shap_explanation.mean_abs_importance
    names = list(imp.keys())[::-1]
    vals = [imp[n] for n in names]
    axes[0].barh([n.replace("_", " ") for n in names], vals, color=PALETTE["teal"], alpha=0.9)
    axes[0].set_title("A. KernelSHAP Global Feature Importance")
    axes[0].set_xlabel("Mean |SHAP value| (Performance Score)")

    po2 = np.logspace(-26, 2, 160)
    diag = kroger_vink_brouwer_diagram(po2, temp_c=600.0, ov_formation_ev=3.10, acceptor_dopant_frac=0.015, bandgap_ev=2.95)
    axes[1].loglog(po2, diag["electrons_n"], lw=2.0, color=PALETTE["navy"], label="[e'] electrons")
    axes[1].loglog(po2, diag["holes_p"], lw=2.0, color=PALETTE["crimson"], label="[h·] holes")
    axes[1].loglog(po2, diag["oxygen_vacancies_vo"], lw=2.0, color=PALETTE["teal"], label="[V_O··] vacancies")
    axes[1].loglog(po2, diag["acceptor_dopant"], "--", lw=1.4, color=PALETTE["slate"], label="[A'] acceptor")
    axes[1].set_ylim(1e-18, 1e1)
    axes[1].set_title("B. Kröger Vink Brouwer Defect Diagram (600 °C)")
    axes[1].set_xlabel("Oxygen Partial Pressure pO2 (atm)")
    axes[1].set_ylabel("Normalized Defect Concentration")
    axes[1].legend(fontsize=8.0, loc="lower left")

    fig.suptitle("Explainable ML Drivers and Semiconductor Defect Thermodynamics", fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_pareto_and_bo(al: ActiveLearningResult, out_path: Path) -> Path:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    conv = al.convergence_df
    it = conv["iteration"].to_numpy()
    axes[0].plot(it, conv["bo_hv_mean"], "o-", color=PALETTE["coral"], lw=2.2, ms=4.5, label="ParEGO Bayesian Opt")
    axes[0].fill_between(it, conv["bo_hv_mean"] - 0.5 * conv["bo_hv_std"], conv["bo_hv_mean"] + 0.5 * conv["bo_hv_std"], color=PALETTE["coral"], alpha=0.16)
    axes[0].plot(it, conv["lhs_hv_mean"], "s--", color=PALETTE["teal"], lw=1.8, ms=4.0, label="LHS Space Filling")
    axes[0].plot(it, conv["random_hv_mean"], "^:", color=PALETTE["slate"], lw=1.8, ms=4.0, label="Random Search")
    axes[0].set_title(f"A. Closed Loop Hypervolume (+{al.hv_gain_pct:.1f}% vs best baseline)")
    axes[0].set_xlabel("Additional Furnace Experiments")
    axes[0].set_ylabel("2D Pareto Hypervolume")
    axes[0].legend(fontsize=8.5)

    p_df = al.pareto_df
    nb_df = al.next_batch_df
    all_df = al.all_candidates_df
    axes[1].scatter(all_df["estimated_kwh_per_kg"], all_df["pred_performance_mean"], s=18, color=PALETTE["slate"], alpha=0.22, label="Candidate pool")
    p_sorted = p_df.sort_values("estimated_kwh_per_kg")
    axes[1].plot(p_sorted["estimated_kwh_per_kg"], p_sorted["pred_performance_mean"], "--", color=PALETTE["navy"], lw=1.4, alpha=0.7)
    axes[1].scatter(p_sorted["estimated_kwh_per_kg"], p_sorted["pred_performance_mean"], s=65, color=PALETTE["navy"], alpha=0.95, zorder=4, label="Pareto optimal recipes")
    axes[1].scatter(nb_df["estimated_kwh_per_kg"], nb_df["pred_performance_mean"], s=125, marker="*", color=PALETTE["coral"], zorder=5, label="Next batch UCB picks")
    axes[1].set_title("B. Semiconductor Performance vs Energy Pareto Front")
    axes[1].set_xlabel("Estimated Thermal Energy (kWh/kg)")
    axes[1].set_ylabel("Predicted Performance Score")
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Multi Objective Bayesian Optimization and Energy Efficient Recipe Discovery", fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
