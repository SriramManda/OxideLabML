"""Mechanistically grounded synthetic benchmark generator for multi fidelity semiconductor modeling.

All generated tables and raw instrument signals are explicitly labeled with
data_origin = "synthetic_mechanistic_benchmark" so real laboratory CSV files can
be substituted directly without altering downstream scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import qmc

from oxidelab.config import (
    BIOPOLYMER_LIBRARY,
    DOPANT_LIBRARY,
    MATERIAL_SYSTEMS,
    PipelineConfig,
)
from oxidelab.materials_studio import compute_physics_descriptors
from oxidelab.microscopy_cv import (
    save_grayscale_png,
    simulate_fesem_micrograph,
    simulate_hrtem_fringes,
)
from oxidelab.optical_electrical import (
    semiconductor_performance_score,
    simulate_uvvis_absorbance,
)
from oxidelab.thermo_kinetics import (
    compute_thermal_budget,
    estimate_biopolymer_burnout_temp_c,
    grain_size_evolution,
    jmak_fraction,
    simulate_tga_curve,
)
from oxidelab.xrd_analysis import simulate_azo_xrd, simulate_tio2_xrd


@dataclass
class BenchmarkDatasetBundle:
    """Paths and dataframes produced by the mechanistic benchmark generator."""

    literature_df: pd.DataFrame
    lab_doe_df: pd.DataFrame
    literature_csv: Path
    lab_doe_csv: Path
    raw_signal_paths: Dict[str, Path]


def _simulate_sample_outcomes(
    material_system: str,
    dopant_element: str,
    dopant_at_pct: float,
    biopolymer_type: str,
    biopolymer_wt_pct: float,
    calcination_temp_c: float,
    ramp_rate_c_min: float,
    dwell_time_min: float,
    ph: float,
    noise_scale: float,
    rng: np.random.Generator,
    target_bandgap_ev: float = 2.95,
    target_grain_size_nm: float = 18.0,
) -> Dict[str, float]:
    """Evaluate coupled physics equations producing observable XRD, TGA, FESEM, and UV Vis metrics."""
    mat = MATERIAL_SYSTEMS[material_system]
    dop = DOPANT_LIBRARY[dopant_element]
    bio = BIOPOLYMER_LIBRARY[biopolymer_type]
    desc = compute_physics_descriptors(
        material_system=material_system,
        dopant_element=dopant_element,
        dopant_at_pct=dopant_at_pct,
        biopolymer_type=biopolymer_type,
        biopolymer_wt_pct=biopolymer_wt_pct,
    )

    dop_frac = float(np.clip(dopant_at_pct / 5.0, 0.0, 1.4))
    solubility_excess = max(0.0, dopant_at_pct - dop.solubility_limit_at_pct) if dopant_at_pct > 0 else 0.0
    ph_opt_dev = abs(ph - 5.2)

    # Anatase to rutile JMAK effective activation energy modified by dopant and biopolymer pinning
    ea_trans = (
        mat.base_transition_ea_kj_mol
        + dop.transition_barrier_shift_kj_mol * np.clip(dop_frac, 0.0, 1.0)
        + 12.0 * desc["pore_pinning_index"]
        - 3.5 * ph_opt_dev
    )
    # Include effective heating ramp residence time inside the dwell equivalent
    equiv_dwell_min = dwell_time_min + 35.0 / max(ramp_rate_c_min, 1.0)
    rutile_true = float(
        jmak_fraction(
            time_min=equiv_dwell_min,
            temp_c=calcination_temp_c,
            ea_kj_mol=ea_trans,
            k0_per_min=2.4e13,
            avrami_n=1.85,
        )
    )
    rutile_obs = float(np.clip(rutile_true + rng.normal(0.0, 0.045 * noise_scale), 0.0, 1.0))
    anatase_obs = 1.0 - rutile_obs

    # Grain growth with solute drag and biopolymer pore pinning
    initial_nm = 6.2 + 0.55 * ph_opt_dev
    grain_true = grain_size_evolution(
        initial_nm=initial_nm,
        temp_c=calcination_temp_c,
        dwell_time_min=equiv_dwell_min,
        q_growth_kj_mol=mat.base_grain_growth_q_kj_mol,
        k0_nm_m_per_min=1.35e11,
        growth_exponent_m=3.0,
        dopant_drag_factor=desc["grain_drag_factor"],
        biopolymer_pinning=desc["pore_pinning_index"],
    )
    # Slight coarsening penalty if dopant exceeds solubility limit and forms secondary clusters
    grain_true *= 1.0 + 0.08 * solubility_excess + 0.015 * max(ramp_rate_c_min - 8.0, 0.0)
    grain_obs = float(np.clip(grain_true + rng.normal(0.0, 1.6 * noise_scale), 5.5, 95.0))

    # Microstrain rises with dopant radius mismatch, solubility excess, and fast quench ramps
    strain_true = (
        0.0011
        + 0.00018 * abs(desc["ionic_radius_mismatch_pct"]) * (dopant_at_pct / 2.5)
        + 0.0009 * solubility_excess
        + 0.00009 * max(ramp_rate_c_min - 5.0, 0.0)
        - 0.0000012 * max(calcination_temp_c - 450.0, 0.0)
    )
    strain_obs = float(np.clip(strain_true + rng.normal(0.0, 0.00035 * noise_scale), 0.0003, 0.015))

    # Optical band gap: host gap + dopant DFT shift + rutile shift + quantum confinement shift
    quantum_shift_ev = 1.65 / (max(grain_obs, 6.0) ** 2)
    bandgap_true = (
        mat.base_bandgap_exp_ev
        + dop.dft_bandgap_shift_ev * np.clip(dop_frac, 0.0, 1.1)
        - 0.20 * rutile_obs
        + quantum_shift_ev
        - 0.03 * np.clip(biopolymer_wt_pct / 10.0, 0.0, 1.0)
        + 0.04 * solubility_excess
    )
    bandgap_obs = float(np.clip(bandgap_true + rng.normal(0.0, 0.065 * noise_scale), 2.15, 3.60))

    # Binder decomposition activation energy from TGA kinetics
    tga_ea_true = (
        bio.activation_energy_kj_mol
        + 6.5 * np.clip(dop_frac, 0.0, 1.0)
        + 0.03 * max(calcination_temp_c - 400.0, 0.0)
    )
    tga_ea_obs = float(np.clip(tga_ea_true + rng.normal(0.0, 7.5 * noise_scale), 60.0, 260.0))

    # Porosity from biopolymer template burnout + pH control
    porosity_true = 12.0 + 1.9 * biopolymer_wt_pct * (0.6 + desc["md_ffv"] * 2.5) - 0.025 * max(calcination_temp_c - 450.0, 0.0)
    porosity_obs = float(np.clip(porosity_true + rng.normal(0.0, 2.2 * noise_scale), 3.0, 58.0))

    # Conductivity proxy (normalized semiconductor transport metric in S/cm log scale)
    ov_bonus = 0.55 * max(0.0, 3.6 - desc["dft_ov_eform_ev"])
    donor_bonus = 0.65 * (dop_frac if dop.valence >= 5 or dopant_element == "Al" else 0.25 * dop_frac)
    defect_penalty = 0.70 * solubility_excess + 0.03 * max(porosity_obs - 25.0, 0.0)
    log_cond = -4.2 + ov_bonus + donor_bonus + 0.45 * anatase_obs - 0.012 * abs(grain_obs - 24.0) - defect_penalty
    log_cond_obs = float(log_cond + rng.normal(0.0, 0.28 * noise_scale))

    burnout_min_c = (
        estimate_biopolymer_burnout_temp_c(bio.activation_energy_kj_mol, bio.decomposition_peak_c, dwell_time_min)
        if biopolymer_wt_pct > 0.0
        else 380.0
    )
    burnout_feasible = float(calcination_temp_c >= burnout_min_c)
    char_penalty = 0.0 if burnout_feasible > 0.5 else float(np.clip((burnout_min_c - calcination_temp_c) / 140.0, 0.0, 0.35))

    budget = compute_thermal_budget(calcination_temp_c, ramp_rate_c_min, dwell_time_min)
    perf_score = max(
        0.0,
        semiconductor_performance_score(
            bandgap_ev=bandgap_obs,
            anatase_fraction=anatase_obs,
            grain_size_nm=grain_obs,
            microstrain=strain_obs,
            target_bandgap_ev=target_bandgap_ev,
            target_grain_nm=target_grain_size_nm,
        )
        - char_penalty,
    )

    return {
        **desc,
        "transition_ea_eff_kj_mol": float(ea_trans),
        "rutile_fraction": rutile_obs,
        "anatase_fraction": anatase_obs,
        "crystallite_size_nm": grain_obs,
        "microstrain": strain_obs,
        "bandgap_ev": bandgap_obs,
        "tga_ea_kj_mol": tga_ea_obs,
        "burnout_min_temp_c": float(burnout_min_c),
        "burnout_feasible": burnout_feasible,
        "porosity_pct": porosity_obs,
        "log10_conductivity_s_cm": log_cond_obs,
        "thermal_budget_index": budget["thermal_budget_index"],
        "estimated_kwh_per_kg": budget["estimated_kwh_per_kg"],
        "total_cycle_min": budget["total_cycle_min"],
        "performance_score": float(perf_score),
    }


def evaluate_ground_truth_candidate(
    row: Dict[str, float | str],
    config: PipelineConfig,
    noise_scale: float = 0.25,
    rng: np.random.Generator | None = None,
) -> Dict[str, float]:
    """Evaluate a candidate recipe during closed loop active learning simulation."""
    if rng is None:
        rng = np.random.default_rng(config.seed)
    return _simulate_sample_outcomes(
        material_system=str(row.get("material_system", config.material_system)),
        dopant_element=str(row["dopant_element"]),
        dopant_at_pct=float(row["dopant_at_pct"]),
        biopolymer_type=str(row["biopolymer_type"]),
        biopolymer_wt_pct=float(row["biopolymer_wt_pct"]),
        calcination_temp_c=float(row["calcination_temp_c"]),
        ramp_rate_c_min=float(row["ramp_rate_c_min"]),
        dwell_time_min=float(row["dwell_time_min"]),
        ph=float(row["ph"]),
        noise_scale=noise_scale,
        rng=rng,
        target_bandgap_ev=config.target_bandgap_ev,
        target_grain_size_nm=config.target_grain_size_nm,
    )


def _sample_cohort(
    n_samples: int,
    config: PipelineConfig,
    source_tag: str,
    noise_scale: float,
    seed: int,
    dopants: Tuple[str, ...] = ("none", "Fe", "Nb", "Cu", "N"),
    biopolymers: Tuple[str, ...] = ("none", "chitosan", "PVA", "cellulose_nc"),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sampler = qmc.LatinHypercube(d=6, optimization="random-cd", seed=seed)
    unit = sampler.random(n=n_samples)
    b = config.bounds
    lows = np.array([b.dopant_at_pct[0], b.biopolymer_wt_pct[0], b.calcination_temp_c[0], b.ramp_rate_c_min[0], b.dwell_time_min[0], b.ph[0]])
    highs = np.array([b.dopant_at_pct[1], b.biopolymer_wt_pct[1], b.calcination_temp_c[1], b.ramp_rate_c_min[1], b.dwell_time_min[1], b.ph[1]])
    pts = qmc.scale(unit, lows, highs)

    rows: List[Dict[str, float | str | int]] = []
    for i in range(n_samples):
        dop = str(dopants[rng.integers(0, len(dopants))])
        bio = str(biopolymers[rng.integers(0, len(biopolymers))])
        dop_at = 0.0 if dop == "none" else float(round(max(pts[i, 0], 0.3), 3))
        bio_wt = 0.0 if bio == "none" else float(round(max(pts[i, 1], 0.6), 3))
        t_c = float(round(pts[i, 2], 1))
        ramp = float(round(pts[i, 3], 2))
        dwell = float(round(pts[i, 4], 1))
        ph = float(round(pts[i, 5], 2))

        # Slight systematic lab vs literature offset mimics real multi fidelity bias
        sys_temp_bias = 0.0 if source_tag == "lab_doe" else float(rng.normal(0.0, 12.0))
        outcomes = _simulate_sample_outcomes(
            material_system=config.material_system,
            dopant_element=dop,
            dopant_at_pct=dop_at,
            biopolymer_type=bio,
            biopolymer_wt_pct=bio_wt,
            calcination_temp_c=float(np.clip(t_c + sys_temp_bias, 360.0, 800.0)),
            ramp_rate_c_min=ramp,
            dwell_time_min=dwell,
            ph=ph,
            noise_scale=noise_scale,
            rng=rng,
            target_bandgap_ev=config.target_bandgap_ev,
            target_grain_size_nm=config.target_grain_size_nm,
        )
        prefix = "LIT" if source_tag == "literature_prior" else "LAB"
        rows.append(
            {
                "sample_id": f"{prefix}_{i + 1:03d}",
                "data_origin": "synthetic_mechanistic_benchmark",
                "fidelity_source": source_tag,
                "material_system": config.material_system,
                "dopant_element": dop,
                "dopant_at_pct": dop_at,
                "biopolymer_type": bio,
                "biopolymer_wt_pct": bio_wt,
                "calcination_temp_c": t_c,
                "ramp_rate_c_min": ramp,
                "dwell_time_min": dwell,
                "ph": ph,
                "batch_group": f"{prefix}_G{(i % 6) + 1}",
                **outcomes,
            }
        )
    return pd.DataFrame(rows)


def generate_benchmark_bundle(config: PipelineConfig) -> BenchmarkDatasetBundle:
    """Create literature prior CSV, lab DoE CSV, and paired synthetic raw signals."""
    config.ensure_dirs()
    rng = np.random.default_rng(config.seed)

    dopants_sys = ("none", "Al", "Fe", "Cu", "N") if config.material_system == "azo" else ("none", "Fe", "Nb", "Cu", "N")
    lit_df = _sample_cohort(
        n_samples=config.n_literature_samples,
        config=config,
        source_tag="literature_prior",
        noise_scale=1.65,
        seed=config.seed + 101,
        dopants=dopants_sys,
    )
    lab_df = _sample_cohort(
        n_samples=config.n_lab_doe_samples,
        config=config,
        source_tag="lab_doe",
        noise_scale=0.55,
        seed=config.seed + 202,
        dopants=dopants_sys,
    )

    lit_csv = config.data_dir / "literature_prior.csv"
    lab_csv = config.data_dir / "lab_doe_dataset.csv"
    lit_df.to_csv(lit_csv, index=False)
    lab_df.to_csv(lab_csv, index=False)

    # 1. Multi heating rate TGA curves (5, 10, 20 C/min)
    t_grid = np.linspace(30.0, 700.0, 260)
    tga_rows: List[pd.DataFrame] = []
    for beta in (5.0, 10.0, 20.0):
        res = simulate_tga_curve(
            temps_c=t_grid,
            heating_rate_c_min=beta,
            ea_kj_mol=164.0,
            pre_exp_per_min=8.5e12,
            reaction_order=1.18,
            volatile_mass_pct=41.5,
            moisture_mass_pct=4.2,
            noise_std_pct=0.06,
            rng=rng,
        )
        tga_rows.append(
            pd.DataFrame(
                {
                    "heating_rate_c_min": beta,
                    "temp_c": res["temp_c"],
                    "mass_pct": res["mass_pct"],
                    "dtg_pct_per_c": res["dtg_pct_per_c"],
                }
            )
        )
    tga_path = config.raw_signals_dir / "tga_multirate_chitosan_tio2.csv"
    pd.concat(tga_rows, ignore_index=True).to_csv(tga_path, index=False)

    # 2. Representative XRD spectrum (host specific: anatase/rutile TiO2 or wurtzite AZO)
    mat_cfg = MATERIAL_SYSTEMS[config.material_system]
    tt = np.linspace(20.0, 70.0, 1200)
    if config.material_system == "azo":
        xrd_int = simulate_azo_xrd(
            two_theta_deg=tt,
            crystallite_size_nm=20.0,
            microstrain=0.0020,
            dopant_shift_deg=0.05,
            c_axis_texture_gain=1.9,
            noise_level=10.0,
            rng=rng,
        )
        xrd_path = config.raw_signals_dir / "xrd_sample_azo.csv"
    else:
        xrd_int = simulate_tio2_xrd(
            two_theta_deg=tt,
            rutile_fraction=0.28,
            crystallite_size_nm=17.5,
            microstrain=0.0024,
            dopant_shift_deg=-0.06,
            noise_level=10.0,
            rng=rng,
        )
        xrd_path = config.raw_signals_dir / "xrd_sample_doped_tio2.csv"
    pd.DataFrame({"two_theta_deg": tt, "intensity_counts": xrd_int}).to_csv(xrd_path, index=False)

    # 3. Representative UV Vis absorbance spectrum (indirect for TiO2, direct for AZO)
    wl = np.linspace(260.0, 620.0, 320)
    eg_demo = 3.36 if config.material_system == "azo" else 2.96
    uv_abs = simulate_uvvis_absorbance(
        wl,
        bandgap_ev=eg_demo,
        urbach_mev=92.0,
        transition_type=mat_cfg.tauc_transition_type,
        noise_std=0.0025,
        rng=rng,
    )
    uv_path = config.raw_signals_dir / f"uvvis_sample_{config.material_system}.csv"
    pd.DataFrame({"wavelength_nm": wl, "absorbance": uv_abs}).to_csv(uv_path, index=False)

    # 4. Calibrated synthetic FESEM and HRTEM PNGs
    sem_img, sem_truth = simulate_fesem_micrograph(
        image_size=384,
        nm_per_px=0.8,
        target_mean_diam_nm=21.5,
        target_std_nm=4.0,
        n_particles=125,
        rng=rng,
    )
    sem_path = save_grayscale_png(sem_img, config.raw_signals_dir / "fesem_sample_doped_tio2.png")
    sem_truth_path = config.raw_signals_dir / "fesem_sample_ground_truth.json"
    pd.Series(sem_truth).to_json(sem_truth_path, indent=2)

    tem_img = simulate_hrtem_fringes(
        image_size=256,
        a_per_px=0.25,
        d_spacing_a=3.52,
        orientation_deg=34.0,
        noise_std=0.20,
        rng=rng,
    )
    tem_path = save_grayscale_png(tem_img, config.raw_signals_dir / "hrtem_sample_anatase_101.png")

    raw_paths = {
        "tga_csv": tga_path,
        "xrd_csv": xrd_path,
        "uvvis_csv": uv_path,
        "fesem_png": sem_path,
        "fesem_truth_json": sem_truth_path,
        "hrtem_png": tem_path,
    }
    return BenchmarkDatasetBundle(
        literature_df=lit_df,
        lab_doe_df=lab_df,
        literature_csv=lit_csv,
        lab_doe_csv=lab_csv,
        raw_signal_paths=raw_paths,
    )
