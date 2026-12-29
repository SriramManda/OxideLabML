"""Command line entry point for OxideLabML."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from PIL import Image

from oxidelab.bayesian_opt import run_closed_loop_bo_benchmark
from oxidelab.config import MATERIAL_SYSTEMS, PipelineConfig
from oxidelab.dashboard import export_interactive_digital_twin_html
from oxidelab.data_generator import generate_benchmark_bundle
from oxidelab.doe import generate_lhs_doe_plan
from oxidelab.materials_studio import generate_material_studio_bundle
from oxidelab.microscopy_cv import analyze_fesem_micrograph, analyze_hrtem_fft
from oxidelab.ml_pipeline import run_ml_ablation_benchmark
from oxidelab.optical_electrical import extract_tauc_bandgap
from oxidelab.thermo_kinetics import coats_redfern_screen, run_isoconversional_kinetics
from oxidelab.visualization import (
    plot_jmak_and_ttt,
    plot_microscopy_cv,
    plot_ml_ablation_and_parity,
    plot_pareto_and_bo,
    plot_shap_and_brouwer,
    plot_tga_kinetics,
    plot_xrd_and_tauc,
)
from oxidelab.xrd_analysis import analyze_azo_xrd, analyze_tio2_xrd


def _load_tga_curves(csv_path: Path) -> Dict[float, Dict[str, np.ndarray]]:
    df = pd.read_csv(csv_path)
    out: Dict[float, Dict[str, np.ndarray]] = {}
    for beta, grp in df.groupby("heating_rate_c_min"):
        grp_s = grp.sort_values("temp_c")
        temp = grp_s["temp_c"].to_numpy(dtype=float)
        mass = grp_s["mass_pct"].to_numpy(dtype=float)
        dtg = (
            grp_s["dtg_pct_per_c"].to_numpy(dtype=float)
            if "dtg_pct_per_c" in grp_s.columns
            else np.gradient(mass, temp)
        )
        out[float(beta)] = {
            "temp_c": temp,
            "mass_pct": mass,
            "dtg_pct_per_c": dtg,
        }
    return out


def run_full_pipeline(config: PipelineConfig) -> Dict[str, object]:
    """Execute the full OxideLabML modeling, metrology, ML, BO, and reporting pipeline."""
    config.ensure_dirs()

    # 1. Benchmark data and raw signal bundle
    bundle = generate_benchmark_bundle(config)

    # 2. Space filling DoE lab batch sheet
    doe_df = generate_lhs_doe_plan(
        n_samples=24,
        material_system=config.material_system,
        bounds=config.bounds,
        seed=config.seed,
    )
    doe_csv = config.reports_dir / "doe_batch_plan.csv"
    doe_df.to_csv(doe_csv, index=False)

    # 3. Multi heating rate TGA kinetics and common scale Coats Redfern screening
    tga_curves = _load_tga_curves(bundle.raw_signal_paths["tga_csv"])
    iso = run_isoconversional_kinetics(tga_curves)
    cr_rows = coats_redfern_screen(
        tga_curves[10.0]["temp_c"],
        tga_curves[10.0]["mass_pct"],
        heating_rate_c_min=10.0,
        reference_ea_kj_mol=float(np.nanmean(iso.kas_ea_kj_mol)),
    )
    pd.DataFrame(cr_rows).to_csv(config.reports_dir / "coats_redfern_ranking.csv", index=False)

    # 4. XRD phase deconvolution, Williamson Hall, and host matched UV Vis Tauc extraction
    mat_cfg = MATERIAL_SYSTEMS[config.material_system]
    xrd_df = pd.read_csv(bundle.raw_signal_paths["xrd_csv"])
    if config.material_system == "azo":
        xrd_res = analyze_azo_xrd(
            xrd_df["two_theta_deg"].to_numpy(dtype=float),
            xrd_df["intensity_counts"].to_numpy(dtype=float),
        )
    else:
        xrd_res = analyze_tio2_xrd(
            xrd_df["two_theta_deg"].to_numpy(dtype=float),
            xrd_df["intensity_counts"].to_numpy(dtype=float),
        )
    uv_df = pd.read_csv(bundle.raw_signal_paths["uvvis_csv"])
    tauc_res = extract_tauc_bandgap(
        uv_df["wavelength_nm"].to_numpy(dtype=float),
        uv_df["absorbance"].to_numpy(dtype=float),
        transition_type=mat_cfg.tauc_transition_type,
    )

    # 5. FESEM watershed segmentation and HRTEM 2D FFT lattice spacing
    sem_img = np.asarray(Image.open(bundle.raw_signal_paths["fesem_png"]).convert("L"), dtype=float) / 255.0
    sem_truth = json.loads(bundle.raw_signal_paths["fesem_truth_json"].read_text(encoding="utf-8"))
    sem_res = analyze_fesem_micrograph(sem_img, nm_per_px=float(sem_truth["nm_per_px"]))

    tem_img = np.asarray(Image.open(bundle.raw_signal_paths["hrtem_png"]).convert("L"), dtype=float) / 255.0
    tem_res = analyze_hrtem_fft(tem_img, a_per_px=0.25)

    # 6. Physics informed and multi fidelity ML ablation plus GPR uncertainty and KernelSHAP
    ml_res = run_ml_ablation_benchmark(
        literature_df=bundle.literature_df,
        lab_doe_df=bundle.lab_doe_df,
        target_column="performance_score",
        seed=config.seed,
    )
    ml_res.ablation_df.to_csv(config.reports_dir / "ml_ablation_metrics.csv", index=False)

    # 7. Closed loop multi objective Bayesian Optimization (multi fidelity + burnout gate)
    bo_res = run_closed_loop_bo_benchmark(
        bundle.lab_doe_df,
        config=config,
        literature_df=bundle.literature_df,
        n_recommend=5,
    )
    bo_res.convergence_df.to_csv(config.reports_dir / "bo_convergence.csv", index=False)
    bo_res.pareto_df.to_csv(config.reports_dir / "pareto_frontier.csv", index=False)
    bo_res.next_batch_df.to_csv(config.reports_dir / "recommended_next_batch.csv", index=False)

    # 8. Materials Studio generated example bundle
    generate_material_studio_bundle(config.materials_studio_dir / "generated", material_system=config.material_system)

    # 9. Publication grade figures
    plot_tga_kinetics(tga_curves, iso, config.figures_dir / "01_tga_isoconversional_kinetics.png")
    plot_jmak_and_ttt(config.figures_dir / "02_jmak_ttt_diagram.png")
    plot_xrd_and_tauc(xrd_res, tauc_res, config.figures_dir / "03_xrd_deconvolution_tauc.png")
    plot_microscopy_cv(sem_res, tem_res, config.figures_dir / "04_microscopy_cv_metrology.png")
    plot_ml_ablation_and_parity(ml_res, config.figures_dir / "05_ml_ablation_parity_uncertainty.png")
    plot_shap_and_brouwer(ml_res, config.figures_dir / "06_shap_explainability_and_brouwer.png")
    plot_pareto_and_bo(bo_res, config.figures_dir / "07_pareto_active_learning.png")

    best_row = ml_res.ablation_df.iloc[0].to_dict()
    summary: Dict[str, object] = {
        "data_origin": "synthetic_mechanistic_benchmark",
        "material_system": config.material_system,
        "seed": config.seed,
        "n_literature_samples": int(len(bundle.literature_df)),
        "n_lab_doe_samples": int(len(bundle.lab_doe_df)),
        "kissinger_ea_kj_mol": round(iso.kissinger.ea_kj_mol, 2),
        "kissinger_r2": round(iso.kissinger.r_squared, 5),
        "ofw_mean_ea_kj_mol": round(float(np.nanmean(iso.ofw_ea_kj_mol)), 2),
        "kas_mean_ea_kj_mol": round(float(np.nanmean(iso.kas_ea_kj_mol)), 2),
        "friedman_mean_ea_kj_mol": round(float(np.nanmean(iso.friedman_ea_kj_mol)), 2),
        "best_coats_redfern_model": str(cr_rows[0]["model"]),
        "xrd_rutile_fraction": round(xrd_res.rutile_fraction, 4),
        "xrd_scherrer_nm": round(xrd_res.scherrer_mean_nm, 2),
        "xrd_wh_size_nm": round(xrd_res.wh_crystallite_size_nm, 2),
        "xrd_wh_microstrain": round(xrd_res.wh_microstrain, 5),
        "tauc_bandgap_ev": round(tauc_res.bandgap_ev, 3),
        "tauc_urbach_mev": round(tauc_res.urbach_energy_mev, 1),
        "fesem_n_grains": int(sem_res.n_grains),
        "fesem_mean_diam_nm": round(sem_res.mean_diameter_nm, 2),
        "fesem_truth_mean_diam_nm": round(float(sem_truth["mean_diameter_nm"]), 2),
        "fesem_porosity_pct": round(sem_res.porosity_pct, 2),
        "hrtem_d_spacing_a": round(tem_res.dominant_d_spacing_a, 3),
        "hrtem_matched_plane": tem_res.matched_plane,
        "hrtem_error_pct": round(tem_res.matching_error_pct, 2),
        "best_ml_regime": str(best_row["regime"]),
        "best_ml_model": str(best_row["model"]),
        "best_ml_rmse": round(float(best_row["rmse"]), 4),
        "best_ml_r2": round(float(best_row["r2"]), 4),
        "gpr_rmse": round(ml_res.uncertainty_metrics.rmse, 4),
        "gpr_r2": round(ml_res.uncertainty_metrics.r2, 4),
        "gpr_picp_95": round(ml_res.uncertainty_metrics.picp_95, 4),
        "gpr_nlpd": round(ml_res.uncertainty_metrics.nlpd, 4),
        "top_shap_feature": next(iter(ml_res.shap_explanation.mean_abs_importance.keys())),
        "bo_final_hv": round(bo_res.final_bo_hv, 4),
        "lhs_final_hv": round(bo_res.final_lhs_hv, 4),
        "random_final_hv": round(bo_res.final_random_hv, 4),
        "bo_hv_gain_pct": round(bo_res.hv_gain_pct, 2),
        "top_recommended_temp_c": round(float(bo_res.next_batch_df["calcination_temp_c"].iloc[0]), 1),
        "top_recommended_dopant": str(bo_res.next_batch_df["dopant_element"].iloc[0]),
        "top_recommended_biopolymer": str(bo_res.next_batch_df["biopolymer_type"].iloc[0]),
        "top_recommended_energy_savings_pct": round(float(bo_res.next_batch_df["energy_savings_vs_mean_pct"].iloc[0]), 1),
    }
    summary_path = config.reports_dir / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 10. Interactive zero dependency digital twin HTML
    export_interactive_digital_twin_html(
        out_path=config.project_root / "artifacts" / "digital_twin_report.html",
        summary_metrics=summary,
        next_batch_df=bo_res.next_batch_df,
        ablation_df=ml_res.ablation_df,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="oxidelab", description="OxideLabML semiconductor and AI/ML toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run the full pipeline end to end")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--system", choices=["tio2", "azo"], default="tio2")

    p_doe = sub.add_parser("doe", help="Generate a randomized Latin Hypercube lab batch plan")
    p_doe.add_argument("--n-samples", type=int, default=24)
    p_doe.add_argument("--system", choices=["tio2", "azo"], default="tio2")
    p_doe.add_argument("--out", type=Path, default=Path("artifacts/reports/doe_batch_plan.csv"))

    p_tga = sub.add_parser("analyze-tga", help="Run isoconversional kinetics on a multi rate TGA CSV")
    p_tga.add_argument("csv_path", type=Path)

    p_xrd = sub.add_parser("analyze-xrd", help="Run XRD deconvolution and Williamson Hall analysis")
    p_xrd.add_argument("csv_path", type=Path)
    p_xrd.add_argument("--system", choices=["tio2", "azo"], default="tio2")

    p_sem = sub.add_parser("analyze-sem", help="Run FESEM segmentation and grain size extraction")
    p_sem.add_argument("png_path", type=Path)
    p_sem.add_argument("--nm-per-px", type=float, default=0.8)

    p_ms = sub.add_parser("materials-studio", help="Export Materials Studio CASTEP templates")
    p_ms.add_argument("--system", choices=["tio2", "azo"], default="tio2")
    p_ms.add_argument("--out", type=Path, default=Path("materials_studio/generated"))

    p_ing = sub.add_parser("ingest", help="Build a GitIngest text digest of the repository")
    p_ing.add_argument("--out", type=Path, default=Path("docs/gitingest_digest.txt"))

    args = parser.parse_args(argv)
    if args.command == "run":
        cfg = PipelineConfig(material_system=args.system, seed=args.seed)
        summary = run_full_pipeline(cfg)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "doe":
        df = generate_lhs_doe_plan(n_samples=args.n_samples, material_system=args.system)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"Wrote {len(df)} rows to {args.out}")
        return 0
    if args.command == "analyze-tga":
        curves = _load_tga_curves(args.csv_path)
        iso = run_isoconversional_kinetics(curves)
        print(json.dumps(iso.summary_dict(), indent=2))
        return 0
    if args.command == "analyze-xrd":
        df = pd.read_csv(args.csv_path)
        if args.system == "azo":
            res = analyze_azo_xrd(df.iloc[:, 0].to_numpy(dtype=float), df.iloc[:, 1].to_numpy(dtype=float))
        else:
            res = analyze_tio2_xrd(df.iloc[:, 0].to_numpy(dtype=float), df.iloc[:, 1].to_numpy(dtype=float))
        print(
            json.dumps(
                {
                    "material_system": res.material_system,
                    "rutile_fraction": res.rutile_fraction,
                    "anatase_fraction": res.anatase_fraction,
                    "texture_002": res.texture_002,
                    "scherrer_mean_nm": res.scherrer_mean_nm,
                    "wh_size_nm": res.wh_crystallite_size_nm,
                    "wh_microstrain": res.wh_microstrain,
                    "lattice_a_a": res.lattice_a_a,
                    "lattice_c_a": res.lattice_c_a,
                },
                indent=2,
            )
        )
        return 0
    if args.command == "analyze-sem":
        img = np.asarray(Image.open(args.png_path).convert("L"), dtype=float) / 255.0
        res = analyze_fesem_micrograph(img, nm_per_px=args.nm_per_px)
        print(
            json.dumps(
                {
                    "n_grains": res.n_grains,
                    "d10_nm": res.d10_nm,
                    "d50_nm": res.d50_nm,
                    "d90_nm": res.d90_nm,
                    "porosity_pct": res.porosity_pct,
                    "agglomeration_index": res.agglomeration_index,
                },
                indent=2,
            )
        )
        return 0
    if args.command == "materials-studio":
        paths = generate_material_studio_bundle(args.out, material_system=args.system)
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
        return 0
    if args.command == "ingest":
        cmd = [
            sys.executable,
            "-m",
            "gitingest",
            ".",
            "-o",
            str(args.out),
            "-e",
            "docs/gitingest_digest.txt",
            "-e",
            "artifacts/*",
            "-e",
            "data/benchmark/raw_signals/*.png",
        ]
        proc = subprocess.run(cmd, check=False)
        return proc.returncode
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
