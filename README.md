# OxideLabML

Physics informed AI platform for phase transformation kinetics, defect thermodynamics, automated characterization metrology, and multi objective Bayesian Optimization of doped oxide semiconductor nanocomposites (`TiO2` and `Al` doped `ZnO` with biopolymer templates).

[![GitIngest](https://img.shields.io/badge/GitIngest-Digest-0f766e?style=flat)](https://gitingest.com/SriramManda/OxideLabML)
[![GitDiagram](https://img.shields.io/badge/GitDiagram-Architecture-1d4ed8?style=flat)](https://gitdiagram.com/SriramManda/OxideLabML)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-334155?style=flat)](LICENSE)

> **Data transparency notice:** All bundled CSV files and PNG micrographs are explicitly marked `synthetic_mechanistic_benchmark` and generated from coupled physical equations (Arrhenius, JMAK, Kröger Vink, Bragg, Pseudo Voigt, and Tauc) so the full software workflow executes out of the box. Replace `data/benchmark/` with real laboratory exports using the same headers to evaluate experimental batches directly.

## Quick Links for Repository Exploration

* **Interactive Architecture Diagram (GitDiagram):** https://gitdiagram.com/SriramManda/OxideLabML
* **Diagram Markdown Endpoint:** https://gitdiagram.com/SriramManda/OxideLabML.md
* **Local Mermaid Architecture Spec:** [docs/architecture.md](docs/architecture.md)
* **Live Codebase Digest (GitIngest):** https://gitingest.com/SriramManda/OxideLabML
* **Generated Offline Digest File:** [docs/gitingest_digest.txt](docs/gitingest_digest.txt)
* **Interactive Process Digital Twin:** [artifacts/digital_twin_report.html](artifacts/digital_twin_report.html)

## System Architecture Diagram

```mermaid
flowchart TD
    MS["Materials Studio Bridge\nCASTEP, DMol3, Forcite, Amorphous Cell"] --> DESC["Physics Descriptors\nBand gap, E_form, E_ov, E_ads, FFV"]
    DOE["Latin Hypercube DoE\nStoichiometric Precursor Plan"] --> DATA["Multi Fidelity Cohort\n220 Literature + 28 Lab DoE"]
    DESC --> DATA
    DATA --> TGA["TGA Isoconversional Engine\nKissinger, OFW, KAS, Friedman"]
    DATA --> XRD["XRD Metrology Engine\nALS, Pseudo Voigt, Spurr Myers, WH"]
    DATA --> CV["FESEM and HRTEM CV\nWatershed Grain Size and 2D FFT"]
    DATA --> OPT["UV Vis Optical Engine\nTauc Band Gap and Urbach Energy"]
    TGA --> ML["Physics Informed ML\n3 Regime Ablation, GPR, KernelSHAP"]
    XRD --> ML
    CV --> ML
    OPT --> ML
    DESC --> ML
    ML --> BO["ParEGO Bayesian Optimization\nPareto Front and Hypervolume"]
    BO --> OUT["7 Figures and HTML Digital Twin"]
```

## Coursework and Semiconductor Industry Alignment

| Domain Area | Implemented Capability | Primary Module |
| :--- | :--- | :--- |
| Fundamentals of Materials Science | Tetragonal and hexagonal lattice refinement, texture coefficient, ionic radius mismatch | `src/oxidelab/xrd_analysis.py`, `src/oxidelab/config.py` |
| Thermodynamics and Phase Kinetics | Kröger Vink Brouwer defect equilibria, JMAK Avrami, TTT map, grain growth pinning, thermal budget | `src/oxidelab/thermo_kinetics.py` |
| Materials Studio Simulation | Ready to run CASTEP, DMol3, Forcite PerlScript, Amorphous Cell protocol, log parser, scissors shift | `materials_studio/`, `src/oxidelab/materials_studio.py` |
| Functional Nanomaterials and Biopolymers | Doped `TiO2` and `AZO` semiconductors with chitosan, PVA, and cellulose nanocrystal templates | `src/oxidelab/config.py`, `docs/lab_protocol_sop.md` |
| Experimental Characterization | Multi rate TGA kinetics, XRD deconvolution, FESEM grain watershed, HRTEM 2D FFT, UV Vis Tauc | `src/oxidelab/xrd_analysis.py`, `src/oxidelab/microscopy_cv.py`, `src/oxidelab/optical_electrical.py` |
| AI/ML in Materials Processing | Multi fidelity weighted ablation, calibrated GPR uncertainty, Mahalanobis domain, KernelSHAP, ParEGO BO | `src/oxidelab/ml_pipeline.py`, `src/oxidelab/bayesian_opt.py` |

## Verified Benchmark Results (Seed 42)

All metrics below come directly from running `python3 -m oxidelab run --seed 42` (`artifacts/reports/pipeline_summary.json`):

| Stage | Metric | Result | Reference or Baseline |
| :--- | :--- | :--- | :--- |
| TGA Kinetics | OFW / KAS / Friedman mean Ea | `165.7 / 163.7 / 164.3 kJ/mol` | True `164.0 kJ/mol` |
| TGA Kinetics | Kissinger peak Ea | `144.7 kJ/mol` (`R2 = 0.9998`) | Single peak shift check |
| XRD Metrology | Spurr Myers rutile fraction | `28.9%` | True `28.0%` |
| XRD Microstructure | Williamson Hall size and strain | `20.4 nm`, `0.0033` | True `17.5 nm`, `0.0024` |
| Optical Tauc | Indirect band gap / Urbach tail | `2.92 eV` / `148 meV` | True `2.96 eV` |
| FESEM CV | Detected grains / mean diameter | `124` grains / `20.71 nm` | True `125` / `20.98 nm` |
| HRTEM 2D FFT | Dominant lattice spacing | `3.550 A` (`Anatase (101)`) | `0.85%` error vs `3.520 A` |
| ML Ablation | Best multi fidelity physics RMSE / R2 | `0.0837` / `0.7897` (RandomForest) | Best processing only: `0.1501` / `0.3230` (XGBoost) |
| GPR Calibration | 95% interval coverage / NLPD | `89.3%` / `0.737` negative | Out of fold lab cohort |
| Explainability | Top KernelSHAP driver | `thermal_budget_index` | Exact efficiency axiom tested |
| Active Learning | ParEGO BO final hypervolume | `0.4026` | `+41.7%` vs LHS `0.2840` and Random `0.2618` |

Adding Materials Studio physics descriptors and multi fidelity literature weighting reduced cross validated RMSE by **44.2%** relative to processing parameters alone.

## Generated Figures

### 1. Multi Rate TGA Isoconversional Kinetics
![TGA Kinetics](artifacts/figures/01_tga_isoconversional_kinetics.png)

### 2. Phase Transformation JMAK Curves and TTT Map
![JMAK and TTT](artifacts/figures/02_jmak_ttt_diagram.png)

### 3. XRD Deconvolution, Williamson Hall, and Tauc Band Gap
![XRD and Tauc](artifacts/figures/03_xrd_deconvolution_tauc.png)

### 4. Automated FESEM Grain Metrology and HRTEM FFT Lattice Matching
![Microscopy CV](artifacts/figures/04_microscopy_cv_metrology.png)

### 5. Physics Informed ML Ablation and GPR Uncertainty Parity
![ML Ablation](artifacts/figures/05_ml_ablation_parity_uncertainty.png)

### 6. KernelSHAP Drivers and Kröger Vink Brouwer Defect Diagram
![SHAP and Brouwer](artifacts/figures/06_shap_explainability_and_brouwer.png)

### 7. Multi Objective Bayesian Optimization and Pareto Frontier
![Pareto and BO](artifacts/figures/07_pareto_active_learning.png)

## Quickstart

```bash
git clone https://github.com/SriramManda/OxideLabML.git
cd OxideLabML
python3 -m pip install -e .
python3 -m unittest discover -s tests -v
python3 -m oxidelab run --seed 42
```

Individual commands for real laboratory instrument exports:

```bash
python3 -m oxidelab doe --n-samples 24 --system tio2
python3 -m oxidelab analyze-tga data/benchmark/raw_signals/tga_multirate_chitosan_tio2.csv
python3 -m oxidelab analyze-xrd data/benchmark/raw_signals/xrd_sample_doped_tio2.csv
python3 -m oxidelab analyze-sem data/benchmark/raw_signals/fesem_sample_doped_tio2.png --nm-per-px 0.8
python3 -m oxidelab materials-studio --system tio2
python3 -m oxidelab ingest --out docs/gitingest_digest.txt
```

Optional Streamlit interface:

```bash
pip install -r requirements_optional.txt
streamlit run app_streamlit.py
```

## Documentation Index

* [docs/architecture.md](docs/architecture.md): Mermaid system flowchart, sequence diagram, and GitDiagram links
* [docs/theory_and_equations.md](docs/theory_and_equations.md): Mathematical derivations for kinetics, defects, metrology, and Bayesian Optimization
* [docs/lab_protocol_sop.md](docs/lab_protocol_sop.md): Sol gel synthesis safety, stoichiometry, and equipment efficient characterization plan
* [docs/viva_and_interview_guide.md](docs/viva_and_interview_guide.md): Academic defense questions and semiconductor engineering talking points
* [materials_studio/README.md](materials_studio/README.md): CASTEP, DMol3, Forcite PerlScript, and Amorphous Cell setup instructions

## Verification

Unit tests in `tests/` verify exact physical and statistical invariants across 15 test cases:

* Multi rate TGA activation energy recovery across Kissinger, OFW, and KAS
* JMAK Avrami exponent recovery and Kröger Vink charge neutrality conservation
* Spurr Myers limits, exact tetragonal lattice refinement, and XRD phase recovery
* FESEM grain diameter recovery and HRTEM 2D FFT plane matching
* Tauc band gap extraction, Materials Studio log parsers, and scissors calibration
* KernelSHAP efficiency axiom (`base + sum(phi) == f(x)` within `1e-6`)
* Exact 2D Pareto non dominated sorting, hypervolume integration, DoE stoichiometry, and full pipeline smoke test

## Citation and License

Distributed under the [MIT License](LICENSE). Academic citation metadata is provided in [CITATION.cff](CITATION.cff).
