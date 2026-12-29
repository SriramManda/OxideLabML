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
| TGA Kinetics | OFW / KAS / Friedman mean Ea | `165.7 / 163.7 / 164.5 kJ/mol` | True `164.0 kJ/mol` |
| TGA Kinetics | Kissinger peak Ea | `166.6 kJ/mol` (`R2 = 0.9993`) | `1.55%` error (subgrid peak) |
| TGA Mechanism | Coats Redfern common alpha AICc | `F1` ranked #1 (`rmse_alpha = 0.0049`) | `A3` demoted to #6 (`0.0588`) |
| XRD Metrology | Spurr Myers rutile fraction | `28.9%` | True `28.0%` |
| XRD Microstructure | Williamson Hall size and strain | `20.4 nm`, `0.0033` | True `17.5 nm`, `0.0024` |
| Optical Tauc | Indirect band gap / Urbach tail | `2.92 eV` / `128 meV` | True `2.96 eV` (weighted Urbach) |
| FESEM CV | Detected grains / mean diameter | `124` grains / `20.71 nm` | True `125` / `20.98 nm` |
| HRTEM 2D FFT | Dominant lattice spacing | `3.519 A` (`Anatase (101)`) | `0.04%` error vs `3.520 A` |
| ML Ablation (5x3 CV) | Best multi fidelity physics RMSE / R2 | `0.0926` / `0.6700` (RandomForest) | Best processing only: `0.1396` / `0.2514` (SVR_RBF) |
| GPR Calibration | 95% interval coverage / NLPD | `92.9%` / `0.900` negative | Heteroscedastic multi fidelity GPR |
| Explainability | Top KernelSHAP driver | `calcination_temp_c` | Exact efficiency axiom tested |
| Active Learning | ParEGO BO final hypervolume | `0.3333` | `+42.8%` vs Random `0.2333` and LHS `0.2312` |

Adding Materials Studio physics descriptors and heteroscedastic multi fidelity literature weighting reduced 15 fold repeated cross validated RMSE by **33.6%** relative to processing parameters alone, with **0** solver warnings and full `TiO2` plus hexagonal `AZO` wurtzite support.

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

Unit tests in `tests/` verify exact physical and statistical invariants across 21 test cases:

* Multi rate TGA activation energy recovery (`Kissinger < 4%` error via subgrid peak interpolation)
* Common alpha space Coats Redfern `AICc` ranking selecting `F1` over `A3`
* Exact `CASTEP` supercell stoichiometry (`48` atom `Ti15NbO32` and `32` atom `Zn15AlO16`)
* Host oxygen vacancy anchoring and anionic `N3-` substitution on the `O2-` sublattice
* `JMAK` Avrami exponent recovery and `Kröger Vink` charge neutrality conservation
* `Spurr Myers` limits, tetragonal `TiO2`, and hexagonal wurtzite `AZO` XRD refinement
* `FESEM` grain diameter plus porosity recovery and zero padded `HRTEM` `FFT` (`< 0.6%` error)
* Indirect and direct `Tauc` band gap extraction, Materials Studio parsers, and scissors shift
* `KernelSHAP` efficiency axiom (`base + sum(phi) == f(x)` within `1e-6`), HTML escaping, burnout gate, and `TiO2`/`AZO` end to end smoke tests

## Citation and License

Distributed under the [MIT License](LICENSE). Academic citation metadata is provided in [CITATION.cff](CITATION.cff).
