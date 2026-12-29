# Architecture and Data Flow

Interactive cloud diagram generated directly from the public GitHub repository:

* **GitDiagram Interactive View:** https://gitdiagram.com/SriramManda/OxideLabML
* **GitDiagram Markdown Export:** https://gitdiagram.com/SriramManda/OxideLabML.md
* **GitIngest LLM Digest View:** https://gitingest.com/SriramManda/OxideLabML

## End to End System Flowchart

```mermaid
flowchart TD
    MS["Materials Studio Bridge\nsrc/oxidelab/materials_studio.py"] --> DESC["DFT and MD Descriptors\nBand gap, E_form, E_ov, E_ads, FFV"]
    DOE["Design of Experiments\nsrc/oxidelab/doe.py"] --> DATA["Benchmark and Lab Data\nsrc/oxidelab/data_generator.py"]
    DESC --> DATA
    DATA --> TGA["TGA Kinetics Engine\nsrc/oxidelab/thermo_kinetics.py"]
    DATA --> XRD["XRD Metrology Engine\nsrc/oxidelab/xrd_analysis.py"]
    DATA --> CV["FESEM and HRTEM CV\nsrc/oxidelab/microscopy_cv.py"]
    DATA --> OPT["UV Vis Tauc Analysis\nsrc/oxidelab/optical_electrical.py"]
    TGA --> ML["Physics Informed ML and KernelSHAP\nsrc/oxidelab/ml_pipeline.py"]
    XRD --> ML
    CV --> ML
    OPT --> ML
    DESC --> ML
    ML --> BO["Multi Objective Bayesian Opt\nsrc/oxidelab/bayesian_opt.py"]
    BO --> VIS["Publication Figure Suite\nsrc/oxidelab/visualization.py"]
    BO --> TWIN["Interactive Digital Twin\nsrc/oxidelab/dashboard.py"]
    CLI["CLI Orchestrator\nsrc/oxidelab/cli.py"] --> DOE
    CLI --> VIS
    CLI --> TWIN
```

## Module Execution Sequence

```mermaid
sequenceDiagram
    participant User
    participant CLI as cli.py
    participant Sim as data_generator.py
    participant Metro as thermo/xrd/cv/optical
    participant ML as ml_pipeline.py
    participant BO as bayesian_opt.py
    participant Out as artifacts/

    User->>CLI: python -m oxidelab run
    CLI->>Sim: Generate prior, DoE, and raw signals
    CLI->>Metro: Extract Ea, phase fraction, D50, d spacing, Eg
    CLI->>ML: Fit 3 regime CV ablation, GPR, and KernelSHAP
    CLI->>BO: Run ParEGO vs Random vs LHS benchmark
    BO-->>Out: Save Pareto front and next batch recipes
    CLI-->>Out: Export 7 PNG figures and digital_twin_report.html
```
