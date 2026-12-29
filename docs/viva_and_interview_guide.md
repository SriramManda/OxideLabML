# Viva Examination and Semiconductor Industry Interview Guide

## Questions Professors Commonly Ask

1. **Why not train a deep neural network directly on 28 lab samples?**
   Small laboratory datasets severely overfit high capacity neural networks. `OxideLabML` solves this via physics descriptors from Materials Studio, multi fidelity sample weighting combining literature priors with controlled DoE data, Gaussian Process uncertainty bands, and cross validated ablation comparisons.
2. **Are the bundled CSV metrics measured on physical hardware?**
   No. Every bundled dataset is explicitly tagged `synthetic_mechanistic_benchmark` and generated from coupled Arrhenius, JMAK, Kröger Vink, Bragg, and Tauc equations so the entire software and metrology workflow can be validated transparently before substituting real XRD, TGA, FESEM, TEM, and UV Vis exports.
3. **Why run three TGA heating rates instead of one?**
   Single rate Coats Redfern fits suffer from the kinetic compensation effect between $E_a$ and $A$. Isoconversional methods (`OFW`, `KAS`, `Friedman`) across at least 3 rates extract model free $E_a(\alpha)$ and reveal multistep decomposition shifts.
4. **How do Materials Studio simulations strengthen machine learning?**
   Rather than presenting DFT and ML as disconnected chapters, quantitative outputs (dopant formation energy, oxygen vacancy formation energy, band gap shift, MD adsorption energy, and fractional free volume) enter the ML feature matrix directly, improving generalization and physical interpretability.

## Semiconductor Industry Talking Points

* **Thermal budget optimization:** Framing furnace ramp rate, dwell time, and setpoint through an integrated Arrhenius thermal budget mirrors CMOS back end and oxide thin film processing KPIs.
* **Automated metrology:** Marker seeded FESEM segmentation and 2D FFT HRTEM fringe matching automate defect density, grain polydispersity, and interplanar spacing measurements comparable to fab yield workflows.
* **Uncertainty aware decision making:** Mahalanobis applicability domain checks plus GPR `PICP95` calibration ensure the model warns engineers before extrapolating outside validated process recipes.
* **Sample efficiency:** Closed loop ParEGO Bayesian Optimization quantifies Pareto hypervolume gain against Latin Hypercube and Random Search, cutting furnace iterations needed to hit target specifications.
