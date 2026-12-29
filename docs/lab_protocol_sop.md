# Laboratory Synthesis and Characterization Standard Operating Procedure

This protocol connects the digital pipeline in `OxideLabML` directly to a university wet chemistry and furnace setup.

## 1. Safety Notes

* Handle titanium(IV) isopropoxide (`TTIP`), metal nitrates, and chlorides inside a fume hood with nitrile gloves and splash goggles.
* Verify furnace ventilation during biopolymer pyrolysis (`250 C` to `420 C`) to exhaust organic volatiles safely.

## 2. Batch Preparation (2 g Target Oxide)

1. Generate the randomized run table and precursor weights:
   ```bash
   python3 -m oxidelab doe --n-samples 24 --system tio2 --out artifacts/reports/doe_batch_plan.csv
   ```
2. Dissolve the selected biopolymer (`chitosan` in 1% acetic acid, `PVA` or `cellulose_nc` in deionized water) at `60 C` until clear.
3. Add dopant precursor salt according to `dopant_precursor_g` and stir for 30 min.
4. Slowly add `TTIP` dissolved in anhydrous ethanol under vigorous stirring, adjust pH per the DoE sheet using diluted `HNO3` or `NH4OH`, and age 12 h.
5. Dry the gel at `90 C` for 12 h, lightly grind in an agate mortar, and calcine using the target ramp rate, temperature, and dwell time in air (or `N2` for nitrogen doping).

## 3. Characterization Plan (Optimized for Tight Equipment Hours)

* **TGA (all screening precursors):** Run 3 heating rates (`5`, `10`, `20 C/min`) from `30 C` to `700 C` under `50 mL/min` flow.
* **XRD (all 24 DoE samples):** `Cu K alpha` (`1.5406 A`), `20 deg` to `70 deg` `2 theta`, step `0.02 deg`, dwell `1 s/step`.
* **UV Vis DRS (all samples):** `260 nm` to `620 nm` with `BaSO4` baseline for Tauc and Urbach energy extraction.
* **FESEM (10 to 12 strategic samples):** Baseline, median, high dopant, high biopolymer, and top 3 Bayesian Optimization picks with calibrated scale bar recorded as `nm/px`.
* **HRTEM and SAED (3 to 4 samples only):** Undoped reference, best BO champion, and one over doped failure control to keep microscopy hours economical.

## 4. Substituting Real Instrument Data

Replace the CSV and PNG files inside `data/benchmark/` using matching column headers (`heating_rate_c_min, temp_c, mass_pct` for TGA; `two_theta_deg, intensity_counts` for XRD; `wavelength_nm, absorbance` for UV Vis), then run the individual CLI commands or full pipeline.
