"""Optional Streamlit web interface for OxideLabML.

Run with:
    streamlit run app_streamlit.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from oxidelab.config import BIOPOLYMER_LIBRARY, DOPANT_LIBRARY
from oxidelab.materials_studio import compute_physics_descriptors
from oxidelab.thermo_kinetics import compute_thermal_budget, grain_size_evolution, jmak_fraction

st.set_page_config(page_title="OxideLabML Digital Twin", layout="wide")
st.title("OxideLabML Semiconductor Process Digital Twin")
st.caption("Physics informed phase transformation, characterization metrology, and Bayesian Optimization explorer")

col1, col2, col3 = st.columns(3)
with col1:
    dopant = st.selectbox("Dopant element", list(DOPANT_LIBRARY.keys()), index=2)
    dopant_pct = st.slider("Dopant concentration (at%)", 0.0, 5.0, 2.0, 0.2)
with col2:
    bio = st.selectbox("Biopolymer template", list(BIOPOLYMER_LIBRARY.keys()), index=1)
    bio_pct = st.slider("Biopolymer loading (wt%)", 0.0, 12.0, 5.0, 0.5)
with col3:
    temp_c = st.slider("Calcination temperature (C)", 380.0, 760.0, 520.0, 5.0)
    ramp = st.slider("Ramp rate (C/min)", 2.0, 15.0, 8.0, 0.5)
    dwell = st.slider("Dwell time (min)", 30.0, 240.0, 90.0, 5.0)

desc = compute_physics_descriptors("tio2", dopant, dopant_pct, bio, bio_pct)
bud = compute_thermal_budget(temp_c, ramp, dwell)
eq_dwell = dwell + 35.0 / max(ramp, 1.0)
rutile = float(jmak_fraction(eq_dwell, temp_c, ea_kj_mol=235.0 + 12.0 * desc["pore_pinning_index"], k0_per_min=2.4e13, avrami_n=1.85))
grain = grain_size_evolution(6.6, temp_c, eq_dwell, dopant_drag_factor=desc["grain_drag_factor"], biopolymer_pinning=desc["pore_pinning_index"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted Rutile Fraction", f"{rutile * 100:.1f}%")
m2.metric("Estimated Grain Size", f"{grain:.1f} nm")
m3.metric("Furnace Energy", f"{bud['estimated_kwh_per_kg']:.1f} kWh/kg")
m4.metric("DFT Oxygen Vacancy Ef", f"{desc['dft_ov_eform_ev']:.2f} eV")

summary_path = Path("artifacts/reports/pipeline_summary.json")
if summary_path.exists():
    st.subheader("Latest Pipeline Run Metrics")
    st.json(json.loads(summary_path.read_text(encoding="utf-8")))

rec_path = Path("artifacts/reports/recommended_next_batch.csv")
if rec_path.exists():
    st.subheader("Recommended Next Batch Recipes")
    st.dataframe(pd.read_csv(rec_path), use_container_width=True)
