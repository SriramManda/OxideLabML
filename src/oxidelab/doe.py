"""Maximin Latin Hypercube DoE generator and stoichiometric lab precursor calculator."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import qmc

from oxidelab.config import (
    BIOPOLYMER_LIBRARY,
    DOPANT_LIBRARY,
    MATERIAL_SYSTEMS,
    ProcessBounds,
)


def calculate_precursor_masses_g(
    material_system: str,
    dopant_element: str,
    dopant_at_pct: float,
    biopolymer_wt_pct: float,
    target_oxide_mass_g: float = 2.0,
) -> dict:
    """Compute bench scale precursor masses for sol gel synthesis of target oxide mass."""
    mat = MATERIAL_SYSTEMS[material_system]
    dop = DOPANT_LIBRARY[dopant_element]
    oxide_mm = 79.866 if material_system == "tio2" else 81.38
    moles_host = target_oxide_mass_g / oxide_mm

    host_precursor_g = moles_host * mat.host_precursor_molar_mass_g_mol
    if dopant_element == "none" or dopant_at_pct <= 0.0 or dop.dopant_ions_per_mol_precursor == 0:
        dopant_precursor_g = 0.0
    else:
        moles_dopant = moles_host * (dopant_at_pct / 100.0) / max(1.0 - dopant_at_pct / 100.0, 0.5)
        dopant_precursor_g = (moles_dopant / dop.dopant_ions_per_mol_precursor) * dop.precursor_molar_mass_g_mol

    biopolymer_g = target_oxide_mass_g * (biopolymer_wt_pct / 100.0)
    return {
        "host_precursor_name": mat.host_precursor_name,
        "host_precursor_g": round(float(host_precursor_g), 4),
        "dopant_precursor_name": dop.precursor_name,
        "dopant_precursor_g": round(float(dopant_precursor_g), 4),
        "biopolymer_g": round(float(biopolymer_g), 4),
    }


def generate_lhs_doe_plan(
    n_samples: int = 24,
    material_system: str = "tio2",
    bounds: ProcessBounds = ProcessBounds(),
    dopants: Sequence[str] = ("none", "Fe", "Nb", "Cu", "N"),
    biopolymers: Sequence[str] = ("none", "chitosan", "PVA", "cellulose_nc"),
    seed: int = 42,
    include_replicates: int = 2,
) -> pd.DataFrame:
    """Generate a space filling Latin Hypercube experimental batch plan with randomized order."""
    rng = np.random.default_rng(seed)
    sampler = qmc.LatinHypercube(d=6, optimization="random-cd", seed=seed)
    unit = sampler.random(n=n_samples)

    lows = np.array(
        [
            bounds.dopant_at_pct[0],
            bounds.biopolymer_wt_pct[0],
            bounds.calcination_temp_c[0],
            bounds.ramp_rate_c_min[0],
            bounds.dwell_time_min[0],
            bounds.ph[0],
        ]
    )
    highs = np.array(
        [
            bounds.dopant_at_pct[1],
            bounds.biopolymer_wt_pct[1],
            bounds.calcination_temp_c[1],
            bounds.ramp_rate_c_min[1],
            bounds.dwell_time_min[1],
            bounds.ph[1],
        ]
    )
    scaled = qmc.scale(unit, lows, highs)

    rows: List[dict] = []
    for i in range(n_samples):
        dop = str(dopants[i % len(dopants)])
        bio = str(biopolymers[(i * 3) % len(biopolymers)])
        dop_at = 0.0 if dop == "none" else float(round(max(scaled[i, 0], 0.4), 2))
        bio_wt = 0.0 if bio == "none" else float(round(max(scaled[i, 1], 0.8), 2))
        stoich = calculate_precursor_masses_g(material_system, dop, dop_at, bio_wt)
        rows.append(
            {
                "sample_id": f"OX{i + 1:03d}",
                "material_system": material_system,
                "dopant_element": dop,
                "dopant_at_pct": dop_at,
                "biopolymer_type": bio,
                "biopolymer_wt_pct": bio_wt,
                "calcination_temp_c": float(round(scaled[i, 2], 1)),
                "ramp_rate_c_min": float(round(scaled[i, 3], 1)),
                "dwell_time_min": float(round(scaled[i, 4], 0)),
                "ph": float(round(scaled[i, 5], 2)),
                "atmosphere": "air" if dop != "N" else "low_O2_N2",
                "is_replicate": False,
                **stoich,
            }
        )

    # Add randomized control replicates to measure experimental noise variance
    for r in range(min(include_replicates, n_samples)):
        base = dict(rows[r])
        base["sample_id"] = f"OX{n_samples + r + 1:03d}_REP"
        base["is_replicate"] = True
        rows.append(base)

    df = pd.DataFrame(rows)
    run_order = rng.permutation(len(df)) + 1
    df.insert(0, "randomized_run_order", run_order)
    df = df.sort_values("randomized_run_order").reset_index(drop=True)
    return df
