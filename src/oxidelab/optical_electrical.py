"""Optical UV Vis Tauc band gap, Urbach disorder tail, and semiconductor figures of merit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.stats import linregress

from oxidelab.config import HC_EV_NM


@dataclass
class TaucResult:
    """Optical band gap and disorder tail energy extracted from UV Vis spectroscopy."""

    photon_energy_ev: np.ndarray
    tauc_y: np.ndarray
    bandgap_ev: float
    urbach_energy_mev: float
    fit_slope: float
    fit_intercept: float
    fit_r_squared: float
    transition_type: str


def simulate_uvvis_absorbance(
    wavelengths_nm: np.ndarray,
    bandgap_ev: float = 2.98,
    urbach_mev: float = 95.0,
    transition_type: str = "indirect",
    noise_std: float = 0.008,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a physically grounded UV Vis absorbance spectrum with Urbach tail."""
    if rng is None:
        rng = np.random.default_rng(0)
    hv = HC_EV_NM / np.maximum(wavelengths_nm, 1.0)
    # Indirect allowed: (alpha * hv)^(1/2) = B*(hv - Eg) => alpha ~ (hv - Eg)^2 / hv
    # Direct allowed:   (alpha * hv)^2     = B*(hv - Eg) => alpha ~ (hv - Eg)^0.5 / hv
    exponent = 2.0 if transition_type == "indirect" else 0.5
    above = np.maximum(hv - bandgap_ev, 0.0)
    alpha_band = 4.5 * (above ** exponent) / np.maximum(hv, 0.5)
    # Weak exponential Urbach sub band edge below bandgap
    eu_ev = max(urbach_mev / 1000.0, 0.01)
    alpha_tail = 0.065 * np.exp(np.clip((hv - bandgap_ev) / eu_ev, -12.0, 0.0))
    absorbance = alpha_band + alpha_tail + 0.04 + rng.normal(0.0, noise_std, size=hv.shape)
    return np.clip(absorbance, 0.0, 4.0)


def extract_tauc_bandgap(
    wavelengths_nm: np.ndarray,
    absorbance: np.ndarray,
    transition_type: str = "indirect",
    window_points: int = 18,
) -> TaucResult:
    """Extract optical band gap using automated sliding window linear Tauc regression."""
    wl = np.asarray(wavelengths_nm, dtype=float)
    raw_abs = np.asarray(absorbance, dtype=float)
    hv = HC_EV_NM / wl
    order = np.argsort(hv)
    hv = hv[order]
    raw_abs = raw_abs[order]

    baseline = float(np.percentile(raw_abs[: max(8, len(raw_abs) // 8)], 20))
    abs_val = np.maximum(raw_abs - baseline, 1e-5)

    # Indirect allowed: (alpha * hv)^(1/2); Direct allowed: (alpha * hv)^2
    n_pow = 0.5 if transition_type == "indirect" else 2.0
    tauc_y = (abs_val * hv) ** n_pow

    best_score = -1.0
    best_fit = (1.0, -3.0, 0.0)
    y_max = float(np.max(tauc_y))
    n = len(hv)
    w = min(window_points, max(10, n // 10))

    for start in range(0, n - w):
        xs = hv[start : start + w]
        ys = tauc_y[start : start + w]
        if np.mean(ys) < 0.25 * y_max or np.mean(ys) > 0.80 * y_max:
            continue
        reg = linregress(xs, ys)
        if reg.slope <= 0.15:
            continue
        eg_try = -reg.intercept / reg.slope
        if eg_try < 1.2 or eg_try > 4.5:
            continue
        r2 = float(reg.rvalue ** 2)
        score = (r2 ** 4) * float(reg.slope)
        if score > best_score:
            best_score = score
            best_fit = (float(reg.slope), float(reg.intercept), r2)

    slope, intercept, r2 = best_fit
    eg_ev = float(-intercept / max(slope, 1e-8))

    # Weighted log linear regression reduces variance distortion in the weak low absorbance tail
    tail_mask = (hv >= eg_ev - 0.30) & (hv <= eg_ev - 0.02) & (abs_val > 0.008)
    if np.sum(tail_mask) >= 5:
        tx = hv[tail_mask]
        ty = np.log(abs_val[tail_mask])
        tw = np.maximum(abs_val[tail_mask] ** 2, 1e-8)
        coeffs = np.polyfit(tx, ty, deg=1, w=np.sqrt(tw))
        slope_u = float(coeffs[0])
        eu_mev = float(np.clip(1000.0 / max(slope_u, 1.0), 25.0, 260.0))
    else:
        eu_mev = 95.0

    return TaucResult(
        photon_energy_ev=hv,
        tauc_y=tauc_y,
        bandgap_ev=eg_ev,
        urbach_energy_mev=eu_mev,
        fit_slope=slope,
        fit_intercept=intercept,
        fit_r_squared=r2,
        transition_type=transition_type,
    )


def haacke_figure_of_merit(transmittance_frac: float, sheet_resistance_ohm_sq: float) -> float:
    """Compute Haacke transparent conductor figure of merit Phi_TC = T^10 / R_s."""
    return float((np.clip(transmittance_frac, 0.0, 1.0) ** 10) / max(sheet_resistance_ohm_sq, 1e-6))


def semiconductor_performance_score(
    bandgap_ev: float,
    anatase_fraction: float,
    grain_size_nm: float,
    microstrain: float,
    target_bandgap_ev: float = 2.95,
    target_grain_nm: float = 18.0,
) -> float:
    """Composite normalized [0, 1] quality index for doped oxide semiconductor targets."""
    eg_score = float(np.exp(-((bandgap_ev - target_bandgap_ev) / 0.24) ** 2))
    phase_score = float(np.clip(anatase_fraction, 0.0, 1.0))
    grain_score = float(np.exp(-((grain_size_nm - target_grain_nm) / 11.0) ** 2))
    strain_penalty = float(np.exp(-((max(microstrain, 0.0) - 0.0018) / 0.0045) ** 2))
    return float(0.36 * eg_score + 0.30 * phase_score + 0.22 * grain_score + 0.12 * strain_penalty)


def summarize_optical_metrics(tauc: TaucResult) -> Dict[str, float]:
    return {
        "bandgap_ev": tauc.bandgap_ev,
        "urbach_energy_mev": tauc.urbach_energy_mev,
        "tauc_r2": tauc.fit_r_squared,
    }
