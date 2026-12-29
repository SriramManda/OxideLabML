"""Thermodynamics and kinetics of phase transformation, defect equilibria, and TGA analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from scipy.special import exp1
from scipy.stats import linregress

from oxidelab.config import KB_EV_K, R_GAS_J_MOL_K, R_GAS_KJ_MOL_K


@dataclass
class KineticFitResult:
    """Summary of an Arrhenius or isoconversional regression fit."""

    method: str
    ea_kj_mol: float
    ea_std_kj_mol: float
    pre_exp_factor_per_min: float
    r_squared: float


@dataclass
class IsoconversionalProfile:
    """Conversion dependent activation energy curves across multiple heating rates."""

    alpha_grid: np.ndarray
    ofw_ea_kj_mol: np.ndarray
    kas_ea_kj_mol: np.ndarray
    friedman_ea_kj_mol: np.ndarray
    ofw_r2: np.ndarray
    kas_r2: np.ndarray
    friedman_r2: np.ndarray
    kissinger: KineticFitResult

    def summary_dict(self) -> Dict[str, float]:
        return {
            "kissinger_ea_kj_mol": float(self.kissinger.ea_kj_mol),
            "kissinger_r2": float(self.kissinger.r_squared),
            "ofw_mean_ea_kj_mol": float(np.nanmean(self.ofw_ea_kj_mol)),
            "kas_mean_ea_kj_mol": float(np.nanmean(self.kas_ea_kj_mol)),
            "friedman_mean_ea_kj_mol": float(np.nanmean(self.friedman_ea_kj_mol)),
            "ea_spread_kj_mol": float(np.nanstd(self.kas_ea_kj_mol)),
        }


def simulate_tga_curve(
    temps_c: np.ndarray,
    heating_rate_c_min: float,
    ea_kj_mol: float = 165.0,
    pre_exp_per_min: float = 1.2e12,
    reaction_order: float = 1.35,
    volatile_mass_pct: float = 42.0,
    moisture_mass_pct: float = 4.5,
    noise_std_pct: float = 0.08,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Integrate non isothermal nth order TGA mass loss plus adsorbed moisture desorption.

    Uses a high resolution explicit sub stepping integration of:
        d(alpha)/dT = (A / beta) * exp(minus Ea / (R * T)) * (1 minus alpha)^n
    """
    if rng is None:
        rng = np.random.default_rng(0)

    t_k = temps_c + 273.15
    alpha = np.zeros_like(t_k, dtype=float)
    dalpha_dt = np.zeros_like(t_k, dtype=float)
    ea_j = ea_kj_mol * 1000.0

    for i in range(1, len(t_k)):
        dt_step = t_k[i] - t_k[i - 1]
        n_sub = max(8, int(np.ceil(abs(dt_step) / 0.25)))
        sub_dt = dt_step / n_sub
        a_cur = alpha[i - 1]
        for s in range(n_sub):
            t_mid = t_k[i - 1] + (s + 0.5) * sub_dt
            k_val = pre_exp_per_min * np.exp(-ea_j / (R_GAS_J_MOL_K * t_mid))
            rate = (k_val / max(heating_rate_c_min, 1e-6)) * (max(1.0 - a_cur, 0.0) ** reaction_order)
            a_cur = min(1.0, max(0.0, a_cur + rate * sub_dt))
        alpha[i] = a_cur
        k_end = pre_exp_per_min * np.exp(-ea_j / (R_GAS_J_MOL_K * t_k[i]))
        dalpha_dt[i] = (k_end / max(heating_rate_c_min, 1e-6)) * (max(1.0 - a_cur, 0.0) ** reaction_order)

    # Smooth adsorbed moisture loss around 85 C
    moisture_alpha = 1.0 / (1.0 + np.exp(-(temps_c - 88.0) / 14.0))
    moisture_alpha = (moisture_alpha - moisture_alpha[0]) / max(1.0 - moisture_alpha[0], 1e-6)

    mass_pct = 100.0 - moisture_mass_pct * moisture_alpha - volatile_mass_pct * alpha
    if noise_std_pct > 0:
        mass_pct = mass_pct + rng.normal(0.0, noise_std_pct, size=mass_pct.shape)
    mass_pct = np.clip(mass_pct, 0.0, 100.5)
    dtg_pct_per_c = np.gradient(mass_pct, temps_c)
    return {
        "temp_c": temps_c.astype(float),
        "mass_pct": mass_pct.astype(float),
        "dtg_pct_per_c": dtg_pct_per_c.astype(float),
        "alpha": alpha.astype(float),
        "dalpha_dt_per_c": dalpha_dt.astype(float),
    }


def _extract_conversion_curve(
    temp_c: np.ndarray,
    mass_pct: np.ndarray,
    t_start_c: float = 150.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized main decomposition conversion alpha(T) and SavGol d(alpha)/dT."""
    order = np.argsort(temp_c)
    temp_sorted = np.asarray(temp_c[order], dtype=float)
    mass_sorted = np.asarray(mass_pct[order], dtype=float)
    mask = temp_sorted >= t_start_c
    t_sub = temp_sorted[mask]
    m_sub = mass_sorted[mask]
    if len(t_sub) < 12:
        raise ValueError("Insufficient TGA points above t_start_c for kinetic extraction.")
    m_init = float(np.percentile(m_sub[: max(3, len(m_sub) // 25)], 90))
    m_final = float(np.percentile(m_sub[-max(3, len(m_sub) // 25) :], 10))
    denom = max(m_init - m_final, 1e-6)
    alpha = np.clip((m_init - m_sub) / denom, 0.0, 1.0)
    alpha_mono = np.maximum.accumulate(alpha)
    dt_med = float(np.median(np.diff(t_sub)))
    # Odd Savitzky Golay window spanning roughly 18 C preserves peak position while denoising
    win = int(max(5, round(18.0 / max(dt_med, 0.1))))
    if win % 2 == 0:
        win += 1
    win = min(win, len(t_sub) if len(t_sub) % 2 == 1 else len(t_sub) - 1)
    if win >= 5:
        alpha_smooth = savgol_filter(alpha_mono, window_length=win, polyorder=2)
        dalpha_dt = np.maximum(savgol_filter(alpha_mono, window_length=win, polyorder=2, deriv=1, delta=dt_med), 1e-9)
    else:
        alpha_smooth = alpha_mono
        dalpha_dt = np.maximum(np.gradient(alpha_smooth, t_sub), 1e-9)
    return t_sub, np.clip(alpha_mono, 0.0, 1.0), dalpha_dt


def _subgrid_peak_temp(t_arr: np.ndarray, y_arr: np.ndarray) -> float:
    """Estimate continuous DTG peak temperature via parabolic interpolation around discrete max."""
    idx = int(np.argmax(y_arr))
    if 0 < idx < len(t_arr) - 1:
        y0, y1, y2 = float(y_arr[idx - 1]), float(y_arr[idx]), float(y_arr[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
            step = 0.5 * (float(t_arr[idx + 1]) - float(t_arr[idx - 1]))
            return float(t_arr[idx]) + delta * step
    return float(t_arr[idx])


def kissinger_analysis(
    heating_rates_c_min: Sequence[float],
    peak_temps_c: Sequence[float],
) -> KineticFitResult:
    """Estimate global activation energy and pre exponential factor via Kissinger plot."""
    betas = np.asarray(heating_rates_c_min, dtype=float)
    t_pk = np.asarray(peak_temps_c, dtype=float) + 273.15
    x = 1.0 / t_pk
    y = np.log(betas / (t_pk ** 2))
    reg = linregress(x, y)
    ea_kj = float(-reg.slope * R_GAS_KJ_MOL_K)
    ea_std = float(reg.stderr * R_GAS_KJ_MOL_K) if reg.stderr is not None else 0.0
    ea_j = ea_kj * 1000.0
    a_factor = float(np.exp(reg.intercept) * (ea_j / R_GAS_J_MOL_K))
    return KineticFitResult(
        method="Kissinger",
        ea_kj_mol=ea_kj,
        ea_std_kj_mol=ea_std,
        pre_exp_factor_per_min=a_factor,
        r_squared=float(reg.rvalue ** 2),
    )


def run_isoconversional_kinetics(
    curves: Dict[float, Dict[str, np.ndarray]],
    alpha_grid: Optional[np.ndarray] = None,
    t_start_c: float = 150.0,
) -> IsoconversionalProfile:
    """Run Kissinger, Ozawa Flynn Wall (OFW), KAS, and Friedman methods on TGA curves.

    Parameters
    ----------
    curves:
        Mapping from heating rate (C/min) to dict containing ``temp_c`` and ``mass_pct``.
    """
    if len(curves) < 3:
        raise ValueError("At least 3 heating rates are required for isoconversional kinetics.")
    if alpha_grid is None:
        alpha_grid = np.linspace(0.15, 0.85, 15)

    betas = np.array(sorted(curves.keys()), dtype=float)
    peak_temps_c: List[float] = []
    t_at_alpha = np.zeros((len(betas), len(alpha_grid)), dtype=float)
    rate_at_alpha = np.zeros((len(betas), len(alpha_grid)), dtype=float)

    for i, beta in enumerate(betas):
        temp_c = np.asarray(curves[beta]["temp_c"], dtype=float)
        mass_pct = np.asarray(curves[beta]["mass_pct"], dtype=float)
        t_sub, alpha_mono, dalpha_dt = _extract_conversion_curve(temp_c, mass_pct, t_start_c=t_start_c)
        peak_temps_c.append(_subgrid_peak_temp(t_sub, dalpha_dt))
        # Unique monotonic values for stable interpolation
        _, unique_idx = np.unique(alpha_mono, return_index=True)
        a_u = alpha_mono[unique_idx]
        t_u = t_sub[unique_idx] + 273.15
        r_u = dalpha_dt[unique_idx]
        t_at_alpha[i, :] = np.interp(alpha_grid, a_u, t_u)
        rate_at_alpha[i, :] = np.interp(alpha_grid, a_u, r_u)

    kiss = kissinger_analysis(betas, peak_temps_c)

    ofw_ea = np.zeros(len(alpha_grid))
    kas_ea = np.zeros(len(alpha_grid))
    fri_ea = np.zeros(len(alpha_grid))
    ofw_r2 = np.zeros(len(alpha_grid))
    kas_r2 = np.zeros(len(alpha_grid))
    fri_r2 = np.zeros(len(alpha_grid))

    for j in range(len(alpha_grid)):
        t_col = t_at_alpha[:, j]
        r_col = np.maximum(rate_at_alpha[:, j], 1e-12)
        x = 1.0 / t_col

        # OFW (Doyle approximation): d ln(beta) / d(1/T) = minus 1.052 * Ea / R
        reg_ofw = linregress(x, np.log(betas))
        ofw_ea[j] = -reg_ofw.slope * R_GAS_KJ_MOL_K / 1.052
        ofw_r2[j] = reg_ofw.rvalue ** 2

        # KAS: d ln(beta / T^2) / d(1/T) = minus Ea / R
        reg_kas = linregress(x, np.log(betas / (t_col ** 2)))
        kas_ea[j] = -reg_kas.slope * R_GAS_KJ_MOL_K
        kas_r2[j] = reg_kas.rvalue ** 2

        # Friedman differential: d ln(beta * d(alpha)/dT) / d(1/T) = minus Ea / R
        reg_fri = linregress(x, np.log(betas * r_col))
        fri_ea[j] = -reg_fri.slope * R_GAS_KJ_MOL_K
        fri_r2[j] = reg_fri.rvalue ** 2

    return IsoconversionalProfile(
        alpha_grid=alpha_grid,
        ofw_ea_kj_mol=ofw_ea,
        kas_ea_kj_mol=kas_ea,
        friedman_ea_kj_mol=fri_ea,
        ofw_r2=ofw_r2,
        kas_r2=kas_r2,
        friedman_r2=fri_r2,
        kissinger=kiss,
    )


def _coats_redfern_g(alpha: np.ndarray, model: str) -> np.ndarray:
    """Integral reaction models g(alpha) for Coats Redfern mechanism screening."""
    a = np.clip(alpha, 1e-5, 1.0 - 1e-5)
    if model == "F1":
        return -np.log(1.0 - a)
    if model == "F2":
        return (1.0 / (1.0 - a)) - 1.0
    if model == "A2":
        return (-np.log(1.0 - a)) ** 0.5
    if model == "A3":
        return (-np.log(1.0 - a)) ** (1.0 / 3.0)
    if model == "R3":
        return 1.0 - (1.0 - a) ** (1.0 / 3.0)
    if model == "D3":
        return (1.0 - (1.0 - a) ** (1.0 / 3.0)) ** 2
    raise ValueError(f"Unsupported mechanism model: {model}")


def _coats_redfern_g_inverse(g_val: np.ndarray, model: str) -> np.ndarray:
    """Analytical inverse alpha = g^{-1}(k_int) for common scale AICc comparison."""
    g = np.maximum(g_val, 0.0)
    if model == "F1":
        return 1.0 - np.exp(-np.clip(g, 0.0, 50.0))
    if model == "F2":
        return 1.0 - 1.0 / (1.0 + g)
    if model == "A2":
        return 1.0 - np.exp(-np.clip(g ** 2, 0.0, 50.0))
    if model == "A3":
        return 1.0 - np.exp(-np.clip(g ** 3, 0.0, 50.0))
    if model == "R3":
        return 1.0 - np.maximum(1.0 - g, 0.0) ** 3
    if model == "D3":
        return 1.0 - np.maximum(1.0 - np.sqrt(g), 0.0) ** 3
    raise ValueError(f"Unsupported mechanism model: {model}")


def _arrhenius_integral_p(u: np.ndarray) -> np.ndarray:
    """Exact Arrhenius temperature integral p(u) = exp(-u)/u - E1(u) for u = Ea/(R*T)."""
    u_safe = np.maximum(u, 1e-3)
    return np.exp(-u_safe) / u_safe - exp1(u_safe)


def coats_redfern_screen(
    temp_c: np.ndarray,
    mass_pct: np.ndarray,
    heating_rate_c_min: float,
    models: Iterable[str] = ("F1", "F2", "A2", "A3", "R3", "D3"),
    t_start_c: float = 150.0,
    reference_ea_kj_mol: Optional[float] = None,
) -> List[Dict[str, float | str]]:
    """Rank solid state decomposition mechanisms in COMMON alpha space (valid AICc comparison).

    Avoids the statistical flaw of comparing AICc across nonlinearly transformed
    dependent variables ln(g(alpha)/T^2) with different Jacobians.
    """
    t_sub, alpha_mono, _ = _extract_conversion_curve(temp_c, mass_pct, t_start_c=t_start_c)
    mask = (alpha_mono >= 0.08) & (alpha_mono <= 0.92)
    t_k = t_sub[mask] + 273.15
    a_sel = alpha_mono[mask]
    x = 1.0 / t_k

    rows: List[Dict[str, float | str]] = []
    for model in models:
        g_val = np.maximum(_coats_redfern_g(a_sel, model), 1e-12)
        y = np.log(g_val / (t_k ** 2))
        reg = linregress(x, y)
        ea_kj = float(-reg.slope * R_GAS_KJ_MOL_K)
        ea_j = ea_kj * 1000.0
        t_mean_k = float(np.mean(t_k))
        cr_corr = max(1.0 - (2.0 * R_GAS_J_MOL_K * t_mean_k) / max(ea_j, 1.0), 0.5)
        a_factor = float(np.exp(reg.intercept) * heating_rate_c_min * ea_j / (R_GAS_J_MOL_K * cr_corr))

        # Back transform onto common original conversion alpha scale via exact Arrhenius integral
        u = ea_j / (R_GAS_J_MOL_K * t_k)
        g_pred = (a_factor * ea_j / (max(heating_rate_c_min, 1e-6) * R_GAS_J_MOL_K)) * _arrhenius_integral_p(u)
        alpha_pred = _coats_redfern_g_inverse(g_pred, model)
        resid_alpha = a_sel - alpha_pred
        rss_alpha = float(np.sum(resid_alpha ** 2))
        rmse_alpha = float(np.sqrt(np.mean(resid_alpha ** 2)))
        n = len(a_sel)
        k_params = 2
        aicc_alpha = float(
            n * np.log(max(rss_alpha / n, 1e-18)) + 2 * k_params + (2 * k_params * (k_params + 1)) / max(n - k_params - 1, 1)
        )
        ea_dev_pct = (
            float(abs(ea_kj - reference_ea_kj_mol) / max(reference_ea_kj_mol, 1e-6) * 100.0)
            if reference_ea_kj_mol is not None
            else 0.0
        )
        rows.append(
            {
                "model": model,
                "ea_kj_mol": ea_kj,
                "pre_exp_per_min": a_factor,
                "r_squared_cr": float(reg.rvalue ** 2),
                "rmse_alpha": rmse_alpha,
                "aicc": aicc_alpha,
                "ea_vs_kas_pct": ea_dev_pct,
            }
        )
    rows.sort(key=lambda r: float(r["aicc"]))
    return rows


def estimate_biopolymer_burnout_temp_c(
    biopolymer_activation_ea_kj_mol: float,
    peak_decomp_c: float,
    dwell_time_min: float = 30.0,
) -> float:
    """Estimate minimum annealing temperature (C) for >=98% biopolymer burnout from TGA peak."""
    if peak_decomp_c <= 250.0:
        return 380.0
    # Empirical Arrhenius shift from peak loss (~10 C/min ramp) to isothermal burnout floor
    shift = 128.0 - 14.0 * np.log10(max(dwell_time_min, 10.0) / 30.0) + 0.05 * (biopolymer_activation_ea_kj_mol - 150.0)
    return float(np.clip(peak_decomp_c + shift, 380.0, 510.0))


def jmak_fraction(
    time_min: np.ndarray | float,
    temp_c: np.ndarray | float,
    ea_kj_mol: float,
    k0_per_min: float = 1.8e15,
    avrami_n: float = 2.2,
) -> np.ndarray:
    """Compute transformed phase fraction using the JMAK (Avrami) equation."""
    t_arr = np.asarray(time_min, dtype=float)
    tk = np.asarray(temp_c, dtype=float) + 273.15
    k_val = k0_per_min * np.exp(-(ea_kj_mol * 1000.0) / (R_GAS_J_MOL_K * tk))
    return 1.0 - np.exp(-((k_val * np.maximum(t_arr, 0.0)) ** avrami_n))


def fit_avrami_parameters(time_min: np.ndarray, fraction: np.ndarray) -> Tuple[float, float, float]:
    """Fit Avrami exponent n and rate constant k from isothermal transformation data."""
    mask = (time_min > 0) & (fraction > 0.02) & (fraction < 0.98)
    x = np.log(time_min[mask])
    y = np.log(-np.log(1.0 - fraction[mask]))
    reg = linregress(x, y)
    n_fit = float(reg.slope)
    k_fit = float(np.exp(reg.intercept / max(n_fit, 1e-8)))
    return n_fit, k_fit, float(reg.rvalue ** 2)


def compute_ttt_curves(
    temps_c: np.ndarray,
    ea_kj_mol: float,
    k0_per_min: float = 1.8e15,
    avrami_n: float = 2.2,
    fractions: Sequence[float] = (0.01, 0.50, 0.99),
) -> Dict[float, np.ndarray]:
    """Generate Time Temperature Transformation (TTT) isofraction curves in minutes."""
    tk = np.asarray(temps_c, dtype=float) + 273.15
    k_val = k0_per_min * np.exp(-(ea_kj_mol * 1000.0) / (R_GAS_J_MOL_K * tk))
    result: Dict[float, np.ndarray] = {}
    for f in fractions:
        t_min = ((-np.log(1.0 - f)) ** (1.0 / avrami_n)) / np.maximum(k_val, 1e-30)
        result[float(f)] = t_min
    return result


def grain_size_evolution(
    initial_nm: float,
    temp_c: float,
    dwell_time_min: float,
    q_growth_kj_mol: float = 118.0,
    k0_nm_m_per_min: float = 4.2e11,
    growth_exponent_m: float = 3.0,
    dopant_drag_factor: float = 1.0,
    biopolymer_pinning: float = 0.0,
) -> float:
    """Predict final nanocrystal size via thermally activated grain growth with drag and pinning."""
    tk = temp_c + 273.15
    effective_k0 = k0_nm_m_per_min / max(dopant_drag_factor * (1.0 + 1.8 * biopolymer_pinning), 0.1)
    delta = effective_k0 * max(dwell_time_min, 0.0) * np.exp(-(q_growth_kj_mol * 1000.0) / (R_GAS_J_MOL_K * tk))
    return float((initial_nm ** growth_exponent_m + delta) ** (1.0 / growth_exponent_m))


def compute_thermal_budget(
    calcination_temp_c: float,
    ramp_rate_c_min: float,
    dwell_time_min: float,
    ambient_c: float = 25.0,
    e_diff_ev: float = 1.15,
    furnace_power_kw: float = 2.4,
    batch_mass_kg: float = 0.05,
) -> Dict[str, float]:
    """Compute semiconductor thermal budget integral and estimated specific energy (kWh/kg)."""
    ramp_time_min = max(calcination_temp_c - ambient_c, 0.0) / max(ramp_rate_c_min, 0.1)
    # Build piecewise ramp plus dwell profile
    t_ramp = np.linspace(0.0, ramp_time_min, 120)
    temp_ramp = ambient_c + ramp_rate_c_min * t_ramp
    t_dwell = np.linspace(ramp_time_min, ramp_time_min + dwell_time_min, 80)
    temp_dwell = np.full_like(t_dwell, calcination_temp_c)

    t_all_s = np.concatenate([t_ramp, t_dwell[1:]]) * 60.0
    temp_all_k = np.concatenate([temp_ramp, temp_dwell[1:]]) + 273.15
    integrand = np.exp(-e_diff_ev / (KB_EV_K * temp_all_k))
    theta = float(np.trapezoid(integrand, t_all_s)) if hasattr(np, "trapezoid") else float(np.trapz(integrand, t_all_s))

    # Duty cycle power scaling approximates furnace heat loss at higher setpoints
    duty = np.clip((calcination_temp_c - ambient_c) / 1000.0, 0.15, 0.95)
    energy_kwh = furnace_power_kw * (duty * (ramp_time_min + 0.55 * dwell_time_min) / 60.0)
    specific_kwh_kg = energy_kwh / max(batch_mass_kg, 1e-4)
    return {
        "ramp_time_min": float(ramp_time_min),
        "total_cycle_min": float(ramp_time_min + dwell_time_min),
        "arrhenius_thermal_budget_s": theta,
        "thermal_budget_index": float(np.log10(max(theta, 1e-30)) + 10.0),
        "estimated_kwh_per_kg": float(specific_kwh_kg),
    }


def kroger_vink_brouwer_diagram(
    po2_atm: np.ndarray,
    temp_c: float,
    ov_formation_ev: float = 3.20,
    acceptor_dopant_frac: float = 0.01,
    bandgap_ev: float = 3.05,
) -> Dict[str, np.ndarray]:
    """Solve simplified Kröger Vink charge neutrality for oxygen deficient oxide semiconductors.

    Charge balance:
        2 * [V_O.. ] + p = n + [A']
    Mass action:
        n * p = K_i(T)
        n^2 * [V_O..] * pO2^(1/2) = K_red(T)
    """
    tk = temp_c + 273.15
    po2 = np.asarray(po2_atm, dtype=float)
    # Intrinsic carrier mass action constant
    k_i = 1.0e-2 * np.exp(-bandgap_ev / (KB_EV_K * tk))
    # Reduction equilibrium constant tied to DFT oxygen vacancy formation energy
    k_red = 1.0e4 * np.exp(-ov_formation_ev / (KB_EV_K * tk))

    n_arr = np.zeros_like(po2)
    p_arr = np.zeros_like(po2)
    vo_arr = np.zeros_like(po2)

    for idx, p_o2 in enumerate(po2):
        # Solve 2 * K_red / (pO2^0.5 * n^2) + K_i / n minus n minus [A'] = 0
        a_coeff = 2.0 * k_red / np.sqrt(max(p_o2, 1e-40))
        lo, hi = -30.0, 2.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            n_try = 10.0 ** mid
            lhs = a_coeff / (n_try ** 2) + k_i / n_try
            rhs = n_try + acceptor_dopant_frac
            if lhs > rhs:
                lo = mid
            else:
                hi = mid
        n_val = 10.0 ** (0.5 * (lo + hi))
        n_arr[idx] = n_val
        p_arr[idx] = k_i / n_val
        vo_arr[idx] = k_red / (np.sqrt(max(p_o2, 1e-40)) * (n_val ** 2))

    return {
        "po2_atm": po2,
        "electrons_n": n_arr,
        "holes_p": p_arr,
        "oxygen_vacancies_vo": vo_arr,
        "acceptor_dopant": np.full_like(po2, acceptor_dopant_frac),
    }


def fit_arrhenius_rate(temps_c: np.ndarray, rates: np.ndarray) -> Tuple[float, float, float]:
    """Fit activation energy (kJ/mol) and pre factor from rate(T) points."""
    tk = np.asarray(temps_c, dtype=float) + 273.15
    y = np.log(np.maximum(np.asarray(rates, dtype=float), 1e-30))
    x = 1.0 / tk
    reg = linregress(x, y)
    ea_kj = float(-reg.slope * R_GAS_KJ_MOL_K)
    k0 = float(np.exp(reg.intercept))
    return ea_kj, k0, float(reg.rvalue ** 2)
