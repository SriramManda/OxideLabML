"""XRD spectrum processing, Pseudo Voigt deconvolution, phase fraction, and Williamson Hall analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import curve_fit
from scipy.sparse.linalg import spsolve
from scipy.stats import linregress

from oxidelab.config import CU_KALPHA_A, CU_KALPHA_NM


@dataclass
class PeakFit:
    """Deconvoluted diffraction peak parameters."""

    label: str
    center_2theta_deg: float
    amplitude: float
    fwhm_deg: float
    eta_lorentz: float
    area: float
    d_spacing_a: float
    scherrer_size_nm: float


@dataclass
class XRDAnalysisResult:
    """Complete phase and microstructural extraction from a powder XRD pattern."""

    two_theta_deg: np.ndarray
    intensity_raw: np.ndarray
    baseline: np.ndarray
    intensity_corr: np.ndarray
    intensity_fit: np.ndarray
    peaks: List[PeakFit]
    rutile_fraction: float
    anatase_fraction: float
    scherrer_mean_nm: float
    wh_crystallite_size_nm: float
    wh_microstrain: float
    wh_r_squared: float
    lattice_a_a: float
    lattice_c_a: float
    texture_002: float = 1.0
    material_system: str = "tio2"


def asymmetric_least_squares_baseline(
    y: np.ndarray,
    lam: float = 1e5,
    p: float = 0.01,
    n_iter: int = 10,
) -> np.ndarray:
    """Subtract fluorescence and amorphous halo background via Eilers ALS smoothing."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    d_mat = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    dt_d = lam * (d_mat.T @ d_mat)
    w = np.ones(n)
    z = np.zeros(n)
    for _ in range(n_iter):
        w_mat = sparse.diags(w, 0, shape=(n, n), format="csc")
        z = spsolve(w_mat + dt_d, w * y)
        w = np.where(y > z, p, 1.0 - p)
    return z


def pseudo_voigt(
    x: np.ndarray,
    amp: float,
    center: float,
    fwhm: float,
    eta: float,
) -> np.ndarray:
    """Normalized height Pseudo Voigt profile mixing Lorentzian and Gaussian components."""
    gamma = max(fwhm / 2.0, 1e-4)
    gauss = np.exp(-np.log(2.0) * ((x - center) / gamma) ** 2)
    lorentz = 1.0 / (1.0 + ((x - center) / gamma) ** 2)
    return amp * (eta * lorentz + (1.0 - eta) * gauss)


def bragg_d_spacing_a(two_theta_deg: float, wavelength_a: float = CU_KALPHA_A) -> float:
    """Compute interplanar spacing d (Angstrom) from Bragg angle."""
    theta = np.deg2rad(two_theta_deg / 2.0)
    return float(wavelength_a / (2.0 * np.sin(max(theta, 1e-6))))


def scherrer_size_nm(
    two_theta_deg: float,
    fwhm_obs_deg: float,
    fwhm_inst_deg: float = 0.08,
    shape_factor_k: float = 0.90,
    wavelength_nm: float = CU_KALPHA_NM,
) -> float:
    """Calculate coherently scattering crystallite domain size (nm) with instrumental correction."""
    beta_corr_deg = float(np.sqrt(max(fwhm_obs_deg ** 2 - fwhm_inst_deg ** 2, 1e-5)))
    beta_rad = np.deg2rad(beta_corr_deg)
    theta_rad = np.deg2rad(two_theta_deg / 2.0)
    return float((shape_factor_k * wavelength_nm) / max(beta_rad * np.cos(theta_rad), 1e-8))


def spurr_myers_rutile_fraction(intensity_a101: float, intensity_r110: float) -> float:
    """Compute rutile weight fraction in TiO2 using the Spurr Myers formula."""
    if intensity_r110 <= 1e-9:
        return 0.0
    if intensity_a101 <= 1e-9:
        return 1.0
    return float(1.0 / (1.0 + 0.8 * (intensity_a101 / intensity_r110)))


def williamson_hall_udm(
    two_theta_deg: Sequence[float],
    fwhm_obs_deg: Sequence[float],
    fwhm_inst_deg: float = 0.08,
    shape_factor_k: float = 0.90,
    wavelength_nm: float = CU_KALPHA_NM,
) -> Tuple[float, float, float]:
    """Perform Uniform Deformation Model Williamson Hall regression.

    beta_hkl * cos(theta) = K * lambda / D + 4 * epsilon * sin(theta)
    """
    tt = np.asarray(two_theta_deg, dtype=float)
    fwhm = np.asarray(fwhm_obs_deg, dtype=float)
    theta = np.deg2rad(tt / 2.0)
    beta_corr = np.deg2rad(np.sqrt(np.maximum(fwhm ** 2 - fwhm_inst_deg ** 2, 1e-5)))
    x = 4.0 * np.sin(theta)
    y = beta_corr * np.cos(theta)
    reg = linregress(x, y)
    strain = float(max(reg.slope, 0.0))
    intercept = float(max(reg.intercept, 1e-6))
    size_nm = float((shape_factor_k * wavelength_nm) / intercept)
    return size_nm, strain, float(reg.rvalue ** 2)


def refine_tetragonal_lattice(
    hkl_list: Sequence[Tuple[int, int, int]],
    d_obs_a: Sequence[float],
) -> Tuple[float, float]:
    """Least squares refinement of tetragonal lattice parameters (a, c) in Angstrom."""
    design = np.array([[h * h + k * k, l * l] for h, k, l in hkl_list], dtype=float)
    y = np.array([1.0 / (d * d) for d in d_obs_a], dtype=float)
    sol, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    a_val = float(1.0 / np.sqrt(max(sol[0], 1e-8)))
    c_val = float(1.0 / np.sqrt(max(sol[1], 1e-8)))
    return a_val, c_val


def texture_coefficient(
    intensities_obs: Dict[str, float],
    intensities_ref: Dict[str, float],
) -> Dict[str, float]:
    """Compute Harris texture coefficient TC(hkl) for preferred orientation analysis."""
    ratios = {k: intensities_obs[k] / max(intensities_ref[k], 1e-9) for k in intensities_ref if k in intensities_obs}
    n = len(ratios)
    mean_ratio = sum(ratios.values()) / max(n, 1)
    return {k: float(v / max(mean_ratio, 1e-9)) for k, v in ratios.items()}


def simulate_tio2_xrd(
    two_theta_deg: np.ndarray,
    rutile_fraction: float = 0.25,
    crystallite_size_nm: float = 18.0,
    microstrain: float = 0.0022,
    dopant_shift_deg: float = 0.0,
    fwhm_inst_deg: float = 0.08,
    noise_level: float = 12.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a physically realistic TiO2 anatase and rutile powder XRD pattern."""
    if rng is None:
        rng = np.random.default_rng(0)

    anatase_peaks = [
        ("A(101)", 25.28, 1000.0),
        ("A(004)", 37.80, 210.0),
        ("A(200)", 48.05, 340.0),
        ("A(105)", 53.89, 195.0),
        ("A(211)", 55.06, 200.0),
        ("A(204)", 62.69, 145.0),
    ]
    rutile_peaks = [
        ("R(110)", 27.45, 1000.0),
        ("R(101)", 36.09, 480.0),
        ("R(111)", 41.23, 220.0),
        ("R(211)", 54.32, 560.0),
        ("R(220)", 56.64, 175.0),
    ]

    anatase_weight = max(1.0 - rutile_fraction, 0.0)
    # Exact inverse of Spurr Myers: f_R = 1 / (1 + 0.8 * I_A / I_R) => I_R / I_A = 0.8 * f_R / (1 - f_R)
    rutile_scale = 0.8 * rutile_fraction if rutile_fraction > 0 else 0.0
    if anatase_weight > 0 and rutile_fraction > 0:
        norm = anatase_weight + rutile_scale
        anatase_weight /= norm
        rutile_scale /= norm

    y = np.zeros_like(two_theta_deg, dtype=float)
    for _, pos, rel_amp in anatase_peaks:
        center = pos + dopant_shift_deg
        theta = np.deg2rad(center / 2.0)
        beta_rad = (0.90 * CU_KALPHA_NM) / (max(crystallite_size_nm, 3.0) * np.cos(theta)) + 4.0 * microstrain * np.tan(theta)
        fwhm_obs = float(np.sqrt(np.rad2deg(beta_rad) ** 2 + fwhm_inst_deg ** 2))
        y += pseudo_voigt(two_theta_deg, rel_amp * anatase_weight, center, fwhm_obs, eta=0.55)

    for _, pos, rel_amp in rutile_peaks:
        center = pos + dopant_shift_deg * 0.9
        theta = np.deg2rad(center / 2.0)
        beta_rad = (0.90 * CU_KALPHA_NM) / (max(crystallite_size_nm * 1.15, 3.0) * np.cos(theta)) + 4.0 * microstrain * np.tan(theta)
        fwhm_obs = float(np.sqrt(np.rad2deg(beta_rad) ** 2 + fwhm_inst_deg ** 2))
        y += pseudo_voigt(two_theta_deg, rel_amp * rutile_scale, center, fwhm_obs, eta=0.50)

    # Broad amorphous biopolymer/glass background + decay
    bg = 120.0 * np.exp(-two_theta_deg / 35.0) + 55.0 * np.exp(-((two_theta_deg - 23.0) / 11.0) ** 2) + 35.0
    noise = rng.normal(0.0, noise_level, size=two_theta_deg.shape)
    return np.maximum(y + bg + noise, 0.0)


def refine_hexagonal_lattice(
    hkl_list: Sequence[Tuple[int, int, int]],
    d_obs_a: Sequence[float],
) -> Tuple[float, float]:
    """Least squares refinement of hexagonal lattice parameters (a, c) in Angstrom.

    1/d^2 = (4/3) * (h^2 + h*k + k^2) / a^2 + l^2 / c^2
    """
    design = np.array([[(4.0 / 3.0) * (h * h + h * k + k * k), float(l * l)] for h, k, l in hkl_list], dtype=float)
    y = np.array([1.0 / (d * d) for d in d_obs_a], dtype=float)
    sol, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    a_val = float(1.0 / np.sqrt(max(sol[0], 1e-8)))
    c_val = float(1.0 / np.sqrt(max(sol[1], 1e-8)))
    return a_val, c_val


def simulate_azo_xrd(
    two_theta_deg: np.ndarray,
    crystallite_size_nm: float = 20.0,
    microstrain: float = 0.0020,
    dopant_shift_deg: float = 0.04,
    c_axis_texture_gain: float = 1.8,
    fwhm_inst_deg: float = 0.08,
    noise_level: float = 10.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a hexagonal wurtzite Al doped ZnO (P63mc) powder/film XRD pattern."""
    if rng is None:
        rng = np.random.default_rng(0)
    peaks_ref = [
        ("W(100)", 31.77, 570.0),
        ("W(002)", 34.42, 440.0 * c_axis_texture_gain),
        ("W(101)", 36.25, 1000.0),
        ("W(102)", 47.54, 230.0),
        ("W(110)", 56.60, 320.0),
        ("W(103)", 62.86, 290.0),
    ]
    y = np.zeros_like(two_theta_deg, dtype=float)
    for _, pos, rel_amp in peaks_ref:
        center = pos + dopant_shift_deg
        theta = np.deg2rad(center / 2.0)
        beta_rad = (0.90 * CU_KALPHA_NM) / (max(crystallite_size_nm, 3.0) * np.cos(theta)) + 4.0 * microstrain * np.tan(theta)
        fwhm_obs = float(np.sqrt(np.rad2deg(beta_rad) ** 2 + fwhm_inst_deg ** 2))
        y += pseudo_voigt(two_theta_deg, rel_amp, center, fwhm_obs, eta=0.52)
    bg = 110.0 * np.exp(-two_theta_deg / 38.0) + 32.0
    return np.maximum(y + bg + rng.normal(0.0, noise_level, size=two_theta_deg.shape), 0.0)


def analyze_azo_xrd(
    two_theta_deg: np.ndarray,
    intensity_raw: np.ndarray,
    fwhm_inst_deg: float = 0.08,
) -> XRDAnalysisResult:
    """Deconvolute hexagonal wurtzite AZO XRD and extract (002) texture, lattice, size, strain."""
    x = np.asarray(two_theta_deg, dtype=float)
    y_raw = np.asarray(intensity_raw, dtype=float)
    baseline = asymmetric_least_squares_baseline(y_raw, lam=2e5, p=0.008)
    y_corr = np.maximum(y_raw - baseline, 0.0)

    targets = [
        ("W(100)", 31.77, (1, 0, 0)),
        ("W(002)", 34.42, (0, 0, 2)),
        ("W(101)", 36.25, (1, 0, 1)),
        ("W(102)", 47.54, (1, 0, 2)),
        ("W(110)", 56.60, (1, 1, 0)),
        ("W(103)", 62.86, (1, 0, 3)),
    ]
    jcpds_ref = {"W(100)": 57.0, "W(002)": 44.0, "W(101)": 100.0, "W(102)": 23.0, "W(110)": 32.0, "W(103)": 29.0}

    peaks: List[PeakFit] = []
    fit_total = np.zeros_like(x)
    amp_lookup: Dict[str, float] = {}
    hkls: List[Tuple[int, int, int]] = []
    ds: List[float] = []
    wh_tt: List[float] = []
    wh_fwhm: List[float] = []

    for label, guess_pos, hkl in targets:
        win = (x >= guess_pos - 1.05) & (x <= guess_pos + 1.05)
        xw, yw = x[win], y_corr[win]
        if len(xw) < 8 or float(np.max(yw)) < 25.0:
            continue
        p0 = [float(np.max(yw)), float(xw[np.argmax(yw)]), 0.42, 0.5]
        bounds = ([0.0, guess_pos - 0.7, 0.09, 0.0], [float(np.max(yw)) * 1.4, guess_pos + 0.7, 1.8, 1.0])
        try:
            popt, _ = curve_fit(pseudo_voigt, xw, yw, p0=p0, bounds=bounds, maxfev=4000)
        except Exception:
            continue
        amp, center, fwhm, eta = [float(v) for v in popt]
        if amp < 25.0:
            continue
        profile = pseudo_voigt(x, amp, center, fwhm, eta)
        fit_total += profile
        area = float(np.trapezoid(profile, x)) if hasattr(np, "trapezoid") else float(np.trapz(profile, x))
        d_val = bragg_d_spacing_a(center)
        d_size = scherrer_size_nm(center, fwhm, fwhm_inst_deg=fwhm_inst_deg)
        peaks.append(PeakFit(label, center, amp, fwhm, eta, area, d_val, d_size))
        amp_lookup[label] = amp
        hkls.append(hkl)
        ds.append(d_val)
        wh_tt.append(center)
        wh_fwhm.append(fwhm)

    tc_map = texture_coefficient(amp_lookup, jcpds_ref)
    scherrer_mean = float(np.mean([p.scherrer_size_nm for p in peaks])) if peaks else 0.0
    if len(wh_tt) >= 3:
        wh_size, wh_strain, wh_r2 = williamson_hall_udm(wh_tt, wh_fwhm, fwhm_inst_deg=fwhm_inst_deg)
    else:
        wh_size, wh_strain, wh_r2 = scherrer_mean, 0.0, 0.0
    lat_a, lat_c = refine_hexagonal_lattice(hkls, ds) if len(hkls) >= 2 else (3.250, 5.207)

    return XRDAnalysisResult(
        two_theta_deg=x,
        intensity_raw=y_raw,
        baseline=baseline,
        intensity_corr=y_corr,
        intensity_fit=fit_total,
        peaks=peaks,
        rutile_fraction=0.0,
        anatase_fraction=1.0,
        scherrer_mean_nm=scherrer_mean,
        wh_crystallite_size_nm=wh_size,
        wh_microstrain=wh_strain,
        wh_r_squared=wh_r2,
        lattice_a_a=lat_a,
        lattice_c_a=lat_c,
        texture_002=tc_map.get("W(002)", 1.0),
        material_system="azo",
    )


def analyze_tio2_xrd(
    two_theta_deg: np.ndarray,
    intensity_raw: np.ndarray,
    fwhm_inst_deg: float = 0.08,
) -> XRDAnalysisResult:
    """Deconvolute TiO2 XRD pattern and extract phase fractions, lattice, size, and strain."""
    x = np.asarray(two_theta_deg, dtype=float)
    y_raw = np.asarray(intensity_raw, dtype=float)
    baseline = asymmetric_least_squares_baseline(y_raw, lam=2e5, p=0.008)
    y_corr = np.maximum(y_raw - baseline, 0.0)

    # Target primary isolated anatase and rutile reflections (avoid triplet overlap around 54 deg in WH fit)
    targets = [
        ("A(101)", 25.28, (1, 0, 1)),
        ("R(110)", 27.45, None),
        ("R(101)", 36.09, None),
        ("A(004)", 37.80, (0, 0, 4)),
        ("A(200)", 48.05, (2, 0, 0)),
        ("A(204)", 62.69, (2, 0, 4)),
    ]

    peaks: List[PeakFit] = []
    fit_total = np.zeros_like(x)
    amp_lookup: Dict[str, float] = {}
    anatase_hkls: List[Tuple[int, int, int]] = []
    anatase_ds: List[float] = []
    wh_tt: List[float] = []
    wh_fwhm: List[float] = []

    for label, guess_pos, hkl in targets:
        win = (x >= guess_pos - 1.15) & (x <= guess_pos + 1.15)
        xw, yw = x[win], y_corr[win]
        if len(xw) < 8 or float(np.max(yw)) < 25.0:
            continue
        p0 = [float(np.max(yw)), float(xw[np.argmax(yw)]), 0.45, 0.5]
        bounds = ([0.0, guess_pos - 0.8, 0.09, 0.0], [float(np.max(yw)) * 1.4, guess_pos + 0.8, 1.8, 1.0])
        try:
            popt, _ = curve_fit(pseudo_voigt, xw, yw, p0=p0, bounds=bounds, maxfev=4000)
        except Exception:
            continue
        amp, center, fwhm, eta = [float(v) for v in popt]
        if amp < 25.0:
            continue
        profile = pseudo_voigt(x, amp, center, fwhm, eta)
        fit_total += profile
        area = float(np.trapezoid(profile, x)) if hasattr(np, "trapezoid") else float(np.trapz(profile, x))
        d_val = bragg_d_spacing_a(center)
        d_size = scherrer_size_nm(center, fwhm, fwhm_inst_deg=fwhm_inst_deg)
        peaks.append(
            PeakFit(
                label=label,
                center_2theta_deg=center,
                amplitude=amp,
                fwhm_deg=fwhm,
                eta_lorentz=eta,
                area=area,
                d_spacing_a=d_val,
                scherrer_size_nm=d_size,
            )
        )
        amp_lookup[label] = amp
        if hkl is not None:
            anatase_hkls.append(hkl)
            anatase_ds.append(d_val)
            wh_tt.append(center)
            wh_fwhm.append(fwhm)

    f_r = spurr_myers_rutile_fraction(amp_lookup.get("A(101)", 0.0), amp_lookup.get("R(110)", 0.0))
    f_a = 1.0 - f_r
    scherrer_mean = float(np.mean([p.scherrer_size_nm for p in peaks])) if peaks else 0.0

    if len(wh_tt) >= 3:
        wh_size, wh_strain, wh_r2 = williamson_hall_udm(wh_tt, wh_fwhm, fwhm_inst_deg=fwhm_inst_deg)
    else:
        wh_size, wh_strain, wh_r2 = scherrer_mean, 0.0, 0.0

    if len(anatase_hkls) >= 2:
        lat_a, lat_c = refine_tetragonal_lattice(anatase_hkls, anatase_ds)
    else:
        lat_a, lat_c = 3.785, 9.514

    return XRDAnalysisResult(
        two_theta_deg=x,
        intensity_raw=y_raw,
        baseline=baseline,
        intensity_corr=y_corr,
        intensity_fit=fit_total,
        peaks=peaks,
        rutile_fraction=f_r,
        anatase_fraction=f_a,
        scherrer_mean_nm=scherrer_mean,
        wh_crystallite_size_nm=wh_size,
        wh_microstrain=wh_strain,
        wh_r_squared=wh_r2,
        lattice_a_a=lat_a,
        lattice_c_a=lat_c,
    )
