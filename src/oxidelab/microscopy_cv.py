"""Automated FESEM and HRTEM computer vision metrology using pure NumPy and SciPy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass
class FESEMMetrologyResult:
    """Extracted microstructural descriptors from a segmented FESEM micrograph."""

    image_gray: np.ndarray
    binary_mask: np.ndarray
    label_map: np.ndarray
    diameters_nm: np.ndarray
    n_grains: int
    d10_nm: float
    d50_nm: float
    d90_nm: float
    mean_diameter_nm: float
    std_diameter_nm: float
    polydispersity_index: float
    porosity_pct: float
    defect_density_per_um2: float
    agglomeration_index: float
    mean_circularity: float


@dataclass
class HRTEMFringeResult:
    """Extracted interplanar lattice spacing from HRTEM 2D FFT power spectrum."""

    image_gray: np.ndarray
    fft_log_power: np.ndarray
    radial_q_inv_a: np.ndarray
    radial_power: np.ndarray
    dominant_d_spacing_a: float
    dominant_orientation_deg: float
    matched_plane: str
    matching_error_pct: float


def _otsu_threshold(img: np.ndarray) -> float:
    """Compute global Otsu intensity threshold for a normalized [0, 1] image."""
    hist, bin_edges = np.histogram(img.ravel(), bins=256, range=(0.0, 1.0))
    hist = hist.astype(float)
    prob = hist / max(hist.sum(), 1.0)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * centers)
    mu_t = mu[-1]
    denom = np.maximum(omega * (1.0 - omega), 1e-12)
    sigma_b2 = ((mu_t * omega - mu) ** 2) / denom
    idx = int(np.argmax(sigma_b2))
    return float(centers[idx])


def simulate_fesem_micrograph(
    image_size: int = 384,
    nm_per_px: float = 0.8,
    target_mean_diam_nm: float = 22.0,
    target_std_nm: float = 4.5,
    n_particles: int = 125,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Generate a calibrated synthetic FESEM micrograph with known grain ground truth."""
    if rng is None:
        rng = np.random.default_rng(0)

    yy, xx = np.mgrid[0:image_size, 0:image_size]
    canvas = np.full((image_size, image_size), 0.14, dtype=float)
    occupied = np.zeros((image_size, image_size), dtype=bool)
    accepted_diam_nm: List[float] = []

    centers_x: List[float] = []
    centers_y: List[float] = []
    radii_px: List[float] = []

    attempts = 0
    while len(accepted_diam_nm) < n_particles and attempts < n_particles * 60:
        attempts += 1
        d_nm = float(np.clip(rng.normal(target_mean_diam_nm, target_std_nm), 9.0, 52.0))
        r_px = (d_nm / 2.0) / nm_per_px
        margin = int(np.ceil(r_px)) + 4
        if margin >= image_size // 2:
            continue
        cx = float(rng.uniform(margin, image_size - margin))
        cy = float(rng.uniform(margin, image_size - margin))

        # Allow mild necking / overlap as in real sintered oxide nanoparticles
        overlap = False
        for px_c, py_c, pr in zip(centers_x, centers_y, radii_px):
            dist = np.hypot(cx - px_c, cy - py_c)
            if dist < 0.78 * (r_px + pr):
                overlap = True
                break
        if overlap:
            continue

        centers_x.append(cx)
        centers_y.append(cy)
        radii_px.append(r_px)
        accepted_diam_nm.append(d_nm)

        y0, y1 = max(0, int(cy - r_px - 2)), min(image_size, int(cy + r_px + 3))
        x0, x1 = max(0, int(cx - r_px - 2)), min(image_size, int(cx + r_px + 3))
        dist_local = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy) / max(r_px, 1e-6)
        inside = dist_local <= 1.0
        # Dome plus bright secondary electron edge effect
        intensity = np.where(inside, 0.56 + 0.24 * np.sqrt(np.maximum(1.0 - dist_local ** 2, 0.0)) + 0.14 * (dist_local ** 4), 0.0)
        canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], intensity)
        occupied[y0:y1, x0:x1] |= inside

    # Illumination drift + subtle detector noise
    illum = 1.0 + 0.08 * ((xx / image_size) - 0.5) - 0.06 * ((yy / image_size) - 0.5)
    img = canvas * illum
    img = ndimage.gaussian_filter(img, sigma=0.7)
    img = img + rng.normal(0.0, 0.032, size=img.shape)
    img = np.clip(img, 0.0, 1.0)

    true_porosity_pct = float((1.0 - occupied.mean()) * 100.0)
    truth = {
        "n_particles": float(len(accepted_diam_nm)),
        "mean_diameter_nm": float(np.mean(accepted_diam_nm)),
        "median_diameter_nm": float(np.median(accepted_diam_nm)),
        "porosity_pct": true_porosity_pct,
        "nm_per_px": float(nm_per_px),
    }
    return img, truth


def analyze_fesem_micrograph(
    image_gray: np.ndarray,
    nm_per_px: float = 0.8,
    min_grain_area_px: int = 35,
) -> FESEMMetrologyResult:
    """Segment nanoparticles via illumination flattening, Otsu, and peak seeded Voronoi splitting."""
    img = np.asarray(image_gray, dtype=float)
    if img.max() > 1.5:
        img = img / 255.0
    img = np.clip(img, 0.0, 1.0)

    # Illumination flattening via broad Gaussian background subtraction
    smooth = ndimage.gaussian_filter(img, sigma=1.1)
    bg = ndimage.gaussian_filter(smooth, sigma=28.0)
    flat = np.clip((smooth - bg) + 0.5, 0.0, 1.0)
    p1, p99 = np.percentile(flat, [1.5, 98.5])
    norm = np.clip((flat - p1) / max(p99 - p1, 1e-6), 0.0, 1.0)

    thresh = _otsu_threshold(norm)
    binary = norm > thresh
    binary = ndimage.binary_opening(binary, iterations=1)
    binary = ndimage.binary_closing(binary, iterations=1)
    binary = ndimage.binary_fill_holes(binary)

    # Distance transform peak detection splits touching nanoparticles
    dist = ndimage.distance_transform_edt(binary)
    dist_smooth = ndimage.gaussian_filter(dist, sigma=1.8)
    footprint = np.ones((15, 15), dtype=bool)
    local_max = (dist_smooth == ndimage.maximum_filter(dist_smooth, footprint=footprint)) & binary & (dist_smooth > 3.5)
    seed_labels, n_seeds = ndimage.label(local_max)

    if n_seeds > 0:
        # Assign every foreground pixel to its nearest seed inside the same connected component
        comp_labels, _ = ndimage.label(binary)
        _, nearest_idx = ndimage.distance_transform_edt(seed_labels == 0, return_indices=True)
        nearest_seed = seed_labels[nearest_idx[0], nearest_idx[1]]
        label_map = np.where(binary, nearest_seed, 0)
        # Fallback for any tiny component without a detected peak
        unseeded = binary & (label_map == 0)
        if np.any(unseeded):
            extra, _ = ndimage.label(unseeded)
            label_map[unseeded] = extra[unseeded] + n_seeds
        # Relabel sequentially
        unique_ids = np.unique(label_map)
        unique_ids = unique_ids[unique_ids > 0]
        # Avoid merging separated blobs that share one seed
        clean_map = np.zeros_like(label_map)
        next_id = 1
        diameters: List[float] = []
        centroids: List[Tuple[float, float]] = []
        circularities: List[float] = []
        slices = ndimage.find_objects(label_map)
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sub_mask = label_map[sl] == idx
            # Keep largest connected piece of this seed mask
            sub_cc, n_cc = ndimage.label(sub_mask)
            if n_cc > 1:
                sizes = ndimage.sum(sub_mask, sub_cc, range(1, n_cc + 1))
                keep_cc = int(np.argmax(sizes)) + 1
                sub_mask = sub_cc == keep_cc
            area_px = int(sub_mask.sum())
            if area_px < min_grain_area_px:
                continue
            clean_map[sl][sub_mask] = next_id
            next_id += 1
            eq_diam_px = 2.0 * np.sqrt(area_px / np.pi)
            diameters.append(float(eq_diam_px * nm_per_px))
            cy_loc, cx_loc = ndimage.center_of_mass(sub_mask)
            centroids.append((float(cy_loc + sl[0].start), float(cx_loc + sl[1].start)))
            # Approximate perimeter from eroded boundary pixels
            boundary = sub_mask ^ ndimage.binary_erosion(sub_mask)
            perim = max(float(boundary.sum()), 1.0)
            circularities.append(float(np.clip(4.0 * np.pi * area_px / (perim ** 2), 0.0, 1.0)))
        label_map = clean_map
    else:
        label_map = np.zeros(binary.shape, dtype=int)
        diameters, centroids, circularities = [], [], []

    d_arr = np.asarray(diameters, dtype=float)
    field_area_um2 = ((img.shape[0] * nm_per_px) * (img.shape[1] * nm_per_px)) / 1.0e6
    porosity_pct = float((1.0 - binary.mean()) * 100.0)

    # Count distinct interior void pores (defect density proxy)
    void_labels, n_voids = ndimage.label(~binary)
    void_sizes = ndimage.sum(~binary, void_labels, range(1, n_voids + 1)) if n_voids > 0 else np.array([])
    n_defects = int(np.sum((void_sizes >= 10) & (void_sizes <= 350))) if len(void_sizes) else 0
    defect_density = float(n_defects / max(field_area_um2, 1e-6))

    # Clark Evans nearest neighbor agglomeration index (R < 1 means clustered)
    if len(centroids) >= 4:
        pts = np.asarray(centroids, dtype=float)
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=2)
        mean_nn = float(np.mean(dists[:, 1]))
        rho = len(pts) / float(img.shape[0] * img.shape[1])
        expected_random_nn = 0.5 / np.sqrt(max(rho, 1e-12))
        agglom_index = float(mean_nn / max(expected_random_nn, 1e-9))
    else:
        agglom_index = 1.0

    if len(d_arr) > 0:
        d10, d50, d90 = [float(v) for v in np.percentile(d_arr, [10, 50, 90])]
        mean_d = float(np.mean(d_arr))
        std_d = float(np.std(d_arr))
        pdi = float((std_d / max(mean_d, 1e-9)) ** 2)
        mean_circ = float(np.mean(circularities))
    else:
        d10 = d50 = d90 = mean_d = std_d = pdi = mean_circ = 0.0

    return FESEMMetrologyResult(
        image_gray=img,
        binary_mask=binary,
        label_map=label_map,
        diameters_nm=d_arr,
        n_grains=int(len(d_arr)),
        d10_nm=d10,
        d50_nm=d50,
        d90_nm=d90,
        mean_diameter_nm=mean_d,
        std_diameter_nm=std_d,
        polydispersity_index=pdi,
        porosity_pct=porosity_pct,
        defect_density_per_um2=defect_density,
        agglomeration_index=agglom_index,
        mean_circularity=mean_circ,
    )


def simulate_hrtem_fringes(
    image_size: int = 256,
    a_per_px: float = 0.25,
    d_spacing_a: float = 3.52,
    orientation_deg: float = 32.0,
    noise_std: float = 0.22,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a synthetic HRTEM lattice fringe image for FFT metrology verification."""
    if rng is None:
        rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:image_size, 0:image_size]
    theta = np.deg2rad(orientation_deg)
    coord_a = (xx * np.cos(theta) + yy * np.sin(theta)) * a_per_px
    fringes = 0.5 + 0.34 * np.cos(2.0 * np.pi * coord_a / d_spacing_a)
    # Soft circular nanoparticle envelope
    r_norm = np.hypot(xx - image_size / 2.0, yy - image_size / 2.0) / (0.42 * image_size)
    envelope = np.clip(1.0 - np.maximum(r_norm - 0.65, 0.0) / 0.35, 0.25, 1.0)
    img = 0.5 + (fringes - 0.5) * envelope + rng.normal(0.0, noise_std, size=(image_size, image_size))
    return np.clip(img, 0.0, 1.0)


def analyze_hrtem_fft(
    image_gray: np.ndarray,
    a_per_px: float = 0.25,
    reference_planes: Optional[Dict[str, float]] = None,
    pad_size: int = 1024,
) -> HRTEMFringeResult:
    """Extract lattice interplanar d spacing using zero padded 2D FFT and subpixel peak refinement."""
    if reference_planes is None:
        reference_planes = {
            "Anatase (101)": 3.520,
            "Rutile (110)": 3.247,
            "Anatase (004)": 2.378,
            "Rutile (101)": 2.487,
            "Anatase (200)": 1.892,
            "Wurtzite ZnO (002)": 2.603,
        }

    img = np.asarray(image_gray, dtype=float)
    if img.max() > 1.5:
        img = img / 255.0
    img = img - np.mean(img)

    win_1d = np.hanning(img.shape[0])
    win_2d = np.outer(win_1d, np.hanning(img.shape[1]))
    h_pad = max(pad_size, img.shape[0])
    w_pad = max(pad_size, img.shape[1])
    fft_shift = np.fft.fftshift(np.fft.fft2(img * win_2d, s=(h_pad, w_pad)))
    power = np.abs(fft_shift) ** 2
    log_power = np.log1p(power)

    fy = np.fft.fftshift(np.fft.fftfreq(h_pad, d=a_per_px))
    fx = np.fft.fftshift(np.fft.fftfreq(w_pad, d=a_per_px))
    fxx, fyy = np.meshgrid(fx, fy)
    q_grid = np.hypot(fxx, fyy)

    # Restrict search to realistic oxide crystal spacing range: 1.5 to 5.5 A
    valid = (q_grid >= 1.0 / 5.5) & (q_grid <= 1.0 / 1.5)
    masked_power = np.where(valid, power, 0.0)
    max_power = float(np.max(masked_power))
    if max_power <= 1e-12:
        q_bins = np.linspace(0.10, 0.70, 120)
        q_centers = 0.5 * (q_bins[:-1] + q_bins[1:])
        return HRTEMFringeResult(
            image_gray=img,
            fft_log_power=log_power,
            radial_q_inv_a=q_centers,
            radial_power=np.zeros_like(q_centers),
            dominant_d_spacing_a=0.0,
            dominant_orientation_deg=0.0,
            matched_plane="No fringe peak",
            matching_error_pct=0.0,
        )
    py, px = [int(v) for v in np.unravel_index(int(np.argmax(masked_power)), masked_power.shape)]

    # 2D subpixel quadratic offset around the dominant FFT Bragg spot
    dfx = float(fx[1] - fx[0])
    dfy = float(fy[1] - fy[0])
    dx_sub = 0.0
    dy_sub = 0.0
    if 0 < px < w_pad - 1:
        p0, p1, p2 = float(power[py, px - 1]), float(power[py, px]), float(power[py, px + 1])
        denom = p0 - 2.0 * p1 + p2
        if abs(denom) > 1e-12:
            dx_sub = float(np.clip(0.5 * (p0 - p2) / denom, -0.5, 0.5))
    if 0 < py < h_pad - 1:
        p0, p1, p2 = float(power[py - 1, px]), float(power[py, px]), float(power[py + 1, px])
        denom = p0 - 2.0 * p1 + p2
        if abs(denom) > 1e-12:
            dy_sub = float(np.clip(0.5 * (p0 - p2) / denom, -0.5, 0.5))

    fx_peak = float(fx[px]) + dx_sub * dfx
    fy_peak = float(fy[py]) + dy_sub * dfy
    q_peak = float(np.hypot(fx_peak, fy_peak))
    d_est = float(1.0 / max(q_peak, 1e-9))
    ang_deg = float(np.rad2deg(np.arctan2(fy_peak, fx_peak)) % 180.0)

    # Radial power profile (binned across full padded reciprocal plane)
    q_bins = np.linspace(0.10, 0.70, 120)
    q_centers = 0.5 * (q_bins[:-1] + q_bins[1:])
    idx_bins = np.digitize(q_grid.ravel(), q_bins) - 1
    p_flat = power.ravel()
    rad_power = np.zeros_like(q_centers)
    for i in range(len(q_centers)):
        sel = p_flat[idx_bins == i]
        rad_power[i] = float(np.mean(sel)) if sel.size else 0.0

    best_plane = min(reference_planes.keys(), key=lambda name: abs(reference_planes[name] - d_est))
    err_pct = float(abs(reference_planes[best_plane] - d_est) / reference_planes[best_plane] * 100.0)

    return HRTEMFringeResult(
        image_gray=img,
        fft_log_power=log_power,
        radial_q_inv_a=q_centers,
        radial_power=rad_power,
        dominant_d_spacing_a=d_est,
        dominant_orientation_deg=ang_deg,
        matched_plane=best_plane,
        matching_error_pct=err_pct,
    )


def compute_binary_dice(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Compute Dice similarity coefficient between predicted and ground truth binary masks."""
    p = np.asarray(pred_mask, dtype=bool)
    t = np.asarray(true_mask, dtype=bool)
    denom = float(p.sum() + t.sum())
    return float(2.0 * np.logical_and(p, t).sum() / denom) if denom > 0 else 1.0


def save_grayscale_png(img: np.ndarray, path: Path) -> Path:
    """Save a normalized [0, 1] array as an 8 bit grayscale PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)
    return path
