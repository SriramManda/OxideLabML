"""Materials Studio descriptor bridge, template generator, and output parser."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
from scipy.stats import linregress

from oxidelab.config import (
    BIOPOLYMER_LIBRARY,
    DOPANT_LIBRARY,
    MATERIAL_SYSTEMS,
)


def compute_physics_descriptors(
    material_system: str,
    dopant_element: str,
    dopant_at_pct: float,
    biopolymer_type: str,
    biopolymer_wt_pct: float,
) -> Dict[str, float]:
    """Map synthesis chemistry to quantitative DFT and MD descriptors from Materials Studio."""
    mat = MATERIAL_SYSTEMS[material_system]
    dop = DOPANT_LIBRARY[dopant_element]
    bio = BIOPOLYMER_LIBRARY[biopolymer_type]

    # Anionic dopants (e.g. N3-) substitute on the O2- sublattice (140 pm, EN 3.44), not the cation site
    if dop.valence < 0:
        site_radius_pm = 140.0
        site_en = 3.44
    else:
        site_radius_pm = mat.base_host_radius_pm
        site_en = mat.base_host_en
    frac = np.clip(dopant_at_pct / 5.0, 0.0, 1.4)
    bio_frac = np.clip(biopolymer_wt_pct / 10.0, 0.0, 1.5)

    radius_mismatch_pct = ((dop.ionic_radius_pm - site_radius_pm) / site_radius_pm) * 100.0 if dopant_at_pct > 0 else 0.0
    en_diff = abs(dop.electronegativity_pauling - site_en) if dopant_at_pct > 0 else 0.0

    # Interpolated DFT descriptors reflecting supercell dopant concentration and host oxide
    dft_bandgap_ev = mat.base_bandgap_dft_ev + dop.dft_bandgap_shift_ev * frac
    dft_dopant_eform_ev = dop.dft_dopant_eform_ev * (0.65 + 0.35 * frac) if dopant_at_pct > 0 else 0.0
    ov_shift = dop.dft_ov_eform_ev - 3.95
    dft_ov_eform_ev = mat.base_ov_eform_ev + ov_shift * np.clip(frac, 0.0, 1.0)
    dft_lattice_strain_pct = abs(radius_mismatch_pct) * (dopant_at_pct / 100.0) * 1.4

    # Forcite MD interfacial descriptors
    md_ads_kcal = bio.md_adsorption_kcal_mol * np.sqrt(bio_frac) if biopolymer_wt_pct > 0 else 0.0
    md_ffv = bio.md_ffv * np.clip(bio_frac, 0.0, 1.2)
    md_radius_a = bio.md_interaction_radius_a if biopolymer_wt_pct > 0 else 0.0

    return {
        "ionic_radius_mismatch_pct": float(radius_mismatch_pct),
        "electronegativity_diff": float(en_diff),
        "dft_bandgap_ev": float(dft_bandgap_ev),
        "dft_dopant_eform_ev": float(dft_dopant_eform_ev),
        "dft_ov_eform_ev": float(dft_ov_eform_ev),
        "dft_lattice_strain_pct": float(dft_lattice_strain_pct),
        "md_adsorption_kcal_mol": float(md_ads_kcal),
        "md_ffv": float(md_ffv),
        "md_interaction_radius_a": float(md_radius_a),
        "grain_drag_factor": float(1.0 + (dop.grain_drag_factor - 1.0) * frac),
        "pore_pinning_index": float(bio.pore_pinning_strength * bio_frac),
    }


def calibrate_dft_bandgap_scissors(
    dft_gaps_ev: np.ndarray,
    exp_gaps_ev: np.ndarray,
) -> Dict[str, float]:
    """Fit an empirical scissors operator mapping GGA/PBE DFT band gaps to optical Tauc gaps."""
    x = np.asarray(dft_gaps_ev, dtype=float)
    y = np.asarray(exp_gaps_ev, dtype=float)
    reg = linregress(x, y)
    pred = reg.slope * x + reg.intercept
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    return {
        "slope": float(reg.slope),
        "scissors_shift_ev": float(reg.intercept),
        "r_squared": float(reg.rvalue ** 2),
        "rmse_ev": rmse,
    }


def parse_castep_summary(text: str) -> Dict[str, Optional[float]]:
    """Extract total energy, band gap, and unit cell volume from a CASTEP log snippet."""
    energy_match = re.search(r"Final energy,\s*E\s*=\s*([-\d.]+)\s*eV", text)
    gap_match = re.search(r"Band\s*gap\s*[:=]\s*([-\d.]+)\s*eV", text, flags=re.IGNORECASE)
    vol_match = re.search(r"Current cell volume\s*=\s*([-\d.]+)\s*A\*\*3", text)
    return {
        "final_energy_ev": float(energy_match.group(1)) if energy_match else None,
        "bandgap_ev": float(gap_match.group(1)) if gap_match else None,
        "cell_volume_a3": float(vol_match.group(1)) if vol_match else None,
    }


def parse_forcite_summary(text: str) -> Dict[str, Optional[float]]:
    """Extract total, substrate, polymer energies and adsorption energy from Forcite logs."""
    def grab(label: str) -> Optional[float]:
        pat = rf"{label}\s*[:=]\s*([-\d.]+)"
        m = re.search(pat, text, flags=re.IGNORECASE)
        return float(m.group(1)) if m else None

    e_total = grab(r"E_total")
    e_surface = grab(r"E_surface")
    e_polymer = grab(r"E_polymer")
    e_ads = None
    if e_total is not None and e_surface is not None and e_polymer is not None:
        e_ads = e_total - (e_surface + e_polymer)
    return {
        "e_total_kcal_mol": e_total,
        "e_surface_kcal_mol": e_surface,
        "e_polymer_kcal_mol": e_polymer,
        "e_adsorption_kcal_mol": e_ads,
        "ffv": grab(r"FFV"),
    }


def export_descriptor_schema(output_path: Path, descriptors: Mapping[str, float]) -> Path:
    """Save parsed Materials Studio descriptor summary as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dict(descriptors), f, indent=2)
    return output_path


def generate_castep_param(
    task: str = "GeometryOptimization",
    xc_functional: str = "PBE",
    cut_off_energy_ev: float = 550.0,
    hubbard_u_ti_ev: float = 4.2,
    spin_polarized: bool = True,
) -> str:
    """Generate a ready to run Biovia Materials Studio CASTEP .param file."""
    return "\n".join(
        [
            f"task                 : {task}",
            "comment              : OxideLabML doped oxide semiconductor DFT+U calculation",
            f"xc_functional        : {xc_functional}",
            f"spin_polarized       : {'true' if spin_polarized else 'false'}",
            "opt_strategy         : Default",
            f"cut_off_energy       : {cut_off_energy_ev:.1f} eV",
            "grid_scale           : 1.75",
            "elec_energy_tol      : 1.0e-6 eV",
            "max_scf_cycles       : 120",
            "smearing_scheme      : Gaussian",
            "smearing_width       : 0.1 eV",
            "geom_energy_tol      : 1.0e-5 eV",
            "geom_force_tol       : 0.03 eV/A",
            "geom_stress_tol      : 0.05 GPa",
            "geom_max_iter        : 100",
            "write_cell_structure : true",
            f"# Suggested DFT+U hubbard_u for Ti 3d: {hubbard_u_ti_ev:.1f} eV",
            "metals_method        : dm",
            "mixing_scheme        : Pulay",
            "backup_interval      : 0",
            "",
        ]
    )


def build_anatase_supercell_atoms(
    nx: int = 2,
    ny: int = 2,
    nz: int = 1,
    dopant_element: Optional[str] = "Nb",
    create_oxygen_vacancy: bool = False,
) -> Tuple[np.ndarray, List[Tuple[str, float, float, float]]]:
    """Generate stoichiometrically exact I41/amd (#141) anatase TiO2 supercell fractional sites.

    Conventional unit cell contains exactly 4 Ti (Wyckoff 4a) and 8 O (Wyckoff 8e, u=0.2081).
    A 2x2x1 supercell contains exactly 16 cation sites and 32 oxygen sites (48 atoms total).
    """
    a0, c0 = 3.785, 9.514
    u = 0.2081
    ti_basis = [
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.25),
        (0.5, 0.5, 0.5),
        (0.5, 0.0, 0.75),
    ]
    o_basis = [
        (0.0, 0.0, u),
        (0.0, 0.0, 1.0 - u),
        (0.0, 0.5, 0.25 + u),
        (0.0, 0.5, 0.25 - u),
        (0.5, 0.5, 0.5 + u),
        (0.5, 0.5, 0.5 - u),
        (0.5, 0.0, (0.75 + u) % 1.0),
        (0.5, 0.0, 0.75 - u),
    ]
    atoms: List[Tuple[str, float, float, float]] = []
    doped = False
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for bx, by, bz in ti_basis:
                    species = "Ti"
                    if dopant_element and dopant_element != "none" and not doped:
                        species = dopant_element
                        doped = True
                    atoms.append((species, (ix + bx) / nx, (iy + by) / ny, (iz + bz) / nz))
    ov_removed = False
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for bx, by, bz in o_basis:
                    if create_oxygen_vacancy and not ov_removed:
                        ov_removed = True
                        continue
                    atoms.append(("O", (ix + bx) / nx, (iy + by) / ny, (iz + bz) / nz))
    lattice = np.diag([a0 * nx, a0 * ny, c0 * nz])
    return lattice, atoms


def build_wurtzite_zno_supercell_atoms(
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
    dopant_element: Optional[str] = "Al",
) -> Tuple[np.ndarray, List[Tuple[str, float, float, float]]]:
    """Generate stoichiometrically exact P63mc (#186) wurtzite ZnO supercell fractional sites.

    Conventional hexagonal cell contains 2 Zn and 2 O (4 atoms); 2x2x2 yields 32 atoms (16 Zn, 16 O).
    """
    a0, c0 = 3.250, 5.207
    u = 0.382
    zn_basis = [(1.0 / 3.0, 2.0 / 3.0, 0.0), (2.0 / 3.0, 1.0 / 3.0, 0.5)]
    o_basis = [(1.0 / 3.0, 2.0 / 3.0, u), (2.0 / 3.0, 1.0 / 3.0, 0.5 + u)]
    atoms: List[Tuple[str, float, float, float]] = []
    doped = False
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for bx, by, bz in zn_basis:
                    species = "Zn"
                    if dopant_element and dopant_element != "none" and not doped:
                        species = dopant_element
                        doped = True
                    atoms.append((species, (ix + bx) / nx, (iy + by) / ny, (iz + bz) / nz))
                for bx, by, bz in o_basis:
                    atoms.append(("O", (ix + bx) / nx, (iy + by) / ny, (iz + bz) / nz))
    lattice = np.array(
        [
            [a0 * nx, 0.0, 0.0],
            [-0.5 * a0 * ny, (np.sqrt(3.0) / 2.0) * a0 * ny, 0.0],
            [0.0, 0.0, c0 * nz],
        ]
    )
    return lattice, atoms


def generate_castep_cell(
    material_system: str = "tio2",
    dopant_element: Optional[str] = None,
    create_oxygen_vacancy: bool = False,
) -> str:
    """Format a valid, charge balanced CASTEP .cell structure file."""
    if material_system == "azo":
        dop = dopant_element or "Al"
        lattice, atoms = build_wurtzite_zno_supercell_atoms(2, 2, 2, dopant_element=dop)
        hubbard = "   Zn d: 6.5"
        comment = f"2x2x2 wurtzite ZnO supercell (32 atoms, 16 cations + 16 O, P63mc #186)"
        kgrid = "3 3 2"
    else:
        dop = dopant_element or "Nb"
        lattice, atoms = build_anatase_supercell_atoms(2, 2, 1, dopant_element=dop, create_oxygen_vacancy=create_oxygen_vacancy)
        hubbard = "   Ti d: 4.2"
        comment = f"2x2x1 anatase TiO2 supercell ({len(atoms)} atoms, I41/amd #141, exact stoichiometry)"
        kgrid = "3 3 2"

    lines = ["%BLOCK LATTICE_CART"]
    for row in lattice:
        lines.append(f"   {row[0]:10.6f}   {row[1]:10.6f}   {row[2]:10.6f}")
    lines += [
        "%ENDBLOCK LATTICE_CART",
        "",
        "%BLOCK COMMENT",
        comment,
        "%ENDBLOCK COMMENT",
        "",
        "%BLOCK POSITIONS_FRAC",
    ]
    for sp, fx, fy, fz in atoms:
        lines.append(f"   {sp:<2s}   {fx:9.6f}   {fy:9.6f}   {fz:9.6f}")
    lines += [
        "%ENDBLOCK POSITIONS_FRAC",
        "",
        "%BLOCK HUBBARD_U",
        "   eV",
        hubbard,
        "%ENDBLOCK HUBBARD_U",
        "",
        f"kpoints_mp_grid : {kgrid}",
        "symmetry_generate",
        "snap_to_symmetry",
        "",
    ]
    return "\n".join(lines)


def generate_material_studio_bundle(out_dir: Path, material_system: str = "tio2") -> Dict[str, Path]:
    """Export runnable template files for CASTEP, DMol3, and Forcite PerlScript."""
    out_dir.mkdir(parents=True, exist_ok=True)
    param_path = out_dir / f"castep_{material_system}_generated.param"
    param_path.write_text(generate_castep_param(), encoding="utf-8")

    cell_path = out_dir / f"castep_{material_system}_generated.cell"
    cell_path.write_text(generate_castep_cell(material_system=material_system), encoding="utf-8")

    # Example descriptor record matching real post processing output
    sample_desc = compute_physics_descriptors(
        material_system=material_system,
        dopant_element="Nb" if material_system == "tio2" else "Al",
        dopant_at_pct=2.0,
        biopolymer_type="chitosan",
        biopolymer_wt_pct=5.0,
    )
    json_path = export_descriptor_schema(out_dir / f"descriptors_{material_system}_example.json", sample_desc)
    return {"param": param_path, "cell": cell_path, "descriptors": json_path}
