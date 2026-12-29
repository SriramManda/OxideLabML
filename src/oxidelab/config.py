"""Typed configuration, physical constants, and material profiles for OxideLabML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# Fundamental physical constants (SI and materials science units)
R_GAS_KJ_MOL_K: float = 8.314462618e-3
R_GAS_J_MOL_K: float = 8.314462618
KB_EV_K: float = 8.617333262e-5
EV_TO_KJ_MOL: float = 96.48533212
HC_EV_NM: float = 1239.841984
CU_KALPHA_NM: float = 0.15406
CU_KALPHA_A: float = 1.5406


@dataclass(frozen=True)
class DopantProfile:
    """DFT trend descriptors and ionic properties for dopants in TiO2 or ZnO."""

    symbol: str
    ionic_radius_pm: float
    electronegativity_pauling: float
    valence: int
    dft_dopant_eform_ev: float
    dft_ov_eform_ev: float
    dft_bandgap_shift_ev: float
    solubility_limit_at_pct: float
    grain_drag_factor: float
    transition_barrier_shift_kj_mol: float
    precursor_name: str
    precursor_molar_mass_g_mol: float
    dopant_ions_per_mol_precursor: int = 1


@dataclass(frozen=True)
class BiopolymerProfile:
    """Surface chemistry and Forcite MD interaction descriptors for biopolymers."""

    name: str
    functional_group: str
    decomposition_peak_c: float
    activation_energy_kj_mol: float
    md_adsorption_kcal_mol: float
    md_ffv: float
    md_interaction_radius_a: float
    pore_pinning_strength: float
    char_yield_pct: float


@dataclass(frozen=True)
class MaterialSystemConfig:
    """Reference crystal and precursor parameters for an oxide semiconductor host."""

    key: str
    label: str
    crystal_system: str
    tauc_transition_type: str
    base_host_radius_pm: float
    base_host_en: float
    base_ov_eform_ev: float
    base_bandgap_exp_ev: float
    base_bandgap_dft_ev: float
    base_lattice_a_a: float
    base_lattice_c_a: float
    base_transition_ea_kj_mol: float
    base_grain_growth_q_kj_mol: float
    host_precursor_name: str
    host_precursor_molar_mass_g_mol: float
    reference_peaks_deg: Dict[str, float] = field(default_factory=dict)


DOPANT_LIBRARY: Dict[str, DopantProfile] = {
    "none": DopantProfile(
        symbol="none",
        ionic_radius_pm=60.5,
        electronegativity_pauling=1.54,
        valence=4,
        dft_dopant_eform_ev=0.00,
        dft_ov_eform_ev=3.95,
        dft_bandgap_shift_ev=0.00,
        solubility_limit_at_pct=0.0,
        grain_drag_factor=1.00,
        transition_barrier_shift_kj_mol=0.0,
        precursor_name="none",
        precursor_molar_mass_g_mol=0.0,
        dopant_ions_per_mol_precursor=0,
    ),
    "Fe": DopantProfile(
        symbol="Fe",
        ionic_radius_pm=64.5,
        electronegativity_pauling=1.83,
        valence=3,
        dft_dopant_eform_ev=1.42,
        dft_ov_eform_ev=2.85,
        dft_bandgap_shift_ev=-0.34,
        solubility_limit_at_pct=5.0,
        grain_drag_factor=1.35,
        transition_barrier_shift_kj_mol=-18.0,
        precursor_name="Fe(NO3)3·9H2O",
        precursor_molar_mass_g_mol=404.00,
    ),
    "Nb": DopantProfile(
        symbol="Nb",
        ionic_radius_pm=64.0,
        electronegativity_pauling=1.60,
        valence=5,
        dft_dopant_eform_ev=0.68,
        dft_ov_eform_ev=4.42,
        dft_bandgap_shift_ev=-0.10,
        solubility_limit_at_pct=6.0,
        grain_drag_factor=1.65,
        transition_barrier_shift_kj_mol=36.0,
        precursor_name="NbCl5",
        precursor_molar_mass_g_mol=270.17,
    ),
    "Cu": DopantProfile(
        symbol="Cu",
        ionic_radius_pm=73.0,
        electronegativity_pauling=1.90,
        valence=2,
        dft_dopant_eform_ev=2.18,
        dft_ov_eform_ev=2.12,
        dft_bandgap_shift_ev=-0.46,
        solubility_limit_at_pct=4.0,
        grain_drag_factor=1.48,
        transition_barrier_shift_kj_mol=-26.0,
        precursor_name="Cu(NO3)2·3H2O",
        precursor_molar_mass_g_mol=241.60,
    ),
    "N": DopantProfile(
        symbol="N",
        ionic_radius_pm=146.0,
        electronegativity_pauling=3.04,
        valence=-3,
        dft_dopant_eform_ev=1.15,
        dft_ov_eform_ev=3.10,
        dft_bandgap_shift_ev=-0.28,
        solubility_limit_at_pct=4.5,
        grain_drag_factor=1.22,
        transition_barrier_shift_kj_mol=14.0,
        precursor_name="Urea (CH4N2O)",
        precursor_molar_mass_g_mol=60.06,
        dopant_ions_per_mol_precursor=2,
    ),
    "Al": DopantProfile(
        symbol="Al",
        ionic_radius_pm=53.5,
        electronegativity_pauling=1.61,
        valence=3,
        dft_dopant_eform_ev=0.95,
        dft_ov_eform_ev=3.58,
        dft_bandgap_shift_ev=0.14,
        solubility_limit_at_pct=5.0,
        grain_drag_factor=1.55,
        transition_barrier_shift_kj_mol=28.0,
        precursor_name="Al(NO3)3·9H2O",
        precursor_molar_mass_g_mol=375.13,
    ),
}

BIOPOLYMER_LIBRARY: Dict[str, BiopolymerProfile] = {
    "none": BiopolymerProfile(
        name="none",
        functional_group="none",
        decomposition_peak_c=240.0,
        activation_energy_kj_mol=85.0,
        md_adsorption_kcal_mol=0.0,
        md_ffv=0.0,
        md_interaction_radius_a=0.0,
        pore_pinning_strength=0.0,
        char_yield_pct=0.0,
    ),
    "chitosan": BiopolymerProfile(
        name="chitosan",
        functional_group="NH2 and OH",
        decomposition_peak_c=304.0,
        activation_energy_kj_mol=158.0,
        md_adsorption_kcal_mol=-46.8,
        md_ffv=0.165,
        md_interaction_radius_a=2.14,
        pore_pinning_strength=0.42,
        char_yield_pct=26.0,
    ),
    "PVA": BiopolymerProfile(
        name="PVA",
        functional_group="OH",
        decomposition_peak_c=336.0,
        activation_energy_kj_mol=172.0,
        md_adsorption_kcal_mol=-34.5,
        md_ffv=0.132,
        md_interaction_radius_a=2.38,
        pore_pinning_strength=0.31,
        char_yield_pct=11.5,
    ),
    "cellulose_nc": BiopolymerProfile(
        name="cellulose_nc",
        functional_group="OH and COOH",
        decomposition_peak_c=348.0,
        activation_energy_kj_mol=188.0,
        md_adsorption_kcal_mol=-52.4,
        md_ffv=0.192,
        md_interaction_radius_a=2.03,
        pore_pinning_strength=0.51,
        char_yield_pct=18.2,
    ),
}

MATERIAL_SYSTEMS: Dict[str, MaterialSystemConfig] = {
    "tio2": MaterialSystemConfig(
        key="tio2",
        label="Doped TiO2 Anatase Rutile Nanocomposite",
        crystal_system="tetragonal",
        tauc_transition_type="indirect",
        base_host_radius_pm=60.5,
        base_host_en=1.54,
        base_ov_eform_ev=3.95,
        base_bandgap_exp_ev=3.20,
        base_bandgap_dft_ev=2.18,
        base_lattice_a_a=3.785,
        base_lattice_c_a=9.514,
        base_transition_ea_kj_mol=235.0,
        base_grain_growth_q_kj_mol=118.0,
        host_precursor_name="Titanium(IV) isopropoxide (TTIP)",
        host_precursor_molar_mass_g_mol=284.22,
        reference_peaks_deg={
            "A(101)": 25.28,
            "R(110)": 27.45,
            "R(101)": 36.09,
            "A(004)": 37.80,
            "A(200)": 48.05,
            "A(204)": 62.69,
        },
    ),
    "azo": MaterialSystemConfig(
        key="azo",
        label="Al Doped ZnO Wurtzite Thin Film",
        crystal_system="hexagonal",
        tauc_transition_type="direct",
        base_host_radius_pm=74.0,
        base_host_en=1.65,
        base_ov_eform_ev=3.20,
        base_bandgap_exp_ev=3.32,
        base_bandgap_dft_ev=0.82,
        base_lattice_a_a=3.250,
        base_lattice_c_a=5.207,
        base_transition_ea_kj_mol=192.0,
        base_grain_growth_q_kj_mol=104.0,
        host_precursor_name="Zinc acetate dihydrate",
        host_precursor_molar_mass_g_mol=219.51,
        reference_peaks_deg={
            "W(100)": 31.77,
            "W(002)": 34.42,
            "W(101)": 36.25,
            "W(102)": 47.54,
            "W(110)": 56.60,
            "W(103)": 62.86,
            "W(112)": 67.96,
        },
    ),
}


@dataclass(frozen=True)
class ProcessBounds:
    """Feasible synthesis and annealing parameter ranges."""

    dopant_at_pct: Tuple[float, float] = (0.0, 5.0)
    biopolymer_wt_pct: Tuple[float, float] = (0.0, 12.0)
    calcination_temp_c: Tuple[float, float] = (380.0, 760.0)
    ramp_rate_c_min: Tuple[float, float] = (2.0, 15.0)
    dwell_time_min: Tuple[float, float] = (30.0, 240.0)
    ph: Tuple[float, float] = (2.5, 9.0)


@dataclass
class PipelineConfig:
    """Global configuration for an OxideLabML pipeline run."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    material_system: str = "tio2"
    seed: int = 42
    n_literature_samples: int = 220
    n_lab_doe_samples: int = 28
    bo_budget: int = 16
    bo_n_seeds: int = 6
    target_bandgap_ev: float = 2.95
    target_grain_size_nm: float = 18.0
    max_acceptable_temp_c: float = 650.0
    bounds: ProcessBounds = field(default_factory=ProcessBounds)

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data" / "benchmark"

    @property
    def raw_signals_dir(self) -> Path:
        return self.data_dir / "raw_signals"

    @property
    def figures_dir(self) -> Path:
        return self.project_root / "artifacts" / "figures"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "artifacts" / "reports"

    @property
    def materials_studio_dir(self) -> Path:
        return self.project_root / "materials_studio"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.raw_signals_dir,
            self.figures_dir,
            self.reports_dir,
            self.materials_studio_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
