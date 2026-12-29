# Materials Studio Simulation Protocols

This directory holds ready to run Biovia Materials Studio templates that feed quantitative DFT and molecular dynamics descriptors straight into the `oxidelab` machine learning pipeline.

## Workflow Overview

1. **CASTEP (`templates/castep_tio2_doped.param` and `.cell`)**
   Compute relaxed lattice parameters, dopant substitution formation energy, oxygen vacancy formation energy, electronic band gap, and partial density of states for doped anatase TiO2 supercells (`2x2x1` or `2x2x2` conventional cells).
2. **DMol3 (`templates/dmol3_biopolymer_adsorption.input`)**
   Evaluate frontier molecular orbitals and binding interaction between chitosan, PVA, or cellulose nanocrystal monomer fragments and hydrated oxide clusters.
3. **Forcite (`templates/forcite_interface_md.pl`)**
   Run classical NVT molecular dynamics using COMPASS III to calculate interfacial adsorption energy between biopolymer chains and the anatase `(101)` slab plus radial distribution functions.
4. **Amorphous Cell (`templates/amorphous_cell_protocol.md`)**
   Build periodic polymer cells at target mass density and extract fractional free volume (`FFV`).

## Parsing Outputs Into OxideLabML

After exporting text summaries from Materials Studio, place values into a JSON matching `parsed_descriptors_schema.json` or call `oxidelab.materials_studio.parse_castep_summary()` and `parse_forcite_summary()`.

```bash
python3 -m oxidelab materials-studio --system tio2 --out materials_studio/generated
```
