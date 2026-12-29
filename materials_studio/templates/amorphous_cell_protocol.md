# Amorphous Cell Protocol for Biopolymer Packing and FFV

1. Construct repeat units for chitosan (degree of deacetylation 85%), PVA, or cellulose nanocrystal oligomers with 20 repeat units per chain.
2. Geometry optimize each single chain in Forcite using COMPASS III with Fine quality.
3. Open **Amorphous Cell → Construction** and pack 6 chains into a periodic cubic box at experimental density (`1.18 g/cm3` for chitosan, `1.26 g/cm3` for PVA, `1.50 g/cm3` for cellulose).
4. Anneal in Forcite with 5 heating and cooling cycles between `300 K` and `650 K` under NPT ensemble (`1 atm`).
5. Compute **Connolly Surface** using probe radius `1.4 A` to measure occupied volume `V_occ` and free volume `V_free`.
6. Calculate fractional free volume: `FFV = V_free / (V_free + V_occ)`.
7. Record `FFV`, `density_g_cm3`, and `interaction_radius_a` inside the JSON descriptor file passed to `oxidelab`.
