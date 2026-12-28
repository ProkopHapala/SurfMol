---
type: report
title: Fukui function as a correction for molecules on NaCl(001)
description: The FireCore fit of May 2026 found, repeated and tested again with refitted models, exact dispersion and left-out sites. Data provenance, method, results, errors found in the original, what is missing for a publication.
tags: [fukui, hydrogen-bond, nacl, gridff, fdbm, dft, fit, publication]
timestamp: 2026-12-28
---

# Fukui function as a correction for molecules on NaCl(001)

Status: calculated and reproducible, not confirmed by the user. Numbers: `2026-12-28_fukui_nacl/nacl_run.log`, `co_run.log`.

## 1. Answer

1. The original result (FireCore, 2026-05-29) repeats to 4-5 digits.
2. The Fukui channel improves the fit, but much less than the original picture suggests. That picture switched the channel off without refitting the other coefficients. On the same two scans: 61 meV with it, 176 meV switched off, **75 meV refitted without it**.
3. The original model had no dispersion, though its reference is PBE+D3. Without dispersion Fukui lowers the error by 28-68 meV; with exact D3 included, by 5-12 meV. Much of its apparent effect was dispersion.
4. The largest missing term is **short-range repulsion from Na**: it lowers the error by 18-38 meV in every molecule.
5. With D3 and Na repulsion present, Fukui still helps in all 5 molecules, by 2.1-7.5 meV (6-25 %). Both contacts of water then have the DFT distance.
6. A plain exponential on Cl with the same number of parameters does nearly as well (Fukui is better by 0.0-1.6 meV). The data do **not** show that Fukui itself is needed rather than any short-range term on Cl.
7. It is not specific to hydrogen. Fukui on C, N, O alone gives nearly the whole gain in H2O, HCONH2 and NH3; on H alone it gives nothing in NH3 and about half in H2O. In H2CO and HCOOH both contribute. The data do not support calling it a hydrogen-bond correction of H.

## 2. Where everything is

| what | where |
|---|---|
| original script | FireCore `tests/tMMFF/gen_gridff_nacl_gpu.py --hbond_model fukui`, commit `9ba8b562` (2026-05-29) |
| original notes | FireCore `doc/Topics/OnSurfaceAssembly/GridFF_FDBM_Fitting.chat.md`, "Fukui Function Integration and Ablation Test" |
| original pictures and coefficients | `~/SIMULATIONS/FireCore_results_backup/out_fdbm_dft_gridff/` |
| DFT data | `~/Desktop/CARBSIS/PEOPLE/Mithun/NaCl_DFT_ref/small_mols_NaCl_New/` (zip next to it; the backup only holds a link to it) |
| this study | `scripts/fukui_nacl_fit.py`, output `debug/fukui_nacl/` |

SPAMMM has the Fukui channel only as a plan, for AFM; its `panel-fukui` uses the neutral density, "Fukui" is there the name of the data set. Fukui grids of Cu, Ag, Au (111) are in `~/SIMULATIONS/Metal_Tips/jobs_fukui_slab/` (not examined).

Repeat (20-30 s, 0.3 GB):

```
python3 -I scripts/fukui_nacl_fit.py --data ~/Desktop/CARBSIS/PEOPLE/Mithun/NaCl_DFT_ref/small_mols_NaCl_New --cache <scratch dir> --out debug/fukui_nacl
```

## 3. Reference data

- GPAW, plane waves 600 eV, PBE + D3, 2x2x1 k-points, dipole layer, setup `Na: '1'`. Slab: 2 layers, 32 atoms, 11.2826 x 11.2826 x 40 Å, rigid.
- 5 rigid molecules in 11 orientations (H2O, NH3, H2CO, HCOOH, HCONH2), 16 lateral sites (the irreducible triangle Cl-Na-hollow), 3 azimuths, tilts -45/0/45°, 33 heights 1.4-10 Å: 1584 scans, 52 272 energies. Interaction energy = relative to 10 Å of the same scan.
- The D3 part was stored for every geometry; energy = PBE + D3 checked on two.
- Fukui function f⁻ = ρ(N) - ρ(N-1) from a neutral and a +1 charged slab; f⁺ from -1.

## 4. Model

E = Σ_atoms [ P_t ρ(r)^β + q_t φ(r) + D3 + optional channels ], t = atom type (element and its neighbours).

- ρ, φ: all-electron density and electrostatic potential of the clean slab, trilinear interpolation. Charges are neutral over the molecule, P ≥ 0.
- `fukui`: c_t f⁻(r). `Cl rep.`, `Na rep.`: c_t Σ_j exp(-3(r_ij - 1.8 Å)) over Cl or Na; exponent from the original `cl_morse`, not optimised.
- `D3`: exact dispersion of the reference, no parameter. `disp`: one fitted C6 per type instead.
- Weights exp(-E/0.2 eV), only E < 0.5 eV, as in the original. β is scanned 0.5-2.5 for every model separately.
- Test: sites in 4 groups; coefficients and β are fitted on 3, the error is taken on the 4th.

## 5. Results

![errors](2026-12-28_fukui_nacl/errors.png)

Weighted error on left-out sites [meV]:

| model | H2CO | H2O | HCONH2 | HCOOH | NH3 |
|---|---|---|---|---|---|
| P+Q (the original without 4th channel) | 96.5 | 99.2 | 133.2 | 121.0 | 102.0 |
| P+Q+fukui (the original) | 66.4 | 67.8 | 64.8 | 70.9 | 74.1 |
| P+Q+D3 | 56.5 | 65.0 | 47.9 | 56.6 | 68.4 |
| P+Q+D3+fukui | 51.6 | 56.9 | 37.8 | 44.4 | 62.2 |
| P+Q+D3+Cl rep. | 45.6 | 52.0 | 35.4 | 42.3 | 54.7 |
| P+Q+D3+f⁺ | 48.2 | 61.7 | 36.2 | 44.0 | 62.7 |
| P+Q+D3+ρ^(β/2) | 47.3 | 58.6 | 34.6 | 41.4 | 62.8 |
| P+Q+D3+fukui on H only | 53.2 | 60.4 | 44.9 | 48.6 | 68.2 |
| P+Q+D3+fukui on C, N, O only | 52.9 | 57.4 | 37.9 | 46.3 | 62.2 |
| P+Q+D3+Na rep. | 27.9 | 39.4 | 30.2 | 31.9 | 30.8 |
| **P+Q+D3+Na rep.+fukui** | **25.8** | **36.9** | **22.7** | **27.2** | **27.4** |
| P+Q+D3+Na rep.+Cl rep. | 25.8 | 37.2 | 24.3 | 28.0 | 27.9 |
| Q+D3+Na rep.+Cl rep. (no DFT density) | 33.9 | 41.8 | 40.1 | 37.6 | 31.2 |

The controls f⁺ and ρ^(β/2) have as many parameters as Fukui and no relation to electron donation by Cl. Without the Na term they do as well or better in 3 of 5 molecules.

![water](2026-12-28_fukui_nacl/water_contacts.png)

| water | DFT | P+Q+D3 | +fukui | +Na rep.+fukui |
|---|---|---|---|---|
| H down on Cl | -0.229 eV, 2.25 Å | -0.149, 2.15 | -0.232, 2.10 | -0.201, **2.25** |
| O down on Na | -0.315 eV, 2.35 Å | -0.533, 1.80 | -0.401, 2.00 | -0.330, **2.35** |

Likely reason (interpretation, not tested): ρ^β with one β and one P cannot have the right repulsion above both ions, because Na⁺ is compact and Cl⁻ is soft. Fukui f⁻ sits on Cl, so subtracting it makes Cl softer relative to Na. An explicit Na term does the same directly.

## 6. Errors found in the original

- **Units.** GPAW gives densities in 1/Å³ and ASE writes them unchanged, but the script divides by bohr³ again, a factor 6.748. With the numbers as stored, ρ integrates to 448.0 electrons (16 Na + 16 Cl = 448) and f⁻ to 1.0000. Fits are unaffected, but coefficients are in wrong units: H_H = -34.15 is -230 eV Å³, H_O = -26.42 is -178 eV Å³, and f⁻ ranges -0.040..0.064, not -0.27..0.43 e/Å³.
- **β** is 1.15 in the script, the coefficient file and the picture; the table in the notes says 1.8.
- The notes describe f⁻ as related to the anion and electron affinity; ρ(N) - ρ(N-1) is the response to removing an electron (donation, the top of the Cl valence band).
- The fit used 6 of the 288 water scans (2 contacts, 3 azimuths, 177 points); its error over all water scans below 0.5 eV is 129 meV.

## 7. Second test: CO above molecules, one coefficient set

Data: `~/SIMULATIONS/Fukui_AFM/`, a different experiment (Fukui functions of the molecules, not of the surface). Script `scripts/fukui_co_fit.py`, output `debug/fukui_co/`.

- Reference: rigid CO, C down, above atoms of flat molecules, PySCF PBE/def2-SVP, **no dispersion**, no counterpoise correction (`BAK/jobs_CO_scan_pyscf`). Used: H2O, CH2O, CH2NH, C2H4, pyrrole, pyridine; 13 sites, 195 points, r = 2-4 Å.
- The stored density cubes end 2.1 Å above the molecules, so N, N+1, N-1 were computed again; energies agree with the stored ones within 7 meV.
- E = P ρ(C)^β + d (φ(C)-φ(O)) + optional c f(C). Errors are relative, 1/(|E|+0.03 eV), for the molecule left out of the fit.

| model | left out |
|---|---|
| P+Q | 0.337 |
| +f⁻ | 0.345 |
| +f⁺ | 0.358 |
| +f⁰ | 0.348 |
| +f⁻ / hardness | 0.351 |
| +f⁺ / hardness | 0.353 |
| +ρ^(β/2) (control) | 0.308 |

**Fukui does not improve the prediction for a new molecule here**, neither directly nor scaled by the hardness. Limits: few molecules; the base model is itself poor (about 30 %, worst for H2O and CH2O); all six anions are unbound (EA -1.3 to -3.7 eV), so f⁺ depends on the basis. No molecule here makes a hydrogen bond to CO, so this does not test hydrogen bonds.

Quality of the stored scans: single points of pentacene and PTCDA are failed SCF runs (e.g. +2986 eV at 4.25 Å, C11 of pentacene; 0.18 instead of about 0.07 eV at 3.0 Å, C15). `*_short` scans give the same numbers above every atom of a molecule and are wrong. The GPAW scans have almost no points. Pentacene and PTCDA were not run here (about 1 GB, several minutes).

**Better data for the hydrogen bond question**: `~/Desktop/CARBSIS/PEOPLE/Mithun/AFM_tip_fukui` has densities and potentials of about 30 small molecules and end groups in charge states 0, +1, -1 (psi4, B3LYP-D3/cc-pVDZ), and `../AFM_Tips/afm_scans/results` about 140 energy maps of end groups against tips (H2O, NH3, HF, HCN, CO, ...). Not analysed yet.

## 8. Missing before publication

1. **f⁻ of the two faces differs**: 68 % of the removed electron is on the upper half of the slab, although the slab is symmetric. The charged cell is periodic with a dipole layer and has a dipole of -7.7 e Å. The shape on the upper face may still be right; it needs a check, e.g. a thicker slab, or f⁻ from the density of the highest occupied states of the neutral slab.
2. f⁻ is normalised to one electron per cell, so its coefficient depends on the cell size. Normalise per surface Cl.
3. Fukui against a Cl term with an optimised exponent, and the exponent of the Na term.
4. **Transfer to a molecule that was not fitted.** Here each molecule has its own coefficients, and they vary: for O the Fukui coefficient goes from -788 to -2225 eV Å³. Fit all molecules together with shared types and leave whole molecules out. For CO tips this was done (§7) and Fukui did not help.
5. Another surface, where Fukui could show an advantage over fitted pair terms: metals (grids for Cu, Ag, Au exist).
6. Left-out sites lie between fitted sites of the same scans grid; the error for other tilts or relaxed molecules is not known.

## 9. Meaning for SurfMol

The folded NaCl potential has four channels, the fourth is empty. By these results the best use is a **short-range Na repulsion**, not a hydrogen-bond term; Fukui or Cl softness would be the next one. Not tested yet: this with fitted C6 instead of exact D3, and folded into the cosine basis.
