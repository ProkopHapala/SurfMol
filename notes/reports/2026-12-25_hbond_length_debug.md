---
type: report
title: Why hydrogen bonds relaxed to wrong lengths (CPU NonBondedFF)
description: LJ depth was squared; the H-bond correction is inactive for UFF types; N_R has the wrong sign as acceptor.
tags: [debug, hbond, nonbonded, uff]
timestamp: 2026-12-25
---

# Hydrogen-bond lengths

UFF bonded terms + `NonBondedFF` (LJ + Coulomb + Hb), charges from the xyz files, relaxed to max|F| < 4e-4 eV/A. Lengths X..Y in A; binding = non-bonded energy at the relaxed geometry minus with one molecule moved away (monomers not relaxed), eV.

| model | formic dimer | binding | guanine-cytosine | binding | adenine-thymine | binding |
|---|---|---|---|---|---|---|
| geometry in data/xyz | 2.93 | | 2.77, 2.92, 2.92 | | 2.83, 2.94 | |
| before (eps squared) | 2.44 | -0.49 | 2.50, 2.52, 2.52 | -1.14 | 2.50, 2.51 | -0.61 |
| **eps fixed (current code)** | 3.53 | -0.19 | 3.44, 3.49, 3.57 | -0.52 | no H-bond within 3 A | -0.37 |
| + Hb = 0.93 on H of N-H, O-H; other Hb from the table | 3.04 | -0.33 | 2.92, 2.99, 3.19 (bent, 113-164 deg) | -0.69 | 2.90, 2.99 (bent, 88-138 deg) | -0.34 |
| + Hb by role (below) | 3.04 | -0.33 | 3.10, 3.12, 3.13 (167-175 deg) | -0.80 | 3.08, 3.16 (168-176 deg) | -0.39 |

## Causes

1. **LJ depth squared** (fixed). `combine_req` gives eps_ij = sqrt(E_i)*sqrt(E_j); `get_ljqh` squared it again. FireCore `Forces.h:getLJQH`, `opencl/Forces.cl` and `raff.rs` do not. For H..O: 5e-6 instead of 2.2e-3 eV. Clue: at the relaxed formic dimer the formula gives +20.6 eV per H..O, the program reported -1.53 eV in total. Test: `crates/libs/molff/tests/test_nonbonded_lj.rs`.
2. **H-bond correction inactive** (open). UFF types give every hydrogen `H_`, with Hb = 0, so Hb_i*Hb_j = 0. The non-zero values (0.93) are in rows `H_N`, `H_O`, which nothing assigns. Without it R(H)+R(O) = 3.19 A keeps the atoms apart.
3. **Sign of `N_R`** (open). The table has Hb = +0.9 for N_R, -0.9 for N_3, N_2. An acceptor N_R (cytosine, adenine ring) gets no correction from H, and N_R..O pairs get a spurious one (0.9*-0.95 < 0), which bends the bonds. Amide and amino N are N_R since the bond-order change of the same day, so this concerns them too. "By role" means: H on N/O +0.93, N with 2 or fewer neighbours -0.9, O -0.95, N with 3 neighbours and all else 0.
4. **Remaining error** with Hb by role: 0.1-0.4 A too long, binding too weak. Charges contribute: formic acid in the file has O = -0.20 for both oxygens; with OPLS-like charges 2.99 A and -0.46 eV. The FireCore PN model (Morse + H2 + lone-pair sites) is the quantitative solution, see FireCore `doc/topical_audit/hbond_epair_correction.md`.

## Decision (2026-12-25)

`Hb` stays as it is; causes 2 and 3 are left open on purpose. Setting Hb by role was only a trial and is not in the code. Hydrogen bonds will be done properly with the H-bond correction of Paolo Nicoliny from FireCore. **Until then H-bonds from the CPU `NonBondedFF` are too long (about 3.5 A) and too weak; do not use them for conclusions.**

Where it is in FireCore:
- `doc/topical_audit/hbond_epair_correction.md` - start here; links the design axioms, user guide and validation
- `cpp/common/molecular/EpairSR.h` - CPU reference of the short-range terms
- `cpp/common_resources/cl/EpairSR.cl`, `relax_epair.cl`, `relax_nonbond_pn.cl` - GPU kernels
- `tests/tMMFF/epair/Paolos_Data/` - `EpairTypes.dat`, `AtomTypes.dat`, reference geometries
- `tests/HBond_MD/reply_to_prokop_hbond_MD.md` (2026-12-23) - what the fit covers, and which parameters are still preliminary

To keep in mind when porting: the model is Morse (not LJ) + isotropic H2 term + spherical short-range terms on lone-pair and sigma-hole sites, so its parameters must not be put into the LJ formula here. It is fitted to intermolecular energies of rigid monomers with RESP charges. Sites on N depend on the environment (pyridine N has one, amide and pyrrole N none), which `N_R` alone does not tell. The table above serves for comparison.

Strength scan of Hb(H) with roles, formic dimer O..O: 0.3: 3.45, 0.5: 3.38, 0.7: 3.27, 0.8: 3.20, 0.93: 3.04 A. Steep near 1, where the repulsion vanishes.

## Related, not changed

`NonBondedFF::make_plqs` takes sqrt of `req[1]`, which already is sqrt(E) (FireCore `REQ2PLQ` does not). Pauli and London coefficients to the surface are therefore 1/E^(1/4) = 4-5 times too large. The surface amplitude `PLQ_AMP` in the editor may have been tuned with it.
