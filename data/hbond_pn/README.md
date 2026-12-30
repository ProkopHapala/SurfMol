---
type: data
title: Hydrogen-bond correction (PN) — parameters and reference
description: Fitted parameters of the hydrogen-bond correction of Paolo Nicolini, the molecules of the fit, and reference values from FireCore for tests.
tags: [data, hbond, forcefield-params, reference]
timestamp: 2026-12-30
---

# Hydrogen-bond correction

Inputs of `molff::pn`. All copied from FireCore (commit 576c17e4), nothing edited.

| path | what | from |
|---|---|---|
| `EpairTypes.dat` | Fitted amplitudes per type (`H_real`, `R_epair`, `H_epair`) and settings (SR3, cutoff 4 Å, site distance 1.2 Å, Morse exponent 1.6). Its header says what presence or absence of a type means. | `tests/tMMFF/epair/Paolos_Data/EpairTypes.dat` |
| `mol/*.xyz` | The 10 molecules of the fit: `type x y z charge`, RESP charges. | `Paolos_Data/mol_xyzs/` |
| `ref/sites.dat` | Positions of all sites of these molecules from the FireCore builder, and its bonds. | made by `scripts/dump_firecore_pn_sites.py` |
| `ref/channels.dat` | Interaction energies by term (vdW, Coulomb, H2, SR) of 80 dimers x 55 geometries: FireCore kernels and the fitting code `FitREQ_PN`. | `tests/tMMFF/epair/out_paolo_validation/channels.dat` |

R and E of the types are in `../AtomTypes_MMFFsp3.dat`, which equals `Paolos_Data/AtomTypes.dat` except Kpp of O3 and O4: 2.0 instead of 0.0 (2026-12-30, see the comment in that file). The correction itself does not read Kpp; it changes only the MMFFsp3 pi-pi term of C=O.

Types: N1 ammonia, N2 nitrile, N3 pyridine, N4 imine, N5 pyrrole, N6 imide, N7 amide; O1 water, O2 hydroxyl of acid, O3 carbonyl, O4 carbonyl of acid; H1-H8 the hydrogens on them (H2: C-H of HCN). Other molecules get these types by `moltopo::assign_pn`, partly by extrapolation.

Tests: `crates/libs/molff/tests/test_pn.rs`, `crates/libs/oclff/tests/test_pn_cl.rs`, `crates/libs/moltopo/tests/test_assign_pn.rs`.
