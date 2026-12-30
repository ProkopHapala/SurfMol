---
type: report
title: Port of the hydrogen-bond correction of Paolo Nicolini from FireCore
description: molff::pn (CPU), oclff::pn (GPU, FireCore kernels), moltopo::assign_pn (types); checked against the fitting code; relaxation of dimers. Status - unverified by the user, site mode undecided.
tags: [hbond, nonbonded, port, firecore, opencl]
timestamp: 2026-12-30
---

# Hydrogen-bond correction (PN) in SurfMol

Status: **implemented, tests below pass, not confirmed by the user, not wired into `MolWorld` or the apps.** Follows `2026-12-25_hbond_length_debug.md`.

## What it is

A whole non-bonded model (it replaces LJ, it is not added to it):

| pair | law |
|---|---|
| atom - atom | Morse (exponent 1.6) + point Coulomb + H2: attractive Morse branch times `1 - min(H_i H_j, 0)` |
| atom - site | SR3: `H S(r/4 Å) / cosh(r/R0)`, `H = H_epair(site) H_real(atom)` |
| site - site | nothing |

Sites: 1.2 Å from the host, on lone pairs of O and N and beyond each donor H. Pairs 1-2 and 1-3 are excluded, counted through host-site links too; all other pairs interact, also inside one molecule (decided by the user 2026-12-30; the fit itself is intermolecular).

## Where

| part | file | reference |
|---|---|---|
| parameters | `data/hbond_pn/`, `molff::pn::params` | `Paolos_Data/EpairTypes.dat` |
| pair laws, exclusions, evaluation of atoms + sites | `molff::pn` (`laws.rs`, `mod.rs`) | FireCore `PNNonBond.h`, `EpairSR.h` |
| sites: which, where, forces back to atoms | `molff::pn::sites` | FireCore `pyBall/OCL/MMFF.py:toMMFFsp3_loc_PN, makeConfGeom` |
| GPU, many replicas | `oclff::pn::PnOcl`, kernels `opencl/{EpairSR,relax_nonbond_pn,relax_epair}.cl` unchanged from FireCore 576c17e4 | `MolecularDynamics.py:init_PN, run_getNonBondPN_split` |
| types from elements and bonds | `moltopo::assign_pn` | FireCore `epair_system.py` |

## Checks (2026-12-30)

| check | result |
|---|---|
| site positions of the 10 fit molecules vs FireCore builder | max 2.2e-7 Å (reference is single precision) |
| energies by term, 80 dimers x 55 geometries, vs the fitting code `FitREQ_PN` | vdW 9e-8, Coulomb 5e-8, H2 5e-8, SR 5e-8 eV = last printed digit; tolerance 1e-6 |
| forces on atoms (site forces given back) vs central differences, 10 dimers, every kind of site | max 4e-10 eV/Å; total force and torque 1e-16 |
| GPU vs CPU, 4 systems, 8-10 replicas each | forces 1.6e-6 eV/Å at max\|F\| 7.7, energy 1.4e-6 eV |
| types of the 10 fit molecules from elements and bonds | all atoms equal to the typed files |

First run of the energy check failed (vdW 2.3e-6 eV at r = 1.5 Å, E = 32 eV): the test took the axis of the site from the host in double precision, the reference from single precision. The test now does as the reference; the tolerance was not changed.

## Relaxation of dimers

`surfmol/tests/relax_hbond_pn.rs`: bonded terms of `MolWorld` (UFF, MMFFsp3) + PN given to `MolWorld::relax` as soft force, `nonbonded = None`. Converged to max|F| < 1e-4 eV/Å; the minimum checked without the solver. Lengths X..Y in Å, binding = PN energy minus the same with one molecule 100 Å away (monomers not relaxed), UFF:

| dimer | charges | geometry in data/xyz | relaxed | binding [eV] | LJ model before (report 12-25) |
|---|---|---|---|---|---|
| water | RESP of the fit | | 2.98 | -0.226 | |
| formic acid | RESP of the fit, by type | 2.93 | 2.82 | -0.601 | 3.53, -0.19 |
| guanine-cytosine | of data/xyz, origin unknown | 2.92, 2.92, 2.77 | 2.99, 3.02, 3.02 | -1.106 | 3.44-3.57, -0.52 |
| adenine-thymine | of data/xyz, origin unknown | 2.94, 2.83 | 3.01, 2.94 | -0.647 | none within 3 Å, -0.37 |

MMFFsp3 gives the same lengths within 0.01 Å and bindings within 30 meV. Bonds are straight (173-180°). Base pairs: 13-16 atoms are typed by extrapolation beyond the fit set and the charges are not RESP, so these numbers show that it works, not how accurate it is. Geometries: `debug/relax_hbond_pn/`.

## Sites: formula or spring particles (open, the user decides)

Now: sites are not particles. Before the pair pass each is placed from its host and 1-3 bonded atoms; after it, its force goes to those atoms by the transpose of the derivative of that formula. The pair pass is unchanged and pairwise. Cost on CPU (optimized build): 0.05 us per site; 26 % of the non-bonded time for a water dimer (6 atoms, 8 sites), 6.7 % for a base pair (29 atoms, 14 sites); linear in the number of sites while pairs grow quadratically.

FireCore integrates sites as particles on springs (bond + angles in the bonded forcefield). The user prefers that for UFF and MMFFsp3 (2026-12-30) and rigid sites for RAFF. `PnOcl` and `eval_particles` take positions of atoms and sites, so they serve both; spring particles need the bonded terms of sites in `Uff`/`MmffSp3` and sites in the solver, which is not written. On the GPU the formula variant needs two small kernels (place, give back), not written either.

Weak points of the formula: the site of an amine N jumps when N passes through the plane of its neighbours; a linear X-O-X has no direction (the code stops there).

## GPU cost of both variants, kernels launched one by one (2026-12-30)

The user's concern: an additional kernel and the traffic of site positions through global memory. Measured in the pipeline where it applies (separate kernels per step, as FireCore). RTX 3090, 4096 replicas, µs per call. **The GPU was shared with a training job of the user (utilization ~90-100 %)**, so absolute times are inflated; repeat on a free GPU before quoting them.

Formula sites, SurfMol: `opencl/pn_sites.cl` (`placeSites`, `projectSites`) around the unchanged pair kernels, `oclff/src/bin/pn_site_bench.rs`; wall time of 200 calls, least of 5; `debug/pn_site_bench/formula_sites.tsv`. Parity with CPU: 2.5e-6 eV/Å (`test_pn_cl.rs:sites_on_gpu`).
Spring sites, FireCore 576c17e4: its own step with and without site particles; OpenCL event times, median of 40; `debug/pn_site_bench/firecore_spring.md`, scripts in `debug/pn_site_bench/fc_bench/`.

| | xylitol 22 + 15 | guanine-cytosine 29 + 14 |
|---|---|---|
| **formula**: place sites | 6.0 | 6.6 |
| **formula**: forces of sites to atoms | 20.9 | 32.8 |
| **formula**: sum of the two kernels | **26.9** | **39.4** |
| **springs**: bonded + move, with minus without sites | 23.6 (12.3 of it: donor H become nodes) | 28.7 (18.4) |
| **springs**: clearing of forces, with minus without | 9.2 | 8.2 |
| **springs**: sum | **32.8** | **36.9** |
| both as built: atom-atom kernel launched over rows of sites too | 13.3 | 12.2 |
| for scale: atom-atom kernel (with rows of sites), FireCore / SurfMol | 52.2 / 58.8 | 60.4 / 67.5 |
| for scale: site-atom kernel, FireCore / SurfMol | 77.8 / 90.8 | 86.0 / 99.3 |

Reading: per step the two variants cost the same within the scatter of this measurement (formula 27-39 µs, springs 33-37 µs, against 130-170 µs of pair kernels that both need). The timing methods differ (wall time including enqueue for SurfMol, device events for FireCore), which counts against the formula variant by the 5-10 % that the same pair kernels differ.
Not yet used by the formula variant: `projectSites` recomputes the transfer once per atom and site (xylitol: 40 times for 15 sites); the atom-atom kernel could run over atoms only (the 12-13 µs row).
Small batches: at 64 replicas the two site kernels are 35-54 % of the pair kernels; enqueueing a kernel costs 5-8 µs whatever it does.

What the per-step time does not show:
- Accuracy of springs (FireCore `doc/Tasks/HbondEpair/paolo_validation_2026-12-23.md`, not re-measured here): binding within 3 meV of the fit and sites within 0.013 Å for H2O-H2O, pyridine-H2O, HCN-HCN, HCONH2 dimer; **HCOOH dimer -643 instead of -517 meV, sites of the carbonyl O move 0.54 Å**; cause not examined. Spring constants (10 eV/Å², angles from the host) were never fitted.
- Number of steps: sites on springs are additional unknowns that have to relax; FireCore `deferred_scientific_questions.md` guesses 3x fewer steps without them, untested.

SurfMol's own GPU relaxation (`stiff_relax.cl`) is one kernel that relaxes a whole replica, pair pass inside. Neither variant adds a kernel there: springs mean more unknowns in the factorization, the formula means arithmetic in the force pass. The correction is not in that kernel yet; nothing measured.

## Decisions of the user (2026-12-30, evening)

- **Sites are particles with their own inertia on springs in UFF and MMFFsp3**, as in FireCore: a site computed from atoms jumps when an amine N inverts. Integration into `StiffRelax` / `stiff_relax.cl` / `MolWorld`: labbook `2026-12-30_hbond_pn_stiff_debug.md`; spring terms of FireCore: `2026-12-30_firecore_site_springs_spec.md`, reference numbers `data/hbond_pn/ref/springs_{mmff,uff}.dat`.
- Site terms pushing real atoms (water H-O-H 104.5° without sites, 107.9° MMFFsp3, 113.2° UFF) is expected and wanted.
- Carbonyl-O sites turning freely around C=O in MMFFsp3 is a defect: the pi-pi term is missing (`Kpp = 0` for O3, O4). Value: "use what we have for other types" → 2.0, as C_2, set in `data/AtomTypes_MMFFsp3.dat` (SurfMol only; FireCore's table still has 0). UFF keeps its dihedral site-host-R-W (like ethylene).
- The site bond is twice as stiff in UFF (`E = K dl²`, 20 eV/Å²) as in MMFFsp3 (`E = ½ K dl²`, 10 eV/Å²) with the same `Kepair = 10`: known, stays, now documented in FireCore (User Guide Pitfall 11, comments at both constants).
- FireCore bug fixed: `MolecularDynamics.pack_system` left `pbc_shifts` undefined for non-periodic systems (forces wrong by up to 490 eV/Å with left-over GPU memory).

## Open

1. Inside the solver, in `MolWorld` and in the GPU relaxation `StiffOcl`: written and tested 2026-12-30 (`MolWorld::setup_relax_hbond`; tests `test_stiff_pn`, `test_stiff_pn_cl`, `relax_hbond_pn`), not yet committed or confirmed by the user. Kpp of O3, O4 set to 2.0 in `data/AtomTypes_MMFFsp3.dat` (user: "use what we have for other types"; value of C_2): carbonyl sites then stay within 0.02 Å of ideal, formic acid dimer in MMFFsp3 binds -609.9 meV (-617.9 with 0). Known: springs hold an amine N on its side (12 eV/Å pushes N of NH3 through the plane in UFF, the site stays behind and pulls it back; not in MMFFsp3); a planar start can end on a saddle (`MolWorld::relax` does not disturb it); a relaxation takes 1.2-3x more steps than with Lennard-Jones, one step costs about the same; benchmark numbers are from a shared GPU. Surface + this model: written, not tested.
2. Types of nucleobases follow FireCore: ring N-H gets N3 (pyridine), NH2 gets N4 (imine); with three neighbours they get no site, but keep the acceptor amplitude `H_real`. One deviation from FireCore: N3-H of thymine/uracil is N6 (imide), FireCore has N3. Water (O1/H7) and carboxylic C=O (O4) get the fit types, where FireCore's nucleobase function has no rule.
3. Charges: `data/xyz` has hand-set or undocumented charges, some molecules not neutral (formamide -0.15); `read_xyz` reads a missing charge as 0 without a word. The fit assumes RESP.
4. No periodic boundary in `PnOcl` (kernels built with `PN_NO_PBC`); no cutoff or neighbour list on CPU (`eval_particles` is O(N²)).
5. Performance of `PnOcl` not measured.
