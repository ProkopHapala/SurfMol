---
type: report
title: Hydrogen-bond correction (PN) inside the implicit solver - labbook
description: Sites as particles on springs in UffStiff / MmffSp3, PN pair laws in PairFF and stiff_relax.cl, MolWorld integration, benchmark. Working notes. Status - unverified by the user.
tags: [hbond, relaxation, opencl, labbook, performance]
timestamp: 2026-12-30
---

# PN inside `stiff_relax` - labbook

Continues `2026-12-30_hbond_pn_port.md`. Decision of the user: for UFF and MMFFsp3 sites are particles with mass, held by springs as in FireCore.

## Tolerances set before the first run

| check | tolerance | why |
|---|---|---|
| bonded terms vs FireCore reference files | 1e-5 eV per term, 1e-4 eV/Å per force component | FireCore kernels are single precision: K up to 30 eV/Å² times 1e-6 Å (one ulp of a coordinate of ~8 Å) = 3e-5 eV/Å |
| pairs in the CPU solver vs `PnSystem::eval_particles` | 1e-10 eV, eV/Å | both double precision, pairs up to ~30 eV/Å |
| pairs + bonded on GPU vs CPU | 1e-4 (stiff), 1e-5 (soft) eV/Å | the same limits as `test_stiff_cl.rs` has for the old model |
| forces vs central differences (h = 1e-5 Å) | 2e-5 eV/Å | as `test_stiff_relax.rs` |
| minimum checked without the solver | energy 1e-6 eV, max\|F\| 1.1 x convergence limit | as `relax_mol_world.rs` |

The first row was replaced before its first run, when the double precision reference files arrived: 1e-7 eV per term, 2e-6 eV/Å (UFF file header: its two evaluators agree to 1.0e-6). Reached: 5e-9 eV, 4e-9 eV/Å.

## Log

1. `gauss_newton` test with h = 1e4 fs (copied from `test_stiff_relax.rs`) failed for H2O, NH3, HCN, xylitol. Not the springs: the Gauss-Newton spectrum follows the true Hessian (`examples/pn_gn_debug.rs`), and the same step with h = 100 fs reduces a perturbation 200x. At 1e4 fs inertia is ~1e-7 of the stiffness and free rotation of a tiny molecule makes `BlockChol` pivots nearly singular. The solver never exceeds h_max = 200 fs; the test now uses 200 fs. HCN in addition had the collinear torsion.
2. Collinear host (nitrile N): FireCore's torsion site-host-R-W has no meaning (9.6 eV, 3.6e6 eV/Å for the ideal HCN). Left out at setup if the host type has Ass = 180. Only the HCN `displaced` block of the UFF reference differs, by that term (0.1 eV).
3. Amine test, first version: sign of the height of N came from a lab vector, so ammonia turning over as a whole looked like an inversion, and the formula site "did not jump". Now the normal follows the order of the three H, and 12 eV/Å instead of 3 is needed to cross the plane at all.
   Result UFF: N crosses the plane, the site on a spring moves at most 0.14 Å per step, the formula site jumps 2.40 Å. But the site stays on the old side (+1.05 Å above the plane with N at -0.15) and pulls N back when released. MMFFsp3: 12 eV/Å does not get N across. So springs remove the jump and also suppress inversion.
4. Planar dimers start on a symmetric point, so the first physics table had O4 sites unrotated: a saddle. Disturbed and relaxed again, MMFFsp3 with Kpp(O4)=0 gives FireCore's state, sites 26 deg, 0.54 Å off. UFF with sites as functions of atoms is a saddle there too (-2.3606 -> -2.4002 eV): the value in the test `dimers` is not a minimum.
5. Mass of sites 1, 4, 12, 40: steps to converge within about 20 % of each other, no best value for all; stays 12.

Tables: `cargo test -p surfmol --test relax_hbond_pn -- --nocapture`, `cargo run --release -p oclff --bin stiff_relax_gpu_bench hbond`.

## Baseline (before any change)

`cargo test -p molff`: all pass. `test_stiff_cl`: 7 pass. `relax_mol_world`: 5 pass, 1 ignored. `relax_hbond_pn`: 1 pass.

## Design

- Unknowns: atoms, sites, unit vectors. `StiffFF::natoms()` stays "atoms of the caller"; new `nsites()`; `init_units` fills everything behind the atoms. So `set_atoms`, `relax_replicas` and `ext` need no change.
- H2 folds into Morse: E = eps u (u - 2s), s = 1 - min(Hi Hj, 0); with w = u/s it is eps s² w (w - 2), i.e. Morse with R0' = R0 - ln(s)/alpha, E0' = eps s². The pair table has the same three numbers as Lennard-Jones: R0', E0', qi qj.
- UFF: sites are appended to the topology of `Uff` (bond, angles, azimuth dihedrals), so evaluation and kernel are the existing ones.
- MMFFsp3: a site is one more neighbour of its node; new is only the number of neighbours coupled to the pi vector.
