---
type: task
title: "Plan E1: ports against MMFFsp3 in the same GPU kernel"
description: Self-contained hand-over plan. Put MMFFsp3 bonded terms into the replica kernel that already runs the port forcefield, compare cost, relaxation and dynamics at equal conditions, then add a pi-pi alignment term to the ports. Outlook to the reactive version.
tags: [gpu, opencl, raff, ports, mmffsp3, benchmark, projective-dynamics, kpp, reactive, paper]
timestamp: 2026-12-22
---

# Plan E1: ports against MMFFsp3 in the same GPU kernel

**Status 2026-12-22: steps 1–5, 5a and the kernel part of 7 done and checked, awaiting user confirmation. Open: step 6 (dynamics) and the rotation profiles of step 7.** Results: `notes/reports/2026-12-22_ports_vs_mmffsp3.md`. The second row of section 8 applies in part: similar cost per step, but ports do not relax faster at equal stiffness.

## How to continue in the terminal

```
cd /home/prokophapala/git/SurfMol
claude --continue        # keeps the old conversation, or:
claude                   # fresh; first message: "Read notes/tasks/2026-12-22_ports_vs_mmffsp3_plan.md and start with step 1"
```

Rules are in `AGENTS.md`. Nothing from the earlier work is committed; the new files are listed at the end.

## 1. Question

On the GTX 1650, xylitol, wall clock, the port kernel does 24.4 M replica-steps/s and FireCore MMFFsp3 5.60 M. That factor of 4.4 mixes two things: **the forcefield** and **how the kernel is written** (one fused kernel in local memory against several kernels with global buffers). E1 separates them.

Two layers must be compared, because they can give different answers:

| Layer | Question |
|---|---|
| A. Cost of one step | How much does the bonded part cost, ports against MMFFsp3, with everything else identical? |
| B. Time to a relaxed structure | Ports can use projective dynamics (PD) with a constant matrix. MMFFsp3 angles are nonlinear, so it can only take small explicit bonded substeps. Which one gets there first? |

My expectation, not measured: layer A will show a small difference, because the port sweep is only about a quarter of a xylitol step. The advantage of ports should then come from layer B.

## 2. Why ports (arguments to test and to keep for the paper)

1. **Made for linearized solvers.** Each port is a spring to a point fixed in the frame of the atom. For given rotations the bonded energy is quadratic in the positions, so PD has a constant matrix. The precomputed contact potential, a spring with a polynomial tail, fits the same form.
2. **Pi-pi alignment can be added** in the same form (section 5).
3. **It is a particle system.** Each atom has a position, a rotation and a list of partners. There are no angle or dihedral lists. This suits the GPU.
4. **It can become reactive.** Give the ports a dissociative radial term and take partners from a neighbor search instead of a fixed list. The rotation solver stays the same (section 7).

**Name.** In this repo the forcefield is called RAFF, rigid-atom forcefield (`raff.rs`). The reactive version is `raff_reactive.rs`, and the planar one is `rarff2d.rs`, mostly for interactive drawing. This plan says RAFF. A different name for the paper, such as RAFFF, is open; do not rename code without asking.

### 2.1 UFF, MMFFsp3, RAFF: how linear is the stiff part? [user's argument; table derived, not tested]

The main purpose of ports is a stiff part that a fast linear solver can handle: freeze the orientations, solve a linear problem for positions, update the orientations, repeat (PD and similar splittings). In this view MMFFsp3 is halfway between UFF and RAFF:

| | UFF | MMFFsp3 | RAFF |
|---|---|---|---|
| Orientation carried by an atom | none | one axis, the pi vector (2 angles) | full frame (3 angles) |
| Bonds | spring, length only | spring, length only | part of the port |
| Angles | explicit, nonlinear | explicit, nonlinear, up to 6 per atom | none, part of the port |
| Planarity | inversion term, nonlinear | pi-sigma: quadratic in the bond vector at fixed pi vector | part of the port |
| Conjugation | torsion, nonlinear | pi-pi: quadratic in the pi vectors | same term, with `Kpp` (section 5) |
| Terms that do not become quadratic at fixed orientations | bonds, angles, torsions, inversions | bonds, angles | none |

- Bonds are easy to repair in all three: a spring to the point `l0·h` with the bond direction `h` frozen has a constant matrix. **The angles are the real difference.**
- **Corrected by step 5a:** angles can stay in PD as they are, with the true energy. The bond entries of the matrix already cover their stiffness. RAFF still needs only one projection per atom, the rotation, which has a closed-form optimum.
- The pi-sigma matrix is `2·Ksp·n nᵀ/l²`. It changes with the pi vector, so it is linear but not constant. The port matrix is constant.

## 3. What exists

| File | Content |
|---|---|
| `opencl/raff_replica.cl` | one replica = one workgroup, all in local memory. Kernels `run`, `diag`. Bonded part: `node_tips`, `gather_ports`. Non-covalent part: `soft_force` |
| `scripts/bench_replica_md.py` | `parity sat cost relax hot dyn check wall fire [system…]`; class `System` builds six test systems, 22–116 atoms |
| `notes/reports/2026-12-22_replica_md_benchmark.md` | all measured numbers |
| `notes/reports/2026-12-22_port_forcefield_paper_notes.md` | claims, evidence, missing experiments E1–E7 |
| `notes/designs/2026-12-22_rigid_atom_gpu_gaps_and_proposals.md` | gaps, options, overall plan |
| `debug/bench_replica_md/firecore_mmffsp3_params_xylitol.txt` | parameters FireCore really uploads for xylitol, printed by `dump_firecore_params.py` for `xylitol_paolo.xyz` (same folder) |

Run scripts as `PYTHONWARNINGS=ignore python3 -u scripts/bench_replica_md.py …`. Never run two GPU timings at once.

## 4. MMFFsp3 as FireCore computes it

Source: `/home/prokophapala/git/FireCore`, commit `e42e8b33`, `cpp/common_resources/cl/relax_multi.cl`. Main function `evalMMFFf4` (line 421), called from `getMMFFf4`. Helpers: `evalAngCos` :105, `evalAngleCosHalf` :121, `evalPiAling` :157, `evalBond` :175.

Per node, up to four neighbors, `h` = unit bond vector, `n` = pi vector:

| Term | Energy | Parameters |
|---|---|---|
| Bond | `½ k (l−l0)²`, node–node bonds counted once | `bLs`, `bKs` |
| Angle, all pairs | `K (1−cos((a−a0)/2))` | `apars.xy` = cos, sin of `a0/2`; `apars.z` = `4·Kss` |
| Pi-sigma | `Ksp (n·h − c0)²` | `Ksp`, `apars.w` |
| Pi-pi | `Kpp (1−|n_i·n_j|)`, node–node | `Kpp` |

- The pi vector is dynamical. Its force and velocity are projected perpendicular to it, it uses the same time step, and it is renormalized every step.
- Atoms have no masses in that integrator. In our kernel use real masses; the pi vector needs a chosen inertia, to be stated in the report.
- Bond parameters come from `cpp/common_resources/BondTypes.dat` (identical to our `data/BondTypes.dat`). Atom types of the benchmark come from `tests/tMMFF/epair/Paolos_Data/AtomTypes.dat`, **not** from `cpp/common_resources/AtomTypes.dat`, which has other `Asp`, `Ksp`, `Kpp` (corrected in step 1). `Ksp` and `Kpp` are multiplied by 3 (`Ksp_Scale`). `Kpp_ij = 3·sqrt(Kpp_i Kpp_j)`. An atom without pi electrons next to a pi atom gets `apars.w = 0`. C++ builder: `MMFFBuilder.h:3910`; Python builder: `pyBall/OCL/MMFF.py:389`.
- A fused local-memory version already exists: `evalMMFFf4_local1` (:5752) and `_local2` (:5348). Use it as a pattern only. **It has a bug:** the end of the loop has `hp.xyz += hp.xyz*MDpars.x`, where it should add the velocity `vp`, so pi vectors never rotate.

**Three facts that affect fairness**

1. **In the FireCore benchmark all 22 xylitol atoms are nodes**, hydrogens included. Each step therefore handles 22 node evaluations and 22 pi vectors, where 10 are needed. Our version must use 10 nodes. Part of the 4.4× may come from this alone.
2. **Stiffness differs.** MMFFsp3 bonds are 10–24 eV/Å² (C–C 10.1, C–O 12.7, C–H 16.5, O–H 24.4); our ports use 30 for all.
3. **Our ports bend too stiffly.** The MMFFsp3 angle term gives `K/4` ≈ 6 eV/rad². For an atom with two ports of length `r` I derive `k r²/2`, which is 34 eV/rad² for C–C at 30 eV/Å² and about 11 at 10 eV/Å². Stiff bends shorten the stable step for ports. Softer sideways stiffness needs anisotropic ports, which do not exist yet.

## 5. Pi-pi alignment for ports [derived, not tested]

Let `n_i = R_i z_i` be the pi axis carried by the atom frame, and `s = sign(n_i·n_j)`. Then

`Kpp (1 − |n_i·n_j|) = ½ Kpp |R_i z_i − s n_j|²`

This has exactly the form of a port with a massless tip. With `n_j` taken from the previous sweep, the only change in the rotation solve is

`H_i += Kpp · s · n_j z_iᵀ`

The rotation solver and the PD matrix do not change. No force on positions is added directly; it arises because the rotations change. The term also helps atoms with two collinear ports, whose rotation about the axis is otherwise undefined. It gives a barrier for rotation about conjugated bonds, which ports lack now. Pi-sigma is not needed, because the ports already keep an atom planar.

To be tested:
- `n_j` lags by one sweep. How many sweeps are needed until forces are exact? Exact forces and angular momentum need all rotations converged together.
- `s` flips at 90°, where the energy has a cusp. MMFFsp3 has the same.
- Cost: one `float4` per node in local memory and one extra barrier.
- Only for pairs where both atoms have pi electrons.

It does not cure torsion in sp3 chains such as ethane or butane.

## 6. Steps

Three variants, one build option `BOND`: **0** ports, **1** MMFFsp3, **2** ports with `Kpp`. Everything else is shared: non-covalent code, exclusions, integrator, masses, workgroup size, replicas, starting structures.

| Step | Work | Check before going on |
|---|---|---|
| **1. Parameters** | In `System`: assign types (C_3, C_R, O_3, O_2, N_R, N_2, H), read the FireCore tables, build `apars, bLs, bKs, Ksp, Kpp` for nodes only | xylitol equals the saved FireCore table for the 10 heavy atoms; a missing type stops the script |
| **2. Reference** | MMFFsp3 energy and forces in numpy f64, including pi forces | finite differences to 1e-8; net force and torque zero; bonded forces equal FireCore on the same geometry |
| **3. Kernel** | `BOND=1`: node lanes compute terms, write recoil on neighbors and on neighbor pi vectors to local memory; all lanes gather; node lanes move pi vectors | GPU against numpy ≤ 2e-5 eV/Å on all six systems; no register spill; `BOND=0` timings unchanged |
| **4. Layer A** | `cost` and `wall` for variants 0 and 1, at saturation; also variant 1 with all atoms as nodes, to reproduce the FireCore setting | table: ns per bonded sweep, M replica-steps/s, three repeats |
| **5. Layer B** | `hot` from the same 600 K snapshots, to max force 0.01 eV/Å on each model's own forces. MMFFsp3: damped MD and FIRE, with 1, 2, 4, 8 bonded substeps, and the best splitting found in 5a. Ports: the same schemes, and PD. Step and damping scanned for each | table: µs per relaxed replica, best setting of each, fraction converged |
| **5a. Linear splitting, f64** | Before the GPU runs of step 5. Same implicit step for both models, linear problem solved exactly, so no solver tuning is involved. Ports: rotations frozen. MMFFsp3: bond directions and pi vectors frozen, angles (i) as lagged force, (ii) as projections | table: iterations to converge against outer step 4–20 fs, and the largest step that still converges. This tests section 2.1 directly |
| **6. Dynamics** | `dyn`: largest stable outer and inner step for each | energy drift per ps at each step |
| **7. Kpp on ports** | `BOND=2` | f64 finite differences with converged rotations; sweeps needed; planarity and rotation profile of butadiene, biphenyl, formic acid |
| **8. Report** | `notes/reports/<date>_ports_vs_mmffsp3.md`; update paper notes (§3.1, §6), `opencl/README.md`, `CODEMAP.md` | user review |

### 6.1 Result of step 1

`System.mmff()` and mode `params` in `scripts/bench_replica_md.py`; table `debug/bench_replica_md/params.tsv`. Run: `PYTHONWARNINGS=ignore python3 -u scripts/bench_replica_md.py params`.

- All six systems equal what FireCore uploads (fresh dumps `mmffsp3_<system>.npz`), slot by slot, to 1e-6. The older saved xylitol table agrees too. A missing type stops the script.
- Types: C_3, C_R, N_R, N_2, O_3, O_2, H_, from element and number of neighbors. N_3 is defined but does not occur.
- Terminal O_2 is not a node here. Nothing is lost: its `Kpp` is 0 in this table, so its pi vector acts on nothing else.
- **In alkanes the pi vectors do no physics.** C_3 has `Ksp = 0`, so C16H34, the nonanes and the hydropentacenes have pi vectors coupled only to each other (`Kpp` 3.9), with no force on atoms. They cost time without effect. **User decision 2026-12-22: alkanes have no pi-pi.** `mmff()` now sets `Kpp` only on bonds where one atom has pi electrons and the other has pi electrons or a lone pair next to a pi atom. `mmff(fc=True)` keeps FireCore's rule, only for the comparison in mode `params`.
- **Conjugated bonds are too short.** The order is inferred as 1 + min(npi), so every ring bond of G–C counts as double: C–C 1.334 Å against 1.411 Å in the input geometry, C–N 1.282 against 1.34–1.39 Å. "Matched" ports inherit this. Relevant for comparing structures in step 5.

### 6.2 Result of step 2

`ref_mmff` (f64 reference) and mode `ref` in `scripts/bench_replica_md.py`; table `debug/bench_replica_md/ref_mmff.tsv`; about 30 s for all systems. Three distorted geometries per system, one with nearly random pi vectors, with both pi-pi rules.

| Check | Worst case |
|---|---|
| Forces on atoms / pi vectors against finite differences | 7e-9 / 2e-9 eV/Å, eV |
| Total force / torque, pi vectors included | 2e-14 / 9e-14 |
| Forces on atoms / pi vectors against FireCore `getMMFFf4` (f32, same input) | 7e-6 / 2e-6 |
| Total energy against FireCore | 2e-4 eV |

The energy difference is much larger than that of the forces; FireCore adds 1e-7 to `sin²` in the angle term, which is a likely cause (not checked).

### 6.3 Results of steps 3, 4 and 5a

Numbers and interpretation: paper notes, sections 4.1–4.3. How to use:

- Kernel options `BOND` = 0 ports, 1 MMFFsp3, 2 ports with pi-pi; `PI` = 0 quasi-static, 1 inertial pi vectors.
- Systems take a model suffix, e.g. `xylitol:mmff`; models `ports portsM portsK mmff mmffA`. All existing modes accept it. `layerA`, `layerB` compare the models directly.
- Parity of all new models on all six systems: ≤ 1.3e-5 eV/Å, no register spill. MMFFsp3 had to be unrolled by macros; with loops its arrays went to the stack.
- Pi-pi on ports (step 7, first part): the formula of section 5 holds, forces against finite differences 4e-10 with converged axes. G–C needs 5 sweeps to 1e-3 and 20 to 1e-12.

Fairness rules for steps 4–6:

- Run ports in two settings: **as now** (30 eV/Å² for all) and **matched** (each port has the MMFFsp3 bond `k` and `l0`, angles from the type). Report both.
- Tune both models with the same effort, and publish the scans.
- Compare structures too: bond lengths and angles after relaxation. A faster solution of a different problem is not a win.
- Do not weaken one kernel. If one variant gets an optimization that applies to the other, give it to both.

## 7. After E1: reactive version

Not part of E1, but the kernel should not block it:

- Replace the spring of a port by a dissociative term. As in the contact potential, use a precomputed piecewise polynomial, not run-time linearization.
- Take candidate partners from a neighbor search once per outer step, and fix the weight of each port during the inner iterations. The rotation solve is then the same weighted fit.
- Existing starting points: `crates/libs/molff/src/raff_reactive.rs` (Morse term with an angular gate) and FireCore `RARFF_SR.h`.
- Open problems: valence saturation (one partner per port), energy conservation when partners change, and the PD matrix, which is no longer constant.

So keep the bonded partner list as an input buffer that can be rewritten, not as compile-time constants.

## 8. What the result decides

| Result | Consequence |
|---|---|
| Ports clearly cheaper per step (≥ 1.5× on the whole step) | raw speed is a claim of the paper |
| Similar per step, ports faster to relax | the claim is the linear structure and PD, not cheaper terms. The fused kernel is a separate result and should go into FireCore too |
| Similar in both | speed is not the argument; the paper rests on simplicity and the reactive route |
| Matched ports lose because of stiff bends | anisotropic ports come first |

## 9. State of files

Not committed: `opencl/raff_replica.cl`, `opencl/rot_solvers.cl`, `scripts/{bench_replica_md,bench_raff_gpu,study_pd_inertia,study_contact_split}.py`, `doc/topical_audit/rigid_atom_gpu.md`, the design and the two reports of 2026-12-22, this plan, `debug/bench_replica_md/`, and small edits in `CODEMAP.md`, `opencl/README.md`, `doc/topical_audit/{README,raff}.md`. The change in `crates/libs/molff/src/uff.rs` is the user's own.

FireCore for reference runs: use a separate build of the committed code. The library inside the user's FireCore tree is older than the kernels and must not be used. The scratch build is `/tmp/fc_e42e8b33_NaC4` and may vanish at reboot. To rebuild:

```
mkdir -p DIR; cd /home/prokophapala/git/FireCore
git archive e42e8b33 cpp pyBall tests/tMMFF/epair/bench_md_e2e.py tests/tMMFF/epair/Paolos_Data | tar -x -C DIR
mkdir DIR/cpp/Build; cd DIR/cpp/Build
cmake .. -DCMAKE_BUILD_TYPE=Release -DWITH_OPENCL=ON -DWITH_OMP=ON -DWITH_FFTW=ON -DWITH_SDL=OFF -DWITH_LUA=OFF -DWITH_AVX=OFF
make -j10 MMFFmulti_lib
ln -s DIR/cpp/common_resources DIR/tests/tMMFF/epair/common_resources
cd DIR/tests/tMMFF/epair; python3 -u bench_md_e2e.py xylitol off 4096 1000 20 mmff
```

`scripts/dump_firecore_params.py` takes this folder as its first argument.

Open question to the user: where was the 60 M replica-steps/s run for xylitol on the RTX 3090? The highest value recorded on this machine is 29.3 M.

## 10. E1b: UFF in the same kernel (measured 2026-12-23, waiting for user review)

Results: paper notes, section 4.5. Two bugs found on the way, both in the new `BOND=3` code: energy of lanes without an atom was not summed in `diag`; a missing barrier let `rigid_part` overwrite force pieces, so UFF with PD stalled at 23 eV/Å on C16H34. The parity test cannot see the second one, because it checks a single force evaluation. Always check convergence as well.

**User decision 2026-12-22:** UFF in its production form only, no special reformulations (variants (b), (c) and step 6 below are dropped). Missing torsions are not an argument: they are weak and can go to the soft forces outside the stiff PD loop. The point to show is that RAFF is simpler, easy to reason about and to optimize.

**Status:** steps 1–3 pass on six systems (`parity <system>:uff`, `:uffG`): forces ≤ 1.0e-5 eV/Å, energy ≤ 3.1e-5 eV against `uff_eval`, finite differences ≤ 4e-9. Parameters come from the Rust code through `crates/libs/molff/src/bin/dump_uff.rs`. Timing modes: `layerE` (cost), `layerD` (relaxation). `uff` keeps force pieces in local memory, `uffG` in global memory as production does. This choice matters: a large local array lets fewer workgroups run at once and slows the *non-covalent* part too.

**Timing on this machine:** another agent uses the same GPU at times. `clean_repeats` accepts only repeats without another compute process. Timings before 2026-12-23 had no such check.

Question: how much faster is RAFF than UFF because of the forcefield alone, and is it due to torsions and recoil assembly? Background: paper notes, section 1.1.

| Step | Work | Check |
|---|---|---|
| 1. Parameters and f64 reference | UFF bonds, angles, dihedrals, inversions for the six systems from `crates/libs/molff/src/uff.rs`. The file has uncommitted changes of the user: read only | equal to the Rust code; finite differences; zero net force and torque |
| 2. Kernel `BOND=3` | (a) one force piece per atom of each term + index lists, as in `opencl/UFF.cl`; (b) dihedrals summed per central bond; (c) no third law, each atom evaluates all its terms. Keep the fastest | parity ≤ 2e-5 eV/Å, no spill, local memory reported |
| 3. Non-covalent levels, for all models | full; short-range collisions only, no Coulomb; none (bonded only) | same source for all models |
| 4. Cost | `layerA` with time split into bonds, angles, dihedrals, inversions, assembly | shows directly whether torsions and recoil dominate |
| 5. Relaxation | `layerC` with UFF, MD and PD, bonds only in the matrix, as for MMFFsp3 | own forces of each model |
| 6. Fair physics | UFF without sp3 torsions; RAFF with one frame–frame term per central bond | same physics on both sides |

Expected [H]: with full non-covalent forces the gain is small, because these take 74% of a xylitol step and over 85% in the larger systems. With collisions only, or none, the gain should approach the ratio of the bonded costs.
