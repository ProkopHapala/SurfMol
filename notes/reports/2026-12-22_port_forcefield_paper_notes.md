---
type: paper-notes
title: "Port-based (rigid-atom) forcefield: material for a paper"
description: Claims, evidence, all benchmarks with commands and data files, negative results, and the experiments still missing before the port-based forcefield can be published as an alternative to UFF, MMFF, AMBER or CHARMM type forcefields on GPU.
tags: [paper, raff, ports, rigid-atom, gpu, benchmark, uff, mmff, shake, rattle, projective-dynamics]
timestamp: 2026-12-22
---

# Port-based (rigid-atom) forcefield: material for a paper

Labels: **[M]** measured, **[D]** derived from equations or code, **[H]** hypothesis, **[X]** extrapolated. Only [M] and [D] can go into a paper as claims.

## 1. The idea in three sentences

Each atom with two or more bonds is a rigid body with ports, i.e. preferred bond vectors in its own frame. Bond length **and** bond angles follow from one quadratic energy, `E = min_R ½ Σ k |x_j − x_i − R r_k|²`, where the best rotation `R` is found for each atom independently. The stiff part of the forcefield becomes one small independent task per atom with a fixed number of neighbors, which suits a GPU.

### 1.1 Motivation: UFF against RAFF, with MMFFsp3 in between [user's formulation]

The comparison that motivates RAFF is with **UFF**, not with MMFFsp3. UFF atoms have only positions, so all directional physics needs explicit 3- and 4-body terms:

- **Recoil assembly.** With Newton's third law every angle writes forces on 3 atoms and every dihedral or inversion on 4. Each atom must then collect a list of pieces of variable length. On a GPU this costs memory, irregular reads and an extra pass (`opencl/UFF.cl`: buffer `fint`, index lists `a2f_*`, kernel `assembleForces_UFF`). The alternative, without the third law, evaluates every dihedral up to four times.
- **Torsions dominate the bonded part**, by number of terms and of force pieces. If non-covalent forces are neglected, or reduced to short-range collisions, the bonded part should become the limiting step.
- **RAFF** gives each atom its own rotational frame. Everything directional happens between an atom and its frame. Each port writes one piece, and only to a direct neighbor.
- **MMFFsp3** is in between: one axis per atom replaces dihedrals and inversions by pi-pi and pi-sigma, angles remain. All its terms already live on one atom and its neighbors, so it needs no long recoil lists either.

Force pieces per evaluation [D], from the molecular graphs; UFF = 3 per angle + 4 per dihedral + 4 per inversion (only G–C has inversions, 42):

| System | Angles / dihedrals | UFF pieces | from dihedrals | per atom | RAFF or MMFFsp3 pieces | Ratio |
|---|---|---|---|---|---|---|
| xylitol | 35 / 51 | 309 | 66% | 14 | 30 | 10 |
| G–C | 45 / 60 | 543 | 44% | 19 | 48 | 11 |
| C16H34 | 96 / 135 | 828 | 65% | 17 | 64 | 13 |
| 2 nonanes | 108 / 144 | 900 | 64% | 16 | 72 | 13 |
| 4 xylitols | 140 / 204 | 1236 | 66% | 14 | 120 | 10 |
| 2 hydropentacenes | 264 / 468 | 2664 | 70% | 23 | 176 | 15 |

The whole kernel for the hydropentacenes needs 42.5 of 48 kB local memory with UFF, 6.8 kB with RAFF.

**Measured in E1b (§4.5):** in the same kernel a UFF bonded sweep costs 4–13× more than a RAFF sweep. The whole MD step costs 1.7–3.1× more with full non-covalent forces, 2.3–4.1× more with collisions only.

**Main message [user]:** RAFF is conceptually simpler, easy to reason about and easy to optimize. UFF is compared in its production form; no special reformulation of it is made for the test.

**Torsions [user]:** they are weak, so they belong to the soft forces, evaluated with the non-covalent ones outside the stiff linearized PD loop. The stiff loop contains only ports. *Not implemented or tested yet.*

**The explicit frame also serves hydrogen bonds [user].** Hydrogen-bond corrections need angular parts, i.e. the direction of a lone pair or of an X–H bond.

- In UFF the frame has to be formed on the fly from neighbor positions. The force then contains derivatives with respect to those neighbors: more algebra, and recoil written to third atoms (atomic writes or another assembly pass).
- In RAFF the frame `R_i` already exists. A lone pair is a fixed vector `r_ep` in it, with its tip at `x_i + R_i r_ep`. A force `f` on the tip acts on atom `i` directly and enters the rotation fit as `H_i += f r_epᵀ`. The ports then pass the torque to the neighbors, without any derivative with respect to them [D for a force held fixed during the fit; not implemented].

## 2. Proposed message

*Outdated since the control experiment, see §4.4:*

> Replacing angle terms by per-atom optimal rotations makes the stiff part of a molecular forcefield cheap and local. Non-covalent forces then dominate, and a hard/soft split reduces how often they must be evaluated. On a GPU this gives several times faster relaxation of thousands of molecular replicas.

## 3. Evidence

### 3.1 Same GPU, same molecules, against our production code [M]

GTX 1650, wall-clock, million replica·steps/s at saturation, plain damped MD, no surface, no H-bond correction:

| Code | xylitol (22 atoms) | G–C pair (29) |
|---|---|---|
| FireCore UFF (`e42e8b33`) | 3.65 | 2.08 |
| FireCore MMFFsp3 (`e42e8b33`) | 5.60 | 4.27 |
| **Ports, `raff_replica.cl`, plain MD** | **24.4** | **18.0** |
| Ports, PD with 4 iterations, outer steps | 12.3 | 9.3 |

Ports are 4.2–4.4× faster than MMFFsp3 and 6.7–8.7× faster than UFF, per MD step.

**This is not evidence for ports: the control experiment (§4.2) shows that the kernel makes the difference.** Two things differ at once: the forcefield, and the kernel structure (one kernel with everything in local memory, against 5–10 launches per step through global memory). FireCore's own report expects 2–4× from such a fused kernel (its item OPT-9). The control experiment in §6 is mandatory.
Other differences: FireCore kernels also carry periodic-cell data, convergence tracking and a more general setup; UFF has torsions, MMFFsp3 has π-orbitals, ports have neither; the G–C geometries come from different files.

### 3.2 RTX 3090 numbers

| Code | Xylitol, million replica·steps/s | Source |
|---|---|---|
| UFF, no H-bond correction | 20.7 | FireCore report, 2026-12-20 [M] |
| MMFFsp3, no H-bond correction | 29.3 | same [M] |
| UFF / MMFFsp3 with H-bond correction | 11.9 / 13.7 | same [M] |
| GridFF paper, with surface | 7–16 | arXiv 2508.15522, quoted in that report |
| Ports, plain MD | about 130 | [X]: 24.4 × (5.2–5.7), the 3090/1650 ratio of the two codes above |

**Open point: 60 million/s.** The project owner remembers about 60 million for xylitol. It is not in any commit, report or log on this machine; the highest recorded value is 29.3. Find the run before quoting it.

### 3.3 Why the stiff part is cheap

| System | Bonds + angles + dihedrals | Rotation solves / ports |
|---|---|---|
| xylitol | 21 + 35 + 51 = 107 | 10 / 30 |
| G–C pair | 30 + 45 + 60 = 135 | 17 / 48 |
| C16H34 | 49 + 96 + 135 = 280 | 16 / 64 |
| 2 nonanes | 56 + 108 + 144 = 308 | 18 / 72 |
| 4 xylitols | 84 + 140 + 204 = 428 | 40 / 120 |
| 2 hydropentacenes | 124 + 264 + 468 = 856 | 44 / 176 |

[D] from the molecular graphs. Dihedrals are listed because classical forcefields evaluate them; ports do **not** contain that physics (§5).

One port sweep costs 0.27–0.77 ns per atom, one non-covalent evaluation 2.2–4.7 ns [M]. In xylitol the ports take about a quarter of a plain MD step. Even a free valence forcefield would make the step at most 1.4× faster [D].

### 3.4 Relaxation [M]

From 600 K snapshots to max force 0.01 eV/Å, PD iterations are **1.9–5.0× faster than damped MD in the same kernel**; the gain grows with size. All schemes reach the same mean energy. This comparison is clean: same forcefield, same kernel, same data layout. **It is the strongest result so far.** MMFFsp3 gains equally from it (§4.3), and momentum adds another 1.2–2×. Details: [replica benchmark](2026-12-22_replica_md_benchmark.md).

### 3.5 Free dynamics [M]

Explicit substeps (r-RESPA) with 3 amu hydrogens and steps 4/2 fs: 3.3–4.1× faster than 1 fs MD, drift at most 0.01 kT per degree of freedom per ps. Implicit schemes damp too much.

### 3.6 Solver and numerics [M]

| Finding | Data |
|---|---|
| FOAM: 0.54 ns per rotation, error 4e-7 Å, no warm start | [audit](../../doc/topical_audit/rigid_atom_gpu.md) |
| Off-center port force is necessary; central projection removes bending stiffness | xylitol stalls at max force 74 |
| Momentum fix: exact P and L for truncated Jacobi, one reduction per outer step | 1e-13 (f64); COM shift ≤ 5e-3 Å (f32), 0.21 Å without |
| f32 suffices near the origin; error is lost digits in positions, Kahan does not help | force floor 1.5e-4 → 8e-2 at 1000 Å |
| Contact potential with fixed coefficients: spring, quartic tail, core | [design §4.3.1](../designs/2026-12-22_rigid_atom_gpu_gaps_and_proposals.md) |

## 4. Advantages over UFF, MMFF, AMBER, CHARMM type forcefields

| Advantage | Status |
|---|---|
| Fewer and more uniform terms, one kernel for all hybridizations | [D] |
| No angle singularities (`acos`, linear angles, `1/sin θ`) | [D]; linear atoms still need care in the rotation solver |
| Fixed connectivity per atom, all memory access local | [D] |
| Quadratic in positions at fixed `R`, so implicit solvers have a constant matrix | [D], used in §3.4 |
| Momentum and angular momentum exact at converged `R` | [D], [M] |
| Few parameters: port vectors from any reference geometry | [D]; also a weakness, see §5 |
| Breaking and forming bonds with saturable ports | exists in the repo (`raff_reactive`); not evaluated here |
| Faster than classical forcefields at equal engineering | **not shown** |
| Comparable accuracy | **not shown** |

**Position among existing forcefields (user's argument, [D] for the form of the terms, [H] for the gain).** The main point of ports is that the stiff part becomes linear once orientations are frozen, so it suits projective dynamics and similar splittings with a fast linear solver. UFF atoms carry no orientation, and its angles and torsions are nonlinear. MMFFsp3 is halfway: its pi vector is an orientation axis and makes planarity and conjugation quadratic, but the angles stay nonlinear. RAFF gives each atom a full frame, and the angles disappear. **Tested the same day (step 5a, [M]): the strong form of the argument does not hold.** See §4.1.

### 4.1 Linear splitting, ports against MMFFsp3: what was measured [M]

`scripts/study_linear_split.py`, numpy f64, six systems, one implicit step from free flight at 600 K, orientations always at their optimum. Projective dynamics is the update `x -= A⁻¹ grad` with a constant matrix `A`. Written this way, MMFFsp3 can use the same solver **with its true energy**. Median iterations to 1e-3 eV/Å at H = 4 / 12 fs (tables `debug/study_linear_split/`):

| System | Ports, 30 eV/Å² | Ports, matched | MMFFsp3 |
|---|---|---|---|
| *exact global solve* | | | |
| xylitol | 16 / 105 | 12 / 81 | 20 / 125 |
| G–C | 16 / 91 | 12 / 56 | 21 / 82 |
| C16H34 | 16 / 90 | 12 / 53 | 12 / 57 |
| 2 nonanes | 18 / 110 | 12 / 64 | 12 / 76 |
| 4 xylitols | 20 / 184 | 14 / 148 | 21 / 214 |
| 2 hydropentacenes | 18 / 73 | 13 / 50 | 13 / 52 |
| *Jacobi, as on the GPU* | | | |
| xylitol | 22 / 134 | 13 / 74 | 19 / 76 |
| G–C | 20 / 123 | 14 / 80 | 22 / 94 |
| C16H34 | 23 / 158 | 14 / 80 | 14 / 76 |
| 2 nonanes | 24 / 170 | 14 / 84 | 14 / 86 |
| 4 xylitols | 22 / 164 | 14 / 108 | 21 / 123 |
| 2 hydropentacenes | 23 / 142 | 14 / 74 | 14 / 76 |

1. **Without pi vectors (alkanes) there is no difference.** Ports with matched stiffness and MMFFsp3 need the same number of iterations.
2. **Reason [D]:** freezing the bond direction puts the bond stiffness `k` (10–24 eV/Å²) into the matrix in all directions. The angle stiffness `Kss/l²` is only 3–6 eV/Å², so the bond entry already covers it. Angles need no entry of their own; adding one makes convergence slower. "Angles are hard to linearize" is true for the formula, not for the solver.
3. **With pi-sigma terms ports need fewer iterations**, 1.4–1.8× with an exact solve and 1.0–1.6× with Jacobi, although MMFFsp3 got fully converged pi vectors for free in this test.
4. **Stiffness matters more than the form of the forcefield.** Matched ports need 1.2–2× fewer iterations than ports with 30 eV/Å².
5. **No difference in robustness.** From starts distorted by 0.2 and 0.4 Å nothing diverged. The objective decreased in every iteration for ports, and in all but 0.3% of iterations of MMFFsp3 on the hydropentacenes.

**What the paper may still claim [D]:** all stiff terms of an atom are handled by one closed-form step (the rotation) with a constant matrix and a guaranteed decrease of the energy; no choice of matrix entries for angles is needed; no separate treatment of pi vectors, linear angles or inversions. **What it may not claim:** that MMFF-type forcefields cannot use projective dynamics, or that they converge much slower because of angles.

### 4.2 The controlled kernel comparison (E1, layer A) [M]

GTX 1650, all variants in the same kernel, median of 5 interleaved repeats, `debug/bench_replica_md/layerA.tsv`; million replica·steps/s, plain MD:

| System | Ports | Ports, matched | Matched + pi-pi | MMFFsp3 | MMFFsp3, H as nodes |
|---|---|---|---|---|---|
| xylitol | 25.7 | 25.1 | 24.6 | 24.8 | 24.5 |
| G–C | 19.9 | 19.1 | 18.5 | 19.0 | 18.7 |
| C16H34 | 8.2 | 7.9 | 7.0 | 7.0 | 6.7 |
| 2 nonanes | 7.1 | 6.6 | 5.9 | 5.9 | 5.5 |
| 4 xylitols | 3.0 | 2.9 | 2.5 | 2.5 | 2.5 |
| 2 hydropentacenes | 1.8 | 1.7 | 1.6 | 1.6 | 1.4 |

1. **The factor 4.4 against FireCore comes from the kernel, not from ports.** MMFFsp3 in our kernel makes 24.8 M steps/s on xylitol, FireCore 5.6 M. FireCore also carries periodic images and other features, so this is not a pure measure of kernel quality.
2. One bonded sweep costs the same within about 30% in both models; neither is consistently cheaper.
3. The 8–19% advantage of ports in larger systems is outside the bonded sweep. The non-covalent loop is the same source code; probably the compiler treats it differently [H].
4. Treating hydrogens as nodes costs little in plain MD but 21–36% with 8 PD iterations.

### 4.3 Relaxation, ports against MMFFsp3 (E1, layer B) [M]

Full tables: [E1 report](2026-12-22_ports_vs_mmffsp3.md).

- With equal stiffness both models relax equally fast in the alkanes. PD with momentum is 2.2–8× faster than plain damped MD **for both**.
- On G–C ports need the pi-pi term: 8.0 µs without, 1.3 µs with it, MMFFsp3 1.6 µs.
- On xylitol ports are 1.5× faster, because MMFFsp3 carries a pi vector on OH oxygens that does little physics. Without it MMFFsp3 is equally fast.

### 4.4 Consequence for the message

Much effort already went into optimizing our MMFF and UFF kernels, so beating them is a strong statement and must be attributed correctly. The fair statement is about the **kernel design** (one replica per workgroup, everything in local memory, many steps per launch, few non-covalent evaluations per bonded sweep), which speeds up MMFFsp3 as much as ports. 

**The line of argument (2026-12-22):** UFF → MMFFsp3 → RAFF is a series in which orientation carried by the atoms replaces many-body terms (§1.1). Speed can be claimed against UFF (E1b, §4.5); against MMFFsp3 the claim is simplicity at equal speed.

Proposed new message:

> A fused local-memory kernel with projective dynamics and momentum relaxes thousands of molecular replicas several times faster than damped MD. The port forcefield reproduces MMFFsp3 structures at the same speed with a single kind of bonded term, and it extends naturally to reactive systems.

Arguments left for ports: one closed-form step per atom instead of bonds, angles and pi-sigma; constant matrix and guaranteed decrease without tuning; pi-pi fits in as one more port; reactive route (not yet tested). **Speed over MMFFsp3 is not one of them.**

### 4.5 UFF in the same kernel (E1b, cost) [M]

GTX 1650, 2026-12-23. Production UFF (same terms, force pieces, index lists; parameters from the Rust code) in `raff_replica.cl`, `BOND=3`. Forces equal the Rust code to 1.0e-5 eV/Å on six systems. Command `bench_replica_md.py layerE`, tables `debug/bench_replica_md/layerE*.tsv`. Fastest of 12 interleaved repeats, only while no other compute process was on the GPU. Two independent runs agree within about 5%; the table gives the first.

**Cost of UFF / cost of RAFF** (`ports`; for G–C with pi-pi, `portsK`):

| System | MD step, full non-covalent | collisions only | bonded only | bonded sweep, ns: UFF / RAFF / MMFFsp3 |
|---|---|---|---|---|
| xylitol | 1.7 | 2.3 | 4.2 | 47 / 10.9 / 10.8 |
| G–C | 3.0 | 3.2 | 4.4 | 71 / 17.0 / 17.0 |
| C16H34 | 2.2 | 2.6 | 6.4 | 98 / 14.9 / 16.6 |
| 2 nonanes | 2.0 | 3.4 | 6.6 | 108 / 16.6 / 18.4 |
| 4 xylitols | 1.7 | 2.6 | 5.2 | 167 / 31.8 / 38.1 |
| 2 hydropentacenes | 1.9 | 4.1 | 12.6 | 480 / 38.0 / 47.5 |

**Where the UFF bonded time goes:**

| System | bonds | angles + inversions | dihedrals | recoil assembly (overlaps with the terms) |
|---|---|---|---|---|
| xylitol | 9% | 34% | 57% | 59% |
| G–C | 8% | 54% | 38% | 51% |
| C16H34 | 8% | 26% | 66% | 50% |
| 2 nonanes | 9% | 27% | 64% | 44% |
| 4 xylitols | 8% | 28% | 64% | 46% |
| 2 hydropentacenes | 4% | 15% | 81% | 47% |

1. **The motivation behind RAFF is confirmed.** Dihedrals are the largest part except in G–C, where inversions matter. Collecting recoil through index lists is about half of the bonded time.
2. **With collisions only, bonded terms are the limiting part of UFF in small systems:** 85% of the step in xylitol, 69% in G–C, 53% in C16H34, but only 32–41% in the larger ones. For RAFF it is 44–49% in the two smallest systems and 14–21% in the others.
3. **Force pieces also slow the non-covalent part.** Kept in local memory they let fewer workgroups run at once: the same bonds-only kernel for the hydropentacenes takes 2080 ns with the large array and 622 ns with a small one (this test was made before the check for other GPU processes). Kept in global memory, as in production, they make the bonded sweep 2.5–3.6× slower. The table always takes the faster of the two for UFF.
4. **UFF without any dihedrals is still slower than RAFF:** 1.1–1.9× for the full step, 1.7–2.8× bonded only. The gain does not come from omitted torsions alone.
5. Against MMFFsp3 RAFF is equal within 25% per sweep, as in §4.2.

**Relaxation** (`layerD`, tables `layerD_<system>.tsv`): from the same 600 K snapshots to max force 0.01 eV/Å of the own potential for 90% of replicas. µs per replica, mean of two snapshot sets, best step and damping of a scan. Ports here have the UFF bond `k` and `l0`, angles of the types, and pi-pi (`portsU`). UFF with the faster storage.

| System | RAFF, PD | MMFFsp3, PD | UFF, PD | UFF, damped MD | UFF PD / RAFF PD | outer steps, PD: RAFF / UFF |
|---|---|---|---|---|---|---|
| xylitol | 13.6 | 13.8 | 22.8 | 24.9 | 1.7 | 100 / 59 |
| G–C | 1.8 | 1.4 | 19.2 | 48.7 | 10.7 | 9 / 30 |
| C16H34 | 24.8 | 14.4 | 71 | 163 | 2.9 | 82 / 77 |
| 2 nonanes | 35 | 25 | 95 | 207 | 2.7 | 105 / 74 |
| 4 xylitols | 309 | 252 | 758 | 1854 | 2.5 | 417 / 360 |
| 2 hydropentacenes | 61 | 49 | 347 | 616 | 5.7 | 60 / 60 |

- With the same solver RAFF relaxes 1.7–5.7× faster than UFF, on G–C 11×. Outside G–C this comes only from cheaper steps: **UFF needs the same number of steps or fewer.**
- PD also works for UFF with its true energy and bonds only in the matrix. The claim cannot be that UFF does not allow PD.
- MMFFsp3 is equal or faster than these ports, up to 1.7×. UFF bonds are stiffer than those of MMFFsp3; with equal stiffness the two were equal (§4.3).
- Limits: each model relaxes to its own minimum, structures were not compared. Several best settings lie at the edge of the scan (2.5 fs for MD, 60 fs / 800 fs for PD). UFF with dihedrals in the soft outer part was not tested.

The factor 6.7–8.7 against FireCore UFF (§3.1) is therefore the product of forcefield (1.7–3.0 for the same two systems) and kernel.

### 4.6 Where substantial speed is still to be gained

- **Production kernels: move them to the one-replica-per-workgroup design [H for the final gain].** In the fused kernel the same forcefields run faster than in FireCore, plain MD, M replica·steps/s: UFF 14 against 3.65 on xylitol and 6.5 against 2.08 on G–C; MMFFsp3 25 against 5.6 on xylitol [M]. FireCore also carries periodic images and other features, so the gain in production will be smaller. PD with momentum comes on top for relaxation (§4.3, §4.5).
- **RAFF kernel: no single change can give a large factor [D].** In a PD step with 8 iterations on xylitol the ports take about 60% and the non-covalent part about 25%; on the hydropentacenes about 30% and 47%. Making either part free would give at most about 2.5× and 1.9×.

## 5. What the model lacks, and what a reviewer will ask

1. **No torsion [D].** Rotating one side about a bond costs no port energy. Barriers come only from non-covalent 1-4 forces. Ethane, butane, conjugated bonds, amides and biphenyl will be wrong without an extra term. *Option:* couple a second direction (π-vector) of bonded atoms, as in MMFFsp3.
2. **Stretching and bending have the same stiffness [D].** Real bending is several times softer. *Option:* separate stiffness along and across the port. It keeps a per-atom solution only approximately, so the solver must be re-tested.
3. **No fitted parameters, no accuracy data.** AMBER and CHARMM are fitted and validated on experiments and ab initio data. Until §6 is done, compare with UFF and MMFFsp3 only, on speed and robustness.
4. **Charges in the benchmark are rough guesses**, the repulsive core is generic.
5. **Novelty is not verified.** Two web searches found no forcefield of this kind and no use of projective dynamics for molecular forcefields. That is not a literature review. Related areas to check: patchy particles, shape matching (Müller), rigid-fragment dynamics, reduced-coordinate MD, directional bond-order potentials.

## 6. Experiments needed before writing

| # | Experiment | Decides |
|---|---|---|
| **E1** | **UFF or MMFFsp3 valence terms in the same local-memory kernel**, same non-covalent code. *MMFFsp3 §4.1–4.3, UFF §4.5* | how much of 4–9× is due to ports: against MMFFsp3 practically nothing, see the [E1 report](2026-12-22_ports_vs_mmffsp3.md) |
| **E1b** | **UFF bonded terms in the same kernel**, with full non-covalent forces, with short-range collisions only, and bonded only. *Measured on GTX 1650, §4.5* | whether RAFF beats the forcefield that motivated it, and how much is due to torsions and recoil |
| **E2** | SHAKE/RATTLE for X–H bonds in the same kernel (§7) | comparison with standard MD practice |
| **E3** | Geometries, vibrations, torsion profiles against DFT or MMFFsp3 on 20–50 molecules | accuracy; torsion term needed or not |
| **E4** | RTX 3090 run of all tables | headline numbers; replaces [X] |
| **E5** | Surface (GridFF) included | the real application; `n*` with surface |
| **E6** | Larger molecules, cases 2 and 3 | generality |
| E7 | Same with an established code, e.g. OpenMM or GROMACS, many replicas | external reference |

E1 and E3 can invalidate the main message, so they come first. Plan for E1, including a π-π alignment term for ports: `notes/tasks/2026-12-22_ports_vs_mmffsp3_plan.md`. One fact found while preparing it: in the FireCore xylitol benchmark all 22 atoms, hydrogens included, are treated as nodes with π vectors, although 10 are needed. Part of the measured factor may come from this.

## 7. SHAKE and RATTLE: what is needed

**No matrix solver is required.** SHAKE handles one constraint at a time and repeats:

```
s = x_i - x_j ;  g = (s² - d²) / (2 (1/m_i + 1/m_j) s·s_old)
x_i -= g s_old / m_i ;  x_j += g s_old / m_j        repeat until |s² - d²| is small
```

RATTLE adds the same loop for velocities, removing the relative velocity along each bond. Matrix methods (LINCS, M-SHAKE, CCMA) only accelerate this.

| Variant | Difficulty on GPU | Use |
|---|---|---|
| **Only X–H bonds** | easy: every heavy atom with its 1–3 H is an independent cluster, one work-item each, no graph coloring, few iterations | the usual choice in biomolecular MD; do this first |
| All bonds, Jacobi | easy, but needs damping and more iterations | |
| All bonds, colored Gauss–Seidel | medium: 4–5 colors, a barrier per color | |
| LINCS / CCMA | sparse matrix, more setup | only if coupled constraints converge too slowly |

**Expected obstacle [D]:** fixing X–H lengths removes the fastest vibration only if bending is softer. In the present model both have the same stiffness, so SHAKE alone would not allow longer steps. Item 2 of §5 has to be solved first for a fair test.

## 8. All benchmarks

| Script | Parts | Data | Described in |
|---|---|---|---|
| `scripts/bench_raff_gpu.py` | `kernels solvers broad precision` | `debug/bench_raff_gpu/` | [audit](../../doc/topical_audit/rigid_atom_gpu.md) |
| `scripts/study_contact_split.py` | `q20 q41 cexp tail` | `debug/study_contact_split/` | design §4 |
| `scripts/study_pd_inertia.py` | `relax fire dyn` | `debug/study_pd_inertia/` | design §2.1; bonds 200 eV/Å², too stiff |
| `scripts/bench_replica_md.py` | `parity sat cost relax hot dyn check fire wall` | `debug/bench_replica_md/` | [replica benchmark](2026-12-22_replica_md_benchmark.md) |
| FireCore `tests/tMMFF/epair/bench_md_e2e.py` | `xylitol off N 1000 20 mmff` or `uff`, also `CG` | `debug/bench_replica_md/firecore_e42e8b33_gtx1650.csv` | §3.1 |

FireCore was built from a clean export of `e42e8b33` (Release, OpenMP, no AVX), because the library in the working tree predates the kernel changes of 18–20 December. `debug/` is not under version control: copy the tables before cleaning it.

**FireCore scaling on GTX 1650 [M]** (xylitol, best of 2, million replica·steps/s): 1024 / 4096 / 8192 replicas: MMFFsp3 5.10 / 5.60 / 5.57, UFF 3.35 / 3.58 / 3.65. Ports: 23.5 / 24.4 / 24.6.

## 9. Negative results worth reporting

- Ports are **not** faster than MMFFsp3 in the same kernel, neither per step nor in relaxation at equal stiffness (§4.1–4.3).
- Giving angles their own entries in the PD matrix makes MMFFsp3 converge slower.
- Small Steps (many substeps, one iteration) is **not** better than iterations for relaxation: 1.1–2.3× slower.
- Projective dynamics and XPBD are unsuitable for free dynamics at 300 K without a thermostat: most kinetic energy is lost in 4 ps.
- Holding the soft force constant over substeps heats the molecule until it explodes; it must be an impulse.
- Plain FIRE is 2–10× slower than damped MD when stiff bonds and soft torsions coexist.
- A well with a harmonic wall lets opposite charges collapse; a separate core is needed.
- One-sided contact splits and a C2 junction of spring and tail are worse than the simple two-sided C1 form.
- Kahan summation does not address the actual precision problem.
- Earlier Shapematch and Eigen kernels rotated in the wrong direction; the water test could not see it.

## 10. Candidate figures

1. Port model: atom frames, ports, residual vectors.
2. Throughput against replicas: ports, MMFFsp3, UFF (plus E1 control), GTX 1650 and RTX 3090.
3. Cost split, ports against non-covalent, over system size.
4. Relaxation time to tolerance against outer step and iterations.
5. Energy drift against outer step, with the resonance limit.
6. Accuracy: torsion profiles and vibrations against reference (E3).
