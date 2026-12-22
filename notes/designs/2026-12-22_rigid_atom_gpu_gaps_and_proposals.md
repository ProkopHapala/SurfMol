---
type: work-notes
title: "Rigid atoms on GPU — gaps, options considered, proposed solutions"
description: Decision document before repairing RRsp3. Lists every gap with evidence, all options considered (including the ones we do not recommend and why), the hard/soft contact split, GPU hardware constraints, and a step-by-step plan with acceptance tests.
tags: [design, raff, rrsp3, gpu, opencl, projective-dynamics, contact-split, rotation-solver, precision, work-in-progress]
timestamp: 2026-12-22
---

# Rigid atoms on GPU: gaps and proposed solutions

**Status: proposal for discussion. No existing kernel or Rust code has been changed.**
Measurements: [`rigid_atom_gpu.md`](../../doc/topical_audit/rigid_atom_gpu.md) (kernels), `scripts/study_contact_split.py` (contact split, §4), `scripts/study_pd_inertia.py` (momentum, §2.1). Theory: [`raff_theory_equations.md`](raff_theory_equations.md).

Labels: **[M]** measured, **[D]** derived from equations or read from code, **[H]** hypothesis, must be tested.

## 0. Summary

| Topic | Proposal | Main alternative kept for comparison |
|---|---|---|
| Port force | off-center force with exact rotation, projective (PD) Jacobi step | `Current` (rotation with inertia) |
| Rotation solver | FOAM; SO(3) Newton when warm-started | repaired Shapematch |
| Contact | **fixed piecewise polynomial**: spring below `R1` in the solver, dissociative tail to `E=0` at `R_cut` explicit; all parameters from mixing rules | `getSR_x2_smooth`, a special case of it |
| Outer loop | **inertial**: damped MD or FIRE around the PD solver, P and L restored exactly | explicit MDdamp / FIRE |
| GPU structure | one kernel source, three size cases (§5.1): system, molecule, or only a patch fits in a workgroup | present three separate launches |
| Neighbor search | tight ghost radius, rebuild on demand, later a cell grid | rebuild every step |
| Precision | group-relative f32 positions | hi+lo f32 pairs |

**Decided with the user (2026-12-22):** fixed precomputed pair potential, no re-linearization at run time; dissociative, need not be Morse; both small replicas and large assemblies; relaxation first, dynamics also wanted; inertial optimizers (MDdamp, FIRE) preferred.

The force, solver, contact and structure choices fit together. The split needs an inner loop, and the inner loop is where local memory pays off.

## 0.1 Context: what this solver should replace

**Goal:** a constraint/stiff-bond solver for molecular dynamics and relaxation that fits the GPU better than SHAKE and RATTLE, using ideas from GPU physics in computer graphics.

The problem is common to both fields: bonds vibrate with a period near 10 fs, while the expensive non-covalent forces change slowly. The options:

| Approach | Idea | Limits for us |
|---|---|---|
| SHAKE / RATTLE | bonds as rigid constraints, iterated one after another; RATTLE also corrects velocities | sequential by nature, slow for coupled constraints |
| SETTLE | closed solution for rigid water | water only |
| LINCS / P-LINCS | matrix expansion, parallel, used in GROMACS | bonds only, not general angle constraints [1][2] |
| GPU SHAKE by conjugate gradients | parallel solve for multipliers, 2 fs step reported [3] | partly double precision |
| r-RESPA | stiff forces in small substeps, soft forces rarely | resonance: outer step below half the fastest period [4] |
| Heavier hydrogens (HMR) | slows the fastest mode, equilibrium averages unchanged | changes kinetics |
| Projective dynamics [5] | implicit step, constant matrix, local projections | implicit damping |
| XPBD [6] | constraints with compliance, stiffness independent of iterations | implicit damping |
| **Small Steps** [7] | `n` substeps with one iteration instead of one step with `n` iterations | see below |

What ports add: one exact rotation per atom handles bond lengths **and** angles together, with finite stiffness, in parallel, and without matrix assembly.

**Small Steps (Macklin et al. 2019), what it says:** for the same work, many substeps with one XPBD iteration give much smaller constraint error (about 100× for a chain with 100 substeps) and less damping than many iterations. The reason is that the position error from external forces scales with `dt²`. Collisions are detected once per frame and reused. The authors warn that single precision can become the limit.

**How it maps to our case.** Their external force (gravity) is almost free, so they evaluate it in every substep. Ours is the bottleneck. The trade-off therefore has two separate parameters: outer step `H` (how rarely non-covalent forces are computed) and substep `h` (accuracy of the stiff part). One Jacobi iteration per substep is `x += v h + F/(m/h² + Σk)`, i.e. an explicit step with extra mass `h² Σk`: same cost, but stable [D].

**What we measured** ([report](../reports/2026-12-22_replica_md_benchmark.md), six systems, 22–116 atoms, saturated GPU, f32):

| Question | Answer [M] |
|---|---|
| Where is the crossover? | one non-covalent evaluation costs 3 (22 atoms) to 18 (116 atoms) port sweeps |
| Best for **relaxation** | PD iterations, `n` = 2–8, `H` = 12–20 fs: 1.9–5.0× faster than MDdamp. Small steps are 1.1–2.3× slower than that |
| Best for **dynamics** | explicit substeps with impulse (r-RESPA) and 3 amu hydrogens, `H/h` = 4/2 fs: 3.3–4.1× faster than 1 fs. Implicit schemes lose the kinetic energy |
| FIRE | poor alone, good around the PD solver |

**Consequence:** one kernel, two modes. Relaxation uses implicit iterations, dynamics uses explicit substeps. Both use the same port and non-covalent code.
**Paper material** (claims, evidence, missing controls, SHAKE recipe): [paper notes](../reports/2026-12-22_port_forcefield_paper_notes.md).
**Not shown yet:** that we beat SHAKE or LINCS. This needs a direct comparison. A port version with rigid constraints and RATTLE-like velocity correction, or a non-dissipative implicit step, is the candidate for `H` above the resonance limit [H].

Sources: [1] [GROMACS manual](https://manual.gromacs.org/2023/reference-manual/algorithms/constraint-algorithms.html), [2] [ILVES, arXiv 2503.13075](https://arxiv.org/pdf/2503.13075), [3] [CG SHAKE on GPU](https://pmc.ncbi.nlm.nih.gov/articles/PMC3524996), [4] [Ma, Izaguirre, Skeel 2003](https://tcbg.illinois.edu/Research/namd/citations/abstracts/WOS:000185337800007.html), [5] [Bouaziz 2014](https://users.cs.utah.edu/~ladislav/bouaziz14projective/bouaziz14projective.pdf), [6] [Macklin 2016](https://matthias-research.github.io/pages/publications/XPBD.pdf), [7] [Macklin 2019](https://mmacklin.com/smallsteps.pdf). Only [7] was read in full; [1]–[6] from search summaries. SHAKE, RATTLE, SETTLE and HMR rows are general knowledge, not checked against the original papers.

## 1. Gaps

### 1.1 Wrong results

| # | Gap | Evidence | Fix |
|---|---|---|---|
| G1 | `Shapematch`, `Eigen` apply the inverse rotation | tip error doubles, 0.150 → 0.299 Å [M] | transpose the covariance |
| G2 | They fail for planar and 2-port atoms even with G1 fixed | rank-2 covariance [D], [M] | §3 |
| G3 | All massless kernels have no bending stiffness (recoil projected on the center–center line) | xylitol stalls at max force 74, also with exact rotation [M] | off-center force |
| G4 | `excl2` drops second neighbors beyond 4 | 9 of 70 directed exclusions lost in xylitol [M] | longer list or bit mask, §5.3 |
| G5 | Ghost overflow and missing bonded ghosts are silent | code [D] | error flag read by host, panic |
| G6 | Recoil slots are wrong when molecules have different node counts | code [D] | one node stride everywhere |
| G7 | CPU: wrong rotation axis in `PbdCompliance`, `1/I` instead of `I` in PD, inertia differs CPU/GPU, damped Coulomb force inconsistent with energy | [M] for the axis, [D] for the rest | separate small fixes, each with a test |
| G17 | CPU `step_fire` mixes velocity towards `F`, not `F/m` | drifts the centre of mass when masses differ: up to 0.045 Å and 2° [M, Python copy of the rule]; harmless while all masses are 1 (the default) | mix towards `F/m`, §2.1 |
| G8 | Parity test cannot see G1–G3 | water, almost pure bond stretch [D] | rotated and bent starts, xylitol |

### 1.2 Missing physics

| # | Gap | Fix |
|---|---|---|
| G9 | GPU contact is hard-sphere projection only; `k_coll` is ignored, no attraction | §4 |
| G10 | No soft force (Coulomb, dispersion tail, surface) enters the step | outer loop of §4.1 |

### 1.3 Speed and precision

| # | Gap | Evidence | Fix |
|---|---|---|---|
| G11 | Topology search is O(N_groups²), every step | 96% of the step at 4096 groups [M] | §5.4 |
| G12 | Ghost radius too large | 2.4–2.8× too many ghosts [M] | one line |
| G13 | Port kernel: only node lanes work | 10 of 32 lanes for xylitol [D] | §5.2 |
| G14 | Positions copied global → local again in each kernel, one iteration per launch | code [D] | §5.1 |
| G15 | `RRsp3` creates kernels and reads radii back every step | code [D] | persistent kernels, as in `RRsp3Multi` |
| G16 | Force floor grows with distance from origin | 1.5e-4 → 1e-2 at 100 Å [M] | §6 |

## 2. Port force and solver

| Option | Result | Decision |
|---|---|---|
| **P1. Exact R + off-center force, PD Jacobi** | xylitol: 4.8e-3 after 500 steps, 5e-8 after 2000 (numpy f64) [M] | **implement first** |
| P2. `Current`: rotation with inertia, XPBD-like | 0.65–1.1 after 500, 0.03–0.05 after 2000 [M], default settings, not tuned | keep as reference; needed for real dynamics |
| P3. Exact R + central recoil (now) | stalls at 74 [M] | drop as force model. It was meant to conserve angular momentum with a memoryless R, but at converged R the off-center force already does (theory §2.3) |
| P4. True XPBD with λ | not tested on GPU | later. λ gives correct stiffness with few iterations, but costs one stored value per port |
| P5. Gauss–Seidel / VBD with graph coloring | not tested | later. Fewer iterations [H], but each color needs a barrier and leaves lanes idle |
| P6. Cholesky / direct solve | not tested | interesting for long molecules: the PD matrix is constant for fixed bonds. Contacts change it, so use it at most as a preconditioner |
| P7. Momentum (heavy ball / Chebyshev) on P1 | not tested on GPU | cheap, try right after P1. Your CPU labbook: helps rough, hurts final convergence, so it needs a restart |

P1 per iteration: `x_i = (m_i/H² y_i + Σ_own k(x_j − R_i r) + Σ_in k(x_owner + R r)) / (m_i/H² + Σk)`. The denominator is constant and can be precomputed.

### 2.1 Inertia, centre of mass, angular momentum

**Note:** this test used 200 eV/Å² per port and no non-covalent forces. The stiffness is unrealistic (C–H is about 30). Conclusions about momentum hold; for speed use the replica benchmark (§0.1).

Test: xylitol, ports only, exact rotations, 6 starts, f64. A *sweep* is one evaluation of rotations and port forces. Best `H` and damping of a scan; `ωmax·H = 2` is the explicit limit.

| Method (start noise 0.3 Å) | Sweeps / outer steps to 1e-3 | COM shift [Å] | Net rotation [°] |
|---|---|---|---|
| non-inertial Jacobi, 2 / 8 inner | 339 / 170, 404 / 50 | 0.11 / 0.09 | 2.9 / 2.2 |
| inertial Jacobi, 2 / 8 inner | 116 / 58, 164 / 20 | 0.10 / 0.10 | 5.1 / 3.2 |
| **inertial Jacobi + momentum fix**, 2 / 8 inner | **116 / 58, 168 / 21** | 2e-15 / 5e-16 | 7e-14 / 2e-14 |
| **FIRE around it**, 2 / 8 inner | 139 / 70, 548 / 68 | 5e-15 / 2e-15 | 2e-13 / 4e-13 |
| explicit MDdamp (5 of 6 converged) | 115 / 115 | 2e-14 | 4e-11 |
| explicit FIRE, mixing `F` / `F/m` | 176 / 174 | **0.045** / 7e-15 | 2.0 / 3e-13 |
| Chebyshev in mass metric, 2 inner | 132 / 66 | 2e-15 | 1.6 |
| pairwise XPBD with mass splitting, 2 inner | 151 / 76 | 2e-15 | 3.2 |

1. **The objection to non-inertial relaxation is confirmed [M].** It shifts and rotates the free molecule and needs about 3× more sweeps than the inertial version. But inertia alone does not cure the drift: any truncated Jacobi divides equal and opposite forces by different diagonals.
2. **Momentum fix, exact and cheap.** After the inner loop, remove the rigid-body part of `u = p − y` (mass-weighted). The lever arms must be the *old* positions `x`, because `x'×(x'−x) = x×(x'−x)`. About `y`, P is right but 6–24% of L is lost per turn [M]. Cost: one reduction and one 3×3 solve per outer step.
3. **It also improves dynamics.** Free spinning molecule, one turn: plain Jacobi loses 5–21% of L; with the fix 1e-13, energy error 0.3–2% [M].
4. **Dynamics:** leapfrog is still far better in energy (1e-5 at `ωmax·H = 1`, against 6e-3). Use leapfrog when energy conservation matters, PD when large steps matter.
5. **PD does not save port sweeps** compared with explicit MDdamp on a single molecule (116 vs 115). It saves *outer* steps (21 vs 115). So it pays off only when the outer part (soft forces, ghosts, global memory) is the expensive one. Measured since then (§0.1): this is already so for a single 22-atom molecule.
6. **"Massless rotation" is not "no inertia".** `R_i` is an internal variable that follows the atoms; translations keep mass and velocity.

**Limits of the fix.** It applies to the *isolated* set of bodies that interact through hard forces: with hard contacts between molecules this is the whole system, not one molecule. A hard surface or pinned atom exerts a real external force, which must be excluded from the removed part. Tested since then on the GPU in f32 with 2 and 4 molecules: centre-of-mass shift at most 5e-3 Å over 24 ps, up to 0.21 Å without the fix.

## 3. Rotation solvers: every option, and why

f32 on GTX 1650. Error = 99th percentile port-tip error, worst over sp3 / sp2 / bent. No solver spills registers [M].

| Solver | ns/atom | Error, warm | Error, random start | Registers | Decision |
|---|---|---|---|---|---|
| **FOAM**, 10 it | 0.54 | 4e-7 | 4e-7 | 44 | **default** |
| **SO(3) Newton**, 2 it | 0.57 | 5e-7 | fails | 48 | **second**; better for linear atoms (6e-6 vs 2e-3) |
| Shapematch repaired, 8 it | 0.77 | 3e-7 | 3e-7 | 44 | keep as cross-check |
| Jacobi 4×4, 4 sweeps | 1.55 | 5e-7 | 5e-7 | 44 | robust reference; also for the first step |
| Substep (Gauss–Newton), 5 it | 1.86 | 1e-6 | fails | 63 | replaced by SO(3) Newton |
| Eigen repaired + shifted, 16 it | 2.22 | 1e-4 | 0.2 | — | not recommended |
| Müller 2016, 8 it | 1.69 | 1e-3 | 0.4 | 48 (4 it) | not recommended |

**Shapematch (Newton–Schulz polar)** was not a bad idea. It is only multiply-add, no branches and no warm start. The failure is rank: planar and 2-port atoms leave one singular value at 0 and the iteration multiplies, so 0 stays 0. Adding the cofactor matrix restores the missing axis and also prevents reflections. Then it is accurate and only 1.4× slower than FOAM. *Reconsider if* FOAM shows problems near degenerate geometries. Linear atoms stay weak (7e-2 Å).

**Eigen (power iteration)** has a structural weakness. For planar atoms the extreme eigenvalues of K are `+(s1+s2)` and `−(s1+s2)`, so plain iteration oscillates forever. A shift cures this but slows convergence, because the ratio of eigenvalues approaches 1. *Point in its favor:* inside an outer loop the quaternion is warm-started, so 4 shifted steps (0.58 ns, error up to 9e-3 Å) keep improving from step to step. That could be enough for rough relaxation. *Not tested:* Rayleigh-quotient or inverse iteration, which converge much faster.

**Dynamic rotation (inertia)** is not an inferior solver but a different model: the quaternion has its own moment of inertia. Dynamics is also possible with massless rotation (§2.1); keep both, because the rotational inertia adds artificial fast modes.

**Solver cost is only about 15% of the port kernel.** Correctness and robustness should decide here, not the last 0.1 ns.

## 4. Hard/soft splitting of contacts (your linearized potential)

### 4.1 The idea

From `DESIGN_GOALS.md` and FireCore `ToDo_FastCollision_2/3.md`:

- **Hard:** near the minimum the contact is a spring `½k(r−R0)²` for `r < R1` (called `R_cut` in the FireCore notes and in §4.2), solved implicitly together with bonds.
- **Soft:** the dissociative tail `R_cut < r < R_cut2` is an explicit force, evaluated once per outer step.
- The outer step is then limited by the soft part only.

```
outer:   F_soft(x)  once                                      O(pairs), expensive
         y = x + v H + H² F_soft / m
inner:   n times:  rotations → ports + hard contacts → x      only local memory
         v = (x_new − x_old)/H
```

This is the same structure for bonds, contacts, Coulomb and surface. Hard DOFs: bond length, angle (through ports), contact well. Soft DOFs: torsion, Coulomb, dispersion tail, GridFF/FAF surface.

### 4.2 What I measured

Test: 6 clusters of 20 atoms, 0.25 Å noise, no bonds, CPU f64. `H` in units `1/ω0`, `ω0² = U''(R0)/m`. Entries: clusters converged (median outer steps), 8 inner iterations. All rows of a block have the same total potential.

**Quadratic well, `R_cut` at the Morse inflection point (`d1 = 0.41 Å`):**

| Split | H=0.6 | 0.8 | 1.2 | 1.8 | 2.7 |
|---|---|---|---|---|---|
| none, all explicit | 6 (125) | 2 (150) | – | – | – |
| **A. two-sided spring for r < R_cut (your original)** | 6 (33) | 6 (23) | 6 (16) | 6 (12) | **6 (11)** |
| B. one-sided, rest length at R_cut | 3 (85) | – | – | – | – |
| C. only repulsion hard | 6 (47) | 6 (38) | 5 (32) | 3 (78) | – |

**Compact-exp Morse (accurate shape):**

| Split | H=0.45 | 0.6 | 0.8 | 1.2 | 1.8 | 2.7 |
|---|---|---|---|---|---|---|
| none, all explicit | 2 (183) | – | – | – | – | – |
| fixed spring k=2K0 + Morse residual (best of 8 tried at large H; two-sided, R_cut = R0+0.41) | 5 (93) | 4 (65) | 3 (64) | 2 (131) | 1 (58) | – |
| **D. full Morse for r < R_cut, stiffness re-linearized each iteration** | 5 (76) | 5 (52) | 5 (38) | 5 (28) | 6 (27) | **6 (24)** |

### 4.3 What follows

1. **The two-sided form is right.** B looked better on paper because its hard force has no jump at `R1`. It fails because hard and soft forces are then large and opposite everywhere in the well. In A the soft force is exactly zero there.
2. **Attraction near the minimum must be hard too.** Making only the repulsion hard (C) is clearly weaker.
3. **The potential is fixed, so the split is fixed.** An earlier version of this document said the stiffness must be re-linearized in every iteration. That holds only if an *exact Morse wall* is demanded, which is not our goal. With "spring + polynomial tail" as the potential itself, every parameter follows from the mixing rules and nothing is linearized at run time. D stays in the table only as a considered and rejected alternative.
4. **Start the inner loop from `x`, not from `y`.** Otherwise a truncated inner loop shifts the equilibrium.

### 4.3.1 Dissociative potential: spring + polynomial tail

`R1 = R0 + d1`, `U1 = −E0 + ½k d1²`, `S = k d1`, `L = R_cut − R1`, `t = (r − R1)/L`.

| Tail, `R1 < r < R_cut` | Smoothness | No barrier if |
|---|---|---|
| cubic `(1−t)² [U1 + t(2U1 + L S)]` | C1 at both ends | `L ≤ 3|U1|/S` |
| **quartic `(1−t)³ [U1 + t(3U1 + L S)]`** | C1 at `R1`, C2 at `R_cut` | `L ≤ 4|U1|/S` |
| quintic, C2 at both ends | C2 | failed in 14 of 15 cases tried |

- The cubic with `L = 2|U1|/S` **is** `getSR_x2_smooth`. The new freedom is that `R_cut` can be chosen independently of `d1` [D].
- C2 at `R1` is a bad demand: curvature must swing from `+k` through negative values, which usually creates a repulsive barrier [M]. The solver switches from hard to soft at `R1` anyway.
- **No fitting at run time.** With `s = β(r−R0)` and fixed `β`, `d1`, `L`, the shape is one universal polynomial with compile-time coefficients. Only `R0 = Ri + Rj` and `E0 = ei·ej` depend on the pair [D].

**Convergence** (all entries out of 6 clusters, 8 inner iterations, median outer steps in brackets) [M]:

| Potential | `R_cut−R0` | rms to Morse / E0 | H=0.6 | 1.2 | 1.8 | 2.7 |
|---|---|---|---|---|---|---|
| `d1=0.20`, quartic, `L=3.5` | 2.88 Å | 0.047 | 6 (45) | 5 (27) | 5 (26) | 4 (14) |
| same, **frozen active set** | 2.88 Å | 0.047 | 6 (41) | 6 (31) | 6 (22) | **6 (25)** |
| `d1=0.30`, quartic, `L=3.0`, frozen | 1.58 Å | 0.131 | 6 (31) | 6 (18) | 6 (19) | 6 (21) |
| `d1=0.41`, cubic, `L=2`, frozen | 0.85 Å | 0.177 | 6 (30) | 6 (16) | 6 (15) | 6 (16) |

(`L` in units of `|U1|/S`.)

- **The crossing problem is solved by freezing the active set**: a pair is hard or soft for the whole outer step, decided at its start. All `d1 = 0.20` failures disappear, with 2 and with 8 inner iterations. It is also cheaper: the hard list is built once and the inner loop has no distance test. Weak point: a pair that starts outside `R1` feels no wall until the next outer step, so displacement per outer step must stay below the wall thickness; not a problem up to H = 2.7 here.
- **Proposed default:** `d1 = 0.20 Å`, quartic, `L = 3.5|U1|/S`. It has a realistic tail length and is closest to Morse. `d1 = 0.41` converges in fewer steps, but its tail is very short.
- RESPA (hard forces in explicit substeps instead of the implicit solve) conserves P and L by construction, but fails above H ≈ 0.8. Not recommended for contacts.
- **A repulsive core is needed once charges are present [M].** The well alone lets opposite charges collapse (closest pairs 0.03–0.10 R0). Add a one-sided spring below `0.8 R0`, `k = 240 E0/Å²`: also fixed and precomputed.
- **Realistic contacts are much softer than bonds:** well about 0.02, core about 1, bond 30 eV/Å² [D]. With `H ≤ 20 fs` contacts can stay entirely in the outer step; moving the cores inside did not help [M]. Hard contacts matter only for larger `H`, stronger wells or strong compression. The clusters above had no bonds, so there the contact was the stiffest part.

### 4.4 Cost on GPU

- Inner loop: one `rsqrt` and a few multiply-adds per hard pair, no compare. Tail: one `rsqrt` and a short polynomial, once per outer step.
- `PD` diagonal must be summed per iteration for active contacts (cheap, same loop).
- Inner contacts are only pairs with `r < R1` at the start of the outer step: a short list per atom, no skin.

## 5. GPU structure

Limits on the GTX 1650 [D]: 48 kB local memory and 2048 registers per lane per compute unit, at most 32 warps resident. More resident warps hide memory latency.

| Kernel (WG32, 64 ghosts) | Registers | Spill | Local memory | Warps that fit |
|---|---|---|---|---|
| ports `Current` | 64 | 0 | 1552 B | ~31 |
| ports `Substep`, old single-pass `Eigen` | 72 | 0 | 1552 B | 28 |
| collision | 44 | 0 | 1936 B | ~25 (local memory limits) |
| topology | 46 | 0 | 304 B | 32 |

**Registers do not spill today [M].** There is room up to 64 registers; beyond that occupancy drops before spilling starts. For collision, local memory is the limit: 32 ghosts (1280 B) would allow full occupancy.

### 5.1 Three size cases

| Case | Fits in one workgroup | Global memory is touched | Typical use |
|---|---|---|---|
| **1** | the whole system (replica) | only to load and store, many steps per launch | many independent replicas |
| **2** | one molecule | every outer step, for soft forces and contacts | assembly of small molecules on a surface |
| **3** | only a patch of a molecule | every outer step or every few inner iterations | polymers, ribbons, large molecules |

One kernel source with compile-time options (`ClAssembler`): case 1 has no ghosts, case 2 has contact ghosts, case 3 has contact and bonded ghosts. The common part:

```
load:       pos, quat, ghosts, neighbors, ports → __local     coalesced: lane i reads element i
outer:      F_soft (tail, Coulomb, surface), y = x + c v H + H² F_soft/m, hard contact list (r < R1)
inner n×:   node lanes: R_i (FOAM), tips → __local ; barrier
            all lanes:  gather ports + hard contacts, new x → __local ; barrier
end:        momentum fix (§2.1), v, FIRE or damping
store:      pos, vel, quat
```

**Case 1: everything local.** Outer steps also run inside the kernel. FIRE needs only sums over the workgroup, so each replica can have its own time step. Estimate about 130 B per atom, so up to ~370 atoms in 48 kB [D]; this is not limited to tiny molecules. But then one group fills the whole compute unit. Latency hiding hardly matters, since global memory is rarely touched. **A working prototype exists:** `opencl/raff_replica.cl`, up to 128 atoms, 1.9–5.0× faster than MDdamp in the same kernel.

**Case 2: molecule local, contacts global.** Contacts inside the group are updated in every inner iteration, contacts to ghosts use frozen ghost positions. For fixed springs this is block Jacobi and stays convergent for any grouping [D]. Every `m` inner iterations positions are exchanged through global memory; best `m` must be measured. Hard contacts to ghosts break exact momentum conservation, so the fix needs a global reduction per outer step.

**Case 3: patches with halo.**
- *Halo contents:* bonded ghosts with position and quaternion, plus contact ghosts. Compute port forces of ghost nodes redundantly instead of writing recoil to other groups: gather, no scatter, no atomics.
- *Frozen halo (first version):* block Jacobi, one layer of ghost nodes, exchange every `m` inner iterations.
- *Deep halo:* `n` exact iterations without exchange. One iteration reaches **two** bonds (an atom needs its owner's rotation, which needs the owner's other neighbors), so `n` iterations need `2n` layers [D]. Good for chains, expensive for 2D sheets.
- *Large molecules converge slowly* whatever the memory layout, since information moves a few bonds per iteration. Inertia (MDdamp, FIRE) helps; a coarse level (rigid patches) is the next option [H].
- *Requirement:* a missing bonded ghost must raise an error (G5).

**Against fusing:** more registers and local memory in one kernel, barriers between phases. The earlier benchmark note said "do not fuse", but it was about single iterations.
**Gate:** registers ≤ 64, no spill, and time per inner iteration lower than three separate launches. The separate kernels stay as the general fallback.

### 5.2 Idle lanes in the port phase

| Option | Lanes used (xylitol) | Comment |
|---|---|---|
| now: one lane per node | 10/32 | simple |
| one lane per directed port | 30/32 | needs a reduction of 9 covariance numbers per node through local memory; [H] whether it pays |
| two small molecules per group | up to 20/64 or more | needs a molecule offset per lane |
| idle lanes do contacts meanwhile | – | divergent code, no gain inside one warp |

Try the fused kernel first, because it changes this balance.

### 5.3 Memory layout

- `pos` as `float4` in group order is already coalesced. Keep it.
- Ghost loading is a scattered read. Sort ghosts by group, so that a cache line (128 B = 8 atoms) is reused.
- Quaternions only for nodes, stored contiguously: saves loading about half of the array.
- **Exclusions as bit mask:** for one molecule per group, one `uint` per atom (WG32) replaces 8 integers and 8 compares, holds any number of neighbors and fixes G4. For WG64 use two.
- Radius: pack type parameters `(R, E0)` in one `float2` array, load once per outer step.

### 5.4 Neighbor search

| Option | Effect | Decision |
|---|---|---|
| Ghost radius `r_max + margin` | 2.4–2.8× fewer ghosts, identical result [M] | do now |
| Rebuild when max displacement > margin/2 | about 7× faster step at 4096 groups if every 10 steps [D] | do now; needs a displacement maximum, computed in the update kernel |
| Cell grid over groups | O(N) | when > ~500 groups |
| Morton sorting, regrouping | tighter boxes for large or flexible molecules | later |
| Splitting long molecules into several groups | tighter boxes for PTCDA, pentacene, polymers | later; needs G5 solved first |

## 6. Precision: every option, and why

| Option | Pair-loop cost | Error at 1000 Å | Decision |
|---|---|---|---|
| f32, absolute positions | 1× | 1.8e-3 | current |
| **f32, group-relative positions** | ~1× [D] | like at origin [H] | **implement**; one offset per ghost at load |
| hi+lo f32 pair for positions | 1.5× [M] | 1.3e-4 | fallback, for groups larger than ~50 Å |
| f64 | 42–74× [M] | 1.5e-5 | reference only on this GPU |
| Kahan in force sums | not measured | does not help | see below |

**Kahan, why not in the force loop:** it repairs rounding made *while adding*. Our error is made *before*, in `x_j − x_i`, where digits are already missing in the stored positions. We also add only 4 ports or some tens of pairs.

**Kahan, where it is useful:**
- Total energy as one running sum: error 0.33 → 2.5e-3 for 2·10⁵ atoms. Tree reduction gives 5e-3 and suits the GPU better.
- Position update `x += dx` over very long dynamics: keep the lost part in `lo` (compensated update). Consider it when we do real MD; energy drift is the test.
- Long-range sums over thousands of charges: measure when Coulomb is added.

Compile without `-cl-fast-relaxed-math` wherever hi+lo or Kahan is used.

**Mixed precision:** the final check of energy and max force should be f64 on the CPU. PD iterations correct themselves, so f32 is sufficient inside.

## 7. Plan

Each step: new code next to the old, one comparison table, your confirmation, then the next step.

| Step | Work | Accept when |
|---|---|---|
| **1. Tests first** | xylitol, water, a planar and a linear molecule, with rotated and bent starts; f64 reference | old massless kernels fail, `Current` passes |
| **2. Safe repairs** | G4, G5, G6, G12, G15 | no lost exclusions, overflow panics, contacts unchanged |
| **3. New port kernel** | P1 with FOAM / SO(3) Newton / repaired Shapematch as compile-time options | max force < 1e-3 on all test molecules, agreement with CPU 1e-4 Å |
| **4. Group-relative positions** | §6 | force floor at 1000 Å equals that at 0 Å |
| **5. Contacts and outer loop on CPU** | spring + tail with frozen active set, together with ports; momentum fix; MDdamp and FIRE; G17 | same minimum as explicit relaxation; H at least 3× explicit limit; COM shift at rounding level |
| **6a. Case 1 kernel** | prototype measured (§0.1); next: surface, `n` > 8, increments instead of positions, Rust harness | keeps the speed-up over MDdamp with the surface included |
| **6a'. Reference** | same molecules with SHAKE or LINCS bonds | time per ps at equal energy drift |
| **6b. Case 2 kernel** | contact ghosts, exchange every `m` iterations | same, on a molecular assembly |
| **6c. Case 3 kernel** | bonded ghosts, frozen halo first | same minimum as the unsplit molecule |
| **7. Neighbor search** | rebuild on demand, then grid | identical forces, O(N) time |
| **8. Accelerate** | momentum, port-per-lane | shorter time to tolerance |

G7 (CPU fixes) can be done any time between steps.

**Main measure in all steps: wall time to a given max force**, for rough (0.1 eV/Å) and accurate (1e-3) targets separately. ns per atom-step is misleading, because the variants need very different numbers of steps.

## 8. Answered questions

1. **Contact potential:** dissociative, fixed, piecewise polynomial, smooth value and first derivative (second optional). See §4.3.1.
2. **Main use:** both replicas and large assemblies: universal forcefield, specialized kernels (§5.1).
3. **Dynamics:** relaxation first, dynamics also wanted; inertial methods preferred (§2.1).

## Notes on the data

- `debug/study_contact_split/quad_d020.tsv` and `quad_d041.tsv` (without the `ni` prefix) come from a flawed first run that counted evaporated clusters as converged. Ignore them.
- In §4, explicit and RESPA runs used velocity damping 0.9 per outer step, not FIRE. The step **limit** is a fair comparison, the number of steps less so.
- In §2.1, the best FIRE + PD result lies at the edge of the scan (`ωmax·H = 48`), so it may still improve. With soft forces present, H will be limited by them.
- Logs of all variants: `debug/study_contact_split/tail_*.log`, tables in `debug/study_pd_inertia/`. `tail_ni8_frz0/1.log` and `tail_ni2_frz0/1.log` are from a failed launch (syntax error), ignore them.
