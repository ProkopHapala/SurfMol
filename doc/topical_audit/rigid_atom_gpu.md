---
type: topical-audit
title: "Rigid atoms on GPU — local-memory layout, AABB contacts, rotation solvers, precision"
description: Measured audit of the RRsp3 kernels. How local preload, ghost lists and AABBs work, which rotation solver is fastest and correct, where f32 is not enough, and the defects found.
tags: [topical-audit, raff, rrsp3, opencl, gpu, aabb, ghost-atoms, rotation-solver, wahba, polar-decomposition, precision, benchmark]
timestamp: 2026-12-22
---

# Rigid atoms on GPU: layout, contacts, rotation solvers, precision

Scope: `opencl/RRsp3.cl` + `crates/libs/oclff/src/{rrsp3,pack}.rs`, compared with the CPU reference `crates/libs/molff/src/raff.rs`. For the overall RAFF map see [`raff.md`](raff.md); for the CPU broad phase see [`spatial_acceleration.md`](spatial_acceleration.md).

All numbers: GTX 1650 (driver 530), GPU event timings, `python3 scripts/bench_raff_gpu.py all` (about 40 s first time, 12 s with cached kernels), tables in `debug/bench_raff_gpu/*.tsv`. **Status: findings measured, no existing kernel or Rust code changed, no fix applied.**

## Conclusions

1. **Use `Current` for now. Do not use `Substep`, `Shapematch` or `Eigen`:** none of them relaxes xylitol (§3).
2. **Best target variant: exact rotation + ordinary off-center port force.** In a numpy prototype it reached |F| = 5e-3 in 500 steps, where `Current` was at 0.65 (0.65–1.1 depending on start). Not a tuned comparison: `Current` ran with its default `relaxation=0.5` and no momentum, the prototype with a full Jacobi step.
3. **Rotation solver: FOAM** (closed form, no warm start) **or 2 warm-started Newton steps on SO(3).** Both cost about 0.55 ns/atom, the same as the present kernels. Solver cost is not the bottleneck.
4. **The bottleneck of large systems is the O(N_groups²) topology kernel**: 96% of the GPU step at 4096 groups.
5. **f64 and Kahan are not needed in the kernels.** What limits precision is absolute coordinates; storing positions relative to the group center fixes it.

## 1. How it works now

One workgroup = one molecule, padded to `GROUP_SIZE`: nodes (atoms with ports and a quaternion) first, then caps (H), then padding with `invM=0`.

| Step | Kernel | What it does |
|---|---|---|
| 1 | `update_bboxes_rigid` | AABB of `p ± r_i` per group, tree reduction in local memory |
| 2 | `build_local_topology_rigid` | loops over **all** groups; for overlapping AABBs each lane tests one atom of the other group against my AABB; hits are appended to a local ghost list with `atomic_inc`. Then neighbor/exclusion indices are remapped to `[0,GROUP_SIZE)` own, `[GROUP_SIZE, +MAX_GHOSTS)` ghosts |
| 3 | `compute_collision_cluster_rigid` | preload own atoms + ghosts to `__local`, all-pairs `i × (own+ghosts)` |
| 4 | `compute_ports_*` | preload the same positions again, evaluate 4 ports per node, write own `dpos/drot` + recoil slot per port |
| 5 | `apply_corrections_*` | each atom **gathers** recoil through `bkSlots`, updates `pos`, `quat` |

The design is good for a GPU: the pair loop reads only local memory, recoil is gather-not-scatter, and there are no float atomics. Problems are in the details below.

**Contact potential.** On the GPU there is only a hard-sphere position projection: `dx_i = ½ w_i (R_i+R_j−r)/(w_i+w_j) n`, summed Jacobi-style. It has no stiffness (`k_coll` is an unused argument), no attraction and no Coulomb. The linearized split potentials (harmonic inside `R_cut`, smooth tail outside: `getSR_x2_smooth`, compact-exp) exist only as equations in [`raff_theory_equations.md`](../../notes/designs/raff_theory_equations.md) §4–5. The reactive FF (`raff_reactive.rs`, compact `(1+x/2^m)^(2^m)` Morse with `(ci·cj·cij)^4` gate) is CPU-only and does not use this path.

## 2. Broad phase: cost and optimization

Xylitol (22 atoms) on a lattice, a = 8.5 Å, WG 32, times in µs per launch:

| groups | bbox | **topology** | collision | ports | apply | ghosts avg/max | ghosts avg/max, tight radius |
|---|---|---|---|---|---|---|---|
| 64 (2D) | 5 | 20 | 25 | 8 | 6 | 29/48 | 12/20 |
| 1024 (2D) | 18 | **1454** | 154 | 57 | 39 | 34/58 | 14/23 |
| 4096 (2D) | 55 | **24–26·10³** | 575 | 148 | 124 | 36/66 | 15/24 |
| 4096 (3D) | 34 | **15·10³** | 302 | 148 | 125 | 26/59 | 9/22 |

Recommended, in order of gain:

1. **Rebuild topology only when needed (Verlet skin).** `bbox_margin = 0.5 Å` is already paid for, but the list is rebuilt every step. It stays valid until some atom has moved more than `margin/2` since the last build. Rebuilding every 10th step makes the 4096-group 2D step about 7× faster.
2. **Cell grid over group centers** instead of the all-groups loop: O(N). Needed above roughly 500 groups. `spacc::Buckets` has the CPU pattern.
3. **Tighter ghost test.** `margin_sq = (2 r_max + margin)²` (`rrsp3.rs:438`), but the AABB already contains `+r_i`, so `(r_max + margin)²` is sufficient. Ghosts drop about 2.4–2.8×, collision time about 20–25% in most runs. Corrections stay bit-identical and match an f64 all-pairs reference to 2e-7 Å. One-line change in Rust.
4. **Smaller `MAX_GHOSTS`.** With (3), 64 is enough at this density (max 24); local memory per group falls from 3.8 kB (64+128) to 1.9 kB (32+64).
5. **Loop only over real atoms** in the collision kernel: it also visits padding (10 of 32 lanes for xylitol, 42 of 64).
6. **Do not preload what is not used.** `Current`/`Orig` load `l_rad` and never read it. With one molecule per group all bonds are internal, so port kernels need no ghosts.
7. **Host side:** the single-system `RRsp3` still builds every `Kernel` each step, reads radii back from the GPU (`margin_sq`) and uploads zero arrays (`zero_corrections`). This violates the repo's hot-loop rule; `RRsp3Multi` already does it right.

For many independent replicas (`RRsp3Multi`) none of 1–4 applies, there is no broad phase.

## 3. Rotation solvers

Problem per atom (Wahba): `R* = argmax tr(RᵀH)`, `H = Σ k d rᵀ`, `d = x_j − x_i`, no centroid subtraction.

### 3.1 The existing massless kernels are wrong

Test A, one node, neighbors rigidly rotated by a known angle. Max port-tip error [Å]:

| atom, angle | doing nothing | Shapematch | Eigen | Substep(5) |
|---|---|---|---|---|
| sp3, 0.1 rad | 0.150 | **0.299** | **0.298** | 3e-8 |
| sp2, 0.5 rad | 0.664 | **1.39** | **0.887** | 5e-8 |
| bent 2-port, 0.5 rad | 0.580 | **1.20** | **0.580** | 3e-8 |
| linear 2-port, 0.5 rad | 0.661 | **0.957** | **0.661** | 2e-3 |

Test B, whole xylitol, 0.05 Å noise, max|F| after 2000 steps (exact answer 0; start 160):

| variant | no pre-rotation | molecule pre-rotated 0.5 rad |
|---|---|---|
| `Current` | 0.05 | 0.03 |
| `Substep` | 74 (stalled) | 74 (stalled) |
| `Shapematch` | 79 | 590 (diverging) |
| `Eigen` | 77 | 540 (diverging) |
| exact R + central recoil (numpy f64) | 74 (stalled) | 74 (stalled) |
| **exact R + off-center recoil (numpy f64)** | **5e-8** | **5e-8** |

Causes:

- **Inverse rotation.** `mat3_to_quat` reads its matrix as column-major, while `mat3_outer_add` builds it row-major (`RRsp3.cl:1206`). `apply_K_matrix` likewise expects `Hᵀ` but gets `H` (`:1345`, `:1457`).
- **Shapematch, planar and 2-port atoms:** `H` has rank 2, Newton–Schulz cannot create the missing third axis, so the result is not a rotation. Every sp2 atom, water O and C–O–H is affected.
- **Eigen, planar and 2-port atoms:** for rank 2 the largest and smallest eigenvalues of K have equal magnitude (`±(s1+s2)`), so unshifted power iteration never converges. It also subtracts the centroid (`:1339`), which the theory note §2.2 already rejects.
- **Substep on linear atoms:** damping `1e-8` is lost next to `k r² ~ 300` in f32, so the 3×3 matrix is singular.
- **All massless kernels: no bending stiffness.** Recoil is projected on the center–center line, `d = |r_ij| − r_arm·n`. This is second order in an angular error, so bond angles feel no linear restoring force. This alone causes the stall at 74, also with an exact rotation. It is not needed for conservation once R is converged (theory note §2.3).

The documented "memoryless parity, RMSD 0.0096 Å" did not catch this: it uses water with a radial (bond-stretch) perturbation, so almost no rotation is needed, and passes below 0.1 Å.

### 3.2 Comparison of solvers in f32

`opencl/rot_solvers.cl`. 99th percentile port-tip error [Å], order sp3 / sp2 / bent / linear; targets have 0.05 Å noise:

| solver | iterations | ns/atom | warm start (0.05 rad) | random start |
|---|---|---|---|---|
| **FOAM** (scalar Newton + closed form) | 10 | 0.54 | 3e-7 / 4e-7 / 3e-7 / 2e-3 | same as warm |
| **Newton on SO(3)**, exact Hessian | 2 | 0.57 | 5e-7 / 5e-7 / 4e-7 / 6e-6 | fails |
| Polar Newton–Schulz, fixed (`+cof H`) | 8 | 0.77 | 3e-7 / 3e-7 / 2e-7 / 7e-2 | same as warm |
| Jacobi 4×4 (as CPU) | 4 | 1.55 | 4e-7 / 5e-7 / 4e-7 / 3e-7 | same as warm |
| Newton, Gauss–Newton Hessian (`Substep`) | 5 | 1.86 | 3e-7 / 4e-7 / 1e-6 / fails | fails |
| Power iteration, fixed + shifted | 16 | 2.22 | 2e-7 / 8e-6 / 1e-4 / 2e-7 | up to 0.2 |
| Müller 2016 | 8 | 1.69 | 2e-5 / 4e-4 / 1e-3 / 4e-7 | up to 0.4 |

- **FOAM** is the default choice: fixed instruction count, no state, always det = +1.
- **Newton on SO(3)** when R changes little per step; it also handles linear atoms better. Needs one FOAM or Jacobi solve at start.
- **Jacobi 4×4** remains the robust reference; 3× the cost.
- **Power iteration** is the worst fit: convergence depends on geometry.
- The solver is a small part of the step: about 23 of 148 µs of the port kernel at 4096 groups.

## 4. Numerical precision

| Place | Measured | Verdict |
|---|---|---|
| Absolute positions | Residual force floor after relaxation: 1.5e-4 at origin, 1e-3 at 10 Å, 1e-2 at 100 Å, 8e-2 at 1000 Å (K = 200). It follows `K · ulp(x)` | **Main problem.** `x_j − x_i` cancels, no later summation trick recovers it |
| Position update `x += dx` | same mechanism: `dx < ulp/2` is lost (4e-6 Å at 100 Å) | same fix |
| Rotation solvers | 3–5e-7 Å in f32 when normalized by `|H|_F` | f32 is enough |
| Sums over 4 ports or ~60 pairs | not the limiting error | no Kahan |
| Total energy, 2·10⁵ atoms | naive 0.33, Kahan 2.5e-3, tree reduction 5e-3 | use tree reduction, never one running f32 sum |

Cost of alternatives in the pair loop, relative to f32 (absolute time varied with GPU clock, ratios are stable):

| variant | cost | max error at 1000 Å |
|---|---|---|
| f32 | 1× | 1.8e-3 |
| hi+lo pair of f32, `d = (h_j−h_i)+(l_j−l_i)` | 1.5× | 1.3e-4 |
| f64 | 42–74× | 1.5e-5 |

**Recommendation:** store `pos` relative to a per-group origin and keep group origins separately. Own atoms need no change; a ghost needs one `(origin_g − origin_me)` addition at preload, outside the pair loop. This gives the "at origin" row everywhere at almost no cost. For final high-accuracy relaxation, evaluate the residual on the CPU in f64 and use GPU steps as corrections.

Do not compile these kernels with `-cl-fast-relaxed-math` if hi+lo or Kahan is ever used; the compiler may remove it.

## 5. Other defects found on the way

| # | Where | Problem | Evidence |
|---|---|---|---|
| 1 | `pack.rs:199` | `excl2` keeps only 4 second neighbors and silently drops the rest; sp3 chains have up to 12 | xylitol: 3 of 22 atoms, 9 of 70 directed 1-3 exclusions lost. All 1-3 pairs overlap at vdW radii, so they collide permanently |
| 2 | exclusions | 43 pairs in xylitol that are 1-4 or farther also overlap at vdW radii. Needs smaller contact radii or a 1-4 list, not `radius=0` | measured |
| 3 | `RRsp3.cl:523` | ghost overflow is clamped silently; which ghosts are lost depends on `atomic_inc` order | code |
| 4 | `RRsp3.cl:445` | a bonded neighbor in another group that is not in the ghost list becomes `-1`: the bond silently vanishes. Cannot happen with `pack_molecules` (one molecule per group), will happen when molecules are split | code |
| 5 | `pack.rs:226,258` | node offset is `ig * nnode[ig]`, kernels use one uniform `nnode_per_group`: wrong recoil slots when molecules with different node counts are mixed | code |
| 6 | `raff.rs:1374` | CPU `PbdCompliance` + `Dynamic`: rotation axis is `(r×n)×n` instead of `r×n`; the tip does not move along the constraint | gap 0.872 → 0.873, with the XPBD formula 0.872 → 0.716 |
| 7 | `raff.rs:1543` | rotational Jacobi uses `inv_inertia/dt²` where the comment and units need `I/dt²`. The fixed point is unaffected, the dynamics is | code |
| 8 | `raff.rs:520` vs `RRsp3.cl:712` | inertia differs: CPU `0.4 l²` (no mass), GPU `0.4 m` (no length) | code |
| 9 | `raff.rs:795,861` | damped Coulomb: `E = kqq/r_d` but `F = kqq/r_d²`; consistent is `kqq r/r_d³` | code; small for `r_damp = 0.1` |

## 6. Suggested order of work

> Superseded by the detailed plan in [`2026-12-22_rigid_atom_gpu_gaps_and_proposals.md`](../../notes/designs/2026-12-22_rigid_atom_gpu_gaps_and_proposals.md) (all options, contact split, GPU constraints).

1. Fix `excl2` truncation and make ghost overflow fail loudly (5.1, 5.3).
2. New port kernel: FOAM rotation + off-center recoil. Acceptance: tests A and B of §3.1, then CPU `Adiabatic` parity on xylitol **with a rotated start**, tolerance 1e-4 Å.
3. Tight ghost radius and skin-based rebuild; persistent kernels in `RRsp3`.
4. Group-relative positions. Acceptance: residual at 1000 Å equals the residual at 0 Å.
5. Cell grid over groups when more than ~500 groups are needed.
6. Only then add a real contact potential (harmonic core in the solver, smooth tail as explicit force); the preload and ghost list can be reused with a larger cutoff.

Not measured here: larger or elongated molecules (PTCDA, pentacene), whose AABBs are looser, other GPUs, and solver behavior inside long MD runs.
