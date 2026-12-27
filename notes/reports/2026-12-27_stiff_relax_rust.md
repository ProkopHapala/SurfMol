---
type: report
title: Implicit relaxation with contacts in Rust (UFF, MMFFsp3, ports)
description: Gauss-Newton + sparse factorization for stiff bonded terms, collisions inside the inner solve by preconditioned CG, soft terms explicit. Method, checks, benchmarks, failures on the way, open points.
tags: [relaxation, implicit, gauss-newton, sparse-cholesky, collision, uff, mmffsp3, raff]
timestamp: 2026-12-27
---

# Implicit relaxation with contacts in Rust

Status: implemented and tested, not confirmed by the user. Theory: `notes/designs/2026-12-27_smoothed_sampling_stiff_dofs.md` §5, §6.

## Method

Outer step = one evaluation of soft forces `F_s` (attraction, Coulomb, soft torsions, external):

    y = x0 + h v + h² F_s/m
    x = argmin  Σ m/(2h²) |x−y|² + E_stiff(x) + E_rep(x)
    v = 0.9 (x−x0)/h ;  F·v < 0  →  v = 0, h/2 ;  otherwise h·1.5 (max 200 fs)

Inner: Gauss-Newton steps with a line search, 1 by default (3 in the sections "Checks" and "Benchmarks", see "Integration" for the change).

| Term | Where |
|---|---|
| bonds, angles, inversions, pi-sigma, pi-pi, ports | stiff, in the factorized matrix |
| UFF torsions, sum of V n² around a bond > 1 eV/rad² (conjugated) | stiff, in the factorized matrix |
| other torsions | soft |
| repulsion, r < R0 | stiff, by conjugate gradients |
| attraction r > R0, Coulomb, external forces | soft |

### Collisions

1. **The pair potential is cut at its minimum** (as in WCA). Repulsion is solved together with the bonds, so a colliding atom is stopped by the wall and by its own bonds at once. The potential is fixed. The sum of both parts is the full potential, so the minimum does not depend on the split.
2. **No unseen collision.** No atom moves more than `dmax` = 0.3 Å per outer step, and the list has all pairs with r < R0 + 2 dmax. This removes the weak point of the frozen active set (§4.3.1 of the 2026-12-22 design). The list is made in the same pass as the soft forces.
3. **Contacts do not touch the factorization**, whose pattern is given by topology. They enter by CG preconditioned with the bonded factor. Typically 3-5 solutions per factorization.
4. **Core:** below 0.6 R0 LJ is continued by its second-order expansion, so overlaps have finite forces. `n_core` reports pairs there; it must be 0 at the end, otherwise the result is not a LJ minimum.

This differs from the earlier decision for the GPU (contact = spring of constant stiffness): the stiffness is U''(r) of the fixed function. The constant spring was tested too and is clearly worse here, see below.

## Checks

`cargo test --release -p molff --test test_stiff_relax -- --nocapture`

| Check | Result |
|---|---|
| forces vs finite differences, 5 molecules × 3 forcefields | ≤ 3.1e-9 eV/Å |
| pair forces vs `NonBondedFF` without clamping, with charges and H-bond factors | 3e-14 eV/Å |
| MMFFsp3 vs Python reference (itself checked against FireCore), `scripts/check_mmffsp3_rust.py` | ≤ 1e-14 |
| stiff energy left after one Gauss-Newton step from a 0.01 Å perturbation | ≤ 0.1 % |
| P | 1e-13 relative |
| L, one step at 4 and 2 fs | relative 3e-4 to 3e-3, and 7e-5 to 8e-4: not exact, decreases with h |
| two C9H20 pushed together to r/R0 = 0.80, 0.54, 0.31 | 8-11 outer steps, no pair left in the core, FIRE stays at the result |
| existing tests of numcore, molff, moltopo, surfmol | pass |

## Benchmarks

One CPU thread, start displaced by up to 0.1 Å per component, convergence 1e-3 eV/Å, median of 3. FIRE uses the same energy code and the best `dt_max` of 2, 3, 4, 6 fs. Data: `debug/stiff_relax/*.tsv`.

| System (atoms) | Model | Non-bonded evaluations, new / FIRE | Time [ms], new / FIRE |
|---|---|---|---|
| xylitol (22) | UFF | 13 / 161 | 0.30 / 0.54 |
| | MMFFsp3 | 9 / 184 | 0.18 / 0.38 |
| | ports | 12 / 224 | 0.41 / 1.4 |
| guanine-cytosine (29) | UFF | 11 / 410 | 0.40 / 2.1 |
| | MMFFsp3 * | 31 / 269 | 1.0 / 0.96 |
| | ports * | 64 / 1408 | 3.6 / 16 |
| 2 × nonane (58) | UFF | 12 / 259 | 1.1 / 3.7 |
| | MMFFsp3 | 12 / 209 | 0.53 / 2.2 |
| | ports | 12 / 298 | 0.82 / 5.3 |
| helicene 3a (104) | UFF | 10 / 386 | 2.4 / 17 |
| | MMFFsp3 | 14 / 317 | 2.7 / 10 |
| | ports | 17 / 610 | 3.0 / 36 |
| 2 × hydropentacene (116) * | UFF | 42 / 1030 | 12 / 51 |
| | MMFFsp3 | 44 / 1071 | 5.8 / 41 |
| | ports | 42 / 1196 | 7.7 / 72 |

\* The two methods ended at different energies (new one lower), so the ratio is not for the same path.

**Treatment of contacts**, evaluations, 2 × hydropentacene (range over 3 forcefields and 3 starting overlaps): full function in the inner solve **25-44**, all contacts explicit 132-200, constant spring 78-392. For 2 × nonane 9-12, 13-20, 46-112. All converged. So contacts in the inner solve matter mainly for larger contact areas.

**Chain length** (alkanes, cutoff 10 Å): 98 → 962 atoms takes 10 → 14 (UFF), 8 → 44 (MMFFsp3), 8 → 22 (ports) evaluations; FIRE 177 → 539, 171 → 1248, 190 → 1238.

**Cost of parts**, 116 atoms, µs: non-bonded 58; stiff forces 27 / 5 / 36, stiffness 64 / 10 / 22, factorization 58 / 14 / 16, one solution 8 / 4 / 4 (UFF / MMFFsp3 / ports). An outer step has 2-3 factorizations, so with this cheap non-bonded part the inner solve dominates. The advantage in time grows when non-bonded forces are more expensive.

**Parameters:** all 25 settings converged in 54 of 54 runs. `h_max` below 100 fs costs up to 3× more evaluations. `n_inner = 1` needs 40 % more evaluations, but had the shortest total time: use it when non-bonded forces are cheap.

## Integration to MolWorld and OpenCL

Use: `crates/libs/surfmol/README.md` (`relax.rs`). Also in molengine (`setup_implicit`, `relax_implicit`) and the editor (key `I`). The GPU is reached only through the Rust API.

**Surface** is a stiff wall: positive part of d²E/dz² goes to the diagonal blocks, so it needs no CG. Total translation is then not removed, P is not conserved there.

**One inner step is the new default.** It needs more outer steps, but less time: 1.4-2.5× on the CPU and 1.3-1.8× on the GPU for random orientations on NaCl. Mean energies of the minima agree within 0.005 eV. Exception seen in steps: guanine-cytosine with UFF on a surface, one kind of start, 131 instead of 36. With expensive soft forces use 3.

One CPU thread, new default, otherwise as in "Benchmarks" (`fire_inner1.tsv`): 5-30× fewer evaluations than FIRE and 1.1-16× less time; the smallest gain is guanine-cytosine with MMFFsp3 (1.1×), the largest helicene with ports (16×).

**OpenCL kernel.** One work-item (lane) relaxes one replica, no barriers; 32 lanes of a group are interleaved and walk through the same tables, because all replicas share the pattern of the factorization. A lane is a state machine with one evaluation of stiff forces per iteration, and takes the next replica when it finishes, so lanes do not wait for the slowest one. Contacts are found by a tiled pass over all pairs. Single precision needed: angular functions without cancellation, LDLᵀ of 3×3 pivots, line search by the derivative when the change of energy is below rounding.

| Check of GPU against CPU (f64) | Result |
|---|---|
| forces, 6 molecules × 3 forcefields, up to 21 eV/Å | stiff ≤ 1.3e-5, soft ≤ 1.4e-8 eV/Å |
| one outer step of up to 0.3 Å | ≤ 2.7e-5 Å, ≤ 8.6e-5 eV |
| 1440 distorted replicas to 1e-3 eV/Å | all converged; force evaluated in f64 ≤ 1.0e-3; energy ≤ 9e-5 eV; same minimum as CPU 1437 of 1440 |
| `MolWorld::relax_replicas`, random orientation on NaCl, 2304 replicas | all converged; every 16th checked on CPU, energy ≤ 5e-5 eV |

The 3 others are guanine-cytosine with ports, a flat landscape where rounding selects the minimum.

**Throughput**, µs per replica, start distorted by 0.1 Å, vacuum, 1e-3 eV/Å; GTX 1650, 1792 lanes, transfers included; CPU i5-12500H (12 cores), each thread with its own solver, better of 12 and 16 threads:

| System (atoms) | Model | GPU | CPU 1 thread | CPU all threads | GPU / all threads |
|---|---|---|---|---|---|
| xylitol (22) | UFF | 19 | 121 | 26 | 1.4× |
| | MMFFsp3 | 22 | 114 | 21 | 1.0× |
| | ports | 19 | 179 | 29 | 1.5× |
| guanine-cytosine (29) | UFF | 132 | 1076 | 169 | 1.3× |
| | MMFFsp3 | 138 | 900 | 141 | 1.0× |
| | ports | 146 | 2237 | 329 | 2.3× |
| 2 × hydropentacene (116) | UFF | 767 | 7944 | 1447 | 1.9× |
| | MMFFsp3 | 421 | 4862 | 733 | 1.7× |
| | ports | 376 | 5441 | 948 | 2.5× |

So this GPU gives 5-15× one thread but only 1-2.5× the whole CPU. Below about 450 replicas it is slower: 32 replicas of xylitol take 280-350 µs each. Data: `debug/stiff_relax_gpu/`, `debug/relax_mol_world/`.

Timings were repeated because another program was compiling during the first run.

Errors found on the way: (1) pi vectors of MMFFsp3 did not follow a molecule rotated from outside; now they start from a local frame of neighbors, test `rotated`. (2) MMFFsp3 energy on the GPU was wrong by up to 2e-3 eV: +1e-6 in the sine of the half angle instead of a lower bound. (3) Ports on the GPU: orientation of atoms with one neighbor was found from a singular matrix, step wrong by up to 6e-3 Å; they are now a plain spring.

**CPU threads:** `MolWorld::setup_relax_cpu(nt)`, `relax_replicas_cpu`. One copy of the solver per thread, each takes the next replica when free. Results are bit by bit the same for 1, 3 and 16 threads; on NaCl 16 threads are 6-7× faster than one (test `replicas_cpu`).

## Linear solver: CG or Jacobi

Bonds and linearized contacts are assembled at the updated geometry and solved together as one system A = m/h² + K_bonded + K_rep. Compared (`StiffCfg::lin`, CPU only): preconditioner P = factorized bonded part / the same with diagonal blocks of contacts / diagonal blocks of A (block Jacobi, no factorization); iteration = CG / momentum as in FireCore `ProjectiveDynamics_d.cpp:updateIterativeMomentum` (0.75) / Chebyshev. Only CG needs dot products.

Outer steps × sweeps per step, UFF, median of 3 starts, molecules pushed together by 1 Å (xylitol: one molecule); a sweep is one product with A and one with P⁻¹:

| Solver | xylitol, h ≤ 200 fs | 2 × nonane, 200 | 2 × hydropentacene, 200 | 2 × hydropentacene, h ≤ 20 fs |
|---|---|---|---|---|
| factor, CG (used) | 10 × 5 | 8 × 3 | 44 × 4 | 938 × 2 |
| factor + contact diagonal, 4 plain sweeps | 12 × 4 | 8 × 4 | 546 × 4 | 955 × 4 |
| Jacobi, CG | 9 × 8 | 9 × 23 | 45 × 56 | 965 × 10 |
| Jacobi, momentum, 10 sweeps | 14 × 10 | 61 × 10 | 3500 × 10 | 390 × 10 |
| Jacobi, momentum, 30 sweeps | 9 × 27 | 15 × 28 | 834 × 30 | 953 × 30 |
| Jacobi, Chebyshev, 100 sweeps | 10 × 90 | 7 × 86 | 46 × 98 | 1648 × 100 |

- With steps up to 200 fs Jacobi needs 50-100 sweeps on the large system, and fewer sweeps cost many more outer steps. With 20 fs, Jacobi with 10 sweeps is as good or better, but the number of outer steps is 9-20× higher there.
- Time for 2 × hydropentacene, UFF, 200 fs: factor + CG 7 ms, Jacobi CG 18 ms, Chebyshev 100 sweeps 29 ms, momentum 30 sweeps 213 ms.
- In the GPU kernel one work-item owns a whole replica, so dot products are plain loops without synchronization. For one molecule spread over many work-items this would not hold, and the triangular solves would be the larger obstacle.
- Factor with contact diagonal and plain sweeps always converges (eigenvalues of P⁻¹A in (0,2)), without dot products or parameters, but slowly for relative motion of whole large molecules.
- Runs of the nine system/forcefield pairs shared the CPU, so times are approximate; steps and sweeps are exact. All data: `debug/stiff_relax/linear_*.tsv`, `stiff_relax_bench linear [system:Model]`.

## What failed on the way

- *CG stopped early changed P.* First remedy (full step without contacts, then CG) doubled the number of steps. Now the total translation is taken out before the solution.
- *Slow steady motion:* velocity reset alone does not stop motion with F·v ≈ 0. Damping 0.9 added.
- *MMFFsp3 xylitol, 163 evaluations:* pi vector of bent O had a direction without stiffness, line search cut each step ~64×. Added curvature of the unit sphere, positive part of −(n·∇E)(I − n nᵀ): 9 evaluations.
- *FIRE baseline was unfair at first:* `dt_max` = 6 fs is above the stability limit for UFF and ports and gave 2000-20000 steps. Ratios above are with the best `dt_max`.

## Open

- GPU: no external forces (tip), all replicas must be the same system, no parallelism inside one molecule, so a single large molecule belongs to the CPU. `relax_replicas_cpu` has no external forces either.
- Sliding on NaCl is slow: 2 × nonane needs 1200-1300 steps to 1e-4 eV/Å (3 inner steps). Xylitol with MMFFsp3 and charges in the editor needs up to 400 steps with one inner step, 160 with three; same minimum.
- No periodic images in `PairFF`. The neighbor list is built by an O(N²) loop.
- Large steps can end in another local minimum than small ones.
- `data/AtomTypes_MMFFsp3.dat` is a copy of FireCore `tests/tMMFF/epair/Paolos_Data/AtomTypes.dat`; `data/AtomTypes.dat` has other Asp, Ksp, Kpp and no pi electrons for `C_R`.
