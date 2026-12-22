---
type: report
title: "Replica benchmark: where does the hard/soft split pay off?"
description: End-to-end f32 GPU test of ports + contacts + Coulomb on six realistic systems at GPU saturation. Compares explicit MD, projective-dynamics iterations and small substeps for relaxation and free dynamics.
tags: [gpu, opencl, raff, benchmark, projective-dynamics, xpbd, small-steps, respa, hmr, fire, multi-replica, gtx1650]
timestamp: 2026-12-22
---

# Replica benchmark: where does the hard/soft split pay off?

Kernel `opencl/raff_replica.cl` (experimental, not wired), driver `scripts/bench_replica_md.py`, tables `debug/bench_replica_md/`. GTX 1650, f32. One replica = one workgroup, everything in local memory (case 1 of the design document).

## Setup

| System | Atoms | Nodes | Molecules | Workgroup |
|---|---|---|---|---|
| xylitol | 22 | 10 | 1 | 32 |
| guanine–cytosine pair | 29 | 17 | 2 | 32 |
| hexadecane C16H34 | 50 | 16 | 1 | 64 |
| 2 crossed nonanes | 58 | 18 | 2 | 64 |
| 4 xylitols | 88 | 40 | 4 | 96 |
| 2 crossed hydropentacenes | 116 | 44 | 2 | 128 |

- Bonds and angles: ports with exact rotation (FOAM), 30 eV/Å² per bond, i.e. C–H period about 11 fs. **The earlier CPU tests used 200 eV/Å², which is unrealistically stiff.**
- Non-covalent, all pairs without 1-2 and 1-3: well with spring and quartic tail (design §4.3.1), repulsive core spring below 0.8 R0, damped Coulomb. R and E0 from `data/ElementTypes.dat`, charges from rough bond increments.
- Forces agree with an independent f64 numpy reference to 1.3e-5 eV/Å, energies to 1e-5 eV. No register spill.

Schemes, all with `n` inner port sweeps per one non-covalent evaluation, outer step `H`:

| Scheme | Inner loop |
|---|---|
| explicit | `n` leapfrog substeps `H/n`; `n = 1` is plain MD |
| iterations | one implicit step, `n` Jacobi iterations (projective dynamics) |
| small steps | `n` substeps `H/n` with one Jacobi iteration each (Macklin 2019) |

## 1. Saturation

Million atom·outer-steps per second (small steps, n = 4):

| Replicas | 14 | 56 | 112 | 224 | 896 | 7168 |
|---|---|---|---|---|---|---|
| xylitol | 29 | 110 | 177 | 227 | 222 | 233 |
| C16H34 | 39 | 140 | 206 | 197 | 202 | 215 |
| 4 xylitols | 45 | 139 | 132 | 136 | 146 | 162 |
| 2 pentacenes | 47 | 130 | 123 | 122 | 125 | 126 |

About 80% of the peak is reached with 4–7 thousand work-items. All timings below use at least 7 thousand (dynamics) or 14 thousand (relaxation).

## 2. Cost: non-covalent forces are the bottleneck

ns per atom at saturation. `n* = soft/hard` is the number of port sweeps that cost as much as one non-covalent evaluation.

| System | Non-covalent | Port sweep | **n\*** | Momentum fix |
|---|---|---|---|---|
| xylitol (22) | 2.2 | 0.77 | **2.8** | 0.4 |
| G–C (29) | 2.2 | 0.40 | **5.6** | 0.5 |
| C16H34 (50) | 2.2 | 0.34 | **6.5** | 0.6 |
| 2 nonanes (58) | 2.7 | 0.39 | **6.9** | 1.1 |
| 4 xylitols (88) | 3.8 | 0.50 | **7.6** | 0.8 |
| 2 pentacenes (116) | 4.7 | 0.27 | **17.7** | 1.0 |

This is the cheapest possible non-covalent part: no global memory, no periodic images, no surface. In cases 2 and 3 `n*` should be larger [hypothesis].

## 3. Relaxation from 600 K snapshots

GPU time per replica [µs] until 90% of replicas have max|F| < 0.01 eV/Å. Best `n`, `H` and damping of a scan; `H` in fs.

| System | MDdamp | explicit substeps | **iterations** | small steps | iterations + FIRE | Gain over MDdamp |
|---|---|---|---|---|---|---|
| xylitol | 25.9 | 17.4 | **13.7** (n=4, H=12) | 17.9 | 13.7 | 1.9× |
| G–C | 14.5 | 7.2 | **5.2** (n=2, H=20) | 5.8 | 8.3 | 2.8× |
| C16H34 | 80 | 38 | **29** (n=8, H=20) | 32 | 29 | 2.8× |
| 2 nonanes | 201 | 116 | **44** (n=8, H=20) | 50 | 70 | 4.5× |
| 4 xylitols | 2170 | not converged | **437** (n=8, H=12) | 996 | 861 | 5.0× |
| 2 pentacenes | 309 | 91 | **63** (n=8, H=20) | 80 | 71 | 4.9× |

1. **The split pays off in every system, and more in larger ones.** The best `n` grows with `n*`: 2–4 for small molecules, 8 for larger ones. 8 was the largest value tried.
2. **For relaxation, iterations beat small steps**, by 1.1–2.3×. The paper's claim concerns dynamics, where implicit damping is an error. In relaxation damping is welcome and a larger `H` moves soft modes faster.
3. **Plain FIRE is slow here**: 2–10× slower than MDdamp to 0.05 eV/Å. An independent f64 implementation needs the same number of steps, so it is not a bug. Probable reason: stiff bond vibrations trigger the velocity reset before soft modes move [hypothesis].
4. **FIRE around the PD iterations works well** and has no damping time to tune.
5. Cores in the inner loop did not help at `H ≤ 20 fs`.

Quality of the result (224 replicas, 24 ps): all schemes reach the same mean energy within 1–2 standard errors, except small steps on 4 xylitols, which were not fully converged. With the momentum fix the centre of mass moves at most 5e-3 Å with iterations, without it up to 0.21 Å.

## 4. Free dynamics, 300 K, 4 ps, no thermostat

| Scheme | n | H / h [fs] | Hydrogen mass | Stable | Drift [kT/dof/ps] | Speed vs 1 fs |
|---|---|---|---|---|---|---|
| explicit | 1 | 1 / 1 | 1 | all | ≤ 1.4e-3 | 1× |
| explicit | 1 | 2 / 2 | 1 | all | ≤ 1.4e-2 | 2× |
| explicit + impulse | 4 | 4 / 1 | 1 | all | ≤ 8e-3 | 2.4–3.7× |
| explicit + impulse | 4 | 6 / 1.5 | 1 | fails in most | – | – |
| **explicit + impulse** | **2** | **4 / 2** | **3** | **all** | **≤ 1e-2** | **3.3–4.1×** |
| explicit + impulse | 2 | 6 / 3 | 3 | all | ≤ 2.5e-2 | 4.8–6.1× |
| iterations, small steps | any | 1–4 | 1 | yes | **loses most kinetic energy within 4 ps** | – |

1. **For dynamics, explicit substeps win.** The soft force must be one impulse per outer step (r-RESPA). Holding it constant over the substeps acts as negative friction: every molecule heated up and most exploded within 2 ps.
2. **The limit is resonance:** failure at H = 6–8 fs, near half of the C–H period (5.5 fs). Heavier hydrogens (3 amu, total mass unchanged) move the limit to 6–8 fs.
3. **Implicit schemes are too dissipative for free dynamics.** After 4 ps the temperature fell from 300 K to 10–100 K. Small substeps lose less than iterations, as the paper says, but at h = 0.25 fs it is still not acceptable. Two runs with one iteration at 1 fs (G–C, 4 xylitols) slowly gained energy instead; cause not investigated.
4. **f32 limits small steps.** They update velocity as `(x_new − x_old)/h`, so rounding grows as `h` shrinks: momentum errors up to 0.6 of thermal momentum, centre-of-mass shifts up to 0.15 Å. Solving for the increment instead of the position should help [hypothesis].

## 5. Potential: a repulsive core is required

The agreed well (spring + tail) is far too soft inside: its curvature is about 0.02 eV/Å², a thousand times below a bond. With charges switched on, opposite charges fall into each other: closest pairs 0.03–0.10 R0 in xylitol. An extra one-sided spring below `0.8 R0` with `k = 240 E0/Å²` (Lennard-Jones curvature there) prevents it. It is fixed and precomputed like the rest.

## Limits of this benchmark

- Only case 1. No surface, no neighbor lists, no ghosts.
- The `H` and damping grids are coarse, and explicit MD was limited to 2.5 fs. Times are GPU time only, without host launches. Relaxation progress was sampled every 100 fs, so entries of a few outer steps are rough.
- Kinetic temperature is overestimated for h ≥ 2 fs, because leapfrog velocities are staggered.
- No comparison with a real SHAKE/LINCS code, no thermostat.
- Port stiffness gives the same constant to stretching and bending, so bending is too stiff compared with a fitted forcefield.
