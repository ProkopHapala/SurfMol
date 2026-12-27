---
type: work-notes
title: "Smoothing out stiff degrees of freedom: relaxation and free-energy sampling"
description: Physics and equations for removing bond and angle vibrations from relaxation and from free-energy sampling, with a Gauss-Newton matrix that works for ports, MMFFsp3_loc and UFF. Written before any implementation.
tags: [design, relaxation, free-energy, sampling, implicit, mass-matrix, gauss-newton, raff, mmffsp3, uff, jgs2, work-in-progress]
timestamp: 2026-12-27
---

# Smoothing out stiff degrees of freedom: relaxation and free-energy sampling

**Status: proposal for discussion. Nothing is implemented.** Labels: **[M]** measured, **[D]** derived, **[H]** hypothesis, must be tested.
Toy checks of the equations: `scripts/study_smooth_sampling.py`. Solver tests on ports: `scripts/study_jgs2.py`.

## 0. Summary

1. **The idea is physically sound.** Equilibrium probabilities do not depend on masses or on how fast stiff bonds vibrate, so for sampling we may slow these vibrations down or remove them.
2. **One correction to the intuition:** the free energy of stiff modes is not small. It is nearly *constant* between conformations. Only its change matters, and it must be added where the stiffness changes (§2).
3. **Large implicit steps alone sample a wrong ensemble.** With inertia they also cool the soft modes. Without inertia the error has a closed form and can be corrected with a determinant we get almost for free (§3).
4. **A better route for sampling is a modified mass matrix** `M' = M + α h² K`. Stiff modes become heavy, soft modes keep their mass, and the ensemble stays correct without adding any harmonic free energy (§4).
5. **Relaxation and sampling need the same solver:** a sparse factorization of `mass + stiffness`. We can build it once (§5).
6. **It is not limited to ports.** With a Gauss-Newton stiffness matrix it works for MMFFsp3_loc and UFF, with their true energy (§6).
7. **Smoothing does not lower barriers.** The gain is the ratio of time steps. Rare events still need replica exchange or a bias (§7).

## 1. Notation

`x` = all atoms, `q` = soft coordinates (torsions, contacts, rigid-body motion), `s` = stiff ones (bonds, angles, inversions). `U(x)` energy, `β = 1/kT`, `h` time step, `M` true masses.

- `s*(q)` = stiff coordinates at their minimum for given `q`; `U*(q) = U(q, s*(q))`
- `K(q) = ∂²U/∂s²` at `s*`

A coordinate is stiff if its thermal amplitude is small compared with the distance on which `U` changes shape. At 300 K a bond with 30 eV/Å² has an amplitude of `√(kT/K) = 0.03 Å`.

## 2. The free energy of stiff modes

Integrating out harmonic `s` exactly [D]:

```
F(q) = U*(q) + ½ kT ln det K(q) + const            (classical)
F(q) = U*(q) + Σ_i kT ln[ 2 sinh(β ħ ω_i(q)/2) ]   (quantum, ω_i from the TRUE masses)
```

(If `q` is a curvilinear coordinate, the Jacobian of `x → (q,s)` must be added.)

**`U*(q)` is better than rigid bonds and angles.** The stiff coordinates still adapt: angles open when a molecule is strained. Rigid constraints forbid this, and they also sample a different measure, which needs the Fixman correction.

**How large is the harmonic term?** One mode at 300 K [D]:

| Mode [cm⁻¹] | Classical F [meV] | Quantum F [meV] | Change if the frequency rises 1%: classical / quantum [meV] |
|---|---|---|---|
| 3000 (C–H stretch) | 69 | 186 | 0.26 / 1.86 |
| 1500 (bend, C=C) | 51 | 93 | 0.26 / 0.93 |
| 500 | 23 | 29 | 0.26 / 0.37 |
| 50 | −37 | −37 | 0.26 / 0.26 |

- The absolute value is large, but it cancels between conformations.
- The change is usually small, but it adds up over many modes: 100 modes shifted by 1% give 26 meV classically, about 1 kT.
- **Bonds are quantum.** For a C–H stretch `ħω = 14 kT`. Flexible classical MD treats it wrongly, so adding the quantum harmonic term to a smoothed simulation can be *more* accurate than resolving the vibration. This matters most for hydrogen bonds, which shift O–H and N–H frequencies.

**Where the harmonic approximation is not allowed:** sp3 torsions, methyl rotation, contacts, hydrogen bonds, sliding on a surface. These must be sampled.

## 3. What large implicit steps really sample

### 3.1 With inertia: soft modes are cooled too

Implicit Euler with a Langevin thermostat of friction `γ`. For a mode with `hω ≪ 1` and `hγ ≪ 1` [D, M]:

```
T_eff / T  ≈  1 / (1 + h ω²/γ)
```

The scheme has its own friction `hω²`, but no matching noise. Example: a soft mode with a 1 ps period at `h = 20 fs` has `hω² = 0.8 /ps`. With `γ = 1 /ps` it is sampled at 56% of the temperature. **This explains the cooling in our replica benchmark, and it is why this scheme must not be used for sampling.** For relaxation the same friction is welcome.

### 3.2 Without inertia: a known, correctable error

Implicit Brownian step with mobility matrix `B` (free to choose, e.g. `M⁻¹`):

```
x' = argmin_y  1/(2τ) |y − x − √(2kTτ) B^½ ξ|²_{B⁻¹} + U(y)
```

This is exactly the relaxation step of our solver, started from a randomly displaced point. In a harmonic mode with stiffness `k` (`B = 1`) [D, M]:

```
<x²> = (kT/k) · 1/(1 + τk/2)
```

Soft modes (`τk ≪ 1`) are correct, stiff ones are frozen at their minimum. This is the "smoothed dynamics" we want. The frozen modes no longer push `q` towards the softer side, so the sampled free energy is [D]:

```
F_sampled(q) = U*(q) + ½ kT ln det[ K (1 + τK/2)⁻¹ ]
missing part = ½ kT ln det(1 + τK/2)               <- "add the stiff free energy back"
```

In a full simulation, each snapshot therefore gets the weight `w(x) = det(1 + ½ τ B H(x))^(−½)`, with the Hessian `H` of the stiff part. The formula turns stiff modes on smoothly, so no list of stiff and soft coordinates is needed. The determinant is the product of the Cholesky pivots.

Toy test: two wells, stiffness 20 times larger on the right, `τK` from 1.8 to 36 [M]:

| Method | Population right / left |
|---|---|
| exact | 0.273 |
| stiff part ignored (`U*` only) | 1.000 |
| implicit Brownian, simulated | 0.730 ± 0.002 (predicted 0.735) |
| **the same, with weights `w`** | **0.266 ± 0.001** |

The remaining 2.5% is the error of the approximation at this step size.

**Limits:** motion is diffusive, so soft modes move more slowly than with inertia. If `ln w` fluctuates by much more than 1, few snapshots carry all the weight. Then the correction must act as a force instead.

## 4. Preferred route for sampling: heavy stiff modes

### 4.1 Equation

Boltzmann probabilities of positions do not depend on the masses. So choose

```
M' = M + α h² K_hard ,      α = ½
```

and run ordinary Langevin dynamics (BAOAB splitting) with `M'`. A mode with frequency `ω` gets [D]

```
m' = m (1 + α h²ω²) ,    ω'² = ω²/(1 + α h²ω²) < 1/(α h²)   ->   h ω' < √(1/α) = 1.41 < 2
```

It is **stable for any step** as far as `K_hard` is concerned. The step is then limited only by torsions, contacts and nonlinearity.

- A soft mode (1 ps, `h = 20 fs`) becomes 0.8% heavier: practically unchanged.
- A C–H stretch (11 fs period) becomes about 66 times heavier and vibrates with a period of about 90 fs, which the step can follow.
- **High-frequency noise is not deleted but slowed down.** Its entropy is sampled correctly, so no harmonic term has to be added, except the quantum correction `F_quantum − F_classical` with the true masses.
- `K_hard` does not act on translation, so total mass and centre-of-mass motion are unchanged.
- Hydrogen mass repartitioning is the diagonal relative of this idea.

Checks [M]: for a harmonic mode BAOAB with `M'` gives exactly `kT/k`, tested up to `h²ω² = 1000`; with normal masses it is unstable above 4. In the two-well toy it gives 0.2755 ± 0.0011 (exact 0.2726), and only if `M'` covers the largest stiffness that occurs.

### 4.2 Which matrix?

The statement "masses do not matter" holds for a **constant** `M'`. If `M'(x)` changes with conformation, extra terms appear. This leads to two variants:

| | C1: constant matrix | C2: matrix of the current conformation |
|---|---|---|
| `K_hard` | bond Laplacian of projective dynamics | Gauss-Newton matrix (§6), rebuilt at the current geometry |
| Ensemble | exact apart from the usual step-size error [D] | needs `½ kT ln det M'(x)` and momentum terms, or a Metropolis test |
| Size | one N×N matrix, factorized once | 3N×3N, refactorized |
| Weak point | also makes torsion and rotation heavy | complexity |

- **C1 is the simplest correct sampler.** Its weakness is the one found for PD relaxation: the Laplacian treats bending and rotation as if they were stretching. Relative motion of bonded atoms saturates near `√(kT/(α k)) ≈ 0.06 Å` per step for `k = 15 eV/Å²` [D], so larger steps stop helping at some point.
- **C2 leaves torsions free**, as in the relaxation tests. Rotating a fixed matrix with the atoms keeps `det M'` constant, which removes the determinant term but not the momentum terms.
- Choosing `M'` from the current state and simply resampling the velocities is **not** exact. The bias may be small, but it must be measured.

### 4.3 Expected step size [D, estimates]

- **Contacts:** a repulsive core of 5 eV/Å² acting on a CH2 group (14 amu) gives a limit `2/ω ≈ 34 fs`.
- **Curvature:** straight steps stretch bonds by `d²/2l`. This costs 1 kT at about `d = 0.3 Å` for C–H. A methyl hydrogen moves that far in 20 fs.
- A realistic goal is therefore **10–20 fs**, against 4 fs with heavy hydrogens in our benchmark: a gain of 2.5–5× per non-covalent evaluation at best, minus the cost of the solve.

## 5. Relaxation: the main use

One outer step, with `F_soft` from non-covalent forces evaluated once:

```
minimize over x':   1/(2h²) |x' − y|²_M  + E_hard(x') − F_soft·x' ,      y = x + h v (damped)
iterate:            (M/h² + K_GN(x_k)) dx = −gradient(x_k) ,   line search on this objective
```

- Usually a few iterations are enough: 3 at 4 fs, 5–13 at 12 fs, 11–38 at 20 fs, from hot 600 K starts, ports with their full Hessian [M]. PD with an exact solve and momentum needed 27, 45–52 and 121–173.
- The matrix must belong to the current conformation: a stale one failed in a coil at 12 fs [M].
- Stiff contacts (cores of 1–5 eV/Å²) belong in the matrix; the soft well (0.02 eV/Å²) can stay outside [M].
- **The mass term is a trust region.** For large `h` it only controls torsions and rigid-body motion.
- **Momentum:** `K_GN` built from internal coordinates gives no force for translation and rotation at *any* geometry, so one exact solve conserves P and L (lever arms at the old positions) [D]. The momentum fix needed for Jacobi should become unnecessary.
- The outer loop stays inertial: damped MD or FIRE.

The same factorization serves relaxation (`M/h² + K`), sampling (`M + αh²K`) and the weights of §3.2 (`1 + ½τBK`): only the shift differs.

## 6. Other forcefields

### 6.1 Gauss-Newton matrix

Write each stiff term as `E = ½ k r(x)²`. Then

```
K_GN = Σ_terms k ∇r ∇rᵀ            (dropped: k r ∇²r, small near the minimum)
```

It is never indefinite, needs only first derivatives (which the force code already has), and is exact at the minimum of the term. **The forces always come from the true energy**, so an approximate matrix changes the speed and not the result.

**No atomic frames are needed.** JGS2 rotates a precomputed matrix and therefore needs a frame on each atom. If we rebuild at the current geometry, UFF needs none.

### 6.2 Terms

| Term | Energy in our code | Residual `r`, stiffness `k` |
|---|---|---|
| Port | `½ w |D − R p|²` | `D − R p`, `w`; rotation = 3 extra unknowns |
| Bond, MMFFsp3 | `½ k (l−l0)²` | `l − l0`, `k` |
| Bond, UFF | `k (l−l0)²` | `l − l0`, `2k` |
| Angle, MMFFsp3 | `K[1 − cos((θ−θ0)/2)]` | `θ − θ0`, `K/4` |
| Angle, UFF | `K(C0 + C1 cos θ + C2 cos 2θ + C3 cos 3θ)` | `θ − θ0`, second derivative at `θ0`, precomputed |
| Linear angle | `K(1 + cos θ)` | `h_a + h_b` (vector), `K`; avoids `1/sin θ` |
| Pi-sigma, MMFFsp3 | `K (h·n − w)²` | `h·n − w`, `2K`; `n` = 2 extra unknowns |
| Pi-pi, MMFFsp3 | `K(1 − |n·n'|)` | `n ∓ n'`, `K` |
| Inversion, UFF | `K(C0 + C1 cos ω + C2 cos 2ω)` | `ω`, `−K(C1 + 4C2)`, for planar centres |
| Torsion, UFF | `V(1 + d cos nφ)`, `d = ±1` | stiffness `V n² sin²(nφ/2)` for `d = 1`, `V n² cos²(nφ/2)` for `d = −1`: `V n²` at the minimum, zero at the barrier |

**Torsions decide what is soft.** Around sp3 bonds they are soft: leave them out of the matrix. Around conjugated and double bonds they are stiff: include them. The boundary should follow from `h² × stiffness / inertia`, not from atom types.

### 6.3 Structure and cost

| | Ports | MMFFsp3_loc | UFF |
|---|---|---|---|
| Unknowns per node | 6 (position, rotation) | 3, or 5 with pi vector | 3 |
| Coupling | bonded neighbours only | also 1-3 through angles | 1-3; 1-4 for stiff torsions |
| To cut a chain in two, fix | 1 node: 6 numbers | 2 nodes: 6, up to 10 with pi | 2 nodes: 6; 3 nodes with stiff torsions: 9 |

- For chains the cost of elimination grows linearly with length and with the cube of the last row [D]. Saturated MMFFsp3 and UFF should thus cost about as much as ports; conjugated systems cost more.
- Hydrogens are eliminated first. With ports each one couples only to its own node.
- Fused rings and flakes fill in more: 33 numbers per unknown for a 156-atom flake, against 11 for a chain [M].
- **UFF may gain most [H].** Its bonded sweep is the most expensive, so replacing many sweeps by a few solves saves more. The recoil assembly remains in the force, but only once per iteration.

### 6.4 GPU [H]

Elimination along a chain is sequential. Three options: one replica per lane (many small molecules), elimination from the middle of the chain or by nested dissection (large molecules), or the factor as preconditioner refreshed every few steps. Buffers and the elimination order are fixed by topology and allocated once.

## 7. What smoothing cannot do

- **Barriers stay.** A torsion barrier of 0.15 eV is 6 kT at 300 K; the rate still contains `exp(−6)`. The gain in crossings per force evaluation is at most the ratio of steps. Replica exchange or metadynamics must be combined with it, and both work unchanged on top of §4.
- **Kinetics is lost.** Diffusion constants and rates from modified masses have no physical meaning.
- **Non-covalent forces remain** one evaluation per outer step. That is the cost we reduce by taking fewer steps.
- For small molecules with few conformers, a purely static alternative exists: find all minima by fast relaxation and sum `exp(−βF)` with harmonic frequencies. It fails for soft modes, but it is a cheap first estimate and a useful cross-check.

## 8. Test plan (before any OpenCL)

| Step | Test | Pass if |
|---|---|---|
| T1 | `K_GN` for ports, MMFFsp3, UFF against finite differences at the minimum of each term | relative error < 1e-5 |
| T2 | Relaxation of C60H122 and the flake with non-covalent forces, all three forcefields | fewer non-covalent evaluations than PD with 8 iterations and momentum 0.5; same final energies |
| T3 | Butane, C1 at 2–20 fs: torsion distribution, `<K s²>/kT` per bond and angle | equal to a 0.5 fs reference within error bars |
| T4 | The same for hexadecane and xylitol, C1 against C2: independent samples per non-covalent evaluation | clear gain over 4 fs with heavy hydrogens |
| T5 | Implicit Brownian with weights (§3.2) on butane | same distribution; spread of `ln w` reported |
| T6 | GPU time of one factorization and solve against 8 Jacobi sweeps | decides whether to port |

T2 decides about relaxation. T3 is the cheapest test that could prove §4 wrong.

## 9. Open questions

1. Is a quantum correction for stiff modes wanted, or only the classical ensemble?
2. Which free energies are the target: conformers, adsorption on a surface, or manipulation paths? Paths need a bias along a coordinate.
3. Start sampling with C1 (simple, exact, perhaps slower)? This is my recommendation.

## 10. Literature

Found by a quick search; abstracts and summaries only, papers not read in full. Novelty is therefore **not** claimed.

- Implicit Euler with Langevin noise for molecules: Peskin & Schlick, *Commun. Pure Appl. Math.* (1989); Peskin, *ibid.* 43, 599 (1990). They choose a cutoff frequency related to `kT/ħ` to mimic quantum freezing of fast modes (one abstract prints `kT/h`; check).
- Mass matrix for sampling: Bennett, *J. Comput. Phys.* 19, 267 (1975), 5–10× on a polymer chain; Tsuchida, [arXiv:1009.4087](https://arxiv.org/abs/1009.4087), Hessian-based, correct ensemble if `det M'` is constant.
- Mass-matrix penalization, between flexible and rigid: [arXiv:0805.1092](https://arxiv.org/abs/0805.1092), [arXiv:0905.4737](https://arxiv.org/abs/0905.4737). **Closest to §4; read before implementing.**
- Preconditioned sampling: [arXiv:1612.05435](https://arxiv.org/abs/1612.05435) reports that speed-ups for molecular systems were rare. A warning for §4.
- Rigid against stiff: [arXiv:1105.0374](https://arxiv.org/abs/1105.0374); a recent correction to Fixman's stiff limit, [arXiv:2403.13185](https://arxiv.org/abs/2403.13185).
- JGS2: [arXiv:2506.06494](https://arxiv.org/abs/2506.06494).
