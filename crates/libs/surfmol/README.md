---
type: rust-crate
title: surfmol
description: Integration engine — MolWorld orchestrator coordinates Uff/RigidSp3/Raff/NonBonded/SurfaceFolded forcefields, owns DynamicAtoms, runs MD with convergence detection. Supports broad-phase AABB collision culling.
tags: [rust, crate, integration, md, orchestrator, molworld, broad-phase]
timestamp: 2026-09-29
---

# surfmol

Integration engine that ties together `moltopo` (topology + dynamic atom state), `molff` (intra-molecular forcefields), and `surfff` (surface interaction) into a single `MolWorld` orchestrator. This is the glue layer — no physics implementations live here, only coordination.

## Modules

- **`mol_world.rs`** — `MolWorld` struct: owns `DynamicAtoms` (positions, forces, velocities from `moltopo`) and forcefield engines (`Uff`, `RigidSp3FF`, `Option<NonBondedFF>`, `Option<SurfaceFolded>`). Does NOT own positions/forces directly — those live in `DynamicAtoms` (SSOT principle). `BondedFFMode` enum switches between `Uff`, `RigidSp3`, and `Raff` at runtime. `eval_forces` dispatches bonded forces by mode, then evaluates non-bonded and surface if present; returns `(eb, ea, ed, ei, enb, es)` energy components. **`eval_forces_broad(bp)`** — same as `eval_forces` but uses `NonBondedFF::eval_broad` for AABB-culled non-bonded evaluation (identical results, fewer iterations for multi-molecule systems). Surface evaluation borrows PLQH coefficients from `NonBondedFF` rather than duplicating. `run_md` implements the MD loop: evaluate forces → move each atom → check convergence via `v·f < fconv²` → clean velocities if `ff < 0` (numerical instability). `move_atom_md` is `#[inline(always)]` for the hot loop. **`setup_uff_params(&params, &types)`** — fills all four UFF parameter arrays (bonds, angles, dihedrals, inversions) from `.dat` files + UFF formulas; ports FireCore's `assignUFFparams`. **`set_dummy_params()`** — bond-only testing setup (k=100, l0=current length, all other params zero); not physical. See [`/userguide/uff_spff.md`](/userguide/uff_spff.md) for the full pipeline.

- **`relax.rs`** — **Relaxation with large time steps**, the fastest way to a minimum. Stiff bonded terms, colliding atoms and the surface wall are solved implicitly (`molff::stiff_relax`). CPU, one geometry: `w.setup_relax_uff(cfg)`, `_mmff(&el, &load_mmff_params(dir), cfg)` or `_ports(topo, state, cfg)`, then `w.relax(fconv, nmax, &mut |x, f| 0.0)` or `relax_step`; the closure adds external soft forces. Fixed atoms: `w.relaxer.as_mut().unwrap().set_fixed(&fixed)`. CPU threads, many geometries of the same system: then `w.setup_relax_cpu(0)` (0: all threads) and `w.relax_replicas_cpu(&mut apos, fconv, nmax, &mut out)`, repeat the setup after the same changes as for the GPU. GPU, thousands of geometries of the same system (feature `opencl`, NVIDIA): then `w.setup_relax_gpu(nrep)` and `w.relax_replicas(&mut apos, 1e-3, nmax, &mut out)`; no external forces. **The solver copies all parameters: repeat the setup after any change of parameters, `nonbonded`, `surface`, and `setup_relax_gpu` also after `set_fixed`.** Always check `converged`. **Hydrogen-bond model** (P. Nicolini, `molff::pn`) as the whole non-bonded interaction: `w.setup_relax_hbond(BondedFFMode::Uff or ::Mmff, &el, None, &q, &load_mmff_params(dir), &PnParams::load("data/hbond_pn/EpairTypes.dat"), cfg)?` instead of `setup_relax_uff/_mmff`, everything after it is the same; its dummy sites are particles on springs inside the solver, `w.relax_sites()`; `eval_forces` then evaluates this model, `move_atom_md` / `run_md` panic. A planar start can stop at a saddle point (carbonyl lone pairs in MMFFsp3): disturb it. Tests: `tests/relax_hbond_pn.rs`. `BondedFFMode::Mmff` exists only through this solver, `run_md` panics for it. Tests: `cargo test --release -p surfmol --features opencl --test relax_mol_world`. Numbers: [`/notes/reports/2026-12-27_stiff_relax_rust.md`](/notes/reports/2026-12-27_stiff_relax_rust.md).

- **`import.rs`** — `load_topology_from_json`: convenience function that calls `moltopo::export::import_json` then constructs `Uff::from_topology`. Returns `(Uff, Vec<String>)` (engine + element names). **Note:** the returned `Uff` has **zero parameters** — the caller must call `setup_uff_params` with loaded `Params` and assigned UFF types before `eval_forces` will produce physical results. Planned: `load_topology_from_npz` to load from NPZ files (see `molengine/README.md`).

## Design decisions

- **SSOT ownership** — `MolWorld` orchestrates but doesn't own positions/forces. `DynamicAtoms` owns those; each forcefield owns only its parameters. This avoids the monolithic "super-class" anti-pattern.
- **Optional components** — `NonBondedFF` and `SurfaceFolded` are `Option<T>`, enabling gas-phase simulations without surface or non-bonded.
- **Force accumulation in-place** — forces written directly to `dyn_atoms.fapos` slice, no allocation in hot loop.
- **Energy component breakdown** — `eval_forces` returns all 6 components separately for analysis and debugging.
- **Surface-nonbonded coupling** — surface evaluation borrows PLQH from `NonBondedFF` instead of storing a copy.
- **Broad-phase as opt-in** — `eval_forces_broad` takes a `&BroadPhase` reference; the caller (editor) owns the `BroadPhase` and rebuilds it each step. `eval_forces` (O(N²)) remains the default for single-molecule systems.

## What does NOT belong here

- Forcefield implementations → `molff` / `surfff`
- Topology and atom state → `moltopo`
- Rendering → slimgl, `molgui`
- CLI scripting → `molengine`

## See also

- `molff/DESIGN.md` — forcefield data ownership model
- `molengine` — CLI that uses `MolWorld` via Rhai scripts
- `editor` — GUI that uses `MolWorld` for interactive MD relaxation (with broad-phase AABB collision)
- [`/doc/topical_audit/spatial_acceleration.md`](/doc/topical_audit/spatial_acceleration.md) — broad-phase collision cross-implementation map
- [`/userguide/editor.md`](/userguide/editor.md) — end-user guide for the editor
- [`/userguide/uff_spff.md`](/userguide/uff_spff.md) — end-user guide for UFF/SPFF forcefield setup and relaxation
- [`/doc/topical_audit/uff.md`](/doc/topical_audit/uff.md) — UFF cross-implementation map (SurfMol vs FireCore vs SPAMMM)
