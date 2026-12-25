---
type: rust-app
title: editor
description: Interactive molecular editor and on-surface MD simulator — slimgl window, widgets and drawing, Kekule hex-grid editing, real-time relaxation with UFF / RigidSp3 / RAFF + nonbonded + NaCl surface, mouse-drag atom picking.
tags: [rust, app, gui, slimgl, editor, md, surface, raff, rigid-atom, port-based]
timestamp: 2026-12-25
---

# editor

Interactive molecular editor and physics simulator for molecules on surfaces. Combines structure editing (Kekule hex-grid), real-time MD relaxation (UFF / RigidSp3 / RAFF + nonbonded + NaCl surface), and visualization (impostor spheres, bond lines, port lines, surface potential map) in a single slimgl application.

## What it does

- **Load molecules** from XYZ files (CLI arg or default `data/xyz/benzene.xyz`), build topology via `Builder::from_positions_and_radii`, assign UFF types, set up nonbonded FF and NaCl surface.
- **Edit structures** via Kekule hex-grid editor: paint/toggle hex rings, draw atoms, generate graphene nanoribbons with passivation, auto H-cap, then "Bake to Sim" to convert builder state to a simulation world.
- **Relax structures** with real-time MD: three forcefield modes (`F` key cycles Uff → RigidSp3 → Raff). UFF/RigidSp3 uses velocity Verlet with force clamping, damping, spring-based atom dragging, "zero velocity on opposition" heuristic. RAFF uses symplectic Euler with adiabatic rotation solving, port-spring forces, non-bonded LJ+Coulomb, and the same stopping criterion.
- **RAFF mode** (`--raff` flag): starts in simulation mode (not Kekule editor), shows ports, enables non-bonded, disables surface. Builds `RaffTopology` from world topology on init. `do_raff_step()` dispatches to the selected solver (ForceMD/InertialReset/FIRE/PBD/XPBD/Projective), applies spring drag, 2D constraint, pinning, and syncs positions back to world. All 6 solver modes are selectable from GUI and CLI.
- **2D constraint** (`--2d` flag): flattens all atoms to z=0 plane, zeros z-component of forces/torques, clamps z-position and z-velocity. Only rotation around z-axis allowed. For testing RAFF in a 2D plane.
- **Visualize** atoms as impostor spheres (adjustable size via `--atom-scale` or GUI slider), bonds as lines, ports as orange lines from atom center to rotated port tip (synced with RAFF quaternions), surface potential as a colored textured quad (blue-white-red diverging colormap), with axes, crosshairs, and selection rings.
- **Interact** via trackball camera (right drag rotates, Shift+left or middle drag pans, wheel zooms), ray-sphere atom picking (`PICK_RAY_R = 0.5` Å), atom pinning, spring dragging (click picks an atom, which is then pulled to the mouse until it is unpicked).

## Key algorithms

- **Ray-sphere picking** (`App::pick`): nearest hit of `slimgl::view3d::ray_sphere`.
- **Spring dragging** (`molgui::gui::view::spring_ray`): projects atom position onto mouse ray, applies perpendicular spring force `-dp_perp * k` to drag atom along ray. Ported from FireCore `MolWorld_sp3.h:1505` (`getForceSpringRay`). Force is perpendicular to the ray (screen-plane constraint), free along depth.
- **MD relaxation loop** (`do_relax_step`): runs `per_frame` iterations, evaluates all forcefields, applies spring force to selected atom, zeros velocities if `Σ dot(v,f) < 0` (energy overshoot / stopping criterion), applies damping, moves unpinned atoms.
- **RAFF relaxation loop** (`do_raff_step`): runs `per_frame` iterations — dispatches to the selected solver (`step_force_md` / `step_inertial_reset` / `step_fire` / `step_position_based`) which evaluates forces + integrates internally → apply spring drag (post-step nudge) → apply pinning (restore pinned positions) → 2D clamp (z=0, z-vel=0) → eval port forces for energy display → sync positions to world for rendering. The solver mode is selected via `RaffSolverMode` enum (ForceMD/InertialReset/FIRE/PBD/XPBD/Projective), set from GUI dropdown or `--raff-solver` CLI flag. Position-based modes set `cfg.dyn_mode = Xpbd` + `cfg.pos_solver` from the mode. FIRE lazily initializes a `FireState` (adaptive dt/alpha).
- **Port rendering sync**: in RAFF mode, ports are drawn from `topo.port_tip(state, i, s)` which applies `state.quat[i]` — the actual rotated port arm from the physics solver. In RigidSp3 mode, ports use fixed geometry from `world.rigid_sp3.get_port_tip()`.
- **Surface potential map** (`rebuild_surface_cache`): samples `surf.eval_atom` with a unit charge probe at the texel centres of a 256×256 grid aligned to the lattice parallelogram; a `slimgl::Field` colours it blue-white-red in the range ±1 eV.
- **Builder-to-Sim pipeline** ("Bake to Sim"): `cleanup_dead` → `bake` → `MolWorld::from_topology` → rebuild neighbor lists → reassign UFF types → rebuild nonbonded FF with REQ → UFF parameters from atom types (`set_uff_params`, which calls `MolWorld::setup_uff_params`, also used at start) → rebuild surface. The cluster ranges of the broad phase and the RAFF state belong to the old atoms and are dropped, so all pairs are evaluated after a bake. If `.dat` files are missing, the start falls back to bond-only dummy params (k=100, l0=current length). See [`/userguide/uff_spff.md`](/userguide/uff_spff.md).
- **Broad-phase AABB collision** (`--nmols N`): when multiple molecules are loaded, a `BroadPhase` struct (`molff::nonbonded::BroadPhase`) holds per-cluster AABBs and a cutoff. Each relaxation step rebuilds AABBs from current positions, then `eval_broad` / `eval_nonbonded_broad` only evaluates atom pairs whose cluster AABBs overlap (expanded by `rcut`). This produces identical forces/energy as the O(N²) all-pairs path (verified by parity tests in `tests/test_broad_phase.rs`). AABBs are visualized with `--show-aabb` (green = tight, red = expanded by rcut). Design: `notes/designs/cluster_aabb_collision.md`.

## Binaries

- **`editor`** (`src/main.rs`) — the main molecular editor described above.
- **`rarff2d_view`** (`src/bin/rarff2d_view.rs`) — interactive 2D rod-free reactive-FF sandbox; Rhai scenes (`data/scenes/rarff2d_*.rhai`), drag atoms, live probe-potential E-map. Run: `cargo run --release -p editor --bin rarff2d_view [--scene file.rhai]`
- **`raff3d_view`** (`src/bin/raff3d_view.rs`) — interactive 3D reactive-RAFF sandbox on quaternion rigid atoms (`raff_reactive`): emergent bonds (no bond list), Rhai scenes `data/scenes/raff3d_*.rhai` (`atom/pinned/random/box/grid/field/a/b`), LMB spring-drag (ray-sphere pick, k=30 perpendicular-to-ray spring), z-slice probe-energy field map, port ticks, emerged-bond lines, grid-domain wireframe + PIC grid-cell viz (faint all + blue occupied + amber forward-stencil of selected atom), selected-atom rcut interaction lines (cyan=bonding/red=repulsive), box wireframe, live a/b/pex_m/dt/cdamp sliders, `use_cij` toggle. Keys: Space run, R reload, A add sp3 atom, B/T/F/G toggles. Run: `cargo run --release -p editor --bin raff3d_view [--scene data/scenes/raff3d_methane.rhai]`

`src/scenes.rs` holds what the two viewers share: list of scenes, random numbers, colour of an atom by its energy.

## CLI arguments

- `--run` — start in simulation mode with the relaxation running
- `--shot out.png --frames N --size WxH` — run hidden for N frames, save the picture, print the energies and end (all binaries)
- `--raff` — start in RAFF mode (simulation, not Kekule editor; show ports; enable non-bonded; disable surface; damping=0.1, per_frame=20)
- `--raff-solver MODE` — RAFF solver: `forcemd` (default) / `inertial` / `fire` / `pbd` / `xpbd` / `projective`
- `--raff-orient MODE` — RAFF orientation: `adiabatic` (default) / `dynamic`
- `--raff-iters N` — inner iterations for position-based solvers (default 4)
- `--raff-pd-inertia` / `--raff-no-pd-inertia` — enable/disable PD outer-loop inertia (default: on)
- `--raff-vel-reset` / `--raff-no-vel-reset` — enable/disable velocity reset on v·F<0 (default: on)
- `--raff-hb M` — heavy-ball momentum for inner Jacobi (default 0.0 = disabled; 0.5–0.75 typical)
- `--box` — enable harmonic box constraint (soft AABB confinement)
- `--box-min x,y,z` — box min corner (default `-10,-10,0`, comma-separated)
- `--box-max x,y,z` — box max corner (default `10,10,10`, comma-separated)
- `--box-k K` — box spring constant in eV/Å² (default 50.0)
- `--2d` — flatten atoms to z=0 plane, constrain forces/velocities/positions to 2D
- `--atom-scale S` — atom render size multiplier (default 0.25, range 0.05–0.5; also adjustable via GUI slider)
- `--nmols N` — number of molecule copies to spawn (default 2). Each molecule is its own cluster for broad-phase AABB collision.
- `--layout L` — molecule placement strategy: `lattice` (default, grid with tight touching AABBs + collision margin) or `random` (non-overlapping random placement)
- `--show-aabb` — render cluster bounding boxes (green = tight AABB, red = expanded by rcut for overlap test)
- `--spacing S` — extra spacing between molecules (default 12.0, used by lattice layout)
- `--group-size N` — group size for replicated copies
- `--perFrame N` — MD iterations per render frame (default 100, or 20 with `--raff`)
- `--dt T` — MD timestep (default 0.02)
- Positional: path to XYZ file (default `data/xyz/benzene.xyz`)

## Keyboard shortcuts

`H` help · `SPACE` run/stop relaxation · `B` bonds · `S` surface · `T` ports · `K` labels · `D` debug cursor · `A` toggle AABB bounding boxes · `P` pin · `C` reset camera · `L` cycle label mode · `E` toggle editor · `F` cycle bonded FF (Uff→RigidSp3→Raff) · `1-4` edit modes · `N` nonbonded · `M` surface · `[` `]` adjust pick_k · `-` `=` adjust per_frame · `ESC` deselect

## GUI panels

Panels are docked; they can be pulled out by the title and scroll if they are too high.

- **Settings** (right): picked atom (element, position, RvdW, pin status), Physics (iters/frame, dt, damping, zero-V-on-opposition), Display (atom size slider, label mode, bonded FF mode), RAFF Settings (solver mode dropdown, orient mode, non-bonded toggle, 2D plane, PD Options sub-panel for position-based solvers: inner iters, PD inertia, vel reset, heavy-ball momentum + ramp iters, non-bonded params, box constraint with k_box + min/max corners, live energy display E_port/E_nb/E_tot).
- **SurfMol** (left): energies, state of the relaxation; in edit mode the Kekule editor (edit mode, atom type, ribbon generator, bake/export buttons); help with shortcuts and CLI flags.

## Caveats (gotchas)

- **Editor plane = surface plane** (z=0): in edit mode lines are drawn over everything and the surface map leaves the depth buffer alone, otherwise parts of the molecule disappear in the surface.
- **Port rendering in RAFF mode**: ports must be drawn from `topo.port_tip(state, i, s)` (applies `state.quat[i]`), NOT from `world.rigid_sp3.get_port_tip()` (fixed geometry). The fixed-geometry path is only correct for `RigidSp3` mode.
- **Stopping criterion**: `zero_v_on_opposition` zeros all velocities when `Σ dot(v_i, f_i) < 0`. Without this, the molecule oscillates forever at zero damping. Applied in both `do_relax_step` (UFF/RigidSp3) and `do_raff_step` (RAFF).
- **RAFF default damping**: `--raff` sets damping=0.1 (cdamp=0.9) and per_frame=20 for stable relaxation. Without damping, the molecule wiggles violently.

## Dependencies

- `slimgl` (window, input, widgets, camera, drawing)
- `molgui` (kekule editor, mouse and picking glue, probe-energy map)
- `surfmol` (MolWorld orchestrator)
- `molff` (UFF, NonBondedFF, RigidSp3FF, **raff**)
- `surfff` (NaCl surface)
- `moltopo` (Builder, Params, XYZ)
- `numcore` (math)

## See also

- **[`/userguide/editor.md`](/userguide/editor.md)** — end-user guide with CLI examples, GUI controls, and molecule walkthroughs
- **[`/userguide/raff.md`](/userguide/raff.md)** — RAFF solver modes end-user guide (ForceMD/FIRE/PBD/XPBD/Projective, box constraint, theory)
- **[`/userguide/uff_spff.md`](/userguide/uff_spff.md)** — UFF/SPFF forcefield setup, parameters, and relaxation guide
- [`/doc/topical_audit/uff.md`](/doc/topical_audit/uff.md) — UFF cross-implementation map (SurfMol vs FireCore vs SPAMMM)
- [`/doc/topical_audit/raff.md`](/doc/topical_audit/raff.md) — RAFF cross-implementation map
- [`/doc/topical_audit/spatial_acceleration.md`](/doc/topical_audit/spatial_acceleration.md) — AABB/broad-phase collision cross-implementation map
- [`/notes/designs/cluster_aabb_collision.md`](/notes/designs/cluster_aabb_collision.md) — broad-phase AABB collision design document
- [`/notes/tasks/2026-08-28_roadmap_port_based_rigid_ff.md`](/notes/tasks/2026-08-28_roadmap_port_based_rigid_ff.md) — RAFF phased plan with checkboxes
- `molbrowser` — gallery browser using the same rendering stack
- `molgui` — reusable GUI components
- `surfmol` — MolWorld orchestration
