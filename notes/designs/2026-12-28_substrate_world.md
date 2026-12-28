---
type: work-notes
title: "Molecules on metal and NaCl surfaces: inventory and design"
description: What exists for substrates in SurfMol and slimgl, what the HTML prototypes in doc/MolecularWorld add, and a plan with one crystal shared by physics and drawing.
tags: [design, surface, substrate, nacl, fcc, slimgl, raymarching, work-in-progress]
timestamp: 2026-12-28
---

# Molecules on metal and NaCl surfaces

**Status, all unverified by the user:** drawing (step 5) is in the local clone `~/git/slimgl`, branch `crystal-ssao`, not committed. The fitted NaCl(100) potential of SPAMMM is in SurfMol, see §7, not committed. Metals: no potential found yet.
**Decided by the user (2026-12-28):** the surface is **rigid and its potential folded**, for speed. This replaces §3.2 (sum over atoms at run time, editable crystals) and steps 1-4 and 6 below. The old model surface and `make_plqs` are not repaired. slimgl gets ambient occlusion from the depth picture, and rays jump over free space with one level, no full BVH. Details and new timings: slimgl `DESIGN.md` 5.15; §4 below describes the older prototype, whose shadow line and dark arcs are fixed.
Labels: **[M]** measured, **[D]** derived by hand, **[H]** assumption, to be tested.
Pictures and prototype patch: `debug/substrate_spike/`.

## 0. Summary

1. **One new thing is missing: the crystal itself.** Today the surface is only a potential (`SurfaceFolded`), without atoms. A `Crystal` in `surfff` would hold which site is occupied by what. Physics and drawing both derive from it.
2. **Balls need no new renderer.** slimgl's `GraphView` draws 228,000 substrate atoms in 0.26 ms; walking rays through cells takes 1.9 ms for the same picture [M].
3. **The ray walk is worth porting for what balls cannot do:** the smooth, melted metal surface, and shadows on it. One shader serves fcc and NaCl.
4. **The present NaCl surface must be corrected first.** It binds a carbon atom by 1.6 meV at 0.88 Å above the ions [M]. A good picture of that would be misleading.
5. **No side paths:** no new crate or app, no second editor. New code goes into `surfff`, `molgui` and one file of slimgl.

## 1. Inventory

| Need | Exists | Gap |
|---|---|---|
| Balls, sticks, exact depth | slimgl `GraphView`, used by the editor | none |
| Ray marching mixed with other solids | slimgl `March`: distance function in a box | every step looks at everything, no cells to skip |
| Metal, plastic look | slimgl `Material` | no shadows, no darkening of cavities (in its ToDo) |
| Integer textures | - | one format constant, `R32UI` |
| Surface potential, CPU | `surfff::SurfaceFolded`: cos(x) cos(y) exp(-kz) | coefficients not derived from atoms, see §2 |
| The same on GPU | `oclff::StiffOcl` takes any `SurfaceFolded` with one type | none for a perfect surface |
| Large implicit steps | trait `SiteFF` (energy, force, curvature of one atom) | none: a new potential plugs in here |
| Orchestration | `MolWorld.surface: Option<SurfaceFolded>` | knows nothing about atoms |
| Slabs with steps and vacancies | FireCore `common_resources/xyz/NaCl_*`, some in `data/xyz` | use as parity references (charges ±0.7) |
| Na, Cl parameters | `data/ElementTypes.dat` | **Cu, Ag, Au are missing** |

**What the HTML prototypes contribute.** (a) Ray walk through Voronoi cells, one integer per cell with occupied neighbours. (b) Smooth union as a 3-norm of compact kernels. (c) Blocks of atoms that sleep and wake.
**What must not be copied.** Its forces are in arbitrary units (K = 1, m = 1), atoms cannot leave their sites, displacement is clamped at 0.27, and all elements are mechanically equal. It is an illustration, not a forcefield.

## 2. Problems of the present NaCl surface

Measured with the real code and the constants of the editor, neutral atom:

| atom | R0 [Å] | depth [meV] | height above ions [Å] | Na/Cl difference |
|---|---|---|---|---|
| C_R | 1.93 | 1.62 | 0.88 | 0 |
| O_2 | 1.75 | 1.41 | 1.47 | 0 |
| H_ | 1.44 | 1.31 | 2.50 | 0 |

Larger atoms sit *lower*, which is the wrong way round. Causes, `NonBondedFF::make_plqs` and `SurfaceFolded::req2plq`:
1. **Sign:** they use exp(-αR). A Morse term exp(-α(r-R)) needs exp(+αR).
2. **Square root taken twice:** `reqs[1]` already is sqrt(E) (from `get_reqh`), then `req[1].sqrt()` again. FireCore `Forces.h:REQ2PLQ` uses `e*REQ.y`.
3. **Different exponents:** atoms use α = 2.0, the surface decays with 0.6 and 1.2. The factor 40 in `setup_nacl_surface` hides this.
4. **Electrostatics decays too slowly.** A periodic charge pattern must obey Laplace's equation, so the decay is fixed by the lattice: k = 2π√2/a = 1.57 /Å, not 0.3 [D]. For ions ±1 the leading term is

       V = 28.4 V · cos(2πx/a) cos(2πy/a) exp(-1.57 z)      a = 5.66 Å

   | z [Å] | correct, ±1 [V] | editor [V] |
   |---|---|---|
   | 3 | 0.256 | 0.407 |
   | 4 | 0.053 | 0.301 |
   | 6 | 0.0023 | 0.165 |

Existing tests pass because they check mathematics (derivatives, CPU against GPU), not physics. Correcting this **changes every result on NaCl**.

## 3. Design

```
surfff::Crystal  (which atom sits on which site: the only truth)
   ├── perfect terrace ──> SurfaceFolded (fitted)  ──> MolWorld, StiffOcl       unchanged paths
   ├── edited (step, vacancy, adatom) ──> sum over lattice sites near each atom ──> MolWorld, SiteFF
   └── molgui: list of visible atoms ──> GraphView  (balls)
               occupancy ─────────────> slimgl::Cells (smooth metal)
```

### 3.1 `surfff::Crystal` (new file `crates/libs/surfff/src/crystal.rs`)
Three lattice vectors, origin, size, one byte per site (0 = empty, else kind); per kind: element, R, sqrt(E), Q. Constructors for NaCl(100), fcc(111), fcc(100); `set(site, kind)`; conversion between position and site. Depends only on `numtypes`, no graphics.

### 3.2 Forces: two evaluators, never both
- **Reference:** each atom sums Morse and Coulomb over sites within the cutoff. The lattice gives the sites, no neighbour search. At 8 Å there are at most about 90 copper atoms per atom [D]. Works with any defect.
- **Fast:** `SurfaceFolded` with coefficients **fitted to the reference**. Only for a perfect terrace. An edited crystal with the folded potential or the GPU solver must panic, not silently ignore the defect.
- Rejected: folded potential plus or minus single atoms. An atom sinking into a vacancy would feel the difference of two huge numbers.
- **Limit of the folded basis [D]:** it has only cosines. That is exact in form for NaCl(100). For fcc(111) a rectangular cell d x √3d represents the top layer, but telling fcc from hcp hollows needs a sine term, also in the OpenCL kernel.
- **Coulomb with a cutoff [H]:** needs a damped, shifted sum. Gate: agreement with the formula in §2 on a terrace.
- Not covered: image charge in metals. It does not split into independent atoms, so it needs a term of its own.

### 3.3 Drawing
- **Balls:** a second `GraphView` in the editor, only sites with an empty neighbour. Uploaded after an edit, not per frame.
- **Smooth:** `slimgl::Cells`, generalised from the HTML shader. The faces of the Voronoi cell are *data* (3 pairs for NaCl, 6 for fcc, 7 at most for any Bravais lattice). It knows balls and colours, not atoms, as slimgl's rules demand.
- **Conditions for an exact picture:** the reach of a ball must stay below the distance to the first site not in the list: 1.633 h for fcc (18 neighbours), 1.5 h for cubic (26 neighbours), h = a/2. `Cells::new` must check this.
- Molecules stay in `GraphView`; both write true depth. No BVH is needed for drawing.

### 3.4 Moving substrate (later)
Displacements per site, sleeping blocks as in the prototype, but with real units and the reaction force of the molecule. Needs a bonded model for each material, so it is separate from the steps above.

## 4. Prototype of `Cells` [M]

RTX 3090, 1200x800, median GPU time in ms. **The card was 80-96 % busy with other work**, so treat these as rough.

| | 5,324 atoms | 227,588 atoms |
|---|---|---|
| `GraphView`, soft edges off / on | 0.14 / 0.16 | 0.26 / 0.42 |
| cell walk, balls | 1.1 | 1.9 |
| cell walk, balls + shadows | 1.8 | 2.8 |
| cell walk, smooth + shadows | 2.5 (with PTCDA) | 4.5 |

The cost of `GraphView` grows with atoms, that of the walk with pixels. The walk should win for balls only beyond roughly a million atoms [H].

**Depth against `GraphView`**, 24 views each, half in perspective. Copper: 11.3 million pixels, 21 hit by only one method, 631 show another ball. NaCl: 11.6 million, 12 and 557. Elsewhere at most 0.02 Å apart (checked in the orthographic views).

**Known defects, to fix in the real version:** hard line where the light ends on balls (`lit` needs the shadow as an argument); dark arcs in the smooth picture (cavity darkening probably samples outside of the collected cell); does not work inside `Layers`; no soft outlines, use `Edges`.

## 5. Steps, each useful alone

| # | What | Where | Proof |
|---|---|---|---|
| 1 | `Crystal`; editor shows real Na, Cl or metal atoms as balls | `surfff`, `molgui`, editor | sites equal to FireCore `NaCl_*` files; picture |
| 2 | Correct coefficients (§2); reference sum | `surfff`, `make_plqs` | forces against finite differences; Coulomb against §2; FireCore |
| 3 | `SurfaceFolded` fitted from `Crystal`; replaces hand-made constants | `surfff`, `MolWorld` | fit error over height and sites; CPU against GPU |
| 4 | Editing: add, dig; steps and vacancies felt by molecules | `MolWorld`, `SiteFF`, editor | FireCore step and vacancy slabs |
| 5 | Smooth metal: `Cells` | slimgl, `molgui` | depth check above, added to slimgl `tests/checks.rs` |
| 6 | Moving substrate | later design | energy conservation, wave speed |

`setup_nacl_surface` keeps its signature until step 3 is accepted, since molengine scripts and tests call it.
State 2026-12-28: the editor draws the fitted NaCl(100) with `Cells`, shadow of the molecule and `Occlusion` (`ion_cells` in the editor). Pinned slimgl moved from 4ddbc01 to 6220bf7; pictures of the other modes (model surface, RAFF, Kekule editor) did not change. Metals and editing of the surface are not started.

## 6. Decisions needed

1. ~~Where are the fitted parameters?~~ SPAMMM, §7.
2. Metals: which one, and which potential to fold (none found in SPAMMM or FireCore)?
3. ~~Rigid substrate first?~~ Yes.
4. ~~Who commits to slimgl?~~ Merged into its main (6220bf7); SurfMol is pinned to it.
5. Ions of NaCl: charges ±1 and UFF radii (as fitted), or ±0.7 as in the FireCore slabs?
6. Use the empty 4th channel of the folded NaCl for short-range repulsion from Na? By the DFT fits this matters more than a hydrogen bond or Fukui term: `notes/reports/2026-12-28_fukui_nacl.md`.

## 7. Fitted NaCl(100) from SPAMMM

**Source:** `SPAMMM/data/fits/ptcda_nacl_factorized.npz`, fit mode `factorized_plqh` of `spammm/surfaces/FoldedRigid.py`. The coefficients belong to the substrate alone and work for any molecule. Same form as `SurfaceFolded`: 4 x 4 cosines x 7 exponentials, cell 4 x 4 Å (one Na, one Cl), three layers of ions ±1, Morse exponent 1.8 /Å.
**Way in:** `scripts/faf_npz2dat.py` -> `data/surfaces/NaCl100.dat` -> `SurfaceFolded::load` -> `MolWorld::load_surface`. CPU, implicit solver, threads and OpenCL then use it as any other surface. Editor: key M or `--nacl`; molengine: `load_surface(sim, path, z_top)`.

**Coefficients of atoms** must be exp(+αR) with sqrt(E) taken once: `make_plqs_morse`. `make_plqs` serves the model surface. `NonBondedFF::morse_alpha` remembers which was used, and a mismatch panics.

**Below the fitted range (1.5 Å)** the basis fails: its exponentials have different signs and make holes between the ions (C -18 eV at 0.5 Å [M]). SPAMMM stops the height at 1.5 Å, which leaves atoms there without force. Here the energy continues as a straight line below 1.2 Å. A line from 1.5 Å was tried and is wrong: O with -0.83 e (water) is still attracted there. H with -0.4 e is pulled in even at 1.2 Å, also by the direct sum; `load_surface` refuses such atoms.

**Checks [M]** (`crates/libs/surfmol/tests/fitted_surface.rs`):

| check | result |
|---|---|
| against direct sum (Morse of 9 x 9 cells + exact lattice electrostatics), 1.5-8 Å, E < 0.5 eV | rms 0.2 meV, largest 6 meV |
| forces against finite differences | 2e-9 |
| PTCDA, pentacene, xylitol relaxed from 5, 3 and 0.5 Å | all converge, checked with `eval_forces` |
| 256 replicas of PTCDA on the GPU, 1/8 started inside the crystal | all converge, energy within 1e-5 eV of the CPU function |

| neutral atom | minimum [meV] | height [Å] |
|---|---|---|
| C_R | -25.5 | 3.04 |
| O_2 | -17.9 | 2.79 |
| H_ | -14.1 | 2.57 |

These checks show that the fit reproduces *its model*, not that the model is right. PTCDA lies at 3.38 Å with -0.54 eV (rough charges by element); SPAMMM's reference geometry has 3.25 Å. The Morse form has no r^-6 tail. PTCDA with the charges of SPAMMM's test (O -0.4, H +0.3): C=O oxygens bend down to 2.81 Å, carbon 3.10 Å, O-Na 2.83 Å. Without charges 3.21 and 3.32 Å.

**Water against DFT [M].** DFT: rigid scans `H2O-{O,H}_matched.npz` (backup of FireCore `tests/tMMFF`), the data behind the Fukui fit in FireCore `doc/Topics/OnSurfaceAssembly/GridFF_FDBM_Fitting.chat.md`. Energies relative to 10 Å; `dz` = shift of the minimum along the same scan. The table has no 4th channel (its coefficients are all zero), so all binding beyond vdW is charge.

| contact | DFT | q_H 0.417 | q_H 0.289 | q_H 0.2 |
|---|---|---|---|---|
| O down on Na (6,0,Cl,0) | -0.315 eV, O-Na 2.35 Å | -0.91, dz -0.75 | -0.50, dz -0.55 | -0.29, dz -0.40 |
| H down on Cl (0,0,Cl,0) | -0.229 eV, H-Cl 2.25 Å | -0.10, dz +0.35 | -0.07, dz +0.45 | -0.05, dz +0.55 |

No charge fits both: O-Na is too close, H-Cl too weak and too far. H-Cl needs the 4th channel, O-Na more repulsion. Fits to all DFT scans (5 molecules): `notes/reports/2026-12-28_fukui_nacl.md`.

**Bug found on the way in the implicit solver (CPU and GPU).** One replica started inside the crystal stood still for 4000 steps at 577 eV. A large sideways force and h = 200 fs give a step of hundreds of Å, the limit of 0.3 Å per atom scales it below the smallest allowed one, nothing moves, the power is exactly 0, and the test `pw < 0` did not shorten h. Now `pw <= 0`.
