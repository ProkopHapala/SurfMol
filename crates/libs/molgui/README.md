---
type: rust-crate
title: molgui
description: Molecular GUI parts on slimgl — Kekule hex-grid editor, molecule pictures, glue between SurfMol data and slimgl (mouse, picking rays, probe-energy map). Shared by the editor, the RARFF/RAFF viewers and the browser.
tags: [rust, crate, gui, slimgl, thumbnail, hex-grid, kekule]
timestamp: 2026-12-25
---

# molgui

What the graphical programs share and what [slimgl](https://github.com/ProkopHapala/slimgl) does not know about: molecules. Window, input, widgets, camera, spheres, sticks, lines, labels and scalar fields come from slimgl (SDL2 + OpenGL 3.3, no Rust dependencies); it is pinned to a commit in the root `Cargo.toml`.

## Modules

- **`gui/view.rs`** — conversions `v3`/`v3d` (f64 ↔ f32) and `rgba`; `app_args` (command line without the options of slimgl); `cam_mouse` (right drag orbits, middle or Shift+left drag pans, wheel zooms); `mouse_z0`, `mouse_at_depth`; `spring_ray` (spring perpendicular to the mouse ray, FireCore `getForceSpringRay`); `ProbeMap` (energy of a probe atom on a plane).

- **`gui/thumbnailer.rs`** — `bonds_by_radii` (covalent radii + 0.4 Å, at most 4 closest partners j>i); `MolPic`: positions, colours and sticks of a static molecule (radii `r_vdw * 0.3`), `show` puts it into a `GraphView`, `thumbnail` draws it along its principal axes (`slimgl::Camera::align`).

- **`gui/kekule_editor.rs`** — `KekuleEditor`: hex-grid molecular editor for graphene-like structures. `EditMode` enum: `Select`, `HexPaint`, `HexToggle`, `AtomDraw`, `BondDraw`. Hex editing uses axial coordinates (q, r) with pointy-top orientation, delegates to `moltopo::Builder` for topology management. `build_zigzag_ribbon` generates graphene nanoribbons: `dy = a_cc * 1.5`, `dx = a_cc * sqrt(3)`, alternating row offset. `parse_passivation_string` encodes edge functionalization: `n→NH`, `N→N`, `o→C=O`, `O→O`, `H→CH`, `h→C-OH`. `adjust_h_caps` adds H atoms to under-coordinated carbons (radial placement in xy plane — TODO: proper geometry from existing neighbors). `collect_*` functions (`collect_hex_grid_points`, `collect_hex_lines`, `collect_builder_bonds`, `collect_builder_atoms`, `collect_ghost_hexes`) extract visualization data from builder state. No graphics dependency.

## Design decisions

- **Hex-grid editing delegates to Builder** — `KekuleEditor` holds no topology state; it calls `Builder::add_hex_ring`/`toggle_hex_ring`/`snap_to_node`. This keeps the SSOT in `moltopo`.
- **Visualization separation** — `collect_*` functions extract data from Builder, keeping rendering decisions in the app layer.
- **Generic graphics belongs to slimgl**, not here: a missing widget or primitive is added there and the pinned commit is moved.

## What does NOT belong here

- Application logic (event loop, panels) → `crates/apps/`
- Drawing primitives, shaders, widgets → slimgl
- Topology state → `moltopo`

## See also

- `moltopo` — `Builder` for hex-grid topology management
- `editor`, `molbrowser` — the programs that use it
- [`tests/README.md`](tests/README.md) — drawing checks in a hidden window
