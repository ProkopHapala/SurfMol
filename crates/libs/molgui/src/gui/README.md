---
type: folder
title: molgui/src/gui
description: GUI support modules — Kekule hex-grid editor, molecule pictures, glue between SurfMol data and slimgl.
tags: [rust, gui, slimgl, kekule, thumbnailer]
timestamp: 2026-12-25
---

# molgui/src/gui — GUI support modules

Reusable parts of the graphical programs. No simulation logic — pure presentation and interaction.

## Module files

- **`mod.rs`** — declares `kekule_editor`, `thumbnailer`, `view`
- **`view.rs`** — conversions, camera mouse, picking rays, mouse spring, `ProbeMap`, `app_args`
- **`thumbnailer.rs`** — `MolPic`, `bonds_by_radii`
- **`kekule_editor.rs`** — `KekuleEditor`: hex-grid molecular editor. `EditMode`, `collect_hex_grid_points()`, `collect_builder_bonds/atoms()`, `export_xyz()`, `element_color()`

## See also

- [`../../README.md`](../../README.md) — molgui crate README
