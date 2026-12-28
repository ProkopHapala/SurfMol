---
type: data
title: Fitted surfaces
description: Folded potentials of rigid surfaces, read by surfff::SurfaceFolded::load.
tags: [data, surface, forcefield-params, nacl]
timestamp: 2026-12-28
---

# Fitted surfaces

| File | Surface | Source |
|------|---------|--------|
| `NaCl100.dat` | NaCl(100), cell 4 x 4 Å, 3 layers of ions ±1, fitted 1.5-8 Å above the top layer | SPAMMM `data/fits/ptcda_nacl_factorized.npz` |

Made by `scripts/faf_npz2dat.py`, do not edit by hand. The format is explained in the first lines of each file, heights are above the top layer.
Checks and limits: `notes/designs/2026-12-28_substrate_world.md` §7.
