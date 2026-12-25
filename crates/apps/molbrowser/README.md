---
type: rust-app
title: molbrowser
description: Browser of XYZ molecule files — thumbnails along principal axes drawn on demand, name filter, larger view of the selected molecule.
tags: [rust, app, gui, slimgl, browser, thumbnails]
timestamp: 2026-12-25
---

# molbrowser

```
molbrowser [folder] [--shot out.png --frames N --size WxH]
```

The folder defaults to `data/xyz`; a relative path is looked up from the current folder, the workspace and the folders above the executable.

- **Left:** tiles of all `.xyz` files sorted by name, with a name filter (type, then Enter). Only visible tiles are drawn, into a texture atlas of 400 pictures of 128 px.
- **Right:** the selected molecule. Right drag rotates, middle or Shift+left drag pans, wheel zooms.
- **Bottom:** files that could not be read, with the reason.

Radii and colours come from `data/ElementTypes.dat`. Bonds: covalent radii sum + 0.4 Å, at most the 4 closest partners per atom (`molgui::gui::thumbnailer::bonds_by_radii`).

Dependencies: `molgui` (`MolPic`), `moltopo` (`read_xyz`, `Params`), `slimgl`.
