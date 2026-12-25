---
type: folder
title: molgui/tests
description: Drawing and mouse checks of the molgui crate in a hidden window.
tags: [rust, test, gui, thumbnailer, rendering]
timestamp: 2026-12-25
---

# molgui/tests

- **`test_thumb.rs`** — one test in one hidden OpenGL window:
  - the disc of a sphere has the analytical area (tolerance 2 %)
  - every molecule in `data/xyz` that can be read gives a picture that is not empty and not cut by its tile; sheet in `debug/molgui_thumbs/all.png`; files that cannot be read are printed
  - a point projected to a pixel is found again from that pixel, orthographic and perspective; the mouse spring is perpendicular to the ray and proportional to the distance

```bash
cargo test --release -p molgui -- --nocapture              # prints the numbers
xvfb-run -a cargo test --release -p molgui                 # without a display
```

It needs SDL2 and OpenGL 3.3 (software Mesa is enough).
