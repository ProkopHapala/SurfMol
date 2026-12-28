---
type: work-notes
title: Debug
description: Diagnostic plots (.png/.svg) and visual artifacts. Gitignored except this README. Cleaned regularly.
tags: [debug, plots, artifacts, ephemeral]
timestamp: 2026-08-25
---

# Debug

Diagnostic plots (`.png` / `.svg`) and visual artifacts generated during testing and debugging. **Gitignored** — except this README. Cleaned regularly.

## Rules

- Plots saved here are the **primary visual diagnostic** reviewed by the user (L2 review — see `AGENTS.md` Rule 4).
- **Never delete plots without explicit USER approval** — they are the main results the USER reviews.
- Present plots in chat using `<ref_file file="/absolute/path/to/image.png" />` — the only format that renders as a clickable image. Markdown `![alt](path)` does NOT render.
- This folder is gitignored; plots do not get committed. If a plot is a permanent result, copy it to `doc/` or a report in `notes/reports/`.
- Clean up old plots periodically to avoid disk bloat.

## See also

- `AGENTS.md` Rule 4 (three review levels, visual review).
- `notes/labbooks/` — labbooks that reference plots generated here.
