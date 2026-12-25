---
type: folder
title: moltopo/tests
description: Tests of UFF atom types and bond orders.
tags: [rust, test, uff, topology]
timestamp: 2026-12-25
---

# moltopo/tests

- **`uff_bond_orders.rs`** — orders of `uff_bond_orders` for typical groups given as graphs, and UFF bond lengths against the geometries in `data/xyz` (prints a table by atom types and order).

```bash
cargo test -p moltopo --test uff_bond_orders -- --nocapture
```
