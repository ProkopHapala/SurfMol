---
type: folder
title: moltopo/tests
description: Tests of UFF atom types and bond orders, and of the atom types of the PN hydrogen-bond correction.
tags: [rust, test, uff, topology, hbond]
timestamp: 2026-12-30
---

# moltopo/tests

- **`uff_bond_orders.rs`** — orders of `uff_bond_orders` for typical groups given as graphs, and UFF bond lengths against the geometries in `data/xyz` (prints a table by atom types and order).
- **`test_assign_pn.rs`** — `assign_pn_types`: the ten typed fit molecules in `data/hbond_pn/mol` from elements and bonds only; tables for molecules in `data/xyz` against the types FireCore's python gives, with extrapolated atoms marked; groups that must be typed or refused. The ignored test checks any other typed file.

```bash
cargo test -p moltopo --test uff_bond_orders -- --nocapture
cargo test -p moltopo --test test_assign_pn -- --nocapture --test-threads=1
PN_TYPED_XYZ=/path/typed.xyz cargo test -p moltopo --test test_assign_pn -- --nocapture --ignored
```
