---
type: data
title: Reference values of the hydrogen-bond correction
description: Site positions and interaction energies by term from FireCore and the fitting code, for tests of molff::pn.
tags: [data, hbond, reference, tests]
timestamp: 2026-12-30
---

`sites.dat`: sites of the molecules in `../mol` from the FireCore builder (single precision), made by `scripts/dump_firecore_pn_sites.py`. `channels.dat`: FireCore `tests/tMMFF/epair/out_paolo_validation/channels.dat`; the last four columns are the fitting code in double precision. See `../README.md`.

`springs_mmff.dat`, `springs_uff.dat`: bonded terms that hold sites as particles in FireCore (C++ CPU evaluators, double precision), 12 systems x 2 geometries (built, displaced), with and without sites: energies by term, positions, forces, pi vectors. Made by `scripts/dump_firecore_pn_springs.py`; terms described in `notes/reports/2026-12-30_firecore_site_springs_spec.md`; read by `molff/tests/test_stiff_pn.rs::springs_vs_firecore`. Made with FireCore's type table, where Kpp of carbonyl O (O3, O4) is 0; `../../AtomTypes_MMFFsp3.dat` has 2.0, so that test sets 0 for the comparison.
