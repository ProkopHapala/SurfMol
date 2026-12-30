---
type: data
title: Data
description: Molecular input files (.xyz, .mol, .mol2) and forcefield parameter files (.dat). Read-only inputs.
tags: [data, molecules, forcefield-params, inputs]
timestamp: 2026-08-25
---

# Data

Molecular input files and forcefield parameter files. **Read-only inputs** — do not write generated outputs here (use `debug/` or `tmp/`).

## Contents

| Path | Contents |
|------|----------|
| `AtomTypes.dat`, `BondTypes.dat`, `AngleTypes.dat`, `DihedralTypes.dat`, `ElementTypes.dat` | UFF / element parameter tables. |
| `AtomTypes_MMFFsp3.dat` | Atom types for MMFFsp3 (`molff::mmffsp3`), copy of FireCore `tests/tMMFF/epair/Paolos_Data/AtomTypes.dat`; differs from `AtomTypes.dat` in Asp, Ksp, Kpp and numbers of pi electrons. One change against FireCore: Kpp of O3, O4 is 2.0 (as C_2) instead of 0.0, so that lone pairs of carbonyl O do not turn freely about C=O. |
| `mol/` | Molecules in `.mol` / `.mol2` format (benzene, cubane, adamantane, ...). |
| `xyz/` | Molecules in `.xyz` format. |
| `surfaces/` | Folded potentials of rigid surfaces (NaCl). |
| `hbond_pn/` | Hydrogen-bond correction of Paolo Nicolini: fitted parameters, molecules of the fit, reference values. |

## Usage

These files are consumed by the topology builder (`surfmol-topology`) and forcefield assignment CLI. See `ARCHITECTURE.md` §CLI Tooling Plan.
