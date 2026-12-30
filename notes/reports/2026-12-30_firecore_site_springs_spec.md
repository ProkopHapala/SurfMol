---
type: report
title: Bonded terms that hold the PN hydrogen-bond sites in FireCore (MMFFsp3 and UFF)
description: Exact formulas, constants and particle order of the spring, angle and pi terms of the lone-pair and donor-H sites, with measured residual forces. Read from FireCore 576c17e4 and checked numerically.
tags: [hbond, firecore, mmff, uff, port, specification]
timestamp: 2026-12-30
---

# Bonded terms that hold the PN hydrogen-bond sites in FireCore

A *site* is an extra particle, with its own position and velocity, that carries part of the hydrogen-bond correction (PN = Paolo Nicolini). There is one per lone pair on O or N, and one beyond each donor H, all 1.2 Å from their *host* atom. The non-bonded part is described in `2026-12-30_hbond_pn_port.md`. This document covers only what keeps a site in place.

Source: FireCore commit `576c17e4`, paths below are relative to that repository. Units: eV, Å, radians in formulas.

Reference numbers: `data/hbond_pn/ref/springs_mmff.dat`, `springs_uff.dat`, made by `scripts/dump_firecore_pn_springs.py`. They list every term with its parameters, so a port can be compared term by term.

How this was checked:

- The formulas below, written independently in numpy, reproduce the double-precision C++ evaluators for 12 systems in 2 geometries, with and without sites: energies to 3e-12 eV per term, forces to 1e-6 eV/Å (2e-9 for MMFFsp3).
- The MMFFsp3 OpenCL kernel `getMMFFf4PN` + `finishForcesPN` gives the same forces to 7e-6 eV/Å for the ten molecules at the displaced geometry (non-bonded amplitudes set to zero; see section 6, item 1 for a buffer that had to be filled by hand).
- The UFF OpenCL kernels were read but not run.

## Summary

| | MMFFsp3 | UFF |
|---|---|---|
| host–site bond | ½·10·(l−1.2)² | 10·(l−1.2)², **twice as stiff** |
| site–host–atom and site–host–site angle | 4·Kss·(1−cos((θ−θ0)/2)), Kss and θ0 = Ass of the host type | 10·(cosθ−cosθ0)²/(2 sin²θ0), θ0 = Ass of the host type |
| X–H–site at a donor H | 24·(1−sin(θ/2)) | 10·(1+cosθ) |
| keeps lone pairs in the plane of an sp2 host | 4.8·(p·h)², p = pi vector of the host | 4.8·(1−cos2φ), dihedral site–host–R–W |
| extra particles | one pi vector per node atom | none |

Three results matter most for a port:

1. **The site angles bend the real molecule.** Bonded-only minimum of water: H–O–H 104.5° without sites, 107.9° (MMFFsp3) and 113.2° (UFF) with them. See section 5.
2. **In MMFFsp3 the two lone pairs of a carbonyl O rotate freely around C=O.** The energy does not change at all. In UFF the same rotation costs 1.16 eV at 10°.
3. **The UFF dihedral is singular for HCN.** Leave it out for linear hosts.

## 1. Particles, order and neighbour lists

### Which atoms get sites

- Lone pairs: the column `nepair` of `AtomTypes.dat`, set to 0 for an N with 3 bonds and npi>0. In the ten molecules: O1, O2, O3, O4: 2; N1, N2, N3, N4: 1; N5, N6, N7: 0. For N2 (HCN) the site lies on the molecular axis.
- Donor H: one site on each H of types H1–H8 (`ePairType` ≥ 0). None on a plain `H_`.

### MMFFsp3

Builder: `pyBall/OCL/MMFF.py`, `toMMFFsp3_loc_PN` (calls `toMMFFsp3_loc`). C++ equivalent: `cpp/common/molecular/MMFFBuilder.h`, `toMMFFsp3_loc_PN`.

Order of the particle array:

1. node atoms, i.e. atoms that have their own angle terms and a pi vector: every non-H atom **and every donor H (H1–H8)**;
2. capping atoms (`H_`);
3. sites: all lone pairs, ordered by host, then all donor-H sites, ordered by host;
4. one unit pi vector per node, at index natoms+inode.

Within groups 1 and 2 the input order is kept. `atom2orig` maps back to the input.

A site is never a node: it has no pi vector and no angles of its own. Its neighbour list holds only the host. In the host's list (4 slots) it takes the first free slot after the real neighbours. Slot order does not enter any formula, only the order of summation. The loops stop at the first empty slot (−1), so slots must be filled without gaps.

### UFF

Builder: C++ only, `cpp/common/molecular/UFFbuilder.h`, `assignUFFparams_PN`, called from `MolWorld_sp3.h`, `makeMMFFs` when `bUFF` and `bPNLayout` are set. `pyBall/OCL/UFF_PN.py` builds nothing. It takes the topology from the C++ library (`export_uff_pn`) and runs `UFF.cl`.

Order: atoms, then sites. No pi vectors. Atom types are used exactly as given in the xyz file.

## 2. MMFFsp3 terms

Evaluators: `cpp/common/molecular/MMFFsp3_loc.h`, `eval_atom` (double) and `cpp/common_resources/cl/relax_multi.cl`, `evalMMFFf4` via `getMMFFf4PN` (single).

Symbols: h_a = unit vector from the node to neighbour a; p_i = unit pi vector of node i.

### Bond

E = ½ K (l − l0)², once per bond.

- Host–site: K = 10 eV/Å², l0 = 1.2 Å. K is the default argument `Kepair` of the builder; l0 is `@Lepairs` in `EpairTypes.dat`.
- Real bonds: `BondTypes.dat`, by element names and bond order 1+min(npi_i, npi_j).

Not used for sites, although present: the E–X rows of `BondTypes.dat`, the radius of E in `AtomTypes.dat`, the column `Kep`.

### Angle

At every node, for **every pair of neighbours** (atom–atom, atom–site, site–site), with the same host parameters:

E = K (1 − cos((θ − θ0)/2)) = K (1 − c·cos(θ/2) − s·sin(θ/2)), with K = 4·Kss, θ0 = Ass, c = cos(θ0/2), s = sin(θ0/2).

Numerically cos(θ/2) = |h_a+h_b|/2 and sin(θ/2) = |h_a−h_b|/2. For small deviations E ≈ ½·Kss·(θ−θ0)².

When θ0 = 180° this becomes E = K (1 − sin(θ/2)). The kernels have a separate branch for it because the general form is singular in the force at θ = 180°.

At a donor H: Ass = 180°, Kss = 6, so **E(X–H–site) = 24·(1 − sin(θ/2)) ≈ 3·δ²**, δ = deviation from 180°.

### Pi–sigma

E = K (p_i·h_a − c0)², per node i and neighbour a.

- K = 3·Ksp = 4.8 eV for all heavy atoms here. The factor 3 is `Ksp_Scale` in the builder.
- **Site neighbours: only if the host has npi > 0.** Otherwise K = 0 (water O, hydroxyl O2, ammonia N1).
- Real neighbours: if the host has npi > 0 **or** lone pairs. This includes O–H in water and N–H in ammonia.
- c0 = sin(Asp). Non-zero only for O1, O2 (Asp = −37.745°) and N1 (−22.1°).
- c0 = 0 if the host has npi = 0 but a neighbour has npi > 0 (conjugation rule), e.g. O2 in HCOOH.

### Pi–pi

E = K (1 − |p_i·p_j|), K = 3·√(Kpp_i·Kpp_j), node–node bonds only, once per bond. **Zero for sites and for donor H.** Also zero for O3–O6, because their Kpp is 0.

### Not present

No torsions, no improper terms. No subtraction of 1–2 or 1–3 non-bonded terms.

### Pi vectors

- They are degrees of freedom, kept at unit length. The force is projected perpendicular to p.
- The pi vector of a donor H exists but feels no force. A port can leave it out.
- The start direction is set by the builder. For a terminal host with npi = 1 and lone pairs (carbonyl O) it is copied from the neighbour (`toMMFFsp3_loc_PN`). Without sites that O gets an arbitrary perpendicular direction. The data files therefore use identical pi vectors with and without sites, and list them.

### Type table (`AtomTypes.dat`, the one in `data/AtomTypes_MMFFsp3.dat`)

| type | Ass [°] | Asp [°] | Kss | Ksp | Kpp | npi | lone pairs |
|---|---|---|---|---|---|---|---|
| H1–H8 | 180 | 0 | 6.0 | 0 | 0 | 0 | 0 (one sigma site) |
| N1 | 106.7 | −22.1 | 5.60 | 1.6 | 0.4 | 0 | 1 |
| N2 | 180 | 0 | 4.82 | 1.6 | 0 | 2 | 1 |
| N3 | 120 | 0 | 7.43 | 1.6 | 1.3 | 1 | 1 |
| N4 | 111.2 | 0 | 7.43 | 1.6 | 0.9 | 1 | 1 |
| N5 | 120 | 0 | 7.43 | 1.6 | 1.3 | 1 | 0 |
| N6, N7 | 111.2 | 0 | 7.43 | 1.6 | 0.9 | 1 | 0 |
| O1, O2 | 104.51 | −37.745 | 5.99 | 1.6 | 0.4 | 0 | 2 |
| O3–O6 | 120 | 0 | 8.02 | 1.6 | 0 | 1 | 2 |
| C_R | 120 | 0 | 6.34 | 1.6 | 1.3 | 1 | 0 |
| C_2 | 120 | 0 | 4.21 | 1.6 | 2.0 | 1 | 0 |
| C_1 | 180 | 0 | 3.88 | 1.6 | 0 | 2 | 0 |
| C_3 | 109.47 | 0 | 6.34 | 1.6 | 0 | 0 | 0 |

## 3. UFF terms

Evaluators: `cpp/common/molecular/UFF.h` (double: `evalBonds`, `evalAngle_Prokop`, `evalDihedral_Prokop`, `evalInversion_Prokop`), `cpp/common_resources/cl/UFF.cl` (single). Builder functions are in `UFFbuilder.h`.

### Bond

E = K (l − l0)², **without ½**. Host–site: K = 10, l0 = 1.2, so the force is 20·(l − l0), twice the MMFFsp3 one. For real bonds the ½ is contained in K. No text I read mentions this difference.

### Angle (`assignUFFparams_angles_PN`)

For every pair of neighbours at every real atom with neighbours, donor H included. θ0 = Ass of the host type (table above), not the UFF angle.

- K = 10 eV if **either end is a site**. Otherwise K is the usual UFF value: 28.7989689·Q_i·Q_k/r_ik⁵ · (3 r_ij r_jk sin²θ0 − r_ik² cosθ0).
- θ0 ≠ 180°: E = K (C0 + C1 cosθ + C2 cos2θ), C2 = 1/(4 sin²θ0), C1 = −4 C2 cosθ0, C0 = C2 (2cos²θ0 + 1). Same as K (cosθ − cosθ0)²/(2 sin²θ0) ≈ ½·K·(θ−θ0)².
- θ0 = 180°: **E = K (1 + cosθ) with K = 10 for all pairs**, also between real atoms (H–C–N in HCN). At a donor H this is ≈ 5·δ².

### Dihedral that keeps lone pairs in plane (`assignUFFparams_azimuth_PN`)

Only for hosts whose type has npi > 0. One term for each combination of site, real neighbour R of the host, and real neighbour W ≠ host of R:

E = k (1 − cos2φ), φ = dihedral site–host–R–W, k = 3·Ksp = 4.8 eV.

The total stiffness grows with the number of W atoms. Hosts with npi = 0 (water, hydroxyl, ammonia) have none.

**Singular for a linear host.** In HCN the four atoms site–N–C–H are collinear and φ is undefined. The CPU evaluator has no guard. At the built geometry it returned E = 9.6 eV and forces of 3.6e6 eV/Å, which is rounding noise divided by sinθ ≈ 0. I left that one dihedral out of the `HCN built` block and marked it there. In the `displaced` block it is included and well defined.

### Terms without sites

- Inversions (`assignUFFparams_inversions_PN`): only real atoms with npi > 0 and exactly 3 real neighbours. No site takes part.
- Torsions between real atoms (`assignUFFparams_dihedrals`): sites are skipped as ends and in the count that divides the barrier.

## 4. What changes for the real atoms

Comparison: the same molecule built without sites, at the same positions.

- **All terms between real atoms are unchanged.** In every block of both data files, E(with) − E(site terms) = E(without) to 1e-10 eV per term, which is the printed precision.
- The host keeps its own angle parameters. It only gets more angle pairs.
- A donor H becomes a node in MMFFsp3 and gets one new term, X–H–site. In UFF it gets the same extra angle.
- In MMFFsp3 the order of atoms can change, because a donor H moves from the capping group to the node group.

## 5. Mass, integrator, starting positions

### Mass and integrator

There is no mass anywhere: atoms, sites and pi vectors all move as if m = 1. No line in the integrators treats sites separately.

| | MMFFsp3 (`relax_multi.cl`, `finishForcesPN`) | UFF (`UFF.cl`, `updateAtomsMMFFf4`; `UFF_PN.set_md`) |
|---|---|---|
| velocity | v ← c·v + dt·f, c = `damp` (default **0.1**) | v ← c·v + dt·f, c = 1 − `damp` (default **0.9**) |
| dt default | 0.01 (tests use 0.1) | 0.05 |
| force cap per particle | 0.9 eV/Å | 10 eV/Å |
| extra | v set to 0 if v·f < 0 | – |

`damp` means the fraction kept in the first and the fraction lost in the second. With the thermostat on, sites and pi vectors get random forces like atoms.

### Is the starting position the minimum of the site terms?

The builder is `toMMFFsp3_loc_PN` with `makeConfGeom`. Measured at the built geometry, forces from site terms only. "Shift" is how far the sites move when only they are relaxed.

| molecule | max force on a site, MMFF / UFF [eV/Å] | shift of sites, MMFF / UFF [Å] | max force on an atom, MMFF / UFF [eV/Å] | energy of site terms, MMFF / UFF [eV] |
|---|---|---|---|---|
| H2O | 0.198 / 0.302 | 0.019 / 0.019 | 0.76 / 1.21 | 0.182 / 0.294 |
| HCOOH | 0.083 / 0.129 (sites of O2) | 0.008 / 0.008 | 0.70 / 1.12 | 0.141 / 0.228 |
| NH3 | 0.000 / 0.000 | 0.000 / 0.000 | 1.96 / 3.26 | 0.145 / 0.247 |
| CH2NH | 0.000 / 0.006 | 0.000 / 0.000 | 2.57 / 2.88 | 0.430 / 0.516 |
| C5H5N | 0.000 / 0.005 | 0.000 / 0.000 | 0.26 / 0.34 | 0.006 / 0.008 |
| C4H3NO2 | 0.001 / 0.000 | 0.000 / 0.000 | 0.00 / 0.05 | 0.000 / 0.000 |
| HCONH2 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.02 | 0.000 / 0.000 |
| HCN, C4H5N, CH2O | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | 0.000 / 0.000 |

HCN in UFF is without the singular dihedral. All donor-H sites are at their minimum.

So the **sites** start at their minimum, except on the sp3 oxygens O1 and O2, where they are 0.02 Å or less off. The **atoms** do not: in H2O, HCOOH, NH3, CH2NH and C5H5N the site terms push the host and its neighbours with 0.3–3 eV/Å.

The reason is geometric. All pairs at a host want the same angle θ0, and that is not possible: six angles of 104.51° cannot exist around one O, three of 111.2° cannot exist in a plane.

### Effect on the shape of the molecule

Bonded terms only, everything relaxed, using the formulas above:

| angle | xyz file | without sites | with sites, MMFFsp3 | with sites, UFF |
|---|---|---|---|---|
| H–O–H in H2O | 102.7° | 104.5° | 107.9° | 113.2° |
| H–N–H in NH3 | 104.3° | 106.7° | 108.3° | 110.7° |
| H–N–C in CH2NH | 110.0° | 111.2° | 120.0° | 122.2° |
| C–O–H in HCOOH | 106.5° | 104.5° | 109.5° | 110.7° |
| C–N–C in C5H5N | 116.8° | 121.2° (MMFFsp3), 120.9° (UFF) | 120.9° | 120.7° |

A port that copies FireCore exactly copies this distortion. It is not a parity error if it appears.

### Free rotation of carbonyl lone pairs in MMFFsp3

For O3 and O4, Kpp = 0, so nothing couples the pi vector of O to that of C. Both lone pairs and the pi vector of O can turn together around the C=O axis. I rotated them by 10, 26, 45 and 90° in CH2O, HCOOH, HCONH2 and C4H3NO2: the energy change is 0 to 1e-5 eV. In UFF it is 1.16, 7.38, 19.2 and 38.4 eV.

FireCore's own notes know that this pi vector is soft (`doc/Tasks/HbondEpair/generalization_plan.md`) and report that the O4 sites turn by 26° in HCOOH··HCOOH, changing the interaction from −517 to −643 meV (`paolo_correspondence_validation_2026-12-23.md`). The free rotation is a plausible cause. I did not test that link.

## 6. Problems, provisional parts, code against documentation

1. **Uninitialised buffer in the Python OpenCL path of MMFFsp3.** For a non-periodic system `mm.lvec` is `None`, and `MolecularDynamics.pack_system` then never uploads `pbc_shifts`. The kernel still adds `pbc_shifts[0]` to every bond vector. In my run the memory held left-over values (4.02 Å, NaN) for some molecules and forces were wrong by up to 490 eV/Å. In a fresh process it is often zero, which hides the problem. With zeros written by hand all ten molecules agree with the CPU. Not fixed: FireCore was read-only for this task.
2. **pi–sigma on site slots.** `design_axioms_and_architecture.md` says K = host Ksp in its description of this rule. The code uses 3·Ksp.
3. **Same document, "known divergences"**: says Python has no `Ksp_Scale` and that C++ uses generic donor-H sites. Both are out of date.
4. **Comment in `MolWorld_sp3.h`, `makeMMFFs`**: says the UFF dihedral terms are "still TODO". They exist and run.
5. **`MMFF.py`, constants `Lepair=1.5`, `Kepair=100`**: belong to an older code path, not to PN sites.
6. **Kernel comment on `apars`** gives a wrong layout. Actual: (cos(θ0/2), sin(θ0/2), 4·Kss, c0 of pi–sigma).
7. **Compiled library older than the source.** `cpp/Build/libs/Molecular/libMMFF_lib.so` (22 Dec, 10:42) predates `MMFFBuilder.h` (22 Dec, 18:27), including the rule that removes false pi–pi terms. The script compiles its own copy from the checked-out source.
8. **Marked provisional or open in FireCore's documents:** the assignment of types H1–H8; the angular strain of sites in water; angular stiffness of sites, which was never part of the fit; `Ksp` = 1.6 for all types against 5.6 in FireCore's general table; the meaning of the column `Kep`.

Builders compared: C++ and Python MMFFsp3 give the same neighbours and parameters (to 2e-6) and the same site positions (to 5e-7 Å) for all 12 systems. Against division by zero the kernel adds 1e-7 and 1e-8 inside the angle term, the CPU code 1e-14.

## Not determined

- What the UFF OpenCL kernel returns for collinear HCN. `UFF.cl` sets the term to zero if a squared normal is below 1e-30. Computed in single precision at the built geometry the squared normals are 4e-15 and 9e-12, so I expect the guard not to act, but I did not run it.
- Forces of the UFF OpenCL kernels in general; they were only read.
- Why the site angles use the parameters of the host. I found no derivation or fit in the documents I read.
- Whether FireCore's authors intended the factor 2 between the two host–site bonds.
- Periodic systems: not examined.
- FireCore's own tests were not run, because they write into its folder.
