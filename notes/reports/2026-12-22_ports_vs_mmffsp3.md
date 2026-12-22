---
type: report
title: "Ports against MMFFsp3 in the same GPU kernel (E1)"
description: Controlled comparison of the port forcefield and MMFFsp3 with identical kernel, solver and starts. Cost per step, linear splitting, relaxation time, effect of pi-pi on ports, and momentum in projective dynamics.
tags: [gpu, opencl, raff, ports, mmffsp3, benchmark, projective-dynamics, momentum, kpp, gtx1650, paper]
timestamp: 2026-12-22
---

# Ports against MMFFsp3 in the same GPU kernel (E1)

GTX 1650, f32. Kernel `opencl/raff_replica.cl` (`BOND` = 0 ports, 1 MMFFsp3, 2 ports + pi-pi), driver `scripts/bench_replica_md.py`, plan `notes/tasks/2026-12-22_ports_vs_mmffsp3_plan.md`. Labels: [M] measured, [D] derived, [H] hypothesis.

## Main results

1. **Our 4.4× advantage over FireCore comes from the kernel, not from ports.** MMFFsp3 in the new kernel runs at 24.8 M steps/s on xylitol, ports at 25.7, FireCore MMFFsp3 at 5.6 [M].
2. **At equal stiffness ports and MMFFsp3 relax equally fast** where no pi-sigma terms act (alkanes) [M].
3. **Projective dynamics works for MMFFsp3 as well as for ports**, with the true MMFFsp3 energy and bonds only in the matrix [M].
4. **Ports need the pi-pi term.** On guanine–cytosine it shortens relaxation 6× [M].
5. **Momentum in the PD iterations** speeds up both models 1.2–2×, one MMFFsp3 case 2.8×, with one line of code [M].
6. **Matched stiffness** relaxes 1.2–1.5× faster than ports with 30 eV/Å², except on G–C [M].

## Models

| Name | Content |
|---|---|
| `ports` | 30 eV/Å² for every bond, geometry from the input file |
| `portsM` | bond `k`, `l0` and angles of MMFFsp3 |
| `portsK` | `portsM` + pi-pi on conjugated bonds |
| `mmff` | bonds, angles, pi-sigma; pi-pi on conjugated bonds only |
| `mmffA` | `mmff` with hydrogens as nodes, as in FireCore's benchmark |
| `mmffN` | `mmff` without pi-sigma on sp3 atoms with a lone pair (OH, ether) |

All agree with independent f64 references to 1.3e-5 eV/Å on six systems, without register spill. The MMFFsp3 reference agrees with FireCore's `getMMFFf4` to 7e-6 eV/Å.

## 1. Cost of a step [M]

Table in the paper notes, section 4.2; data `debug/bench_replica_md/layerA.tsv`. One bonded sweep costs 10–50 ns per replica in either model, within 30% of each other.

## 2. Relaxation, 600 K snapshots to max force 0.01 eV/Å [M]

GPU time per replica [µs] until 90% of replicas have converged. PD with 8 iterations, mean of two independent snapshot sets, best step and damping of the scan:

| System | portsM | portsM + momentum 0.5 | mmff | mmff + momentum 0.5 |
|---|---|---|---|---|
| xylitol | 12.4 | 9.3 | 21.4 | 14.2 |
| G–C | 10.9 | 8.0 | 2.9 | 1.6 |
| G–C, `portsK` | 2.6 | **1.3** | | |
| C16H34 | 19.6 | 14.0 | 18.9 | 14.5 |
| 2 nonanes | 30.9 | 22.2 | 29.6 | 22.2 |
| 4 xylitols | 268 | 220 | 676 | 244 |
| 2 hydropentacenes | 58.3 | 44.0 | 53.9 | 44.0 |

Plain damped MD at its best damping needs, from one snapshot set: 21 / 32 µs on xylitol (portsM / mmff), 71 / 74 on C16H34, 133 / 149 on the nonanes, about 350 on the hydropentacenes, 1190 / 1520 on 4 xylitols. **PD with momentum is 2.2–8× faster than plain MD, for both models.** With 2 or 4 bonded substeps MD improves in some systems, but stays slower than PD.

- **Xylitol:** the gap between ports and MMFFsp3 is caused by the pi-sigma term of the OH oxygens. Without it (`mmffN`) MMFFsp3 needs 9.5 µs, like ports. At fixed bonds the best pi vector of such an oxygen leaves only a one-sided correction of the C–O–H angle [D]. The term could be dropped or replaced by a slightly changed angle.
- **G–C without pi-pi** has no restoring force against twisting about conjugated bonds [D], so soft modes remain. This fits the slow relaxation.
- **Pi axes lag by one sweep.** The convergence test includes the residual force on them, so the comparison is fair.
- Momentum 0.7 fails with 4 iterations and gives no reliable gain with 8. **Recommended: 8 iterations, momentum 0.5, H = 45–60 fs.**
- Quality with momentum: all replicas converge, mean energy equal or up to 0.02 eV lower, centre of mass moves at most 8e-4 Å. Checked on four systems.
- FIRE with plain MD did not converge within the time limit in most cases. FIRE around PD is slower than PD with tuned damping, but needs no damping parameter.

**Structures.** From the same snapshots `portsM` ends within 0.007 Å (bonds) and 1.2° (angles) rms of MMFFsp3, `portsK` on G–C within 0.004 Å and 0.3°. The two models thus solve practically the same problem.

## 3. Linear splitting

Numpy study without solver tuning: paper notes, section 4.1.

## 4. Reliability of the timings

- The card is power-limited and its speed drifts (single step costs varied by up to 70%). Therefore layer C chooses settings by the number of steps, which is reproducible, and multiplies by a step cost measured in 10 interleaved repeats. Layer A uses interleaved repeats.
- The µs values in `layerB_*.tsv` are single measurements. Use their step counts; do not quote their µs.
- **Correction 2026-12-23:** another agent was using the same GPU at times, so sharing may explain part of this drift. The timings of this report had no check for it. The xylitol step costs were confirmed later without other processes on the GPU (ports 38–41 ns, MMFFsp3 39 ns); the relaxation times were not. Step counts are not affected.
- One batch was discarded because two runs overlapped on the GPU. The driver now takes a lock.
- Convergence is sampled every 100 fs, so very short runs (G–C, 6–8 steps) are coarse.

## 5. Not done

- UFF in this kernel was done afterwards (E1b): [paper notes](2026-12-22_port_forcefield_paper_notes.md), section 4.5.
- RTX 3090; surface; cases 2 and 3 (larger molecules).
- Free dynamics of MMFFsp3 (step 6 of the plan). The inertial pi vectors exist (`PI=1`) and were used only to make snapshots.
- Rotation profiles of butadiene, biphenyl and formic acid with pi-pi on ports (step 7).
- G–C bonds of MMFFsp3 are too short (all conjugated bonds count as double). This is inherited from FireCore's rule.

## Commands

```
export PYTHONWARNINGS=ignore
python3 -u scripts/bench_replica_md.py params | ref | parity xylitol:mmff GC_pair:portsK
python3 -u scripts/bench_replica_md.py layerA                # all systems, 40 s
python3 -u scripts/bench_replica_md.py layerB xylitol        # all schemes
python3 -u scripts/bench_replica_md.py layerC xylitol        # momentum, two snapshot sets
python3 -u scripts/study_linear_split.py xylitol
```
