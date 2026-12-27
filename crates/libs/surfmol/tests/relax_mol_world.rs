//! `MolWorld::relax` (large time steps) with UFF, MMFFsp3 and ports, in vacuum and on NaCl. The minimum is checked by evaluation that does not use the solver: `eval_forces` = Uff, NonBondedFF, SurfaceFolded.
use moltopo::{assign_uff::assign_uff_types, params::{get_reqh, Params}, topology::*, xyz::read_xyz};
use molff::{nonbonded::NonBondedFF, raff::{PortParam, RaffState, RaffTopology}, stiff_relax::{RelaxOut, StiffCfg}};
use numtypes::{Vec3d, VEC3D_ZERO};
use std::{path::PathBuf, time::Instant};
use surfff::SurfaceScratch;
use surfmol::{mol_world::{BondedFFMode, MolWorld}, relax::load_mmff_params};

fn data() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data") }
const MODES: [BondedFFMode; 3] = [BondedFFMode::Uff, BondedFFMode::Mmff, BondedFFMode::Raff];
fn no_ext(_: &[Vec3d], _: &mut [Vec3d]) -> f64 { 0.0 }

/// The way an application does it. `z`: height of the center above NaCl.
fn world(name: &str, mode: BondedFFMode, z: Option<f64>) -> MolWorld {
    let d = data(); let xyz = read_xyz(&d.join(format!("xyz/{name}.xyz"))).expect("read xyz"); let (el, mut x) = (xyz.elems, xyz.apos); let n = x.len(); let mut par = Params::new();
    par.load_element_types(d.join("ElementTypes.dat")); par.load_atom_types(d.join("AtomTypes.dat")); par.load_bond_types(d.join("BondTypes.dat")); par.load_angle_types(d.join("AngleTypes.dat")); par.load_dihedral_types(d.join("DihedralTypes.dat"));
    let rc: Vec<f64> = el.iter().map(|e| par.get_element_type(e).expect("element").r_cov).collect(); let mut bonds = Vec::new(); for i in 0..n { for j in 0..i { if (x[i] - x[j]).norm() < 1.25 * (rc[i] + rc[j]) { bonds.push([j as i32, i as i32]); } } }
    if let Some(z) = z { let c = x.iter().map(|x| x.z).sum::<f64>() / n as f64; for x in x.iter_mut() { x.z += z - c; } }
    let mut w = MolWorld::from_topology(&Topology { angles: build_angles_from_bonds(n as i32, &bonds), dihedrals: build_dihedrals_from_bonds(&bonds), inversions: build_inversions_from_bonds(n as i32, &bonds), apos: x.clone(), bonds: bonds.clone() });
    let ty = assign_uff_types(&el, &w.dyn_atoms.neighs().iter().map(|q| q.as_array()).collect::<Vec<_>>()); w.setup_uff_params(&par, &ty); w.bake_angle_neighs(); w.bake_dihedral_neighs(); w.bake_inversion_neighs(); w.map_atom_interactions();
    let mut nb = NonBondedFF::new(n); for i in 0..n { let mut r = get_reqh(&par, &ty[i]); r[2] = if el[i] == "H" { 0.1 } else if el[i] == "O" { -0.2 } else { -0.05 }; nb.reqs.as_mut_slice()[i] = r; } nb.make_plqs(1.2); nb.make_second_neighs(w.dyn_atoms.neighs(), n); w.nonbonded = Some(nb);
    if z.is_some() { w.setup_nacl_surface(5.66, 0.0, 0.3, 2.0, 1.0, 1.0); }
    match mode { BondedFFMode::Uff => w.setup_relax_uff(StiffCfg::default()), BondedFFMode::Mmff => w.setup_relax_mmff(&el, &load_mmff_params(&d), StiffCfg::default()),
        BondedFFMode::Raff => { let mut t = RaffTopology::new(n); t.bond_params = bonds.iter().map(|b| PortParam { k_p: 15.0, l0: (x[b[1] as usize] - x[b[0] as usize]).norm() }).collect(); t.build_neighs_from_bonds(&bonds); t.set_port_geometry_from_reference(&x); w.setup_relax_ports(t, RaffState::new(n), StiffCfg::default()) }
        m => panic!("{m:?}") } w
}
/// Total energy and largest force without the solver (ports: their part from the solver).
fn check(w: &mut MolWorld) -> (f64, f64) {
    let n = w.natoms(); w.dyn_atoms.clean_force(); let e = w.eval_forces(); let mut e = e.0 + e.1 + e.2 + e.3 + e.4 + e.5;
    if w.bonded_mode == BondedFFMode::Raff { let x = w.dyn_atoms.apos().to_vec(); let mut f = vec![VEC3D_ZERO; n]; e += w.relaxer.as_mut().unwrap().eval_bonded(&x, &mut f); for i in 0..n { w.dyn_atoms.fapos_mut()[i].add(f[i]); } }
    (e, w.dyn_atoms.fapos()[..n].iter().map(|f| f.norm()).fold(0.0, f64::max))
}

#[test] fn minimum_is_real() {
    for (name, z) in [("pentacene", None), ("xylitol", None), ("pentacene", Some(4.0)), ("xylitol", Some(6.0)), ("nNonan_cross", Some(6.0)), ("xylitol", Some(1.0))] { for m in MODES { // last: starts deep in the wall
        let mut w = world(name, m, z); let e0 = check(&mut w); let st = w.relax(1e-4, 3000, &mut no_ext); let c = w.relaxer.as_ref().unwrap().count; let (e, f) = check(&mut w); let zm = w.dyn_atoms.apos().iter().map(|x| x.z).fold(f64::INFINITY, f64::min);
        println!("{name:14} z {z:?} {m:?}: start E {:.3} max|F| {:.2}; steps {} factor {} clipped {}; E {:.6} max|F| {:.1e}; checked E {e:.6} max|F| {f:.1e}; lowest atom {zm:.2}", e0.0, e0.1, c.outer, c.factor, c.clipped, st.e, st.fmax);
        assert!(st.converged && (e - st.e).abs() < 1e-6 && f < 1.1e-4, "{name} {m:?}");
    } }
}
/// Rotation by angle `a` around unit vector `u` through the center, then shift.
fn moved(x: &[Vec3d], u: Vec3d, a: f64, d: Vec3d) -> Vec<Vec3d> { let mut c = VEC3D_ZERO; for p in x { c.add(*p); } c = c * (1.0 / x.len() as f64); x.iter().map(|p| { let r = *p - c; c + d + r * a.cos() + u.cross(r) * a.sin() + u * (u.dot(r) * (1.0 - a.cos())) }).collect() }
/// A relaxed molecule rotated by somebody else must stay relaxed (pi vectors of MMFFsp3 have to follow).
#[test] fn rotated() {
    for name in ["pentacene", "guanine-cytosine", "xylitol"] { for m in MODES { let mut w = world(name, m, None); let e0 = w.relax(1e-4, 3000, &mut no_ext); let y = moved(w.dyn_atoms.apos(), Vec3d::new(0.6, 0.0, 0.8), 1.6, VEC3D_ZERO); w.dyn_atoms.apos_mut().copy_from_slice(&y); let c0 = w.relaxer.as_ref().unwrap().count.outer; let e1 = w.relax(1e-4, 3000, &mut no_ext);
        println!("{name} {m:?}: E {:.6}, rotated {:.6} after {} steps", e0.e, e1.e, w.relaxer.as_ref().unwrap().count.outer - c0); assert!(e0.converged && e1.converged && (e0.e - e1.e).abs() < 1e-5, "{name} {m:?}"); } }
}
/// Threads give bit by bit what one thread gives, for any number of them, and the minima are real; fixed atoms stay.
#[test] fn replicas_cpu() {
    for name in ["xylitol", "guanine-cytosine"] { for m in MODES { let nr = 96; let mut w = world(name, m, Some(5.0)); let n = w.natoms(); let x0 = replicas(&w, nr); let mut r1: Option<(Vec<Vec3d>, Vec<RelaxOut>)> = None;
        for nt in [1, 3, 0] { w.setup_relax_cpu(nt); let mut x = x0.clone(); let mut o = vec![RelaxOut::default(); nr]; let t = Instant::now(); w.relax_replicas_cpu(&mut x, 1e-3, 5000, &mut o); println!("{name:17} {m:?} {:2} threads: {:.0} us per replica, converged {}/{nr}", w.relax_pool.len(), t.elapsed().as_secs_f64() * 1e6 / nr as f64, o.iter().filter(|o| o.converged).count());
            if let Some(r) = &r1 { assert!(r.0 == x && r.1 == o, "{name} {m:?}: result depends on the number of threads, first difference in replica {:?}", (0..nr).find(|&i| r.1[i] != o[i] || r.0[i * n..(i + 1) * n] != x[i * n..(i + 1) * n])); } else { r1 = Some((x, o)); } }
        let (x, o) = r1.unwrap(); let (mut de, mut fm) = (0.0f64, 0.0f64); for i in 0..nr { assert!(o[i].converged, "{name} {m:?} replica {i}: {:?}", o[i]); w.dyn_atoms.apos_mut().copy_from_slice(&x[i * n..(i + 1) * n]); if m != BondedFFMode::Uff { continue; } let (e, f) = check(&mut w); de = de.max((e - o[i].e).abs()); fm = fm.max(f); }
        if m == BondedFFMode::Uff { println!("    checked without the solver: |dE| {de:.1e} max|F| {fm:.1e}"); } assert!(de < 1e-6 && fm < 1.1e-3);
        let mut fx = vec![false; n]; fx[0] = true; w.relaxer.as_mut().unwrap().set_fixed(&fx); w.setup_relax_cpu(0); let mut y = x0.clone(); let mut o = vec![RelaxOut::default(); nr]; w.relax_replicas_cpu(&mut y, 1e-3, 5000, &mut o); let d = (0..nr).map(|i| (y[i * n] - x0[i * n]).norm()).fold(0.0, f64::max); println!("    fixed atom moved by {d:.1e}, converged {}/{nr}", o.iter().filter(|o| o.converged).count()); assert!(d < 1e-6 && o.iter().all(|o| o.converged)); } }
}
/// Replicas with random orientation above random places of the surface.
fn replicas(w: &MolWorld, nr: usize) -> Vec<Vec3d> { let mut s = 12345u64; let mut r = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as f64 / (1u64 << 31) as f64 }; let mut x = Vec::new();
    for _ in 0..nr { let mut u = Vec3d::new(r() - 0.5, r() - 0.5, r() - 0.5); u.normalize(); let mut y = moved(w.dyn_atoms.apos(), u, 6.28 * r(), Vec3d::new(5.66 * r(), 5.66 * r(), 0.0)); let z = y.iter().map(|p| p.z).fold(f64::INFINITY, f64::min); for p in y.iter_mut() { p.z += 3.0 - z; } x.extend(y); } x }
#[cfg(feature = "opencl")] mod gpu {
    use super::*;
    /// Minima from the GPU are minima also for the CPU, checked by `eval_forces` without the solver.
    fn replicas_on_nacl(m: BondedFFMode) { for name in ["pentacene", "xylitol", "guanine-cytosine"] { let nr = 256; let mut w = world(name, m, Some(5.0)); let n = w.natoms(); w.setup_relax_gpu(nr); let mut x = replicas(&w, nr); let mut o = vec![RelaxOut::default(); nr]; w.relax_replicas(&mut x, 1e-3, 5000, &mut o);
        let conv = o.iter().filter(|o| o.converged).count(); let (mut de, mut dx, mut fm) = (0.0f64, 0.0f64, 0.0f64); for i in (0..nr).step_by(16).filter(|&i| o[i].converged) { let y = &x[i * n..(i + 1) * n]; w.dyn_atoms.apos_mut().copy_from_slice(y); let st = w.relax(2e-3, 100, &mut no_ext); let (e, f) = check(&mut w); de = de.max((e - o[i].e).abs()); fm = fm.max(f); dx = dx.max(w.dyn_atoms.apos().iter().zip(y).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max)); assert!(st.converged); }
        let em = o.iter().map(|o| o.e).fold(f64::INFINITY, f64::min); println!("{name:17} {m:?}: converged {conv}/{nr}, steps mean {:.0} max {}, lowest E {em:.4}; CPU from there: |dE| {de:.1e} |dx| {dx:.1e} max|F| {fm:.1e}", o.iter().map(|o| o.steps).sum::<usize>() as f64 / nr as f64, o.iter().map(|o| o.steps).max().unwrap());
        assert!(conv == nr && de < 1e-3 && fm < 2.1e-3, "{name} {m:?} {:?}", o.iter().find(|o| !o.converged)); } }
    #[test] fn replicas_uff() { replicas_on_nacl(BondedFFMode::Uff) }
    #[test] fn replicas_mmff() { replicas_on_nacl(BondedFFMode::Mmff) }
    #[test] fn replicas_ports() { replicas_on_nacl(BondedFFMode::Raff) }
    /// Time per replica on NaCl against the number of inner steps. Run with --ignored.
    #[test] #[ignore] fn replicas_timing() { for name in ["xylitol", "guanine-cytosine"] { for m in MODES { for ni in 1..4 { let nr = 1792; let mut w = world(name, m, Some(5.0)); let n = w.natoms(); w.relaxer.as_mut().unwrap().cfg.n_inner = ni; w.setup_relax_gpu(nr); let x0 = replicas(&w, nr); let mut x = x0.clone(); let mut o = vec![RelaxOut::default(); nr]; let t = Instant::now(); w.relax_replicas(&mut x, 1e-3, 5000, &mut o); let tg = t.elapsed().as_secs_f64() * 1e6 / nr as f64;
        let nc = 16; let t = Instant::now(); let mut sc = 0; for i in 0..nc { w.dyn_atoms.apos_mut().copy_from_slice(&x0[i * n..(i + 1) * n]); let c0 = w.relaxer.as_ref().unwrap().count.outer; w.relax(1e-3, 5000, &mut no_ext); sc += w.relaxer.as_ref().unwrap().count.outer - c0; } let tc = t.elapsed().as_secs_f64() * 1e6 / nc as f64; let mean = |f: &dyn Fn(&RelaxOut) -> f64| o.iter().map(|o| f(o)).sum::<f64>() / nr as f64;
        println!("{name}\t{m:?}\tn_inner {ni}\tconverged {}/{nr}\tsteps {:.0} (CPU {:.0})\tGN {:.0}\tmean E {:.3}\tGPU {tg:.0} us\tCPU {tc:.0} us", o.iter().filter(|o| o.converged).count(), mean(&|o| o.steps as f64), sc as f64 / nc as f64, mean(&|o| o.n_gn as f64), mean(&|o| o.e)); } } } }
}
/// Largest time step and damping for molecules on the surface. Run with --ignored.
#[test] #[ignore] fn scan_surface() {
    for (name, z) in [("nNonan_cross", 6.0), ("nHexadecan_fold", 6.0), ("xylitol", 6.0), ("pentacene", 4.0), ("guanine-cytosine", 4.0)] { for m in [BondedFFMode::Uff, BondedFFMode::Mmff] { let mut s = format!("{name:16} {m:?}:");
        for (hm, dm) in [(200.0, 0.9), (400.0, 0.9), (800.0, 0.9), (200.0, 0.97), (400.0, 0.97), (800.0, 0.97)] { let mut w = world(name, m, Some(z)); let r = w.relaxer.as_mut().unwrap(); r.cfg.h_max = hm; r.cfg.damp = dm; let st = w.relax(1e-3, 5000, &mut no_ext); s += &format!("  h{hm:.0} d{dm} {:4}{} {:.4}", w.relaxer.as_ref().unwrap().count.outer, if st.converged { "" } else { "!" }, st.e); } println!("{s}"); } }
}
#[test] fn wall_curvature() {
    let w = world("xylitol", BondedFFMode::Uff, Some(5.0)); let s = w.surface.as_ref().unwrap(); let mut sc = SurfaceScratch::new(s); let q = w.nonbonded.as_ref().unwrap().plqs.as_slice(); let h = 1e-4; let mut err = 0.0f64; let mut m = 0.0f64;
    for (i, &x) in w.dyn_atoms.apos().iter().enumerate() { let (_, _, k) = s.eval_atom_zz(x, q[i], &mut sc); let mut g = |d: f64| s.eval_atom_scratch(x + Vec3d::new(0.0, 0.0, d), q[i], &mut sc).1.z; let n = (g(-h) - g(h)) / (2.0 * h); err = err.max((k - n).abs()); m = m.max(k.abs()); }
    println!("d²E/dz² up to {m:.3} eV/Å², error against finite differences {err:.1e}"); assert!(err < 1e-7 * (1.0 + m) && m > 0.0);
}
/// Fixed atoms stay, a pulling spring is felt, atoms moved from outside are taken over.
#[test] fn fixed_pulled_moved() {
    for m in MODES { let mut w = world("nHexadecan", m, None); let n = w.natoms(); let x0 = w.dyn_atoms.apos().to_vec(); let mut fx = vec![false; n]; fx[0] = true; fx[1] = true; w.relaxer.as_mut().unwrap().set_fixed(&fx); let t = x0[n - 1] + Vec3d::new(2.0, 3.0, 1.0);
        let mut pull = |x: &[Vec3d], f: &mut [Vec3d]| { let d = t - x[n - 1]; f[n - 1].add_mul(d, 0.5); 0.25 * d.norm2() }; let st = w.relax(1e-3, 5000, &mut pull); let c = w.relaxer.as_ref().unwrap().count; let d = (0..2).map(|i| (w.dyn_atoms.apos()[i] - x0[i]).norm()).fold(0.0, f64::max);
        println!("{m:?}: {} steps, E {:.6} max|F| {:.1e}, fixed atoms moved by {d:.1e} Å, distance to the target {:.3} -> {:.3}", c.outer, st.e, st.fmax, (x0[n - 1] - t).norm(), (w.dyn_atoms.apos()[n - 1] - t).norm()); assert!(st.converged && d < 1e-6);
        let e1 = w.relax(1e-3, 5000, &mut pull).e; w.dyn_atoms.apos_mut()[n / 2].x += 0.5; let s1 = w.relax_step(&mut pull); println!("    atom moved by 0.5 Å: E {e1:.6} -> {:.6} after one step", s1.e); let s2 = w.relax(1e-3, 5000, &mut pull); println!("    relaxed again: {:.6}", s2.e); assert!(s1.e > e1 + 1e-3 && s2.converged);
    }
}
