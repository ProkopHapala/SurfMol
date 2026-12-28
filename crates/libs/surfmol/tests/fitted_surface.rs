//! Fitted folded potential of NaCl(100) (`data/surfaces/NaCl100.dat`) against a direct sum over ions, on the CPU, in the implicit solver and on the GPU.
use moltopo::{assign_uff::assign_uff_types, params::{get_reqh, Params}, topology::*, xyz::read_xyz};
use molff::{nonbonded::NonBondedFF, stiff_relax::StiffCfg};
use numtypes::{Vec3d, VEC3D_ZERO};
use std::path::PathBuf;
use surfff::{SurfaceFolded, SurfaceScratch};
use surfmol::mol_world::MolWorld;

const TOP: f64 = -3.2; // the plane z=0 is then a usual height of a flat molecule
const COUL: f64 = 14.3996;
fn data() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data") }
fn params() -> Params { let d = data(); let mut p = Params::new(); p.load_element_types(d.join("ElementTypes.dat")); p.load_atom_types(d.join("AtomTypes.dat")); p.load_bond_types(d.join("BondTypes.dat")); p.load_angle_types(d.join("AngleTypes.dat")); p.load_dihedral_types(d.join("DihedralTypes.dat")); p }
fn surface() -> SurfaceFolded { SurfaceFolded::load(&data().join("surfaces/NaCl100.dat"), TOP).unwrap() }
/// Van der Waals radius [Å] and sqrt(E) [eV] of ions in SPAMMM data/ElementTypes.dat, which the fit was made with.
fn ion(e: &str) -> (f64, f64) { match e { "Na" => (1.4915, 0.00130092313f64.sqrt()), "Cl" => (1.9735, 0.00984365166f64.sqrt()), _ => panic!("ion {e}") } }
/// Morse sum over ions of 9 x 9 cells, and the exact potential of the periodic charges (sum over plane waves), as in the fit.
fn direct(s: &SurfaceFolded, x: Vec3d, req: [f64; 4]) -> f64 {
    let a = s.morse_alpha.unwrap(); let mut e = 0.0; for i in &s.ions { let (r0, e0) = ion(&i.elem); for ix in -4..=4 { for iy in -4..=4 { let r = (x - i.pos - Vec3d::new(s.ax * ix as f64, s.by * iy as f64, 0.0)).norm(); let m = (-a * (r - r0 - req[0])).exp(); e += e0 * req[1] * (m * m - 2.0 * m); } } }
    let t = std::f64::consts::TAU; for ix in -6..=6 { for iy in -6..=6 { if (ix, iy) == (0, 0) { continue; } let (gx, gy) = (t * ix as f64 / s.ax, t * iy as f64 / s.by); let g = gx.hypot(gy); for i in &s.ions { let d = x - i.pos; e += req[2] * COUL * t / (s.ax * s.by * g) * i.q * (gx * d.x + gy * d.y).cos() * (-g * d.z.abs()).exp(); } } } e
}
fn rng() -> impl FnMut() -> f64 { let mut s = 12345u64; move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as f64 / (1u64 << 31) as f64 } }

#[test] fn against_ions() {
    let (s, p) = (surface(), params()); assert_eq!((s.nx, s.ny, s.nz, s.ions.len()), (4, 4, 7, 6)); let q: f64 = s.ions.iter().map(|i| i.q).sum(); assert!(q.abs() < 1e-12); let mut r = rng();
    for (t, charge) in [("C_R", 0.0), ("C_R", 0.2), ("O_2", 0.0), ("O_2", -0.4), ("H_", 0.0), ("H_", 0.2)] { let mut req = get_reqh(&p, t); req[2] = charge; let plq = SurfaceFolded::req2plq_morse(req, s.morse_alpha.unwrap());
        let (mut worst, mut sum, mut n, mut low) = (0.0f64, 0.0, 0, (0.0, VEC3D_ZERO)); for _ in 0..3000 { let x = Vec3d::new(4.0 * r(), 4.0 * r(), TOP + 1.5 + 6.5 * r()); let e = direct(&s, x, req); if e > 0.5 { continue; } let d = s.eval_atom(x, plq).0 - e; worst = worst.max(d.abs()); sum += d * d; n += 1; if e < low.0 { low = (e, x); } }
        println!("{t:4} charge {charge:4.1}: R {:.3} sqrt(E) {:.4}; {n} points with E < 0.5 eV: rms error {:.2} meV, largest {:.2} meV; lowest energy {:.1} meV at {:.2} Å above the ions", req[0], req[1], 1e3 * (sum / n as f64).sqrt(), 1e3 * worst, 1e3 * low.0, low.1.z - TOP); assert!(n > 1000 && worst < 0.008 && (sum / n as f64).sqrt() < 1e-3); }
}
/// Forces are the gradient of the energy, also where the straight line begins, and atoms with usual charges are pushed out of the crystal everywhere. (H with -0.4 is not: also the direct sum has its minimum at 1.0 Å above Na; see `sinking_atom`.)
#[test] fn forces_and_inside() {
    let (s, p) = (surface(), params()); let mut r = rng(); let mut sc = SurfaceScratch::new(&s); let h = 1e-5; let (mut err, mut least) = (0.0f64, f64::INFINITY);
    for (t, qs) in [("C_R", [-0.6, 0.0, 0.6]), ("O_2", [-0.834, -0.4, 0.0]), ("H_", [-0.2, 0.0, 0.45]), ("N_R", [-0.6, 0.0, 0.4])] { for q in qs { let mut req = get_reqh(&p, t); req[2] = q; let c = SurfaceFolded::req2plq_morse(req, s.morse_alpha.unwrap()); for _ in 0..2000 { let x = Vec3d::new(9.0 * r() - 4.0, 9.0 * r() - 4.0, TOP - 2.0 + 8.0 * r()); let f = s.eval_atom_scratch(x, c, &mut sc).1; let mut g = |d: Vec3d| (s.eval_atom_scratch(x - d, c, &mut sc).0 - s.eval_atom_scratch(x + d, c, &mut sc).0) / (2.0 * h); let n = Vec3d::new(g(Vec3d::new(h, 0.0, 0.0)), g(Vec3d::new(0.0, h, 0.0)), g(Vec3d::new(0.0, 0.0, h)));
        err = err.max((n - f).norm() / (1.0 + f.norm())); if x.z < s.zmin { least = least.min(f.z); } } } }
    println!("force against finite differences: relative error {err:.1e}; weakest push upwards inside {least:.2} eV/Å"); assert!(err < 1e-5 && least > 0.0);
}
/// Molecule above the surface as an application sets it up; charges by element, made neutral.
fn world(name: &str, z: f64) -> MolWorld {
    let (d, par) = (data(), params()); let xyz = read_xyz(&d.join(format!("xyz/{name}.xyz"))).unwrap(); let (el, mut x) = (xyz.elems, xyz.apos); let n = x.len(); let rc: Vec<f64> = el.iter().map(|e| par.get_element_type(e).unwrap().r_cov).collect(); let mut bonds = Vec::new(); for i in 0..n { for j in 0..i { if (x[i] - x[j]).norm() < 1.25 * (rc[i] + rc[j]) { bonds.push([j as i32, i as i32]); } } }
    let mut c = VEC3D_ZERO; for p in &x { c.add(*p); } c = c * (1.0 / n as f64); for p in x.iter_mut() { *p = *p - c; p.z += TOP + z; }
    let mut w = MolWorld::from_topology(&Topology { angles: build_angles_from_bonds(n as i32, &bonds), dihedrals: build_dihedrals_from_bonds(&bonds), inversions: build_inversions_from_bonds(n as i32, &bonds), apos: x, bonds }); let ty = assign_uff_types(&el, &w.dyn_atoms.neighs().iter().map(|q| q.as_array()).collect::<Vec<_>>()); w.setup_uff_params(&par, &ty); w.bake_angle_neighs(); w.bake_dihedral_neighs(); w.bake_inversion_neighs(); w.map_atom_interactions();
    let q: Vec<f64> = el.iter().map(|e| match e.as_str() { "H" => 0.1, "O" => -0.25, _ => 0.0 }).collect(); let nc = el.iter().filter(|e| *e == "C").count() as f64; let qc = -q.iter().sum::<f64>() / nc; let mut nb = NonBondedFF::new(n); for i in 0..n { let mut r = get_reqh(&par, &ty[i]); r[2] = if el[i] == "C" { qc } else { q[i] }; nb.reqs.as_mut_slice()[i] = r; } nb.make_second_neighs(w.dyn_atoms.neighs(), n); w.nonbonded = Some(nb);
    w.load_surface(&d.join("surfaces/NaCl100.dat"), TOP).unwrap(); w.setup_relax_uff(StiffCfg::default()); w
}
fn height(w: &MolWorld) -> f64 { w.dyn_atoms.apos().iter().map(|x| x.z - TOP).sum::<f64>() / w.natoms() as f64 }

/// The implicit solver finds a real minimum, from above, from close by, and from inside of the crystal.
#[test] fn relaxed() {
    for name in ["PTCDA", "pentacene", "xylitol"] { for z in [5.0, 3.0, 0.5] { let mut w = world(name, z); let st = w.relax(1e-4, 4000, &mut |_, _| 0.0); let steps = w.relaxer.as_ref().unwrap().count.outer; w.dyn_atoms.clean_force(); let e = w.eval_forces(); let f = w.dyn_atoms.fapos()[..w.natoms()].iter().map(|f| f.norm()).fold(0.0, f64::max); let low = w.dyn_atoms.apos().iter().map(|x| x.z - TOP).fold(f64::INFINITY, f64::min);
        println!("{name:10} from {z:.1} Å: {steps} steps, E {:.4}, with the surface {:.4} eV, mean height {:.2} Å, lowest atom {low:.2} Å; checked by eval_forces: dE {:.1e}, max|F| {f:.1e}", st.e, e.5, height(&w), e.0 + e.1 + e.2 + e.3 + e.4 + e.5 - st.e); assert!(st.converged && f < 1.1e-4 && (e.0 + e.1 + e.2 + e.3 + e.4 + e.5 - st.e).abs() < 1e-6 && low > 1.5 && e.5 < -0.2); } }
}
#[test] #[should_panic(expected = "would sink into the surface")] fn sinking_atom() { let mut w = world("xylitol", 4.0); let i = w.nonbonded.as_ref().unwrap().reqs.as_slice().iter().position(|r| r[2] == 0.1).unwrap(); w.nonbonded.as_mut().unwrap().reqs.as_mut_slice()[i][2] = -0.4; w.load_surface(&data().join("surfaces/NaCl100.dat"), TOP).unwrap(); }
#[test] #[should_panic(expected = "made for another surface")] fn wrong_coefficients() { let mut w = world("xylitol", 4.0); w.nonbonded.as_mut().unwrap().make_plqs(2.0); w.eval_forces(); }

#[cfg(feature = "opencl")] #[test] fn gpu() {
    use molff::stiff_relax::RelaxOut; let nr = 256; let mut w = world("PTCDA", 4.0); let n = w.natoms(); let mut r = rng(); let x0: Vec<Vec3d> = (0..nr).flat_map(|i| { let (a, dx, dy, dz) = (6.28 * r(), 4.0 * r(), 4.0 * r(), if i % 8 == 0 { -3.0 } else { r() }); let (s, c) = a.sin_cos(); w.dyn_atoms.apos().iter().map(move |p| Vec3d::new(c * p.x - s * p.y + dx, s * p.x + c * p.y + dy, p.z + dz)).collect::<Vec<_>>() }).collect();
    let mut out = [vec![RelaxOut::default(); nr], vec![RelaxOut::default(); nr]]; let mut x = [x0.clone(), x0]; w.setup_relax_gpu(nr); let t = std::time::Instant::now(); w.relax_replicas(&mut x[0], 1e-3, 4000, &mut out[0]); let tg = t.elapsed().as_secs_f64(); let m = 32; w.setup_relax_cpu(2); let t = std::time::Instant::now(); w.relax_replicas_cpu(&mut x[1][..m * n], 1e-3, 4000, &mut out[1][..m]); let tc = t.elapsed().as_secs_f64();
    let conv = out[0].iter().filter(|o| o.converged).count(); let (mut de, mut fm) = (0.0f64, 0.0f64); for i in 0..nr { if !out[0][i].converged { println!("replica {i}: {:?}", out[0][i]); continue; } w.dyn_atoms.apos_mut().copy_from_slice(&x[0][i * n..(i + 1) * n]); w.dyn_atoms.clean_force(); let e = w.eval_forces(); de = de.max((e.0 + e.1 + e.2 + e.3 + e.4 + e.5 - out[0][i].e).abs()); fm = fm.max(w.dyn_atoms.fapos()[..n].iter().map(|f| f.norm()).fold(0.0, f64::max)); }
    let best = |o: &[RelaxOut]| o.iter().filter(|o| o.converged).map(|o| o.e).fold(f64::INFINITY, f64::min); println!("PTCDA on {}: {conv}/{nr} converged, {:.0} us each; checked in f64: energy error {de:.1e} eV, max|F| {fm:.1e}; lowest E {:.4}; CPU (2 threads) {:.0} us each, lowest of {m} {:.4}", w.relax_gpu.as_ref().unwrap().ocl.device(), tg * 1e6 / nr as f64, best(&out[0]), tc * 1e6 / m as f64, best(&out[1][..m]));
    assert!(conv == nr && de < 1e-3 && fm < 3e-3);
}
