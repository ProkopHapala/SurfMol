//! Relaxation of hydrogen-bonded dimers with the correction of Paolo Nicolini (`molff::pn`) as the whole non-bonded model: UFF or MMFFsp3 bonded terms from `MolWorld`, PN given to `MolWorld::relax` as soft force.
//! Sites are not particles here: `PnSystem::eval` places them from the atoms and gives their forces back to the atoms, so the solver and the bonded forcefields are unchanged.
//! Printed: types (with atoms typed by extrapolation), steps, the minimum checked without the solver, hydrogen bonds before and after, binding energy by term, time of the site pass against the pair pass.
//! Asserted: convergence, that the minimum is real, that the dimer is bound. Lengths have no reference here: compare with `notes/reports/2026-12-25_hbond_length_debug.md`.
//! Relaxed geometries: `debug/relax_hbond_pn/*.xyz`
use moltopo::{assign_pn::assign_pn_types, assign_uff::assign_uff_types, params::Params, topology::*, xyz::{read_xyz, write_xyz_frame}};
use molff::{pn::{PnParams, PnSystem}, stiff_relax::StiffCfg};
use numtypes::{Vec3d, VEC3D_ZERO};
use std::{path::PathBuf, time::Instant};
use surfmol::{mol_world::{BondedFFMode, MolWorld}, relax::load_mmff_params};

fn root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..") }
/// Molecule of the fit: types, positions, RESP charges.
fn fit(name: &str) -> (Vec<String>, Vec<Vec3d>, Vec<f64>) { let s = read_xyz(&root().join(format!("data/hbond_pn/mol/{name}.xyz"))).expect("molecule of the fit"); (s.elems, s.apos, s.charges) }
fn bonds(el: &[String], x: &[Vec3d], par: &Params) -> Vec<[i32; 2]> { let rc: Vec<f64> = el.iter().map(|e| par.get_element_type(e).unwrap_or_else(|| panic!("element '{e}'")).r_cov).collect(); let mut b = Vec::new(); for i in 0..x.len() { for j in 0..i { if (x[i] - x[j]).norm() < rc[i] + rc[j] + 0.4 { b.push([j as i32, i as i32]); } } } b }
/// Rotation that takes unit vector a to b, applied to x.
fn rot_to(a: Vec3d, b: Vec3d, x: Vec3d) -> Vec3d { let (w, c) = (a.cross(b), a.dot(b)); assert!(c > -1.0 + 1e-9, "rot_to: opposite vectors"); let wx = w.cross(x); x + wx + w.cross(wx) * (1.0 / (1.0 + c)) }

struct Sys { name: &'static str, el: Vec<String>, x: Vec<Vec3d>, q: Vec<f64>, q_fit: Option<&'static str>, charges: &'static str } // q_fit: take charges by type from this molecule of the fit

/// Two waters of the fit, H of the second 1.9 Å from O of the first along its lone pair.
fn water_dimer(par: &Params, at: &Params, pn: &PnParams) -> Sys {
    let (t, x, q) = fit("H2O"); let el: Vec<String> = t.iter().map(|t| t[..1].to_string()).collect(); let s = PnSystem::build(&t, &q, &bonds(&el, &x, par), at, pn); let mut xs = s.scratch().x; s.place(&x, &mut xs);
    let site = |e: &str| { let k = s.sites.iter().position(|k| el[k.at[0] as usize] == e).unwrap(); let i = s.sites[k].at[0] as usize; let mut u = xs[s.nreal + k] - x[i]; u.normalize(); (i, u) }; let ((io, ua), (ih, uh)) = (site("O"), site("H"));
    let mut y = x.clone(); y.extend(x.iter().map(|&p| rot_to(uh, ua * -1.0, p - x[ih]) + ua * 1.9 + x[io])); Sys { name: "water_dimer", el: [el.clone(), el].concat(), x: y, q: [q.clone(), q].concat(), q_fit: None, charges: "RESP of the fit" }
}
fn from_xyz(name: &'static str, q_fit: Option<&'static str>, charges: &'static str) -> Sys { let s = read_xyz(&root().join(format!("data/xyz/{name}.xyz"))).expect("xyz"); Sys { name, el: s.elems, x: s.apos, q: s.charges, q_fit, charges } }

/// Hydrogen bonds X-H..Y between molecules, H..Y < 2.6 Å: "X..Y length (angle at H)".
fn hbonds(el: &[String], x: &[Vec3d], ng: &[[i32; 4]], mol: &[usize]) -> String {
    let (pol, mut out) = (|i: usize| el[i] == "N" || el[i] == "O", Vec::new());
    for h in 0..x.len() { if el[h] != "H" || ng[h][0] < 0 { continue; } let d = ng[h][0] as usize; if !pol(d) { continue; }
        for a in 0..x.len() { if pol(a) && mol[a] != mol[h] && (x[a] - x[h]).norm() < 2.6 { let (u, v) = (x[d] - x[h], x[a] - x[h]); out.push(format!("{}{d}-H..{}{a} {:.3} ({:.0} deg)", el[d], el[a], (x[a] - x[d]).norm(), u.cross(v).norm().atan2(u.dot(v)).to_degrees())); } } }
    if out.is_empty() { "none".into() } else { out.join(", ") }
}

/// Tables of UFF, of MMFFsp3, of the correction.
fn tables() -> (Params, Params, PnParams) { let d = root().join("data"); let mut par = Params::new(); par.load_element_types(d.join("ElementTypes.dat")); par.load_atom_types(d.join("AtomTypes.dat")); par.load_bond_types(d.join("BondTypes.dat")); par.load_angle_types(d.join("AngleTypes.dat")); par.load_dihedral_types(d.join("DihedralTypes.dat")); (par, load_mmff_params(&d), PnParams::load(&d.join("hbond_pn/EpairTypes.dat"))) }
/// World ready for `setup_relax_hbond`, neighbors, molecule of each atom, charges.
fn world(s: &Sys, par: &Params) -> (MolWorld, Vec<[i32; 4]>, Vec<usize>, Vec<f64>) {
    let (n, b) = (s.el.len(), bonds(&s.el, &s.x, par)); let mut w = MolWorld::from_topology(&Topology { angles: build_angles_from_bonds(n as i32, &b), dihedrals: build_dihedrals_from_bonds(&b), inversions: build_inversions_from_bonds(n as i32, &b), apos: s.x.clone(), bonds: b });
    let ng: Vec<[i32; 4]> = w.dyn_atoms.neighs()[..n].iter().map(|q| q.as_array()).collect(); let uff = assign_uff_types(&s.el, &ng); w.setup_uff_params(par, &uff); w.bake_angle_neighs(); w.bake_dihedral_neighs(); w.bake_inversion_neighs(); w.map_atom_interactions();
    let q: Vec<f64> = match s.q_fit { None => s.q.clone(), Some(m) => { let ty = assign_pn_types(&s.el, &ng, &uff).unwrap_or_else(|e| panic!("{}: {e}", s.name)).0; let (t, _, q) = fit(m); ty.iter().map(|a| q[t.iter().position(|b| b == a).unwrap_or_else(|| panic!("{}: type {a} is not in {m} of the fit", s.name))]).collect() } };
    let mut mol = vec![usize::MAX; n]; for i in 0..n { if mol[i] == usize::MAX { mol[i] = i; let mut st = vec![i]; while let Some(a) = st.pop() { for &j in ng[a].iter().filter(|&&j| j >= 0) { if mol[j as usize] == usize::MAX { mol[j as usize] = i; st.push(j as usize); } } } } } (w, ng, mol, q)
}
/// Energy and largest force (atoms, sites, pi vectors) of the state of the solver, by code that is not the solver: UFF with sites by `Uff::eval_forces`, a new `MmffSp3`, pairs by `PnSystem::eval_particles`.
fn check_sites(w: &MolWorld, mode: BondedFFMode, el: &[String], types: &[String], at: &Params) -> (f64, f64, molff::pn::PnEnergy) {
    use molff::{mmffsp3::MmffSp3, stiff_relax::StiffFF}; let pn = &w.pn.as_ref().unwrap().0; let (n, m) = (pn.nreal, pn.reqs.len()); let x = &w.relaxer.as_ref().unwrap().x; let mut f = vec![VEC3D_ZERO; x.len()]; let (ng, nbs) = (&w.dyn_atoms.neighs()[..n], &w.dyn_atoms.neigh_bs()[..n]);
    let eb = if mode == BondedFFMode::Uff { let (mut u, g, gb) = pn.uff_with_sites(&w.uff, ng, nbs, types, at); let e = u.eval_forces(x, &mut f, &g, &gb); e.0 + e.1 + e.2 + e.3 } else { MmffSp3::new_pn(el, types, &x[..n], ng, at, pn).0.eval_stiff(x, &mut f) };
    let e = pn.eval_particles(&x[..m], &mut f[..m]); (eb + e.total(), f.iter().map(|f| f.norm()).fold(0.0, f64::max), e)
}

/// The model of production: sites are particles on springs, `MolWorld::setup_relax_hbond`; next to it sites as functions of atoms (`dimers` below), with the same definition of binding.
/// Binding energy = total energy of the relaxed dimer minus that of the relaxed molecules 100 Å apart, so with strain of molecules and springs; terms are of the non-bonded energy, "bonded" is the rest.
#[test] fn dimers_with_sites_on_springs() {
    let (par, at, pnp) = tables(); let out = root().join("debug/relax_hbond_pn"); std::fs::create_dir_all(&out).expect("debug/relax_hbond_pn"); let mut bad = Vec::new();
    let systems = [water_dimer(&par, &at, &pnp), from_xyz("formic_dimer", Some("HCOOH"), "RESP"), from_xyz("guanine-cytosine", None, "xyz"), from_xyz("adenine-thymine", None, "xyz")];
    // Kpp of carbonyl O (O3, O4) is 2.0 in our table, the value of C_2 (user, 2026-12-30). FireCore and Paolo's table have 0, where the pi vector of O and its sites turn freely about C=O in MMFFsp3; the last variant shows that state, only here.
    let mut at2 = tables().1; let mut set = 0; for t in at2.atom_types.iter_mut().filter(|t| t.name == "O3" || t.name == "O4") { assert_eq!(t.k_pp, 2.0, "Kpp of {} in data/AtomTypes_MMFFsp3.dat", t.name); t.k_pp = 0.0; set += 1; } assert_eq!(set, 2);
    for s in &systems { println!("\n{}", s.name); for (mode, springs, kpp) in [(BondedFFMode::Uff, false, false), (BondedFFMode::Uff, true, false), (BondedFFMode::Mmff, false, false), (BondedFFMode::Mmff, true, false), (BondedFFMode::Mmff, true, true)] { { let at = if kpp { &at2 } else { &at };
        let (mut w, ng, mol, q) = world(s, &par); let n = s.el.len(); let ty = assign_pn_types(&s.el, &ng, &assign_uff_types(&s.el, &ng)).unwrap().0; let pn = PnSystem::build(&ty, &q, &bonds(&s.el, &s.x, &par), &at, &pnp); let mut sc = pn.scratch();
        let mut run = |w: &mut MolWorld, x: &[Vec3d]| { w.dyn_atoms.apos_mut()[..n].copy_from_slice(x); let c0 = w.relaxer.as_ref().unwrap().count.outer; let mut go = |w: &mut MolWorld| if springs { w.relax(1e-4, 5000, &mut |_, _| 0.0) } else { w.relax(1e-4, 5000, &mut |x, f| pn.eval(x, f, &mut sc).total()) }; let a = go(w); let ns = w.relaxer.as_ref().unwrap().count.outer - c0;
            let r = w.relaxer.as_mut().unwrap(); let mut y = r.x.clone(); let mut rg = molff::stiff_bench::Rng(5); let np = r.mass.len(); for (i, p) in y.iter_mut().enumerate() { *p = *p + rg.vec() * if i < n { 0.03 } else { 0.1 }; if i >= np { p.normalize(); } } r.set_positions(&y); w.dyn_atoms.apos_mut()[..n].copy_from_slice(&y[..n]); // planar molecules start on a saddle by symmetry: disturb and relax again
            let b = go(w); println!("    disturbed and relaxed again: E {:.6} -> {:.6}", a.e, b.e); (b, ns) };
        if springs { w.setup_relax_hbond(mode, &s.el, None, &q, &at, &pnp, StiffCfg::default()).unwrap_or_else(|e| panic!("{}: {e}", s.name)); } else if mode == BondedFFMode::Uff { w.setup_relax_uff(StiffCfg::default()) } else { w.setup_relax_mmff(&s.el, &at, StiffCfg::default()) }
        let (st, steps) = run(&mut w, &s.x); let x = w.dyn_atoms.apos()[..n].to_vec(); let mut chk = String::new(); let mut disp = String::new();
        let terms = |w: &MolWorld| if springs { check_sites(w, mode, &s.el, &ty, &at).2 } else { pn.eval(&w.dyn_atoms.apos()[..n], &mut vec![VEC3D_ZERO; n], &mut pn.scratch()) }; let e1 = terms(&w);
        if springs { let (e, f, _) = check_sites(&w, mode, &s.el, &ty, &at); chk = format!("; checked E {e:.6} max|F| {f:.1e}"); if !(st.converged && (e - st.e).abs() < 1e-6 && f < 1.1e-4) { bad.push(format!("{} {mode:?}: converged {}, E {:.7} checked {e:.7}, max|F| {f:.2e}", s.name, st.converged, st.e)); }
            w.dyn_atoms.clean_force(); let ef = w.eval_forces(); assert!((ef.0 + ef.4 - st.e).abs() < 1e-6, "eval_forces {ef:?} solver {}", st.e); let mut ideal = pn.scratch().x; pn.place(&x, &mut ideal); let xs = w.relax_sites();
            let co: Vec<String> = (0..xs.len()).filter(|&k| ty[pn.host(k)] == "O3" || ty[pn.host(k)] == "O4").map(|k| { let h = pn.host(k); let c = ng[h][0] as usize; let (z, a, b) = (x[h] - x[c], xs[k] - x[h], ideal[n + k] - x[h]); let p = |v: Vec3d| v - z * (v.dot(z) / z.norm2()); let (a, b) = (p(a), p(b)); format!("{}{h} {:.1}", ty[h], a.cross(b).norm().atan2(a.dot(b)).to_degrees()) }).collect();
            let mut far: Vec<(f64, String)> = (0..xs.len()).map(|k| { let h = pn.host(k); let (u, v) = (xs[k] - x[h], ideal[n + k] - x[h]); let d = (xs[k] - ideal[n + k]).norm(); (d, format!("{}{h} {d:.2} Å (length {:.2}, {:.0} deg)", ty[h], u.norm(), u.cross(v).norm().atan2(u.dot(v)).to_degrees())) }).collect(); let mean = far.iter().map(|f| f.0).sum::<f64>() / far.len() as f64; far.sort_by(|a, b| b.0.total_cmp(&a.0)); disp = format!("\n      sites from ideal: mean {mean:.3}, largest {}", far.iter().take(4).map(|f| f.1.clone()).collect::<Vec<_>>().join(", ")); if !co.is_empty() { disp += &format!("\n      carbonyl sites, rotation about C=O [deg]: {}", co.join(", ")); } }
        let apart: Vec<Vec3d> = (0..n).map(|i| if mol[i] == 0 { x[i] } else { x[i] + Vec3d::new(100.0, 0.0, 0.0) }).collect(); let (s0, _) = run(&mut w, &apart); let e0 = terms(&w); let b: Vec<f64> = e1.terms().iter().zip(e0.terms()).map(|(a, b)| (a - b) * 1e3).collect(); let bt = (st.e - s0.e) * 1e3;
        println!("  {mode:?} {}: {}\n      binding {bt:.1} meV = vdW {:.1} + Coulomb {:.1} + H2 {:.1} + SR {:.1} + bonded {:.1}; {steps} steps, E {:.6}{chk}{disp}", if kpp { "springs, Kpp(O3,O4)=0 as FireCore" } else if springs { "springs  " } else { "functions" }, hbonds(&s.el, &x, &ng, &mol), b[0], b[1], b[2], b[3], bt - b.iter().sum::<f64>(), st.e);
        if springs { write_xyz_frame(&out.join(format!("{}_{mode:?}_springs.xyz", s.name)), &s.el, &x, &format!("{} {mode:?} + PN, sites on springs, E {:.6} eV, binding {:.4} eV", s.name, st.e, bt * 1e-3), false).expect("write xyz"); }
        if !(st.converged && s0.converged && bt < 0.0) { bad.push(format!("{} {mode:?} springs {springs}: converged {} {}, binding {bt} meV", s.name, st.converged, s0.converged)); } } } }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Methylamine N-H.. next to water: the lone pair of N points away from water at the start, and an external force on N drives it through the plane of its neighbors and back. Prints height of N above that plane, of its site, energy.
/// The site has inertia: between two steps it may not jump as it does when it is a function of atoms.
#[test] fn amine_inversion() {
    let (par, at, pnp) = tables(); let ((ta, xa, qa), (_, xw, qw)) = (fit("NH3"), fit("H2O")); let el: Vec<String> = ta.iter().map(|t| t[..1].to_string()).chain(["O", "H", "H"].map(String::from)).collect(); let n = 7;
    let mut c = VEC3D_ZERO; for h in 1..4 { c.add(xa[h] * (1.0 / 3.0)); } let mut u = (xa[2] - xa[1]).cross(xa[3] - xa[1]); u.normalize(); if u.dot(xa[0] - c) < 0.0 { u = u * -1.0; } // N above the plane of H along u
    let mut x: Vec<Vec3d> = xa.clone(); x[0] = c + u * 0.02; let i = xw.iter().map(|&p| rot_to((xw[1] - xw[0]) * (1.0 / (xw[1] - xw[0]).norm()), u, p - xw[0]) + c - u * 3.9); x.extend(i); // N almost flat, on the far side of water, whose H points to it
    let s = Sys { name: "ammonia-water", el: el.clone(), x, q: [qa, qw].concat(), q_fit: None, charges: "RESP" }; let mut bad = Vec::new();
    let hand = if (xa[2] - xa[1]).cross(xa[3] - xa[1]).dot(u) > 0.0 { 1.0 } else { -1.0 }; let normal = |x: &[Vec3d]| { let mut m = (x[2] - x[1]).cross(x[3] - x[1]) * hand; m.normalize(); m }; // from the order of the three H: turns with the molecule, so a rotation is not taken for an inversion
    let height = |x: &[Vec3d], p: Vec3d| { let m = normal(x); let mut c = VEC3D_ZERO; for h in 1..4 { c.add(x[h] * (1.0 / 3.0)); } m.dot(p - c) };
    for mode in [BondedFFMode::Uff, BondedFFMode::Mmff] { let (mut w, ng, _, q) = world(&s, &par); w.setup_relax_hbond(mode, &el, None, &q, &at, &pnp, StiffCfg::default()).unwrap(); let ty = assign_pn_types(&el, &ng, &assign_uff_types(&el, &ng)).unwrap().0; let pn = w.pn.as_ref().unwrap().0.clone(); let k = (0..pn.nsites()).find(|&k| pn.host(k) == 0).unwrap();
        let (mut hs, mut jump, mut jid, mut old, mut oldid, mut dn) = (Vec::new(), 0.0f64, 0.0f64, VEC3D_ZERO, VEC3D_ZERO, 0.0f64); let mut ideal = pn.scratch().x; let mut xo = s.x.clone();
        for (phase, fz) in [("free", 0.0), ("pushed to water", -12.0), ("free", 0.0), ("pushed away", 12.0), ("free", 0.0)] { let mut st = None; for it in 0..400 {
                let r = w.relax_step(&mut |x: &[Vec3d], f: &mut [Vec3d]| { let g = normal(x) * fz; f[0].add(g); for h in 1..4 { f[h].sub(g * (1.0 / 3.0)); } -(g.dot(x[0]) - (g.dot(x[1]) + g.dot(x[2]) + g.dot(x[3])) / 3.0) }); assert!(r.e.is_finite() && r.fmax.is_finite());
                let x = w.dyn_atoms.apos()[..n].to_vec(); pn.place(&x, &mut ideal); let (a, b) = (w.relax_sites()[k] - x[0], ideal[n + k] - x[0]); if !hs.is_empty() || it > 0 { jump = jump.max((a - old).norm()); jid = jid.max((b - oldid).norm()); dn = dn.max((x[0] - xo[0]).norm()); } old = a; oldid = b; xo = x.clone(); hs.push(height(&x, x[0])); st = Some((r, it + 1)); if r.fmax < 1e-4 { break; } }
            let (r, it) = st.unwrap(); let x = &w.dyn_atoms.apos()[..n]; println!("{mode:?} {phase:16}: {it:3} steps, E {:.5} max|F| {:.1e}; N {:+.3} Å above the plane of H, its site {:+.3}, ideal site {:+.3}; N..O {:.3}", r.e, r.fmax, height(x, x[0]), height(x, w.relax_sites()[k]), height(x, ideal[n + k]), (x[0] - x[4]).norm());
            if phase == "free" { let (e, f, _) = check_sites(&w, mode, &el, &ty, &at); println!("     checked without the solver: dE {:.1e} max|F| {f:.1e}", e - r.e); if !(r.fmax < 1e-4 && (e - r.e).abs() < 1e-6 && f < 1.1e-4) { bad.push(format!("{mode:?} {phase}: E {:.6} checked {e:.6} max|F| {f:.1e} in {it} steps", r.e)); } } }
        println!("  {mode:?}: N crossed the plane {} times; largest move of the site relative to N in one step: on springs {jump:.2} Å, as a function of atoms {jid:.2} Å; of N {dn:.2} Å", hs.windows(2).filter(|h| h[0] * h[1] < 0.0).count());
        // energy along a straight path of N through the plane, sites kept where they are: smooth; function of atoms: jump
        let x0 = w.relaxer.as_ref().unwrap().x.clone(); let hn = height(&x0, x0[0]); let nx = |t: f64| { let mut y = x0.clone(); y[0] = x0[0] + normal(&x0) * (t - hn); y }; let m = pn.reqs.len(); let (mut g, mut worst, mut wf, mut last) = (vec![VEC3D_ZERO; m], 0.0f64, 0.0f64, None::<(f64, f64)>);
        for j in -100..=100 { let y = nx(j as f64 * 1e-3 + 5e-4); g.fill(VEC3D_ZERO); let e = pn.eval_particles(&y[..m], &mut g).total(); let ef = pn.eval(&y[..n], &mut vec![VEC3D_ZERO; n], &mut pn.scratch()).total(); if let Some((a, b)) = last { worst = worst.max((e - a).abs()); wf = wf.max((ef - b).abs()); } last = Some((e, ef)); }
        println!("  {mode:?}: non-bonded energy along N through the plane in steps of 0.001 Å: largest change per step, sites as particles {:.2e} eV, as functions of atoms {:.2e} eV", worst, wf); if worst > 1e-2 { bad.push(format!("{mode:?}: energy jumps by {worst:.2e}")); } }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// `MolWorld` with many replicas: threads give the same as one thread, the GPU (feature opencl) the same energies as threads, fixed atoms stay, on a surface too; the plain setup after it has no sites.
#[test] fn replicas_with_sites() {
    use molff::stiff_relax::RelaxOut; let (par, at, pnp) = tables(); let s = from_xyz("guanine-cytosine", None, "xyz"); let n = s.el.len(); let nr = 64;
    for mode in [BondedFFMode::Uff, BondedFFMode::Mmff] { for fixed in [false, true] { let (mut w, _, _, q) = world(&s, &par); w.setup_relax_hbond(mode, &s.el, None, &q, &at, &pnp, StiffCfg::default()).unwrap(); assert_eq!(w.natoms(), n); if fixed { w.relaxer.as_mut().unwrap().set_fixed(&(0..n).map(|i| i < 2).collect::<Vec<_>>()); }
        let mut rg = molff::stiff_bench::Rng(9); let x0: Vec<Vec3d> = (0..nr).flat_map(|_| s.x.iter().map(|x| *x + rg.vec() * 0.1).collect::<Vec<_>>()).collect(); let mut res: Vec<(Vec<Vec3d>, Vec<RelaxOut>)> = Vec::new();
        for nt in [1, 4] { w.setup_relax_cpu(nt); let mut x = x0.clone(); let mut o = vec![RelaxOut::default(); nr]; w.relax_replicas_cpu(&mut x, 1e-3, 3000, &mut o); res.push((x, o)); } assert!(res[0] == res[1], "{mode:?}: threads differ"); let (x, o) = &res[0];
        let moved = |x: &[Vec3d]| if fixed { (0..nr).map(|r| (x[r * n] - x0[r * n]).norm().max((x[r * n + 1] - x0[r * n + 1]).norm())).fold(0.0, f64::max) } else { 0.0 }; println!("{mode:?} fixed {fixed}: CPU converged {}/{nr}, mean E {:.5}, fixed atoms moved by {:.1e}", o.iter().filter(|o| o.converged).count(), o.iter().map(|o| o.e).sum::<f64>() / nr as f64, moved(x)); assert!(o.iter().all(|o| o.converged) && moved(x) < 1e-6);
        #[cfg(feature = "opencl")] { w.setup_relax_gpu(nr); let mut y = x0.clone(); let mut p = vec![RelaxOut::default(); nr]; w.relax_replicas(&mut y, 1e-3, 3000, &mut p); let de = p.iter().zip(o).map(|(a, b)| (a.e - b.e).abs()).fold(0.0, f64::max); let same = p.iter().zip(o).filter(|(a, b)| (a.e - b.e).abs() < 2e-3).count(); println!("    GPU: converged {}/{nr}, same energy as CPU {same}/{nr}, largest difference {de:.1e} eV, fixed atoms moved by {:.1e}", p.iter().filter(|o| o.converged).count(), moved(&y)); assert!(p.iter().all(|o| o.converged) && same == nr && moved(&y) < 1e-6); }
    } }
    let (mut w, _, _, q) = world(&s, &par); w.setup_relax_hbond(BondedFFMode::Uff, &s.el, None, &q, &at, &pnp, StiffCfg::default()).unwrap(); assert!(w.pn.is_some() && w.relax_sites().len() == 14); w.setup_relax_uff(StiffCfg::default()); assert!(w.pn.is_none() && w.relax_sites().is_empty());
}

#[test] fn dimers() {
    let d = root().join("data"); let mut par = Params::new(); par.load_element_types(d.join("ElementTypes.dat")); par.load_atom_types(d.join("AtomTypes.dat")); par.load_bond_types(d.join("BondTypes.dat")); par.load_angle_types(d.join("AngleTypes.dat")); par.load_dihedral_types(d.join("DihedralTypes.dat"));
    let (at, pnp) = (load_mmff_params(&d), PnParams::load(&d.join("hbond_pn/EpairTypes.dat"))); let out = root().join("debug/relax_hbond_pn"); std::fs::create_dir_all(&out).expect("debug/relax_hbond_pn");
    let systems = [water_dimer(&par, &at, &pnp), from_xyz("formic_dimer", Some("HCOOH"), "RESP of the fit, by type"), from_xyz("guanine-cytosine", None, "of data/xyz, origin unknown"), from_xyz("adenine-thymine", None, "of data/xyz, origin unknown")];
    for s in &systems { for mode in [BondedFFMode::Uff, BondedFFMode::Mmff] {
        let (n, b) = (s.el.len(), bonds(&s.el, &s.x, &par)); let mut w = MolWorld::from_topology(&Topology { angles: build_angles_from_bonds(n as i32, &b), dihedrals: build_dihedrals_from_bonds(&b), inversions: build_inversions_from_bonds(n as i32, &b), apos: s.x.clone(), bonds: b.clone() });
        let ng: Vec<[i32; 4]> = w.dyn_atoms.neighs()[..n].iter().map(|q| q.as_array()).collect(); let uff = assign_uff_types(&s.el, &ng); let (ty, extra) = assign_pn_types(&s.el, &ng, &uff).unwrap_or_else(|e| panic!("{}: no types of the correction: {e}", s.name));
        let q: Vec<f64> = match s.q_fit { None => s.q.clone(), Some(m) => { let (t, _, q) = fit(m); ty.iter().map(|a| q[t.iter().position(|b| b == a).unwrap_or_else(|| panic!("{}: type {a} is not in {m} of the fit", s.name))]).collect() } };
        let mut mol = vec![usize::MAX; n]; for i in 0..n { if mol[i] == usize::MAX { mol[i] = i; let mut st = vec![i]; while let Some(a) = st.pop() { for &j in ng[a].iter().filter(|&&j| j >= 0) { if mol[j as usize] == usize::MAX { mol[j as usize] = i; st.push(j as usize); } } } } }
        let qm: f64 = (0..n).filter(|&i| mol[i] == 0).map(|i| q[i]).sum(); assert!(q.iter().any(|&v| v != 0.0), "{}: all charges are zero", s.name);
        let pn = PnSystem::build(&ty, &q, &b, &at, &pnp); let mut sc = pn.scratch();
        if mode == BondedFFMode::Uff { println!("\n{}: {n} atoms, {} sites, charges {} (first molecule {qm:+.4} e), {} atoms typed by extrapolation\n  types {}", s.name, pn.nsites(), s.charges, extra.len(), ty.join(" ")); for e in &extra { println!("    atom {} {}: {}", e.ia, e.typ, e.why); }
            println!("  start        {}", hbonds(&s.el, &s.x, &ng, &mol)); }
        w.setup_uff_params(&par, &uff); w.bake_angle_neighs(); w.bake_dihedral_neighs(); w.bake_inversion_neighs(); w.map_atom_interactions();
        if mode == BondedFFMode::Uff { w.setup_relax_uff(StiffCfg::default()) } else { w.setup_relax_mmff(&s.el, &at, StiffCfg::default()) }
        let t = Instant::now(); let st = w.relax(1e-4, 5000, &mut |x, f| pn.eval(x, f, &mut sc).total()); let (dt, c) = (t.elapsed().as_secs_f64(), w.relaxer.as_ref().unwrap().count);
        w.dyn_atoms.clean_force(); let eb = w.eval_forces(); let x = w.dyn_atoms.apos()[..n].to_vec(); let mut f = w.dyn_atoms.fapos()[..n].to_vec(); let e = pn.eval(&x, &mut f, &mut sc); let (ec, fm) = (eb.0 + eb.1 + eb.2 + eb.3 + e.total(), f.iter().map(|f| f.norm()).fold(0.0, f64::max)); // without the solver
        let far: Vec<Vec3d> = (0..n).map(|i| if mol[i] == 0 { x[i] } else { x[i] + Vec3d::new(100.0, 0.0, 0.0) }).collect(); let e0 = pn.eval(&far, &mut vec![VEC3D_ZERO; n], &mut sc); let bind: Vec<f64> = e.terms().iter().zip(e0.terms()).map(|(a, b)| a - b).collect(); let bt: f64 = bind.iter().sum();
        let nit = 2000; let t = Instant::now(); for _ in 0..nit { pn.place(&x, &mut sc.x); pn.project(&sc.x, &mut sc.f); } let t_site = t.elapsed().as_secs_f64() / nit as f64; let xa = sc.x.clone(); let t = Instant::now(); for _ in 0..nit { pn.eval_particles(&xa, &mut sc.f); } let t_pair = t.elapsed().as_secs_f64() / nit as f64;
        println!("  {mode:?}: {} steps ({} factorizations) {:.1} ms; E {:.6} max|F| {:.1e}; checked E {ec:.6} max|F| {fm:.1e}\n    relaxed    {}\n    binding {:.1} meV = vdW {:.1} + Coulomb {:.1} + H2 {:.1} + SR {:.1}\n    one evaluation: sites (place + forces to atoms) {:.2} us, pairs {:.2} us: sites are {:.1} % of the non-bonded time",
            c.outer, c.factor, dt * 1e3, st.e, st.fmax, hbonds(&s.el, &x, &ng, &mol), bt * 1e3, bind[0] * 1e3, bind[1] * 1e3, bind[2] * 1e3, bind[3] * 1e3, t_site * 1e6, t_pair * 1e6, 100.0 * t_site / (t_site + t_pair));
        write_xyz_frame(&out.join(format!("{}_{mode:?}.xyz", s.name)), &s.el, &x, &format!("{} {mode:?} + PN, E {:.6} eV, binding {:.4} eV", s.name, st.e, bt), false).expect("write xyz");
        assert!(st.converged && (ec - st.e).abs() < 1e-6 && fm < 1.1e-4, "{} {mode:?}: not a minimum: converged {}, solver E {:.6} checked {ec:.6}, checked max|F| {fm:.2e}", s.name, st.converged, st.e);
        assert!(bt < 0.0, "{} {mode:?}: not bound, {bt} eV", s.name);
    } }
}
