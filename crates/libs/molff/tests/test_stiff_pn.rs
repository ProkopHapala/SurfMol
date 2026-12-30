//! Hydrogen-bond model `molff::pn` inside the implicit solver, sites as particles on springs (CPU). Prints numbers.
//!  - pairs:   PairFF::new_pn = PnSystem::eval_particles at any positions of atoms and sites, also with overlapping atoms down to PN_CORE
//!  - forces:  whole model against central differences, sites displaced from their ideal positions
//!  - springs: bonded terms by kind against FireCore, data/hbond_pn/ref/springs_{mmff,uff}.dat
//!  - gauss_newton: the stiffness assembled with sites is that of the energy
use molff::{pn::{bench::*, PnEnergy}, stiff_bench::{Model, Rng}, stiff_relax::*};
use numtypes::{Vec3d, VEC3D_ZERO};

const MODELS: [Model; 2] = [Model::Uff, Model::Mmff];
/// Every kind of site: water, hydroxyl (Tetra), carbonyl (Carbonyl), pyridine, imine (Planar), nitrile, donor H (Axial), ammonia (Pyramid).
const FIT: [&str; 10] = ["H2O", "NH3", "HCN", "CH2O", "CH2NH", "HCONH2", "HCOOH", "C5H5N", "C4H5N", "C4H3NO2"];
fn two(name: &str, d: Vec3d) -> Mol { mol_fit(name).copies(&[VEC3D_ZERO, d]) }
fn systems() -> Vec<(String, Mol)> { let mut v: Vec<(String, Mol)> = FIT.iter().map(|n| (format!("{n} x2"), two(n, Vec3d::new(0.7, 1.1, 3.3)))).collect(); for n in ["xylitol", "guanine-cytosine", "formic_dimer"] { let mut m = mol_xyz(n); for (i, q) in m.q.iter_mut().enumerate() { if *q == 0.0 { *q = 0.1 * (i as f64).sin(); } } v.push((n.into(), m)); } v }

#[test] fn pairs_match_eval_particles() {
    for (name, m) in systems() { let mut s = build_pn(&m, Model::Uff, 12.0); let n = s.pn.reqs.len(); let mut rg = Rng(5); let nb = s.sys.nb.as_mut().unwrap();
        for noise in [0.0, 0.05, 0.4] { let x: Vec<Vec3d> = s.sys.x[..n].iter().map(|p| *p + rg.vec() * noise).collect(); let mut f0 = vec![VEC3D_ZERO; n]; let e0: PnEnergy = s.pn.eval_particles(&x, &mut f0);
            for c in [Contact::Full, Contact::Explicit] { nb.contact = c; let mut f = vec![VEC3D_ZERO; n]; let e = nb.eval_soft(&x, &mut f, 0.3) + nb.eval_rep(&x, &mut f); let d = f.iter().zip(&f0).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max); let fm = f0.iter().map(|f| f.norm()).fold(0.0, f64::max);
                println!("{name:18} noise {noise} {c:?}: E {e:.8} eval_particles {:.8} max|dF| {d:.1e} of {fm:.2}, contacts {} core {}", e0.total(), nb.n_active(), nb.n_core); assert!(nb.n_core == 0 && (e - e0.total()).abs() < 1e-10 && d < 1e-10, "{name} {c:?} noise {noise}"); } } }
}

/// Two atoms of opposite charge from far to r=0: finite, continuous, repulsive everywhere below the wall, also in the core; at a finite cutoff the switched energy matches its force.
#[test] fn overlap_is_repelled() {
    let mut s = build_pn(&two("H2O", Vec3d::new(0.0, 0.0, 8.0)), Model::Uff, 12.0); let n = s.pn.reqs.len(); let nb = s.sys.nb.as_mut().unwrap(); let (o, h) = (0, 4); println!("pair {} {}: R0 E0 qq = {:?}", s.types[o], s.types[h], nb.pair(o, h).unwrap());
    let mut x: Vec<Vec3d> = (0..n).map(|i| Vec3d::new(100.0 * i as f64, 0.0, 0.0)).collect(); x[o] = VEC3D_ZERO; let mut en = |r: f64| { let mut y = x.clone(); y[h] = Vec3d::new(0.0, 0.0, r); let mut f = vec![VEC3D_ZERO; n]; let e = nb.eval_soft(&y, &mut f, 0.3) + nb.eval_rep(&y, &mut f); (e, f[h].z, nb.n_core) };
    for r in [0.02, 0.1, 0.3, 0.499999, 0.500001, 0.7, 1.0, 1.4, 1.9, 2.5, 4.0] { let (e, f, c) = en(r); let fd = -(en(r + 1e-7).0 - en(r - 1e-7).0) / 2e-7; println!("  r {r:.3} E {e:9.4} F {f:9.4} (difference {:.1e}) core {c}", f - fd); assert!((f - fd).abs() < 1e-5 && (c == 1) == (r < PN_CORE)); if r < 1.4 { assert!(f > 0.0, "atoms at r={r} attract each other, F={f}"); } }
    let mut s = build_pn(&mol_xyz("guanine-cytosine"), Model::Mmff, 12.0); let n = s.pn.reqs.len(); let nb = s.sys.nb.as_mut().unwrap(); nb.rcut = 7.0; let x = s.sys.x[..n].to_vec(); let mut en = |x: &[Vec3d]| { let mut f = vec![VEC3D_ZERO; n]; let e = nb.eval_soft(x, &mut f, 0.3) + nb.eval_rep(x, &mut f); (e, f) };
    let (e, f) = en(&x); let mut err = 0.0f64; for i in 0..n { for c in 0..3 { let mut d = [0.0; 2]; for (k, sg) in [1.0, -1.0].into_iter().enumerate() { let mut y = x.clone(); y[i][c] += sg * 1e-5; d[k] = en(&y).0; } err = err.max((f[i][c] + (d[0] - d[1]) / 2e-5).abs()); } }
    let far: Vec<Vec3d> = x.iter().map(|x| *x * 1.5).collect(); en(&far); let e2 = en(&x).0; println!("rcut 7: E {e:.6}, FD error {err:.1e}, after moving away and back {:.1e}", e2 - e); assert!(err < 1e-7 && (e2 - e).abs() < 1e-12);
}

#[test] fn forces_match_energy() {
    for model in MODELS { for (name, m) in systems() { let mut s = build_pn(&m, model, 12.0).sys; let (na, np, n) = (s.ff.natoms(), s.ff.natoms() + s.ff.nsites(), s.ff.nnodes()); let mut rg = Rng(7); let mut x = s.x.clone(); for (i, x) in x.iter_mut().enumerate() { *x = *x + rg.vec() * if i < na { 0.05 } else if i < np { 0.3 } else { 0.05 }; if i >= np { x.normalize(); } }
        let mut en = |x: &[Vec3d]| { let mut f = vec![VEC3D_ZERO; n]; let e = s.ff.eval_stiff(x, &mut f) + s.ff.eval_soft(x, &mut f); let nb = s.nb.as_mut().unwrap(); (e + nb.eval_soft(x, &mut f, 0.3) + nb.eval_rep(x, &mut f), f) }; let (e, f) = en(&x); let (mut err, mut fm) = (0.0f64, 0.0f64);
        for i in 0..n { for c in 0..3 { let h = 1e-5; let mut d = [0.0; 2]; for (k, sg) in [1.0, -1.0].into_iter().enumerate() { let mut y = x.clone(); y[i][c] += sg * h; if i >= np { y[i].normalize(); } d[k] = en(&y).0; } err = err.max((f[i][c] + (d[0] - d[1]) / (2.0 * h)).abs()); fm = fm.max(f[i][c].abs()); } }
        let (mut p, mut l) = (VEC3D_ZERO, VEC3D_ZERO); for i in 0..n { if i < np { p.add(f[i]); } l.add(x[i].cross(f[i])); }
        println!("{name:18} {model:?}: {na} atoms {} sites {} pi, E {e:.4} max|F| {fm:.2} FD error {err:.1e} net force {:.1e} net torque {:.1e}", np - na, n - np, p.norm(), l.norm()); assert!(err < 2e-5 && p.norm() < 1e-9 && l.norm() < 1e-8, "{name} {model:?}"); } }
}

/// Bonded terms against FireCore (double precision, 9-10 decimals): energy by kind and forces of all particles, with sites and the part made by sites (with minus without).
/// UFF: the real-atom part differs, FireCore takes angles of the PN types there, SurfMol those of UFF types; so only the part of the sites is asserted. MMFFsp3: everything.
/// Tolerances set before the first run: energy 1e-7 eV (stiffness 100 eV/Å² x displacement 0.1 Å x rounding 5e-10 Å of the positions = 5e-9, 20 x more to spare); force 2e-6 eV/Å (header of the UFF file: its two evaluators agree to 1.0e-6).
#[test] fn springs_vs_firecore() {
    use molff::{mmffsp3::MmffSp3, stiff_bench::data}; const TE: f64 = 1e-7; const TF: f64 = 2e-6; let mut bad = Vec::new(); let fl = |s: &str| -> f64 { s.parse().unwrap_or_else(|e| panic!("springs: number '{s}': {e}")) };
    for model in MODELS { let file = if model == Model::Uff { "springs_uff.dat" } else { "springs_mmff.dat" }; let text = std::fs::read_to_string(data().join("hbond_pn/ref").join(file)).expect(file); let mut part: Option<(String, Parts, Vec<usize>, Vec<Vec3d>)> = None;
        for bl in text.split("\nGEOM ").collect::<Vec<_>>().windows(2) { // header with SYSTEM is at the end of the block before
            let mut name = String::new(); let mut tag = ""; let (mut e, mut p, mut pi) = (Vec::<(String, [f64; 3])>::new(), Vec::<(usize, Vec<f64>)>::new(), Vec::<(usize, Vec<f64>)>::new());
            for (il, line) in bl[1].lines().enumerate() { let w: Vec<&str> = line.split_whitespace().collect(); if il == 0 { name = w[0].into(); tag = w[1]; continue; } if w.is_empty() { continue; }
                match w[0] { "E" => e.push((w[1].into(), [fl(w[2]), fl(w[3]), fl(w[4])])), "P" => p.push((if w[4] == "-1" { usize::MAX } else { w[4].parse().unwrap() }, w[5..14].iter().map(|s| fl(s)).collect())), "PI" => pi.push((w[1].parse().unwrap(), w[2..11].iter().map(|s| fl(s)).collect())), "SYSTEM" => break, "#" => println!("  {}", &line[..line.len().min(200)]), _ => {} } }
            let v = |a: &[f64]| Vec3d::new(a[0], a[1], a[2]); let na = p.iter().filter(|p| p.0 == usize::MAX).count(); let xr: Vec<Vec3d> = p.iter().map(|p| v(&p.1[0..3])).collect();
            if part.as_ref().map_or(true, |q| q.0 != name) { let base = name.trim_end_matches("x2"); let mut m = mol_fit(base); if base != name { m = m.copies(&[VEC3D_ZERO, Vec3d::new(0.0, 0.0, 12.0)]); } let mut q = parts(&m); assert_eq!((tag, q.pn.nsites()), ("built", p.len() - na), "{name}");
                for t in q.at.atom_types.iter_mut().filter(|t| t.name == "O3" || t.name == "O4") { assert_eq!(t.k_pp, 2.0, "Kpp of {} in data/AtomTypes_MMFFsp3.dat", t.name); t.k_pp = 0.0; } // the reference was made with FireCore's table, where Kpp of carbonyl O is 0; ours has 2.0 (user, 2026-12-30). This comparison is of the code, so it takes FireCore's value. assert_eq!(m.x.len(), na);
                let mut xs = vec![VEC3D_ZERO; q.pn.nsites()]; q.pn.place_sites(&m.x, &mut xs); let ord: Vec<usize> = (0..xs.len()).map(|k| { let j = (na..p.len()).min_by(|&a, &b| (xr[a] - xs[k]).norm().total_cmp(&(xr[b] - xs[k]).norm())).unwrap(); assert!((xr[j] - xs[k]).norm() < 1e-5 && p[j].0 == q.pn.host(k), "{name}: site {k} of host {}", q.pn.host(k)); j }).collect(); part = Some((name.clone(), q, ord, m.x)); }
            let (_, q, ord, x0) = part.as_ref().unwrap(); let id: Vec<usize> = (0..na).chain(ord.iter().copied()).collect(); let np = id.len(); let x: Vec<Vec3d> = id.iter().map(|&i| xr[i]).collect(); let (mut fw, mut f0) = (vec![VEC3D_ZERO; np], vec![VEC3D_ZERO; np]); let kinds; let (ew, e0): (Vec<f64>, Vec<f64>);
            let mut dpi = 0.0f64; if model == Model::Uff { kinds = ["bond", "angle", "dihedral", "inversion"]; let (mut u, g, gb) = q.pn.uff_with_sites(&q.uff, &q.ng, &q.nbs, &q.types, &q.at); let t = u.eval_forces(&x, &mut fw, &g, &gb); ew = vec![t.0, t.1, t.2, t.3]; let t = q.uff.clone().eval_forces(&x[..na], &mut f0[..na], &q.ng, &q.nbs); e0 = vec![t.0, t.1, t.2, t.3]; }
            else { kinds = ["bond", "angle", "pisigma", "pipi"]; let el: Vec<String> = q.types.iter().map(|t| t[..1].into()).collect(); let (mut m, _) = MmffSp3::new_pn(&el, &q.types, x0, &q.ng, &q.at, &q.pn); let ia = m.pi_atoms(); let mut y = x.clone(); y.extend(ia.iter().map(|&i| v(&pi.iter().find(|p| p.0 == i).unwrap_or_else(|| panic!("{name}: no pi vector of atom {i}")).1[0..3])));
                let mut f = vec![VEC3D_ZERO; y.len()]; m.eval_stiff(&y, &mut f); ew = m.terms.to_vec(); e0 = Vec::new(); for (k, &i) in ia.iter().enumerate() { let r = &pi.iter().find(|p| p.0 == i).unwrap().1; dpi = dpi.max((f[np + k] - v(&r[3..6])).norm()); } fw.copy_from_slice(&f[..np]); }
            let straight = name == "HCN" && model == Model::Uff && tag == "displaced"; // here FireCore has the torsion about a straight host, which SurfMol leaves out on purpose (pn/springs.rs)
            let (mut df, mut fm) = (0.0f64, 0.0f64); for (k, &i) in id.iter().enumerate() { let r = &p[i].1; let (a, b) = if model == Model::Uff { (fw[k] - f0[k], v(&r[3..6]) - v(&r[6..9])) } else { (fw[k], v(&r[3..6])) }; df = df.max((a - b).norm()); fm = fm.max(b.norm()); }
            let mut s = format!("{model:?} {name:8} {tag:9}: {} max|F| {fm:.3} max|dF| {df:.1e} pi {dpi:.1e};", if model == Model::Uff { "sites" } else { "all  " }); let mut de = 0.0f64; for (k, kind) in kinds.iter().enumerate() { let r = e.iter().find(|e| e.0 == *kind).unwrap_or_else(|| panic!("{name}: no energy of {kind}")).1; let (a, b) = if model == Model::Uff { (ew[k] - e0[k], r[1]) } else { (ew[k], r[0]) }; s += &format!(" {kind} {a:.6} ({:+.0e})", a - b); if !(straight && *kind == "dihedral") { de = de.max((a - b).abs()); } }
            if model == Model::Uff { s += &format!("; atoms only {:.4}, FireCore {:.4}", e0.iter().sum::<f64>(), e.iter().find(|e| e.0 == "total").unwrap().1[2]); } println!("{s}"); if !(de < TE && (df < TF || straight) && dpi < TF) { bad.push(format!("{model:?} {name} {tag}: dE {de:.1e} dF {df:.1e} pi {dpi:.1e}")); } } }
    assert!(bad.is_empty(), "differs from FireCore:\n{}", bad.join("\n"));
}

/// Mean number of steps to 1e-3 eV/Å against the mass of sites (the minimum does not depend on it). Run with --ignored.
#[test] #[ignore] fn site_mass() {
    for model in MODELS { for name in ["xylitol", "guanine-cytosine", "adenine-thymine"] { let mut o = format!("{name:17} {model:?}:"); for ms in [1.0, 4.0, 12.0, 40.0] { let s = build_pn(&mol_xyz(name), model, ms).sys; let na = s.ff.natoms(); let x0 = s.x[..na].to_vec(); let mut r = StiffRelax::new(s.ff, s.nb, &s.x, &s.mass, StiffCfg { n_inner: 1, ..Default::default() }); let mut rg = Rng(3); let (mut e, nr) = (0.0, 64);
        for _ in 0..nr { let x: Vec<Vec3d> = x0.iter().map(|x| *x + rg.vec() * 0.1).collect(); r.set_atoms(&x); let st = r.relax(1e-3, 3000, &mut |_: &[Vec3d], _: &mut [Vec3d]| 0.0); assert!(st.converged); e += st.e; } o += &format!("  m={ms}: {:.1} steps, mean E {:.4}", r.count.outer as f64 / nr as f64, e / nr as f64); } println!("{o}"); } }
}

/// Stiff terms alone: a small perturbation of their minimum must almost vanish in one Gauss-Newton step.
struct NoSoft(Box<dyn StiffFF>);
impl StiffFF for NoSoft {
    fn natoms(&self) -> usize { self.0.natoms() } fn nsites(&self) -> usize { self.0.nsites() } fn nnodes(&self) -> usize { self.0.nnodes() } fn pairs(&self) -> Vec<(u32, u32)> { self.0.pairs() } fn bind(&mut self, c: &numcore::math::block_chol::BlockChol) { self.0.bind(c) }
    fn eval_stiff(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 { self.0.eval_stiff(x, f) } fn add_stiffness(&mut self, c: &mut numcore::math::block_chol::BlockChol) { self.0.add_stiffness(c) }
}
#[test] fn gauss_newton() {
    let mut bad = Vec::new(); for model in MODELS { for (name, m) in systems() { let s = build_pn(&m, model, 12.0).sys; let np = s.ff.natoms() + s.ff.nsites(); let cfg = StiffCfg { h: 200.0, h_max: 200.0, dmax: 10.0, // the longest step the solver takes; test_stiff_relax.rs has 1e4 fs, there inertia is 1e-7 of the stiffness, the free rotation of a molecule as small as water makes 3x3 pivots of `BlockChol` nearly singular and the step loses its precision
 n_inner: 40, tol_inner: 0.0, ..Default::default() }; let mut r = StiffRelax::new(NoSoft(s.ff), None, &s.x, &s.mass, cfg); let mut no = |_: &[Vec3d], _: &mut [Vec3d]| 0.0;
        for _ in 0..60 { r.v.fill(VEC3D_ZERO); r.step(&mut no); } let e0 = r.e_stiff; let mut rg = Rng(3); let mut x = r.x.clone(); for x in x[..np].iter_mut() { *x = *x + rg.vec() * 0.01; } r.set_positions(&x); r.cfg.n_inner = 1; r.step(&mut no); let e2 = r.e_stiff; r.set_positions(&x); r.cfg.n_inner = 0; r.step(&mut no); let e1 = r.e_stiff;
        println!("{name:18} {model:?}: stiff energy at minimum {e0:.5}, perturbed +{:.2e}, after one step +{:.2e}, ratio {:.4}; blocks, updates {:?}", e1 - e0, e2 - e0, (e2 - e0) / (e1 - e0), r.chol.size()); if !((e2 - e0) < 0.1 * (e1 - e0)) { bad.push(format!("{name} {model:?}")); } } }
    assert!(bad.is_empty(), "{bad:?}");
}
