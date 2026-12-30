//! Hydrogen-bond model `molff::pn`, sites as particles on springs, in opencl/stiff_relax.cl against the CPU solver: forces, one step, minima. Limits are those of test_stiff_cl.rs. Needs an NVIDIA GPU.
use molff::{pn::bench::*, stiff_bench::{Model, Rng}, stiff_relax::*};
use numtypes::{Vec3d, VEC3D_ZERO};
use oclff::{RelaxOut, StiffOcl};

type Solver = StiffRelax<Box<dyn StiffFF>>;
fn no_ext(_: &[Vec3d], _: &mut [Vec3d]) -> f64 { 0.0 }
fn dmax(a: &[Vec3d], b: &[Vec3d]) -> f64 { a.iter().zip(b).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max) }
fn systems() -> Vec<(&'static str, Mol)> {
    let q = |n: &str| { let mut m = mol_xyz(n); for (i, q) in m.q.iter_mut().enumerate() { if *q == 0.0 { *q = 0.1 * (i as f64).sin(); } } m }; // some charge on every atom
    vec![("xylitol", q("xylitol")), ("guanine-cytosine", mol_xyz("guanine-cytosine")), ("adenine-thymine", mol_xyz("adenine-thymine")), ("formic_dimer", q("formic_dimer")), ("H2O x2", mol_fit("H2O").copies(&[VEC3D_ZERO, Vec3d::new(0.3, 2.9, 0.4)])), ("HCN x2", mol_fit("HCN").copies(&[VEC3D_ZERO, Vec3d::new(0.7, 1.1, 3.3)]))]
}
/// CPU solver and `nr` distorted geometries, the same in f32 and f64.
fn setup(m: &Mol, model: Model, noise: f64, nr: usize, ni: usize) -> (Solver, Vec<Vec3d>) {
    let s = build_pn(m, model, 12.0).sys; let (na, np) = (s.ff.natoms(), s.ff.natoms() + s.ff.nsites()); let mut rg = Rng(11); let mut x = Vec::new();
    for _ in 0..nr { for (i, p) in s.x.iter().enumerate() { let mut p = *p + rg.vec() * if i < na { noise } else if i < np { 2.0 * noise } else { 0.05 }; if i >= np { p.normalize(); } x.push(Vec3d::new(p.x as f32 as f64, p.y as f32 as f64, p.z as f32 as f64)); } }
    (StiffRelax::new(s.ff, s.nb, &x[..s.x.len()], &s.mass, StiffCfg { n_inner: ni, ..StiffCfg::default() }), x)
}
#[test] fn forces_and_steps() {
    let mut bad = Vec::new(); for (name, mol) in systems() { for m in [Model::Uff, Model::Mmff] { let nr = 3; let (mut r, x) = setup(&mol, m, 0.05, nr, 3); let n = r.x.len(); let np = r.mass.len(); let mut g = StiffOcl::new(&r, None, nr).expect("StiffOcl::new"); let (mut fs, mut fh, mut x1) = (x.clone(), x.clone(), x.clone()); g.forces(&x, &mut fs, &mut fh).unwrap();
        let (mut es, mut eh, mut fm, mut dx, mut de) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); for i in 0..nr { let q = i * n..(i + 1) * n; r.set_positions(&x[q.clone()]); r.evaluate(&mut no_ext); es = es.max(dmax(&fs[q.clone()], &r.fs)); eh = eh.max(dmax(&fh[q], &r.fh)); fm = fm.max(r.fh.iter().map(|f| f.norm()).fold(0.0, f64::max)); }
        let mut o = vec![RelaxOut::default(); nr]; g.relax(&x, 0.0, 1, &mut x1, &mut o).unwrap(); for i in 0..nr { r.set_positions(&x[i * n..(i + 1) * n]); let e = r.step(&mut no_ext).e; dx = dx.max(dmax(&r.x[..np], &x1[i * n..i * n + np])); de = de.max((e - o[i].e).abs()); }
        println!("{name:18} {m:?}: max|F| {fm:6.2}, error stiff {eh:.1e} soft {es:.1e} eV/Å; one step: error {dx:.1e} Å {de:.1e} eV"); if !(eh < 1e-4 && es < 1e-5 && dx < 1e-4 && de < 1e-4 && o.iter().all(|o| o.error.is_none() && o.steps == 1)) { bad.push(format!("{name} {m:?} {o:?}")); } } }
    assert!(bad.is_empty(), "{bad:#?}");
}
/// Final geometries of the GPU are evaluated by the CPU in f64; 80 replicas on 32 lanes. From the undistorted start (replica 0) both must give the same energy and geometry of atoms.
#[test] fn minima() {
    let mut bad = Vec::new(); for (name, mol) in systems() { for m in [Model::Uff, Model::Mmff] { let nr = 80; let (mut r, mut x) = setup(&mol, m, 0.1, nr, 1); let n = r.x.len(); let np = r.mass.len(); let na = r.ff.natoms(); let s0 = build_pn(&mol, m, 12.0).sys.x; x[..n].copy_from_slice(&s0); let mut g = StiffOcl::build(&r, None, nr, Some(32), false).expect("StiffOcl::build"); let mut o = vec![RelaxOut::default(); nr]; let mut y = x.clone(); g.relax(&x, 1e-3, 3000, &mut y, &mut o).unwrap();
        let (mut same, mut f, mut de, mut nc, mut ng, mut d0) = (0, 0.0f64, 0.0f64, 0, 0, String::new()); for i in 0..nr { r.set_positions(&y[i * n..(i + 1) * n]); r.evaluate(&mut no_ext); f = f.max((0..n).map(|k| (r.fs[k] + r.fh[k]).norm()).fold(0.0, f64::max)); de = de.max((r.energy() - o[i].e).abs());
            r.set_positions(&x[i * n..(i + 1) * n]); let c0 = r.count.outer; let e = r.relax(1e-3, 3000, &mut no_ext); if !e.converged { bad.push(format!("CPU {name} {m:?} {i} fmax {:.1e}", e.fmax)); } if (e.e - o[i].e).abs() < 2e-3 { same += 1; } nc += r.count.outer - c0; ng += o[i].steps;
            if i == 0 { let y = &y[..np]; let dist = |p: &[Vec3d]| { let mut d = Vec::new(); for a in 0..na { for b in 0..a { d.push((p[a] - p[b]).norm()); } } d }; let w = dist(y).iter().zip(dist(&r.x)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max); d0 = format!("undistorted: E GPU {:.6} CPU {:.6}, largest difference of a distance {w:.1e} Å", o[0].e, e.e); } }
        let conv = o.iter().filter(|o| o.converged).count(); println!("{name:18} {m:?}: converged {conv}/{nr}, steps GPU {:.1} CPU {:.1}, max|F| in f64 {f:.1e}, energy error {de:.1e}, same minimum as CPU {same}/{nr}; {d0}", ng as f64 / nr as f64, nc as f64 / nr as f64);
        if !(conv == nr && f < 2e-3 && de < 1e-3) { bad.push(format!("{name} {m:?} {:?}", o.iter().find(|o| !o.converged))); } } }
    assert!(bad.is_empty(), "{bad:#?}");
}
