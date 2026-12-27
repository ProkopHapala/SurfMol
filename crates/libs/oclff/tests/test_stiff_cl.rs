//! GPU relaxation with large steps (opencl/stiff_relax.cl) against `molff::stiff_relax`: forces, single steps, minima, fixed atoms. Needs an NVIDIA GPU.
use molff::{stiff_bench::*, stiff_relax::*};
use numtypes::Vec3d;
use oclff::{RelaxOut, StiffOcl};
use surfff::{setup_nacl_surface, SurfaceFolded, SurfaceScratch};

const SYS: [&str; 6] = ["xylitol", "guanine-cytosine", "nHexadecan", "pentacene", "styrene", "formamide"];
type Solver = StiffRelax<Box<dyn StiffFF>>; type Surf = Option<(SurfaceFolded, Vec<[f64; 4]>)>;
fn no_ext(_: &[Vec3d], _: &mut [Vec3d]) -> f64 { 0.0 }
struct Wall { s: SurfaceFolded, q: Vec<[f64; 4]>, c: SurfaceScratch }
impl SiteFF for Wall { fn eval(&mut self, i: usize, x: Vec3d) -> (f64, Vec3d, f64) { self.s.eval_atom_zz(x, self.q[i], &mut self.c) } }

/// CPU solver and `nr` distorted geometries (same positions in f32 and f64). `noise` in Å, `ni` inner steps.
fn setup(name: &str, m: Model, surf: bool, noise: f64, nr: usize, ni: usize) -> (Solver, Surf, Vec<Vec3d>) {
    let s = load(name, m); let na = s.ff.natoms(); let mut rg = Rng(11); let mut x = Vec::new(); let zm = s.x[..na].iter().map(|x| x.z).fold(f64::INFINITY, f64::min);
    for _ in 0..nr { for (i, p) in s.x.iter().enumerate() { let mut p = *p + rg.vec() * if i < na { noise } else { 0.05 }; if i >= na { p.normalize(); } else if surf { p.z += 3.0 - zm; } x.push(Vec3d::new(p.x as f32 as f64, p.y as f32 as f64, p.z as f32 as f64)); } }
    let mut r = StiffRelax::new(s.ff, s.nb, &x[..s.x.len()], &s.mass, StiffCfg { n_inner: ni, ..StiffCfg::default() });
    let w = surf.then(|| { let q: Vec<[f64; 4]> = s.reqs.iter().enumerate().map(|(i, r)| { let c = (-1.2 * r[0]).exp() * r[1].sqrt(); [c * (-1.2 * r[0]).exp(), c, if i % 2 == 0 { 0.1 } else { -0.1 }, 0.0] }).collect(); (setup_nacl_surface(5.66, 0.0, 0.3, 2.0, 1.0, 1.0), q) });
    if let Some((s, q)) = &w { r.site = Some(Box::new(Wall { c: SurfaceScratch::new(s), s: s.clone(), q: q.clone() })); } (r, w, x)
}
fn gpu(r: &Solver, w: &Surf, nr: usize, lanes: Option<usize>) -> StiffOcl { StiffOcl::build(r, w.as_ref().map(|(s, q)| (s, &q[..])), nr, lanes, false).expect("StiffOcl::build") }
fn dmax(a: &[Vec3d], b: &[Vec3d]) -> f64 { a.iter().zip(b).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max) }

#[test] fn steps_uff() { forces_and_steps(Model::Uff) }
#[test] fn steps_mmff() { forces_and_steps(Model::Mmff) }
#[test] fn steps_ports() { forces_and_steps(Model::Ports) }
#[test] fn minima_uff() { minima(Model::Uff) }
#[test] fn minima_mmff() { minima(Model::Mmff) }
#[test] fn minima_ports() { minima(Model::Ports) }

/// system model surface: max|F|, errors of stiff and soft force [eV/Å]; |dx| of one step, its difference [Å] and that of energy [eV].
fn forces_and_steps(m: Model) {
    let mut bad = Vec::new(); for (k, name) in SYS.iter().enumerate() { let surf = k % 2 == 0; let nr = 3; let (mut r, w, x) = setup(name, m, surf, 0.05, nr, 3); let n = r.x.len(); let na = r.ff.natoms(); let mut g = gpu(&r, &w, nr, None); let (mut fs, mut fh, mut x1) = (x.clone(), x.clone(), x.clone());
        g.forces(&x, &mut fs, &mut fh).unwrap(); let (mut es, mut eh, mut fm, mut mv, mut dx, mut de) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..nr { let q = i * n..(i + 1) * n; r.set_positions(&x[q.clone()]); r.evaluate(&mut no_ext); es = es.max(dmax(&fs[q.clone()], &r.fs)); eh = eh.max(dmax(&fh[q], &r.fh)); fm = fm.max(r.fh.iter().map(|f| f.norm()).fold(0.0, f64::max)); }
        let mut o = vec![RelaxOut::default(); nr]; g.relax(&x, 0.0, 1, &mut x1, &mut o).unwrap();
        for i in 0..nr { let q = i * n..i * n + na; r.set_positions(&x[i * n..(i + 1) * n]); let e = r.step(&mut no_ext).e; mv = mv.max(dmax(&r.x[..na], &x[q.clone()])); dx = dx.max(dmax(&r.x[..na], &x1[q])); de = de.max((e - o[i].e).abs()); }
        println!("{name:18} {m:?} {surf:5}: {fm:6.2} {eh:.1e} {es:.1e}; {mv:.3} {dx:.1e} {de:.1e}"); if !(eh < 1e-4 && es < 1e-5 && dx < 1e-4 && de < 1e-4 && o.iter().all(|o| o.error.is_none() && o.steps == 1)) { bad.push(format!("{name} {o:?}")); } }
    assert!(bad.is_empty(), "{m:?} {bad:#?}");
}
/// Forces of the final GPU geometry are evaluated by the CPU in double precision. 80 replicas on 32 lanes, so lanes are reused.
fn minima(m: Model) {
    let nr = 80; let mut bad = Vec::new(); for (k, name) in SYS.iter().enumerate() { let surf = k % 2 == 1; let (mut r, w, x) = setup(name, m, surf, 0.1, nr, 1); let n = r.x.len(); let mut g = gpu(&r, &w, nr, Some(32)); let mut o = vec![RelaxOut::default(); nr]; let mut y = x.clone(); g.relax(&x, 1e-3, 2000, &mut y, &mut o).unwrap();
        let (mut same, mut f, mut de, mut nc, mut ng) = (0, 0.0f64, 0.0f64, 0, 0); for i in 0..nr { r.set_positions(&y[i * n..(i + 1) * n]); r.evaluate(&mut no_ext); f = f.max((0..n).map(|k| (r.fs[k] + r.fh[k]).norm()).fold(0.0, f64::max)); de = de.max((r.energy() - o[i].e).abs());
            r.set_positions(&x[i * n..(i + 1) * n]); let c0 = r.count.outer; let e = r.relax(1e-3, 2000, &mut no_ext); assert!(e.converged, "CPU {name} {m:?} {i}"); if (e.e - o[i].e).abs() < 2e-3 { same += 1; } nc += r.count.outer - c0; ng += o[i].steps; }
        let conv = o.iter().filter(|o| o.converged).count(); println!("{name:18} {m:?} {surf:5}: converged {conv}/{nr}, steps GPU {:.1} CPU {:.1}, max|F| in f64 {f:.1e}, energy error {de:.1e}, same minimum as CPU {same}/{nr}", ng as f64 / nr as f64, nc as f64 / nr as f64);
        if !(conv == nr && f < 2e-3 && de < 1e-3) { bad.push(format!("{name} {:?}", o.iter().find(|o| !o.converged))); } }
    assert!(bad.is_empty(), "{m:?} {bad:#?}");
}
/// Fixed atoms stay, the others converge; the result does not depend on the lane or on the number of replicas; nmax is reported as not converged.
#[test] fn fixed_queue_nmax() {
    let (mut r, w, x) = setup("xylitol", Model::Uff, false, 0.1, 100, 1); let n = r.x.len(); let fix: Vec<bool> = (0..r.ff.natoms()).map(|i| i < 3).collect(); r.set_fixed(&fix); let mut g = gpu(&r, &w, 100, Some(64)); let mut o = vec![RelaxOut::default(); 100]; let mut y = x.clone();
    g.relax(&x, 1e-3, 2000, &mut y, &mut o).unwrap(); let d = (0..100).map(|k| dmax(&y[k * n..k * n + 3], &x[k * n..k * n + 3])).fold(0.0, f64::max); println!("fixed atoms moved by {d:.1e}, steps {:?}", &o.iter().map(|o| o.steps).collect::<Vec<_>>()[..10]); assert!(d < 1e-6 && o.iter().all(|o| o.converged), "{d}");
    let q = 90 * n..93 * n; let mut o1 = vec![RelaxOut::default(); 3]; let mut y1 = x[q.clone()].to_vec(); g.relax(&x[q.clone()], 1e-3, 2000, &mut y1, &mut o1).unwrap(); println!("replica 90 from queue and alone: {:?} {:?}", o[90], o1[0]); assert!(o1[..] == o[90..93] && dmax(&y1, &y[q.clone()]) == 0.0);
    g.relax(&x[q], 1e-3, 2, &mut y1, &mut o1).unwrap(); assert!(o1.iter().all(|o| !o.converged && o.steps == 2 && o.error.is_none()), "{o1:?}");
}
