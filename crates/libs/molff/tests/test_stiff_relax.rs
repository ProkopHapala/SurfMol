//! Stiff relaxation: derivatives, Gauss-Newton matrix, conservation of momentum, collisions, and the same minimum as FIRE. Prints numbers; benchmark is src/bin/stiff_relax_bench.rs.
use molff::stiff_bench::*;
use molff::nonbonded::NonBondedFF;
use molff::stiff_relax::*;
use numcore::math::block_chol::BlockChol;
use numtypes::{Vec3d, VEC3D_ZERO};

const SYS: [&str; 5] = ["xylitol", "guanine-cytosine", "nHexadecan", "pentacene", "styrene"];

fn fd_check(name: &str, model: Model) {
    let mut s = load(name, model); let mut rg = Rng(7); let na = s.ff.natoms(); let n = s.ff.nnodes(); let mut x = s.x.clone();
    for (i, x) in x.iter_mut().enumerate() { *x = *x + rg.vec() * 0.05; if i >= na { x.normalize(); } }
    let mut en = |x: &[Vec3d]| { let mut f = vec![VEC3D_ZERO; n]; let a = s.ff.eval_stiff(x, &mut f); let mut g = vec![VEC3D_ZERO; n]; let b = s.ff.eval_soft(x, &mut g); let nb = s.nb.as_mut().unwrap(); let c = nb.eval_soft(x, &mut g, 0.3); let d = nb.eval_rep(x, &mut f); for i in 0..n { f[i].add(g[i]); } (a + b + c + d, f) };
    let (e, f) = en(&x); let (mut err, mut fm) = (0.0f64, 0.0f64);
    for i in 0..n { for c in 0..3 { let h = 1e-5; let mut d = [0.0; 2]; for (k, sg) in [1.0, -1.0].into_iter().enumerate() { let mut y = x.clone(); y[i][c] += sg * h; if i >= na { y[i].normalize(); } d[k] = en(&y).0; } err = err.max((f[i][c] + (d[0] - d[1]) / (2.0 * h)).abs()); fm = fm.max(f[i][c].abs()); } }
    let (mut p, mut l) = (VEC3D_ZERO, VEC3D_ZERO); for i in 0..n { if i < na { p.add(f[i]); } l.add(x[i].cross(f[i])); }
    println!("{name:18} {model:?}: E {e:.4} max|F| {fm:.2} FD error {err:.1e} net force {:.1e} net torque {:.1e}", p.norm(), l.norm()); assert!(err < 2e-5 && p.norm() < 1e-9 && l.norm() < 1e-8, "{name} {model:?}");
}
#[test] fn forces_match_energy() { for m in MODELS { for s in SYS { fd_check(s, m); } } }

/// Stiff terms alone: with h = 10 ps the explicit torsions of UFF would move atoms by many Å.
struct NoSoft(Box<dyn StiffFF>);
impl StiffFF for NoSoft {
    fn natoms(&self) -> usize { self.0.natoms() } fn nnodes(&self) -> usize { self.0.nnodes() } fn pairs(&self) -> Vec<(u32, u32)> { self.0.pairs() } fn bind(&mut self, c: &BlockChol) { self.0.bind(c) }
    fn eval_stiff(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 { self.0.eval_stiff(x, f) } fn add_stiffness(&mut self, c: &mut BlockChol) { self.0.add_stiffness(c) }
}
/// Both parts of the pair potential together are NonBondedFF without clamping, with charges and H-bond factors, for every treatment of contacts.
#[test] fn pairs_match_nonbonded() {
    let s = load("guanine-cytosine", Model::Uff); let n = s.reqs.len(); let mut rg = Rng(5); let x: Vec<Vec3d> = s.x.iter().map(|x| *x + rg.vec() * 0.05).collect(); let mut nb = NonBondedFF::new(n); nb.b_clamp_nonbonded = false;
    for i in 0..n { let mut r = s.reqs[i]; r[2] = 0.4 * rg.f(); r[3] = 0.8 * rg.f(); nb.reqs.as_mut_slice()[i] = r; } nb.make_second_neighs(&s.neighs, n); let mut f0 = vec![VEC3D_ZERO; n]; let e0 = nb.eval(&mut f0, &x);
    for c in [Contact::Full, Contact::Spring, Contact::Explicit] { let mut p = PairFF::new(&nb, f64::INFINITY); p.contact = c; p.set_core(0.35); let mut f = vec![VEC3D_ZERO; n]; let e = p.eval_soft(&x, &mut f, 0.3) + p.eval_rep(&x, &mut f); let d = f.iter().zip(&f0).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max); let m = f0.iter().map(|f| f.norm()).fold(0.0, f64::max);
        println!("{c:?}: E {e:.8} NonBondedFF {e0:.8}, max|dF| {d:.1e} of max|F| {m:.2}, core pairs {}", p.n_core); assert!(p.n_core == 0 && (e - e0).abs() < 1e-9 && d < 1e-9); }
}

/// Energy must stay continuous and forces exact when the potential is switched off at a finite cutoff and the list is rebuilt.
#[test] fn finite_cutoff() {
    let mut s = load("nNonan_cross", Model::Mmff); let nb = s.nb.as_mut().unwrap(); nb.rcut = 7.0; let n = nb.n; let x = s.x[..n].to_vec(); let mut en = |x: &[Vec3d]| { let mut f = vec![VEC3D_ZERO; n]; let e = nb.eval_soft(x, &mut f, 0.3) + nb.eval_rep(x, &mut f); (e, f) }; let (e, f) = en(&x); let mut err = 0.0f64;
    for i in 0..n { for c in 0..3 { let mut d = [0.0; 2]; for (k, sg) in [1.0, -1.0].into_iter().enumerate() { let mut y = x.clone(); y[i][c] += sg * 1e-5; d[k] = en(&y).0; } err = err.max((f[i][c] + (d[0] - d[1]) / 2e-5).abs()); } }
    let far: Vec<Vec3d> = x.iter().map(|x| *x * 1.5).collect(); en(&far); let e2 = en(&x).0; println!("rcut 7: E {e:.6}, FD error {err:.1e}, after moving away and back {:.1e}, lists built {}", e2 - e, s.nb.as_ref().unwrap().n_build); assert!(err < 1e-7 && (e2 - e).abs() < 1e-12 && s.nb.unwrap().n_build >= 3);
}

/// At the minimum of stiff terms the true Hessian must be close to the Gauss-Newton matrix: solving with it must reduce a small perturbation strongly in one step.
#[test] fn gauss_newton_converges_fast() {
    for m in MODELS { for name in SYS { let s = load(name, m); let na = s.ff.natoms(); let cfg = StiffCfg { h: 1e4, h_max: 1e4, dmax: 10.0, n_inner: 40, tol_inner: 0.0, ..Default::default() };
        let mut r = StiffRelax::new(NoSoft(s.ff), None, &s.x, &s.mass, cfg); let mut no = |_: &[Vec3d], _: &mut [Vec3d]| 0.0; for _ in 0..60 { r.v.fill(VEC3D_ZERO); r.step(&mut no); } let e0 = r.e_stiff; let mut rg = Rng(3); let mut x = r.x.clone(); for x in x[..na].iter_mut() { *x = *x + rg.vec() * 0.01; }
        r.set_positions(&x); r.cfg.n_inner = 1; r.step(&mut no); let e2 = r.e_stiff; r.set_positions(&x); r.cfg.n_inner = 0; r.step(&mut no); let e1 = r.e_stiff;
        println!("{name:18} {m:?}: stiff energy at minimum {e0:.5}, perturbed +{:.2e}, after one step +{:.2e}, ratio {:.4}", e1 - e0, e2 - e0, (e2 - e0) / (e1 - e0)); assert!((e2 - e0) < 0.1 * (e1 - e0), "{name} {m:?}"); } }
}

/// Momentum: start with random velocities, no external force. P must stay to rounding; L to second order in the displacement of one step.
#[test] fn conserves_momentum() {
    for m in MODELS { for name in ["xylitol", "nNonan_cross"] { let s = load(name, m); let na = s.ff.natoms(); let mut rg = Rng(11); let v0: Vec<Vec3d> = (0..na).map(|_| rg.vec() * 0.004).collect();
        let mut out = Vec::new(); for h in [4.0, 2.0] { let t = load(name, m); let mut r = StiffRelax::new(t.ff, t.nb, &s.x, &s.mass, StiffCfg { h, h_max: h, h_inc: 1.0, ..Default::default() }); r.v[..na].copy_from_slice(&v0);
            let pl = |r: &StiffRelax<Box<dyn StiffFF>>| { let (mut p, mut l) = (VEC3D_ZERO, VEC3D_ZERO); for i in 0..na { p.add(r.v[i] * r.mass[i]); l.add(r.x[i].cross(r.v[i]) * r.mass[i]); } (p, l) }; let a = pl(&r); let x0 = r.x.clone(); r.step(&mut |_, _| 0.0); for i in 0..na { r.v[i] = (r.x[i] - x0[i]) * (1.0 / h); } let b = pl(&r); // velocity of the step itself, before damping or reset
            out.push(((b.0 - a.0).norm() / a.0.norm(), (b.1 - a.1).norm() / a.1.norm(), r.count.solve)); }
        println!("{name:18} {m:?}: relative change of P {:.1e} {:.1e}, L {:.1e} (h=4) {:.1e} (h=2), solves {}", out[0].0, out[1].0, out[0].1, out[1].1, out[0].2); assert!(out[0].0 < 1e-9 && out[1].0 < 1e-9, "{name} {m:?}"); } }
}

/// Two crossed chains pushed into each other: atoms start deep in collision. Must converge, with no pair left in the core, and to a minimum that FIRE does not leave.
#[test] fn deep_collision() {
    for m in MODELS { for push in [1.0, 2.0, 3.0] { let mut s = load("nNonan_cross", m); push_together(&mut s, push); let na = s.ff.natoms(); let t = load("nNonan_cross", m); let rmin = min_ratio(&s);
        let mut r = StiffRelax::new(s.ff, s.nb, &s.x, &s.mass, StiffCfg::default()); let st = r.relax(1e-3, 3000, &mut |_, _| 0.0); let nb = r.nb.as_ref().unwrap(); println!("push {push} {m:?}: start r/R0 {rmin:.2}; E {:.4} fmax {:.1e} core pairs {} {:?}", st.e, st.fmax, nb.n_core, r.count); assert!(st.converged && nb.n_core == 0, "push {push} {m:?}");
        let f = fire(t.ff, t.nb, &r.x, &s.mass, 1e-3, 100, 3.0); assert!((f.e - st.e).abs() < 1e-4 && f.n < 100, "FIRE from the result: {f:?}, na {na}"); } }
}
