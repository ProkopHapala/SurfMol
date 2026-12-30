//! Hydrogen-bond correction on the GPU (`oclff::PnOcl`, f32) against `molff::pn::PnSystem::eval_particles` (f64). Needs an NVIDIA GPU.
use molff::pn::{PnEnergy, PnParams, PnSystem};
use moltopo::params::Params;
use numtypes::{qrotate, Vec3d, Vec4d};
use oclff::PnOcl;
use std::path::{Path, PathBuf};

/// Both sides get the same positions, rounded to f32, so only arithmetic differs. Single terms reach ~1 eV/Å and ~5 eV (Coulomb), a pair term is wrong by a few units of 6e-8 relative (rsqrt, exp), a particle sums at most ~80 of them:
/// expected errors 1e-7..5e-6. 1e-5 is above that and 100x below any force that matters in relaxation (1e-3 eV/Å).
const TOL_F: f64 = 1e-5; // [eV/Å]
const TOL_E: f64 = 1e-5; // [eV]

fn data(p: &str) -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../data").join(p) }
fn read(p: &str) -> String { let p = data(p); std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {p:?}: {e}")) }
fn num(s: &str) -> f64 { s.parse().unwrap_or_else(|e| panic!("'{s}' is not a number: {e}")) }
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0 } // -1..1
    fn vec(&mut self) -> Vec3d { loop { let v = Vec3d::new(self.f(), self.f(), self.f()); let r = v.norm(); if r < 1.0 && r > 0.1 { return v * (1.0 / r); } } }
    fn quat(&mut self) -> Vec4d { loop { let q = [self.f(), self.f(), self.f(), self.f()]; let r = q.iter().map(|v| v * v).sum::<f64>().sqrt(); if r < 1.0 && r > 0.1 { return Vec4d::new(q[0] / r, q[1] / r, q[2] / r, q[3] / r); } } }
}

/// One monomer: atoms, sites as FireCore placed them, bonds.
struct Mol { t: Vec<String>, x: Vec<Vec3d>, q: Vec<f64>, bonds: Vec<(u32, u32)>, sx: Vec<Vec3d>, host: Vec<usize>, lone: Vec<bool> }
fn mol(name: &str) -> Mol {
    let xyz = read(&format!("hbond_pn/mol/{name}.xyz")); let n: usize = xyz.lines().next().unwrap().trim().parse().expect("number of atoms"); let mut m = Mol { t: vec![], x: vec![], q: vec![], bonds: vec![], sx: vec![], host: vec![], lone: vec![] };
    for l in xyz.lines().skip(2).take(n) { let w: Vec<&str> = l.split_whitespace().collect(); m.t.push(w[0].to_string()); m.x.push(Vec3d::new(num(w[1]), num(w[2]), num(w[3]))); m.q.push(num(w[4])); } assert_eq!(m.t.len(), n, "{name}.xyz");
    for l in read("hbond_pn/ref/sites.dat").lines() { let w: Vec<&str> = l.split_whitespace().collect();
        if w[0] == "#" && w[1] == name { m.bonds = w[3..].iter().map(|b| { let (i, j) = b.split_once('-').expect("bond i-j"); (i.parse().unwrap(), j.parse().unwrap()) }).collect(); }
        if w[0] == name { let h: usize = w[3].parse().unwrap(); assert_eq!(m.t[h], w[4], "host of site: {l}"); let s = Vec3d::new(num(w[5]), num(w[6]), num(w[7])); let d = (s - m.x[h]).norm(); assert!((d - 1.2).abs() < 1e-4, "site {d} Å from its host: {l}"); m.host.push(h); m.sx.push(s); m.lone.push(w[2] == "lonepair"); } }
    assert!(!m.bonds.is_empty() && !m.sx.is_empty(), "{name} not in sites.dat"); m
}
/// Atoms of all molecules, then sites of all molecules.
fn system(ms: &[&Mol]) -> PnSystem {
    let mut ap = Params::new(); ap.load_atom_types(data("AtomTypes_MMFFsp3.dat")); let pn = PnParams::load(&data("hbond_pn/EpairTypes.dat")); let nr: usize = ms.iter().map(|m| m.t.len()).sum(); let (mut rq, mut sr, mut rs, mut ed, mut i0) = (vec![], vec![], vec![], vec![], 0);
    for m in ms { for (t, &q) in m.t.iter().zip(&m.q) { let at = &ap.atom_types[*ap.atom_type_dict.get(t).unwrap_or_else(|| panic!("no atom type {t}"))]; let h = pn.types.get(t).map_or(0.0, |p| p.h_real); rq.push([at.r_vdw, at.e_vdw.sqrt(), q, h]); sr.push([0.0, 0.0, h, 0.0]); }
        ed.extend(m.bonds.iter().map(|&(a, b)| (a + i0, b + i0))); for &h in &m.host { let p = pn.types[&m.t[h]]; ed.push((h as u32 + i0, (nr + rs.len()) as u32)); rs.push([p.r_epair, p.h_epair, 0.0, 0.0]); } i0 += m.t.len() as u32; }
    rq.resize(nr + rs.len(), [0.0; 4]); sr.extend(rs); PnSystem::from_parts(nr, rq, sr, &ed, pn.cfg)
}
/// Rigid poses (rotation, shift) of the molecules -> particles, representable in f32.
fn pose(ms: &[&Mol], p: &[(Vec4d, Vec3d)], x: &mut Vec<Vec3d>) { let mut put = |v: Vec3d, (q, s): (Vec4d, Vec3d)| { let v = qrotate(q, v) + s; x.push(Vec3d::new(v.x as f32 as f64, v.y as f32 as f64, v.z as f32 as f64)); }; for (m, &p) in ms.iter().zip(p) { for &v in &m.x { put(v, p); } } for (m, &p) in ms.iter().zip(p) { for &v in &m.sx { put(v, p); } } }

/// Dimers: first an H-bond, H of `b` 1.9 Å from the lone-pair host of `a` in the direction of the lone pair; then random orientations with the given shortest distance of atoms.
const DMIN: [f64; 9] = [1.5, 1.8, 2.0, 2.5, 3.0, 4.0, 6.0, 12.0, 40.0];
fn dimers(a: &Mol, b: &Mol, rg: &mut Rng) -> Vec<Vec3d> {
    let e = Vec4d::new(0.0, 0.0, 0.0, 1.0); let mut x = Vec::new(); let s = a.lone.iter().position(|&l| l).expect("lone pair"); let mut u = a.sx[s] - a.x[a.host[s]]; u.normalize(); let d = b.lone.iter().position(|&l| !l).expect("donor H"); let h = b.x[b.host[d]]; let mut v = b.sx[d] - h; v.normalize();
    let w = u * -1.0; let c = v.cross(w); let q = [c.x, c.y, c.z, 1.0 + v.dot(w)]; let r = q.iter().map(|v| v * v).sum::<f64>().sqrt(); assert!(r > 1e-3, "opposite directions"); let q = Vec4d::new(q[0] / r, q[1] / r, q[2] / r, q[3] / r); pose(&[a, b], &[(e, Vec3d::default()), (q, a.x[a.host[s]] + u * 1.9 - qrotate(q, h))], &mut x);
    for d in DMIN { let (q, n) = (rg.quat(), rg.vec()); let dm = |s: f64| a.x.iter().flat_map(|&p| b.x.iter().map(move |&r| (qrotate(q, r) + n * s - p).norm())).fold(f64::INFINITY, f64::min); let (mut lo, mut hi) = (0.0, 100.0); for _ in 0..60 { let m = 0.5 * (lo + hi); if dm(m) < d { lo = m; } else { hi = m; } } pose(&[a, b], &[(e, Vec3d::default()), (q, n * hi)], &mut x); }
    x
}

/// All replicas: worst deviations, separately for atoms and sites; terms of energy show what was tested.
fn compare(name: &str, s: &PnSystem, x: &[Vec3d]) {
    let n = s.reqs.len(); let m = x.len() / n; let mut g = PnOcl::new(s, m).expect("PnOcl::new"); let (mut f, mut e) = (vec![Vec3d::default(); x.len()], vec![0.0; m]); g.forces(x, &mut f, &mut e).unwrap();
    println!("{name}: {} atoms + {} sites, {m} replicas, {} kB on {}", s.nreal, n - s.nreal, g.bytes / 1024, g.device()); let mut bad = Vec::new(); let mut all = (0.0f64, 0.0f64); let mut big = PnEnergy::default();
    for r in 0..m { let q = r * n..(r + 1) * n; let mut fr = vec![Vec3d::default(); n]; let er = s.eval_particles(&x[q.clone()], &mut fr); let fg = &f[q]; let worst = |a: usize, b: usize| (a..b).map(|i| (i, (fg[i] - fr[i]).norm())).fold((a, 0.0), |w, v| if v.1 > w.1 || v.1.is_nan() { v } else { w }); let (wa, ws) = (worst(0, s.nreal), worst(s.nreal, n)); let w = if wa.1 > ws.1 { wa } else { ws };
        let fm = fr.iter().map(|f| f.norm()).fold(0.0, f64::max); let sum = fg.iter().fold(Vec3d::default(), |a, &b| a + b).norm(); let de = (e[r] - er.total()).abs(); let [ev, ec, eh, es] = er.terms();
        println!("  {r:2}: E {:11.6} (vdW {ev:9.5} Coul {ec:9.5} H2 {eh:9.5} SR {es:9.5}) dE {de:.1e} | max|F| {fm:8.4}, dF atoms {:.1e} sites {:.1e}, |sum F| {sum:.1e}; worst particle {} GPU {:?} CPU {:?}", er.total(), wa.1, ws.1, w.0, fg[w.0].array(), fr[w.0].array());
        all = (all.0.max(w.1), all.1.max(de)); for (b, v) in [(&mut big.vdw, ev), (&mut big.coul, ec), (&mut big.h2, eh), (&mut big.sr, es)] { *b = b.max(v.abs()); } if !(w.1 < TOL_F && de < TOL_E && sum < TOL_F * 10.0) { bad.push(r); } }
    println!("{name}: worst dF {:.2e} eV/Å, worst dE {:.2e} eV; largest terms {big:?}", all.0, all.1); assert!(big.terms().iter().all(|&v| v > 1e-3), "{name}: some term was not tested: {big:?}"); assert!(bad.is_empty(), "{name}: replicas {bad:?} differ by more than {TOL_F} eV/Å or {TOL_E} eV, see the table");
}

#[test] fn water_dimer() { let w = mol("H2O"); compare("H2O-H2O", &system(&[&w, &w]), &dimers(&w, &w, &mut Rng(11))); }
#[test] fn formic_acid_water() { let (a, w) = (mol("HCOOH"), mol("H2O")); compare("HCOOH-H2O", &system(&[&a, &w]), &dimers(&a, &w, &mut Rng(12))); }
#[test] fn pyridine_water() { let (a, w) = (mol("C5H5N"), mol("H2O")); compare("C5H5N-H2O", &system(&[&a, &w]), &dimers(&a, &w, &mut Rng(13))); }
/// 12 waters, 36 atoms and 48 sites: more than one workgroup and tile of both classes.
#[test] fn water_cluster() {
    let w = mol("H2O"); let ms = [&w; 12]; let mut rg = Rng(14); let mut x = Vec::new(); for _ in 0..8 { let p: Vec<_> = (0..12).map(|i| (rg.quat(), Vec3d::new((i % 3) as f64, (i / 3 % 2) as f64, (i / 6) as f64) * 3.2 + rg.vec() * 0.2)).collect(); pose(&ms, &p, &mut x); } compare("12 H2O", &system(&ms), &x);
}
/// A replica gives the same bits alone, in another place, and next to other replicas; energy of distant molecules is that of isolated ones; a system without sites works.
#[test] fn replicas_independent() {
    let w = mol("H2O"); let s = system(&[&w, &w]); let n = s.reqs.len(); let x = dimers(&w, &w, &mut Rng(15)); let m = x.len() / n; let mut g = PnOcl::new(&s, m).unwrap(); let (mut f, mut e) = (vec![Vec3d::default(); x.len()], vec![0.0; m]); g.forces(&x, &mut f, &mut e).unwrap();
    let s1 = system(&[&w]); let mut x1 = Vec::new(); pose(&[&w], &[(Vec4d::new(0.0, 0.0, 0.0, 1.0), Vec3d::default())], &mut x1); let e2 = 2.0 * s1.eval_particles(&x1, &mut vec![Vec3d::default(); x1.len()]).total(); // not zero: the site beyond one H is three links from the other H, so they interact
    let far = m - 1; println!("two isolated molecules {e2} eV, dimers {e:?}"); assert!(e[0] - e2 < -0.1 && (e[far] - e2).abs() < 1e-4, "energy {} eV of H-bond, {} eV of molecules 40 Å apart, two isolated {e2} eV", e[0], e[far]);
    let (mut f1, mut e1) = (vec![Vec3d::default(); n], [0.0]); for r in (0..m).rev() { g.forces(&x[r * n..(r + 1) * n], &mut f1, &mut e1).unwrap(); assert!(f1[..] == f[r * n..(r + 1) * n] && e1[0] == e[r], "replica {r} alone: E {} in a batch {}", e1[0], e[r]); }
    let na = s.nreal; let s0 = PnSystem::from_parts(na, s.reqs[..na].to_vec(), s.sr[..na].to_vec(), &[(0, 1), (0, 2), (3, 4), (3, 5)], s.cfg); let mut g0 = PnOcl::new(&s0, 1).unwrap(); let (mut f0, mut fr) = (vec![Vec3d::default(); na], vec![Vec3d::default(); na]); g0.forces(&x[..na], &mut f0, &mut e1).unwrap(); let er = s0.eval_particles(&x[..na], &mut fr).total();
    let d = f0.iter().zip(&fr).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max); println!("without sites: E {} CPU {er}, dF {d:.1e}", e1[0]); assert!(d < TOL_F && (e1[0] - er).abs() < TOL_E);
}

/// Sites placed and their forces given back to atoms on the GPU (`forces_atoms`, opencl/pn_sites.cl) against `PnSystem::eval` (CPU, f64): atoms in, forces on atoms out. The pairs cover every kind of site.
/// The chain rule multiplies forces of sites by 1.2 Å / bond length ~ 1 and sums a few of them per atom, so the same tolerances as for the pair kernels apply.
#[test] fn sites_on_gpu() {
    let mut ap = Params::new(); ap.load_atom_types(data("AtomTypes_MMFFsp3.dat")); let pn = PnParams::load(&data("hbond_pn/EpairTypes.dat")); let mut rg = Rng(0x5EED_0002);
    for (an, bn) in [("HCOOH", "H2O"), ("C4H3NO2", "NH3"), ("C5H5N", "CH2NH"), ("HCONH2", "HCN")] { // carbonyl + tetrahedral + beyond H; imide + pyramid; planar N; amide + nitrile
        let (a, b) = (mol(an), mol(bn)); let (na, nr, nref) = (a.t.len(), a.t.len() + b.t.len(), a.t.len() + b.t.len() + a.sx.len() + b.sx.len()); let t = [a.t.clone(), b.t.clone()].concat(); let q = [a.q.clone(), b.q.clone()].concat();
        let bonds: Vec<[i32; 2]> = a.bonds.iter().map(|&(i, j)| [i as i32, j as i32]).chain(b.bonds.iter().map(|&(i, j)| [(i as usize + na) as i32, (j as usize + na) as i32])).collect(); let s = PnSystem::build(&t, &q, &bonds, &ap, &pn);
        let x: Vec<Vec3d> = dimers(&a, &b, &mut rg).chunks_exact(nref).flat_map(|c| c[..nr].to_vec()).collect(); let m = x.len() / nr; let mut g = PnOcl::new(&s, m).expect("PnOcl::new"); let (mut f, mut e) = (vec![Vec3d::default(); x.len()], vec![0.0; m]); g.forces_atoms(&x, &mut f, &mut e).unwrap();
        let (mut w, mut df, mut de, mut fm, mut st, mut at) = (s.scratch(), 0.0f64, 0.0f64, 0.0f64, 0.0f64, (0, 0, Vec3d::default(), Vec3d::default())); let kinds: std::collections::BTreeSet<String> = s.sites.iter().map(|k| format!("{:?}", k.kind)).collect();
        for r in 0..m { let mut fr = vec![Vec3d::default(); nr]; let er = s.eval(&x[r * nr..(r + 1) * nr], &mut fr, &mut w); de = de.max((e[r] - er.total()).abs()); let (mut sum, mut tq) = (Vec3d::default(), Vec3d::default());
            for i in 0..nr { let (fg, d) = (f[r * nr + i], (f[r * nr + i] - fr[i]).norm()); fm = fm.max(fr[i].norm()); sum = sum + fg; tq = tq + x[r * nr + i].cross(fg); if d > df || d.is_nan() { df = d; at = (r, i, fg, fr[i]); } } st = st.max(sum.norm()).max(tq.norm() / 10.0); }
        println!("{an}-{bn}: {nr} atoms, {} sites {kinds:?}, {m} replicas: worst dF {df:.2e} eV/Å (replica {} atom {}: GPU {:?} CPU {:?}), worst dE {de:.2e} eV, max|F| {fm:.3}, largest |sum F| or |torque|/10 Å {st:.1e}", s.nsites(), at.0, at.1, at.2.array(), at.3.array());
        assert!(df < TOL_F && de < TOL_E && st < TOL_F * 10.0, "{an}-{bn}: GPU differs from CPU by {df:.2e} eV/Å, {de:.2e} eV; total force or torque/10 Å {st:.1e}");
    }
}
