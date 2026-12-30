//! Relaxation with large time steps: stiff terms (bonds, angles, planarity, ports, colliding atoms) are solved implicitly, everything soft is explicit.
//!
//! Outer step (one evaluation of non-bonded and other soft forces F_s), y = x0 + h v + h² F_s/m:
//!     minimize Φ(x) = Σ m/(2h²) |x − y|² + E_stiff(x) + E_rep(x)
//! by Gauss-Newton steps with a line search. Matrix: m/h² + K_bonded + K_rep, where K = Σ k ∇r ∇rᵀ is positive for each term.
//!  - m/h² + K_bonded has a pattern given by topology: exact sparse factorization (`BlockChol`), storage and ordering fixed at setup.
//!  - K_rep changes its pattern all the time, so it never enters the factor: conjugate gradients preconditioned by the bonded factor. The matrix and the preconditioner share the
//!    rigid translations and rotations. Total translation is taken out before the solution, so P is exact; L is conserved to first order in the rotation per step.
//! Collisions: the fixed pair potential is cut at its minimum R0 (as WCA): repulsive part (r<R0) stiff, well and tail soft. The list of the stiff part holds all pairs with r < R0 + 2 dmax and no
//! atom moves more than dmax per outer step, so no pair can start to collide unseen. The sum of both parts is the full potential, so the minimum does not depend on the split.
//! Theory: notes/designs/2026-12-27_smoothed_sampling_stiff_dofs.md §5, §6; report: notes/reports/2026-12-27_stiff_relax_rust.md
use crate::nonbonded::NonBondedFF;
use numcore::math::block_chol::{BlockChol, Slot};
use numtypes::{Mat3d, Vec3d, VEC3D_ZERO};

pub const ACC: f64 = 9.648533212e-3; // (eV/Å)/amu in Å/fs²
const COULOMB_CONST: f64 = 14.3996448915; // eV Å / e²

/// Bonded forcefield split to stiff and soft terms. Nodes: atoms first, then optional sites (`nsites`), then optional unit vectors (pi orbitals), all solved together.
pub trait StiffFF: Send {
    /// Copy for another thread.
    fn boxed_clone(&self) -> Box<dyn StiffFF> { panic!("StiffFF::boxed_clone: this forcefield cannot be copied") }
    fn natoms(&self) -> usize;
    /// Particles right after the atoms that have mass and move, but belong to the forcefield and not to the caller: sites of lone pairs and donor H (`pn`), held by springs.
    fn nsites(&self) -> usize { 0 }
    fn nnodes(&self) -> usize { self.natoms() + self.nsites() }
    /// All pairs of nodes that get an off-diagonal block.
    fn pairs(&self) -> Vec<(u32, u32)>;
    /// Starting values of all nodes after the atoms (sites, then unit vectors) for atoms at `x`.
    fn init_units(&self, _x: &[Vec3d], u: &mut [Vec3d]) { assert!(u.is_empty(), "StiffFF::init_units: this forcefield has {} unit vectors but does not say how they start", u.len()); }
    /// Look up the storage of all blocks, once.
    fn bind(&mut self, c: &BlockChol);
    /// Energy of stiff terms; adds forces to `f`. For unit vectors the force must be perpendicular to them.
    fn eval_stiff(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64;
    /// Add Σ k ∇r ∇rᵀ at the geometry of the last `eval_stiff`.
    fn add_stiffness(&mut self, c: &mut BlockChol);
    /// Energy of soft bonded terms (torsions) at the geometry of the last `eval_stiff`; adds forces to `f`.
    fn eval_soft(&mut self, _x: &[Vec3d], _f: &mut [Vec3d]) -> f64 { 0.0 }
    /// Topology and parameters for opencl/stiff_relax.cl, after `bind`.
    fn tables(&self) -> Tables { panic!("StiffFF::tables: this forcefield has no OpenCL version") }
}

/// Integer and float tables of the OpenCL kernel, one array each; `defs`: offsets of sections (O_*, F_*) and their numbers of items (N_*).
#[derive(Clone, Debug, Default)] pub struct Tables { pub defs: Vec<(String, usize)>, pub i: Vec<i32>, pub f: Vec<f32> }
impl Tables {
    pub fn def(&mut self, name: &str, v: usize) { self.defs.push((name.into(), v)); }
    pub fn ints(&mut self, name: &str, v: impl IntoIterator<Item = i32>) { let o = self.i.len(); self.def(&format!("O_{name}"), o); self.i.extend(v); }
    pub fn floats(&mut self, name: &str, v: impl IntoIterator<Item = f64>) { let o = self.f.len(); self.def(&format!("F_{name}"), o); self.f.extend(v.into_iter().map(|v| v as f32)); }
}
#[inline] pub fn code(s: &Slot) -> i32 { (s.k * 2 + s.t as u32) as i32 } // block and its transposition in one integer

/// Stiff potential acting on each atom separately, e.g. the wall of a surface. It belongs to the diagonal blocks, so it is inverted exactly with the bonds.
pub trait SiteFF: Send {
    /// Energy, force and curvature d²E/dz² of atom `i` at `x`; only the positive part of the curvature is used.
    fn eval(&mut self, i: usize, x: Vec3d) -> (f64, Vec3d, f64);
    /// Copy for another thread.
    fn boxed_clone(&self) -> Box<dyn SiteFF> { panic!("SiteFF::boxed_clone: this potential cannot be copied") }
}
impl Clone for Box<dyn StiffFF> { fn clone(&self) -> Self { (**self).boxed_clone() } }
impl Clone for Box<dyn SiteFF> { fn clone(&self) -> Self { (**self).boxed_clone() } }
/// Bonded forcefield chosen at run time.
impl StiffFF for Box<dyn StiffFF> {
    fn boxed_clone(&self) -> Box<dyn StiffFF> { (**self).boxed_clone() }
    fn natoms(&self) -> usize { (**self).natoms() } fn nsites(&self) -> usize { (**self).nsites() } fn nnodes(&self) -> usize { (**self).nnodes() } fn pairs(&self) -> Vec<(u32, u32)> { (**self).pairs() } fn init_units(&self, x: &[Vec3d], u: &mut [Vec3d]) { (**self).init_units(x, u) } fn bind(&mut self, c: &BlockChol) { (**self).bind(c) }
    fn eval_stiff(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 { (**self).eval_stiff(x, f) } fn add_stiffness(&mut self, c: &mut BlockChol) { (**self).add_stiffness(c) } fn eval_soft(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 { (**self).eval_soft(x, f) } fn tables(&self) -> Tables { (**self).tables() }
}

/// Add k g gᵀ of one internal coordinate; `s`: slots of (p,q), q<=p, row by row.
#[inline(always)] pub fn add_gn(c: &mut BlockChol, s: &[Slot], k: f64, g: &[Vec3d]) { let mut n = 0; for p in 0..g.len() { for q in 0..=p { c.add_outer(s[n], k, g[p], g[q]); n += 1; } } }
pub fn bind_term<const N: usize>(c: &BlockChol, a: &[usize]) -> [Slot; N] { let mut s = [Slot::default(); N]; let mut n = 0; for p in 0..a.len() { for q in 0..=p { s[n] = c.slot(a[p], a[q]); n += 1; } } assert_eq!(n, N, "bind_term: {} nodes for {N} slots", a.len()); s }

/// How the repulsive part of the pair potential is treated. `Full` is the method, the others are kept for comparison.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Contact { Full, Spring, Explicit } // the function itself | one-sided spring of constant stiffness, rest explicit | all explicit

/// Preconditioner of the linear system A = m/h² + K_bonded + K_rep.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Pre { Factor, FactorDiag, Jacobi } // factorized m/h² + K_bonded | the same with diagonal blocks of K_rep | diagonal blocks of A, nothing is factorized
/// Iteration. Only `Cg` needs dot products. `Momentum`: d = w z + b d, x += d, b=0 in the first and last sweep, as FireCore/cpp/common/math/ProjectiveDynamics_d.cpp:updateIterativeMomentum. `Cheb`: the same with the optimal w, b for eigenvalues of P⁻¹A in lo..hi.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Iter { Cg, Momentum { n: usize, w: f64, b: f64 }, Cheb { n: usize, lo: f64, hi: f64 } }

#[derive(Copy, Clone, Debug)] pub struct Pair { i: u32, j: u32, r0: f64, e0: f64, qq: f64 }
#[derive(Copy, Clone, Debug)] struct Hit { i: u32, j: u32, r0: f64, e0: f64, n: Vec3d, k: f64 }

/// Lennard-Jones + damped Coulomb over a neighbor list, same function as `NonBondedFF` without force clamping; below `core`·R0 continued by its 2nd order expansion, so overlapping atoms have finite forces.
#[derive(Clone)]
pub struct PairFF {
    pub n: usize, pub contact: Contact, pub rcut: f64, pub skin: f64, pub core: f64,
    r2damp: f64, reqs: Vec<[f64; 4]>, excl: Vec<Vec<u32>>, list: Vec<Pair>, xl: Vec<Vec3d>, hits: Vec<Hit>, uc: [f64; 3], pub n_build: usize,
    pub n_core: usize, // pairs below core·R0 at the last evaluation: there the potential differs from LJ. With `pn`: pairs below PN_CORE
    pn: Option<PnPairs>, // Some: the hydrogen-bond model `crate::pn` instead of LJ
}
const K_SPRING: f64 = 3040.0; // LJ curvature at 0.8 R0, in E0/R0²

/// Point Coulomb of the model `pn` is replaced below this distance [Å] by a parabola in r with the same value and slope (inside of a charged sphere). The Morse wall is finite at r=0, so there an attraction 1/r would win:
/// two overlapping atoms of opposite charge would fall into each other. Pairs that are not excluded never come this close in a molecule; a result with such a pair is reported by `n_core`, as the core of LJ.
pub const PN_CORE: f64 = 0.5;
/// Site-atom pair: amplitude h [eV], R_epair [Å].
#[derive(Copy, Clone, Debug)] pub struct SrPair { pub i: u32, pub j: u32, pub h: f64, pub r0: f64 } // i: atom, j: site
#[derive(Clone, Debug)] struct PnPairs { nreal: usize, alpha: f64, cut: f64, all: Vec<SrPair>, sr: Vec<SrPair> } // all: every pair with h != 0; sr: those near enough at the last rebuild

impl PairFF {
    /// Hydrogen-bond model `crate::pn` over atoms and sites of `s`: the same energy as `PnSystem::eval_particles`. H2 multiplies the attractive branch of Morse by t = 1 - min(Hi Hj, 0): e u (u - 2t) = e t² w (w - 2), w = u/t,
    /// so it is again a Morse function with R0' = R0 - ln(t)/alpha, E0' = e t² (as the H-bond factor of LJ). Its wall r < R0' is stiff, all of it: finite and convex down to r=0, so no core is needed; Coulomb and the site-atom term are soft.
    pub fn new_pn(s: &crate::pn::PnSystem, rcut: f64) -> Self {
        let (n, c) = (s.reqs.len(), &s.cfg); let excl: Vec<Vec<u32>> = s.excl.chunks_exact(crate::pn::EXCL_MAX).map(|r| r.iter().take_while(|&&j| j >= 0).map(|&j| j as u32).collect()).collect();
        let mut all = Vec::new(); for j in s.nreal..n { for i in 0..s.nreal { let h = c.s_epairs * s.sr[j][1] * s.sr[i][2]; if h != 0.0 && !excl[j].contains(&(i as u32)) { all.push(SrPair { i: i as u32, j: j as u32, h, r0: s.sr[j][0] }); } } }
        assert!(rcut > c.sr_cut, "PairFF::new_pn: rcut={rcut} is not longer than the cutoff {} of the site-atom term", c.sr_cut);
        let mut p = Self { n, contact: Contact::Full, rcut, skin: 1.5, core: 0.0, r2damp: c.rdamp * c.rdamp, reqs: s.reqs.clone(), excl, list: Vec::new(), xl: vec![VEC3D_ZERO; n], hits: Vec::new(), uc: [0.0; 3], n_build: 0, n_core: 0, pn: Some(PnPairs { nreal: s.nreal, alpha: c.alpha, cut: c.sr_cut, sr: Vec::with_capacity(all.len()), all }) };
        p.reserve(); p
    }
    pub fn is_pn(&self) -> bool { self.pn.is_some() }
    /// Site-atom pairs, exponent of Morse, cutoff of the site-atom term, if this is the model `pn`.
    pub fn pn(&self) -> Option<(&[SrPair], f64, f64)> { self.pn.as_ref().map(|p| (&p.all[..], p.alpha, p.cut)) }
    /// Coulomb below PN_CORE: E = q (a + b r²).
    pub fn pn_core(&self) -> [f64; 2] { let i2 = 1.0 / (PN_CORE * PN_CORE + self.r2damp); let i = i2.sqrt(); [i + 0.5 * PN_CORE * PN_CORE * i * i2, -0.5 * i * i2] }
    fn eval_soft_pn(&mut self, x: &[Vec3d], f: &mut [Vec3d], dmax: f64) -> f64 {
        let [ca, cb] = self.pn_core(); let pn = self.pn.as_ref().unwrap(); assert!(self.contact != Contact::Spring, "PairFF: Contact::Spring is only for Lennard-Jones");
        let (rc, rs, al, full) = (self.rcut, 0.8 * self.rcut, pn.alpha, self.contact == Contact::Full); let (mut e, mut nc) = (0.0, 0);
        for p in &self.list {
            let (i, j) = (p.i as usize, p.j as usize); let d = x[j] - x[i]; let r2 = d.norm2(); if r2 > rc * rc { continue; } let r = r2.sqrt();
            if full && r < p.r0 + 2.0 * dmax && p.e0 > 0.0 { self.hits.push(Hit { i: p.i, j: p.j, r0: p.r0, e0: p.e0, n: VEC3D_ZERO, k: 0.0 }); }
            let (mut u, mut g) = if full && r < p.r0 { (-p.e0, 0.0) } else { let w = (-al * (r - p.r0)).exp(); (p.e0 * w * (w - 2.0), -2.0 * al * p.e0 * w * (w - 1.0) / r) }; // g = (dU/dr)/r
            if r < PN_CORE { nc += 1; u += p.qq * (ca + cb * r2); g += 2.0 * p.qq * cb; } else { let i2 = 1.0 / (r2 + self.r2damp); let c = p.qq * i2.sqrt(); u += c; g -= c * i2; }
            if r > rs { let t = (r - rs) / (rc - rs); let sw = 1.0 - t * t * t * (10.0 - t * (15.0 - 6.0 * t)); g = g * sw - u * 30.0 * t * t * (1.0 - t) * (1.0 - t) / ((rc - rs) * r); u *= sw; }
            e += u; let fi = d * g; f[i].add(fi); f[j].sub(fi);
        }
        for p in &pn.sr { let (i, j) = (p.i as usize, p.j as usize); let (u, fi) = crate::pn::laws::sr3(x[j] - x[i], p.h, p.r0, pn.cut); e += u; f[i].add(fi); f[j].sub(fi); }
        self.n_core = nc; e
    }
    fn eval_rep_pn(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 {
        let al = self.pn.as_ref().unwrap().alpha; let mut e = 0.0;
        for h in self.hits.iter_mut() { let (i, j) = (h.i as usize, h.j as usize); let d = x[j] - x[i]; let r2 = d.norm2(); if r2 >= h.r0 * h.r0 { h.k = 0.0; continue; }
            let r = r2.sqrt(); assert!(r > 1e-6, "PairFF::eval_rep: atoms {i} and {j} coincide (r={r:.1e} Å), direction of repulsion undefined"); let w = (-al * (r - h.r0)).exp();
            h.n = d * (1.0 / r); h.k = 2.0 * al * al * h.e0 * w * (2.0 * w - 1.0); e += h.e0 * (w - 1.0) * (w - 1.0); let fi = h.n * (-2.0 * al * h.e0 * w * (w - 1.0)); f[i].add(fi); f[j].sub(fi); }
        e
    }
    /// `rcut` = infinity: all pairs, listed once. Finite: potential switched off smoothly between 0.8 rcut and rcut.
    pub fn new(nb: &NonBondedFF, rcut: f64) -> Self {
        assert!(!nb.b_pbc, "PairFF::new: periodic images are not implemented"); let n = nb.natoms; let w = nb.excl.len() / n.max(1);
        let excl = (0..n).map(|i| nb.excl.as_slice()[i * w..(i + 1) * w].iter().take_while(|&&j| j >= 0).map(|&j| j as u32).collect()).collect();
        let mut s = Self { n, contact: Contact::Full, rcut, skin: 1.5, core: 0.6, r2damp: nb.rdamp * nb.rdamp, reqs: nb.reqs.as_slice().to_vec(), excl, list: Vec::new(), xl: vec![VEC3D_ZERO; n], hits: Vec::new(), uc: [0.0; 3], n_build: 0, n_core: 0, pn: None };
        s.set_core(0.6); s.reserve(); s
    }
    /// Memory for lists, so steps do not allocate; also after `clone`, which copies only what is used.
    pub fn reserve(&mut self) { let n = self.n; let (a, b) = (self.list.len(), self.hits.len()); self.list.reserve((if self.rcut.is_finite() { 200 * n } else { n * n / 2 }).saturating_sub(a)); self.hits.reserve((60 * n).saturating_sub(b)); }
    pub fn set_core(&mut self, core: f64) { assert!(self.pn.is_none(), "PairFF::set_core: the model pn has no core of the wall"); assert!(core > 0.3 && core < 0.95, "PairFF::set_core: core={core} outside (0.3,0.95)"); self.core = core; let u6 = core.powi(-6); self.uc = [u6*u6 - 2.0*u6 + 1.0, -12.0 * (u6*u6 - u6) / core, (156.0*u6*u6 - 84.0*u6) / (core*core)]; }
    /// Repulsive part in units of E0, as a function of s=r/R0<1: value (zero at s=1), first and second derivative.
    #[inline(always)] fn rep(&self, s: f64) -> (f64, f64, f64) {
        if s < self.core { let d = s - self.core; let [u, g, k] = self.uc; (u + d * (g + 0.5 * k * d), g + k * d, k) }
        else { let i2 = 1.0 / (s * s); let u6 = i2 * i2 * i2; (u6 * (u6 - 2.0) + 1.0, -12.0 * u6 * (u6 - 1.0) / s, u6 * (156.0 * u6 - 84.0) * i2) }
    }
    fn rebuild(&mut self, x: &[Vec3d]) {
        self.list.clear(); self.xl.copy_from_slice(&x[..self.n]); self.n_build += 1; let r2 = (self.rcut + self.skin).powi(2);
        let n = match &mut self.pn { None => self.n, Some(p) => { let r2 = if self.rcut.is_finite() { (p.cut + self.skin).powi(2) } else { f64::INFINITY }; p.sr.clear(); let PnPairs { all, sr, .. } = p; sr.extend(all.iter().filter(|q| (x[q.j as usize] - x[q.i as usize]).norm2() < r2)); p.nreal } };
        for i in 0..n { let xi = x[i]; for j in i + 1..n { if (x[j] - xi).norm2() > r2 { continue; } if let Some([r0, e0, qq]) = self.pair(i, j) { self.list.push(Pair { i: i as u32, j: j as u32, r0, e0, qq }); } } }
    }
    /// R0, E0 and charge product [eV Å] of a pair, None if excluded.
    #[inline] pub fn pair(&self, i: usize, j: usize) -> Option<[f64; 3]> {
        if self.excl[i].contains(&(j as u32)) { return None; } let (a, b) = (self.reqs[i], self.reqs[j]);
        if let Some(p) = &self.pn { assert!(i < p.nreal && j < p.nreal, "PairFF::pair: {i},{j} of {} atoms, sites have no such pairs", p.nreal); let t = 1.0 - (a[3] * b[3]).min(0.0); return Some([a[0] + b[0] - t.ln() / p.alpha, a[1] * b[1] * t * t, COULOMB_CONST * a[2] * b[2]]); }
        let hb = 1.0 + (a[3] * b[3]).min(0.0); // H-bond term of NonBondedFF scales r⁻¹²: the same as another R0, E0
        assert!(hb > 0.0, "PairFF: H-bond factor {hb} <= 0 of atoms {i},{j} (Hb {} {}) removes repulsion", a[3], b[3]); Some([(a[0] + b[0]) * hb.powf(1.0 / 6.0), a[1] * b[1] / hb, COULOMB_CONST * a[2] * b[2]])
    }
    /// Constants of the potential: core, its three coefficients, damping of Coulomb squared.
    pub fn consts(&self) -> [f64; 5] { [self.core, self.uc[0], self.uc[1], self.uc[2], self.r2damp] }
    /// Soft part: adds forces, returns energy. In the same pass collects pairs that can collide before the next call, if no atom moves more than `dmax`.
    pub fn eval_soft(&mut self, x: &[Vec3d], f: &mut [Vec3d], dmax: f64) -> f64 {
        if self.n_build == 0 || (self.rcut.is_finite() && { let m2 = (0.5 * self.skin).powi(2); x.iter().zip(&self.xl).any(|(a, b)| (*a - *b).norm2() > m2) }) { self.rebuild(x); }
        self.hits.clear(); self.n_core = 0; if self.pn.is_some() { return self.eval_soft_pn(x, f, dmax); } let (rc, rs) = (self.rcut, 0.8 * self.rcut); let mut e = 0.0;
        for p in &self.list {
            let (i, j) = (p.i as usize, p.j as usize); let d = x[j] - x[i]; let r2 = d.norm2(); if r2 > rc * rc { continue; }
            let rh = p.r0 + 2.0 * dmax; if r2 < rh * rh && self.contact != Contact::Explicit && p.e0 > 0.0 { self.hits.push(Hit { i: p.i, j: p.j, r0: p.r0, e0: p.e0, n: VEC3D_ZERO, k: 0.0 }); }
            let (mut u, mut g) = if r2 < p.r0 * p.r0 { // g = (dU/dr)/r
                let r = r2.sqrt(); let s = r / p.r0; if s < self.core { self.n_core += 1; }
                match self.contact { Contact::Full => (-p.e0, 0.0), c => { let (mut u, mut g, _) = self.rep(s); if c == Contact::Spring { let t = 1.0 - s; u -= 0.5 * K_SPRING * t * t; g += K_SPRING * t; } (p.e0 * (u - 1.0), p.e0 * g / (p.r0 * r)) } }
            } else { let i2 = p.r0 * p.r0 / r2; let u6 = i2 * i2 * i2; (p.e0 * u6 * (u6 - 2.0), -12.0 * p.e0 * u6 * (u6 - 1.0) / r2) };
            if p.qq != 0.0 { let i2 = 1.0 / (r2 + self.r2damp); let c = p.qq * i2.sqrt(); u += c; g -= c * i2; }
            if r2 > rs * rs { let r = r2.sqrt(); let t = (r - rs) / (rc - rs); let sw = 1.0 - t * t * t * (10.0 - t * (15.0 - 6.0 * t)); g = g * sw - u * 30.0 * t * t * (1.0 - t) * (1.0 - t) / ((rc - rs) * r); u *= sw; }
            e += u; let fi = d * g; f[i].add(fi); f[j].sub(fi);
        }
        e
    }
    /// Stiff part on the collected pairs; adds forces, stores direction and stiffness of each contact for `mul_stiffness`.
    pub fn eval_rep(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 {
        if self.pn.is_some() { return self.eval_rep_pn(x, f); } let mut hits = std::mem::take(&mut self.hits); let mut e = 0.0;
        for h in hits.iter_mut() { let (i, j) = (h.i as usize, h.j as usize); let d = x[j] - x[i]; let r2 = d.norm2(); if r2 >= h.r0 * h.r0 { h.k = 0.0; continue; }
            let r = r2.sqrt(); assert!(r > 1e-6, "PairFF::eval_rep: atoms {i} and {j} coincide (r={r:.1e} Å), direction of repulsion undefined"); let s = r / h.r0;
            let (u, g, k) = if self.contact == Contact::Spring { (0.5 * K_SPRING * (1.0 - s) * (1.0 - s), -K_SPRING * (1.0 - s), K_SPRING) } else { self.rep(s) };
            h.n = d * (1.0 / r); h.k = k * h.e0 / (h.r0 * h.r0); e += h.e0 * u; let fi = h.n * (g * h.e0 / h.r0); f[i].add(fi); f[j].sub(fi); }
        self.hits = hits; e
    }
    pub fn n_active(&self) -> usize { self.hits.iter().filter(|h| h.k > 0.0).count() }
    /// y += K_rep p
    #[inline] fn mul_stiffness(&self, p: &[Vec3d], y: &mut [Vec3d]) { for h in &self.hits { if h.k > 0.0 { let (i, j) = (h.i as usize, h.j as usize); let t = h.n * (h.k * h.n.dot(p[j] - p[i])); y[j].add(t); y[i].sub(t); } } }
    /// Off-diagonal blocks of K_rep only: y += (K_rep - diag K_rep) p
    fn mul_offdiag(&self, p: &[Vec3d], y: &mut [Vec3d]) { for h in &self.hits { if h.k > 0.0 { let (i, j) = (h.i as usize, h.j as usize); y[i].add_mul(h.n, -h.k * h.n.dot(p[j])); y[j].add_mul(h.n, -h.k * h.n.dot(p[i])); } } }
    fn add_diag(&self, c: &mut BlockChol) { for h in &self.hits { if h.k > 0.0 { let (n, m) = (h.n, h.n * h.k); let b = [m.x*n.x, m.x*n.y, m.x*n.z, m.y*n.x, m.y*n.y, m.y*n.z, m.z*n.x, m.z*n.y, m.z*n.z]; c.add_diag_block(h.i as usize, &b); c.add_diag_block(h.j as usize, &b); } } }
}

#[derive(Clone, Debug)]
pub struct StiffCfg {
    pub h: f64, pub h_min: f64, pub h_max: f64, pub h_inc: f64, pub h_dec: f64, // time step [fs] and its adaptation, as in FIRE
    pub damp: f64,       // velocity kept after each outer step. Rigid rotation has power F·v = 0, so the reset alone would never stop it
    pub dmax: f64,       // largest displacement of an atom per outer step [Å]
    pub n_inner: usize,  // Gauss-Newton steps per outer step. 1 is the fastest up to 116 atoms on CPU and GPU; 3 needs fewer evaluations of soft forces, for systems where they are expensive
    pub tol_inner: f64,  // stop them if the last changed the displacement by less than this fraction
    pub tol_cg: f64, pub max_cg: usize,
    pub lin: (Pre, Iter), // linear solver; (Factor, Cg) is the method, the others are kept for comparison
    pub verbose: bool,
}
impl Default for StiffCfg { fn default() -> Self { Self { h: 30.0, h_min: 1.0, h_max: 200.0, h_inc: 1.5, h_dec: 0.5, damp: 0.9, dmax: 0.3, n_inner: 1, tol_inner: 0.1, tol_cg: 0.05, max_cg: 50, lin: (Pre::Factor, Iter::Cg), verbose: false } } }

/// Work done so far: outer steps (= evaluations of soft forces), factorizations, evaluations of stiff forces, solutions with the factor.
#[derive(Copy, Clone, Debug, Default)] pub struct Counts { pub outer: usize, pub factor: usize, pub stiff: usize, pub solve: usize, pub resets: usize, pub clipped: usize }
#[derive(Copy, Clone, Debug)] pub struct Status { pub e: f64, pub fmax: f64, pub converged: bool }

/// Result of one of many replicas. `n_gn`: Gauss-Newton steps; `n_core`: pairs with r < 0.6 R0, there the potential is not Lennard-Jones, so such a result is not `converged`.
#[derive(Copy, Clone, Debug, Default, PartialEq)] pub struct RelaxOut { pub e: f64, pub fmax: f64, pub steps: usize, pub n_gn: usize, pub converged: bool, pub n_core: usize, pub error: Option<&'static str> }

#[derive(Clone)]
pub struct StiffRelax<B: StiffFF> {
    pub ff: B, pub nb: Option<PairFF>, pub site: Option<Box<dyn SiteFF>>, pub cfg: StiffCfg, pub chol: BlockChol, pub mass: Vec<f64>, pub count: Counts,
    fixed: Vec<bool>, mass0: Vec<f64>, kz: Vec<f64>, // atoms that must not move; masses without them; d²E/dz² of `site` at the last evaluation
    pub x: Vec<Vec3d>, pub v: Vec<Vec3d>, // all nodes; unit vectors have no velocity
    pub fs: Vec<Vec3d>, pub fh: Vec<Vec3d>, // soft and stiff forces at x
    pub e_soft: f64, pub e_stiff: f64, h: f64, ready: bool,
    x0: Vec<Vec3d>, y: Vec<Vec3d>, xt: Vec<Vec3d>, ft: Vec<Vec3d>, dx: Vec<Vec3d>, r: Vec<Vec3d>, z: Vec<Vec3d>, p: Vec<Vec3d>, pp: Vec<Vec3d>, ap: Vec<Vec3d>, g: Vec<Vec3d>, dinv: Vec<Mat3d>,
}
#[inline(always)] fn dot(a: &[Vec3d], b: &[Vec3d]) -> f64 { a.iter().zip(b).map(|(a, b)| a.dot(*b)).sum() }

impl<B: StiffFF> StiffRelax<B> {
    /// `x`: atoms, sites, unit vectors. `mass` [amu] of atoms and sites; equal masses are best for relaxation.
    pub fn new(mut ff: B, nb: Option<PairFF>, x: &[Vec3d], mass: &[f64], cfg: StiffCfg) -> Self {
        let (n, na) = (ff.nnodes(), ff.natoms()); let m = na + ff.nsites(); assert!(x.len() == n && mass.len() == m, "StiffRelax::new: {} positions for {n} nodes, {} masses for {m} atoms", x.len(), mass.len()); assert!(mass.iter().all(|&m| m > 0.0), "StiffRelax::new: masses must be positive");
        if let Some(p) = &nb { assert_eq!(p.n, m, "StiffRelax::new: pair forcefield has {} atoms, bonded {m}", p.n); }
        let chol = BlockChol::new(n, &ff.pairs()); ff.bind(&chol); let z = || vec![VEC3D_ZERO; n];
        Self { h: cfg.h, ff, nb, site: None, fixed: vec![false; m], mass0: mass.to_vec(), kz: vec![0.0; na], cfg, chol, mass: mass.to_vec(), count: Counts::default(), x: x.to_vec(), v: z(), fs: z(), fh: z(), e_soft: 0.0, e_stiff: 0.0, ready: false, x0: z(), y: z(), xt: z(), ft: z(), dx: z(), r: z(), z: z(), p: z(), pp: z(), ap: z(), g: z(), dinv: vec![Mat3d::default(); n] }
    }
    /// New geometry; keeps all memory.
    pub fn set_positions(&mut self, x: &[Vec3d]) { self.x.copy_from_slice(x); self.v.fill(VEC3D_ZERO); self.ready = false; self.h = self.cfg.h; }
    /// New positions of atoms, also of a rotated molecule; unit vectors start from them again.
    pub fn set_atoms(&mut self, x: &[Vec3d]) { let m = self.ff.natoms(); self.x[..m].copy_from_slice(x); self.ff.init_units(x, &mut self.x[m..]);self.v.fill(VEC3D_ZERO); self.ready = false; self.h = self.cfg.h; }
    /// Bonded energy at `x` with the current unit vectors; adds forces on atoms. The next step starts with a new evaluation.
    pub fn eval_bonded(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 {
        let m = self.ff.natoms(); self.xt.copy_from_slice(&self.x); self.xt[..m].copy_from_slice(x); self.ft.fill(VEC3D_ZERO); let mut e = self.ff.eval_stiff(&self.xt, &mut self.ft); e += self.ff.eval_soft(&self.xt, &mut self.ft); for i in 0..m { f[i].add(self.ft[i]); } self.ready = false; e
    }
    /// Atoms that keep their positions: they get a huge mass, so bonds to them still act exactly. Their forces do not count for convergence. Sites always move.
    pub fn set_fixed(&mut self, fixed: &[bool]) { let na = self.ff.natoms(); assert_eq!(fixed.len(), na, "StiffRelax::set_fixed"); if &self.fixed[..na] == fixed { return; } self.fixed[..na].copy_from_slice(fixed); for i in 0..fixed.len() { self.mass[i] = if fixed[i] { 1e12 } else { self.mass0[i] }; } self.v.fill(VEC3D_ZERO); }
    pub fn energy(&self) -> f64 { self.e_soft + self.e_stiff }
    pub fn dt(&self) -> f64 { self.h }
    fn eval_site(site: &mut Option<Box<dyn SiteFF>>, kz: &mut [f64], x: &[Vec3d], f: &mut [Vec3d]) -> f64 { let mut e = 0.0; if let Some(s) = site { for i in 0..kz.len() { let (ei, fi, k) = s.eval(i, x[i]); e += ei; f[i].add(fi); kz[i] = k.max(0.0); } } e }
    /// Stiff energy and forces at xt.
    fn stiff(&mut self) -> f64 { let Self { ff, nb, site, kz, xt, ft, .. } = self; ft.fill(VEC3D_ZERO); let mut e = ff.eval_stiff(xt, ft); if let Some(p) = nb { e += p.eval_rep(xt, ft); } e + Self::eval_site(site, kz, xt, ft) }
    fn eval_soft(&mut self, ext: &mut impl FnMut(&[Vec3d], &mut [Vec3d]) -> f64) {
        self.fs.fill(VEC3D_ZERO); let m = self.ff.natoms(); self.e_soft = self.ff.eval_soft(&self.x, &mut self.fs) + ext(&self.x[..m], &mut self.fs[..m]);
        if let Some(p) = &mut self.nb { // new list of contacts, their directions and stiffness are needed at x; energy and forces only at the start, later the old list already contained every pair with r < R0
            self.e_soft += p.eval_soft(&self.x, &mut self.fs, self.cfg.dmax); let e = p.eval_rep(&self.x, if self.ready { &mut self.ft } else { &mut self.fh }); if !self.ready { self.e_stiff += e; } }
        assert!(self.energy().is_finite(), "StiffRelax: energy not finite at outer step {}: soft {} stiff {} h={}", self.count.outer, self.e_soft, self.e_stiff, self.h);
    }
    /// `solve` with any combination of `cfg.lin`. A sweep = one product with the matrix and one with P⁻¹, counted in `count.solve`.
    fn solve_other(&mut self) {
        let Self { chol, nb, r, z, p, pp, ap, dx, dinv, count, cfg, .. } = self; let (pre, it) = cfg.lin; let nb = nb.as_ref().filter(|n| n.n_active() > 0); if nb.is_none() && pre != Pre::Jacobi { chol.solve(r, dx); count.solve += 1; return; }
        let mut prec = |chol: &mut BlockChol, r: &[Vec3d], z: &mut [Vec3d]| { count.solve += 1; if pre == Pre::Jacobi { for i in 0..r.len() { z[i] = dinv[i].dot(r[i]); } } else { chol.solve(r, z); } };
        let mul = |chol: &BlockChol, p: &[Vec3d], pp: &[Vec3d], ap: &mut [Vec3d]| { if pre == Pre::Jacobi { chol.mul(p, ap); } else { ap.copy_from_slice(pp); } if let Some(n) = nb { if pre == Pre::Factor { n.mul_stiffness(p, ap); } else { n.mul_offdiag(p, ap); } } }; // pp = P p
        dx.fill(VEC3D_ZERO); prec(chol, r, z);
        if it == Iter::Cg {
            p.copy_from_slice(z); pp.copy_from_slice(r); let mut rz = dot(r, z); let rz0 = rz; if rz == 0.0 { return; }
            for _ in 0..cfg.max_cg { mul(chol, p, pp, ap); let a = rz / dot(p, ap); for i in 0..dx.len() { dx[i].add_mul(p[i], a); r[i].add_mul(ap[i], -a); }
                prec(chol, r, z); let rn = dot(r, z); if rn < cfg.tol_cg * cfg.tol_cg * rz0 { break; } let b = rn / rz; rz = rn; for i in 0..p.len() { p[i] = z[i] + p[i] * b; pp[i] = r[i] + pp[i] * b; } }
            return;
        }
        let (n, mut rho) = match it { Iter::Momentum { n, .. } => (n, 0.0), Iter::Cheb { n, lo, hi } => (n, (hi - lo) / (hi + lo)), Iter::Cg => unreachable!() }; p.fill(VEC3D_ZERO); pp.fill(VEC3D_ZERO);
        for k in 0..n {
            let (w, b) = match it { Iter::Momentum { w, b, .. } => (w, if k == 0 || k + 1 == n { 0.0 } else { b }), Iter::Cheb { lo, hi, .. } => if k == 0 { (2.0 / (hi + lo), 0.0) } else { let (s, r0) = ((hi + lo) / (hi - lo), rho); rho = 1.0 / (2.0 * s - r0); (4.0 * rho / (hi - lo), rho * r0) }, Iter::Cg => unreachable!() };
            for i in 0..p.len() { p[i] = z[i] * w + p[i] * b; pp[i] = r[i] * w + pp[i] * b; dx[i].add(p[i]); } if k + 1 == n { break; }
            mul(chol, p, pp, ap); for i in 0..r.len() { r[i].sub(ap[i]); } prec(chol, r, z);
        }
    }
    /// dx = (m/h² + K)⁻¹ r. `self.r` holds the right side and is destroyed.
    fn solve(&mut self) {
        if self.cfg.lin != (Pre::Factor, Iter::Cg) { return self.solve_other(); }
        let Self { chol, nb, r, z, p, pp, ap, dx, count, cfg, .. } = self; chol.solve(r, z); count.solve += 1;
        let nb = match nb { Some(n) if n.n_active() > 0 => n, _ => { dx.copy_from_slice(z); return; } };
        dx.fill(VEC3D_ZERO); p.copy_from_slice(z); pp.copy_from_slice(r); let mut rz = dot(r, z); let rz0 = rz; if rz == 0.0 { return; }
        for _ in 0..cfg.max_cg { // stopped CG still gives a direction of descent, so the limit is safe
            ap.copy_from_slice(pp); nb.mul_stiffness(p, ap); let a = rz / dot(p, ap); for i in 0..dx.len() { dx[i].add_mul(p[i], a); r[i].add_mul(ap[i], -a); }
            chol.solve(r, z); count.solve += 1; let rn = dot(r, z); if rn < cfg.tol_cg * cfg.tol_cg * rz0 { break; }
            let b = rn / rz; rz = rn; for i in 0..p.len() { p[i] = z[i] + p[i] * b; pp[i] = r[i] + pp[i] * b; } // P p follows by recurrence, the bonded matrix itself is not needed
        }
    }
    /// Energy and forces `fs`, `fh` at `x`, if not known yet.
    pub fn evaluate(&mut self, ext: &mut impl FnMut(&[Vec3d], &mut [Vec3d]) -> f64) { if self.ready { return; } self.fh.fill(VEC3D_ZERO); self.e_stiff = self.ff.eval_stiff(&self.x, &mut self.fh); self.e_stiff += Self::eval_site(&mut self.site, &mut self.kz, &self.x, &mut self.fh); self.eval_soft(ext); self.ready = true; }
    /// One outer step. `ext`: additional soft forces on atoms (surface, tip): adds forces, returns energy.
    pub fn step(&mut self, ext: &mut impl FnMut(&[Vec3d], &mut [Vec3d]) -> f64) -> Status {
        let (n, m, na) = (self.x.len(), self.ff.natoms() + self.ff.nsites(), self.ff.natoms()); // m: nodes with mass
        self.evaluate(ext);
        let h = self.h; self.x0.copy_from_slice(&self.x); for i in 0..m { self.y[i] = self.x[i] + self.v[i] * h + self.fs[i] * (h * h * ACC / self.mass[i]); }
        let c = |m: f64| m / (ACC * h * h); let inert = |x: &[Vec3d], y: &[Vec3d], fs: &[Vec3d], ms: &[f64]| -> f64 { let mut e = 0.0; for i in 0..m { e += 0.5 * c(ms[i]) * (x[i] - y[i]).norm2(); } for i in m..n { e -= fs[i].dot(x[i]); } e };
        // translation of the whole system costs no stiff energy: done exactly here, so neither unfinished CG, line search nor dmax can change P. Not on a surface: there it does cost energy and P is not conserved
        let (mut tr, mut ct) = (VEC3D_ZERO, 0.0); if self.site.is_none() { for i in 0..m { let c = c(self.mass[i]); tr.add_mul(self.y[i] - self.x[i], c); ct += c; } tr.mul(1.0 / ct); } for i in 0..m { self.x[i].add(tr); self.x0[i].add(tr); }
        let mut phi = self.e_stiff + inert(&self.x, &self.y, &self.fs, &self.mass);
        for it in 0..self.cfg.n_inner {
            self.chol.clear(); self.ff.add_stiffness(&mut self.chol); for i in 0..m { self.chol.add_diag(i, c(self.mass[i])); } if self.site.is_some() { for i in 0..na { self.chol.add_diag_block(i, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self.kz[i]]); } } for i in m..n { self.chol.add_diag(i, 1e-3); }
            let pre = self.cfg.lin.0; if pre != Pre::Factor { if let Some(p) = &self.nb { p.add_diag(&mut self.chol); } } if pre == Pre::Jacobi { self.chol.diag_inv(&mut self.dinv); } else { self.chol.factor(); } self.count.factor += 1;
            for i in 0..m { self.r[i] = self.fh[i] - (self.x[i] - self.y[i]) * c(self.mass[i]); } for i in m..n { self.r[i] = self.fh[i] + self.fs[i]; }
            self.g.copy_from_slice(&self.r); self.solve(); let slope = dot(&self.g, &self.dx); if slope <= 0.0 { break; } // zero only at the exact minimum: the matrix is positive
            // longest step along dx that keeps every atom within dmax of x0
            let mut s = 1.0f64; let d2 = self.cfg.dmax * self.cfg.dmax; let mut clip = false;
            for i in 0..m { let (a, b) = (self.x[i] - self.x0[i], self.dx[i]); let bb = b.norm2(); if (a + b * s).norm2() > d2 { let ab = a.dot(b); s = ((-ab + (ab * ab + bb * (d2 - a.norm2()).max(0.0)).sqrt()) / bb).max(0.0); clip = true; } }
            if clip { self.count.clipped += 1; } if s < 1e-3 { break; }
            let mut ok = false;
            for _ in 0..12 {
                for i in 0..m { self.xt[i] = self.x[i] + self.dx[i] * s; } for i in m..n { let u = self.x[i] + self.dx[i] * s; self.xt[i] = u * (1.0 / u.norm()); }
                let e = self.stiff(); self.count.stiff += 1; let pt = e + inert(&self.xt, &self.y, &self.fs, &self.mass);
                assert!(pt.is_finite(), "StiffRelax::step: Φ not finite at outer {} inner {it} s={s} h={h}", self.count.outer);
                if pt <= phi - 1e-4 * s * slope + 1e-12 * phi.abs() { phi = pt; self.e_stiff = e; std::mem::swap(&mut self.x, &mut self.xt); std::mem::swap(&mut self.fh, &mut self.ft); ok = true; break; } s *= 0.5;
            }
            if !ok { self.xt.copy_from_slice(&self.x); let e = self.stiff(); self.e_stiff = e; self.fh.copy_from_slice(&self.ft); break; } // no decrease along a direction of descent: rounding level
            let (mut a, mut b) = (0.0f64, 0.0f64); for i in 0..m { a = a.max(self.dx[i].norm2()); b = b.max((self.x[i] - self.x0[i]).norm2()); } if clip || a * s * s < self.cfg.tol_inner.powi(2) * b { break; }
        }
        for i in 0..m { self.v[i] = (self.x[i] - self.x0[i] + tr) * (1.0 / h); }
        self.eval_soft(ext); self.count.outer += 1;
        let (mut pw, mut f2) = (0.0, 0.0f64); for i in 0..n { if i < m && self.fixed[i] { continue; } let f = self.fs[i] + self.fh[i]; f2 = f2.max(f.norm2()); if i < m { pw += f.dot(self.v[i]); } }
        // power is exactly zero if the step was refused and nothing moved: with the same or larger h it would be refused forever
        if pw <= 0.0 { self.v.fill(VEC3D_ZERO); self.h = (h * self.cfg.h_dec).max(self.cfg.h_min); self.count.resets += 1; } else { let d = self.cfg.damp; for v in self.v.iter_mut() { v.mul(d); } self.h = (h * self.cfg.h_inc).min(self.cfg.h_max); }
        if self.cfg.verbose { eprintln!("stiff_relax {:4}: E {:.6} fmax {:.2e} h {h:.1} power {pw:.1e} contacts {} {:?}", self.count.outer, self.energy(), f2.sqrt(), self.nb.as_ref().map_or(0, |p| p.n_active()), self.count); }
        Status { e: self.energy(), fmax: f2.sqrt(), converged: false }
    }
    /// Steps until the largest total force is below `fconv` [eV/Å]. The caller must check `converged`.
    pub fn relax(&mut self, fconv: f64, nmax: usize, ext: &mut impl FnMut(&[Vec3d], &mut [Vec3d]) -> f64) -> Status { let mut s = Status { e: f64::NAN, fmax: f64::INFINITY, converged: false }; for _ in 0..nmax { s = self.step(ext); if s.fmax < fconv { s.converged = true; break; } } s }
}
