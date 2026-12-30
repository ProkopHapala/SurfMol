//! MMFFsp3 bonded forcefield: bonds, angles, pi-sigma and pi-pi terms with explicit unit pi vectors; no torsions. CPU, f64.
//! Ported from scripts/bench_replica_md.py: ref_mmff (energies, itself checked against FireCore cpp/common/molecular/MMFFsp3_loc.h) and System.types, System.mmff (parameters; FireCore MMFFBuilder.h:toMMFFsp3_loc, assignBondParams).
//! Difference from FireCore: pi-pi only on conjugated bonds, none in alkanes.
//! Nodes are atoms with more than one neighbor; unknowns are positions of all atoms, then pi vectors of the nodes that have a pi-sigma or pi-pi term.
use crate::stiff_relax::{add_gn, bind_term, code, StiffFF, Tables};
use crate::stiff_terms::add_angle;
use crate::pn::{springs::K_SITE, PnSystem};
use moltopo::params::Params;
use numcore::math::block_chol::{BlockChol, Slot};
use numtypes::{Quat4i, Vec3d, VEC3D_ZERO};

pub const KSP_SCALE: f64 = 3.0; // FireCore MMFFBuilder.h: Ksp_Scale, applied to both Ksp and Kpp

#[derive(Copy, Clone, Debug, Default)] struct Node { i: u32, m: u32, mp: u32, pi: i32, nb: [u32; 4], c0: f64, s0: f64, k: f64, w: f64, ksp: f64 } // pi: index of the unknown, -1 none; m: neighbors, the first mp of them have the pi-sigma term
#[derive(Copy, Clone, Debug, Default)] pub struct PiPi { a: u32, b: u32, k: f64 }
#[derive(Clone)]
pub struct MmffSp3 {
    pub natoms: usize, pn: Option<PnSystem>, npi: usize, nodes: Vec<Node>, bonds: Vec<([u32; 2], f64, f64)>, pub pipi: Vec<PiPi>, pub types: Vec<String>,
    cv: Vec<f64>, hb: Vec<Vec3d>, h: Vec<Vec3d>, il: Vec<f64>, n: Vec<Vec3d>, // directions of bonds; unit bond vectors, inverse lengths per node slot, pi vectors at the last evaluation
    sb: Vec<[Slot; 3]>, sa: Vec<[Slot; 6]>, ss: Vec<[Slot; 6]>, sp: Vec<[Slot; 3]>,
    frames: Vec<([usize; 4], Vec3d)>, // starting pi vectors in frames of atoms, see `frame`
    pub terms: [f64; 4], // bond, angle, pi-sigma, pi-pi
}
/// Atom types from element, number of neighbors and sp2 neighbors.
pub fn mmff_types(el: &[String], ng: &[Quat4i]) -> Vec<String> {
    let nb = |i: usize| ng[i].as_array().into_iter().filter(|&j| j >= 0).map(|j| j as usize); let sp2 = |i: usize| el[i] == "C" && nb(i).count() == 3;
    (0..el.len()).map(|i| match (el[i].as_str(), nb(i).count()) { ("H", 1) => "H_", ("C", 4) => "C_3", ("C", 3) => "C_R", ("C", 2) => "C_1", ("O", 2) => "O_3", ("O", 1) => "O_2", ("N", 1) => "N_1", ("N", 2) => "N_2", ("N", 3) => if nb(i).any(sp2) { "N_R" } else { "N_3" }, (e, n) => panic!("mmff_types: no MMFFsp3 type for atom {i}, element {e} with {n} neighbors") }.to_string()).collect()
}
impl MmffSp3 {
    /// Atoms and sites: the unit vectors start behind them.
    #[inline] fn np(&self) -> usize { self.natoms + self.pn.as_ref().map_or(0, |p| p.nsites()) }
    /// Atom of each pi vector, in the order of the unknowns.
    pub fn pi_atoms(&self) -> Vec<usize> { self.nodes.iter().filter(|n| n.pi >= 0).map(|n| n.i as usize).collect() }
    /// `par`: tables with MMFFsp3 columns, data/AtomTypes_MMFFsp3.dat. Returns the forcefield and starting pi vectors (minimum of pi-sigma at geometry `x`).
    pub fn new(el: &[String], x: &[Vec3d], ng: &[Quat4i], par: &Params) -> (Self, Vec<Vec3d>) {
        Self::make(el, mmff_types(el, ng), x, ng, par, None)
    }
    /// The same with given types `ty` of atoms and the sites of the hydrogen-bond model `pn` as particles on springs: a site is one more neighbor of its host, which so becomes a node (also donor H and carbonyl O), with a bond K/2 (l - l_epair)², K = 10 eV/Å²,
    /// the angular term of the type of the host to all other neighbors, and the pi-sigma term if the type of the host has a pi orbital (lone pairs of carbonyl O, pyridine N; not those of water, hydroxyl, amine).
    /// Ported from FireCore pyBall/OCL/MMFF.py:toMMFFsp3_loc_PN. Unknowns: atoms, sites, pi vectors. Returns also starting values of the sites and pi vectors.
    pub fn new_pn(el: &[String], ty: &[String], x: &[Vec3d], ng: &[Quat4i], par: &Params, pn: &PnSystem) -> (Self, Vec<Vec3d>) {
        let na = pn.nreal; assert!(el.len() == na && ty.len() == na && x.len() == na && ng.len() == na, "MmffSp3::new_pn: {na} atoms, {} elements, {} types, {} positions, {} neighbor lists", el.len(), ty.len(), x.len(), ng.len());
        let (g, _) = pn.neighs_with_sites(ng, ng, 0); let mut xs = vec![VEC3D_ZERO; pn.nsites()]; pn.place_sites(x, &mut xs); let mut y = x.to_vec(); y.extend(&xs); let (m, p0) = Self::make(el, ty.to_vec(), &y, &g, par, Some(pn)); xs.extend(p0); (m, xs)
    }
    fn make(el: &[String], ty: Vec<String>, x: &[Vec3d], ng: &[Quat4i], par: &Params, pn: Option<&PnSystem>) -> (Self, Vec<Vec3d>) {
        let nr = el.len(); let na = nr + pn.map_or(0, |p| p.nsites()); assert!(ty.len() == nr && x.len() == na && ng.len() == na, "MmffSp3::make: {nr} elements, {na} particles, {} positions, {} neighbor lists", x.len(), ng.len()); // na: atoms and sites
        #[derive(Copy, Clone, Default)] struct P { ass: f64, asp: f64, kss: f64, ksp: f64, kpp: f64, ne: i8, npi: i8 }
        let mut p: Vec<P> = ty.iter().map(|t| if t == "H_" { P::default() } else { let a = par.get_atom_type(t).unwrap_or_else(|| panic!("MmffSp3::new: type {t} not in table")); assert!(a.b_mmff, "MmffSp3::new: type {t} has no MMFFsp3 columns"); P { ass: a.a_ss, asp: a.a_sp, kss: a.k_ss, ksp: a.k_sp, kpp: a.k_pp, ne: a.ne, npi: a.n_pi } }).collect(); p.resize(na, P::default());
        let nb = |i: usize| ng[i].as_array().into_iter().filter(|&j| j >= 0).map(|j| j as usize); let pi = |i: usize| p[i].npi > 0; let ok = |i: usize| pi(i) || (p[i].ne > 0 && nb(i).any(pi)); // own pi electrons, or a lone pair next to a pi atom
        let isn = |i: usize| nb(i).count() > 1; let bond = |i: usize, j: usize| { let o = 1 + p[i].npi.min(p[j].npi) as u8; par.get_bond_param(&el[i], &el[j], o).unwrap_or_else(|| panic!("MmffSp3::new: no bond type {}-{} order {o} for atoms {i} {} - {j} {}", el[i], el[j], ty[i], ty[j])) };
        // bond of a site: E = K_SITE/2 dl², curvature 10 eV/Å² (UFF, pn/springs.rs: K_SITE dl², 20 eV/Å²; the factor 2 is in FireCore too, kept on purpose)
        let (mut bonds, mut pp) = (Vec::new(), Vec::new()); for i in 0..na { for j in nb(i) { if j > i { if j >= nr { bonds.push(([i as u32, j as u32], K_SITE, pn.unwrap().cfg.l_epair)); continue; } let b = bond(i, j); bonds.push(([i as u32, j as u32], b.k, b.l0)); let k = (p[i].kpp * p[j].kpp).sqrt() * KSP_SCALE; if isn(i) && isn(j) && ok(i) && ok(j) && (pi(i) || pi(j)) && k > 0.0 { pp.push((i, j, k)); } } } }
        let (mut nodes, mut p0) = (Vec::new(), Vec::new()); let mut ip = vec![-1i32; na]; let mut frames = Vec::new();
        for i in (0..na).filter(|&i| isn(i)) {
            let mut a = [u32::MAX; 4]; let mut js: Vec<usize> = nb(i).collect(); for (k, &j) in js.iter().enumerate() { a[k] = j as u32; } let mt = js.len(); let mr = js.iter().filter(|&&j| j < nr).count(); if p[i].npi == 0 { js.truncate(mr); } let m = js.len(); // mt: all neighbors, mr: atoms, m: those seen by the pi vector; sites are last
            let th = (p[i].ass * 0.5).to_radians(); let conj = p[i].npi == 0 && js.iter().any(|&j| pi(j)); // sp3 atom next to a pi atom: pi vector perpendicular to its bonds
            let w = if conj { 0.0 } else { p[i].asp.to_radians().sin() }; let ksp = if mr < 4 && (p[i].npi > 0 || p[i].ne > 0) { p[i].ksp * KSP_SCALE } else { 0.0 };
            if ksp > 0.0 || pp.iter().any(|&(a, b, _)| a == i || b == i) {
                let h: Vec<Vec3d> = js.iter().map(|&j| { let mut d = x[j] - x[i]; d.normalize(); d }).collect();
                let mut u = if m == 2 && w == 0.0 { h[0].cross(h[1]) } else if m == 2 { (h[0] + h[1]) * -1.0 } else { (h[1] - h[0]).cross(h[2] - h[0]) };
                if u.norm() < 1e-3 { let c = js.iter().flat_map(|&j| nb(j).map(move |k| (j, k))).find_map(|(j, k)| { let v = h[0].cross(x[k] - x[j]); if v.norm() > 0.1 { Some(v) } else { None } }); u = c.unwrap_or_else(|| { let t = if h[0].x.abs() < 0.6 { Vec3d::new(1.0, 0.0, 0.0) } else { Vec3d::new(0.0, 1.0, 0.0) }; h[0].cross(t) }); } // straight atom: any perpendicular direction, preferably normal to the plane of its surroundings
                u.normalize(); if m == 3 && w != 0.0 && h.iter().map(|h| h.dot(u)).sum::<f64>() * w < 0.0 { u = u * -1.0; }
                js.truncate(mr); let nb = |i: usize| nb(i).filter(|&j| j < nr); // frames only from atoms: they are known when the unit vectors are made
                let q = js.get(1).map(|&j| (i, j)).into_iter().chain(js.iter().flat_map(|&j| nb(j).map(move |k| (j, k)))).find(|&(r, k)| h[0].cross(x[k] - x[r]).norm() > 0.1).map_or([js[0], i, i, usize::MAX], |(r, k)| [js[0], i, r, k]); let e = frame(&q, x); frames.push((q, Vec3d::new(e[0].dot(u), e[1].dot(u), e[2].dot(u))));
                ip[i] = p0.len() as i32; p0.push(u);
            }
            let c0 = if p[i].ass > 179.99 { 0.0 } else { th.cos() }; nodes.push(Node { i: i as u32, m: mt as u32, mp: m as u32, pi: ip[i], nb: a, c0, s0: th.sin(), k: 4.0 * p[i].kss, w, ksp });
        }
        let pipi: Vec<PiPi> = pp.iter().map(|&(i, j, k)| PiPi { a: ip[i] as u32, b: ip[j] as u32, k }).collect(); let nn = nodes.len();
        (Self { natoms: nr, pn: pn.cloned(), npi: p0.len(), cv: vec![0.0; p0.len()], hb: vec![VEC3D_ZERO; bonds.len()], nodes, bonds, pipi, types: ty, h: vec![VEC3D_ZERO; 4 * nn], il: vec![0.0; 4 * nn], n: p0.clone(), sb: Vec::new(), sa: Vec::new(), ss: Vec::new(), sp: Vec::new(), frames, terms: [0.0; 4] }, p0)
    }
}
#[inline(always)] fn perp(n: Vec3d) -> [Vec3d; 2] { let t = if n.x.abs() < 0.6 { Vec3d::new(1.0, 0.0, 0.0) } else { Vec3d::new(0.0, 1.0, 0.0) }; let mut a = n.cross(t); a.normalize(); [a, n.cross(a)] }
/// Orthonormal frame from bond q1->q0 and vector q2->q3; without q3 (straight molecule) the angle around the bond is arbitrary.
fn frame(q: &[usize; 4], x: &[Vec3d]) -> [Vec3d; 3] { let mut a = x[q[0]] - x[q[1]]; a.normalize(); let mut c = if q[3] == usize::MAX { perp(a)[0] } else { a.cross(x[q[3]] - x[q[2]]) }; c.normalize(); [a, c.cross(a), c] }
impl StiffFF for MmffSp3 {
    fn boxed_clone(&self) -> Box<dyn StiffFF> { Box::new(self.clone()) }
    fn init_units(&self, x: &[Vec3d], u: &mut [Vec3d]) { let (s, u) = u.split_at_mut(self.nsites()); if let Some(p) = &self.pn { p.place_sites(x, s); } for ((q, c), u) in self.frames.iter().zip(u) { let e = frame(q, x); *u = e[0] * c.x + e[1] * c.y + e[2] * c.z; u.normalize(); } }
    fn natoms(&self) -> usize { self.natoms }
    fn nsites(&self) -> usize { self.pn.as_ref().map_or(0, |p| p.nsites()) }
    fn nnodes(&self) -> usize { self.np() + self.npi }
    fn pairs(&self) -> Vec<(u32, u32)> {
        let na = self.np() as u32; let mut p: Vec<(u32, u32)> = self.bonds.iter().map(|b| (b.0[0], b.0[1])).collect();
        for n in &self.nodes { for a in 0..n.m as usize { p.push((n.i, n.nb[a])); for b in 0..a { p.push((n.nb[a], n.nb[b])); } if n.pi >= 0 && a < n.mp as usize { p.push((na + n.pi as u32, n.nb[a])); } } if n.pi >= 0 { p.push((na + n.pi as u32, n.i)); } }
        for q in &self.pipi { p.push((na + q.a, na + q.b)); } p
    }
    fn bind(&mut self, c: &BlockChol) {
        let na = self.np(); self.sb = self.bonds.iter().map(|b| bind_term(c, &[b.0[0] as usize, b.0[1] as usize])).collect(); self.sp = self.pipi.iter().map(|q| bind_term(c, &[na + q.a as usize, na + q.b as usize])).collect(); self.sa.clear(); self.ss.clear();
        for n in &self.nodes { for a in 0..n.m as usize { for b in 0..a { self.sa.push(bind_term(c, &[n.nb[a] as usize, n.i as usize, n.nb[b] as usize])); } if n.ksp > 0.0 && a < n.mp as usize { self.ss.push(bind_term(c, &[n.nb[a] as usize, n.i as usize, na + n.pi as usize])); } } }
    }
    fn tables(&self) -> Tables {
        let mut t = Tables::default(); t.def("MODEL", 1); let na = self.np() as i32; t.def("N_BON", self.bonds.len()); t.def("N_NOD", self.nodes.len()); t.def("N_PP", self.pipi.len());
        t.ints("BON", self.bonds.iter().zip(&self.sb).flat_map(|(b, s)| { let mut v = vec![b.0[0] as i32, b.0[1] as i32]; v.extend(s.iter().map(code)); v })); t.floats("BON", self.bonds.iter().flat_map(|b| [b.1, b.2]));
        let (mut ia, mut is) = (0i32, 0i32); let mut v = Vec::new(); for n in &self.nodes { v.extend([n.i as i32, (n.m | n.mp << 8) as i32, if n.pi >= 0 { na + n.pi } else { -1 }, ia, is]); v.extend(n.nb.map(|j| j as i32)); ia += (n.m * (n.m - 1) / 2) as i32; if n.ksp > 0.0 { is += n.mp as i32; } }
        t.ints("NOD", v); t.floats("NOD", self.nodes.iter().flat_map(|n| [n.c0, n.s0, n.k, n.w, n.ksp])); t.ints("SA", self.sa.iter().flatten().map(code)); t.ints("SS", self.ss.iter().flatten().map(code));
        t.ints("PP", self.pipi.iter().zip(&self.sp).flat_map(|(q, s)| { let mut v = vec![na + q.a as i32, na + q.b as i32]; v.extend(s.iter().map(code)); v })); t.floats("PP", self.pipi.iter().map(|q| q.k)); t
    }
    fn eval_stiff(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 {
        let na = self.np(); let mut e = [0.0; 4]; self.n.copy_from_slice(&x[na..]);
        for (&([i, j], k, l0), hb) in self.bonds.iter().zip(self.hb.iter_mut()) { let d = x[j as usize] - x[i as usize]; let l = d.norm(); let dl = l - l0; e[0] += 0.5 * k * dl * dl; *hb = d * (1.0 / l); let g = *hb * (k * dl); f[i as usize].add(g); f[j as usize].sub(g); }
        for (inn, n) in self.nodes.iter().enumerate() {
            let m = n.m as usize; let xi = x[n.i as usize]; let h = &mut self.h[4 * inn..4 * inn + 4]; let il = &mut self.il[4 * inn..4 * inn + 4]; let mut g = [VEC3D_ZERO; 4]; // dE/dh
            for a in 0..m { let d = x[n.nb[a] as usize] - xi; let r = 1.0 / d.norm(); h[a] = d * r; il[a] = r; }
            for a in 0..m { for b in 0..a { let u = h[a].dot(h[b]).clamp(-1.0, 1.0); let c = ((1.0 + u) * 0.5).sqrt(); let t = ((1.0 - u) * 0.5).sqrt(); e[1] += n.k * (1.0 - c * n.c0 - t * n.s0); // K(1-cos((θ-θ0)/2))
                assert!(t > 1e-6, "MmffSp3: neighbors {} and {} of atom {} in the same direction", n.nb[a], n.nb[b], n.i); let q = -0.25 * n.k * (if n.c0 == 0.0 { 0.0 } else { n.c0 / c.max(1e-6) } - n.s0 / t); g[a].add_mul(h[b], q); g[b].add_mul(h[a], q); } }
            if n.ksp > 0.0 { let p = self.n[n.pi as usize]; let mut gp = VEC3D_ZERO; for a in 0..n.mp as usize { let d = h[a].dot(p) - n.w; e[2] += n.ksp * d * d; let q = 2.0 * n.ksp * d; g[a].add_mul(p, q); gp.add_mul(h[a], q); } self.cv[n.pi as usize] = (-gp.dot(p)).max(0.0); f[na + n.pi as usize].sub(gp - p * gp.dot(p)); }
            for a in 0..m { let t = (g[a] - h[a] * g[a].dot(h[a])) * il[a]; f[n.nb[a] as usize].sub(t); f[n.i as usize].add(t); }
        }
        for q in &self.pipi { let (a, b) = (self.n[q.a as usize], self.n[q.b as usize]); let c = a.dot(b); e[3] += q.k * (1.0 - c.abs()); let s = q.k * c.signum(); f[na + q.a as usize].add((b - a * c) * s); f[na + q.b as usize].add((a - b * c) * s); }
        self.terms = e; e.iter().sum()
    }
    fn add_stiffness(&mut self, c: &mut BlockChol) {
        for ((b, s), &d) in self.bonds.iter().zip(&self.sb).zip(&self.hb) { add_gn(c, s, b.1, &[d * -1.0, d]); }
        let (mut ia, mut is) = (0, 0); let na = self.np();
        for (inn, n) in self.nodes.iter().enumerate() { let m = n.m as usize; let (h, il) = (&self.h[4 * inn..4 * inn + 4], &self.il[4 * inn..4 * inn + 4]);
            for a in 0..m { for b in 0..a { add_angle(c, &self.sa[ia], 0.25 * n.k, h[a], il[a], h[b], il[b]); ia += 1; }
                if n.ksp > 0.0 && a < n.mp as usize { let p = self.n[n.pi as usize]; let hp = h[a].dot(p); let ga = (p - h[a] * hp) * il[a]; add_gn(c, &self.ss[is], 2.0 * n.ksp, &[ga, ga * -1.0, h[a] - p * hp]); is += 1; } }
            if n.pi >= 0 { let p = self.n[n.pi as usize]; let i = na + n.pi as usize; let cv = self.cv[n.pi as usize]; c.add_diag(i, cv); c.add_diag_block(i, &numcore::math::block_chol::outer(1.0 - cv, p, p)); } } // cv: curvature of the unit sphere −(n·∇E)(I − n nᵀ), positive part; without it a pi vector whose two conditions h·n=w cannot both hold (bent O) has a direction with no stiffness and steps are far too long. // length of the pi vector is fixed; decoupled, as all other terms are perpendicular to it
        for (q, s) in self.pipi.iter().zip(&self.sp) { let (a, b) = (self.n[q.a as usize], self.n[q.b as usize]); let cs = a.dot(b); let sg = if cs < 0.0 { -1.0 } else { 1.0 };
            let ax = if cs.abs() > 0.9999 { perp(a) } else { let mut u = a.cross(b); u.normalize(); [u, u.cross(a)] }; let bx = if cs.abs() > 0.9999 { [ax[0] - b * ax[0].dot(b), ax[1] - b * ax[1].dot(b)] } else { [ax[0], ax[0].cross(b) * sg] }; // relative rotation of a about two axes: in the plane of (a,b) and out of it
            let k = q.k * cs.abs(); add_gn(c, s, k, &[ax[0], bx[0] * -sg]); add_gn(c, s, k, &[ax[1], bx[1] * -sg]); }
    }
}