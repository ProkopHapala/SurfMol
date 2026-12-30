//! Stiff/soft split of UFF and of the port forcefield (RAFF) for `stiff_relax`. Energies and forces are those of uff.rs and raff.rs; new is only the Gauss-Newton stiffness Σ k ∇r ∇rᵀ.
//! MMFFsp3 has its own module, mmffsp3.rs.
use crate::raff::{eval_port_forces, solve_all_rotations, quat_rotate, RaffState, RaffTopology};
use crate::stiff_relax::{add_gn, bind_term, code, StiffFF, Tables};
use crate::uff::Uff;
use crate::pn::PnSystem;
use moltopo::params::Params;
use numcore::math::block_chol::{BlockChol, Slot};
use numtypes::{Mat3d, Quat4i, Vec3d, VEC3D_ZERO};

/// Gradient of the angle a-j-b from unit bond vectors ha, hb (from j) and inverse lengths: k ∇θ ∇θᵀ on nodes (a, j, b).
/// Near 180° the direction of ∇θ is undefined, there both perpendicular directions count, i.e. the residual is the vector ha+hb.
#[inline(always)] pub fn add_angle(c: &mut BlockChol, s: &[Slot; 6], k: f64, ha: Vec3d, ia: f64, hb: Vec3d, ib: f64) {
    let cs = ha.dot(hb); let s2 = 1.0 - cs * cs;
    if s2 > 0.01 { let is = 1.0 / s2.sqrt(); let ga = (ha * cs - hb) * (is * ia); let gb = (hb * cs - ha) * (is * ib); add_gn(c, s, k, &[ga, (ga + gb) * -1.0, gb]); }
    else { let t = if ha.x.abs() < 0.6 { Vec3d::new(1.0, 0.0, 0.0) } else { Vec3d::new(0.0, 1.0, 0.0) }; let mut e = ha.cross(t); e.normalize(); let sg = if cs < 0.0 { 1.0 } else { -1.0 }; for e in [e, ha.cross(e)] { let (ga, gb) = (e * ia, e * (sg * ib)); add_gn(c, s, k, &[ga, (ga + gb) * -1.0, gb]); } }
}

// ======================= UFF

#[derive(Clone)]
pub struct UffStiff {
    pub uff: Uff, pub neighs: Vec<Quat4i>, pub neigh_bs: Vec<Quat4i>,
    ka: Vec<f64>,                   // angle stiffness at its minimum
    pub hard: Vec<u32>, pub soft: Vec<u32>, // torsions
    sb: Vec<[Slot; 3]>, sa: Vec<[Slot; 6]>, sd: Vec<[Slot; 10]>, si: Vec<[Slot; 10]>, hb: Vec<u32>, // slots; index of each bond in hneigh
    pn: Option<PnSystem>, // its sites are the last atoms of `uff`
}
impl UffStiff {
    /// `uff` with parameters set and neighbors baked. Torsions are stiff if those around one bond have together V n² > `k_tors` [eV/rad²]; sp3-sp3 bonds have 0.4, aromatic ones about 5.
    pub fn new(uff: Uff, neighs: &[Quat4i], neigh_bs: &[Quat4i], k_tors: f64) -> Self {
        let ka = uff.ang_params.as_slice().iter().map(|&[k, c0, c1, c2, c3]| { // minimum of the angular function in 60°-180°, then its second derivative
            let e = |t: f64| c0 + c1 * t.cos() + c2 * (2.0 * t).cos() + c3 * (3.0 * t).cos(); let t = (120..=360).map(|i| (i as f64 * 0.5).to_radians()).min_by(|a, b| e(*a).total_cmp(&e(*b))).unwrap();
            let kk = -k * (c1 * t.cos() + 4.0 * c2 * (2.0 * t).cos() + 9.0 * c3 * (3.0 * t).cos()); assert!(kk >= 0.0 && kk.is_finite(), "UffStiff: angle stiffness {kk} at {}°, params {k} {c0} {c1} {c2} {c3}", t.to_degrees()); kk }).collect();
        let (dp, da) = (uff.dih_params.as_slice(), uff.dih_atoms.as_slice()); let mut sum = std::collections::HashMap::new(); let key = |q: &Quat4i| (q.y.min(q.z), q.y.max(q.z));
        for (q, p) in da.iter().zip(dp) { *sum.entry(key(q)).or_insert(0.0) += p[0] * p[2] * p[2]; }
        let (hard, soft) = (0..da.len() as u32).filter(|&i| dp[i as usize][0] != 0.0).partition(|&i| sum[&key(&da[i as usize])] > k_tors);
        let mut hb = vec![u32::MAX; uff.nbonds as usize]; for (i, b) in neigh_bs.iter().enumerate() { for (k, &ib) in b.as_array().iter().enumerate() { if ib >= 0 && hb[ib as usize] == u32::MAX { hb[ib as usize] = (4 * i + k) as u32; } } } // seen from the lower atom
        assert!(!hb.contains(&u32::MAX), "UffStiff: bond missing in neighbor lists");
        Self { ka, hard, soft, sb: Vec::new(), sa: Vec::new(), sd: Vec::new(), si: Vec::new(), hb, neighs: neighs.to_vec(), neigh_bs: neigh_bs.to_vec(), uff, pn: None }
    }
    /// The same with sites of the hydrogen-bond model `pn` as particles on springs, see `pn/springs.rs`. `types`, `at`: as for `PnSystem::build`.
    pub fn new_pn(uff: &Uff, neighs: &[Quat4i], neigh_bs: &[Quat4i], k_tors: f64, pn: &PnSystem, types: &[String], at: &Params) -> Self { let (u, g, gb) = pn.uff_with_sites(uff, neighs, neigh_bs, types, at); Self { pn: Some(pn.clone()), ..Self::new(u, &g, &gb, k_tors) } }
    fn dih(&self, i: u32) -> [usize; 4] { let q = self.uff.dih_atoms.as_slice()[i as usize]; [q.x as usize, q.y as usize, q.z as usize, q.w as usize] }
    fn inv(&self, i: usize) -> [usize; 4] { let q = self.uff.inv_atoms.as_slice()[i]; [q.x as usize, q.y as usize, q.z as usize, q.w as usize] }
    fn ang(&self, i: usize) -> [usize; 3] { let a = self.uff.ang_atoms.as_slice()[i]; [a[0] as usize, a[1] as usize, a[2] as usize] }
    fn tors(&mut self, i: u32, f: &mut [Vec3d]) -> f64 { let e = self.uff.eval_dihedral_prokop(i as usize); let a = self.dih(i); let i0 = self.uff.i0dih as usize + 4 * i as usize; for (k, &a) in a.iter().enumerate() { f[a].add(self.uff.fint.as_slice()[i0 + k]); } e }
}
impl StiffFF for UffStiff {
    fn boxed_clone(&self) -> Box<dyn StiffFF> { Box::new(self.clone()) }
    fn natoms(&self) -> usize { self.uff.natoms as usize - self.nsites() }
    fn nsites(&self) -> usize { self.pn.as_ref().map_or(0, |p| p.nsites()) }
    fn init_units(&self, x: &[Vec3d], u: &mut [Vec3d]) { match &self.pn { Some(p) => p.place_sites(x, u), None => assert!(u.is_empty(), "UffStiff::init_units: {} nodes after the atoms, UFF has none", u.len()) } }
    fn pairs(&self) -> Vec<(u32, u32)> {
        let mut p = Vec::new(); let mut all = |a: &[usize]| for i in 0..a.len() { for j in 0..i { p.push((a[i] as u32, a[j] as u32)); } };
        for b in self.uff.bon_atoms.as_slice() { all(&[b[0] as usize, b[1] as usize]); } for i in 0..self.uff.nangles as usize { all(&self.ang(i)); } for &i in &self.hard { all(&self.dih(i)); } for i in 0..self.uff.ninversions as usize { all(&self.inv(i)); } p
    }
    fn bind(&mut self, c: &BlockChol) {
        self.sb = self.hb.iter().map(|&h| { let (i, k) = (h as usize / 4, h as usize % 4); bind_term(c, &[i, self.neighs[i].as_array()[k] as usize]) }).collect();
        self.sa = (0..self.uff.nangles as usize).map(|i| bind_term(c, &self.ang(i))).collect(); self.sd = self.hard.iter().map(|&i| bind_term(c, &self.dih(i))).collect(); self.si = (0..self.uff.ninversions as usize).map(|i| bind_term(c, &self.inv(i))).collect();
    }
    fn eval_stiff(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 {
        let mut e = 0.0; for i in 0..self.nnodes() { e += self.uff.eval_atom_bonds(i, x, f, &self.neighs, &self.neigh_bs); }
        for i in 0..self.uff.nangles as usize { e += self.uff.eval_angle_prokop(i); let i0 = self.uff.i0ang as usize + 3 * i; for (k, a) in self.ang(i).into_iter().enumerate() { f[a].add(self.uff.fint.as_slice()[i0 + k]); } }
        for i in 0..self.uff.ninversions as usize { e += self.uff.eval_inversion_prokop(i); let i0 = self.uff.i0inv as usize + 4 * i; for (k, a) in self.inv(i).into_iter().enumerate() { f[a].add(self.uff.fint.as_slice()[i0 + k]); } }
        for t in 0..self.hard.len() { e += self.tors(self.hard[t], f); } e
    }
    fn tables(&self) -> Tables {
        let u = &self.uff; let mut t = Tables::default(); t.def("MODEL", 0); let i4 = |a: &[usize]| a.iter().map(|&a| a as i32).collect::<Vec<_>>();
        let rev = |i: usize, j: usize| { let k = self.neighs[j].as_array().iter().position(|&a| a == i as i32).expect("UffStiff::tables: neighbor lists not symmetric"); (4 * j + k) as i32 };
        t.def("N_BON", self.hb.len()); t.ints("BON", self.hb.iter().zip(&self.sb).flat_map(|(&h, s)| { let i = h as usize / 4; let j = self.neighs[i].as_array()[h as usize % 4] as usize; let mut v = vec![i as i32, j as i32, h as i32, rev(i, j)]; v.extend(s.iter().map(code)); v })); t.floats("BON", u.bon_params.as_slice().iter().flat_map(|p| *p));
        let ang: Vec<usize> = (0..u.nangles as usize).filter(|&i| u.ang_ngs.as_slice()[i].iter().all(|&g| g >= 0) && u.ang_params.as_slice()[i][0] != 0.0).collect(); t.def("N_ANG", ang.len());
        t.ints("ANG", ang.iter().flat_map(|&i| { let mut v = i4(&self.ang(i)); v.extend(u.ang_ngs.as_slice()[i]); v.extend(self.sa[i].iter().map(code)); v })); t.floats("ANG", ang.iter().flat_map(|&i| { let mut v = u.ang_params.as_slice()[i].to_vec(); v.push(self.ka[i]); v }));
        let ok = |i: u32| u.dih_ngs.as_slice()[i as usize].iter().all(|&g| g >= 0); let hard: Vec<usize> = (0..self.hard.len()).filter(|&k| ok(self.hard[k])).collect(); let soft: Vec<u32> = self.soft.iter().copied().filter(|&i| ok(i)).collect(); t.def("N_DIH", hard.len()); t.def("N_TOR", soft.len());
        t.ints("DIH", hard.iter().flat_map(|&k| { let i = self.hard[k]; let mut v = i4(&self.dih(i)); v.extend(u.dih_ngs.as_slice()[i as usize]); v.extend(self.sd[k].iter().map(code)); v })); t.floats("DIH", hard.iter().flat_map(|&k| u.dih_params.as_slice()[self.hard[k] as usize]));
        t.ints("TOR", soft.iter().flat_map(|&i| { let mut v = i4(&self.dih(i)); v.extend(u.dih_ngs.as_slice()[i as usize]); v })); t.floats("TOR", soft.iter().flat_map(|&i| u.dih_params.as_slice()[i as usize]));
        let inv: Vec<usize> = (0..u.ninversions as usize).filter(|&i| u.inv_ngs.as_slice()[i].iter().all(|&g| g >= 0) && u.inv_params.as_slice()[i][0] != 0.0).collect(); t.def("N_INV", inv.len());
        t.ints("INV", inv.iter().flat_map(|&i| { let mut v = i4(&self.inv(i)); v.extend(u.inv_ngs.as_slice()[i]); v.extend(self.si[i].iter().map(code)); v })); t.floats("INV", inv.iter().flat_map(|&i| u.inv_params.as_slice()[i])); t
    }
    fn eval_soft(&mut self, _x: &[Vec3d], f: &mut [Vec3d]) -> f64 { let mut e = 0.0; for t in 0..self.soft.len() { e += self.tors(self.soft[t], f); } e }
    fn add_stiffness(&mut self, c: &mut BlockChol) {
        let u = &self.uff; let h = u.hneigh.as_slice();
        for (ib, s) in self.sb.iter().enumerate() { let n = h[self.hb[ib] as usize].f(); add_gn(c, s, 2.0 * u.bon_params.as_slice()[ib][0], &[n * -1.0, n]); }
        for (i, s) in self.sa.iter().enumerate() { let g = u.ang_ngs.as_slice()[i]; if g[0] < 0 || g[1] < 0 || self.ka[i] == 0.0 { continue; } let (a, b) = (h[g[0] as usize], h[g[1] as usize]); add_angle(c, s, self.ka[i], a.f(), a.w, b.f(), b.w); }
        for (t, s) in self.sd.iter().enumerate() { // ∇φ: forces of eval_dihedral_prokop per unit of dE/dφ
            let i = self.hard[t] as usize; let g = u.dih_ngs.as_slice()[i]; let (a, b, d) = (h[g[0] as usize], h[g[1] as usize], h[g[2] as usize]); let (m, n) = (a.f().cross(b.f()), d.f().cross(b.f())); let (m2, n2) = (m.norm2(), n.norm2()); if m2 < 1e-4 || n2 < 1e-4 { continue; } // straight chain: torsion has no direction
            let [v, sg, np] = u.dih_params.as_slice()[i]; let mut p = (m.dot(n) / (m2 * n2).sqrt()).clamp(-1.0, 1.0); if np == 2.0 { p = 2.0 * p * p - 1.0; } else if np != 1.0 { p = (np * p.acos()).cos(); }
            let k = v.abs() * np * np * 0.5 * (1.0 - sg * v.signum() * p); let g1 = m * (-a.w / m2); let g4 = n * (d.w / n2); let (c1, c4) = (b.f().dot(a.f()) * b.w / a.w, b.f().dot(d.f()) * b.w / d.w);
            add_gn(c, s, k, &[g1, g1 * (c1 - 1.0) + g4 * c4, g1 * -c1 + g4 * (-c4 - 1.0), g4]); }
        for (i, s) in self.si.iter().enumerate() { let g = u.inv_ngs.as_slice()[i]; if g[0] < 0 || g[1] < 0 || g[2] < 0 { continue; } let [k, _, c1, c2] = u.inv_params.as_slice()[i]; if k == 0.0 { continue; }
            let (a, b, d) = (h[g[0] as usize], h[g[1] as usize], h[g[2] as usize]); let mut n = a.f().cross(b.f()); let l = n.normalize(); if l < 1e-2 { continue; } let sn = -n.dot(d.f()); let c2o = 1.0 - sn * sn; if c2o < 1e-2 { continue; }
            let co = c2o.sqrt(); let kk = -k * (c1 * co + 4.0 * c2 * (2.0 * c2o - 1.0)); if kk <= 0.0 { continue; } // concave part of the potential: only its force counts
            let ic = 1.0 / co; let tq = n * (sn / l) + d.f() * (1.0 / l); let g4 = (n + d.f() * sn) * d.w; let (g2, g3) = (b.f().cross(tq) * a.w, tq.cross(a.f()) * b.w); add_gn(c, s, kk * ic * ic, &[(g2 + g3 + g4) * -1.0, g2, g3, g4]); }
    }
}

// ======================= ports (RAFF), rotations of atoms minimized exactly, so only positions are unknown

#[derive(Clone)]
pub struct PortStiff { pub topo: RaffTopology, pub state: RaffState, tau: Vec<Vec3d>, nb: Vec<[u32; 4]>, s: Vec<Vec<Slot>> }
impl PortStiff {
    pub fn new(topo: RaffTopology, state: RaffState) -> Self {
        let nb = (0..topo.natoms).map(|i| { let mut a = [u32::MAX; 4]; for k in 0..topo.nport[i] as usize { let j = topo.neighs[i].as_array()[k]; assert!(j >= 0, "PortStiff: port {k} of atom {i} has no neighbor"); a[k] = j as u32; } a }).collect();
        Self { tau: vec![VEC3D_ZERO; topo.natoms], nb, s: Vec::new(), topo, state }
    }
    fn nodes(&self, i: usize) -> Vec<usize> { std::iter::once(i).chain(self.nb[i][..self.topo.nport[i] as usize].iter().map(|&j| j as usize)).collect() }
}
#[inline(always)] fn mul3(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] { let mut c = [0.0; 9]; for i in 0..3 { for j in 0..3 { c[3*i+j] = a[3*i]*b[j] + a[3*i+1]*b[3+j] + a[3*i+2]*b[6+j]; } } c }
#[inline(always)] fn sym_inv(m: &Mat3d) -> [f64; 9] { let a = m.array(); let (c0, c1, c2) = (a[4]*a[8]-a[5]*a[5], a[2]*a[5]-a[1]*a[8], a[1]*a[5]-a[2]*a[4]); let i = 1.0 / (a[0]*c0 + a[1]*c1 + a[2]*c2); let (e, f, g) = (a[0]*a[8]-a[2]*a[2], a[1]*a[2]-a[0]*a[5], a[0]*a[4]-a[1]*a[1]); [c0*i, c1*i, c2*i, c1*i, e*i, f*i, c2*i, f*i, g*i] }
impl StiffFF for PortStiff {
    fn boxed_clone(&self) -> Box<dyn StiffFF> { Box::new(self.clone()) }
    fn natoms(&self) -> usize { self.topo.natoms }
    fn pairs(&self) -> Vec<(u32, u32)> { let mut p = Vec::new(); for i in 0..self.topo.natoms { let a = self.nodes(i); for k in 0..a.len() { for l in 0..k { p.push((a[k] as u32, a[l] as u32)); } } } p }
    fn bind(&mut self, c: &BlockChol) { self.s = (0..self.topo.natoms).map(|i| { let a = self.nodes(i); let mut s = Vec::new(); for k in 0..a.len() { for l in 0..=k { s.push(c.slot(a[k], a[l])); } } s }).collect(); }
    fn eval_stiff(&mut self, x: &[Vec3d], f: &mut [Vec3d]) -> f64 { // eval_port_forces clears its output: nothing else may be in f yet
        debug_assert!(f.iter().all(|f| f.norm2() == 0.0)); self.state.pos.copy_from_slice(x); solve_all_rotations(&mut self.state, &self.topo); eval_port_forces(&self.state, &self.topo, f, &mut self.tau)
    }
    fn tables(&self) -> Tables {
        let mut t = Tables::default(); t.def("MODEL", 2); let tp = &self.topo;
        t.ints("NOD", (0..tp.natoms).flat_map(|i| { let mut v = vec![0; 20]; v[0] = tp.nport[i] as i32; for k in 0..4 { v[1 + k] = self.nb[i][k] as i32; } for (k, s) in self.s[i].iter().enumerate() { v[5 + k] = code(s); } v }));
        t.floats("NOD", (0..tp.natoms).flat_map(|i| { let mut v = vec![0.0; 16]; for k in 0..tp.nport[i] as usize { let p = tp.bond_params[tp.neigh_bs[i].as_array()[k] as usize]; let r = tp.port_local[4 * i + k] * p.l0; v[4 * k..4 * k + 4].copy_from_slice(&[r.x, r.y, r.z, p.k_p]); } v })); t
    }
    /// Element of one atom with neighbors: min over its rotation θ of Σ k |δ_s − θ×q_s|², δ_s relative displacement, q_s rotated port.
    fn add_stiffness(&mut self, c: &mut BlockChol) {
        for i in 0..self.topo.natoms {
            let np = self.topo.nport[i] as usize; if np == 0 { continue; } let mut q = [VEC3D_ZERO; 4]; let mut k = [0.0; 4]; let (mut m, mut tr) = (Mat3d::zero(), 0.0);
            for s in 0..np { let par = self.topo.bond_params[self.topo.neigh_bs[i].as_array()[s] as usize]; k[s] = par.k_p; q[s] = quat_rotate(self.state.quat[i], self.topo.port_local[4 * i + s] * par.l0); m.add_outer(q[s] * -k[s], q[s]); tr += k[s] * q[s].norm2(); }
            if tr == 0.0 { continue; } let d = tr * (1.0 + 1e-6); m.a.x += d; m.b.y += d; m.c.z += d; let mi = sym_inv(&m); // regularized: rotation about the axis of a linear atom is free
            let mut b = [[0.0; 9]; 4]; for s in 0..np { let v = q[s] * k[s]; b[s] = [0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0]; }
            let sl = &self.s[i]; let mut row = [[0.0; 9]; 4]; let mut dd = [0.0; 9];
            for s in 0..np { let mut bt = b[s]; for v in bt.iter_mut() { *v = -*v; } let bm = mul3(&bt, &mi); // [v]×ᵀ = −[v]×
                for t in 0..np { let mut h = mul3(&bm, &b[t]); for v in h.iter_mut() { *v = -*v; } if s == t { h[0] += k[s]; h[4] += k[s]; h[8] += k[s]; } if t <= s { c.add(sl[(s + 1) * (s + 2) / 2 + t + 1], &h); } for v in 0..9 { row[s][v] -= h[v]; dd[v] += h[v]; } }
                c.add(sl[(s + 1) * (s + 2) / 2], &row[s]); }
            c.add(sl[0], &dd);
        }
    }
}
