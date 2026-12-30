//! Sites of the hydrogen-bond correction: which atoms get them (`PnSystem::build`), where they are (`place`), and how their forces go back to atoms (`project`).
//! A site has no degree of freedom: its position is a formula of the positions of its host and of 1-3 bonded atoms (`SiteKind`). A force F on the site therefore acts on those atoms as Jᵀ F,
//! J = d(site)/d(atoms); the sum of these forces is F and their torque is that of F at the site. No constraint is solved and the integrator knows nothing about sites.
//! Geometry as in the fit: FireCore pyBall/OCL/MMFF.py:makeConfGeom, toMMFFsp3_loc_PN; reference positions `data/hbond_pn/ref/sites.dat`, test `tests/test_pn.rs`.
use super::{make_excl, PnEnergy, PnParams, PnSystem, Site, SiteKind};
use moltopo::params::Params;
use numtypes::{Vec3d, VEC3D_ZERO};

const C13: f64 = 0.5773502691896258; // sqrt(1/3)
const C23: f64 = 0.816496580927726;  // sqrt(2/3)
const C34: f64 = 0.8660254037844386; // sqrt(3)/2

#[inline] fn unit(v: Vec3d, what: &str, s: &Site) -> (Vec3d, f64) { let l = v.norm(); assert!(l > 1e-6, "pn site {s:?}: {what} has length {l:.1e}, the direction of the site is not defined"); (v * (1.0 / l), l) }
/// Gradient with respect to v of a function of n = v/|v|, from its gradient `g` with respect to n; l = |v|.
#[inline] fn unit_back(n: Vec3d, l: f64, g: Vec3d) -> Vec3d { (g - n * n.dot(g)) * (1.0 / l) }
/// The same for n = (x_j - x_i)/|x_j - x_i|, added to the atoms.
#[inline] fn bond_back(f: &mut [Vec3d], i: usize, j: usize, (n, l): (Vec3d, f64), g: Vec3d) { let v = unit_back(n, l, g); f[j].add(v); f[i].sub(v); }

/// Unit direction d from the host to the site. With `back` = (g, f): also adds (dd/dx)ᵀ g to `f` of the atoms d depends on.
/// For c = a×b the gradients are g_a = b×g_c, g_b = g_c×a.
fn site_dir(s: &Site, x: &[Vec3d], back: Option<(Vec3d, &mut [Vec3d])>) -> Vec3d {
    let a = s.at.map(|i| i as usize); let bond = |i: usize, j: usize| unit(x[j] - x[i], "a bond", s);
    match s.kind {
        SiteKind::Axial => { let h0 = bond(a[0], a[1]); if let Some((g, f)) = back { bond_back(f, a[0], a[1], h0, g * -1.0); } h0.0 * -1.0 }
        SiteKind::Planar | SiteKind::Tetra => { // c: unit vector along the bisector of the two bonds, b: normal of their plane
            let (h0, h1) = (bond(a[0], a[1]), bond(a[0], a[2])); let (c, lc) = unit(h0.0 + h1.0, "the sum of the two bond directions of the host (it is linear)", s);
            let (kc, b) = if s.kind == SiteKind::Planar { (-1.0, None) } else { (-C13, Some(unit(h0.0.cross(h1.0), "the normal of the two bonds of the host", s))) };
            let mut d = c * kc; if let Some((b, _)) = b { d.add_mul(b, s.sign * C23); }
            if let Some((g, f)) = back { let gs = unit_back(c, lc, g * kc); let (mut g0, mut g1) = (gs, gs);
                if let Some((b, lb)) = b { let gw = unit_back(b, lb, g * (s.sign * C23)); g0.add(h1.0.cross(gw)); g1.add(gw.cross(h0.0)); }
                bond_back(f, a[0], a[1], h0, g0); bond_back(f, a[0], a[2], h1, g1); }
            d
        }
        SiteKind::Pyramid => { // normal of the plane through the ends of the three bond directions; which side is decided anew at each call, so the site jumps when the host passes through the plane of its neighbours
            let (h0, h1, h2) = (bond(a[0], a[1]), bond(a[0], a[2]), bond(a[0], a[3])); let (p, q) = (h1.0 - h0.0, h2.0 - h0.0); let (n, ln) = unit(p.cross(q), "the normal of the three bonds of the host", s);
            let sg = if n.dot(h0.0 + h1.0 + h2.0) > 0.0 { -1.0 } else { 1.0 };
            if let Some((g, f)) = back { let gw = unit_back(n, ln, g * sg); let (gp, gq) = (q.cross(gw), gw.cross(p)); bond_back(f, a[0], a[2], h1, gp); bond_back(f, a[0], a[3], h2, gq); bond_back(f, a[0], a[1], h0, (gp + gq) * -1.0); }
            n * sg
        }
        SiteKind::Carbonyl => { // u: host -> C. p: normal of the plane of C, from the directions of its bonds. l = p×u lies in that plane across the bond. d = -u/2 ± (√3/2) l: 120° from the bond
            let (u, g0) = (bond(a[0], a[1]), bond(a[1], a[2])); let g1 = (s.at[3] >= 0).then(|| bond(a[1], a[3])); let go = u.0 * -1.0;
            let (pa, pb) = match g1 { Some(g1) => (g0.0 - go, g1.0 - go), None => (go, g0.0) }; let (p, lp) = unit(pa.cross(pb), "the normal of the bonds of the neighbour", s); let (l, ll) = unit(p.cross(u.0), "the normal of the bond in the plane of the neighbour", s);
            if let Some((g, f)) = back { let glw = unit_back(l, ll, g * (s.sign * C34)); let mut gu = g * -0.5 + glw.cross(p); let gw = unit_back(p, lp, u.0.cross(glw)); let (gpa, gpb) = (pb.cross(gw), gw.cross(pa));
                match g1 { Some(g1) => { gu.add(gpa + gpb); bond_back(f, a[1], a[2], g0, gpa); bond_back(f, a[1], a[3], g1, gpb); } None => { gu.sub(gpa); bond_back(f, a[1], a[2], g0, gpb); } } // go = -u
                bond_back(f, a[0], a[1], u, gu); }
            u.0 * -0.5 + l * (s.sign * C34)
        }
    }
}

/// Positions and forces of all particles of one system, so that evaluation does not allocate.
#[derive(Clone, Debug)] pub struct PnScratch { pub x: Vec<Vec3d>, pub f: Vec<Vec3d> }

impl PnSystem {
    /// Atoms with types of `at` (`data/AtomTypes_MMFFsp3.dat`: R, E, numbers of lone pairs and pi orbitals, whether the type has sites), charges `q` [e] and bonds; fitted amplitudes from `pn`.
    /// A type that is not in `pn` takes part only by Morse and Coulomb, unless `at` says it has sites: then its parameters are missing and this fails. Use the fitted types (O1.., N1.., H1..), not UFF types, for O, N and donor H.
    /// Lone pairs: one per `ne` of the type, placed by the number of neighbours and pi orbitals; N with three neighbours and a pi orbital has none. Beyond H: every atom with one neighbour whose type has sites and no lone pairs.
    pub fn build(types: &[String], q: &[f64], bonds: &[[i32; 2]], at: &Params, pn: &PnParams) -> Self {
        let n = types.len(); assert!(q.len() == n, "PnSystem::build: {n} types, {} charges", q.len()); let mut ng = vec![Vec::<usize>::new(); n];
        for b in bonds { let (i, j) = (b[0] as usize, b[1] as usize); assert!(i < n && j < n && i != j, "PnSystem::build: bond {b:?} of {n} atoms"); ng[i].push(j); ng[j].push(i); }
        let ty: Vec<_> = types.iter().enumerate().map(|(i, t)| at.get_atom_type(t).unwrap_or_else(|| panic!("PnSystem::build: type '{t}' of atom {i} is not in the table of atom types"))).collect();
        let (mut reqs, mut sr, mut sites, mut edges) = (Vec::new(), Vec::new(), Vec::new(), bonds.iter().map(|b| (b[0] as u32, b[1] as u32)).collect::<Vec<_>>());
        for i in 0..n { let t = ty[i]; let h = match pn.types.get(&types[i]) { Some(p) => p.h_real, None => { assert!(t.epair == "*", "PnSystem::build: atom {i} has type '{}' with sites ({}) but no fitted parameters; give it one of the fitted types", t.name, t.epair); 0.0 } };
            assert!(t.r_vdw > 0.0 && t.e_vdw >= 0.0 && q[i].is_finite(), "PnSystem::build: atom {i} '{}': R={} E={} Q={}", t.name, t.r_vdw, t.e_vdw, q[i]); reqs.push([t.r_vdw, t.e_vdw.sqrt(), q[i], h]); sr.push([0.0, 0.0, h, 0.0]); }
        let fit = |i: usize| pn.types.get(&types[i]).unwrap_or_else(|| panic!("PnSystem::build: atom {i} of type '{}' gets a site, but the type has no fitted parameters", types[i]));
        let mut add = |sites: &mut Vec<Site>, kind, sign, a: [usize; 4], k: usize| { let mut at = [-1i32; 4]; for (o, v) in at.iter_mut().zip(&a[..k]) { *o = *v as i32; } edges.push((a[0] as u32, (n + sites.len()) as u32)); sites.push(Site { kind, sign, at }); let p = fit(a[0]); sr.push([p.r_epair, p.h_epair, 0.0, 0.0]); reqs.push([0.0; 4]); };
        for i in 0..n { let (t, g) = (ty[i], &ng[i]); let nb = g.len(); let ne = if nb == 3 && t.element == "N" && t.n_pi > 0 { 0 } else { t.ne.max(0) as usize }; // planar N: its pair is in the pi system
            for j in 0..ne { let sign = if j == 0 { 1.0 } else { -1.0 };
                match (nb, t.n_pi, j) {
                    (1, 1, 0 | 1) => { let c = g[0]; let m: Vec<usize> = ng[c].iter().copied().filter(|&k| k != i).collect();
                        assert!(ty[c].n_pi > 0 && (m.len() == 1 || m.len() == 2), "PnSystem::build: lone pairs of atom {i} ({}) need the plane of its neighbour {c} ({}), which has {} pi orbitals and {} other neighbours", t.name, ty[c].name, ty[c].n_pi, m.len());
                        add(&mut sites, SiteKind::Carbonyl, sign, [i, c, m[0], *m.get(1).unwrap_or(&0)], 2 + m.len()); }
                    (1, 2, 0) => add(&mut sites, SiteKind::Axial, 1.0, [i, g[0], 0, 0], 2),
                    (2, 0, 0 | 1) => add(&mut sites, SiteKind::Tetra, sign, [i, g[0], g[1], 0], 3),
                    (2, p, 0) if p > 0 => add(&mut sites, SiteKind::Planar, 1.0, [i, g[0], g[1], 0], 3),
                    (3, _, 0) => add(&mut sites, SiteKind::Pyramid, 1.0, [i, g[0], g[1], g[2]], 4),
                    _ => panic!("PnSystem::build: no rule for lone pair {j} of {ne} of atom {i} ({}) with {nb} neighbours and {} pi orbitals", t.name, t.n_pi),
                } } }
        for i in 0..n { if ng[i].len() == 1 && ty[i].epair != "*" && ty[i].ne <= 0 { add(&mut sites, SiteKind::Axial, 1.0, [i, ng[i][0], 0, 0], 2); } }
        Self { nreal: n, cfg: pn.cfg, excl: make_excl(reqs.len(), &edges), reqs, sr, sites }
    }
    pub fn scratch(&self) -> PnScratch { let n = self.reqs.len(); PnScratch { x: vec![VEC3D_ZERO; n], f: vec![VEC3D_ZERO; n] } }
    /// All particles `x` from the atoms `xr`.
    pub fn place(&self, xr: &[Vec3d], x: &mut [Vec3d]) {
        let nr = self.nreal; assert!(xr.len() == nr && x.len() == self.reqs.len() && self.sites.len() == self.nsites(), "PnSystem::place: {} atoms of {nr}, {} particles of {}, {} sites defined of {}", xr.len(), x.len(), self.reqs.len(), self.sites.len(), self.nsites());
        x[..nr].copy_from_slice(xr); for (k, s) in self.sites.iter().enumerate() { x[nr + k] = x[s.at[0] as usize] + site_dir(s, x, None) * self.cfg.l_epair; }
    }
    /// Only the sites `xs`, for atoms at `xr`.
    pub fn place_sites(&self, xr: &[Vec3d], xs: &mut [Vec3d]) {
        assert!(xr.len() == self.nreal && xs.len() == self.nsites() && self.sites.len() == xs.len(), "PnSystem::place_sites: {} atoms of {}, {} positions for {} sites, {} of them defined", xr.len(), self.nreal, xs.len(), self.nsites(), self.sites.len());
        for (p, s) in xs.iter_mut().zip(&self.sites) { *p = xr[s.at[0] as usize] + site_dir(s, xr, None) * self.cfg.l_epair; }
    }
    /// Forces of the sites in `f` are given to atoms and set to zero; `x`: all particles as `place` made them.
    pub fn project(&self, x: &[Vec3d], f: &mut [Vec3d]) {
        let nr = self.nreal; assert!(x.len() == self.reqs.len() && f.len() == x.len(), "PnSystem::project: {} positions, {} forces, {} particles", x.len(), f.len(), self.reqs.len());
        for (k, s) in self.sites.iter().enumerate() { let fs = std::mem::replace(&mut f[nr + k], VEC3D_ZERO); f[s.at[0] as usize].add(fs); site_dir(s, x, Some((fs * self.cfg.l_epair, &mut f[..nr]))); }
    }
    /// Energy at positions `xr` of the atoms; adds forces on atoms to `fr`.
    pub fn eval(&self, xr: &[Vec3d], fr: &mut [Vec3d], w: &mut PnScratch) -> PnEnergy {
        self.place(xr, &mut w.x); w.f.fill(VEC3D_ZERO); let e = self.eval_particles(&w.x, &mut w.f); self.project(&w.x, &mut w.f); for (a, b) in fr.iter_mut().zip(&w.f) { a.add(*b); } e
    }
}
