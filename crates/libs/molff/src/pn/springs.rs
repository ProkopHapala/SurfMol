//! Sites of the hydrogen-bond correction as particles: the springs that hold them at their hosts. The site is one more neighbour of its host, so it is appended to the lists of neighbours and to the topology of `Uff`;
//! evaluation, stiffness and the OpenCL kernel stay those of ordinary atoms. MMFFsp3 takes the lists of neighbours from here and makes its own terms (`mmffsp3.rs:MmffSp3::new_pn`).
//! Ported from FireCore cpp/common/molecular/UFFbuilder.h:assignUFFparams_PN, assignUFFparams_angles_PN, assignUFFparams_azimuth_PN and pyBall/OCL/MMFF.py:toMMFFsp3_loc_PN. The constants were never fitted.
use super::PnSystem;
use crate::mmffsp3::KSP_SCALE;
use crate::uff::Uff;
use moltopo::params::Params;
use numtypes::Quat4i;

pub const K_SITE: f64 = 10.0; // FireCore Kepair: [eV/Å²] of the bond host-site (energy K dl² in UFF, K/2 dl² in MMFFsp3), [eV] of all angles with a site in UFF

impl PnSystem {
    /// Host of site `k`.
    pub fn host(&self, k: usize) -> usize { self.sites[k].at[0] as usize }
    /// Neighbours and their bonds for atoms and sites: a site goes to the first free slot of its host, after all atoms; bond of site k is `nbonds` + k.
    pub fn neighs_with_sites(&self, ng: &[Quat4i], nbs: &[Quat4i], nbonds: usize) -> (Vec<Quat4i>, Vec<Quat4i>) {
        let nr = self.nreal; assert!(ng.len() >= nr && nbs.len() >= nr && self.sites.len() == self.nsites(), "PnSystem::neighs_with_sites: {} lists of neighbours, {} of bonds for {nr} atoms, {} sites defined of {}", ng.len(), nbs.len(), self.sites.len(), self.nsites());
        let (mut a, mut b): (Vec<[i32; 4]>, Vec<[i32; 4]>) = (ng[..nr].iter().map(|q| q.as_array()).collect(), nbs[..nr].iter().map(|q| q.as_array()).collect());
        for k in 0..self.sites.len() { let h = self.host(k); let s = a[h].iter().position(|&j| j < 0).unwrap_or_else(|| panic!("PnSystem::neighs_with_sites: atom {h} has no free place for site {k}, neighbours {:?}", a[h])); a[h][s] = (nr + k) as i32; b[h][s] = (nbonds + k) as i32; a.push([h as i32, -1, -1, -1]); b.push([(nbonds + k) as i32, -1, -1, -1]); }
        let q = |v: Vec<[i32; 4]>| v.into_iter().map(|[x, y, z, w]| Quat4i { x, y, z, w }).collect(); (q(a), q(b))
    }
    /// `uff` (parameters set) with sites appended to its atoms; `types` as given to `build`, `at` their table. Returns it with lists of neighbours and bonds. Terms of atoms are not changed. For each site:
    ///  - bond K dl², l0 = l_epair
    ///  - angle site-host-j with every other neighbour j of the host, also with the second site: minimum at the angle Ass of the type of the host, K = 10 eV
    ///  - bent host with a pi orbital: torsion site-host-j-k, planar, V = 3 Ksp, for atoms j, k: keeps the lone pairs of carbonyl O and pyridine N in the plane
    pub fn uff_with_sites(&self, uff: &Uff, ng: &[Quat4i], nbs: &[Quat4i], types: &[String], at: &Params) -> (Uff, Vec<Quat4i>, Vec<Quat4i>) {
        let nr = self.nreal; assert!(uff.natoms as usize == nr && types.len() == nr, "PnSystem::uff_with_sites: {nr} atoms, UFF has {}, {} types", uff.natoms, types.len()); let (g, gb) = self.neighs_with_sites(ng, nbs, uff.nbonds as usize);
        let (mut bo, mut an, mut di) = (uff.bon_atoms.as_slice().to_vec(), uff.ang_atoms.as_slice().to_vec(), uff.dih_atoms.as_slice().to_vec()); let (mut pb, mut pa, mut pd) = (uff.bon_params.as_slice().to_vec(), uff.ang_params.as_slice().to_vec(), uff.dih_params.as_slice().to_vec());
        // UFF: E = K dl² without 1/2, so curvature 2 K = 20 eV/Å²; MMFFsp3 (mmffsp3.rs:make) has E = K/2 dl², 10 eV/Å². The factor 2 is in FireCore too, kept on purpose
        for k in 0..self.sites.len() { bo.push([self.host(k) as i32, (nr + k) as i32]); pb.push([K_SITE, self.cfg.l_epair]); }
        for h in 0..nr { let nb: Vec<i32> = g[h].as_array().into_iter().filter(|&j| j >= 0).collect(); if !nb.iter().any(|&j| j as usize >= nr) { continue; }
            let t = at.get_atom_type(&types[h]).unwrap_or_else(|| panic!("PnSystem::uff_with_sites: type '{}' of atom {h} is not in the table", types[h])); assert!(t.b_mmff && t.a_ss > 60.0, "PnSystem::uff_with_sites: type '{}' of atom {h}, which has a site, has no angle: Ass={}", t.name, t.a_ss);
            let (s, c) = t.a_ss.to_radians().sin_cos(); let c2 = 0.25 / (s * s); let par = if s * s < 1e-8 { [K_SITE, 1.0, 1.0, 0.0, 0.0] } else { [K_SITE, c2 * (2.0 * c * c + 1.0), -4.0 * c2 * c, c2, 0.0] }; // straight: K (1 + cos)
            for a in 0..nb.len() { for b in a + 1..nb.len() { if nb[b] as usize >= nr { an.push([nb[a], h as i32, nb[b]]); pa.push(par); } } }
            // DIFFERENCE from FireCore: no torsion if the host is straight (nitrile N, Ass=180). There site-host-j is a line, the torsion angle has no meaning and its force goes as 1/sin: FireCore gets 9.6 eV and 3.6e6 eV/Å for the ideal HCN (data/hbond_pn/ref/springs_uff.dat)
            if t.n_pi > 0 && s * s > 1e-8 { assert!(t.k_sp > 0.0, "PnSystem::uff_with_sites: type '{}' of atom {h} has a pi orbital and Ksp={}", t.name, t.k_sp);
                for &e in nb.iter().filter(|&&j| j as usize >= nr) { for &j in nb.iter().filter(|&&j| (j as usize) < nr) { for k in g[j as usize].as_array() { if k >= 0 && k != h as i32 && (k as usize) < nr { di.push(Quat4i { x: e, y: h as i32, z: j, w: k }); pd.push([t.k_sp * KSP_SCALE, -1.0, 2.0]); } } } } } }
        let mut u = Uff::new(self.reqs.len() as i32, &bo, &an, &di, uff.inv_atoms.as_slice()); u.bon_params.as_mut_slice().copy_from_slice(&pb); u.ang_params.as_mut_slice().copy_from_slice(&pa); u.dih_params.as_mut_slice().copy_from_slice(&pd); u.inv_params.as_mut_slice().copy_from_slice(uff.inv_params.as_slice());
        u.rdamp = uff.rdamp; u.sub_nb_torsion_factor = uff.sub_nb_torsion_factor; u.bake_angle_neighs(&g); u.bake_dihedral_neighs(&g); u.bake_inversion_neighs(&g); u.map_atom_interactions(); (u, g, gb)
    }
}
