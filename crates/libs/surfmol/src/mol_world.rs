
use moltopo::molecular::DynamicAtoms;
use moltopo::topology::Topology;
use molff::uff::Uff;
use molff::multigrid::GalerkinLevel;
use molff::nonbonded::NonBondedFF;
use surfff::{SurfaceFolded, SurfaceScratch};
use molff::rigid_sp3::RigidSp3FF;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BondedFFMode { Uff, RigidSp3, Raff, Mmff } // Mmff lives in `relaxer` together with its pi vectors

/// MolWorld orchestrates multiple forcefield engines for molecular dynamics.
/// Does NOT own apos/fapos/vapos directly — those live in DynamicAtoms.
/// Uff owns bonded topology; NonBondedFF owns REQH/PLQH; Surface owns substrate geometry.
pub struct MolWorld {
    pub dyn_atoms: DynamicAtoms,
    pub uff: Uff,
    pub rigid_sp3: RigidSp3FF,
    pub bonded_mode: BondedFFMode,
    pub nonbonded: Option<NonBondedFF>,
    pub surface: Option<SurfaceFolded>,
    pub relaxer: Option<crate::relax::Relaxer>, // relaxation with large time steps, see relax.rs
    pub relax_pool: Vec<crate::relax::Relaxer>, // its copies for many replicas, one per CPU thread
    pub pn: Option<(molff::pn::PnSystem, molff::pn::sites::PnScratch)>, // hydrogen-bond model instead of the pairs of `nonbonded`, made by setup_relax_hbond; its sites are in `relaxer`
    #[cfg(feature = "opencl")] pub relax_gpu: Option<crate::relax::RelaxGpu>, // the same for many replicas
}

impl MolWorld {
    pub fn from_topology(top: &Topology) -> Self {
        let uff = Uff::from_topology(top);
        let natoms = uff.natoms;
        let mut dyn_atoms = DynamicAtoms::new(natoms);
        dyn_atoms.atoms.apos.as_mut_slice().copy_from_slice(&top.apos);
        dyn_atoms.atoms.make_neigh_bs(uff.bon_atoms.as_slice());
        Self {
            dyn_atoms,
            uff,
            rigid_sp3: RigidSp3FF::from_uff(natoms as usize),
            bonded_mode: BondedFFMode::RigidSp3,
            nonbonded: None,
            surface: None,
            relaxer: None, relax_pool: Vec::new(), pn: None,
            #[cfg(feature = "opencl")] relax_gpu: None,
        }
    }

    pub fn from_uff(uff: Uff) -> Self {
        let natoms = uff.natoms;
        let mut dyn_atoms = DynamicAtoms::new(natoms);
        dyn_atoms.atoms.make_neigh_bs(uff.bon_atoms.as_slice());
        Self {
            dyn_atoms,
            uff,
            rigid_sp3: RigidSp3FF::from_uff(natoms as usize),
            bonded_mode: BondedFFMode::RigidSp3,
            nonbonded: None,
            surface: None,
            relaxer: None, relax_pool: Vec::new(), pn: None,
            #[cfg(feature = "opencl")] relax_gpu: None,
        }
    }

    pub fn natoms(&self) -> usize { self.dyn_atoms.natoms() }

    /// Evaluate all forces, accumulating into dyn_atoms.fapos.
    /// Returns: (eb, ea, ed, ei, enb, es) = (bond, angle, dihedral, inversion, nonbonded, surface)
    /// With the hydrogen-bond model all bonded terms are in eb.
    pub fn eval_forces(&mut self) -> (f64, f64, f64, f64, f64, f64) {
        let natoms = self.natoms(); if self.pn.is_some() { return self.eval_forces_pn(); }
        let apos = self.dyn_atoms.atoms.apos.as_slice();
        let fapos = self.dyn_atoms.fapos.as_mut_slice();
        let neighs = self.dyn_atoms.atoms.neighs.as_slice();
        let neigh_bs = self.dyn_atoms.atoms.neigh_bs.as_slice();
        let (eb, ea, ed, ei) = match self.bonded_mode {
            BondedFFMode::Uff => self.uff.eval_forces(apos, fapos, neighs, neigh_bs),
            BondedFFMode::RigidSp3 => (self.rigid_sp3.eval_forces(apos, fapos, &self.uff, neighs, neigh_bs), 0.0, 0.0, 0.0),
            BondedFFMode::Raff => (0.0, 0.0, 0.0, 0.0),  // RAFF driven externally by editor's do_relax_step
            BondedFFMode::Mmff => { fapos.fill(numtypes::VEC3D_ZERO); (self.relaxer.as_mut().expect("MolWorld::eval_forces: MMFFsp3 needs setup_relax_mmff").eval_bonded(&apos[..natoms], fapos), 0.0, 0.0, 0.0) } // all terms together
        };
        let mut enb = 0.0;
        let mut es = 0.0;

        // Non-bonded LJ + Coulomb (NonBondedFF owns REQs/PLQs)
        if let Some(ref mut nb) = self.nonbonded {
            enb = nb.eval(&mut fapos[0..natoms], &apos[0..natoms]);
        }

        // Surface interaction: borrows PLQH coefficients from NonBondedFF
        if let (Some(ref surf), Some(ref nb)) = (&self.surface, &self.nonbonded) {
            let plqs = surf_plqs(surf, nb);
            es = surf.eval_all_clamped(&apos[0..natoms], &plqs[0..natoms], &mut fapos[0..natoms], 100.0);
        }

        (eb, ea, ed, ei, enb, es)
    }

    /// Evaluate all forces with broad-phase AABB culling for non-bonded.
    /// Same as `eval_forces` but uses `nb.eval_broad` instead of `nb.eval`.
    /// Must produce identical forces/energy (just fewer iterations).
    pub fn eval_forces_broad(&mut self, bp: &molff::nonbonded::BroadPhase) -> (f64, f64, f64, f64, f64, f64) {
        let natoms = self.natoms(); if self.pn.is_some() { return self.eval_forces_pn(); } // this model has no cutoff
        let apos = self.dyn_atoms.atoms.apos.as_slice();
        let fapos = self.dyn_atoms.fapos.as_mut_slice();
        let neighs = self.dyn_atoms.atoms.neighs.as_slice();
        let neigh_bs = self.dyn_atoms.atoms.neigh_bs.as_slice();
        let (eb, ea, ed, ei) = match self.bonded_mode {
            BondedFFMode::Uff => self.uff.eval_forces(apos, fapos, neighs, neigh_bs),
            BondedFFMode::RigidSp3 => (self.rigid_sp3.eval_forces(apos, fapos, &self.uff, neighs, neigh_bs), 0.0, 0.0, 0.0),
            BondedFFMode::Raff => (0.0, 0.0, 0.0, 0.0),
            BondedFFMode::Mmff => { fapos.fill(numtypes::VEC3D_ZERO); (self.relaxer.as_mut().expect("MolWorld::eval_forces_broad: MMFFsp3 needs setup_relax_mmff").eval_bonded(&apos[..natoms], fapos), 0.0, 0.0, 0.0) }
        };
        let mut enb = 0.0;
        let mut es = 0.0;
        if let Some(ref mut nb) = self.nonbonded {
            enb = nb.eval_broad(&mut fapos[0..natoms], &apos[0..natoms], bp);
        }
        if let (Some(ref surf), Some(ref nb)) = (&self.surface, &self.nonbonded) {
            let plqs = surf_plqs(surf, nb);
            es = surf.eval_all_clamped(&apos[0..natoms], &plqs[0..natoms], &mut fapos[0..natoms], 100.0);
        }
        (eb, ea, ed, ei, enb, es)
    }

    fn eval_forces_pn(&mut self) -> (f64, f64, f64, f64, f64, f64) {
        let n = self.natoms(); self.dyn_atoms.fapos.as_mut_slice().fill(numtypes::VEC3D_ZERO); let (eb, e) = self.eval_hbond(); let mut es = 0.0;
        if let (Some(surf), Some(nb)) = (&self.surface, &self.nonbonded) { let plqs = surf_plqs(surf, nb); es = surf.eval_all_clamped(&self.dyn_atoms.atoms.apos.as_slice()[..n], &plqs[..n], &mut self.dyn_atoms.fapos.as_mut_slice()[..n], 100.0); }
        (eb, 0.0, 0.0, 0.0, e.total(), es)
    }

    /// Single atom MD step. Returns (v·f, v·v, f·f) for convergence/instability checks.
    #[inline(always)]
    pub fn move_atom_md(&mut self, i: usize, dt: f64, flim: f64, cdamp: f64) -> (f64, f64, f64) {
        assert!(self.pn.is_none(), "MolWorld::move_atom_md: explicit dynamics with the hydrogen-bond model is not implemented (its sites would not move), use relax or relax_step");
        match self.bonded_mode {
            BondedFFMode::Uff => self.dyn_atoms.move_atom_md(i, dt, flim, cdamp),
            BondedFFMode::RigidSp3 => {
                let apos = self.dyn_atoms.atoms.apos.as_mut_slice();
                let fapos = self.dyn_atoms.fapos.as_slice();
                let vapos = self.dyn_atoms.vapos.as_mut_slice();
                let neigh_bs = self.dyn_atoms.atoms.neigh_bs.as_slice();
                self.rigid_sp3.move_atom_md(i, apos, fapos, vapos, &self.uff, neigh_bs, dt, flim, cdamp)
            }
            BondedFFMode::Raff => (0.0, 0.0, 0.0),  // RAFF integration done externally
            BondedFFMode::Mmff => panic!("MolWorld::move_atom_md: explicit dynamics of MMFFsp3 is not implemented (pi vectors would not move), use relax or relax_step"),
        }
    }

    /// Apply a cached Galerkin coarse displacement from the forces currently in `dyn_atoms.fapos`.
    /// Call `eval_forces` explicitly first; this method performs no hidden full-force evaluation.
    pub fn apply_coarse_force_step(&mut self, level: &GalerkinLevel, free_mask: &[bool], scale: f64) -> (f64, f64) {
        assert_eq!(level.n_dof, self.natoms()*3, "MolWorld::apply_coarse_force_step: level.n_dof={} != natoms*3={}", level.n_dof, self.natoms()*3);
        let force = self.dyn_atoms.fapos.as_slice().to_vec();
        let out = level.apply_force_step(self.dyn_atoms.atoms.apos.as_mut_slice(), &force, free_mask, scale);
        self.dyn_atoms.clean_velocity();
        out
    }

    /// Run MD for niter steps or until force convergence.
    pub fn run_md(&mut self, niter: i32, dt: f64, fconv: f64, flim: f64, damping: f64) -> i32 {
        let f2conv = fconv * fconv;
        let cdamp = { let c = 1.0 - damping; if c < 0.0 { 0.0 } else { c } };
        for itr in 0..niter {
            let (eb, ea, ed, ei, enb, es) = self.eval_forces();
            let _etot = eb + ea + ed + ei + enb + es;
            let mut ff = 0.0;
            let mut vv = 0.0;
            let mut vf = 0.0;
            for ia in 0..self.natoms() {
                let (ff_, vv_, vf_) = self.move_atom_md(ia, dt, flim, cdamp);
                ff += ff_;
                vv += vv_;
                vf += vf_;
            }
            if ff < 0.0 {
                self.dyn_atoms.clean_velocity();
            }
            if vf < f2conv {
                return itr + 1;
            }
        }
        niter
    }

    // === Topology setup wrappers ===
    pub fn set_dummy_params(&mut self) { self.uff.set_dummy_params(self.dyn_atoms.apos()); }
    /// Assign real UFF parameters from loaded Params + assigned UFF atom types.
    /// Replaces set_dummy_params for physical simulations.
    pub fn setup_uff_params(&mut self, params: &moltopo::params::Params, types: &[String]) {
        self.uff.setup_params(params, types, self.dyn_atoms.neighs());
    }
    pub fn make_neigh_bs(&mut self) { self.dyn_atoms.atoms.make_neigh_bs(self.uff.bon_atoms.as_slice()); }
    pub fn bake_angle_neighs(&mut self) { self.uff.bake_angle_neighs(self.dyn_atoms.neighs()); }
    pub fn bake_dihedral_neighs(&mut self) { self.uff.bake_dihedral_neighs(self.dyn_atoms.neighs()); }
    pub fn bake_inversion_neighs(&mut self) { self.uff.bake_inversion_neighs(self.dyn_atoms.neighs()); }
    pub fn map_atom_interactions(&mut self) { self.uff.map_atom_interactions(); }
    pub fn update_hneigh(&mut self) { self.uff.update_hneigh(self.dyn_atoms.apos(), self.dyn_atoms.neighs()); }

    // === Convenience: attach surface ===
    pub fn setup_nacl_surface(&mut self, a: f64, z0: f64, beta_charge: f64, beta_morse_ratio: f64, q_amp: f64, plq_amp: f64) {
        self.surface = Some(surfff::setup_nacl_surface(a, z0, beta_charge, beta_morse_ratio, q_amp, plq_amp));
    }
    /// Rigid surface with a fitted folded potential (`data/surfaces/*.dat`), top layer of ions at `z_top`. Needs `nonbonded` with its `reqs`, and makes the coefficients of atoms anew; call again after `reqs` change. On an error the world stays without a surface.
    pub fn load_surface(&mut self, path: &std::path::Path, z_top: f64) -> Result<(), String> {
        self.surface = None; let s = SurfaceFolded::load(path, z_top)?; let nb = self.nonbonded.as_mut().expect("MolWorld::load_surface: a surface needs `nonbonded`, which holds parameters of atoms");
        nb.make_plqs_morse(s.morse_alpha.expect("MolWorld::load_surface: table without morse_alpha"));
        for (i, c) in nb.plqs.as_slice().iter().enumerate() { let (f, x) = s.weakest_push(*c); if !(f > 0.0) { return Err(format!("MolWorld::load_surface: atom {i} with R, sqrt(E), Q, H = {:?} would sink into the surface: force {f:.3} eV/Å at ({:.2}, {:.2}), {:.2} Å above the top layer. The potential is not made for such an atom", nb.reqs.as_slice()[i], x.x, x.y, s.zmin - z_top)); } }
        self.surface = Some(s); Ok(())
    }
}
/// Coefficients of atoms, only if they were made for this kind of surface.
#[track_caller] pub(crate) fn surf_plqs<'a>(surf: &SurfaceFolded, nb: &'a NonBondedFF) -> &'a [[f64; 4]] {
    assert!(surf.morse_alpha == nb.morse_alpha, "MolWorld: coefficients of atoms were made for another surface: Morse exponent {:?}, surface {:?}. Call load_surface after changing nonbonded, or nonbonded.make_plqs for setup_nacl_surface", nb.morse_alpha, surf.morse_alpha); nb.plqs.as_slice()
}
