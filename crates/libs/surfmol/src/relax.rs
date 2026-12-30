//! Relaxation of `MolWorld` with large time steps (`molff::stiff_relax`), for UFF, MMFFsp3 and ports, with non-bonded forces and a surface.
//! `setup_relax_*` once, then `relax` or `relax_step` as often as needed; nothing is allocated in steps. The solver keeps copies of the parameters, so after any change of
//! parameters, topology, `nonbonded` or `surface` call the setup again. Positions belong to `dyn_atoms`: the solver takes them from there and writes them back.
use crate::mol_world::{BondedFFMode, MolWorld};
use moltopo::params::Params;
use molff::mmffsp3::MmffSp3;
use molff::raff::{RaffState, RaffTopology};
use molff::stiff_relax::{PairFF, RelaxOut, SiteFF, Status, StiffCfg, StiffFF, StiffRelax};
use molff::stiff_terms::{PortStiff, UffStiff};
use molff::pn::{PnEnergy, PnParams, PnSystem};
use moltopo::{assign_pn::{assign_pn_types, PnExtrapolated}, assign_uff::assign_uff_types};
use numtypes::{Vec3d, VEC3D_ZERO};
use surfff::{SurfaceFolded, SurfaceScratch};

/// Surface as a stiff wall, without force clamping.
#[derive(Clone)] struct SurfSite { surf: SurfaceFolded, plqs: Vec<[f64; 4]>, scratch: SurfaceScratch }
impl SiteFF for SurfSite { fn boxed_clone(&self) -> Box<dyn SiteFF> { Box::new(self.clone()) } fn eval(&mut self, i: usize, x: Vec3d) -> (f64, Vec3d, f64) { self.surf.eval_atom_zz(x, self.plqs[i], &mut self.scratch) } }

pub type Relaxer = StiffRelax<Box<dyn StiffFF>>;
const MASS: f64 = 12.0; // [amu] of every atom: equal masses are best for relaxation, the minimum does not depend on them
const K_TORS: f64 = 1.0; // [eV/rad²] torsions around a bond stiffer than this are solved implicitly, the rest goes with the non-bonded forces

impl MolWorld {
    /// UFF with the parameters now in `uff`.
    pub fn setup_relax_uff(&mut self, cfg: StiffCfg) { let ff = UffStiff::new(self.uff.clone(), self.dyn_atoms.neighs(), self.dyn_atoms.neigh_bs(), K_TORS); self.setup_relax(BondedFFMode::Uff, Box::new(ff), &[], cfg); }
    /// MMFFsp3. `par`: tables with its columns, see `load_mmff_params`.
    pub fn setup_relax_mmff(&mut self, el: &[String], par: &Params, cfg: StiffCfg) { let (ff, pi) = MmffSp3::new(el, self.dyn_atoms.apos(), self.dyn_atoms.neighs(), par); self.setup_relax(BondedFFMode::Mmff, Box::new(ff), &pi, cfg); }
    /// Rigid atoms with ports; their non-bonded parameters `topo.nb_params` are not used, but those in `nonbonded`.
    pub fn setup_relax_ports(&mut self, topo: RaffTopology, state: RaffState, cfg: StiffCfg) { self.setup_relax(BondedFFMode::Raff, Box::new(PortStiff::new(topo, state)), &[], cfg); }
    /// Any bonded forcefield; `u`: starting values of its unit vectors.
    pub fn setup_relax(&mut self, mode: BondedFFMode, ff: Box<dyn StiffFF>, u: &[Vec3d], cfg: StiffCfg) { self.setup_relax_with(mode, ff, u, None, cfg) }
    /// UFF or MMFFsp3 with the hydrogen-bond model of P. Nicolini (`molff::pn`) as the whole non-bonded interaction, instead of Lennard-Jones + Coulomb of `nonbonded`. Then `relax`, `relax_step`, `relax_replicas*`, `set_fixed` as usual.
    /// Its dummy sites are particles of the solver on springs, behind the atoms; `dyn_atoms`, `ext` and the surface see only atoms, `relax_sites` returns the sites.
    /// `types`: of the correction (O1, H7, ..), None: by `assign_pn_types`, then the atoms typed by extrapolation are returned; atoms without a type are an error. `q`: charges [e], point charges as in the fit. `at`: `load_mmff_params`; `pnp`: data/hbond_pn/EpairTypes.dat.
    /// UFF takes the parameters now in `uff`. `nonbonded` is not used for atoms among each other, only for coefficients of a surface.
    pub fn setup_relax_hbond(&mut self, mode: BondedFFMode, el: &[String], types: Option<&[String]>, q: &[f64], at: &Params, pnp: &PnParams, cfg: StiffCfg) -> Result<Vec<PnExtrapolated>, String> {
        let n = self.natoms(); assert!(el.len() == n && q.len() == n && types.map_or(true, |t| t.len() == n), "MolWorld::setup_relax_hbond: {n} atoms, {} elements, {} charges, {:?} types", el.len(), q.len(), types.map(|t| t.len()));
        let (ng, nbs) = (&self.dyn_atoms.neighs()[..n], &self.dyn_atoms.neigh_bs()[..n]); let (ty, extra) = match types { Some(t) => (t.to_vec(), Vec::new()), None => { let g: Vec<[i32; 4]> = ng.iter().map(|q| q.as_array()).collect(); assign_pn_types(el, &g, &assign_uff_types(el, &g))? } };
        let bonds: Vec<[i32; 2]> = self.uff.bon_atoms.as_slice().iter().map(|b| [b[0], b[1]]).collect(); let pn = PnSystem::build(&ty, q, &bonds, at, pnp); let x = &self.dyn_atoms.apos()[..n];
        let (ff, u): (Box<dyn StiffFF>, Vec<Vec3d>) = match mode {
            BondedFFMode::Uff => { let f = UffStiff::new_pn(&self.uff, ng, nbs, K_TORS, &pn, &ty, at); let mut u = vec![VEC3D_ZERO; f.nnodes() - n]; f.init_units(x, &mut u); (Box::new(f), u) }
            BondedFFMode::Mmff => { let (f, u) = MmffSp3::new_pn(el, &ty, x, ng, at, &pn); (Box::new(f), u) }
            m => return Err(format!("MolWorld::setup_relax_hbond: {m:?} has no springs for the sites, only Uff and Mmff have")) };
        self.setup_relax_with(mode, ff, &u, Some(pn), cfg); Ok(extra)
    }
    /// Sites of the hydrogen-bond model where the solver has them; empty without it.
    pub fn relax_sites(&self) -> &[Vec3d] { match (&self.relaxer, &self.pn) { (Some(s), Some(p)) => &s.x[p.0.nreal..p.0.reqs.len()], _ => &[] } }
    /// Bonded energy (with springs of the sites) and terms of the hydrogen-bond model at `dyn_atoms`, forces are added to them. The non-bonded part does not go through the solver: `PnSystem::eval_particles`. Sites are where the solver has them; if somebody else moved the atoms, at their ideal positions.
    pub fn eval_hbond(&mut self) -> (f64, PnEnergy) {
        let n = self.natoms(); let (p, w) = self.pn.as_mut().expect("MolWorld::eval_hbond: call setup_relax_hbond first"); let s = self.relaxer.as_mut().expect("MolWorld::eval_hbond: no relaxer"); let m = p.reqs.len(); let apos = &self.dyn_atoms.atoms.apos.as_slice()[..n]; let f = &mut self.dyn_atoms.fapos.as_mut_slice()[..n];
        if s.x[..n] != *apos { s.set_atoms(apos); } let eb = s.eval_bonded(apos, f); w.x.copy_from_slice(&s.x[..m]); w.f.fill(VEC3D_ZERO); let e = p.eval_particles(&w.x, &mut w.f); for (f, g) in f.iter_mut().zip(&w.f) { f.add(*g); } (eb, e)
    }
    fn setup_relax_with(&mut self, mode: BondedFFMode, ff: Box<dyn StiffFF>, u: &[Vec3d], pn: Option<PnSystem>, cfg: StiffCfg) {
        let n = self.natoms(); let rc = self.nonbonded.as_ref().map(|nb| nb.rcut2.sqrt()).filter(|&rc| rc < 1e100).unwrap_or(f64::INFINITY); let nb = match &pn { Some(p) => Some(PairFF::new_pn(p, f64::INFINITY)), None => self.nonbonded.as_ref().map(|nb| PairFF::new(nb, rc)) }; // the fit has no cutoff of Coulomb and Morse
        let mut x = self.dyn_atoms.apos()[..n].to_vec(); x.extend_from_slice(u); let m = n + ff.nsites(); let mut s = StiffRelax::new(ff, nb, &x, &vec![MASS; m], cfg); self.pn = pn.map(|p| { let w = p.scratch(); (p, w) });
        if let Some(surf) = &self.surface { let nb = self.nonbonded.as_ref().expect("MolWorld::setup_relax: a surface needs `nonbonded`, which holds its coefficients plqs"); let plqs = crate::mol_world::surf_plqs(surf, nb)[..n].to_vec(); assert!(plqs.iter().any(|p| p[0] != 0.0), "MolWorld::setup_relax: plqs are all zero, call nonbonded.make_plqs"); s.site = Some(Box::new(SurfSite { scratch: SurfaceScratch::new(surf), surf: surf.clone(), plqs })); }
        self.bonded_mode = mode; self.relaxer = Some(s); self.relax_pool.clear();
        #[cfg(feature = "opencl")] { self.relax_gpu = None; } // it has the old parameters
    }
    /// One large step. `ext`: additional soft forces on atoms (tip, mouse): adds forces, returns energy.
    pub fn relax_step(&mut self, ext: &mut impl FnMut(&[Vec3d], &mut [Vec3d]) -> f64) -> Status {
        let n = self.natoms(); let s = self.relaxer.as_mut().expect("MolWorld::relax_step: call setup_relax_uff, _mmff or _ports first");
        assert!((self.pn.is_some() || s.nb.is_some() == self.nonbonded.is_some()) && s.site.is_some() == self.surface.is_some(), "MolWorld::relax_step: nonbonded or surface switched on or off after setup_relax: solver {} {}, world {} {}", s.nb.is_some(), s.site.is_some(), self.nonbonded.is_some(), self.surface.is_some());
        if s.x[..n] != self.dyn_atoms.apos()[..n] { s.set_atoms(&self.dyn_atoms.apos()[..n]); } // somebody else moved the atoms
        let st = s.step(ext); self.dyn_atoms.apos_mut()[..n].copy_from_slice(&s.x[..n]); for (i, f) in self.dyn_atoms.fapos_mut()[..n].iter_mut().enumerate() { *f = s.fs[i] + s.fh[i]; } st
    }
    /// Steps until the largest force is below `fconv` [eV/Å]; check `converged`. Velocities of `dyn_atoms` are zero at the end.
    pub fn relax(&mut self, fconv: f64, nmax: usize, ext: &mut impl FnMut(&[Vec3d], &mut [Vec3d]) -> f64) -> Status {
        assert!(nmax > 0, "MolWorld::relax: nmax=0"); let mut st = self.relax_step(ext); for _ in 1..nmax { if st.fmax < fconv { break; } st = self.relax_step(ext); } st.converged = st.fmax < fconv; self.dyn_atoms.clean_velocity();
        let nc = self.relaxer.as_ref().unwrap().nb.as_ref().map_or(0, |p| p.n_core); if nc > 0 { eprintln!("MolWorld::relax: {nc} pairs of atoms still overlap (r < 0.6 R0, with the hydrogen-bond model r < 0.5 Å), result is not a minimum of the real potential: E {:.6} fmax {:.2e}", st.e, st.fmax); st.converged = false; } st
    }
    /// Prepare `relax_replicas_cpu` with `nt` threads (0: all of the machine): one copy of `relaxer` per thread, as it is now, with fixed atoms and settings; call it again after any change of them.
    pub fn setup_relax_cpu(&mut self, nt: usize) {
        let s = self.relaxer.as_ref().expect("MolWorld::setup_relax_cpu: call setup_relax_uff, _mmff or _ports first"); let nt = if nt > 0 { nt } else { std::thread::available_parallelism().expect("MolWorld::setup_relax_cpu: number of processors").get() };
        self.relax_pool = vec![s.clone(); nt]; for s in &mut self.relax_pool { if let Some(p) = &mut s.nb { p.reserve(); } }
    }
    /// Relax replicas `apos[r*natoms + i]` in place on CPU threads until max|F| < `fconv` [eV/Å] or `nmax` steps; one result per replica in `out`, check `converged`. `dyn_atoms` are not used. The same as `relax_replicas` on the GPU, in double precision.
    pub fn relax_replicas_cpu(&mut self, apos: &mut [Vec3d], fconv: f64, nmax: usize, out: &mut [RelaxOut]) {
        let na = self.natoms(); assert!(!self.relax_pool.is_empty(), "MolWorld::relax_replicas_cpu: call setup_relax_cpu first"); assert!(apos.len() == out.len() * na && nmax > 0, "MolWorld::relax_replicas_cpu: {} positions, {} results, {na} atoms, nmax={nmax}", apos.len(), out.len());
        let jobs = std::sync::Mutex::new(apos.chunks_exact_mut(na).zip(out)); let jobs = &jobs; // each thread takes the next replica when it is done with the last one, as lanes of the GPU
        std::thread::scope(|t| for s in &mut self.relax_pool { t.spawn(move || loop {
            let Some((x, o)) = jobs.lock().unwrap().next() else { break }; s.set_atoms(x); let c = s.count; let st = s.relax(fconv, nmax, &mut |_, _| 0.0); x.copy_from_slice(&s.x[..na]); let nc = s.nb.as_ref().map_or(0, |p| p.n_core);
            *o = RelaxOut { e: st.e, fmax: st.fmax, steps: s.count.outer - c.outer, n_gn: s.count.factor - c.factor, converged: st.converged && nc == 0, n_core: nc, error: None };
        }); });
    }
}

/// GPU version of `relaxer` for many replicas.
#[cfg(feature = "opencl")] pub struct RelaxGpu { pub ocl: oclff::StiffOcl, x: Vec<Vec3d>, y: Vec<Vec3d> }
#[cfg(feature = "opencl")]
impl MolWorld {
    /// Prepare the GPU for up to `nrep` replicas (geometries) of this system per call. Takes forcefield, non-bonded parameters, surface, fixed atoms and settings from `relaxer` as they are now, so call it after `setup_relax_*`, and again after any change of them.
    pub fn setup_relax_gpu(&mut self, nrep: usize) {
        let s = self.relaxer.as_ref().expect("MolWorld::setup_relax_gpu: call setup_relax_uff, _mmff or _ports first"); let surf = self.surface.as_ref().map(|f| (f, crate::mol_world::surf_plqs(f, self.nonbonded.as_ref().expect("MolWorld::setup_relax_gpu: a surface needs `nonbonded`"))));
        let ocl = oclff::StiffOcl::new(s, surf, nrep).unwrap_or_else(|e| panic!("MolWorld::setup_relax_gpu: {nrep} replicas of {} atoms: {e}", self.natoms())); let z = vec![numtypes::VEC3D_ZERO; nrep * ocl.n]; self.relax_gpu = Some(RelaxGpu { ocl, x: z.clone(), y: z });
    }
    /// Relax replicas `apos[r*natoms + i]` in place until max|F| < `fconv` [eV/Å] (single precision: 1e-3 is safe) or `nmax` steps; one result per replica in `out`, check `converged` and `error`. `dyn_atoms` are not used. Efficient for thousands of replicas.
    pub fn relax_replicas(&mut self, apos: &mut [Vec3d], fconv: f64, nmax: usize, out: &mut [RelaxOut]) {
        let na = self.natoms(); let g = self.relax_gpu.as_mut().expect("MolWorld::relax_replicas: call setup_relax_gpu first"); let ff = &self.relaxer.as_ref().unwrap().ff; let (n, m) = (g.ocl.n, out.len()); assert!(apos.len() == m * na && m > 0 && m <= g.ocl.nrep, "MolWorld::relax_replicas: {} positions, {m} results, {na} atoms, prepared for {} replicas", apos.len(), g.ocl.nrep);
        for (x, a) in g.x.chunks_exact_mut(n).zip(apos.chunks_exact(na)) { x[..na].copy_from_slice(a); ff.init_units(a, &mut x[na..]); }
        g.ocl.relax(&g.x[..m * n], fconv, nmax, &mut g.y[..m * n], out).unwrap_or_else(|e| panic!("MolWorld::relax_replicas: {m} replicas: {e}")); for (y, a) in g.y.chunks_exact(n).zip(apos.chunks_exact_mut(na)) { a.copy_from_slice(&y[..na]); }
    }
}

/// Tables for `setup_relax_mmff` from the data directory.
pub fn load_mmff_params(dir: &std::path::Path) -> Params { let mut p = Params::new(); p.load_atom_types(dir.join("AtomTypes_MMFFsp3.dat")); p.load_bond_types(dir.join("BondTypes.dat")); p }
