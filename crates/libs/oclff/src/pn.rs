//! Hydrogen-bond correction (PN) for many replicas of one system on the GPU; CPU reference `molff::pn::PnSystem`. Replicas share topology and parameters, only positions differ.
//! Kernels are verbatim copies from FireCore: opencl/{EpairSR,relax_nonbond_pn,relax_epair}.cl; launched as FireCore pyBall/OCL/MolecularDynamics.py:run_getNonBondPN_split.
//!   1. `getNonBondReal_ex2` atom-atom: Morse + Coulomb + H2; overwrites forces, zeroes rows of sites
//!   2. `addEpairPN_ex2`     site-atom: SR3; adds, so it must run after 1 (in-order queue)
//! No periodic images: the programs are built with PN_NO_PBC, where the kernels ignore nPBC and lvecs, so no argument for a cell is offered here.
//! All OpenCL objects and host arrays are made in `new`.
use molff::pn::{PnSystem, EXCL_MAX};
use numtypes::Vec3d;
use ocl::{prm::{Float4, Int4}, Buffer, Kernel, ProQue, Program};

const SRC_SR: &str = include_str!("../../../../opencl/EpairSR.cl");
const SRC_NB: &str = include_str!("../../../../opencl/relax_nonbond_pn.cl");
const SRC_EP: &str = include_str!("../../../../opencl/relax_epair.cl");
const OPTS: [&str; 3] = ["-DSR_EVAL=getSR3_EF", "-DSR_MIX_SR3", "-DPN_NO_PBC"];
const W: usize = 32; // workgroup = PN_TILE_WIDTH of the kernels
const SRC_ST: &str = include_str!("../../../../opencl/pn_sites.cl"); // sites from atoms and their forces back to atoms, for `forces_atoms`; molff::pn::sites on the GPU
pub const SITE_REFS: usize = 8; // most sites one atom takes part in, as host or as one of the atoms that give the direction (MAXS of pn_sites.cl)

pub struct PnOcl {
    pq: ProQue, ks: Vec<(Kernel, usize)>, bx: Buffer<Float4>, bf: Buffer<Float4>, hx: Vec<Float4>, hf: Vec<Float4>, // ks: kernels in order of execution and their global size in x; the second one only if the system has sites
    sk: Option<[(Kernel, usize); 2]>, // placeSites, projectSites; only if the system defines its sites (`PnSystem::build`)
    pub n: usize, pub nreal: usize, pub nrep: usize, pub bytes: usize, // particles and atoms of one replica; most replicas per call; device memory
}

impl PnOcl {
    /// `nrep`: most replicas per call. Device memory 128 B per particle and replica, host 32 B.
    pub fn new(s: &PnSystem, nrep: usize) -> ocl::Result<Self> {
        let (n, nr, c) = (s.reqs.len(), s.nreal, &s.cfg); assert!(nr > 0 && nr <= n && nrep > 0, "PnOcl::new: {nr} atoms of {n} particles, {nrep} replicas"); assert!(s.sr.len() == n && s.excl.len() == n * EXCL_MAX, "PnOcl::new: {n} particles, {} rows of sr, {} exclusions", s.sr.len(), s.excl.len());
        assert!(nrep.checked_mul(n * EXCL_MAX).is_some_and(|m| m < i32::MAX as usize), "PnOcl::new: {nrep} replicas of {n} particles: indices of exclusions overflow i32"); assert!(c.sr_cut > 0.0 && c.alpha > 0.0 && c.rdamp >= 0.0 && c.s_epairs.is_finite(), "PnOcl::new: settings out of range: {c:?}");
        let pq = crate::nvidia_proque_opt(format!("{SRC_SR}\n{SRC_NB}"), &OPTS)?; let q = pq.queue().clone(); let nt = n * nrep;
        let mut pb = Program::builder(); pb.src(format!("{SRC_SR}\n{SRC_EP}")).devices(pq.device()).cmplr_opt("-cl-std=CL1.2"); for o in OPTS { pb.cmplr_opt(o); } let pe = pb.build(pq.context())?; // same context, so both kernels use the same buffers
        fn mk<T: ocl::OclPrm>(q: &ocl::Queue, n: usize) -> ocl::Result<Buffer<T>> { Buffer::builder().queue(q.clone()).len(n).build() }
        let (bx, bf, bq, bs, be, bl) = (mk::<Float4>(&q, nt)?, mk::<Float4>(&q, nt)?, mk::<Float4>(&q, nt)?, mk::<Float4>(&q, nt)?, mk::<i32>(&q, nt * EXCL_MAX)?, mk::<Float4>(&q, 3 * nrep)?);
        let f4 = |v: &[[f64; 4]]| -> Vec<Float4> { v.iter().map(|a| Float4::new(a[0] as f32, a[1] as f32, a[2] as f32, a[3] as f32)).collect() }; let (hq, hs) = (f4(&s.reqs), f4(&s.sr));
        for r in 0..nrep { bq.cmd().write(&hq).offset(r * n).enq()?; bs.cmd().write(&hs).offset(r * n).enq()?; be.cmd().write(&s.excl).offset(r * n * EXCL_MAX).enq()?; } // the kernels want the parameters repeated for each replica
        let up = |m: usize| m.div_ceil(W) * W; let (nd, gff, isr) = (Int4::new(n as i32, 0, 0, 0), Float4::new(c.rdamp as f32, c.alpha as f32, 0.0, 0.0), (1.0 / (c.sr_cut * c.sr_cut)) as f32);
        let (gr, gs) = (up(n), up(nr) + up(n - nr)); let common = |name: &str, gx: usize| { let mut k = Kernel::builder(); k.name(name).queue(q.clone()).global_work_size([gx, nrep]).local_work_size([W, 1]).arg(nd).arg(&bx).arg(&bf).arg(&bq).arg(&be).arg(&bl).arg(Int4::zero()).arg(gff).arg(nr as i32); k };
        let mut ks = vec![(common("getNonBondReal_ex2", gr).program(pq.program()).build()?, gr)]; if n > nr { ks.push((common("addEpairPN_ex2", gs).program(&pe).arg(&bs).arg(isr).arg(c.s_epairs as f32).build()?, gs)); }
        let sk = if s.sites.is_empty() { None } else { let ns = n - nr; assert!(s.sites.len() == ns, "PnOcl::new: {} definitions of sites for {ns} sites", s.sites.len()); use molff::pn::SiteKind::*;
            let hat: Vec<Int4> = s.sites.iter().map(|t| Int4::new(t.at[0], t.at[1], t.at[2], t.at[3])).collect(); let hsp: Vec<Float4> = s.sites.iter().map(|t| Float4::new(match t.kind { Axial => 0.0, Tetra => 1.0, Planar => 2.0, Pyramid => 3.0, Carbonyl => 4.0 }, t.sign as f32, 0.0, 0.0)).collect();
            let mut hal = vec![-1i32; nr * SITE_REFS]; for (k, t) in s.sites.iter().enumerate() { for (r, &a) in t.at.iter().enumerate().filter(|(_, &a)| a >= 0) { assert!((a as usize) < nr, "PnOcl::new: site {k} {t:?} refers to atom {a} of {nr}"); let row = &mut hal[a as usize * SITE_REFS..][..SITE_REFS];
                let o = row.iter().position(|&v| v < 0).unwrap_or_else(|| panic!("PnOcl::new: atom {a} takes part in more than {SITE_REFS} sites (site {k} {t:?}); raise SITE_REFS")); row[o] = (4 * k + r) as i32; } }
            let (bat, bsp, bal) = (mk::<Int4>(&q, ns)?, mk::<Float4>(&q, ns)?, mk::<i32>(&q, nr * SITE_REFS)?); bat.cmd().write(&hat).enq()?; bsp.cmd().write(&hsp).enq()?; bal.cmd().write(&hal).enq()?;
            let ps = Program::builder().src(SRC_ST).devices(pq.device()).cmplr_opt("-cl-std=CL1.2").cmplr_opt(format!("-DMAXS={SITE_REFS}")).build(pq.context())?; let l = c.l_epair as f32;
            let kp = Kernel::builder().program(&ps).name("placeSites").queue(q.clone()).global_work_size([up(ns), nrep]).local_work_size([W, 1]).arg(n as i32).arg(nr as i32).arg(ns as i32).arg(l).arg(&bx).arg(&bat).arg(&bsp).build()?;
            let kj = Kernel::builder().program(&ps).name("projectSites").queue(q.clone()).global_work_size([up(nr), nrep]).local_work_size([W, 1]).arg(n as i32).arg(nr as i32).arg(l).arg(&bx).arg(&bf).arg(&bat).arg(&bsp).arg(&bal).build()?;
            Some([(kp, up(ns)), (kj, up(nr))]) };
        Ok(Self { ks, sk, bx, bf, hx: vec![Float4::zero(); nt], hf: vec![Float4::zero(); nt], n, nreal: nr, nrep, bytes: nt * (4 * 16 + 4 * EXCL_MAX) + 48 * nrep, pq })
    }
    /// Positions of atoms only, `x[r*nreal + i]`, of m <= `nrep` replicas: sites are placed on the GPU and their forces given to the atoms (`opencl/pn_sites.cl`), as `PnSystem::eval` does.
    /// Writes (not adds) forces on atoms into `f` and the total energy [eV] of each replica into `e`.
    pub fn forces_atoms(&mut self, x: &[Vec3d], f: &mut [Vec3d], e: &mut [f64]) -> ocl::Result<()> {
        let (n, nr) = (self.n, self.nreal); let m = x.len() / nr; assert!(m > 0 && m <= self.nrep && x.len() == m * nr && f.len() == x.len() && e.len() == m, "PnOcl::forces_atoms: {} positions, {} forces, {} energies for up to {} replicas of {nr} atoms", x.len(), f.len(), e.len(), self.nrep);
        assert!(self.sk.is_some() || n == nr, "PnOcl::forces_atoms: the system has {} sites but no definitions of them (made by PnSystem::from_parts); place them yourself and use `forces`", n - nr);
        for (h, p) in self.hx.chunks_exact_mut(n).zip(x.chunks_exact(nr)) { for (h, p) in h.iter_mut().zip(p) { *h = Float4::new(p.x as f32, p.y as f32, p.z as f32, 0.0); } } self.bx.cmd().write(&self.hx[..m * n]).enq()?;
        if let Some([(k, gx), _]) = &self.sk { unsafe { k.cmd().global_work_size([*gx, m]).enq()?; } }
        for (k, gx) in &self.ks { unsafe { k.cmd().global_work_size([*gx, m]).enq()?; } }
        if let Some([_, (k, gx)]) = &self.sk { unsafe { k.cmd().global_work_size([*gx, m]).enq()?; } }
        self.bf.cmd().read(&mut self.hf[..m * n]).enq()?;
        for r in 0..m { let mut s = 0.0; for i in 0..n { let p = self.hf[r * n + i]; assert!((0..4).all(|k| p[k].is_finite()), "PnOcl::forces_atoms: replica {r} particle {i} ({nr} atoms, then sites): force and energy {p:?}; two particles at the same point, a site whose direction is not defined, or positions not finite?");
            if i < nr { f[r * nr + i] = Vec3d::new(p[0] as f64, p[1] as f64, p[2] as f64); } s += p[3] as f64; } e[r] = s; }
        Ok(())
    }
    /// Seconds per call of each kernel alone for `m` replicas, at the positions of the last call of `forces` or `forces_atoms`: `reps` calls, then `finish`. Forces on the device are meaningless afterwards. For benchmarks.
    pub fn time_kernels(&mut self, m: usize, reps: usize) -> ocl::Result<Vec<(&'static str, f64)>> {
        assert!(m > 0 && m <= self.nrep && reps > 0, "PnOcl::time_kernels: {m} replicas of up to {}, {reps} calls", self.nrep); let q = self.pq.queue().clone(); let mut out = Vec::with_capacity(4);
        let mut run = |name: &'static str, k: &Kernel, gx: usize| -> ocl::Result<()> { q.finish()?; let t = std::time::Instant::now(); for _ in 0..reps { unsafe { k.cmd().global_work_size([gx, m]).enq()?; } } q.finish()?; out.push((name, t.elapsed().as_secs_f64() / reps as f64)); Ok(()) };
        if let Some([(k, gx), _]) = &self.sk { run("place sites", k, *gx)?; } run("atom-atom", &self.ks[0].0, self.ks[0].1)?; if let Some((k, gx)) = self.ks.get(1) { run("site-atom", k, *gx)?; } if let Some([_, (k, gx)]) = &self.sk { run("forces to atoms", k, *gx)?; }
        Ok(out)
    }
    pub fn device(&self) -> String { self.pq.device().name().expect("PnOcl::device") }
    /// Positions of all particles, atoms then sites, of m <= `nrep` replicas, `x[r*n + i]`; writes (not adds) forces on them into `f` and the total energy [eV] of each replica into `e`.
    pub fn forces(&mut self, x: &[Vec3d], f: &mut [Vec3d], e: &mut [f64]) -> ocl::Result<()> {
        let n = self.n; let m = x.len() / n; assert!(m > 0 && m <= self.nrep && x.len() == m * n && f.len() == x.len() && e.len() == m, "PnOcl::forces: {} positions, {} forces, {} energies for up to {} replicas of {n} particles", x.len(), f.len(), e.len(), self.nrep);
        for (h, p) in self.hx.iter_mut().zip(x) { *h = Float4::new(p.x as f32, p.y as f32, p.z as f32, 0.0); } self.bx.cmd().write(&self.hx[..m * n]).enq()?;
        for (k, gx) in &self.ks { unsafe { k.cmd().global_work_size([*gx, m]).enq()?; } }
        self.bf.cmd().read(&mut self.hf[..m * n]).enq()?;
        for r in 0..m { let mut s = 0.0; for i in r * n..(r + 1) * n { let p = self.hf[i]; assert!((0..4).all(|k| p[k].is_finite()), "PnOcl::forces: replica {r} particle {} ({} atoms, then sites) at {:?}: force and energy {p:?}; two particles at the same point, or positions not finite?", i - r * n, self.nreal, x[i]); f[i] = Vec3d::new(p[0] as f64, p[1] as f64, p[2] as f64); s += p[3] as f64; } e[r] = s; } Ok(()) // .w is half of the energy of each pair the particle is in
    }
}
