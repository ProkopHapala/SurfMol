//! Relaxation of many replicas of one system on the GPU with large time steps; kernel opencl/stiff_relax.cl, CPU reference `molff::stiff_relax`.
//! Each work-item (lane) relaxes one replica and then takes the next one, so any number of replicas can be done, but it is efficient only for thousands; for one molecule use the CPU.
//! All buffers, host arrays and the kernel are made in `new`.
pub use molff::stiff_relax::RelaxOut;
use molff::stiff_relax::{Iter, Pre, StiffFF, StiffRelax};
use numtypes::Vec3d;
use ocl::{flags, prm::{Float2, Float4, Int4}, Buffer, Kernel, ProQue};
use surfff::SurfaceFolded;

const SRC: &str = include_str!("../../../../opencl/stiff_relax.cl");
pub const W: usize = 32; // lanes of a workgroup, their data are interleaved
const NSEC: usize = 14; // vectors per node, as in the kernel
const LANES_PER_CU: usize = 128; // throughput saturates here: notes/reports/2026-12-27_stiff_relax_rust.md

pub const PARTS: [&str; 6] = ["bonded", "factor", "solve", "contacts", "soft_pairs", "clear"];
pub struct StiffOcl {
    pq: ProQue, k: Kernel, kp: Option<Kernel>, b: Buffer<Float4>, si: Buffer<Int4>, xin: Buffer<Float4>, xout: Buffer<Float4>, of: Buffer<Float2>, oi: Buffer<Int4>, cnt: Buffer<i32>,
    hb: Vec<Float4>, hx: Vec<Float4>, hf: Vec<Float2>, hi: Vec<Int4>, hs: Vec<Int4>, // host copies: positions of lanes and replicas, results, states
    pub n: usize, pub nrep: usize, pub lanes: usize, pub bytes: usize, natoms: usize, pub niter: usize, // nodes; most replicas per call; lanes; device memory; iterations per launch, bounds its duration
}

impl StiffOcl {
    /// From a CPU solver: takes its forcefield, pair potential, masses, fixed atoms and settings; `n_inner: 1` is the fastest here. `surf`: the surface and coefficients of atoms, if the CPU solver has one. `nrep`: most replicas per call.
    pub fn new<B: StiffFF>(r: &StiffRelax<B>, surf: Option<(&SurfaceFolded, &[[f64; 4]])>, nrep: usize) -> ocl::Result<Self> { Self::build(r, surf, nrep, None, false) }
    /// `lanes`: replicas relaxed at once, default by the device. `prof`: also the kernel for `time_part`.
    pub fn build<B: StiffFF>(r: &StiffRelax<B>, surf: Option<(&SurfaceFolded, &[[f64; 4]])>, nrep: usize, lanes: Option<usize>, prof: bool) -> ocl::Result<Self> {
        assert_eq!(r.site.is_some(), surf.is_some(), "StiffOcl::new: CPU solver and GPU must have the same surface"); assert!(nrep > 0, "StiffOcl::new: nrep=0"); assert!(r.cfg.lin == (Pre::Factor, Iter::Cg), "StiffOcl::new: linear solver {:?} is only on the CPU", r.cfg.lin);
        let (n, na) = (r.ff.nnodes(), r.ff.natoms()); let mn = na + r.ff.nsites(); let pn = r.nb.as_ref().and_then(|p| p.pn()); assert!(r.nb.is_none() || pn.is_some() || mn == na, "StiffOcl::new: {} sites, but pairs are Lennard-Jones", mn - na); /* mn: nodes with mass, atoms and sites */ assert!(na < 32768 && nrep * n < i32::MAX as usize, "StiffOcl::new: {na} atoms, {nrep} replicas: indices overflow"); let mut t = r.ff.tables(); let c = &r.cfg;
        let [perm, ipos, cp, ri, tgt] = r.chol.pattern(); let maxcol = cp.windows(2).map(|w| w[1] - w[0]).max().unwrap().max(1) as usize; let nblk = r.chol.size().0; let maxc = 16 * na;
        t.ints("PERM", perm.iter().map(|&v| v as i32)); t.ints("IPOS", ipos.iter().map(|&v| v as i32)); t.ints("CP", cp.iter().map(|&v| v as i32)); t.ints("RIP", ri.iter().map(|&k| perm[k as usize] as i32)); t.ints("TGT", tgt.iter().map(|&v| v as i32));
        for (k, v) in [("W", W), ("NRE", na), ("NAT", mn), ("NN", n), ("NBLK", nblk), ("MAXCOL", maxcol), ("MAXC", maxc), ("N_INNER", c.n_inner), ("MAX_CG", c.max_cg), ("NB", if pn.is_some() { 2 } else { r.nb.is_some() as usize }), ("SURF", surf.is_some() as usize)] { t.def(k, v); }
        let mut fl = vec![("H0", c.h), ("H_MIN", c.h_min), ("H_MAX", c.h_max), ("H_INC", c.h_inc), ("H_DEC", c.h_dec), ("DAMP", c.damp), ("DMAX", c.dmax), ("TOL_INNER", c.tol_inner), ("TOL_CG", c.tol_cg)];
        let mut pt = vec![Float4::zero(); 1];
        if let Some(p) = &r.nb {
            assert!(p.contact == molff::stiff_relax::Contact::Full, "StiffOcl::new: only Contact::Full is implemented"); let [core, u0, u1, u2, rd] = p.consts(); fl.extend([("CORE", core), ("UC0", u0), ("UC1", u1), ("UC2", u2), ("R2DAMP", rd)]); if p.rcut.is_finite() { fl.push(("RCUT", p.rcut)); }
            pt = vec![Float4::zero(); na.div_ceil(8) * 8 * na]; for i in 0..na { for j in i + 1..na { if let Some([r0, e0, qq]) = p.pair(i, j) { assert!(r0 > 0.0, "StiffOcl::new: R0={r0} of atoms {i},{j}"); pt[(i / 8) * 8 * na + j * 8 + i % 8] = Float4::new(r0 as f32, e0 as f32, qq as f32, 0.0); } } }
        }
        if let Some((sr, alpha, cut)) = pn { // hydrogen-bond model: site-atom amplitudes in tiles of 8 sites, only for atoms that see any site
            let p = r.nb.as_ref().unwrap(); assert!(!p.rcut.is_finite(), "StiffOcl::new: finite cutoff {} with the hydrogen-bond model is only on the CPU", p.rcut); let [ca, cb] = p.pn_core(); fl.extend([("ALPHA", alpha), ("SRCUT", cut), ("PNCORE", molff::stiff_relax::PN_CORE), ("PNCA", ca), ("PNCB", cb)]);
            let mut pol: Vec<u32> = sr.iter().map(|s| s.i).collect(); pol.sort(); pol.dedup(); let ns = mn - na; let (mut h, mut ik) = (vec![0.0; ns.div_ceil(8) * 8 * pol.len()], vec![0.0; ns]); // R_epair of a site without pairs is not needed
            for s in sr { let (k, a) = (pol.binary_search(&s.i).unwrap(), s.j as usize - na); assert!(s.r0 > 0.0, "StiffOcl::new: R_epair={} of site {a}", s.r0); h[(a / 8) * 8 * pol.len() + k * 8 + a % 8] = s.h; ik[a] = 1.0 / s.r0; }
            t.def("N_POL", pol.len()); t.ints("POL", pol.iter().map(|&i| i as i32)); t.floats("SRH", h); t.floats("SRI", ik);
        }
        if let Some((s, q)) = surf {
            assert!(q.len() >= na && s.ntypes == 1, "StiffOcl::new: surface has coefficients for {} atoms of {na}, {} types", q.len(), s.ntypes); t.def("SNX", s.nx); t.def("SNY", s.ny); t.def("SNZ", s.nz); fl.push(("SURF_ZMIN", s.zmin.max(-1e30)));
            t.floats("LAT", [s.inv_ax, s.inv_ay, s.inv_bx, s.inv_by]); t.floats("KX", s.kx.iter().copied()); t.floats("KY", s.ky.iter().copied()); t.floats("KZ", s.kz.iter().zip(&s.z0).flat_map(|(&k, &z)| [k, z]));
            t.floats("SC", (0..na).flat_map(|i| (0..s.nx * s.ny * s.nz).map(move |c| s.coeffs_q[c] * q[i][2] + s.coeffs_p[c] * q[i][0] + s.coeffs_l[c] * q[i][1])));
        }
        if prof { t.def("PROF", 1); } let mut src = String::new(); for (k, v) in &t.defs { src += &format!("#define {k} {v}\n"); } for (k, v) in &fl { assert!(v.is_finite(), "StiffOcl::new: {k}={v}"); src += &format!("#define {k} {:?}f\n", *v as f32); } src += SRC;
        let pq = crate::nvidia_proque_opt(src, &["-cl-mad-enable", "-cl-single-precision-constant"])?; let q = pq.queue().clone(); use ocl::enums::DeviceInfo as D; let info = |i: D| -> ocl::Result<usize> { Ok(pq.device().info(i)?.to_string().parse().expect("StiffOcl::new: device info is not a number")) };
        let nl = lanes.unwrap_or(info(D::MaxComputeUnits)? * LANES_PER_CU).min(nrep).div_ceil(W) * W; let (nv, nh, nm) = (nl * NSEC * n, if t.defs.iter().any(|d| d.0 == "MODEL" && d.1 == 0) { nl * 4 * mn } else { 1 }, nl * 9 * nblk); let nc = if r.nb.is_some() { nl * maxc } else { 1 };
        let sizes = [16 * nv, 16 * nh, 4 * nm, 16 * nc, 16 * nrep * n]; let (big, loc) = (info(D::MaxMemAllocSize)?, info(D::LocalMemSize)?); assert!(sizes.iter().all(|&b| b <= big), "StiffOcl::new: {nl} lanes and {nrep} replicas need buffers of {sizes:?} bytes, device allows {big}"); assert!(maxcol * 9 * W * 4 <= loc, "StiffOcl::new: column of {maxcol} blocks does not fit local memory {loc} B");
        let ms: Vec<f32> = r.mass.iter().map(|&m| m as f32).collect(); let ti = if t.i.is_empty() { vec![0] } else { t.i }; let tf = if t.f.is_empty() { vec![0.0] } else { t.f };
        fn up<T: ocl::OclPrm>(q: &ocl::Queue, v: &[T]) -> ocl::Result<Buffer<T>> { Buffer::builder().queue(q.clone()).flags(flags::MEM_READ_ONLY | flags::MEM_COPY_HOST_PTR).len(v.len()).copy_host_slice(v).build() } fn mk<T: ocl::OclPrm>(q: &ocl::Queue, n: usize) -> ocl::Result<Buffer<T>> { Buffer::builder().queue(q.clone()).len(n).build() }
        let (b, a, h, ck, ci) = (mk::<Float4>(&q, nv)?, mk::<f32>(&q, nm)?, mk::<Float4>(&q, nh)?, mk::<Float4>(&q, nc)?, mk::<i32>(&q, nc)?); let (sc, si) = (mk::<Float4>(&q, 3 * nl)?, mk::<Int4>(&q, 2 * nl)?); let (bi, bf, bp, bm) = (up(&q, &ti)?, up(&q, &tf)?, up(&q, &pt)?, up(&q, &ms)?);
        let (xin, xout, of, oi, cnt) = (mk::<Float4>(&q, nrep * n)?, mk::<Float4>(&q, nrep * n)?, mk::<Float2>(&q, nrep)?, mk::<Int4>(&q, nrep)?, mk::<i32>(&q, 2)?);
        let common = |name: &str| { let mut k = pq.kernel_builder(name); k.global_work_size(nl).local_work_size(W).arg(0i32).arg(0f32).arg(&b).arg(&a).arg(&h).arg(&ck).arg(&ci).arg(&bi).arg(&bf).arg(&bp).arg(&bm).arg(&sc).arg(&si).arg_local::<f32>(maxcol * 9 * W); k };
        let k = common("relax").arg(0i32).arg(0i32).arg(&xin).arg(&xout).arg(&of).arg(&oi).arg(&cnt).build()?; let kp = if prof { Some(common("parts").build()?) } else { None };
        Ok(Self { k, kp, b, si, xin, xout, of, oi, cnt, hb: vec![Float4::zero(); nl * n], hx: vec![Float4::zero(); nrep * n], hf: vec![Float2::zero(); nrep], hi: vec![Int4::zero(); nrep], hs: vec![Int4::zero(); 2 * nl], n, nrep, lanes: nl, bytes: sizes.iter().sum::<usize>() + 16 * nrep * n + 4 * nc, natoms: na, niter: 64, pq })
    }
    pub fn device(&self) -> String { self.pq.device().name().expect("StiffOcl::device") }
    pub fn natoms(&self) -> usize { self.natoms }
    /// Give the replicas `x` to the lanes: the first ones directly, the rest waits in the queue.
    fn load(&mut self, x: &[Vec3d], fconv: f64, nmax: usize) -> ocl::Result<usize> {
        let (n, nl) = (self.n, self.lanes); let m = x.len() / n; assert!(m * n == x.len() && m > 0 && m <= self.nrep, "StiffOcl: {} vectors for up to {} replicas of {n} nodes", x.len(), self.nrep); assert!(nmax > 0 && nmax < 1 << 30, "StiffOcl: nmax={nmax}");
        for (h, p) in self.hx.iter_mut().zip(x) { *h = Float4::new(p.x as f32, p.y as f32, p.z as f32, 0.0); } self.xin.cmd().write(&self.hx[..m * n]).enq()?;
        for r in 0..nl { self.hs[r] = Int4::new((r < m) as i32, 0, 0, 0); self.hs[nl + r] = Int4::new(r as i32, 0, 0, 0); if r < m { for i in 0..n { self.hb[(r / W) * W * n + i * W + r % W] = self.hx[r * n + i]; } } }
        for g in 0..nl / W { self.b.cmd().write(&self.hb[g * W * n..(g + 1) * W * n]).offset((g * NSEC + 6) * W * n).enq()?; } // section XT
        self.si.write(&self.hs).enq()?; self.cnt.write(&[nl.max(m.min(nl)) as i32, 0][..]).enq()?; self.k.set_arg(1, fconv as f32)?; self.k.set_arg(14, nmax as i32)?; self.k.set_arg(15, m as i32)?; Ok(m)
    }
    /// Relax replicas `x[r*n + i]` (n nodes each: atoms, then unit vectors) until max|F| < `fconv` or `nmax` outer steps; final positions into `y`, one result per replica into `out`. Check `converged` and `error`.
    pub fn relax(&mut self, x: &[Vec3d], fconv: f64, nmax: usize, y: &mut [Vec3d], out: &mut [RelaxOut]) -> ocl::Result<()> {
        let m = self.load(x, fconv, nmax)?; let n = self.n; assert!(y.len() == x.len() && out.len() == m, "StiffOcl::relax: {} positions, {} output positions, {} results", x.len(), y.len(), out.len());
        self.k.set_arg(0, self.niter as i32)?; let limit = (nmax + 1) * (13 * n.max(1)).min(40) * m.div_ceil(self.lanes) / self.niter + 2; let mut c = [0i32; 2]; // `limit` only guards against an endless loop
        for i in 0.. { unsafe { self.k.enq()?; } self.cnt.read(&mut c[..]).enq()?; if c[1] as usize == m { break; } assert!(i < limit, "StiffOcl::relax: {} of {m} replicas finished after {i} launches of {} iterations", c[1], self.niter); }
        self.xout.cmd().read(&mut self.hx[..m * n]).enq()?; self.of.cmd().read(&mut self.hf[..m]).enq()?; self.oi.cmd().read(&mut self.hi[..m]).enq()?; for (y, p) in y.iter_mut().zip(&self.hx) { *y = Vec3d::new(p[0] as f64, p[1] as f64, p[2] as f64); }
        for (r, o) in out.iter_mut().enumerate() { let (s, q) = (self.hi[r], self.hf[r]); let error = match s[0] { e if e & 32 != 0 => Some("energy or force not finite"), e if e & 8 != 0 => Some("matrix not positive definite"), e if e & 16 != 0 => Some("too many colliding pairs"), _ => None };
            *o = RelaxOut { e: q[0] as f64, fmax: q[1] as f64, steps: s[1] as usize, n_gn: s[2] as usize, converged: s[0] == 1 && s[3] == 0, n_core: s[3] as usize, error }; } Ok(())
    }
    /// Soft and stiff forces at `x`, for tests; not more replicas than lanes.
    pub fn forces(&mut self, x: &[Vec3d], fs: &mut [Vec3d], fh: &mut [Vec3d]) -> ocl::Result<()> {
        assert!(x.len() / self.n <= self.lanes && fs.len() == x.len() && fh.len() == x.len(), "StiffOcl::forces"); self.load(x, 0.0, 10)?; self.k.set_arg(0, 1i32)?; unsafe { self.k.enq()?; } let (n, nl) = (self.n, self.lanes);
        for (s, f) in [(2, fs), (3, fh)] { for g in 0..nl / W { self.b.cmd().read(&mut self.hb[g * W * n..(g + 1) * W * n]).offset((g * NSEC + s) * W * n).enq()?; } for (k, f) in f.iter_mut().enumerate() { let (r, i) = (k / n, k % n); let p = self.hb[(r / W) * W * n + i * W + r % W]; *f = Vec3d::new(p[0] as f64, p[1] as f64, p[2] as f64); } } Ok(())
    }
    /// Time [µs] per lane of one execution of `PARTS[what]`, from `n` repetitions. Call `forces` first.
    pub fn time_part(&mut self, what: usize, n: usize) -> ocl::Result<f64> { let k = self.kp.as_ref().expect("StiffOcl::time_part: made without prof"); k.set_arg(0, what as i32)?; let mut t = [0.0; 2]; for i in 0..2 { k.set_arg(1, ((1 + i) * n) as f32)?; self.pq.queue().finish()?; let c = std::time::Instant::now(); unsafe { k.enq()?; } self.pq.queue().finish()?; t[i] = c.elapsed().as_secs_f64(); } Ok((t[1] - t[0]) * 1e6 / (n * self.lanes) as f64) }
}
