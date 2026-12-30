//! Throughput of GPU relaxation of many replicas (opencl/stiff_relax.cl) against the CPU solver, same starting geometries and convergence. NVIDIA GPU only.
//! Usage: stiff_relax_gpu_bench hbond (hydrogen-bond model against Lennard-Jones, GPU and CPU, about a minute) | systems | threads (CPU only) | scan (lanes) | parts (of the kernel) | param <system> ; a tab-separated table on stdout
use molff::{stiff_bench::*, stiff_relax::*};
use numtypes::Vec3d;
use oclff::{stiff::PARTS, RelaxOut, StiffOcl};
use std::time::Instant;

type Solver = StiffRelax<Box<dyn StiffFF>>;
/// Solver and `nr` geometries distorted by 0.1 Å.
fn setup(name: &str, m: Model, nr: usize, cfg: StiffCfg) -> (Solver, Vec<Vec3d>) {
    let s = load(name, m); let na = s.ff.natoms(); let mut rg = Rng(3); let mut x = Vec::with_capacity(s.x.len() * nr); for _ in 0..nr { for (i, p) in s.x.iter().enumerate() { let mut p = *p + rg.vec() * if i < na { 0.1 } else { 0.05 }; if i >= na { p.normalize(); } x.push(p); } }
    (StiffRelax::new(s.ff, s.nb, &s.x, &s.mass, cfg), x)
}
/// Median of 3 times [µs per replica], including transfers.
fn time_gpu(g: &mut StiffOcl, x: &[Vec3d], y: &mut [Vec3d], o: &mut [RelaxOut]) -> f64 { let mut t = [0.0; 3]; for t in t.iter_mut() { let c = Instant::now(); g.relax(x, 1e-3, 1000, y, o).unwrap(); *t = c.elapsed().as_secs_f64() * 1e6 / o.len() as f64; } t.sort_by(f64::total_cmp); t[1] }
/// Median of 3 times [µs per replica] of 64 replicas, after one run for warm-up.
fn time_cpu(r: &mut Solver, x: &[Vec3d]) -> f64 { let n = r.x.len(); let nc = 64; let mut t = [0.0; 4]; for t in t.iter_mut() { let c = Instant::now(); for i in 0..nc { r.set_positions(&x[i * n..(i + 1) * n]); r.relax(1e-3, 1000, &mut |_: &[Vec3d], _: &mut [Vec3d]| 0.0); } *t = c.elapsed().as_secs_f64() * 1e6 / nc as f64; } t[1..].sort_by(f64::total_cmp); t[2] }
fn mean(o: &[RelaxOut], f: impl Fn(&RelaxOut) -> f64) -> f64 { o.iter().map(f).sum::<f64>() / o.len() as f64 }

fn smi() -> String { let o = std::process::Command::new("nvidia-smi").args(["--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"]).output().expect("nvidia-smi"); String::from_utf8_lossy(&o.stdout).trim().into() }
/// Lennard-Jones + Coulomb against the hydrogen-bond model with sites as particles on springs: the same molecules, charges, geometries of atoms distorted by 0.1 Å and convergence 1e-3 eV/Å. Repeats of the two are interleaved, because others use the GPU too: trust ratios.
/// Needs up to 2.7 GB on the device and 0.5 GB on the host.
fn hbond() {
    use molff::{nonbonded::NonBondedFF, pn::bench::{build_pn, mol_xyz}}; const NR: [usize; 3] = [1024, 4096, 16384]; const REP: usize = 3; println!("GPU before the run: {}", smi());
    let gc = mol_xyz("guanine-cytosine"); let stack: Vec<Vec3d> = (0..3).map(|k| Vec3d::new(0.0, 0.0, 3.4 * k as f64)).collect(); let nt = std::thread::available_parallelism().unwrap().get(); let (mut t1, mut t2, mut t3) = (Vec::new(), Vec::new(), Vec::new());
    for (name, mol) in [("xylitol", mol_xyz("xylitol")), ("guanine-cytosine", gc.clone()), ("3 stacked G-C", gc.copies(&stack))] { for m in [Model::Uff, Model::Mmff] {
        let nr = NR[2]; let mut v: Vec<(Solver, StiffOcl, Vec<Vec3d>)> = [false, true].map(|pn| { let s = if pn { build_pn(&mol, m, 12.0).sys } else { let mut s = build(mol.el.clone(), mol.x.clone(), None, m); let n = mol.x.len(); let mut nb = NonBondedFF::new(n); for (i, r) in nb.reqs.as_mut_slice().iter_mut().enumerate() { *r = s.reqs[i]; r[2] = mol.q[i]; } nb.make_second_neighs(&s.neighs, n); s.nb = Some(PairFF::new(&nb, f64::INFINITY)); s };
            let na = s.ff.natoms(); let mut rg = Rng(3); let mut x = Vec::with_capacity(nr * s.x.len()); let r = StiffRelax::new(s.ff, s.nb, &s.x, &s.mass, cfg1()); let mut y = vec![Vec3d::new(0.0, 0.0, 0.0); s.x.len() - na]; for _ in 0..nr { let k = x.len(); for p in &s.x[..na] { x.push(*p + rg.vec() * 0.1); } r.ff.init_units(&x[k..], &mut y); x.extend(&y); }
            let g = StiffOcl::build(&r, None, nr, None, true).expect("StiffOcl::build"); (r, g, x) }).into_iter().collect();
        let mut t = vec![[[0.0; REP]; 3]; 2]; let mut st = [[0.0; 3]; 2]; let mut cv = [[0usize; 3]; 2]; for (ir, &nr) in NR.iter().enumerate() { for rep in 0..REP { for (k, (_, g, x)) in v.iter_mut().enumerate() { let mut y = x[..nr * g.n].to_vec(); let mut o = vec![RelaxOut::default(); nr]; let c = Instant::now(); g.relax(&x[..nr * g.n], 1e-3, 1000, &mut y, &mut o).unwrap(); t[k][ir][rep] = c.elapsed().as_secs_f64() * 1e6 / nr as f64; st[k][ir] = mean(&o, |o| o.steps as f64); cv[k][ir] = o.iter().filter(|o| o.converged).count(); } } }
        for (k, (r, g, _)) in v.iter().enumerate() { for (ir, nr) in NR.iter().enumerate() { let q = &mut t[k][ir]; q.sort_by(f64::total_cmp); let (a, b) = (q[0], q[REP / 2]); t1.push(format!("{name}\t{m:?}\t{}\t{}+{}+{}\t{nr}\t{:.0}\t{:.1}\t{}\t{a:.2}\t{b:.2}\t{:.3}\t{:.3}\t{:.0}", ["LJ", "PN"][k], r.ff.natoms(), r.ff.nsites(), r.ff.nnodes() - r.ff.natoms() - r.ff.nsites(), g.bytes as f64 / 1e6, st[k][ir], nr - cv[k][ir], a / st[k][ir], b / st[k][ir], 1e6 / b)); } }
        for (k, (r, g, x)) in v.iter_mut().enumerate() { let n = g.n; let nl = g.lanes.min(NR[2]); let mut a = vec![Vec3d::new(0.0, 0.0, 0.0); nl * n]; let mut b = a.clone(); g.forces(&x[..nl * n], &mut a, &mut b).unwrap(); let s: Vec<String> = [0, 3, 4, 2, 1].map(|p| { let mut q = [0; 5].map(|_| g.time_part(p, 10).unwrap()); q.sort_by(f64::total_cmp); format!("{:.3}", q[2]) }).to_vec(); let z = r.chol.size(); t2.push(format!("{name}\t{m:?}\t{}\t{}\t{}\t{}", ["LJ", "PN"][k], z.0, z.1, s.join("\t"))); }
        let l = t1.len(); eprintln!("{}\n{}", t1[l - 6..].join("\n"), t2[t2.len() - 2..].join("\n")); // progress
        for (k, (r, g, x)) in v.iter().enumerate() { let n = g.n; let nc = 32; let f = |nt: usize| { let b = std::sync::Barrier::new(nt); let v: Vec<(f64, usize)> = std::thread::scope(|s| { let h: Vec<_> = (0..nt).map(|_| { let mut r = r.clone(); let b = &b; s.spawn(move || { let mut run = || { for i in 0..nc { r.set_positions(&x[i * n..(i + 1) * n]); r.relax(1e-3, 1000, &mut |_: &[Vec3d], _: &mut [Vec3d]| 0.0); } r.count.outer }; let c0 = run(); b.wait(); let c = Instant::now(); let c1 = run(); (c.elapsed().as_secs_f64(), c1 - c0) }) }).collect(); h.into_iter().map(|h| h.join().unwrap()).collect() }); (v.iter().map(|v| v.0).fold(0.0, f64::max) * 1e6 / (nc * nt) as f64, v[0].1 as f64 / nc as f64) };
            let ((a, sa), (b, _)) = (f(1), f(nt)); t3.push(format!("{name}\t{m:?}\t{}\t{sa:.1}\t{a:.0}\t{:.2}\t{b:.1}\t{:.0}", ["LJ", "PN"][k], a / sa, 1e6 / b)); }
        eprintln!("{name} {m:?} done"); } }
    println!("\nrelaxation on {}\nsystem\tmodel\tpairs\tatoms+sites+pi\treplicas\tMB\tsteps\tnot_converged\tus_per_replica_min\tmedian\tus_per_step_min\tmedian\trelaxations_per_s(median)\n{}", "GPU", t1.join("\n"));
    println!("\nparts of the kernel, one execution [us per lane], median of 5; LJ: contacts, soft pairs are two passes; PN: all atom pairs in one pass, site-atom pairs\nsystem\tmodel\tpairs\tblocks\tupdates\tbonded\tcontacts|atom_pairs\tsoft_pairs|site_pairs\tsolve\tfactor\n{}", t2.join("\n"));
    println!("\nCPU\nsystem\tmodel\tpairs\tsteps\tus_per_replica_1_thread\tus_per_step_1_thread\tus_per_replica_{nt}_threads\trelaxations_per_s\n{}\nGPU after the run: {}", t3.join("\n"), smi());
}
fn cfg1() -> StiffCfg { StiffCfg { n_inner: 1, tol_cg: 0.05, ..StiffCfg::default() } }

fn main() {
    let arg = |k: usize| std::env::args().nth(k); let cfg = |tol_cg: f64, n_inner: usize| StiffCfg { n_inner, tol_cg, ..StiffCfg::default() }; let nr = 8192;
    match arg(1).expect("usage: stiff_relax_gpu_bench systems|scan|parts|param <system>").as_str() {
        "systems" => { println!("system\tmodel\tatoms\tlanes\tMB\tsteps\tconverged\tGPU_us\tCPU_us(3 inner)\tCPU_us(1 inner)\tspeedup_vs_best_1_thread\tE_GPU");
            for name in ["formamide", "xylitol", "pentacene", "nHexadecan", "guanine-cytosine", "hydropentacene_cross"] { for m in MODELS { let nr = if name.starts_with("hydro") { 1792 } else { nr }; let (mut r3, x) = setup(name, m, nr, cfg(0.05, 3)); let (mut r, _) = setup(name, m, 1, cfg(0.05, 1)); let (t3, t1) = (time_cpu(&mut r3, &x), time_cpu(&mut r, &x));
                let mut g = StiffOcl::new(&r, None, nr).expect("StiffOcl::new"); let (mut y, mut o) = (x.clone(), vec![RelaxOut::default(); nr]); let t = time_gpu(&mut g, &x, &mut y, &mut o);
                println!("{name}\t{m:?}\t{}\t{}\t{:.0}\t{:.1}\t{}/{nr}\t{t:.1}\t{t3:.0}\t{t1:.0}\t{:.1}\t{:.4}", g.natoms(), g.lanes, g.bytes as f64 / 1e6, mean(&o, |o| o.steps as f64), o.iter().filter(|o| o.converged).count(), t3.min(t1) / t, mean(&o, |o| o.e)); } } }
        "threads" => { println!("system\tmodel\tthreads\tCPU_us_per_replica"); for name in ["xylitol", "guanine-cytosine", "hydropentacene_cross"] { for m in MODELS { for nt in [1, 4, 8, 12, 16] { let nc = if name == "xylitol" { 1024 } else { 64 }; let b = std::sync::Barrier::new(nt); // each thread has its own solver and relaxes nc replicas
            let t = std::thread::scope(|s| { let h: Vec<_> = (0..nt).map(|_| s.spawn(|| { let (mut r, x) = setup(name, m, nc, cfg(0.05, 1)); let n = r.x.len(); let mut run = || for i in 0..nc { r.set_positions(&x[i * n..(i + 1) * n]); r.relax(1e-3, 1000, &mut |_: &[Vec3d], _: &mut [Vec3d]| 0.0); }; run(); b.wait(); let c = Instant::now(); run(); c.elapsed().as_secs_f64() })).collect(); h.into_iter().map(|h| h.join().unwrap()).fold(0.0, f64::max) }); println!("{name}\t{m:?}\t{nt}\t{:.1}", t * 1e6 / (nc * nt) as f64); } } } }
        "scan" => { println!("system\tmodel\treplicas\tlanes\tGPU_us"); for m in MODELS { let (r, x) = setup("xylitol", m, nr, cfg(0.05, 1)); let n = r.x.len(); for (nr, l) in [(32, 32), (448, 448), (nr, 448), (nr, 896), (nr, 1792), (nr, 3584)] { let mut g = StiffOcl::build(&r, None, nr, Some(l), false).expect("StiffOcl::build"); let (mut y, mut o) = (x[..nr * n].to_vec(), vec![RelaxOut::default(); nr]); println!("xylitol\t{m:?}\t{nr}\t{l}\t{:.1}", time_gpu(&mut g, &x[..nr * n], &mut y, &mut o)); } } }
        "parts" => { println!("system\tmodel\tnodes\tblocks\tupdates\t[us per lane]"); for name in ["xylitol", "guanine-cytosine", "hydropentacene_cross"] { for m in MODELS { let (r, x) = setup(name, m, 1792, cfg(0.05, 1)); let mut g = StiffOcl::build(&r, None, 1792, None, true).expect("StiffOcl::build"); let (mut a, mut b) = (x.clone(), x.clone()); g.forces(&x, &mut a, &mut b).unwrap();
            let t: Vec<String> = [0, 3, 4, 5, 2, 1].map(|k| format!("{}={:.3}", PARTS[k], g.time_part(k, 20).unwrap())).to_vec(); let z = r.chol.size(); println!("{name}\t{m:?}\t{}\t{}\t{}\t{}", r.x.len(), z.0, z.1, t.join("\t")); } } }
        "param" => { let name = arg(2).expect("param <system>"); println!("system\tmodel\tn_inner\ttol_cg\tsteps\tGN\tconverged\tGPU_us\tmean_E"); for m in MODELS { for (ni, tol) in [(3, 0.05), (1, 0.05), (1, 0.3), (2, 0.05)] { let (r, x) = setup(&name, m, nr, cfg(tol, ni)); let mut g = StiffOcl::new(&r, None, nr).expect("StiffOcl::new"); let (mut y, mut o) = (x.clone(), vec![RelaxOut::default(); nr]); let t = time_gpu(&mut g, &x, &mut y, &mut o);
            println!("{name}\t{m:?}\t{ni}\t{tol}\t{:.1}\t{:.1}\t{}\t{t:.1}\t{:.4}", mean(&o, |o| o.steps as f64), mean(&o, |o| o.n_gn as f64), o.iter().filter(|o| o.converged).count(), mean(&o, |o| o.e)); } } }
        "hbond" => hbond(),
        a => panic!("unknown mode {a}"),
    }
}
