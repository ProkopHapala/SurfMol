//! Throughput of GPU relaxation of many replicas (opencl/stiff_relax.cl) against the CPU solver, same starting geometries and convergence. NVIDIA GPU only.
//! Usage: stiff_relax_gpu_bench systems | threads (CPU only) | scan (lanes) | parts (of the kernel) | param <system> ; a tab-separated table on stdout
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
        a => panic!("unknown mode {a}"),
    }
}
