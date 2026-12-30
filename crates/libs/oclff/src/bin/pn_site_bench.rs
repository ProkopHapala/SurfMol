//! Cost of sites as functions of atom positions (opencl/pn_sites.cl: place, forces to atoms) against the pair kernels of the hydrogen-bond correction, each kernel alone, for many replicas. NVIDIA GPU only.
//! Usage: pn_site_bench ; table on stdout and in debug/pn_site_bench/formula_sites.tsv. Largest case 16384 replicas x 84 particles: 180 MB on the device, 45 MB on the host.
//! Time of a kernel: 200 calls between two `finish`, least and median of 5 such runs. No transfers to the host inside.
use molff::pn::{PnParams, PnSystem};
use moltopo::{assign_pn::assign_pn_types, assign_uff::assign_uff_types, params::Params, xyz::read_xyz};
use numtypes::Vec3d;
use oclff::PnOcl;
use std::{io::Write, path::PathBuf};

fn root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..") }

/// Molecule of data/xyz with elements only: bonds by covalent radii + 0.4 Å, types by `assign_pn_types`, charges of the file.
fn from_xyz(name: &str, el_par: &Params, at: &Params, pn: &PnParams) -> (PnSystem, Vec<Vec3d>) {
    let s = read_xyz(&root().join(format!("data/xyz/{name}.xyz"))).unwrap_or_else(|e| panic!("{name}: {e}")); let (el, x, n) = (&s.elems, &s.apos, s.apos.len()); let rc: Vec<f64> = el.iter().map(|e| el_par.get_element_type(e).unwrap_or_else(|| panic!("element '{e}'")).r_cov).collect();
    let (mut bonds, mut ng) = (Vec::new(), vec![[-1i32; 4]; n]); for i in 0..n { for j in 0..i { if (x[i] - x[j]).norm() < rc[i] + rc[j] + 0.4 { bonds.push([j as i32, i as i32]); for (a, b) in [(i, j), (j, i)] { let o = ng[a].iter().position(|&v| v < 0).unwrap_or_else(|| panic!("{name}: atom {a} has more than 4 neighbors")); ng[a][o] = b as i32; } } } }
    let uff = assign_uff_types(el, &ng); let (ty, _) = assign_pn_types(el, &ng, &uff).unwrap_or_else(|e| panic!("{name}: {e}")); (PnSystem::build(&ty, &s.charges, &bonds, at, pn), x.clone())
}
/// `m` waters of the fit on a grid 3.1 Å.
fn waters(m: usize, at: &Params, pn: &PnParams) -> (PnSystem, Vec<Vec3d>) {
    let s = read_xyz(&root().join("data/hbond_pn/mol/H2O.xyz")).expect("H2O of the fit"); let (mut t, mut q, mut x, mut b) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for k in 0..m { let d = Vec3d::new((k % 3) as f64, (k / 3 % 2) as f64, (k / 6) as f64) * 3.1; let o = 3 * k as i32; t.extend(s.elems.iter().cloned()); q.extend(&s.charges); x.extend(s.apos.iter().map(|&p| p + d)); b.extend([[o, o + 1], [o, o + 2]]); }
    (PnSystem::build(&t, &q, &b, at, pn), x)
}

fn main() {
    let d = root().join("data"); let (mut el, mut at) = (Params::new(), Params::new()); el.load_element_types(d.join("ElementTypes.dat")); at.load_atom_types(d.join("AtomTypes_MMFFsp3.dat")); let pn = PnParams::load(&d.join("hbond_pn/EpairTypes.dat"));
    let out = root().join("debug/pn_site_bench"); std::fs::create_dir_all(&out).expect("debug/pn_site_bench"); let mut tsv = std::fs::File::create(out.join("formula_sites.tsv")).expect("formula_sites.tsv");
    writeln!(tsv, "system\tatoms\tsites\treplicas\tkernel\tmin_us_per_call\tmedian_us_per_call\tmin_ns_per_replica").unwrap();
    let systems = [("xylitol", from_xyz("xylitol", &el, &at, &pn)), ("guanine-cytosine", from_xyz("guanine-cytosine", &el, &at, &pn)), ("12 H2O", waters(12, &at, &pn))];
    for (name, (s, x0)) in &systems { let (nr, ns) = (s.nreal, s.nsites());
        for m in [64usize, 1024, 4096, 16384] { let mut g = PnOcl::new(s, m).unwrap_or_else(|e| panic!("{name}: {e}")); let x: Vec<Vec3d> = (0..m).flat_map(|_| x0.iter().copied()).collect(); let (mut f, mut e) = (vec![Vec3d::default(); x.len()], vec![0.0; m]);
            g.forces_atoms(&x, &mut f, &mut e).expect("forces_atoms"); g.time_kernels(m, 50).expect("warm-up"); // also puts the positions on the device
            let runs: Vec<Vec<(&str, f64)>> = (0..5).map(|_| g.time_kernels(m, 200).expect("time_kernels")).collect(); let nk = runs[0].len(); let mut t = Vec::new();
            for k in 0..nk { let mut v: Vec<f64> = runs.iter().map(|r| r[k].1 * 1e6).collect(); v.sort_by(f64::total_cmp); t.push((runs[0][k].0, v[0], v[2])); writeln!(tsv, "{name}\t{nr}\t{ns}\t{m}\t{}\t{:.2}\t{:.2}\t{:.2}", runs[0][k].0, v[0], v[2], v[0] * 1e3 / m as f64).unwrap(); }
            let (site, pair): (f64, f64) = (t.iter().filter(|k| k.0 == "place sites" || k.0 == "forces to atoms").map(|k| k.1).sum(), t.iter().filter(|k| k.0 == "atom-atom" || k.0 == "site-atom").map(|k| k.1).sum());
            println!("{name:17} {nr:3} atoms {ns:3} sites {m:6} replicas on {}, {:4} MB: {}  | sites {site:8.1} us = {:5.1} % of pairs {pair:8.1} us; E[0] {:.4} eV", g.device(), g.bytes >> 20, t.iter().map(|k| format!("{} {:8.1} us (median {:8.1})", k.0, k.1, k.2)).collect::<Vec<_>>().join(", "), 100.0 * site / pair, e[0]);
        } }
}
