//! Energies and forces of the Rust MMFFsp3 for scripts/check_mmffsp3_rust.py. stdin: natoms, nnodes; then "element x y z" per atom (nodes first), bonds "nb" + "i j" lines, then pi vector of each node.
use molff::{mmffsp3::MmffSp3, stiff_bench::data, stiff_relax::StiffFF};
use moltopo::{molecular::Atoms, params::Params};
use numtypes::{Vec3d, VEC3D_ZERO};
use std::io::Read;
fn main() {
    let mut s = String::new(); std::io::stdin().read_to_string(&mut s).expect("stdin"); let mut w = s.split_whitespace(); let mut f = || w.next().expect("mmffsp3_eval: input too short"); let n: usize = f().parse().unwrap(); let nn: usize = f().parse().unwrap(); let (mut el, mut x) = (vec![], vec![]);
    for _ in 0..n { el.push(f().to_string()); let mut c = || f().parse::<f64>().unwrap(); x.push(Vec3d::new(c(), c(), c())); } let nb: usize = f().parse().unwrap(); let bonds: Vec<[i32; 2]> = (0..nb).map(|_| [f().parse().unwrap(), f().parse().unwrap()]).collect(); let mut c = || f().parse::<f64>().unwrap(); let pi: Vec<Vec3d> = (0..nn).map(|_| Vec3d::new(c(), c(), c())).collect();
    let mut at = Atoms::new(n as i32); at.make_neigh_bs(&bonds); let mut p = Params::new(); p.load_atom_types(data().join("AtomTypes_MMFFsp3.dat")); p.load_bond_types(data().join("BondTypes.dat")); let (mut m, _) = MmffSp3::new(&el, &x, at.neighs.as_slice(), &p); let ia = m.pi_atoms(); let mut y = x.clone(); y.extend(ia.iter().map(|&i| pi[i])); let mut fo = vec![VEC3D_ZERO; y.len()]; m.eval_stiff(&y, &mut fo);
    println!("{} {} {} {}", m.terms[0], m.terms[1], m.terms[2], m.terms[3]); for i in 0..n { println!("{} {} {}", fo[i].x, fo[i].y, fo[i].z); } for (k, i) in ia.iter().enumerate() { let g = fo[n + k]; println!("{i} {} {} {}", g.x, g.y, g.z); }
}
