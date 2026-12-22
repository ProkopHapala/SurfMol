//! dump_uff — prints topology, index lists and parameters of the production UFF as text, for scripts/bench_replica_md.py (BOND=3).
//!   dump_uff mol.txt data_dir      mol.txt: line "n nbonds", line of n elements separated by commas, n lines "x y z", nbonds lines "i j"
//! Output: one line per array, "name count_per_row v v v ...".
use molff::ffi_uff::{uff_free, uff_new, UffSys};
use std::ffi::CString;

fn row<T: std::fmt::Display>(name: &str, w: usize, v: impl Iterator<Item = T>) { print!("{name} {w}"); for x in v { print!(" {x}"); } println!(); }

fn main() {
    let a: Vec<String> = std::env::args().collect(); assert_eq!(a.len(), 3, "usage: dump_uff mol.txt data_dir, got {a:?}");
    let txt = std::fs::read_to_string(&a[1]).unwrap_or_else(|e| panic!("dump_uff: cannot read {}: {e}", a[1])); let mut w = txt.split_whitespace();
    let mut next = |what: &str| w.next().unwrap_or_else(|| panic!("dump_uff: {} ends while reading {what}", a[1])).to_string();
    let n: usize = next("n").parse().expect("n"); let nb: usize = next("nbonds").parse().expect("nbonds"); let el = CString::new(next("elements")).expect("elements");
    let pos: Vec<f64> = (0..3 * n).map(|i| next("positions").parse().unwrap_or_else(|e| panic!("dump_uff: position {i}: {e}"))).collect();
    let bonds: Vec<i32> = (0..2 * nb).map(|i| next("bonds").parse().unwrap_or_else(|e| panic!("dump_uff: bond index {i}: {e}"))).collect();
    let dir = CString::new(a[2].as_str()).expect("data_dir"); let h = uff_new(n as i32, el.as_ptr(), bonds.as_ptr(), nb as i32, pos.as_ptr(), dir.as_ptr()); let s: &UffSys = unsafe { &*h }; let u = &s.uff;
    row("types", 1, s.types.iter()); row("sizes", 1, [u.nf, u.i0dih, u.i0inv, u.i0ang, u.i0bon].iter());
    row("neighs", 4, s.da.atoms.neighs.as_slice().iter().flat_map(|q| q.as_array())); row("neighBs", 4, s.da.atoms.neigh_bs.as_slice().iter().flat_map(|q| q.as_array())); row("bonPar", 2, u.bon_params.as_slice().iter().flatten());
    row("angNgs", 2, u.ang_ngs.as_slice().iter().flatten()); row("angPar", 5, u.ang_params.as_slice().iter().flatten());
    row("dihNgs", 3, u.dih_ngs.as_slice().iter().flatten()); row("dihPar", 3, u.dih_params.as_slice().iter().flatten());
    row("invNgs", 3, u.inv_ngs.as_slice().iter().flatten()); row("invPar", 4, u.inv_params.as_slice().iter().flatten());
    row("a2fI0", 1, u.a2f.cell_i0s.iter()); row("a2fN", 1, u.a2f.cell_ns.iter()); row("a2fJ", 1, u.a2f.cell2obj.iter());
    uff_free(h);
}
