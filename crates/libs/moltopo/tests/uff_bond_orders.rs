//! UFF bond orders: typical groups given as graphs, and the resulting lengths against geometries in data/xyz.
use moltopo::{assign_uff::{assign_uff_types, uff_bond_orders}, params::{uff_bond_length, Params}, xyz::read_xyz};
use std::{collections::BTreeMap, path::PathBuf};

fn neighbors(n: usize, bonds: &[[usize; 2]]) -> Option<Vec<[i32; 4]>> {
    let mut ng = vec![[-1i32; 4]; n];
    for b in bonds { for (i, j) in [(b[0], b[1]), (b[1], b[0])] { let k = ng[i].iter().position(|&x| x < 0)?; ng[i][k] = j as i32; } }
    Some(ng)
}

/// Heavy atoms with numbers of hydrogens ("C1" = CH), bonds of heavy atoms with expected orders.
fn check(name: &str, atoms: &str, bonds: &[(usize, usize, f64)]) -> usize {
    let mut elems = vec![]; let mut nh = vec![];
    for a in atoms.split(' ') { let (e, h) = a.split_at(a.len() - 1); elems.push(e.to_string()); nh.push(h.parse::<usize>().expect("number of H")); }
    let mut b: Vec<[usize; 2]> = bonds.iter().map(|b| [b.0, b.1]).collect();
    for i in 0..nh.len() { for _ in 0..nh[i] { b.push([i, elems.len()]); elems.push("H".into()); } }
    let ng = neighbors(elems.len(), &b).expect("at most 4 neighbors"); let types = assign_uff_types(&elems, &ng); let o = uff_bond_orders(&types, &ng);
    let mut bad = 0;
    for (i, g) in ng.iter().enumerate() { for k in 0..4 { if g[k] < 0 { continue; } let j = g[k] as usize;
        let want = bonds.iter().find(|b| (b.0, b.1) == (i, j) || (b.1, b.0) == (i, j)).map_or(1.0, |b| b.2); // bonds to H: 1
        if o[i][k] != want { println!("{name}: {}{i}-{}{j} has order {} instead of {want}", types[i], types[j], o[i][k]); bad += 1; }
    } }
    bad
}

#[test]
fn typical_groups() {
    let ring = |i0: usize, n: usize, o: f64| (0..n).map(move |k| (i0 + k, i0 + (k + 1) % n, o)).collect::<Vec<_>>();
    let with = |mut a: Vec<(usize, usize, f64)>, b: &[(usize, usize, f64)]| { a.extend_from_slice(b); a };
    let ph = "C0 C1 C1 C1 C1 C1"; let mut bad = 0;
    bad += check("benzene", "C1 C1 C1 C1 C1 C1", &ring(0, 6, 1.5));
    bad += check("pyridine", "N0 C1 C1 C1 C1 C1", &ring(0, 6, 1.5));
    bad += check("pyrrole", "N1 C1 C1 C1 C1", &ring(0, 5, 1.5));
    bad += check("imidazole", "N1 C1 N0 C1 C1", &[(0, 1, 1.5), (1, 2, 1.5), (2, 3, 1.5), (3, 4, 1.5), (4, 0, 1.5)]);
    bad += check("biphenyl", &format!("{ph} {ph}"), &with(with(ring(0, 6, 1.5), &ring(6, 6, 1.5)), &[(0, 6, 1.0)]));
    bad += check("styrene", &format!("{ph} C1 C2"), &with(ring(0, 6, 1.5), &[(0, 6, 1.0), (6, 7, 2.0)]));
    bad += check("stilbene", &format!("{ph} C1 C1 {ph}"), &with(with(ring(0, 6, 1.5), &ring(8, 6, 1.5)), &[(0, 6, 1.0), (6, 7, 2.0), (7, 8, 1.0)]));
    bad += check("azobenzene", &format!("{ph} N0 N0 {ph}"), &with(with(ring(0, 6, 1.5), &ring(8, 6, 1.5)), &[(0, 6, 1.0), (6, 7, 2.0), (7, 8, 1.0)]));
    bad += check("benzoic acid", &format!("{ph} C0 O0 O1"), &with(ring(0, 6, 1.5), &[(0, 6, 1.0), (6, 7, 2.0), (6, 8, 1.0)]));
    bad += check("nitrobenzene", &format!("{ph} N0 O0 O0"), &with(ring(0, 6, 1.5), &[(0, 6, 1.0), (6, 7, 1.5), (6, 8, 1.5)]));
    bad += check("aniline", &format!("{ph} N2"), &with(ring(0, 6, 1.5), &[(0, 6, 1.41)]));
    bad += check("ethynylbenzene", &format!("{ph} C0 C1"), &with(ring(0, 6, 1.5), &[(0, 6, 1.0), (6, 7, 3.0)]));
    bad += check("benzonitrile", &format!("{ph} C0 N0"), &with(ring(0, 6, 1.5), &[(0, 6, 1.0), (6, 7, 3.0)]));
    bad += check("p-quinone", "C0 C1 C1 C0 C1 C1 O0 O0", &[(0, 1, 1.0), (1, 2, 1.5), (2, 3, 1.0), (3, 4, 1.0), (4, 5, 1.5), (5, 0, 1.0), (0, 6, 2.0), (3, 7, 2.0)]);
    bad += check("cyclohexene", "C1 C1 C2 C2 C2 C2", &[(0, 1, 2.0), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 5, 1.0), (5, 0, 1.0)]);
    bad += check("formamide", "C1 O0 N2", &[(0, 1, 2.0), (0, 2, 1.41)]);
    bad += check("methylamine", "C3 N2", &[(0, 1, 1.0)]);
    bad += check("ethylene", "C2 C2", &[(0, 1, 2.0)]);
    bad += check("butadiene", "C2 C1 C1 C2", &[(0, 1, 2.0), (1, 2, 1.0), (2, 3, 2.0)]);
    bad += check("glyoxal", "C1 C1 O0 O0", &[(0, 1, 1.0), (0, 2, 2.0), (1, 3, 2.0)]);
    bad += check("allene", "C2 C0 C2", &[(0, 1, 2.0), (1, 2, 2.0)]);
    bad += check("butatriene", "C2 C0 C0 C2", &[(0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0)]);
    bad += check("diphenylacetylene", &format!("{ph} C0 C0 {ph}"), &with(with(ring(0, 6, 1.5), &ring(8, 6, 1.5)), &[(0, 6, 1.0), (6, 7, 3.0), (7, 8, 1.0)]));
    bad += check("propyne", "C1 C0 C3", &[(0, 1, 3.0), (1, 2, 1.0)]);
    bad += check("hexatriyne", "C1 C0 C0 C0 C0 C1", &[(0, 1, 3.0), (1, 2, 1.0), (2, 3, 3.0), (3, 4, 1.0), (4, 5, 3.0)]);
    bad += check("CO2", "O0 C0 O0", &[(0, 1, 2.0), (1, 2, 2.0)]);
    bad += check("CO", "C0 O0", &[(0, 1, 3.0)]);
    bad += check("HCN", "C1 N0", &[(0, 1, 3.0)]);
    assert_eq!(bad, 0, "{bad} wrong bond orders, listed above");
}

#[test]
fn lengths_in_data_xyz() {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data"); let mut p = Params::new(); p.load_element_types(d.join("ElementTypes.dat")); p.load_atom_types(d.join("AtomTypes.dat"));
    let mut m: BTreeMap<(String, String, i32), Vec<(f64, String)>> = BTreeMap::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(d.join("xyz")).expect("data/xyz").map(|e| e.expect("entry").path()).filter(|f| f.extension().map_or(false, |e| e == "xyz")).collect(); files.sort();
    for f in files {
        let nm = f.file_stem().expect("name").to_string_lossy().to_string();
        if ["HCCOCCH", "O2", "HCl"].contains(&nm.as_str()) || nm.starts_with("NaCl") { continue; } // drawn by hand; UFF is 0.1 A off for HCl; ionic
        let s = read_xyz(&f).unwrap_or_else(|e| panic!("{nm}: {e}"));
        if s.elems.iter().any(|e| p.get_element_type(e).is_none()) { println!("{nm}: skipped, atom names are not elements"); continue; }
        let r: Vec<f64> = s.elems.iter().map(|e| p.get_element_type(e).expect("element").r_cov).collect(); let h = |i: usize| s.elems[i] == "H"; let l = |i: usize, j: usize| (s.apos[i] - s.apos[j]).norm();
        let mut bonds = vec![]; for i in 0..r.len() { for j in i + 1..r.len() { if !(h(i) && h(j)) && l(i, j) < r[i] + r[j] + 0.4 { bonds.push([i, j]); } } }
        let ng = neighbors(r.len(), &bonds).unwrap_or_else(|| panic!("{nm}: atom with more than 4 neighbors")); let t = assign_uff_types(&s.elems, &ng); let o = uff_bond_orders(&t, &ng);
        for [i, j] in bonds {
            let k = ng[i].iter().position(|&x| x == j as i32).expect("neighbor"); let k2 = ng[j].iter().position(|&x| x == i as i32).expect("neighbor");
            assert_eq!(o[i][k], o[j][k2], "{nm}: order of bond {i}-{j} depends on its direction");
            let (a, b) = if t[i] <= t[j] { (i, j) } else { (j, i) }; m.entry((t[a].clone(), t[b].clone(), (o[i][k] * 100.0).round() as i32)).or_default().push((l(i, j), nm.clone()));
        }
    }
    let mut bad = 0;
    for ((a, b, o), v) in &m {
        let e = |t: &str| p.element_of_atom_type(t).unwrap_or_else(|| panic!("type {t} is not in the tables")); let ty = |t: &str| p.get_atom_type(t).expect("type");
        let l0 = uff_bond_length(ty(a), ty(b), e(a), e(b), *o as f64 * 0.01); let mean = v.iter().map(|x| x.0).sum::<f64>() / v.len() as f64;
        let (mn, mx) = v.iter().fold((f64::MAX, 0f64), |q, x| (q.0.min(x.0), q.1.max(x.0))); let off = (l0 - mean).abs() > 0.055; bad += off as usize;
        println!("{} {a:4}-{b:4} order {:.2}  n {:4}  data {mean:.3} [{mn:.3} {mx:.3}]  UFF {l0:.3}  {:+.3}  {}", if off { "!!" } else { "  " }, *o as f64 * 0.01, v.len(), l0 - mean, v[0].1);
    }
    assert_eq!(bad, 0, "{bad} kinds of bonds differ from the data by more than 0.055 A, marked !!");
}
