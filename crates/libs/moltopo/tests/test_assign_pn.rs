//! PN (hydrogen-bond correction) types: the ten fit molecules, tables for other molecules in data/xyz against FireCore's heuristics, and refusals.
use moltopo::{assign_pn::{assign_pn_types, PnExtrapolated}, assign_uff::assign_uff_types, builder::Builder, molecular::Atoms, params::Params, xyz::read_xyz};
use numtypes::Vec3d;
use std::path::PathBuf;

fn data() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data") }
fn params() -> Params { let mut p = Params::new(); p.load_element_types(data().join("ElementTypes.dat")); p.load_atom_types(data().join("AtomTypes_MMFFsp3.dat")); p }

struct Typed { neighs: Vec<[i32; 4]>, uff: Vec<String>, pn: Result<(Vec<String>, Vec<PnExtrapolated>), String> }

fn from_bonds(elems: &[String], bonds: &[[i32; 2]]) -> Typed {
    let mut a = Atoms::new(elems.len() as i32); a.make_neigh_bs(bonds);
    let neighs: Vec<[i32; 4]> = a.neighs.as_slice().iter().map(|q| q.as_array()).collect(); assert_eq!(neighs.iter().flatten().filter(|&&j| j >= 0).count(), 2 * bonds.len(), "atom with more than 4 neighbors");
    let uff = assign_uff_types(elems, &neighs); let pn = assign_pn_types(elems, &neighs, &uff); Typed { neighs, uff, pn }
}
/// Bonds as in the apps (buildff, editor): covalent radii + 0.4 A.
fn from_xyz(p: &Params, elems: &[String], apos: &[Vec3d]) -> Typed {
    let r: Vec<f64> = elems.iter().map(|e| p.get_element_type(e).unwrap_or_else(|| panic!("element {e} is not in ElementTypes.dat")).r_cov).collect();
    from_bonds(elems, &Builder::from_positions_and_radii(apos, elems, &r, 0.4).bake().bonds)
}
/// Heavy atoms with numbers of hydrogens ("C1" = CH) and bonds of heavy atoms.
fn from_graph(atoms: &str, bonds: &[[i32; 2]]) -> Typed {
    let (mut el, mut b, mut nh) = (vec![], bonds.to_vec(), vec![]);
    for a in atoms.split(' ') { let (e, h) = a.split_at(a.len() - 1); el.push(e.to_string()); nh.push(h.parse::<usize>().expect("number of H")); }
    for i in 0..nh.len() { for _ in 0..nh[i] { b.push([i as i32, el.len() as i32]); el.push("H".into()); } }
    from_bonds(&el, &b)
}
fn nb_str(elems: &[String], ng: &[i32; 4]) -> String { ng.iter().filter(|&&j| j >= 0).map(|&j| format!("{}{j}", elems[j as usize])).collect::<Vec<_>>().join(" ") }

/// Types in a typed file against types from its elements and bonds only; returns number of mismatches.
fn check_typed_file(p: &Params, f: &std::path::Path) -> usize {
    let nm = f.file_stem().expect("name").to_string_lossy().to_string(); let s = read_xyz(f).unwrap_or_else(|e| panic!("{nm}: {e}"));
    let elems: Vec<String> = s.elems.iter().map(|t| p.element_of_atom_type(t).unwrap_or_else(|| panic!("{nm}: type {t} is not in AtomTypes_MMFFsp3.dat")).name.clone()).collect();
    let t = from_xyz(p, &elems, &s.apos); let (pn, ex) = match &t.pn { Ok(x) => x, Err(e) => { println!("!! {nm}: {e}"); return elems.len(); } };
    let mut bad = 0;
    for i in 0..elems.len() { if pn[i] != s.elems[i] { println!("!! {nm}: atom {i} {} neighbors {} UFF {}: expected {} found {}", elems[i], nb_str(&elems, &t.neighs[i]), t.uff[i], s.elems[i], pn[i]); bad += 1; } }
    let refined: Vec<String> = (0..elems.len()).filter(|&i| elems[i] == "C" && t.uff[i] != s.elems[i]).map(|i| format!("{i}:{}->{}", t.uff[i], s.elems[i])).collect();
    println!("{nm:12} {:3} atoms, {bad} mismatches, {} extrapolated; {}   C where assign_uff_types differs from the file: {}", elems.len(), ex.len(), pn.join(" "), refined.join(" ")); bad
}

#[test]
fn fit_molecules() {
    let p = params(); let mut files: Vec<PathBuf> = std::fs::read_dir(data().join("hbond_pn/mol")).expect("data/hbond_pn/mol").map(|e| e.expect("entry").path()).filter(|f| f.extension().map_or(false, |e| e == "xyz")).collect(); files.sort();
    assert_eq!(files.len(), 10, "ten fit molecules expected, found {files:?}");
    let bad: usize = files.iter().map(|f| check_typed_file(&p, f)).sum(); assert_eq!(bad, 0, "{bad} atoms differ from the typed fit files, marked !!");
    for f in &files { let s = read_xyz(f).expect("read before"); let el: Vec<String> = s.elems.iter().map(|t| p.element_of_atom_type(t).expect("checked before").name.clone()).collect(); let ex = from_xyz(&p, &el, &s.apos).pn.expect("typed before").1; assert!(ex.is_empty(), "{f:?}: atoms of a fit molecule listed as extrapolated: {ex:?}"); }
}

/// Any other typed file: PN_TYPED_XYZ=/path/decaalanine.xyz cargo test -p moltopo --test test_assign_pn -- --nocapture --ignored
#[test] #[ignore]
fn typed_file_from_env() { let f = std::env::var("PN_TYPED_XYZ").expect("set PN_TYPED_XYZ to a typed xyz file"); let bad = check_typed_file(&params(), &PathBuf::from(&f)); assert_eq!(bad, 0, "{f}: {bad} mismatches, marked !!"); }

/// Third column: output of FireCore's python on the same file (_assign_paolo_nucleobase_types; for xylitol the rules of make_xylitol_paolo). Differences are expected and explained by `diff`.
#[test]
fn tables() {
    let p = params();
    let cases: [(&str, &str, &[usize]); 5] = [
        ("H2O", "O2 H8 H8", &[0, 1, 2]), // [nb] has no water rule; O1/H7 is the fit
        ("formic_dimer", "H_ C_2 O3 O2 H8 H_ C_2 O3 O2 H8", &[2, 7]), // [nb] has no carboxyl rule, O4 is the fit (and in FireCore's make_diacid_fragment)
        ("guanine-cytosine", "N3 C_R N3 C_R C_R N3 C_R C_2 N3 O3 N4 H_ H5 H5 H5 H5 C_R C_R N3 C_2 N3 C_R O3 N4 H5 H5 H_ H_ H5", &[]),
        ("adenine-thymine", "N3 C_R C_R N3 C_R C_R N3 C_R N3 H5 N4 H5 H_ H5 H_ C_R C_R N3 C_2 N3 C_2 O3 C_3 O3 H_ H5 H5 H_ H_ H_", &[19]), // N3-H of thymine: imide N6, as in maleimide
        ("xylitol", "C_3 C_3 C_3 C_3 C_3 O2 O2 O2 O2 O2 H_ H_ H_ H_ H_ H_ H_ H8 H8 H8 H8 H8", &[]),
    ];
    let mut bad = 0;
    for (nm, fc, want) in cases {
        let s = read_xyz(&data().join(format!("xyz/{nm}.xyz"))).unwrap_or_else(|e| panic!("{nm}: {e}")); let t = from_xyz(&p, &s.elems, &s.apos); let (pn, ex) = t.pn.unwrap_or_else(|e| panic!("{nm}: {e}")); let fc: Vec<&str> = fc.split(' ').collect(); assert_eq!(fc.len(), pn.len(), "{nm}: atoms");
        println!("== {nm}   sum of charges {:+.5}\n  atom el neighbors          UFF  PN   FireCore  charge", s.charges.iter().sum::<f64>());
        let mut diff = vec![];
        for i in 0..pn.len() { let e = ex.iter().find(|e| e.ia == i); if pn[i] != fc[i] { diff.push(i); } assert!(p.get_atom_type(&pn[i]).is_some(), "{nm}: atom {i}: type {} is not in AtomTypes_MMFFsp3.dat", pn[i]);
            println!("  {i:3}  {:2} {:18} {:4} {:4} {:4} {}  {:+.3}  {}", s.elems[i], nb_str(&s.elems, &t.neighs[i]), t.uff[i], pn[i], fc[i], if pn[i] != fc[i] { "<>" } else { "  " }, s.charges[i], e.map_or(String::new(), |e| format!("EXTRAPOLATED {}", e.why))); }
        println!("  {} extrapolated of {}; different from FireCore: {diff:?}", ex.len(), pn.len());
        if diff != want { println!("!! {nm}: atoms different from FireCore {diff:?}, expected {want:?}"); bad += 1; }
    }
    assert_eq!(bad, 0, "{bad} molecules differ from FireCore in other atoms than expected, marked !!");
}

/// Types of the heavy atoms (then H by heavy atom) of groups given as graphs; "x" after the types: number of extrapolated atoms. Refused groups: part of the message.
#[test]
fn groups() {
    let p = params(); let ring = |n: i32| (0..n).map(|k| [k, (k + 1) % n]).collect::<Vec<_>>(); let with = |mut a: Vec<[i32; 2]>, b: &[[i32; 2]]| { a.extend_from_slice(b); a }; let ph = "C0 C1 C1 C1 C1 C1"; let mut bad = 0;
    let typed: Vec<(&str, String, Vec<[i32; 2]>, &str, usize)> = vec![
        ("acetic acid", "C3 C0 O0 O1".into(), vec![[0, 1], [1, 2], [1, 3]], "C_3 C_2 O4 O2 H_ H_ H_ H8", 0),
        ("acetone", "C3 C0 C3 O0".into(), vec![[0, 1], [1, 2], [1, 3]], "C_3 C_2 C_3 O3 H_ H_ H_ H_ H_ H_", 0),
        ("acetonitrile", "C3 C0 N0".into(), vec![[0, 1], [1, 2]], "C_3 C_1 N2 H_ H_ H_", 0),
        ("indole", "N1 C1 C1 C0 C0 C1 C1 C1 C1".into(), with(ring(5), &[[3, 5], [5, 6], [6, 7], [7, 8], [8, 4]]), "N5 C_R C_R C_R C_R C_R C_R C_R C_R H4 H_ H_ H_ H_ H_ H_", 0),
        ("quinoline", "N0 C1 C1 C1 C0 C0 C1 C1 C1 C1".into(), with(ring(6), &[[4, 6], [6, 7], [7, 8], [8, 9], [9, 5]]), "N3 C_R C_R C_R C_R C_R C_R C_R C_R C_R H_ H_ H_ H_ H_ H_ H_", 0),
        ("imidazole", "N1 C1 N0 C1 C1".into(), ring(5), "N3 C_R N3 C_R C_R H5 H_ H_ H_", 3),
        ("methanol", "C3 O1".into(), vec![[0, 1]], "C_3 O2 H_ H_ H_ H8", 2),
        ("phenol", format!("{ph} O1"), with(ring(6), &[[0, 6]]), "C_R C_R C_R C_R C_R C_R O2 H_ H_ H_ H_ H_ H8", 2),
        ("methylamine", "C3 N2".into(), vec![[0, 1]], "C_3 N1 H_ H_ H_ H1 H1", 3),
        ("N-methylacetamide", "C3 C0 O0 N1 C3".into(), vec![[0, 1], [1, 2], [1, 3], [3, 4]], "C_3 C_2 O3 N7 C_3 H_ H_ H_ H6 H_ H_ H_", 2),
    ];
    for (nm, at, b, want, nx) in typed { match from_graph(&at, &b).pn {
        Ok((t, ex)) => { let got = t.join(" "); let ok = got == want && ex.len() == nx; println!("{} {nm:18} {got}   extrapolated {}", if ok { "  " } else { "!!" }, ex.len()); if !ok { println!("     expected {want}   extrapolated {nx}"); bad += 1; } for t in &t { assert!(p.get_atom_type(t).is_some(), "{nm}: type {t} is not in AtomTypes_MMFFsp3.dat"); } }
        Err(e) => { println!("!! {nm}: {e}"); bad += 1; } } }
    let refused: Vec<(&str, String, Vec<[i32; 2]>, &str)> = vec![
        ("dimethyl ether", "C3 O0 C3".into(), vec![[0, 1], [1, 2]], "atom 1 O"),
        ("methanethiol", "C3 S1".into(), vec![[0, 1]], "atom 1 S"),
        ("fluoromethane", "C3 F0".into(), vec![[0, 1]], "atom 1 F"),
        ("nitromethane", "C3 N0 O0 O0".into(), vec![[0, 1], [1, 2], [1, 3]], "atom 2 O"),
        ("methyl formate", "C1 O0 O0 C3".into(), vec![[0, 1], [0, 2], [2, 3]], "atom 1 O"),
        ("formate anion", "C1 O0 O0".into(), vec![[0, 1], [0, 2]], "atom 1 O"),
        ("urea", "C0 O0 N2 N2".into(), vec![[0, 1], [0, 2], [0, 3]], "atom 2 N"),
        ("aniline", format!("{ph} N2"), with(ring(6), &[[0, 6]]), "atom 6 N"),
        ("trimethylamine", "N0 C3 C3 C3".into(), vec![[0, 1], [0, 2], [0, 3]], "atom 0 N"),
        ("dimethylamine", "N1 C3 C3".into(), vec![[0, 1], [0, 2]], "atom 0 N"),
        ("ammonium", "N4".into(), vec![], "atom 0 N"),
        ("pyridinium", "N1 C1 C1 C1 C1 C1".into(), ring(6), "atom 0 N"),
        ("pyridazine", "N0 N0 C1 C1 C1 C1".into(), ring(6), "atom 0 N"),
        ("carbon monoxide", "C0 O0".into(), vec![[0, 1]], "atom 1 O"),
    ];
    for (nm, at, b, want) in refused { match from_graph(&at, &b).pn { Err(e) if e.contains(want) => println!("   {nm}: refused: {e}"), r => { println!("!! {nm}: should be refused because of {want}, got {r:?}"); bad += 1; } } }
    assert_eq!(bad, 0, "{bad} groups wrong, marked !!");
}
