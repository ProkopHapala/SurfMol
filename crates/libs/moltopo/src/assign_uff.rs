use crate::params::Params;
use crate::topology::hybridization;

/// Assign UFF atom types based on topology neighbor list and octet-rule hybridization.
/// `neighs[ia]` are up to 4 neighbor atom indices, -1 padded.
/// Hybridization is derived from: 4 = nepair + nsigma + npi, where nsigma = neighbor count.
/// sp3 (npi=0) → _3,  sp2 (npi=1) → _2 / _R,  sp (npi=2) → _1.
pub fn assign_uff_types(elems: &[String], neighs: &[[i32; 4]]) -> Vec<String> {
    let natoms = elems.len();
    let mut types: Vec<String> = elems.iter().map(|e| e.clone()).collect();
    let mut bond_orders: Vec<i32> = vec![-1; natoms * 4];
    let mut set_atom: Vec<bool> = vec![false; natoms];
    let mut set_bond: Vec<bool> = vec![false; natoms * 4];

    for ia in 0..natoms {
        if set_atom[ia] { continue; }
        let name = &elems[ia];
        let nbond = neighs[ia].iter().take_while(|&&n| n >= 0).count() as i32;
        let h = hybridization(name, nbond);

        // --- Special cases (functional groups with known bond orders) ---
        // Hydrogen: always H_ in UFF, regardless of neighbor count
        if name == "H" {
            types[ia] = "H_".to_string();
            set_atom[ia] = true;
            if nbond > 0 {
                bond_orders[ia * 4] = 1;
                set_bond[ia * 4] = true;
            }
            continue;
        }

        // N in nitro group (NO2) — trigonal planar, both N and O are sp2 aromatic-like
        if name == "N" && nbond == 3 {
            let mut n_o = 0;
            for in_ in 0..3 {
                let ja = neighs[ia][in_];
                if ja >= 0 && elems[ja as usize] == "O" { n_o += 1; }
            }
            if n_o == 2 {
                types[ia] = "N_R".to_string();
                set_atom[ia] = true;
                for in_ in 0..3 {
                    let ja = neighs[ia][in_];
                    if ja >= 0 {
                        if elems[ja as usize] == "O" {
                            types[ja as usize] = "O_R".to_string();
                            set_atom[ja as usize] = true;
                            bond_orders[ia * 4 + in_] = 2;
                            set_bond[ia * 4 + in_] = true;
                        } else {
                            bond_orders[ia * 4 + in_] = 1;
                            set_bond[ia * 4 + in_] = true;
                        }
                    }
                }
                continue;
            }
        }

        // O with 1 neighbor (double bond, e.g. C=O) — sp2
        if name == "O" && nbond == 1 {
            types[ia] = "O_2".to_string();
            set_atom[ia] = true;
            bond_orders[ia * 4] = 2;
            set_bond[ia * 4] = true;
            continue;
        }

        // N with 3 neighbors beside sp2 carbon (amide, pyrrole, amino on a ring): lone pair conjugated, planar. FireCore UFFbuilder.h:assignUFFtypes_simplerule, _conjugation, _amide
        if name == "N" && nbond == 3 && neighs[ia].iter().any(|&j| j >= 0 && elems[j as usize] == "C" && n_neighs(&neighs[j as usize]) == 3) {
            types[ia] = "N_R".to_string();
            set_atom[ia] = true;
            continue;
        }

        // C with 2 neighbors (e.g. alkyne, allene center) — sp
        if name == "C" && nbond == 2 {
            types[ia] = "C_1".to_string();
            set_atom[ia] = true;
            bond_orders[ia * 4] = 3;
            set_bond[ia * 4] = true;
            bond_orders[ia * 4 + 1] = 3;
            set_bond[ia * 4 + 1] = true;
            continue;
        }

        // --- General case: map hybridization to UFF suffix ---
        let suffix = match h {
            3 => "3",   // sp3
            2 => {      // sp2: default to aromatic _R for C/N/O, _2 for others
                if matches!(name.as_str(), "C" | "N" | "O") { "R" } else { "2" }
            }
            1 => "1",   // sp
            _ => "3",
        };

        let tname = format!("{}_{}", name, suffix);
        if type_exists(&tname) {
            types[ia] = tname.clone();
            set_atom[ia] = true;
            for in_ in 0..4 {
                let j = neighs[ia][in_];
                if j < 0 { break; }
                bond_orders[ia * 4 + in_] = 1;
                set_bond[ia * 4 + in_] = true;
            }
        } else {
            // Fallback: try unprefixed element name (e.g. "F", "Cl")
            if type_exists(name) {
                types[ia] = name.clone();
                set_atom[ia] = true;
            }
        }
    }

    // Warn about any atoms that could not be typed
    for ia in 0..natoms {
        if !set_atom[ia] {
            eprintln!("WARNING: atom {} ({}) could not be assigned a UFF type (hybridization={})", ia, elems[ia], hybridization(&elems[ia], neighs[ia].iter().take_while(|&&n| n >= 0).count() as i32));
        }
    }

    types
}

#[inline] fn n_neighs(ng: &[i32; 4]) -> usize { ng.iter().take_while(|&&j| j >= 0).count() }

/// Bond orders for UFF, from types and topology; `orders[ia][k]` belongs to the neighbor `neighs[ia][k]`.
/// Pi atoms: sp2 C and N, terminal O. Some have only one possible partner for a double bond (terminal O, =CH2, chain atom beside a ring).
///  - 2: double bond to such an atom outside rings (C=O, C=C, C=N, N=N), or isolated in a ring (cyclohexene); C or N in cumulenes
///  - 1.5: bond of pi atoms in a ring (also a macrocycle), nitro N-O, conjugated chain; N with 3 neighbors in a ring
///  - 1.41: C-N of amides and of amino groups on sp2 carbon (FireCore UFFbuilder.h:assignUFFtypes_amide)
///  - 1: all else, i.e. also C-C from C=O to a ring or within it, and between a ring and what hangs on it (biphenyl, styrene)
///  - 3: alternating with 1 in sp chains
/// Checked against lengths in data/xyz by tests/uff_bond_orders.rs.
pub fn uff_bond_orders(types: &[String], neighs: &[[i32; 4]]) -> Vec<[f64; 4]> {
    let n = types.len(); assert_eq!(neighs.len(), n, "uff_bond_orders: {n} types, {} neighbor lists", neighs.len());
    let nb = |i: usize| neighs[i].iter().take_while(|&&j| j >= 0).map(|&j| j as usize);
    let is = |i: usize, t: &str| types[i] == t;
    let sp = |i: usize| types[i].ends_with("_1");
    let n3 = |i: usize| is(i, "N_R") && n_neighs(&neighs[i]) == 3;
    let end_o = |i: usize| types[i].starts_with("O_") && n_neighs(&neighs[i]) == 1;
    let nitro = |i: usize| n3(i) && nb(i).filter(|&j| end_o(j)).count() == 2;
    let pi = |i: usize| (types[i].ends_with("_R") || types[i].ends_with("_2")) && (end_o(i) || (!types[i].starts_with("O_") && !n3(i)));
    // A bond is in a ring if it is not a bridge.
    let mut edges = Vec::new(); for i in 0..n { for j in nb(i) { if i < j { edges.push([i as u32, j as u32]); } } }
    let mut bridge = vec![false; edges.len()]; for b in pgraph::bridges::find_bridges(&pgraph::adjacency::build_csr_adj(n, &edges)) { bridge[b as usize] = true; }
    let mut in_ring = vec![[false; 4]; n];
    for (e, b) in edges.iter().zip(&bridge) { for (i, j) in [(e[0], e[1]), (e[1], e[0])] { let k = neighs[i as usize].iter().position(|&x| x == j as i32).unwrap_or_else(|| panic!("uff_bond_orders: atom {j} has no neighbor {i}, but {i} has {j}")); in_ring[i as usize][k] = !b; } }
    let ring_atom = |i: usize| in_ring[i].iter().any(|&r| r);
    // The only atom with which a pi atom can have its double bond; a chain atom prefers the chain to a ring.
    let partner = |i: usize| -> Option<usize> { let one = |ring_too: bool| { let mut it = nb(i).filter(|&j| pi(j) && (ring_too || !ring_atom(j))); match (it.next(), it.next()) { (Some(j), None) => Some(j), _ => None } }; one(true).or_else(|| if ring_atom(i) { None } else { one(false) }) };
    // An sp2 atom without other pi partner must have a double bond to the sp chain it ends (=C=C=CH2).
    let ends_cumulene = |b: usize| pi(b) && !end_o(b) && !nb(b).any(|x| pi(x));
    // Number of atoms of the sp chain on the side of i, when the bond to j is cut, and if it ends as a cumulene; None in a ring of sp atoms.
    let chain = |i: usize, j: usize| { let (mut a, mut from, mut m) = (i, j, 1); while let Some(x) = nb(a).find(|&x| x != from && sp(x)) { if x == i || m > n { return None; } from = a; a = x; m += 1; } Some((m, nb(a).any(|x| x != from && !sp(x) && ends_cumulene(x)))) };
    let order = |i: usize, k: usize| -> f64 {
        let j = neighs[i][k] as usize; let ring = in_ring[i][k];
        if types[i] == "H_" || types[j] == "H_" { return 1.0; }
        if sp(i) && sp(j) { return match (chain(i, j), chain(j, i)) { (Some((a, false)), Some((b, false))) if (a + b) % 2 == 0 => if a % 2 == 1 { 3.0 } else { 1.0 }, _ => 2.0 }; }
        if sp(i) || sp(j) { // even chain: polyyne, single bond to the rest; odd chain: cumulene, double bonds up to its ends
            let (a, b) = if sp(i) { (i, j) } else { (j, i) };
            if n_neighs(&neighs[a]) == 1 { return 3.0; } // C#O
            return if ends_cumulene(b) || pi(b) && chain(a, b).map_or(false, |(m, cum)| m % 2 == 1 || cum) { 2.0 } else { 1.0 };
        }
        if nitro(i) || nitro(j) { return if end_o(i) || end_o(j) { 1.5 } else { 1.0 }; }
        if end_o(i) || end_o(j) { return 2.0; }
        if n3(i) || n3(j) { let (a, b) = if n3(i) { (i, j) } else { (j, i) }; return if n3(b) || !pi(b) { 1.0 } else if nb(b).any(end_o) || !ring { 1.41 } else { 1.5 }; }
        if !(pi(i) && pi(j)) { return 1.0; }
        let (ij, ji) = (partner(i) == Some(j), partner(j) == Some(i));
        let spent = |a: usize, b: usize| (0..4).any(|k| neighs[a][k] >= 0 && neighs[a][k] as usize != b && !in_ring[a][k] && pi(neighs[a][k] as usize) && partner(neighs[a][k] as usize) == Some(a)); // a has its double bond outside of a ring, with another atom than b
        if ring { return if ij && ji { 2.0 } else if types[i].starts_with("N_") || types[j].starts_with("N_") || !(spent(i, j) || spent(j, i)) { 1.5 } else { 1.0 }; }
        if ij || ji { 2.0 } else if spent(i, j) || spent(j, i) || ring_atom(i) || ring_atom(j) { 1.0 } else { 1.5 }
    };
    (0..n).map(|i| std::array::from_fn(|k| if neighs[i][k] >= 0 { order(i, k) } else { 0.0 })).collect()
}

fn type_exists(name: &str) -> bool {
    let known = ["H_", "C_3", "C_R", "C_2", "C_1", "N_3", "N_R", "N_2", "N_1", "O_3", "O_R", "O_2", "O_1", "F", "Cl", "Si3", "P", "S"];
    known.contains(&name)
}

pub fn get_reqh(params: &Params, atype_name: &str) -> [f64; 4] { crate::params::get_reqh(params, atype_name) }
