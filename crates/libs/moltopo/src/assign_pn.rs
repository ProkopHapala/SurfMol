//! Atom types of the PN hydrogen-bond correction (Paolo Nicolini's "big" set: N1-N7, O1-O4, H1-H8) from elements, bonds and UFF types.
//! The types were fitted on ten small molecules (data/hbond_pn/mol). Three outcomes per atom, never mixed up:
//!  - fit: the atom and its bonded neighbors are as in a fit molecule; what hangs on the neighbors may differ (HCOOH -> any R-COOH)
//!  - extrapolated: not in the fit, but FireCore uses a fitted type for it; the atom is returned in the list of `PnExtrapolated`
//!  - refused: neither; error naming the atom. Paolo's scope: FireCore/tests/HBond_MD/reply_to_prokop_hbond_MD.md, sections 4, 5

/// Atom typed by a fitted type outside of its fit environment; to be shown to the user.
#[derive(Clone, Debug)]
pub struct PnExtrapolated { pub ia: usize, pub typ: &'static str, pub why: &'static str }

/// Type of a hetero atom, type of the hydrogens on it, and the reason if it is an extrapolation.
type Host = (&'static str, &'static str, Option<&'static str>);

// Sources: [nb] = FireCore tests/tMMFF/epair/epair_system.py:_assign_paolo_nucleobase_types, [xyl] = :make_xylitol_paolo there, [ala] = FireCore tests/HBond_MD/decaalanine.xyz (typed file, no code)
const X_NH2_RING: &str = "NH2 on a nucleobase-like ring: imine N4/H5 [nb]; N4 has a lone-pair site, this N is conjugated and has none in plane";
const X_NH_RING:  &str = "N-H in a ring with other hetero atoms or C=O: pyridine N3/H5 [nb]; N3 has a lone-pair site, but this N has H in its place";
const X_N_RING:   &str = "bare N in a ring with other hetero atoms: pyridine N3 [nb]";
const X_UREIDE:   &str = "imide N-H with one C=O between two N (uracil N3): maleimide N6/H5; [nb] has N3/H5";
const X_O_UREA:   &str = "C=O between two N: O3 [nb]";
const X_ALCOHOL:  &str = "alcohol O-H: carboxylic acid O2/H8 [xyl]";
const X_PHENOL:   &str = "O-H on sp2 carbon (phenol, enol): carboxylic acid O2/H8 [nb]";
const X_AMINE:    &str = "primary alkyl amine: ammonia N1/H1 [ala]";
const X_PEPTIDE:  &str = "secondary amide (peptide): formamide N7/H6 [ala]";

/// Assign PN types. `neighs` as in `assign_uff_types` (-1 padded), `uff` = its result. Returns types and the extrapolated atoms; Err lists all atoms without a type.
pub fn assign_pn_types(elems: &[String], neighs: &[[i32; 4]], uff: &[String]) -> Result<(Vec<String>, Vec<PnExtrapolated>), String> {
    let n = elems.len(); assert!(neighs.len() == n && uff.len() == n, "assign_pn_types: {n} elements, {} neighbor lists, {} UFF types", neighs.len(), uff.len());
    let nb = |i: usize| neighs[i].iter().take_while(|&&j| j >= 0).map(|&j| j as usize);
    let nn = |i: usize| nb(i).count();
    let count = |i: usize, e: &str| nb(i).filter(|&j| elems[j] == e).count();
    let is = |i: usize, e: &str| elems[i] == e;
    let sp2c = |i: usize| is(i, "C") && nn(i) == 3;
    let end_o = |i: usize| is(i, "O") && nn(i) == 1;
    let co = |i: usize| sp2c(i) && nb(i).filter(|&j| end_o(j)).count() == 1; // carbonyl C
    let only_ch = |c: usize, skip: usize| nb(c).all(|j| j == skip || end_o(j) || is(j, "C") || is(j, "H")); // besides `skip` and the carbonyl O, c has only C, H
    let nitrile = |c: usize| is(c, "C") && nn(c) == 2 && nb(c).any(|j| is(j, "N") && nn(j) == 1) && nb(c).any(|j| is(j, "C") || is(j, "H"));

    // Aromatic: 5- or 6-ring of sp2 atoms with 6 pi electrons: C 1, C of C=O 0, bare N 1, N with 3 neighbors 2, O 2. So pyrrole, pyridine, azoles and nucleobases (as FireCore [nb]) are, maleimide (4) is not, as in the fit files.
    // An exocyclic C=C is not recognized (p-quinodimethane counts as aromatic); it only decides between C_R and C_2, which have no correction.
    let pi = |i: usize| match (elems[i].as_str(), nn(i)) { ("C", 3) => Some(if co(i) { 0 } else { 1 }), ("N", 2) => Some(1), ("N", 3) if uff[i] == "N_R" => Some(2), ("O", 2) => Some(2), _ => None };
    let rings: Vec<Vec<usize>> = small_rings(neighs).into_iter().filter(|r| r.iter().map(|&i| pi(i)).sum::<Option<i32>>() == Some(6)).collect();
    let arom = |i: usize| rings.iter().any(|r| r.contains(&i));
    let hetero_free = |i: usize, size: usize| rings.iter().any(|r| r.len() == size && r.contains(&i) && r.iter().all(|&j| j == i || is(j, "C")));

    let host = |i: usize| -> Result<Host, &'static str> {
        let (nh, nc) = (count(i, "H"), count(i, "C")); let c = nb(i).find(|&j| is(j, "C"));
        if nh + nc != nn(i) || nn(i) == 0 { return Err("bonded to something else than C and H (nitro, N-N, N-O, ...), or not bonded"); }
        match (elems[i].as_str(), nn(i), nh) {
            ("O", 2, 2) => Ok(("O1", "H7", None)), // water
            ("O", 2, 1) => { let c = c.expect("O-H has a C");
                if co(c) { if only_ch(c, i) { Ok(("O2", "H8", None)) } else { Err("O-H of a carbonic or carbamic acid") } } // carboxylic acid (formic); also FireCore epair_system.py:make_diacid_fragment
                else if uff[c] == "C_3" { Ok(("O2", "H8", Some(X_ALCOHOL))) }
                else if sp2c(c) { Ok(("O2", "H8", Some(X_PHENOL))) } else { Err("O-H on this carbon is not in the fit") } }
            ("O", 2, _) => Err("ether, ester or furan O is not in the fit"),
            ("O", 1, 0) => { let c = c.expect("O has a C"); if !co(c) { return Err("terminal O, but not a single C=O on sp2 carbon (carboxylate, CO, CO2)"); }
                let (x_n, x_o, x_oh) = (count(c, "N"), count(c, "O") - 1, nb(c).filter(|&j| is(j, "O") && j != i && count(j, "H") == 1).count());
                match (x_n, x_o) { _ if x_n + x_o + count(c, "C") + count(c, "H") != 2 => Err("C=O with other neighbors than C, H, N, O"),
                    (0, 0) | (1, 0) => Ok(("O3", "", None)), // carbonyl of formaldehyde; of formamide, maleimide
                    (0, 1) if x_oh == 1 => Ok(("O4", "", None)), // carbonyl of carboxylic acid
                    (2, 0) => Ok(("O3", "", Some(X_O_UREA))), _ => Err("C=O of ester, carbamate or carbonate is not in the fit") } }
            ("N", 3, 3) => Ok(("N1", "H1", None)), // ammonia
            ("N", 3, 2) => { let c = c.expect("NH2 has a C");
                if co(c) { if only_ch(c, i) { Ok(("N7", "H6", None)) } else { Err("NH2 of urea or carbamate is not in the fit") } } // primary amide (formamide)
                else if uff[c] == "C_3" { Ok(("N1", "H1", Some(X_AMINE))) }
                else if arom(c) && nb(c).any(|j| is(j, "N") && nn(j) == 2) { Ok(("N4", "H5", Some(X_NH2_RING))) } // C2 of guanine, C6 of adenine, C4 of cytosine
                else { Err("NH2 on this carbon (aniline, enamine, ...) is neither in the fit nor in FireCore's molecules") } }
            ("N", 3, 1) => { let nco = nb(i).filter(|&j| co(j)).count();
                if nco == 2 { return if nb(i).all(|j| !co(j) || only_ch(j, i)) { Ok(("N6", "H5", None)) } else if arom(i) { Ok(("N6", "H5", Some(X_UREIDE))) } else { Err("N-H of an open or non-aromatic ureide is not in the fit") }; } // imide (maleimide)
                if hetero_free(i, 5) { return Ok(("N5", "H4", None)); } // pyrrole, also fused (indole)
                if arom(i) { return Ok(("N3", "H5", Some(X_NH_RING))); }
                if nco == 1 && nb(i).all(|j| is(j, "H") || co(j) && only_ch(j, i) || uff[j] == "C_3") { return Ok(("N7", "H6", Some(X_PEPTIDE))); }
                Err("secondary amine or other N-H is neither in the fit nor in FireCore's molecules") }
            ("N", 3, _) => Err("N with 3 carbons (tertiary amine or amide, glycosidic N) is neither in the fit nor in FireCore's molecules"),
            ("N", 2, 1) => { let c = c.expect("=N-H has a C"); if sp2c(c) && only_ch(c, i) { Ok(("N4", "H3", None)) } else { Err("=N-H of amidine, ... is not in the fit") } } // imine (methanimine)
            ("N", 2, 0) => if hetero_free(i, 6) { Ok(("N3", "", None)) } else if arom(i) { Ok(("N3", "", Some(X_N_RING))) } else { Err("C=N-C outside of an aromatic ring is not in the fit") }, // pyridine
            ("N", 1, 0) => if nitrile(c.expect("N has a C")) { Ok(("N2", "", None)) } else { Err("terminal N, but not a nitrile R-C#N") }, // HCN
            _ => Err("this number of neighbors is not in the fit (ammonium, radical, ...)"),
        }
    };

    let (mut types, mut extra, mut bad) = (Vec::with_capacity(n), Vec::new(), Vec::new());
    for i in 0..n {
        let r: Result<(&'static str, Option<&'static str>), &'static str> = match elems[i].as_str() {
            "O" | "N" => host(i).map(|h| (h.0, h.2)),
            "H" if nn(i) != 1 => Err("H must have one neighbor"),
            "H" => { let j = nb(i).next().expect("one neighbor"); match elems[j].as_str() {
                "C" => Ok((if nitrile(j) { "H2" } else { "H_" }, None)), // C-H of HCN; other C-H has no correction
                "O" | "N" => host(j).map(|h| (h.1, h.2)).map_err(|_| "polar H on an atom without a type"),
                _ => Err("H on this element is not in the fit") } }
            "C" => match uff[i].as_str() { "C_3" => Ok(("C_3", None)), "C_1" => Ok(("C_1", None)),
                "C_R" | "C_2" => Ok((if arom(i) && !co(i) { "C_R" } else { "C_2" }, None)), // assign_uff_types has C_R for all sp2 C; fit files and [nb]: C=O and C outside of aromatic rings is C_2
                _ => Err("C with an unexpected UFF type") },
            _ => Err("element is not in the fit (H, C, N, O)"),
        };
        match r {
            Ok((t, why)) => { types.push(t.to_string()); if let Some(why) = why { extra.push(PnExtrapolated { ia: i, typ: t, why }); } }
            Err(why) => bad.push(format!("  atom {i} {} (UFF {}, neighbors: {}): {why}", elems[i], uff[i], nb(i).map(|j| format!("{}{j}", elems[j])).collect::<Vec<_>>().join(" "))),
        }
    }
    if bad.is_empty() { Ok((types, extra)) } else { Err(format!("assign_pn_types: no PN type for {} of {n} atoms:\n{}", bad.len(), bad.join("\n"))) }
}

/// All cycles of 5 or 6 atoms, each once (starts at its lowest atom, in the direction of the lower second atom).
fn small_rings(neighs: &[[i32; 4]]) -> Vec<Vec<usize>> {
    fn walk(path: &mut Vec<usize>, neighs: &[[i32; 4]], out: &mut Vec<Vec<usize>>) {
        let (i0, i) = (path[0], path[path.len() - 1]);
        for &j in neighs[i].iter().take_while(|&&j| j >= 0) { let j = j as usize;
            if j == i0 && path.len() >= 5 && path[1] < i { out.push(path.clone()); }
            if j > i0 && path.len() < 6 && !path.contains(&j) { path.push(j); walk(path, neighs, out); path.pop(); }
        }
    }
    let mut out = Vec::new(); for i in 0..neighs.len() { walk(&mut vec![i], neighs, &mut out); } out
}
