//! UFF and non-bonded energies against their forces (F = -dE/dx numerically, term by term), and relaxed benzene.
//! Found by this check on 2026-12-25: bond and non-bonded energies counted twice, c1*cos(theta) missing in the angle energy.
use moltopo::{assign_uff::{assign_uff_types, get_reqh}, builder::Builder, params::Params, xyz::read_xyz};
use molff::nonbonded::{BroadPhase, NonBondedFF};
use numtypes::Vec3d;
use std::path::PathBuf;
use surfmol::mol_world::{BondedFFMode, MolWorld};

const TERMS: [&str; 6] = ["bond", "angle", "dihedral", "inversion", "nonbonded", "nonbonded broad"];

fn data() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data") }

/// Benzene with UFF parameters by atom types.
fn benzene() -> MolWorld {
    let mut p = Params::new();
    p.load_element_types(data().join("ElementTypes.dat")); p.load_atom_types(data().join("AtomTypes.dat")); p.load_bond_types(data().join("BondTypes.dat")); p.load_angle_types(data().join("AngleTypes.dat")); p.load_dihedral_types(data().join("DihedralTypes.dat"));
    let s = read_xyz(&data().join("xyz/benzene.xyz")).expect("benzene.xyz");
    let radii: Vec<f64> = s.elems.iter().map(|e| p.get_element_type(e).expect("element").r_cov).collect();
    let mut w = MolWorld::from_topology(&Builder::from_positions_and_radii(&s.apos, &s.elems, &radii, 0.4).bake());
    w.make_neigh_bs(); w.bake_angle_neighs(); w.bake_dihedral_neighs(); w.bake_inversion_neighs(); w.map_atom_interactions();
    let types = assign_uff_types(&s.elems, &w.dyn_atoms.neighs().iter().map(|q| q.as_array()).collect::<Vec<_>>());
    w.setup_uff_params(&p, &types);
    w.bonded_mode = BondedFFMode::Uff;
    let n = w.natoms();
    let mut nb = NonBondedFF::new(n); nb.make_second_neighs(w.dyn_atoms.neighs(), n); nb.set_cutoff(1e3); // no cutoff: the energy would jump there
    for i in 0..n { let mut r = get_reqh(&p, &types[i]); r[2] = s.charges[i]; nb.reqs.as_mut_slice()[i] = r; }
    nb.make_plqs(2.0); w.nonbonded = Some(nb);
    w
}

fn energy(w: &mut MolWorld, bp: Option<&BroadPhase>) -> f64 { let e = match bp { Some(b) => w.eval_forces_broad(b), None => w.eval_forces() }; e.0 + e.1 + e.2 + e.3 + e.4 + e.5 }

#[test]
fn forces_are_energy_gradients() {
    for (it, name) in TERMS.iter().enumerate() {
        let mut w = benzene(); let n = w.natoms(); let x = |i: usize| i as f64;
        if it != 0 { w.uff.bon_params.as_mut_slice().iter_mut().for_each(|p| p[0] = 0.0); }
        w.uff.ang_params.as_mut_slice().iter_mut().enumerate().for_each(|(i, p)| *p = if it == 1 { [2.0 + 0.1 * x(i), 0.5, 0.4, 0.3, -0.7] } else { [0.0; 5] }); // all Fourier coefficients, benzene alone has c1 = c2 = 0
        if it != 2 { w.uff.dih_params.as_mut_slice().iter_mut().for_each(|p| p[0] = 0.0); }
        if it != 3 { w.uff.inv_params.as_mut_slice().iter_mut().for_each(|p| p[0] = 0.0); }
        if it < 4 { w.nonbonded = None; }
        for (i, p) in w.dyn_atoms.atoms.apos.as_mut_slice().iter_mut().enumerate() { p.add(Vec3d::new((x(i) * 1.7).sin(), (x(i) * 2.3).cos(), (x(i) * 3.1).sin()) * 0.1); }
        let bp = (it == 5).then(|| { let mut b = BroadPhase::new(vec![[0, 5], [5, n as u32]], 1e3); b.rebuild(w.dyn_atoms.apos()); b }); // two clusters, so pairs within and between them are met
        let e = energy(&mut w, bp.as_ref()); let f: Vec<Vec3d> = w.dyn_atoms.fapos.as_slice()[..n].to_vec();
        let (h, mut worst, mut fmax) = (1e-5, 0.0f64, 0.0f64);
        for i in 0..n { for (k, d) in [Vec3d::new(h, 0.0, 0.0), Vec3d::new(0.0, h, 0.0), Vec3d::new(0.0, 0.0, h)].into_iter().enumerate() {
            let p0 = w.dyn_atoms.apos()[i]; let mut ee = [0.0; 2];
            for (s, sgn) in [1.0, -1.0].into_iter().enumerate() { w.dyn_atoms.atoms.apos.as_mut_slice()[i] = p0 + d * sgn; ee[s] = energy(&mut w, bp.as_ref()); }
            w.dyn_atoms.atoms.apos.as_mut_slice()[i] = p0;
            let fi = [f[i].x, f[i].y, f[i].z][k]; worst = worst.max((fi + (ee[0] - ee[1]) / (2.0 * h)).abs()); fmax = fmax.max(fi.abs());
        } }
        println!("{name:16} E {e:9.5} eV  max|F| {fmax:.3e}  worst |F + dE/dx| {worst:.1e} eV/A");
        assert!(fmax > 1e-4, "{name}: term is switched off, nothing was tested (max|F| = {fmax:e})");
        assert!(worst < 1e-6 * fmax.max(1.0), "{name}: force is not the gradient of the energy: worst {worst:e}, max|F| {fmax:e}");
    }
}

/// The clustered evaluation is only a faster way to the same sum, also for the exclusions of atoms late in their molecule and for a molecule split into clusters.
#[test]
fn broad_phase_keeps_exclusions() {
    let mut w = benzene(); w.uff.bon_params.as_mut_slice().iter_mut().for_each(|p| p[0] = 0.0); w.uff.ang_params.as_mut_slice().iter_mut().for_each(|p| p[0] = 0.0);
    let n = w.natoms(); let e0 = energy(&mut w, None); let f0: Vec<Vec3d> = w.dyn_atoms.fapos.as_slice()[..n].to_vec();
    for ranges in [vec![[0, n as u32]], vec![[0, 5], [5, n as u32]], vec![[0, 3], [3, 7], [7, n as u32]]] {
        let mut b = BroadPhase::new(ranges.clone(), 1e3); b.rebuild(w.dyn_atoms.apos());
        let e = energy(&mut w, Some(&b)); let df = (0..n).map(|i| (w.dyn_atoms.fapos.as_slice()[i] - f0[i]).norm()).fold(0.0, f64::max);
        println!("clusters {ranges:?}: E {e:.6} eV, all pairs {e0:.6} eV, largest force difference {df:.1e} eV/A");
        assert!((e - e0).abs() < 1e-10 && df < 1e-10, "clusters {ranges:?}: E {e} instead of {e0}, force difference {df}");
    }
}

#[test]
fn relaxed_benzene_is_flat_and_unstrained() {
    let mut w = benzene(); w.nonbonded = None; let n = w.natoms(); let mut e = w.eval_forces();
    for _ in 0..5000 {
        e = w.eval_forces();
        if (0..n).map(|i| w.dyn_atoms.fapos.as_slice()[i].dot(w.dyn_atoms.vapos.as_slice()[i])).sum::<f64>() < 0.0 { w.dyn_atoms.clean_velocity(); }
        for i in 0..n { w.move_atom_md(i, 0.02, 1000.0, 1.0); }
    }
    let a = w.dyn_atoms.apos(); let mut dmax = 0.0f64;
    for g in w.uff.ang_atoms.as_slice() { let (u, v) = (a[g[0] as usize] - a[g[1] as usize], a[g[2] as usize] - a[g[1] as usize]); dmax = dmax.max(((u.dot(v) / (u.norm() * v.norm())).acos().to_degrees() - 120.0).abs()); }
    println!("E (bond, angle, dihedral, inversion) = {:.2e} {:.2e} {:.2e} {:.2e} eV, largest deviation from 120 deg: {dmax:.1e}, C-C {:.4} A", e.0, e.1, e.2, e.3, (a[1] - a[0]).norm());
    let cc = (a[1] - a[0]).norm(); assert!((cc - 1.3793).abs() < 1e-3, "C-C {cc} A, UFF with bond order 1.5: 2*0.729*(1 - 0.1332*ln 1.5) = 1.3793 A");
    assert!(dmax < 1e-3, "angles deviate from 120 deg by {dmax}");
    for (t, x) in TERMS.iter().zip([e.0, e.1, e.2, e.3]) { assert!(x.abs() < 1e-8, "{t} energy of unstrained benzene is {x} eV"); }
}
