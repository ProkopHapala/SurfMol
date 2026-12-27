//! Systems and the FIRE reference shared by tests/test_stiff_relax.rs and src/bin/stiff_relax_bench.rs.
use crate::mmffsp3::MmffSp3;
use crate::nonbonded::NonBondedFF;
use crate::raff::{PortParam, RaffState, RaffTopology};
use crate::stiff_relax::{PairFF, StiffFF, ACC};
use crate::stiff_terms::{PortStiff, UffStiff};
use crate::uff::Uff;
use moltopo::{assign_uff::assign_uff_types, molecular::Atoms, params::{get_reqh, Params}, topology::*, xyz::read_xyz};
use numtypes::{Quat4i, Vec3d, VEC3D_ZERO};
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, PartialEq)] pub enum Model { Uff, Mmff, Ports }
pub const MODELS: [Model; 3] = [Model::Uff, Model::Mmff, Model::Ports];
pub struct Sys { pub el: Vec<String>, pub ff: Box<dyn StiffFF>, pub nb: Option<PairFF>, pub x: Vec<Vec3d>, pub mass: Vec<f64>, pub neighs: Vec<Quat4i>, pub reqs: Vec<[f64; 4]> }
pub struct Rng(pub u64);
impl Rng { pub fn f(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0 } pub fn vec(&mut self) -> Vec3d { Vec3d::new(self.f(), self.f(), self.f()) } }

pub fn data() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data") }
pub fn load(name: &str, model: Model) -> Sys { let s = read_xyz(&data().join(format!("xyz/{name}.xyz"))).unwrap_or_else(|e| panic!("load {name}: {e}")); build(s.elems, s.apos, None, model) }
/// Bonds from covalent radii if not given. Mass 12 for all atoms, as usual in relaxation.
pub fn build(el: Vec<String>, x: Vec<Vec3d>, bonds: Option<Vec<[i32; 2]>>, model: Model) -> Sys {
    let n = el.len(); let mut par = Params::new(); let d = data(); par.load_element_types(d.join("ElementTypes.dat")); par.load_atom_types(d.join("AtomTypes.dat")); par.load_bond_types(d.join("BondTypes.dat")); par.load_angle_types(d.join("AngleTypes.dat")); par.load_dihedral_types(d.join("DihedralTypes.dat"));
    let rc: Vec<f64> = el.iter().map(|e| par.get_element_type(e).unwrap_or_else(|| panic!("build: element {e}")).r_cov).collect();
    let bonds = bonds.unwrap_or_else(|| { let mut b = Vec::new(); for i in 0..n { for j in 0..i { if (x[i] - x[j]).norm() < 1.25 * (rc[i] + rc[j]) { b.push([j as i32, i as i32]); } } } b });
    let mut at = Atoms::new(n as i32); at.make_neigh_bs(&bonds); let ng = at.neighs.as_slice().to_vec(); let nbs = at.neigh_bs.as_slice().to_vec(); let ty = assign_uff_types(&el, &ng.iter().map(|q| q.as_array()).collect::<Vec<_>>());
    let mut nb = NonBondedFF::new(n); let reqs: Vec<[f64; 4]> = ty.iter().map(|t| { assert!(par.get_atom_type(t).is_some(), "build: type {t}"); get_reqh(&par, t) }).collect(); nb.reqs.as_mut_slice().copy_from_slice(&reqs); nb.make_second_neighs(&ng, n);
    let mut xs = x.clone(); let ff: Box<dyn StiffFF> = match model {
        Model::Uff => { let mut u = Uff::new(n as i32, &bonds, &build_angles_from_bonds(n as i32, &bonds), &build_dihedrals_from_bonds(&bonds), &build_inversions_from_bonds(n as i32, &bonds)); u.setup_params(&par, &ty, &ng); u.bake_angle_neighs(&ng); u.bake_dihedral_neighs(&ng); u.bake_inversion_neighs(&ng); u.map_atom_interactions(); Box::new(UffStiff::new(u, &ng, &nbs, 1.0)) }
        Model::Mmff => { let mut p = Params::new(); p.load_atom_types(d.join("AtomTypes_MMFFsp3.dat")); p.load_bond_types(d.join("BondTypes.dat")); let (m, pi) = MmffSp3::new(&el, &x, &ng, &p); xs.extend(pi); Box::new(m) }
        Model::Ports => { let mut t = RaffTopology::new(n); t.bond_params = bonds.iter().map(|b| PortParam { k_p: 15.0, l0: (x[b[1] as usize] - x[b[0] as usize]).norm() }).collect(); t.build_neighs_from_bonds(&bonds); t.set_port_geometry_from_reference(&x); Box::new(PortStiff::new(t, RaffState::new(n))) } // bond 30 eV/Å², ports from the input geometry
    };
    Sys { el, ff, nb: Some(PairFF::new(&nb, f64::INFINITY)), x: xs, mass: vec![12.0; n], neighs: ng, reqs }
}
/// All-trans alkane CnH2n+2, tetrahedral angles.
pub fn alkane(nc: usize) -> (Vec<String>, Vec<Vec3d>, Vec<[i32; 2]>) {
    let (a, b) = (1.53 * (2.0f64 / 3.0).sqrt(), 1.53 / 3.0f64.sqrt()); let (mut el, mut x, mut bo) = (vec!["C".to_string(); nc], Vec::new(), Vec::new()); for i in 0..nc { x.push(Vec3d::new(a * i as f64, if i % 2 == 0 { 0.0 } else { b }, 0.0)); if i > 0 { bo.push([i as i32 - 1, i as i32]); } }
    for i in 0..nc { let sg = if i % 2 == 0 { -1.0 } else { 1.0 }; let s3 = 1.0 / 3.0f64.sqrt(); let sq = (2.0f64 / 3.0).sqrt(); let mut hs = vec![Vec3d::new(0.0, sg * s3, sq), Vec3d::new(0.0, sg * s3, -sq)]; if i == 0 { hs.push(Vec3d::new(-sq, -sg * s3, 0.0)); } if i + 1 == nc { hs.push(Vec3d::new(sq, -sg * s3, 0.0)); }
        for h in hs { let c = x[i]; bo.push([i as i32, x.len() as i32]); x.push(c + h * 1.1); el.push("H".into()); } } (el, x, bo)
}
pub fn molecules(ng: &[Quat4i]) -> Vec<usize> { let mut l: Vec<usize> = (0..ng.len()).collect(); loop { let mut ch = false; for i in 0..ng.len() { for j in ng[i].as_array() { if j >= 0 { let m = l[i].min(l[j as usize]); if l[i] != m || l[j as usize] != m { l[i] = m; l[j as usize] = m; ch = true; } } } } if !ch { return l; } } }
/// Move the molecules toward their common center by `d` in total (two molecules: distance of centers decreases by d).
pub fn push_together(s: &mut Sys, d: f64) { let l = molecules(&s.neighs); let n = l.len(); let c = |k: Option<usize>| { let (mut c, mut m) = (VEC3D_ZERO, 0.0); for i in 0..n { if k.map_or(true, |k| l[i] == k) { c.add(s.x[i]); m += 1.0; } } c * (1.0 / m) }; let c0 = c(None); let sh: Vec<Vec3d> = (0..n).map(|i| { let mut u = c0 - c(Some(l[i])); if u.norm() > 1e-6 { u.normalize(); } u * (0.5 * d) }).collect(); for i in 0..n { s.x[i].add(sh[i]); } }
/// Smallest r/R0 of atoms of different molecules.
pub fn min_ratio(s: &Sys) -> f64 { let l = molecules(&s.neighs); let mut m = f64::INFINITY; for i in 0..l.len() { for j in 0..i { if l[i] != l[j] { m = m.min((s.x[i] - s.x[j]).norm() / (s.reqs[i][0] + s.reqs[j][0])); } } } m }

#[derive(Copy, Clone, Debug)] pub struct FireOut { pub n: usize, pub e: f64, pub fmax: f64 }
/// FIRE (Bitzek 2006) on the same energy, every term evaluated each step. The best `dt_max` depends on the forcefield (stability limit of the stiffest bond, about 4-6 fs with mass 12), so try several.
pub fn fire(mut ff: Box<dyn StiffFF>, mut nb: Option<PairFF>, x0: &[Vec3d], mass: &[f64], fconv: f64, nmax: usize, dt_max: f64) -> FireOut {
    let (na, n) = (ff.natoms(), ff.nnodes()); let mut x = x0.to_vec(); let mut v = vec![VEC3D_ZERO; n]; let mut f = v.clone(); let mut g = v.clone(); let ms = |i: usize| if i < na { ACC / mass[i] } else { ACC / 12.0 }; let (mut dt, mut al, mut np) = (1.0f64, 0.1f64, 0);
    let mut o = FireOut { n: 0, e: f64::NAN, fmax: f64::INFINITY };
    for it in 1..=nmax {
        f.fill(VEC3D_ZERO); g.fill(VEC3D_ZERO); let mut e = ff.eval_stiff(&x, &mut f) + ff.eval_soft(&x, &mut g); if let Some(p) = &mut nb { e += p.eval_soft(&x, &mut g, 0.0); e += p.eval_rep(&x, &mut f); } for i in 0..n { f[i].add(g[i]); }
        let fm = f.iter().map(|f| f.norm2()).fold(0.0, f64::max).sqrt(); assert!(e.is_finite() && fm.is_finite(), "fire: not finite at step {it}, dt {dt}"); o = FireOut { n: it, e, fmax: fm }; if fm < fconv { break; }
        let (mut p, mut vv, mut ff2) = (0.0, 0.0, 0.0); for i in 0..n { p += v[i].dot(f[i]); vv += v[i].norm2(); ff2 += f[i].norm2(); }
        if p > 0.0 { let c = al * (vv / ff2).sqrt(); for i in 0..n { v[i] = v[i] * (1.0 - al) + f[i] * c; } np += 1; if np > 5 { dt = (dt * 1.1).min(dt_max); al *= 0.99; } } else { v.fill(VEC3D_ZERO); dt *= 0.5; al = 0.1; np = 0; }
        let mut dm = 0.0f64; for i in 0..n { v[i].add_mul(f[i], dt * ms(i)); dm = dm.max(v[i].norm() * dt); } let s = (0.1 / dm).min(1.0); // displacement per step at most 0.1 Å, needed for colliding atoms
        for i in 0..n { x[i].add_mul(v[i], dt * s); if i >= na { x[i].normalize(); } }
    }
    o
}
