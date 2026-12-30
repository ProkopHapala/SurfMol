//! Systems with the hydrogen-bond model for tests and the benchmark: `crate::stiff_bench::Sys` with sites as particles on springs. Atoms, sites and unit vectors are in `Sys::x`, masses of atoms and sites in `Sys::mass`.
use super::{PnParams, PnSystem};
use crate::mmffsp3::MmffSp3;
use crate::stiff_bench::{data, Model, Sys};
use crate::stiff_relax::{PairFF, StiffFF};
use crate::stiff_terms::UffStiff;
use crate::uff::Uff;
use moltopo::{assign_pn::assign_pn_types, assign_uff::assign_uff_types, molecular::Atoms, params::Params, topology::*, xyz::read_xyz};
use numtypes::{Quat4i, Vec3d, VEC3D_ZERO};

pub struct SysPn { pub sys: Sys, pub pn: PnSystem, pub types: Vec<String> }
/// Atoms with charges, before a model is chosen.
#[derive(Clone)] pub struct Mol { pub el: Vec<String>, pub x: Vec<Vec3d>, pub q: Vec<f64>, pub types: Option<Vec<String>> } // types: of the correction, None: from elements and bonds
/// `data/xyz/name.xyz`, charges as they are there.
pub fn mol_xyz(name: &str) -> Mol { let s = read_xyz(&data().join(format!("xyz/{name}.xyz"))).unwrap_or_else(|e| panic!("mol_xyz {name}: {e}")); Mol { el: s.elems, x: s.apos, q: s.charges, types: None } }
/// Molecule of the fit `data/hbond_pn/mol/name.xyz`: typed, RESP charges.
pub fn mol_fit(name: &str) -> Mol { let s = read_xyz(&data().join(format!("hbond_pn/mol/{name}.xyz"))).unwrap_or_else(|e| panic!("mol_fit {name}: {e}")); Mol { el: s.elems.iter().map(|t| t[..1].to_string()).collect(), x: s.apos, q: s.charges, types: Some(s.elems) } }
impl Mol {
    /// All molecules in one system, `sh`: shift of each copy.
    pub fn copies(&self, sh: &[Vec3d]) -> Mol { let mut m = Mol { el: Vec::new(), x: Vec::new(), q: Vec::new(), types: self.types.as_ref().map(|_| Vec::new()) }; for d in sh { m.el.extend(self.el.iter().cloned()); m.x.extend(self.x.iter().map(|x| *x + *d)); m.q.extend(&self.q); if let (Some(t), Some(s)) = (&mut m.types, &self.types) { t.extend(s.iter().cloned()); } } m }
    pub fn bonds(&self, par: &Params) -> Vec<[i32; 2]> { let rc: Vec<f64> = self.el.iter().map(|e| par.get_element_type(e).unwrap_or_else(|| panic!("Mol::bonds: element '{e}'")).r_cov).collect(); let x = &self.x; let mut b = Vec::new(); for i in 0..x.len() { for j in 0..i { if (x[i] - x[j]).norm() < 1.25 * (rc[i] + rc[j]) { b.push([j as i32, i as i32]); } } } b }
}
/// Tables: UFF, MMFFsp3 with the fitted types, parameters of the correction.
pub fn tables() -> (Params, Params, PnParams) {
    let d = data(); let mut par = Params::new(); par.load_element_types(d.join("ElementTypes.dat")); par.load_atom_types(d.join("AtomTypes.dat")); par.load_bond_types(d.join("BondTypes.dat")); par.load_angle_types(d.join("AngleTypes.dat")); par.load_dihedral_types(d.join("DihedralTypes.dat"));
    let mut at = Params::new(); at.load_atom_types(d.join("AtomTypes_MMFFsp3.dat")); at.load_bond_types(d.join("BondTypes.dat")); (par, at, PnParams::load(&d.join("hbond_pn/EpairTypes.dat")))
}
pub const MASS: f64 = 12.0;
/// Topology and types of a molecule, `uff` of its atoms only.
pub struct Parts { pub at: Params, pub ng: Vec<Quat4i>, pub nbs: Vec<Quat4i>, pub types: Vec<String>, pub pn: PnSystem, pub uff: Uff }
pub fn parts(mol: &Mol) -> Parts {
    let n = mol.el.len(); let (par, at, pnp) = tables(); let bonds = mol.bonds(&par); let mut a = Atoms::new(n as i32); a.make_neigh_bs(&bonds); let (ng, nbs) = (a.neighs.as_slice().to_vec(), a.neigh_bs.as_slice().to_vec()); let g: Vec<[i32; 4]> = ng.iter().map(|q| q.as_array()).collect();
    let ut = assign_uff_types(&mol.el, &g); let types = mol.types.clone().unwrap_or_else(|| assign_pn_types(&mol.el, &g, &ut).unwrap_or_else(|e| panic!("pn::bench::parts: {e}")).0); let pn = PnSystem::build(&types, &mol.q, &bonds, &at, &pnp);
    let mut u = Uff::new(n as i32, &bonds, &build_angles_from_bonds(n as i32, &bonds), &build_dihedrals_from_bonds(&bonds), &build_inversions_from_bonds(n as i32, &bonds)); u.setup_params(&par, &ut, &ng); u.bake_angle_neighs(&ng); u.bake_dihedral_neighs(&ng); u.bake_inversion_neighs(&ng); u.map_atom_interactions(); Parts { at, ng, nbs, types, pn, uff: u }
}
pub fn build_pn(mol: &Mol, model: Model, mass_site: f64) -> SysPn {
    let n = mol.el.len(); let Parts { at, ng, nbs, types, pn, uff: u } = parts(mol);
    let ff: Box<dyn StiffFF> = match model {
        Model::Uff => Box::new(UffStiff::new_pn(&u, &ng, &nbs, 1.0, &pn, &types, &at)),
        Model::Mmff => Box::new(MmffSp3::new_pn(&mol.el, &types, &mol.x, &ng, &at, &pn).0),
        Model::Ports => panic!("build_pn: sites on rigid atoms with ports are not implemented") };
    let mut x = mol.x.clone(); let mut u = vec![VEC3D_ZERO; ff.nnodes() - n]; ff.init_units(&x, &mut u); x.extend(u); let mut mass = vec![MASS; n]; mass.resize(n + pn.nsites(), mass_site);
    SysPn { sys: Sys { el: mol.el.clone(), ff, nb: Some(PairFF::new_pn(&pn, f64::INFINITY)), x, mass, neighs: ng, reqs: pn.reqs[..n].to_vec() }, pn, types }
}
