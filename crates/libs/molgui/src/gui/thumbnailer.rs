use numtypes::Vec3d;
use moltopo::params::Params;
use slimgl::{math::V3, rgbf, Camera, GraphView, Stick};

/// Bonds by covalent radii (r_i + r_j + 0.4 A), at most the 4 closest partners j>i of each atom i.
pub fn bonds_by_radii(apos: &[Vec3d], elems: &[String], params: &Params) -> Vec<[usize; 2]> {
    let radii: Vec<f64> = elems.iter().map(|el| params.get_element_type(el).map(|et| et.r_cov).unwrap_or(1.0)).collect();
    let mut bonds = Vec::new(); let mut near: Vec<(usize, f64)> = Vec::new();
    for i in 0..apos.len() {
        near.clear();
        for j in (i + 1)..apos.len() { let r2 = Vec3d::set_sub(apos[j], apos[i]).norm2(); let rc = radii[i] + radii[j] + 0.4; if r2 < rc * rc { near.push((j, r2)); } }
        near.sort_by(|a, b| a.1.total_cmp(&b.1));
        bonds.extend(near.iter().take(4).map(|&(j, _)| [i, j]));
    }
    bonds
}

/// A static molecule ready for drawing: xyz + radius, colours, sticks. Make it once, `show` it in any `GraphView`.
pub struct MolPic { pub balls: Vec<[f32; 4]>, points: Vec<[u32; 2]>, sticks: Vec<Stick> }
impl MolPic {
    /// Radii are `r_vdw * 0.3`, sticks 0.1 A in the colours of their atoms.
    pub fn new(apos: &[Vec3d], elems: &[String], bonds: &[[usize; 2]], params: &Params) -> Self {
        assert_eq!(apos.len(), elems.len(), "MolPic: {} positions, {} elements", apos.len(), elems.len());
        let color: Vec<u32> = elems.iter().map(|e| { let c = params.element_color_f32(e); rgbf(c[0], c[1], c[2]) }).collect();
        let balls = apos.iter().zip(elems).map(|(p, e)| { let [x, y, z]: V3 = super::view::v3(*p); [x, y, z, params.get_element_type(e).map(|t| t.r_vdw as f32).unwrap_or(1.7) * 0.3] }).collect();
        let sticks = bonds.iter().map(|&[i, j]| Stick { cj: color[j], ..Stick::new(i, j, 0.1, color[i]) }).collect();
        MolPic { balls, points: color.iter().enumerate().map(|(i, &c)| [i as u32, c]).collect(), sticks }
    }
    pub fn show(&self, v: &mut GraphView) { v.set_pos(&self.balls); v.set_points(&self.points); v.set_sticks(&self.sticks); }
    /// Picture in the rectangle `r` of the bound target: longest axis horizontal, shortest towards the viewer.
    pub fn thumbnail(&self, v: &mut GraphView, cam: &mut Camera, r: [i32; 4]) { self.show(v); cam.viewport(r); cam.align(&self.balls); v.draw(cam); }
}
