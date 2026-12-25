//! Glue between SurfMol data (f64 positions, float colours) and slimgl, shared by the editor and the viewers: conversions, mouse, picking rays, probe-energy map.
use std::rc::Rc;
use numtypes::Vec3d;
use slimgl::{field, math::*, sys::key, *};

/// Width of helper lines in pixels.
pub const LW: f32 = 1.5;

#[inline(always)] pub fn v3(p: Vec3d) -> V3 { [p.x as f32, p.y as f32, p.z as f32] }
#[inline(always)] pub fn v3d(p: V3) -> Vec3d { Vec3d::new(p[0] as f64, p[1] as f64, p[2] as f64) }
/// Packed 0xAARRGGBB colour from floats.
pub fn rgba(c: [f32; 4]) -> u32 { alpha(rgbf(c[0], c[1], c[2]), (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u32) }

/// Command line without the program name and without the options read by `slimgl::Window::from_args` (`--shot file --frames N --size WxH`).
pub fn app_args() -> Vec<String> {
    let mut out = vec![]; let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() { if matches!(a.as_str(), "--shot" | "--frames" | "--size") { it.next(); } else { out.push(a); } }
    out
}

/// Mouse of all SurfMol views: right drag orbits, middle or Shift+left drag pans, wheel zooms. Keys are left to the program (`Camera::handle` would take P).
pub fn cam_mouse(cam: &mut Camera, e: &Event, mods: u16) -> bool {
    match *e {
        Event::MouseMove { dx, dy, buttons, .. } if buttons & 1 != 0 && mods & key::SHIFT != 0 => { cam.pan(dx, dy); true }
        Event::MouseMove { .. } | Event::Wheel { .. } => cam.handle(e, 0),
        _ => false,
    }
}

/// Mouse ray meets the plane z=0; None if parallel or behind the eye.
pub fn mouse_z0(cam: &Camera, m: [f32; 2]) -> Option<Vec3d> {
    let (ro, rd) = cam.ray(m[0], m[1]);
    if rd[2].abs() < 1e-6 { return None; }
    let t = -ro[2] / rd[2];
    if t < 0.0 { return None; }
    let p = madd(ro, rd, t);
    Some(Vec3d::new(p[0] as f64, p[1] as f64, 0.0))
}

/// Point under the mouse at the depth of `p`.
pub fn mouse_at_depth(cam: &Camera, m: [f32; 2], p: V3) -> V3 { let (ro, rd) = cam.ray(m[0], m[1]); madd(ro, rd, dot(sub(p, ro), cam.fwd()) / dot(rd, cam.fwd())) }

/// Spring pulling `p` perpendicularly towards the mouse ray (FireCore getForceSpringRay).
pub fn spring_ray(p: Vec3d, ro: V3, rd: V3, k: f64) -> Vec3d { let rd = v3d(rd); let dp = p - v3d(ro); (dp - rd * rd.dot(dp)) * (-k) }

/// Energy of a probe atom on the square -ext..ext in the plane z: attractive blue, zero white, repulsive red, saturated at +-emax.
pub struct ProbeMap { pub field: Field, pub dirty: bool, n: usize, ext: f64, buf: Vec<f32> }
impl ProbeMap {
    pub fn new(gl: &Rc<Gl>, n: usize, ext: f64, emax: f32) -> Self {
        let field = Field::new(gl, n, n); field.set_ramp(field::BLUE_RED); field.set_range(-emax, emax); field.set_smooth(true);
        ProbeMap { field, dirty: true, n, ext, buf: vec![0.0; n * n] }
    }
    /// Sample `e(x, y)` at the texel centres, only if `dirty`.
    pub fn update(&mut self, e: impl Fn(f64, f64) -> f64) {
        if !std::mem::take(&mut self.dirty) { return; }
        let x = |i: usize| self.ext * (2.0 * (i as f64 + 0.5) / self.n as f64 - 1.0);
        for iy in 0..self.n { for ix in 0..self.n { self.buf[iy * self.n + ix] = e(x(ix), x(iy)) as f32; } }
        self.field.set(&self.buf);
    }
    pub fn draw(&self, cam: &Camera, z: f32, alpha: f32) { let e = self.ext as f32; self.field.draw3(cam, [-e, -e, z], [2.0 * e, 0.0, 0.0], [0.0, 2.0 * e, 0.0], 0.0, alpha); }
}
