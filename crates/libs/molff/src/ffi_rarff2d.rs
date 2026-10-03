//! FFI (extern "C") handle API over `Rarff2d` for Python/ctypes use.
//! Drives invPPAFM graph-repair physics feedback; contract defined in
//! invPPAFM `export_invAFM/surfmol_forcefields.md` §8.2.
//!
//! Data contract: all arrays are `f64`, C-contiguous; `types` is `u8`
//! (0=SP2 trigonal, 1=SP3 tetragonal). `zc` is the unit-complex orientation
//! (cos phi, sin phi) — NOT the angle. Build with `crate-type = ["rlib",
//! "cdylib"]` in molff/Cargo.toml -> `libmolff.so`.
//!
//! Panics across `extern "C"` abort the process (fail-loud by design).
#![allow(clippy::missing_safety_doc)]

use crate::rarff2d::{Rarff2d, Ring2d, TYPE_H, TYPE_SP2, TYPE_SP3};
use numtypes::Vec2d;

fn ffs<'a>(h: *mut Rarff2d) -> &'a mut Rarff2d {
    assert!(!h.is_null(), "rarff2d: null handle");
    unsafe { &mut *h }
}

/// `n` atoms, `types[i]` in {0=SP2,1=SP3}. pos/zc zero-initialized —
/// call rarff2d_set_state before eval.
#[no_mangle]
pub extern "C" fn rarff2d_new(n: i32, types: *const u8) -> *mut Rarff2d {
    assert!(!types.is_null(), "rarff2d_new: null types");
    let n = n as usize;
    let ty = unsafe { std::slice::from_raw_parts(types, n) };
    let types = ty.iter().map(|&t| match t { 0 => TYPE_SP2, 1 => TYPE_SP3, 2 => TYPE_H, _ => panic!("rarff2d_new: bad type {t}") }).collect();
    Box::into_raw(Box::new(Rarff2d::new(types, vec![Vec2d::new(0.0, 0.0); n])))
}

#[no_mangle]
pub extern "C" fn rarff2d_free(h: *mut Rarff2d) {
    if !h.is_null() { drop(unsafe { Box::from_raw(h) }); }
}

/// pos: (n,2) Angstrom; zc: (n,2) unit-complex orientations.
#[no_mangle]
pub extern "C" fn rarff2d_set_state(h: *mut Rarff2d, pos: *const f64, zc: *const f64) {
    let f = ffs(h);
    let n = f.natom();
    let pos = unsafe { std::slice::from_raw_parts(pos as *const Vec2d, n) };
    let zc = unsafe { std::slice::from_raw_parts(zc as *const Vec2d, n) };
    for i in 0..n {
        f.pos[i] = pos[i];
        let l = zc[i].norm();
        assert!(l.is_finite() && l > 1e-9, "rarff2d_set_state: atom {i} zc not unit: {zc:?}");
        f.zc[i] = Vec2d::new(zc[i].x / l, zc[i].y / l);
    }
}

/// E = eval(); fills f (n,2), torq (n), eatom (n). Caller preallocates.
#[no_mangle]
pub extern "C" fn rarff2d_eval(h: *mut Rarff2d, f: *mut f64, torq: *mut f64, eatom: *mut f64) -> f64 {
    let ff = ffs(h);
    let e = ff.eval();
    let n = ff.natom();
    if !f.is_null() {
        let f = unsafe { std::slice::from_raw_parts_mut(f as *mut Vec2d, n) };
        for i in 0..n { f[i] = ff.force[i]; }
    }
    if !torq.is_null() { unsafe { std::slice::from_raw_parts_mut(torq, n).copy_from_slice(&ff.torq); } }
    if !eatom.is_null() { unsafe { std::slice::from_raw_parts_mut(eatom, n).copy_from_slice(&ff.eatom); } }
    e
}

/// Orientation-relaxed eval: `iters` x { eval; step_gd(dt, 0, dphi) } (positions
/// frozen, only zc rotates), then a final eval -> E_min(phi) with F, eatom.
/// By the envelope theorem the returned F is -dE_min/dpos — the gradient a
/// downstream loss wants for `x += lr * F` semantics.
#[no_mangle]
pub extern "C" fn rarff2d_eval_oriented(h: *mut Rarff2d, iters: i32, dt: f64, dphi: f64, f: *mut f64, eatom: *mut f64) -> f64 {
    let ff = ffs(h);
    for _ in 0..iters { ff.eval(); ff.step_gd(dt, 0.0, dphi); }
    rarff2d_eval(h, f, std::ptr::null_mut(), eatom)
}

/// One repair step: x += clip(F*dt, dmax), zc *= exp(i*clip(tau*dt, dphi)).
#[no_mangle]
pub extern "C" fn rarff2d_step_gd(h: *mut Rarff2d, dt: f64, dmax: f64, dphi: f64) {
    ffs(h).step_gd(dt, dmax, dphi);
}

/// Read back pos (n,2) and zc (n,2).
#[no_mangle]
pub extern "C" fn rarff2d_get_state(h: *mut Rarff2d, pos: *mut f64, zc: *mut f64) {
    let f = ffs(h);
    let n = f.natom();
    if !pos.is_null() {
        let p = unsafe { std::slice::from_raw_parts_mut(pos as *mut Vec2d, n) };
        for i in 0..n { p[i] = f.pos[i]; }
    }
    if !zc.is_null() {
        let z = unsafe { std::slice::from_raw_parts_mut(zc as *mut Vec2d, n) };
        for i in 0..n { z[i] = f.zc[i]; }
    }
}

#[no_mangle]
pub extern "C" fn rarff2d_set_pex_m(h: *mut Rarff2d, m: i32) { ffs(h).set_pex_m(m as u32); }

/// Override atom i's type params (calibration: stock r_cov=0.65 targets 1.30 A
/// C-C, UFF-relaxed PAHs want ~0.71). Refreshes rcut via set_pex_m round-trip.
#[no_mangle]
pub extern "C" fn rarff2d_set_type(h: *mut Rarff2d, i: i32, nfold: i32, r_cov: f64, a: f64, b: f64, w: f64) {
    let f = ffs(h);
    assert!((i as usize) < f.natom(), "rarff2d_set_type: i={i} >= natom={}", f.natom());
    f.types[i as usize] = crate::rarff2d::Rarff2dType { nfold: nfold as u32, r_cov, a, b, w };
    let m = f.pex_m;
    f.set_pex_m(m);                                                // refresh rcut for new radii
}

/// Add a ring entity (hexagon/pentagon site attraction + core repulsion);
/// demo defaults a=2.0, h=0.5, a_core=1.5, r0_core=R-0.6, b_core=2.5.
/// Orientation zc=(1,0). Returns ring index.
#[no_mangle]
pub extern "C" fn rarff2d_add_ring(h: *mut Rarff2d, x: f64, y: f64, nfold: i32, r: f64) -> i32 {
    let f = ffs(h);
    let mut rings = f.rings.clone();
    rings.push(Ring2d { pos: Vec2d::new(x, y), zc: Vec2d::new(1.0, 0.0), nfold: nfold as u32, radius: r, a: 2.0, h: 0.5, a_core: 1.5, r0_core: r - 0.6, b_core: 2.5 });
    f.set_rings(rings);
    (f.rings.len() - 1) as i32
}
