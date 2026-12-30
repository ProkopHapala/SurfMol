//! Pair laws of the hydrogen-bond correction. `dp` = r_j - r_i; returned force acts on atom i, atom j gets the opposite. Energies in eV, lengths in Å.
use numtypes::Vec3d;

pub const COULOMB_CONST: f64 = 14.3996448915; // eV Å / e²

/// Atom-atom: Morse + Coulomb + H2. `a`, `b`: [R, sqrt(E), Q, H] of the two atoms. Returns ([E_vdW, E_Coulomb, E_H2], force).
/// H2 strengthens the attractive branch of Morse by 1 - min(H_a H_b, 0), i.e. only for donor-acceptor pairs: E = eps u (u - 2 sH), u = exp(-alpha (r - R_a - R_b)).
/// Ported from FireCore cpp/common/molecular/PNNonBond.h:getMorseQ_PN
#[inline] pub fn morse_q_h2(dp: Vec3d, a: [f64; 4], b: [f64; 4], alpha: f64, r2damp: f64) -> ([f64; 3], Vec3d) {
    let r2 = dp.norm2(); assert!(r2 > 0.0, "pn::morse_q_h2: two atoms at the same point, REQH {a:?} {b:?}"); let r = r2.sqrt();
    let (u, eps, hm) = ((-alpha * (r - a[0] - b[0])).exp(), a[1] * b[1], (a[3] * b[3]).min(0.0)); let ec = COULOMB_CONST * a[2] * b[2] / (r2 + r2damp).sqrt();
    ([eps * u * (u - 2.0), ec, 2.0 * eps * u * hm], dp * (-2.0 * alpha * eps * u * (u - 1.0 + hm) / r - ec / (r2 + r2damp)))
}

/// Site-atom: SR3, E = h S(r/cut) / cosh(r/r0), S(x) = (1-x)²(1+2x), zero from `cut` on. `h` = sEpairs H_epair(site) H_real(atom), `r0` = R_epair(site). Returns (E, force).
/// Ported from FireCore cpp/common/molecular/EpairSR.h:getSR3_EF
#[inline] pub fn sr3(dp: Vec3d, h: f64, r0: f64, cut: f64) -> (f64, Vec3d) {
    let r2 = dp.norm2(); if h == 0.0 || r2 >= cut * cut { return (0.0, Vec3d::new(0.0, 0.0, 0.0)); } let r = r2.sqrt(); let (x, u) = (r / cut, r / r0);
    let (s, sx, p) = ((1.0 - x) * (1.0 - x) * (1.0 + 2.0 * x), -6.0 * x * (1.0 - x), 1.0 / u.cosh()); let de = h * p * (sx / cut - s * u.tanh() / r0); // dE/dr, zero at r=0
    (h * p * s, if r > 0.0 { dp * (de / r) } else { Vec3d::new(0.0, 0.0, 0.0) })
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Force = -dE/dr_i by central differences, and values at points worked out by hand.
    #[test] fn laws_fd() {
        let (a, b) = ([1.75, 0.051, -0.68, -0.946], [1.443, 0.0437, 0.34, 0.175]); let d = 1e-5;
        for r in [1.2, 1.9, 2.6, 3.9, 6.0] { let dp = Vec3d::new(0.3, -0.5, 0.81) * (r / (0.09f64 + 0.25 + 0.6561).sqrt());
            for k in 0..3 { let mut e = Vec3d::new(0.0, 0.0, 0.0); match k { 0 => e.x = d, 1 => e.y = d, _ => e.z = d }
                let (ep, em) = (morse_q_h2(dp - e, a, b, 1.6, 0.0).0, morse_q_h2(dp + e, a, b, 1.6, 0.0).0); let f = morse_q_h2(dp, a, b, 1.6, 0.0).1; let fd = -(ep.iter().sum::<f64>() - em.iter().sum::<f64>()) / (2.0 * d); let fk = [f.x, f.y, f.z][k];
                assert!((fd - fk).abs() < 1e-8 * (1.0 + fk.abs()), "morse_q_h2 r={r} k={k}: force {fk} finite difference {fd}");
                let (ep, em) = (sr3(dp - e, -0.26, 0.6, 4.0).0, sr3(dp + e, -0.26, 0.6, 4.0).0); let f = sr3(dp, -0.26, 0.6, 4.0).1; let fd = -(ep - em) / (2.0 * d); let fk = [f.x, f.y, f.z][k];
                assert!((fd - fk).abs() < 1e-9, "sr3 r={r} k={k}: force {fk} finite difference {fd}"); } }
        let ([ev, ec, eh], _) = morse_q_h2(Vec3d::new(3.193, 0.0, 0.0), a, b, 1.6, 0.0); let eps = 0.051 * 0.0437; // at r = R_a + R_b: u = 1
        assert!((ev + eps).abs() < 1e-15 && (eh - 2.0 * eps * a[3] * b[3]).abs() < 1e-15 && (ec - COULOMB_CONST * a[2] * b[2] / 3.193).abs() < 1e-15, "morse_q_h2 at the minimum: {ev} {ec} {eh}");
        assert_eq!(morse_q_h2(Vec3d::new(3.193, 0.0, 0.0), a, a, 1.6, 0.0).0[2], 0.0, "H2 must vanish for two acceptors");
        let (e, f) = sr3(Vec3d::new(0.0, 2.0, 0.0), -0.26, 0.6, 4.0); assert!((e + 0.26 * 0.5 / (2.0f64 / 0.6).cosh()).abs() < 1e-15 && f.y > 0.0, "sr3 at half the cutoff: E={e} f={f:?}"); // S(1/2) = 1/2; E<0 rises with r, so i is pulled towards j at +y
    }
}
