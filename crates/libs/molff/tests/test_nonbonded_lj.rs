//! LJ + H-bond term of NonBondedFF for one pair: depth eps_ij = sqrt(E_i E_j) at R_i+R_j, formula of FireCore Forces.h:getLJQH.
//! Until 2026-12-25 eps_ij was squared, i.e. LJ was ~400x too weak and hydrogen bonds collapsed to 2.5 A.
use molff::nonbonded::NonBondedFF;
use numtypes::{Vec3d, VEC3D_ZERO};

fn pair(a: [f64; 4], b: [f64; 4], r: f64) -> (f64, f64) { // energy, force on atom 1 along +x (positive = repulsion)
    let mut nb = NonBondedFF::new(2); nb.b_clamp_nonbonded = false; nb.reqs.as_mut_slice().copy_from_slice(&[a, b]);
    let mut f = [VEC3D_ZERO; 2]; let e = nb.eval(&mut f, &[VEC3D_ZERO, Vec3d::new(r, 0.0, 0.0)]); (e, f[1].x)
}

#[test]
fn lj_depth_and_hbond_term() {
    let (eh, eo) = (0.00190802059f64, 0.00260184625f64); let (rh, ro) = (1.443, 1.75); // H_ and O_2 of data/AtomTypes.dat
    let (r0, eps) = (rh + ro, (eh * eo).sqrt());
    for (hh, ho) in [(0.0, -0.95), (0.93, -0.95), (0.93, 0.95)] {
        let (h, o) = ([rh, eh.sqrt(), 0.0, hh], [ro, eo.sqrt(), 0.0, ho]); let hb = if hh * ho < 0.0 { hh * ho } else { 0.0 }; // a positive product is ignored
        for r in [1.8, 2.5, r0, 4.5] {
            let u6 = (r0 / r as f64).powi(6); let want = eps * ((1.0 + hb) * u6 * u6 - 2.0 * u6); let (e, f) = pair(h, o, r); let d = 1e-5; let fnum = -(pair(h, o, r + d).0 - pair(h, o, r - d).0) / (2.0 * d);
            println!("Hb {hh:+.2} {ho:+.2}  r {r:.3}  E {e:+.6} expected {want:+.6} eV   F {f:+.6} -dE/dr {fnum:+.6} eV/A");
            assert!((e - want).abs() < 1e-12 * (1.0 + want.abs()), "r={r}: E={e}, expected {want}"); assert!((f - fnum).abs() < 1e-6 * (1.0 + f.abs()), "r={r}: F={f}, -dE/dr={fnum}");
        }
        if hb == 0.0 { assert!((pair(h, o, r0).0 + eps).abs() < 1e-15, "depth at R_i+R_j must be eps={eps}"); }
    }
}
