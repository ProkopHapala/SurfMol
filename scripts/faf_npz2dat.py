#!/usr/bin/env python3
"""Convert a folded surface potential fitted in SPAMMM (`factorized_plqh`, spammm/surfaces/FoldedRigid.py) to the text table read by surfff::SurfaceFolded::load.

    python3 scripts/faf_npz2dat.py ../SPAMMM/data/fits/ptcda_nacl_factorized.npz ../SPAMMM/data/substrates/NaCl_1x1_L3.xyz data/surfaces/NaCl100.dat

The coefficients belong to the substrate alone; the molecule in the name of the .npz has no influence. Heights are shifted so that the top layer is at z=0.
"""
import sys, os
import numpy as np

LINE_BELOW = 1.2  # [Å] above the top layer. Below it the exponentials, which have different signs, soon make false holes between the ions; at 1.2 the fit still follows the ions (NaCl: within 0.13 eV where E ~ 1 eV) and pushes out all atoms with usual charges. At the start of the fitted range (1.5) O with -0.8 e, as in water, is still pulled in.
RADII = {'Na': 1.02, 'Cl': 1.81}  # ionic radii [Å], only for drawing


def main(npz, xyz, out):
    d = np.load(npz, allow_pickle=False)
    assert str(d['fit_mode_str']) == 'factorized_plqh', f"{npz}: fit mode {d['fit_mode_str']}, need factorized_plqh"
    bp, c = d['basis_params'].astype(float), d['coeffs4']; ax, bx, ay, by = d['folded_lvec2d'].astype(float)
    atoms = [l.split() for l in open(xyz).read().splitlines()[2:] if l.strip()]; top = max(float(a[3]) for a in atoms)
    kx, ky, kz = (np.unique(bp[:, i]) for i in range(3)); z0 = np.unique(bp[:, 3]); assert len(z0) == 1 and len(bp) == len(kx)*len(ky)*len(kz), f"{npz}: basis is not a full product: {len(bp)} functions, {len(kx)} {len(ky)} {len(kz)}, z0 {z0}"
    assert abs(z0[0] - d['z_range'][0]) < 1e-6 and np.all(c[:, 3] == 0), f"{npz}: z0 {z0} is not the start of the fitted range {d['z_range']}, or the hydrogen bond channel is used"
    f = lambda v: ' '.join(f'{x:.7g}' for x in v)
    r = [f"# Folded potential of a rigid surface. E = sum (P*cP + L*cL + Q*q) cos(2 pi kx u) cos(2 pi ky v) exp(-kz (z-z0)), z0 = start of range; atom: cL = sqrt(E) exp(alpha R), cP = cL exp(alpha R)",
         f"# Morse of all ions + 2D Ewald, fitted in SPAMMM: {os.path.basename(npz)}, {os.path.basename(xyz)}. Converted by scripts/faf_npz2dat.py",
         f"lattice {f([ax, ay, bx, by])}", f"morse_alpha {float(d['alpha_morse']):.7g}", f"range {f(d['z_range'] - top)}", f"line_below {LINE_BELOW}", f"kx {f(kx)}", f"ky {f(ky)}", f"kz {f(kz)}", "# atom element x y z charge radius(drawing)"]
    r += [f"atom {a[0]} {f([float(a[1]), float(a[2]), float(a[3]) - top, float(a[4]), RADII[a[0]]])}" for a in atoms]
    r += ["# coef ix iy iz P L Q"] + [f"coef {np.searchsorted(kx, b[0])} {np.searchsorted(ky, b[1])} {np.searchsorted(kz, b[2])} " + ' '.join(f'{x:.9g}' for x in q[:3]) for b, q in zip(bp, c)]
    os.makedirs(os.path.dirname(out), exist_ok=True); open(out, 'w').write('\n'.join(r) + '\n'); print(f"{out}: {len(bp)} functions, {len(atoms)} ions, range {d['z_range'] - top} Å above the top layer")


if __name__ == '__main__':
    if len(sys.argv) != 4: sys.exit(__doc__)
    main(*sys.argv[1:])
