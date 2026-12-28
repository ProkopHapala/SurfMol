#!/usr/bin/env python3
"""Does the Fukui function of a molecule help to describe a CO tip above it, with the SAME coefficients for all molecules?

Reference: rigid CO (C down) above atoms of flat molecules, PySCF PBE/def2-SVP, no dispersion, no counterpoise correction (Fukui_AFM/BAK/jobs_CO_scan_pyscf).
Model: E = P rho(C)^beta + d (phi(C)-phi(O)) + optional c*f(C), one set of coefficients; judged on the molecule left out of the fit.
The stored density cubes end 2.1 A above the molecules, so the charge states N, N+1, N-1 are computed again (energies compared with the stored ones) and evaluated at the CO positions.

usage: OMP_NUM_THREADS=3 python3 scripts/fukui_co_fit.py --data ~/SIMULATIONS/Fukui_AFM --cache <scratch dir> [--mols H2O CH2O ...]
"""
import argparse, glob, json, os, re, time
import numpy as np

HA, R_CO = 27.2114, 1.128  # as in the reference scripts
SMALL = ['H2O', 'CH2O', 'CH2NH', 'C2H4', 'pyrrol', 'pyridine']
RMAX = 4.0                 # beyond it |E| is a few meV, comparable to the basis set error of the reference

def geometry(data, m):
    L = open(f'{data}/BAK/jobs_CO_scan_pyscf/geometries/{m}.xyz').read().splitlines(); n = int(L[0])
    w = [l.split() for l in L[2:2+n]]; return [x[0] for x in w], np.array([[float(y) for y in x[1:4]] for x in w])

def scans(data, m):
    o = []
    for f in sorted(glob.glob(f'{data}/BAK/jobs_CO_scan_pyscf/results/CO_scan_{m}_PBE_def2-SVP/*_scan.dat')):
        t = np.loadtxt(f); i = int(re.search(r'_atom(\d+)_', f).group(1)); o.append((i, t[:, 0], t[:, 2]))
    return o

def failed(r, E):
    """points off the curve through their neighbours by more than 20 meV and 30 %: failed SCF in the reference"""
    bad = np.zeros(len(r), bool)
    for _ in range(4):
        k = np.flatnonzero(~bad); worst = (0, None)
        for a in range(1, len(k)-1):
            j = k[a]; l, h = k[a-1], k[a+1]; e = E[l]+(E[h]-E[l])*(r[j]-r[l])/(r[h]-r[l]); d = abs(E[j]-e)
            if d > 0.02 and d > 0.3*max(abs(e), 1e-3) and d > worst[0]: worst = (d, j)
        if worst[1] is None: break
        bad[worst[1]] = True
    return bad

def fields(data, m, pts, cache, maxmem):
    """rho for N, N+1, N-1 and electrostatic potential of N at pts [A]; 1/A^3 and V"""
    fc = f'{cache}/{m}.npz'
    if os.path.exists(fc): return dict(np.load(fc))
    from pyscf import gto, dft
    from pyscf.data.nist import BOHR
    en, X = geometry(data, m); old = {}
    for f in glob.glob(f'{data}/pyscf_fukui_cluster/jobs/pyscf_fukui_{m}_*.o*'):
        for t, e in re.findall(r'/(\w)\] E = (\S+) Ha', open(f).read()): old[t] = float(e)
    out = {}; p = pts/BOHR
    for tag, q in (('N', 0), ('A', -1), ('C', 1)):
        t0 = time.time(); mol = gto.M(atom=[(e, x) for e, x in zip(en, X)], basis='def2-SVP', charge=q, spin=abs(q), unit='Angstrom', max_memory=maxmem, verbose=1)
        mf = (dft.UKS(mol) if q else dft.RKS(mol)).density_fit(); mf.xc = 'PBE'; E = mf.kernel(); assert mf.converged, f'{m} {tag}: SCF not converged'
        dm = mf.make_rdm1(); dm = dm.sum(0) if dm.ndim == 3 else dm
        ao = mol.eval_gto('GTOval_sph', p); out['rho_'+tag] = np.einsum('pi,ij,pj->p', ao, dm, ao)/BOHR**3; out['E_'+tag] = np.array(E)
        if tag == 'N':
            Z = mol.atom_charges(); R = mol.atom_coords(); v = (Z/np.linalg.norm(p[:, None]-R[None], axis=-1)).sum(1)
            out['phi'] = (v - np.einsum('pij,ij->p', mol.intor('int1e_grids', grids=p), dm))*HA
        print(f'  {m} {tag}: E {E:.6f} Ha, stored {old.get(tag, np.nan):.6f}, difference {(E-old.get(tag, np.nan))*HA*1e3:+.1f} meV   <S2> {mf.spin_square()[0] if q else 0:.3f}  ({time.time()-t0:.0f} s)', flush=True)
    np.savez(fc, **out); return out

MODELS = {'P+Q': [], 'P+Q+f-': ['f-'], 'P+Q+f+': ['f+'], 'P+Q+f0': ['f0'], 'P+Q+f- /hardness': ['s-'], 'P+Q+f+ /hardness': ['s+'], 'P+Q+rho^b/2': ['half']}
BETAS = np.arange(0.5, 1.61, 0.05)

def design(D, ex, b): return np.stack([D['rho']**b, D['dphi']]+[D['rho']**(b/2) if e == 'half' else D[e] for e in ex], 1)

def fit(D, ex, tr):
    best = None
    for b in BETAS:
        A = design(D, ex, b)[tr]*D['w'][tr, None]; s = np.sqrt((A*A).mean(0)); y = D['E'][tr]*D['w'][tr]
        c = np.linalg.lstsq(A/s, y, rcond=1e-8)[0]/s; r = np.sqrt(((A@c-y)**2).mean())
        if best is None or r < best[0]: best = (r, b, c)
    return best

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True); p.add_argument('--cache', required=True); p.add_argument('--mols', nargs='+', default=SMALL); p.add_argument('--out', default='debug/fukui_co'); p.add_argument('--max_memory', type=int, default=600, help='MB, for pyscf')
    a = p.parse_args(); a.data = os.path.expanduser(a.data); os.makedirs(a.cache, exist_ok=True); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    rows = {k: [] for k in ('E', 'r', 'mol', 'site', 'rho', 'dphi', 'f-', 'f+', 'f0', 's-', 's+')}
    print('charge states')
    for m in a.mols:
        en, X = geometry(a.data, m); S = scans(a.data, m); assert S, f'no scans for {m}'
        pts = np.concatenate([np.concatenate([X[i]+np.stack([0*r, 0*r, r], 1), X[i]+np.stack([0*r, 0*r, r+R_CO], 1)]) for i, r, _ in S])
        F = fields(a.data, m, pts, a.cache, a.max_memory); eta = float(F['E_A']+F['E_C']-2*F['E_N'])*HA; k = 0
        for i, r, E in S:
            n = len(r); c = slice(k, k+n); o = slice(k+n, k+2*n); k += 2*n; bad = failed(r, E); use = (r <= RMAX) & ~bad
            if bad.any(): print(f'  {m} atom {i} {en[i]}: left out ' + ', '.join(f'r={x:.2f} E={y:.3g} eV' for x, y in zip(r[bad], E[bad])))
            fm = (F['rho_N']-F['rho_C'])[c]; fp = (F['rho_A']-F['rho_N'])[c]
            v = dict(E=E, r=r, rho=F['rho_N'][c], dphi=F['phi'][c]-F['phi'][o], **{'f-': fm, 'f+': fp, 'f0': (fm+fp)/2, 's-': fm/eta, 's+': fp/eta})
            for q in v: rows[q].append(v[q][use])
            rows['mol'].append(np.full(use.sum(), m)); rows['site'].append(np.full(use.sum(), f'{m} {en[i]}{i}'))
        print(f'  {m}: {len(S)} sites, hardness IP-EA {eta:.2f} eV, EA {float(F["E_N"]-F["E_A"])*HA:+.2f} eV', flush=True)
    D = {k: np.concatenate(v) for k, v in rows.items()}; D['w'] = 1/(np.abs(D['E'])+0.03); assert all(np.isfinite(D[k]).all() for k in D if k not in ('mol', 'site'))
    near = (D['r'] >= 2.6)
    print(f'\n{len(D["E"])} points, {len(set(D["site"]))} sites, {len(a.mols)} molecules, r 2.0-{RMAX} A. One coefficient set; errors for the molecule left out   ({time.time()-t0:.0f} s)')
    print(f'  {"model":18s} par beta | relative error: fitted  left out | RMS r>=2.6 A [meV] | per left-out molecule, relative'); res = {}
    for name, ex in MODELS.items():
        r, b, c = fit(D, ex, np.ones(len(D['E']), bool)); pred = np.zeros(len(D['E']))
        for m in a.mols: te = D['mol'] == m; _, bb, cc = fit(D, ex, ~te); pred[te] = design(D, ex, bb)[te]@cc
        e = (pred-D['E'])*D['w']; per = {m: float(np.sqrt((e[D['mol'] == m]**2).mean())) for m in a.mols}; lo = np.sqrt((e**2).mean()); rn = np.sqrt(((pred-D['E'])[near]**2).mean())*1e3
        print(f'  {name:18s} {len(c)+1:2d} {b:.2f} |      {r:.3f}     {lo:.3f}  | {rn:6.1f} | ' + ' '.join(f'{m} {x:.2f}' for m, x in per.items()) + '  coef ' + ' '.join(f'{x:.3g}' for x in c), flush=True)
        res[name] = dict(beta=float(b), coef=c.tolist(), fitted=float(r), left_out=float(lo), rms_near_meV=float(rn), per=per)
    json.dump(res, open(f'{a.out}/results.json', 'w'), indent=1); print(f'done {time.time()-t0:.0f} s')

if __name__ == '__main__': main()
