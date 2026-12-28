#!/usr/bin/env python3
"""Does the Fukui function help to describe molecules (hydrogen bonds) on NaCl(001)?

Rigid surface, energy of a molecule = sum over its atoms of  P*rho^beta + q*phi + (optional channels), all linear in the coefficients but beta.
Reference: PBE+D3 (GPAW) rigid scans of 5 molecules, 11 orientations, 16 lateral sites, 3 azimuths, 3 tilts, 33 heights.

Part A repeats the original fit, FireCore/tests/tMMFF/gen_gridff_nacl_gpu.py --hbond_model fukui (commit 9ba8b562), and must give its coefficients.
Part B refits every model from scratch, on all scans, and judges it on lateral sites that were left out of the fit.

usage: python3 -I scripts/fukui_nacl_fit.py --data <small_mols_NaCl_New> --cache <scratch dir> --out debug/fukui_nacl
memory: about 0.5 GB (each cube is 128x128x480, cropped to the region above the surface)
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.optimize import lsq_linear

BOHR = 0.529177210903
ZKEEP = (9.0, 32.0)  # [A] part of the cubes that is kept: top layer is at 12.82, atoms of the scans are above 14.2
KT, EMAX = 0.2, 0.5  # [eV] weight exp(-E/KT), only E<EMAX (as in the original)
BETAS = np.arange(0.5, 2.51, 0.1)

def read_cube(path):
    """Values on the grid as written in the file, (nx,ny,nz); dg in A. Same reading as gen_gridff_nacl_gpu.py:_load_cube."""
    with open(path) as f:
        f.readline(); f.readline()
        na = int(f.readline().split()[0])
        ax = [f.readline().split() for _ in range(3)]
        n = [int(a[0]) for a in ax]; dg = np.array([float(ax[i][i+1])*BOHR for i in range(3)])
        for _ in range(na): f.readline()
        v = np.fromfile(f, sep=' ', count=n[0]*n[1]*n[2])
    assert v.size == n[0]*n[1]*n[2], f'{path}: {v.size} values, expected {n}'
    assert np.isfinite(v).all(), f'{path}: non-finite values'
    return v.reshape(n), dg

def load_grids(data, cache):
    fc = os.path.join(cache, 'grids.npz')
    if os.path.exists(fc): d = np.load(fc); return {k: d[k] for k in d.files}
    D = os.path.join(data, '4-elec_pot_chr_den'); F = os.path.join(D, '4-elec_pot_chr_den', 'fukui_results')
    out = {}; prof = {}
    for k, p in dict(rho=D+'/charge_density.cube', phi=D+'/electrostatic_potential.cube', fm=F+'/fukui_minus.cube', fp=F+'/fukui_plus.cube').items():
        v, dg = read_cube(p)
        if k == 'phi': v = -(v - v[:, :, -1].mean())   # energy of an electron -> potential for a positive charge, zero in vacuum
        # densities: GPAW gives 1/A^3 and ASE writes them unchanged, so no conversion, see the integrals printed by main(). The original divided by bohr^3 once more: factor 6.748
        i0, i1 = int(ZKEEP[0]/dg[2]), int(ZKEEP[1]/dg[2])
        prof[k+'_z'] = v.mean(axis=(0, 1))*(dg[0]*v.shape[0]*dg[1]*v.shape[1])  # integrated over the cell, per A of height
        out[k] = v[:, :, i0:i1].astype(np.float32); out['dg'] = dg; out['z0'] = np.array(i0*dg[2])
        print(f'  {k}: grid {v.shape} dg {dg.round(5)}  range [{v.min():.4g}, {v.max():.4g}]', flush=True)
    out.update(prof); np.savez(fc, **out); return out

def d3_energy(p):
    """dispersion part [eV] of the reference energy, written by dftd3 for the same geometry"""
    for l in open(p+'/ase_dftd3.out'):
        if 'Edisp /kcal,au,eV:' in l: return float(l.split()[-1])
    raise ValueError(f'no Edisp in {p}/ase_dftd3.out')

def read_scans(data, cache):
    """Every scan (molecule, site, azimuth, tilt): geometry at zdist 1.40 (other heights are the same molecule shifted up, checked on a sample) and energies."""
    fc = os.path.join(cache, 'scans.npz')
    if os.path.exists(fc): return dict(np.load(fc, allow_pickle=True))
    S = []; rng = np.random.default_rng(0); nchk = 0; dmax = 0.0
    xyz = lambda p: [(w[0], [float(x) for x in w[1:4]]) for w in (l.split() for l in open(p).read().splitlines()[34:]) if len(w) >= 4]
    for mol in sorted(os.listdir(data+'/3-results')):
        R = f'{data}/3-results/{mol}'
        if not os.path.isdir(R): continue
        for f in sorted(os.listdir(R)):
            if not f.endswith('.dat'): continue
            site, oxy, oz = f[:-4].split('-', 2); oxy = oxy.split('_')[1]; oz = oz.split('_')[1]
            z, E = np.loadtxt(f'{R}/{f}').T
            zu, idx = np.unique(z, return_index=True)
            for zz, EE in zip(z, E): assert EE == E[idx[np.searchsorted(zu, zz)]], f'{R}/{f}: height {zz} is listed with two energies'
            G = f'{data}/1-inputs/confs/{mol}/{site}/orientxy_{oxy}/orientz_{oz}'
            a = xyz(f'{G}/z01.40/input.xyz'); X = np.array([p for _, p in a])
            if rng.random() < 0.05:
                zz = rng.choice(zu); b = np.array([p for _, p in xyz(f'{G}/z{zz:05.2f}/input.xyz')])
                dmax = max(dmax, np.abs(b - X - [0, 0, zz-1.40]).max()); nchk += 1
            S.append((mol, *[int(s[2:]) for s in site.split('_')], oxy, int(oz), [e for e, _ in a], X, zu, E[idx], np.array([d3_energy(f'{data}/2-sp/confs/{mol}/{site}/orientxy_{oxy}/orientz_{oz}/z{zz:05.2f}') for zz in zu])))
    assert dmax < 1e-6, f'scan heights are not rigid shifts: {dmax} A'
    print(f'  {len(S)} scans; rigid shift checked on {nchk} random geometries, max deviation {dmax:.1e} A', flush=True)
    a = np.empty(len(S), dtype=object); a[:] = S
    np.savez(fc, S=a); return dict(S=a)

def atom_types(en, X):
    """element + what it is bonded to, e.g. H(O), O(C), O(CH)"""
    r = np.linalg.norm(X[:, None]-X[None], axis=-1); cut = lambda a, b: 1.25 if 'H' in (a, b) else 1.7
    return [f'{a}({"".join(sorted(en[j] for j in range(len(en)) if j != i and r[i, j] < cut(a, en[j])))})' for i, a in enumerate(en)]

def sample(G, names, p):
    """trilinear, periodic in x,y; same as sample_gridff() of the original"""
    dg = G['dg']; nx, ny, nz = G[names[0]].shape
    f = (p - [0, 0, float(G['z0'])])/dg; i = np.floor(f).astype(int); t = f - i
    iz = i[:, 2]; above = iz >= nz-1
    assert iz.min() >= 0, f'atom below the kept part of the grid, z={p[:,2].min()}'
    iz = np.where(above, nz-2, iz); out = {n: np.zeros(len(p)) for n in names}
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = np.abs(1-a-t[:, 0])*np.abs(1-b-t[:, 1])*np.abs(1-c-t[:, 2])
                for n in names: out[n] += w*G[n][(i[:, 0]+a) % nx, (i[:, 1]+b) % ny, iz+c]
    for n in names: out[n][above] = 0.0  # more than 19 A above the surface
    return out

def lattice_sums(p, L=11.2826, a=2.82065, ztop=12.82065, R0=3.0, chunk=4000):
    """dispersion  -sum_j c_j/(r^6+R0^6), c_Cl=1, c_Na=0.157 (square roots of UFF C6);  short-range sums over Cl and over Na  exp(-3 (r-1.8)) (the first is cl_morse of the original, alpha 1.5)"""
    k = np.arange(-7, 8); X, Y, Z = np.meshgrid(k, k, [0, 1], indexing='ij'); cl = ((X+Y+Z) % 2 == 0).ravel()  # Cl at (0,0) of the top layer
    s = np.stack([X.ravel()*a, Y.ravel()*a, ztop-Z.ravel()*a], 1); c = np.where(cl, 1.0, 0.157)
    d = 2*a; q = p.copy(); q[:, :2] -= np.round(q[:, :2]/d)*d
    lon = np.zeros(len(p)); rep = np.zeros(len(p)); rna = np.zeros(len(p))
    for i in range(0, len(p), chunk):
        r2 = ((q[i:i+chunk, None]-s[None])**2).sum(-1)
        lon[i:i+chunk] = -(c/(r2**3+R0**6)).sum(1)*1e3; x = np.exp(-3.0*(np.sqrt(r2)-1.8)); rep[i:i+chunk] = x[:, cl].sum(1); rna[i:i+chunk] = x[:, ~cl].sum(1)
    return lon, rep, rna

def build(S, G):
    """Per molecule (H2O-H and H2O-O are the same molecule): channel values summed over atoms of each type, for all configurations."""
    M = {}
    for s in S: M.setdefault(s[0].split('-')[0], []).append(s)
    D = {}
    for m, ss in M.items():
        types = sorted(set(atom_types(ss[0][5], ss[0][6]))); nt = len(types)
        T = [np.array([types.index(t) for t in atom_types(s[5], s[6])]) for s in ss]
        P = np.concatenate([(s[6][None]+np.stack([0*s[7], 0*s[7], s[7]-1.40], 1)[:, None]).reshape(-1, 3) for s in ss])
        A = np.concatenate([np.tile(t, len(s[7])) for s, t in zip(ss, T)]); na = len(T[0]); nc = len(P)//na
        v = sample(G, ['rho', 'phi', 'fm', 'fp'], P); v['lon'], v['cl'], v['na'] = lattice_sums(P); v['rho'] = np.maximum(v['rho'], 0)
        def summed(x, nc=nc, nt=nt, na=na, A=A):  # bound now: the loop goes on to other molecules
            o =np.zeros((nc, nt)); np.add.at(o, (np.repeat(np.arange(nc), na), A), x); return o
        E = np.concatenate([s[8]-s[8][-1] for s in ss])
        Ed3 = np.concatenate([s[9]-s[9][-1] for s in ss]); assert all(s[7][-1] == 10.0 for s in ss)
        D[m] = dict(types=types, Ed3=Ed3, n=np.bincount(T[0], minlength=nt), E=E, z=np.concatenate([s[7] for s in ss]), scan=np.repeat(np.arange(len(ss)), [len(s[7]) for s in ss]),
                    key=[s[:5] for s in ss], site=np.concatenate([np.full(len(s[7]), s[1]*10+s[2]) for s in ss]), raw=v, summed=summed)
        for c in ('phi', 'fm', 'fp', 'lon', 'cl', 'na'): D[m][c] = summed(v[c])
        for b in BETAS: D[m][f'rho{b:.2f}'] = summed(v['rho']**b)
        print(f'  {m}: {nc} configurations, atom types {types}', flush=True)
    return D

MODELS = {  # name: extra channels. 'disp' = one fitted C6 per atom type, 'D3' = the exact dispersion of the reference, not fitted
    'P+Q+D3': ['D3'], 'P+Q+D3+fukui': ['D3', 'fm'], 'P+Q+D3+Cl rep.': ['D3', 'cl'], 'P+Q+D3+fukui plus': ['D3', 'fp'], 'P+Q+D3+rho^b/2': ['D3', 'half'],
    'P+Q+D3+fukui on H': ['D3', 'fm@H'], 'P+Q+D3+fukui on CNO': ['D3', 'fm@X'], 'P+Q+D3+Cl rep. on H': ['D3', 'cl@H'], 'P+Q+D3+Cl rep. on CNO': ['D3', 'cl@X'],
    'P+Q+D3+Na rep.': ['D3', 'na'], 'P+Q+D3+Na+fukui': ['D3', 'na', 'fm'], 'P+Q+D3+Na+Cl': ['D3', 'na', 'cl'], 'Q+D3+Na+Cl (no rho)': ['D3', 'norho', 'na', 'cl'],
    'P+Q': [], 'P+Q+fukui': ['fm'], 'P+Q+Cl rep.': ['cl'], 'P+Q+disp': ['lon'],
    'P+Q+disp+fukui': ['lon', 'fm'], 'P+Q+disp+Cl rep.': ['lon', 'cl'], 'P+Q+disp+fukui plus': ['lon', 'fp'], 'P+Q+disp+rho^b/2': ['lon', 'half'],
}

def design(d, extra, b):
    """columns and bounds. Charges sum to zero over the molecule; repulsion P>=0, dispersion >=0, other channels free"""
    n = d['n']; phi = d['phi']; cols = [d[f'rho{b:.2f}'], phi[:, :-1]-phi[:, -1:]*n[:-1]/n[-1]]; lo = [0.0]*len(n)+[-np.inf]*(len(n)-1)
    if 'norho' in extra: cols, lo = cols[1:], lo[len(n):]
    for e in extra:
        if e == 'norho': continue
        if '@' in e:
            c, on = e.split('@'); k = [t.startswith('H(') == (on == 'H') for t in d['types']]; cols.append(d[c][:, k]); lo += [-np.inf]*sum(k); continue
        cols.append(d['summed'](d['raw']['rho']**(b/2)) if e == 'half' else d[e]); lo += [0.0 if e == 'lon' else -np.inf]*len(n)
    return np.concatenate(cols, 1), np.array(lo)

def solve(A, E, w, lo):
    """weighted least squares with bounds; QR first, so the bounded solve is small"""
    sw = np.sqrt(w)[:, None]; sc = np.sqrt((A*A*w[:, None]).mean(0)); assert (sc > 0).all(), f'empty column {sc}'
    Q, R = np.linalg.qr(A/sc*sw); y = Q.T @ (E*sw[:, 0]); n = len(sc)
    R = np.vstack([R, np.eye(n)*1e-4*np.sqrt(w.sum())]); y = np.concatenate([y, np.zeros(n)])  # weak pull to zero, relative to column size
    r = lsq_linear(R, y, bounds=(lo, np.full(n, np.inf)), method='bvls'); assert r.success, r.message
    return r.x/sc

def wells(d, Em, sel=None):
    """depth and height of the minimum of each scan, DFT against model, for scans with a DFT well deeper than 0.05 eV"""
    o = []
    for i in range(len(d['key'])):
        k = d['scan'] == i
        if sel is not None and not sel[k].any(): continue
        e, z, m = d['E'][k], d['z'][k], Em[k]; j = e.argmin()
        if e[j] > -0.05: continue
        jm = m[z >= 1.6].argmin()+np.count_nonzero(z < 1.6); o.append((i, e[j], z[j], m[jm], z[jm]))
    return np.array(o)

def evaluate(d, extra, folds):
    """beta and coefficients from the training sites only; prediction for the sites left out"""
    d3 = d['Ed3'] if 'D3' in extra else 0.0; extra = [e for e in extra if e != 'D3']
    E = d['E']; w = np.where(E < EMAX, np.exp(-E/KT), 0.0); w /= w.max(); pred = np.zeros(len(E)); sites = np.unique(d['site']); T = E-d3
    AA = {b: design(d, extra, b) for b in BETAS}
    def best(tr):
        r = []
        for b, (A, lo) in AA.items(): c = solve(A[tr], T[tr], w[tr], lo); r.append((np.sqrt((w[tr]*(A[tr]@c-T[tr])**2).sum()/w[tr].sum()), b, c))
        return min(r, key=lambda x: x[0])
    for f in range(folds):
        te = np.isin(d['site'], sites[f::folds]); _, b, c = best(~te & (w > 0)); pred[te] = AA[b][0][te] @ c
    pred += d3; fit = best(w > 0); att = E < -0.02; k = w > 0
    W = wells(d, pred)
    return dict(train_wrms=fit[0], beta=fit[1], coef=fit[2], pred=pred, fitted=AA[fit[1]][0] @ fit[2]+d3, wrms=np.sqrt((w*(pred-E)**2).sum()/w.sum()), rms_att=np.sqrt(((pred-E)[att]**2).mean()),
                rms=np.sqrt(((pred-E)[k]**2).mean()), dE=np.abs(W[:, 3]-W[:, 1]).mean(), dz=np.abs(W[:, 4]-W[:, 2]).mean(), nw=len(W), npar=len(fit[2])+('norho' not in extra))

def original(d, G):
    """the original fit: two scans of water, beta 1.15, ridge with priors. Returns coefficients with the Fukui channel and refitted without"""
    iH, iO = d['types'].index('H(O)'), d['types'].index('O(HH)'); b = 1.15; r = d['summed'](d['raw']['rho']**b)
    r = r/BOHR**(3*b); f = d['fm']/BOHR**3  # the doubled unit conversion of the original
    key = d['key']; take = np.array([(k[0], k[1], k[2], k[4]) in (('H2O-H', 0, 0, 0), ('H2O-O', 6, 0, 0)) for k in key])[d['scan']] & (d['E'] <= EMAX)
    A = np.stack([r[:, iH], r[:, iO], f[:, iH], f[:, iO], d['phi'][:, iH]-2*d['phi'][:, iO]], 1); w = np.exp(-d['E'][take]/KT); sw = np.sqrt(w/w.max()); y = d['E'][take]*sw
    prior = np.array([7.877066340168437, 27.77768512721154, 0, 0, 0.2]); ps = np.array([30., 300., 300., 300., .5]); out = {}
    for name, c in (('with', [0, 1, 2, 3, 4]), ('refit without', [0, 1, 4])):
        B = A[take][:, c]*sw[:, None]; s = np.sqrt((B*B).mean(0)); Bs = B/s; lam = 1/ps[c]**2/s**2
        x = np.linalg.solve(Bs.T@Bs+np.diag(lam), Bs.T@y+lam*prior[c]*s)/s
        out[name] = (x, np.sqrt(((B@x-y)**2).mean()), A[:, c]@x)
    x = out['with'][0]; x0 = x.copy(); x0[2:4] = 0; out['switched off'] = (x0, np.sqrt(((A[take]@x0*sw-y)**2).mean()), A@x0)
    return out, take

CONTACTS = [('H down on Cl', ('H2O-H', 0, 0, 'Cl', 0)), ('O down on Na', ('H2O-O', 6, 0, 'Cl', 0))]
SHOW = ['P+Q', 'P+Q+D3', 'P+Q+D3+fukui', 'P+Q+D3+Cl rep.', 'P+Q+D3+Na+fukui']

def plots(D, P, out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    col = dict(zip(SHOW, ['#9c9c9c', '#f2a600', '#257de0', '#00b894', '#ee7fac'])); sty = dict(zip(SHOW, [':', '--', '-', '-.', (0, (6, 1))]))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c3c2b7', 'text.color': '#0b0b0b', 'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
    d = D['H2O']; fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for x, (lab, k) in zip(ax, CONTACTS):
        j = d['scan'] == [tuple(q[:5]) for q in d['key']].index(k)
        for n in SHOW: x.plot(d['z'][j], P['H2O', n]['pred'][j], ls=sty[n], color=col[n], lw=2, label=n)
        x.plot(d['z'][j], d['E'][j], 'o', color='#0b0b0b', ms=4.5, label='DFT (PBE+D3)'); x.axhline(0, color='#c3c2b7', lw=1); x.set(xlim=(1.6, 6), ylim=(-0.42, 0.4), title='Water, '+lab, xlabel='height of the lowest atom above the top layer [Å]'); x.grid(color='#e1e0d9', lw=.6)
    ax[0].set_ylabel('interaction energy [eV]'); ax[0].legend(frameon=False); fig.suptitle('Scans at sites left out of the fit', color='#52514e'); fig.tight_layout(); fig.savefig(out+'/water_contacts.png', dpi=130); plt.close(fig)
    mols = list(D); fig, x = plt.subplots(figsize=(9, 4.2)); w = 0.15
    for i, n in enumerate(SHOW): x.bar(np.arange(len(mols))+(i-2)*(w+.015), [P[m, n]['wrms']*1e3 for m in mols], w, color=col[n], label=n)
    x.set_xticks(range(len(mols)), mols); x.set(ylabel='weighted error, left-out sites [meV]', title='Each model refitted; error on lateral sites it has not seen'); x.set_axisbelow(True); x.grid(axis='y', color='#e1e0d9', lw=.6); x.legend(frameon=False, ncols=5, loc='upper center', bbox_to_anchor=(.5, -.09)); fig.tight_layout(); fig.savefig(out+'/errors.png', dpi=130); plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True); p.add_argument('--cache', required=True); p.add_argument('--out', default='debug/fukui_nacl'); p.add_argument('--folds', type=int, default=4)
    a = p.parse_args(); os.makedirs(a.cache, exist_ok=True); os.makedirs(a.out, exist_ok=True); t = time.time()
    print('grids', flush=True); G = load_grids(a.data, a.cache); print(f'scans  ({time.time()-t:.0f} s)', flush=True); S = read_scans(a.data, a.cache)['S']
    z = np.arange(len(G['fm_z']))*G['dg'][2]; dz = G['dg'][2]; mid = 11.410325
    for k in ('rho', 'fm', 'fp'): print(f'  {k}: integral {G[k+"_z"].sum()*dz:.4f} e, of it above the middle of the slab {G[k+"_z"][z > mid].sum()*dz:.4f}')
    print(f'channels  ({time.time()-t:.0f} s)', flush=True); D = build(S, G)
    print('\nA. original fit repeated (stored: P_H 4.8969 P_O 101.5647 H_H -34.1482 H_O -26.4247 q_H 0.28939 wRMS 0.061315)')
    o, take = original(D['H2O'], G); d = D['H2O']; res = {}
    for k, (x, r, Em) in o.items():
        allw = (d['E'] < EMAX); print(f'  {k:14s} coefficients {np.round(x, 5)}  wRMS on the fitted scans {r:.6f} (n={take.sum()});  RMS over all water scans below 0.5 eV {np.sqrt(((Em-d["E"])[allw]**2).mean()):.4f} eV', flush=True)
        res['original '+k] = dict(coef=x.tolist(), wrms=float(r), rms_all=float(np.sqrt(((Em-d['E'])[allw]**2).mean())))
    print(f'\nB. every model refitted; errors on the lateral sites left out of the fit ({a.folds} folds)   ({time.time()-t:.0f} s)')
    P = {}
    for m, d in D.items():
        print(f'  {m}   DFT minimum {d["E"].min():.3f} eV\n    {"model":22s} par beta | wRMS fit  left out | RMS E<0.5  E<-0.02 | well depth err  height err')
        for name, ex in MODELS.items():
            r = evaluate(d, ex, a.folds); P[m, name] = r
            print(f'    {name:22s} {r["npar"]:3d} {r["beta"]:.1f} | {r["train_wrms"]*1e3:7.1f} {r["wrms"]*1e3:7.1f} | {r["rms"]*1e3:7.1f} {r["rms_att"]*1e3:7.1f}  | {r["dE"]*1e3:7.1f} meV {r["dz"]:.3f} A  (n={r["nw"]})', flush=True)
            res[f'{m} {name}'] = {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in r.items() if k not in ('pred', 'fitted')}; res[f'{m} types'] = d['types']
    print('\nC. do the coefficients carry over between molecules?  (P [eV A^(3 beta)], q [e], fukui [eV A^3], Cl rep. [eV])')
    for name in ('P+Q+D3+fukui', 'P+Q+D3+Cl rep.'):
        for m, d in D.items():
            x = P[m, name]['coef']; n = len(d['types']); q = np.append(x[n:2*n-1], -(x[n:2*n-1]*d['n'][:-1]).sum()/d['n'][-1])
            print(f'  {name:15s} {m:7s} beta {P[m, name]["beta"]:.1f} ' + '  '.join(f'{t} P {x[i]:.1f} q {q[i]:+.2f} 4th {x[2*n-1+i]:+.4g}' for i, t in enumerate(d['types'])))
    print('\nD. the two contacts of water, minimum of the scan (predicted with the site left out of the fit)'); d = D['H2O']
    for lab, k in CONTACTS:
        j = d['scan'] == [tuple(x[:5]) for x in d['key']].index(k); f = lambda e: f'{e.min():+.3f} eV at {d["z"][j][e.argmin()]:.2f} A'
        print(f'  {lab}: DFT {f(d["E"][j])} | ' + ' | '.join(f'{n} {f(P["H2O", n]["pred"][j])}' for n in SHOW))
    plots(D, P, a.out)
    json.dump(res, open(a.out+'/results.json', 'w'), indent=1)
    np.savez(a.cache+'/pred.npz', **{f'{m}|{n}': r['pred'] for (m, n), r in P.items()}, **{f'{m}|{k}': D[m][k] for m in D for k in ('E', 'z', 'scan')}, key=np.array([(m, i, *k) for m in D for i, k in enumerate(D[m]['key'])], dtype=object), **{'orig|'+k: v[2] for k, v in o.items()})
    print(f'done {time.time()-t:.0f} s')

if __name__ == '__main__': main()
