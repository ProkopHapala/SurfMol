#!/usr/bin/env python3
"""Reference numbers for the BONDED terms that hold the PN H-bond dummy sites (FireCore 576c17e4), for MMFFsp3 and UFF.

Made data/hbond_pn/ref/springs_mmff.dat and springs_uff.dat. Spec: notes/reports/2026-12-30_firecore_site_springs_spec.md
    python3 -I -B SURFMOL/scripts/dump_firecore_pn_springs.py FIRECORE WORKDIR OUTDIR
WORKDIR = any scratch directory. A private copy of FireCore's MMFF_lib is compiled there from the checked-out headers (the .so in cpp/Build may be older than them), and FireCore itself is never written to.

Every number in the files comes from FireCore's double-precision CPU evaluators (MMFFsp3_loc.h, UFF.h) with non-bonded switched off. Topology and parameters come from FireCore's C++ builders.
Positions of the sites and the initial pi vectors come from the python builder (same as sites.dat). Each energy and force is checked against an independent numpy evaluation of the formulas
in the spec (central-difference forces); the script aborts on a mismatch, so non-bonded leaking in would be caught too.
"""
import os, sys, json, subprocess, zlib
import numpy as np

SCRIPT = os.path.abspath(__file__)
MOLS = ['NH3', 'HCN', 'C5H5N', 'CH2NH', 'C4H5N', 'C4H3NO2', 'HCONH2', 'H2O', 'HCOOH', 'CH2O']
SYSTEMS = [(m, [m]) for m in MOLS] + [('HCOOHx2', ['HCOOH']*2), ('H2Ox2', ['H2O']*2)]
SHIFT = np.array([0.0, 0.0, 12.0])  # second monomer copy; far beyond any bond detection
DISP = 0.1                          # [A] max displacement of the second geometry
TERMS = {'mmff': ['bond', 'angle', 'pisigma', 'pipi'], 'uff': ['bond', 'angle', 'dihedral', 'inversion']}

# ---------------- independent evaluation of the formulas in the spec (x = all particles, then pi vectors)

def unit(v): return v/np.linalg.norm(v)

def e_term(t, x):
    k = t['k']; a = t['a']; p = t['p']
    if k == 'bond':   # E = K*(l-l0)^2 ; K already contains the 1/2 for MMFFsp3
        return p[0]*(np.linalg.norm(x[a[0]]-x[a[1]])-p[1])**2
    if k in ('angle', 'anglecos'):
        h1 = unit(x[a[0]]-x[a[1]]); h2 = unit(x[a[2]]-x[a[1]])
        if k == 'angle': return p[2]*(1.-(p[0]*0.5*np.linalg.norm(h1+h2)+p[1]*0.5*np.linalg.norm(h1-h2)))   # K*(1-cos((th-th0)/2)), p=(cos(th0/2),sin(th0/2),K)
        c = h1@h2; return p[0]*(p[1]+p[2]*c+p[3]*(2*c*c-1)+p[4]*(4*c**3-3*c))                                 # UFF Fourier, p=(K,C0,C1,C2,C3)
    if k == 'pisigma': return p[0]*(unit(x[a[0]])@unit(x[a[2]]-x[a[1]])-p[1])**2                             # a=(pi_i, i, j)
    if k == 'pipi':    return p[0]*(1.-abs(unit(x[a[0]])@unit(x[a[1]])))
    if k == 'dihedral':
        r12 = x[a[0]]-x[a[1]]; r32 = x[a[2]]-x[a[1]]; r43 = x[a[3]]-x[a[2]]
        c = unit(np.cross(r12, r32))@unit(np.cross(r43, r32)); assert p[2] in (1, 2, 3, 6), t
        return p[0]*(1.+p[1]*np.cos(p[2]*np.arccos(np.clip(c, -1, 1))))
    if k == 'inversion':
        s = -unit(np.cross(unit(x[a[1]]-x[a[0]]), unit(x[a[2]]-x[a[0]])))@unit(x[a[3]]-x[a[0]])
        return p[0]*(p[1]+p[2]*np.sqrt(1-s*s)+p[3]*(1-2*s*s))
    raise ValueError(k)

def forces(terms, x, h=1e-5):
    f = np.zeros_like(x)
    for t in terms:
        for i in set(t['a']):
            for c in range(3):
                y = x.copy(); y[i, c] += h; ep = e_term(t, y); y[i, c] -= 2*h; f[i, c] -= (ep-e_term(t, y))/(2*h)
    return f

def kind(t): return 'angle' if t['k'] == 'anglecos' else t['k']

def degenerate(t, x):  # dihedral with a (nearly) linear arm: phi undefined
    if t['k'] != 'dihedral': return False
    a = t['a']; r12 = unit(x[a[0]]-x[a[1]]); r32 = unit(x[a[2]]-x[a[1]]); r43 = unit(x[a[3]]-x[a[2]])
    return min(np.linalg.norm(np.cross(r12, r32)), np.linalg.norm(np.cross(r43, r32))) < 1e-3

# ---------------- child process: one FireCore C++ initialisation

def child(fire, work, ff, name, sites):
    ep = os.path.join(fire, 'tests/tMMFF/epair'); sys.path[:0] = [fire, ep]
    import pyBall.cpp_utils_ as cu
    orig = cu.loadLib; cu.loadLib = lambda n, **kw: orig(n, recompile=False, path=os.path.join(work, 'lib'))
    from pyBall import MMFF as mmff
    import pyBall.OCL.MMFF as omm
    from paolo_sr import load_paolo_atom_types, DATA
    from epair_system import load_fragment, assemble, build_system, write_paolo_xyz
    at = load_paolo_atom_types(fire); mons = dict(SYSTEMS)[name]
    frs = [load_fragment(os.path.join(DATA, 'mol_xyzs', m+'.xyz'), at) for m in mons]
    types, pos, qs, bonds, frag = assemble(frs, [i*SHIFT for i in range(len(frs))])
    mm, info = build_system(types, pos, qs, bonds, at, frag_of=frag)
    n = len(types); S = info['sites']; ns = len(S)
    X = np.round(np.vstack([pos]+[mm.apos[s['iatom'], :3].astype(float)[None] for s in S]), 9)
    pyneigh = np.asarray(mm.neighs); pyo = np.asarray(mm.atom2orig)
    Pi = {int(pyo[i]): unit(mm.apos[mm.natoms+i, :3].astype(float)) for i in range(mm.nnode)}
    xyz = write_paolo_xyz(os.path.join(work, 'run', name+'.xyz'), types, pos, qs)
    cr = os.path.join(fire, 'cpp/common_resources')
    mmff.setVerbosity(0, 0)
    mmff.init(xyz_name=xyz, bMMFF=True, bUFF=(ff == 'uff'), bEpairs=sites, bPNLayout=True, nPBC=(0, 0, 0), gridStep=-1.0, sr_model=0, SRcut=4.0,
              sAtomTypes=os.path.join(ep, 'Paolos_Data/AtomTypes.dat'), **{k: os.path.join(cr, v) for k, v in dict(sElementTypes='ElementTypes.dat', sBondTypes='BondTypes.dat', sAngleTypes='AngleTypes.dat', sDihedralTypes='DihedralTypes.dat').items()})
    (mmff.getBuffs_UFF if ff == 'uff' else mmff.getBuffs)()
    N = int(mmff.natoms); pn = mmff.getPNTopology(N); i0 = pn['idum0']; assert i0 == n and pn['ndum'] == (ns if sites else 0), (name, i0, pn['ndum'], n, ns)
    X0 = np.array(mmff.DOFs[:N], dtype=float); cmap = np.full(N, -1)   # C++ index -> output index (xyz order, then sites in python-builder order)
    cmap[:n] = pn['atom2orig'][:n]; dsite = 0.
    for d in range(N-n):
        host = int(cmap[pn['epairHost'][d]]); cand = [(np.linalg.norm(X[n+k]-X0[n+d]), k) for k, s in enumerate(S) if s['host_orig'] == host and n+k not in cmap]
        r, k = min(cand); cmap[n+d] = n+k; dsite = max(dsite, r)
    assert sorted(cmap) == list(range(N)); assert np.abs(X0[:n]-X[cmap[:n]]).max() < 1e-5
    # --- term list with output indices; pi vector of node atom i has index 1000+i
    T = []; pick = lambda v: [float(q) for q in v]; m = cmap.tolist()
    if ff == 'mmff':
        nn = int(mmff.nnode); ng = np.array(mmff.neighs[:N])
        for i in range(nn):
            js = [int(j) for j in ng[i] if j >= 0]; ap = mmff.apars[i]
            for a, j in enumerate(js):
                if i < j or j >= nn: T.append(dict(k='bond', a=[m[i], m[j]], p=pick([0.5*mmff.bKs[i][a], mmff.bLs[i][a]])))
                if mmff.Ksp[i][a] > 1e-6: T.append(dict(k='pisigma', a=[1000+m[i], m[i], m[j]], p=pick([mmff.Ksp[i][a], ap[3]])))
                if i < j < nn and mmff.Kpp[i][a] > 1e-6: T.append(dict(k='pipi', a=[1000+m[i], 1000+m[j]], p=pick([mmff.Kpp[i][a]])))
                for b in range(a):
                    if ap[2] > 0: T.append(dict(k='angle', a=[m[js[b]], m[i], m[j]], p=pick(ap[:3])))
        # compare parameters with the python builder, by atom identity and neighbour identity
        if sites:
            po = {**{i: int(pyo[i]) for i in range(n)}, **{s['iatom']: n+k for k, s in enumerate(S)}}; inv = {v: k for k, v in po.items()}; worst = 0.; assert nn == mm.nnode
            for i in range(nn):
                ip = inv[m[i]]; worst = max(worst, np.abs(mmff.apars[i]-mm.apars[ip]).max()); slot = {po[int(j)]: b for b, j in enumerate(pyneigh[ip]) if j >= 0}
                js = [int(j) for j in ng[i] if j >= 0]; assert {m[j] for j in js} == set(slot), (name, m[i])
                for a, j in enumerate(js): worst = max([worst]+[abs(float(getattr(mmff, q)[i][a])-float(getattr(mm, q)[ip][slot[m[j]]])) for q in ('bLs', 'bKs', 'Ksp', 'Kpp')])
        else: worst = -1.
    else:
        worst = -1.
        for i in range(mmff.nbonds):      a = mmff.bonAtoms[i];  T.append(dict(k='bond', a=[m[q] for q in a[:2]], p=pick(mmff.bonParams[i])))
        for i in range(mmff.nangles):     a = mmff.angAtoms[i];  T.append(dict(k='anglecos', a=[m[q] for q in a[:3]], p=pick([mmff.angParams[i][q] for q in (UFFK, *UFFC)])))
        for i in range(mmff.ndihedrals):  a = mmff.dihAtoms[i];  T.append(dict(k='dihedral', a=[m[q] for q in a[:4]], p=pick(mmff.dihParams[i])))
        for i in range(mmff.ninversions): a = mmff.invAtoms[i];  T.append(dict(k='inversion', a=[m[q] for q in a[:4]], p=pick(mmff.invParams[i])))
    # --- geometries
    rng = np.random.default_rng(zlib.crc32(name.encode())); rnd = lambda k: np.array([unit(v) for v in rng.normal(size=(k, 3))])*(DISP*rng.random((k, 1)))
    dX = rnd(n+ns); nodes = sorted(Pi); dP = rnd(len(nodes)); P0 = np.zeros((n, 3)); P1 = np.zeros((n, 3))
    for q, i in enumerate(nodes): P0[i] = np.round(Pi[i], 9); P1[i] = np.round(unit(Pi[i]+dP[q]), 9)
    geoms = [('built', X, P0), ('displaced', np.round(X+dX, 9), P1)]; res = {}
    for g, x, P in geoms:
        note = ''; mmff.DOFs[:N] = x[cmap]
        if ff == 'mmff':
            mmff.pipos[:] = [P[m[i]] if P[m[i]].any() else (0., 0., 1.) for i in range(nn)]
            def ev(a, s, p): mmff.setSwitches(NonBonded=-1, Angles=a, PiSigma=s, PiPiI=p); E = mmff.eval(); return E, np.array(mmff.fDOFs)
            eb = ev(-1, -1, -1)[0]; E = {'bond': eb, 'angle': ev(1, -1, -1)[0]-eb, 'pisigma': ev(-1, 1, -1)[0]-eb, 'pipi': ev(-1, -1, 1)[0]-eb}; Et, f = ev(1, 1, 1)
        else:
            mmff.setSwitches(NonBonded=-1); mmff.setSwitchesUFF_NB(-1, -1, -1); mmff.setSwitchesUFF(1, 1, 1, 1, 1, -1, -1); Et = mmff.eval(); f = np.array(mmff.fDOFs)
            Y = np.zeros((n+ns, 3)); Y[:] = x; T0 = [t for t in T if t['k'] == 'dihedral']; bad = [i for i, t in enumerate(T0) if degenerate(t, Y)]
            if bad:   # collinear dihedral: FireCore's result is round-off noise divided by sin(theta)~0. Record it, then evaluate without that dihedral (k=0).
                raw = dict(E=float(mmff.Es[3]), F=float(np.abs(f).max())); ks = [float(mmff.dihParams[i][0]) for i in bad]
                for i in bad: mmff.dihParams[i][0] = 0.
                Et = mmff.eval(); f = np.array(mmff.fDOFs)
                for i, k in zip(bad, ks): mmff.dihParams[i][0] = k
                note = f"NOTE {name} {g}: dihedral(s) {[T0[i]['a'] for i in bad]} are collinear here, phi is undefined and they are LEFT OUT of this block. Unmodified FireCore returns E_dihedral={raw['E']:.4g} eV and max|F|={raw['F']:.3g} eV/A for it (round-off / sin(theta)~0)."; print(note)
            E = dict(zip(TERMS['uff'], pick(mmff.Es[1:5])))
        F = np.zeros((n+ns, 3)); F[cmap] = f[:N]; FP = np.zeros((n, 3))
        if ff == 'mmff':
            for i in range(nn): FP[m[i]] = f[N+i]
        # --- independent check
        Y = np.zeros((1000+n, 3)); Y[:n+ns] = x; Y[1000:] = P; bad = [t for t in T if degenerate(t, Y)]; good = [t for t in T if not degenerate(t, Y)]
        E2 = {k: sum([e_term(t, Y) for t in good if kind(t) == k]) for k in TERMS[ff]}; F2 = forces(good, Y); hs = lambda t: any(n <= q < 1000 for q in t['a'])
        FPp = F2[1000:]; FPp = FPp-P*np.sum(FPp*P, axis=1)[:, None]
        res[g] = dict(x=x.tolist(), P=P.tolist(), E=E, Et=Et, F=F.tolist(), FP=FP.tolist(), E2=E2, F2=F2[:n+ns].tolist(), nbad=len(bad),
                      dE=max(abs(E[k]-E2[k]) for k in E), dF=float(np.abs(F-F2[:n+ns]).max()), dFP=float(np.abs(FP-FPp).max()) if ff == 'mmff' else 0.,
                      Es={k: float(sum([e_term(t, Y) for t in good if kind(t) == k and hs(t)])) for k in TERMS[ff]}, Fs=forces([t for t in good if hs(t)], Y)[:n+ns].tolist())
        res[g]['note'] = note
    # --- where is the minimum of the sites with atoms and pi vectors frozen at the built geometry?
    if sites:
        from scipy.optimize import minimize
        Y = np.zeros((1000+n, 3)); Y[:n+ns] = X; Y[1000:] = P0; st = [t for t in T if any(n <= q < 1000 for q in t['a']) and not degenerate(t, Y)]
        def fun(v): Z = Y.copy(); Z[n:n+ns] = v.reshape(-1, 3); return sum(e_term(t, Z) for t in st), -forces(st, Z)[n:n+ns].ravel()
        # start 0.02 A off: some placements are stationary saddles by symmetry
        r = minimize(fun, X[n:].ravel()+0.02*rng.normal(size=3*ns), jac=True, method='BFGS', options=dict(gtol=1e-5, maxiter=500)); res['relax'] = dict(E0=fun(X[n:].ravel())[0], E1=float(r.fun), g=float(np.abs(r.jac).max()), d=np.linalg.norm(r.x.reshape(-1, 3)-X[n:], axis=1).tolist(), x=r.x.reshape(-1, 3).tolist())
    json.dump(dict(n=n, ns=ns, types=types, T=T, S=[dict(host=s['host_orig'], kind=s['kind'], ht=s['host_type']) for s in S], nodes=nodes, dsite=dsite, worst=worst, res=res), open(os.path.join(work, 'run', f'{ff}_{name}_{int(sites)}.json'), 'w'))

UFFK, UFFC = 0, (1, 2, 3, 4)   # angParams columns (k,c0,c1,c2,c3), struct double5 in UFF.h

# ---------------- parent

def build_lib(fire, work):
    lib = os.path.join(work, 'lib'); os.makedirs(lib, exist_ok=True); os.makedirs(os.path.join(work, 'run'), exist_ok=True); so = os.path.join(lib, 'libMMFF_lib.so')
    for l in ('data', 'common_resources'):
        if not os.path.lexists(os.path.join(work, 'run', l)): os.symlink(os.path.join(fire, 'cpp/common_resources'), os.path.join(work, 'run', l))
    if os.path.exists(so): print('using', so); return
    inc = ['-I'+os.path.join(fire, 'cpp', d) for d in ('common', 'common/math', 'common/OpenCL', 'common/molecular', 'common/dataStructures', 'common/io', 'common_SDL')]; objs = []
    for s in ('libs/Molecular/MMFF_lib.cpp', 'common/math/DynamicOpt.cpp', 'common/math/ProjectiveDynamics_d.cpp'):   # -O1, no fast-math: IEEE doubles. ~0.55 GB RAM, 10 s
        o = os.path.join(lib, os.path.basename(s)[:-4]+'.o'); objs.append(o); print('compile', s, flush=True)
        subprocess.run(['g++', '-std=c++20', '-fPIC', '-fno-strict-aliasing', '-w', '-O1', '-march=native', '-fopenmp', '-DMMFF_lib_EXPORTS', '-DRELEASEBUILD', '-DWITH_FFTW', *inc, '-c', os.path.join(fire, 'cpp', s), '-o', o], check=True)
    subprocess.run(['g++', '-shared', '-fopenmp', '-o', so, *objs, '-lfftw3', '-lfftw3_omp'], check=True)

HEAD = """# Bonded energies and forces of molecules with PN H-bond dummy sites, {FF}. Reference for porting; spec: notes/reports/2026-12-30_firecore_site_springs_spec.md
# FireCore commit {commit}
# command: python3 -I -B scripts/dump_firecore_pn_springs.py FIRECORE WORKDIR data/hbond_pn/ref
# Evaluator: {ev}, double precision, compiled -O1 without fast-math. Units: Angstrom, eV, eV/Angstrom.
# Checked against independent formulas (numpy, double, central-difference forces): max |dE| = {dE:.1e} eV per term, max |dF| = {dF:.1e} eV/A over all blocks. Expect agreement of about that size.
# Non-bonded interactions are OFF (bNonBonded=false, no 1-2/1-3 subtraction); the independent formulas contain none, so the check above also shows that none leaked in.
# Files: atoms in the order of data/hbond_pn/mol/<name>.xyz, then sites in the order of ref/sites.dat. Dimers (x2) are two copies of the monomer, the second shifted by (0,0,12) A: ALL atoms of copy 1, then copy 2, then all sites (all lone pairs of both copies, then all donor-H sites).
# Two geometries: 'built' = xyz atoms + sites from FireCore's python builder; 'displaced' = every atom and site moved by its own fixed random vector (length uniform in 0..0.1 A){pinote}.
#
# SYSTEM name natoms nsites
# TERM   kind i j [k] [l] : parameters        one line per term, topology+parameters used in both geometries; indices as in the P lines. 'site' at the end marks terms with a site.
{terms}
# GEOM   name geometry
# E      kind  E_with_sites  E_site_terms  E_without_sites     [eV]; kind 'total' = sum. E_site_terms = the part of E_with_sites from terms that contain a site (from the independent formulas);
#                                                             E_without_sites = a separate FireCore build with no sites at all, at the same atom positions{pinote2}
# P      index what type host  x y z  fx fy fz  gx gy gz       what = atom|site; type = FireCore type of the atom, or of the host for a site; host = atom index of the site's host, -1 for atoms
#                                                             f = total bonded force with sites; g = bonded force in the build without sites (0 for site rows)
{pi}"""
HT = {'mmff': """#   bond i j : K l0            E = K*(l-l0)^2   (K already includes the factor 1/2 of FireCore's 1/2*k*(l-l0)^2)
#   angle i j k : c s K        apex j; E = K*(1-cos((th-th0)/2)) = K*(1-c*cos(th/2)-s*sin(th/2)), c=cos(th0/2), s=sin(th0/2)
#   pisigma i j : K c0         E = K*(p_i . h_ij - c0)^2, p_i = unit pi vector of atom i, h_ij = unit vector from i to j
#   pipi i j : K               E = K*(1-|p_i . p_j|)""",
 'uff': """#   bond i j : K l0            E = K*(l-l0)^2   (no 1/2; FireCore's UFF.h uses it in this form)
#   angle i j k : K C0 C1 C2 C3   apex j; E = K*(C0+C1*cos(th)+C2*cos(2th)+C3*cos(3th))
#   dihedral i j k l : K d n   E = K*(1+d*cos(n*phi)), phi about j-k; cos(phi) = n1.n2/(|n1||n2|), n1=(r_i-r_j)x(r_k-r_j), n2=(r_l-r_k)x(r_k-r_j)  (phi=0 is cis)
#   inversion i j k l : K C0 C1 C2   apex i; E = K*(C0+C1*cos(w)+C2*cos(2w)), sin(w) = -n.h_il, n = unit(h_ij x h_ik), cos(w)>=0"""}

def main():
    fire, work, out = [os.path.abspath(p) for p in sys.argv[1:4]]; commit = subprocess.run(['git', '-C', fire, 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()
    build_lib(fire, work); run = os.path.join(work, 'run'); env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1')
    for ff in ('mmff', 'uff'):
        D = {}
        for name, _ in SYSTEMS:
            for s in (1, 0):
                log = os.path.join(run, f'{ff}_{name}_{s}.log')
                with open(log, 'w') as lf: r = subprocess.run([sys.executable, '-I', '-B', SCRIPT, '--child', fire, work, ff, name, str(s)], cwd=run, env=env, stdout=lf, stderr=subprocess.STDOUT)
                if r.returncode: raise RuntimeError(f'child failed ({r.returncode}): {ff} {name} sites={s}; log {log}\n'+open(log, errors='replace').read()[-3000:])
                D[name, s] = d = json.load(open(os.path.join(run, f'{ff}_{name}_{s}.json')))
                for g in ('built', 'displaced'):
                    q = d['res'][g]; print(f"{ff:4s} {name:8s} sites={s} {g:9s} E=" + ' '.join(f"{k}:{v:.6f}" for k, v in q['E'].items()) + f"  dE={q['dE']:.1e} dF={q['dF']:.1e} dFpi={q['dFP']:.1e} degenerate_dihedrals={q['nbad']}  cpp-py: site_pos={d['dsite']:.1e} params={d['worst']:.1e}", flush=True)
            d = D[name, 1]; q = d['res']['built']; r = d['res']['relax']; n = d['n']; Fs = np.linalg.norm(q['Fs'], axis=1)
            print(f"  ITEM5 {ff} {name}: site-term E={sum(q['Es'].values()):.4f} {({k: round(v, 4) for k, v in q['Es'].items()})}  max|F| on sites={Fs[n:].max():.4f} on atoms={Fs[:n].max():.4f}; sites relaxed, atoms frozen: dE={r['E1']-r['E0']:.5f} gmax={r['g']:.1e}")
            for k, s in enumerate(d['S']): print(f"        site {k} on atom {s['host']} ({s['ht']}) |F|={Fs[n+k]:.4f} moves {r['d'][k]:.4f} A")
        write(ff, D, commit, out)

def write(ff, D, commit, out):
    blocks = [q for d in D.values() for g, q in d['res'].items() if g != 'relax']
    assert all(np.isfinite(np.array(q['F'])).all() and np.isfinite(list(q['E'].values())).all() for q in blocks), 'non-finite FireCore output; see the log lines above'
    dE = max(q['dE'] for q in blocks); dF = max(max(q['dF'], q['dFP']) for q in blocks); assert dE < 2e-6 and dF < 2e-5, (dE, dF)
    mm = ff == 'mmff'; L = [HEAD.format(FF='MMFFsp3' if mm else 'UFF', commit=commit, ev='MMFFsp3_loc.h (CPU)' if mm else 'UFF.h (CPU)', dE=dE, dF=dF, terms=HT[ff], pinote='; pi vectors likewise, then normalised' if mm else '', pinote2=' (and pi vectors)' if mm else '',
        pi='# PI     index  px py pz  tx ty tz  ux uy uz                    unit pi vector of node atom index; t = force on it, projected perpendicular to p, with sites; u = the same without sites (0 where that build has no pi vector, i.e. donor H)' if mm else '# There are no pi vectors in UFF.')]
    v3 = lambda v: ' '.join(f'{q+0.:15.9f}' for q in v)
    for name, _ in SYSTEMS:
        d, d0 = D[name, 1], D[name, 0]; n, ns = d['n'], d['ns']; L.append(f'SYSTEM {name} {n} {ns}')
        for t in d['T']:
            a = [q for q in t['a'][1 if t['k'] == 'pisigma' else 0:]]; a = [q-1000 if q >= 1000 else q for q in a]; L.append(f"TERM {kind(t)} {' '.join(map(str, a))} : {' '.join(f'{q:.12g}' for q in t['p'])}" + (' site' if any(n <= q < 1000 for q in t['a']) else ''))
        for g in ('built', 'displaced'):
            q, q0 = d['res'][g], d0['res'][g]; L += [f'GEOM {name} {g}'] + (['# '+q['note']] if q['note'] else [])
            for k in TERMS[ff]: L.append(f"E {k:9s} {q['E'][k]:18.10f} {q['Es'][k]:18.10f} {q0['E'][k]:18.10f}")
            L.append(f"E total     {sum(q['E'].values()):18.10f} {sum(q['Es'].values()):18.10f} {sum(q0['E'].values()):18.10f}")
            for i in range(n+ns): L.append(f"P {i:3d} {'atom' if i < n else 'site'} {d['types'][i] if i < n else d['S'][i-n]['ht']:5s} {-1 if i < n else d['S'][i-n]['host']:3d} {v3(q['x'][i])} {v3(q['F'][i])} {v3(q0['F'][i])}")
            if mm:
                for i in d['nodes']: L.append(f"PI {i:3d} {v3(q['P'][i])} {v3(q['FP'][i])} {v3(q0['FP'][i])}")
    f = os.path.join(out, f'springs_{ff}.dat'); open(f, 'w').write('\n'.join(L)+'\n'); print('wrote', f, os.path.getsize(f), 'bytes')

if __name__ == '__main__':
    if sys.argv[1] == '--child': child(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6] == '1')
    else: main()
