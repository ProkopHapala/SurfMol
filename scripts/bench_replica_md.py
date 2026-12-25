#!/usr/bin/env python3
"""End-to-end test of the case-1 replica kernel (opencl/raff_replica.cl): realistic molecules and clusters, thousands of replicas, f32 on NVIDIA GPU.
  python3 scripts/bench_replica_md.py parity|sat|cost|relax|hot|dyn|check|wall|fire|params|ref|layerA|layerB|layerC|layerD|layerE [system ...]    -> stdout + debug/bench_replica_md/*.tsv
parity: GPU f32 forces/energies vs numpy f64 and vs finite differences;  sat: throughput vs number of replicas;  cost: soft vs hard cost, crossover;
relax: GPU time until 90% of replicas have max|F|<tol, scanned over scheme, substeps n, step H, damping;  dyn: energy/momentum drift of free dynamics at 300 K;
A system may carry a bonded model, e.g. xylitol:mmff. Models: ports (default, 30 eV/A2), portsM (stiffness, lengths, angles of MMFFsp3), portsK (portsM + pi-pi), mmff, mmffA (hydrogens as nodes too, as in FireCore's benchmark), mmffN (no pi-sigma on sp3 atoms with a lone pair and no pi neighbor),
uff (production UFF), uffNT (without dihedrals), uffB (bonds only), portsU (ports with bond k, l0 of UFF, angles of the types, pi-pi).
layerA, layerB [base systems]: ports against MMFFsp3 in the same kernel, cost of a step / time to a relaxed structure (steps 4, 5 of the E1 plan); layerC: PD iterations with momentum, two snapshot sets.
params: MMFFsp3 parameters of the nodes vs those FireCore uploads (debug/bench_replica_md/mmffsp3_<system>.npz, made by dump_firecore_params.py from the typed xyz written here);
ref: f64 MMFFsp3 reference vs finite differences, invariants and FireCore's own kernel getMMFFf4."""
import os, sys, itertools, numpy as np, pyopencl as cl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, 'debug', 'bench_replica_md'); os.makedirs(OUT, exist_ok=True)
dev = next((d for p in cl.get_platforms() for d in p.get_devices() if 'NVIDIA' in d.vendor), None); assert dev is not None, 'bench_replica_md: no NVIDIA OpenCL device'
ctx = cl.Context([dev]); q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE); RW = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
TU = 10.1805                              # fs per internal time unit (A, amu, eV)
KB = 8.617333e-5; KBOND = 30.             # eV/A^2: typical C-H, C-C stretch; heavy-heavy bonds have two ports, KBOND/2 each. Bending comes from the same ports (no separate angle parameter)
MASS = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999}; RC = {'H': .354, 'C': .757, 'N': .70, 'O': .658}; RE = {'H': (1.4430, .00190802), 'C': (1.9255, .00455323), 'N': (1.8300, .00299212), 'O': (1.7500, .00260185)}  # data/ElementTypes.dat
BCI = {('O', 'H'): .40, ('N', 'H'): .35, ('C', 'H'): .06, ('O', 'C'): .25, ('N', 'C'): .20}  # bond charge increments: first atom negative (rough, for realistic electrostatics only)
FIRECORE = os.environ.get('FIRECORE', os.path.join(os.path.dirname(ROOT), 'FireCore'))
ATYPES = os.path.join(FIRECORE, 'tests', 'tMMFF', 'epair', 'Paolos_Data', 'AtomTypes.dat')  # the table of FireCore's xylitol benchmark; NOT data/AtomTypes.dat, which has other Asp, Ksp, Kpp
KSP_SCALE = 3.                            # FireCore MMFFBuilder.h: Ksp_Scale, applied to both Ksp and Kpp
def read_atypes():                        # name -> dict; columns: name parent element epair nv ne npi sym Ruff RvdW EvdW Q H Ass Asp Kss Ksp Kep Kpp
    T = {}
    for l in open(ATYPES):
        w = l.split('#')[0].split()
        if len(w) >= 19: T[w[0]] = dict(ne=int(w[5]), npi=int(w[6]), **{k: float(w[i]) for k, i in dict(Ass=13, Asp=14, Kss=15, Ksp=16, Kpp=18).items()})
    assert T, f'read_atypes: no complete rows in {ATYPES}'; return T
def read_btypes():                        # (element, element, order) -> l0, k ; data/BondTypes.dat is identical to FireCore's
    T = {}
    for l in open(os.path.join(ROOT, 'data', 'BondTypes.dat')):
        w = l.split('#')[0].split()
        if len(w) == 5: T[w[0], w[1], int(w[2])] = T[w[1], w[0], int(w[2])] = (float(w[3]), float(w[4]))
    return T
def read(name):
    L = open(os.path.join(ROOT, 'data', 'xyz', name + '.xyz')).read().split('\n'); n = int(L[0].split()[0]); T = [l.split() for l in L[2:2+n]]; assert len(T) == n and all(t[0] in MASS for t in T), f'{name}: unexpected atoms'; return [t[0] for t in T], np.array([[float(c) for c in t[1:4]] for t in T])
def cluster(name, grid, gap=2.6):         # copies on a (ny,nz) grid, long axis along x, spacing = extent of nuclei + gap
    el, X = read(name); X = X - X.mean(0); X = X @ np.linalg.svd(X, full_matrices=False)[2].T; d = np.ptp(X, axis=0) + gap; return el * (grid[0] * grid[1]), np.concatenate([X + np.array([0, i * d[1], j * d[2]]) for i in range(grid[0]) for j in range(grid[1])])
SYS = {'xylitol': lambda: read('xylitol'), 'GC_pair': lambda: read('guanine-cytosine'), 'C16H34': lambda: read('nHexadecan'), 'nonane_x2': lambda: read('nNonan_cross'),
       'xylitol_x4': lambda: cluster('xylitol', (2, 2)), 'pentacene_x2': lambda: read('hydropentacene_cross')}
class System:
    def __init__(s, name, mH=None, model=None):  # mH: hydrogen mass repartitioning (mass taken from the heavy neighbor, total mass unchanged)
        s.base = name.split(':')[0]; s.model = model = model or (name.split(':') + ['ports'])[1]; assert model in ('ports', 'portsM', 'portsK', 'mmff', 'mmffA', 'mmffN', 'portsU', 'uff', 'uffG', 'uffNT', 'uffNTG', 'uffB', 'uffNA', 'uffNAG'), f'unknown bonded model {model}'
        el, X = SYS[s.base](); X = X - X.mean(0); el = np.array(el); r = np.array([RC[e] for e in el]); d = np.linalg.norm(X[:, None] - X[None], axis=2); A = (d < 1.25 * (r[:, None] + r[None])) & (d > .1)
        o = np.argsort(A.sum(1) <= 1, kind='stable'); el, X, A = el[o], X[o], A[np.ix_(o, o)]; n = len(el); s.name, s.el, s.X, s.A, s.n = name, el, X, A, n; assert A.sum(1).max() <= 4 and A.sum(1).min() >= 1, f'{name}: valence {A.sum(1)}'
        s.nn = nn = n if model == 'mmffA' else int((A.sum(1) > 1).sum()); s.wg = wg = (n + 31) // 32 * 32; assert wg <= 128
        s.m = np.array([MASS[e] for e in el])
        if mH:
            for i in np.flatnonzero(el == 'H'): j = np.flatnonzero(A[i])[0]; s.m[j] -= mH - s.m[i]; s.m[i] = mH
        q_ = np.zeros(n)
        for i, j in zip(*np.nonzero(A)): c = BCI.get((el[i], el[j]), 0.); q_[i] -= c; q_[j] += c
        s.q = q_; s.R = np.array([RE[e][0] for e in el]); s.E = np.array([RE[e][1]**.5 for e in el])
        s.neigh = np.full((nn, 4), -1, np.int32); s.port = np.zeros((nn, 4, 4)); s.bk = np.full((wg, 4), -1, np.int32); nb = np.zeros(n, int); s.Kii = np.zeros(wg)
        for i in range(nn):
            for k, j in enumerate(np.flatnonzero(A[i])): kk = KBOND * (.5 if j < nn else 1.); s.neigh[i, k] = j; s.port[i, k] = (*(X[j] - X[i]), kk); s.bk[j, nb[j]] = i * 4 + k; nb[j] += 1; s.Kii[i] += kk; s.Kii[j] += kk
        s.ex = A | (A.astype(int) @ A > 0) | np.eye(n, dtype=bool); s.mask = np.zeros((wg, 4), np.uint32)
        for i, j in zip(*np.nonzero(s.ex)): s.mask[i, j >> 5] |= np.uint32(1 << (j & 31))
        s.req = np.zeros((wg, 4)); s.req[:n] = np.stack([s.R, s.E, s.q, 1 / s.m], 1); lab = np.arange(n)
        for _ in range(n): lab = np.array([lab[A[i] | (np.arange(n) == i)].min() for i in range(n)])
        s.nmol = len(np.unique(lab)); s.shared = [cl.Buffer(ctx, RW, hostbuf=a) for a in (s.req.astype('f4'), s.neigh, s.port.astype('f4'), s.bk, s.mask, s.Kii.astype('f4'))]; s.progs = {}; s.bond = 0; s.extra = []
        if model != 'ports': s.set_model()
    def types(s):                         # atom types from element, number of neighbors, and sp2 neighbors
        t = []; sp2 = [e == 'C' and s.A[i].sum() == 3 for i, e in enumerate(s.el)]
        for i, e in enumerate(s.el):
            c = (e, int(s.A[i].sum())); y = {('H', 1): 'H_', ('C', 4): 'C_3', ('C', 3): 'C_R', ('O', 2): 'O_3', ('O', 1): 'O_2', ('N', 2): 'N_2', ('N', 3): 'N_R' if any(sp2[j] for j in np.flatnonzero(s.A[i])) else 'N_3'}.get(c)
            assert y, f'types({s.name}): no MMFFsp3 type for atom {i}, element {e} with {c[1]} neighbors'; t.append(y)
        return t
    def mmff(s, fc=False):                # fc=True: Kpp on every bond as FireCore does (only to compare with it); fc=False: pi-pi only on conjugated bonds, none in alkanes. MMFFsp3 parameters of the nodes, slots as in s.neigh; ported from FireCore cpp/common/molecular/MMFFBuilder.h:toMMFFsp3_loc, assignBondParams (inferred bond order)
        AT, BT = read_atypes(), read_btypes(); s.ty = ty = s.types(); nn = s.nn; H = dict(ne=0, npi=0, Kpp=0.); par = [H if t == 'H_' else AT[t] for t in ty]
        s.apars, s.bLs, s.bKs, s.Ksp, s.Kpp = (np.zeros((nn, 4)) for _ in range(5)); pi = [p['npi'] > 0 for p in par]; ok = [pi[i] or (p['ne'] > 0 and any(pi[j] for j in np.flatnonzero(s.A[i]))) for i, p in enumerate(par)]  # ok: own pi electrons, or a lone pair next to a pi atom (carboxylic OH, amine)
        for i in range(nn):
            if ty[i] == 'H_': j = s.neigh[i, 0]; s.apars[i] = 0, 1, 0, 0; s.bLs[i, 0], s.bKs[i, 0] = BT['H', s.el[j], 1]; continue  # hydrogen as a node (model mmffA): only its bond
            if s.A[i].sum() == 1: par[i] = dict(par[i], Ksp=0.)  # terminal atom as a node: its pi vector acts on nothing
            a = par[i]; js = s.neigh[i][s.neigh[i] >= 0]; h = np.radians(a['Ass']) / 2; conj = a['npi'] == 0 and any(par[j]['npi'] > 0 for j in js)  # sp3 atom next to a pi atom: pi vector exactly perpendicular to its bonds
            s.apars[i] = np.cos(h), np.sin(h), 4 * a['Kss'], 0. if conj else np.sin(np.radians(a['Asp']))
            for k, j in enumerate(js):
                b = (s.el[i], s.el[j], 1 + min(a['npi'], par[j]['npi'])); assert b in BT, f'mmff({s.name}): no bond type {b} for atoms {i} {ty[i]} - {j} {ty[j]}'; s.bLs[i, k], s.bKs[i, k] = BT[b]
                s.Ksp[i, k] = a['Ksp'] * KSP_SCALE if a['npi'] > 0 or a['ne'] > 0 else 0.; s.Kpp[i, k] = (a['Kpp'] * par[j]['Kpp'])**.5 * KSP_SCALE if fc or (ok[i] and ok[j] and (pi[i] or pi[j])) else 0.
        s.pi0 = np.tile([0., 0., 1.], (nn, 1))  # start of the pi vectors: minimum of the pi-sigma term at the input geometry; atoms with 4 bonds have no pi-sigma, so any direction does
        for i in range(nn):
            js = s.neigh[i][s.neigh[i] >= 0]; h = s.X[js] - s.X[i]; h /= np.linalg.norm(h, axis=1)[:, None]; w = s.apars[i, 3]
            if len(js) in (1, 4): continue
            u = np.cross(h[0], h[1]) if len(js) == 2 and w == 0 else -h.sum(0) if len(js) == 2 else np.cross(h[1] - h[0], h[2] - h[0]); l = np.linalg.norm(u); assert l > 1e-3, f'mmff({s.name}): pi vector of node {i} {ty[i]} undefined, |u|={l}'
            if len(js) == 3 and w != 0 and (h @ u).sum() * w < 0: u = -u
            s.pi0[i] = u / l
        return s
    def set_model(s):                     # bonded parameters of the other models; the graph (neigh, bk) stays
        s.mmff(); on = s.neigh >= 0
        if s.model.startswith('uff'): s.set_uff(); return
        if s.model == 'portsU':
            U = s.uff_dump()
            for i, k in zip(*np.nonzero(on)): b = U['bonPar'][U['neighBs'][i][list(U['neighs'][i]).index(s.neigh[i, k])]]; s.bKs[i, k], s.bLs[i, k] = 2 * b[0], b[1]      # UFF energy is k dl^2
        if s.model == 'mmffN': s.Ksp[(s.apars[:, 3] != 0)] = 0.
        j = np.where(on, s.neigh, 0); half = np.where(s.neigh >= s.nn, 1, .5) * on; s.bond = {'portsM': 0, 'portsK': 2, 'portsU': 2}.get(s.model, 1); W = s.bKs * half; ap = s.apars
        if s.bond == 1: port = np.stack([s.bLs, W, s.Ksp, 0 * W], 2)
        else: port = s.port = np.concatenate([s.ideal_ports() * s.bLs[..., None], W[..., None]], 2)
        if s.bond == 2: h = port[..., :3] / np.where(on, s.bLs, 1)[..., None]; ap = np.zeros((s.nn, 4)); ap[:, :3] = [v[2] if (v := np.linalg.svd(h[i][on[i]])[2]) is not None else 0 for i in range(s.nn)]; ap[s.apars[:, 3] != 0] = [0, 0, 1, 0]  # planar atoms: normal of the ports
        s.Kii = np.zeros(s.wg); np.add.at(s.Kii, np.nonzero(on)[0], W[on]); np.add.at(s.Kii, j[on], W[on]); s.zpi = ap[:, :3]; s.shared[2] = cl.Buffer(ctx, RW, hostbuf=port.astype('f4')); s.shared[5] = cl.Buffer(ctx, RW, hostbuf=s.Kii.astype('f4'))
        if s.bond: s.extra = [cl.Buffer(ctx, RW, hostbuf=np.ascontiguousarray(a, 'f4')) for a in (ap, np.where(s.neigh < s.nn, s.Kpp, 0) * on)]
    def uff_dump(s):                      # topology, index lists, parameters from the production Rust code (crates/libs/molff, bin dump_uff), cached
        import subprocess; fi = os.path.join(OUT, f'uff_{s.base}.in'); fo = fi[:-2] + 'txt'; i, j = np.nonzero(np.triu(s.A)); txt = f'{s.n} {len(i)}\n{",".join(s.el)}\n' + ''.join('%.8f %.8f %.8f\n' % tuple(x) for x in s.X) + ''.join(f'{a} {b}\n' for a, b in zip(i, j))
        src = [os.path.join(ROOT, p) for p in ('crates/libs/molff/src/uff.rs', 'crates/libs/moltopo/src/params.rs', 'crates/libs/moltopo/src/assign_uff.rs', 'data/ElementTypes.dat', 'data/AtomTypes.dat')]   # the cache is older than the code or tables: parameters may have changed
        if not (os.path.exists(fo) and os.path.exists(fi) and open(fi).read() == txt and os.path.getmtime(fo) > max(map(os.path.getmtime, src))):
            with open(fi, 'w') as f: f.write(txt)
            r = subprocess.run(['cargo', 'run', '-q', '--release', '-p', 'molff', '--bin', 'dump_uff', '--', fi, os.path.join(ROOT, 'data')], cwd=ROOT, capture_output=True, text=True); assert r.returncode == 0, f'uff_dump({s.base}): {r.stderr[-2000:]}'
            with open(fo, 'w') as f: f.write(r.stdout)
        D = {}
        for l in open(fo):
            w = l.split()
            if len(w) < 2 or not w[1].isdigit(): continue
            if w[0] == 'types': D['types'] = w[2:]
            else: a = np.array([float(v) for v in w[2:]]).reshape(-1, int(w[1])); D[w[0]] = a if 'Par' in w[0] else a.astype(np.int32)
        return D
    def set_uff(s):
        U = s.U = s.uff_dump(); s.bond = 3; nd, ni, na = len(U['dihPar']), len(U['invPar']), len(U['angPar']); nf, i0d, i0i, i0a, _ = U['sizes'][:, 0]; I0, N, J = (U[k][:, 0] for k in ('a2fI0', 'a2fN', 'a2fJ')); L = [J[I0[i]:I0[i] + N[i]] for i in range(s.n)]
        M = s.model.rstrip('G'); full = M in ('uff', 'uffNA')         # suffix G: force pieces in global memory; uffNA: all terms evaluated, index lists empty; only to time the assembly, wrong forces
        assert i0d == 0 and i0i == 4 * nd and i0a == i0i + 4 * ni, f'set_uff({s.name}): unexpected order of force pieces {i0d} {i0i} {i0a}'; cut = 0 if full else 4 * nd      # without dihedrals the array is shortened too, its size matters for speed
        keep = lambda j: M not in ('uffB', 'uffNA') and j >= cut; L = [[j - cut for j in l if keep(j)] for l in L]; N = np.array([len(l) for l in L], np.int32); I0 = (np.cumsum(N) - N).astype(np.int32); J = np.array([j for l in L for j in l] + [0], np.int32)
        s.defs = dict(NF=1 if M == 'uffB' else i0a + 3 * na - cut, NDIH=nd if full else 0, NINV=ni if M != 'uffB' else 0, NANG=na if M != 'uffB' else 0, I0DIH=i0d, I0INV=i0i - cut, I0ANG=i0a - cut, FIG=int(s.model.endswith('G'))); s.npiece = int(N.sum())
        pad = lambda a, w, t: np.concatenate([np.pad(a, ((0, 0), (0, w - a.shape[1]))), np.zeros((1, w))]).astype(t); bf = lambda a: cl.Buffer(ctx, RW, hostbuf=np.ascontiguousarray(a))
        s.extra = [bf(a) for a in (U['neighs'], U['neighBs'], pad(U['bonPar'], 2, 'f4'), pad(U['angNgs'], 2, 'i4'), pad(U['angPar'][:, 1:], 4, 'f4'), pad(U['angPar'][:, :1], 1, 'f4'), pad(U['dihNgs'], 4, 'i4'), pad(U['dihPar'], 4, 'f4'), pad(U['invNgs'], 4, 'i4'), pad(U['invPar'], 4, 'f4'), I0, N, J)]
        s.Kii = np.zeros(s.wg); [np.add.at(s.Kii, [i], 2 * U['bonPar'][b, 0]) for i in range(s.n) for b in U['neighBs'][i] if b >= 0]; s.shared[5] = cl.Buffer(ctx, RW, hostbuf=s.Kii.astype('f4'))
    def ref_uff(s, x):                    # f64 forces of the production Rust code (uff_eval in libmolff.so); T = energies of bonds, angles, dihedrals, inversions
        import ctypes, json, subprocess; V = ctypes.c_void_p; D = np.ctypeslib.ndpointer(np.float64, flags='C')
        if not hasattr(s, 'lib'):
            t = json.loads(subprocess.run(['cargo', 'metadata', '--format-version', '1', '--no-deps'], cwd=ROOT, capture_output=True, text=True, check=True).stdout)['target_directory']; s.lib = l = ctypes.CDLL(os.path.join(t, 'release', 'libmolff.so')); l.uff_new.restype = V; l.uff_new.argtypes = [ctypes.c_int, ctypes.c_char_p, np.ctypeslib.ndpointer(np.int32, flags='C'), ctypes.c_int, D, ctypes.c_char_p]; l.uff_set_pos.argtypes = [V, D]; l.uff_eval.argtypes = [V, D, D]; l.uff_eval.restype = ctypes.c_double
            B = np.ascontiguousarray(np.argwhere(np.triu(s.A)).astype(np.int32)); s.h = l.uff_new(s.n, ','.join(s.el).encode(), B, len(B), np.ascontiguousarray(s.X), os.path.join(ROOT, 'data').encode())
        x = np.ascontiguousarray(x, float); s.lib.uff_set_pos(s.h, x); F = np.empty((s.n, 3)); T = np.empty(4); s.lib.uff_eval(s.h, F, T); return F, T.sum()
    def ideal_ports(s):                   # unit port vectors with the MMFFsp3 angles, relaxed from the input geometry, so chirality is kept
        U = np.zeros((s.nn, 4, 3)); nr = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
        for i in range(s.nn):
            js = s.neigh[i][s.neigh[i] >= 0]; m = len(js); h = nr(s.X[js] - s.X[i]); c0 = 2 * s.apars[i, 0]**2 - 1; flat = s.apars[i, 3] == 0 and m == 3
            for _ in range(1000):
                if flat: n = nr(np.cross(h[1] - h[0], h[2] - h[0])); h = nr(h - (h @ n)[:, None] * n)
                G = h @ h.T - c0; np.fill_diagonal(G, 0); h = nr(h - .1 * G @ h)
            U[i, :m] = h
        return U
    def prog(s, **o):
        k = tuple(sorted(o.items()))
        if k not in s.progs: d = dict(WG=s.wg, NATOM=s.n, NNODE=s.nn, NSUB=1, MODE=0, COREIN=0, FIX=0, BOND=s.bond, **getattr(s, 'defs', {})); d.update(o); s.progs[k] = cl.Program(ctx, open(os.path.join(ROOT, 'opencl', 'raff_replica.cl')).read()).build([f'-D {a}={b}' for a, b in d.items()] + ['-cl-mad-enable', '-cl-nv-verbose'])
        return s.progs[k]
    def alloc(s, ns, x, v=None, pi=None):
        if s.bond in (1, 2): P = np.tile(s.pi0, (ns, 1, 1)) if pi is None else pi; O = np.zeros((ns, s.nn, 4), 'f4'); O[..., :3] = P; s.dyn = [cl.Buffer(ctx, RW, hostbuf=O), cl.Buffer(ctx, RW, hostbuf=0 * O)]
        else: s.dyn = [cl.Buffer(ctx, RW, hostbuf=np.zeros((ns * s.defs['NF'], 3), 'f4'))] if s.bond == 3 and s.defs['FIG'] else []
        P = np.zeros((ns, s.wg, 4), 'f4'); V = P.copy(); P[:, :s.n, :3] = x; V[:, :s.n, :3] = 0 if v is None else v; s.ns = ns; s.bp, s.bv = (cl.Buffer(ctx, RW, hostbuf=a) for a in (P, V)); s.bf, s.bh = (cl.Buffer(ctx, RW, hostbuf=np.zeros_like(P)) for _ in range(2)); s.ba = cl.Buffer(ctx, RW, hostbuf=np.zeros((ns, s.wg, 2), 'f4')); s.dk = cl.Kernel(s.prog(), 'diag'); s.dk.set_args(s.bp, s.bv, *s.shared, s.bf, s.bh, s.ba, *s.extra, *s.dyn)
    def kern(s, nout, H, cv, **o): k = cl.Kernel(s.prog(**o), 'run'); k.set_args(s.bp, s.bv, *s.shared, np.int32(nout), np.float32(H / TU), np.float32(cv), *s.extra, *s.dyn); return k
    def go(s, k): e = cl.enqueue_nd_range_kernel(q, k, (s.ns * s.wg,), (s.wg,)); return e
    def get(s, b, w=4): a = np.empty((s.ns, s.wg, w), 'f4'); cl.enqueue_copy(q, a, b); return a[:, :s.n].astype(float)
    def diag(s): s.go(s.dk).wait(); return s.get(s.bf)
    def starts(s, ns, noise, seed=0): return s.X + np.random.default_rng(seed).normal(0, noise, (ns, s.n, 3))
el_t = lambda e: (e.profile.end - e.profile.start) * 1e-9
TAG = ''                                  # added to file names when bonded models are compared
def table(fn, title, head, rows):
    fn = fn.replace(':', '_').replace('.tsv', TAG + '.tsv')
    w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]; print(f'\n== {title}'); [print('  '.join(str(c).ljust(w[i]) for i, c in enumerate(r))) for r in [head] + rows]; sys.stdout.flush()
    with open(os.path.join(OUT, fn), 'w') as f: [f.write('\t'.join(map(str, r)) + '\n') for r in [head] + rows]
# ---- f64 reference, written independently of the kernel
def conv_pi(s, x, n, tol=1e-12):          # ports with pi-pi: rotations and pi axes converged together; returns axes and number of sweeps to 1e-3, 1e-12
    k3 = None; js = [s.neigh[i][s.neigh[i] >= 0] for i in range(s.nn)]
    for it in range(1, 5000):
        m = np.zeros_like(n)
        for i in range(s.nn):
            j = js[i]; M = ((x[j] - x[i]) * s.port[i, :len(j), 3:4]).T @ s.port[i, :len(j), :3]; t = sum((s.Kpp[i, a] * (1 if n[c] @ n[i] >= 0 else -1) * n[c] for a, c in enumerate(j) if c < s.nn), start=np.zeros(3)); u, _, vt = np.linalg.svd(M + np.outer(t, s.zpi[i])); u[:, 2] *= np.sign(np.linalg.det(u @ vt)); m[i] = u @ vt @ s.zpi[i]
        d = np.abs(m - n).max(); n = m; k3 = it if k3 is None and d < 1e-3 else k3
        if d < tol: return n, k3, it
    raise RuntimeError(f'conv_pi({s.name}): pi axes not converged, last change {d:.1e}')
def ref(s, x, n=None):                    # n: unit pi vectors (MMFFsp3, ports with pi-pi)
    d = x[None] - x[:, None]; r = np.sqrt((d**2).sum(2)) + np.eye(s.n); R0 = s.R[:, None] + s.R; E0 = s.E[:, None] * s.E; b2 = 2.89; d1 = .2; u1 = -1 + b2 * d1**2; S = 2 * b2 * d1; L = 3.5 * -u1 / S; B = 3 * u1 + L * S; sr = r - R0; t = (sr - d1) / L
    U = np.where(sr < d1, b2 * sr**2 - 1, np.where(t < 1, (1 - t)**3 * (u1 + t * B), 0)) * E0; dU = np.where(sr < d1, 2 * b2 * sr, np.where(t < 1, (1 - t)**2 * (B - 3 * u1 - 4 * t * B) / L, 0)) * E0
    c = np.maximum(.8 * R0 - r, 0); U += 120 * E0 * c**2; dU -= 240 * E0 * c; qq = 14.399645 * s.q[:, None] * s.q; U += qq / np.sqrt(r**2 + 1); dU -= qq * r / (r**2 + 1)**1.5; w = ~s.ex; F = ((dU / r * w)[..., None] * d).sum(1); E = .5 * (U * w).sum()
    if s.bond == 3: assert s.model in ('uff', 'uffG'), f'ref: {s.model} has no f64 reference'; f, e = s.ref_uff(x); return F + f, E + e
    if s.bond == 1: f, _, e = ref_mmff(s, x, n); return F + f, E + e.sum()
    for i in range(s.nn):
        js = s.neigh[i][s.neigh[i] >= 0]; k = s.port[i, :len(js), 3]; P = s.port[i, :len(js), :3]; D = x[js] - x[i]; M = (D * k[:, None]).T @ P; t = 0
        if s.bond == 2: kj = [(s.Kpp[i, a], n[j]) for a, j in enumerate(js) if j < s.nn and s.Kpp[i, a] > 0]; t = sum((a * (1 if m @ n[i] >= 0 else -1) * m for a, m in kj), start=np.zeros(3)); M = M + np.outer(t, s.zpi[i])
        u, _, vt = np.linalg.svd(M); u[:, 2] *= np.sign(np.linalg.det(u @ vt)); e = D - P @ (u @ vt).T; f = k[:, None] * e; F[i] += f.sum(0); np.add.at(F, js, -f); E += .5 * (k * (e**2).sum(1)).sum()
        if s.bond == 2: E += .5 * (sum(a for a, _ in kj) - (u @ vt @ s.zpi[i]) @ t)
    return F, E
def parity(S):
    rows = []; nr = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    for s in S:
        x = s.starts(4, .1); pi = nr(s.pi0 + np.random.default_rng(9).normal(0, .3, (4, s.nn, 3))) if s.bond in (1, 2) else None; s.alloc(4, x, pi=pi); fe = s.diag(); er = []; ee = []; P4 = lambda i: None if pi is None else pi[i].astype('f4').astype(float)
        for i in range(4): F, E = ref(s, x[i].astype('f4').astype(float), P4(i)); er.append(np.abs(F - fe[i, :, :3]).max()); ee.append(abs(E - fe[i, :, 3].sum()))
        h = 1e-5; x0 = x[0]; N = (lambda y: conv_pi(s, y, P4(0))[0]) if s.bond == 2 else (lambda y: P4(0)); Fr = ref(s, x0, N(x0))[0]; g = 0
        for a, c in ((0, 0), (s.nn // 2, 1), (s.n - 1, 2)): xp = x0.copy(); xm = x0.copy(); xp[a, c] += h; xm[a, c] -= h; g = max(g, abs(-(ref(s, xp, N(xp))[1] - ref(s, xm, N(xm))[1]) / 2 / h - Fr[a, c]))
        log = s.prog(MODE=1, NSUB=4, FIX=1).get_build_info(dev, cl.program_build_info.LOG); sp = [l.strip() for l in log.split('\n') if 'spill' in l.lower()]
        rows.append([s.name, s.n, s.nn, s.nmol, s.wg, f'{s.q.sum():.1e}', f'{np.abs(Fr).max():.1f}', f'{max(er):.1e}', f'{max(ee):.1e}', f'{g:.1e}', (sp or ['no spill'])[0][:30]])
    table('parity.tsv', 'parity: GPU f32 vs numpy f64 (4 replicas, noise 0.1 A); last column checks the reference against finite differences', ['system', 'atoms', 'nodes', 'molecules', 'WG', 'charge', 'max|F| eV/A', 'max|dF|', '|dE| eV', 'F_ref vs -dE/dx', 'registers'], rows)
def ref_mmff(s, x, n):                     # MMFFsp3 bonded part, f64: unit pi vectors n -> forces on atoms, forces on pi vectors (perpendicular to them), energies (bond, angle, pi-sigma, pi-pi)
    F = np.zeros((s.n, 3)); G = np.zeros((s.nn, 3)); E = np.zeros(4)
    for i in range(s.nn):
        js = s.neigh[i][s.neigh[i] >= 0]; m = len(js); d = x[js] - x[i]; l = np.sqrt((d**2).sum(1)); h = d / l[:, None]; c0, s0, K, w = s.apars[i]; g = np.zeros((m, 3)); r = np.zeros(m)  # g = dE/dh, r = dE/dl
        on = js > i; dl = (l - s.bLs[i, :m]) * on; r += s.bKs[i, :m] * dl; E[0] += .5 * (s.bKs[i, :m] * dl**2).sum()                              # every bond once; caps have index >= nn > i
        for a in range(m):
            for b in range(a): u = h[a] @ h[b]; c, t = ((1 + u) / 2)**.5, ((1 - u) / 2)**.5; E[1] += K * (1 - c * c0 - t * s0); q_ = -K * (c0 / c - s0 / t) / 4; g[a] += q_ * h[b]; g[b] += q_ * h[a]  # K(1-cos((a-a0)/2))
        e = h @ n[i] - w; ks = s.Ksp[i, :m]; E[2] += (ks * e**2).sum(); g += (2 * ks * e)[:, None] * n[i]; G[i] -= (2 * ks * e) @ h
        for k, j in enumerate(js):
            if on[k] and j < s.nn and s.Kpp[i, k] > 0: c = n[i] @ n[j]; E[3] += s.Kpp[i, k] * (1 - abs(c)); G[i] += s.Kpp[i, k] * np.sign(c) * n[j]; G[j] += s.Kpp[i, k] * np.sign(c) * n[i]
        f = -r[:, None] * h - (g - (g * h).sum(1)[:, None] * h) / l[:, None]; np.add.at(F, js, f); F[i] -= f.sum(0)
    return F, G - (G * n).sum(1)[:, None] * n, E
def firecore_mmff(s, x, n):                # the same quantities from FireCore's production kernel getMMFFf4 (f32), one system, no periodic images, no van der Waals subtraction
    if not hasattr(firecore_mmff, 'pr'): firecore_mmff.pr = cl.Program(ctx, open(os.path.join(FIRECORE, 'cpp', 'common_resources', 'cl', 'relax_multi.cl')).read()).build()
    P = np.zeros((s.n + s.nn, 4), 'f4'); P[:s.n, :3] = x; P[s.n:, :3] = n; ng = np.full((s.n, 4), -1, 'i4'); ng[:s.nn] = s.neigh; B = lambda a: cl.Buffer(ctx, RW, hostbuf=np.ascontiguousarray(a)); f4 = lambda a: B(a.astype('f4')); bF, bR = f4(0 * P), f4(np.zeros((s.nn * 8, 4))); Z = f4(np.zeros((s.n, 12)))
    k = cl.Kernel(firecore_mmff.pr, 'getMMFFf4'); A = (np.array([s.n, s.nn, 0, 0], 'i4'), B(P), bF, bR, B(ng), B(0 * ng), Z, f4(s.apars), f4(s.bLs), f4(s.bKs), f4(s.Ksp), f4(s.Kpp), Z, Z, Z, np.int32(1), np.int32(0)); k.set_args(*A); cl.enqueue_nd_range_kernel(q, k, (s.nn, 1), None).wait()
    f = np.empty_like(P); R = np.empty((s.nn * 8, 4), 'f4'); cl.enqueue_copy(q, f, bF); cl.enqueue_copy(q, R, bR); F = f[:, :3].astype(float); R = R[:, :3].astype(float).reshape(2, s.nn, 4, 3)
    for i in range(s.nn):
        for a, j in enumerate(s.neigh[i]):
            if j >= 0: F[j] += R[0, i, a]
            if 0 <= j < s.nn: F[s.n + j] += R[1, i, a]
    return F[:s.n], F[s.n:], float(f[:s.n, 3].astype(float).sum())
def ref_check(S):                          # step 2 of notes/tasks/2026-12-22_ports_vs_mmffsp3_plan.md
    rows = []; h = 1e-5; nrm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True); rg = np.random.default_rng(5); bad = []
    for s in S:
        for fc in (True, False):
            s.mmff(fc=fc); eF = eG = P = L = dF = dG = dE = 0.; ter = np.zeros(4); E0 = ref_mmff(s, s.X, s.pi0)[2]
            for noise, npi in ((.02, .1), (.1, .3), (.1, 3.)):      # last one: pi vectors nearly random
                x = s.X + rg.normal(0, noise, s.X.shape); n = nrm(s.pi0 + rg.normal(0, npi, s.pi0.shape)); F, G, E = ref_mmff(s, x, n); ter = np.maximum(ter, E); en = lambda x, n: ref_mmff(s, x, nrm(n))[2].sum()
                P = max(P, np.abs(F.sum(0)).max()); L = max(L, np.abs(np.cross(x, F).sum(0) + np.cross(n, G).sum(0)).max())
                for ref_, var, other in ((F, x, 0), (G, n, 1)):
                    for a in range(len(var)):
                        for c in range(3):
                            u = var.copy(); u[a, c] += h; v = var.copy(); v[a, c] -= h; de = abs(-((en(u, n) - en(v, n)) if other == 0 else (en(x, u) - en(x, v))) / 2 / h - ref_[a, c])
                            if other == 0: eF = max(eF, de)
                            else: eG = max(eG, de)
                x4, n4 = x.astype('f4').astype(float), n.astype('f4').astype(float); F, G, E = ref_mmff(s, x4, n4); f, g, e = firecore_mmff(s, x4, n4); g -= (g * n4).sum(1)[:, None] * n4; dF = max(dF, np.abs(F - f).max()); dG = max(dG, np.abs(G - g).max()); dE = max(dE, abs(E.sum() - e))
            ok = max(eF, eG) < 1e-7 and max(P, L) < 1e-10 and max(dF, dG) < 1e-4; bad += [] if ok else [s.name]
            rows.append([s.name, 'FireCore' if fc else 'conjugated'] + [f'{t:.2f}' for t in ter] + [f'{E0.sum():.2f}', f'{np.abs(F).max():.0f}'] + [f'{t:.0e}' for t in (eF, eG, P, L, dF, dG, dE)] + ['ok' if ok else 'FAILS'])
    table('ref_mmff.tsv', 'MMFFsp3 reference f64, 3 distorted geometries each: largest energy of every term [eV], energy at input geometry, then errors: forces on atoms and on pi vectors vs finite differences, total force, total torque, and difference to FireCore getMMFFf4 (f32)', ['system', 'pi-pi rule', 'bond', 'angle', 'pi-sig', 'pi-pi', 'E(input)', 'max|F|', 'F vs FD', 'Fpi vs FD', 'sum F', 'torque', 'F-FireCore', 'Fpi-FireCore', 'E-FireCore', 'result'], rows)
    if bad: raise SystemExit(f'ref: checks failed for {bad}')
def layerA(names):                         # interleaved repeats: every repeat visits all models, so clock drift hits all alike
    import time; MOD = ('ports', 'portsM', 'portsK', 'mmff', 'mmffA'); CF = (('MD', dict(MODE=0)), ('MD 8 sub', dict(MODE=0, NSUB=8)), ('PD 1', dict(MODE=1, NSUB=1, FIX=1)), ('PD 4', dict(MODE=1, NSUB=4, FIX=1)), ('PD 8', dict(MODE=1, NSUB=8, FIX=1))); rows = []; reg = lambda s: next((l.split(':')[-1] for l in s.prog(MODE=1, NSUB=8, FIX=1).get_build_info(dev, cl.program_build_info.LOG).split('\n') if 'register' in l.lower()), '?')
    for nm in names:
        S = [System(nm, model=m) for m in MOD]; ns = 57344 // S[0].wg; T = {}; W = {}
        for s in S: s.alloc(ns, s.starts(ns, .02)); s.ks = {c: s.kern(100, .5, .99, **o) for c, o in CF}; [s.go(k).wait() for k in s.ks.values()]
        for rep in range(5):
            for s in S:
                for c, k in s.ks.items(): t = time.perf_counter(); e = s.go(k); e.wait(); W.setdefault((s.model, c), []).append(time.perf_counter() - t); T.setdefault((s.model, c), []).append(el_t(e))
        for s in S: assert np.isfinite(s.get(s.bp)).all(), f'layerA({s.name}): non-finite positions'
        for m, s in zip(MOD, S):
            t = {c: np.median(T[m, c]) / 100 / ns * 1e9 for c, _ in CF}; sw = (t['MD 8 sub'] - t['MD']) / 7; sp = max((max(v) - min(v)) / np.median(v) for (a, _), v in T.items() if a == m); rows.append([nm, m, s.nn, ns, f"{sw:.1f}", f"{t['MD']-sw:.1f}"] + [f"{1e3/t[c]:.1f}" for c in ('MD', 'PD 4', 'PD 8')] + [f"{ns*100/np.median(W[m, 'MD'])/1e6:.1f}", f"{np.median(T['mmff', 'MD'])/np.median(T[m, 'MD']):.2f}", f"{np.median(T['mmff', 'PD 8'])/np.median(T[m, 'PD 8']):.2f}", f'{100*sp:.1f}%'])
        for s in S: del s.progs, s.ks
    table('layerA.tsv', 'cost of one step, all in the same kernel, median of 5 interleaved repeats; bonded sweep and rest of the step in ns per replica; throughput in 1e6 replica-steps/s', ['system', 'model', 'nodes', 'replicas', 'bonded sweep', 'rest', 'MD', 'PD 4 it', 'PD 8 it', 'MD wall', 'speedup vs mmff: MD', 'PD 8', 'spread'], rows)
def snapshots(nm, ns, ps=1., T=600., seed=2):      # common starts for all models: MMFFsp3 dynamics with inertial pi vectors
    s = System(nm, model='mmff'); x = s.starts(ns, .02); m = s.m[None, :, None]; v = np.random.default_rng(seed).normal(0, 1, x.shape) * np.sqrt(2 * KB * T / m); v -= (m * v).sum(1, keepdims=True) / s.m.sum(); s.alloc(ns, x, v); k = s.kern(200, .5, 1., MODE=0, PI=1)
    for _ in range(int(ps * 10)): s.go(k).wait()
    x = s.get(s.bp)[:, :, :3]; assert np.isfinite(x).all(), f'snapshots({nm}): dynamics diverged'; pi = np.empty((ns, s.nn, 4), 'f4'); cl.enqueue_copy(q, pi, s.dyn[0]); d = np.linalg.norm(x[:, s.neigh[:, 0]] - x[:, :s.nn], axis=2); assert d.max() < 2.2, f'snapshots({nm}): broken bond {d.max():.2f} A'; return x, pi[..., :3]
def relax_to(s, x, pi, mode, n, H, tau, fire, tmax, tol, itmax=10**9, **o):  # GPU time and outer steps until 90% of replicas have max force (atoms and pi vectors) < tol; None if not within tmax or diverged
    s.alloc(len(x), x, pi=pi); nl = max(1, int(round(100 / H))); k = s.kern(nl, H, 1. if fire else np.exp(-H / tau), MODE=mode, NSUB=n, FIX=int(mode > 0), FIRE=fire, **o); t = 0; it = 0
    while t < tmax and it < itmax:
        e = s.go(k); e.wait(); t += el_t(e); it += nl; f = np.maximum(np.linalg.norm(s.diag()[:, :, :3], axis=2), s.get(s.ba, 2)[:, :, 1]).max(1)
        if (~np.isfinite(f)).mean() > .1 or np.nanmedian(f) > 50: return None
        if (f < tol).mean() >= .9: return t, it
    return None
def layerC(names):                         # settings are chosen by outer steps (deterministic); time = steps * cost of a step, measured apart in interleaved repeats, so a slow phase of the GPU cannot change the ranking
    for nm in names:
        ns = max(224, 14336 // System(nm).wg); rows = []; MOD = ('portsM',) + (('portsK',) if nm == 'GC_pair' else ()) + ('mmff',) + (('mmffN',) if 'xylitol' in nm else ()); SN = [snapshots(nm, ns, seed=a) for a in (2, 3)]; SS = {m: System(nm, model=m) for m in MOD}; C = {}
        for s in SS.values(): s.alloc(ns, SN[0][0], pi=SN[0][1] if s.bond else None); s.kc = {n: s.kern(100, 20., .9, MODE=1, NSUB=n, FIX=1) for n in (4, 8)}
        def cost():
            for m, s in SS.items():
                for n, k in s.kc.items(): e = cl.enqueue_nd_range_kernel(q, k, (ns * s.wg,), (s.wg,)); e.wait(); C.setdefault((m, n), []).append(el_t(e) / 100 / ns * 1e6)
        cost(); C.clear(); keep = {m: (s.bp, s.bv, s.dyn) for m, s in SS.items()}; [cost() for _ in range(5)]
        for m, s in SS.items():
            top = 10**9
            for n in (4, 8):                  # 16 iterations and momentum 0.3 were never best on xylitol
                for mom in (0., .5, .7):
                    B = []
                    for x, pi in SN:
                        best = None
                        for H, tau in itertools.product((20., 30., 45., 60.), (50., 200., 400., 800.)):
                            r = relax_to(s, x, pi, 1, n, H, tau, 0, 9., .01, itmax=best[0] if best else min(4 * top, 4000), MOM=f'{mom}f')
                            if r and (best is None or r[1] < best[0]): best = (r[1], H, tau)
                        B.append(best)
                    if all(B): top = min(top, max(b[0] for b in B))
                    rows.append([nm, m, n, mom] + [b[0] if b else '-' for b in B] + [(n, b[0]) if b else None for b in B] + [f'{b[1]:g} / {b[2]:g}' if b else '-' for b in B])
        [cost() for _ in range(5)]        # again at the end: shows drift of the GPU clock
        for r in rows: c = np.median(C[r[1], r[2]]); r[6:8] = [f'{c*z[1]:.1f}' if z else '-' for z in r[6:8]]
        table(f'layerC_{nm}.tsv', f'PD with momentum, {nm}: {ns} replicas, 600 K snapshots, to max force < 0.01 eV/A for 90%; two independent snapshot sets; time per replica = steps x median cost of a step', ['system', 'model', 'iterations', 'momentum', 'steps 1', 'steps 2', 'us 1', 'us 2', 'H/tau 1', 'H/tau 2'], rows)
        print('cost of an outer step [us/replica], median (min-max of 10): ' + ', '.join(f'{m} n={n}: {np.median(c):.4f} ({min(c):.4f}-{max(c):.4f})' for (m, n), c in C.items()), flush=True)
def foreign():                             # other compute processes on the GPU (desktop programs excluded): timings taken together with them are worthless
    import subprocess; r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.strip().split('\n')
    return [l[:90] for l in r if l and int(l.split(',')[0]) != os.getpid() and not any(d in l for d in ('chrome', 'Xorg', 'gnome-shell', 'firefox'))]
def clean_repeats(run, nrep, tmax=240):    # calls run() until nrep repeats had no foreign process before and after; run() returns {key: time}; contaminated repeats are dropped and reported
    import time; T = {}; n = bad = 0; t0 = time.time(); a = foreign()
    while n < nrep:
        if time.time() - t0 > tmax: raise RuntimeError(f'clean_repeats: only {n} of {nrep} repeats without another GPU process in {tmax} s, {bad} dropped, now running: {a}')
        if a: bad += 1; time.sleep(2); a = foreign(); continue
        r = run(); a = foreign()
        if a: continue
        n += 1; [T.setdefault(k, []).append(v) for k, v in r.items()]
    if bad: print(f'   waited for another GPU process {bad} times', flush=True)
    return T
def layerE(names):                        # E1b: cost of a step at three levels of non-covalent forces, and split of the UFF bonded sweep; interleaved repeats
    LV = ((2, 'full'), (1, 'collisions'), (0, 'none')); rows = []; split = []
    for nm in names:
        MOD = ('ports',) + (('portsK',) if nm == 'GC_pair' else ()) + ('mmff', 'uff', 'uffG', 'uffNT', 'uffNTG', 'uffB', 'uffNA'); S = [System(nm, model=m) for m in MOD]; ns = 57344 // S[0].wg; T = {}; X = S[0].starts(ns, .02); mem = {}
        for s in S: s.alloc(ns, X); s.ks = {(nb, n): s.kern(50, .5, .99, MODE=0, NSUB=n, NB=nb) for nb, n in ((2, 1), (1, 1), (0, 1), (0, 8))}; [s.go(k).wait() for k in s.ks.values()]; mem[s.model] = s.ks[2, 1].get_work_group_info(cl.kernel_work_group_info.LOCAL_MEM_SIZE, dev) / 1024
        def once():
            r = {}
            for s in S:
                for c, k in s.ks.items(): e = s.go(k); e.wait(); r[s.model, c] = el_t(e) / 50 / ns * 1e9
            return r
        T = clean_repeats(once, 12)
        for s in S: assert np.isfinite(s.get(s.bp)).all(), f'layerE({s.name}): non-finite positions'
        t = {c: min(v) for c, v in T.items()}; sw = {m: (t[m, (0, 8)] - t[m, (0, 1)]) / 7 for m in MOD}; best = {nb: min(t['uff', (nb, 1)], t['uffG', (nb, 1)]) for nb, _ in LV}; bsw = min(sw['uff'], sw['uffG'])   # minimum: the clock moves between 1.0 and 1.74 GHz, medians could compare models at different clocks
        for m in MOD:
            if m != 'uffNA': rows.append([nm, m, f'{mem[m]:.1f}', f'{sw[m]:.1f}'] + [f'{t[m, (nb, 1)]:.1f}' for nb, _ in LV] + [f'{best[nb]/t[m, (nb, 1)]:.2f}' for nb, _ in LV] + [f'{bsw/sw[m]:.2f}', f'{100*max(np.subtract(*np.percentile(T[m, (nb, 1)], [75, 25])) / t[m, (nb, 1)] for nb, _ in LV):.0f}%'])
        u = sw['uff']; split.append([nm, f'{u:.1f}', f"{sw['uffB']:.1f}", f"{sw['uffNT']-sw['uffB']:.1f}", f"{u-sw['uffNT']:.1f}", f"{100*(u-sw['uffNT'])/u:.0f}%", f"{u-sw['uffNA']:.1f}", f"{100*(u-sw['uffNA'])/u:.0f}%"])
        for s in S: del s.progs, s.ks
    sfx = '' if len(names) == len(SYS) else '_' + '_'.join(names)
    table(f'layerE{sfx}.tsv', 'E1b: cost in ns per replica, damped MD step at three levels of non-covalent forces; fastest of 12 interleaved repeats without another process on the GPU; UFF/model takes the faster storage of UFF force pieces (uff local, uffG global memory)', ['system', 'model', 'local kB', 'bonded sweep'] + [f'step, {l}' for _, l in LV] + [f'UFF/model, {l}' for _, l in LV] + ['UFF/model, sweep', 'IQR'], rows)
    table(f'layerE_split{sfx}.tsv', 'E1b: UFF bonded sweep (local storage) in ns per replica; dihedrals = with - without them, assembly included; recoil assembly = with - without index lists (overlaps with the terms)', ['system', 'UFF sweep', 'bonds', 'angles+inversions', 'dihedrals', 'share', 'recoil assembly', 'share'], split)
def layerD(names):                         # E1b: relaxation; settings by outer steps (deterministic), time = steps x cost from interleaved repeats, as layerC
    for nm in names:
        ns = max(224, 14336 // System(nm).wg); MOD = ('portsU', 'mmff', 'uff', 'uffG'); SN = [snapshots(nm, ns, seed=a) for a in (2, 3)]; SS = {m: System(nm, model=m) for m in MOD}; C = {}; rows = []
        SCH = {'MD': (0, 1, {}, (1., 1.5, 2., 2.5), (50., 100., 200., 400.)), 'PD 8': (1, 8, dict(MOM='0.5f'), (10., 20., 30., 45., 60.), (50., 200., 800.))}
        for s in SS.values(): s.alloc(ns, SN[0][0], pi=SN[0][1]); s.kc = {l: s.kern(100, .5, .9, MODE=c[0], NSUB=c[1], FIX=c[0], **c[2]) for l, c in SCH.items()}
        def once():
            r = {}
            for m, s in SS.items():
                for l, k in s.kc.items(): e = s.go(k); e.wait(); r[m, l] = el_t(e) / 100 / ns * 1e6
            return r
        once(); C = clean_repeats(once, 12)
        for m, s in SS.items():
            for l, (mode, n, o, HS, TS) in SCH.items():
                B = []
                for x, pi in SN:
                    best = None
                    for H, tau in itertools.product(HS, TS):
                        r = relax_to(s, x, pi, mode, n, H, tau, 0, 9., .01, itmax=best[0] if best else 20000 if mode == 0 else 4000, **o)
                        if r and (best is None or r[1] < best[0]): best = (r[1], H, tau)
                    B.append(best)
                c = min(C[m, l]); rows.append([nm, m, l, f'{c*1e3:.0f}'] + [b[0] if b else '-' for b in B] + [f'{c*b[0]:.1f}' if b else '-' for b in B] + [f'{b[1]:g} / {b[2]:g}' if b else '-' for b in B]); print('  ', *rows[-1], flush=True)
        table(f'layerD_{nm}.tsv', f'E1b relaxation, {nm}: {ns} replicas, same 600 K snapshots for all models, to max force < 0.01 eV/A of the own potential for 90%; two snapshot sets', ['system', 'model', 'scheme', 'step [ns]', 'steps 1', 'steps 2', 'us 1', 'us 2', 'H/tau 1', 'H/tau 2'], rows)
def layerB(names):
    for nm in names:
        S0 = System(nm); ns = max(224, 14336 // S0.wg); x, pi = snapshots(nm, ns); rows = []; geo = {}; tol = .01; MOD = ('ports', 'portsM', 'mmff') + (('portsK',) if nm == 'GC_pair' else ())
        for m in MOD:
            s = System(nm, model=m); B = {}
            for lab, mode, n, fire, HS, TS in [('MD', 0, 1, 0, (1., 1.5, 2., 2.5), (50., 100., 200., 400.)), ('MD 2 sub', 0, 2, 0, (2., 3., 4., 5.), (50., 100., 200., 400.)), ('MD 4 sub', 0, 4, 0, (4., 6., 8., 10.), (50., 100., 200., 400.)), ('MD FIRE', 0, 1, 1, (1.5, 2.5), (1e9,))] + [(f'PD {n}', 1, n, 0, (8., 12., 20., 30., 45., 60.), (50., 100., 200., 400., 800.)) for n in (1, 2, 4, 8)] + [(f'PD {n} FIRE', 1, n, 1, (12., 20., 30., 45.), (1e9,)) for n in (4, 8)]:
                best = None
                for H, tau in itertools.product(HS, TS):
                    lim = best[0] if best else min(1.0, 6 * min((b[0] for b in B.values() if b), default=1.0)); r = relax_to(s, x, pi, mode, n, H, tau, fire, lim, tol)
                    if r and (best is None or r[0] < best[0]): best = (*r, H, tau)
                B[lab] = best and (best[0], best[1], best[2], best[3], mode, n, fire)
            for lab, b in B.items(): rows.append([nm, m, lab] + ([f'{b[0]/ns*1e6:.1f}', b[1], f'{b[2]:g}', '-' if b[6] else f'{b[3]:g}'] if b else ['-'] * 4))
            b = min((b for b in B.values() if b), key=lambda b: b[0]); s.alloc(ns, x, pi=pi); k = s.kern(int(12000 / 8), 8., np.exp(-8 / 200.), MODE=1, NSUB=8, FIX=1); s.go(k).wait(); s.go(k).wait(); fe = s.diag(); p = s.get(s.bp)[:, :, :3]; f = np.linalg.norm(fe[:, :, :3], axis=2).max(1)
            D = p[:, np.maximum(S0.neigh, 0)] - p[:, :S0.nn, None]; l = np.linalg.norm(D, axis=3); on = S0.neigh >= 0; h = D / np.maximum(l, 1e-9)[..., None]; an = np.degrees(np.arccos(np.clip(np.einsum('rnka,rnla->rnkl', h, h), -1, 1))); pr = on[:, :, None] & on[:, None, :] & np.tri(4, k=-1, dtype=bool)[None]; geo[m] = (l[:, on], an[:, pr], (f < tol).mean()); print(f'   {nm} {m} done', flush=True)
        table(f'layerB_{nm}.tsv', f'relaxation {nm}: {ns} replicas, same 600 K snapshots for all models; GPU time per replica [us] until 90% have max force < {tol} eV/A (pi vectors included), best H and damping time of the scan', ['system', 'model', 'scheme', 'us', 'outer steps', 'H[fs]', 'tau[fs]'], rows)
        table(f'layerB_geo_{nm}.tsv', f'structures after 24 ps of PD relaxation, difference to MMFFsp3 from the same snapshot', ['model', 'rms bond [A]', 'rms angle [deg]', 'converged'], [[m, f'{np.sqrt(((geo[m][0]-geo["mmff"][0])**2).mean()):.4f}', f'{np.sqrt(((geo[m][1]-geo["mmff"][1])**2).mean()):.2f}', f'{100*geo[m][2]:.0f}%'] for m in MOD])
def params(S):                             # step 1 of notes/tasks/2026-12-22_ports_vs_mmffsp3_plan.md
    rows = []; bad = []
    for s in S:
        s.mmff(fc=True); fx = os.path.join(OUT, f'typed_{s.name}.xyz'); fn = os.path.join(OUT, f'mmffsp3_{s.name}.npz')
        with open(fx, 'w') as f: f.write(f'{s.n}\n{s.name}, atoms in the order of bench_replica_md.System\n' + ''.join(f'{t} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {c:.4f}\n' for t, x, c in zip(s.ty, s.X, s.q)))
        cnt = ' '.join(f'{t}:{s.ty.count(t)}' for t in sorted(set(s.ty)))
        if not os.path.exists(fn): rows.append([s.name, s.nn, cnt] + ['no dump'] * 6); bad.append(f'{s.name}: {fn} missing, run scripts/dump_firecore_params.py FIRECORE_DIR {fx} {fn}'); continue
        D = np.load(fn); g = {k: np.zeros((s.nn, 4)) for k in ('bLs', 'bKs', 'Ksp', 'Kpp')}; assert np.abs(D['apos'][:s.n, :3] - s.X).max() < 1e-4, f'params({s.name}): FireCore changed the atom order'
        for i in range(s.nn):
            js = s.neigh[i][s.neigh[i] >= 0]; nf = [int(j) for j in D['neighs'][i] if j >= 0]; assert sorted(js) == sorted(nf), f'params({s.name}): node {i} neighbors {js} vs FireCore {nf}'
            for k, j in enumerate(js):
                for q_ in g: g[q_][i, k] = D[q_][i, nf.index(j)]
        e = [np.abs(D['apars'][:s.nn] - s.apars)] + [np.abs(g[k] - getattr(s, k)) for k in g]; rows.append([s.name, s.nn, cnt] + [f'{x.max():.1e}' for x in e] + ['ok' if max(x.max() for x in e) < 2e-5 else 'DIFFERS'])
        for lab, x, a, b in zip(('apars', *g), e, (D['apars'][:s.nn], *g.values()), (s.apars, s.bLs, s.bKs, s.Ksp, s.Kpp)):
            for i in np.flatnonzero(x.max(1) > 2e-5): bad.append(f'{s.name} {lab} node {i} {s.ty[i]} neighbors {[s.ty[j] for j in s.neigh[i] if j >= 0]}: FireCore {np.round(a[i], 3)} here {np.round(b[i], 3)}')
    table('params.tsv', 'MMFFsp3 parameters of nodes: max |here - FireCore|', ['system', 'nodes', 'types', 'apars', 'bLs', 'bKs', 'Ksp', 'Kpp', 'result'], rows)
    if bad: raise SystemExit('params: not equal to FireCore\n' + '\n'.join(bad))
def sat(S):
    NS = (1, 4, 14, 28, 56, 112, 224, 448, 896, 1792, 3584, 7168); rows = []
    for s in S:
        r = [s.name, s.n, s.wg]; best = 0; T = []
        for ns in NS:
            s.alloc(ns, s.starts(ns, .02)); nout = max(4, min(200, 40000 // ns)); k = s.kern(nout, .5, .99, MODE=2, NSUB=4, FIX=1); s.go(k).wait()
            ts = []
            for _ in range(4): e = s.go(k); e.wait(); ts.append(el_t(e))
            T.append(ns * s.n * nout / min(ts) / 1e6)
        r += [f'{t:.1f}' for t in T]; r.append(next(n for n, t in zip(NS, T) if t > .9 * max(T))); rows.append(r)
    table('sat.tsv', 'saturation: 1e6 atom*outer-steps per second vs number of replicas (small steps n=4, momentum fix, full non-covalent)', ['system', 'atoms', 'WG'] + [str(n) for n in NS] + ['replicas for 90%'], rows)
def cost(S):
    rows = []; import re
    for s in S:
        ns = 57344 // s.wg; s.alloc(ns, s.starts(ns, .02)); T = {}
        for lab, o in [((m, n, f, c), dict(MODE=m, NSUB=n, FIX=f, COREIN=c)) for m, n, f, c in ((0, 1, 0, 0), (0, 8, 0, 0), (1, 1, 0, 0), (1, 8, 0, 0), (1, 8, 1, 0), (2, 8, 0, 0), (2, 8, 1, 0), (1, 1, 0, 1), (1, 8, 0, 1))]:
            k = s.kern(40, .2, .99, **o); ts = []
            for _ in range(4): e = s.go(k); e.wait(); ts.append(el_t(e))
            T[lab] = min(ts) / 40 / ns / s.n * 1e9
        hard = (T[0, 8, 0, 0] - T[0, 1, 0, 0]) / 7; soft = T[0, 1, 0, 0] - hard; hj = (T[1, 8, 0, 0] - T[1, 1, 0, 0]) / 7; hc = (T[1, 8, 0, 1] - T[1, 1, 0, 1]) / 7
        log = s.prog(MODE=2, NSUB=8, FIX=1, COREIN=0).get_build_info(dev, cl.program_build_info.LOG); m = re.search(r'Function run.*?registers? *:? *(\d+)|(\d+) registers?', log, re.S); reg = [l.strip() for l in log.split('\n') if 'regis' in l.lower() or 'spill' in l.lower()]
        rows.append([s.name, s.n, s.nn, ns, f'{soft:.2f}', f'{hard:.2f}', f'{hj:.2f}', f'{hc:.2f}', f'{T[1,8,1,0]-T[1,8,0,0]:.2f}', f'{(T[2,8,1,0]-T[2,8,0,0])/8:.2f}', f'{soft/hard:.1f}', f'{soft/s.n*1e3:.0f}', (reg or ['?'])[0][:60]])
    table('cost.tsv', 'cost at saturation [ns per atom]: soft = all pairs once, hard = one port sweep; crossover n*=soft/hard', ['system', 'atoms', 'nodes', 'replicas', 'soft', 'hard expl.', 'hard Jacobi', 'Jacobi+core list', 'fix/outer', 'fix/substep', 'n*=soft/hard', 'ps/pair', 'registers'], rows)
def drift_run(s, x0, v, H, tp, **o):     # energy between tp[0] and tp[1] ps, so that the constant offset of staggered leapfrog velocities cancels
    ns = len(x0); s.alloc(ns, x0, v); m = s.m[None, :, None]
    def obs(): p = s.get(s.bp)[:, :, :3]; w = s.get(s.bv)[:, :, :3]; e = s.diag()[:, :, 3].sum(1); return e + .5 * (m * w**2).sum((1, 2)), .5 * (m * w**2).sum((1, 2)), (m * w).sum(1), (m * np.cross(p, w)).sum(1)
    k = s.kern(int(round(100 / H)), H, 1., **o); t = 0; O = [obs()]
    for i in range(int(round(tp[1] * 10))):
        e = s.go(k); e.wait(); t += el_t(e)
        if (i + 1) * .1 >= tp[0] - 1e-6: O.append(obs())
    return O, t
def wall(S):                               # wall-clock throughput, same definition as FireCore tests/tMMFF/epair/bench_md_e2e.py: replicas*steps / time of one blocking run
    import time; rows = []
    for s in S:
        for ns in (256, 1024, 4096, 8192):
            r = [s.name, ns]
            for o, chunk in ((dict(MODE=0), 10), (dict(MODE=0), 1000), (dict(MODE=0, NSUB=2, IMPULSE=1), 1000), (dict(MODE=1, NSUB=4, FIX=1), 1000), (dict(MODE=1, NSUB=8, FIX=1), 1000)):
                s.alloc(ns, s.starts(ns, .02)); k = s.kern(chunk, .5, .99, **o); s.go(k).wait(); ts = []
                for _ in range(3):
                    t = time.perf_counter()
                    for _ in range(1000 // chunk): s.go(k)
                    q.finish(); ts.append(time.perf_counter() - t)
                assert np.isfinite(s.get(s.bp)).all(), f'wall({s.name}): non-finite positions'; r.append(f'{ns*1000/min(ts)/1e6:.1f}')
            rows.append(r)
    table('wall.tsv', 'wall-clock throughput [1e6 replica-steps/s], outer steps, 1000 steps per run', ['system', 'replicas', 'MD, 10 steps/launch', 'MD, 1000/launch', 'MD 2 substeps', 'PD 4 it', 'PD 8 it'], rows)
NAME = {0: 'explicit', 1: 'iterations', 2: 'small steps'}
def relax_run(s, x, mode, n, H, tau, corein, tols, tmax, frac=.9, fire=0):
    s.alloc(len(x), x); nl = max(1, int(round(100 / H))) ; k = s.kern(nl, H, 1. if fire else np.exp(-H / tau), MODE=mode, NSUB=n, FIX=int(mode > 0), COREIN=corein, FIRE=fire); t = 0; hit = {}; it = 0; hist = []
    while t < tmax:
        e = s.go(k); e.wait(); t += el_t(e); it += nl; f = np.linalg.norm(s.diag()[:, :, :3], axis=2).max(1)
        if (~np.isfinite(f)).mean() > 1 - frac or np.nanmedian(f) > 50: return None
        for tol in tols:
            if tol not in hit and (f < tol).mean() >= frac: hit[tol] = (t, it)
        if len(hit) == len(tols): break
    return hit
def hot(s, ns, T=600., ps=1., seed=2):   # thermal snapshots: soft modes (torsions, molecule-molecule) excited too
    x = s.starts(ns, .02); m = s.m[None, :, None]; v = np.random.default_rng(seed).normal(0, 1, x.shape) * np.sqrt(2 * KB * T / m); v -= (m * v).sum(1, keepdims=True) / s.m.sum(); s.alloc(ns, x, v); k = s.kern(100, 1., 1., MODE=0)
    for _ in range(int(ps * 10)): s.go(k).wait()
    x = s.get(s.bp)[:, :, :3]; assert np.isfinite(x).all(), f'hot({s.name}): dynamics diverged'; return x
def fire_ref(S):                          # independent numpy f64 FIRE (Bitzek 2006, F/m mixing) vs the GPU kernel, same starts, same H_max
    s = S[0]; ns = 4; Hm = 1.5; X = s.starts(224, .1); m = s.m[:, None]; rows = []; r = relax_run(s, X, 0, 1, Hm, 1, 0, (.05, .01), 1., .9, 1); f = None
    s.alloc(224, X); k = s.kern(20, Hm, 1., MODE=0, NSUB=1, FIRE=1); g = np.full((224, 2), -1)
    for it in range(400):
        s.go(k).wait(); f = np.linalg.norm(s.diag()[:, :, :3], axis=2).max(1)
        for c, tol in enumerate((.05, .01)): g[(f < tol) & (g[:, c] < 0), c] = (it + 1) * 20
    for i in range(ns):
        x = X[i].astype('f4').astype(float); v = 0 * x; h = .3 * Hm / TU; al = .1; npos = 0; hit = [-1, -1]
        for it in range(8000):
            F = ref(s, x)[0]; fm = np.linalg.norm(F, axis=1).max()
            for c, tol in enumerate((.05, .01)):
                if fm < tol and hit[c] < 0: hit[c] = it
            if hit[1] >= 0: break
            dv = F / m * h; P = (m * v * dv).sum(); v = v + dv; x = x + v * h
            if P >= 0:
                v = (1 - al) * v + al * dv * np.sqrt((m * v**2).sum() / ((m * dv**2).sum() + 1e-30)); npos += 1
                if npos > 5: h = min(1.1 * h, Hm / TU); al *= .99
            else: v = 0 * v; npos = 0; h = max(.5 * h, .02 * Hm / TU); al = .1
        rows.append([i, hit[0], hit[1], g[i, 0], g[i, 1]])
    table('fire_ref.tsv', f'FIRE check {s.name}, H_max={Hm} fs: steps to F<0.05 / 0.01, numpy f64 vs GPU f32 (GPU sampled every 20 steps)', ['start', 'numpy 0.05', 'numpy 0.01', 'GPU 0.05', 'GPU 0.01'], rows); print('GPU 224 replicas, percentiles 10/50/90 of steps to 0.01:', np.percentile(g[:, 1], [10, 50, 90]), 'not converged', (g[:, 1] < 0).sum())
def check(S):                              # same quality of minima? centre of mass fixed in f32? is the repulsive core needed?
    rows = []
    for s in S:
        ns = 224; x = hot(s, ns); com = lambda p: np.einsum('n,bna->ba', s.m, p) / s.m.sum(); E0 = None
        for lab, H, tau, o in [('explicit', 2., 100., dict(MODE=0)), ('iterations n=8', 12., 200., dict(MODE=1, NSUB=8, FIX=1)), ('iterations n=8, no momentum fix', 12., 200., dict(MODE=1, NSUB=8, FIX=0)), ('small steps n=4', 6., 100., dict(MODE=2, NSUB=4, FIX=1)), ('iterations n=8 + FIRE', 20., 1e9, dict(MODE=1, NSUB=8, FIX=1, FIRE=1)), ('explicit, core off', 1., 50., dict(MODE=0, KCORE='0.0f'))]:
            s.alloc(ns, x); k = s.kern(int(12000 / H), H, np.exp(-H / tau), **o); s.go(k).wait(); s.go(k).wait(); d = s.diag(); p = s.get(s.bp)[:, :, :3]; f = np.linalg.norm(d[:, :, :3], axis=2).max(1); e = d[:, :, 3].sum(1); a = s.get(s.ba, 2)[:, :, 0].min(1); E0 = e if E0 is None else E0; hh = 'off' in lab
            rows.append([s.name, lab, H, 'n/a' if hh else f'{np.median(f):.1e}', 'n/a' if hh else f'{(f < .01).mean()*100:.0f}%', 'n/a' if hh else f'{e.mean():.3f} +- {e.std()/ns**.5:.3f}', 'n/a' if hh else f'{np.median(e-E0):+.1e}', f'{np.linalg.norm(com(p)-com(x), axis=1).max():.1e}', f'{np.median(a):.2f} / {a.min():.2f}'])
    table('check.tsv', 'after 24 ps of damped relaxation from 600 K snapshots, 224 replicas; (core off: energies of the other potential are not comparable)', ['system', 'scheme', 'H[fs]', 'median max|F|', 'F<0.01', 'mean energy [eV]', 'median dE to explicit', 'max COM shift [A]', 'closest pair r/R0 median/min'], rows)
def relax(S, start='noise'):
    tols = (.05, .01)
    for s in S:
        ns = max(224, 14336 // s.wg); x = hot(s, ns) if start == 'hot' else s.starts(ns, .1); TAUS = (50., 200., 800.) if start == 'hot' else (20., 50., 150.); TM = .6 if start == 'hot' else .3; rows = []; best = {}
        cfg = [(0, 1, 0, 0), (0, 2, 0, 0), (0, 4, 0, 0)] + [(m, n, 0, 0) for m in (1, 2) for n in (2, 4, 8)] + [(m, 8, 1, 0) for m in (1, 2)] + [(0, 1, 0, 1), (1, 4, 0, 1), (2, 2, 0, 1), (2, 4, 0, 1)]
        for c_ in cfg:
            m, n, c, fi = c_; HS = [h * n for h in (1.5, 2.5)] if m == 0 else (6., 12., 20.) if m == 1 else [h for h in (4., 6., 12., 20.) if h / n <= 6]
            for H, tau in itertools.product(HS, (1e9,) if fi else TAUS):
                b = best.get(c_); r = relax_run(s, x, m, n, H, tau, c, tols, min(.3, 1.05 * b[0][tols[1]][0]) if b and tols[1] in b[0] else TM, fire=fi)
                if r and tols[0] in r and (b is None or (tols[1] in r and (tols[1] not in b[0] or r[tols[1]][0] < b[0][tols[1]][0])) or (tols[1] not in b[0] and r[tols[0]][0] < b[0][tols[0]][0])): best[c_] = (r, H, tau)
            b = best.get(c_); g = lambda t: f'{b[0][t][0]/ns*1e6:.1f} / {b[0][t][1]}' if b and t in b[0] else '-'
            rows.append([NAME[m] + (' + FIRE' if fi else ''), n, 'inner' if c else 'outer', f'{b[1]:.0f}' if b else '-', '-' if fi or not b else f'{b[2]:.0f}', g(tols[0]), g(tols[1])])
        table(f'relax_{start}_{s.name}.tsv', f'relaxation {s.name}: {s.n} atoms, {s.nmol} molecule(s), {ns} replicas, start: {dict(hot="600 K snapshots", noise="noise 0.1 A")[start]}; GPU time per replica [us] / outer steps until 90% of replicas have max|F|<tol [eV/A]; best H, tau of scan', ['scheme', 'n', 'cores in', 'H[fs]', 'tau[fs]', 'F<0.05: us/steps', 'F<0.01: us/steps'], rows)
def dyn(S):
    for s in S:
        ns = max(112, 7168 // s.wg); s.alloc(ns, s.starts(ns, .02)); k = s.kern(100, 1., np.exp(-1 / 50.), MODE=0)
        for _ in range(20): s.go(k).wait()
        x0 = s.get(s.bp)[:, :, :3]; ndf = 3 * s.n - 6; rows = []; z = System(s.name, mH=3.024); tp = (.5, 4.)
        C = [(s, 0, 1, h) for h in (.5, 1., 2., 3.)] + [(s, 0, 2, 4.), (s, 0, 4, 4.), (s, 0, 4, 6.), (s, 0, 8, 8.)] + [(z, 0, 1, h) for h in (2., 3., 4.)] + [(z, 0, 2, 4.), (z, 0, 2, 6.), (z, 0, 4, 8.)] + [(s, 1, 8, 4.), (s, 2, 1, 1.), (s, 2, 4, 2.), (s, 2, 8, 4.), (s, 2, 16, 4.)]
        for y, md, n, H in C:
            m = y.m[None, :, None]; v = np.random.default_rng(1).normal(0, 1, x0.shape) * np.sqrt(2 * KB * 300 / m); v -= (m * v).sum(1, keepdims=True) / y.m.sum()
            O, t = drift_run(y, x0, v, H, tp, MODE=md, NSUB=n, FIX=int(md > 0), IMPULSE=int(md != 1)); ET = np.array([o[0] for o in O[1:]]) / (ndf * KB * 300); ts = tp[0] + .1 * np.arange(len(ET)); fin = np.isfinite(ET).all(0) & (np.abs(ET[-1] - ET[0]) < 2)
            sl = np.polyfit(ts, ET[:, fin], 1)[0] if fin.any() else np.array([np.nan]); P = np.linalg.norm(O[-1][2] - O[0][2], axis=1) / np.sqrt(y.m.sum() * KB * 300); L = np.linalg.norm(O[-1][3] - O[0][3], axis=1) / np.linalg.norm(O[0][3], axis=1); Tk = 2 * np.median([o[1] for o in O[-10:]]) / (ndf * KB)
            rows.append([NAME[md], n, 'HMR' if y is z else '', H, f'{H/n:.2f}' if md != 1 else f'{H:.2f}', f'{sl.mean():+.1e} +- {sl.std()/len(sl)**.5:.0e}', f'{(~fin).mean()*100:.0f}%', f'{np.nanmedian(P):.0e}', f'{np.nanmedian(L):.0e}', f'{Tk:.0f}', f'{ns*tp[1]*1e-3/t*86400/1e3:.0f}'])
        table(f'dyn_{s.name}.tsv', f'free dynamics {s.name}: {s.n} atoms, {ns} replicas, {tp[1]} ps, start 300 K, no thermostat; drift = linear fit of total energy after {tp[0]} ps, kT(300K) per degree of freedom per ps', ['scheme', 'n', 'mass', 'H[fs]', 'h[fs]', 'drift kT/dof/ps', 'lost', 'dP/P_th', 'dL/L', 'T_kin end', 'us/day, all replicas'], rows)
if __name__ == '__main__':
    import fcntl; lock = open(os.path.join(OUT, '.gpu_lock'), 'w'); fcntl.flock(lock, fcntl.LOCK_EX)  # only one timing run at a time; waits for the other
    if sys.argv[1] in ('layerA', 'layerB', 'layerC', 'layerD', 'layerE'): dict(layerA=layerA, layerB=layerB, layerC=layerC, layerD=layerD, layerE=layerE)[sys.argv[1]](sys.argv[2:] or list(SYS)); sys.exit()
    what = sys.argv[1]; names = sys.argv[2:] or list(SYS); TAG = '_models' if any(':' in n for n in names) else ''; {'parity': parity, 'sat': sat, 'cost': cost, 'relax': relax, 'hot': lambda S: relax(S, 'hot'), 'dyn': dyn, 'check': check, 'wall': wall, 'fire': fire_ref, 'params': params, 'ref': ref_check}[what]([System(n) for n in names])
