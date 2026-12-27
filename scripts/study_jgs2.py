#!/usr/bin/env python3
"""Does JGS2 (Lan et al. 2025, arXiv:2506.06494) help the stiff bonded part of the port forcefield, for large molecules? numpy f64, CPU, counts iterations only (no timings).
  python3 -u scripts/study_jgs2.py [case ...]      -> stdout + debug/study_jgs2/*.tsv
One implicit step  min_x sum m/(2H^2)|x-y|^2 + E_ports(x) [+ contact springs],  y = x0 + v H (600 K); rotations always optimal (eliminated). Every method uses the same exact gradient g once per iteration:
  jacobi, jacobi+mom : x -= g/diag(A), momentum 0 / 0.5             (GPU kernel)
  PD exact           : x -= A^-1 g, A = M/H^2 + bond Laplacian      (projective dynamics, exact global solve)
  JGS2 full          : per atom dx_i = -(U'HU)^-1 U'g, U_i = co-rotated rest-shape response to moving atom i, H = Hessian at the current x (paper eq. 14-16, no cubature)
  JGS2 cub n         : the same, sums over elements replaced by n cubature elements with weights >= 0 (paper eq. 17-18), trained on ALL modes with thermal amplitudes; 'low': on the 12 lowest modes as in the paper
  warped inv         : x -= R Hrest^-1 R' g;  'r<=k': only atoms within k bonds   (JGS2 full with a constant local matrix = stiffness warping)
  Newton             : x -= H(x)^-1 g, reference;   '+ls': global line search, Jacobi step if it fails
  Contact stiffness is in the matrix of jacobi, PD exact (i.e. refactorized) and 'warped+cont.', not in the other precomputed ones.
Element e = ports of node e + inertia of node e and its hydrogens, so every energy term belongs to exactly one element."""
import os, sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.optimize import nnls
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, 'debug', 'study_jgs2'); os.makedirs(OUT, exist_ok=True)
TU = 10.1805; KB = 8.617333e-5; KBOND = 30.; MASS = {'C': 12.011, 'H': 1.008}   # same units and stiffness as scripts/bench_replica_md.py
nrm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
skew = lambda v: np.stack([np.stack([0*v[..., 0], -v[..., 2], v[..., 1]], -1), np.stack([v[..., 2], 0*v[..., 0], -v[..., 0]], -1), np.stack([-v[..., 1], v[..., 0], 0*v[..., 0]], -1)], -2)
def rotm(a, t): K = skew(a); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
def alkane(nC, phis=None):                # chain CnH2n+2, dihedrals phis (default all trans)
    phis = np.full(nC, np.pi) if phis is None else phis; th = np.radians(109.47); C = [np.zeros(3), np.array([1.53, 0, 0])]
    for i in range(2, nC + 1):            # one extra carbon at each end marks the direction of the last hydrogen
        b = nrm(C[-1] - C[-2]); p = nrm(np.cross(b, C[-2] - C[-3])) if i > 2 else np.array([0, 0, 1.]); u = np.cross(p, b); C.append(C[-1] + 1.53 * (-np.cos(th) * b + np.sin(th) * (np.cos(phis[i-1]) * -u + np.sin(phis[i-1]) * p)))
    C = np.array(C); el = ['C'] * nC; X = list(C[:nC]); bonds = [(i, i+1) for i in range(nC - 1)]
    def H(i, v): bonds.append((i, len(X))); X.append(C[i] + 1.09 * v); el.append('H')
    for i in range(nC):
        b1 = nrm(C[i+1] - C[i])
        if i == 0: q = nrm(np.cross(b1, [0, 1., 0.])); [H(0, rotm(b1, k * 2*np.pi/3) @ (np.cos(th) * b1 + np.sin(th) * q)) for k in range(3)]; continue
        b0 = nrm(C[i-1] - C[i]); s = -nrm(b0 + b1); p = nrm(np.cross(b0, b1)); h = np.radians(109.47) / 2; [H(i, np.cos(h) * s + z * np.sin(h) * p) for z in (1, -1)]
        if i == nC - 1: H(i, b1)
    return el, np.array(X), bonds
def flake(R):                             # graphene disc with hydrogen edge
    a = 1.42; P = [np.array([1.5*a*i, np.sqrt(3)*a*(j + .5*(i % 2)), 0]) + np.array([a*s, 0, 0]) for i in range(-20, 21) for j in range(-20, 21) for s in (0, 1)]; P = np.array([p for p in P if np.linalg.norm(p[:2] - [a/2 + a, 0]) < R])
    while True:
        A = np.abs(np.linalg.norm(P[:, None] - P[None], axis=2) - a) < .1; k = A.sum(1) >= 2
        if k.all(): break
        P = P[k]
    el = ['C'] * len(P); X = list(P); b = [(i, j) for i, j in zip(*np.nonzero(np.triu(A)))]
    for i in np.flatnonzero(A.sum(1) == 2): b.append((i, len(X))); X.append(P[i] - 1.09 * nrm((P[A[i]] - P[i]).sum(0))); el.append('H')
    return el, np.array(X), b
class Ports:
    def __init__(s, el, X, bonds, Xrest=None, con=None, kc=0.):   # ports from X (each molecule at zero energy); Xrest: conformation at which the JGS2 basis is precomputed, ports fitted to it by its own local frames
        s.el = np.array(el); s.n = n = len(el); s.X = X; s.m = np.array([MASS[e] for e in el]); s.nn = nn = int((s.el == 'C').sum()); assert (s.el[:nn] == 'C').all()
        nb = [[] for _ in range(n)]; [(nb[i].append(j), nb[j].append(i)) for i, j in bonds]; s.nb = nb; s.on = np.zeros((nn, 4), bool); s.j = np.zeros((nn, 4), int); s.own = np.arange(n)
        for i in range(nn): s.on[i, :len(nb[i])] = 1; s.j[i, :len(nb[i])] = nb[i]
        for i in range(nn, n): s.own[i] = nb[i][0]
        s.w = KBOND * np.where(s.j >= nn, 1., .5) * s.on; s.P = (X[s.j] - X[:nn, None]) * s.on[..., None]; s.at = np.concatenate([np.arange(nn)[:, None], s.j], 1); s.don = np.concatenate([np.ones((nn, 1), bool), s.on], 1)
        s.con = np.zeros((0, 2), int) if con is None else con; s.kc = kc; s.r0 = np.linalg.norm(X[s.con[:, 0]] - X[s.con[:, 1]], axis=1)
        s.B = np.zeros((nn, 4, 5)); s.B[:, :, 0] = -1.; s.B[:, range(4), range(1, 5)] = 1; s.B *= s.on[..., None]                       # D_k = sum_a B_ka x_a
    def rot(s, x):
        D = np.einsum('nka,nac->nkc', s.B, x[s.at]); u, _, vt = np.linalg.svd(np.einsum('nk,nka,nkb->nab', s.w, D, s.P)); u[..., 2] *= np.sign(np.linalg.det(u @ vt))[:, None]; return D, u @ vt
    def grad(s, x, y=None, a=None, parts=False):   # returns gradient, energy, rotations; parts: also element gradients [nn,5,3]
        D, R = s.rot(x); q = np.einsum('nab,nkb->nka', R, s.P); f = s.w[..., None] * (D - q); E = .5 * (s.w * ((D - q)**2).sum(2)).sum(); ge = np.einsum('nka,nkc->nac', s.B, f); ine = 0*x if a is None else a[:, None] * (x - y); g = ine.copy(); np.add.at(g, s.at[s.don], ge[s.don]); E += .5 * (ine * (0 if a is None else x - y)).sum()
        if len(s.con): i, j = s.con.T; d = x[i] - x[j]; l = np.linalg.norm(d, axis=1); fc = (s.kc * (l - s.r0) / l)[:, None] * d; np.add.at(g, i, fc); np.add.at(g, j, -fc); E += .5 * s.kc * ((l - s.r0)**2).sum()
        if parts: mine = s.own[s.at] == np.arange(s.nn)[:, None]; return g, E, R, ge + ine[s.at] * (mine & s.don)[..., None]
        return g, E, R
    def helem(s, x, a=None):              # element Hessians [nn,15,15] with the rotation eliminated: sum w|dD|^2 - b' M^-1 b, b = sum w q x dD, M = sum w ((D.q) 1 - q D')
        D, R = s.rot(x); q = np.einsum('nab,nkb->nka', R, s.P); M = np.einsum('nk,nkc,nkc->n', s.w, D, q)[:, None, None] * np.eye(3) - np.einsum('nk,nka,nkb->nab', s.w, q, D); M = .5 * (M + M.transpose(0, 2, 1))
        b = np.einsum('nk,nkab,nkc->nacb', s.w, skew(q), s.B).reshape(s.nn, 3, 15); H = np.einsum('nk,nka,nkb,cd->nacbd', s.w, s.B, s.B, np.eye(3)).reshape(s.nn, 15, 15) - np.einsum('nab,nac->nbc', b, np.linalg.solve(M, b))
        if a is not None: mine = (s.own[s.at] == np.arange(s.nn)[:, None]) & s.don; H += np.einsum('na,ab,cd->nacbd', a[s.at] * mine, np.eye(5), np.eye(3)).reshape(s.nn, 15, 15)
        return H
    def hcon(s, x):                       # contact Hessian blocks: k n n' (negative transverse part of a compressed spring dropped, as usual)
        i, j = s.con.T; h = nrm(x[i] - x[j]); return s.kc * h[:, :, None] * h[:, None]
    def hess(s, x, a):
        dof = (s.at[..., None] * 3 + np.arange(3)).reshape(s.nn, 15); V = s.helem(x, a) * np.repeat(s.don, 3, 1)[:, None] * np.repeat(s.don, 3, 1)[..., None]; H = np.zeros((3*s.n,)*2); np.add.at(H, (dof[:, :, None], dof[:, None]), V)
        for (i, j), k in zip(s.con, s.hcon(x) if len(s.con) else []): I, J = slice(3*i, 3*i+3), slice(3*j, 3*j+3); H[I, I] += k; H[J, J] += k; H[I, J] -= k; H[J, I] -= k
        return H
    def lap(s, a): A = np.diag(a); i, k = np.nonzero(s.on); j = s.j[i, k]; w = s.w[i, k]; np.add.at(A, (i, i), w); np.add.at(A, (j, j), w); np.add.at(A, (i, j), -w); np.add.at(A, (j, i), -w); [np.add.at(A, ([u, v, u, v], [u, v, v, u]), [s.kc, s.kc, -s.kc, -s.kc]) for u, v in s.con]; return A
    def gdist(s):                         # number of bonds between atoms
        A = sp.lil_matrix((s.n, s.n)); [A.__setitem__((i, j), 1) for i in range(s.n) for j in s.nb[i]]; return sp.csgraph.shortest_path(A.tocsr(), unweighted=True)
class JGS2:
    def __init__(s, p, xrest, a, ncub=0, nmode=12, local='spd', keepcon=False):    # nmode=None: training on all modes with thermal amplitudes instead of the lowest ones; keepcon: contacts included in the rest Hessian    # rest basis U_i = G[:,i] G_ii^-1, G = Hrest^-1 (paper eq. 23)
        s.p, s.a, s.local = p, a, local; con = p.con; p.con = con if keepcon else con[:0]; Hr = p.hess(xrest, a); s.Rr = p.rot(xrest)[1]; s.G = np.linalg.inv(Hr); n = p.n; s.U = np.zeros((3*n, 3*n)); s.ncub = ncub; s.S0 = np.array([np.linalg.inv(s.G[3*i:3*i+3, 3*i:3*i+3]) for i in range(n)])
        for i in range(n): I = slice(3*i, 3*i+3); s.U[:, I] = s.G[:, I] @ np.linalg.inv(s.G[I, I])
        if ncub:
            ev, W = np.linalg.eigh(Hr); W = W / np.sqrt(ev) if nmode is None else W[:, :nmode]; nmode = W.shape[1]; He = p.helem(xrest, a); dof = (p.at[..., None] * 3 + np.arange(3)).reshape(p.nn, 15); msk = np.repeat(p.don, 3, 1); T = np.einsum('nab,nbm->nam', He * msk[:, None], W[dof]) * msk[..., None]   # element gradients of the training poses
            s.S = np.zeros((n, ncub), int); s.W = np.zeros((n, ncub)); s.err = np.zeros(n)
            for i in range(n):
                Ue = s.U[dof][:, :, 3*i:3*i+3].copy(); at = np.repeat(p.at, 3, 1); Ue[at == i] = 0            # complement only: rows of the source atom are treated exactly
                C = np.einsum('nac,nam->nmc', Ue, T).reshape(p.nn, nmode, 3); t = C.sum(0); sc = np.linalg.norm(t, axis=1) + 1e-12; C = (C / sc[:, None]).reshape(p.nn, -1).T; t = (t / sc[:, None]).ravel(); pick = []; r = t
                for k in range(ncub):
                    c = C.T @ r / (np.linalg.norm(C, axis=0) + 1e-12); c[pick] = -np.inf; pick.append(int(np.argmax(c))); w, _ = nnls(C[:, pick], t); r = t - C[:, pick] @ w
                s.S[i], s.W[i], s.err[i] = pick, w, np.linalg.norm(r) / np.linalg.norm(t)
        p.con = con
    def warp(s, R):                       # per-atom rotation from the rest conformation to the current one
        return np.einsum('nab,ncb->nac', R, s.Rr)[s.p.own]
    def step(s, x, y):
        p = s.p; n = p.n; con = p.con; g, E, R, ge = p.grad(x, y, s.a, True); Q = s.warp(R); U = np.einsum('iab,ibjc,jdc->iajd', Q, s.U.reshape(n, 3, n, 3), Q, optimize=True); dx = np.zeros_like(x)
        if not s.ncub: H = p.hess(x, s.a); V = U.reshape(3*n, 3*n); HV = H @ V; A = np.array([V[:, 3*i:3*i+3].T @ HV[:, 3*i:3*i+3] for i in range(n)]); b = (V.T @ g.ravel()).reshape(n, 3); return -np.linalg.solve(A, b[..., None])[..., 0], g
        He = p.helem(x, s.a); msk = np.repeat(p.don, 3, 1); He = He * msk[:, None] * msk[..., None]; Hii = np.zeros((n, 3, 3))
        for k in range(5): o = p.don[:, k]; np.add.at(Hii, p.at[o, k], He[o][:, 3*k:3*k+3, 3*k:3*k+3])
        if len(con): h = p.hcon(x); np.add.at(Hii, con[:, 0], h); np.add.at(Hii, con[:, 1], h)
        for i in range(n):
            A = Hii[i].copy(); b = g[i].copy()
            for e, w in zip(s.S[i], s.W[i]):
                Ue = (U[p.at[e], :, i] * p.don[e][:, None, None]).copy(); src = (p.at[e] == i) & p.don[e]; F = Ue.reshape(15, 3); A += w * F.T @ He[e] @ F; Ue[src] = 0; b += w * np.einsum('kac,ka->c', Ue, ge[e])
                if src.any(): k = np.flatnonzero(src)[0]; A -= w * He[e][3*k:3*k+3, 3*k:3*k+3]                # source-source block is already in Hii
            if s.local == 'rest': A = Q[i] @ s.S0[i] @ Q[i].T                                                # constant local matrix, only the gradient uses cubature
            else: ev, W = np.linalg.eigh(.5 * (A + A.T)); A = (W * np.maximum(ev, s.a[i])) @ W.T             # positive definite: the exact matrix (G_ii)^-1 is never below the inertia m/H^2
            dx[i] = -np.linalg.solve(A, b)
        return dx, g
def run(p, x, y, a, stepf, xs, tol, nmax, mom=0.):    # iterations until max|g| < tol; final residual, error against the exact minimum xs
    x = x.copy(); v = np.zeros_like(x); r0 = None
    for it in range(nmax + 1):
        dx, g = stepf(x); r = np.linalg.norm(g, axis=1).max(); r0 = r0 or r
        if not np.isfinite(r) or r > 1e4: return np.inf, r, np.inf
        if r < tol: return it, r, np.abs(x - xs).max()
        v = mom * v + dx; x = x + v
    return np.inf, r, np.abs(x - xs).max()
def run_ls(p, x, y, a, stepf, xs, tol, nmax, dia):    # the same with a global Armijo test: halve the step up to 3 times, then take a Jacobi step (always lowers E). Counts ALL force evaluations; one evaluation gives E and g
    n = 1; E = p.grad(x, y, a)[1]; fb = 0
    while True:
        dx, g = stepf(x); r = np.linalg.norm(g, axis=1).max()
        if r < tol or n >= nmax: return (n - 1 if r < tol else np.inf), r, np.abs(x - xs).max(), fb
        gd = (g * dx).sum(); t = 1.; ok = False
        while gd < 0 and t > .1:
            n += 1; E1 = p.grad(x + t * dx, y, a)[1]
            if np.isfinite(E1) and E1 <= E + 1e-4 * t * gd + 1e-10: ok = True; break
            t *= .5
        if not ok: dx = -dia * g; t = 1.; fb += 1; n += 1; E1 = p.grad(x + dx, y, a)[1]; assert E1 <= E + 1e-9, f'run_ls: Jacobi step raised the objective {E} -> {E1}'
        x = x + t * dx; E = E1
def newton(p, x, y, a, tol=1e-9, nmax=100):           # reference with line search
    for it in range(nmax):
        g, E, _ = p.grad(x, y, a)
        if np.linalg.norm(g, axis=1).max() < tol: return x
        H = p.hess(x, a); lam = 0.
        while True:
            try: np.linalg.cholesky(H + lam * np.eye(len(H))); break
            except np.linalg.LinAlgError: lam = max(2 * lam, .1)
        d = -np.linalg.solve(H + lam * np.eye(len(H)), g.ravel()).reshape(-1, 3); t = 1.
        while p.grad(x + t*d, y, a)[1] > E + 1e-12 and t > 1e-6: t *= .5
        x = x + t * d
    raise RuntimeError(f'newton: not converged in {nmax} iterations, max|g|={np.linalg.norm(g, axis=1).max():.2e}, E={E}')
def cases():
    rg = np.random.default_rng(5); coil = lambda n: rg.choice(np.radians([180, 180, 65, -65]), n + 1)
    yield 'C16_trans', alkane(16), None, 0, 0
    yield 'C60_trans', alkane(60), None, 0, 0
    yield 'C60_coil', alkane(60, coil(60)), alkane(60)[1], 0, 0      # basis precomputed at all-trans, used in a coil
    yield 'C60_coil_own', alkane(60, coil(60)), 'own', 0, 0          # the same kind of coil, basis from its own conformation
    yield 'flake', flake(10.5), None, 0, 0
    for kc in (.02, 1., 5.): yield f'C30x2_kc{kc:g}', alkane(30), None, 4.0, kc
def study(name, mol, rest, sep, kc, HS=(4., 12., 20.), ns=3, tol=1e-3, nmax=400):
    el, X, bonds = mol; con = None
    if sep:                               # second parallel chain, contact springs between close pairs
        n = len(el); o = np.argsort(np.array(el * 2) == 'H', kind='stable'); inv = np.argsort(o); X = np.concatenate([X, X + [0, 0, sep]])[o]; bonds = [(inv[i + k*n], inv[j + k*n]) for i, j in bonds for k in (0, 1)]; el = list(np.array(el * 2)[o]); mo = (o >= n); d = np.linalg.norm(X[:, None] - X[None], axis=2); con = np.argwhere(np.triu((mo[:, None] != mo[None]) & (d < 3.0)))
    p = Ports(el, X, bonds, con=con, kc=kc); xr = X if rest is None or isinstance(rest, str) else rest; rgt = np.random.default_rng(0); x = X + rgt.normal(0, .05, X.shape); y = X + rgt.normal(0, .05, X.shape); a = p.m / (12 / TU)**2
    g = p.grad(x, y, a)[0]; H = p.hess(x, a); e1 = e2 = 0
    for k in rgt.integers(0, 3*p.n, 12): d = np.zeros(3*p.n); d[k] = 1e-5; d = d.reshape(-1, 3); gp, Ep, _ = p.grad(x+d, y, a); gm, Em, _ = p.grad(x-d, y, a); e1 = max(e1, abs((Ep-Em)/2e-5 - g.ravel()[k])); e2 = max(e2, np.abs((gp-gm).ravel()/2e-5 - H[k]).max() if not len(p.con) else 0)
    L = sla.splu(sp.csc_matrix(np.where(np.abs(H) > 1e-14, H, 0)), permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True), diag_pivot_thresh=0.); print(f'\n{name}: {p.n} atoms, {p.nn} nodes, {len(p.con)} contacts; gradient vs FD {e1:.1e}, Hessian vs FD {e2:.1e}; Cholesky factor {L.L.nnz/(3*p.n):.0f} numbers per dof (Hessian half: {(np.abs(H)>1e-14).sum()/2/(3*p.n):.0f})', flush=True); assert e1 < 1e-5 and e2 < 1e-4
    gd = p.gdist(); rows = []
    for Hs in HS:
        a = p.m / (Hs / TU)**2; Lp = np.linalg.inv(p.lap(a)); dia = 1 / (np.diag(p.lap(a)))[:, None]; J = JGS2(p, xr, a); C = {k: JGS2(p, xr, a, k, None) for k in (4, 8)}; CL = JGS2(p, xr, a, 4); JC = JGS2(p, xr, a, keepcon=True) if len(p.con) else None; blk = lambda r: np.repeat(np.repeat(gd <= r, 3, 0), 3, 1)
        dec = [np.abs(J.G.reshape(p.n, 3, p.n, 3)[p.nn//2, :, :p.nn]).max((0, 2)) for _ in (0,)][0]; far = [dec[gd[p.nn//2, :p.nn] == k].max() / dec.max() if (gd[p.nn//2, :p.nn] == k).any() else 0 for k in (4, 8, 16)]
        print(f'  H={Hs:g} fs: rest inverse at 4/8/16 bonds relative to the centre: {far[0]:.1e} {far[1]:.1e} {far[2]:.1e}; cubature training error, median 4/8 elements: {np.median(C[4].err):.2f} {np.median(C[8].err):.2f}', flush=True)
        def warped(G): return lambda x, y: (lambda g, E, R: (-np.einsum('iab,ib->ia', J.warp(R), (G @ np.einsum('iba,ib->ia', J.warp(R), g).ravel()).reshape(-1, 3)), g))(*p.grad(x, y, a))
        def pre(B): return lambda x, y: (lambda g: (-(B * g if B.shape[1] == 1 else B @ g), g))(p.grad(x, y, a)[0])
        def newt(x, y): g = p.grad(x, y, a)[0]; return -np.linalg.solve(p.hess(x, a), g.ravel()).reshape(-1, 3), g
        M = [('jacobi', pre(dia), 0), ('jacobi+mom0.5', pre(dia), .5), ('PD exact', pre(Lp), 0), ('PD exact+mom0.5', pre(Lp), .5), ('JGS2 full +ls', J.step, 'ls'), ('JGS2 cub4low+ls', CL.step, 'ls'), ('JGS2 cub4', C[4].step, 0), ('JGS2 cub4 +ls', C[4].step, 'ls'), ('JGS2 cub8 +ls', C[8].step, 'ls'), ('warped inv', warped(J.G), 0), ('warped inv +ls', warped(J.G), 'ls'), ('warped r<=4 +ls', warped(J.G * blk(4)), 'ls'), ('warped r<=8 +ls', warped(J.G * blk(8)), 'ls'), ('Newton +ls', newt, 'ls')] + ([('warped+cont. +ls', warped(JC.G), 'ls')] if JC else [])
        st = []
        for k in range(ns): rg = np.random.default_rng(7 + k); y = X + rg.normal(0, 1, X.shape) * np.sqrt(KB * 600 / p.m)[:, None] * Hs / TU; st.append((y, newton(p, y, y, a)))
        for lab, f, mo in M:
            slow = lab.startswith('JGS2'); o = [run_ls(p, y, y, a, lambda x: f(x, y), xs, tol, 60 if slow else nmax, dia) if mo == 'ls' else run(p, y, y, a, lambda x: f(x, y), xs, tol, 60 if slow else nmax, mo) for y, xs in st]; it = [q[0] for q in o]; rows.append([f'{Hs:g}', lab, ' '.join('-' if not np.isfinite(i) else str(i) for i in it), f'{max(q[1] for q in o):.1e}', f'{max(q[2] for q in o):.1e}']); print('    %-17s evaluations %-14s final max|g| %-8s max error %s A' % tuple(rows[-1][1:]), flush=True)
    with open(os.path.join(OUT, name + '.tsv'), 'w') as fo: fo.write('H[fs]\tmethod\titerations_to_1e-3_eV/A (3 starts; - = not in 400, JGS2 60; +ls: line search, all evaluations counted)\tfinal_max_g\tmax_error_A\n' + ''.join('\t'.join(r) + '\n' for r in rows))
if __name__ == '__main__':
    sel = sys.argv[1:]
    for c in cases():
        if not sel or c[0] in sel: study(*c)
