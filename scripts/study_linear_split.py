#!/usr/bin/env python3
"""How well does the stiff part of ports and MMFFsp3 suit linear splitting (projective dynamics)? Step 5a of notes/tasks/2026-12-22_ports_vs_mmffsp3_plan.md. numpy f64.
  python3 scripts/study_linear_split.py [system ...]      -> stdout + debug/study_linear_split/<system>.tsv
One implicit step H:  min_x  sum m/(2H^2) |x-y|^2 + E_hard(x),  y = x0 + v H (thermal), orientations (rotations or pi vectors) always at their optimum for the current x.
Iteration: x -= A^-1 grad,  A constant.  solver 'exact': A = M/H^2 + bond-graph Laplacian (= projective dynamics with exact global solve);  'jacobi': only its diagonal (what the GPU kernel does).
MMFFsp3 is treated with its TRUE energy: bonds k, pi-sigma 2Ksp/l^2 and angles s*Kss/l^2 enter A as isotropic springs along the bond graph; s is scanned (s=0: angles are only a lagged force)."""
import os, sys, numpy as np
import bench_replica_md as b
OUT = os.path.join(b.ROOT, 'debug', 'study_linear_split'); os.makedirs(OUT, exist_ok=True)
nrm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
def ideal_ports(s):                       # unit port vectors with the MMFFsp3 angles; relaxed from the input geometry, so chirality is kept
    U = np.zeros((s.nn, 4, 3))
    for i in range(s.nn):
        js = s.neigh[i][s.neigh[i] >= 0]; m = len(js); h = nrm(s.X[js] - s.X[i]); c0 = 2 * s.apars[i, 0]**2 - 1; flat = s.apars[i, 3] == 0 and m == 3
        for _ in range(4000):
            if flat: n = nrm(np.cross(h[1] - h[0], h[2] - h[0])); h = nrm(h - (h @ n)[:, None] * n)
            G = h @ h.T - c0; np.fill_diagonal(G, 0); h = nrm(h - .1 * G @ h)
        U[i, :m] = h
    return U
class Ports:
    def __init__(p, s, matched):
        p.s = s; p.on = s.neigh >= 0; p.j = np.where(p.on, s.neigh, 0); cap = s.neigh >= s.nn
        if matched: p.w = s.bKs * np.where(cap, 1, .5) * p.on; p.P = ideal_ports(s) * s.bLs[..., None]
        else: p.w = s.port[..., 3].copy(); p.P = s.port[..., :3].copy()
        p.edge = p.w
    def __call__(p, x):
        D = (x[p.j] - x[:p.s.nn, None]) * p.on[..., None]; u, _, vt = np.linalg.svd(np.einsum('nk,nka,nkb->nab', p.w, D, p.P)); u[..., 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
        e = D - np.einsum('nab,nkb->nka', u @ vt, p.P); f = p.w[..., None] * e; g = np.zeros_like(x); np.add.at(g, p.j[p.on], f[p.on]); g[:p.s.nn] -= f.sum(1); return g, .5 * (p.w * (e**2).sum(2)).sum()
class Mmff:
    def __init__(p, s, sa):
        p.s = s; p.on = s.neigh >= 0; p.j = np.where(p.on, s.neigh, 0); p.n = s.pi0.copy(); p.first = p.on & (s.neigh > np.arange(s.nn)[:, None]); p.pp = np.where(s.neigh < s.nn, s.Kpp, 0); p.npi = 0; na = p.on.sum(1); p.lone = (na == 2) & (p.pp.sum(1) == 0) & (s.Ksp.sum(1) > 0)
        l2 = np.where(p.on, s.bLs, 1)**2; p.edge = p.on * (s.bKs * np.where(s.neigh >= s.nn, 1, .5) + 2 * s.Ksp / l2 + sa * (s.apars[:, 2] / 4 * np.minimum(na - 1, 2))[:, None] / l2)  # node-node bonds are seen from both ends; Kss = K/4 is d2E/da2; na-1 angles share one bond (cap 2: they act in 2 directions)
    def pi(p, h):                         # pi vectors at the minimum for fixed bond directions h: monotone fixed point
        s = p.s; K = s.Ksp * p.on; Q = 2 * np.einsum('nk,nka,nkb->nab', K, h, h); t = 2 * np.einsum('nk,nka->na', K * s.apars[:, 3:4], h); sg = np.trace(Q, axis1=1, axis2=2) + p.pp.sum(1) + 1e-9; n = p.n.copy(); I = p.lone
        if I.any(): B = nrm(h[I, 0] + h[I, 1]); cf = (B * h[I, 0]).sum(1); al = np.clip(s.apars[I, 3] / cf, -1, 1)[:, None]; n[I] = al * B + np.sqrt(1 - al**2) * nrm(np.cross(h[I, 0], h[I, 1]))  # two bonds, no pi-pi: closed form (the iteration creeps, minimum is quartic at the equilibrium angle)
        if I.all() or not (sg[~I] > 1e-8).any(): p.n = n; return
        for p.npi in range(20000):
            nj = n[np.where(s.neigh < s.nn, p.j, 0)]; m = sg[:, None] * n - np.einsum('nab,nb->na', Q, n) + t + ((p.pp * np.sign(np.einsum('na,nka->nk', n, nj)))[..., None] * nj).sum(1); m = np.where((np.linalg.norm(m, axis=1) > 1e-6)[:, None], nrm(m + 1e-30), n); m[I] = n[I]; d = (np.linalg.norm(m - n, axis=1) * sg).max(); n = m  # ~ remaining force on the pi vector; its error enters the atomic forces only in 2nd order in the energy
            if d < 1e-7: break
        else: raise RuntimeError(f'Mmff.pi({s.name}): pi vectors not converged, remaining force {d:.1e}')
        p.n = n
    def __call__(p, x):
        s = p.s; D = np.where(p.on[..., None], x[p.j] - x[:s.nn, None], [1., 0, 0]); l = np.linalg.norm(D, axis=2); h = D / l[..., None]; p.pi(h * p.on[..., None]) if (s.Ksp.any() or p.pp.any()) else None
        dl = (l - s.bLs) * p.first; E = .5 * (s.bKs * dl**2).sum(); r = s.bKs * dl; gh = np.zeros_like(h); c0, s0, K, w = s.apars.T
        for a in range(4):
            for c in range(a): ok = p.on[:, a] & p.on[:, c]; u = np.clip((h[:, a] * h[:, c]).sum(1), -1 + 1e-9, 1 - 1e-9); q, t = ((1 + u) / 2)**.5, ((1 - u) / 2)**.5; E += (ok * K * (1 - q * c0 - t * s0)).sum(); z = (ok * -K * (c0 / q - s0 / t) / 4)[:, None]; gh[:, a] += z * h[:, c]; gh[:, c] += z * h[:, a]
        e = (np.einsum('nka,na->nk', h, p.n) - w[:, None]) * p.on; E += (s.Ksp * e**2).sum(); gh += (2 * s.Ksp * e)[..., None] * p.n[:, None]; nj = p.n[np.where(s.neigh < s.nn, p.j, 0)]; E += (p.pp * p.first * (1 - np.abs(np.einsum('na,nka->nk', p.n, nj)))).sum()
        f = (r[..., None] * h + (gh - (gh * h).sum(2, keepdims=True) * h) / l[..., None]) * p.on[..., None]; g = np.zeros_like(x); np.add.at(g, p.j[p.on], f[p.on]); g[:s.nn] -= f.sum(1); return g, E
def laplacian(p):
    s = p.s; A = np.zeros((s.n, s.n)); i, k = np.nonzero(p.on); j = s.neigh[i, k]; w = p.edge[i, k]; np.add.at(A, (i, i), w); np.add.at(A, (j, j), w); np.add.at(A, (i, j), -w); np.add.at(A, (j, i), -w); return A
def step(p, B, x, y, a, tol, nmax):       # returns iterations to tol, residual norms
    x = x.copy(); R = []
    for it in range(nmax + 1):
        g = p(x)[0] + (a[:, None] * (x - y) if a is not None else 0); r = np.linalg.norm(g, axis=1).max(); R.append(r)
        if not np.isfinite(r) or r > 1e5: return np.inf, R, x
        if r < tol: return it, R, x
        x -= B @ g
    return np.inf, R, x
def study(name, HS=(2., 4., 8., 12., 20.), ns=8, tol=1e-3, nmax=300):
    s = b.System(name).mmff(); mod = [('ports, 30 eV/A2', Ports(s, 0)), ('ports, matched', Ports(s, 1))] + [(f'MMFFsp3, s={sa:g}', Mmff(s, sa)) for sa in (0, 1, 2)]
    # vectorized MMFFsp3 vs checked reference, ports vs finite differences
    x = s.X + np.random.default_rng(1).normal(0, .05, s.X.shape); p = mod[-1][1]; g, E = p(x); F, G, Er = b.ref_mmff(s, x, p.n); e1 = np.abs(g + F).max(); e2 = np.abs(G).max(); e3 = 0
    for _, p in mod[:2]:
        g = p(x)[0]
        for a in range(0, s.n, 5): xp, xm = x.copy(), x.copy(); xp[a, 1] += 1e-5; xm[a, 1] -= 1e-5; e3 = max(e3, abs((p(xp)[1] - p(xm)[1]) / 2e-5 - g[a, 1]))
    print(f'{name}: MMFFsp3 vs ref_mmff {e1:.1e} (dE {abs(E-Er.sum()):.1e}), force on relaxed pi {e2:.1e}, ports vs finite differences {e3:.1e}', flush=True); assert e1 < 1e-7 and e2 < 1e-6 and e3 < 1e-6
    rows = []; XM = {}
    for lab, p in mod:
        L = laplacian(p); key = lab.split(',')[0] if 'MMFF' in lab else lab
        if key not in XM:                 # own minimum of each model, hard part only
            A = L + (1e-3 if 's=' not in lab else 0) * np.eye(s.n); pm = Mmff(s, 2) if 's=' in lab else p; it, R, xm = step(pm, np.linalg.inv(laplacian(pm) + 1e-3 * np.eye(s.n)), s.X, s.X, None, 1e-5, 5000); assert it < np.inf, f'{name} {lab}: no minimum, residual {R[-1]:.1e}'; XM[key] = xm
        for sol in ('exact', 'jacobi'):
            for H in HS:
                rg = np.random.default_rng(7); a = s.m / (H / b.TU)**2; A = L + np.diag(a); B = np.linalg.inv(A) if sol == 'exact' else np.diag(1 / np.diag(A)); its = []; red = []
                for _ in range(ns):
                    v = rg.normal(0, 1, s.X.shape) * np.sqrt(b.KB * 600 / s.m)[:, None]; y = XM[key] + v * H / b.TU; it, R, _x = step(p, B, y, y, a, tol, nmax); its.append(it); red.append([R[min(k, len(R) - 1)] / R[0] if np.isfinite(R[-1]) else np.inf for k in (4, 8)])
                its = np.array(its); red = np.median(red, 0); rows.append([lab, sol, f'{H:g}', f'{np.median(its):.0f}' if np.isfinite(np.median(its)) else '-', f'{its.max():.0f}' if np.isfinite(its.max()) else '-', f'{(~np.isfinite(its)).sum()}/{ns}', f'{red[0]:.1e}', f'{red[1]:.1e}'])
    rob = []
    for lab, p in mod:                    # robustness: strongly distorted starts, H = 20 fs, inertia target at the minimum; does every iteration lower the objective?
        a = s.m / (20 / b.TU)**2; A = laplacian(p) + np.diag(a); xm = XM[lab.split(',')[0] if 'MMFF' in lab else lab]; rg = np.random.default_rng(3)
        for sol, B in (('exact', np.linalg.inv(A)), ('jacobi', np.diag(1 / np.diag(A)))):
            for noise in (.2, .4):
                up = tot = bad = 0
                for _ in range(ns):
                    y = xm + rg.normal(0, noise, xm.shape); x = y.copy(); P0 = np.inf
                    for it in range(40):
                        g, E = p(x); P1 = E + .5 * (a[:, None] * (x - y)**2).sum(); up += P1 > P0 * (1 + 1e-12) + 1e-9; tot += 1; P0 = P1; x = x - B @ (g + a[:, None] * (x - y))
                        if not np.isfinite(P1) or P1 > 1e6: bad += 1; break
                rob.append([lab, sol, noise, f'{100*up/tot:.1f}%', f'{bad}/{ns}'])
    b.OUT = OUT; b.table(f'{name}_robust.tsv', f'{name}: distorted starts, 40 iterations at H = 20 fs', ['model', 'solver', 'noise[A]', 'iterations that raise the objective', 'diverged'], rob)
    b.table(f'{name}.tsv', f'{name}: iterations of one implicit step until max gradient < {tol} eV/A; start = free flight at 600 K from the own minimum', ['model', 'solver', 'H[fs]', 'median', 'max', 'failed', 'residual after 4 it', 'after 8 it'], rows)
if __name__ == '__main__':
    for n in sys.argv[1:] or list(b.SYS): study(n)
