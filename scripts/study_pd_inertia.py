#!/usr/bin/env python3
"""Does projective dynamics (PD) with ports conserve momentum, and what does inertia cost? xylitol, ports only, exact rotations (SVD), CPU f64.
Relaxation: force sweeps (1 sweep = rotations + port forces once) and outer steps to max|F|, accumulated centre-of-mass shift and net rotation of the molecule.
Dynamics:   undamped spinning + translating molecule, how much P, L, E is left after about one turn.
  python3 scripts/study_pd_inertia.py [relax|dyn|fire] -> stdout + debug/study_pd_inertia/*.tsv ; used in notes/designs/2026-12-22_rigid_atom_gpu_gaps_and_proposals.md"""
import os, sys, numpy as np
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, 'debug', 'study_pd_inertia'); os.makedirs(OUT, exist_ok=True)
KS = 200.
def load():
    L = open(os.path.join(ROOT, 'data', 'xyz', 'xylitol.xyz')).read().split('\n'); n = int(L[0]); T = [l.split() for l in L[2:2+n]]; el = [t[0] for t in T]; X = np.array([[float(c) for c in t[1:4]] for t in T])
    rc = {'H': .31, 'C': .76, 'O': .66}; d = np.linalg.norm(X[:, None] - X[None], axis=2); r = np.array([rc[e] for e in el]); A = (d < 1.25 * (r[:, None] + r[None])) & (d > .1)
    o = np.argsort(A.sum(1) <= 1, kind='stable'); return [el[i] for i in o], X[o] - X.mean(0), A[np.ix_(o, o)]
EL, X0, ADJ = load(); N = len(EL); NN = int((ADJ.sum(1) > 1).sum()); M = np.array([{'H': 1., 'C': 12., 'O': 16.}[e] for e in EL])
II, JJ = np.array([(i, j) for i in range(NN) for j in np.flatnonzero(ADJ[i])]).T; PL = X0[JJ] - X0[II]     # directed ports i->j
S_own = np.eye(N)[II].T; G = np.eye(N)[JJ].T - S_own; ND = np.abs(G).sum(1); SK = KS * ND                  # G: gather matrix atoms<-ports ; ND: constraints per atom
WMAX = np.sqrt(np.linalg.eigvalsh(KS * (G @ G.T) / np.sqrt(M[:, None] * M[None])).max())                   # highest frequency (upper bound, frozen R)
def tips(x):                              # e = x_j - x_i - R_i r , with R_i optimal (SVD); batch of molecules x[b,N,3]
    d = x[:, JJ] - x[:, II]; H = np.einsum('np,bpa,pc->bnac', S_own[:NN], d, PL); U, s, Vt = np.linalg.svd(H); U[..., 2] *= np.sign(np.linalg.det(U @ Vt))[..., None]
    return d - np.einsum('bpac,pc->bpa', (U @ Vt)[:, II], PL)
gather = lambda e: -np.einsum('np,bpa->bna', G, e)
force = lambda x: KS * gather(tips(x))
fmax = lambda F: np.linalg.norm(F, axis=2).max(1)
def rigid(x, u):                          # rigid-body part (shift, rotation vector) of displacement u in the mass metric
    mt = M.sum(); c = np.einsum('n,bna->ba', M, x) / mt; r = x - c[:, None]; t = np.einsum('n,bna->ba', M, u) / mt; l = np.einsum('n,bna->ba', M, np.cross(r, u - t[:, None]))
    I = np.einsum('n,bn->b', M, (r**2).sum(2))[:, None, None] * np.eye(3) - np.einsum('n,bna,bnc->bac', M, r, r); w = np.linalg.solve(I, l[..., None])[..., 0]; return t, w, t[:, None] + np.cross(w[:, None], r)
def inner(meth, x, pred, y, H, n, lam):   # one implicit solve min 1/2H^2 |p-y|^2_M + U(p) , n sweeps ; pred = x+vH
    a = M[None, :, None] / H**2
    if meth in ('jacobi', 'jacobi+fix', 'static'):
        p = pred.copy()
        for _ in range(n): p += (a * (y - p) + force(p)) / (a + SK[None, :, None])
        if meth == 'jacobi+fix': u = p - y; p = p - rigid(x, u)[2]                                       # internal forces must not change P, L: remove the rigid part of p-y. Lever arms from OLD x: L'=x'*(x'-x)/H = x*(x'-x)/H exactly (about y or p, L is lost)
    elif meth == 'cheby':                 # Chebyshev on M^-1 A: every step is (common scalar)*F/m, so P is exact without any correction
        lo, hi = 1., 1. + (H * WMAX)**2; th, de = (hi + lo) / 2, (hi - lo) / 2; sg = th / de; rho = 1 / sg; p = pred.copy(); d = 0
        for k in range(n):
            g = (y - p) + force(p) / a
            if k == 0: d = g / th
            else: rn = 1 / (2 * sg - rho); d = rn * rho * d + 2 * rn / de * g; rho = rn
            p = p + d
    elif meth == 'pairwise':              # XPBD with mass splitting (Tonge 2012): equal and opposite, lambda (3 floats per port) warm-started
        al = 1 / (KS * H**2); den = (ND / M)[II] + (ND / M)[JJ] + al; p = y + gather(lam) / M[None, :, None]
        for _ in range(n): dl = (tips(p) - al * lam) / den[None, :, None]; lam = lam + dl; p = p + gather(dl) / M[None, :, None]
    return p, lam
def starts(noise, nb=6): return X0 + np.random.default_rng(3).normal(0, noise, (nb, N, 3))
def relax(meth, H, n, cv, noise, nsw=4000, ctrl='damp', fmix='F/m', tols=(.1, 1e-3)):
    x = starts(noise); v = 0 * x; nb = len(x); lam = np.zeros((nb, len(II), 3)); hit = np.full((len(tols), nb), np.inf); shift = np.zeros((nb, 3)); rot = np.zeros((nb, 3)); sw = 0; it = 0
    h = np.full(nb, H * .3 if ctrl == 'fire' else H); alp = np.full(nb, .1); npos = np.zeros(nb, int); m = M[None, :, None]; cost = 1 if meth == 'explicit' else n
    while sw < nsw:
        F = force(x); f = fmax(F)
        if not np.isfinite(f).all() or f.max() > 1e6: return None
        for k, t in enumerate(tols): hit[k] = np.where((f < t) & np.isinf(hit[k]), sw, hit[k])
        if np.isfinite(hit).all(): break
        hh = h[:, None, None]
        if ctrl == 'fire':                # Bitzek 2006; mixing direction F (as raff.rs:step_fire) or F/m
            D = F if fmix == 'F' else F / m; pw = (v * F).sum((1, 2)); up = pw > 0; nv = np.sqrt((v**2).sum((1, 2))); nd = np.sqrt((D**2).sum((1, 2))) + 1e-300
            v = np.where(up[:, None, None], (1 - alp)[:, None, None] * v + (alp * nv / nd)[:, None, None] * D, 0.); npos = np.where(up, npos + 1, 0)
            grow = npos > 5; h = np.where(up, np.where(grow, np.minimum(h * 1.1, H), h), np.maximum(h * .5, H * .02)); alp = np.where(up, np.where(grow, alp * .99, alp), .1); hh = h[:, None, None]; c = 1.
        else: c = cv
        if meth == 'explicit': v = c * v + F / m * hh; xn = x + v * hh
        elif meth == 'static': xn, _ = inner(meth, x, x, x, H, n, lam)
        else:
            y = x + c * v * hh
            if ctrl == 'fire': xn = np.concatenate([inner(meth, x[i:i+1], y[i:i+1], y[i:i+1], h[i], n, lam[i:i+1])[0] for i in range(nb)])
            else: xn, lam = inner(meth, x, y, y, H, n, lam)
        t, w, _ = rigid(x, xn - x); shift += t; rot += w; v = (xn - x) / hh; x = xn; sw += cost; it += 1
    return np.median(hit, 1), np.isfinite(hit).sum(1), np.linalg.norm(shift, axis=1).max(), np.degrees(np.linalg.norm(rot, axis=1).max()), cost
def table(fn, title, head, rows):
    w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]; print(f'\n== {title}'); [print('  '.join(str(c).ljust(w[i]) for i, c in enumerate(r))) for r in [head] + rows]; sys.stdout.flush()
    with open(os.path.join(OUT, fn), 'w') as f: [f.write('\t'.join(map(str, r)) + '\n') for r in [head] + rows]
def job(a): return a, relax(**a)
def fmt(a, r):
    (s1, s2), (c1, c2), sh, ro, cost = r; g = lambda s, c: f'{s:.0f} / {s/cost:.0f}' if np.isfinite(s) else '-'
    return [a['meth'], a.get('ctrl', 'damp') + ('' if a.get('ctrl') != 'fire' else ' mix ' + a.get('fmix', 'F/m')), f"{a['H']*WMAX:.1f}", a['n'], a['cv'] if a.get('ctrl') != 'fire' else '', g(s1, c1), g(s2, c2), f'{c2}/6', f'{sh:.1e}', f'{ro:.1e}']
HEAD = ['method', 'control', 'H*wmax', 'inner', 'cv', 'sweeps/outer to 0.1', 'to 1e-3', 'conv', 'COM shift [A]', 'rotation [deg]']
def scan(jobs, pool):                     # per method+inner+control: keep the setting with fewest sweeps to 1e-3 (then 0.1)
    best = {}
    for a, r in pool.imap_unordered(job, jobs, chunksize=1):
        k = (a['meth'], a['n'], a.get('ctrl', 'damp'), a.get('fmix', ''))
        if r is None: best.setdefault(k, None); continue
        q = (r[0][1], r[0][0])
        if best.get(k) is None or q < (best[k][1][0][1], best[k][1][0][0]): best[k] = (a, r)
    return [fmt(*best[k]) if best[k] else [k[0], k[2], '-', k[1], '', 'all diverged', '', '', '', ''] for k in dict.fromkeys((a['meth'], a['n'], a.get('ctrl', 'damp'), a.get('fmix', '')) for a in jobs)]
def do_relax(pool):
    for noise in (.05, .3):
        J = [dict(meth='explicit', H=h / WMAX, n=1, cv=c, noise=noise) for h in (.7, 1.2, 1.7) for c in (.6, .7, .8, .9, .95)]
        J += [dict(meth='static', H=h / WMAX, n=n, cv=0., noise=noise) for n in (2, 8) for h in (10., 100.)]
        J += [dict(meth=m, H=h / WMAX, n=n, cv=c, noise=noise) for m in ('jacobi', 'jacobi+fix', 'cheby', 'pairwise') for n in (2, 8) for h in (1.5, 3., 6., 12., 24.) for c in (.5, .8, .9, .95)]
        table(f'relax_{noise}.tsv', f'relaxation, start noise {noise} A; best H and damping of a scan; explicit limit H*wmax=2', HEAD, scan(J, pool))
def do_fire(pool):
    for noise in (.05, .3):
        J = [dict(meth='explicit', H=h / WMAX, n=1, cv=1., noise=noise, ctrl='fire', fmix=f) for f in ('F', 'F/m') for h in (.7, 1., 1.4)]
        J += [dict(meth='jacobi+fix', H=h / WMAX, n=n, cv=1., noise=noise, ctrl='fire', fmix='F/m') for n in (2, 8) for h in (3., 6., 12., 24., 48.)]
        table(f'fire_{noise}.tsv', f'FIRE, start noise {noise} A; best H_max of a scan', HEAD, scan(J, pool))
def dyn(a):
    meth, h, n = a; H = h / WMAX; x = X0[None].copy(); w0 = .02 * WMAX; v = np.cross(np.array([.3, -.5, .81]) * w0, x - (M[:, None] * X0).sum(0) / M.sum()) + np.array([1., 0, 0]); m = M[None, :, None]; lam = np.zeros((1, len(II), 3))
    def PLE(x, v): c = (m * x).sum(1) / M.sum(); P = (m * v).sum(1)[0]; L = (m * np.cross(x - c, v - P / M.sum())).sum(1)[0]; return P, L, .5 * (m * v**2).sum() + .5 * KS * (tips(x)**2).sum()
    P0, L0, E0 = PLE(x, v); nst = int(2 * np.pi / w0 / H)
    if meth == 'explicit': v = v + .5 * H * force(x) / m
    for _ in range(nst):
        if meth == 'explicit': x = x + v * H; v = v + H * force(x) / m
        else: y = x + v * H; p, lam = inner(meth, x, y, y, H, n, lam); v = (p - x) / H; x = p
    if meth == 'explicit': v = v - .5 * H * force(x) / m
    P, L, E = PLE(x, v); return [meth, h, n, nst, f'{np.linalg.norm(P-P0)/np.linalg.norm(P0):.1e}', f'{np.linalg.norm(L-L0)/np.linalg.norm(L0):.1e}', f'{(E-E0)/E0:+.1e}']
def do_dyn(pool):
    J = [('explicit', .5, 1), ('explicit', 1., 1)] + [(m, h, n) for m in ('jacobi', 'jacobi+fix', 'cheby', 'pairwise') for h in (1., 3., 6.) for n in (2, 8)]
    table('dyn.tsv', 'free flight, one turn, no damping: relative change of momentum P, angular momentum L, energy E', ['method', 'H*wmax', 'inner', 'steps', 'dP/P', 'dL/L', 'dE/E'], pool.map(dyn, J, chunksize=1))
if __name__ == '__main__':
    print(f'xylitol {N} atoms {NN} nodes {len(II)} ports, wmax={WMAX:.2f}; F at reference {fmax(force(X0[None]))[0]:.1e}; net force/torque check {np.abs(force(starts(.3)).sum(1)).max():.1e} {np.abs(np.cross(starts(.3), force(starts(.3))).sum(1)).max():.1e}', flush=True)
    with Pool(10) as pool: [{'relax': do_relax, 'fire': do_fire, 'dyn': do_dyn}[a](pool) for a in sys.argv[1:] or ('dyn', 'fire', 'relax')]
