#!/usr/bin/env python3
"""Hard/soft splitting of the contact potential in projective dynamics (IMEX): how large an outer step H does each split allow?
Potential = FireCore Forces.h:getSR_x2_smooth (harmonic for r<Rc, concave parabola Rc<r<Rc2), plus compact-exp Morse (theory doc 4.3, n=8).
Outer: y = x + c v H + F_soft(x) H^2/m ;  inner: Jacobi projective iterations on m/2H^2 |x-y|^2 + U_hard ;  v=(x'-x)/H.
All variants of one potential have the SAME total U, hence the same minima; only the hard/soft assignment differs. CPU f64, no GPU.
  python3 scripts/study_contact_split.py      [q20|q41|cexp|tail] -> stdout + debug/study_contact_split/*.tsv ; used in notes/designs/2026-12-22_rigid_atom_gpu_gaps_and_proposals.md"""
import os, sys, numpy as np
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'debug', 'study_contact_split'); os.makedirs(OUT, exist_ok=True)
R0, E0, BETA, M = 3.4, 1.0, 1.7, 1.0      # vdW-like contact; energies in units of well depth
K0 = 2 * E0 * BETA**2                     # Morse curvature at the minimum; H is reported as H*sqrt(K0/M)
def quad(d1):                             # choose Rc=R0+d1; Rc2 from the requirement U''(R0)=K0 : d1*(d1+d2)=1/beta^2
    d2 = 1 / BETA**2 / d1 - d1; return R0 + d1, R0 + d1 + d2, K0, K0 * d1 / d2   # Rc, Rc2, k1, |k2|
def Fquad(r, p): Rc, Rc2, k1, k2 = p; return np.where(r < Rc, -k1 * (r - R0), np.where(r < Rc2, k2 * (r - Rc2), 0.))   # radial force -dU/dr
def Fcexp(r, part='all'):
    u = np.maximum(0, 1 - BETA / 8 * (r - R0)); y = u**8; dy = -BETA * u**7; frep = -2 * E0 * y * dy; fatt = 2 * E0 * dy
    return {'all': frep + fatt, 'rep': frep, 'att': fatt}[part]
# split = (F_total, F_hard, k_hard, rest length, active range of the hard constraint)
def splits(d1):
    p = quad(d1); Rc, Rc2, k1, k2 = p; tot = lambda r: Fquad(r, p)
    return [('explicit (no split)', tot, lambda r: 0 * r, 0., R0, 0.),
            ('A two-sided harmonic r<Rc', tot, lambda r: np.where(r < Rc, -k1 * (r - R0), 0.), k1, R0, Rc),          # original idea, literally
            ('B one-sided, rest=Rc', tot, lambda r: np.where(r < Rc, -k1 * (r - Rc), 0.), k1, Rc, Rc),               # same U; residual force inside is the constant -k1*d1
            ('C one-sided, rest=R0', tot, lambda r: np.where(r < R0, -k1 * (r - R0), 0.), k1, R0, R0)]               # pure repulsion hard
# Dissociative tails (2026-12): harmonic k1 for r<R1=R0+d1 (hard), polynomial in t=(r-R1)/L, L=Rc2-R1, to U=0 at Rc2 (soft). U1=U(R1), S=U'(R1)=K0*d1. All coefficients are fixed per pair, nothing is fitted at run time.
#   order 3 (C1): U=(1-t)^2 (U1+t*B), B=2U1+L*S ; B=0 (L=2|U1|/S) is exactly getSR_x2_smooth; no barrier for L<=3|U1|/S
#   order 4 (C1 at R1, C2 at Rc2): U=(1-t)^3 (U1+t*B), B=3U1+L*S ; no barrier for L<=4|U1|/S
#   order 5 (C2): U=(1-t)^3 (U1+a1*t+a2*t^2), U''=K0 at R1 and 0 at Rc2
def tail(d1, L, order):                   # returns F(r) = -dU/dr of the whole potential, U(r), and the barrier height (max U for r>R0)
    U1, S = -E0 + .5 * K0 * d1**2, K0 * d1; c = np.array([U1, 2 * U1 + L * S]) if order == 3 else np.array([U1, 3 * U1 + L * S]) if order == 4 else np.array([U1, L * S + 3 * U1, .5 * K0 * L**2 + 3 * L * S + 6 * U1])
    P = np.polynomial.Polynomial(c) * np.polynomial.Polynomial([1, -1])**(2 if order == 3 else 3); dP = P.deriv()
    U = lambda r: np.where(r < R0 + d1, -E0 + .5 * K0 * (r - R0)**2, np.where(r < R0 + d1 + L, P((r - R0 - d1) / L), 0.))
    F = lambda r: np.where(r < R0 + d1, -K0 * (r - R0), np.where(r < R0 + d1 + L, -dP((r - R0 - d1) / L) / L, 0.))
    r = np.linspace(R0 + 1e-6, R0 + d1 + L, 4001); return F, U, F(r).max(), U(r).max()
def splits_tail():
    out = []; morse = lambda r: E0 * ((1 - np.exp(-BETA * (r - R0)))**2 - 1); rr = np.linspace(R0 - .2, R0 + 4, 2000)
    print('\n   tail shapes (C1 cubic / C2 quintic): Lrel=L*S/|U1|; repulsive barrier must be 0; rms difference to Morse on R0-0.2..R0+4')
    for d1 in (.20, .30, np.log(2) / BETA):
        U1, S = -E0 + .5 * K0 * d1**2, K0 * d1
        for order, rels in ((3, (1.7, 2., 2.5, 3.)), (4, (2.5, 3., 3.5, 4.)), (5, (2., 2.5, 3., 3.5, 4.))):
            for rel in rels:
                L = rel * abs(U1) / S; F, U, fb, ub = tail(d1, L, order); rh = np.linspace(R0 + d1 + 1e-4, R0 + d1 + L, 4001); ks = np.abs(np.diff(F(rh)) / np.diff(rh)).max() / K0; ok = fb < 1e-6
                print(f'   d1={d1:.2f} order {order} Lrel={rel:.1f} Rc2-R0={d1+L:.2f} A  max|Us"|/K0={ks:.2f}  rms-Morse={np.sqrt(np.mean((U(rr)-morse(rr))**2)):.3f}  {"ok" if ok else f"BARRIER F={fb:.3f}"}')
                if ok: out.append((f'd1={d1:.2f} { {3:"C1",4:"C1/C2",5:"C2"}[order]} Lrel={rel:.1f} Rc2=R0+{d1+L:.2f}', F, (lambda d1: lambda r: np.where(r < R0 + d1, -K0 * (r - R0), 0.))(d1), K0, R0, R0 + d1))
    return out
def splits_cexp(ks):
    out = [('explicit (no split)', Fcexp, lambda r: 0 * r, 0., R0, 0.)]
    for k, Rh in ks: out.append((f'surrogate k={k:.1f}K0 Rh=R0+{Rh-R0:.2f}', Fcexp, (lambda k, Rh: lambda r: np.where(r < Rh, -k * K0 * (r - Rh), 0.))(k, Rh), k * K0, Rh, Rh))
    for k, d1 in ((1., .2), (1., np.log(2) / BETA), (2., .2), (2., np.log(2) / BETA)):   # two-sided (split A) surrogate: rest=R0, active r<R0+d1; residual = Morse - harmonic, explicit
        out.append((f'two-sided k={k:.0f}K0 Rc=R0+{d1:.2f}', Fcexp, (lambda k, Rc: lambda r: np.where(r < Rc, -k * K0 * (r - R0), 0.))(k, R0 + d1), k * K0, R0, R0 + d1))
    ksec = lambda r: np.where(np.abs(r - R0) < 1e-4, K0, -Fcexp(r) / np.where(np.abs(r - R0) < 1e-4, 1., r - R0))   # secant stiffness of the true Morse, re-evaluated every inner iteration
    for d1 in (.2, np.log(2) / BETA): out.append((f'D secant k(r), Rc=R0+{d1:.2f}', Fcexp, (lambda Rc: lambda r: np.where(r < Rc, Fcexp(r), 0.))(R0 + d1), ksec, R0, R0 + d1))
    return out
def geom(x): d = x[:, :, None] - x[:, None]; return d, np.sqrt((d**2).sum(-1)) + np.eye(x.shape[1]) * 1e9
def pairF(d, r, f): return ((f(r) / r)[..., None] * d).sum(2)
def bound(x):                             # evaporated clusters have F=0 too; accept only if every atom keeps >=3 neighbors in contact
    return ((geom(x)[1] < R0 + .6).sum(2) >= 3).all(1)
def relax(X, s, H, ninner=8, nmax=600, cv=.9, tol=1e-2):   # batch of clusters; returns outer steps to max|F|<tol, or -1
    _, Ft, Fh, k, rest, ract = s; x = X.copy(); v = 0 * x; res = np.full(len(x), -1); live = np.arange(len(x)); a = M / H**2
    for it in range(nmax):
        d, r = geom(x); F = pairF(d, r, Ft); fm = np.abs(F).max((1, 2)); dead = ~(fm < 1e4); done = (fm < tol) & bound(x); res[live[done]] = it; gone = (fm < tol) & ~done; keep = ~(dead | done | gone)
        if not keep.any(): break
        x, v, live = x[keep], v[keep], live[keep]; d, r = d[keep], r[keep]
        y = x + cv * v * H + pairF(d, r, lambda r: Ft(r) - Fh(r)) / a; p = x + cv * v * H   # start inner loop from x (NOT y): then x is an exact fixed point for any number of inner iterations
        hard = callable(k) or k > 0
        if not hard: p = y
        act0 = r < ract                   # active set at the start of the outer step (FREEZE=1 keeps it for the whole inner loop)
        for _ in range(ninner if hard else 0):
            d, r = geom(p); w = np.where(act0 if FREEZE else r < ract, k(np.minimum(r, ract)) if callable(k) else k, 0.); p = (a * y + (w[..., None] * (p[:, None] + d * (rest / r)[..., None])).sum(2)) / (a + w.sum(2))[..., None]
        if RESPA and hard:                # impulse r-RESPA: soft kick once per outer step, hard force in ninner explicit substeps; all forces equal and opposite -> P, L exact
            d, r = geom(x); h = H / ninner; p = x; v = cv * v + pairF(d, r, lambda r: Ft(r) - Fh(r)) / M * H
            for _ in range(ninner): d, r = geom(p); v = v + pairF(d, r, Fh) / M * h; p = p + v * h
            x = p; continue
        v = (p - x) / H; x = p
    return res
def starts(nst=6, seed=0):                # compact clusters of 20 atoms, near-contact lattice + 0.25 A noise
    rng = np.random.default_rng(seed); g = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3) if (i + j + k) % 2 == 0]) * R0 / np.sqrt(2)
    out = []
    for _ in range(nst): c = g[np.argsort(np.linalg.norm(g - rng.normal(0, .8, 3), axis=1))[:20]]; out.append(c + rng.normal(0, .25, c.shape))
    return np.array(out)
def curv(s, lo=R0 - .35, hi=R0 + 2.5):    # max |U''| (radial) of the soft part, force jump of the hard part
    r = np.linspace(lo, hi, 20001); fs = s[1](r) - s[2](r); g = np.abs(np.diff(fs) / np.diff(r)); jump = np.abs(np.diff(s[2](r))).max(); return np.sort(g)[-3] / K0, jump if jump > .02 else 0.
Hs = np.array([.3, .45, .6, .8, 1.2, 1.8, 2.7])
NIN = int(os.environ.get('NINNER', 8)); FREEZE = int(os.environ.get('FREEZE', 0)); RESPA = int(os.environ.get('RESPA', 0))   # RESPA=1: inner loop = explicit substeps of the hard force instead of the implicit Jacobi solve
def run(title, fname, S, X):
    print(f'\n== {title}, {NIN} inner iterations{", frozen active set" if FREEZE else ""}{", RESPA (explicit substeps)" if RESPA else ""}\n   converged/{len(X)} (median outer steps) for H*w0 ='); head = ['split', "max|Us''|/K0", 'hard force jump'] + [str(h) for h in Hs]; rows = []
    for s in S:
        c, j = curv(s); r = [s[0], f'{c:.2f}', f'{j:.2f}']
        for h in Hs: n = relax(X, s, h / np.sqrt(K0 / M), NIN); ok = n[n >= 0]; r.append(f'{len(ok)} ({int(np.median(ok))})' if len(ok) else '-')
        rows.append(r)
    w = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    for r in [head] + rows: print('  '.join(c.ljust(w[i]) for i, c in enumerate(r)), flush=True)
    with open(os.path.join(OUT, f'ni{NIN}_' + ('frz_' if FREEZE else '') + ('respa_' if RESPA else '') + fname), 'w') as f: [f.write('\t'.join(r) + '\n') for r in [head] + rows]
if __name__ == '__main__':
    X = starts(); print('getSR_x2_smooth with U\'\'(R0)=K0: k2/k1 = d1/d2')
    for d1 in (.10, .20, .30, np.log(2) / BETA): p = quad(d1); print(f'  d1={d1:.3f}  Rc2-R0={p[1]-R0:.2f} A  |k2|/k1={p[3]/p[2]:.2f}' + ('   <- Rc at Morse inflection point' if d1 > .4 else ''))
    jobs = {'q20': lambda: run('quadratic well, d1=0.20', 'quad_d020.tsv', splits(.20), X), 'q41': lambda: run('quadratic well, d1=0.41 (Rc = Morse inflection)', 'quad_d041.tsv', splits(np.log(2) / BETA), X),
            'cexp': lambda: run('compact-exp Morse n=8, one-sided harmonic surrogate, residual explicit', 'cexp.tsv', splits_cexp([(1., R0 + .2), (2., R0 + .2)]), X),
            'tail': lambda: run('harmonic + C1/C2 dissociative polynomial tail, two-sided split (A)', 'tail.tsv', splits_tail(), X)}
    for n in sys.argv[1:] or jobs: jobs[n]()
