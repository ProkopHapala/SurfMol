#!/usr/bin/env python3
"""Audit of the GPU rigid-atom (RRsp3) kernels: correctness on analytic cases, rotation-solver accuracy/cost, AABB broad phase, f32 precision.
Calls the REAL kernels of opencl/RRsp3.cl plus isolated candidate solvers of opencl/rot_solvers.cl. Orchestration only, all reference math in f64 numpy.
  python3 scripts/bench_raff_gpu.py kernels|solvers|broad|precision|all      (needs pyopencl; NVIDIA GPU required, no silent CPU fallback)
Tables go to stdout and debug/bench_raff_gpu/*.tsv ; interpretation in doc/topical_audit/rigid_atom_gpu.md"""
import os, sys, time, warnings
import numpy as np, pyopencl as cl
warnings.filterwarnings('ignore', category=cl.RepeatedKernelRetrieval)  # only host-side cost; timings below are GPU event timings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, 'debug', 'bench_raff_gpu'); os.makedirs(OUT, exist_ok=True)
src  = lambda n: open(os.path.join(ROOT, 'opencl', n)).read()
dev  = next((d for p in cl.get_platforms() for d in p.get_devices() if 'NVIDIA' in d.vendor), None)
assert dev is not None, "bench_raff_gpu: no NVIDIA OpenCL device; timings on other devices would be misleading"
ctx = cl.Context([dev]); q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE); mf = cl.mem_flags
buf = lambda a: cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))
def get(b, shape, dt=np.float32): a = np.empty(shape, dt); cl.enqueue_copy(q, a, b); return a
def build(s, **d): return cl.Program(ctx, s).build([f'-D {k}={v}' for k, v in d.items()])
def tmin(f, n=5):  # min GPU time [s] over n launches, first one discarded
    ts = []
    for i in range(n + 1): e = f(); e.wait(); ts.append((e.profile.end - e.profile.start) * 1e-9)
    return min(ts[1:])
def table(name, head, rows):
    w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    print(f'\n== {name}'); [print('  '.join(str(c).ljust(w[i]) for i, c in enumerate(r))) for r in [head] + rows]; sys.stdout.flush()
    with open(os.path.join(OUT, name.split()[0] + '.tsv'), 'w') as f: [f.write('\t'.join(map(str, r)) + '\n') for r in [head] + rows]

# ---------------- reference math (f64)
def rv2R(v):
    v = np.asarray(v, float); t = np.linalg.norm(v, axis=-1)[..., None, None]; K = np.zeros(v.shape[:-1] + (3, 3)); x, y, z = v[..., 0], v[..., 1], v[..., 2]
    K[..., 0, 1] = -z; K[..., 0, 2] = y; K[..., 1, 0] = z; K[..., 1, 2] = -x; K[..., 2, 0] = -y; K[..., 2, 1] = x
    t = np.maximum(t, 1e-100); return np.eye(3) + np.sin(t) / t * K + (1 - np.cos(t)) / t**2 * (K @ K)
def rv2q(v): t = np.linalg.norm(v, axis=-1, keepdims=True); return np.concatenate([v * np.sinc(t / 2 / np.pi) / 2, np.cos(t / 2)], -1)
def q2R(p):
    p = np.asarray(p, float); p = p / np.linalg.norm(p, axis=-1, keepdims=True); x, y, z, w = np.moveaxis(p, -1, 0)
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(p.shape[:-1] + (3, 3))
def wahba(P, D, w):  # R* by SVD with proper-rotation constraint
    U, s, Vt = np.linalg.svd(np.einsum('...k,...ka,...kb->...ab', w, D, P)); d = np.sign(np.linalg.det(U @ Vt)); U[..., :, 2] *= d[..., None]; return U @ Vt
t3 = 1 / np.sqrt(3); a2 = np.radians(104.5) / 2
GEOM = {'sp3(4)': np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]) * t3 * 1.5, 'sp2(3)': np.array([[1,0,0],[-.5,3**.5/2,0],[-.5,-3**.5/2,0],[0,0,0]]) * 1.4,
        'bent(2)': np.array([[np.cos(a2),np.sin(a2),0],[np.cos(a2),-np.sin(a2),0],[0,0,0],[0,0,0]]) * 1.2, 'sp(2)': np.array([[1.2,0,0],[-1.4,0,0],[0,0,0],[0,0,0]])}
NP = {'sp3(4)': 4, 'sp2(3)': 3, 'bent(2)': 2, 'sp(2)': 2}

# ---------------- 1. real kernels: rigidly rotate the neighbors by known theta around a generic axis; every massless kernel must return exactly that rotation
def kernels():
    GS = 32; pr = build(src('RRsp3.cl'), GROUP_SIZE=GS, MAX_GHOSTS=8); rows = []; rng = np.random.default_rng(1)
    axis = np.array([.3, -.5, .81]); axis /= np.linalg.norm(axis)
    for g, P in GEOM.items():
        n = NP[g]
        for th in (0.1, 0.5):
            R = rv2R(axis * th); pos = np.full((GS, 4), 0, np.float32); pos[:n+1, 3] = 1 / 12.; pos[1:n+1, :3] = P[:n] @ R.T
            quat = np.zeros((GS, 4), np.float32); quat[:, 3] = 1; nb = np.full((GS, 4), -1, np.int32); nb[0, :n] = np.arange(1, n+1)
            port = np.zeros((4, 4), np.float32); port[:, :3] = P; K = np.zeros(4, np.float32); K[:n] = 200
            B = [buf(x) for x in (pos, quat, np.ones(GS, np.float32), nb, np.zeros(8, np.int32), np.zeros(1, np.int32), port, K)]
            dn, dr, dg, qo = (buf(np.zeros((GS, 4), np.float32)) for _ in range(4)); I = np.int32; F = np.float32
            def tip_err(name):
                d = get(dr, (GS, 4))[0, :3].astype(float); Rk = rv2R(2 * np.arcsin(np.clip(np.linalg.norm(d) / 2, 0, 1)) * d / max(np.linalg.norm(d), 1e-30)) # invert quat_delta_rotvec = 2 sin(t/2) n
                return np.linalg.norm(P[:n] @ Rk.T - P[:n] @ R.T, axis=1).max()
            r = [g, th, f'{np.linalg.norm(P[:n] @ R.T - P[:n], axis=1).max():.3f}']
            k = pr.compute_ports_cluster_rigid_shapematch; k(q, (GS,), (GS,), *B, dn, dr, dg, I(GS), I(1), F(.1), I(0)).wait(); r.append(f'{tip_err("sm"):.2e}')
            k = pr.compute_optimal_rotation_eigen; k(q, (GS,), (GS,), *B, dr, qo, I(GS), I(1), F(.1)).wait(); r.append(f'{tip_err("eig"):.2e}')
            k = pr.compute_ports_cluster_rigid_substep_optimized; k(q, (GS,), (GS,), *B, dn, dr, dg, I(GS), I(1), F(.1), I(0), I(5), F(0), F(0)).wait(); r.append(f'{tip_err("sub"):.2e}')
            rows.append(r)
    table('kernels  max port-tip error [A] vs exact rotation (single node, q0=identity)', ['atom', 'theta[rad]', 'before', 'Shapematch', 'Eigen', 'Substep(5)'], rows)

# ---------------- 2. isolated solvers: accuracy for warm / large / cold starts + cost
SOLV = [('rot_polar_current', 4), ('rot_power_current', 4), ('rot_newton_current', 5), ('rot_newton_current', 2), ('rot_polar_fixed', 4), ('rot_polar_fixed', 8), ('rot_power_shifted', 4), ('rot_power_shifted', 16),
        ('rot_mueller', 2), ('rot_mueller', 8), ('rot_newton_so3', 1), ('rot_newton_so3', 2), ('rot_newton_so3', 3), ('rot_newton_so3', 6), ('rot_foam', 5), ('rot_foam', 10), ('rot_jacobi4', 3), ('rot_jacobi4', 4)]
def solvers(N=1 << 16, NREP=32):
    rng = np.random.default_rng(2); n4 = N // 4; S = src('RRsp3.cl') + src('rot_solvers.cl'); P = np.zeros((N, 4, 4), np.float32); names = list(GEOM); rnd = rng.normal(size=(N, 3)); rnd /= np.linalg.norm(rnd, axis=1)[:, None]
    for i, g in enumerate(names): P[i*n4:(i+1)*n4, :, :3] = GEOM[g]; P[i*n4:(i+1)*n4, :NP[g], 3] = 200.
    P64 = P[..., :3].astype(float); w = P[..., 3].astype(float); Rt = rv2R(rnd * rng.uniform(0, np.pi, (N, 1)))
    D = np.zeros_like(P); D[..., :3] = np.einsum('nab,nkb->nka', Rt, P64) + rng.normal(0, .05, (N, 4, 3)) * (w > 0)[..., None]
    Rs = wahba(P64, D[..., :3].astype(float), w); tref = np.einsum('nab,nkb->nka', Rs, P64)
    qs = np.empty((N, 4)) ; m = Rs; # reference quaternion from R*
    K = np.empty((N, 4, 4)); T = np.trace(m, axis1=1, axis2=2)
    for a in range(3):
        for b in range(3): K[:, a, b] = m[:, a, b] + m[:, b, a] - (a == b) * T
    K[:, 3, 3] = T; K[:, 0, 3] = K[:, 3, 0] = m[:, 2, 1] - m[:, 1, 2]; K[:, 1, 3] = K[:, 3, 1] = m[:, 0, 2] - m[:, 2, 0]; K[:, 2, 3] = K[:, 3, 2] = m[:, 1, 0] - m[:, 0, 1]
    qs = np.linalg.eigh(K)[1][:, :, 3]
    ax = rng.normal(size=(N, 3)); ax /= np.linalg.norm(ax, axis=1)[:, None]
    def qm(a, b): x1, y1, z1, w1 = a.T; x2, y2, z2, w2 = b.T; return np.stack([w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2, w1*w2-x1*x2-y1*y2-z1*z2], 1)
    starts = {'warm .05': qm(rv2q(ax * .05), qs), 'far 1.0': qm(rv2q(ax * 1.), qs), 'cold': rng.normal(size=(N, 4))}; starts['cold'] /= np.linalg.norm(starts['cold'], axis=1)[:, None]
    bP, bD, bo = buf(P), buf(D), buf(np.zeros((N, 4), np.float32)); bq = {k: buf(v.astype(np.float32)) for k, v in starts.items()}
    pr = build(S, SOLVER='rot_null', NITER=1, NREP=NREP); t0 = tmin(lambda: pr.bench_rot(q, (N,), (32,), bP, bD, bq['warm .05'], bo)); rows = []
    for s, ni in SOLV:
        p1 = build(S, SOLVER=s, NITER=ni, NREP=1); r = [f'{s[4:]}', ni]
        for sn in starts:
            p1.bench_rot(q, (N,), (32,), bP, bD, bq[sn], bo).wait(); o = get(bo, (N, 4)).astype(float); bad = ~np.isfinite(o).all(1); o[bad] = [0, 0, 0, 1]
            e = np.linalg.norm(np.einsum('nab,nkb->nka', q2R(o), P64) - tref, axis=2).max(1); e[bad] = np.inf; e = e.reshape(4, n4)
            r += [' '.join(f'{x:.0e}' for x in np.quantile(e, .99, axis=1, method='lower'))]
        pt = build(S, SOLVER=s, NITER=ni, NREP=NREP); t = tmin(lambda: pt.bench_rot(q, (N,), (32,), bP, bD, bq['warm .05'], bo)); r.insert(2, f'{(t - t0) / (N * NREP) * 1e9:.3f}'); rows.append(r)
    table(f'solvers  99th percentile port-tip error [A] for ({" ".join(names)}); targets = random rotation + 0.05 A noise; cost net of loop overhead', ['solver', 'iter', 'ns/solve', 'warm start 0.05 rad', 'start 1 rad off', 'random start'], rows)

# ---------------- 3. AABB broad phase with xylitol packed on lattices
def load_xyl():
    L = open(os.path.join(ROOT, 'data', 'xyz', 'xylitol.xyz')).read().split('\n'); n = int(L[0]); T = [l.split() for l in L[2:2+n]]; el = [t[0] for t in T]; X = np.array([[float(c) for c in t[1:4]] for t in T])
    rc = {'H': .31, 'C': .76, 'O': .66}; d = np.linalg.norm(X[:, None] - X[None], axis=2); r = np.array([rc[e] for e in el]); A = (d < 1.25 * (r[:, None] + r[None])) & (d > .1)
    o = np.argsort(A.sum(1) <= 1, kind='stable'); return [el[i] for i in o], X[o] - X.mean(0), A[np.ix_(o, o)]
RV = {'H': 1.2, 'C': 1.7, 'O': 1.52}
def broad():
    el, X, A = load_xyl(); n = len(el); GS = 32; MG = 256; rad = np.array([RV[e] for e in el]); nn = int((A.sum(1) > 1).sum()); A2 = (A.astype(int) @ A.astype(int) > 0) & ~A & ~np.eye(n, dtype=bool)
    nsec = A2.sum(1); d = np.linalg.norm(X[:, None] - X[None], axis=2); ov = d < rad[:, None] + rad[None]; lost = sum(max(0, c - 4) for c in nsec)
    print(f'\n== exclusions  xylitol: {n} atoms, {nn} nodes; second neighbors per atom {nsec.min()}..{nsec.max()}, excl2 holds 4 -> {int((nsec > 4).sum())}/{n} atoms truncated, {lost}/{nsec.sum()} directed 1-3 exclusions lost; '
          f'1-3 pairs overlapping at vdW radii {int((ov & A2).sum()) // 2}/{int(A2.sum()) // 2}; 1-4+ pairs overlapping {int((ov & ~A & ~A2 & ~np.eye(n, dtype=bool)).sum()) // 2}')
    pr = build(src('RRsp3.cl'), GROUP_SIZE=GS, MAX_GHOSTS=MG); rng = np.random.default_rng(3); rows = []; I = np.int32; F = np.float32
    ex = np.array([(list(np.flatnonzero(A[i])) + [-1]*4)[:4] for i in range(n)] + [[-1]*4]*(GS-n), np.int32); ex2 = np.array([(list(np.flatnonzero(A2[i])) + [-1]*4)[:4] for i in range(n)] + [[-1]*4]*(GS-n), np.int32)
    port = np.zeros((nn, 4, 4), np.float32); K = np.zeros((nn, 4), np.float32); bk = np.full((GS, 4), -1, np.int32); nbk = np.zeros(GS, int)
    for i in range(nn):
        for k, j in enumerate(ex[i]):
            if j >= 0: port[i, k, :3] = X[j] - X[i]; K[i, k] = 200; bk[j, nbk[j]] = i*4+k; nbk[j] += 1
    for dim, m in (('2D', 8), ('2D', 32), ('2D', 64), ('3D', 8), ('3D', 16)):
        ng = m**2 if dim == '2D' else m**3; N = ng * GS; a = 8.5; ij = np.stack(np.meshgrid(*[np.arange(m)] * (2 if dim == '2D' else 3), indexing='ij'), -1).reshape(ng, -1); c = np.zeros((ng, 3)); c[:, :ij.shape[1]] = ij * a
        R = rv2R(rng.normal(size=(ng, 3)) * (np.array([0, 0, 1.]) if dim == '2D' else 1.)); u = np.linalg.svd(X)[2]; Xp = X @ u.T  # flat orientation: longest axis x, thinnest z
        pos = np.full((ng, GS, 4), np.nan, np.float32); pos[..., 3] = 0; pos[:, :n, :3] = np.einsum('gab,kb->gka', R, Xp) + c[:, None]; pos[:, :n, 3] = 1 / 12.; r = np.zeros((ng, GS), np.float32); r[:, :n] = rad
        off = lambda t, s: np.where(t[None] >= 0, t[None] + np.arange(ng)[:, None, None] * s, -1).astype(np.int32)
        bp, br, b0, b1 = buf(pos), buf(r), buf(np.zeros((ng, 4), np.float32)), buf(np.zeros((ng, 4), np.float32)); gi, gc = buf(np.zeros(ng * MG, np.int32)), buf(np.zeros(ng, np.int32)); nb, e1, e2 = buf(off(ex, GS)), buf(off(ex, GS)), buf(off(ex2, GS))
        nl, l1, l2 = (buf(np.zeros((N, 4), np.int32)) for _ in range(3)); qt = np.zeros((N, 4), np.float32); qt[:, 3] = 1; bq = buf(qt); dc, dm, dq = (buf(np.zeros((N, 4), np.float32)) for _ in range(3)); dn, dr = (buf(np.zeros((ng*nn, 4), np.float32)) for _ in range(2)); dg, tp = (buf(np.zeros((ng*nn*4, 4), np.float32)) for _ in range(2))
        pl, kf, bs, fx = buf(np.tile(port, (ng, 1, 1))), buf(np.tile(K, (ng, 1))), buf(off(bk, nn*4)), buf(np.zeros(N, np.int32)); loc = cl.LocalMemory(16 * GS); g, l = (N,), (GS,); mg = .5; res = {}
        tb = tmin(lambda: pr.update_bboxes_rigid(q, g, l, bp, br, b0, b1, loc, loc, I(N)))
        for nm, rr in (('now', 2 * rad.max() + mg), ('tight', rad.max() + mg), ('tight0', rad.max())):  # the box already contains +r_i, so r_j(+skin) is sufficient
            tt = tmin(lambda: pr.build_local_topology_rigid(q, g, l, bp, b0, b1, nb, e1, e2, gi, gc, nl, l1, l2, I(N), I(ng), F(rr**2), F(mg)), 3)
            tc = tmin(lambda: pr.compute_collision_cluster_rigid(q, g, l, bp, br, l1, l2, gi, gc, dc, I(N), F(1))); res[nm] = (tt, tc, get(gc, ng, np.int32), get(dc, (N, 4)))
        dev_ = np.abs(res['now'][3] - res['tight'][3]).max(); dev0 = np.abs(res['now'][3] - res['tight0'][3]).max()
        W = pos.reshape(-1, 4).astype(float); real = W[:, 3] > 0; Wx = W[real, :3]; Wr = r.reshape(-1)[real].astype(float); ncon = 0; eref = 0.  # independent f64 all-pairs reference on 8 sampled groups
        for ig in rng.choice(ng, 8, replace=False):
            dd = W[ig*GS:ig*GS+n, None, :3] - Wx[None]; L = np.linalg.norm(dd, axis=2); rs = rad[:, None] + Wr[None]; hit = (L < rs) & (L > 1e-8); own = slice(ig*n, ig*n+n); inter = hit.copy(); inter[:, own] = False; ncon += inter.sum()
            for i in range(n): hit[i, [ig*n + j for j in list(ex[i]) + list(ex2[i]) if j >= 0]] = False
            eref = max(eref, np.abs(((hit * .25 * (rs - L) / np.maximum(L, 1e-9))[..., None] * dd).sum(1) - res['tight'][3][ig*GS:ig*GS+n, :3]).max())
        tpn = tmin(lambda: pr.compute_ports_cluster_rigid(q, g, l, bp, bq, br, nl, gi, gc, pl, kf, dn, dr, dg, I(N), I(nn), F(.1), I(0), F(1)))
        ta = tmin(lambda: pr.apply_corrections_rigid_ports(q, g, l, I(N), I(nn), bp, bq, fx, bs, dn, dr, dg, dc, dm, dq, F(0), F(0), I(0), pl, tp)); us = lambda t: f'{t*1e6:.1f}'; G = res['now'][2]; Gt = res['tight'][2]
        rows.append([dim, ng, ng*n, us(tb), us(res['now'][0]), us(res['now'][1]), us(res['tight'][1]), us(tpn), us(ta), f'{G.mean():.0f}/{G.max()}', f'{Gt.mean():.0f}/{Gt.max()}', f'{(G > 128).mean()*100:.0f}%', f'{dev_:.1e}', f'{dev0:.1e}', f'{ncon/8:.1f}', f'{eref:.1e}'])
    table('broad  GPU time per kernel [us], xylitol lattice a=8.5 A, WG32, MAX_GHOSTS=256', ['dim', 'groups', 'atoms', 'bbox', 'topology', 'coll', 'coll(tight)', 'ports', 'apply', 'ghosts avg/max', 'tight avg/max', 'G>128', 'tight diff[A]', 'tight,no skin diff', 'real contacts/group', 'tight vs f64 ref'], rows)

# ---------------- 4. f32 precision: residual floor vs distance from origin, and cost of hi/lo and f64 pair loops
def precision():
    el, X, A = load_xyl(); n = len(el); GS = 32; nn = int((A.sum(1) > 1).sum()); pr = build(src('RRsp3.cl'), GROUP_SIZE=GS, MAX_GHOSTS=1); I = np.int32; F = np.float32; rows = []; rng = np.random.default_rng(4)
    nb = np.full((GS, 4), -1, np.int32); port = np.zeros((nn, 4, 4), np.float32); K = np.zeros((nn, 4), np.float32); bk = np.full((GS, 4), -1, np.int32); nbk = np.zeros(GS, int)
    for i in range(n): j = np.flatnonzero(A[i]); nb[i, :len(j)] = j
    for i in range(nn):
        for k, j in enumerate(nb[i]):
            if j >= 0: port[i, k, :3] = X[j] - X[i]; K[i, k] = 200; bk[j, nbk[j]] = i*4+k; nbk[j] += 1
    mass = np.array([{'H': 1., 'C': 12., 'O': 16.}[e] for e in el]); dX = rng.normal(0, .05, (n, 3))
    def Fmax(p, Q):  # f64 force residual of the port energy
        R = q2R(Q[:nn]); f = np.zeros((n, 3))
        for i in range(nn):
            for k, j in enumerate(nb[i]):
                if j >= 0: e = K[i, k] * (p[j] - p[i] - R[i] @ port[i, k, :3].astype(float)); f[i] += e; f[j] -= e
        return np.linalg.norm(f, axis=1).max()
    nbk_, nst = 10, 6000
    for shift in (0, 10, 100, 1000):
        pos = np.zeros((GS, 4), np.float32); pos[:n, :3] = X + dX + shift; pos[:n, 3] = 1 / mass; qt = np.zeros((GS, 4), np.float32); qt[:, 3] = 1; z = lambda m: buf(np.zeros((m, 4), np.float32))
        bp, bq, br, bn, gi, gc, pl, kf, bs, fx = map(buf, (pos, qt, np.zeros(GS, np.float32), nb, np.zeros(1, np.int32), np.zeros(1, np.int32), port, K, bk, np.zeros(GS, np.int32))); dn, dr, dg, dc, dm, dq, tp = z(nn), z(nn), z(nn*4), z(GS), z(GS), z(GS), z(nn*4)
        k1 = cl.Kernel(pr, 'compute_ports_cluster_rigid'); k1.set_args(bp, bq, br, bn, gi, gc, pl, kf, dn, dr, dg, I(GS), I(nn), F(.1), I(0), F(1)); k2 = cl.Kernel(pr, 'apply_corrections_rigid_ports'); k2.set_args(I(GS), I(nn), bp, bq, fx, bs, dn, dr, dg, dc, dm, dq, F(.5), F(.9), I(0), pl, tp)
        tr = []
        for it in range(nbk_):
            for _ in range(nst // nbk_): cl.enqueue_nd_range_kernel(q, k1, (GS,), (GS,)); cl.enqueue_nd_range_kernel(q, k2, (GS,), (GS,))
            tr.append(Fmax(get(bp, (GS, 4))[:n, :3].astype(float), get(bq, (GS, 4)).astype(float)))
        rows.append([shift, f'{np.spacing(np.float32(max(shift, 3))):.1e}', f'{200*np.spacing(np.float32(max(shift, 3))):.1e}'] + [f'{tr[i]:.1e}' for i in (0, 2, 5, 9)])
    table(f'precision  max|F| [K-units*A, K=200] of xylitol relaxed by the massfull kernel (beta=0.9), evaluated in f64, vs shift from origin', ['shift[A]', 'ulp(x)', 'K*ulp', f'step {nst//10}', f'{3*nst//10}', f'{6*nst//10}', f'{nst}'], rows)
    rows = []  # same molecule, all variants: noise 0.05 A, then 0/0.5 rad rigid rotation of the whole molecule with quaternions left at identity (exact solution has F=0)
    def Fadiab(p):  # max|F| with the exact optimal R (f64), so all variants are judged by the same energy min_R E(x,R)
        Q = np.zeros((nn, 3, 3)); f = np.zeros((n, 3))
        for i in range(nn):
            js = nb[i][nb[i] >= 0]; Q[i] = wahba(port[i, :len(js), :3].astype(float)[None], (p[js] - p[i])[None], K[i, :len(js)].astype(float)[None])[0]
            for k, j in enumerate(js): e = K[i, k] * (p[j] - p[i] - Q[i] @ port[i, k, :3].astype(float)); f[i] += e; f[j] -= e
        return np.linalg.norm(f, axis=1).max()
    for th in (0., .5):
        for vn in ('current', 'substep', 'shapematch', 'eigen'):
            pos = np.zeros((GS, 4), np.float32); pos[:n, :3] = (X + dX) @ rv2R(np.array([.3, -.5, .81]) * th).T; pos[:n, 3] = 1 / mass; qt = np.zeros((GS, 4), np.float32); qt[:, 3] = 1
            bp, bq = buf(pos), buf(qt); dn, dr, dg, dc, dm, dq, tp = z(nn), z(nn), z(nn*4), z(GS), z(GS), z(GS), z(nn*4); a = (bp, bq, br, bn, gi, gc, pl, kf); g = ((GS,), (GS,)); tr = [Fadiab(pos[:n, :3].astype(float))]
            for it in range(1, 2001):
                if   vn == 'current':    pr.compute_ports_cluster_rigid(q, *g, *a, dn, dr, dg, I(GS), I(nn), F(.1), I(0), F(1))
                elif vn == 'substep':    pr.compute_ports_cluster_rigid_substep_optimized(q, *g, *a, dn, dr, dg, I(GS), I(nn), F(.1), I(0), I(5), F(0), F(0))
                elif vn == 'shapematch': pr.compute_ports_cluster_rigid_shapematch(q, *g, *a, dn, dr, dg, I(GS), I(nn), F(.1), I(0))
                else:
                    if it == 1: pr.compute_tips(q, *g, I(GS), I(nn), bp, bq, pl, tp)
                    pr.compute_optimal_rotation_eigen(q, *g, *a, dr, dq, I(GS), I(nn), F(.1)); pr.compute_ports_cluster_rigid_eigen_tips(q, *g, bp, bn, gi, gc, kf, tp, dn, dg, I(GS), I(nn), F(.1))
                pr.apply_corrections_rigid_ports(q, *g, I(GS), I(nn), bp, bq, fx, bs, dn, dr, dg, dc, dm, dq, F(.5), F(0), I(vn != 'current'), pl, tp)
                if it in (100, 500, 2000): tr.append(Fadiab(get(bp, (GS, 4))[:n, :3].astype(float)))
            rows.append([vn, th] + [f'{t:.1e}' for t in tr])
        # diagnosis: exact R (SVD) with either recoil rule, Jacobi projective step (m/dt^2 + sum k), f64 numpy; same start
        own = [(i, k, int(j)) for i in range(nn) for k, j in enumerate(nb[i]) if j >= 0]; ii, kk, jj = np.array(own).T; pl_ = port[ii, kk, :3].astype(float); W4 = K.astype(float); X4 = np.maximum(nb[:nn], 0)
        for vn in ('exactR+central', 'exactR+offcenter'):
            p = ((X + dX) @ rv2R(np.array([.3, -.5, .81]) * th).T).copy(); tr = [Fadiab(p)]; Aii = mass / .1**2; np.add.at(Aii, ii, 200.); np.add.at(Aii, jj, 200.)
            for it in range(1, 2001):
                R = wahba(port[:, :, :3].astype(float), p[X4] - p[:nn, None], W4); e = p[jj] - p[ii] - np.einsum('nab,nb->na', R[ii], pl_)
                if 'central' in vn: u = p[jj] - p[ii]; u /= np.linalg.norm(u, axis=1)[:, None]; e = u * (e * u).sum(1)[:, None]
                f = np.zeros((n, 3)); np.add.at(f, ii, 200 * e); np.add.at(f, jj, -200 * e); p += f / Aii[:, None]
                if it in (100, 500, 2000): tr.append(Fadiab(p))
            rows.append([vn, th] + [f'{t:.1e}' for t in tr])
    table('relax  xylitol relaxation (relaxation=0.5, beta=0), max|F| of min_R E(x,R) in f64; exact answer 0', ['variant', 'pre-rotation[rad]', 'step 0', '100', '500', '2000'], rows)
    N = 1 << 16; NR = 16; S =src('RRsp3.cl') + src('rot_solvers.cl'); p2 = build(S, SOLVER='rot_null', NITER=1, NREP=NR, USE_F64=1); x = rng.uniform(0, 12, (N, 3)) + 1000; hi = np.zeros((N, 4), np.float32); lo = hi.copy(); hi[:, :3] = x; lo[:, :3] = x - hi[:, :3].astype(float); bh, bl, bo = buf(hi), buf(lo), buf(hi); rows = []
    xg = x.reshape(-1, 64, 3)[:64]; d = xg[:, None] - xg[:, :, None]; r2 = (d**2).sum(-1) + 1e-6; ref = (d * (1 - 3 / np.sqrt(r2))[..., None]).sum(2)
    p1 = build(S, SOLVER='rot_null', NITER=1, NREP=1, USE_F64=1)
    for nm in ('pair_f32', 'pair_hilo', 'pair_f64'):
        getattr(p1, nm)(q, (N,), (64,), bh, bl, bo).wait(); o = get(bo, (N, 4))[:64*64, :3].reshape(64, 64, 3); t = tmin(lambda: getattr(p2, nm)(q, (N,), (64,), bh, bl, bo), 3); rows.append([nm, f'{t/(N*64*NR)*1e12:.1f}', f'{np.abs(o - ref).max():.1e}'])
    table('pairprec  pair loop cost and max force error at 1000 A from origin', ['variant', 'ps/pair', 'max err'], rows)
    e = (rng.normal(0, 1, 200000) - .5).astype(np.float32); ex = e.astype(float).sum(); s = c = np.float32(0)
    ns = np.float32(0)
    for v in e: ns = ns + v; y = v - c; t = s + y; c = (t - s) - y; s = t
    print(f'\n== sums  total energy of 2e5 atoms, f32 abs error: naive {abs(float(ns)-ex):.1e}  Kahan {abs(float(s)-ex):.1e}  pairwise (tree reduction) {abs(float(e.sum())-ex):.1e}')

if __name__ == '__main__':
    what = sys.argv[1:] or ['all']; print(f'device: {dev.name}  driver {dev.driver_version}')
    for nm, f in (('kernels', kernels), ('solvers', solvers), ('broad', broad), ('precision', precision)):
        if nm in what or 'all' in what: t = time.time(); f(); print(f'[{nm}: {time.time()-t:.1f} s]', flush=True)
