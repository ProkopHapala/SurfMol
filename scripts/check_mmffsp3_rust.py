"""Rust MMFFsp3 (crates/libs/molff/src/mmffsp3.rs) against ref_mmff of bench_replica_md.py, which was checked against FireCore. Build first: cargo build --release -p molff --example mmffsp3_eval"""
import os, subprocess, sys
import numpy as np
from bench_replica_md import System, ref_mmff
EXE = os.path.join(os.environ.get('CARGO_TARGET_DIR', os.path.expanduser('~/.cargo-target-shared')), 'release', 'examples', 'mmffsp3_eval'); rg = np.random.default_rng(1); bad = 0
for name in ('xylitol', 'GC_pair', 'C16H34', 'pentacene_x2'):
    s = System(name, model='mmff'); s.mmff()
    for noise in (.02, .1):
        x = s.X + rg.normal(0, noise, s.X.shape); n = s.pi0 + rg.normal(0, .3, s.pi0.shape); n /= np.linalg.norm(n, axis=1)[:, None]; F, G, E = ref_mmff(s, x, n); I, J = np.nonzero(np.triu(s.A))
        inp = f'{s.n} {s.nn}\n' + ''.join(f'{e} {a[0]!r} {a[1]!r} {a[2]!r}\n'.replace('np.float64(', '').replace(')', '') for e, a in zip(s.el, x)) + f'{len(I)}\n' + ''.join(f'{i} {j}\n' for i, j in zip(I, J)) + ''.join(' '.join(repr(float(c)) for c in v) + '\n' for v in n)
        L = [np.array(l.split(), float) for l in subprocess.run([EXE], input=inp, capture_output=True, text=True, check=True).stdout.splitlines()]; e = L[0]; f = np.array(L[1:1+s.n]); g = np.zeros_like(G)
        for l in L[1+s.n:]: g[int(l[0])] = l[1:]
        d = np.abs(e - E).max(), np.abs(f - F).max(), np.abs(g - G).max(); bad += max(d) > 1e-9; print(f'{name:14s} noise {noise}: E {E.round(4)} max|dE| {d[0]:.1e} max|dF| {d[1]:.1e} max|dG| {d[2]:.1e} (max|F| {np.abs(F).max():.1f}, |G| {np.abs(G).max():.1f})', flush=True)
sys.exit(f'{bad} cases differ' if bad else 0)
