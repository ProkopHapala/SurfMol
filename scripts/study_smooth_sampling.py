#!/usr/bin/env python3
"""Toy-model checks of notes/designs/2026-12-27_smoothed_sampling_stiff_dofs.md. No forcefield code is involved. About 45 s.
  python3 scripts/study_smooth_sampling.py     (reference output: debug/study_smooth_sampling/output.txt)
1) stationary variance of one harmonic mode for each integrator (Lyapunov equation, no sampling noise)
2) double well in q with a stiff coordinate s whose stiffness K(q) differs between the wells: population ratio. Two BAOAB runs are meant to be unstable (step above the limit).
3) classical and quantum free energy of a harmonic mode at 300 K"""
import numpy as np; np.seterr(over='ignore', invalid='ignore')   # the unstable runs overflow; they are detected and reported
from scipy.linalg import solve_discrete_lyapunov as lyap
np.set_printoptions(precision=4, suppress=True)
print('1) <x^2>k/kT;  a = h^2 w^2 (inertial, gamma h = g) or tau k (Brownian)')
def ie(a, g):   # implicit Euler Langevin, m=kT=h=1: v'(1+g+a) = v - a x + sqrt(2g) xi ; x' = x+v'
    D = 1+g+a; A = np.array([[1-a/D, 1/D], [-a/D, 1/D]]); b = np.array([1, 1])*np.sqrt(2*g)/D; return a*lyap(A, np.outer(b, b))[0, 0]
def baoab(a, g, al):  # BAOAB with mass M' = 1 + al*a, friction rate g
    M = 1+al*a; B = np.array([[1, 0], [-a/2/M, 1]]); Ah = np.array([[1, .5], [0, 1]]); c = np.exp(-g); O = np.diag([1, c]); n = np.array([0, np.sqrt((1-c*c)/M)]); L = B@Ah; T = L@O@Ah@B; b = L@n
    return a*lyap(T, np.outer(b, b))[0, 0] if np.abs(np.linalg.eigvals(T)).max() < 1 else np.nan
for a in (.01, .1, 1, 10, 100, 1000): print(f'  a={a:<6g} impl.Euler Langevin g=.01 {ie(a,.01):.4f} g=.1 {ie(a,.1):.4f} g=1 {ie(a,1):.4f} | implicit Brownian {2*a/((1+a)**2-1):.4f} formula 1/(1+a/2) {1/(1+a/2):.4f} | BAOAB M {baoab(a,.1,0):.4f}  M+h2K/4 {baoab(a,.1,.25):.4f}  M+h2K/2 {baoab(a,.1,.5):.4f}')
# 2) U = B (q^2-1)^2 + .5 K(q) s^2,  K = K0 exp(c q): exact P(right)/P(left) = exp(-c)-like
kT=1.; Bh=2.; K0=400.; c=1.5; rng=np.random.default_rng(0)
K=lambda q: K0*np.exp(c*q); gq=lambda q,s: 4*Bh*q*(q*q-1)+.5*c*K(q)*s*s
Q=np.linspace(-3,3,6001); ratio=lambda F: (lambda p: p[Q>0].sum()/p[Q<0].sum())(np.exp(-F/kT))
V=Bh*(Q*Q-1)**2; tau=.02
print(f'\n2) population right/left, tau K = {tau*K(-1):.1f} ... {tau*K(1):.1f}'); print(f'  exact                          {ratio(V+.5*kT*np.log(K(Q))):.4f}'); print(f'  energy only (stiff part at min) {ratio(V):.4f}'); print(f'  predicted for implicit Brownian {ratio(V+.5*kT*np.log(K(Q)/(1+tau*K(Q)/2))):.4f}')
N=20000; q=rng.choice([-1.,1.],N); s=np.zeros(N); R=[]; W=[]
for it in range(6000):
    y=q+np.sqrt(2*kT*tau)*rng.normal(size=N); z=s+np.sqrt(2*kT*tau)*rng.normal(size=N); q1=q.copy()      # implicit step: s eliminated, Newton in q
    for _ in range(12):
        D=1+tau*K(q1); s1=z/D; f=q1-y+tau*gq(q1,s1); J=1+tau*(4*Bh*(3*q1*q1-1)+.5*c*c*K(q1)*s1*s1)-(tau*c*K(q1)*s1)**2/D; q1-=np.clip(f/np.where(np.abs(J)>.2,J,.2),-.3,.3)
    q,s=q1,z/(1+tau*K(q1))
    if it>=1500: w=np.exp(-.5*np.log(1+tau*K(q)/2)); R.append((q>0).mean()); W.append(w[q>0].sum()/w[q<0].sum())
R=np.array(R).reshape(9,-1).mean(1); W=np.array(W).reshape(9,-1).mean(1); r=R/(1-R); print(f'  implicit Brownian, simulated    {r.mean():.4f} +- {r.std()/3:.4f}    max|f| {np.abs(f).max():.1e}'); print(f'  the same, reweighted by det(1+tau K/2)^-1/2  {W.mean():.4f} +- {W.std()/3:.4f}')
# BAOAB in 2D with constant diagonal M' = 1 + h^2 K(qref=0)/2
for al,h in ((0,.04),(.5,.1),(1.,.1)):
    M=1+al*h*h*np.array([0,K(1.) if al==1 else K(0.)]); x=np.stack([rng.choice([-1.,1.],N),np.zeros(N)]); v=rng.normal(size=(2,N))/np.sqrt(M)[:,None]; F=lambda x: -np.stack([gq(*x),K(x[0])*x[1]]); f=F(x); R=[]; S=[]; ce=np.exp(-1.*h)
    for it in range(int(1200/h**.5/2)):
        v+=h/2*f/M[:,None]; x=x+h/2*v; v=ce*v+np.sqrt((1-ce*ce)/M)[:,None]*rng.normal(size=(2,N)); x=x+h/2*v; f=F(x); v+=h/2*f/M[:,None]
        if not np.isfinite(x).all(): break
        if it>300: R.append((x[0]>0).mean()); S.append((K(x[0])*x[1]**2).mean())
    if not np.isfinite(x).all(): print(f'  BAOAB mass a={al} h={h}: unstable, largest h^2K/M\' at q=1: {h*h*K(1.)/M[1]:.1f}')
    else: R=np.array(R); m=len(R)//8*8; R=R[:m].reshape(8,-1).mean(1); r=R/(1-R); print(f'  BAOAB mass a={al} h={h}: {r.mean():.4f} +- {r.std()/8**.5:.4f}, <Ks^2>/kT = {np.mean(S):.3f}, h^2K/M\' at q=1: {h*h*K(1.)/M[1]:.2f}')
kb=8.617e-5*300; print('\n3) one mode at 300 K [meV]: cm-1, F_classical, F_quantum, change for +1% frequency classical/quantum')
for cm in (3000,1500,1000,500,200,50): u=cm*1.23984e-4/kb; Fc=lambda u: kb*np.log(u); Fq=lambda u: kb*(u/2+np.log1p(-np.exp(-u))); print(f'  {cm:5d} {Fc(u)*1e3:8.1f} {Fq(u)*1e3:8.1f}   {1e3*(Fc(1.01*u)-Fc(u)):.2f} {1e3*(Fq(1.01*u)-Fq(u)):.2f}')
