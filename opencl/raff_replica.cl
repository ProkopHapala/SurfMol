// raff_replica.cl - "case 1" prototype: one whole replica (one or more molecules) = one workgroup, everything in local memory, many MD steps per launch.
// EXPERIMENTAL, not wired to any forcefield. Design: notes/designs/2026-12-22_rigid_atom_gpu_gaps_and_proposals.md ; driver: scripts/bench_replica_md.py
//
// outer step H : soft force once  = all pairs in replica: well (spring + quartic dissociative tail) + repulsive core spring + damped Coulomb
// inner n x    : hard force = ports with exact rotation (FOAM), optionally the repulsive cores (COREIN=1)
//   MODE 0  explicit    : n substeps h=H/n, v+=(F_hard+F_soft)/m*h, x+=v*h                          (n=1: plain leapfrog)
//   MODE 1  iterations  : one implicit step H, n Jacobi iterations (projective dynamics)
//   MODE 2  small steps : n substeps h=H/n, ONE Jacobi iteration each (Macklin et al. 2019), i.e. x += v*h + (F_hard+F_soft)/(m/h^2+Kii)
// Units eV, A, amu; time unit 10.1805 fs. Build options: WG NATOM NNODE NSUB MODE COREIN FIX (FIX=1: exact P and L, rigid part of internal displacement removed)
//   IMPULSE=1: soft force as one kick H*F_soft/m per outer step (r-RESPA, no energy drift; for dynamics). IMPULSE=0: constant over substeps (exact fixed point; for relaxation, but anti-damping in free dynamics)
//   FIRE=1   : per-replica FIRE (Bitzek 2006) on the outer loop, H = maximum step; "force" is the velocity change of the outer step, so it works for every MODE; mass metric keeps the centre of mass fixed
//   BOND     : 0 ports, 1 MMFFsp3 (bonds, angles cos(a/2), pi-sigma, pi-pi; terms of FireCore relax_multi.cl:evalMMFFf4), 2 ports + pi-pi. All write dE/dx of the neighbor into LE, so gather, solver and integrator are shared.
//              3 UFF exactly as in production (UFF.cl): bond vectors, one task per angle / dihedral / inversion writing a force piece for each of its atoms (Newton's 3rd law), assembly through index lists. NANG NDIH NINV NF = sizes
//   NB       : non-covalent forces: 2 full (well, core, Coulomb), 1 collisions only (core), 0 none
//   PI (BOND=1): 0 pi vectors follow quasi-statically, one fixed-point sweep per force evaluation (like the rotations of ports); 1 inertial, moment of inertia IPI (MODE 0 only; for dynamics)
#ifndef BOND
#define BOND 0
#endif
#ifndef NB
#define NB 2
#endif
#ifndef PI
#define PI 0
#endif
#ifndef IPI
#define IPI 2.0f                       // amu*A^2
#endif
#if PI && (MODE!=0 || BOND!=1)
#error "PI=1 needs MODE 0 and BOND 1"
#endif
//   MOM      : momentum of the Jacobi iterations in MODE 1, x_new = x_jacobi + MOM (x - x_old); 0 = plain
#ifndef MOM
#define MOM 0.0f
#endif
#ifndef IMPULSE
#define IMPULSE 0
#endif
#ifndef FIRE
#define FIRE 0
#endif
#ifndef MAXC
#define MAXC 12
#endif
#define BETA2 2.89f
#define D1    0.2f
#define U1    (-1.0f+BETA2*D1*D1)
#define SL    (2.0f*BETA2*D1)
#define TL    (3.5f*(-U1)/SL)          // tail length, 3.5|U1|/S < 4|U1|/S -> no barrier
#define TB    (3.0f*U1+TL*SL)
#define RCUT  (D1+TL)
#ifndef KCORE
#define KCORE 240.0f                   // core spring in units of E0/A^2 (Lennard-Jones curvature at 0.8 R0)
#endif
#define RCORE 0.8f
#define COUL  14.399645f
#define RDAMP2 1.0f
#ifndef FIG
#define FIG 0              // BOND=3: force pieces in global memory (as UFF.cl) instead of local; frees local memory, so more workgroups run at once
#endif
#if FIG
#define BAR barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE)
#define LIQ __global
#else
#define BAR barrier(CLK_LOCAL_MEM_FENCE)
#define LIQ __local
#endif

inline float2 pair_well(float r, float R0, float E0){ // (-dU/dr, U)
    float s=r-R0; if(s>RCUT) return (float2)(0.0f,0.0f);
    if(s<D1) return (float2)(-2.0f*BETA2*E0*s, E0*(BETA2*s*s-1.0f));
    float t=(s-D1)*(1.0f/TL), c=1.0f-t; return (float2)(-c*c*(TB-3.0f*U1-4.0f*t*TB)*E0*(1.0f/TL), c*c*c*(U1+t*TB)*E0);
}
inline float2 pair_core(float r, float R0, float E0){ float s=max(RCORE*R0-r,0.0f), k=KCORE*E0; return (float2)(k*s, 0.5f*k*s*s); }

// residual tip vectors e_k = x_j - x_i - R_i r_k of node i, R_i by FOAM; stored *k in LE (w: energy)
#if BOND==2
inline float3 node_tips(int i, __local const float4* LP, __global const int4* neigh, __global const float4* port, __local float4* LE, __local const float4* LN, __global const float4* apars, __global const float4* kpp){
#else
inline void node_tips(int i, __local const float4* LP, __global const int4* neigh, __global const float4* port, __local float4* LE){
#endif
    int4 ng=neigh[i]; int nj[4]={ng.x,ng.y,ng.z,ng.w}; float3 P[4],D[4],a=0,b=0,c=0; float w[4], xi=0; float3 pi=LP[i].xyz;
    for(int k=0;k<4;k++){ float4 pk=port[i*4+k]; P[k]=pk.xyz; w[k]=pk.w; D[k]=(nj[k]>=0)? LP[nj[k]].xyz-pi : (float3)(0.0f); float3 wp=P[k]*w[k]; a+=wp*D[k].x; b+=wp*D[k].y; c+=wp*D[k].z; }
#if BOND==2
    // Kpp(1-|n_i.n_j|) = Kpp/2 |R z - s n_j|^2 : one more port with a massless tip s*n_j
    float3 z=apars[i].xyz, n0=LN[i].xyz, t=0; float4 kp=kpp[i]; float Kp[4]={kp.x,kp.y,kp.z,kp.w}, sK=0; for(int k=0;k<4;k++) if(Kp[k]>0.0f){ float3 nj_=LN[nj[k]].xyz; t+=nj_*(dot(n0,nj_)<0.0f? -Kp[k] : Kp[k]); sK+=Kp[k]; }
    a+=z*t.x; b+=z*t.y; c+=z*t.z;
#endif
    float s=native_rsqrt(dot(a,a)+dot(b,b)+dot(c,c)+1e-30f); a*=s; b*=s; c*=s;
    float3 ca=cross(b,c), cb=cross(c,a), cc=cross(a,b); float det=dot(a,ca), adj2=dot(ca,ca)+dot(cb,cb)+dot(cc,cc), l=1.7320508f;
    for(int it=0;it<8;it++){ float u=l*l-1.0f, f=u*u-8.0f*l*det-4.0f*adj2, df=4.0f*l*u-8.0f*det; l-= (fabs(df)<1e-6f)? 0.0f : f/df; }
    float kap=0.5f*(l*l-1.0f), iz=1.0f/(kap*l-det+1e-12f), ab=dot(a,b), ac=dot(a,c), bc=dot(b,c), k1=kap+1.0f;
    float3 Ra=(a*(k1-dot(a,a))-b*ab-c*ac+ca*l)*iz, Rb=(b*(k1-dot(b,b))-a*ab-c*bc+cb*l)*iz, Rc=(c*(k1-dot(c,c))-a*ac-b*bc+cc*l)*iz;
    for(int k=0;k<4;k++){ float3 e=D[k]-(float3)(dot(Ra,P[k]),dot(Rb,P[k]),dot(Rc,P[k])); LE[i*4+k]=(float4)(e*w[k], 0.5f*w[k]*dot(e,e)); }
#if BOND==2
    float3 n=(float3)(dot(Ra,z),dot(Rb,z),dot(Rc,z)); LE[i*4].w+=0.5f*(sK-dot(n,t)); return n;
#endif
}
#if BOND==1
// MMFFsp3 terms of node i; port[i*4+k]=(l0,k,Ksp,-), bonds between two nodes are evaluated from both ends with k/2, pi-pi from both ends with half energy, so there is no recoil on pi vectors. Returns the force on the pi vector, new quasi-static pi vector in *nn
inline float3 node_mmff(int i, __local const float4* LP, __global const int4* neigh, __global const float4* port, __local float4* LE, __local const float4* LN, __global const float4* apars, __global const float4* kpp, float3* nn){
    // fully unrolled by macros: arrays indexed in loops ended up in private memory on the stack (240 bytes) and were slow
    const int4 ng=neigh[i]; const float4 ap=apars[i], kp=kpp[i]; const float3 pi=LP[i].xyz, n=LN[i].xyz; float3 G=0; float sg=1e-6f;
#define SLOT(k,c) float3 h##k=0, g##k=0, r##k=0; float il##k=0, E##k=0; if(ng.c>=0){ const float4 q=port[i*4+k]; const float3 d=LP[ng.c].xyz-pi; const float dd=dot(d,d), ir=native_rsqrt(dd), dl=dd*ir-q.x; h##k=d*ir; il##k=ir; r##k=h##k*(q.y*dl); \
        const float e=dot(h##k,n)-ap.w, ke=2.0f*q.z*e; g##k=n*ke; G-=h##k*ke; sg+=q.z; E##k=0.5f*q.y*dl*dl+q.z*e*e; \
        if(kp.c>0.0f){ const float3 m=LN[ng.c].xyz; const float c_=dot(n,m); G+=m*(c_<0.0f? -kp.c : kp.c); sg+=0.5f*kp.c; E##k+=0.5f*kp.c*(1.0f-fabs(c_)); } }
#define ANG(a,b,c) if(ng.c>=0){ const float u=0.5f*dot(h##a,h##b), c2=0.5f+u, s2=0.5f-u+1e-7f, ic=native_rsqrt(c2+1e-7f), is=native_rsqrt(s2), z=-0.25f*ap.z*(ap.x*ic-ap.y*is); g##a+=h##b*z; g##b+=h##a*z; E##a+=ap.z*(1.0f-c2*ic*ap.x-s2*is*ap.y); }
#define OUT(k) LE[i*4+k]=(float4)(r##k+(g##k-h##k*dot(g##k,h##k))*il##k, E##k);
    SLOT(0,x) SLOT(1,y) SLOT(2,z) SLOT(3,w)
    ANG(1,0,y) ANG(2,0,z) ANG(2,1,z) ANG(3,0,w) ANG(3,1,w) ANG(3,2,w)
    OUT(0) OUT(1) OUT(2) OUT(3)
    float3 m=n*sg+G; *nn=m*native_rsqrt(dot(m,m)+1e-20f); return G-n*dot(G,n);
}
#endif
inline float4 gather_ports(int i, __global const int4* bk, __local const float4* LE){
    float4 F=0; if(i<NNODE) for(int k=0;k<4;k++) F+=LE[i*4+k];
    int4 b=bk[i]; if(b.x>=0) F.xyz-=LE[b.x].xyz; if(b.y>=0) F.xyz-=LE[b.y].xyz; if(b.z>=0) F.xyz-=LE[b.z].xyz; if(b.w>=0) F.xyz-=LE[b.w].xyz;
    return F;
}
#if BOND==3
// ported from UFF.cl: evalBondsAndHNeigh_UFF, evalAngles_UFF, evalDihedrals_UFF, evalInversions_UFF, assembleForces_UFF; without periodic images, van der Waals subtraction and prints. Force pieces are 3 floats.
inline float2 cmul(float2 a, float2 b){ return (float2)(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x); }
inline float3 uff_bonds(int i, __local const float4* LP, __global const int4* ngA, __global const int4* ngB, __global const float2* bonP, __local float4* LH, float* E){
    int4 ng=ngA[i], nb=ngB[i]; float3 p=LP[i].xyz, f=0; float e=0;
#define UB(c,k) if(ng.c>=0){ float3 d=LP[ng.c].xyz-p; float r2=dot(d,d), ir=native_rsqrt(r2); d*=ir; LH[i*4+k]=(float4)(d,ir); float2 q=bonP[nb.c]; float dl=r2*ir-q.y; f+=d*(2.0f*q.x*dl); e+=0.5f*q.x*dl*dl; }
    UB(x,0) UB(y,1) UB(z,2) UB(w,3)
    *E=e; return f;
}
inline void uff_terms(int l, __local const float4* LH, LIQ float* LI, __global const int2* angN, __global const float4* angP, __global const float* angK, __global const int4* dihN, __global const float4* dihP, __global const int4* invN, __global const float4* invP, float* E){
    float e=0;
#if NDIH
    for(int id=l;id<NDIH;id+=WG){
        const int4 ng=dihN[id]; const float4 par=dihP[id], q12=LH[ng.x], q32=LH[ng.y], q43=LH[ng.z]; const float3 n123=cross(q12.xyz,q32.xyz), n234=cross(q43.xyz,q32.xyz); const float a2=dot(n123,n123), b2=dot(n234,n234); float3 f1=0,f2=0,f3=0,f4=0;
        if(a2>1e-12f && b2>1e-12f){
            const float ia=1.0f/a2, ib=1.0f/b2, in=native_sqrt(ia*ib); const float2 cs=(float2)(dot(n123,n234),-dot(n123,q43.xyz))*in; float2 csn=cs; const int n=(int)par.z; for(int k=1;k<n;k++) csn=cmul(csn,cs);
            e+=par.x*(1.0f+par.y*csn.x); const float f=-par.x*par.y*par.z*csn.y; f1=n123*(-f*ia*q12.w); f4=n234*(f*ib*q43.w);
            const float c1=dot(q32.xyz,q12.xyz)*(q32.w/q12.w), c4=dot(q32.xyz,q43.xyz)*(q32.w/q43.w); f3=f1*(-c1)+f4*(-c4-1.0f); f2=f1*(c1-1.0f)+f4*c4;
        }
        LIQ float* o=LI+3*(I0DIH+4*id); vstore3(f1,0,o); vstore3(f2,1,o); vstore3(f3,2,o); vstore3(f4,3,o);
    }
#endif
#if NINV
    for(int ii=l;ii<NINV;ii+=WG){
        const int4 ng=invN[ii]; const float4 par=invP[ii], q21=LH[ng.x], q31=LH[ng.y], q41=LH[ng.z]; float3 n=cross(q21.xyz,q31.xyz), f1=0,f2=0,f3=0,f4=0; const float n2=dot(n,n);
        if(n2>1e-12f){
            const float in=native_rsqrt(n2); n*=in; const float s=clamp(-dot(n,q41.xyz),-1.0f,1.0f), c=native_sqrt(1.0f-s*s+1e-14f), c2=2.0f*c*c-1.0f, s2=2.0f*s*c; e+=par.x*(par.y+par.z*c+par.w*c2);
            const float f=-par.x*(par.z*s+2.0f*par.w*s2)/c, fq=f*q41.w, fi=f*in; const float3 tq=n*(s*fi)+q41.xyz*fi; f4=n*fq+q41.xyz*(s*fq); f2=cross(q31.xyz,tq)*q21.w; f3=cross(tq,q21.xyz)*q31.w; f1=-(f2+f3+f4);
        }
        LIQ float* o=LI+3*(I0INV+4*ii); vstore3(f1,0,o); vstore3(f2,1,o); vstore3(f3,2,o); vstore3(f4,3,o);
    }
#endif
#if NANG
    for(int ia=l;ia<NANG;ia+=WG){
        const int2 ng=angN[ia]; const float4 p=angP[ia], qi=LH[ng.x], qk=LH[ng.y]; const float K=angK[ia], c=clamp(dot(qi.xyz,qk.xyz),-1.0f,1.0f), s=native_sqrt(max(0.0f,1.0f-c*c)+1e-14f), is=1.0f/s; const float2 cs=(float2)(c,s), c2=cmul(cs,cs), c3=cmul(c2,cs);
        e+=K*(p.x+p.y*c+p.z*c2.x+p.w*c3.x); const float f=K*(p.y+2.0f*p.z*c2.y*is+3.0f*p.w*c3.y*is), fi=f*qi.w, fk=f*qk.w;   // the c1*cos term of the energy is missing in uff.rs and UFF.cl (forces are right); FireCore has it
        LIQ float* o=LI+3*(I0ANG+3*ia); vstore3(qi.xyz*(fi*c)-qk.xyz*fi,0,o); vstore3(qi.xyz*(fk-fi*c)+qk.xyz*(fi-fk*c),1,o); vstore3(qk.xyz*(fk*c)-qi.xyz*fk,2,o);
    }
#endif
    *E+=e;
}
inline float3 uff_gather(int i, LIQ const float* LI, __global const int* a2fI, __global const int* a2fN, __global const int* a2fJ){ float3 f=0; const int i0=a2fI[i], i1=i0+a2fN[i]; for(int k=i0;k<i1;k++) f+=vload3(a2fJ[k],LI); return f; }
#endif
// all pairs of the replica; REQ=(R,sqrtE,q,1/m); returns (force, energy/2)
inline float4 soft_force(int i, __local const float4* LP, __local const float4* LR, const uint* mask, int with_core, int* list, int* nlist, float* rmin){
#if NB==0
    return (float4)(0.0f);
#endif
    float4 F=0; float3 pi=LP[i].xyz; float4 ri=LR[i];
    for(int j=0;j<NATOM;j++){
        if((mask[j>>5]>>(j&31))&1u) continue;         // bits: self, 1-2, 1-3
        float3 d=LP[j].xyz-pi; float4 rj=LR[j]; float r2=dot(d,d)+1e-12f, ir=native_rsqrt(r2), r=r2*ir, R0=ri.x+rj.x, E0=ri.y*rj.y;
#if NB==1
        float2 fu=pair_core(r,R0,E0);
#else
        float2 fu=pair_well(r,R0,E0); if(with_core) fu+=pair_core(r,R0,E0);
#if COREIN
        if(list && r<RCORE*R0+0.4f && *nlist<MAXC) list[(*nlist)++]=j;
#endif
        float iq=native_rsqrt(r2+RDAMP2), qq=COUL*ri.z*rj.z*iq; fu.x+=qq*iq*iq*r; fu.y+=qq;
#endif
        if(rmin) *rmin=min(*rmin, r/R0);
        F-=(float4)(d*(fu.x*ir), -0.5f*fu.y);
    }
    return F;
}
// remove the rigid-body part of u (mass metric, lever arms from OLD positions p): internal forces cannot change P and L. 15 sums, one lane per sum.
inline float3 rigid_part(int l, float m, float3 p, float3 u, __local float* S, __local float* T){
    float3 mu=u*m, mp=p*m, t=cross(p,mu); float v[15]={mu.x,mu.y,mu.z,t.x,t.y,t.z,mp.x,mp.y,mp.z,mp.x*p.x,mp.y*p.y,mp.z*p.z,mp.x*p.y,mp.x*p.z,mp.y*p.z};
    for(int k=0;k<15;k++) S[k*WG+l]=v[k]; S[15*WG+l]=m; BAR;
    if(l<16){ float s=0; for(int j=0;j<NATOM;j++) s+=S[l*WG+j]; T[l]=s; } BAR;
    float iM=1.0f/T[15]; float3 U=(float3)(T[0],T[1],T[2]), c=(float3)(T[6],T[7],T[8])*iM, L=(float3)(T[3],T[4],T[5])-cross(c,U); U*=iM;
    float M=T[15], xx=T[9]-M*c.x*c.x, yy=T[10]-M*c.y*c.y, zz=T[11]-M*c.z*c.z, xy=-(T[12]-M*c.x*c.y), xz=-(T[13]-M*c.x*c.z), yz=-(T[14]-M*c.y*c.z);
    float3 A=(float3)(yy+zz,xy,xz), B=(float3)(xy,xx+zz,yz), C=(float3)(xz,yz,xx+yy), bc=cross(B,C); float id=1.0f/dot(A,bc);
    float3 w=(bc*L.x+cross(C,A)*L.y+cross(A,B)*L.z)*id; return U+cross(w,p-c);
}
#define ARGS __global float4* gpos, __global float4* gvel, __global const float4* req, __global const int4* neigh, __global const float4* port, __global const int4* bk, __global const uint4* excl, __global const float* Kii
#if BOND==3
#define ARGSB , __global const int4* ngA, __global const int4* ngB, __global const float2* bonP, __global const int2* angN, __global const float4* angP, __global const float* angK, __global const int4* dihN, __global const float4* dihP, __global const int4* invN, __global const float4* invP, __global const int* a2fI, __global const int* a2fN, __global const int* a2fJ
#if FIG
#define ARGSF , __global float* gfint
#define LOCB  __local float4 LH[NATOM*4]; __global float* LI=gfint+get_group_id(0)*(NF*3); float3 fb=0; float eb=0;
#else
#define ARGSF
#define LOCB  __local float4 LH[NATOM*4]; __local float LI[(NF*3>16*WG)? NF*3 : 16*WG]; float3 fb=0; float eb=0;
#endif
#elif BOND
#define ARGSB , __global const float4* apars, __global const float4* kpp, __global float4* gpi, __global float4* gvpi
#define LOCB  __local float4 LN[NNODE]; const int ip=(int)get_group_id(0)*NNODE+(int)get_local_id(0);
#else
#define ARGSB
#define LOCB
#endif
#if BOND==3
#define NODE { fb=0; if(l<NATOM) fb=uff_bonds(l,LP,ngA,ngB,bonP,LH,&eb); BAR; uff_terms(l,LH,LI,angN,angP,angK,dihN,dihP,invN,invP,&eb); }
#define GATHER(i) (float4)(fb+uff_gather(i,LI,a2fI,a2fN,a2fJ), eb)
#elif BOND==1
#define NODE if(l<NNODE) gn=node_mmff(l,LP,neigh,port,LE,LN,apars,kpp,&nn)
#elif BOND==2
#define NODE if(l<NNODE) nn=node_tips(l,LP,neigh,port,LE,LN,apars,kpp)
#else
#define NODE if(l<NNODE) node_tips(l,LP,neigh,port,LE)
#endif
#if BOND!=3
#define GATHER(i) gather_ports(i,bk,LE)
#endif
#ifndef ARGSF
#define ARGSF
#endif
#if BOND==1 || BOND==2
#define HASPI 1
#else
#define HASPI 0
#endif

__kernel __attribute__((reqd_work_group_size(WG,1,1))) void run(ARGS, const int nout, const float Hmax, const float cv ARGSB ARGSF){
    LOCB
    __local float4 LP[WG], LR[WG]; __local float T[16];
#if BOND==3 && FIG
    __local float S[16*WG];
#define BARS
#elif BOND==3
    __local float* S=LI;                              // force pieces are free when S is needed; both would not fit the 48 kB for 116 atoms
#define BARS BAR                                      // all lanes must finish GATHER, which reads LI, before S is written
#else
    __local float4 LE[NNODE*4]; __local float S[16*WG];
#define BARS
#endif
    const int l=get_local_id(0), ig=get_global_id(0); const bool on=l<NATOM;
    float3 p=gpos[ig].xyz, v=gvel[ig].xyz; float4 rq=req[l]; LR[l]=rq; const float im=rq.w, m=on? 1.0f/im : 0.0f, K0=Kii[l]; uint4 ex=excl[l]; uint mask[4]={ex.x,ex.y,ex.z,ex.w};
    const float cs=(MODE==1)? cv : native_powr(cv,1.0f/NSUB);
    float H=Hmax, alp=0.1f, npos=0.0f;
#if HASPI
    float3 nn=0, gn=0, vn=0; if(l<NNODE){ nn=gpi[ip].xyz; vn=gvpi[ip].xyz; LN[l]=(float4)(nn,0); }
#endif
#if FIRE
    { int g0=ig-l; float h0=gvel[g0].w; if(h0>0.0f){ H=h0; alp=gvel[g0+1].w; npos=gvel[g0+2].w; } else H=0.3f*Hmax; }  // optimizer state is kept in vel.w of the first three atoms
#endif
#if COREIN
    int list[MAXC];
#endif
    for(int io=0;io<nout;io++){
        const float h=(MODE==1)? H : H/NSUB, a=m/(h*h); const float3 v0=v;
        LP[l]=(float4)(p,0); BAR;
        float3 fs=0; int nl=0;
#if COREIN
        if(on) fs=soft_force(l,LP,LR,mask,0,list,&nl,0).xyz;
#else
        if(on) fs=soft_force(l,LP,LR,mask,1,0,&nl,0).xyz;
#endif
#if IMPULSE && MODE!=1
        v+=fs*(im*H); fs=0;
#endif
        float3 x=p;
#if MODE==1
        v*=cs; const float3 x0=p+v*h, y=x0+fs*(h*h*im); x=x0;
#endif
        float3 xo=x;
        for(int n=0;n<NSUB;n++){
#if MODE==2
            v*=cs; const float3 x0=p+v*h, y=x0+fs*(h*h*im); x=x0; xo=x;
#endif
            if(MODE!=0 || n>0){ BAR; LP[l]=(float4)(x,0); BAR; }
            NODE; BAR;
#if HASPI
            if(l<NNODE){
  #if PI
                float3 n0=LN[l].xyz; vn=vn*cs+gn*(h/IPI); nn=n0+vn*h; nn*=native_rsqrt(dot(nn,nn)); vn-=nn*dot(vn,nn);
  #endif
                LN[l]=(float4)(nn,0); }
#endif
            float3 F=0; float K=K0;
            if(on){ F=GATHER(l).xyz;
#if COREIN
                for(int c=0;c<nl;c++){ int j=list[c]; float3 d=LP[j].xyz-x; float r2=dot(d,d)+1e-12f, ir=native_rsqrt(r2), r=r2*ir, R0=rq.x+LR[j].x, E0=rq.y*LR[j].y, f=pair_core(r,R0,E0).x; F-=d*(f*ir); K+= (f>0.0f)? KCORE*E0 : 0.0f; }
#endif
            }
#if MODE==0
            v=v*cs+(F+fs)*(im*h); x+=v*h;
#else
            if(on){ const float3 xj=x+(a*(y-x)+F)/(a+K)+(x-xo)*MOM; xo=x; x=xj; }
  #if MODE==2
    #if FIX
            BARS; x-=rigid_part(l,m,p,x-y,S,T);
    #endif
            v=(x-p)/h; p=x;
  #endif
#endif
        }
#if MODE==1
  #if FIX
        BARS; x-=rigid_part(l,m,p,x-y,S,T);
  #endif
        v=(x-p)/h;
#endif
        p=x; BAR;
#if FIRE
        { float3 dv=v-v0; S[l]=m*dot(v0,dv); S[WG+l]=m*dot(v,v); S[2*WG+l]=m*dot(dv,dv); BAR; if(l<3){ float s=0; for(int j=0;j<NATOM;j++) s+=S[l*WG+j]; T[l]=s; } BAR;
          if(T[0]>=0.0f){ float g=alp*native_sqrt(T[1]/(T[2]+1e-30f)); v=v*(1.0f-alp)+dv*g; npos+=1.0f; if(npos>5.0f){ H=min(H*1.1f,Hmax); alp*=0.99f; } }
          else { v=0; npos=0.0f; H=max(H*0.5f,0.02f*Hmax); alp=0.1f; } BAR; }
#endif
    }
#if HASPI
    if(l<NNODE){ gpi[ip].xyz=nn; gvpi[ip].xyz=vn; }
#endif
    if(on){ gpos[ig].xyz=p; gvel[ig].xyz=v; if(FIRE && l<3) gvel[ig].w=(l==0)? H : (l==1)? alp : npos; }
}
// total force and energy per atom at the current positions (always full potential, exact rotations) ; aux=(rmin/R0, residual force on the pi vector)
__kernel __attribute__((reqd_work_group_size(WG,1,1))) void diag(ARGS, __global float4* fe, __global float4* fhard, __global float2* aux ARGSB ARGSF){
    LOCB
    __local float4 LP[WG], LR[WG];
#if BOND!=3
    __local float4 LE[NNODE*4];
#endif
    const int l=get_local_id(0), ig=get_global_id(0);
    LP[l]=(float4)(gpos[ig].xyz,0); LR[l]=req[l]; uint4 ex=excl[l]; uint mask[4]={ex.x,ex.y,ex.z,ex.w}; float gp=0;
#if HASPI
    float3 nn=0, gn=0; if(l<NNODE) LN[l]=(float4)(gpi[ip].xyz,0);
#endif
    BAR; NODE; BAR;
#if BOND==1
    if(l<NNODE) gp=length(gn);                       // force on the pi vector
#elif BOND==2
    if(l<NNODE){ float4 kp=kpp[l]; gp=length(nn-LN[l].xyz)*(kp.x+kp.y+kp.z+kp.w); }  // lag of the pi axis, as a force
#endif
#if BOND==3
#if WG>2*NATOM
#error "diag BOND=3: WG>2*NATOM, energy of the lanes without an atom would be lost"
#endif
    __local float LEX[WG]; LEX[l]=eb; BAR; if(l+NATOM<WG) eb+=LEX[l+NATOM];   // lanes >= NATOM evaluate angles, dihedrals, inversions too, but write no atom: pass their energy on
#endif
    if(l<NATOM){ float rm=1e9f; int nl=0; float4 Fh=GATHER(l), Fs=soft_force(l,LP,LR,mask,1,0,&nl,&rm); fe[ig]=Fh+Fs; fhard[ig]=Fh; aux[ig]=(float2)(rm,gp); }
}
