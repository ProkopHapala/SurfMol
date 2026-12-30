// stiff_relax.cl - relaxation of many replicas of one system with large time steps. Same method and same functions as crates/libs/molff/src/stiff_relax.rs, stiff_terms.rs, mmffsp3.rs (CPU, authoritative); host: crates/libs/oclff/src/stiff.rs
//
// One work-item (lane) relaxes one replica after another, no barriers. All replicas share topology, so also the pattern of the sparse factorization, and the lanes of a workgroup (W=32) walk through the same tables together.
// Data of the W replicas of a group are interleaved, a[k*W+lane]: every access is coalesced. This needs hundreds of replicas; for a single molecule use the CPU.
// Differences from CPU: (1) contacts are found by a pass over all pairs in tiles instead of lists, because lists differ between lanes and their access would not be coalesced;
// (2) stiffness is assembled in every evaluation of stiff forces, as the accepted geometry always needs it; (3) single precision: angular functions without cancellation, 3x3 pivots by LDLT,
// rotation of ports corrected by one Newton step, and near the minimum, where differences of energy are below rounding, the line search uses the derivative along the step.
// (4) with the hydrogen-bond model (NB=2) stiff and soft part of the pairs are computed in one pass: they need the same distance and exponential, and the soft part is wanted where the last stiff part was.
// Nodes: NRE atoms, sites of the hydrogen-bond model up to NAT (they have mass, but pairs and surface see only atoms), unit vectors up to NN. Without that model NRE=NAT.
// Host defines: MODEL (0 UFF, 1 MMFFsp3, 2 ports) NB (0 no pairs, 1 Lennard-Jones, 2 hydrogen-bond model molff::pn) W NRE NAT NN NBLK MAXCOL MAXC SURF, offsets O_* (into ti) and F_* (into tf), numbers N_*, settings of StiffCfg, constants of the pair potential

#define ACC 9.648533212e-3f
enum { X, V, FS, FH, X0, Y, XT, FT, DX, R, Z, P, PP, AP, NSEC }; // sections of B
enum { IDLE, NEW, TRIAL, RESTORE }; // state of a lane = what XT is: nothing to do; positions of a new replica; X+s*DX; X itself
#define OK_CONV 1 // results: 0 not converged in nmax steps
#define ER_FACTOR 8
#define ER_CONTACTS 16
#define ER_NAN 32
#define UNROLL _Pragma("unroll")

typedef struct {
    int l, na, ncore, err;                 // lane; active contacts, pairs below the core at the last evaluation; error bits
    __global float4* B; __global float* A; __global float4* H; __global float4* CK; __global int* CI; // vectors, blocks, bond vectors (UFF), contacts: direction+stiffness, atoms i|j<<16
    __global const int* ti; __global const float* tf; __global const float4* pt; __global const float* ms;
    float es; // NB==2: soft energy of pairs at XT, forces are in FS
} St;
#define VC(s,i) S->B[((s)*NN+(i))*W+S->l]
#define AB(k,c) S->A[((k)*9+(c))*W+S->l]
#define HH(k)   S->H[(k)*W+S->l]
#define TI(o,k) S->ti[(o)+(k)]
#define TF(o,k) S->tf[(o)+(k)]
#define LOOP(i,n) for(int i=0;i<(n);i++)

// ---------- matrix

inline void add_outer(St* S, int s, float3 a, float3 b){ // += a bT
    if(s&1){ float3 t=a; a=b; b=t; } const int k=s>>1;
    AB(k,0)+=a.x*b.x; AB(k,1)+=a.x*b.y; AB(k,2)+=a.x*b.z; AB(k,3)+=a.y*b.x; AB(k,4)+=a.y*b.y; AB(k,5)+=a.y*b.z; AB(k,6)+=a.z*b.x; AB(k,7)+=a.z*b.y; AB(k,8)+=a.z*b.z;
}
inline void add_rows(St* S, int s, float3 a, float3 b, float3 c){ // += block with rows a,b,c
    if(s&1){ float3 x=(float3)(a.x,b.x,c.x), y=(float3)(a.y,b.y,c.y), z=(float3)(a.z,b.z,c.z); a=x; b=y; c=z; } const int k=s>>1;
    AB(k,0)+=a.x; AB(k,1)+=a.y; AB(k,2)+=a.z; AB(k,3)+=b.x; AB(k,4)+=b.y; AB(k,5)+=b.z; AB(k,6)+=c.x; AB(k,7)+=c.y; AB(k,8)+=c.z;
}
inline void add_diag(St* S, int i, float3 d){ const int k=TI(O_IPOS,i); AB(k,0)+=d.x; AB(k,4)+=d.y; AB(k,8)+=d.z; }
// k g gT of one internal coordinate; o: position of its slots (p,q), q<=p, in ti
inline void add_gn2(St* S, int o, float k, float3 g){ const float3 a=g*k; add_outer(S,TI(o,0),a,g); add_outer(S,TI(o,1),a,-g); add_outer(S,TI(o,2),a,g); } // gradients -g, g
inline void add_gn3(St* S, int o, float k, float3 g0, float3 g1, float3 g2){ float3 a=g0*k; add_outer(S,TI(o,0),a,g0); a=g1*k; add_outer(S,TI(o,1),a,g0); add_outer(S,TI(o,2),a,g1); a=g2*k; add_outer(S,TI(o,3),a,g0); add_outer(S,TI(o,4),a,g1); add_outer(S,TI(o,5),a,g2); }
inline void add_gn4(St* S, int o, float k, float3 g0, float3 g1, float3 g2, float3 g3){ add_gn3(S,o,k,g0,g1,g2); const float3 a=g3*k; add_outer(S,TI(o,6),a,g0); add_outer(S,TI(o,7),a,g1); add_outer(S,TI(o,8),a,g2); add_outer(S,TI(o,9),a,g3); }

// sparse LDLT, numcore block_chol.rs:factor; diagonal blocks are replaced by their inverses. C: current column
inline void factor(St* S, __local float* C){
    int it=O_TGT;
    LOOP(k,NN){
        const float a=AB(k,0), b=AB(k,3), c=AB(k,6), l1=b/a, l2=c/a, d1=AB(k,4)-b*l1, u=AB(k,7)-c*l1, l3=u/d1, d2=AB(k,8)-c*l2-u*l3; if(!(a>0.0f && d1>0.0f && d2>0.0f)) S->err|=ER_FACTOR;
        const float i0=1.0f/a, i1=1.0f/d1, i2=1.0f/d2, m=l1*l3-l2; // inverse of L: rows (1,0,0) (-l1,1,0) (m,-l3,1)
        const float3 I0=(float3)(i0+l1*l1*i1+m*m*i2, -l1*i1-m*l3*i2, m*i2), I1=(float3)(I0.y, i1+l3*l3*i2, -l3*i2), I2=(float3)(I0.z, I1.z, i2);
        AB(k,0)=I0.x; AB(k,1)=I0.y; AB(k,2)=I0.z; AB(k,3)=I1.x; AB(k,4)=I1.y; AB(k,5)=I1.z; AB(k,6)=I2.x; AB(k,7)=I2.y; AB(k,8)=I2.z;
        const int p0=TI(O_CP,k), n=TI(O_CP,k+1)-p0;
#define CC(p,c) C[((p)*9+(c))*W+S->l]
        LOOP(p,n) UNROLL for(int q=0;q<9;q++) CC(p,q)=AB(NN+p0+p,q);
        LOOP(p,n){
            const float3 w0=I0*CC(p,0)+I1*CC(p,1)+I2*CC(p,2), w1=I0*CC(p,3)+I1*CC(p,4)+I2*CC(p,5), w2=I0*CC(p,6)+I1*CC(p,7)+I2*CC(p,8);
            for(int q=0;q<=p;q++){ const int t=S->ti[it++]; const float3 v0=(float3)(CC(q,0),CC(q,1),CC(q,2)), v1=(float3)(CC(q,3),CC(q,4),CC(q,5)), v2=(float3)(CC(q,6),CC(q,7),CC(q,8));
                AB(t,0)-=dot(w0,v0); AB(t,3)-=dot(w1,v0); AB(t,4)-=dot(w1,v1); AB(t,6)-=dot(w2,v0); AB(t,7)-=dot(w2,v1); AB(t,8)-=dot(w2,v2);
                if(q<p){ AB(t,1)-=dot(w0,v1); AB(t,2)-=dot(w0,v2); AB(t,5)-=dot(w1,v2); } } // of diagonal blocks only the lower part is used
            const int t=NN+p0+p; AB(t,0)=w0.x; AB(t,1)=w0.y; AB(t,2)=w0.z; AB(t,3)=w1.x; AB(t,4)=w1.y; AB(t,5)=w1.z; AB(t,6)=w2.x; AB(t,7)=w2.y; AB(t,8)=w2.z;
        }
    }
}
// Z = A^-1 R, in place in the original order. Returns R.Z
inline float solve(St* S){
    LOOP(i,NN) VC(Z,i)=VC(R,i);
    LOOP(k,NN){ const int p1=TI(O_CP,k+1); const float3 y=VC(Z,TI(O_PERM,k)).xyz; for(int p=TI(O_CP,k);p<p1;p++){ const int t=NN+p, j=TI(O_RIP,p); VC(Z,j).xyz-=(float3)(AB(t,0)*y.x+AB(t,1)*y.y+AB(t,2)*y.z, AB(t,3)*y.x+AB(t,4)*y.y+AB(t,5)*y.z, AB(t,6)*y.x+AB(t,7)*y.y+AB(t,8)*y.z); } }
    float rz=0.0f;
    for(int k=NN-1;k>=0;k--){ const int i=TI(O_PERM,k), p1=TI(O_CP,k+1); const float3 y=VC(Z,i).xyz; float3 s=(float3)(AB(k,0)*y.x+AB(k,1)*y.y+AB(k,2)*y.z, AB(k,3)*y.x+AB(k,4)*y.y+AB(k,5)*y.z, AB(k,6)*y.x+AB(k,7)*y.y+AB(k,8)*y.z);
        for(int p=TI(O_CP,k);p<p1;p++){ const int t=NN+p; const float3 v=VC(Z,TI(O_RIP,p)).xyz; s-=(float3)(AB(t,0)*v.x+AB(t,3)*v.y+AB(t,6)*v.z, AB(t,1)*v.x+AB(t,4)*v.y+AB(t,7)*v.z, AB(t,2)*v.x+AB(t,5)*v.y+AB(t,8)*v.z); }
        VC(Z,i).xyz=s; rz+=dot(s,VC(R,i).xyz); }
    return rz;
}
// DX = (m/h2 + K_bonded + K_contacts)^-1 R: conjugate gradients preconditioned by the bonded factor, only if atoms collide. Returns slope R.DX
inline float solve_cg(St* S){
    float rz=solve(S); if(S->na==0){ LOOP(i,NN) VC(DX,i)=VC(Z,i); return rz; }
    LOOP(i,NN){ VC(DX,i)=0.0f; VC(P,i)=VC(Z,i); VC(PP,i)=VC(R,i); } const float rz0=rz; float sl=0.0f; if(!(rz>0.0f)) return 0.0f;
    LOOP(it,MAX_CG){
        LOOP(i,NN) VC(AP,i)=VC(PP,i);
        LOOP(k,S->na){ const int ij=S->CI[k*W+S->l], i=ij&0xFFFF, j=ij>>16; const float4 n=S->CK[k*W+S->l]; const float3 t=n.xyz*(n.w*dot(n.xyz,VC(P,j).xyz-VC(P,i).xyz)); VC(AP,j).xyz+=t; VC(AP,i).xyz-=t; }
        float pap=0.0f; LOOP(i,NN) pap+=dot(VC(P,i).xyz,VC(AP,i).xyz); const float a=rz/pap; sl+=a*rz; // R0.P = R.Z for every direction, so the slope is a sum
        LOOP(i,NN){ VC(DX,i)+=VC(P,i)*a; VC(R,i)-=VC(AP,i)*a; }
        const float rn=solve(S); if(!(rn>=TOL_CG*TOL_CG*rz0)) break; const float b=rn/rz; rz=rn; LOOP(i,NN){ VC(P,i)=VC(Z,i)+VC(P,i)*b; VC(PP,i)=VC(R,i)+VC(PP,i)*b; }
    }
    return sl;
}

// ---------- stiff forces at XT into FT with stiffness, energy is returned

#define ADDF(i,g) VC(FT,i).xyz+=(g)
inline float3 any_perp(float3 n){ return normalize(cross(n, fabs(n.x)<0.6f ? (float3)(1.0f,0.0f,0.0f) : (float3)(0.0f,1.0f,0.0f))); }
inline void stiff_angle(St* S, int o, float k, float3 ha, float ia, float3 hb, float ib, float cs, float s2){ // stiff_terms.rs:add_angle
    if(s2>0.01f){ const float is=native_rsqrt(s2); const float3 ga=(ha*cs-hb)*(is*ia), gb=(hb*cs-ha)*(is*ib); add_gn3(S,o,k,ga,-(ga+gb),gb); }
    else { const float3 e=any_perp(ha), f=cross(ha,e); const float sg= cs<0.0f? ib : -ib; add_gn3(S,o,k,e*ia,-e*(ia+sg),e*sg); add_gn3(S,o,k,f*ia,-f*(ia+sg),f*sg); }
}
#if MODEL==0
// torsion i of table o (stride st): uff.rs:eval_dihedral_prokop; force is f times the gradients that also give the stiffness
inline float torsion(St* S, int sec, int o, int fo, int stiff){
    const int i1=TI(o,0), i2=TI(o,1), i3=TI(o,2), i4=TI(o,3); const float4 a=HH(TI(o,4)), b=HH(TI(o,5)), d=HH(TI(o,6)); const float V0=TF(fo,0), sg=TF(fo,1); const int n=(int)TF(fo,2);
    const float3 m=cross(a.xyz,b.xyz), q=cross(d.xyz,b.xyz); const float m2=dot(m,m), q2=dot(q,q); if(m2<1e-10f || q2<1e-10f) return 0.0f;
    const float ir=native_rsqrt(m2)*native_rsqrt(q2); const float2 c1=(float2)(dot(m,q),-dot(m,d.xyz))*ir; float2 c=c1; for(int k=1;k<n;k++) c=(float2)(c.x*c1.x-c.y*c1.y, c.x*c1.y+c.y*c1.x);
    const float f=-V0*sg*n*c.y; const float3 g1=m*(-a.w/m2), g4=q*(d.w/q2); const float u=dot(b.xyz,a.xyz)*b.w/a.w, w=dot(b.xyz,d.xyz)*b.w/d.w; const float3 g2=g1*(u-1.0f)+g4*w, g3=-g1*u-g4*(w+1.0f);
    VC(sec,i1).xyz+=g1*f; VC(sec,i2).xyz+=g2*f; VC(sec,i3).xyz+=g3*f; VC(sec,i4).xyz+=g4*f;
    if(stiff && m2>1e-4f && q2>1e-4f) add_gn4(S,o+7, fabs(V0)*n*n*0.5f*(1.0f-sg*sign(V0)*c.x), g1,g2,g3,g4);
    return V0*(1.0f+sg*c.x);
}
inline float bonded(St* S){
    float E=0.0f;
    LOOP(t,N_BON){ const int o=O_BON+7*t, i=TI(o,0), j=TI(o,1); const float k=TF(F_BON,2*t), l0=TF(F_BON,2*t+1); float3 d=VC(XT,j).xyz-VC(XT,i).xyz; const float r2=dot(d,d), ir=1.0f/sqrt(r2), dl=r2*ir-l0; d*=ir;
        HH(TI(o,2))=(float4)(d,ir); HH(TI(o,3))=(float4)(-d,ir); E+=k*dl*dl; const float3 f=d*(2.0f*k*dl); ADDF(i,f); ADDF(j,-f); add_gn2(S,o+4,2.0f*k,d); }
    LOOP(t,N_ANG){ const int o=O_ANG+11*t, fo=F_ANG+6*t; const float4 a=HH(TI(o,3)), b=HH(TI(o,4)); const float3 s=a.xyz+b.xyz; const float h2=0.5f*dot(s,s), c=h2-1.0f, s2=h2*(2.0f-h2); // 1+c and 1-c without cancellation at 180 degrees
        const float K=TF(fo,0), c1=TF(fo,2), c2=TF(fo,3), c3=TF(fo,4); E+=K*(TF(fo,1)+c1*c+c2*(1.0f-2.0f*s2)+c3*c*(1.0f-4.0f*s2)); const float f=K*(c1+4.0f*c2*c+3.0f*c3*(3.0f-4.0f*s2));
        const float3 fa=(a.xyz*c-b.xyz)*(f*a.w), fb=(b.xyz*c-a.xyz)*(f*b.w); ADDF(TI(o,0),fa); ADDF(TI(o,1),-(fa+fb)); ADDF(TI(o,2),fb); stiff_angle(S,o+5,TF(fo,5),a.xyz,a.w,b.xyz,b.w,c,s2); }
    LOOP(t,N_INV){ const int o=O_INV+17*t, fo=F_INV+4*t; const float4 a=HH(TI(o,4)), b=HH(TI(o,5)), d=HH(TI(o,6)); float3 n=cross(a.xyz,b.xyz); const float n2=dot(n,n); if(n2<1e-10f) continue; const float il=1.0f/sqrt(n2); n*=il;
        const float s=-dot(n,d.xyz), cc=1.0f-s*s, c=sqrt(cc+1e-12f), K=TF(fo,0), c1=TF(fo,2), c2=TF(fo,3); E+=K*(TF(fo,1)+c1*c+c2*(2.0f*cc-1.0f)); const float f=-K*s*(c1/c+4.0f*c2);
        const float3 tq=(n*s+d.xyz)*il, g4=(n+d.xyz*s)*d.w, g2=cross(b.xyz,tq)*a.w, g3=cross(tq,a.xyz)*b.w, g1=-(g2+g3+g4); ADDF(TI(o,0),g1*f); ADDF(TI(o,1),g2*f); ADDF(TI(o,2),g3*f); ADDF(TI(o,3),g4*f);
        const float kk=-K*(c1*c+4.0f*c2*(2.0f*cc-1.0f)); if(n2>1e-4f && cc>1e-2f && kk>0.0f) add_gn4(S,o+7,kk/cc,g1,g2,g3,g4); }
    LOOP(t,N_DIH) E+=torsion(S,FT,O_DIH+17*t,F_DIH+3*t,1);
    return E;
}
#elif MODEL==1
// mmffsp3.rs:eval_stiff, add_stiffness
inline float bonded(St* S){
    float E=0.0f;
    LOOP(t,N_BON){ const int o=O_BON+5*t, i=TI(o,0), j=TI(o,1); const float k=TF(F_BON,2*t); float3 d=VC(XT,j).xyz-VC(XT,i).xyz; const float r2=dot(d,d), ir=1.0f/sqrt(r2), dl=r2*ir-TF(F_BON,2*t+1); d*=ir; E+=0.5f*k*dl*dl; const float3 f=d*(k*dl); ADDF(i,f); ADDF(j,-f); add_gn2(S,o+2,k,d); }
    LOOP(t,N_NOD){
        const int o=O_NOD+9*t, fo=F_NOD+5*t, i=TI(o,0), m=TI(o,1)&255, mp=TI(o,1)>>8, ip=TI(o,2); const float c0=TF(fo,0), s0=TF(fo,1), K=TF(fo,2), w=TF(fo,3), ksp=TF(fo,4); const float3 xi=VC(XT,i).xyz; float3 h[4], g[4], u=0.0f, gp=0.0f; float il[4];
        UNROLL for(int a=0;a<4;a++){ g[a]=0.0f; h[a]=0.0f; il[a]=0.0f; if(a<m){ const float3 d=VC(XT,TI(o,5+a)).xyz-xi; il[a]=1.0f/sqrt(dot(d,d)); h[a]=d*il[a]; } } if(ip>=0) u=VC(XT,ip).xyz;
        int sa=O_SA+6*TI(o,3), ss=O_SS+6*TI(o,4);
        UNROLL for(int a=1;a<4;a++) UNROLL for(int b=0;b<4;b++) if(b<a && a<m){ const float cs=clamp(dot(h[a],h[b]),-1.0f,1.0f), c=sqrt(0.5f+0.5f*cs), s=max(sqrt(0.5f-0.5f*cs),1e-6f); E+=K*(1.0f-c*c0-s*s0); const float q=-0.25f*K*((c0==0.0f? 0.0f : c0/max(c,1e-6f))-s0/s); g[a]+=h[b]*q; g[b]+=h[a]*q; stiff_angle(S,sa,0.25f*K,h[a],il[a],h[b],il[b],cs,1.0f-cs*cs); sa+=6; }
        if(ksp>0.0f) UNROLL for(int a=0;a<4;a++) if(a<mp){ const float hp=dot(h[a],u), d=hp-w, q=2.0f*ksp*d; E+=ksp*d*d; g[a]+=u*q; gp+=h[a]*q; const float3 ga=(u-h[a]*hp)*il[a]; add_gn3(S,ss,2.0f*ksp,ga,-ga,h[a]-u*hp); ss+=6; }
        if(ip>=0){ const float cv=dot(gp,u), k=max(-cv,0.0f); ADDF(ip,u*cv-gp); add_diag(S,ip,(float3)(k)); add_outer(S,2*TI(O_IPOS,ip),u*(1.0f-k),u); }
        float3 fi=0.0f; UNROLL for(int a=0;a<4;a++) if(a<m){ const float3 q=(g[a]-h[a]*dot(g[a],h[a]))*il[a]; ADDF(TI(o,5+a),-q); fi+=q; } ADDF(i,fi);
    }
    LOOP(t,N_PP){ const int o=O_PP+5*t, i=TI(o,0), j=TI(o,1); const float k=TF(F_PP,t); const float3 a=VC(XT,i).xyz, b=VC(XT,j).xyz; const float c=dot(a,b), sg= c<0.0f? -1.0f : 1.0f; E+=k*(1.0f-fabs(c)); ADDF(i,(b-a*c)*(k*sg)); ADDF(j,(a-b*c)*(k*sg));
        const float3 ab=cross(a,b); const float s2=dot(ab,ab); const float3 a0= s2<2e-4f? any_perp(a) : ab*native_rsqrt(s2), a1= s2<2e-4f? cross(a,a0) : cross(a0,a), b0= s2<2e-4f? a0-b*dot(a0,b) : a0, b1= s2<2e-4f? a1-b*dot(a1,b) : cross(a0,b)*sg;
        const float q=k*fabs(c); const float3 c0=-b0*sg, c1=-b1*sg; add_outer(S,TI(o,2),a0*q,a0); add_outer(S,TI(o,3),c0*q,a0); add_outer(S,TI(o,4),c0*q,c0); add_outer(S,TI(o,2),a1*q,a1); add_outer(S,TI(o,3),c1*q,a1); add_outer(S,TI(o,4),c1*q,c1); }
    return E;
}
#else
// rigid atoms with ports, stiff_terms.rs:PortStiff; rotation by FOAM (Markley) as in raff_replica.cl:node_tips
inline float bonded(St* S){
    float E=0.0f;
    LOOP(i,NAT){
        const int o=O_NOD+20*i, n=TI(o,0); if(n==0) continue; const float3 xi=VC(XT,i).xyz; float3 D[4], q[4], e[4]; float k[4]; float3 a=0.0f, b=0.0f, c=0.0f;
#define PV(s) (float3)(TF(F_NOD,16*i+4*(s)),TF(F_NOD,16*i+4*(s)+1),TF(F_NOD,16*i+4*(s)+2))
        UNROLL for(int s=0;s<4;s++){ D[s]=0.0f; q[s]=0.0f; k[s]=0.0f; if(s<n){ D[s]=VC(XT,TI(o,1+s)).xyz-xi; k[s]=TF(F_NOD,16*i+4*s+3); const float3 w=PV(s)*k[s]; a+=w*D[s].x; b+=w*D[s].y; c+=w*D[s].z; } }
        if(n==1){ const float r=length(D[0]), dl=r-length(PV(0)); const float3 d=D[0]/r, f=d*(k[0]*dl); E+=0.5f*k[0]*dl*dl; ADDF(i,f); ADDF(TI(o,1),-f); add_gn2(S,o+5,k[0],d); continue; } // rotation leaves a plain spring; its matrix M is singular
        { const float s=native_rsqrt(dot(a,a)+dot(b,b)+dot(c,c)+1e-30f); a*=s; b*=s; c*=s; const float3 ca=cross(b,c), cb=cross(c,a), cc=cross(a,b); const float det=dot(a,ca), adj2=dot(ca,ca)+dot(cb,cb)+dot(cc,cc); float l=1.7320508f;
            UNROLL for(int it=0;it<8;it++){ const float u=l*l-1.0f, f=u*u-8.0f*l*det-4.0f*adj2, df=4.0f*l*u-8.0f*det; l-= fabs(df)<1e-6f ? 0.0f : f/df; }
            const float kap=0.5f*(l*l-1.0f), iz=1.0f/(kap*l-det+1e-12f), ab=dot(a,b), ac=dot(a,c), bc=dot(b,c), k1=kap+1.0f; float3 Ra=(a*(k1-dot(a,a))-b*ab-c*ac+ca*l)*iz, Rb=(b*(k1-dot(b,b))-a*ab-c*bc+cb*l)*iz, Rc;
            Ra=normalize(Ra); Rb=normalize(Rb-Ra*dot(Ra,Rb)); Rc=cross(Ra,Rb); // exactly a rotation, the Newton step below corrects the rest
            UNROLL for(int s=0;s<4;s++) if(s<n){ const float3 p=PV(s); q[s]=(float3)(dot(Ra,p),dot(Rb,p),dot(Rc,p)); } }
        float xx=0.0f,yy=0.0f,zz=0.0f,xy=0.0f,xz=0.0f,yz=0.0f; float3 tq=0.0f; UNROLL for(int s=0;s<4;s++) if(s<n){ const float3 p=q[s]; const float w=k[s]; xx+=w*p.x*p.x; yy+=w*p.y*p.y; zz+=w*p.z*p.z; xy-=w*p.x*p.y; xz-=w*p.x*p.z; yz-=w*p.y*p.z; tq+=cross(p,D[s])*w; }
        const float tr=(xx+yy+zz)*1e-5f, mx=yy+zz+tr, my=xx+zz+tr, mz=xx+yy+tr; // M = tr I - sum k q qT, regularized for linear atoms (more than on CPU, rounding of single precision is amplified by 1/1e-4); inverse by LDLT
        const float l1=xy/mx, l2=xz/mx, d1=my-xy*l1, u=yz-xz*l1, l3=u/d1, d2=mz-xz*l2-u*l3, i0=1.0f/mx, i1=1.0f/d1, i2=1.0f/d2, m=l1*l3-l2; const float3 I0=(float3)(i0+l1*l1*i1+m*m*i2,-l1*i1-m*l3*i2,m*i2), I1=(float3)(I0.y,i1+l3*l3*i2,-l3*i2), I2=(float3)(I0.z,I1.z,i2);
        const float3 th=(float3)(dot(I0,tq),dot(I1,tq),dot(I2,tq)); float3 fi=0.0f;
        UNROLL for(int s=0;s<4;s++) if(s<n){ q[s]+=cross(th,q[s]); e[s]=D[s]-q[s]; E+=0.5f*k[s]*dot(e[s],e[s]); ADDF(TI(o,1+s),-e[s]*k[s]); fi+=e[s]*k[s]; } ADDF(i,fi);
        float3 d0=0.0f, dd1=0.0f, dd2=0.0f; // K_st = k_s delta_st + [v_s]x M^-1 [v_t]x , v = k q; A: rows of [v_s]x M^-1
        UNROLL for(int s=0;s<4;s++) if(s<n){ const float3 v=q[s]*k[s]; const float3 A0=I2*v.y-I1*v.z, A1=I0*v.z-I2*v.x, A2=I1*v.x-I0*v.y; float3 r0=0.0f, r1=0.0f, r2=0.0f; const int js=(s+1)*(s+2)/2;
            UNROLL for(int t=0;t<4;t++) if(t<n){ const float3 w=q[t]*k[t]; float3 h0=cross(A0,w), h1=cross(A1,w), h2=cross(A2,w); if(s==t){ h0.x+=k[s]; h1.y+=k[s]; h2.z+=k[s]; } if(t<=s) add_rows(S,TI(o,5+js+t+1),h0,h1,h2); r0-=h0; r1-=h1; r2-=h2; }
            add_rows(S,TI(o,5+js),r0,r1,r2); d0-=r0; dd1-=r1; dd2-=r2; }
        add_rows(S,TI(o,5),d0,dd1,dd2);
    }
    return E;
}
#endif

#define TILE 8
#if NB==2
// Hydrogen-bond model, PairFF::eval_rep_pn + eval_soft_pn: Morse with H2 folded into R0, E0, and point Coulomb. Pairs i<j of atoms as below; wall r<R0 goes to FT and contacts, the rest to FS and S->es.
inline float pn_pairs(St* S){
    float E=0.0f, Es=0.0f; int na=0, nc=0;
    for(int i0=0;i0<NRE;i0+=TILE){ float3 xi[TILE], fi[TILE], gi[TILE]; UNROLL for(int a=0;a<TILE;a++){ fi[a]=0.0f; gi[a]=0.0f; xi[a]= i0+a<NRE ? VC(XT,i0+a).xyz : (float3)(0.0f); } __global const float4* pp=S->pt+i0*NRE;
        for(int j=i0+1;j<NRE;j++){ const float3 xj=VC(XT,j).xyz; float3 fj=0.0f, gj=0.0f; UNROLL for(int a=0;a<TILE;a++) if(i0+a<j){ const float4 p=pp[j*TILE+a]; if(p.x>0.0f){ const float3 d=xj-xi[a]; const float r2=dot(d,d), ir=native_rsqrt(r2), r=r2*ir;
            const float w=native_exp(-ALPHA*(r-p.x)), k=2.0f*ALPHA*p.y*w; float u=p.y*w*(w-2.0f), g=-k*(w-1.0f)*ir;
            if(r<p.x && p.y>0.0f){ const float3 f=d*g; fi[a]+=f; fj-=f; E+=p.y*(w-1.0f)*(w-1.0f); u=-p.y; g=0.0f; if(na<MAXC){ S->CI[na*W+S->l]=(i0+a)|(j<<16); S->CK[na*W+S->l]=(float4)(d*ir,ALPHA*k*(2.0f*w-1.0f)); na++; } else S->err|=ER_CONTACTS; }
            if(r2<PNCORE*PNCORE){ nc++; u+=p.z*(PNCA+PNCB*r2); g+=2.0f*p.z*PNCB; } else { const float ic= R2DAMP==0.0f ? ir : native_rsqrt(r2+R2DAMP), c=p.z*ic; u+=c; g-=c*ic*ic; }
            Es+=u; const float3 f=d*g; gi[a]+=f; gj-=f; } } VC(FT,j).xyz+=fj; VC(FS,j).xyz+=gj; }
        UNROLL for(int a=0;a<TILE;a++) if(i0+a<NRE){ VC(FT,i0+a).xyz+=fi[a]; VC(FS,i0+a).xyz+=gi[a]; } }
    S->na=na; S->ncore=nc; S->es=Es; return E;
}
// Site-atom pairs at X into FS, laws.rs:sr3: h S(r/cut)/cosh(r/R_epair). Tile of 8 sites in registers against the N_POL atoms that see sites at all; tf[F_SRH + tile*N_POL*8 + k*8 + a] = h, 0: no such pair.
inline float pn_sites(St* S){
    float E=0.0f;
#if N_POL>0
    for(int s0=0;s0<NAT-NRE;s0+=TILE){ float3 xs[TILE], fs[TILE]; float ik[TILE]; UNROLL for(int a=0;a<TILE;a++){ fs[a]=0.0f; const int in=s0+a<NAT-NRE; xs[a]= in ? VC(X,NRE+s0+a).xyz : (float3)(0.0f); ik[a]= in ? TF(F_SRI,s0+a) : 0.0f; } __global const float* ph=S->tf+F_SRH+s0*N_POL;
        LOOP(k,N_POL){ const int i=TI(O_POL,k); const float3 xi=VC(X,i).xyz; const float4 ha=vload4(2*k,ph), hb=vload4(2*k+1,ph); const float h[TILE]={ha.x,ha.y,ha.z,ha.w,hb.x,hb.y,hb.z,hb.w}; float3 fi=0.0f;
            UNROLL for(int a=0;a<TILE;a++) if(h[a]!=0.0f){ const float3 d=xs[a]-xi; const float r2=dot(d,d)+1e-12f; if(r2<SRCUT*SRCUT){ const float ir=native_rsqrt(r2), r=r2*ir, x=r*(1.0f/SRCUT), y=1.0f-x, e=native_exp(-r*ik[a]), e2=e*e, q=1.0f/(1.0f+e2), hp=2.0f*h[a]*e*q, s=y*y*(1.0f+2.0f*x);
                E+=hp*s; const float3 f=d*(hp*ir*(-6.0f*x*y*(1.0f/SRCUT)-s*(1.0f-e2)*q*ik[a])); fi+=f; fs[a]-=f; } }
            VC(FS,i).xyz+=fi; }
        UNROLL for(int a=0;a<TILE;a++) if(s0+a<NAT-NRE) VC(FS,NRE+s0+a).xyz+=fs[a]; }
#endif
    return E;
}
#elif NB
// all pairs i<j: tile of 8 atoms i in registers, j from memory; pt[tile*NAT*8 + j*8 + a] = R0, E0, charges (R0=0: excluded)
#define PAIRS_BEGIN(sx) for(int i0=0;i0<NAT;i0+=TILE){ float3 xi[TILE], fi[TILE]; UNROLL for(int a=0;a<TILE;a++){ fi[a]=0.0f; xi[a]= i0+a<NAT ? VC(sx,i0+a).xyz : (float3)(0.0f); } __global const float4* pp=S->pt+i0*NAT; \
    for(int j=i0+1;j<NAT;j++){ const float3 xj=VC(sx,j).xyz; float3 fj=0.0f; UNROLL for(int a=0;a<TILE;a++) if(i0+a<j){ const float4 p=pp[j*TILE+a]; if(p.x>0.0f){ const float3 d=xj-xi[a]; const float r2=dot(d,d);
#define PAIRS_END(sf) } } VC(sf,j).xyz+=fj; } UNROLL for(int a=0;a<TILE;a++) if(i0+a<NAT) VC(sf,i0+a).xyz+=fi[a]; }

inline float contacts(St* S){ // PairFF::eval_rep: repulsion below R0
    float E=0.0f; int na=0, nc=0;
    PAIRS_BEGIN(XT)
        if(r2<p.x*p.x && p.y>0.0f){ const float r=sqrt(r2), s=r/p.x; float u,g,k; if(s<CORE){ const float t=s-CORE; u=UC0+t*(UC1+0.5f*UC2*t); g=UC1+UC2*t; k=UC2; nc++; } else { const float i2=1.0f/(s*s), u6=i2*i2*i2; u=(u6-1.0f)*(u6-1.0f); g=-12.0f*u6*(u6-1.0f)/s; k=u6*(156.0f*u6-84.0f)*i2; }
            const float3 n=d/r; E+=p.y*u; const float3 f=n*(g*p.y/p.x); fi[a]+=f; fj-=f; if(na<MAXC){ S->CI[na*W+S->l]=(i0+a)|(j<<16); S->CK[na*W+S->l]=(float4)(n,k*p.y/(p.x*p.x)); na++; } else S->err|=ER_CONTACTS; }
    PAIRS_END(FT)
    S->na=na; S->ncore=nc; return E;
}
inline float soft_pairs(St* S){ // PairFF::eval_soft at X
    float E=0.0f;
    PAIRS_BEGIN(X)
#ifdef RCUT
        if(r2<RCUT*RCUT){
#endif
        float u=-p.y, g=0.0f; if(r2>=p.x*p.x){ const float i2=p.x*p.x/r2, u6=i2*i2*i2; u=p.y*u6*(u6-2.0f); g=-12.0f*p.y*u6*(u6-1.0f)/r2; }
        const float i2=1.0f/(r2+R2DAMP), c=p.z*sqrt(i2); u+=c; g-=c*i2;
#ifdef RCUT
        if(r2>0.64f*RCUT*RCUT){ const float r=sqrt(r2), t=(r-0.8f*RCUT)/(0.2f*RCUT), sw=1.0f-t*t*t*(10.0f-t*(15.0f-6.0f*t)); g=g*sw-u*30.0f*t*t*(1.0f-t)*(1.0f-t)/(0.2f*RCUT*r); u*=sw; }
#endif
        E+=u; const float3 f=d*g; fi[a]+=f; fj-=f;
#ifdef RCUT
        }
#endif
    PAIRS_END(FS)
    return E;
}
#endif
#if SURF
// surfff SurfaceFolded::eval_atom_zz; coefficients of the basis are precomputed for each atom
inline float surface(St* S){
    float E=0.0f;
    LOOP(i,NRE){ const float3 x=VC(XT,i).xyz; const float u=TF(F_LAT,0)*x.x+TF(F_LAT,1)*x.y, v=TF(F_LAT,2)*x.x+TF(F_LAT,3)*x.y; float eu=0.0f, ev=0.0f, ez=0.0f, ezz=0.0f; int c=F_SC+i*SNX*SNY*SNZ;
        const float zc=max(x.z,SURF_ZMIN); // below it a straight line in z: b = 1-kz*(z-zc), otherwise b = 1
        LOOP(iz,SNZ){ const float kz=TF(F_KZ,2*iz), bz=exp(-kz*(zc-TF(F_KZ,2*iz+1))), b=1.0f-kz*(x.z-zc); float s=0.0f; LOOP(iy,SNY){ const float ky=TF(F_KY,iy), py=6.2831853f*ky*(v-floor(v)), by=cos(py), dy=-6.2831853f*ky*sin(py);
            LOOP(ix,SNX){ const float kx=TF(F_KX,ix), px=6.2831853f*kx*(u-floor(u)), bx=cos(px), q=S->tf[c++]*bz; s+=q*bx*by; eu-=q*b*6.2831853f*kx*sin(px)*by; ev+=q*b*bx*dy; } } E+=s*b; ez-=kz*s; ezz+=kz*kz*s; }
        ADDF(i,-(float3)(eu*TF(F_LAT,0)+ev*TF(F_LAT,2), eu*TF(F_LAT,1)+ev*TF(F_LAT,3), ez)); if(ezz>0.0f) add_diag(S,i,(float3)(0.0f,0.0f,ezz)); }
    return E;
}
#endif

inline float eval(St* S){
    LOOP(i,NN) VC(FT,i)=0.0f; for(int k=0;k<9*NBLK;k++) S->A[k*W+S->l]=0.0f;
    float E=bonded(S);
#if NB==2
    LOOP(i,NN) VC(FS,i)=0.0f; E+=pn_pairs(S);
#elif NB
    E+=contacts(S);
#endif
#if SURF
    E+=surface(S);
#endif
    return E;
}
inline void trial(St* S, float s){ LOOP(i,NN){ const float3 u=VC(X,i).xyz+VC(DX,i).xyz*s; VC(XT,i).xyz= i<NAT ? u : normalize(u); } }
inline float eval_soft(St* S){ // at X, which is where the last evaluation of stiff forces was
#if NB==2
    float E=S->es+pn_sites(S); // atom-atom part is already in FS
#else
    LOOP(i,NN) VC(FS,i)=0.0f; float E=0.0f;
#endif
#if NB==1
    E+=soft_pairs(S);
#endif
#if MODEL==0
    LOOP(t,N_TOR) E+=torsion(S,FS,O_TOR+7*t,F_TOR+3*t,0);
#endif
    return E;
}

#ifdef PROF
// time of single parts: `n` repetitions of part `what` at the present positions, results are meaningless
__attribute__((reqd_work_group_size(W,1,1)))
__kernel void parts(int what, float n,__global float4* B, __global float* A, __global float4* H, __global float4* CK, __global int* CI, __global const int* ti, __global const float* tf, __global const float4* pt, __global const float* ms, __global float4* sc, __global int4* si, __local float* C){
    const int g=get_group_id(0), id=get_global_id(0); St S_={ get_local_id(0), 0, 0, 0, B+(size_t)g*NSEC*NN*W, A+(size_t)g*9*NBLK*W, H+(size_t)g*4*NAT*W, CK+(size_t)g*MAXC*W, CI+(size_t)g*MAXC*W, ti, tf, pt, ms }; St* S=&S_; float e=0.0f;
    LOOP(r,n){ if(what==0) e+=bonded(S); else if(what==1){ LOOP(i,NN) add_diag(S,i,(float3)(1e5f)); factor(S,C); } else if(what==2) e+=solve(S);
#if NB==2
        else if(what==3) e+=pn_pairs(S)+S->es; else if(what==4) e+=pn_sites(S);
#elif NB
        else if(what==3) e+=contacts(S); else if(what==4) e+=soft_pairs(S);
#endif
        else for(int k=0;k<9*NBLK;k++) S->A[k*W+S->l]=0.0f; }
    if(e==1.234f) sc[id].x=e; // keeps the work alive
}
#endif

__attribute__((reqd_work_group_size(W,1,1)))
__kernel void relax(int niter, float fconv, __global float4* B, __global float* A, __global float4* H, __global float4* CK, __global int* CI, __global const int* ti, __global const float* tf, __global const float4* pt, __global const float* ms, __global float4* sc, __global int4* si, __local float* C,
    int nmax, int nrep, __global const float4* xin, __global float4* xout, __global float2* of, __global int4* oi, volatile __global int* cnt){ // cnt: next replica to start, number of finished ones
    // Each lane is a state machine: one iteration = one evaluation of stiff forces (at XT), whatever the state, and what follows from it. A lane that finished a replica takes the next one, so lanes do not wait for each other.
    const int g=get_group_id(0), id=get_global_id(0), n1=get_global_size(0); int4 st=si[id], su=si[id+n1]; if(st.x==IDLE) return; // st: state, outer steps, contacts, Gauss-Newton steps; su: replica, inner step, halvings, step was limited | errors<<1
    St S_={ get_local_id(0), st.z&0xFFFF, st.z>>16, su.w>>1,B+(size_t)g*NSEC*NN*W, A+(size_t)g*9*NBLK*W, H+(size_t)g*4*NAT*W, CK+(size_t)g*MAXC*W, CI+(size_t)g*MAXC*W, ti, tf, pt, ms }; St* S=&S_;
    float4 q=sc[id]; float h=q.x, Es=q.y, Eo=q.z; // time step, stiff and soft energy
    float phi=sc[id+n1].x, slope=sc[id+n1].y, s=sc[id+n1].z; float3 tr=sc[id+2*n1].xyz; // energy with inertia at X, derivative along DX, length of the step, translation in this step
    LOOP(iter,niter){
        if(st.x==IDLE) break;
        const float e=eval(S), a=1.0f/(ACC*h*h); // c = m a
        if(st.x==TRIAL){
            float pn=e, s1=0.0f, da=0.0f, db=0.0f; LOOP(i,NN){ float3 f=VC(FT,i).xyz; const float3 b=VC(DX,i).xyz; if(i<NAT){ const float3 w=VC(XT,i).xyz-VC(X0,i).xyz, u=w-VC(Y,i).xyz; pn+=0.5f*ms[i]*a*dot(u,u); f-=u*(ms[i]*a); da=max(da,dot(b,b)); db=max(db,dot(w,w)); } s1+=dot(f,b); }
            // rounding of energy is about 1e-6 of it; a smaller change is judged by the derivative at the end of the step: trapezoidal rule gives -s(slope+s1)/2
            if(!(pn<=phi-1e-4f*s*slope || (fabs(pn-phi)<4e-6f*(1.0f+fabs(phi)) && s1>-0.9998f*slope))){ s*=0.5f; if(++su.z<12) trial(S,s); else { st.x=RESTORE; LOOP(i,NN) VC(XT,i)=VC(X,i); } continue; }
            phi=pn; su.y++; if((su.w&1) || su.y>=N_INNER || da*s*s<TOL_INNER*TOL_INNER*db) st.x=RESTORE; // accepted; RESTORE: this outer step is complete
        }
        LOOP(i,NN){ VC(X,i)=VC(XT,i); VC(FH,i)=VC(FT,i); } Es=e;
        if(st.x!=TRIAL){ // end of an outer step, or a new replica
            Eo=eval_soft(S); const int new=st.x==NEW; if(new){ h=H0; tr=0.0f; } else st.y++;
            float pw=0.0f, f2=0.0f, sum=0.0f; LOOP(i,NN){ const float3 f=VC(FS,i).xyz+VC(FH,i).xyz; if(i<NAT){ const float3 v= new || ms[i]>1e11f ? (float3)(0.0f) : (VC(X,i).xyz-VC(X0,i).xyz+tr)/h; VC(V,i).xyz=v; pw+=dot(f,v); if(ms[i]>1e11f) continue; } const float ff=dot(f,f); f2=max(f2,ff); sum+=ff; }
            const float fm=sqrt(f2); if(!(sum<1e20f) || !(fabs(Es+Eo)<1e20f)) S->err|=ER_NAN;
            if(S->err || fm<fconv || st.y>=nmax){ // finished: write the result and take the next replica
                const int r=su.x; LOOP(i,NN) xout[r*NN+i]=VC(X,i); of[r]=(float2)(Es+Eo,fm); oi[r]=(int4)(S->err ? S->err : (fm<fconv ? OK_CONV : 0), st.y, st.w, S->ncore); atomic_inc(cnt+1);
                su=(int4)(atomic_inc(cnt),0,0,0); st.y=0; st.w=0; S->err=0; if(su.x<nrep){ st.x=NEW; LOOP(i,NN) VC(XT,i)=xin[su.x*NN+i]; } else st.x=IDLE; continue;
            }
            if(!new){ const float d= pw<=0.0f ? 0.0f : DAMP; LOOP(i,NAT) VC(V,i)*=d; h= pw<=0.0f ? max(h*H_DEC,H_MIN) : min(h*H_INC,H_MAX); }
            const float a=1.0f/(ACC*h*h); tr=0.0f; float ct=0.0f; LOOP(i,NAT){ const float3 dy=VC(V,i).xyz*h+VC(FS,i).xyz/(a*ms[i]); VC(DX,i).xyz=dy; tr+=dy*ms[i]; ct+=ms[i]; }
#if SURF
            tr=0.0f;
#else
            tr/=ct;
#endif
            phi=Es; LOOP(i,NN){ float4 x=VC(X,i); if(i<NAT){ const float3 dy=VC(DX,i).xyz-tr; x.xyz+=tr; VC(Y,i).xyz=dy; phi+=0.5f*ms[i]*a*dot(dy,dy); VC(X,i)=x; } VC(X0,i)=x; } su.y=0; // Y is relative to X0
        }
        { const float a=1.0f/(ACC*h*h); LOOP(i,NN) add_diag(S,i,(float3)(i<NAT ? ms[i]*a : 1e-3f)); factor(S,C); st.w++; // direction from X; A holds stiffness at X
            LOOP(i,NN) VC(R,i).xyz= i<NAT ? VC(FH,i).xyz-(VC(X,i).xyz-VC(X0,i).xyz-VC(Y,i).xyz)*(ms[i]*a) : VC(FH,i).xyz; }
        slope=solve_cg(S); s=1.0f; su.w=0; su.z=0; LOOP(i,NAT){ const float3 u=VC(X,i).xyz-VC(X0,i).xyz, b=VC(DX,i).xyz; const float bb=dot(b,b), ub=dot(u,b), uu=dot(u,u); if(uu+s*(2.0f*ub+s*bb)>DMAX*DMAX){ s=max((sqrt(ub*ub+bb*max(DMAX*DMAX-uu,0.0f))-ub)/bb,0.0f); su.w=1; } }
        if(slope>0.0f && s>=1e-3f){ st.x=TRIAL; trial(S,s); } else { st.x=RESTORE; LOOP(i,NN) VC(XT,i)=VC(X,i); } // factor() destroyed the stiffness: evaluate again at X
    }
    st.z=S->na | (S->ncore<<16); su.w|=S->err<<1; sc[id]=(float4)(h,Es,Eo,0.0f); sc[id+n1]=(float4)(phi,slope,s,0.0f); sc[id+2*n1]=(float4)(tr,0.0f); si[id]=st; si[id+n1]=su;
}
