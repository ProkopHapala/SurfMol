// rot_solvers.cl - isolated single-precision solvers of the per-atom Wahba problem, for benchmarking (NOT wired to any forcefield).
//
//   R* = argmax_R tr(R^T H),   H = Sum_k w_k d_k r_k^T   (d = x_j - x_i world, r = body-frame port arm; NO centroid subtraction)
//
// Must be compiled together with RRsp3.cl, i.e. source = RRsp3.cl + rot_solvers.cl; it reuses its helpers (mat3_*, apply_K_matrix, quat_*, solve_3x3).
// `*_current` reproduce the math of the kernels in RRsp3.cl verbatim; the others are candidates for replacement.
// Driver: scripts/bench_raff_gpu.py ; results: doc/topical_audit/rigid_atom_gpu.md

inline void wahba_H(const float3* P, const float3* D, const float* w, float* H){ for(int i=0;i<9;i++) H[i]=0.0f; for(int k=0;k<4;k++) mat3_outer_add(H, w[k], D[k], P[k]); }
inline void transpose3(const float* A, float* B){ B[0]=A[0];B[1]=A[3];B[2]=A[6]; B[3]=A[1];B[4]=A[4];B[5]=A[7]; B[6]=A[2];B[7]=A[5];B[8]=A[8]; }
inline float frob2(const float* A){ float s=0; for(int i=0;i<9;i++) s+=A[i]*A[i]; return s; }

inline void newton_schulz(float* R, int niter){
    float Rt[9], M[9], T[9];
    for(int it=0; it<niter; it++){
        transpose3(R,Rt); mat3_mul(Rt,R,M);
        for(int i=0;i<9;i++) T[i]=-M[i];
        T[0]+=3.0f; T[4]+=3.0f; T[8]+=3.0f;
        mat3_mul(R,T,M);
        for(int i=0;i<9;i++) R[i]=0.5f*M[i];
    }
}

// --- as in compute_ports_cluster_rigid_shapematch
inline float4 rot_polar_current(const float3* P, const float3* D, const float* w, float4 q){
    float A[9]; wahba_H(P,D,w,A);
    float nF=frob2(A), s=(nF>1e-12f)? native_rsqrt(nF)*1.7f : 1.0f;
    for(int i=0;i<9;i++) A[i]*=s;
    newton_schulz(A,4);
    return mat3_to_quat(A);
}
// --- polar with (1) row-major->quat convention fixed, (2) rank completion: H += cof(H) supplies the missing u3 v3^T of planar/2-port atoms and enforces det>0
inline float4 rot_polar_fixed(const float3* P, const float3* D, const float* w, float4 q){
    float A[9]; wahba_H(P,D,w,A);
    float s=native_rsqrt(frob2(A)+1e-30f); for(int i=0;i<9;i++) A[i]*=s;
    float3 a=(float3)(A[0],A[1],A[2]), b=(float3)(A[3],A[4],A[5]), c=(float3)(A[6],A[7],A[8]);
    float3 ca=cross(b,c), cb=cross(c,a), cc=cross(a,b);
    a+=ca; b+=cb; c+=cc;
    s=1.7f*native_rsqrt(dot(a,a)+dot(b,b)+dot(c,c)); a*=s; b*=s; c*=s;
    float R[9]={a.x,a.y,a.z,b.x,b.y,b.z,c.x,c.y,c.z}, Rt[9];
    newton_schulz(R,NITER);
    transpose3(R,Rt); return mat3_to_quat(Rt);
}
// --- as in compute_optimal_rotation_eigen (centroid subtracted, unshifted power iteration)
inline float4 rot_power_current(const float3* P, const float3* D, const float* w, float4 q){
    float3 c=0; float sw=0; for(int k=0;k<4;k++){ c+=D[k]*w[k]; sw+=w[k]; } c*=1.0f/sw;
    float3 Dc[4]; for(int k=0;k<4;k++) Dc[k]=D[k]-c;
    float S[9]; wahba_H(P,Dc,w,S);
    for(int it=0;it<4;it++) q=normalize(apply_K_matrix(S[0],S[1],S[2],S[3],S[4],S[5],S[6],S[7],S[8],q));
    return q;
}
// --- power iteration with correct convention, no centroid, and shift making K positive semidefinite (|lambda_min| <= sqrt3 |H|_F)
inline float4 rot_power_shifted(const float3* P, const float3* D, const float* w, float4 q){
    float S[9]; wahba_H(D,P,w,S);  // S = H^T
    float sh=1.7320508f*sqrt(frob2(S));
    for(int it=0;it<NITER;it++) q=normalize(apply_K_matrix(S[0],S[1],S[2],S[3],S[4],S[5],S[6],S[7],S[8],q)+q*sh);
    return q;
}
// --- cyclic Jacobi on Davenport K (f32 port of raff.rs::dominant_eigenvector_sym4)
inline float4 rot_jacobi4(const float3* P, const float3* D, const float* w, float4 q0){
    float S[9]; wahba_H(D,P,w,S);
    float s=native_rsqrt(frob2(S)+1e-30f); for(int i=0;i<9;i++) S[i]*=s;
    float K[4][4], V[4][4];
    K[0][0]=S[0]+S[4]+S[8]; K[1][1]=S[0]-S[4]-S[8]; K[2][2]=S[4]-S[0]-S[8]; K[3][3]=S[8]-S[0]-S[4];
    K[0][1]=K[1][0]=S[5]-S[7]; K[0][2]=K[2][0]=S[6]-S[2]; K[0][3]=K[3][0]=S[1]-S[3];
    K[1][2]=K[2][1]=S[1]+S[3]; K[1][3]=K[3][1]=S[2]+S[6]; K[2][3]=K[3][2]=S[5]+S[7];
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) V[i][j]=(i==j)?1.0f:0.0f;
    for(int sweep=0; sweep<NITER; sweep++) for(int p=0;p<3;p++) for(int r=p+1;r<4;r++){
        float apq=K[p][r]; if(fabs(apq)<1e-12f) continue;
        float tau=(K[r][r]-K[p][p])/(2.0f*apq);
        float t=copysign(1.0f,tau)/(fabs(tau)+sqrt(1.0f+tau*tau)), c=rsqrt(1.0f+t*t), sn=t*c;
        K[p][p]-=t*apq; K[r][r]+=t*apq; K[p][r]=K[r][p]=0.0f;
        for(int i=0;i<4;i++){
            if(i!=p && i!=r){ float x=K[i][p], y=K[i][r]; K[i][p]=K[p][i]=c*x-sn*y; K[i][r]=K[r][i]=sn*x+c*y; }
            float x=V[i][p], y=V[i][r]; V[i][p]=c*x-sn*y; V[i][r]=sn*x+c*y;
        }
    }
    int m=0; for(int i=1;i<4;i++) if(K[i][i]>K[m][m]) m=i;
    return normalize((float4)(V[1][m],V[2][m],V[3][m],V[0][m]));
}
// --- as in compute_ports_cluster_rigid_substep_optimized (Gauss-Newton Hessian, absolute 1e-8 damping)
inline float4 rot_newton_current(const float3* P, const float3* D, const float* w, float4 q){
    for(int it=0; it<NITER; it++){
        float3 t=0, H0=0, H1=0, H2=0;
        for(int k=0;k<4;k++){ if(w[k]<=0.0f) continue; float3 r=quat_rotate(q,P[k]); t+=cross(r,D[k]-r)*w[k]; add_hessian_rr(&H0,&H1,&H2,w[k],r); }
        H0.x+=1e-8f; H1.y+=1e-8f; H2.z+=1e-8f;
        q=apply_delta_rot(q, solve_3x3(H0,H1,H2,t));
    }
    return q;
}
// torque g = Sum w (R r) x d and curvature matrix from A = H R^T (three quaternion rotations; ports no longer needed)
inline float3 so3_grad(float3 h0, float3 h1, float3 h2, float4 q, float3* a, float3* b, float3* c){
    *a=quat_rotate(q,h0); *b=quat_rotate(q,h1); *c=quat_rotate(q,h2);
    return (float3)((*c).y-(*b).z, (*a).z-(*c).x, (*b).x-(*a).y);
}
inline float4 quat_small(float4 q, float3 w){ return normalize(quat_mul((float4)(w*0.5f,1.0f),q)); } // no trig, exact to O(w^3)
// --- warm-started exact Newton on SO(3): (tr(A) I - sym(A)) w = g ; damping relative to |H|; safe gradient step where not positive definite
inline float4 rot_newton_so3(const float3* P, const float3* D, const float* w, float4 q){
    float H[9]; wahba_H(P,D,w,H);
    float s=native_rsqrt(frob2(H)+1e-30f);
    float3 h0=(float3)(H[0],H[1],H[2])*s, h1=(float3)(H[3],H[4],H[5])*s, h2=(float3)(H[6],H[7],H[8])*s;
    for(int it=0; it<NITER; it++){
        float3 a,b,c, g=so3_grad(h0,h1,h2,q,&a,&b,&c);
        float tr=a.x+b.y+c.z, e=1e-4f, xy=-0.5f*(a.y+b.x), xz=-0.5f*(a.z+c.x), yz=-0.5f*(b.z+c.y);
        float3 B0=(float3)(tr-a.x+e,xy,xz), B1=(float3)(xy,tr-b.y+e,yz), B2=(float3)(xz,yz,tr-c.z+e);
        float m2=B0.x*B1.y-xy*xy, det=dot(B0,cross(B1,B2));
        float3 om=(B0.x>0.0f && m2>0.0f && det>1e-7f) ? solve_3x3(B0,B1,B2,g) : g*(1.0f/(fabs(tr)+0.3f));
        q=quat_small(q,om);
    }
    return q;
}
// --- Mueller et al. 2016: w = g/|tr A|, cheapest iteration, linear convergence
inline float4 rot_mueller(const float3* P, const float3* D, const float* w, float4 q){
    float H[9]; wahba_H(P,D,w,H);
    float3 h0=(float3)(H[0],H[1],H[2]), h1=(float3)(H[3],H[4],H[5]), h2=(float3)(H[6],H[7],H[8]);
    for(int it=0; it<NITER; it++){ float3 a,b,c, g=so3_grad(h0,h1,h2,q,&a,&b,&c); q=quat_small(q, g/(fabs(a.x+b.y+c.z)+1e-9f)); }
    return q;
}
// --- FOAM (Markley 1993): scalar Newton for lambda=s1+s2+s3, then closed-form R; no warm start, always det=+1
inline float4 rot_foam(const float3* P, const float3* D, const float* w, float4 q){
    float H[9]; wahba_H(P,D,w,H);
    float s=native_rsqrt(frob2(H)+1e-30f); for(int i=0;i<9;i++) H[i]*=s;     // |H|_F = 1
    float3 a=(float3)(H[0],H[1],H[2]), b=(float3)(H[3],H[4],H[5]), c=(float3)(H[6],H[7],H[8]);
    float3 ca=cross(b,c), cb=cross(c,a), cc=cross(a,b);
    float det=dot(a,ca), adj2=dot(ca,ca)+dot(cb,cb)+dot(cc,cc), l=1.7320508f;
    for(int it=0; it<NITER; it++){ float u=l*l-1.0f, f=u*u-8.0f*l*det-4.0f*adj2, df=4.0f*l*u-8.0f*det; if(fabs(df)<1e-6f) break; l-=f/df; }
    float kap=0.5f*(l*l-1.0f), iz=1.0f/(kap*l-det+1e-12f), Ht[9], HHt[9], C[9];
    transpose3(H,Ht); mat3_mul(H,Ht,HHt); mat3_mul(HHt,H,C);
    float cof[9]={ca.x,ca.y,ca.z,cb.x,cb.y,cb.z,cc.x,cc.y,cc.z}, R[9], Rt[9];
    for(int i=0;i<9;i++) R[i]=((kap+1.0f)*H[i]+l*cof[i]-C[i])*iz;
    transpose3(R,Rt); return mat3_to_quat(Rt);
}
inline float4 rot_null(const float3* P, const float3* D, const float* w, float4 q){ return (float4)(D[0].x+P[0].x*w[0],D[1].y+P[1].x*w[1],D[2].z+P[2].x*w[2],D[3].x+P[3].x*w[3])+q; } // loads + loop only

// NREP>1 repeats the solve with targets perturbed by the previous result (~1e-9), so the compiler cannot hoist or skip any part of it.
__kernel void bench_rot(__global const float4* ports, __global const float4* targ, __global const float4* q0, __global float4* qout){
    int i=get_global_id(0);
    float3 P[4], D[4]; float w[4];
    for(int k=0;k<4;k++){ float4 p=ports[i*4+k]; P[k]=p.xyz; w[k]=p.w; D[k]=targ[i*4+k].xyz; }
    float4 qi=q0[i], q=qi;
    for(int r=0;r<NREP;r++){ if(r>0){ for(int k=0;k<4;k++) D[k]+=q.xyz*1e-9f; } q=SOLVER(P,D,w,qi); }
    qout[i]=q;
}

// ---- cost of extended precision in the pair loop: harmonic pair force over one 64-atom group -------------------------------------
// f32: plain; hilo: x = hi + lo (two floats), d=(hj-hi)+(lj-li) recovers the lost bits for 3 extra subtractions; f64: native double
__kernel void pair_f32(__global const float4* hi, __global const float4* lo, __global float4* out){
    int l=get_local_id(0), g=get_global_id(0); __local float4 L[64]; L[l]=hi[g]; barrier(CLK_LOCAL_MEM_FENCE);
    float3 f=0, p=L[l].xyz; for(int r=0;r<NREP;r++){ for(int j=0;j<64;j++){ float3 d=L[j].xyz-p; float r2=dot(d,d)+1e-6f; f+=d*(1.0f-3.0f*rsqrt(r2)); } p+=f*1e-9f; }
    out[g]=(float4)(f,0);
}
__kernel void pair_hilo(__global const float4* hi, __global const float4* lo, __global float4* out){
    int l=get_local_id(0), g=get_global_id(0); __local float4 L[64], M[64]; L[l]=hi[g]; M[l]=lo[g]; barrier(CLK_LOCAL_MEM_FENCE);
    float3 f=0, p=L[l].xyz, q=M[l].xyz; for(int r=0;r<NREP;r++){ for(int j=0;j<64;j++){ float3 d=(L[j].xyz-p)+(M[j].xyz-q); float r2=dot(d,d)+1e-6f; f+=d*(1.0f-3.0f*rsqrt(r2)); } q+=f*1e-9f; }
    out[g]=(float4)(f,0);
}
#ifdef USE_F64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void pair_f64(__global const float4* hi, __global const float4* lo, __global float4* out){
    int l=get_local_id(0), g=get_global_id(0); __local double4 L[64]; L[l]=convert_double4(hi[g])+convert_double4(lo[g]); barrier(CLK_LOCAL_MEM_FENCE);
    double3 f=0, p=L[l].xyz; for(int r=0;r<NREP;r++){ for(int j=0;j<64;j++){ double3 d=L[j].xyz-p; double r2=dot(d,d)+1e-6; f+=d*(1.0-3.0/sqrt(r2)); } p+=f*1e-9; }
    out[g]=(float4)(convert_float3(f),0);
}
#endif
