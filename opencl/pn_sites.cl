// pn_sites.cl - sites of the hydrogen-bond correction as functions of atom positions. Same formulas as crates/libs/molff/src/pn/sites.rs (CPU, authoritative); host: crates/libs/oclff/src/pn.rs
//
// Sites are not integrated. Around the unchanged pair kernels of FireCore (relax_nonbond_pn.cl, relax_epair.cl), which see atoms and sites as particles:
//   placeSites    before them: one work-item per site and replica; reads its 2-4 atoms, writes its position (one float4)
//   projectSites  after them:  one work-item per atom and replica; for every site the atom takes part in it recomputes the transfer of the force and takes its own share. Gather only, no atomics.
// A site force F acts on the atoms as J^T F, J = d(site)/d(atoms): only the placement formula is differentiated (normalizations and cross products), no energy term.
// Tables of sites are shared by replicas: sat[k] = atoms (host, then 1-3 that give the direction, -1 unused), spar[k] = (kind, sign, 0, 0); alist[i*MAXS+s] = 4*site + position of atom i in sat[site], -1 ends the list.
// Kinds as molff::pn::SiteKind: 0 Axial, 1 Tetra, 2 Planar, 3 Pyramid, 4 Carbonyl. A direction that is not defined (linear host, atoms on one point) gives NaN, which the host reports.
// Host defines: MAXS

#define C13 0.5773502691896258f
#define C23 0.816496580927726f
#define C34 0.8660254037844386f

typedef struct { float3 n; float il; } Dir; // unit vector, inverse length of the vector it came from
inline Dir unit(float3 v){ Dir d; d.il=rsqrt(dot(v,v)); d.n=v*d.il; return d; }
inline float3 uback(Dir d, float3 g){ return (g-d.n*dot(d.n,g))*d.il; } // gradient with respect to v of a function of v/|v|, from its gradient g with respect to v/|v|
#define BB(i,j,d,g) { float3 v_=uback(d,g); o[j]+=v_; o[i]-=v_; }      // the same for the bond direction from x[i] to x[j]

// Unit direction host -> site from positions x[0..4] of sat. back: adds (dd/dx)^T g to o[0..4]. For c = a x b: g_a = b x g_c, g_b = g_c x a.
inline float3 site_dir(int kind, float sg, const float3* x, int has3, int back, float3 g, float3* o){
    if(kind==0){ Dir h0=unit(x[1]-x[0]); if(back) BB(0,1,h0,-g); return -h0.n; }
    if(kind<3){ // c: bisector of the two bonds, b: normal of their plane
        Dir h0=unit(x[1]-x[0]), h1=unit(x[2]-x[0]), c=unit(h0.n+h1.n), b=unit(cross(h0.n,h1.n)); float kc=(kind==2)?-1.0f:-C13, kb=(kind==2)?0.0f:sg*C23;
        if(back){ float3 gs=uback(c,g*kc), gw=uback(b,g*kb); BB(0,1,h0,gs+cross(h1.n,gw)); BB(0,2,h1,gs+cross(gw,h0.n)); }
        return c.n*kc+b.n*kb; }
    if(kind==3){ // normal of the plane through the ends of the three bond directions, on the side away from them
        Dir h0=unit(x[1]-x[0]), h1=unit(x[2]-x[0]), h2=unit(x[3]-x[0]); float3 p=h1.n-h0.n, q=h2.n-h0.n; Dir n=unit(cross(p,q)); float s=dot(n.n,h0.n+h1.n+h2.n)>0.0f?-1.0f:1.0f;
        if(back){ float3 gw=uback(n,g*s), gp=cross(q,gw), gq=cross(gw,p); BB(0,2,h1,gp); BB(0,3,h2,gq); BB(0,1,h0,-(gp+gq)); }
        return n.n*s; }
    // 4: u host -> C; p normal of the plane of C from its bonds; l = p x u in that plane across the bond; d = -u/2 + sg (sqrt(3)/2) l
    Dir u=unit(x[1]-x[0]), g0=unit(x[2]-x[1]), g1=g0; float3 go=-u.n, pa=go, pb=g0.n; if(has3){ g1=unit(x[3]-x[1]); pa=g0.n-go; pb=g1.n-go; }
    Dir p=unit(cross(pa,pb)), l=unit(cross(p.n,u.n));
    if(back){ float3 glw=uback(l,g*(sg*C34)), gu=g*-0.5f+cross(glw,p.n), gw=uback(p,cross(u.n,glw)), gpa=cross(pb,gw), gpb=cross(gw,pa);
        if(has3){ gu+=gpa+gpb; BB(1,2,g0,gpa); BB(1,3,g1,gpb); }else{ gu-=gpa; BB(1,2,g0,gpb); }
        BB(0,1,u,gu); }
    return u.n*-0.5f+l.n*(sg*C34);
}
#define LOAD_SITE(k) int4 a=sat[k]; float4 sp=spar[k]; float3 x[4]; x[0]=apos[i0+a.x].xyz; x[1]=apos[i0+a.y].xyz; x[2]= a.z>=0 ? apos[i0+a.z].xyz : (float3)(0.0f); x[3]= a.w>=0 ? apos[i0+a.w].xyz : (float3)(0.0f);

// n: particles of a replica (atoms, then sites), L: distance of a site from its host
__kernel void placeSites(int n, int nreal, int ns, float L, __global float4* apos, __global const int4* sat, __global const float4* spar){
    int k=get_global_id(0), i0=get_global_id(1)*n; if(k>=ns) return;
    LOAD_SITE(k) float3 o[4]; float3 d=site_dir((int)sp.x,sp.y,x,a.w>=0,0,(float3)(0.0f),o);
    apos[i0+nreal+k]=(float4)(x[0]+d*L,0.0f);
}

// Forces of sites are left as they are (rows nreal.. of aforce); energy in .w is not touched.
__kernel void projectSites(int n, int nreal, float L, __global const float4* apos, __global float4* aforce, __global const int4* sat, __global const float4* spar, __global const int* alist){
    int i=get_global_id(0), i0=get_global_id(1)*n; if(i>=nreal) return; float3 f=(float3)(0.0f);
    for(int s=0;s<MAXS;s++){ int c=alist[i*MAXS+s]; if(c<0) break; int k=c>>2, r=c&3;
        LOAD_SITE(k) float3 fs=aforce[i0+nreal+k].xyz; float3 o[4]; o[0]=(float3)(0.0f); o[1]=o[0]; o[2]=o[0]; o[3]=o[0]; o[0]=fs;
        site_dir((int)sp.x,sp.y,x,a.w>=0,1,fs*L,o); f+=o[r]; }
    float4 fa=aforce[i0+i]; fa.xyz+=f; aforce[i0+i]=fa;
}
