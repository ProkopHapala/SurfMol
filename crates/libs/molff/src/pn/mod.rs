//! Hydrogen-bond correction of Paolo Nicolini (fit FitREQ_PN, in FireCore called PN or epair correction): a complete non-bonded model, not an addition to Lennard-Jones.
//!   atom - atom:  Morse + point Coulomb + H2 (attractive branch of Morse stronger for donor-acceptor pairs)   `laws::morse_q_h2`
//!   site - atom:  SR3, short-range, spherical                                                               `laws::sr3`
//!   site - site:  nothing
//! Sites are charge-neutral points 1.2 Å from their host: lone pairs of O and N, and one beyond each donor H along the X-H bond. Parameters: `data/hbond_pn/EpairTypes.dat` (`params`),
//! atom types with R, E in `data/AtomTypes_MMFFsp3.dat`, charges from the input (the fit used RESP).
//! Particles = atoms 0..nreal, then sites. `PnSystem::eval_particles` takes positions of all of them, as the OpenCL kernels do (`oclff::pn`). `sites` makes the sites from types and bonds,
//! places them from the positions of atoms and gives their forces back to the atoms, so the rest of the program sees a force field of atoms only.
//! Reference: FireCore cpp/common/molecular/{PNNonBond.h,EpairSR.h}, doc/topical_audit/hbond_epair_correction.md; tests against the fitting code: `tests/test_pn.rs`.
use numtypes::Vec3d;

pub mod laws;
pub mod params;
pub mod sites;
pub mod springs; // sites as particles: bonded terms that hold them, for UFF; those of MMFFsp3 are in mmffsp3.rs
pub mod bench;   // systems for tests and the benchmark
pub use params::{PnConfig, PnParams, PnType};

pub const EXCL_MAX: usize = 16; // excluded partners per particle, as in the kernels

/// How the direction d of a site follows from the atoms `Site::at`; position = host + l_epair d. h_k: unit vectors from the host to its neighbours.
/// Ported from FireCore pyBall/OCL/MMFF.py:makeConfGeom, toMMFFsp3_loc_PN (which follow FitREQ_PN of the fit).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SiteKind {
    Axial,    // at = [host, n0]: d = -h0. Beyond a donor H; lone pair of nitrile N
    Pyramid,  // at = [host, n0, n1, n2]: normal of the plane through the tips of h0, h1, h2, on the side away from them. Amine N
    Tetra,    // at = [host, n0, n1]: d = c/√3 + sign b √(2/3), c = -(h0+h1)/|h0+h1|, b = h0×h1/|h0×h1|. Water, hydroxyl O: two sites
    Planar,   // at = [host, n0, n1]: d = c. Pyridine, imine N
    Carbonyl, // at = [host, C, m0, m1], m: the other neighbours of C: d = h0/2... see sites.rs: 120° from the C=O bond in the plane of C. Two sites
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site { pub kind: SiteKind, pub sign: f64, pub at: [i32; 4] } // sign = ±1 tells the two sites of `Tetra` and `Carbonyl` apart; unused atoms -1

/// Energy by terms, as the fit reports them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PnEnergy { pub vdw: f64, pub coul: f64, pub h2: f64, pub sr: f64 }
impl PnEnergy { pub fn total(&self) -> f64 { self.vdw + self.coul + self.h2 + self.sr } pub fn terms(&self) -> [f64; 4] { [self.vdw, self.coul, self.h2, self.sr] } }

/// One system of atoms and sites with all parameters. Arrays have one row per particle, atoms first.
#[derive(Clone, Debug)]
pub struct PnSystem {
    pub nreal: usize, pub cfg: PnConfig,
    pub reqs: Vec<[f64; 4]>, // [R, sqrt(E), Q, H_real]; sites: zeros
    pub sr: Vec<[f64; 4]>,   // sites: [R_epair, H_epair, 0, 0]; atoms: [0, 0, H_real, 0]. Layout of the kernels' srParams
    pub excl: Vec<i32>,      // EXCL_MAX per particle: partners that do not interact, ascending, then -1
    pub sites: Vec<Site>,    // empty if the sites are placed by the caller
}

/// Partners at most two bonds apart, for all particles; `edges`: bonds of atoms and host-site links. So a site does not act on its host nor on the host's neighbours.
/// As FireCore pyBall/OCL/MMFF.py:_make_excl_pn
pub fn make_excl(n: usize, edges: &[(u32, u32)]) -> Vec<i32> {
    let mut ng = vec![Vec::<u32>::new(); n]; for &(a, b) in edges { assert!((a as usize) < n && (b as usize) < n && a != b, "pn::make_excl: edge {a}-{b} of {n} particles"); ng[a as usize].push(b); ng[b as usize].push(a); }
    let mut excl = vec![-1i32; n * EXCL_MAX];
    for i in 0..n { let mut s: Vec<u32> = ng[i].iter().flat_map(|&j| ng[j as usize].iter().copied().chain([j])).filter(|&j| j as usize != i).collect(); s.sort_unstable(); s.dedup();
        assert!(s.len() <= EXCL_MAX, "pn::make_excl: particle {i} has {} partners within two bonds, the table holds {EXCL_MAX}: {s:?}", s.len()); for (k, j) in s.iter().enumerate() { excl[i * EXCL_MAX + k] = *j as i32; } }
    excl
}

impl PnSystem {
    /// From arrays made elsewhere, sites placed by the caller. Checks what the laws rely on.
    pub fn from_parts(nreal: usize, reqs: Vec<[f64; 4]>, sr: Vec<[f64; 4]>, edges: &[(u32, u32)], cfg: PnConfig) -> Self {
        let n = reqs.len(); assert!(nreal <= n && sr.len() == n, "PnSystem::from_parts: {nreal} atoms, {n} rows of reqs, {} of sr", sr.len());
        for i in 0..n { assert!(reqs[i].iter().chain(&sr[i]).all(|v| v.is_finite()), "PnSystem::from_parts: particle {i}: reqs {:?} sr {:?}", reqs[i], sr[i]);
            if i < nreal { assert!(sr[i][0] == 0.0 && sr[i][1] == 0.0 && sr[i][2] == reqs[i][3] && reqs[i][0] > 0.0, "PnSystem::from_parts: atom {i}: reqs {:?} sr {:?}; needs R>0 and the same H_real in both", reqs[i], sr[i]); }
            else { assert!(reqs[i] == [0.0; 4] && sr[i][2] == 0.0 && sr[i][0] > 0.0, "PnSystem::from_parts: site {i}: reqs {:?} sr {:?}; needs no R, E, Q, H and R_epair>0", reqs[i], sr[i]); } }
        Self { nreal, cfg, reqs, sr, excl: make_excl(n, edges), sites: Vec::new() }
    }
    pub fn nsites(&self) -> usize { self.reqs.len() - self.nreal }
    /// Energy of all pairs at positions `x` of all particles; adds forces to `f`. Every pair once, O(N²): the reference, not for large systems.
    pub fn eval_particles(&self, x: &[Vec3d], f: &mut [Vec3d]) -> PnEnergy {
        let (n, nr, c) = (self.reqs.len(), self.nreal, &self.cfg); assert!(x.len() == n && f.len() == n, "PnSystem::eval_particles: {} positions, {} forces, {n} particles", x.len(), f.len()); let (r2d, mut e) = (c.rdamp * c.rdamp, PnEnergy::default());
        for i in 0..nr { let row = &self.excl[i * EXCL_MAX..(i + 1) * EXCL_MAX]; let mut k = 0;
            for j in i + 1..n { while k < EXCL_MAX && row[k] >= 0 && (row[k] as usize) < j { k += 1; } if k < EXCL_MAX && row[k] == j as i32 { continue; }
                let dp = x[j] - x[i]; let fi = if j < nr { let (t, fi) = laws::morse_q_h2(dp, self.reqs[i], self.reqs[j], c.alpha, r2d); e.vdw += t[0]; e.coul += t[1]; e.h2 += t[2]; fi }
                    else { let (t, fi) = laws::sr3(dp, c.s_epairs * self.sr[j][1] * self.sr[i][2], self.sr[j][0], c.sr_cut); e.sr += t; fi };
                f[i].add(fi); f[j].sub(fi); } }
        assert!(e.total().is_finite(), "PnSystem::eval_particles: energy not finite: {e:?}"); e
    }
}
