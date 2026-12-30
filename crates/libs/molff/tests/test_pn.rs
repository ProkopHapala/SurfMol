//! Hydrogen-bond correction (`molff::pn`) against the fitting code of Paolo Nicolini and the FireCore builder, on the 10 molecules of the fit (`data/hbond_pn/mol`, typed, RESP charges).
//!  - sites:    positions of all sites vs `data/hbond_pn/ref/sites.dat` (FireCore python builder, itself within 4e-7 Å of the fitting code)
//!  - channels: vdW, Coulomb, H2, SR interaction energies of 80 acceptor-donor dimers x 55 geometries vs `data/hbond_pn/ref/channels.dat`, columns of the fitting code FitREQ_PN (float64).
//!              Geometries are made here by the recipe of FireCore tests/tMMFF/epair/test_paolo_validation.py:dimer_frames
//!  - forces:   analytical forces on atoms (site forces given back by the chain rule) vs central differences of the energy; total force and torque
use molff::pn::{PnParams, PnSystem};
use moltopo::params::Params;
use numtypes::Vec3d;
use std::collections::HashMap;
use std::path::PathBuf;

fn data() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data") }
fn v(a: [f64; 3]) -> Vec3d { Vec3d::new(a[0], a[1], a[2]) }

struct RefSite { lone: bool, host: usize, host_type: String, pos: Vec3d }
struct Mono { name: String, types: Vec<String>, q: Vec<f64>, x: Vec<Vec3d>, bonds: Vec<[i32; 2]>, sites: Vec<RefSite> }

/// Molecules with the bonds and sites of the reference builder.
fn monomers() -> Vec<Mono> {
    let text = std::fs::read_to_string(data().join("hbond_pn/ref/sites.dat")).expect("data/hbond_pn/ref/sites.dat"); let mut ms: Vec<Mono> = Vec::new();
    for line in text.lines() { let w: Vec<&str> = line.split_whitespace().collect();
        if w.len() > 2 && w[0] == "#" && w[2] == "bonds" { let s = moltopo::xyz::read_xyz(&data().join(format!("hbond_pn/mol/{}.xyz", w[1]))).unwrap();
            let bonds = w[3..].iter().map(|b| { let (i, j) = b.split_once('-').unwrap(); [i.parse().unwrap(), j.parse().unwrap()] }).collect(); ms.push(Mono { name: w[1].into(), types: s.elems, q: s.charges, x: s.apos, bonds, sites: Vec::new() }); }
        else if w[0] != "#" { let m = ms.last_mut().unwrap(); assert_eq!(m.name, w[0]); let p: Vec<f64> = w[5..8].iter().map(|s| s.parse().unwrap()).collect(); m.sites.push(RefSite { lone: w[2] == "lonepair", host: w[3].parse().unwrap(), host_type: w[4].into(), pos: v([p[0], p[1], p[2]]) }); } }
    assert_eq!(ms.len(), 10, "monomers in sites.dat"); ms
}
fn tables() -> (Params, PnParams) { let mut at = Params::new(); at.load_atom_types(data().join("AtomTypes_MMFFsp3.dat")); (at, PnParams::load(&data().join("hbond_pn/EpairTypes.dat"))) }

#[test]
fn sites_vs_firecore() {
    let (at, pn) = tables(); let mut worst = 0.0f64;
    for m in monomers() { let s = PnSystem::build(&m.types, &m.q, &m.bonds, &at, &pn); let mut x = s.scratch().x; s.place(&m.x, &mut x); let nr = s.nreal;
        assert_eq!(s.sites.len(), m.sites.len(), "{}: {} sites, reference {}: {:?}", m.name, s.sites.len(), m.sites.len(), s.sites); let (mut used, mut dmax) = (vec![false; s.sites.len()], 0.0f64);
        for (k, r) in m.sites.iter().enumerate() { // sites of one host may come in another order
            let (d, j) = s.sites.iter().enumerate().filter(|(j, t)| t.at[0] as usize == r.host && !used[*j]).map(|(j, _)| ((x[nr + j] - r.pos).norm(), j)).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or_else(|| panic!("{}: reference site {k} on atom {} ({}) has no partner; sites {:?}", m.name, r.host, r.host_type, s.sites));
            used[j] = true; dmax = dmax.max(d); let l = (x[nr + j] - m.x[r.host]).norm(); assert!((l - 1.2).abs() < 1e-12, "{}: site {j} is {l} Å from its host", m.name);
            assert!(d < 2e-6, "{}: site {k} on atom {} ({}): {:?}, reference {:?}, distance {d:.2e} Å; site {:?}", m.name, r.host, r.host_type, x[nr + j], r.pos, s.sites[j]); }
        println!("sites {:8} {:2} sites, largest distance from the reference {dmax:.2e} A", m.name, s.sites.len()); worst = worst.max(dmax); }
    println!("sites: largest distance {worst:.2e} A (reference is single precision)");
}

fn rot_axis(u: Vec3d, deg: f64, x: Vec3d) -> Vec3d { let a = deg.to_radians(); let ux = u.cross(x); x + ux * a.sin() + u.cross(ux) * (1.0 - a.cos()) }
/// Rotation that takes unit vector a to b, applied to x.
fn rot_to(a: Vec3d, b: Vec3d, x: Vec3d) -> Vec3d { let (w, c) = (a.cross(b), a.dot(b)); assert!(c > -1.0 + 1e-9, "rot_to: opposite vectors"); let wx = w.cross(x); x + wx + w.cross(wx) * (1.0 / (1.0 + c)) }

/// Donor X-H..acceptor: H on the axis of the acceptor site at distance r, the site of H pointing at the acceptor atom; the whole donor then turned by `tilt` about the acceptor.
fn dimer(a: &Mono, ia: usize, ua: Vec3d, d: &Mono, ih: usize, uh: Vec3d, r: f64, tilt: f64) -> Vec<Vec3d> {
    let mut ax = ua.cross(v([0.3, 0.5, 0.81])); ax.normalize(); let mut x = a.x.clone();
    x.extend(d.x.iter().map(|&p| rot_axis(ax, tilt, rot_to(uh, ua * -1.0, p - d.x[ih]) + ua * r) + a.x[ia])); x
}
fn join(a: &Mono, d: &Mono, at: &Params, pn: &PnParams) -> PnSystem {
    let n = a.types.len() as i32; let (mut t, mut q, mut b) = (a.types.clone(), a.q.clone(), a.bonds.clone()); t.extend(d.types.iter().cloned()); q.extend(&d.q); b.extend(d.bonds.iter().map(|p| [p[0] + n, p[1] + n])); PnSystem::build(&t, &q, &b, at, pn)
}
/// First site of a kind on a type, as the reference chose it: (host, unit direction). The reference took the direction from single-precision positions of site and host (`Mono.sites` of test_paolo_validation.py),
/// so the host is rounded the same way; with the host in double precision the axis is off by ~1e-7 rad, which is 2e-6 eV on the repulsive wall at r=1.5 Å.
fn first_site(m: &Mono, host_type: &str, lone: bool) -> (usize, Vec3d) { let s = m.sites.iter().find(|s| s.host_type == host_type && s.lone == lone).unwrap_or_else(|| panic!("{}: no site of {host_type}", m.name)); let h = m.x[s.host]; let mut u = s.pos - v([h[0] as f32 as f64, h[1] as f32 as f64, h[2] as f32 as f64]); u.normalize(); (s.host, u) }

#[test]
fn channels_vs_fit() {
    const TOL: f64 = 1e-6; // eV per term, set before the first run: the table has 7 decimals; both sides are double precision
    let (at, pn) = tables(); let ms = monomers(); let by_name: HashMap<&str, &Mono> = ms.iter().map(|m| (m.name.as_str(), m)).collect();
    let e0: HashMap<&str, [f64; 4]> = ms.iter().map(|m| { let s = PnSystem::build(&m.types, &m.q, &m.bonds, &at, &pn); let mut w = s.scratch(); let mut f = vec![v([0.0; 3]); s.nreal]; (m.name.as_str(), s.eval(&m.x, &mut f, &mut w).terms()) }).collect();
    let text = std::fs::read_to_string(data().join("hbond_pn/ref/channels.dat")).expect("data/hbond_pn/ref/channels.dat"); let names = ["vdW", "Coulomb", "H2", "SR"];
    let (mut worst, mut wline, mut n, mut emin) = ([0.0f64; 4], [String::new(), String::new(), String::new(), String::new()], 0, HashMap::<String, (f64, f64, f64)>::new()); let mut cache: Option<(String, PnSystem)> = None;
    for line in text.lines().filter(|l| !l.starts_with('#')) { let w: Vec<&str> = line.split_whitespace().collect(); assert!(w.len() == 14 && w[4] == "|" && w[9] == "|", "channels.dat: '{line}'");
        let ((an, akind), (dn, dkind)) = (w[0].split_once(':').unwrap(), w[1].split_once(':').unwrap()); let (a, d) = (by_name[an], by_name[dn]); let (r, tilt): (f64, f64) = (w[2].parse().unwrap(), w[3].parse().unwrap());
        let key = format!("{} {}", w[0], w[1]); if cache.as_ref().map_or(true, |c| c.0 != key) { cache = Some((key.clone(), join(a, d, &at, &pn))); } let s = &cache.as_ref().unwrap().1;
        let ((ia, ua), (ih, uh)) = (first_site(a, akind, true), first_site(d, dkind, false)); let x = dimer(a, ia, ua, d, ih, uh, r, tilt); let mut sc = s.scratch(); let mut f = vec![v([0.0; 3]); s.nreal]; let e = s.eval(&x, &mut f, &mut sc).terms();
        let m = emin.entry(key.clone()).or_insert((f64::INFINITY, 0.0, 0.0)); let et: f64 = (0..4).map(|k| e[k] - e0[an][k] - e0[dn][k]).sum(); if et < m.0 { *m = (et, r, tilt); }
        for k in 0..4 { let (mine, fit): (f64, f64) = (e[k] - e0[an][k] - e0[dn][k], w[10 + k].parse().unwrap()); let dev = (mine - fit).abs(); if dev > worst[k] { worst[k] = dev; wline[k] = format!("{key} r={r} tilt={tilt}: here {mine:.7} fit {fit:.7}"); } } n += 1; }
    println!("channels: {n} geometries of {} dimers; largest |here - fitting code| per term:", emin.len()); for k in 0..4 { println!("  {:8} {:.2e} eV   at {}", names[k], worst[k], wline[k]); }
    for key in ["H2O:O1 H2O:H7", "C5H5N:N3 H2O:H7", "NH3:N1 H2O:H7", "HCN:N2 HCN:H2", "HCONH2:O3 HCONH2:H6", "HCOOH:O4 HCOOH:H8"] { let (e, r, t) = emin[key]; println!("  lowest scanned energy {key:22} {:8.1} meV at r={r} A tilt={t}", e * 1e3); }
    assert_eq!(n, 4400, "geometries in channels.dat"); for k in 0..4 { assert!(worst[k] < TOL, "{} differs from the fitting code by {:.2e} eV (tolerance {TOL:.0e}) at {}", names[k], worst[k], wline[k]); }
}

#[test]
fn forces_fd() {
    let (at, pn) = tables(); let ms = monomers(); let by_name: HashMap<&str, &Mono> = ms.iter().map(|m| (m.name.as_str(), m)).collect(); let h = 1e-5;
    // every kind of site takes part: water, hydroxyl (Tetra), carbonyl of acid, amide, imide (Carbonyl), pyridine, imine (Planar), nitrile, all donor H (Axial), ammonia (Pyramid)
    for (an, ak, dn, dk) in [("H2O", "O1", "H2O", "H7"), ("C5H5N", "N3", "H2O", "H7"), ("HCN", "N2", "HCN", "H2"), ("NH3", "N1", "HCN", "H2"), ("CH2NH", "N4", "H2O", "H7"), ("HCONH2", "O3", "HCONH2", "H6"), ("HCOOH", "O4", "HCOOH", "H8"), ("HCOOH", "O2", "NH3", "H1"), ("C4H3NO2", "O3", "C4H5N", "H4"), ("CH2O", "O3", "CH2NH", "H3")] {
        let (a, d) = (by_name[an], by_name[dn]); let s = join(a, d, &at, &pn); let ((ia, ua), (ih, uh)) = (first_site(a, ak, true), first_site(d, dk, false)); let mut x = dimer(a, ia, ua, d, ih, uh, 1.9, 20.0); let n = x.len();
        for (i, p) in x.iter_mut().enumerate() { let t = i as f64; p.add(v([(t * 1.3).sin(), (t * 2.1 + 1.0).sin(), (t * 0.7 + 2.0).sin()]) * 0.03); } // off the symmetric geometry, so no derivative vanishes by symmetry
        let mut w = s.scratch(); let mut f = vec![v([0.0; 3]); n]; let e = s.eval(&x, &mut f, &mut w); let (mut dmax, mut fmax, mut at_) = (0.0f64, 0.0f64, (0, 0, 0.0, 0.0)); let mut dummy = vec![v([0.0; 3]); n];
        for i in 0..n { for c in 0..3 { let x0 = x[i][c]; x[i][c] = x0 + h; let ep = s.eval(&x, &mut dummy, &mut w).total(); x[i][c] = x0 - h; let em = s.eval(&x, &mut dummy, &mut w).total(); x[i][c] = x0; let fd = -(ep - em) / (2.0 * h); fmax = fmax.max(f[i][c].abs()); if (fd - f[i][c]).abs() > dmax { dmax = (fd - f[i][c]).abs(); at_ = (i, c, f[i][c], fd); } } }
        let (mut ft, mut tq) = (v([0.0; 3]), v([0.0; 3])); for i in 0..n { ft.add(f[i]); tq.add(x[i].cross(f[i])); }
        println!("forces {an:8}:{ak}..{dk}:{dn:8} E={:9.5} eV  sites {:2}  max|F|={fmax:8.4}  max|F-FD|={dmax:.1e} eV/A (atom {} xyz[{}]: {:.8} vs {:.8})  |sum F|={:.1e}  |torque|={:.1e}", e.total(), s.sites.len(), at_.0, at_.1, at_.2, at_.3, ft.norm(), tq.norm());
        assert!(dmax < 2e-8 * (1.0 + fmax), "{an}..{dn}: force of atom {} component {} is {:.9}, central difference {:.9}", at_.0, at_.1, at_.2, at_.3); assert!(ft.norm() < 1e-11 && tq.norm() < 1e-10, "{an}..{dn}: total force {:.2e}, total torque {:.2e}", ft.norm(), tq.norm());
    }
}
