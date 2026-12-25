//! raff3d_view — interactive 3D reactive-RAFF sandbox (quaternion rigid atoms,
//! emergent bonds from `raff_reactive::pair_math`).
//!
//! Scenes are Rhai scripts (data/scenes/raff3d_*.rhai) — edit the file, press R
//! to reload, NO recompile needed. API: atom(x,y,z,"sp3"|"sp2"|"sp1"|"h") /
//! pinned(...) / random(n,seed,r,typ) (uniform sphere) / box(x0,y0,z0,x1,y1,z1,k) /
//! grid(dx) / field(bool) / a(v),b(v) param overrides.
//!
//! Field = z-slice probe-atom energy E(x,y,z=slice_z) vs all atoms.
//! Drag atoms with LMB (spring to mouse ray, k=30); pinned atoms never move.
//! Space=run/pause R=reload A=add sp3 atom B=bonds T=ports F=field G=grid cells
//! (PIC viz: faint all + blue occupied + amber stencil of selected/dragged atom,
//! thin rcut interaction lines).
//! Shift+LMB=pan RMB=orbit wheel=zoom.
//! Run: cargo run --release -p editor --bin raff3d_view [--scene file.rhai] [--shot out.png --frames N]

use std::cell::RefCell;
use std::rc::Rc;

use molff::raff::{self, BoxCfg, RaffConfig, RaffState, RaffTopology};
use molff::raff_reactive::{pair_math, set_reactive_inertia, ReactParams, Reactive, REACT_PEX_M};
use molgui::gui::view::{cam_mouse, mouse_at_depth, rgba, spring_ray, v3, v3d, ProbeMap, LW};
use numtypes::{Quat4d, Vec3d, VEC3D_ZERO};
use slimgl::{sys::key, view3d::ray_sphere, *};
use spacc::uniform_grid::Grid3;

#[path = "../scenes.rs"] mod scenes;
use scenes::{eatom_color, Rng, Scenes};

const FIELD_N: usize = 192;
const FIELD_EXT: f64 = 6.0;
const PICK_R: f32 = 0.5;
const K_SPRING: f64 = 30.0;
const E_BOND: f64 = -0.15;      // emerged-bond display threshold (well depth ~ -1)

/// Probe atom for the field slice: point atom (no ports), r_cov=0.4.
const PROBE: ReactParams = ReactParams { r_cov: 0.4, a: 1.0, b: 0.9 };

/// Atom flavor: port geometry + default covalent radius.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Typ { Sp3, Sp2, Sp1, H }
impl Typ {
    fn parse(s: &str) -> Self { match s { "sp3" => Self::Sp3, "sp2" => Self::Sp2, "sp1" => Self::Sp1, "h" => Self::H, _ => panic!("unknown atom type '{s}' — expected sp3|sp2|sp1|h") } }
    fn r_cov(self) -> f64 { match self { Self::Sp3 => 0.77, Self::Sp2 => 0.73, Self::Sp1 => 0.66, Self::H => 0.37 } }
    fn radius(self) -> f32 { match self { Self::H => 0.25, _ => 0.35 } }
    fn set_geo(self, topo: &mut RaffTopology, i: usize) { match self { Self::Sp3 => topo.set_sp3(i), Self::Sp2 => topo.set_sp2(i), Self::Sp1 => topo.set_sp1(i), Self::H => topo.set_1port(i, Vec3d::new(1.0, 0.0, 0.0)) } }
}

/// Wireframe of grid cell `c`: lo = origin + unravel(c)*dx, hi = lo + dx.
fn cell_box(l: &mut Lines, g: &Grid3, c: usize, col: [f32; 4]) {
    let i = g.unravel(c); let lo: [f64; 3] = std::array::from_fn(|k| g.origin[k] + i[k] as f64 * g.dx);
    l.aabb(lo.map(|x| x as f32), lo.map(|x| (x + g.dx) as f32), LW, rgba(col));
}

// ---------------- Rhai scene config ----------------

#[derive(Default, Clone)]
struct SceneCfg {
    atoms: Vec<(Vec3d, Typ, bool)>,     // pos, type, pinned
    box_cfg: Option<BoxCfg>,
    grid_dx: Option<f64>,
    a: Option<f64>, b: Option<f64>,
    field: Option<bool>,
}

/// Run a .rhai scene script; registered fns fill SceneCfg.
fn load_scene(path: &std::path::Path) -> SceneCfg {
    let cfg = Rc::new(RefCell::new(SceneCfg::default()));
    let mut engine = rhai::Engine::new();
    {
        let c = cfg.clone();
        engine.register_fn("atom", move |x: f64, y: f64, z: f64, t: &str| c.borrow_mut().atoms.push((Vec3d::new(x, y, z), Typ::parse(t), false)));
    }
    {
        let c = cfg.clone();
        engine.register_fn("pinned", move |x: f64, y: f64, z: f64, t: &str| c.borrow_mut().atoms.push((Vec3d::new(x, y, z), Typ::parse(t), true)));
    }
    {
        let c = cfg.clone();
        engine.register_fn("random", move |n: i64, seed: i64, r: f64, t: &str| {
            let typ = Typ::parse(t);
            let mut rng = Rng((seed as u64).wrapping_mul(0x9E3779B97F4A7C15) | 1);
            for _ in 0..n {   // uniform in sphere: dir from (cos θ, φ), radius r·u^(1/3)
                let cz = 2.0 * rng.next() - 1.0;
                let sz = (1.0 - cz * cz).max(0.0).sqrt();
                let ph = rng.next() * std::f64::consts::TAU;
                let rr = r * rng.next().cbrt();
                c.borrow_mut().atoms.push((Vec3d::new(rr * sz * ph.cos(), rr * sz * ph.sin(), rr * cz), typ, false));
            }
        });
    }
    {
        let c = cfg.clone();
        engine.register_fn("box", move |x0: f64, y0: f64, z0: f64, x1: f64, y1: f64, z1: f64, k: f64| {
            c.borrow_mut().box_cfg = Some(BoxCfg { enabled: true, min: Vec3d::new(x0, y0, z0), max: Vec3d::new(x1, y1, z1), k });
        });
    }
    {
        let c = cfg.clone();
        engine.register_fn("grid", move |dx: f64| c.borrow_mut().grid_dx = Some(dx));
    }
    {
        let c = cfg.clone();
        engine.register_fn("field", move |v: bool| c.borrow_mut().field = Some(v));
    }
    {
        let c = cfg.clone();
        engine.register_fn("a", move |v: f64| c.borrow_mut().a = Some(v));
    }
    {
        let c = cfg.clone();
        engine.register_fn("b", move |v: f64| c.borrow_mut().b = Some(v));
    }
    match engine.eval_file::<rhai::Dynamic>(path.to_path_buf()) {
        Ok(_) => {}
        Err(e) => panic!("rhai scene {} failed: {e}", path.display()),
    }
    let out = cfg.borrow().clone();
    out
}

/// Quaternion rotating unit vector a onto b (shortest arc).
fn quat_align(a: Vec3d, b: Vec3d) -> Quat4d {
    let ax = Vec3d::cross(a, b);
    let s = ax.norm();
    let c = a.dot(b);
    if s < 1e-12 {
        if c > 0.0 { return Quat4d::new(0.0, 0.0, 0.0, 1.0); }
        // a ≈ -b: 180° about any axis ⊥ a — 180° about a itself leaves it invariant!
        let mut ax = Vec3d::cross(a, if a.x.abs() < 0.9 { Vec3d::new(1.0, 0.0, 0.0) } else { Vec3d::new(0.0, 1.0, 0.0) });
        ax.normalize();
        return Quat4d::new(ax.x, ax.y, ax.z, 0.0);
    }
    raff::quat_from_omega_dt(ax * (s.atan2(c) / s), 1.0)
}

/// Build (state, topo, params, pinned, types) from a scene cfg.
/// Pinned atoms get mass=1e12 + inv_inertia=0; velocities zeroed each step.
fn build_sys(cfg: &SceneCfg) -> (RaffState, RaffTopology, Vec<ReactParams>, Vec<bool>, Vec<Typ>) {
    let n = cfg.atoms.len();
    assert!(n > 0, "scene has no atoms");
    let mut topo = RaffTopology::new(n);
    let mut params = Vec::with_capacity(n);
    let (mut pinned, mut types) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let mut state = RaffState::new(n);
    for (i, &(p, t, pin)) in cfg.atoms.iter().enumerate() {
        t.set_geo(&mut topo, i);
        params.push(ReactParams { r_cov: t.r_cov(), a: cfg.a.unwrap_or(1.0), b: cfg.b.unwrap_or(0.9) });
        pinned.push(pin); types.push(t);
        state.pos[i] = p;   // identity quats — ports align under torque
    }
    // 1-port H: aim port at the nearest atom — a port pointing fully away is
    // outside the gate ⇒ zero torque ⇒ it can never reorient (rigid-port dead
    // zone). Multi-port atoms always catch some torque so identity is fine.
    for i in 0..n {
        if types[i] != Typ::H { continue; }
        let mut best = (usize::MAX, f64::MAX);
        for j in 0..n { if j != i { let d2 = (state.pos[j] - state.pos[i]).norm2(); if d2 < best.1 { best = (j, d2); } } }
        if best.0 != usize::MAX {
            let mut d = state.pos[best.0] - state.pos[i]; d.normalize();
            state.quat[i] = quat_align(Vec3d::new(1.0, 0.0, 0.0), d);
        }
    }
    set_reactive_inertia(&mut topo, &params);
    for (i, &pin) in pinned.iter().enumerate() { if pin { topo.mass[i] = 1e12; topo.inv_inertia[i] = 0.0; } }
    (state, topo, params, pinned, types)
}

struct App {
    state: RaffState, topo: RaffTopology, rx: Reactive, cfg: RaffConfig,
    fapos: Vec<Vec3d>, tau: Vec<Vec3d>,
    pinned: Vec<bool>, types: Vec<Typ>,
    bonds: Vec<(u32, u32, f64)>, etot: f64, eval_us: f64,
    scenes: Scenes,
    run: bool, dt: f64, cdamp: f64, per_frame: usize,
    use_grid: bool, grid_dx: f64,
    pa: f64, pb: f64, pex_m: u32,
    selected: Option<usize>, dragging: Option<usize>,
    show_field: bool, show_bonds: bool, show_ports: bool, show_grid: bool,
    slice_z: f64, fwd_scratch: Vec<usize>, sel_n: usize, sel_cells: usize,
    cam: Camera, view: GraphView, lines: Lines, map: ProbeMap,
    pos: Vec<[f32; 4]>, points: Vec<[u32; 2]>,
    mouse: [f32; 2], mods: u16, lmb: bool,
}

/// Widgets; `App::gui` ties them to the variables.
struct Ui { atom: Id, near: Id, energy: Id, rcut: Id, a: Id, b: Id, pex_m: Id, use_cij: Id, dt: Id, cdamp: Id, per_frame: Id, use_grid: Id, grid_dx: Id, slice_z: Id }
impl Ui {
    fn new(g: &mut Gui, scenes: &mut Scenes) -> Ui {
        let p = g.window("raff3d", 10, 10, 350); scenes.widgets(g, p);
        let (energy, rcut) = (g.label(p, ""), g.label(p, "")); let (atom, near) = (g.colored(p, "", rgb(0xFFFF00)), g.colored(p, "", rgb(0xADD8E6)));
        g.separator(p); g.label(p, "pair potential");
        let a = g.slider(p, "a (depth)", 0.0, 0.0, 3.0); let b = g.slider(p, "b (steepness)", 0.3, 0.3, 3.0); let pex_m = g.int_slider(p, "pex m (cutoff: r0+2^m/b)", 1, 1, 6); let use_cij = g.check(p, "use_cij (h_i.h_j gate)", false);
        g.separator(p); g.label(p, "solver / neighbors");
        let dt = g.slider(p, "dt", 0.005, 0.005, 0.05); let cdamp = g.slider(p, "damping", 0.7, 0.7, 0.999); let per_frame = g.int_slider(p, "steps/frame", 1, 1, 400);
        let use_grid = g.check(p, "use Grid3", false); let grid_dx = g.slider(p, "grid dx [A]", 0.5, 0.5, 4.0); let slice_z = g.slider(p, "field slice z", 0.0, -4.0, 4.0);
        g.separator(p); for s in ["LMB drag  Shift+LMB pan  RMB orbit", "Space run  R reload  A add sp3", "B bonds  T ports  F field  G grid"] { g.colored(p, s, rgb(0x909090)); }
        Ui { atom, near, energy, rcut, a, b, pex_m, use_cij, dt, cdamp, per_frame, use_grid, grid_dx, slice_z }
    }
}

impl App {
    fn new(gl: &Rc<Gl>, gui: &Gui, scenes: Scenes) -> Self {
        let scfg = load_scene(&scenes.path);
        let (state, topo, params, pinned, types) = build_sys(&scfg);
        let natoms = state.natoms;
        let mut rx = Reactive::new(&topo, params, REACT_PEX_M);
        if let Some(dx) = scfg.grid_dx { let (o, n) = grid_domain(&state, scfg.box_cfg.as_ref(), rx.cfg.rcut, dx); rx.set_grid(o, n, dx); }
        let cfg = RaffConfig { dt: 0.02, cdamp: 0.9, rot_damp: 0.9, flim: 20.0, box_cfg: scfg.box_cfg.unwrap_or_default(), ..Default::default() };
        let mut cam = Camera::new(); cam.zoom = 12.0; cam.radius = 100.0;
        let mut app = Self {
            state, topo, rx, cfg,
            fapos: vec![VEC3D_ZERO; natoms], tau: vec![VEC3D_ZERO; natoms],
            pinned, types,
            bonds: Vec::new(), etot: 0.0, eval_us: 0.0,
            scenes,
            run: true, dt: 0.02, cdamp: 0.9, per_frame: 40,
            use_grid: scfg.grid_dx.is_some(), grid_dx: scfg.grid_dx.unwrap_or(2.0),
            pa: scfg.a.unwrap_or(1.0), pb: scfg.b.unwrap_or(0.9), pex_m: REACT_PEX_M,
            selected: None, dragging: None,
            show_field: scfg.field.unwrap_or(true), show_bonds: true, show_ports: true, show_grid: scfg.grid_dx.is_some(),
            slice_z: 0.0, fwd_scratch: Vec::with_capacity(343), sel_n: 0, sel_cells: 0,   // 343 = (2s+1)^3 for s<=3
            cam, view: GraphView::new(gl, gui.font()), lines: Lines::new(gl), map: ProbeMap::new(gl, FIELD_N, FIELD_EXT, 2.0),
            pos: vec![], points: vec![],
            mouse: [0.0; 2], mods: 0, lmb: false,
        };
        app.eval_once();
        app
    }

    fn reload_scene(&mut self) {
        let scfg = load_scene(&self.scenes.path);
        let (state, topo, params, pinned, types) = build_sys(&scfg);
        self.state = state; self.topo = topo; self.pinned = pinned; self.types = types;
        self.rx = Reactive::new(&self.topo, params, self.pex_m);
        self.fapos = vec![VEC3D_ZERO; self.state.natoms]; self.tau = vec![VEC3D_ZERO; self.state.natoms];
        self.cfg.box_cfg = scfg.box_cfg.unwrap_or_default();
        self.use_grid = scfg.grid_dx.is_some();
        self.grid_dx = scfg.grid_dx.unwrap_or(self.grid_dx);
        if let Some(dx) = scfg.grid_dx { let (o, n) = grid_domain(&self.state, scfg.box_cfg.as_ref(), self.rx.cfg.rcut, dx); self.rx.set_grid(o, n, dx); }
        self.pa = scfg.a.unwrap_or(self.pa); self.pb = scfg.b.unwrap_or(self.pb);
        self.show_field = scfg.field.unwrap_or(self.show_field);
        self.dragging = None; self.selected = None;
        self.eval_once(); self.map.dirty = true;
        println!("reloaded scene {:?}: {} atoms", self.scenes.path.file_name(), self.state.natoms);
    }

    /// Grid domain: atom bbox ∪ box corners, expanded by rcut + dx margin.
    fn apply_params(&mut self) {
        for i in 0..self.rx.params.len() { self.rx.params[i].a = self.pa; self.rx.params[i].b = self.pb; }
        let params = self.rx.params.clone();
        self.rx.reconfigure(params, self.pex_m);   // recomputes rcut, drops grid
        if self.use_grid {
            let (o, n) = grid_domain(&self.state, if self.cfg.box_cfg.enabled { Some(&self.cfg.box_cfg) } else { None }, self.rx.cfg.rcut, self.grid_dx);
            self.rx.set_grid(o, n, self.grid_dx);
        }
        self.eval_once();
        self.map.dirty = true;
    }

    fn eval_once(&mut self) {
        let t = std::time::Instant::now();
        let e = self.rx.eval_reactive(&self.state, &self.topo, &mut self.fapos, &mut self.tau);
        self.etot = e + raff::eval_box_forces(&self.state, &self.cfg.box_cfg, &mut self.fapos);
        self.eval_us = self.eval_us * 0.9 + t.elapsed().as_secs_f64() * 1e6 * 0.1;
    }

    fn pick_atom(&self) -> Option<usize> {
        let (ro, rd) = self.cam.ray(self.mouse[0], self.mouse[1]);
        let mut best: Option<(usize, f32)> = None;
        for i in 0..self.state.natoms {
            if let Some(t) = ray_sphere(ro, rd, v3(self.state.pos[i]), PICK_R) { if best.map(|(_, tb)| t < tb).unwrap_or(true) { best = Some((i, t)); } }
        }
        best.map(|(i, _)| i)
    }

    /// per_frame substeps: eval_reactive + box + drag spring → integrate_md.
    /// Always the eval+integrate path (spring is a no-op when not dragging).
    fn step(&mut self) {
        let (ro, rd) = self.cam.ray(self.mouse[0], self.mouse[1]);
        for _ in 0..self.per_frame {
            let t = std::time::Instant::now();
            let mut e = self.rx.eval_reactive(&self.state, &self.topo, &mut self.fapos, &mut self.tau);
            e += raff::eval_box_forces(&self.state, &self.cfg.box_cfg, &mut self.fapos);
            if let Some(i) = self.dragging {
                self.fapos[i].add(spring_ray(self.state.pos[i], ro, rd, K_SPRING));
                self.state.vel[i] = VEC3D_ZERO; self.state.omega[i] = VEC3D_ZERO;
            }
            for i in 0..self.state.natoms { if self.pinned[i] { self.state.vel[i] = VEC3D_ZERO; self.state.omega[i] = VEC3D_ZERO; } }
            raff::integrate_md(&mut self.state, &self.topo, &self.cfg, &self.fapos, &self.tau);
            self.etot = e;
            self.eval_us = self.eval_us * 0.95 + t.elapsed().as_secs_f64() * 1e6 * 0.05;
        }
        self.map.dirty = true;
    }

    /// Add an sp3 atom under the mouse, at the depth of the camera target.
    fn add_atom(&mut self) {
        let p = v3d(mouse_at_depth(&self.cam, self.mouse, self.cam.target));
        let i = self.state.natoms;
        self.topo.natoms += 1;
        self.topo.nport.push(4); self.topo.port_local.resize(i * 4 + 4, VEC3D_ZERO);
        self.topo.neighs.push(numtypes::Quat4i::new(-1, -1, -1, -1)); self.topo.neigh_bs.push(numtypes::Quat4i::new(-1, -1, -1, -1));
        self.topo.mass.push(1.0); self.topo.inv_inertia.push(0.0);
        self.topo.nb_params.push(Default::default()); self.topo.excl.resize(self.topo.excl.len() + 16, -1);
        self.topo.set_sp3(i);
        self.state.natoms += 1;
        self.state.pos.push(p); self.state.quat.push(Quat4d::new(0.0, 0.0, 0.0, 1.0));
        self.state.vel.push(VEC3D_ZERO); self.state.omega.push(VEC3D_ZERO);
        self.fapos.push(VEC3D_ZERO); self.tau.push(VEC3D_ZERO);
        self.pinned.push(false); self.types.push(Typ::Sp3);
        self.rx.params.push(ReactParams { r_cov: Typ::Sp3.r_cov(), a: self.pa, b: self.pb });
        self.rx.h_world.resize(self.state.natoms * 4, VEC3D_ZERO);
        self.rx.eatom.push(0.0);
        self.topo.inv_inertia[i] = 1.0 / (0.4 * (2.0 * Typ::Sp3.r_cov()).powi(2) + 1e-18);   // set_reactive_inertia formula
        self.rx.grid = None; self.apply_params();   // natom changed → rebuild grid + rcut
        println!("added atom {i} at ({:.2},{:.2},{:.2})", p.x, p.y, p.z);
    }

    fn collect_lines(&mut self) {
        let l = &mut self.lines; l.clear();
        if self.show_bonds {
            self.bonds = self.rx.emerged_bonds(&self.state, &self.topo, E_BOND);
            for &(i, j, ep) in &self.bonds { let a = ((-ep) as f32).clamp(0.2, 1.0); l.line(v3(self.state.pos[i as usize]), v3(self.state.pos[j as usize]), 2.0 * LW, rgbf(a, a, a)); }
        }
        if self.show_ports {
            for i in 0..self.topo.natoms {
                let p = self.state.pos[i];
                // tick from just under the sphere surface to 0.9 Å out, so that it is seen outside of the sphere
                for s in 0..self.topo.nport[i] as usize { let h = self.rx.h_world[i * 4 + s]; l.line(v3(p + h * 0.30), v3(p + h * 0.90), LW, rgba([0.2, 1.0, 0.4, 0.95])); }
                if self.pinned[i] { l.cross(v3(p), 0.45, LW, rgbf(0.1, 0.1, 0.1)); }   // pinned marker: dark cross, longer than the radius of the sphere
            }
        }
        if self.show_grid {
            if let Some(g) = self.rx.grid.as_ref() {   // PIC viz: cell wireframes + domain box
                let (o, d) = (g.origin.map(|x| x as f32), g.dx as f32);
                l.cell(o, [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]], g.n.map(|n| n as i32), LW, rgba([0.35, 0.35, 0.45, 0.1]));   // all cells barely-there (context only)
                for &c in g.cell_of.iter().collect::<std::collections::HashSet<_>>() { cell_box(l, g, c as usize, [0.2, 0.5, 0.9, 0.8]); }   // occupied cells stronger blue
                l.aabb(o, std::array::from_fn(|k| o[k] + g.n[k] as f32 * d), LW, rgba([0.35, 0.45, 0.9, 0.7]));   // grid domain wireframe
            }
        }
        // --- selected/dragged atom: amber stencil cells + thin rcut interaction lines ---
        self.sel_n = 0; self.sel_cells = 0;
        if let Some(i) = self.selected.or(self.dragging) {
            if self.show_grid {
                if let Some(g) = self.rx.grid.as_ref() {   // own cell + forward-stencil cells (amber)
                    let c = g.cell_of[i] as usize;
                    let s = (self.rx.cfg.rcut / g.dx).ceil() as i64;
                    g.forward_cells(c, s, &mut self.fwd_scratch);
                    cell_box(l, g, c, [0.95, 0.7, 0.1, 0.85]);
                    self.sel_cells = self.fwd_scratch.len() + 1;
                    for &cc in &self.fwd_scratch { cell_box(l, g, cc, [0.95, 0.7, 0.1, 0.4]); }
                }
            }
            let rc2 = self.rx.cfg.rcut * self.rx.cfg.rcut;   // lines to every atom within rcut
            let (pi, npi, pos_i) = (self.rx.params[i], self.topo.nport[i] as usize, self.state.pos[i]);
            for j in 0..self.state.natoms {
                if j == i { continue; }
                let pos_j = self.state.pos[j];
                if (pos_j - pos_i).norm2() > rc2 { continue; }
                self.sel_n += 1;
                let npj = self.topo.nport[j] as usize;
                let ep = pair_math(&self.rx.cfg, &pi, &self.rx.h_world[i * 4..i * 4 + npi], pos_i, &self.rx.params[j], &self.rx.h_world[j * 4..j * 4 + npj], pos_j).map(|t| t.0).unwrap_or(0.0);
                let col = if ep < -0.05 { [0.2, 0.9, 1.0, (0.25 + 0.6 * (-ep) as f32).min(1.0)] }   // attractive: cyan, alpha ~ strength
                        else { [0.95, 0.45, 0.35, 0.2] };                                          // repulsive/none: faint red
                l.line(v3(pos_i), v3(pos_j), LW, rgba(col));
            }
        }
        if self.cfg.box_cfg.enabled { l.aabb(v3(self.cfg.box_cfg.min), v3(self.cfg.box_cfg.max), LW, rgba([0.9, 0.6, 0.1, 0.7])); }   // box wireframe
        l.upload();
    }

    /// Mouse and keys that the GUI did not use.
    fn event(&mut self, e: &Event) {
        match *e {
            Event::MouseDown { button: sys::LEFT, .. } => {
                self.lmb = true;
                if self.mods & key::SHIFT == 0 {
                    if let Some(i) = self.pick_atom() {
                        if !self.pinned[i] { self.dragging = Some(i); }
                        self.selected = Some(i);
                    }
                }
            }
            Event::MouseUp { button: sys::LEFT, .. } if self.lmb => {
                self.lmb = false;
                if self.dragging.is_none() { self.selected = self.pick_atom(); }
                self.dragging = None; self.map.dirty = true;
            }
            Event::MouseMove { .. } | Event::Wheel { .. } => { cam_mouse(&mut self.cam, e, if self.dragging.is_some() { 0 } else { self.mods }); if self.dragging.is_some() { self.map.dirty = true; } }
            Event::KeyDown { key, .. } => match key as u8 {
                _ if key > 127 => {}
                b' ' => self.run = !self.run,
                b'f' => self.show_field = !self.show_field,
                b'b' => self.show_bonds = !self.show_bonds,
                b't' => self.show_ports = !self.show_ports,
                b'g' => self.show_grid = !self.show_grid,
                b'r' => { self.scenes.rescan(); self.reload_scene(); }
                b'a' => self.add_atom(),
                _ => {}
            },
            _ => {}
        }
    }

    /// Take over what the user changed in the widgets.
    fn gui(&mut self, g: &mut Gui, u: &Ui) {
        for e in g.events() { if self.scenes.event(&e) { self.reload_scene(); } }
        let mut m = self.pex_m as i32;
        let mut changed = g.sync(u.a, &mut self.pa) | g.sync(u.b, &mut self.pb) | g.sync(u.pex_m, &mut m) | g.sync(u.use_cij, &mut self.rx.cfg.use_cij);
        self.pex_m = m as u32;
        changed |= g.sync(u.dt, &mut self.dt) | g.sync(u.cdamp, &mut self.cdamp) | g.sync(u.use_grid, &mut self.use_grid) | g.sync(u.grid_dx, &mut self.grid_dx);
        g.sync(u.per_frame, &mut self.per_frame);
        if g.sync(u.slice_z, &mut self.slice_z) { self.map.dirty = true; }
        g.show(u.grid_dx, self.use_grid);
        if changed { self.cfg.dt = self.dt; self.cfg.cdamp = self.cdamp; self.cfg.rot_damp = self.cdamp; self.apply_params(); }
    }

    /// Results of the step: positions, colours, lines, map, labels.
    fn prepare(&mut self, g: &mut Gui, u: &Ui) {
        self.pos.clear(); self.points.clear();
        for i in 0..self.state.natoms {
            let p = self.state.pos[i]; assert!(p.norm2().is_finite(), "raff3d_view: atom {i} at ({}, {}, {}), E={}, dt={}", p.x, p.y, p.z, self.etot, self.dt);
            let [x, y, z] = v3(p); self.pos.push([x, y, z, self.types[i].radius()]);
            let c = if self.dragging == Some(i) { rgbf(1.0, 0.5, 0.9) }
                    else if self.pinned[i] { rgbf(0.15, 0.15, 0.15) }
                    else if self.selected == Some(i) { rgbf(1.0, 0.8, 0.2) }
                    else { eatom_color(self.rx.eatom[i]) };
            self.points.push([i as u32, c]);
        }
        self.view.set_pos(&self.pos); self.view.set_points(&self.points);
        self.collect_lines();
        if self.show_field {
            let skip = self.dragging.or(self.selected).unwrap_or(usize::MAX);
            let (topo, rx, pos, z) = (&self.topo, &self.rx, &self.state.pos, self.slice_z);
            self.map.update(|x, y| {   // probe-atom energy via pair_math (point probe: hj=[])
                let p = Vec3d::new(x, y, z);
                (0..topo.natoms).filter(|&i| i != skip).filter_map(|i| pair_math(&rx.cfg, &rx.params[i], &rx.h_world[i * 4..i * 4 + topo.nport[i] as usize], pos[i], &PROBE, &[], p)).map(|t| t.0).sum()
            });
        }
        self.scenes.show(g);
        g.set_label(u.energy, &format!("E ={:9.4} eV, {:.1} us/step", self.etot, self.eval_us));
        g.set_label(u.rcut, &format!("rcut = r0+2^{}/b = {:.2} A", self.rx.cfg.pex_m, self.rx.cfg.rcut));
        g.show(u.atom, self.selected.is_some()); g.show(u.near, self.selected.is_some());
        if let Some(i) = self.selected {
            let q = self.state.quat[i];
            g.set_label(u.atom, &format!("atom {i} {:?}: E={:.3} nport={}{}", self.types[i], self.rx.eatom[i], self.topo.nport[i], if self.pinned[i] { " [pinned]" } else { "" }));
            g.set_label(u.near, &format!("q=({:.2},{:.2},{:.2},{:.2}) {} near, {} cells", q.x, q.y, q.z, q.w, self.sel_n, self.sel_cells));
        }
    }

    fn draw(&self) {
        self.view.draw(&self.cam);
        if self.show_field { self.map.draw(&self.cam, self.slice_z as f32, 0.9); }   // translucent: after the atoms, before the lines
        self.lines.draw(&self.cam);
    }
}

/// Grid domain covering atoms (+ box) expanded by rcut + dx margin.
fn grid_domain(state: &RaffState, box_cfg: Option<&BoxCfg>, rcut: f64, dx: f64) -> ([f64; 3], [usize; 3]) {
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for p in &state.pos { for k in 0..3 { let c = [p.x, p.y, p.z][k]; lo[k] = lo[k].min(c); hi[k] = hi[k].max(c); } }
    if let Some(b) = box_cfg {
        for k in 0..3 { lo[k] = lo[k].min([b.min.x, b.min.y, b.min.z][k]); hi[k] = hi[k].max([b.max.x, b.max.y, b.max.z][k]); }
    }
    let m = rcut + dx;
    let o = [lo[0] - m, lo[1] - m, lo[2] - m];
    let n = [0, 1, 2].map(|k| ((hi[k] - lo[k] + 2.0 * m) / dx).ceil().max(1.0) as usize);
    (o, n)
}

fn main() {
    let mut scenes = Scenes::from_args("raff3d_", "raff3d_methane.rhai");
    let mut win = Window::from_args(&format!("raff3d_view - {}", scenes.path.display()), 1400, 900); let mut gui = Gui::new(&win.gl);
    let ui = Ui::new(&mut gui, &mut scenes);
    let mut app = App::new(&win.gl, &gui, scenes);
    while win.pump(!app.run && !gui.needs_redraw()) {
        for e in std::mem::take(&mut win.events) {
            if let Event::KeyDown { mods, .. } | Event::KeyUp { mods, .. } = e { app.mods = mods; }
            app.mouse = win.mouse;
            if !gui.handle(&e) { app.event(&e); }
        }
        app.cam.resize(win.w, win.h);
        app.gui(&mut gui, &ui);
        if app.run { app.step(); }
        app.prepare(&mut gui, &ui);
        win.begin(rgb(0x3F3F4B)); app.draw(); gui.draw(); win.swap();
    }
    if win.is_offscreen() { println!("E_total = {:.6} eV, {} atoms", app.etot, app.state.natoms); }
}
