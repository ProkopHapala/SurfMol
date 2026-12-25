//! rarff2d_view — interactive 2D rod-free reactive-FF sandbox.
//!
//! Scenes are Rhai scripts (data/scenes/rarff2d_*.rhai) — edit the file, press R to
//! reload, NO recompile needed. API: atom(x,y,phi_deg) / pinned(x,y,phi_deg) /
//! random(n,seed,r) / ring(x,y,nfold,R) / ring_full(...) / arena(r,k) / grid(dx) /
//! field(bool) / w(v),a(v),b(v) overrides.
//!
//! Ground plane = probe-atom potential E(x,y) of all OTHER atoms + rings.
//! Drag atoms with LMB; pinned atoms (black cross) never move.
//! Space=run/pause R=reload scene A=add atom F=field B=bonds T=ports
//! E=rings G=grid cells LMB+Shift=pan RMB=orbit wheel=zoom.
//! Run: cargo run --release -p editor --bin rarff2d_view [--scene file.rhai] [--shot out.png --frames N]

use std::cell::RefCell;
use std::rc::Rc;

use molff::rarff2d::{gate, Rarff2d, Rarff2dType, Ring2d, TYPE_SP2};
use molgui::gui::view::{cam_mouse, mouse_z0, rgba, ProbeMap, LW};
use numtypes::Vec2d;
use slimgl::{math::V3, sys::key, *};

#[path = "../scenes.rs"] mod scenes;
use scenes::{eatom_color, Rng, Scenes};

const FIELD_N: usize = 192;
const FIELD_EXT: f64 = 8.0;
const FIELD_Z: f32 = -0.55;
const PICK_R: f64 = 0.45;
const BOND_R: f64 = 1.6;
const GATE_Y_MIN: f64 = 0.3;

// ---------------- Rhai scene config ----------------

#[derive(Default, Clone)]
struct SceneCfg {
    atoms: Vec<(f64, f64, f64, bool)>,      // x, y, phi_deg, pinned
    rings: Vec<Ring2d>,
    arena: Option<(f64, f64)>,
    grid_dx: Option<f64>,
    w: Option<f64>, a: Option<f64>, b: Option<f64>,
    field: Option<bool>,
}

/// Run a .rhai scene script; registered fns fill SceneCfg.
fn load_scene(path: &std::path::Path) -> SceneCfg {
    let cfg = Rc::new(RefCell::new(SceneCfg::default()));
    let mut engine = rhai::Engine::new();
    {
        let c = cfg.clone();
        engine.register_fn("atom", move |x: f64, y: f64, phi: f64| c.borrow_mut().atoms.push((x, y, phi, false)));
    }
    {
        let c = cfg.clone();
        engine.register_fn("pinned", move |x: f64, y: f64, phi: f64| c.borrow_mut().atoms.push((x, y, phi, true)));
    }
    {
        let c = cfg.clone();
        engine.register_fn("random", move |n: i64, seed: i64, r: f64| {
            let mut r2 = Rng((seed as u64).wrapping_mul(0x9E3779B97F4A7C15) | 1);
            for _ in 0..n {
                let rr = r * r2.next().sqrt();
                let t = r2.next() * std::f64::consts::TAU;
                let ph = r2.next() * 360.0;
                c.borrow_mut().atoms.push((rr * t.cos(), rr * t.sin(), ph, false));
            }
        });
    }
    {
        let c = cfg.clone();
        engine.register_fn("ring", move |x: f64, y: f64, nf: i64, r: f64| {
            let zc = Vec2d::new(0.0, 1.0);  // sites at 90°+k*60° (matches naphthalene scene)
            c.borrow_mut().rings.push(Ring2d { pos: Vec2d::new(x, y), zc, nfold: nf as u32, radius: r, a: 2.0, h: 0.5, a_core: 1.5, r0_core: r - 0.6, b_core: 2.5 });
        });
    }
    {
        let c = cfg.clone();
        engine.register_fn("ring_full", move |x: f64, y: f64, nf: i64, r: f64, a: f64, h: f64, ac: f64, rc: f64, bc: f64| {
            c.borrow_mut().rings.push(Ring2d { pos: Vec2d::new(x, y), zc: Vec2d::new(0.0, 1.0), nfold: nf as u32, radius: r, a, h, a_core: ac, r0_core: rc, b_core: bc });
        });
    }
    {
        let c = cfg.clone();
        engine.register_fn("arena", move |r: f64, k: f64| c.borrow_mut().arena = Some((r, k)));
    }
    {
        let c = cfg.clone();
        engine.register_fn("grid", move |dx: f64| c.borrow_mut().grid_dx = Some(dx));
    }
    {
        let c = cfg.clone();
        engine.register_fn("w", move |v: f64| c.borrow_mut().w = Some(v));
    }
    {
        let c = cfg.clone();
        engine.register_fn("a", move |v: f64| c.borrow_mut().a = Some(v));
    }
    {
        let c = cfg.clone();
        engine.register_fn("b", move |v: f64| c.borrow_mut().b = Some(v));
    }
    {
        let c = cfg.clone();
        engine.register_fn("field", move |v: bool| c.borrow_mut().field = Some(v));
    }
    match engine.eval_file::<rhai::Dynamic>(path.to_path_buf()) {
        Ok(_) => {}
        Err(e) => panic!("rhai scene {} failed: {e}", path.display()),
    }
    let out = cfg.borrow().clone();
    out
}

/// Build Rarff2d from a scene cfg. Pinned atoms get inv_m=inv_i=0.
fn build_ff(cfg: &SceneCfg) -> Rarff2d {
    let n = cfg.atoms.len();
    let types = vec![{ let mut t = TYPE_SP2;
        if let Some(w) = cfg.w { t.w = w; } if let Some(a) = cfg.a { t.a = a; } if let Some(b) = cfg.b { t.b = b; } t
    }; n];
    let pos: Vec<Vec2d> = cfg.atoms.iter().map(|a| Vec2d::new(a.0, a.1)).collect();
    let mut ff = Rarff2d::new(types, pos);
    for (i, a) in cfg.atoms.iter().enumerate() {
        ff.set_orient(i, a.2.to_radians());
        if a.3 { ff.inv_m[i] = 0.0; ff.inv_i[i] = 0.0; }   // pinned: no translation, no rotation
    }
    ff.set_rings(cfg.rings.clone());
    ff.arena = cfg.arena;
    if let Some(dx) = cfg.grid_dx {
        let r = cfg.arena.map(|a| a.0 + 2.0).unwrap_or(FIELD_EXT + 1.0);
        let ncell = (2.0 * r / dx).ceil() as usize + 1;
        ff.set_grid(dx, [-r, -r], ncell, ncell);
    }
    ff
}

struct App {
    ff: Rarff2d, rng: Rng, etot: f64, eval_us: f64,
    scenes: Scenes,
    run: bool, dt: f64, cdamp: f64, per_frame: usize,
    use_grid: bool, grid_dx: f64,
    pw: f64, pa: f64, pb: f64, pex_m: u32, ring_a: f64, ring_h: f64,
    selected: Option<usize>, dragging: Option<usize>,
    show_field: bool, show_bonds: bool, show_ports: bool, show_rings: bool, show_grid: bool,
    cam: Camera, view: GraphView, lines: Lines, map: ProbeMap,
    pos: Vec<[f32; 4]>, points: Vec<[u32; 2]>,
    mouse: [f32; 2], mods: u16, lmb: bool,
}

/// Widgets; `App::gui` ties them to the variables.
struct Ui { atom: Id, energy: Id, rcut: Id, w: Id, a: Id, b: Id, pex_m: Id, rings: Id, ring_a: Id, ring_h: Id, dt: Id, cdamp: Id, per_frame: Id, use_grid: Id, grid_dx: Id }
impl Ui {
    fn new(g: &mut Gui, scenes: &mut Scenes) -> Ui {
        let p = g.window("rarff2d", 10, 10, 330); scenes.widgets(g, p);
        let (energy, rcut, atom) = (g.label(p, ""), g.label(p, ""), g.colored(p, "", rgb(0xFFFF00)));
        g.separator(p); g.label(p, "pair potential");
        let w = g.slider(p, "w (gate width)", 0.1, 0.1, 1.2); let a = g.slider(p, "a (depth)", 0.0, 0.0, 3.0); let b = g.slider(p, "b (steepness)", 0.3, 0.3, 3.0); let pex_m = g.int_slider(p, "pex m (cutoff: r0+2^m/b)", 1, 1, 6);
        let rings = g.group(p, ""); let ring_a = g.slider(rings, "ring a", 0.0, 0.0, 4.0); let ring_h = g.slider(rings, "ring h", 0.1, 0.1, 1.2);
        g.separator(p); g.label(p, "solver / neighbors");
        let dt = g.slider(p, "dt", 0.005, 0.005, 0.05); let cdamp = g.slider(p, "damping", 0.7, 0.7, 0.999); let per_frame = g.int_slider(p, "steps/frame", 1, 1, 400);
        let use_grid = g.check(p, "use CSR grid", false); let grid_dx = g.slider(p, "grid dx [A]", 0.5, 0.5, 4.0);
        g.separator(p); for s in ["LMB drag  Shift+LMB pan  RMB orbit", "Space run  A add atom  R reload", "F field  B bonds  T ports", "E rings  G cells"] { g.colored(p, s, rgb(0x909090)); }
        Ui { atom, energy, rcut, w, a, b, pex_m, rings, ring_a, ring_h, dt, cdamp, per_frame, use_grid, grid_dx }
    }
}

impl App {
    fn new(gl: &Rc<Gl>, gui: &Gui, scenes: Scenes) -> Self {
        let cfg = load_scene(&scenes.path);
        let ff = build_ff(&cfg);
        let mut cam = Camera::new(); cam.zoom = 11.0; cam.radius = 100.0;
        let mut app = Self {
            ff, rng: Rng(0x243F6A8885A308D3), etot: 0.0, eval_us: 0.0, scenes,
            run: true, dt: 0.02, cdamp: 0.95, per_frame: 40,
            use_grid: cfg.grid_dx.is_some(), grid_dx: cfg.grid_dx.unwrap_or(1.0),
            pw: cfg.w.unwrap_or(0.3), pa: cfg.a.unwrap_or(1.0), pb: cfg.b.unwrap_or(0.9), pex_m: molff::rarff2d::PEXP_M,
            ring_a: 2.0, ring_h: 0.5,
            selected: None, dragging: None,
            show_field: cfg.field.unwrap_or(true), show_bonds: true, show_ports: true, show_rings: true, show_grid: true,
            cam, view: GraphView::new(gl, gui.font()), lines: Lines::new(gl), map: ProbeMap::new(gl, FIELD_N, FIELD_EXT, 2.0),
            pos: vec![], points: vec![],
            mouse: [0.0; 2], mods: 0, lmb: false,
        };
        app.eval_once();
        app
    }

    fn reload_scene(&mut self) {
        let cfg = load_scene(&self.scenes.path);
        self.ff = build_ff(&cfg);
        self.use_grid = cfg.grid_dx.is_some();
        self.grid_dx = cfg.grid_dx.unwrap_or(self.grid_dx);
        self.show_field = cfg.field.unwrap_or(self.show_field);
        self.pw = cfg.w.unwrap_or(self.pw); self.pa = cfg.a.unwrap_or(self.pa); self.pb = cfg.b.unwrap_or(self.pb);
        self.dragging = None; self.selected = None;
        self.eval_once(); self.map.dirty = true;
        println!("reloaded scene {:?}: {} atoms, {} rings", self.scenes.path.file_name(), self.ff.natom(), self.ff.rings.len());
    }

    fn apply_params(&mut self) {
        for t in &mut self.ff.types { t.w = self.pw; t.a = self.pa; t.b = self.pb; }
        let rc_old = self.ff.rcut;
        self.ff.set_pex_m(self.pex_m);   // recompute rcut always (b slider changes support too)
        if (self.ff.rcut - rc_old).abs() > 1e-12 { self.ff.grid = None; }
        for r in &mut self.ff.rings { r.a = self.ring_a; r.h = self.ring_h; }
        if self.use_grid {
            if self.ff.grid.is_none() || (self.ff.grid.as_ref().unwrap().dx - self.grid_dx).abs() > 1e-9 {
                let r = self.ff.arena.map(|a| a.0 + 2.0).unwrap_or(FIELD_EXT + 1.0);
                let ncell = (2.0 * r / self.grid_dx).ceil() as usize + 1;
                self.ff.set_grid(self.grid_dx, [-r, -r], ncell, ncell);
            }
        } else { self.ff.grid = None; }
        self.eval_once();   // refresh forces + cell_of so grid viz/eatom aren't stale while paused
        self.map.dirty = true;
    }

    fn eval_once(&mut self) {
        let t = std::time::Instant::now();
        self.etot = self.ff.eval();
        self.eval_us = self.eval_us * 0.9 + t.elapsed().as_secs_f64() * 1e6 * 0.1;
    }

    fn mouse_xy(&self) -> Option<Vec2d> { mouse_z0(&self.cam, self.mouse).map(|p| Vec2d::new(p.x, p.y)) }

    fn pick_atom(&self) -> Option<usize> {
        let p = self.mouse_xy()?;
        let mut best: Option<(usize, f64)> = None;
        for i in 0..self.ff.natom() {
            let d = (self.ff.pos[i] - p).norm();
            if d < PICK_R && best.map(|(_, db)| d < db).unwrap_or(true) { best = Some((i, d)); }
        }
        best.map(|(i, _)| i)
    }

    fn step(&mut self) {
        for _ in 0..self.per_frame {
            if let Some(i) = self.dragging {
                if let Some(p) = self.mouse_xy() { self.ff.pos[i] = p; self.ff.vel[i].set(0.0, 0.0); }
            }
            let t = std::time::Instant::now();
            self.ff.eval();
            self.eval_us = self.eval_us * 0.95 + t.elapsed().as_secs_f64() * 1e6 * 0.05;
            self.ff.step_md(self.dt, self.cdamp);
        }
        self.eval_once();
        self.map.dirty = true;
    }

    fn add_atom(&mut self) {
        let Some(p) = self.mouse_xy() else { return };
        self.ff.pos.push(p); self.ff.types.push(Rarff2dType { w: self.pw, a: self.pa, b: self.pb, ..TYPE_SP2 });
        self.ff.zc.push(Vec2d::new(1.0, 0.0));
        self.ff.set_orient(self.ff.natom() - 1, self.rng.next() * std::f64::consts::TAU);
        self.ff.vel.push(Vec2d::new(0.0, 0.0)); self.ff.om.push(0.0);
        self.ff.force.push(Vec2d::new(0.0, 0.0)); self.ff.torq.push(0.0);
        self.ff.eatom.push(0.0); self.ff.eatom_pair.push(0.0); self.ff.inv_m.push(1.0); self.ff.inv_i.push(1.0);
        if self.use_grid { self.ff.grid = None; self.apply_params(); }  // natom changed -> rebuild grid
        self.eval_once(); self.map.dirty = true;
    }

    fn collect_lines(&mut self) {
        let (l, ff) = (&mut self.lines, &self.ff); l.clear();
        let at = |p: Vec2d, z: f32| -> V3 { [p.x as f32, p.y as f32, z] };
        let polar = |o: Vec2d, r: f64, t: f64, z: f32| -> V3 { [(o.x + r * t.cos()) as f32, (o.y + r * t.sin()) as f32, z] };
        const UP: V3 = [0.0, 0.0, 1.0];
        if self.show_bonds {
            for i in 0..ff.natom() { for j in (i + 1)..ff.natom() {
                let d = ff.pos[j] - ff.pos[i];
                let r = d.norm();
                if r < BOND_R && r > 1e-9 {
                    let th = d.y.atan2(d.x);
                    let y = gate(3, self.pw, th - ff.phi(i)).0 * gate(3, self.pw, th + std::f64::consts::PI - ff.phi(j)).0;
                    if y > GATE_Y_MIN { let a = 0.4 + 0.6 * y as f32; l.line(at(ff.pos[i], 0.02), at(ff.pos[j], 0.02), 2.0 * LW, rgbf(a, a, a)); }
                }
            }}
        }
        if self.show_ports {
            for i in 0..ff.natom() {
                for k in 0..3u32 { l.line(at(ff.pos[i], 0.05), polar(ff.pos[i], 0.42, ff.phi(i) + k as f64 * std::f64::consts::TAU / 3.0, 0.05), LW, rgba([0.2, 1.0, 0.4, 0.9])); }
                if ff.inv_m[i] == 0.0 { l.cross(at(ff.pos[i], 0.06), 0.15, LW, rgbf(0.1, 0.1, 0.1)); }   // pinned marker: dark cross
            }
        }
        if self.show_rings {
            for rg in &ff.rings {
                l.ring(at(rg.pos, 0.05), UP, rg.radius as f32, LW, rgba([0.1, 0.8, 0.3, 0.7]));
                let phi_c = rg.zc.y.atan2(rg.zc.x);
                for k in 0..rg.nfold {
                    let t = phi_c + k as f64 * std::f64::consts::TAU / rg.nfold as f64;
                    l.line(polar(rg.pos, rg.radius - 0.12, t, 0.05), polar(rg.pos, rg.radius + 0.12, t, 0.05), LW, rgba([0.4, 1.0, 0.5, 0.9]));
                }
            }
            if let Some((ra, _)) = ff.arena { l.ring([0.0, 0.0, 0.05], UP, ra as f32, LW, rgba([0.4, 0.4, 0.4, 0.6])); }
        }
        // --- grid cells (neighbor-search visualization) ---
        if self.show_grid {
            if let Some(g) = &ff.grid {
                let (ox, oy, dx) = (g.origin[0] as f32, g.origin[1] as f32, g.dx as f32);
                l.cell([ox, oy, -0.03], [[dx, 0.0, 0.0], [0.0, dx, 0.0], [0.0, 0.0, 0.0]], [g.nx as i32, g.ny as i32, 0], LW, rgba([0.35, 0.35, 0.45, 0.35]));   // all domain cells (faint)
                let mut rect = |cx: usize, cy: usize, col: [f32; 4]| {
                    let (x0, y0, z) = (ox + cx as f32 * dx, oy + cy as f32 * dx, -0.02); let (x1, y1) = (x0 + dx, y0 + dx);
                    l.polyline(&[[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], [x0, y0, z]], LW, rgba(col));
                };
                for c in g.cell_of.iter().collect::<std::collections::HashSet<_>>() { rect((c % g.nx as i32) as usize, (c / g.nx as i32) as usize, [0.2, 0.5, 0.9, 0.8]); }   // occupied cells
                if let Some(i) = self.selected.or(self.dragging) {                          // stencil of selected atom
                    let c = g.cell_of[i] as i64;
                    let s = (ff.rcut / g.dx).ceil() as i64;
                    let (nx, ny) = (g.nx as i64, g.ny as i64);
                    for cy in (c / nx - s).max(0)..=(c / nx + s).min(ny - 1) { for cx in (c % nx - s).max(0)..=(c % nx + s).min(nx - 1) { rect(cx as usize, cy as usize, [0.9, 0.7, 0.1, 0.6]); } }
                }
            }
        }
        // --- pair cutoff rcut = support of the potential r0 + 2^m/b, around the selected/dragged atom ---
        if let Some(i) = self.selected.or(self.dragging) { l.ring(at(ff.pos[i], 0.04), UP, ff.rcut as f32, LW, rgba([0.0, 0.8, 1.0, 0.7])); }
        l.upload();
    }

    /// Mouse and keys that the GUI did not use.
    fn event(&mut self, e: &Event) {
        match *e {
            Event::MouseDown { button: sys::LEFT, .. } => {
                self.lmb = true;
                if self.mods & key::SHIFT == 0 {
                    if let Some(i) = self.pick_atom() {
                        if self.ff.inv_m[i] > 0.0 { self.dragging = Some(i); }  // pinned atoms can't be dragged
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
                b'e' => self.show_rings = !self.show_rings,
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
        let mut changed = g.sync(u.w, &mut self.pw) | g.sync(u.a, &mut self.pa) | g.sync(u.b, &mut self.pb) | g.sync(u.pex_m, &mut m) | g.sync(u.ring_a, &mut self.ring_a) | g.sync(u.ring_h, &mut self.ring_h);
        self.pex_m = m as u32;
        g.sync(u.dt, &mut self.dt); g.sync(u.cdamp, &mut self.cdamp); g.sync(u.per_frame, &mut self.per_frame);
        changed |= g.sync(u.use_grid, &mut self.use_grid) | g.sync(u.grid_dx, &mut self.grid_dx);
        g.show(u.rings, !self.ff.rings.is_empty()); g.show(u.grid_dx, self.use_grid);
        if changed { self.apply_params(); }
    }

    /// Results of the step: labels, positions, colours, lines, map.
    fn prepare(&mut self, g: &mut Gui, u: &Ui) {
        self.scenes.show(g);
        g.set_label(u.energy, &format!("E ={:9.4} eV, {:.1} us/step", self.etot, self.eval_us));
        g.set_label(u.rcut, &format!("rcut = r0+2^{}/b = {:.2} A", self.ff.pex_m, self.ff.rcut));
        g.show(u.atom, self.selected.is_some());
        if let Some(i) = self.selected { g.set_label(u.atom, &format!("atom {i}: E={:.3} phi={:.0}deg{}", self.ff.eatom[i], self.ff.phi(i).to_degrees(), if self.ff.inv_m[i] == 0.0 { " [pinned]" } else { "" })); }
        self.pos.clear(); self.points.clear();
        for i in 0..self.ff.natom() {
            let p = self.ff.pos[i]; assert!(p.x.is_finite() && p.y.is_finite(), "rarff2d_view: atom {i} at ({}, {}), E={}, dt={}", p.x, p.y, self.etot, self.dt);
            self.pos.push([p.x as f32, p.y as f32, 0.0, 0.32]);
            let c = if self.dragging == Some(i) { rgbf(1.0, 0.5, 0.9) }
                    else if self.ff.inv_m[i] == 0.0 { rgbf(0.15, 0.15, 0.15) }       // pinned = dark
                    else if self.selected == Some(i) { rgbf(1.0, 0.8, 0.2) }
                    else { eatom_color(self.ff.eatom[i]) };
            self.points.push([i as u32, c]);
        }
        self.view.set_pos(&self.pos); self.view.set_points(&self.points);
        self.collect_lines();
        if self.show_field {
            let skip = self.dragging.or(self.selected).unwrap_or(usize::MAX);
            let (ff, probe) = (&self.ff, Rarff2dType { w: self.pw, a: self.pa, b: self.pb, ..TYPE_SP2 });
            self.map.update(|x, y| ff.field_at(Vec2d::new(x, y), skip, probe));
        }
    }

    fn draw(&self) {
        if self.show_field { self.map.draw(&self.cam, FIELD_Z, 1.0); }
        self.view.draw(&self.cam); self.lines.draw(&self.cam);
    }
}

fn main() {
    let mut scenes = Scenes::from_args("rarff2d_", "rarff2d_pair_probe.rhai");
    let mut win = Window::from_args(&format!("rarff2d_view - {}", scenes.path.display()), 1400, 900); let mut gui = Gui::new(&win.gl);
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
    if win.is_offscreen() { println!("E_total = {:.6} eV, {} atoms", app.etot, app.ff.natom()); }
}
