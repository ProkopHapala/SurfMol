use std::collections::HashMap;
use std::path::PathBuf;

use surfmol::mol_world::{BondedFFMode, MolWorld};
use molff::nonbonded::{NonBondedFF, BroadPhase};
use molff::raff::{RaffState, RaffTopology, RaffConfig, NbConfig, NbParams, OrientMode, DynMode, PosSolver, FireState, BoxCfg,
    eval_port_forces, quat_conj, step_force_md, step_inertial_reset, step_fire, step_position_based};
use molff::stiff_relax::StiffCfg;
use surfmol::relax::load_mmff_params;
use numtypes::Vec3d;
use moltopo::xyz;
use moltopo::assign_uff;
use moltopo::builder;
use moltopo::params::{Params, get_reqh};
use molgui::gui::kekule_editor::{KekuleEditor, EditMode, AtomType, collect_hex_grid_points, collect_builder_bonds, collect_builder_atoms, export_xyz, builder_summary, element_color, parse_passivation_string, build_zigzag_ribbon};
use molgui::gui::view::{app_args, cam_mouse, mouse_at_depth, mouse_z0, rgba, spring_ray, v3, LW};
use slimgl::{gui::Side, math::{unit, V3}, rgb, rgbf, sys, sys::key, view3d::ray_sphere, Camera, Cells, Event, Field, Gl, GraphView, Gui, Id, Lines, Occlusion, Window};

const ATOM_SCALE: f32 = 0.25;
const K_PICK: f64 = 1.0;   // [eV/Å²] pull of the mouse. It must stay far below bonds (~30): it is a slow force for the implicit solver, a stiff one makes it kill velocities and shorten steps from 200 to 10 fs
const F_PICK: f64 = 2.0;   // [eV/Å] the pull never exceeds this, however far the mouse jumps
/// Pull of a picked atom to the mouse ray: a spring close to the ray, a constant force far from it, smooth in between.
fn pull(p: Vec3d, ro: V3, rd: V3, k: f64) -> Vec3d { let f = spring_ray(p, ro, rd, k); f * (1.0 / (1.0 + f.norm2() / (F_PICK * F_PICK)).sqrt()) }

/// RAFF solver mode selector — chooses which integration strategy to use.
/// ForceMD = damped symplectic Euler (force-based)
/// InertialReset = full inertia + dot(v,F)<0 velocity reset (force-based)
/// FIRE = Fast Inertial Relaxation Engine with adaptive dt (force-based)
/// PBD/XPBD/Projective = position-based solvers (implicit, via step_position_based)
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RaffSolverMode { ForceMD, InertialReset, FIRE, PBD, XPBD, Projective }

impl RaffSolverMode {
    const ALL: [Self; 6] = [Self::ForceMD, Self::InertialReset, Self::FIRE, Self::PBD, Self::XPBD, Self::Projective];
    fn is_position_based(self) -> bool { matches!(self, Self::PBD | Self::XPBD | Self::Projective) }
    fn label(self) -> &'static str {
        match self { Self::ForceMD => "ForceMD", Self::InertialReset => "InertialReset", Self::FIRE => "FIRE",
            Self::PBD => "PBD", Self::XPBD => "XPBD", Self::Projective => "Projective" }
    }
    fn pos_solver(self) -> Option<PosSolver> {
        match self { Self::PBD => Some(PosSolver::PbdCompliance), Self::XPBD => Some(PosSolver::Xpbd), Self::Projective => Some(PosSolver::Projective), _ => None }
    }
}
const PER_FRAME: i32 = 100;
const PICK_RAY_R: f32 = 0.5;
const LATTICE_A: f64 = 5.66;  // NaCl conventional cell, Na-Cl = a/2 = 2.83 Å
const SURFACE_Z0: f32 = 0.0;
const BETA_CHARGE: f64 = 0.3;      // electrostatics z-decay (slower)
const BETA_MORSE_RATIO: f64 = 2.0; // Morse decay = ratio * charge decay (steeper vdW)
/// Rigid NaCl(100) with the folded potential fitted in SPAMMM. Its top ions lie below the plane z=0 of the editor, which is then a usual height of a flat molecule.
const FITTED_NACL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../data/surfaces/NaCl100.dat");
const FITTED_TOP: f64 = -3.2;
const ION_CELLS: i32 = 16;         // drawn cells to each side; the cost of a picture does not grow with them
const AO_RADIUS: f32 = 5.0;        // how far atoms darken each other [Å]
const SUN: V3 = [-0.55, -0.35, 0.75]; // light over the ions, for the shadow of the molecule
const Q_AMP: f64 = 1.0;
const PLQ_AMP: f64 = 1.0;
const SURFACE_GRID_N: usize = 256;
const GROUP_SIZE_DEFAULT: usize = 32;
const CLICK_PX: f32 = 5.0;         // a press that moves less is a click, not a drag
/// Surface potential: blue negative, white zero, red positive.
const POT_RAMP: slimgl::field::Ramp = &[0xFF0000FF, 0xFFFFFFFF, 0xFFFF0000];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LabelMode { None, AtomNumber, AtomType, Charge, ElementName }

/// Ions of a surface as balls on one lattice of sites, spanned by the two ions of its top layer and the distance of the layers. Panics if an ion does not fit.
fn ion_cells(gl: &std::rc::Rc<Gl>, surf: &surfff::SurfaceFolded, params: &Params) -> Cells {
    let top = surf.ions.iter().map(|i| i.pos.z).fold(f64::MIN, f64::max); let t: Vec<_> = surf.ions.iter().filter(|i| i.pos.z > top - 0.1).collect(); assert_eq!(t.len(), 2, "ion_cells: ions in the top layer of a cell");
    let next = surf.ions.iter().map(|i| i.pos.z).filter(|&z| z < top - 0.1).fold(f64::MIN, f64::max); assert!(next > f64::MIN, "ion_cells: only one layer"); let h = top - next;
    let d = [t[1].pos.x - t[0].pos.x, t[1].pos.y - t[0].pos.y]; let e = [surf.bx - d[0], surf.by - d[1]]; let det = d[0] * e[1] - d[1] * e[0]; let (o, low) = (t[0].pos, surf.ions.iter().map(|i| i.pos.z).fold(f64::MAX, f64::min));
    let mut site = Vec::new(); let mut names: Vec<&str> = Vec::new();
    for iy in -ION_CELLS..ION_CELLS { for ix in -ION_CELLS..ION_CELLS { for i in &surf.ions { let (x, y) = (i.pos.x - o.x + surf.ax * ix as f64 + surf.bx * iy as f64, i.pos.y - o.y + surf.ay * ix as f64 + surf.by * iy as f64); let c = [(x * e[1] - y * e[0]) / det, (d[0] * y - d[1] * x) / det, (i.pos.z - low) / h];
        assert!(c.iter().all(|c| (c - c.round()).abs() < 0.01), "ion_cells: {} at {:?} is not on the lattice, site {c:?}", i.elem, i.pos); let k = names.iter().position(|n| *n == i.elem).unwrap_or_else(|| { names.push(&i.elem); names.len() - 1 }); site.push((c.map(|c| c.round() as i32), k as u8 + 1)); } } }
    let lo: [i32; 3] = std::array::from_fn(|k| site.iter().map(|s| s.0[k]).min().unwrap()); let dim: [i32; 3] = std::array::from_fn(|k| site.iter().map(|s| s.0[k]).max().unwrap() - lo[k] + 1);
    let mut kinds = vec![0u8; dim.iter().product::<i32>() as usize]; for (c, k) in &site { let q = &mut kinds[(c[0] - lo[0] + dim[0] * (c[1] - lo[1] + dim[1] * (c[2] - lo[2]))) as usize]; assert_eq!(*q, 0, "ion_cells: two ions at site {c:?}"); *q = *k; }
    let org = [o.x + d[0] * lo[0] as f64 + e[0] * lo[1] as f64, o.y + d[1] * lo[0] as f64 + e[1] * lo[1] as f64, low].map(|x| x as f32); let mut c = Cells::new(gl, [[d[0] as f32, d[1] as f32, 0.], [e[0] as f32, e[1] as f32, 0.], [0., 0., h as f32]], org, dim, &kinds); c.shadow = 0.5;
    for i in &surf.ions { let k = names.iter().position(|n| *n == i.elem).unwrap(); let q = params.element_color_f32(&i.elem); c.kind[k + 1] = [q[0], q[1], q[2], i.radius as f32]; } c
}

/// `Model`: potential of `setup_nacl_surface`, shown as colours; `Fitted`: `FITTED_NACL`, shown as ions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SurfKind { None, Model, Fitted }

const LABEL_MODES: [LabelMode; 5] = [LabelMode::None, LabelMode::AtomNumber, LabelMode::AtomType, LabelMode::Charge, LabelMode::ElementName];
const BONDED_MODES: [BondedFFMode; 4] = [BondedFFMode::Uff, BondedFFMode::RigidSp3, BondedFFMode::Raff, BondedFFMode::Mmff];
const ORIENT_MODES: [OrientMode; 2] = [OrientMode::Adiabatic, OrientMode::Dynamic];
const EDIT_MODES: [EditMode; 4] = [EditMode::Select, EditMode::HexPaint, EditMode::HexToggle, EditMode::AtomDraw];
const ATOM_TYPES: [AtomType; 4] = [AtomType::C, AtomType::N, AtomType::O, AtomType::H];

const HELP: [&str; 35] = [
    "LMB click   pick/unpick atom (Select)",
    "            hex paint/toggle/atom (Edit)",
    "picked atom is pulled to the mouse (sim)",
    "RMB click   unpick / remove hex (Edit)",
    "RMB drag    rotate camera",
    "Shift+LMB or MMB drag   pan camera",
    "Wheel       zoom",
    "SPACE       start/stop relaxation",
    "1/2/3/4     Select/HexPaint/HexToggle/Atom",
    "E           Kekule editor / simulation",
    "P           pin/unpin picked atom",
    "S           toggle surface",
    "B           toggle bonds",
    "H           toggle help",
    "ESC         unpick",
    "C           reset camera",
    "T           toggle ports",
    "F           Uff>RigidSp3>RAFF>MMFFsp3",
    "I           relax with large implicit steps",
    "L           cycle label mode",
    "K           toggle labels",
    "D           toggle debug cursor",
    "A           toggle AABB bounding boxes",
    "N           toggle non-bonded",
    "M           surface: none, model, NaCl(100)",
    "[ ]         weaker/stronger pull",
    "- +         fewer/more iters per frame",
    "CLI: --raff --2d  RAFF mode, 2D plane",
    "     --run        start relaxing",
    "     --nacl       fitted NaCl(100)",
    "     --implicit uff|mmff|raff",
    "     --nmols N  --layout lattice|random",
    "     --show-aabb  --atom-scale S",
    "     [file.xyz]",
    "     --shot out.png --frames N",
];

struct App {
    world: MolWorld, elems: Vec<String>, params: Params, uff_types: Vec<String>, charges: Vec<f64>,
    cam: Camera, selected: Option<usize>, pinned: Vec<bool>, pick_k: f64,
    show_bonds: bool, show_surface: bool, show_help: bool, show_ports: bool, show_labels: bool, show_debug_cursor: bool, label_mode: LabelMode,
    run_relax: bool, dt: f64, flim: f64, damping: f64, zero_v_on_opposition: bool, per_frame: i32, atom_scale: f32,
    view: GraphView, lines: Lines, top: Lines, pos: Vec<[f32; 4]>, points: Vec<[u32; 2]>,
    surf: Field, surf_quad: Option<[V3; 3]>,   // origin, edges u, v; None without a surface
    surf_kind: SurfKind, ions: Option<Cells>, hide: Occlusion, gl: std::rc::Rc<Gl>, // ions of a fitted surface, made when it changes; dark cavities between atoms
    mouse: [f32; 2], mods: u16, press: [Option<[f32; 2]>; 2],   // where the left and right button went down outside of the GUI
    etot: f64, eb: f64, ea: f64, ed: f64, ei: f64, enb: f64, es: f64,
    // --- Kekule editor state ---
    kekule_editor: KekuleEditor,
    builder: builder::Builder,
    show_kekule_editor: bool,
    show_hex_grid: bool,
    show_ghost_hexes: bool,
    edit_from_builder: bool,
    // --- RAFF state (rigid-atom port-based FF with non-bonded + collision) ---
    raff_state: Option<RaffState>,
    raff_topo: Option<RaffTopology>,
    raff_cfg: RaffConfig,
    raff_nbcfg: NbConfig,
    raff_nb_enabled: bool,
    raff_solver_mode: RaffSolverMode,
    raff_fire: Option<FireState>,
    raff_e_port: f64,
    raff_e_nb: f64,
    plane_2d: bool,  // constrain atoms to z=0 plane (for easier 2D testing)
    // --- Broad-phase AABB collision ---
    broad_phase: Option<BroadPhase>,  // None = O(N²) all-pairs; Some = AABB-culled
    show_aabb: bool,  // render cluster bounding boxes
    n_clusters: usize,  // number of molecules (clusters)
    implicit: bool, fmax: f64, dat_dir: PathBuf,  // relaxation with large time steps; directory with parameters
}

/// UFF parameters by atom types (C_R, H_, ...), not by elements. `setup_uff_params` switches off terms of unknown types, so these are refused here.
fn set_uff_params(world: &mut MolWorld, params: &Params, types: &[String]) {
    for (i, t) in types.iter().enumerate() { assert!(params.element_of_atom_type(t).is_some(), "set_uff_params: atom {i} has UFF type {t:?}, which is not in AtomTypes.dat / ElementTypes.dat"); }
    world.setup_uff_params(params, types);
}

impl App {
    fn new(win: &Window, gui: &Gui) -> Self {
        let gl = &win.gl;
        // --- World setup (ported from old main.rs) ---
        let workspace_root = std::path::PathBuf::from(std::env!("CARGO_MANIFEST_DIR")).join("../../..");
        let args: Vec<String> = app_args();
        let mut nmols: usize = 2; let mut layout = "lattice".to_string(); let mut spacing: f64 = 12.0;
        let mut group_size: usize = GROUP_SIZE_DEFAULT; let mut per_frame: i32 = PER_FRAME; let mut dt: f64 = 0.02;
        let mut flag_raff = false; let mut flag_2d = false; let mut flag_run = false; let mut flag_show_aabb = false; let mut atom_scale: f32 = ATOM_SCALE;
        let mut flag_implicit: Option<BondedFFMode> = None; let mut flag_nacl = false;
        let mut flag_raff_solver = RaffSolverMode::ForceMD;
        let mut flag_raff_orient = OrientMode::Adiabatic;
        let mut flag_raff_iters: usize = 4;
        let mut flag_raff_pd_inertia = true;
        let mut flag_raff_vel_reset = true;
        let mut flag_raff_hb: f64 = 0.0;  // heavy-ball momentum end value (0 = disabled)
        let mut flag_box_enabled = false;
        let mut flag_box_min: [f64; 3] = [-10.0, -10.0, 0.0];
        let mut flag_box_max: [f64; 3] = [10.0, 10.0, 10.0];
        let mut flag_box_k: f64 = 50.0;
        let mut xyz_path_arg: Option<String> = None;
        { let mut it = args.iter(); while let Some(a) = it.next() { match a.as_str() {
            "--raff" => { flag_raff = true; },
            "--2d" => { flag_2d = true; },
            "--run" => { flag_run = true; },
            "--nacl" => { flag_nacl = true; },
            "--implicit" => { flag_implicit = Some(match it.next().map(|s| s.as_str()) { Some("uff") => BondedFFMode::Uff, Some("mmff") => BondedFFMode::Mmff, Some("raff") => BondedFFMode::Raff, o => panic!("--implicit needs uff, mmff or raff, got {o:?}") }); },
            "--show-aabb" => { flag_show_aabb = true; },
            "--atom-scale" => { atom_scale = it.next().unwrap_or(&"0.25".to_string()).parse().unwrap_or(ATOM_SCALE); },
            "--nmols" => { nmols = it.next().unwrap_or(&"2".to_string()).parse().unwrap_or(2); },
            "--layout" => { layout = it.next().unwrap_or(&"lattice".to_string()).clone(); },
            "--spacing" => { spacing = it.next().unwrap_or(&"12.0".to_string()).parse().unwrap_or(12.0); },
            "--group-size" => { group_size = it.next().unwrap_or(&"32".to_string()).parse().unwrap_or(GROUP_SIZE_DEFAULT); },
            "--perFrame" => { per_frame = it.next().unwrap_or(&"100".to_string()).parse().unwrap_or(PER_FRAME); },
            "--dt" => { dt = it.next().unwrap_or(&"0.02".to_string()).parse().unwrap_or(0.02); },
            "--raff-solver" => { flag_raff_solver = match it.next().map(|s| s.as_str()) { Some("forcemd") => RaffSolverMode::ForceMD, Some("inertial") => RaffSolverMode::InertialReset, Some("fire") => RaffSolverMode::FIRE, Some("pbd") => RaffSolverMode::PBD, Some("xpbd") => RaffSolverMode::XPBD, Some("projective") => RaffSolverMode::Projective, _ => RaffSolverMode::ForceMD }; },
            "--raff-orient" => { flag_raff_orient = match it.next().map(|s| s.as_str()) { Some("dynamic") => OrientMode::Dynamic, _ => OrientMode::Adiabatic }; },
            "--raff-iters" => { flag_raff_iters = it.next().unwrap_or(&"4".to_string()).parse().unwrap_or(4); },
            "--raff-pd-inertia" => { flag_raff_pd_inertia = true; },
            "--raff-no-pd-inertia" => { flag_raff_pd_inertia = false; },
            "--raff-vel-reset" => { flag_raff_vel_reset = true; },
            "--raff-no-vel-reset" => { flag_raff_vel_reset = false; },
            "--raff-hb" => { flag_raff_hb = it.next().unwrap_or(&"0.0".to_string()).parse().unwrap_or(0.0); },
            "--box" => { flag_box_enabled = true; },
            "--box-min" => { let default = "-10,-10,0".to_string(); let v = it.next().unwrap_or(&default); let p: Vec<f64> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect(); if p.len() >= 3 { flag_box_min = [p[0], p[1], p[2]]; } },
            "--box-max" => { let default = "10,10,10".to_string(); let v = it.next().unwrap_or(&default); let p: Vec<f64> = v.split(',').filter_map(|s| s.trim().parse().ok()).collect(); if p.len() >= 3 { flag_box_max = [p[0], p[1], p[2]]; } },
            "--box-k" => { flag_box_k = it.next().unwrap_or(&"50.0".to_string()).parse().unwrap_or(50.0); },
            _ => { if !a.starts_with("--") { xyz_path_arg = Some(a.clone()); } }
        } } }
        let xyz_path: PathBuf = xyz_path_arg.map(|s| { let p = PathBuf::from(s); if p.is_absolute() { p } else { workspace_root.join(p) } }).unwrap_or_else(|| workspace_root.join("data/xyz/benzene.xyz"));
        println!("Loading XYZ: {:?}", xyz_path);
        let sys = xyz::read_xyz(&xyz_path).expect("read_xyz failed"); println!("Loaded {} atoms", sys.elems.len());

        // --- Multi-molecule layout: spawn `nmols` copies with non-overlapping AABBs ---
        // Compute the molecule's own AABB to determine spacing.
        let mut mol_min = Vec3d::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut mol_max = Vec3d::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for p in &sys.apos { mol_min.x = mol_min.x.min(p.x); mol_min.y = mol_min.y.min(p.y); mol_min.z = mol_min.z.min(p.z); mol_max.x = mol_max.x.max(p.x); mol_max.y = mol_max.y.max(p.y); mol_max.z = mol_max.z.max(p.z); }
        let mol_size = Vec3d::new(mol_max.x - mol_min.x, mol_max.y - mol_min.y, mol_max.z - mol_min.z);
        let mol_center = Vec3d::new((mol_min.x + mol_max.x) * 0.5, (mol_min.y + mol_max.y) * 0.5, (mol_min.z + mol_max.z) * 0.5);
        // collision margin: max VdW radius (approx 1.7 for C) + 0.5 Å buffer
        let rmax = 1.7; let coll_margin = rmax + 0.5;
        // For lattice: spacing = max(mol_size.xy) + coll_margin, placed on a grid
        // For random: place molecules with non-overlapping AABBs (tight touching by default)
        let mut apos_v3d = Vec::<Vec3d>::new(); let mut elems = Vec::<String>::new(); let mut charges = Vec::<f64>::new();
        let mut cluster_ranges: Vec<[u32; 2]> = Vec::with_capacity(nmols);
        let mol_natoms = sys.apos.len();
        // Compute shifts for each molecule
        let shifts: Vec<Vec3d> = match layout.as_str() {
            "random" => {
                // Random placement with non-overlapping AABBs (tight touching with collision margin)
                use std::collections::HashSet;
                let mut rng_state: u64 = 12345; // simple LCG for reproducibility
                let mut placed_aabbs: Vec<(Vec3d, Vec3d)> = Vec::new();
                let mut shifts_out = Vec::with_capacity(nmols);
                let max_attempts = 1000;
                for _ in 0..nmols {
                    let mut found = false;
                    for _attempt in 0..max_attempts {
                        // LCG random in range [-span, span]
                        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let rx = ((rng_state >> 33) as f64) / (1u64 << 31) as f64 * 2.0 - 1.0;
                        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let ry = ((rng_state >> 33) as f64) / (1u64 << 31) as f64 * 2.0 - 1.0;
                        let span = (nmols as f64).sqrt() * (mol_size.x.max(mol_size.y) + coll_margin * 2.0) * 0.7;
                        let shift = Vec3d::new(rx * span, ry * span, 0.0);
                        // Compute this molecule's AABB after shift (centered at origin + shift)
                        let lo = Vec3d::new(shift.x - mol_size.x * 0.5, shift.y - mol_size.y * 0.5, -mol_size.z * 0.5);
                        let hi = Vec3d::new(shift.x + mol_size.x * 0.5, shift.y + mol_size.y * 0.5, mol_size.z * 0.5);
                        // Check non-overlap with all placed AABBs (with collision margin)
                        let mut ok = true;
                        for &(plo, phi) in &placed_aabbs {
                            // AABB overlap test with margin
                            if hi.x + coll_margin >= plo.x && lo.x <= phi.x + coll_margin &&
                               hi.y + coll_margin >= plo.y && lo.y <= phi.y + coll_margin {
                                ok = false; break;
                            }
                        }
                        if ok {
                            placed_aabbs.push((lo, hi));
                            shifts_out.push(shift);
                            found = true;
                            break;
                        }
                    }
                    if !found { panic!("random layout: could not place molecule {} within {} attempts (try fewer molecules or larger spacing)", shifts_out.len(), max_attempts); }
                }
                let _ = HashSet::<()>::new();
                shifts_out
            }
            _ => {
                // "lattice" (default): grid layout with spacing = max(mol_size.xy) + coll_margin
                let step = mol_size.x.max(mol_size.y) + coll_margin * 2.0 + spacing * 0.0; // spacing unused for lattice; use tight by default
                let ncols = (nmols as f64).sqrt().ceil() as usize;
                let mut shifts_out = Vec::with_capacity(nmols);
                for i in 0..nmols {
                    let ix = i % ncols; let iy = i / ncols;
                    let shift = Vec3d::new((ix as f64) * step, (iy as f64) * step, 0.0);
                    shifts_out.push(shift);
                }
                shifts_out
            }
        };
        // Center the molecule at origin, then apply shift
        for (mi, shift) in shifts.iter().enumerate() {
            let i0 = apos_v3d.len();
            for (p, (el, q)) in sys.apos.iter().zip(sys.elems.iter().zip(sys.charges.iter())) {
                let centered = Vec3d::new(p.x - mol_center.x, p.y - mol_center.y, p.z - mol_center.z);
                apos_v3d.push(Vec3d::set_add(centered, *shift));
                elems.push(el.clone());
                charges.push(*q);
            }
            cluster_ranges.push([i0 as u32, apos_v3d.len() as u32]);
            let _ = mi;
        }
        let n_clusters = nmols;
        println!("Spawned {} molecules (layout={}) -> natoms={}", nmols, layout, apos_v3d.len());

        let dat_dir_candidates = [workspace_root.join("tmp/FireCore_cpp/common_resources"), workspace_root.join("data")];
        let dat_dir = dat_dir_candidates.iter().find(|d| d.join("ElementTypes.dat").exists() && d.join("AtomTypes.dat").exists() && d.join("BondTypes.dat").exists() && d.join("AngleTypes.dat").exists()).cloned().unwrap_or_else(|| dat_dir_candidates[0].clone());
        let mut params = Params::new();
        let have_params = dat_dir.join("ElementTypes.dat").exists() && dat_dir.join("AtomTypes.dat").exists() && dat_dir.join("BondTypes.dat").exists() && dat_dir.join("AngleTypes.dat").exists();
        if have_params { params.load_element_types(dat_dir.join("ElementTypes.dat")); params.load_atom_types(dat_dir.join("AtomTypes.dat")); params.load_bond_types(dat_dir.join("BondTypes.dat")); params.load_angle_types(dat_dir.join("AngleTypes.dat")); if dat_dir.join("DihedralTypes.dat").exists() { params.load_dihedral_types(dat_dir.join("DihedralTypes.dat")); } println!("Loaded {} elements, {} atom types, {} bond types", params.elements.len(), params.atom_types.len(), params.bonds.len()); }
        else { println!("WARNING: .dat files not found in {:?}; running with dummy radii/REQs/bond params", dat_dir); }

        let radii: Vec<f64> = if have_params { elems.iter().map(|el| params.get_element_type(el).map(|et| et.r_cov).unwrap_or(1.0)).collect() } else { elems.iter().map(|el| match el.as_str() { "H" => 0.31, "C" => 0.76, "N" => 0.71, "O" => 0.66, _ => 1.0 }).collect() };
        let mut b = builder::Builder::from_positions_and_radii(&apos_v3d, &elems, &radii, 0.4);
        let top = b.bake(); let mut world = MolWorld::from_topology(&top);
        world.make_neigh_bs(); world.bake_angle_neighs(); world.bake_dihedral_neighs(); world.bake_inversion_neighs(); world.map_atom_interactions();
        world.nonbonded = Some(NonBondedFF::new(world.natoms()));
        let natoms = world.natoms();
        let neighs = world.dyn_atoms.atoms.neighs.as_slice().to_vec();
        world.nonbonded.as_mut().unwrap().make_second_neighs(&neighs, natoms);
        world.nonbonded.as_mut().unwrap().set_cutoff(8.0);

        let uff_types: Vec<String>;
        { let neighs: Vec<[i32; 4]> = world.dyn_atoms.atoms.neighs.as_slice().iter().map(|q| q.as_array()).collect(); uff_types = assign_uff::assign_uff_types(&elems, &neighs); let mut counts: HashMap<String, usize> = HashMap::new(); for t in &uff_types { *counts.entry(t.clone()).or_insert(0) += 1; } let mut kv: Vec<(String, usize)> = counts.into_iter().collect(); kv.sort_unstable_by(|a, b| b.1.cmp(&a.1)); println!("=== UFF type histogram ==="); for (t, c) in kv.iter() { println!("{:6}  {}", t, c); }
        let has_sp2 = uff_types.iter().any(|t| matches!(t.as_str(), "C_R"|"C_2"|"N_R"|"O_2"|"O_R")); if has_sp2 { world.bonded_mode = BondedFFMode::Uff; println!("Detected sp2/aromatic types -> default bonded_mode = Uff"); }
        world.rigid_sp3.set_port_geometry_from_types(&uff_types);
        if have_params { for i in 0..world.natoms() { let t = uff_types[i].as_str(); let mut req = get_reqh(&params, t); if charges[i] != 0.0 { req[2] = charges[i]; } world.nonbonded.as_mut().unwrap().reqs.as_mut_slice()[i] = req; }
        world.nonbonded.as_mut().unwrap().make_plqs(2.0); println!("=== Atom types + charges ==="); for i in 0..world.natoms() { let q = world.nonbonded.as_ref().unwrap().reqs.as_slice()[i][2]; println!("atom {:3} el {:2} type {:6} Q {:8.4}", i, elems[i], uff_types[i], q); }
        set_uff_params(&mut world, &params, &uff_types);
        } else { for i in 0..world.natoms() { let mut req = [1.5, 0.1, 0.0, 0.0]; if charges[i] != 0.0 { req[2] = charges[i]; } world.nonbonded.as_mut().unwrap().reqs.as_mut_slice()[i] = req; } world.nonbonded.as_mut().unwrap().make_plqs(2.0); let apos_slice = world.dyn_atoms.atoms.apos.as_slice(); for ib in 0..world.uff.nbonds as usize { let b = world.uff.bon_atoms.as_slice()[ib]; let ia = b[0] as usize; let ja = b[1] as usize; let d = numtypes::Vec3d::set_sub(apos_slice[ja], apos_slice[ia]); let l0 = d.norm(); world.uff.bon_params.as_mut_slice()[ib] = [100.0, l0]; } }
        }
        for i in 0..world.natoms() { world.dyn_atoms.atoms.apos.as_mut_slice()[i].z += 2.0; }
        // --2d: flatten to z=0 plane for easier 2D navigation/testing
        if flag_2d { for i in 0..world.natoms() { world.dyn_atoms.atoms.apos.as_mut_slice()[i].z = 0.0; } println!("[--2d] Flattened all atoms to z=0 plane"); }
        world.update_hneigh();
        // --raff: force RAFF mode, disable surface (not needed for FF testing)
        if flag_raff {
            world.bonded_mode = BondedFFMode::Raff;
            world.surface = None;  // no surface in RAFF test mode
            println!("[--raff] Forced bonded_mode = Raff, surface disabled");
        } else {
            world.setup_nacl_surface(LATTICE_A, SURFACE_Z0 as f64, BETA_CHARGE, BETA_MORSE_RATIO, Q_AMP, PLQ_AMP);
            println!("Surface setup complete (NaCl lattice a={} Å)", LATTICE_A);
        }

        // --- Broad-phase AABB setup: one cluster per molecule ---
        // Only enable broad phase when there are multiple molecules (single molecule = O(N²) is fine)
        let broad_phase: Option<BroadPhase> = if n_clusters > 1 {
            let rcut = 8.0; // must match nonbonded cutoff
            let mut bp = BroadPhase::new(cluster_ranges.clone(), rcut);
            bp.rebuild(world.dyn_atoms.atoms.apos.as_slice());
            println!("[BroadPhase] {} clusters, rcut={} Å, {} overlapping pairs", n_clusters, rcut, bp.pairs().len());
            Some(bp)
        } else { None };

        let mut cam = Self::home_camera();
        if natoms > 0 {
            let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
            for p in world.dyn_atoms.atoms.apos.as_slice()[..natoms].iter() { let p = v3(*p); for k in 0..3 { mn[k] = mn[k].min(p[k]); mx[k] = mx[k].max(p[k]); } }
            let max_span = (0..3).map(|k| mx[k] - mn[k]).fold(2.0, f32::max);
            cam.target = std::array::from_fn(|k| (mn[k] + mx[k]) * 0.5); cam.zoom = max_span * 1.6; cam.radius = cam.radius.max(3.0 * max_span);
        }
        println!("App initialized. Controls: H=help  SPACE=relax  S=surface  B=bonds  P=pin  ESC=deselect");
        let kekule_editor = KekuleEditor::new();
        // --raff: start in simulation mode (not kekule editor), show ports, enable non-bonded
        let show_kekule_editor_init = !flag_raff && !flag_run;
        let show_ports_init = flag_raff;
        let show_surface_init = !flag_raff;
        let raff_nb_enabled_init = flag_raff;
        // RAFF mode: use higher damping (0.1 → cdamp=0.9) and fewer steps/frame for stable relaxation
        let damping_init = if flag_raff { 0.1 } else { 0.0 };
        let per_frame_init = if flag_raff { 20 } else { per_frame };
        let mut view = GraphView::new(gl, gui.font()); view.label_px = true; view.label_size = 8.0; view.label_offset = [0.0, -1.0]; view.label_color = rgb(0xFFFFFF);
        let surf = Field::new(gl, SURFACE_GRID_N, SURFACE_GRID_N); surf.set_ramp(POT_RAMP); surf.set_range(-1.0, 1.0); surf.set_smooth(true);
        let mut top = Lines::new(gl); top.on_top = true;
        let mut app = Self { implicit: false, fmax: 0.0, dat_dir, world, elems, params, uff_types, charges, cam, selected: None, pinned: vec![false; natoms], pick_k: K_PICK, show_bonds: true, show_surface: show_surface_init, show_help: true, show_ports: show_ports_init, show_labels: true, show_debug_cursor: true, label_mode: LabelMode::ElementName, run_relax: flag_run, dt, flim: 1000.0, damping: damping_init, zero_v_on_opposition: true, per_frame: per_frame_init, atom_scale, view, lines: Lines::new(gl), top, pos: vec![], points: vec![], surf, surf_quad: None, surf_kind: if flag_raff { SurfKind::None } else { SurfKind::Model }, ions: None, hide: Occlusion::new(gl, AO_RADIUS), gl: gl.clone(), mouse: [0.0; 2], mods: 0, press: [None; 2], etot: 0.0, eb: 0.0, ea: 0.0, ed: 0.0, ei: 0.0, enb: 0.0, es: 0.0, kekule_editor, builder: b, show_kekule_editor: show_kekule_editor_init, show_hex_grid: true, show_ghost_hexes: true, edit_from_builder: false, raff_state: None, raff_topo: None, raff_cfg: RaffConfig { dt: 0.02, cdamp: 0.9, rot_damp: 0.9, flim: 1000.0, xpbd_iters: flag_raff_iters, xpbd_over_relax: 1.0, orient_mode: flag_raff_orient, pd_inertia: flag_raff_pd_inertia, vel_reset: flag_raff_vel_reset, bmix_end: flag_raff_hb, box_cfg: BoxCfg { enabled: flag_box_enabled, min: Vec3d::new(flag_box_min[0], flag_box_min[1], flag_box_min[2]), max: Vec3d::new(flag_box_max[0], flag_box_max[1], flag_box_max[2]), k: flag_box_k }, ..Default::default() }, raff_nbcfg: NbConfig { enabled: false, rcut: 10.0, r_damp: 0.1, f_max: 50.0, k_coll: 100.0, excl_12: true, excl_13: true }, raff_nb_enabled: raff_nb_enabled_init, raff_solver_mode: flag_raff_solver, raff_fire: None, raff_e_port: 0.0, raff_e_nb: 0.0, plane_2d: flag_2d, broad_phase, show_aabb: flag_show_aabb, n_clusters };
        // --raff: build RAFF topology immediately
        if flag_raff { app.build_raff_from_world(); }
        if let Some(m) = flag_implicit { app.implicit = true; app.set_bonded_mode(m); }
        if flag_nacl { app.set_surface(SurfKind::Fitted); } else { app.rebuild_surface_cache(); }
        app
    }

    fn home_camera() -> Camera { let mut c = Camera::new(); c.target = [0.0, 1.0, 0.0]; c.zoom = 6.0; c.radius = 100.0; c }

    /// First of the points hit by the mouse ray, each as a sphere of radius `r`.
    fn pick(&self, ps: impl Iterator<Item = Vec3d>, r: f32) -> Option<usize> {
        let (ro, rd) = self.cam.ray(self.mouse[0], self.mouse[1]);
        ps.enumerate().filter_map(|(i, p)| ray_sphere(ro, rd, v3(p), r).map(|t| (i, t))).min_by(|a, b| a.1.total_cmp(&b.1)).map(|h| h.0)
    }
    fn pick_atom(&self) -> Option<usize> { self.pick(self.world.dyn_atoms.atoms.apos.as_slice()[..self.world.natoms()].iter().copied(), PICK_RAY_R) }
    /// Dense index (0..n_live_atoms) of a builder atom.
    fn pick_builder_atom(&self) -> Option<usize> { self.pick(self.builder.iter_atoms().map(|(_, ad)| ad.pos), 0.25) }

    fn do_relax_step(&mut self) {
        if !self.run_relax { return; }
        if self.implicit { self.do_implicit_step(); return; }
        // RAFF mode: use dedicated rigid-atom FF engine with non-bonded + collision
        if self.world.bonded_mode == BondedFFMode::Raff {
            self.do_raff_step();
            return;
        }
        // Rebuild broad-phase AABBs from current positions (if enabled)
        if let Some(ref mut bp) = self.broad_phase {
            bp.rebuild(self.world.dyn_atoms.atoms.apos.as_slice());
        }
        for _ in 0..self.per_frame {
            // Use broad-phase eval when available (identical results, fewer iterations)
            let (eb, ea, ed, ei, enb, es) = if let Some(ref bp) = self.broad_phase {
                self.world.eval_forces_broad(bp)
            } else {
                self.world.eval_forces()
            };
            self.eb = eb; self.ea = ea; self.ed = ed; self.ei = ei; self.enb = enb; self.es = es;
            self.etot = eb + ea + ed + ei + enb + es;
            // Atom dragging via spring force: only in sim mode (not edit mode)
            if !self.show_kekule_editor {
                if let Some(idx) = self.selected {
                    let (ray0, hray) = self.cam.ray(self.mouse[0], self.mouse[1]);
                    let f_spring = pull(self.world.dyn_atoms.atoms.apos.as_slice()[idx], ray0, hray, self.pick_k);
                    self.world.dyn_atoms.fapos.as_mut_slice()[idx].add(f_spring);
                }
            }
            if self.zero_v_on_opposition {
                let f = self.world.dyn_atoms.fapos.as_slice();
                let v = self.world.dyn_atoms.vapos.as_slice();
                let mut fv = 0.0;
                for i in 0..self.world.natoms() { fv += f[i].dot(v[i]); }
                if fv < 0.0 { self.world.dyn_atoms.clean_velocity(); }
            }
            let cdamp = 1.0 - self.damping;
            for ia in 0..self.world.natoms() { if self.pinned[ia] { continue; } self.world.move_atom_md(ia, self.dt, self.flim, cdamp); }
        }
    }

    /// Build RaffTopology + RaffState from the current MolWorld bond topology + positions.
    /// Called when user switches to RAFF mode (or when topology changes while in RAFF mode).
    fn build_raff_from_world(&mut self) {
        let natoms = self.world.natoms();
        let mut topo = RaffTopology::new(natoms);
        // Bond params from UFF: [k, l0] → PortParam { k_p = k/2, l0 }
        let nbonds = self.world.uff.nbonds as usize;
        let bon_atoms = self.world.uff.bon_atoms.as_slice();
        let bon_params = self.world.uff.bon_params.as_slice();
        let mut bonds = Vec::with_capacity(nbonds);
        for ib in 0..nbonds {
            let ba = bon_atoms[ib];
            let bp = bon_params[ib];
            bonds.push([ba[0], ba[1]]);
            topo.bond_params.push(molff::raff::PortParam { k_p: bp[0] * 0.5, l0: bp[1] });
        }
        topo.build_neighs_from_bonds(&bonds);
        // State from current world positions
        let ps = self.world.dyn_atoms.atoms.apos.as_slice();
        // Set port geometry from initial neighbor directions (per-atom ARAP).
        // This makes identity rotation perfectly align all ports, and the Wahba solver preserves
        // the original local geometry. Idealized sp2/sp3 ports (set_port_geometry_from_types) would
        // be geometrically inconsistent with the bond-list-order port assignment from build_neighs_from_bonds.
        topo.set_port_geometry_from_reference(&ps[0..natoms].to_vec());
        // Set non-bonded params from element types (LJ σ from vdw radius, ε small, charge from xyz)
        for i in 0..natoms {
            let el = self.elems.get(i).map(|s| s.as_str()).unwrap_or("C");
            let rvdw = self.params.element_radius_vdw(el) as f64;
            let q = self.charges.get(i).copied().unwrap_or(0.0);
            // σ ≈ 2 * rvdw (LJ sigma ≈ 2× vdw radius), ε = 0.01 eV (weak default)
            topo.nb_params[i] = NbParams { sigma: 2.0 * rvdw, epsilon: 0.01, charge: q, radius: rvdw * 0.8 };
        }
        let mut state = RaffState::new(natoms);
        state.set_positions(&ps[0..natoms].to_vec());
        // Initialize quaternions to identity (ports point in default directions)
        for i in 0..natoms { state.quat[i] = numtypes::Quat4d::new(0.0, 0.0, 0.0, 1.0); }
        // Solve initial rotations (adiabatic)
        molff::raff::solve_all_rotations(&mut state, &topo);
        self.raff_state = Some(state);
        self.raff_topo = Some(topo);
        println!("[RAFF] Built topology: {} atoms, {} bonds, {} exclusions", natoms, nbonds, natoms);
    }

    /// One RAFF relaxation step: dispatch to the selected solver, apply GUI constraints, sync.
    fn do_raff_step(&mut self) {
        // Lazy init: build RAFF state on first step
        if self.raff_state.is_none() || self.raff_topo.is_none() {
            self.build_raff_from_world();
        }
        let natoms = self.world.natoms();
        // Sync config from GUI sliders
        let mut cfg = self.raff_cfg;
        cfg.dt = self.dt;
        cfg.flim = self.flim;
        cfg.cdamp = 1.0 - self.damping;
        cfg.rot_damp = 1.0 - self.damping;
        // For position-based solvers: set dyn_mode + pos_solver from the GUI selector
        if self.raff_solver_mode.is_position_based() {
            cfg.dyn_mode = DynMode::Xpbd;
            cfg.pos_solver = self.raff_solver_mode.pos_solver().unwrap();
        }
        let mut nbcfg = self.raff_nbcfg;
        nbcfg.enabled = self.raff_nb_enabled;
        // Rebuild broad-phase AABBs from current RAFF state positions (if enabled)
        if let Some(ref mut bp) = self.broad_phase {
            let pos_vec: Vec<Vec3d> = if let Some(ref state) = self.raff_state { state.pos[0..natoms].to_vec() } else { self.world.dyn_atoms.atoms.apos.as_slice()[0..natoms].to_vec() };
            bp.rebuild(&pos_vec);
        }
        // Save pinned positions to restore after step
        let pinned_pos: Vec<Vec3d> = if let Some(ref state) = self.raff_state {
            (0..natoms).map(|i| if self.pinned[i] { state.pos[i] } else { numtypes::VEC3D_ZERO }).collect()
        } else { vec![numtypes::VEC3D_ZERO; natoms] };
        for _ in 0..self.per_frame {
            let (mut state, topo) = self.raff_state_take();  // borrow workaround
            let mut fapos = vec![numtypes::VEC3D_ZERO; natoms];
            let mut tau = vec![numtypes::VEC3D_ZERO; natoms];
            // Dispatch to selected solver — all evaluate forces internally
            let e_tot = match self.raff_solver_mode {
                RaffSolverMode::ForceMD => step_force_md(&mut state, &topo, &cfg, &mut fapos, &mut tau, &nbcfg).0,
                RaffSolverMode::InertialReset => step_inertial_reset(&mut state, &topo, &cfg, &mut fapos, &mut tau, &nbcfg).0,
                RaffSolverMode::FIRE => {
                    if self.raff_fire.is_none() {
                        self.raff_fire = Some(FireState { dt: cfg.dt, dt_max: cfg.dt * 5.0, ..Default::default() });
                    }
                    let fire = self.raff_fire.as_mut().unwrap();
                    step_fire(&mut state, &topo, &cfg, fire, &mut fapos, &mut tau, &nbcfg).0
                }
                _ if self.raff_solver_mode.is_position_based() => step_position_based(&mut state, &topo, &cfg, &nbcfg),
                _ => unreachable!(),
            };
            // Spring drag on selected atom (post-step nudge — works for all solver modes)
            if !self.show_kekule_editor {
                if let Some(idx) = self.selected {
                    let (ray0, hray) = self.cam.ray(self.mouse[0], self.mouse[1]);
                    let f_spring = spring_ray(state.pos[idx], ray0, hray, 30.0 * self.pick_k); // stiff, as the nudge is only dt²/m of it
                    let nudge = cfg.dt * cfg.dt / topo.mass[idx];
                    state.pos[idx].add(f_spring * nudge);
                }
            }
            // Apply pinning: restore pinned atoms to their saved positions
            for i in 0..natoms {
                if self.pinned[i] { state.pos[i] = pinned_pos[i]; state.vel[i] = numtypes::VEC3D_ZERO; state.omega[i] = numtypes::VEC3D_ZERO; }
            }
            // --2d: clamp z position to 0 and zero z velocity
            if self.plane_2d {
                for i in 0..natoms { state.pos[i].z = 0.0; state.vel[i].z = 0.0; state.omega[i].x = 0.0; state.omega[i].y = 0.0; }
            }
            // Energy split for display: eval port forces at new state
            let e_port = eval_port_forces(&state, &topo, &mut fapos, &mut tau);
            self.raff_state = Some(state);
            self.raff_e_port = e_port;
            self.raff_e_nb = e_tot - e_port;
            self.etot = e_tot;
        }
        // Sync positions back to world for rendering
        if let Some(ref state) = self.raff_state {
            let apos = self.world.dyn_atoms.atoms.apos.as_mut_slice();
            for i in 0..natoms {
                apos[i] = state.pos[i];
            }
        }
        let _ = quat_conj;  // suppress unused import warning
    }

    /// Helper to take raff_state (workaround for borrow checker)
    fn raff_state_take(&mut self) -> (RaffState, RaffTopology) {
        let state = self.raff_state.take().expect("raff_state must exist");
        let topo = self.raff_topo.as_ref().expect("raff_topo must exist").clone();
        (state, topo)
    }

    /// Turn the molecule of the Kekule editor into the simulated one, with all force-field parameters.
    fn bake_to_sim(&mut self) {
        let had_nonbonded = self.world.nonbonded.is_some();
        let had_surface = self.world.surface.is_some();
        self.builder.cleanup_dead();
        let top = self.builder.bake();
        let elems = self.builder.bake_elements();
        self.world = MolWorld::from_topology(&top);
        self.world.make_neigh_bs();
        self.world.bake_angle_neighs();
        self.world.bake_dihedral_neighs();
        self.world.bake_inversion_neighs();
        self.world.map_atom_interactions();
        self.elems = elems;
        let natoms = self.world.natoms();
        self.pinned = vec![false; natoms];
        let neighs_q4 = self.world.dyn_atoms.neighs();
        let neighs: Vec<[i32; 4]> = neighs_q4.iter().map(|n| [n.x, n.y, n.z, n.w]).collect();
        self.uff_types = assign_uff::assign_uff_types(&self.elems, &neighs);
        self.charges = vec![0.0; natoms];
        self.selected = None;
        // The old atom ranges and RAFF state do not fit the new atoms. Baked atoms are not sorted by molecule, so all pairs are evaluated.
        self.broad_phase = None; self.n_clusters = 1; self.raff_state = None; self.raff_topo = None; self.raff_fire = None;
        // Forcefield rebuild (MUST be done after every bake)
        if had_nonbonded {
            self.world.nonbonded = Some(NonBondedFF::new(natoms));
            self.world.nonbonded.as_mut().unwrap().make_second_neighs(neighs_q4, natoms);
            self.world.nonbonded.as_mut().unwrap().set_cutoff(8.0);
        }
        let has_sp2 = self.uff_types.iter().any(|t| matches!(t.as_str(), "C_R"|"C_2"|"N_R"|"O_2"|"O_R"));
        if has_sp2 { self.world.bonded_mode = BondedFFMode::Uff; }
        self.world.rigid_sp3.set_port_geometry_from_types(&self.uff_types);
        let have_params = !self.params.elements.is_empty() && !self.params.atom_types.is_empty() && !self.params.bonds.is_empty() && !self.params.angles.is_empty();
        if have_params {
            if let Some(ref mut nb) = self.world.nonbonded {
                for i in 0..natoms {
                    let t = self.uff_types[i].as_str();
                    let mut req = get_reqh(&self.params, t);
                    if self.charges[i] != 0.0 { req[2] = self.charges[i]; }
                    nb.reqs.as_mut_slice()[i] = req;
                }
                nb.make_plqs(2.0);
            }
            set_uff_params(&mut self.world, &self.params, &self.uff_types);
        }
        if had_surface { self.set_surface(self.surf_kind); }
        self.world.update_hneigh();
        println!("Baked to sim: {} atoms, {} bonds", self.world.natoms(), top.bonds.len());
        self.show_kekule_editor = false; // switch to sim mode after bake
    }

    /// Attach a surface and make the coefficients of atoms that belong to it. If the fitted one cannot take this molecule, there is none, and the reason is printed.
    fn set_surface(&mut self, k: SurfKind) {
        self.world.relaxer = None; self.world.surface = None; self.surf_kind = k;
        match k { SurfKind::None => {}
            SurfKind::Model => { if let Some(nb) = &mut self.world.nonbonded { if nb.morse_alpha.is_some() { nb.make_plqs(2.0); } } self.world.setup_nacl_surface(LATTICE_A, SURFACE_Z0 as f64, BETA_CHARGE, BETA_MORSE_RATIO, Q_AMP, PLQ_AMP); }
            SurfKind::Fitted => { let r = if self.world.nonbonded.is_some() { self.world.load_surface(std::path::Path::new(FITTED_NACL), FITTED_TOP) } else { Err("fitted surface needs non-bonded parameters of atoms (N)".into()) }; if let Err(e) = r { eprintln!("ERROR: no surface: {e}"); self.surf_kind = SurfKind::None; } } }
        println!("surface = {:?}", self.surf_kind); self.rebuild_surface_cache();
    }

    /// Sample the surface potential at the texel centres of a grid aligned with the lattice vectors.
    fn rebuild_surface_cache(&mut self) {
        self.surf_quad = None;
        let Some(ref surf) = self.world.surface else { return };
        if self.surf_kind == SurfKind::Fitted { self.ions = Some(ion_cells(&self.gl, surf, &self.params)); return; }
        let dummy_req = [0.0, 0.0, 1.0, 0.0]; // unit charge, no Pauli/London
        let dummy_plq = surfff::SurfaceFolded::req2plq(dummy_req, 2.0);
        // Build parallelogram from lattice vectors × replicas
        let (ax, ay, bx, by) = (surf.ax as f32, surf.ay as f32, surf.bx as f32, surf.by as f32);
        let n_rep = (16.0 / ax.hypot(ay).max(bx.hypot(by))).ceil().max(2.0).min(6.0);
        let (u, v) = ([ax * n_rep, ay * n_rep, 0.0], [bx * n_rep, by * n_rep, 0.0]);
        let o = [-0.5 * (u[0] + v[0]), -0.5 * (u[1] + v[1]), SURFACE_Z0];
        let n = SURFACE_GRID_N; let mut e = Vec::with_capacity(n * n);
        for iy in 0..n { for ix in 0..n {
            let (s, t) = ((ix as f32 + 0.5) / n as f32, (iy as f32 + 0.5) / n as f32);
            e.push(surf.eval_atom(Vec3d::new((o[0] + u[0] * s + v[0] * t) as f64, (o[1] + u[1] * s + v[1] * t) as f64, SURFACE_Z0 as f64), dummy_plq).0 as f32);
        } }
        self.surf.set(&e); self.surf_quad = Some([o, u, v]);
    }

    fn collect_lines(&mut self) {
        let (l, top) = (&mut self.lines, &mut self.top); l.clear(); top.clear();
        if !self.show_kekule_editor {
            // ===== SIMULATION MODE =====
            let ps = self.world.dyn_atoms.atoms.apos.as_slice();
            let natoms = self.world.natoms();
            if self.show_bonds { for b in &self.world.uff.bon_atoms.as_slice()[..self.world.uff.nbonds as usize] { l.line(v3(ps[b[0] as usize]), v3(ps[b[1] as usize]), LW, rgbf(0.7, 0.7, 0.7)); } }
            if self.show_ports {
                let col = rgbf(1.0, 0.5, 0.0);
                if self.world.bonded_mode == BondedFFMode::Raff {
                    // RAFF mode: draw ports from RaffState quaternions (synced with physics solver)
                    if let (Some(state), Some(topo)) = (&self.raff_state, &self.raff_topo) {
                        for i in 0..natoms { for s in 0..topo.nport[i] as usize { if topo.neigh_bs[i].as_array()[s] >= 0 { l.line(v3(state.pos[i]), v3(topo.port_tip(state, i, s)), LW, col); } } }
                    }
                } else {
                    // UFF/RigidSp3 mode: draw ports from fixed rigid_sp3 geometry
                    let rr = &self.world.rigid_sp3; let neigh_bs = self.world.dyn_atoms.atoms.neigh_bs.as_slice();
                    for i in 0..natoms { let bs = neigh_bs[i].as_array(); for s in 0..rr.nport[i] as usize { if bs[s] >= 0 { l.line(v3(ps[i]), v3(rr.get_port_tip(ps, i, s, self.world.uff.bon_params.as_slice()[bs[s] as usize][1])), LW, col); } } }
                }
            }
            // --- AABB bounding boxes (broad-phase visualization): tight green, expanded by rcut (region of the overlap test) red ---
            if let (true, Some(bp)) = (self.show_aabb, &self.broad_phase) {
                let m = Vec3d::new(bp.rcut, bp.rcut, bp.rcut);
                for bb in &bp.aabbs { l.aabb(v3(bb.a), v3(bb.b), LW, rgba([0.0, 0.8, 0.2, 0.6])); l.aabb(v3(bb.a - m), v3(bb.b + m), LW, rgba([0.8, 0.2, 0.0, 0.4])); }
            }
            // --- Picked atom: ring and line to the mouse at the depth of the atom ---
            if let Some(idx) = self.selected {
                let p = v3(ps[idx]);
                let r = if self.show_ports { 0.03 } else { self.params.element_radius_vdw(&self.elems[idx]) * self.atom_scale };
                top.ring(p, self.cam.fwd(), r * 1.6, LW, if self.pinned[idx] { rgb(0xFFFF00) } else { rgbf(0.0, 1.0, 0.4) });
                top.line(p, mouse_at_depth(&self.cam, self.mouse, p), LW, rgb(0xFF0000));
            }
        } else {
            // ===== EDIT MODE ===== everything lies in the plane of the surface, so it is drawn over it
            for (on, r, c) in [(self.show_hex_grid, 0.03, 0.4), (self.show_ghost_hexes, 0.02, 0.3)] {
                if on { for p in collect_hex_grid_points(&self.builder.hex_tiles, self.kekule_editor.a_cc) { top.cross(v3(p), r, LW, rgba([c, c, c, c])); } }
            }
            for (a, b) in collect_builder_bonds(&self.builder) { top.line(v3(a), v3(b), LW, rgba([0.9, 0.7, 0.3, 0.8])); }
            for (p, el) in collect_builder_atoms(&self.builder) { top.cross(v3(p), 0.12, LW, rgba(element_color(&el))); }
            if let Some((_, ad)) = self.selected.and_then(|i| self.builder.iter_atoms().nth(i)) { top.ring(v3(ad.pos), self.cam.fwd(), 0.25, LW, rgbf(0.0, 1.0, 0.4)); }
        }
        l.axes([0.0; 3], 1.0, LW);
        if self.show_debug_cursor { top.cross(mouse_at_depth(&self.cam, self.mouse, self.cam.target), 0.5, LW, rgb(0x00FF00)); }
        l.upload(); top.upload();
    }

    /// Atoms with labels from the current world, or only labels at the atoms of the editor.
    fn prepare(&mut self) {
        self.pos.clear(); self.points.clear();
        let mode = if self.show_labels { self.label_mode } else { LabelMode::None };
        let labels: Vec<String>;
        if self.show_kekule_editor {
            for (_, ad) in self.builder.iter_atoms() { let [x, y, z] = v3(ad.pos); self.pos.push([x, y, z, 0.15]); }
            labels = self.builder.iter_atoms().enumerate().map(|(i, (_, ad))| match mode { LabelMode::None => String::new(), LabelMode::AtomNumber => i.to_string(), LabelMode::Charge => format!("{:.2}", 0.0), LabelMode::AtomType | LabelMode::ElementName => ad.element.clone() }).collect();
        } else {
            for (i, p) in self.world.dyn_atoms.atoms.apos.as_slice()[..self.world.natoms()].iter().enumerate() {
                assert!(p.norm2().is_finite(), "editor: atom {i} {} at ({}, {}, {}), Etot={} dt={} mode={:?}", self.elems[i], p.x, p.y, p.z, self.etot, self.dt, self.world.bonded_mode);
                let [x, y, z] = v3(*p); let c = self.params.element_color_f32(&self.elems[i]);
                self.pos.push([x, y, z, self.params.element_radius_vdw(&self.elems[i]) * self.atom_scale]); self.points.push([i as u32, rgbf(c[0], c[1], c[2])]);
            }
            labels = (0..self.pos.len()).map(|i| match mode { LabelMode::None => String::new(), LabelMode::AtomNumber => i.to_string(), LabelMode::AtomType => self.uff_types[i].clone(), LabelMode::Charge => format!("{:.2}", self.charges[i]), LabelMode::ElementName => self.elems[i].clone() }).collect();
        }
        if !self.pos.is_empty() { self.view.set_pos(&self.pos); }
        self.view.set_points(&self.points); self.view.set_labels(labels.iter().enumerate().map(|(i, s)| (i, s.as_str())));
        self.collect_lines();
    }

    fn draw(&mut self) {
        let ions = self.ions.as_ref().filter(|_| self.show_surface && self.surf_kind == SurfKind::Fitted); self.cam.sun = ions.map(|_| unit(SUN));
        if let (true, Some([o, u, v])) = (self.show_surface, self.surf_quad) { self.surf.draw3(&self.cam, o, u, v, 0.0, if self.show_kekule_editor { 0.999 } else { 1.0 }); }   // alpha < 1 leaves depth alone: labels of edited atoms at or below the surface stay readable
        if let Some(c) = ions { c.draw(&self.cam, (!self.pos.is_empty()).then_some(&self.view.pos)); }
        self.lines.draw(&self.cam); self.top.draw(&self.cam);
        if !self.pos.is_empty() { self.view.draw(&self.cam); }
        if self.show_surface && self.surf_kind == SurfKind::Fitted { self.hide.draw(&self.cam); }
    }

    /// Mouse and keys that the GUI did not use.
    fn event(&mut self, e: &Event) {
        match *e {
            Event::MouseMove { .. } | Event::Wheel { .. } => { cam_mouse(&mut self.cam, e, self.mods); }
            Event::MouseDown { button, .. } if button == sys::LEFT || button == sys::RIGHT => self.press[(button == sys::RIGHT) as usize] = Some(self.mouse),
            Event::MouseUp { button, .. } if button == sys::LEFT || button == sys::RIGHT => {
                let Some([x, y]) = self.press[(button == sys::RIGHT) as usize].take() else { return };
                if (self.mouse[0] - x).hypot(self.mouse[1] - y) < CLICK_PX { if button == sys::LEFT { self.click(); } else { self.right_click(); } }
            }
            Event::KeyDown { key: key::ESCAPE, .. } => self.selected = None,
            Event::Text(ref s) => for c in s.chars() { self.shortcut(c.to_ascii_lowercase()); },   // characters, not keys: digits and brackets work on every keyboard layout
            _ => {}
        }
    }

    fn click(&mut self) {
        if !self.show_kekule_editor { let i = self.pick_atom(); self.selected = if self.selected == i { None } else { i }; return; }
        match self.kekule_editor.edit_mode {
            EditMode::Select => { let i = self.pick_builder_atom(); self.selected = if self.selected == i { None } else { i }; }
            EditMode::HexPaint | EditMode::HexToggle | EditMode::AtomDraw => if let Some(p) = mouse_z0(&self.cam, self.mouse) {
                if self.kekule_editor.on_click(&mut self.builder, p) { self.edit_from_builder = true; println!("Builder modified: {}", builder_summary(&self.builder)); }
            },
            EditMode::BondDraw => {}
        }
    }

    fn right_click(&mut self) {
        if !self.show_kekule_editor { self.selected = None; return; }
        match self.kekule_editor.edit_mode {
            EditMode::HexPaint | EditMode::HexToggle => if let Some(p) = mouse_z0(&self.cam, self.mouse) {
                if self.kekule_editor.on_right_click(&mut self.builder, p) { self.edit_from_builder = true; println!("Builder modified (right-click): {}", builder_summary(&self.builder)); }
            },
            EditMode::Select | EditMode::AtomDraw => self.selected = None,
            EditMode::BondDraw => {}
        }
    }

    fn set_bonded_mode(&mut self, m: BondedFFMode) {
        self.world.bonded_mode = m; self.world.relaxer = None; if m == BondedFFMode::Mmff { self.implicit = true; } if m == BondedFFMode::Raff { self.build_raff_from_world(); }
        println!("bonded_mode = {:?}", self.world.bonded_mode);
    }

    fn set_implicit(&mut self, on: bool) { self.implicit = on || self.world.bonded_mode == BondedFFMode::Mmff; println!("implicit = {}{}", self.implicit, if self.implicit != on { " (MMFFsp3 has no other solver)" } else { "" }); }

    /// Why the implicit solver cannot run in the present state, if so.
    fn implicit_problem(&self) -> Option<String> {
        let (w, m) = (&self.world, self.world.bonded_mode); if m == BondedFFMode::RigidSp3 { return Some("Rigid sp3 is not supported".into()); }
        if m == BondedFFMode::Mmff { if let Some(e) = self.elems.iter().find(|e| !matches!(e.as_str(), "H" | "C" | "N" | "O")) { return Some(format!("MMFFsp3 has no type for {e}")); } }
        if m == BondedFFMode::Raff && (self.plane_2d || self.raff_cfg.box_cfg.enabled) { return Some("2D plane and box are not supported".into()); }
        if w.surface.is_some() && !w.nonbonded.as_ref().map_or(false, |nb| nb.plqs.as_slice().iter().any(|p| p[0] != 0.0)) { return Some("surface needs non-bonded parameters of atoms".into()); } None
    }
    /// One large step per frame (surfmol::relax). The solver is built at the first step and dropped whenever forcefield, non-bonded or surface change.
    fn do_implicit_step(&mut self) {
        if let Some(s) = self.implicit_problem() { println!("implicit relaxation stopped: {s}"); self.run_relax = false; return; }
        if self.world.relaxer.is_none() { let cfg = StiffCfg::default(); match self.world.bonded_mode {
            BondedFFMode::Uff => self.world.setup_relax_uff(cfg), BondedFFMode::Mmff => self.world.setup_relax_mmff(&self.elems, &load_mmff_params(&self.dat_dir), cfg),
            BondedFFMode::Raff => { self.build_raff_from_world(); self.world.setup_relax_ports(self.raff_topo.clone().unwrap(), self.raff_state.clone().unwrap(), cfg) } BondedFFMode::RigidSp3 => unreachable!() } }
        self.world.relaxer.as_mut().unwrap().set_fixed(&self.pinned);
        let (cam, mouse, k, sel) = (&self.cam, self.mouse, self.pick_k, if self.show_kekule_editor { None } else { self.selected });
        let s = self.world.relax_step(&mut |x, f| { if let Some(i) = sel { let (ray0, hray) = cam.ray(mouse[0], mouse[1]); f[i].add(pull(x[i], ray0, hray, k)); } 0.0 }); self.etot = s.e; self.fmax = s.fmax;
        if self.world.bonded_mode == BondedFFMode::Raff { let (st, t) = (self.raff_state.as_mut().unwrap(), self.raff_topo.as_ref().unwrap()); st.pos.copy_from_slice(&self.world.dyn_atoms.apos()[..t.natoms]); molff::raff::solve_all_rotations(st, t); } // ports are drawn from here
    }

    /// Between the simulation and the editor: an index of an atom in one has no meaning in the other.
    fn set_editing(&mut self, on: bool) { self.show_kekule_editor = on; self.selected = None; println!("show_kekule_editor = {on}"); }

    fn shortcut(&mut self, c: char) {
        match c {
            ' ' => { self.run_relax = !self.run_relax; println!("relax = {}", self.run_relax); }
            'h' => self.show_help = !self.show_help,
            'b' => self.show_bonds = !self.show_bonds,
            's' => self.show_surface = !self.show_surface,
            't' => self.show_ports = !self.show_ports,
            'k' => self.show_labels = !self.show_labels,
            'd' => self.show_debug_cursor = !self.show_debug_cursor,
            'a' => { self.show_aabb = !self.show_aabb; println!("show_aabb = {}", self.show_aabb); }
            'p' => if let (Some(idx), false) = (self.selected, self.show_kekule_editor) { self.pinned[idx] = !self.pinned[idx]; },
            'c' => self.cam = Self::home_camera(),
            'l' => { let k = LABEL_MODES.iter().position(|&m| m == self.label_mode).unwrap(); self.label_mode = LABEL_MODES[(k + 1) % LABEL_MODES.len()]; println!("label_mode = {:?}", self.label_mode); }
            'e' => self.set_editing(!self.show_kekule_editor),
            'f' => self.set_bonded_mode(match self.world.bonded_mode { BondedFFMode::Uff => BondedFFMode::RigidSp3, BondedFFMode::RigidSp3 => BondedFFMode::Raff, BondedFFMode::Raff => BondedFFMode::Mmff, BondedFFMode::Mmff => BondedFFMode::Uff }),
            'i' => self.set_implicit(!self.implicit),
            '1'..='4' => { let m = EDIT_MODES[c as usize - '1' as usize]; self.kekule_editor.set_edit_mode(m); println!("edit_mode = {m:?}"); }
            'n' => { self.world.relaxer = None; if self.surf_kind == SurfKind::Fitted { println!("the fitted surface needs non-bonded parameters, it is switched off too"); self.set_surface(SurfKind::None); } if self.world.nonbonded.is_some() { self.world.nonbonded = None; println!("nonbonded = None"); } else { let mut nb = NonBondedFF::new(self.world.natoms()); nb.set_cutoff(8.0); self.world.nonbonded = Some(nb); println!("nonbonded = LJ+Coulomb"); } }
            'm' => self.set_surface(match self.surf_kind { SurfKind::None => SurfKind::Model, SurfKind::Model => SurfKind::Fitted, SurfKind::Fitted => SurfKind::None }),
            '[' => { self.pick_k *= 0.8; println!("pick_k = {}", self.pick_k); }
            ']' => { self.pick_k *= 1.25; println!("pick_k = {}", self.pick_k); }
            '-' => { self.per_frame = (self.per_frame / 2).max(1); println!("per_frame = {}", self.per_frame); }
            '=' | '+' => { self.per_frame = (self.per_frame * 2).min(2000); println!("per_frame = {}", self.per_frame); }
            _ => {}
        }
    }
}

const GRAY: u32 = rgb(0xA0A0A0);
const YELLOW: u32 = rgb(0xFFFF00);

/// Widgets; `Ui::sync` ties them to the variables of `App`.
struct Ui {
    energy: [Id; 3], relax: Id,
    kekule: Id, edit_mode: Id, atom_type: Id, auto_h: Id, auto_bonds: Id, snap: Id, hex_grid: Id, ghosts: Id, builder: Id, cleanup: Id, bake: Id, export: Id, rows: Id, bottom: Id, top: Id, ribbon: Id,
    help: Id, atom: Id, info: [Id; 4],
    per_frame: Id, dt: Id, damping: Id, zero_v: Id, atom_scale: Id, label_mode: Id, bonded: Id, implicit: Id, nb_text: Id, surf_text: Id, aabb: Id, clusters: Id,
    raff: Id, solver: Id, orient: Id, nb: Id, plane: Id, pd: Id, iters: Id, inertia: Id, vel_reset: Id, hb: Id, hb_group: Id, hb0: Id, hb1: Id,
    rcut: Id, k_coll: Id, f_max: Id, excl12: Id, excl13: Id, box_on: Id, box_group: Id, box_k: Id, corners: [Id; 6], raff_e: [Id; 3],
}

/// Tie a `choice` to a variable that takes one of the values `all`, in the order of the items.
fn sync_enum<T: Copy + PartialEq + std::fmt::Debug>(g: &mut Gui, id: Id, v: &mut T, all: &[T]) -> bool {
    let mut k = all.iter().position(|x| x == v).unwrap_or_else(|| panic!("{v:?} is not among the choices {all:?}"));
    let changed = g.sync(id, &mut k); *v = all[k]; changed
}

impl Ui {
    fn new(g: &mut Gui) -> Ui {
        let p = g.window("SurfMol", 0, 0, 376); g.dock(p, Side::Left, 376);
        let energy = [g.label(p, ""), g.colored(p, "", GRAY), g.colored(p, "", GRAY)]; let relax = g.colored(p, "", GRAY);
        let kekule = g.group(p, "Kekule editor"); let q = kekule;
        let edit_mode = g.choice(q, "edit mode", &["Select (1)", "HexPaint (2)", "HexToggle (3)", "AtomDraw (4)"], 0); let atom_type = g.choice(q, "atom type", &["C", "N", "O", "H"], 0);
        let r = g.row(q); let (auto_h, auto_bonds) = (g.check(r, "auto H", false), g.check(r, "auto bonds", false));
        let r = g.row(q); let (snap, hex_grid, ghosts) = (g.check(r, "snap", false), g.check(r, "hex grid", false), g.check(r, "ghosts", false));
        let builder = g.label(q, ""); let r = g.row(q); let (cleanup, bake, export) = (g.button(r, "Cleanup"), g.button(r, "Bake to sim"), g.button(r, "Export XYZ"));
        let (rows, bottom, top, ribbon) = (g.int_slider(q, "ribbon rows", 1, 1, 20), g.text(q, "bottom", ""), g.text(q, "top", ""), g.button(q, "Generate ribbon"));
        let help = g.group(p, "Help [H]"); for s in HELP { g.colored(help, s, GRAY); }

        let p = g.window("Settings", 0, 0, 320); g.dock(p, Side::Right, 320);
        let atom = g.group(p, ""); let info = [g.colored(atom, "", YELLOW), g.colored(atom, "", GRAY), g.colored(atom, "", GRAY), g.colored(atom, "", GRAY)]; g.separator(atom);
        let (per_frame, dt, damping) = (g.int_slider(p, "iters/frame", 1, 1, 2000), g.number(p, "time step dt", 0.02, 0.0005), g.slider(p, "damping", 0.0, 0.0, 1.0)); g.edit_item(dt, |i| { i.lo = 0.0001; i.hi = 0.5; i.digits = 4; });
        let zero_v = g.check(p, "zero V when F.V < 0 (3N)", false); g.separator(p);
        let (atom_scale, label_mode) = (g.slider(p, "atom size", 0.25, 0.05, 0.5), g.choice(p, "labels", &["None", "Atom Number", "Atom Type", "Charge", "Element Name"], 0));
        let bonded = g.choice(p, "bonded FF", &["UFF", "Rigid sp3", "RAFF", "MMFFsp3"], 0); let implicit = g.check(p, "large steps, implicit (I)", false); g.separator(p);
        let (nb_text, surf_text, aabb, clusters) = (g.colored(p, "", YELLOW), g.colored(p, "", YELLOW), g.check(p, "show AABB (A)", false), g.colored(p, "", GRAY));

        let raff = g.group(p, "RAFF"); let q = raff;
        let (solver, orient) = (g.choice(q, "solver", &RaffSolverMode::ALL.map(|m| m.label()), 0), g.choice(q, "orient", &["Adiabatic", "Dynamic"], 0));
        let (nb, plane) = (g.check(q, "non-bonded (LJ+Coul+Coll)", false), g.check(q, "2D plane (z=0 constraint)", false));
        let pd = g.group(q, "PD options"); let (iters, inertia, vel_reset, hb) = (g.int_slider(pd, "inner iters", 1, 1, 32), g.check(pd, "PD inertia (outer loop)", false), g.check(pd, "vel reset (v.F<0 : v=0)", false), g.slider(pd, "heavy-ball momentum", 0.0, 0.0, 0.95));
        let hb_group = g.group(pd, ""); let (hb0, hb1) = (g.int_slider(hb_group, "HB start iter", 0, 0, 10), g.int_slider(hb_group, "HB end iter", 1, 1, 20));
        g.separator(q); let (rcut, k_coll, f_max) = (g.slider(q, "rcut [A]", 3.0, 3.0, 20.0), g.slider(q, "k_coll", 0.0, 0.0, 500.0), g.slider(q, "f_max", 0.0, 0.0, 200.0));
        let (excl12, excl13) = (g.check(q, "exclude 1-2", false), g.check(q, "exclude 1-3", false));
        g.separator(q); let box_on = g.check(q, "harmonic box (AABB)", false); let box_group = g.group(q, ""); let box_k = g.slider(box_group, "k_box [eV/A^2]", 1.0, 1.0, 500.0);
        let corners = ["min", "max"].map(|s| { let r = g.row(box_group); ["x", "y", "z"].map(|x| { let i = g.number(r, &format!("{s} {x}"), 0.0, 0.1); g.edit_item(i, |i| { i.lo = -50.0; i.hi = 50.0; i.digits = 1; }); i }) });
        g.separator(q); let raff_e = [g.colored(q, "", rgb(0x64C8FF)), g.colored(q, "", rgb(0x64C8FF)), g.colored(q, "", YELLOW)];
        let [[c0, c1, c2], [c3, c4, c5]] = corners;
        Ui { energy, relax, kekule, edit_mode, atom_type, auto_h, auto_bonds, snap, hex_grid, ghosts, builder, cleanup, bake, export, rows, bottom, top, ribbon, help, atom, info, per_frame, dt, damping, zero_v, atom_scale, label_mode, bonded, implicit, nb_text, surf_text, aabb, clusters,
            raff, solver, orient, nb, plane, pd, iters, inertia, vel_reset, hb, hb_group, hb0, hb1, rcut, k_coll, f_max, excl12, excl13, box_on, box_group, box_k, corners: [c0, c1, c2, c3, c4, c5], raff_e }
    }

    /// Take over what the user changed in the widgets.
    fn sync(&self, g: &mut Gui, a: &mut App) {
        for e in g.events() { if let slimgl::Ev::Click(i) = e {
            if i == self.cleanup { a.builder.cleanup_dead(); a.edit_from_builder = true; }
            if i == self.bake { a.bake_to_sim(); }
            if i == self.export { println!("=== XYZ Export ===\n{}", export_xyz(&a.builder)); }
            if i == self.ribbon {
                let k = &a.kekule_editor; let (pass_bottom, pass_top) = (parse_passivation_string(&k.ribbon_bottom), parse_passivation_string(&k.ribbon_top));
                build_zigzag_ribbon(&mut a.builder, k.ribbon_rows, pass_bottom.len() as i32, &pass_bottom, &pass_top, k.a_cc, 1.0);
                a.edit_from_builder = true; println!("Generated ribbon: {}", builder_summary(&a.builder));
            }
        } }
        let k = &mut a.kekule_editor;
        sync_enum(g, self.edit_mode, &mut k.edit_mode, &EDIT_MODES); sync_enum(g, self.atom_type, &mut k.atom_type, &ATOM_TYPES);
        for (id, v) in [(self.auto_h, &mut k.auto_h_cap), (self.auto_bonds, &mut k.auto_bonds), (self.snap, &mut k.grid_mode), (self.hex_grid, &mut a.show_hex_grid), (self.ghosts, &mut a.show_ghost_hexes)] { g.sync(id, v); }
        g.sync(self.rows, &mut k.ribbon_rows); g.sync(self.bottom, &mut k.ribbon_bottom); g.sync(self.top, &mut k.ribbon_top);

        g.sync(self.per_frame, &mut a.per_frame); g.sync(self.dt, &mut a.dt); g.sync(self.damping, &mut a.damping); g.sync(self.zero_v, &mut a.zero_v_on_opposition);
        g.sync(self.atom_scale, &mut a.atom_scale); sync_enum(g, self.label_mode, &mut a.label_mode, &LABEL_MODES); g.sync(self.aabb, &mut a.show_aabb);
        let mut m = a.world.bonded_mode; if sync_enum(g, self.bonded, &mut m, &BONDED_MODES) && m != a.world.bonded_mode { a.set_bonded_mode(m); }
        let mut on = a.implicit; g.sync(self.implicit, &mut on); if on != a.implicit { a.set_implicit(on); }

        let (c, n) = (&mut a.raff_cfg, &mut a.raff_nbcfg);
        sync_enum(g, self.solver, &mut a.raff_solver_mode, &RaffSolverMode::ALL); sync_enum(g, self.orient, &mut c.orient_mode, &ORIENT_MODES);
        for (id, v) in [(self.nb, &mut a.raff_nb_enabled), (self.plane, &mut a.plane_2d), (self.inertia, &mut c.pd_inertia), (self.vel_reset, &mut c.vel_reset), (self.excl12, &mut n.excl_12), (self.excl13, &mut n.excl_13), (self.box_on, &mut c.box_cfg.enabled)] { g.sync(id, v); }
        g.sync(self.iters, &mut c.xpbd_iters); g.sync(self.hb, &mut c.bmix_end); g.sync(self.hb0, &mut c.bmix_istart); g.sync(self.hb1, &mut c.bmix_iend);
        g.sync(self.rcut, &mut n.rcut); g.sync(self.k_coll, &mut n.k_coll); g.sync(self.f_max, &mut n.f_max); g.sync(self.box_k, &mut c.box_cfg.k);
        let (lo, hi) = (&mut c.box_cfg.min, &mut c.box_cfg.max); for (id, v) in self.corners.iter().zip([&mut lo.x, &mut lo.y, &mut lo.z, &mut hi.x, &mut hi.y, &mut hi.z]) { g.sync(*id, v); }
    }

    /// Texts and visibility.
    fn show(&self, g: &mut Gui, a: &App) {
        g.set_label(self.energy[0], &format!("Etotal = {:10.4} eV", a.etot));
        g.set_label(self.energy[1], &format!("bond={:8.3} angle={:8.3} dihed={:8.3}", a.eb, a.ea, a.ed)); g.set_label(self.energy[2], &format!("inv ={:8.3} nb   ={:8.3} surf ={:8.3}", a.ei, a.enb, a.es));
        if let (true, Some(r)) = (a.implicit, &a.world.relaxer) { // energies of single terms are not separated there
            g.set_label(self.energy[1], &format!("implicit: max|F| = {:.1e} eV/A, step {:.0} fs", a.fmax, r.dt())); g.set_label(self.energy[2], &format!("steps {}, contacts {}", r.count.outer, r.nb.as_ref().map_or(0, |p| p.n_active()))); }
        g.set_label(self.relax, if a.run_relax { "Relaxation: ON  (SPACE to pause)  H: help" } else { "Relaxation: OFF (SPACE to run)    H: help" });
        let c = if a.run_relax { rgb(0x00FF00) } else { GRAY }; if g.get(self.relax).color != c { g.edit_item(self.relax, |i| i.color = c); }
        g.show(self.kekule, a.show_kekule_editor); g.show(self.help, a.show_help); g.set_label(self.builder, &format!("Builder: {}", builder_summary(&a.builder)));

        let info = a.selected.and_then(|i| if a.show_kekule_editor {
            a.builder.iter_atoms().nth(i).map(|(_, ad)| (ad.element.clone(), ad.pos, if ad.is_h_cap { "[H-cap]" } else { "" }))
        } else { Some((a.elems[i].clone(), a.world.dyn_atoms.atoms.apos.as_slice()[i], if a.pinned[i] { "[PINNED]  Press P to unpin" } else { "Press P to pin" })) });
        g.show(self.atom, info.is_some());
        if let (Some((el, p, note)), Some(i)) = (info, a.selected) {
            for (id, s) in self.info.iter().zip([format!("Atom {i}: {el}"), note.to_string(), format!("pos: {:.3} {:.3} {:.3}", p.x, p.y, p.z), format!("RvdW = {:.3} A", a.params.element_radius_vdw(&el))]) { g.set_label(*id, &s); }
        }
        g.set_label(self.nb_text, &format!("Non-bonded (N): {}", if a.world.nonbonded.is_some() { "LJ+Coulomb" } else { "None" })); g.set_label(self.surf_text, &format!("Surface (M): {}", match a.surf_kind { SurfKind::None => "None", SurfKind::Model => "NaCl model", SurfKind::Fitted => "NaCl(100) fitted" }));
        g.show(self.clusters, a.broad_phase.is_some()); if let Some(bp) = &a.broad_phase { g.set_label(self.clusters, &format!("Clusters: {}, BP pairs: {}", a.n_clusters, bp.pairs().len())); }

        g.show(self.raff, a.world.bonded_mode == BondedFFMode::Raff); g.show(self.pd, a.raff_solver_mode.is_position_based()); g.show(self.hb_group, a.raff_cfg.bmix_end > 0.0); g.show(self.box_group, a.raff_cfg.box_cfg.enabled);
        for (id, s, e) in [(self.raff_e[0], "E_port", a.raff_e_port), (self.raff_e[1], "E_nb  ", a.raff_e_nb), (self.raff_e[2], "E_tot ", a.etot)] { g.set_label(id, &format!("{s} = {e:.4} eV")); }
    }
}

fn main() {
    let mut win = Window::from_args("SurfMol", 1800, 1000); let mut gui = Gui::new(&win.gl);
    let ui = Ui::new(&mut gui); let mut app = App::new(&win, &gui);
    while win.pump(!app.run_relax && !gui.needs_redraw()) {
        for e in std::mem::take(&mut win.events) {
            if let Event::KeyDown { mods, .. } | Event::KeyUp { mods, .. } = e { app.mods = mods; }
            app.mouse = win.mouse;
            if !gui.handle(&e) { app.event(&e); }
        }
        ui.sync(&mut gui, &mut app);
        app.do_relax_step();
        ui.show(&mut gui, &app);
        app.cam.viewport(gui.free_rect());
        app.prepare();
        win.begin(rgb(0x505050)); app.draw(); gui.draw(); win.swap();
    }
    if win.is_offscreen() { println!("Etotal = {:.6} eV (bond {:.6} angle {:.6} dihed {:.6} inv {:.6} nb {:.6} surf {:.6}), {} atoms, {:?}", app.etot, app.eb, app.ea, app.ed, app.ei, app.enb, app.es, app.world.natoms(), app.world.bonded_mode); }
}
