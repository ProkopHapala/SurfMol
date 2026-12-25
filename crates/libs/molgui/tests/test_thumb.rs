//! Drawing checks in a hidden window (needs a display and OpenGL 3.3; `xvfb-run` is enough). One test, because there is one GL context.
//! Pictures: debug/molgui_thumbs/all.png
use std::path::PathBuf;
use moltopo::{params::Params, xyz::read_xyz};
use molgui::gui::{thumbnailer::{bonds_by_radii, MolPic}, view::{mouse_at_depth, mouse_z0, spring_ray, v3, v3d}};
use numtypes::Vec3d;
use slimgl::{gpu::write_png, math::*, *};

#[test]
fn drawing() {
    const T: i32 = 128; const COLS: i32 = 10;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let mut params = Params::new();
    params.load_element_types(root.join("data/ElementTypes.dat")); params.load_atom_types(root.join("data/AtomTypes.dat"));
    let mut files: Vec<PathBuf> = std::fs::read_dir(root.join("data/xyz")).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "xyz")).collect(); files.sort();
    let mut mols = vec![];
    for f in &files { match read_xyz(f) { Ok(s) => mols.push((f.file_stem().unwrap().to_string_lossy().into_owned(), s)), Err(e) => println!("not read: {}: {e}", f.display()) } }
    assert!(mols.len() > 70, "only {} of {} molecules read", mols.len(), files.len());
    let mut win = Window::offscreen(COLS * T, (mols.len() as i32 + COLS - 1) / COLS * T, 2); let gl = win.gl.clone(); let gui = Gui::new(&gl);
    let (w, h) = (win.w, win.h); let mut view = GraphView::new(&gl, gui.font()); let mut cam = Camera::new();

    // One sphere of radius 1 A, 6 A across the picture: its disc has the analytical area
    view.smooth = false; view.set_pos(&[[0.0, 0.0, 0.0, 1.0]]); view.set_points(&[[0, rgb(0xFF0000)]]);
    cam.viewport([0, 0, T, T]); cam.zoom = 3.0;
    win.begin(rgb(0)); view.draw(&cam); win.swap();
    let n = win.target().pixels().iter().filter(|p| p[0] > 10).count() as f32; let want = std::f32::consts::PI * (T as f32 / 6.0).powi(2);
    println!("sphere: {n} pixels, analytical {want:.1}, deviation {:+.2} %", 100.0 * (n / want - 1.0));
    assert!((n / want - 1.0).abs() < 0.02, "disc of a sphere: {n} pixels, expected {want}");

    // All molecules; every picture must hold something and touch no edge of its tile
    view.smooth = true; win.begin(rgb(0x14141F));
    for (i, (_, s)) in mols.iter().enumerate() { let i = i as i32; MolPic::new(&s.apos, &s.elems, &bonds_by_radii(&s.apos, &s.elems, &params), &params).thumbnail(&mut view, &mut cam, [i % COLS * T, i / COLS * T, T, T]); }
    win.swap();
    let px = win.target().pixels(); let lit = |x: i32, y: i32| { px[(y * w + x) as usize][..3] != [0x14, 0x14, 0x1F] };
    let dir = root.join("debug/molgui_thumbs"); std::fs::create_dir_all(&dir).unwrap(); write_png(dir.join("all.png").to_str().unwrap(), w, h, &px);
    let mut least = (usize::MAX, "");
    for (i, (name, s)) in mols.iter().enumerate() {
        let (x0, y0) = (i as i32 % COLS * T, i as i32 / COLS * T); let n = (0..T * T).filter(|k| lit(x0 + k % T, y0 + k / T)).count(); if n < least.0 { least = (n, name); }
        let edge = (0..T).filter(|&k| lit(x0 + k, y0) || lit(x0 + k, y0 + T - 1) || lit(x0, y0 + k) || lit(x0 + T - 1, y0 + k)).count();
        assert!(n > 50 && edge < T as usize / 4, "{name} ({} atoms): {n} pixels drawn, {edge} on the edge of the tile", s.apos.len());
    }
    println!("{} molecules drawn, fewest pixels: {} in {}", mols.len(), least.0, least.1);

    // Mouse: a point drawn at a pixel is found again from that pixel
    cam = Camera::new(); cam.viewport([300, 0, 700, 500]); cam.target = [1.0, 2.0, 0.5]; cam.look([0.3, -0.5, 0.8], [0.0, 1.0, 0.0]);
    for persp in [false, true] {
        cam.persp = persp; let p = Vec3d::new(2.5, -1.5, 0.0); let q = cam.project(v3(p)).unwrap(); let m = [q[0], q[1]];
        let (a, b) = ((mouse_z0(&cam, m).unwrap() - p).norm(), (v3d(mouse_at_depth(&cam, m, v3(p))) - p).norm());
        let (ro, rd) = cam.ray(400.0, 200.0); let f = spring_ray(p, ro, rd, 30.0); let along = f.dot(v3d(rd)) / f.norm(); let off = norm(cross(sub(v3(p), ro), rd)) as f64;
        println!("persp={persp}: point found within {a:.1e}, {b:.1e} A; spring |F|/k={:.5} for distance {off:.5}, part along the ray {along:.1e}", f.norm() / 30.0);
        assert!(a < 1e-4 && b < 1e-4 && along.abs() < 1e-5 && (f.norm() / 30.0 - off).abs() < 1e-4 && f.dot(v3d(ro) - p) > 0.0);
    }
}
