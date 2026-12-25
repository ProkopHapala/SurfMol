//! Browser of .xyz files: thumbnails drawn on demand, name filter, larger view of the selected molecule.
//! cargo run --release -p molbrowser [-- folder] [--shot out.png]
//! Click or arrow keys: select. Wheel: scroll / zoom. Right drag: rotate. Middle or Shift+left drag: pan.
use std::path::{Path, PathBuf};
use std::rc::Rc;
use moltopo::params::Params;
use moltopo::xyz::read_xyz;
use molgui::gui::thumbnailer::{bonds_by_radii, MolPic};
use molgui::gui::view::{app_args, cam_mouse};
use slimgl::*;

struct Mol { name: String, elems: Vec<String>, nbond: usize, pic: MolPic }

/// All readable molecules of a folder, sorted by file name, and the errors of the others.
fn load_folder(folder: &Path, params: &Params) -> (Vec<Mol>, Vec<String>) {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(folder).unwrap_or_else(|e| panic!("cannot read folder {}: {e}", folder.display()))
        .map(|e| e.unwrap_or_else(|e| panic!("cannot read an entry of {}: {e}", folder.display())).path()).filter(|p| p.extension().is_some_and(|x| x == "xyz")).collect();
    paths.sort();
    let (mut mols, mut bad) = (vec![], vec![]);
    for p in paths {
        let name = p.file_stem().unwrap().to_string_lossy().into_owned();
        match read_xyz(&p) {
            Ok(s) if s.apos.is_empty() => bad.push(format!("{name}: no atoms")),
            Ok(s) => { let bonds = bonds_by_radii(&s.apos, &s.elems, params); mols.push(Mol { pic: MolPic::new(&s.apos, &s.elems, &bonds, params), nbond: bonds.len(), elems: s.elems, name }); }
            Err(e) => bad.push(format!("{name}: {e}")),
        }
    }
    println!("{}: {} molecules read, {} files not read", folder.display(), mols.len(), bad.len());
    (mols, bad)
}

/// First of the places where the folder may be: as given, relative to the workspace, beside the executable.
fn find_dir(rel: &Path, has: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().expect("path of the executable");
    [PathBuf::new(), PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")].into_iter().chain(exe.ancestors().skip(1).take(5).map(PathBuf::from)).map(|d| d.join(rel)).find(|d| d.join(has).exists())
}

fn main() {
    let folder = app_args().first().map_or(PathBuf::from("data/xyz"), PathBuf::from);
    let folder = find_dir(&folder, "").unwrap_or_else(|| panic!("folder {} not found, neither here nor in the workspace", folder.display()));
    let dat = Some(folder.join("..")).filter(|d| d.join("ElementTypes.dat").exists()).or_else(|| find_dir(Path::new("data"), "ElementTypes.dat")).expect("data/ElementTypes.dat (radii and colours of elements) not found");
    let mut params = Params::new(); params.load_element_types(dat.join("ElementTypes.dat"));
    let (mols, bad) = load_folder(&folder, &params);
    assert!(!mols.is_empty(), "no molecules in {}: {bad:?}", folder.display());

    let mut win = Window::from_args("MolBrowser", 1200, 800); let gl = win.gl.clone(); let mut gui = Gui::new(&gl);
    let (mut small, mut large) = (GraphView::new(&gl, gui.font()), GraphView::new(&gl, gui.font()));
    let (mut cam, mut tile_cam) = (Camera::new(), Camera::new());
    let atlas = Rc::new(Atlas::new(&gl, [128, 128], 400, rgb(0x14141F)));
    let p = gui.window(&format!("{}: {} molecules", folder.display(), mols.len()), 0, 0, 640); gui.dock(p, gui::Side::Left, 700);
    let find = gui.text(p, "filter (Enter)", ""); let info = gui.label(p, ""); let tiles = gui.tiles(p, &[], &atlas, 0, false);
    if !bad.is_empty() { let q = gui.window(&format!("{} files not read", bad.len()), 0, 0, 400); gui.dock(q, gui::Side::Bottom, 110); gui.list(q, &bad.iter().map(|s| s.as_str()).collect::<Vec<_>>(), 0, false); }

    let mut shown: Vec<usize> = (0..mols.len()).collect(); let (mut sel, mut mods, mut new_list, mut new_mol) = (0, 0, true, true);
    while win.pump(!gui.needs_redraw() && !new_list && !new_mol) {
        for e in std::mem::take(&mut win.events) {
            if let Event::KeyDown { mods: m, .. } | Event::KeyUp { mods: m, .. } = e { mods = m; }
            if !gui.handle(&e) { cam_mouse(&mut cam, &e, mods); }
        }
        for e in gui.events() { match e {
            Ev::Text(i, s) if i == find => { let s = s.to_lowercase(); shown = (0..mols.len()).filter(|&i| mols[i].name.to_lowercase().contains(&s)).collect(); sel = 0; new_list = true; }
            Ev::Select(i, k) if i == tiles => { sel = k; new_mol = true; }
            _ => {}
        } }
        if new_list {
            new_list = false; new_mol = true; atlas.clear();
            let names: Vec<String> = shown.iter().map(|&i| format!("{} ({})", mols[i].name, mols[i].elems.len())).collect();
            gui.set_items(tiles, &names.iter().map(|s| s.as_str()).collect::<Vec<_>>()); if !shown.is_empty() { gui.select(tiles, sel); }
        }
        cam.viewport(gui.free_rect());
        if new_mol {
            new_mol = false;
            if let Some(&i) = shown.get(sel) {
                let m = &mols[i]; m.pic.show(&mut large); large.set_labels(m.elems.iter().enumerate().filter(|e| e.1 != "H").map(|(i, e)| (i, e.as_str())));
                cam.align(&m.pic.balls); cam.zoom *= 1.25;
                gui.set_label(info, &format!("{} of {} shown; {}: {} atoms, {} bonds", shown.len(), mols.len(), m.name, m.elems.len(), m.nbond));
            } else { gui.set_label(info, "nothing found"); }
        }
        gui.draw_tiles(tiles, |k, r| mols[shown[k]].pic.thumbnail(&mut small, &mut tile_cam, r));
        win.begin(rgb(0x1C2026)); if !shown.is_empty() { large.draw(&cam); } gui.draw(); win.swap();
    }
}
