//! Parts shared by rarff2d_view and raff3d_view: list of Rhai scenes, random numbers, colour of an atom by its energy.
use std::path::PathBuf;
use slimgl::{gui::*, rgbf};

const SCENE_DIR: &str = "data/scenes";

pub struct Rng(pub u64);
impl Rng { pub fn next(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 53) as f64 } }

/// Red without energy, green when bound by 1.5 eV or more.
pub fn eatom_color(e: f64) -> u32 { let t = (-e / 1.5).clamp(0.0, 1.0) as f32; rgbf((1.0 - t) * 0.9 + 0.1, t * 0.75 + 0.05, 0.08) }

/// The .rhai files whose name starts with `prefix`, the current one, and the widgets to choose among them.
pub struct Scenes { pub path: PathBuf, files: Vec<PathBuf>, prefix: &'static str, ids: Option<(Id, Id)>, stale: bool }
impl Scenes {
    fn dir() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..").join(SCENE_DIR) }
    /// `--scene` accepts a path or a bare file name in data/scenes.
    pub fn from_args(prefix: &'static str, default: &str) -> Scenes {
        let a: Vec<String> = std::env::args().collect();
        let name = a.iter().position(|s| s == "--scene").map_or(default.to_string(), |i| a.get(i + 1).expect("--scene needs a file").clone());
        let (p, q) = (PathBuf::from(&name), Self::dir().join(&name));
        let path = if p.is_file() { p } else { assert!(q.is_file(), "scene not found: {} (tried {})", p.display(), q.display()); q };
        let mut s = Scenes { path, files: vec![], prefix, ids: None, stale: true }; s.rescan(); s
    }
    pub fn rescan(&mut self) {
        let d = Self::dir();
        self.files = std::fs::read_dir(&d).unwrap_or_else(|e| panic!("cannot read {}: {e}", d.display())).map(|e| e.unwrap_or_else(|e| panic!("cannot read an entry of {}: {e}", d.display())).path())
            .filter(|p| p.file_name().is_some_and(|f| { let f = f.to_string_lossy(); f.starts_with(self.prefix) && f.ends_with(".rhai") })).collect();
        self.files.sort(); self.stale = true;
    }
    pub fn widgets(&mut self, g: &mut Gui, p: Id) { let list = g.list(p, &[], 5, false); self.ids = Some((list, g.button(p, "reload [R]"))); }
    /// True if the user asked for a scene, which is then `path`.
    pub fn event(&mut self, e: &Ev) -> bool {
        let (list, reload) = self.ids.expect("Scenes::widgets not called");
        match *e { Ev::Select(i, k) if i == list => { self.path = self.files[k].clone(); true } Ev::Click(i) if i == reload => { self.rescan(); true } _ => false }
    }
    /// Bring the list up to date after `rescan`.
    pub fn show(&mut self, g: &mut Gui) {
        if !std::mem::take(&mut self.stale) { return; }
        let (list, _) = self.ids.expect("Scenes::widgets not called");
        let names: Vec<String> = self.files.iter().map(|p| p.file_stem().unwrap().to_string_lossy().replace(self.prefix, "")).collect();
        g.set_items(list, &names.iter().map(|s| s.as_str()).collect::<Vec<_>>());
        if let Some(k) = self.files.iter().position(|p| p.file_name() == self.path.file_name()) { g.select(list, k); }
    }
}
