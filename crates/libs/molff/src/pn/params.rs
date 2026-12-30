//! Fitted parameters of the hydrogen-bond correction, `data/hbond_pn/EpairTypes.dat`; ported from FireCore tests/tMMFF/epair/paolo_sr.py:load_epair_bundle
use std::collections::HashMap;
use std::path::Path;

/// Global settings of the fit, lines `@key value` of the table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PnConfig {
    pub sr_cut: f64,   // [Å] cutoff of the site-atom term
    pub l_epair: f64,  // [Å] distance of every site from its host
    pub alpha: f64,    // [1/Å] Morse exponent of atom-atom pairs
    pub rdamp: f64,    // [Å] Coulomb damping; the fit has 0
    pub s_epairs: f64, // scale of the site-atom term; the fit has 1
}

/// One fitted atom type. `h_real`: amplitude of the atom, both in the H2 term of atom-atom pairs and as weight in site-atom pairs (>0 donor H, <0 acceptor). `r_epair`, `h_epair`: radius [Å] and amplitude of its sites.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PnType { pub h_real: f64, pub r_epair: f64, pub h_epair: f64 }

#[derive(Clone, Debug)]
pub struct PnParams { pub cfg: PnConfig, pub types: HashMap<String, PnType> }

impl PnParams {
    /// Fails on anything this code does not implement: another site-atom law than SR3, another H term than H2, a damped Coulomb.
    pub fn load(path: &Path) -> Self {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("PnParams::load: cannot read {path:?}: {e}"));
        let (mut cfg, mut types) = (HashMap::<String, f64>::new(), HashMap::new());
        for (il, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap().trim(); if line.is_empty() { continue; } let w: Vec<&str> = line.split_whitespace().collect(); let at = || format!("{path:?}:{}: '{line}'", il + 1);
            let num = |s: &str| -> f64 { let v: f64 = s.parse().unwrap_or_else(|e| panic!("PnParams::load: {s} is not a number ({e}) at {}", at())); assert!(v.is_finite(), "PnParams::load: {v} at {}", at()); v };
            if let Some(key) = w[0].strip_prefix('@') { assert!(w.len() == 2, "PnParams::load: need '@key value' at {}", at()); assert!(cfg.insert(key.to_string(), num(w[1])).is_none(), "PnParams::load: '@{key}' twice at {}", at()); continue; }
            assert!(w.len() == 4, "PnParams::load: need 'name H_real R_epair H_epair' at {}", at()); let t = PnType { h_real: num(w[1]), r_epair: num(w[2]), h_epair: num(w[3]) };
            assert!(t.r_epair > 0.0, "PnParams::load: R_epair must be positive at {}", at()); assert!(types.insert(w[0].to_string(), t).is_none(), "PnParams::load: type '{}' twice at {}", w[0], at());
        }
        let get = |k: &str| *cfg.get(k).unwrap_or_else(|| panic!("PnParams::load: '@{k}' missing in {path:?}"));
        assert!(get("sr_model") == 3.0 && get("ihbond") == 2.0, "PnParams::load: {path:?} is fitted with sr_model={} ihbond={}, only SR3 with H2 is implemented", get("sr_model"), get("ihbond")); assert!(!types.is_empty(), "PnParams::load: no types in {path:?}");
        let c = PnConfig { sr_cut: get("SRcut"), l_epair: get("Lepairs"), alpha: get("kMorse"), rdamp: get("Rdamp"), s_epairs: get("sEpairs") };
        assert!(c.sr_cut > 0.0 && c.l_epair > 0.0 && c.alpha > 0.0 && c.rdamp >= 0.0, "PnParams::load: settings out of range in {path:?}: {c:?}"); for (n, t) in &types { assert!(c.sr_cut / t.r_epair < 700.0, "PnParams::load: type {n}: cosh(SRcut/R_epair) overflows, SRcut={} {t:?}", c.sr_cut); }
        Self { cfg: c, types }
    }
}
