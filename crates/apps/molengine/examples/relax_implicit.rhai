// Relaxation with large time steps: UFF, MMFFsp3 and ports, in vacuum and on NaCl.
// Input: buildff ... --json debug/molengine_implicit/topo.json ; run from the root of the repository:
//   molengine --script crates/apps/molengine/examples/relax_implicit.rhai
for surface in [false, true] {
    for ff in ["uff", "mmff", "ports"] {
        let sim = load_topology("debug/molengine_implicit/topo.json");
        setup_uff_params(sim, "data");
        setup_nonbonded(sim, "data", 10.0);
        if surface { setup_nacl_surface(sim, 5.66, -4.0, 0.3, 2.0, 1.0, 1.0); }
        setup_implicit(sim, ff, "data");
        let r = relax_implicit(sim, 2000, 0.001);
        if r[3] == 0 { println("NOT CONVERGED"); }
        save_xyz(sim, "debug/molengine_implicit/" + ff + if surface { "_NaCl.xyz" } else { ".xyz" });
    }
}
