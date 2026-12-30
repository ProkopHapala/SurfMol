pub mod uff;
pub mod nonbonded;
pub mod rigid_sp3;
pub mod raff;
pub mod raff_reactive;
pub mod rarff2d;
pub mod stiff_relax;  // implicit relaxation: Gauss-Newton + sparse factorization, contacts inside
pub mod stiff_terms;  // stiff/soft split of UFF and RAFF for it
pub mod mmffsp3;
pub mod pn;           // hydrogen-bond correction of Paolo Nicolini: Morse + Coulomb + H2 between atoms, short-range term between lone-pair / donor-H sites and atoms
pub mod stiff_bench;  // systems and FIRE reference for its tests and benchmark
pub mod multigrid;  // TEMP: pre-existing compile errors in multigrid.rs — uncomment when fixed
pub mod ffi_rarff2d;  // ctypes API (cdylib → libmolff.so) — contract: invPPAFM rarff2d_ffi.py
pub mod ffi_raff_reactive;  // ctypes API (cdylib → libmolff.so) — contract: SurfMol scripts/raff3d_ffi.py
pub mod ffi_uff;      // ctypes API (cdylib → libmolff.so) — contract: invPPAFM uff_ffi.py
