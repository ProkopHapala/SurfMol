# Dump site construction of the FireCore python PN builder (the reference validated against Paolo's FitREQ_PN to 4e-7 A) for the 10 typed monomers.
# Made data/hbond_pn/ref/sites.dat (FireCore 576c17e4). Run in FIRECORE/tests/tMMFF/epair:  python3 -I SURFMOL/scripts/dump_firecore_pn_sites.py out.dat
import os, sys, numpy as np
HERE = os.getcwd(); ROOT = os.path.abspath(os.path.join(HERE, '../../..')); sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from paolo_sr import load_paolo_atom_types, DATA
from epair_system import load_fragment, assemble, build_system
at = load_paolo_atom_types(ROOT)
out = open(sys.argv[1], 'w'); out.write('# species isite kind host_orig host_type  site_x site_y site_z   (builder order of sites; host_orig = index in the xyz file)\n')
for name in ['NH3', 'HCN', 'C5H5N', 'CH2NH', 'C4H5N', 'C4H3NO2', 'HCONH2', 'H2O', 'HCOOH', 'CH2O']:
    fr = load_fragment(os.path.join(DATA, 'mol_xyzs', name+'.xyz'), at)
    mm, info = build_system(*assemble([fr])[:4], at, frag_of=[0]*len(fr['types']))
    x = mm.apos[:, :3].astype(np.float64)
    out.write(f'# {name} bonds ' + ' '.join(f'{a}-{b}' for a, b in fr['bonds']) + '\n')
    for k, q in enumerate(info['sites']):
        p = x[q['iatom']]; out.write(f"{name} {k} {q['kind']} {q['host_orig']} {q['host_type']} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n")
out.close()
