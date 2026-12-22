# prints the parameters FireCore production really uses for a molecule (one replica, no evaluation):  dump_firecore_params.py FIRECORE_DIR mol.xyz [out.npz]
# FIRECORE_DIR = FireCore tree with a built MMFFmulti_lib; how to build one: notes/tasks/2026-12-22_ports_vs_mmffsp3_plan.md section 9
import sys, os
if len(sys.argv)<3: sys.exit('usage: dump_firecore_params.py FIRECORE_DIR mol.xyz [out.npz]')
R=os.path.abspath(sys.argv.pop(1)); assert os.path.isdir(R+'/pyBall'), f'{R} is not a FireCore tree (no pyBall)'; sys.path.insert(0,R)
sys.argv[1:]=[os.path.abspath(a) for a in sys.argv[1:]]; os.chdir(R+'/tests/tMMFF/epair')      # FireCore opens common_resources/ relative to the working directory
import numpy as np; from pyBall import MMFF_multi as m
np.set_printoptions(precision=3, suppress=True, linewidth=170)
m.setVerbosity(verbosity=0, idebug=0); m.setExclusion2(1); m.setSubtractNonBond(0,0); C=R+'/cpp/common_resources/'
m.init(nSys_=1, xyz_name=sys.argv[1], bMMFF=True, bEpairs=False, bUFF=False, nPBC=(0,0,0), gridStep=-1.0, sElementTypes=C+'ElementTypes.dat', sAtomTypes=R+'/tests/tMMFF/epair/Paolos_Data/AtomTypes.dat', sBondTypes=C+'BondTypes.dat', sAngleTypes=C+'AngleTypes.dat', sDihedralTypes=C+'DihedralTypes.dat')
m.getBuffs(); print('PARAMS ndims', m.getIBuff('ndims',(6,))); print('PARAMS natoms',m.natoms,'nnode',m.nnode,'nvecs',m.nvecs)
for n in ('gpu_MMpars','gpu_BLs','gpu_BKs','gpu_Ksp','gpu_Kpp','gpu_MDpars'):
    a=getattr(m,n,None); print('PARAMS',n, None if a is None else str(np.asarray(a).shape)+'\n'+str(np.asarray(a).reshape(-1,4)[:22]))
if len(sys.argv)>2: np.savez(sys.argv[2], neighs=m.gpu_neighs[0], apos=m.gpu_atoms[0], apars=m.gpu_MMpars[0], bLs=m.gpu_BLs[0], bKs=m.gpu_BKs[0], Ksp=m.gpu_Ksp[0], Kpp=m.gpu_Kpp[0]); print('PARAMS saved', sys.argv[2])
