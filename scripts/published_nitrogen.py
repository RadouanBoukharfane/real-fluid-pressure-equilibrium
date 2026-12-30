"""Published nitrogen interface: energy defect given by the balance. usage: published_nitrogen.py code_dir data_dir"""
import sys, numpy as np
sys.path.insert(0,sys.argv[1]+'/src')
import thermo as n
p=5e6
ph=lambda r:r*n.get_energy_from_T_rho(n.get_T_from_p_rho(np.full(r.shape,p),r),r)
for m in('df_ho','full'):
    z=np.load(sys.argv[2]+f'/sharp_{m}_N150.npz');r0,r=z['V0'][0],z['V'][0];A,B=r0.max(),r0.min();f=ph(np.array([A,B]));c=lambda r:f[1]+(f[0]-f[1])*(r-B)/(A-B)
    E0=abs(ph(r0)+.5*r0*1e4).sum();d=(ph(r)-c(r)).sum();print(m,'balance %.6f'%(d/E0),'defect/(p h) %.3f, i.e. %.2f per front'%(d/p,d/p/2),'| with E0 without kinetic energy %.5f'%(d/abs(ph(r0)).sum()))
