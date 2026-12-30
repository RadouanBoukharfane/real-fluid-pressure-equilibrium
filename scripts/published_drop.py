"""Published drop: energy defect given by the balance. usage: published_drop.py code_dir data_dir"""
import sys, glob, json, numpy as np
sys.path.insert(0,sys.argv[1]+'/src')
import thermo_binary_pr as b
p=6e6;rd=float(b.density_from_T_p_Y(363.,p,1.));rg=float(b.density_from_T_p_Y(900.,p,0.))
def phi(r,Y):
    T=b.temperature_from_p_rho_Y(p,r,Y);return r*b.internal_energy_from_T_rho_Y(T,r,Y),T
fd=float(phi(rd,1.)[0]);fg=float(phi(rg,0.)[0])
for f in sorted(glob.glob(sys.argv[2]+'/drop_*.npz')):
    z=np.load(f);m=json.load(open(f[:-3]+'json'))['metrics'];r,Y,r0,Y0=z['rho_final'],z['Yfuel_final'],z['rho_exact'],z['Yfuel_exact'];N=len(r)
    F,T=phi(r,Y);F0,_=phi(r0,Y0);E0=abs(F0+.5*2500*r0).sum()
    rf,rn=r*Y,r*(1-Y);c=rf/rd*fd+rn/rg*fg;D=(F-c).sum()       # c : a=0, equal to phi at A and B
    v=rf/rd+rn/rg-1                                          # distance to the segment (conserved sum)
    al=rf/rd                                                  # state of the segment with the same fuel density
    rs=al*rd+(1-al)*rg;k=al<=1;Fs=phi(np.where(k,rs,rd),np.where(k,al*rd/np.where(k,rs,rd),1.))[0];cs=al*fd+(1-al)*fg
    S=np.where(k,Fs-cs,0).sum();mix=(Y>.4)&(Y<.7)
    print('%s: code %.4f | balance %.4f | "segment" part %.4f | median T(.4-.7) %.0f K (%d cells) | v min %.2f max %.2f, sum/N2 %.1e | mixed width %.2f cells'%(f.split('/')[-1][5:-4],m['energy_rel'],D/abs(E0),S/abs(E0),np.median(T[mix]) if mix.any() else 0,mix.sum(),v.min(),v.max(),v.mean(),m['centerline_mixed_width_m']/m['dx_m']/2),m['status'], 'defect/(p L2) %.3f'%(D/p/N**2))
