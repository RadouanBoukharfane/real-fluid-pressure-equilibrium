"""Published drop: defect estimated from the front thickness. usage: published_drop_estimate.py code_dir data_dir"""
import sys, glob, json, numpy as np
sys.path.insert(0,sys.argv[1]+'/src')
import thermo_binary_pr as b
trapz=getattr(np,'trapezoid',None) or np.trapz
p=6e6;rd=float(b.density_from_T_p_Y(363.,p,1.));rg=float(b.density_from_T_p_Y(900.,p,0.))
def phi(r,Y):return r*b.internal_energy_from_T_rho_Y(b.temperature_from_p_rho_Y(p,r,Y),r,Y)
a=np.linspace(0,1,4001);r=a*rd+(1-a)*rg;F=phi(r,a*rd/r);G=(F-a*F[-1]-(1-a)*F[0])/p
x=np.linspace(-60,60,60001);A=np.pi/16
S=A*abs(F[-1]/p+1250*rd/p)+(1-A)*abs(F[0]/p+1250*rg/p)
for f in sorted(glob.glob(sys.argv[2]+'/drop_*.npz')):
    z=np.load(f);m=json.load(open(f[:-3]+'json'))['metrics'];N=len(z['rho_final']);al=z['rho_final']*z['Yfuel_final']/rd
    # thickness measured on the field: int 4 alpha(1-alpha) dA / perimeter; for a logistic profile alpha=1/(1+e^{-4x/W}) the integral equals W
    W=(4*al*(1-al)).sum()/N**2/(np.pi*.5)*N
    prof=1/(1+np.exp(-4*x/W));q=trapz(np.interp(prof,a,G),x);est=np.pi*.5/N*q
    print(f.split('/')[-1][5:-4],'W=%.2f cells | estimate %.3f p L2 = %.3f | measured %.3f p L2 = %.4f | ratio %.2f'%(W,est,est/S,m['energy_rel']*S,m['energy_rel'],est/(m['energy_rel']*S)))
