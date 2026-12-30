"""Pressure of a conservative mixed cell along the chord, with the EoS of the published code. usage: published_minimum_pressure.py code_dir"""
import sys, numpy as np
sys.path.insert(0,sys.argv[1]+'/src')
import thermo as n
p=5e6
g=lambda T:float(n.get_rho_from_T_p(np.array([T]),np.array([p]))[0])
import nitrogen_interface_study as s
c=s.StudyConfig(profile='sharp',method='full',nx=150,velocity=100.).normalized();print(c.temperature_low,c.temperature_high,c.pressure,c.length)
rA,rB=g(c.temperature_low),g(c.temperature_high)
ph=lambda r:r*n.get_energy_from_T_rho(n.get_T_from_p_rho(np.full(r.shape,p),r),r)
r=np.linspace(rA,rB,2001);F=ph(r);C=F[0]+(F[-1]-F[0])*(r-rA)/(rB-rA)
# pressure of a conservative cell : e=C/r
P=np.empty_like(r)
for i in range(len(r)):
    # e(T,rho) increasing in T: bisection
    a,b=20.,1500.;R=np.array([r[i]])
    for _ in range(60):
        m=(a+b)/2;(a,b)=(m,b) if n.get_energy_from_T_rho(np.array([m]),R)[0]*r[i]<C[i] else (a,m)
    P[i]=n.get_p_from_T_rho(np.array([a]),R)[0]
i=P.argmin();print('rho',rA,rB,'max(phi-c)/p',((F-C)/p).max(),'| min conservative p %.2f MPa at alpha=%.2f'%(P[i]/1e6,(r[i]-rB)/(rA-rB)))
al=(r-rB)/(rA-rB)
for q in(.02,.05,.1,.2,.3,.5,.8,.9):print('  alpha %.2f p=%.2f MPa'%(q,np.interp(q,al[::-1],P[::-1])/1e6))
q=al[P<0];print('p<0 for alpha between %.3f and %.3f'%(q.min(),q.max()))
