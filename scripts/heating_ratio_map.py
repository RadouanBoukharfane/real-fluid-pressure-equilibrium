"""Ratio (gamma*-1)/Gamma on a (T,p) grid, Peng-Robinson. Also checks the identity gamma*-1-Gamma = rho p_rho|e /p - 1.
usage: [FLUID=CO2] heating_ratio_map.py"""
import os
from eos import *
from paths import res,NPROC
co2=os.environ.get('FLUID')=='CO2';nom='CO2' if co2 else 'N2'
Tg=np.linspace(280,700,211) if co2 else np.linspace(90,500,206);pg=np.linspace(1.02*pc,3e7,150)
Z=np.empty((len(pg),len(Tg)));x=np.linspace(.5,.985/b,6000)
Gam=lambda r,T:pT(r,T)/(r*cv(r,T))
for j,T in enumerate(Tg):
    y=P(x,T)
    for i,p in enumerate(pg):
        k=np.where((y[:-1]<p)&(y[1:]>=p))[0]
        lo,hi=x[k[-1]],x[k[-1]+1]   # p>pc : a single root
        for _ in range(45):
            m=(lo+hi)/2
            if P(m,T)<p:lo=m
            else:hi=m
        Z[i,j]=(m*c2(m,T)/p-1)/Gam(m,T)
        if i%50==0 and j%50==0:
            h=1e-4*m;ei=e(m,T);dp=(P(m+h,Te(m+h,ei,T))-P(m-h,Te(m-h,ei,T)))/(2*h);d=(m*c2(m,T)/p-1)-Gam(m,T)-(m*dp/p-1);assert abs(d)<1e-4*max(1,abs(m*dp/p)),(T,p,d)
np.savez(res(f'maps/ratio_{nom}.npz'),T=Tg,p=pg,Z=Z);print(nom,'min %.3f max %.2f'%(Z.min(),Z.max()))
for q in(6e6,1e7,2e7,3e7):
    if q<pg[0]:continue
    i=np.argmin(abs(pg-q));print(' p %.1f MPa'%(pg[i]/1e6),' '.join('%g:%.2f'%(Tg[j],Z[i,j]) for j in range(0,len(Tg),20)))
