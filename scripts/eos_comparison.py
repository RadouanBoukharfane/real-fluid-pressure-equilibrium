"""Minimal cost: conservative scheme, densities within bounds, D=|c-phi| concave and zero at both ends.
Under sum alpha_i = k+theta: sum D(alpha_i) >= D(theta), attained with a single mixed cell.
+ convexity and sign of phi-c for Peng-Robinson and for the reference equations of state (CoolProp)."""
import numpy as np
import CoolProp.CoolProp as CP
from CoolProp import AbstractState
def iso(fl,p,T1,T2,eos,n=1501):
    A=AbstractState(eos,fl);T=np.linspace(T1,T2,n);r=np.empty(n);e=np.empty(n)
    for i,t in enumerate(T):A.update(CP.PT_INPUTS,p,t);r[i]=A.rhomass();e[i]=A.umass()
    return T,r,r*e
rng=np.random.default_rng(0)
print('case | EoS | strict sign of phi-c | curvature change of phi? | max|phi-c|/p | inversion (K) | worst (sum D)/D(theta)')
for fl,p,a,b in(('Nitrogen',10e6,120,230),('Nitrogen',5e6,100,300),('Nitrogen',4e6,180,280),('Nitrogen',4e6,100,150),('CarbonDioxide',10e6,290,360),('CarbonDioxide',15e6,300,400),('Methane',10e6,130,300),('Oxygen',10e6,100,300),('Water',25e6,500,900)):
    for eos in('HEOS','PR'):
        try:T,r,f=iso(fl,p,a,b,eos)
        except Exception as x:print(fl,p,eos,'ERROR',str(x)[:80]);continue
        c=f[0]+(f[-1]-f[0])*(r-r[0])/(r[-1]-r[0]);D=(f-c)/p;I=D[5:-5];sg='+' if (I>0).all() else '-' if (I<0).all() else 'NO'
        al=(r-r[-1])/(r[0]-r[-1]);o=np.argsort(al);al,D=al[o],abs(D[o]);g=np.linspace(0,1,401);Dg=np.interp(g,al,D);d2=np.diff(Dg,2);cv=(d2>1e-7*Dg.max()).mean()
        s=np.gradient(np.gradient(f,r),r)[5:-5];k=np.where(np.diff(np.sign(s)))[0];inv=['%.0f'%T[5+j] for j in k][:4]
        w=1e9
        if sg!='NO':
            x=rng.random((60000,3))**rng.integers(1,5,(60000,1));th=x.sum(1)%1;ok=(th>.005)&(th<.995);w=(np.interp(x,al,D).sum(1)[ok]/np.interp(th[ok],al,D)).min()
        print(f'{fl} {p/1e6:g} MPa {a}-{b} K | {eos} | {sg} | {"yes" if inv else "no"} | {D.max():.3f} | {inv} | {w:.4f}')
