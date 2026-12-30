"""Contribution B of the open boundary in the balance of the jet. usage: jet_boundary.py"""
import sys, numpy as np
from central1d import *
from paths import res,NPROC
p0=3.81672e6;f=lambda r:r*en(r,Tp(r,p0+0*r));G,J=45.,500.;fG,fJ=f(np.array([G,J]));b1=(fJ-fG)/(J-G);a0=fG-b1*G;v=100*1e-3*2.2e-3/(512*2.2e-3**2);KE=.5*J*1e4
print('a/p0 %.4f  v/V %.4f  injected KE %.4f  B injection only (a+p0+KE)v %.4f  B if an equal volume of gas leaves %.4f'%(a0/p0,v,KE*v/p0,(a0+p0+KE)*v/p0,KE*v/p0))
for n in(10,20,40):
  for s in('HLLC','WENO5','DF'):
    r,u,w,p,TT=np.fromfile(res(f'jet/{n}_{s}_fin.bin')).reshape(5,16*n,32*n);I=r*en(r,TT);z=np.loadtxt(res(f'jet/{n}_{s}.txt'))[-1]
    B=((I-a0-b1*r).mean()+(r*(u*u+w*w)/2).mean())/p0-z[7];dm=r.mean()-G
    print(n,s,'B %.4f  excess/KEinj %.4f  gas out from B %.4f V  from the mass %.4f V'%(B,B-KE*v/p0,v-(B-KE*v/p0)/(a0/p0+1),(J*v-dm)/G))
