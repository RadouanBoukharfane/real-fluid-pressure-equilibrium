"""Full balance of the jet: pressure, mixing, energy defect. usage: jet_balance.py"""
import sys, numpy as np
from central1d import *
from pep_fronts import rh
from paths import res,NPROC
p0=3.81672e6
rG,rJ=45.,500.;f=lambda r:r*en(r,Tp(r,p0+0*r));IG,IJ=f(np.array([rG,rJ]));b1=(IJ-IG)/(rJ-rG);c=lambda r:IG+b1*(r-rG)
c0=291.71;tf=1e-3;h=2.2e-3
for n in(10,20,40):
  for s in('HLLC','DF','WENO5'):
    r,u,v,p,TT=np.fromfile(res(f'jet/{n}_{s}_fin.bin')).reshape(5,16*n,32*n);I=r*en(r,TT);N=1/r.size
    V=512*h*h; inj=100*tf*h/V   # injected volume /V at the nominal rate
    m=(r.mean()-rG)/(rJ-rG)     # equivalent jet fraction from the mass
    print(n,s,'nominal injected jet volume/V %.4f mass equivalent %.4f | S(I-phi)/p0V %.4f = S(c-phi) %.4f + S(I-c) %.4f | kin %.4f | mean (p/p0-1)/Gamma %.4f Gamma gas %.3f'%(inj,m,(I-f(r)).mean()/p0,(c(r)-f(r)).mean()/p0,(I-c(r)).mean()/p0,(r*(u*u+v*v)/2).mean()/p0,((p/p0-1)/Gam(r,TT)).mean(),Gam(np.array([45.]),np.array([290.2]))[0]))
