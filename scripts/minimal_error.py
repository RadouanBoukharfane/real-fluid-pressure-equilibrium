"""Minimal-error theorem on actual runs: sharp front, N2 10 MPa 120/230 K, single front followed.
At each step: X=sum[phi(rho)-I]/|p| on the side of one isolated front, bound |D(theta)|/p, theta=frac(u t/h)."""
import numpy as np, contact1d as C
from contact1d import *
q=1e7;rA,rB=rh(120,q),rh(230,q);N=200;C.N=N;i=np.arange(N)
phi=lambda r:r*en(r,Tp(r,q+0*r));fA,fB=phi(np.array([rA,rB]));ch=lambda r:fB+(fA-fB)*(r-rB)/(rA-rB)
Dt=lambda th:float((phi(np.array([rB+(rA-rB)*th]))-ch(rB+(rA-rB)*th))[0])/q
for m in('LLF','HLLC','WENO5','APEC'):
    r=np.where((i>=50)&(i<150),rA,rB)*1.;T=Tp(r,q+0*r);U=np.array([r,r*u0,r*en(r,T)+r*u0**2/2]);t=0;o=[];os=0
    while t<4.3/u0:
        dt=min(.4/np.max(abs(U[1]/U[0])+snd(U[0],T)),4.3/u0-t)
        if not dt>1e-12:break
        k,T=rhsU(U,T,m);V=U+dt*k;k,T=rhsU(V,T,m);V=.75*U+.25*(V+dt*k);k,T=rhsU(V,T,m);U1=U/3+2/3*(V+dt*k)
        if not(np.isfinite(U1).all() and U1[0].min()>0 and np.isfinite(T).all()):o.append('crash');break
        U=U1;t+=dt;r=U[0];u=U[1]/r;I=U[2]-r*u*u/2;os=max(os,(r.max()-rA)/(rA-rB),(rB-r.min())/(rA-rB))
        for s,nom in((slice(0,100),'left'),(slice(100,200),'right')):
            th=(u0*t)%1;th=th if s.start else 1-th
            X=(phi(r[s])-I[s]).sum()/q;Ab=abs(phi(r[s])-I[s]).sum()/q;o.append((u0*t,X/Dt(th),Ab/Dt(th),nom))
    bad=o and o[-1]=='crash';o=[x for x in o if x!='crash'];
    print(m,'times',len(o)//2,'crash' if bad else '','| min X/bound %.3f | min L1/bound %.3f | excess over bounds %.1f %%'%(min(x[1] for x in o),min(x[2] for x in o),100*os),'| final X/bound',['%.1f'%x[1] for x in o[-2:]])
