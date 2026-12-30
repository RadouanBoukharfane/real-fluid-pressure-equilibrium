"""Molecular terms of shear_layer.c: shear wave (test 'v') and thermal wave (test 't') against the exact solutions; the latter is that of the full linearised system (rho,u,T)."""
import sys
import numpy as np
from scipy.linalg import expm
from central1d import *
from paths import res,NPROC
T0=230.;MU=20.;r=brentq(lambda x:P(x,T0)-1e7,1,1100);kx=2*np.pi;x=(np.arange(64)+.5)/64;S=np.sin(kx*x);c=cv(r,T0);pt=pT(r,T0);p_r=pr(r,T0)
r1=(brentq(lambda x:P(x,T0+.01)-1e7,1,1100)-brentq(lambda x:P(x,T0-.01)-1e7,1,1100))/.02
print('(gamma*-1)/Gamma at 230 K and 120 K:',[(q*c2f(q,t)/1e7-1)/Gam(q,t) for t in(230.,120.) for q in[brentq(lambda x:P(x,t)-1e7,1,1100)]])
for l in('1e6','2e5'):
    la=float(l) # rho=r'S, T=T'S, u=u'C ; ds : rho' = r k u' ; u' = -k(p_r rho'+pt T')/r ; T' = -la k^2/(r cv)T' + T0 pt/(r cv) k u'
    A=np.array([[0,r*kx,0],[-kx*p_r/r,0,-kx*pt/r],[0,T0*pt*kx/(r*c),-la*kx**2/(r*c)]]);y=expm(A*.008)@np.array([r1*.2,0,.2])
    for s_ in('HLLC','DF','APEC'):
        q=np.fromfile(res(f'shear_layer/thermal_{s_}_{l}.bin')).reshape(5,64,64);print(l,s_,'T/T0',2*(q[4].mean(0)*S).mean()/.2,'exact',y[2]/.2,'| rho',2*(q[0].mean(0)*S).mean(),'exact',y[0])
y=(np.arange(64)+.5)/64
for s_ in('HLLC','DF','APEC'):
    q=np.fromfile(res(f'shear_layer/shear_{s_}.bin')).reshape(5,64,64);a=2*(q[1].mean(1)*np.sin(2*np.pi*y)).mean();ex=np.exp(-MU/r*(2*np.pi)**2*.008);print('shear wave',s_,'amplitude %.6f exact %.6f relative error of the decay rate %.1e'%(a,ex,abs(np.log(a)/np.log(ex)-1)))   # second-order Laplacian: (2 pi/64)^2/12=8.0e-4
