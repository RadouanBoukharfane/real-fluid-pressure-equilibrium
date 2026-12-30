"""Shear layer with viscosity: L1 and max distances between schemes, and to a fine solution (conservative averages on the coarse mesh; T recomputed with the EoS)."""
import sys, os, itertools, numpy as np
import eos as E
from paths import res,NPROC
S=('HLLC','WENO5','DF','APEC');F={}
for n in(64,128,256,512,1024):
    for s in S:
        f=res(f'shear_layer/{n}_{s}.bin');t=res(f'shear_layer/{n}_{s}.txt')
        if os.path.exists(f) and '# FIN' in open(t).read():
            r,u,v,p,T=np.fromfile(f).reshape(5,n,n);F[n,s]=np.array([r,r*u,r*v,r*(E.e(r,T)+(u*u+v*v)/2)])
def co(U,m):k=U.shape[1]//m;return U.reshape(4,m,k,m,k).mean((2,4))
def prim(U):r,u,v=U[0],U[1]/U[0],U[2]/U[0];T=E.Te(r,U[3]/r-(u*u+v*v)/2,230*np.ones_like(r));return r,u,v,T,E.P(r,T)
dr,dU,dT,p0=526.53,200.,110.,1e7
def d(a,b):
    A,B=prim(a),prim(b);w=np.hypot(A[1]-B[1],A[2]-B[2]);return [100*abs(A[0]-B[0]).mean()/dr,100*w.mean()/dU,100*abs(A[3]-B[3]).mean()/dT,100*abs(A[4]-B[4]).mean()/p0,100*abs(A[0]-B[0]).max()/dr]
print('# % of the initial jump: L1 density, velocity (norm), temperature, pressure (/p0), max density')
for n in sorted({k[0] for k in F}):
    for a,b in itertools.combinations(S,2):
        if (n,a) in F and (n,b) in F:print(n,a,b,' '.join('%.4f'%x for x in d(F[n,a],F[n,b])))
N=max(k[0] for k in F);print('# distance to HLLC and to the same scheme on mesh',N)
for (n,s) in F:
    if n<N:print(n,s,' '.join('%.4f'%x for x in d(F[n,s],co(F[N,'HLLC'],n))) if (N,'HLLC') in F else '','| same scheme',' '.join('%.4f'%x for x in d(F[n,s],co(F[N,s],n))) if (N,s) in F else '')
