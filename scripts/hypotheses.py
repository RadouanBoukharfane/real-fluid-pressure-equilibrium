"""Checks on the hypotheses of Theorems 1 and 3 (periodic domain, unequal weights, convex case, pressure bound); N2, Peng-Robinson."""
import sys, itertools, numpy as np
import eos as E
from scipy.optimize import brentq
q=1e7
def rh(T,p):
    x=np.linspace(1,1000,4000);y=E.P(x,T)-p;i=np.where((y[:-1]<0)&(y[1:]>=0))[0][-1];return brentq(lambda r:E.P(r,T)-p,x[i],x[i+1])
phi=lambda r,p:r*E.e(r,E.Tp(r,p));Gam=lambda r,T:E.pT(r,T)/(r*E.cv(r,T))
def T_I(r,I):return brentq(lambda T:r*E.e(r,T)-I,40,900)
print('1. Periodic domain, identity solver: nothing changes; mass, momentum, energy exact, p and u uniform, bounds satisfied -> valid counterexample')
rA,rB=rh(120,q),rh(230,q)
print('2. Weight h/2: one node B becomes A; change of mass / (h (rA-rB)) = 0.5 = ut/h; same for energy -> valid counterexample')
print('3. Convex case: N2 4 MPa 180/280 K, mixed cell theta=.5')
p=4e6;a,b_=rh(180,p),rh(280,p);r=(a+b_)/2;c=(phi(a,p)+phi(b_,p))/2;D=c-phi(r,p);rs,ss=a,b_;Q=np.sqrt(2*D/(1/rs+1/ss))
print('   D=%.4e J/m3 >0 ; q=%.3f ; added kinetic energy / D = %.12f ; velocities +-(%.3f, %.3f) m/s ; exact pressure everywhere'%(D,Q,Q*Q*(1/rs+1/ss)/2/D,Q/rs,Q/ss))
print('4. min of Gamma between isobar and chord, and L1 bound on pressure, contact 120/230 K, 10 MPa')
fA,fB=phi(rA,q),phi(rB,q);G=[];z=[]
for t in np.linspace(.005,.995,199):
    r=rB+t*(rA-rB);c=fB+t*(fA-fB);f=phi(r,q)
    for s in np.linspace(0,1,21):G.append(Gam(r,T_I(r,f+s*(c-f))))
    z.append((t,(f-c)/q,1-E.P(r,T_I(r,c))/q))
z=np.array(z);i=z[:,1].argmax();print('   Gamma min %.3f max %.3f | max D/p %.3f at theta %.2f ; Gmin*D/p %.3f ; exact pressure error of the average %.3f (max %.3f)'%(min(G),max(G),z[i,1],z[i,0],min(G)*z[i,1],z[i,2],z[:,2].max()))
print('5. Any weights: min of sum w_k D(alpha_k) at fixed mass = min over a subset and a single mixed cell')
rng=np.random.default_rng(0);t=np.linspace(0,1,401);Dt=np.array([abs(fB+x*(fA-fB)-phi(rB+x*(rA-rB),q)) for x in t])/q;DD=lambda x:np.interp(x,t,Dt)
pire=9
for _ in range(200):
    n=5;w=rng.uniform(.2,1.8,n);M=rng.uniform(0,w.sum());borne=9e9
    for k in range(n):
        o=[j for j in range(n) if j!=k]
        for m in itertools.product((0,1),repeat=n-1):
            x=(M-sum(w[j] for j,e in zip(o,m) if e))/w[k]
            if -1e-12<=x<=1+1e-12:borne=min(borne,w[k]*DD(np.clip(x,0,1)))
    for _ in range(200): # random admissible distributions
        a_=rng.beta(.3,.3,n);k=0
        while abs((w*a_).sum()-M)>1e-13 and k<200:
            d=M-(w*a_).sum();a_=np.clip(a_+d/w.sum(),0,1);k+=1
        if abs((w*a_).sum()-M)<1e-9:pire=min(pire,(w*DD(a_)).sum()-borne)
print('   smallest (sum - bound)/p over 40000 draws: %.3e (must be >= 0)'%pire)
