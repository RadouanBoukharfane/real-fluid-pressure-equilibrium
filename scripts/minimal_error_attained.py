"""Theorem 3: limited downwind transport (Despres-Lagoutiere 2001) of rho and rho*e at constant velocity attains the bound D(theta) at every step."""
from pep_fronts import *
q=1e7;rA,rB=rh(120,q),rh(230,q);phi=lambda r:r*en(r,Tp(r,q+0*r));fA,fB=phi(np.array([rA,rB]))
c=lambda r:fB+(fA-fB)*(r-rB)/(rA-rB);D=lambda t:abs(c(rB+t*(rA-rB))-phi(np.array([rB+t*(rA-rB)]))[0])
def pas(a,nu):
    """limited downwind flux, u>0"""
    l=np.r_[a[0],a[:-1]];d=np.r_[a[1:],a[-1]];m=np.minimum(l,a);M=np.maximum(l,a)
    lo=np.maximum((a-M)/nu+M,np.minimum(a,d));hi=np.minimum((a-m)/nu+m,np.maximum(a,d));f=np.clip(d,lo,hi)
    return a-nu*(f-np.r_[a[0],f[:-1]])
for nu in(.3,.37,.71):
    x=np.arange(400);r=np.where(x<20,rA,rB);I=np.where(x<20,fA,fB);R=[];mix=0
    for n in range(1,400):
        r,I=pas(r,nu),pas(I,nu);t=(n*nu)%1
        mix=max(mix,((r-rB)/(rA-rB)>1e-9).sum()-((r-rB)/(rA-rB)>1-1e-9).sum())
        if .01<t<.99:R.append(abs(I-phi(r)).sum()/D(t))
    print('CFL',nu,'sum|I-phi|/D : min %.10f max %.10f'%(min(R),max(R)),'max mixed cells',mix,'bounds',r.max()<=rA*(1+1e-12) and r.min()>=rB*(1-1e-12))
