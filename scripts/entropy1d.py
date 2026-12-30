"""Entropy tools and entropy-corrected variants of the 1D central fluxes."""
import sys, time
import central1d as M
from central1d import *
def gT(r,T):  # g/T, entropy consistent with en()
    return (en(r,T)+P(r,T)/r)/T-s(r,T)
def deopt(dr,r,eL,eR,w,wR): return (( eR-eL)*dr+2*r)*wR/(w+wR)+eL*dr-r
def geom(rL,rR,pm):
    TL,TR=Tp(rL,pm),Tp(rR,pm);eL,eR=eps(rL,TL),eps(rR,TR);gL,gR=rL*en(rL,TL),rR*en(rR,TR)
    return (gR-gL)/2-(eL+eR)/4*(rR-rL),eL,eR,Gam(rL,TL)**2,Gam(rR,TR)**2
def phi(r): # van Leer limiter on density, face i+1/2, u>0
    d=np.roll(r,-1)-r;um=np.roll(d,1);q=um*d;return np.where(q>0,2*q/np.where(q>0,d*(um+d),1),0)
STAT={'v':0,'n':0}
def rhs(U,T,dx,m,cap,mu=.01):
    """m: options separated by +: ME (mass+energy flux), ES (Tadmor projection), D (contact dissipation, optimal energy), Dc (dissipation, energy on the chord)"""
    o=m.split('+');r=U[0];u=U[1]/r;T=TeF(r,U[2]/r-u*u/2,T);p=P(r,T);j=lambda q:np.roll(q,-1)
    rR,uR,TR,pR=j(r),j(u),j(T),j(p);D=rR-r;ua=(u+uR)/2;pm=(p+pR)/2
    ra=(r+rR)/2;re=r*en(r,T);E=eps(r,T);Ie=(re+j(re))/2-.25*(j(E)-E)*D
    rs,eL,eR,w,wR=geom(r,rR,pm)
    dr=0*r
    if 'ME' in o:dr,_=corr(r,rR,pm,'ME',mu);dr=np.clip(dr,-cap*abs(D),cap*abs(D))
    de=deopt(dr,rs,eL,eR,w,wR) if 'ME' in o else 0*r
    if 'D' in o or 'Dc' in o:
        k=-(1-phi(r))*D/2         # u>0 in all these cases
        if 'D' in o:dr=dr+k;de=deopt(dr,rs,eL,eR,w,wR)
        else:dr=dr+k;de=de+k*(j(re)-re)/np.where(abs(D)<1e-9,1,D)
    def flux(dr,de):
        z=ra+dr;return np.array([z*ua,z*ua*ua+pm,z*ua*u*uR/2+(Ie+de)*ua+(p*uR+pR*u)/2])
    g=gT(r,T);v=np.array([g-u*u/2/T,u/T,-1/T]);dv=np.roll(v,-1,1)-v;dps=pR*uR/TR-p*u/T
    F=flux(dr,de);Q=(dv*F).sum(0)-dps;tol=1e-13*abs(dv*F).sum(0)
    if 'ES' in o:
        n1=ua*(j(g)-g);n2=-ua*(1/TR-1/T);bad=Q>tol
        rm=(r+rR)/2;em=eps(rm,Tp(rm,pm));E2=(em-eL)**2+(eR-em)**2+1e-6
        H11=w*eL**2+wR*eR**2+mu*w*wR/(w+wR)*E2;H12=-(w*eL+wR*eR);H22=w+wR;det=w*wR*(eR-eL)**2+mu*w*wR*E2
        h1=(H22*n1-H12*n2)/det;h2=(H11*n2-H12*n1)/det;l=np.where(bad,Q/np.where(bad,n1*h1+n2*h2,1),0)
        dr2=dr-l*h1;lim=np.maximum(cap*abs(D),abs(dr));cl=bad&(abs(dr2)>lim);dr2=np.clip(dr2,-lim,lim)
        de2=de-l*h2;de2=np.where(cl,de-(Q+n1*(dr2-dr))/np.where(n2==0,1,n2),de2)
        dr,de=dr2,de2;F=flux(dr,de);Q=(dv*F).sum(0)-dps
    STAT['v']+=(Q>10*tol).sum();STAT['n']+=len(Q)
    return -(F-np.roll(F,1,1))/dx,T
def sim(N,wd,m,cap,per=1,T1=100,T2=200,tmax=100):
    dx=1/N;ri=init(N,wd,T1,T2);r=ri;T=Tp(r,p0+0*r);U=np.array([r,r*u0,r*en(r,T)+r*u0**2/2]);U0=U.sum(1);S0=(r*s(r,T)).sum();t=n=0;a_=[];pk=0;c=time.time();Sm=0
    while t<per/u0-1e-15:
        u=U[1]/U[0];dt=min(.3*dx/np.max(abs(u)+np.sqrt(c2f(U[0],T))),per/u0-t)
        if not dt>0:return f"CRASH {t*u0:.2f} (peak {pk:.1e})"
        k,T=rhs(U,T,dx,m,cap);V=U+dt*k;k,T=rhs(V,T,dx,m,cap);V=.75*U+.25*(V+dt*k);k,T=rhs(V,T,dx,m,cap);U=U/3+2/3*(V+dt*k);t+=dt;n+=1;r=U[0]
        if not(np.isfinite(U).all() and np.isfinite(T).all() and r.min()>0):return f"CRASH {t*u0:.2f} (peak {pk:.1e})"
        if n%8==0:
            T=TeF(r,U[2]/r-(U[1]/r)**2/2,T);d=P(r,T)/p0-1;pk=max(pk,abs(d).max());a_.append(np.sqrt(np.mean(d*d)))
            if time.time()-c>tmax:return f"LIMIT {t*u0:.2f} peak {pk:.1e}"
    T=TeF(r,U[2]/r-(U[1]/r)**2/2,T)
    return f"meanT_L2={np.mean(a_):.2e} peak={pk:.2e} drho_L2={np.sqrt(np.mean((r-ri)**2))/ri.max():.2e} dS/|S|={((r*s(r,T)).sum()-S0)/abs(S0):+.1e} violating faces={STAT['v']/STAT['n']:.0%} cons={np.max(abs(U.sum(1)-U0)/abs(U0)):.0e} [{time.time()-c:.0f}s]"
if __name__=='__main__':
    x=sys.argv;print(' '.join(x[1:]).ljust(24),sim(int(x[1]),float(x[2]),x[3],float(x[4]),*map(float,x[5:8])),flush=True)
